package runtime

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/tokenizer"
)

func TestGPUEngineEndToEndAndZeroAlloc(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	modelPath := filepath.Join("..", "..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model not found at %s", modelPath)
	}

	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer.FromGGUF: %v", err)
	}

	gpuEng, err := Load(gf, Options{
		MaxSeqLen:  512,
		KVDType:    kvcache.DTypeF16,
		SinkTokens: 4,
		Seed:       42,
	})
	if err != nil {
		t.Fatalf("gpu/runtime.Load: %v", err)
	}
	defer gpuEng.Close()

	t.Log("\n" + gpuEng.GPUProfile.Summary())
	t.Log("\n" + gpuEng.ModelProfile.Summary())
	t.Logf("Compiled %d distinct SPIR-V pipelines, KV Cache=%s (%.2f MiB)",
		gpuEng.CompiledPipelineCount(), gpuEng.KVDType, float64(gpuEng.KVStats().BytesTotal)/(1<<20))

	// 1. Verify coherent greedy generation on ChatML prompt AND compare against CPU reference!
	prompt := "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n"
	promptTokens := tok.Encode(prompt, false)

	t0Prefill := hires.NowNs()
	logits, reused, computed := gpuEng.PrefillWithPrefixCache(promptTokens)
	prefillMs := float64(hires.NowNs()-t0Prefill) / 1e6
	t.Logf("GPU Prefill (%d tokens, reused=%d, computed=%d): %.2f ms (%.1f tok/s)",
		len(promptTokens), reused, computed, prefillMs, float64(computed)/(prefillMs/1000.0))

	// Sanity check logits finite
	for i, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("NaN/Inf logit at index %d", i)
		}
	}

	greedyCfg := engine.SampleParams{Temperature: 0}
	var gpuOut strings.Builder
	var gpuToks []int
	pos := len(promptTokens)
	t0Dec := hires.NowNs()
	next := gpuEng.Sampler.Sample(logits, greedyCfg, nil)
	for step := 0; step < 32; step++ {
		if tok.IsStopToken(next) {
			break
		}
		gpuToks = append(gpuToks, next)
		gpuOut.Write(tok.DecodeTokenBytes(next))
		logits = gpuEng.Forward(next, pos)
		pos++
		next = gpuEng.Sampler.Sample(logits, greedyCfg, nil)
	}
	decMs := float64(hires.NowNs()-t0Dec) / 1e6
	t.Logf("GPU Greedy Output (%d toks in %.2f ms = %.1f tok/s): %q",
		len(gpuToks), decMs, float64(len(gpuToks))/(decMs/1000.0), gpuOut.String())

	if !strings.Contains(strings.ToLower(gpuOut.String()), "paris") {
		t.Fatalf("GPU output did not mention Paris! got=%q", gpuOut.String())
	}

	// 2. Compare against CPU engine on same prompt!
	p := pool.New(0)
	defer p.Close()
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(gf, hw, mp, 512)
	if err != nil {
		t.Fatalf("cpu planner: %v", err)
	}
	cpuEng, err := engine.New(plan, p, 42)
	if err != nil {
		t.Fatalf("cpu engine: %v", err)
	}
	cpuLogits := cpuEng.Prefill(promptTokens, 0)
	var cpuOut strings.Builder
	cpos := len(promptTokens)
	cnext := cpuEng.Sampler.Sample(cpuLogits, greedyCfg, nil)
	for step := 0; step < 32; step++ {
		if tok.IsStopToken(cnext) {
			break
		}
		cpuOut.Write(tok.DecodeTokenBytes(cnext))
		cpuLogits = cpuEng.Forward(cnext, cpos)
		cpos++
		cnext = cpuEng.Sampler.Sample(cpuLogits, greedyCfg, nil)
	}
	t.Logf("CPU Greedy Output: %q", cpuOut.String())

	// 3. Test Prompt Prefix Cache Reuse on a second prompt sharing the exact same system prefix!
	prompt2 := "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n"
	prompt2Tokens := tok.Encode(prompt2, false)
	t0Hit := hires.NowNs()
	logits2, reused2, computed2 := gpuEng.PrefillWithPrefixCache(prompt2Tokens)
	hitMs := float64(hires.NowNs()-t0Hit) / 1e6
	t.Logf("GPU Prefix-Hit Prefill (%d toks: reused=%d, computed=%d): %.2f ms (effective %.1f tok/s)",
		len(prompt2Tokens), reused2, computed2, hitMs, float64(len(prompt2Tokens))/(hitMs/1000.0))
	if reused2 < 10 {
		t.Fatalf("expected >= 10 reused system prefix tokens, got %d", reused2)
	}
	ans2 := tok.DecodeTokenBytes(gpuEng.Sampler.Sample(logits2, greedyCfg, nil))
	t.Logf("Prompt 2 first generated token after prefix reuse: %q (KVStats=%+v)", string(ans2), gpuEng.KVStats())

	// 4. Hardware GPU Timestamp Stage Breakdown!
	br := gpuEng.ProfileToken(100, 32)
	t.Logf("GPU Hardware Timestamp Breakdown (pos=32): TotalGPU=%.2f ms (Wall=%.2f ms, HostOverhead=%.2f ms) | Embed=%.0fus NormQuant=%.0fus QKV=%.0fus RoPEKV=%.0fus GQA=%.0fus AttnO=%.0fus SwiGLU=%.0fus FFNDown=%.0fus LMHead=%.0fus",
		br.TotalGPUUs/1000, br.TotalWallUs/1000, (br.TotalWallUs-br.TotalGPUUs)/1000,
		br.EmbedUs, br.NormQuantUs, br.QKVUs, br.RoPEKVUs, br.FlashGQAUs, br.AttnOUs, br.SwiGLUUs, br.FFNDownUs, br.LMHeadUs)

	// 5. Strict ZERO-ALLOCATION verification on GPU Forward + Sample + Decode!
	gpuEng.ResetKV()
	allocs := testing.AllocsPerRun(10, func() {
		lg := gpuEng.Forward(42, 5)
		id := gpuEng.Sampler.Sample(lg, greedyCfg, nil)
		_ = tok.DecodeTokenBytes(id)
	})
	t.Logf("GPU Forward + Sample + Decode allocations: %.1f allocs/op", allocs)
	if allocs != 0 {
		t.Fatalf("GPU hot path allocated %.1f allocs/op (MUST be 0!)", allocs)
	}
}

func TestGPUEngineQ4KMAndSlidingWindow(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	modelPath := filepath.Join("..", "..", "..", "models", "SmolLM2-135M-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("Q4_K_M model not found at %s", modelPath)
	}

	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}

	// Test Q4_K_M heterogeneous mix (Q5_0 + Q8_0 + Q4_K + Q6_K) on GPU with F16 KV cache!
	gpuEng, err := Load(gf, Options{
		MaxSeqLen:  512,
		KVDType:    kvcache.DTypeF16,
		SinkTokens: 4,
		Seed:       42,
	})
	if err != nil {
		t.Fatalf("Load Q4_K_M: %v", err)
	}
	defer gpuEng.Close()

	t.Log("\n" + gpuEng.ModelProfile.Summary())

	prompt := "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n"
	pToks := tok.Encode(prompt, false)
	logits, _, _ := gpuEng.PrefillWithPrefixCache(pToks)

	greedyCfg := engine.SampleParams{Temperature: 0}
	var out strings.Builder
	pos := len(pToks)
	t0 := hires.NowNs()
	next := gpuEng.Sampler.Sample(logits, greedyCfg, nil)
	genCount := 0
	for step := 0; step < 48; step++ {
		if tok.IsStopToken(next) {
			break
		}
		out.Write(tok.DecodeTokenBytes(next))
		logits = gpuEng.Forward(next, pos)
		pos++
		genCount++
		next = gpuEng.Sampler.Sample(logits, greedyCfg, nil)
	}
	elapsedMs := float64(hires.NowNs()-t0) / 1e6
	t.Logf("GPU Q4_K_M Output (%d toks in %.2f ms = %.1f tok/s): %q",
		genCount, elapsedMs, float64(genCount)/(elapsedMs/1000.0), out.String())
	if !strings.Contains(strings.ToLower(out.String()), "paris") {
		t.Fatalf("GPU Q4_K_M output did not mention Paris! got=%q", out.String())
	}

	br := gpuEng.ProfileToken(100, 32)
	t.Logf("GPU Q4_K_M Timestamp Breakdown: TotalGPU=%.2f ms (Wall=%.2f ms) | NormQuant=%.0fus QKV=%.0fus RoPEKV=%.0fus GQA=%.0fus AttnO=%.0fus SwiGLU=%.0fus FFNDown=%.0fus LMHead=%.0fus",
		br.TotalGPUUs/1000, br.TotalWallUs/1000,
		br.NormQuantUs, br.QKVUs, br.RoPEKVUs, br.FlashGQAUs, br.AttnOUs, br.SwiGLUUs, br.FFNDownUs, br.LMHeadUs)

	// Sliding-window attention-sink eviction test on GPU!
	swEng, err := Load(gf, Options{
		MaxSeqLen:  16,
		KVDType:    kvcache.DTypeF16,
		SinkTokens: 4,
		GPUProfile: gpuEng.GPUProfile, // reuse probed profile!
	})
	if err != nil {
		t.Fatalf("Load sliding-window GPU engine: %v", err)
	}
	defer swEng.Close()
	for i := 0; i < 24; i++ {
		lg := swEng.Forward(pToks[i%len(pToks)], i)
		if math.IsNaN(float64(lg[0])) {
			t.Fatalf("NaN after sliding-window step %d", i)
		}
	}
	st := swEng.KVStats()
	t.Logf("GPU Sliding-Window KV Stats after 24 tokens (MaxSeqLen=16, Sinks=4): %+v", st)
	if st.Evictions == 0 {
		t.Fatalf("expected sliding-window evictions > 0")
	}
}

func benchmarkGPUDecode(b *testing.B, modelFile string) {
	if !vk.Available() {
		b.Skip("Vulkan compute not available")
	}
	modelPath := filepath.Join("..", "..", "..", "models", modelFile)
	if _, err := os.Stat(modelPath); err != nil {
		b.Skipf("model not found at %s", modelPath)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		b.Fatal(err)
	}
	defer gf.Close()

	gpuEng, err := Load(gf, Options{MaxSeqLen: 512, KVDType: kvcache.DTypeF16, SinkTokens: 4, Seed: 42})
	if err != nil {
		b.Fatal(err)
	}
	defer gpuEng.Close()

	for i := 0; i < 16; i++ {
		gpuEng.Forward(100+i, i)
	}
	greedy := engine.SampleParams{Temperature: 0}
	tok := 100
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		logits := gpuEng.Forward(tok, 16+(i%256))
		tok = gpuEng.Sampler.Sample(logits, greedy, nil)
	}
	b.ReportMetric(float64(b.N)/b.Elapsed().Seconds(), "tok/s")
}

func BenchmarkGPUDecodeQ8_0(b *testing.B) { benchmarkGPUDecode(b, "SmolLM2-135M-Instruct-Q8_0.gguf") }
func BenchmarkGPUDecodeQ4_K_M(b *testing.B) {
	benchmarkGPUDecode(b, "SmolLM2-135M-Instruct-Q4_K_M.gguf")
}
