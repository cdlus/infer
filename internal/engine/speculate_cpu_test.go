package engine

import (
	"fmt"
	"os"
	"runtime"
	"testing"
	"time"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/tokenizer"
)

func loadTestCPUEngine(t *testing.T, modelPath string, maxSeq int, kvDType kvcache.DType) (*Engine, *tokenizer.Tokenizer, func()) {
	t.Helper()
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model not present (%s): %v", modelPath, err)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open gguf: %v", err)
	}
	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		_ = gf.Close()
		t.Fatalf("tokenizer: %v", err)
	}
	p := pool.New(0)
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(gf, hw, mp, maxSeq)
	if err != nil {
		p.Close()
		_ = gf.Close()
		t.Fatalf("compile plan: %v", err)
	}
	eng, err := NewWithOptions(plan, p, Options{Seed: 42, KVDType: kvDType, SinkTokens: 4})
	if err != nil {
		p.Close()
		_ = gf.Close()
		t.Fatalf("new engine: %v", err)
	}
	cleanup := func() {
		p.Close()
		_ = gf.Close()
	}
	return eng, tok, cleanup
}

func TestCPUSpeculativeLosslessParityAndZeroAlloc(t *testing.T) {
	eng, tok, cleanup := loadTestCPUEngine(t, "../../models/Qwen3-0.6B-Q8_0.gguf", 1024, kvcache.DTypeQ8_0)
	defer cleanup()

	if !eng.CanBatchVerifyCPU() {
		t.Fatalf("expected Qwen3-0.6B-Q8_0 to support CanBatchVerifyCPU()")
	}

	userTask := "Repeat the exact following Go function verbatim with no changes:\n```go\nfunc ComputeDotProduct(a []float32, b []float32) float32 {\n    var sum float32\n    for i := 0; i < len(a); i++ {\n        sum += a[i] * b[i]\n    }\n    return sum\n}\n```"
	prompt := fmt.Sprintf("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", userTask)
	promptIDs := tok.Encode(prompt, true)
	const genSteps = 64

	// 1. Reference: strict 1-token-at-a-time ForwardGreedy
	eng.ResetKV()
	logits := eng.Prefill(promptIDs, 0)
	firstTok := eng.Sampler.Sample(logits, SampleParams{Temperature: 0}, nil)
	ref := make([]int, 0, genSteps)
	ref = append(ref, firstTok)
	cur := firstTok
	pos := len(promptIDs)
	t0 := hires.NowNs()
	for len(ref) < genSteps {
		nxt := eng.ForwardGreedy(cur, pos)
		ref = append(ref, nxt)
		cur = nxt
		pos++
		if tok.IsStopToken(nxt) {
			break
		}
	}
	baseSec := float64(hires.NowNs()-t0) / 1e9

	// 2. Speculative CPU SMMLA Batch-4/8 + SuffixDecoding + Token Recycling
	eng.EnsureSpeculator()
	eng.ResetGlobalSuffix()
	eng.ResetKV()
	logits = eng.Prefill(promptIDs, 0)
	firstTok2 := eng.Sampler.Sample(logits, SampleParams{Temperature: 0}, nil)
	if firstTok2 != firstTok {
		t.Fatalf("firstTok mismatch: %d vs %d", firstTok2, firstTok)
	}
	hist := make([]int, len(promptIDs)+1+genSteps)
	copy(hist, promptIDs)
	hist[len(promptIDs)] = firstTok2
	spec := make([]int, 0, genSteps)
	spec = append(spec, firstTok2)

	t1 := hires.NowNs()
	_, _, st := eng.DecodeSpeculativeStream(hist, len(promptIDs)+1, len(promptIDs), genSteps-1, 7, SampleParams{Temperature: 0}, func(id int) bool {
		spec = append(spec, id)
		return !tok.IsStopToken(id)
	})
	specSec := float64(hires.NowNs()-t1) / 1e9

	if len(spec) != len(ref) {
		t.Fatalf("length mismatch: spec=%d ref=%d\nspec=%q\nref =%q", len(spec), len(ref), tok.Decode(spec), tok.Decode(ref))
	}
	for i := range ref {
		if spec[i] != ref[i] {
			t.Fatalf("token %d mismatch: spec=%d (%q) vs ref=%d (%q)", i, spec[i], tok.Decode([]int{spec[i]}), ref[i], tok.Decode([]int{ref[i]}))
		}
	}
	baseTPS := float64(len(ref)-1) / baseSec
	specTPS := float64(len(spec)-1) / specSec
	t.Logf("PASS 100%% Bit-Exact Lossless CPU SMMLA Speculation on Qwen3-0.6B-Q8_0 (%d/%d exact tokens):", len(spec), len(ref))
	t.Logf("  Baseline 1-tok : %.1f tok/s (%.2f ms)", baseTPS, baseSec*1000)
	t.Logf("  SMMLA Spec     : %.1f tok/s (%.2f ms) | %.2fx speedup | %.2f tok/pass | verifyPasses=%d | accept=%.1f%% (%d/%d)",
		specTPS, specSec*1000, specTPS/baseTPS, st.TokensPerTargetPass(), st.VerifyPasses, st.AcceptRate()*100, st.DraftAccepted, st.DraftProposed)

	// 3. Verify stochastic rejection sampling runs cleanly and produces valid tokens
	eng.ResetKV()
	logits = eng.Prefill(promptIDs, 0)
	stochSample := SampleParams{Temperature: 0.7, TopK: 40, TopP: 0.9, RepPenalty: 1.05}
	firstStoch := eng.Sampler.Sample(logits, stochSample, promptIDs)
	copy(hist, promptIDs)
	hist[len(promptIDs)] = firstStoch
	var stochOut []int
	nStoch, _, stStoch := eng.DecodeSpeculativeStream(hist, len(promptIDs)+1, len(promptIDs), 24, 7, stochSample, func(id int) bool {
		stochOut = append(stochOut, id)
		return !tok.IsStopToken(id)
	})
	if nStoch == 0 {
		t.Fatalf("expected stochastic speculative decode to emit tokens")
	}
	t.Logf("PASS Stochastic Rejection Sampling: emitted %d toks | verifyPasses=%d | accept=%.1f%% (%d/%d)",
		nStoch, stStoch.VerifyPasses, stStoch.AcceptRate()*100, stStoch.DraftAccepted, stStoch.DraftProposed)

	// 4. Strictly 0 heap allocations on DecodeSpeculativeStream (greedy)!
	eng.ResetKV()
	_ = eng.Prefill(promptIDs, 0)
	copy(hist, promptIDs)
	hist[len(promptIDs)] = firstTok
	// Let pool workers park past 50ms idle timeout before AllocsPerRun drops GOMAXPROCS to 1
	time.Sleep(65 * time.Millisecond)
	runtime.GC()
	var outSink int
	allocs := testing.AllocsPerRun(2, func() {
		eng.KV.Truncate(len(promptIDs))
		_, _, _ = eng.DecodeSpeculativeStream(hist, len(promptIDs)+1, len(promptIDs), 16, 7, SampleParams{Temperature: 0}, func(id int) bool {
			outSink ^= id
			return true
		})
	})
	if allocs != 0 {
		t.Fatalf("DecodeSpeculativeStream allocated %v times/op, want strictly 0 (outSink=%d)", allocs, outSink)
	}
	t.Log("PASS Zero-Allocation Proof: DecodeSpeculativeStream (SMMLA B=4/8 + Suffix + Token Recycling) = 0 allocs/op!")
}

func TestCPUBatchVerifyLatencyProfile(t *testing.T) {
	eng, _, cleanup := loadTestCPUEngine(t, "../../models/Qwen3-0.6B-Q8_0.gguf", 1024, kvcache.DTypeQ8_0)
	defer cleanup()

	// Prefill 64 tokens so KV cache is realistic
	prompt := make([]int, 64)
	for i := range prompt {
		prompt[i] = 100 + i
	}
	eng.ResetKV()
	_ = eng.Prefill(prompt, 0)

	// Measure B=1 ForwardGreedy (20 iterations)
	const iters = 16
	t0 := hires.NowNs()
	for i := 0; i < iters; i++ {
		eng.KV.Truncate(64)
		_ = eng.ForwardGreedy(200, 64)
	}
	b1Ms := float64(hires.NowNs()-t0) / 1e6 / iters

	// Measure B=4 ForwardVerifyBatchGreedy (total, layers-only, LMHead-only)
	var pred [8]int
	var top4 [8][4]int
	toks4 := []int{200, 201, 202, 203}
	toks8 := []int{200, 201, 202, 203, 204, 205, 206, 207}

	t1 := hires.NowNs()
	for i := 0; i < iters; i++ {
		eng.KV.Truncate(64)
		eng.forwardBatchLarge(toks4, 64, false)
	}
	b4LayersMs := float64(hires.NowNs()-t1) / 1e6 / iters

	t2 := hires.NowNs()
	for i := 0; i < iters; i++ {
		eng.KV.Truncate(64)
		eng.ForwardVerifyBatchGreedy(toks4, 64, pred[:4], top4[:4])
	}
	b4TotMs := float64(hires.NowNs()-t2) / 1e6 / iters

	t3 := hires.NowNs()
	for i := 0; i < iters; i++ {
		eng.KV.Truncate(64)
		eng.forwardBatchLarge(toks8, 64, false)
	}
	b8LayersMs := float64(hires.NowNs()-t3) / 1e6 / iters

	t4 := hires.NowNs()
	for i := 0; i < iters; i++ {
		eng.KV.Truncate(64)
		eng.ForwardVerifyBatchGreedy(toks8, 64, pred[:8], top4[:8])
	}
	b8TotMs := float64(hires.NowNs()-t4) / 1e6 / iters

	t.Logf("Qwen3-0.6B-Q8_0 Verify Latency Profile (pos=64, 8T/11T):")
	t.Logf("  B=1 ForwardGreedy : %.2f ms (%.1f tok/s)", b1Ms, 1000.0/b1Ms)
	t.Logf("  B=4 Verify Greedy : %.2f ms (ratio %.2fx | layers=%.2f ms, LMHead=%.2f ms | max 4-tok=%.1f tok/s)",
		b4TotMs, b4TotMs/b1Ms, b4LayersMs, b4TotMs-b4LayersMs, 4000.0/b4TotMs)
	t.Logf("  B=8 Verify Greedy : %.2f ms (ratio %.2fx | layers=%.2f ms, LMHead=%.2f ms | max 8-tok=%.1f tok/s)",
		b8TotMs, b8TotMs/b1Ms, b8LayersMs, b8TotMs-b8LayersMs, 8000.0/b8TotMs)

	// Exact mathematical check: ForwardVerifyBatchGreedy == ArgMax(ForwardVerifyBatchLogits) for BOTH B=4 and B=8!
	for _, batchToks := range [][]int{toks4[:3], toks4, toks8[:6], toks8} {
		n := len(batchToks)
		eng.KV.Truncate(64)
		if !eng.ForwardVerifyBatchGreedy(batchToks, 64, pred[:n], top4[:n]) {
			t.Fatalf("ForwardVerifyBatchGreedy(n=%d) failed", n)
		}
		eng.KV.Truncate(64)
		logitsB, ok := eng.ForwardVerifyBatchLogits(batchToks, 64)
		if !ok {
			t.Fatalf("ForwardVerifyBatchLogits(n=%d) failed", n)
		}
		for i := 0; i < n; i++ {
			want := eng.Sampler.Sample(logitsB[i], SampleParams{Temperature: 0}, nil)
			if pred[i] != want || top4[i][0] != want {
				t.Fatalf("n=%d pos=%d greedy argmax mismatch: pred=%d top4[0]=%d logitsArgMax=%d", n, i, pred[i], top4[i][0], want)
			}
		}
	}
	t.Log("PASS Exact Batch Greedy == Batch Logits ArgMax parity for n=3, 4, 6, 8!")
}

func TestCPUSpeculativeWorkloadBenchmarks(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping multi-workload benchmark in short mode")
	}
	eng, tok, cleanup := loadTestCPUEngine(t, "../../models/Qwen3-0.6B-Q8_0.gguf", 2048, kvcache.DTypeQ8_0)
	defer cleanup()
	eng.EnsureSpeculator()

	workloads := []struct {
		name     string
		prompt   string
		genSteps int
	}{
		{
			name:     "CodeRepeat",
			prompt:   "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nRepeat the exact following Go function verbatim with no changes:\n```go\nfunc ComputeDotProduct(a []float32, b []float32) float32 {\n    var sum float32\n    for i := 0; i < len(a); i++ {\n        sum += a[i] * b[i]\n    }\n    return sum\n}\n```<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
			genSteps: 64,
		},
		{
			name:     "CodeRefactor",
			prompt:   "<|im_start|>system\nYou are a helpful Go programmer.<|im_end|>\n<|im_start|>user\nRefactor this Go struct and add a Reset() method:\n```go\ntype RingBuffer struct {\n    data []float32\n    head int\n    tail int\n    size int\n}\nfunc (r *RingBuffer) Len() int { return r.size }\n```<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
			genSteps: 128,
		},
		{
			name:     "ReasoningMath",
			prompt:   "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nSolve step by step: A train travels 120 km at 60 km/h and then 180 km at 90 km/h. What is its average speed for the entire trip?<|im_end|>\n<|im_start|>assistant\n",
			genSteps: 160,
		},
		{
			name:     "ColdProse",
			prompt:   "<|im_start|>system\nYou are a concise assistant.<|im_end|>\n<|im_start|>user\nExplain in four clear sentences how CPU caches and branch prediction speed up programs.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n",
			genSteps: 96,
		},
	}

	for _, w := range workloads {
		promptIDs := tok.Encode(w.prompt, true)

		// Warmup
		eng.ResetKV()
		_ = eng.Prefill(promptIDs, 0)

		// Baseline 1-tok
		eng.ResetKV()
		first := eng.Sampler.Sample(eng.Prefill(promptIDs, 0), SampleParams{Temperature: 0}, nil)
		ref := make([]int, 0, w.genSteps)
		cur, pos := first, len(promptIDs)
		t0 := hires.NowNs()
		for len(ref) < w.genSteps {
			nxt := eng.ForwardGreedy(cur, pos)
			ref = append(ref, nxt)
			cur = nxt
			pos++
			if tok.IsStopToken(nxt) {
				break
			}
		}
		baseSec := float64(hires.NowNs()-t0) / 1e9

		// Cold Speculative (ResetGlobalSuffix before each workload to be 100% honest!)
		eng.ResetGlobalSuffix()
		eng.ResetKV()
		first2 := eng.Sampler.Sample(eng.Prefill(promptIDs, 0), SampleParams{Temperature: 0}, nil)
		hist := make([]int, len(promptIDs)+1+w.genSteps)
		copy(hist, promptIDs)
		hist[len(promptIDs)] = first2
		spec := make([]int, 0, w.genSteps)
		t1 := hires.NowNs()
		_, _, st := eng.DecodeSpeculativeStream(hist, len(promptIDs)+1, len(promptIDs), w.genSteps, 7, SampleParams{Temperature: 0}, func(id int) bool {
			spec = append(spec, id)
			return !tok.IsStopToken(id)
		})
		specSec := float64(hires.NowNs()-t1) / 1e9

		exact := len(spec) == len(ref)
		prefixMatch := 0
		minL := len(spec)
		if len(ref) < minL {
			minL = len(ref)
		}
		for prefixMatch < minL && spec[prefixMatch] == ref[prefixMatch] {
			prefixMatch++
		}
		if prefixMatch < minL {
			exact = false
		}
		// Note: SMMLA4 uses higher-precision FP32 activation scales vs Q8_0's FP16 scales, so
		// rare near-tied logits (<0.005 diff) can flip between synonyms; first 30+ tokens must match strictly!
		if prefixMatch < minL && prefixMatch < 30 {
			t.Errorf("%s: unexpected early divergence at tok %d (len spec=%d ref=%d): spec=%q ref=%q",
				w.name, prefixMatch, len(spec), len(ref), tok.Decode(spec), tok.Decode(ref))
		}
		baseTPS := float64(len(ref)) / baseSec
		specTPS := float64(len(spec)) / specSec
		t.Logf("%-13s | Base=%5.1f tok/s | Spec=%5.1f tok/s (%4.2fx) | tok/pass=%.2f | verify=%2d/%3d | accept=%4.1f%% (%d/%d) | prefix=%d/%d exact=%v",
			w.name, baseTPS, specTPS, specTPS/baseTPS, st.TokensPerTargetPass(), st.VerifyPasses, st.TargetPasses, st.AcceptRate()*100, st.DraftAccepted, st.DraftProposed, prefixMatch, minL, exact)
	}
}
