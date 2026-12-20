package runtime

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/npu/qnn"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/tokenizer"
)

func findTestModel(t *testing.T) string {
	t.Helper()
	candidates := []string{
		filepath.Join("..", "..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf"),
		filepath.Join("..", "..", "..", "SmolLM2-135M-Instruct-Q8_0.gguf"),
	}
	for _, p := range candidates {
		if _, err := os.Stat(p); err == nil {
			return p
		}
	}
	t.Skip("SmolLM2-135M-Instruct-Q8_0.gguf not found")
	return ""
}

func argmax(v []float32) int {
	best := 0
	for i := 1; i < len(v); i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

func cosineSim(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		x, y := float64(a[i]), float64(b[i])
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

func TestNPUEndToEndSmolLM2AndHybridKVHandoff(t *testing.T) {
	if !qnn.Available() {
		t.Skip("QNN HTP NPU unavailable on this host")
	}
	modelPath := findTestModel(t)
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}

	cacheDir := filepath.Join(t.TempDir(), "npu_cache")
	npuEng, err := Load(gf, Options{
		MaxSeqLen:    512,
		PrefillBatch: 0, // Auto cold B=256
		PowerMode:    qnn.PowerBurst,
		Precision:    PrecAuto,
		CacheDir:     cacheDir,
		Seed:         42,
		QuickProbe:   true,
	})
	if err != nil {
		t.Fatalf("npu.Load: %v", err)
	}
	defer func() {
		if npuEng != nil {
			npuEng.Close()
		}
	}()
	t.Log("\n" + npuEng.NPUProfile.Summary())
	t.Log(npuEng.Summary())

	// 1. Compare NPU Prefill logits against CPU reference on a real ChatML prompt
	prompt := "<|im_start|>system\nYou are a helpful, concise AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
	promptToks := tok.Encode(prompt, false)

	npuLogits := append([]float32(nil), npuEng.Prefill(promptToks, 0)...)
	npuTop1 := argmax(npuLogits)
	t.Logf("NPU Prefill top1=%d(%q)", npuTop1, tok.Decode([]int{npuTop1}))

	// Generate 24 greedy tokens autonomously on the Hexagon NPU!
	var npuGen []int
	curTok := npuTop1
	pos := len(promptToks)
	for i := 0; i < 24; i++ {
		if tok.IsStopToken(curTok) {
			break
		}
		npuGen = append(npuGen, curTok)
		logits := npuEng.Forward(curTok, pos)
		pos++
		curTok = argmax(logits)
	}
	npuText := tok.Decode(npuGen)
	t.Logf("NPU Autonomous Generation (%d toks): %q", len(npuGen), npuText)
	if !strings.Contains(strings.ToLower(npuText), "paris") {
		t.Fatalf("expected coherent answer mentioning Paris from Hexagon NPU, got %q", npuText)
	}

	// 2. Build CPU reference engine & verify logit cosine similarity + Hybrid KV Handoff!
	cpuPool := pool.New(0)
	defer cpuPool.Close()
	hw := hwprobe.Probe(cpuPool, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, cpuPool, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(gf, hw, mp, 512)
	if err != nil {
		t.Fatalf("planner.Compile: %v", err)
	}
	cpuEng, err := engine.NewWithOptions(plan, cpuPool, engine.Options{
		Seed:    42,
		KVDType: kvcache.DTypeF16,
	})
	if err != nil {
		t.Fatalf("cpu engine.New: %v", err)
	}

	cpuLogits := append([]float32(nil), cpuEng.Prefill(promptToks, 0)...)
	cpuTop1 := argmax(cpuLogits)
	sim := cosineSim(npuLogits, cpuLogits)
	t.Logf("NPU vs CPU Prefill Parity: cosineSim=%.6f | npuTop1=%d(%q) cpuTop1=%d(%q)",
		sim, npuTop1, tok.Decode([]int{npuTop1}), cpuTop1, tok.Decode([]int{cpuTop1}))
	if sim < 0.995 {
		t.Fatalf("NPU vs CPU prefill logit cosine similarity too low: %.6f", sim)
	}

	// 3. Test Hybrid NPU-Prefill -> 0-alloc KV Handoff -> CPU-Decode!
	npuEng.ResetKV()
	cpuEng.ResetKV()
	hybLogits := npuEng.Prefill(promptToks, 0)
	if err := npuEng.ExportStateToCPU(cpuEng, 0, len(promptToks)); err != nil {
		t.Fatalf("ExportStateToCPU: %v", err)
	}
	var hybGen []int
	curTok = argmax(hybLogits)
	pos = len(promptToks)
	for i := 0; i < 24; i++ {
		if tok.IsStopToken(curTok) {
			break
		}
		hybGen = append(hybGen, curTok)
		curTok = cpuEng.ForwardGreedy(curTok, pos)
		pos++
	}
	hybText := tok.Decode(hybGen)
	t.Logf("Hybrid (NPU Prefill -> CPU Decode) Output: %q", hybText)
	if !strings.Contains(strings.ToLower(hybText), "paris") {
		t.Fatalf("expected coherent Paris answer from Hybrid NPU->CPU handoff, got %q", hybText)
	}
	// Close cpuPool before AllocsPerRun so its idle workers don't park during alloc counting
	cpuPool.Close()

	// 4. Prove strictly 0 Go heap allocations in Forward(), Prefill(), and KVHandoff!
	npuEng.ResetKV()
	_ = npuEng.Prefill(promptToks, 0)
	_ = npuEng.Forward(npuTop1, len(promptToks)) // Warm decode pool before AllocsPerRun
	decAllocs := testing.AllocsPerRun(10, func() {
		npuEng.RollbackKV(len(promptToks))
		_ = npuEng.Forward(npuTop1, len(promptToks))
	})
	prefAllocs := testing.AllocsPerRun(5, func() {
		npuEng.ResetKV()
		_ = npuEng.Prefill(promptToks, 0)
	})
	handoffAllocs := testing.AllocsPerRun(5, func() {
		_ = npuEng.ExportStateToCPU(cpuEng, 0, len(promptToks))
	})
	t.Logf("Zero-Alloc Proof: Decode=%.1f allocs/op | Prefill=%.1f allocs/op | KVHandoff=%.1f allocs/op",
		decAllocs, prefAllocs, handoffAllocs)
	if decAllocs != 0 || prefAllocs != 0 || handoffAllocs != 0 {
		t.Fatalf("expected 0 allocs/op, got decode=%.1f prefill=%.1f handoff=%.1f", decAllocs, prefAllocs, handoffAllocs)
	}

	// Measure live pp256 & tg32 throughput on Hexagon v73 NPU!
	ppTPS, ppMs := npuEng.BenchPrefill(256)
	t.Logf("LIVE SmolLM2-135M-Q8_0 Hexagon v73 NPU SmartHyb A16W8 pp256: %.1f tok/s (%.2f ms)", ppTPS, ppMs)

	// 4b. Verify Lossless AR-8 SuffixDecoding matches DecodeGreedyNPU bit-for-bit with 0 allocs!
	if err := npuEng.PrepareVerify(); err != nil {
		t.Fatalf("PrepareVerify: %v", err)
	}
	specPrompt := "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nRepeat verbatim:\nfunc Add(a, b int) int {\n    return a + b\n}<|im_end|>\n<|im_start|>assistant\n"
	specToks := tok.Encode(specPrompt, false)
	npuEng.ResetKV()
	specFirst := argmax(npuEng.Prefill(specToks, 0))
	refSeq := make([]int, 24)
	nRefSpec, _ := npuEng.DecodeGreedyNPU(specFirst, len(specToks), 24, tok.IsStopToken, refSeq)

	npuEng.ResetKV()
	_ = npuEng.Prefill(specToks, 0)
	specHist := make([]int, len(specToks)+1+24)
	copy(specHist, specToks)
	specHist[len(specToks)] = specFirst
	gotSeq := make([]int, 24)
	nGotSpec, _, specSt := npuEng.DecodeSpeculativeSuffixNPU(specHist, len(specToks)+1, len(specToks), 24, 7, tok.IsStopToken, gotSeq)
	t.Logf("NPU AR-8 Speculative Suffix: ref=%d spec=%d | %.2f toks/pass | %.1f%% accept | text=%q",
		nRefSpec, nGotSpec, specSt.TokensPerTargetPass(), specSt.AcceptRate()*100, tok.Decode(gotSeq[:nGotSpec]))
	if nRefSpec != nGotSpec {
		t.Fatalf("AR-8 speculative length mismatch: got %d want %d", nGotSpec, nRefSpec)
	}
	for i := 0; i < nRefSpec; i++ {
		if refSeq[i] != gotSeq[i] {
			t.Fatalf("AR-8 speculative token[%d] mismatch: got %d (%q) want %d (%q)",
				i, gotSeq[i], tok.Decode([]int{gotSeq[i]}), refSeq[i], tok.Decode([]int{refSeq[i]}))
		}
	}
	specAllocs := testing.AllocsPerRun(3, func() {
		npuEng.RollbackKV(len(specToks))
		copy(specHist, specToks)
		specHist[len(specToks)] = specFirst
		_, _, _ = npuEng.DecodeSpeculativeSuffixNPU(specHist, len(specToks)+1, len(specToks), 16, 7, tok.IsStopToken, gotSeq)
	})
	t.Logf("Zero-Alloc Proof (AR-8 Speculative Suffix): %.1f allocs/op", specAllocs)
	if specAllocs != 0 {
		t.Fatalf("expected 0 allocs/op on DecodeSpeculativeSuffixNPU, got %.1f", specAllocs)
	}

	// 4c. Verify Multi-Conversation LRU KV Slot Cache: Chat A -> Chat B -> Chat A Turn 2
	// must hit 100% of Chat A's cached prefix despite Chat B running in between!
	chatA := tok.Encode("<|im_start|>system\nYou are a helpful Go systems engineer.<|im_end|>\n<|im_start|>user\nExplain goroutines and channels.<|im_end|>\n<|im_start|>assistant\nGoroutines are lightweight threads.<|im_end|>\n", false)
	chatB := tok.Encode("<|im_start|>system\nGenerate a short title for this chat.<|im_end|>\n<|im_start|>user\nTell me about planets in the solar system.<|im_end|>\n<|im_start|>assistant\n", false)
	chatA2 := append(append([]int(nil), chatA...), tok.Encode("<|im_start|>user\nGive a short example.<|im_end|>\n<|im_start|>assistant\n", false)...)
	npuEng.ResetKV()
	refLogitsA2 := npuEng.Prefill(chatA2, 0)
	refTopA2 := argmax(refLogitsA2)

	npuEng.ResetKV()
	_, _, _ = npuEng.PrefillWithPrefixCache(chatA)
	_, _, _ = npuEng.PrefillWithPrefixCache(chatB) // Different conversation: must NOT evict Chat A!
	gotLogitsA2, reusedA2, computedA2 := npuEng.PrefillWithPrefixCache(chatA2)
	gotTopA2 := argmax(gotLogitsA2)
	t.Logf("Multi-Conv NPU KV Slot Hit: reused=%d/%d computed=%d | refTok=%d gotTok=%d",
		reusedA2, len(chatA), computedA2, refTopA2, gotTopA2)
	if reusedA2 != len(chatA) {
		t.Fatalf("expected multi-conv KV slot hit reused=%d, got %d", len(chatA), reusedA2)
	}
	if gotTopA2 != refTopA2 {
		t.Fatalf("multi-conv restored KV argmax mismatch: got %d (%q) want %d (%q)",
			gotTopA2, tok.Decode([]int{gotTopA2}), refTopA2, tok.Decode([]int{refTopA2}))
	}

	// Verify multi-turn ImportStateFromCPU + warm >256 prefill path works cleanly!
	longToks := make([]int, 300)
	for i := range longToks {
		longToks[i] = promptToks[i%len(promptToks)]
	}
	npuEng.ResetKV()
	_ = npuEng.Prefill(longToks, 0)
	if npuEng.kvSeqLen != 300 {
		t.Fatalf("expected kvSeqLen=300 after warm multi-chunk prefill, got %d", npuEng.kvSeqLen)
	}

	// 4d. Verify StreamingLLM Rolling Sink Window past MaxSeqLen=512 (Prefill + Forward + AR-8 + 0 allocs!):
	// Prefill a 540-token prompt (>512) ending with "The capital of France is", verify sink preservation,
	// exact R(-drop) RoPE shift coherence ("Paris"), and seamless multi-eviction decode + AR-8!
	if !npuEng.SupportsRollingKV() {
		t.Fatalf("expected SupportsRollingKV()=true on decode-capable NPU engine")
	}
	sinkHead := tok.Encode("<|im_start|>system\nYou are a helpful, concise AI assistant.<|im_end|>\n", false)
	fillerTurn := tok.Encode("<|im_start|>user\nExplain CPU caches briefly.<|im_end|>\n<|im_start|>assistant\nCPU caches store frequently accessed data in fast on-chip SRAM close to the processor cores to reduce memory latency.<|im_end|>\n", false)
	tailQ := tok.Encode("<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n", false)
	rollPrompt := append([]int(nil), sinkHead...)
	for len(rollPrompt)+len(tailQ) < 540 {
		rollPrompt = append(rollPrompt, fillerTurn...)
	}
	rollPrompt = append(rollPrompt, tailQ...)

	npuEng.ResetKV()
	evBefore := npuEng.KVStats().Evictions
	rollLogits := npuEng.Prefill(rollPrompt, 0)
	evAfterPrefill := npuEng.KVStats().Evictions
	if evAfterPrefill <= evBefore {
		t.Fatalf("expected rolling eviction during %d-token prefill (MaxSeqLen=%d), evictions stayed %d",
			len(rollPrompt), npuEng.MaxSeqLen, evAfterPrefill)
	}
	for s := 0; s < npuEng.SinkTokens; s++ {
		if npuEng.kvTokens[s] != rollPrompt[s] {
			t.Fatalf("attention sink[%d] corrupted after rolling eviction: got %d want %d",
				s, npuEng.kvTokens[s], rollPrompt[s])
		}
	}
	if npuEng.kvSeqLen+npuEng.kvEvictedTotal != len(rollPrompt) {
		t.Fatalf("logical/physical KV length drift after rolling prefill: kvSeqLen=%d evicted=%d prompt=%d",
			npuEng.kvSeqLen, npuEng.kvEvictedTotal, len(rollPrompt))
	}
	rollFirst := argmax(rollLogits)
	var rollOut []int
	curTokR := rollFirst
	curPosR := len(rollPrompt)
	for i := 0; i < 24; i++ {
		if tok.IsStopToken(curTokR) {
			break
		}
		rollOut = append(rollOut, curTokR)
		lg := npuEng.Forward(curTokR, curPosR)
		curTokR = argmax(lg)
		curPosR++
	}
	rollText := tok.Decode(rollOut)
	t.Logf("NPU Rolling Sink Window (>MaxSeqLen=%d, prompt=%d tok, evictions=%d, physSeq=%d): %q",
		npuEng.MaxSeqLen, len(rollPrompt), npuEng.KVStats().Evictions-evBefore, npuEng.kvSeqLen, rollText)
	if !strings.Contains(strings.ToLower(rollText), "paris") {
		t.Fatalf("expected coherent 'Paris' after StreamingLLM R(-drop) rolling eviction, got %q", rollText)
	}

	// Continue decoding with AR-8 speculative decode across ANOTHER rolling eviction boundary!
	// Use a fresh user prompt asking a multi-sentence question so it generates across the 512 boundary.
	contTurn := tok.Encode("<|im_end|>\n<|im_start|>user\nList the steps of how a CPU cache works.<|im_end|>\n<|im_start|>assistant\n", false)
	contLogits := npuEng.Prefill(contTurn, curPosR)
	contFirst := argmax(contLogits)
	curPosR += len(contTurn)
	evBeforeSpec := npuEng.KVStats().Evictions
	specRollHist := make([]int, len(rollPrompt)+len(rollOut)+len(contTurn)+1+128)
	offH := copy(specRollHist, rollPrompt)
	offH += copy(specRollHist[offH:], rollOut)
	offH += copy(specRollHist[offH:], contTurn)
	specRollHist[offH] = contFirst
	offH++
	specRollOut := make([]int, 96)
	nRollSpec, endRollPos, rollSpecSt := npuEng.DecodeSpeculativeSuffixNPU(
		specRollHist, offH, curPosR, 96, 7, nil, specRollOut,
	)
	t.Logf("NPU Rolling AR-8 Spec: generated=%d endPos=%d evictions+=%d (%.2f tok/pass) physSeq=%d",
		nRollSpec, endRollPos, npuEng.KVStats().Evictions-evBeforeSpec, rollSpecSt.TokensPerTargetPass(), npuEng.kvSeqLen)
	if nRollSpec != 96 {
		t.Fatalf("expected rolling AR-8 decode to generate full 96 tokens past MaxSeqLen, got %d", nRollSpec)
	}
	if npuEng.KVStats().Evictions <= evBeforeSpec {
		t.Fatalf("expected additional rolling eviction during 96-token AR-8 decode past MaxSeqLen")
	}

	// Verify 0 allocs/op on evictSlidingWindow!
	evictAllocs := testing.AllocsPerRun(3, func() {
		npuEng.kvSeqLen = npuEng.MaxSeqLen
		_ = npuEng.evictSlidingWindow(8)
	})
	t.Logf("Zero-Alloc Proof (StreamingLLM R(-drop) evictSlidingWindow): %.1f allocs/op", evictAllocs)
	if evictAllocs != 0 {
		t.Fatalf("expected 0 allocs/op on evictSlidingWindow, got %.1f", evictAllocs)
	}

	npuEng.Close()
	npuEng = nil

	// 5. Verify fast disk-cached reload!
	npuEng2, err := Load(gf, Options{
		MaxSeqLen:    512,
		PrefillBatch: 0,
		PowerMode:    qnn.PowerBurst,
		Precision:    PrecAuto,
		CacheDir:     cacheDir,
		Seed:         42,
		QuickProbe:   true,
	})
	if err != nil {
		t.Fatalf("cached npu.Load: %v", err)
	}
	defer npuEng2.Close()
	t.Log("Cached reload:", npuEng2.Summary())
	if !npuEng2.PrefillCached || !npuEng2.DecodeCached {
		t.Fatalf("expected cached reload (PrefillCached=%v, DecodeCached=%v)", npuEng2.PrefillCached, npuEng2.DecodeCached)
	}
	cachedLogits := npuEng2.Prefill(promptToks, 0)
	if argmax(cachedLogits) != npuTop1 {
		t.Fatalf("cached reload top1 mismatch: got %d want %d", argmax(cachedLogits), npuTop1)
	}
}
