package runtime_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	gpuruntime "github.com/cdlus/infer/internal/gpu/runtime"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/patch"
	"github.com/cdlus/infer/internal/tokenizer"
)

func TestLoopingSpeculationAndModelPatchesParityAndZeroAlloc(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan unavailable")
	}

	modelPath := filepath.Join("..", "..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model not present: %v", err)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer gf.Close()
	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}

	// Test 1: SOA16 + MixedKV (F16 sinks) + CalibrateLayerSkip + Jacobi + LayerSkip + Hybrid!
	p := patch.Default()
	p.KVPrecision = patch.KVPrecisionPatch{Default: "q8_0", SinkLayersF16: true}

	eng, err := gpuruntime.Load(gf, gpuruntime.Options{
		MaxSeqLen: 512,
		KVDType:   kvcache.DTypeQ8_0,
		Seed:      42,
		Patch:     p,
	})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer eng.Close()

	promptNovel := "<|im_start|>system\nYou are a concise computer science tutor.<|im_end|>\n<|im_start|>user\nExplain in two sentences how a hash table resolves collisions.<|im_end|>\n<|im_start|>assistant\n"
	promptRepeat := "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nRepeat the exact following Go function verbatim:\n```go\nfunc ComputeDot(a []float32, b []float32) float32 {\n    var sum float32\n    for i := 0; i < len(a); i++ {\n        sum += a[i] * b[i]\n    }\n    return sum\n}\n```<|im_end|>\n<|im_start|>assistant\n"
	idsNovel := tok.Encode(promptNovel, true)
	idsRepeat := tok.Encode(promptRepeat, true)
	greedy := engine.SampleParams{Temperature: 0}
	const genSteps = 40

	// 1a. Auto-calibrate Layer-Skip sensitivity on GPU (20% skip for compact 135M model -> high acceptance!)
	tCal := hires.NowNs()
	skipPatch := eng.CalibrateLayerSkip(idsNovel, 0.20, 3)
	calMs := float64(hires.NowNs()-tCal) / 1e6
	if !skipPatch.Enabled || len(skipPatch.SkipLayers) == 0 {
		t.Fatalf("expected non-empty calibrated skip layers")
	}
	t.Logf("CalibrateLayerSkip (%.1f ms): skip %d/%d layers = %v (lowest impact=%.5f, highest=%.5f)",
		calMs, len(skipPatch.SkipLayers), eng.NLayers, skipPatch.SkipLayers,
		skipPatch.Scores[0].SkipImpact, skipPatch.Scores[len(skipPatch.Scores)-1].SkipImpact)

	// Reference 1: 1-token-at-a-time 2D-GEMM greedy decode (pad to B=2 so 2D GEMM executes, take out[0] + RollbackKV!)
	eng.ResetKV()
	firstNovel := eng.Sampler.Sample(eng.Prefill(idsNovel, 0), greedy, nil)
	refNovel2D := make([]int, genSteps)
	{
		cur := firstNovel
		pos := len(idsNovel)
		var in2 [2]int
		var out2 [2]int
		for i := 0; i < genSteps; i++ {
			in2[0] = cur
			in2[1] = cur
			eng.ForwardBatchAllArgMaxGPU(in2[:], pos, out2[:])
			refNovel2D[i] = out2[0]
			cur = out2[0]
			pos++
			eng.RollbackKV(pos)
			if tok.IsStopToken(cur) {
				refNovel2D = refNovel2D[:i+1]
				break
			}
		}
	}
	nRefN := len(refNovel2D)

	// Reference 2: Autonomous 8-token GPU burst decode speed baseline
	eng.ResetKV()
	firstNovelB := eng.Sampler.Sample(eng.Prefill(idsNovel, 0), greedy, nil)
	refNovelBurst := make([]int, genSteps)
	t0 := hires.NowNs()
	nBurstN, _ := eng.DecodeGreedyBurstGPU(firstNovelB, len(idsNovel), genSteps, tok.IsStopToken, refNovelBurst)
	baseNovelSec := float64(hires.NowNs()-t0) / 1e9

	// Mode A: LayerSkip Self-Speculative Decoding on NOVEL text (0 extra VRAM!)
	eng.ResetKV()
	firstLS := eng.Sampler.Sample(eng.Prefill(idsNovel, 0), greedy, nil)
	outLS := make([]int, genSteps)
	t1 := hires.NowNs()
	nLS, _, stLS := eng.DecodeSpeculativeLayerSkipGPU(firstLS, len(idsNovel), genSteps, tok.IsStopToken, outLS)
	lsSec := float64(hires.NowNs()-t1) / 1e9

	matchLS := 0
	firstDiffLS := -1
	for i := 0; i < nRefN && i < nLS; i++ {
		if refNovel2D[i] == outLS[i] {
			matchLS++
		} else if firstDiffLS < 0 {
			firstDiffLS = i
		}
	}
	t.Logf("LayerSkip (novel): %d/%d exact vs 2D-ref (firstDiff=%d) | %.1f tok/s (burst %.1f tok/s) | %.2f tok/target-pass | accept=%.1f%% (%d/%d) | bursts=%d",
		matchLS, nRefN, firstDiffLS, float64(nLS)/lsSec, float64(nBurstN)/baseNovelSec,
		stLS.TokensPerTargetPass(), stLS.AcceptRate()*100, stLS.DraftAccepted, stLS.DraftProposed, stLS.DraftBursts)
	if matchLS != nRefN || nLS != nRefN {
		t.Fatalf("LayerSkip exact parity failed: %d/%d (firstDiff=%d)", matchLS, nRefN, firstDiffLS)
	}

	// Mode B: Jacobi Parallel Fixed-Point Looping on REPEAT prompt!
	eng.ResetKV()
	firstRep := eng.Sampler.Sample(eng.Prefill(idsRepeat, 0), greedy, nil)
	refRep2D := make([]int, genSteps)
	{
		cur := firstRep
		pos := len(idsRepeat)
		var in2 [2]int
		var out2 [2]int
		for i := 0; i < genSteps; i++ {
			in2[0] = cur
			in2[1] = cur
			eng.ForwardBatchAllArgMaxGPU(in2[:], pos, out2[:])
			refRep2D[i] = out2[0]
			cur = out2[0]
			pos++
			eng.RollbackKV(pos)
			if tok.IsStopToken(cur) {
				refRep2D = refRep2D[:i+1]
				break
			}
		}
	}
	nRefR := len(refRep2D)

	eng.ResetKV()
	firstRepB := eng.Sampler.Sample(eng.Prefill(idsRepeat, 0), greedy, nil)
	refRepBurst := make([]int, genSteps)
	t2 := hires.NowNs()
	nBurstR, _ := eng.DecodeGreedyBurstGPU(firstRepB, len(idsRepeat), genSteps, tok.IsStopToken, refRepBurst)
	baseRepSec := float64(hires.NowNs()-t2) / 1e9

	eng.ResetKV()
	firstJac := eng.Sampler.Sample(eng.Prefill(idsRepeat, 0), greedy, nil)
	histJac := make([]int, len(idsRepeat)+1+genSteps)
	copy(histJac, idsRepeat)
	histJac[len(idsRepeat)] = firstJac
	outJac := make([]int, genSteps)
	t3 := hires.NowNs()
	nJac, _, stJac := eng.DecodeSpeculativeJacobiGPU(histJac, len(idsRepeat)+1, len(idsRepeat), genSteps, 8, tok.IsStopToken, outJac)
	jacSec := float64(hires.NowNs()-t3) / 1e9

	matchJac := 0
	for i := 0; i < nRefR && i < nJac; i++ {
		if refRep2D[i] == outJac[i] {
			matchJac++
		}
	}
	t.Logf("Jacobi (code repeat): %d/%d exact vs 2D-ref | %.1f tok/s (burst %.1f tok/s, %.2fx) | %.2f tok/pass | accept=%.1f%% | poolHits=%d jacobiHits=%d",
		matchJac, nRefR, float64(nJac)/jacSec, float64(nBurstR)/baseRepSec, (float64(nJac)/jacSec)/(float64(nBurstR)/baseRepSec),
		stJac.TokensPerTargetPass(), stJac.AcceptRate()*100, stJac.PoolHits, stJac.JacobiHits)
	if matchJac != nRefR || nJac != nRefR {
		t.Fatalf("Jacobi exact parity failed: %d/%d", matchJac, nRefR)
	}

	// Mode C: Hybrid (Prompt-Lookup + Jacobi Pool + LayerSkip Burst!)
	eng.ResetKV()
	firstHyb := eng.Sampler.Sample(eng.Prefill(idsRepeat, 0), greedy, nil)
	histHyb := make([]int, len(idsRepeat)+1+genSteps)
	copy(histHyb, idsRepeat)
	histHyb[len(idsRepeat)] = firstHyb
	outHyb := make([]int, genSteps)
	t4 := hires.NowNs()
	nHyb, _, stHyb := eng.DecodeSpeculativeHybridGPU(histHyb, len(idsRepeat)+1, len(idsRepeat), genSteps, 7, tok.IsStopToken, outHyb)
	hybSec := float64(hires.NowNs()-t4) / 1e9
	matchHyb := 0
	for i := 0; i < nRefR && i < nHyb; i++ {
		if refRep2D[i] == outHyb[i] {
			matchHyb++
		}
	}
	t.Logf("Hybrid (code repeat): %d/%d exact | %.1f tok/s (%.2fx) | %.2f tok/pass | poolHits=%d bursts=%d",
		matchHyb, nRefR, float64(nHyb)/hybSec, (float64(nHyb)/hybSec)/(float64(nBurstR)/baseRepSec),
		stHyb.TokensPerTargetPass(), stHyb.PoolHits, stHyb.DraftBursts)
	if matchHyb != nRefR || nHyb != nRefR {
		t.Fatalf("Hybrid exact parity failed: %d/%d", matchHyb, nRefR)
	}

	// Mode D: SuffixDecoding (Snowflake AI Research: Per-Request + Global Frequency Trie + Adaptive MAX_SPEC!)
	eng.ResetKV()
	firstSuf := eng.Sampler.Sample(eng.Prefill(idsRepeat, 0), greedy, nil)
	histSuf := make([]int, len(idsRepeat)+1+genSteps)
	copy(histSuf, idsRepeat)
	histSuf[len(idsRepeat)] = firstSuf
	outSuf := make([]int, genSteps)
	tSuf := hires.NowNs()
	nSuf, _, stSuf := eng.DecodeSpeculativeSuffixGPU(histSuf, len(idsRepeat)+1, len(idsRepeat), genSteps, 15, tok.IsStopToken, outSuf)
	sufSec := float64(hires.NowNs()-tSuf) / 1e9
	matchSuf := 0
	for i := 0; i < nRefR && i < nSuf; i++ {
		if refRep2D[i] == outSuf[i] {
			matchSuf++
		}
	}
	t.Logf("SuffixDecoding (code repeat): %d/%d exact | %.1f tok/s (%.2fx) | %.2f tok/pass | hits=%d",
		matchSuf, nRefR, float64(nSuf)/sufSec, (float64(nSuf)/sufSec)/(float64(nBurstR)/baseRepSec),
		stSuf.TokensPerTargetPass(), stSuf.PoolHits)
	if matchSuf != nRefR || nSuf != nRefR {
		t.Fatalf("SuffixDecoding exact parity failed: %d/%d", matchSuf, nRefR)
	}

	// Zero-allocation verification on ALL three looping decoders!
	outZ := make([]int, 16)
	histZ := make([]int, len(idsRepeat)+1+16)
	allocsJac := testing.AllocsPerRun(2, func() {
		eng.ResetKV()
		copy(histZ, idsRepeat)
		histZ[len(idsRepeat)] = firstRep
		eng.DecodeSpeculativeJacobiGPU(histZ, len(idsRepeat)+1, len(idsRepeat), 16, 8, nil, outZ)
	})
	allocsLS := testing.AllocsPerRun(2, func() {
		eng.ResetKV()
		eng.DecodeSpeculativeLayerSkipGPU(firstNovel, len(idsNovel), 16, nil, outZ)
	})
	allocsHyb := testing.AllocsPerRun(2, func() {
		eng.ResetKV()
		copy(histZ, idsRepeat)
		histZ[len(idsRepeat)] = firstRep
		eng.DecodeSpeculativeHybridGPU(histZ, len(idsRepeat)+1, len(idsRepeat), 16, 7, nil, outZ)
	})
	allocsSuf := testing.AllocsPerRun(2, func() {
		eng.ResetKV()
		copy(histZ, idsRepeat)
		histZ[len(idsRepeat)] = firstRep
		eng.DecodeSpeculativeSuffixGPU(histZ, len(idsRepeat)+1, len(idsRepeat), 16, 15, nil, outZ)
	})
	if allocsJac != 0 || allocsLS != 0 || allocsHyb != 0 || allocsSuf != 0 {
		t.Fatalf("expected 0 allocs/op, got jacobi=%.0f layerskip=%.0f hybrid=%.0f suffix=%.0f", allocsJac, allocsLS, allocsHyb, allocsSuf)
	}
	t.Logf("PASS: 0 allocs/op verified across Jacobi, LayerSkip, SuffixDecoding, and Hybrid decoders!")

	// Test 2: Recurrent-Depth / Looped-Block Speculation (LayerLoopPatch Repeats=2, DraftRepeats=1!)
	// Verify dedicated per-repeat KV slices yield exact parity between DecodeGreedyBurstGPU and DecodeSpeculativeLoopGPU!
	pLoop := patch.Default()
	pLoop.LayerLoop = patch.LayerLoopPatch{
		Enabled:      true,
		StartLayer:   10,
		EndLayer:     19,
		Repeats:      2,
		DraftRepeats: 1,
	}
	engLoop, err := gpuruntime.Load(gf, gpuruntime.Options{
		MaxSeqLen: 256,
		KVDType:   kvcache.DTypeQ8_0,
		Seed:      42,
		Patch:     pLoop,
	})
	if err != nil {
		t.Fatalf("load loop engine: %v", err)
	}
	defer engLoop.Close()

	engLoop.ResetKV()
	firstL1 := engLoop.Sampler.Sample(engLoop.Prefill(idsNovel, 0), greedy, nil)
	refLoop2D := make([]int, 24)
	{
		cur := firstL1
		pos := len(idsNovel)
		var in2 [2]int
		var out2 [2]int
		for i := 0; i < 24; i++ {
			in2[0] = cur
			in2[1] = cur
			engLoop.ForwardBatchAllArgMaxGPU(in2[:], pos, out2[:])
			refLoop2D[i] = out2[0]
			cur = out2[0]
			pos++
			engLoop.RollbackKV(pos)
			if tok.IsStopToken(cur) {
				refLoop2D = refLoop2D[:i+1]
				break
			}
		}
	}
	nLRef := len(refLoop2D)

	engLoop.ResetKV()
	firstLB := engLoop.Sampler.Sample(engLoop.Prefill(idsNovel, 0), greedy, nil)
	refLoopBurst := make([]int, 24)
	tL0 := hires.NowNs()
	nLBurst, _ := engLoop.DecodeGreedyBurstGPU(firstLB, len(idsNovel), 24, tok.IsStopToken, refLoopBurst)
	loopBaseSec := float64(hires.NowNs()-tL0) / 1e9

	engLoop.ResetKV()
	firstL2 := engLoop.Sampler.Sample(engLoop.Prefill(idsNovel, 0), greedy, nil)
	specLoop := make([]int, 24)
	tL1 := hires.NowNs()
	nLSpec, _, stLoop := engLoop.DecodeSpeculativeLoopGPU(firstL2, len(idsNovel), 24, tok.IsStopToken, specLoop)
	loopSpecSec := float64(hires.NowNs()-tL1) / 1e9

	matchLoop := 0
	for i := 0; i < nLRef && i < nLSpec; i++ {
		if refLoop2D[i] == specLoop[i] {
			matchLoop++
		}
	}
	t.Logf("Recurrent-Depth LoopSpec (layers [10..19] x2, draft x1): %d/%d exact vs 2D-ref | %.1f tok/s (burst %.1f tok/s, %.2fx) | %.2f tok/pass | accept=%.1f%%",
		matchLoop, nLRef, float64(nLSpec)/loopSpecSec, float64(nLBurst)/loopBaseSec,
		(float64(nLSpec)/loopSpecSec)/(float64(nLBurst)/loopBaseSec),
		stLoop.TokensPerTargetPass(), stLoop.AcceptRate()*100)
	if matchLoop != nLRef || nLSpec != nLRef {
		t.Fatalf("LoopSpec exact parity failed: %d/%d", matchLoop, nLRef)
	}
}
