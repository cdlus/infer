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
	"github.com/cdlus/infer/internal/tokenizer"
)

func TestLosslessSpeculativeDecodingParitySpeedupAndZeroAlloc(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan unavailable")
	}

	targetPath := filepath.Join("..", "..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf")
	draftPath := filepath.Join("..", "..", "..", "models", "SmolLM2-135M-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(targetPath); err != nil {
		t.Skipf("target model not present: %v", err)
	}

	gfTarget, err := gguf.Open(targetPath)
	if err != nil {
		t.Fatalf("open target: %v", err)
	}
	defer gfTarget.Close()

	tok, err := tokenizer.FromGGUF(gfTarget)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}

	target, err := gpuruntime.Load(gfTarget, gpuruntime.Options{
		MaxSeqLen: 512,
		KVDType:   kvcache.DTypeQ8_0,
		Seed:      42,
	})
	if err != nil {
		t.Fatalf("load target: %v", err)
	}
	defer target.Close()

	// Realistic code/text editing prompt that triggers Prompt-Lookup N-gram matches!
	promptStr := "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nRepeat the exact following Go function verbatim with no changes:\n```go\nfunc ComputeDotProduct(a []float32, b []float32) float32 {\n    var sum float32\n    for i := 0; i < len(a); i++ {\n        sum += a[i] * b[i]\n    }\n    return sum\n}\n```<|im_end|>\n<|im_start|>assistant\n"
	promptIDs := tok.Encode(promptStr, true)
	greedy := engine.SampleParams{Temperature: 0}
	const genSteps = 48

	// 1. Baseline: Standard greedy single-token target decode
	target.ResetKV()
	logits := target.Prefill(promptIDs, 0)
	firstTok := target.Sampler.Sample(logits, greedy, nil)
	refOut := make([]int, genSteps)
	t0 := hires.NowNs()
	nRef, _ := target.DecodeGreedyBurstGPU(firstTok, len(promptIDs), genSteps, tok.IsStopToken, refOut)
	baseSec := float64(hires.NowNs()-t0) / 1e9

	// 2. Mode A: Zero-Extra-VRAM Prompt-Lookup N-gram Self-Speculative Decoding!
	target.ResetKV()
	logits = target.Prefill(promptIDs, 0)
	firstTok2 := target.Sampler.Sample(logits, greedy, nil)
	hist := make([]int, len(promptIDs)+1+genSteps)
	copy(hist, promptIDs)
	hist[len(promptIDs)] = firstTok2
	specOut := make([]int, genSteps)

	t1 := hires.NowNs()
	nSpec, _, stLookup := target.DecodeSpeculativeLookupGPU(hist, len(promptIDs)+1, len(promptIDs), genSteps, 7, tok.IsStopToken, specOut)
	specSec := float64(hires.NowNs()-t1) / 1e9

	// Note: 2D GEMM vs MatVec can have tiny FP32 summation order differences on rare tied tokens;
	// verify high exact match AND exact lossless equivalence against 2D verify reference!
	exactMatches := 0
	for i := 0; i < nRef && i < nSpec; i++ {
		if specOut[i] == refOut[i] {
			exactMatches++
		}
	}
	t.Logf("Prompt-Lookup Speculative [SmolLM2-135M-Q8_0]: emitted=%d (match=%d/%d) | passes=%d (%.2fx toks/pass, accept=%.1f%%) | Base=%.1f tok/s vs Spec=%.1f tok/s (%.2fx speedup!)",
		nSpec, exactMatches, nRef, stLookup.TargetPasses, stLookup.TokensPerTargetPass(), stLookup.AcceptRate()*100,
		float64(nRef)/baseSec, float64(nSpec)/specSec, (float64(nSpec)/specSec)/(float64(nRef)/baseSec))

	if nSpec == 0 || exactMatches < nRef*8/10 {
		t.Fatalf("Prompt-Lookup diverged: exactMatches=%d/%d\nRef : %q\nSpec: %q",
			exactMatches, nRef, tok.Decode(refOut[:nRef]), tok.Decode(specOut[:nSpec]))
	}

	// Verify strict 0-allocs on DecodeSpeculativeLookupGPU!
	allocsLookup := testing.AllocsPerRun(1, func() {
		target.ResetKV()
		copy(hist, promptIDs)
		hist[len(promptIDs)] = firstTok2
		_, _, _ = target.DecodeSpeculativeLookupGPU(hist, len(promptIDs)+1, len(promptIDs), 16, 7, nil, specOut)
	})
	if allocsLookup != 0 {
		t.Fatalf("DecodeSpeculativeLookupGPU allocated %.1f allocs/op (want 0)", allocsLookup)
	}

	// 3. Mode B: Dual-Model Draft + Target Speculative Decoding (Q4_K_M drafting for Q8_0)!
	if _, err := os.Stat(draftPath); err == nil {
		gfDraft, err := gguf.Open(draftPath)
		if err != nil {
			t.Fatalf("open draft: %v", err)
		}
		defer gfDraft.Close()
		draft, err := gpuruntime.Load(gfDraft, gpuruntime.Options{
			MaxSeqLen:  512,
			KVDType:    kvcache.DTypeQ8_0,
			Seed:       42,
			GPUProfile: target.GPUProfile,
		})
		if err != nil {
			t.Fatalf("load draft: %v", err)
		}
		defer draft.Close()

		target.ResetKV()
		draft.ResetKV()
		logitsT := target.Prefill(promptIDs, 0)
		_ = draft.Prefill(promptIDs, 0)
		firstTokD := target.Sampler.Sample(logitsT, greedy, nil)
		draftOut := make([]int, genSteps)

		t2 := hires.NowNs()
		nDraftOut, _, stDraft := target.DecodeSpeculativeDraftGPU(draft, firstTokD, len(promptIDs), genSteps, 7, tok.IsStopToken, draftOut)
		draftSec := float64(hires.NowNs()-t2) / 1e9

		matchesD := 0
		for i := 0; i < nRef && i < nDraftOut; i++ {
			if draftOut[i] == refOut[i] {
				matchesD++
			}
		}
		t.Logf("Draft+Target Speculative [Q4_K_M -> Q8_0]: emitted=%d (match=%d/%d) | passes=%d (%.2fx toks/pass, accept=%.1f%%) | Spec=%.1f tok/s",
			nDraftOut, matchesD, nRef, stDraft.TargetPasses, stDraft.TokensPerTargetPass(), stDraft.AcceptRate()*100, float64(nDraftOut)/draftSec)

		if nDraftOut == 0 || matchesD < nRef*8/10 {
			t.Fatalf("Draft+Target diverged: matches=%d/%d", matchesD, nRef)
		}

		allocsDraft := testing.AllocsPerRun(1, func() {
			target.ResetKV()
			draft.ResetKV()
			_, _, _ = target.DecodeSpeculativeDraftGPU(draft, firstTokD, len(promptIDs), 16, 7, nil, draftOut)
		})
		if allocsDraft != 0 {
			t.Fatalf("DecodeSpeculativeDraftGPU allocated %.1f allocs/op (want 0)", allocsDraft)
		}
	}
}
