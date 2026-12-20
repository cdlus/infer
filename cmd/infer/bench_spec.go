package main

import (
	"fmt"
	"runtime"
	"strings"
	"time"

	"github.com/cdlus/infer/internal/backend"
	cudaruntime "github.com/cdlus/infer/internal/cuda/runtime"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	gpuruntime "github.com/cdlus/infer/internal/gpu/runtime"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/hybrid"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	npuruntime "github.com/cdlus/infer/internal/npu/runtime"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/tokenizer"
)

func runSpecBenchmark(gpuEng *gpuruntime.Engine, tok *tokenizer.Tokenizer, arch string) {
	userTask := "Repeat the exact following Go function verbatim with no changes:\n```go\nfunc ComputeDotProduct(a []float32, b []float32) float32 {\n    var sum float32\n    for i := 0; i < len(a); i++ {\n        sum += a[i] * b[i]\n    }\n    return sum\n}\n```"
	var fullPrompt string
	switch arch {
	case "gemma", "gemma2", "gemma3":
		fullPrompt = fmt.Sprintf("<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", userTask)
	default:
		fullPrompt = fmt.Sprintf("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", userTask)
	}
	promptIDs := tok.Encode(fullPrompt, true)
	greedy := engine.SampleParams{Temperature: 0}
	const genSteps = 64

	// Warmup
	gpuEng.ResetKV()
	_ = gpuEng.Prefill(promptIDs, 0)

	// 1. Baseline: Autonomous 8-tok GPU Burst Decode
	gpuEng.ResetKV()
	logits := gpuEng.Prefill(promptIDs, 0)
	firstTok := gpuEng.Sampler.Sample(logits, greedy, nil)
	refOut := make([]int, genSteps)
	t0 := hires.NowNs()
	nRef, _ := gpuEng.DecodeGreedyBurstGPU(firstTok, len(promptIDs), genSteps, tok.IsStopToken, refOut)
	baseSec := float64(hires.NowNs()-t0) / 1e9

	// 2. Lossless Single-Stream Prompt-Lookup Speculative Decode (0 allocs!)
	gpuEng.ResetKV()
	logits = gpuEng.Prefill(promptIDs, 0)
	firstTok2 := gpuEng.Sampler.Sample(logits, greedy, nil)
	hist := make([]int, len(promptIDs)+1+genSteps)
	copy(hist, promptIDs)
	hist[len(promptIDs)] = firstTok2
	specOut := make([]int, genSteps)

	runtime.GC()
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	t1 := hires.NowNs()
	nSpec, _, st := gpuEng.DecodeSpeculativeLookupGPU(hist, len(promptIDs)+1, len(promptIDs), genSteps, 15, tok.IsStopToken, specOut)
	specSec := float64(hires.NowNs()-t1) / 1e9
	runtime.ReadMemStats(&m1)

	baseTPS := float64(nRef) / baseSec
	specTPS := float64(nSpec) / specSec
	fmt.Printf("Speculative Decode Benchmark [GPU (%s)] (single stream, lossless Prompt-Lookup):\n", gpuEng.GPUProfile.DeviceName)
	fmt.Printf("  Baseline GPU Burst : %d toks in %.2f ms (%.1f tok/s)\n", nRef, baseSec*1000, baseTPS)
	fmt.Printf("  Speculative Lookup : %d toks in %.2f ms (%.1f tok/s | %.2fx speedup! | %.2f toks/pass, %.1f%% accept)\n",
		nSpec, specSec*1000, specTPS, specTPS/baseTPS, st.TokensPerTargetPass(), st.AcceptRate()*100)
	fmt.Printf("  Runtime Allocation Proof: Mallocs=%d | TotalAlloc=%d B | NumGC=%d\n",
		m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
}

func runSpecBenchmarkNPU(npuEng *npuruntime.Engine, tok *tokenizer.Tokenizer, arch string) {
	userTask := "Repeat the exact following Go function verbatim with no changes:\n```go\nfunc ComputeDotProduct(a []float32, b []float32) float32 {\n    var sum float32\n    for i := 0; i < len(a); i++ {\n        sum += a[i] * b[i]\n    }\n    return sum\n}\n```"
	var fullPrompt string
	switch arch {
	case "gemma", "gemma2", "gemma3":
		fullPrompt = fmt.Sprintf("<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", userTask)
	case "qwen3":
		fullPrompt = fmt.Sprintf("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", userTask)
	default:
		fullPrompt = fmt.Sprintf("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", userTask)
	}
	promptIDs := tok.Encode(fullPrompt, true)
	greedy := engine.SampleParams{Temperature: 0}
	const genSteps = 64

	if err := npuEng.PrepareVerify(); err != nil {
		fatal("NPU AR-8 verify setup failed: %v", err)
	}

	// Warmup both B=1 Split-KV and AR-8 Verify graphs
	npuEng.ResetKV()
	_ = npuEng.Prefill(promptIDs, 0)
	_ = npuEng.Forward(promptIDs[len(promptIDs)-1], len(promptIDs))

	// 1. Baseline: Autonomous B=1 Split-KV Decode on Hexagon NPU
	npuEng.ResetKV()
	logits := npuEng.Prefill(promptIDs, 0)
	firstTok := npuEng.Sampler.Sample(logits, greedy, nil)
	refOut := make([]int, genSteps)
	t0 := hires.NowNs()
	nRef, _ := npuEng.DecodeGreedyNPU(firstTok, len(promptIDs), genSteps, tok.IsStopToken, refOut)
	baseSec := float64(hires.NowNs()-t0) / 1e9

	// 2. Lossless Single-Stream Snowflake SuffixDecoding + Hexagon NPU AR-8 Verify (0 allocs!)
	npuEng.ResetKV()
	logits = npuEng.Prefill(promptIDs, 0)
	firstTok2 := npuEng.Sampler.Sample(logits, greedy, nil)
	hist := make([]int, len(promptIDs)+1+genSteps)
	copy(hist, promptIDs)
	hist[len(promptIDs)] = firstTok2
	specOut := make([]int, genSteps)

	runtime.GC()
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	t1 := hires.NowNs()
	nSpec, _, st := npuEng.DecodeSpeculativeSuffixNPU(hist, len(promptIDs)+1, len(promptIDs), genSteps, 7, tok.IsStopToken, specOut)
	specSec := float64(hires.NowNs()-t1) / 1e9
	runtime.ReadMemStats(&m1)

	prefixMatch := 0
	minN := nRef
	if nSpec < minN {
		minN = nSpec
	}
	for prefixMatch < minN && refOut[prefixMatch] == specOut[prefixMatch] {
		prefixMatch++
	}
	exact := nRef == nSpec && prefixMatch == nRef

	baseTPS := float64(nRef) / baseSec
	specTPS := float64(nSpec) / specSec
	fmt.Printf("Speculative Decode Benchmark [NPU (%s, AR-%d Split-KV)] (single stream, lossless SuffixDecoding):\n",
		npuEng.Session.PlatformInfo().ArchString(), npuEng.VerifyBatch)
	fmt.Printf("  Baseline NPU B=1   : %d toks in %.2f ms (%.1f tok/s)\n", nRef, baseSec*1000, baseTPS)
	fmt.Printf("  Speculative AR-%d   : %d toks in %.2f ms (%.1f tok/s | %.2fx speedup! | %.2f toks/pass, %.1f%% accept | exactMatch=%v [%d/%d])\n",
		npuEng.VerifyBatch, nSpec, specSec*1000, specTPS, specTPS/baseTPS, st.TokensPerTargetPass(), st.AcceptRate()*100, exact, prefixMatch, nRef)
	fmt.Printf("  Runtime Allocation Proof: Mallocs=%d | TotalAlloc=%d B | NumGC=%d\n",
		m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
}

func runSpecBenchmarkCPUOrHybrid(be backend.Backend, label string, tok *tokenizer.Tokenizer, arch string) {
	specBE, ok := be.(backend.SpeculativeBackend)
	if !ok {
		fatal("-spec-bench: backend %s does not implement SpeculativeBackend", label)
	}
	if he, ok := be.(*hybrid.Engine); ok {
		_ = he.PrepareSpeculative()
	} else if ce, ok := be.(*engine.Engine); ok {
		ce.EnsureSpeculator()
	}

	wrap := func(task string) string {
		switch arch {
		case "gemma", "gemma2", "gemma3":
			return fmt.Sprintf("<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", task)
		case "qwen3":
			return fmt.Sprintf("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", task)
		default:
			return fmt.Sprintf("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", task)
		}
	}
	workloads := []struct {
		name     string
		prompt   string
		genSteps int
	}{
		{
			name:     "CodeRepeat",
			prompt:   wrap("Repeat the exact following Go function verbatim with no changes:\n```go\nfunc ComputeDotProduct(a []float32, b []float32) float32 {\n    var sum float32\n    for i := 0; i < len(a); i++ {\n        sum += a[i] * b[i]\n    }\n    return sum\n}\n```"),
			genSteps: 64,
		},
		{
			name:     "CodeRefactor",
			prompt:   wrap("Refactor this Go struct and add a Reset() method:\n```go\ntype RingBuffer struct {\n    data []float32\n    head int\n    tail int\n    size int\n}\nfunc (r *RingBuffer) Len() int { return r.size }\n```"),
			genSteps: 128,
		},
		{
			name:     "ColdProse",
			prompt:   wrap("Explain in four clear sentences how CPU caches and branch prediction speed up programs."),
			genSteps: 96,
		},
	}

	greedy := engine.SampleParams{Temperature: 0}
	greedyBE, hasGreedy := be.(backend.GreedyBackend)
	fmt.Printf("Speculative Decode Benchmark [%s] (lossless SMMLA B=4/8 + SuffixDecoding + Token Recycling):\n", label)
	for _, w := range workloads {
		promptIDs := tok.Encode(w.prompt, true)
		be.ResetKV()
		_ = be.Prefill(promptIDs, 0)

		// 1. Baseline 1-tok decode
		be.ResetKV()
		first := be.GetSampler().Sample(be.Prefill(promptIDs, 0), greedy, nil)
		cur, pos := first, len(promptIDs)
		nRef := 0
		t0 := hires.NowNs()
		for nRef < w.genSteps {
			var nxt int
			if hasGreedy {
				nxt = greedyBE.ForwardGreedy(cur, pos)
			} else {
				nxt = be.GetSampler().Sample(be.Forward(cur, pos), greedy, nil)
			}
			nRef++
			cur = nxt
			pos++
			if tok.IsStopToken(nxt) {
				break
			}
		}
		baseSec := float64(hires.NowNs()-t0) / 1e9

		// 2. Cold Speculative SMMLA B=4/8 decode
		if ce, ok := be.(*engine.Engine); ok {
			ce.ResetGlobalSuffix()
		} else if he, ok := be.(*hybrid.Engine); ok && he.CPU != nil {
			he.CPU.ResetGlobalSuffix()
		}
		be.ResetKV()
		first2 := be.GetSampler().Sample(be.Prefill(promptIDs, 0), greedy, nil)
		hist := make([]int, len(promptIDs)+1+w.genSteps)
		copy(hist, promptIDs)
		hist[len(promptIDs)] = first2
		runtime.GC()
		var m0, m1 runtime.MemStats
		runtime.ReadMemStats(&m0)
		nSpec := 0
		t1 := hires.NowNs()
		_, _, st := specBE.DecodeSpeculativeStream(hist, len(promptIDs)+1, len(promptIDs), w.genSteps, 7, greedy, func(id int) bool {
			nSpec++
			return !tok.IsStopToken(id)
		})
		specSec := float64(hires.NowNs()-t1) / 1e9
		runtime.ReadMemStats(&m1)

		baseTPS := float64(nRef) / baseSec
		specTPS := float64(nSpec) / specSec
		fmt.Printf("  %-13s | Base=%5.1f tok/s | Spec=%5.1f tok/s (%.2fx) | %.2f tok/pass | verify=%2d/%3d | accept=%4.1f%% | alloc=%d B\n",
			w.name, baseTPS, specTPS, specTPS/baseTPS, st.TokensPerTargetPass(), st.VerifyPasses, st.TargetPasses, st.AcceptRate()*100, m1.TotalAlloc-m0.TotalAlloc)
	}
}

func runLoopSpecBenchmark(gpuEng *gpuruntime.Engine, tok *tokenizer.Tokenizer, arch string, skipFrac float64) {
	wrapPrompt := func(task string) string {
		switch arch {
		case "gemma", "gemma2", "gemma3":
			return fmt.Sprintf("<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", task)
		default:
			return fmt.Sprintf("<|im_start|>system\nYou are a concise assistant.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", task)
		}
	}
	codeIDs := tok.Encode(wrapPrompt("Repeat the exact following Go function verbatim with no changes:\n```go\nfunc ComputeDotProduct(a []float32, b []float32) float32 {\n    var sum float32\n    for i := 0; i < len(a); i++ {\n        sum += a[i] * b[i]\n    }\n    return sum\n}\n```"), true)
	novelIDs := tok.Encode(wrapPrompt("Explain in three clear sentences how GPU shared memory accelerates matrix multiplication."), true)
	greedy := engine.SampleParams{Temperature: 0}
	const genSteps = 64

	// Auto-calibrate Layer-Skip sensitivity on GPU
	tCal := hires.NowNs()
	lsPatch := gpuEng.CalibrateLayerSkip(novelIDs, skipFrac, 4)
	calMs := float64(hires.NowNs()-tCal) / 1e6
	fmt.Printf("Looping Speculative Benchmark [GPU (%s) | Patch=%s]\n", gpuEng.GPUProfile.DeviceName, gpuEng.Patch.Summary())
	if lsPatch.Enabled {
		fmt.Printf("  Auto-Calibrated Layer-Skip (%.1f ms): skip %d/%d layers %v (draftK=%d)\n",
			calMs, len(lsPatch.SkipLayers), gpuEng.NLayers, lsPatch.SkipLayers, lsPatch.DraftK)
	}

	benchSuite := func(label string, promptIDs []int, keepGlobal bool) {
		fmt.Printf("\n  --- Workload: %s (prompt=%d toks, gen=%d toks) ---\n", label, len(promptIDs), genSteps)
		gpuEng.ResetKV()
		_ = gpuEng.Prefill(promptIDs, 0)

		// 1. Autonomous Burst baseline
		gpuEng.ResetKV()
		first := gpuEng.Sampler.Sample(gpuEng.Prefill(promptIDs, 0), greedy, nil)
		out := make([]int, genSteps)
		t0 := hires.NowNs()
		nBase, _ := gpuEng.DecodeGreedyBurstGPU(first, len(promptIDs), genSteps, tok.IsStopToken, out)
		baseSec := float64(hires.NowNs()-t0) / 1e9
		baseTPS := float64(nBase) / baseSec
		fmt.Printf("    Baseline (8-tok GPU Burst) : %6.1f tok/s (1.00x) | emitted=%d\n", baseTPS, nBase)

		// 2. Prompt-Lookup
		gpuEng.ResetKV()
		first = gpuEng.Sampler.Sample(gpuEng.Prefill(promptIDs, 0), greedy, nil)
		hist := make([]int, len(promptIDs)+1+genSteps)
		copy(hist, promptIDs)
		hist[len(promptIDs)] = first
		runtime.GC()
		var m0, m1 runtime.MemStats
		runtime.ReadMemStats(&m0)
		t1 := hires.NowNs()
		nLk, _, stLk := gpuEng.DecodeSpeculativeLookupGPU(hist, len(promptIDs)+1, len(promptIDs), genSteps, 15, tok.IsStopToken, out)
		lkSec := float64(hires.NowNs()-t1) / 1e9
		runtime.ReadMemStats(&m1)
		fmt.Printf("    Prompt-Lookup N-Gram       : %6.1f tok/s (%.2fx) | %.2f tok/pass | accept=%.1f%% | alloc=%d B\n",
			float64(nLk)/lkSec, (float64(nLk)/lkSec)/baseTPS, stLk.TokensPerTargetPass(), stLk.AcceptRate()*100, m1.TotalAlloc-m0.TotalAlloc)

		// 2b. SuffixDecoding (Snowflake AI Research: Per-Request + Global Frequency Trie + Adaptive MAX_SPEC)
		if !keepGlobal {
			gpuEng.ResetGlobalSuffix()
		}
		gpuEng.ResetKV()
		first = gpuEng.Sampler.Sample(gpuEng.Prefill(promptIDs, 0), greedy, nil)
		copy(hist, promptIDs)
		hist[len(promptIDs)] = first
		runtime.GC()
		runtime.ReadMemStats(&m0)
		tSuf := hires.NowNs()
		nSuf, _, stSuf := gpuEng.DecodeSpeculativeSuffixGPU(hist, len(promptIDs)+1, len(promptIDs), genSteps, 15, tok.IsStopToken, out)
		sufSec := float64(hires.NowNs()-tSuf) / 1e9
		runtime.ReadMemStats(&m1)
		fmt.Printf("    SuffixDecoding (Trie+Freq) : %6.1f tok/s (%.2fx) | %.2f tok/pass | accept=%.1f%% | hits=%d | alloc=%d B\n",
			float64(nSuf)/sufSec, (float64(nSuf)/sufSec)/baseTPS, stSuf.TokensPerTargetPass(), stSuf.AcceptRate()*100, stSuf.PoolHits, m1.TotalAlloc-m0.TotalAlloc)

		// 3. Lookahead / Jacobi Parallel Fixed-Point Looping
		gpuEng.ResetKV()
		first = gpuEng.Sampler.Sample(gpuEng.Prefill(promptIDs, 0), greedy, nil)
		copy(hist, promptIDs)
		hist[len(promptIDs)] = first
		runtime.GC()
		runtime.ReadMemStats(&m0)
		t2 := hires.NowNs()
		nJac, _, stJac := gpuEng.DecodeSpeculativeJacobiGPU(hist, len(promptIDs)+1, len(promptIDs), genSteps, 8, tok.IsStopToken, out)
		jacSec := float64(hires.NowNs()-t2) / 1e9
		runtime.ReadMemStats(&m1)
		fmt.Printf("    Jacobi Parallel Looping    : %6.1f tok/s (%.2fx) | %.2f tok/pass | accept=%.1f%% | poolHits=%d jacHits=%d | alloc=%d B\n",
			float64(nJac)/jacSec, (float64(nJac)/jacSec)/baseTPS, stJac.TokensPerTargetPass(), stJac.AcceptRate()*100, stJac.PoolHits, stJac.JacobiHits, m1.TotalAlloc-m0.TotalAlloc)

		// 4. LayerSkip Self-Speculation
		if lsPatch.Enabled {
			gpuEng.ResetKV()
			first = gpuEng.Sampler.Sample(gpuEng.Prefill(promptIDs, 0), greedy, nil)
			runtime.GC()
			runtime.ReadMemStats(&m0)
			t3 := hires.NowNs()
			nLS, _, stLS := gpuEng.DecodeSpeculativeLayerSkipGPU(first, len(promptIDs), genSteps, tok.IsStopToken, out)
			lsSec := float64(hires.NowNs()-t3) / 1e9
			runtime.ReadMemStats(&m1)
			fmt.Printf("    LayerSkip Self-Spec (0 VRAM): %6.1f tok/s (%.2fx) | %.2f tok/pass | accept=%.1f%% | bursts=%d | alloc=%d B\n",
				float64(nLS)/lsSec, (float64(nLS)/lsSec)/baseTPS, stLS.TokensPerTargetPass(), stLS.AcceptRate()*100, stLS.DraftBursts, m1.TotalAlloc-m0.TotalAlloc)
		}

		// 5. Hybrid (SuffixDecoding + Jacobi Pool + LayerSkip)
		if !keepGlobal {
			gpuEng.ResetGlobalSuffix()
		}
		gpuEng.ResetKV()
		first = gpuEng.Sampler.Sample(gpuEng.Prefill(promptIDs, 0), greedy, nil)
		copy(hist, promptIDs)
		hist[len(promptIDs)] = first
		runtime.GC()
		runtime.ReadMemStats(&m0)
		t4 := hires.NowNs()
		nHyb, _, stHyb := gpuEng.DecodeSpeculativeHybridGPU(hist, len(promptIDs)+1, len(promptIDs), genSteps, 12, tok.IsStopToken, out)
		hybSec := float64(hires.NowNs()-t4) / 1e9
		runtime.ReadMemStats(&m1)
		fmt.Printf("    Hybrid (Suffix+Jacobi+Skip): %6.1f tok/s (%.2fx) | %.2f tok/pass | accept=%.1f%% | pool=%d bursts=%d | alloc=%d B\n",
			float64(nHyb)/hybSec, (float64(nHyb)/hybSec)/baseTPS, stHyb.TokensPerTargetPass(), stHyb.AcceptRate()*100, stHyb.PoolHits, stHyb.DraftBursts, m1.TotalAlloc-m0.TotalAlloc)
	}

	gpuEng.ResetGlobalSuffix()
	benchSuite("Code / Editing (Cold Start, Repeated N-grams)", codeIDs, false)
	benchSuite("Multi-Turn Agent Repeat (Warm Global Suffix Memory!)", codeIDs, true)
	benchSuite("Novel Prose (Cold Start, Zero Prompt Overlap)", novelIDs, false)
}

func runHybridBenchmark(hybEng *hybrid.Engine, tok *tokenizer.Tokenizer, arch, draftModelPath string, genSteps int, kvDType kvcache.DType, kvSink int, seed uint64) {
	if genSteps <= 0 || genSteps > 256 {
		genSteps = 96
	}
	const promptLen = 256
	if promptLen+genSteps+8 > hybEng.GetMaxSeqLen() {
		fatal("-hybrid-bench requires -max-seq >= %d", promptLen+genSteps+8)
	}

	var basePrompt string
	switch arch {
	case "gemma", "gemma2", "gemma3":
		basePrompt = "<start_of_turn>user\nConsider a unified memory SoC where a 12-core ARM64 CPU and a mobile GPU share LPDDR5X memory. Explain in clear technical detail why prefill is compute-bound on the GPU while single-token decode for small cache-resident models can be faster on the CPU, and how zero-allocation KV cache handoff combines the best of both worlds. Also discuss cache hierarchy, memory bandwidth, matrix tiling, SIMD dot products, and command submission overhead.<end_of_turn>\n<start_of_turn>model\n"
	default:
		basePrompt = "<|im_start|>system\nYou are a helpful systems programmer specializing in low-level Go and GPU architecture.<|im_end|>\n<|im_start|>user\nConsider a unified memory SoC where a 12-core ARM64 CPU and a mobile GPU share LPDDR5X memory. Explain in clear technical detail why prefill is compute-bound on the GPU while single-token decode for small cache-resident models can be faster on the CPU, and how zero-allocation KV cache handoff combines the best of both worlds. Also discuss cache hierarchy, memory bandwidth, matrix tiling, SIMD dot products, and command submission overhead.<|im_end|>\n<|im_start|>assistant\n"
	}
	promptIDs := tok.Encode(basePrompt, true)
	for len(promptIDs) < promptLen {
		need := promptLen - len(promptIDs)
		if need > len(promptIDs) {
			need = len(promptIDs)
		}
		promptIDs = append(promptIDs, promptIDs[:need]...)
	}
	promptIDs = promptIDs[:promptLen]
	greedy := engine.SampleParams{Temperature: 0}

	fmt.Printf("=== Heterogeneous CPU + GPU + NPU Hybrid Benchmark (%d prompt + %d decode tokens, KV=%s) ===\n",
		promptLen, genSteps, kvDType)
	fmt.Printf("  Auto-Route Profile: %s\n", hybEng.Profile.Summary())

	gpuOut := make([]int, genSteps)
	cpuOut := make([]int, genSteps)
	npuOut := make([]int, genSteps)
	hybOut := make([]int, genSteps)

	// 1. CPU-Only End-to-End
	hybEng.CPU.ResetKV()
	t0 := hires.NowNs()
	cLog := hybEng.CPU.Prefill(promptIDs, 0)
	cFirst := hybEng.CPU.Sampler.Sample(cLog, greedy, nil)
	tp := hires.NowNs()
	cTok := cFirst
	for i := 0; i < genSteps; i++ {
		cTok = hybEng.CPU.ForwardGreedy(cTok, promptLen+i)
		cpuOut[i] = cTok
	}
	t1 := hires.NowNs()
	cPrefMs, cDecMs, cTotMs := float64(tp-t0)/1e6, float64(t1-tp)/1e6, float64(t1-t0)/1e6

	// 2. GPU-Only End-to-End (when GPU available)
	var gPrefMs, gDecMs, gTotMs float64
	if hybEng.GPU != nil {
		hybEng.GPU.ResetKV()
		t0 = hires.NowNs()
		gLog := hybEng.GPU.Prefill(promptIDs, 0)
		gFirst := hybEng.GPU.Sampler.Sample(gLog, greedy, nil)
		tp = hires.NowNs()
		hybEng.GPU.DecodeGreedyBurstGPU(gFirst, promptLen, genSteps, nil, gpuOut)
		t1 = hires.NowNs()
		gPrefMs, gDecMs, gTotMs = float64(tp-t0)/1e6, float64(t1-tp)/1e6, float64(t1-t0)/1e6
	}

	// 3. NPU-Only End-to-End (when NPU with decode graph available)
	var nPrefMs, nDecMs, nTotMs float64
	if hybEng.NPU != nil && !hybEng.NPU.PrefillOnly {
		// Wake Hexagon HMX clocks after ~1s idle during CPU/GPU trials (matches warm CPU/GPU state)
		hybEng.NPU.ResetKV()
		_ = hybEng.NPU.Forward(promptIDs[0], 0)
		hybEng.NPU.ResetKV()
		t0 = hires.NowNs()
		nLog := hybEng.NPU.Prefill(promptIDs, 0)
		nFirst := hybEng.NPU.Sampler.Sample(nLog, greedy, nil)
		tp = hires.NowNs()
		nTok := nFirst
		for i := 0; i < genSteps; i++ {
			nl := hybEng.NPU.Forward(nTok, promptLen+i)
			nTok = hybEng.NPU.Sampler.Sample(nl, greedy, nil)
			npuOut[i] = nTok
		}
		t1 = hires.NowNs()
		nPrefMs, nDecMs, nTotMs = float64(tp-t0)/1e6, float64(t1-tp)/1e6, float64(t1-t0)/1e6
	}

	// 4. Disaggregated Hybrid (GPU Prefill -> CPU Decode) if GPU available
	var hGPUPrefMs, hGPUDecMs, hGPUTotMs float64
	if hybEng.GPU != nil {
		hybEng.GPU.ResetKV()
		hybEng.CPU.ResetKV()
		t0 = hires.NowNs()
		lg := hybEng.GPU.Prefill(promptIDs, 0)
		_ = hybEng.GPU.ExportStateToCPU(hybEng.CPU, 0, promptLen)
		first := hybEng.CPU.Sampler.Sample(lg, greedy, nil)
		tp = hires.NowNs()
		ct := first
		for i := 0; i < genSteps; i++ {
			ct = hybEng.CPU.ForwardGreedy(ct, promptLen+i)
		}
		t1 = hires.NowNs()
		hGPUPrefMs, hGPUDecMs, hGPUTotMs = float64(tp-t0)/1e6, float64(t1-tp)/1e6, float64(t1-t0)/1e6
	}

	// 5. Disaggregated Hybrid (NPU Prefill -> 0-alloc KV Handoff -> CPU Decode) if NPU available!
	var hNPUPrefMs, hNPUDecMs, hNPUTotMs float64
	if hybEng.NPU != nil {
		hybEng.NPU.ResetKV()
		hybEng.CPU.ResetKV()
		t0 = hires.NowNs()
		lg := hybEng.NPU.Prefill(promptIDs, 0)
		_ = hybEng.NPU.ExportStateToCPU(hybEng.CPU, 0, promptLen)
		first := hybEng.CPU.Sampler.Sample(lg, greedy, nil)
		tp = hires.NowNs()
		ct := first
		for i := 0; i < genSteps; i++ {
			ct = hybEng.CPU.ForwardGreedy(ct, promptLen+i)
		}
		t1 = hires.NowNs()
		hNPUPrefMs, hNPUDecMs, hNPUTotMs = float64(tp-t0)/1e6, float64(t1-tp)/1e6, float64(t1-t0)/1e6
	}

	// 6. Active Auto-Routed Hybrid End-to-End + 0-alloc proof!
	hybEng.ResetKV()
	time.Sleep(35 * time.Millisecond)
	runtime.GC()
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	t0 = hires.NowNs()
	hLog := hybEng.Prefill(promptIDs, 0)
	hFirst := hybEng.GetSampler().Sample(hLog, greedy, nil)
	tp = hires.NowNs()
	hybEng.DecodeGreedy(hFirst, promptLen, genSteps, nil, hybOut)
	t1 = hires.NowNs()
	runtime.ReadMemStats(&m1)
	hPrefMs, hDecMs, hTotMs := float64(tp-t0)/1e6, float64(t1-tp)/1e6, float64(t1-t0)/1e6

	matchGPU, matchCPU := 0, 0
	for i := 0; i < genSteps; i++ {
		if hybEng.GPU != nil && hybOut[i] == gpuOut[i] {
			matchGPU++
		}
		if hybOut[i] == cpuOut[i] {
			matchCPU++
		}
	}

	fmt.Printf("  CPU-Only        : Prefill=%6.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms\n",
		cPrefMs, float64(promptLen)/(cPrefMs/1000.0), cDecMs, float64(genSteps)/(cDecMs/1000.0), cTotMs)
	if hybEng.GPU != nil {
		fmt.Printf("  GPU-Only        : Prefill=%6.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms\n",
			gPrefMs, float64(promptLen)/(gPrefMs/1000.0), gDecMs, float64(genSteps)/(gDecMs/1000.0), gTotMs)
	}
	if hybEng.NPU != nil && !hybEng.NPU.PrefillOnly {
		fmt.Printf("  NPU-Only        : Prefill=%6.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms\n",
			nPrefMs, float64(promptLen)/(nPrefMs/1000.0), nDecMs, float64(genSteps)/(nDecMs/1000.0), nTotMs)
	}
	if hybEng.GPU != nil {
		fmt.Printf("  HYBRID GPU->CPU : Prefill=%6.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms (%.2fx vs CPU, %.2fx vs GPU)\n",
			hGPUPrefMs, float64(promptLen)/(hGPUPrefMs/1000.0), hGPUDecMs, float64(genSteps)/(hGPUDecMs/1000.0),
			hGPUTotMs, cTotMs/hGPUTotMs, gTotMs/hGPUTotMs)
	}
	if hybEng.NPU != nil {
		vsGPU := ""
		if gTotMs > 0 {
			vsGPU = fmt.Sprintf(", %.2fx vs GPU", gTotMs/hNPUTotMs)
		}
		fmt.Printf("  HYBRID NPU->CPU : Prefill=%6.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms (%.2fx vs CPU%s!)\n",
			hNPUPrefMs, float64(promptLen)/(hNPUPrefMs/1000.0), hNPUDecMs, float64(genSteps)/(hNPUDecMs/1000.0),
			hNPUTotMs, cTotMs/hNPUTotMs, vsGPU)
	}
	fmt.Printf("  HYBRID AUTO     : Prefill=%6.1f ms (%6.1f tok/s, %s) | Decode=%6.1f ms (%5.1f tok/s, %s) | Total=%6.1f ms\n",
		hPrefMs, float64(promptLen)/(hPrefMs/1000.0), strings.ToUpper(hybEng.Profile.PrefillDevice),
		hDecMs, float64(genSteps)/(hDecMs/1000.0), strings.ToUpper(hybEng.Profile.DecodeDevice), hTotMs)
	fmt.Printf("  Parity & Alloc  : matchVsCPU=%d/%d | matchVsGPU=%d/%d | Mallocs=%d | TotalAlloc=%d B | NumGC=%d\n",
		matchCPU, genSteps, matchGPU, genSteps, m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
	_ = npuOut

	// 4. Optional True Concurrent Pipelined CPU-Draft || GPU-Verify Speculative Benchmark!
	if draftModelPath != "" && hybEng.GPU != nil {
		dgf, err := gguf.Open(draftModelPath)
		if err != nil {
			fatal("open draft model %s: %v", draftModelPath, err)
		}
		defer dgf.Close()
		dThreads := runtime.NumCPU() - 2
		if dThreads < 2 {
			dThreads = 2
		}
		dPool := pool.New(dThreads)
		defer dPool.Close()
		dhw := hwprobe.Probe(dPool, hwprobe.Options{Quick: true, MaxThreads: dThreads})
		dmp := modelprobe.Analyze(dgf, dhw, dPool, modelprobe.Options{Quick: true})
		dPlan, err := planner.Compile(dgf, dhw, dmp, hybEng.GetMaxSeqLen())
		if err != nil {
			fatal("compile CPU draft plan: %v", err)
		}
		draftCPU, err := engine.NewWithOptions(dPlan, dPool, engine.Options{
			Seed:       seed,
			KVDType:    kvDType,
			SinkTokens: kvSink,
		})
		if err != nil {
			fatal("init CPU draft engine: %v", err)
		}

		ps := hybrid.NewPipelinedSpeculator(hybEng.GPU, draftCPU)
		defer ps.Close()

		specPrompt := tok.Encode("<|im_start|>system\nYou are a helpful computer science tutor.<|im_end|>\n<|im_start|>user\nExplain clearly in four sentences how virtual memory, page tables, and the TLB work together on modern CPUs.<|im_end|>\n<|im_start|>assistant\n", true)
		const specSteps = 64

		// Reference exact 2D verify stream
		hybEng.GPU.ResetKV()
		refFirst := hybEng.GPU.Sampler.Sample(hybEng.GPU.Prefill(specPrompt, 0), greedy, nil)
		refOut := make([]int, specSteps)
		{
			cur := refFirst
			pos := len(specPrompt)
			var in2, out2 [2]int
			for i := 0; i < specSteps; i++ {
				in2[0], in2[1] = cur, cur
				hybEng.GPU.ForwardBatchAllArgMaxGPU(in2[:], pos, out2[:])
				refOut[i] = out2[0]
				cur = out2[0]
				pos++
				hybEng.GPU.RollbackKV(pos)
			}
		}

		// GPU-only Target baseline
		hybEng.GPU.ResetKV()
		fG := hybEng.GPU.Sampler.Sample(hybEng.GPU.Prefill(specPrompt, 0), greedy, nil)
		tmpOut := make([]int, specSteps)
		tBG0 := hires.NowNs()
		nBG, _ := hybEng.GPU.DecodeGreedyBurstGPU(fG, len(specPrompt), specSteps, nil, tmpOut)
		gpuTPS := float64(nBG) / (float64(hires.NowNs()-tBG0) / 1e9)

		// CPU-only Target baseline
		hybEng.CPU.ResetKV()
		fC := hybEng.CPU.Sampler.Sample(hybEng.CPU.Prefill(specPrompt, 0), greedy, nil)
		tBC0 := hires.NowNs()
		ct := fC
		for i := 0; i < specSteps; i++ {
			ct = hybEng.CPU.ForwardGreedy(ct, len(specPrompt)+i)
		}
		cpuTPS := float64(specSteps) / (float64(hires.NowNs()-tBC0) / 1e9)

		// Pipelined CPU-Draft || GPU-Verify (warmup + timed 0-alloc proof!)
		_ = ps.PrefillBoth(specPrompt)
		fP := hybEng.GPU.Sampler.Sample(ps.PrefillBoth(specPrompt), greedy, nil)
		pipeOut := make([]int, specSteps)
		runtime.GC()
		runtime.ReadMemStats(&m0)
		tP0 := hires.NowNs()
		nPipe, _, pStats := ps.DecodePipelined(fP, len(specPrompt), specSteps, 0, nil, pipeOut)
		pipeTPS := float64(nPipe) / (float64(hires.NowNs()-tP0) / 1e9)
		runtime.ReadMemStats(&m1)

		exact := 0
		for i := 0; i < specSteps && i < nPipe; i++ {
			if refOut[i] == pipeOut[i] {
				exact++
			}
		}
		fmt.Printf("\n=== Concurrent Pipelined CPU-Draft (%dT) || GPU-Verify Target (%d novel toks) ===\n", dThreads, specSteps)
		fmt.Printf("  GPU-Only Target        : %6.1f tok/s (1.00x)\n", gpuTPS)
		fmt.Printf("  CPU-Only Target        : %6.1f tok/s (%.2fx vs GPU)\n", cpuTPS, cpuTPS/gpuTPS)
		fmt.Printf("  HYBRID PIPELINED (auto): %6.1f tok/s (%.2fx vs GPU, %.2fx vs CPU) | exact=%d/%d | %.2f tok/pass | accept=%.1f%% | pipeHits=%d/%d\n",
			pipeTPS, pipeTPS/gpuTPS, pipeTPS/cpuTPS, exact, specSteps,
			pStats.TokensPerTargetPass(), pStats.AcceptRate()*100, pStats.PipelineHits, pStats.PipelineHits+pStats.PipelineMisses)
		fmt.Printf("  Runtime Allocation Proof: Mallocs=%d | TotalAlloc=%d B | NumGC=%d\n",
			m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
	}
}

func runSpecBenchmarkCUDA(target *cudaruntime.Engine, draftPath string, tok *tokenizer.Tokenizer, arch string, maxToks int, kvDType kvcache.DType, seed uint64) {
	if maxToks <= 0 {
		maxToks = 128
	}
	wrap := func(task string, directNoThink bool) string {
		switch arch {
		case "gemma", "gemma2", "gemma3":
			return fmt.Sprintf("<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n", task)
		case "qwen3":
			if directNoThink {
				return fmt.Sprintf("<|im_start|>system\nYou are a concise, expert systems engineer.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", task)
			}
			return fmt.Sprintf("<|im_start|>system\nYou are a concise, expert systems engineer.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", task)
		default:
			return fmt.Sprintf("<|im_start|>system\nYou are a concise, expert systems engineer.<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", task)
		}
	}

	type specWorkload struct {
		name      string
		promptIDs []int
	}
	workloads := []specWorkload{
		{
			name:      "CodeRepeat",
			promptIDs: tok.Encode(wrap("Repeat the exact following Go function verbatim with no changes:\n```go\nfunc ComputeDotProduct(a []float32, b []float32) float32 {\n    var sum float32\n    for i := 0; i < len(a); i++ {\n        sum += a[i] * b[i]\n    }\n    return sum\n}\n```", true), true),
		},
		{
			name:      "DirectTech",
			promptIDs: tok.Encode(wrap("Write a clear, detailed technical explanation of how modern GPU Tensor Cores, warp scheduling, and L2 cache hierarchies accelerate matrix multiplication during LLM inference, including a short Python pseudocode example.", true), true),
		},
		{
			name:      "Reasoning",
			promptIDs: tok.Encode(wrap("Write a clear, detailed technical explanation of how modern GPU Tensor Cores, warp scheduling, and L2 cache hierarchies accelerate matrix multiplication during LLM inference, including a short Python pseudocode example.", false), true),
		},
	}

	// Measure single VerifyBatchGreedy(B) latency across B=2..12 (CUDA-Graphed!)
	{
		p0 := workloads[1].promptIDs
		target.ResetKV()
		tl := target.Prefill(p0, 0)
		ft := argmaxF32(tl)
		var vIn, vOut [cudaruntime.MaxSpecVerify]int
		for i := range vIn {
			vIn[i] = ft
		}
		fmt.Printf("=== CUDA-Graphed Target VerifyBatchGreedy Latency (prompt=%d toks) ===\n", len(p0))
		for _, bsz := range []int{2, 4, 5, 6, 8, 12} {
			target.ResetKV()
			_ = target.Prefill(p0, 0)
			target.VerifyBatchGreedy(vIn[:bsz], len(p0), vOut[:bsz]) // warmup + capture graph
			target.TruncateKV(len(p0))
			tV0 := time.Now()
			const vReps = 8
			for r := 0; r < vReps; r++ {
				target.VerifyBatchGreedy(vIn[:bsz], len(p0), vOut[:bsz])
				target.TruncateKV(len(p0))
			}
			vMs := float64(time.Since(tV0).Nanoseconds()) / 1e6 / vReps
			fmt.Printf("  Target VerifyBatch(B=%2d)   : %6.2f ms (%.2f ms/tok amortized)\n", bsz, vMs, vMs/float64(bsz))
		}
	}

	// Optional Dual-Model Draft Loader
	var draft *cudaruntime.Engine
	if draftPath != "" {
		dgf, err := gguf.Open(draftPath)
		if err != nil {
			fatal("open CUDA draft model %s: %v", draftPath, err)
		}
		defer dgf.Close()
		tDL := time.Now()
		draft, err = cudaruntime.Load(dgf, cudaruntime.Options{
			MaxSeqLen: target.GetMaxSeqLen(),
			KVDType:   kvDType,
			Seed:      seed,
		})
		if err != nil {
			fatal("load CUDA draft engine: %v", err)
		}
		defer draft.Close()
		fmt.Printf("\n  Draft Loaded (%dms): %s\n", time.Since(tDL).Milliseconds(), draft.Summary())

		p0 := workloads[1].promptIDs
		draft.ResetKV()
		_ = draft.Prefill(p0, 0)
		_ = draft.ForwardGreedy(p0[len(p0)-1], len(p0))
		draft.ResetKV()
		_ = draft.Prefill(p0, 0)
		tD0 := time.Now()
		dcur := p0[len(p0)-1]
		for i := 1; i < maxToks; i++ {
			dcur = draft.ForwardGreedy(dcur, len(p0)+i-1)
		}
		draftTPS := float64(maxToks-1) / time.Since(tD0).Seconds()
		fmt.Printf("  Draft Alone (Full Vocab)   : %7.2f tok/s (%.2f ms/tok)\n", draftTPS, 1000.0/draftTPS)
		if draft.Spec.VocabSize >= 65536 {
			draft.SetDraftVocabTrim(32768)
			draft.ResetKV()
			_ = draft.Prefill(p0, 0)
			_ = draft.ForwardGreedy(p0[len(p0)-1], len(p0))
			draft.ResetKV()
			_ = draft.Prefill(p0, 0)
			tDV := time.Now()
			dcur = p0[len(p0)-1]
			for i := 1; i < maxToks; i++ {
				dcur = draft.ForwardGreedy(dcur, len(p0)+i-1)
			}
			vTrimTPS := float64(maxToks-1) / time.Since(tDV).Seconds()
			fmt.Printf("  Draft Alone (VocabTrim 32K): %7.2f tok/s (%.2f ms/tok | %.2fx vs Full)\n", vTrimTPS, 1000.0/vTrimTPS, vTrimTPS/draftTPS)
			draft.SetDraftVocabTrim(0)
		}
	}

	countExact := func(a, b []int) (int, int) {
		m, firstDiff := 0, -1
		for i := 0; i < len(a) && i < len(b); i++ {
			if a[i] == b[i] {
				m++
			} else if firstDiff < 0 {
				firstDiff = i
			}
		}
		return m, firstDiff
	}

	for _, wl := range workloads {
		promptIDs := wl.promptIDs
		fmt.Printf("\n=== Workload [%s] (prompt=%d toks, gen=%d toks) ===\n", wl.name, len(promptIDs), maxToks)

		// 1. Baseline B=1 (CUDA Graphs)
		target.ResetKV()
		tLogits := target.Prefill(promptIDs, 0)
		firstTok := argmaxF32(tLogits)
		_ = target.ForwardGreedy(firstTok, len(promptIDs))

		baseOut := make([]int, maxToks)
		target.ResetKV()
		tLogits = target.Prefill(promptIDs, 0)
		firstTok = argmaxF32(tLogits)
		baseOut[0] = firstTok
		t0 := time.Now()
		cur := firstTok
		for i := 1; i < maxToks; i++ {
			cur = target.ForwardGreedy(cur, len(promptIDs)+i-1)
			baseOut[i] = cur
		}
		baseDur := time.Since(t0)
		baseTPS := float64(maxToks-1) / baseDur.Seconds()
		fmt.Printf("  Baseline B=1 (CUDA Graphs) : %7.2f tok/s (%6.2f ms, %.2f ms/tok)\n",
			baseTPS, float64(baseDur.Nanoseconds())/1e6, float64(baseDur.Nanoseconds())/1e6/float64(maxToks-1))

		// 2. Exact Verifier Reference (B=1 VerifyBatchGreedy for 100% lossless bit-exact proof!)
		verifierRef := make([]int, maxToks)
		target.ResetKV()
		tl := target.Prefill(promptIDs, 0)
		ft := argmaxF32(tl)
		verifierRef[0] = ft
		var v1In, v1Out [1]int
		tEx := time.Now()
		ec := ft
		for i := 1; i < maxToks; i++ {
			v1In[0] = ec
			if target.IsTEAL() {
				target.VerifyBatchGreedy(v1In[:], len(promptIDs)+i-1, v1Out[:])
				ec = v1Out[0]
			} else {
				// Use 2-token dummy verify or ForwardGreedyExact; for lossless ref under W4A8 verify, use ForwardBatchMultiSeqVerifyGreedy(B=1,K=1)
				target.ForwardBatchMultiSeqVerifyGreedy(v1In[:], []int{len(promptIDs) + i - 1}, []int{len(promptIDs) + i}, 1, 1, target.GetMaxSeqLen(), v1Out[:])
				ec = v1Out[0]
			}
			verifierRef[i] = ec
		}
		exDur := time.Since(tEx)
		exTPS := float64(maxToks-1) / exDur.Seconds()
		fmt.Printf("  Exact Verifier Ref (B=1)   : %7.2f tok/s (%6.2f ms, %.2f ms/tok)\n",
			exTPS, float64(exDur.Nanoseconds())/1e6, float64(exDur.Nanoseconds())/1e6/float64(maxToks-1))

		specBuf := make([]int, maxToks)
		var m0, m1 runtime.MemStats

		if draftPath == "" && target.IsTEAL() {
			// SparseSpec (MLSys 2026): 100% Lossless TEAL-Draft -> Exact-Verify!
			for _, cfg := range []struct {
				label string
				k     int
				suf   bool
			}{
				{"SparseSpec Pure (K=3)", 3, false},
				{"SparseSpec Pure (K=4)", 4, false},
				{"SparseSpec+Suf+Adapt(K=3)", 3, true},
				{"SparseSpec+Suf+Adapt(K=4)", 4, true},
			} {
				_, _ = cudaruntime.SpeculativeDecodeSparseSelfGreedy(target, promptIDs, maxToks, cfg.k, cfg.suf, nil, specBuf)
				target.ResetKV()
				tl = target.Prefill(promptIDs, 0)
				ft = argmaxF32(tl)
				specBuf = specBuf[:0]
				specBuf = append(specBuf, ft)

				runtime.GC()
				runtime.ReadMemStats(&m0)
				specOut, st := cudaruntime.SpeculativeDecodeSparseSelfContinue(target, promptIDs, len(promptIDs), ft, maxToks, cfg.k, cfg.suf, nil, specBuf)
				runtime.ReadMemStats(&m1)

				mV, fdV := countExact(verifierRef, specOut)
				fmt.Printf("  %-26s : %7.2f tok/s (%.2fx vs Ex) | accept=%5.1f%% (%3d/%3d) | %.2f tok/rnd | draft=%5.1fms verify=%5.1fms | lossless=%d/%d (fd=%d) | alloc=%dB\n",
					cfg.label, st.TokPerSec(), st.TokPerSec()/exTPS,
					st.AcceptRate()*100, st.DraftAccepted, st.DraftProposed, st.TokensPerRound(),
					float64(st.DraftNs)/1e6, float64(st.VerifyNs)/1e6,
					mV, len(verifierRef), fdV, m1.TotalAlloc-m0.TotalAlloc)
			}
			continue
		}

		if draftPath == "" {
			// Single-Model Zero-Extra-VRAM Suffix + SWIFT (ICLR 2025) Layer-Skip Self-Speculative!
			for _, k := range []int{6, 10} {
				_, _ = cudaruntime.SpeculativeDecodeSelfGreedy(target, promptIDs, maxToks, k, nil, specBuf)
				specOut, st := cudaruntime.SpeculativeDecodeSelfGreedy(target, promptIDs, maxToks, k, nil, specBuf)
				mV, _ := countExact(verifierRef, specOut)
				fmt.Printf("  Self-Suffix+Pool (K=%2d)    : %7.2f tok/s (%.2fx) | accept=%5.1f%% (%3d/%3d) | %.2f tok/rnd | lossless=%d/%d\n",
					k, st.TokPerSec(), st.TokPerSec()/baseTPS,
					st.AcceptRate()*100, st.DraftAccepted, st.DraftProposed, st.TokensPerRound(), mV, len(verifierRef))
			}
			// SWIFT (ICLR 2025) Zero-Extra-VRAM Layer-Skip Self-Speculative on B1-W4A8Graph!
			for _, skipN := range []int{8, 12} {
				mask := target.CalibrateLayerSkipMask(promptIDs, skipN)
				if mask == 0 {
					continue
				}
				// Warmup + capture SWIFT burst graph
				target.ResetKV()
				tl = target.Prefill(promptIDs, 0)
				ft = argmaxF32(tl)
				specBuf = specBuf[:0]
				specBuf = append(specBuf, ft)
				_, _ = cudaruntime.SpeculativeDecodeSWIFTContinue(target, promptIDs, len(promptIDs), ft, maxToks, 3, mask, true, nil, specBuf)

				target.ResetKV()
				tl = target.Prefill(promptIDs, 0)
				ft = argmaxF32(tl)
				specBuf = specBuf[:0]
				specBuf = append(specBuf, ft)
				runtime.GC()
				runtime.ReadMemStats(&m0)
				specOut, st := cudaruntime.SpeculativeDecodeSWIFTContinue(target, promptIDs, len(promptIDs), ft, maxToks, 3, mask, true, nil, specBuf)
				runtime.ReadMemStats(&m1)
				mV, fdV := countExact(verifierRef, specOut)
				fmt.Printf("  SWIFT LayerSkip(%2dL, K=3)  : %7.2f tok/s (%.2fx) | accept=%5.1f%% (%3d/%3d) | %.2f tok/rnd | draft=%5.1fms verify=%5.1fms | lossless=%d/%d (fd=%d) | alloc=%dB\n",
					skipN, st.TokPerSec(), st.TokPerSec()/baseTPS,
					st.AcceptRate()*100, st.DraftAccepted, st.DraftProposed, st.TokensPerRound(),
					float64(st.DraftNs)/1e6, float64(st.VerifyNs)/1e6,
					mV, len(verifierRef), fdV, m1.TotalAlloc-m0.TotalAlloc)
			}
			continue
		}

		// Dual-Model Lossless Speculative Decoding (Fixed-K vs Adaptive + Suffix/Lookahead + VocabTrim!)
		for _, cfg := range []struct {
			label string
			k     int
			adapt bool
			suf   bool
			vtrim int
		}{
			{"Dual Fixed (K=4)", 4, false, false, 0},
			{"Dual Adapt+Suf+Sync(K=4)", 4, true, true, 0},
			{"Dual+VocabTrim32K  (K=4)", 4, true, true, 32768},
			{"Dual+VocabTrim48K  (K=4)", 4, true, true, 49152},
			{"Dual+VocabTrim32K  (K=6)", 6, true, true, 32768},
		} {
			draft.SetDraftVocabTrim(cfg.vtrim)
			// Warmup
			_, _ = cudaruntime.SpeculativeDecodeGreedy(target, draft, promptIDs, maxToks, cfg.k, nil, specBuf)

			target.ResetKV()
			draft.ResetKV()
			tl = target.Prefill(promptIDs, 0)
			ft = argmaxF32(tl)
			_ = draft.Prefill(promptIDs, 0)
			specBuf = specBuf[:0]
			specBuf = append(specBuf, ft)

			runtime.GC()
			runtime.ReadMemStats(&m0)
			specOut, st := cudaruntime.SpeculativeDecodeContinueWithPrompt(target, draft, promptIDs, len(promptIDs), ft, maxToks, cfg.k, cfg.adapt, cfg.suf, nil, specBuf)
			runtime.ReadMemStats(&m1)

			mV, fdV := countExact(verifierRef, specOut)
			fmt.Printf("  %-26s : %7.2f tok/s (%.2fx) | accept=%5.1f%% (%3d/%3d) | %.2f tok/rnd | draft=%5.1fms verify=%5.1fms | lossless=%d/%d (fd=%d) | alloc=%dB\n",
				cfg.label, st.TokPerSec(), st.TokPerSec()/baseTPS,
				st.AcceptRate()*100, st.DraftAccepted, st.DraftProposed, st.TokensPerRound(),
				float64(st.DraftNs)/1e6, float64(st.VerifyNs)/1e6,
				mV, len(verifierRef), fdV, m1.TotalAlloc-m0.TotalAlloc)
		}

		// SpecInfer / Sequoia Static Tree vs OPT-Tree / DEAGLE Dynamic Confidence-Gated Tree (100% lossless, 0 allocs!)
		for _, tcfg := range []struct {
			label    string
			treeSize int
			vtrim    int
			optTree  bool
		}{
			{"Dual Tree-8  (Static)", 8, 0, false},
			{"Dual OPT-Tree-8 (Dyn)", 8, 0, true},
			{"Dual OPT-Tree-8+T48K", 8, 49152, true},
			{"Dual Tree-12+Trim48K", 12, 49152, false},
		} {
			draft.SetDraftVocabTrim(tcfg.vtrim)
			// Warmup + capture tree CUDA graphs
			target.ResetKV()
			draft.ResetKV()
			tl = target.Prefill(promptIDs, 0)
			ft = argmaxF32(tl)
			_ = draft.Prefill(promptIDs, 0)
			specBuf = specBuf[:0]
			specBuf = append(specBuf, ft)
			if tcfg.optTree {
				_, _ = cudaruntime.SpeculativeDecodeOPTTreeContinue(target, draft, promptIDs, len(promptIDs), ft, maxToks, true, nil, specBuf)
			} else {
				_, _ = cudaruntime.SpeculativeDecodeTreeContinue(target, draft, promptIDs, len(promptIDs), ft, maxToks, tcfg.treeSize, true, nil, specBuf)
			}

			target.ResetKV()
			draft.ResetKV()
			tl = target.Prefill(promptIDs, 0)
			ft = argmaxF32(tl)
			_ = draft.Prefill(promptIDs, 0)
			specBuf = specBuf[:0]
			specBuf = append(specBuf, ft)

			runtime.GC()
			runtime.ReadMemStats(&m0)
			var specOut []int
			var st cudaruntime.SpecStats
			if tcfg.optTree {
				specOut, st = cudaruntime.SpeculativeDecodeOPTTreeContinue(target, draft, promptIDs, len(promptIDs), ft, maxToks, true, nil, specBuf)
			} else {
				specOut, st = cudaruntime.SpeculativeDecodeTreeContinue(target, draft, promptIDs, len(promptIDs), ft, maxToks, tcfg.treeSize, true, nil, specBuf)
			}
			runtime.ReadMemStats(&m1)

			mV, fdV := countExact(verifierRef, specOut)
			fmt.Printf("  %-26s : %7.2f tok/s (%.2fx) | accept=%5.1f%% (%3d/%3d) | %.2f tok/rnd | draft=%5.1fms verify=%5.1fms | lossless=%d/%d (fd=%d) | alloc=%dB\n",
				tcfg.label, st.TokPerSec(), st.TokPerSec()/baseTPS,
				st.AcceptRate()*100, st.DraftAccepted, st.DraftProposed, st.TokensPerRound(),
				float64(st.DraftNs)/1e6, float64(st.VerifyNs)/1e6,
				mV, len(verifierRef), fdV, m1.TotalAlloc-m0.TotalAlloc)
		}
		draft.SetDraftVocabTrim(0)
	}
}

func argmaxF32(vals []float32) int {
	bestI := 0
	bestV := vals[0]
	for i := 1; i < len(vals); i++ {
		if vals[i] > bestV {
			bestV = vals[i]
			bestI = i
		}
	}
	return bestI
}
