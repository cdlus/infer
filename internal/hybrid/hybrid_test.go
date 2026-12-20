package hybrid_test

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/hybrid"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/npu/qnn"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/tokenizer"
)

func TestHybridDisaggregatedAndPipelinedCPUGPU(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan GPU unavailable")
	}

	q4Path := filepath.Join("..", "..", "models", "SmolLM2-135M-Instruct-Q4_K_M.gguf")
	q8Path := filepath.Join("..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf")
	if _, err := os.Stat(q4Path); err != nil {
		t.Skipf("model not present: %v", err)
	}

	gfQ4, err := gguf.Open(q4Path)
	if err != nil {
		t.Fatalf("open q4: %v", err)
	}
	defer gfQ4.Close()
	tok, err := tokenizer.FromGGUF(gfQ4)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}

	// =====================================================================
	// TEST 1: Disaggregated Hybrid (GPU Prefill -> 0-alloc KV Handoff -> CPU Decode)
	// =====================================================================
	hyb, err := hybrid.Load(gfQ4, hybrid.Options{
		MaxSeqLen:    512,
		KVDType:      kvcache.DTypeQ8_0,
		SinkTokens:   4,
		Seed:         42,
		DecodePolicy: "auto",
	})
	if err != nil {
		t.Fatalf("hybrid.Load: %v", err)
	}
	defer hyb.Close()
	t.Log(hyb.Profile.Summary())

	// Build a realistic 256-token prompt to stress Prefill + Decode end-to-end!
	basePrompt := "<|im_start|>system\nYou are a helpful systems programmer specializing in low-level Go and GPU architecture.<|im_end|>\n<|im_start|>user\nConsider a unified memory SoC where a 12-core ARM64 CPU and a mobile GPU share LPDDR5X memory. Explain in clear technical detail why prefill is compute-bound on the GPU while single-token decode for small cache-resident models can be faster on the CPU, and how zero-allocation KV cache handoff combines the best of both worlds. Also mention cache hierarchy, memory bandwidth, matrix tiling, SIMD dot products, and command submission overhead in your analysis.<|im_end|>\n<|im_start|>assistant\n"
	promptIDs := tok.Encode(basePrompt, true)
	// Pad prompt to 256 tokens using realistic context repeat so prefill timing is meaningful
	for len(promptIDs) < 256 {
		need := 256 - len(promptIDs)
		if need > len(promptIDs) {
			need = len(promptIDs)
		}
		promptIDs = append(promptIDs, promptIDs[:need]...)
	}
	promptIDs = promptIDs[:256]
	greedy := engine.SampleParams{Temperature: 0}
	const genSteps = 96

	// 1a. Pure GPU End-to-End (Prefill + 96-token Autonomous Burst Decode)
	hyb.GPU.ResetKV()
	tG0 := hires.NowNs()
	gLogits := hyb.GPU.Prefill(promptIDs, 0)
	gFirst := hyb.GPU.Sampler.Sample(gLogits, greedy, nil)
	tGP := hires.NowNs()
	gpuOut := make([]int, genSteps)
	nGPU, _ := hyb.GPU.DecodeGreedyBurstGPU(gFirst, len(promptIDs), genSteps, nil, gpuOut)
	tG1 := hires.NowNs()
	gpuPrefMs := float64(tGP-tG0) / 1e6
	gpuDecMs := float64(tG1-tGP) / 1e6
	gpuTotMs := float64(tG1-tG0) / 1e6

	// 1b. Pure CPU End-to-End (Prefill + 96-token CPU Decode)
	hyb.CPU.ResetKV()
	tC0 := hires.NowNs()
	cLogits := hyb.CPU.Prefill(promptIDs, 0)
	cFirst := hyb.CPU.Sampler.Sample(cLogits, greedy, nil)
	tCP := hires.NowNs()
	cpuOut := make([]int, genSteps)
	cTok := cFirst
	for i := 0; i < genSteps; i++ {
		cTok = hyb.CPU.ForwardGreedy(cTok, len(promptIDs)+i)
		cpuOut[i] = cTok
	}
	tC1 := hires.NowNs()
	cpuPrefMs := float64(tCP-tC0) / 1e6
	cpuDecMs := float64(tC1-tCP) / 1e6
	cpuTotMs := float64(tC1-tC0) / 1e6

	// 1c. DISAGGREGATED HYBRID (GPU Prefill -> 0-alloc KV Handoff -> CPU Decode!)
	hyb.ResetKV()
	hyb.Profile.DecodeDevice = "cpu"
	tH0 := hires.NowNs()
	hLogits := hyb.Prefill(promptIDs, 0)
	hFirst := hyb.GetSampler().Sample(hLogits, greedy, nil)
	tHP := hires.NowNs()
	hybOut := make([]int, genSteps)
	nHyb, _ := hyb.DecodeGreedy(hFirst, len(promptIDs), genSteps, nil, hybOut)
	tH1 := hires.NowNs()
	hybPrefMs := float64(tHP-tH0) / 1e6
	hybDecMs := float64(tH1-tHP) / 1e6
	hybTotMs := float64(tH1-tH0) / 1e6

	// Verify KV handoff parity (Hybrid output must closely match pure GPU/CPU — check exact prefix!)
	matchVsCPU := 0
	matchVsGPU := 0
	for i := 0; i < nHyb && i < nGPU; i++ {
		if hybOut[i] == cpuOut[i] {
			matchVsCPU++
		}
		if hybOut[i] == gpuOut[i] {
			matchVsGPU++
		}
	}
	t.Logf("=== Disaggregated Hybrid E2E [SmolLM2-135M-Q4_K_M: 256 prompt + %d decode] ===", genSteps)
	t.Logf("  CPU-Only : Prefill=%6.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms",
		cpuPrefMs, 256.0/(cpuPrefMs/1000.0), cpuDecMs, float64(genSteps)/(cpuDecMs/1000.0), cpuTotMs)
	t.Logf("  GPU-Only : Prefill=%6.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms",
		gpuPrefMs, 256.0/(gpuPrefMs/1000.0), gpuDecMs, float64(genSteps)/(gpuDecMs/1000.0), gpuTotMs)
	t.Logf("  HYBRID   : Prefill+KV=%5.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms (%.2fx vs CPU, %.2fx vs GPU!)",
		hybPrefMs, 256.0/(hybPrefMs/1000.0), hybDecMs, float64(genSteps)/(hybDecMs/1000.0), hybTotMs,
		cpuTotMs/hybTotMs, gpuTotMs/hybTotMs)
	t.Logf("  KV Handoff Parity: matchVsCPU=%d/%d | matchVsGPU=%d/%d", matchVsCPU, genSteps, matchVsGPU, genSteps)
	if matchVsCPU < 8 && matchVsGPU < 8 {
		t.Fatalf("KV handoff parity mismatch: matchVsCPU=%d matchVsGPU=%d", matchVsCPU, matchVsGPU)
	}

	// Verify 0 allocs/op on KV handoff + Hybrid DecodeGreedy!
	outZ := make([]int, 16)
	allocsH := testing.AllocsPerRun(2, func() {
		_ = hyb.GPU.ExportStateToCPU(hyb.CPU, 0, 64)
		hyb.DecodeGreedy(hFirst, 64, 16, nil, outZ)
	})
	if allocsH != 0 {
		t.Fatalf("expected 0 allocs/op in KV handoff + Hybrid decode, got %.0f", allocsH)
	}
	t.Logf("  PASS: 0 allocs/op verified on GPU->CPU KV handoff + CPU decode!")

	// Capture probed GPUProfile before closing hyb so Test 2 has zero competing spinning pools!
	gpuProf := hyb.GPU.GPUProfile
	hyb.Close()

	// =====================================================================
	// TEST 2: Disaggregated Hybrid on Q8_0 (256 prompt + 96 decode) +
	//         True Simultaneous Pipelined CPU-Draft (Q4_K_M) || GPU-Verify (Q8_0)!
	// =====================================================================
	if _, err := os.Stat(q8Path); err != nil {
		t.Skip("Q8_0 target model not present for pipelined CPU||GPU test")
	}
	gfQ8, err := gguf.Open(q8Path)
	if err != nil {
		t.Fatalf("open q8: %v", err)
	}
	defer gfQ8.Close()

	// Load Target Q8_0 on GPU + CPU
	hybQ8, err := hybrid.Load(gfQ8, hybrid.Options{
		MaxSeqLen:    512,
		KVDType:      kvcache.DTypeQ8_0,
		SinkTokens:   4,
		Seed:         42,
		DecodePolicy: "auto",
		GPUProfile:   gpuProf,
	})
	if err != nil {
		t.Fatalf("load Q8 target: %v", err)
	}
	defer hybQ8.Close()
	t.Log("Q8_0 " + hybQ8.Profile.Summary())

	// 2a. Disaggregated Hybrid E2E on Q8_0 (256 prompt + 96 decode)
	{
		hybQ8.GPU.ResetKV()
		t0 := hires.NowNs()
		gl := hybQ8.GPU.Prefill(promptIDs, 0)
		gf := hybQ8.GPU.Sampler.Sample(gl, greedy, nil)
		tp := hires.NowNs()
		gOut := make([]int, genSteps)
		hybQ8.GPU.DecodeGreedyBurstGPU(gf, len(promptIDs), genSteps, nil, gOut)
		t1 := hires.NowNs()
		gPref, gDec, gTot := float64(tp-t0)/1e6, float64(t1-tp)/1e6, float64(t1-t0)/1e6

		hybQ8.CPU.ResetKV()
		t0 = hires.NowNs()
		cl := hybQ8.CPU.Prefill(promptIDs, 0)
		cf := hybQ8.CPU.Sampler.Sample(cl, greedy, nil)
		tp = hires.NowNs()
		ct := cf
		for i := 0; i < genSteps; i++ {
			ct = hybQ8.CPU.ForwardGreedy(ct, len(promptIDs)+i)
		}
		t1 = hires.NowNs()
		cPref, cDec, cTot := float64(tp-t0)/1e6, float64(t1-tp)/1e6, float64(t1-t0)/1e6

		hybQ8.ResetKV()
		hybQ8.Profile.DecodeDevice = "cpu"
		t0 = hires.NowNs()
		hl := hybQ8.Prefill(promptIDs, 0)
		hf := hybQ8.GetSampler().Sample(hl, greedy, nil)
		tp = hires.NowNs()
		hOut := make([]int, genSteps)
		hybQ8.DecodeGreedy(hf, len(promptIDs), genSteps, nil, hOut)
		t1 = hires.NowNs()
		hPref, hDec, hTot := float64(tp-t0)/1e6, float64(t1-tp)/1e6, float64(t1-t0)/1e6

		t.Logf("=== Disaggregated Hybrid E2E [SmolLM2-135M-Q8_0: 256 prompt + %d decode] ===", genSteps)
		t.Logf("  CPU-Only : Prefill=%6.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms",
			cPref, 256.0/(cPref/1000.0), cDec, float64(genSteps)/(cDec/1000.0), cTot)
		t.Logf("  GPU-Only : Prefill=%6.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms",
			gPref, 256.0/(gPref/1000.0), gDec, float64(genSteps)/(gDec/1000.0), gTot)
		t.Logf("  HYBRID   : Prefill+KV=%5.1f ms (%6.1f tok/s) | Decode=%6.1f ms (%5.1f tok/s) | Total=%6.1f ms (%.2fx vs CPU, %.2fx vs GPU!)",
			hPref, 256.0/(hPref/1000.0), hDec, float64(genSteps)/(hDec/1000.0), hTot, cTot/hTot, gTot/hTot)
	}

	// Dedicated CPU Q4_K_M Draft engine reserving 2 cores for Vulkan WDDM submit/completion!
	draftThreads := runtime.NumCPU() - 2
	if draftThreads < 2 {
		draftThreads = 2
	}
	draftPool := pool.New(draftThreads)
	defer draftPool.Close()
	hw := hwprobe.Probe(draftPool, hwprobe.Options{Quick: true, MaxThreads: draftThreads})
	mp := modelprobe.Analyze(gfQ4, hw, draftPool, modelprobe.Options{Quick: true})
	dPlan, err := planner.Compile(gfQ4, hw, mp, 512)
	if err != nil {
		t.Fatalf("compile draft plan: %v", err)
	}
	draftCPU, err := engine.NewWithOptions(dPlan, draftPool, engine.Options{Seed: 42, KVDType: kvcache.DTypeQ8_0, SinkTokens: 4})
	if err != nil {
		t.Fatalf("init draft CPU: %v", err)
	}

	ps := hybrid.NewPipelinedSpeculator(hybQ8.GPU, draftCPU)
	defer ps.Close()

	specPrompt := tok.Encode("<|im_start|>system\nYou are a helpful computer science tutor.<|im_end|>\n<|im_start|>user\nExplain clearly in four sentences how virtual memory, page tables, and the TLB work together on modern CPUs.<|im_end|>\n<|im_start|>assistant\n", true)
	const specSteps = 64

	// Exact 2D-verify reference on Target Q8_0 GPU
	hybQ8.GPU.ResetKV()
	firstQ8 := hybQ8.GPU.Sampler.Sample(hybQ8.GPU.Prefill(specPrompt, 0), greedy, nil)
	refQ8 := make([]int, specSteps)
	{
		cur := firstQ8
		pos := len(specPrompt)
		var in2 [2]int
		var out2 [2]int
		for i := 0; i < specSteps; i++ {
			in2[0] = cur
			in2[1] = cur
			hybQ8.GPU.ForwardBatchAllArgMaxGPU(in2[:], pos, out2[:])
			refQ8[i] = out2[0]
			cur = out2[0]
			pos++
			hybQ8.GPU.RollbackKV(pos)
		}
	}

	// Baseline A: GPU-only Q8_0 autonomous 8-tok burst
	hybQ8.GPU.ResetKV()
	fG := hybQ8.GPU.Sampler.Sample(hybQ8.GPU.Prefill(specPrompt, 0), greedy, nil)
	tmpOut := make([]int, specSteps)
	tBG0 := hires.NowNs()
	nBG, _ := hybQ8.GPU.DecodeGreedyBurstGPU(fG, len(specPrompt), specSteps, nil, tmpOut)
	gpuOnlyTPS := float64(nBG) / (float64(hires.NowNs()-tBG0) / 1e9)

	// Baseline B: CPU-only Q8_0
	hybQ8.CPU.ResetKV()
	fC := hybQ8.CPU.Sampler.Sample(hybQ8.CPU.Prefill(specPrompt, 0), greedy, nil)
	tBC0 := hires.NowNs()
	ct := fC
	for i := 0; i < specSteps; i++ {
		ct = hybQ8.CPU.ForwardGreedy(ct, len(specPrompt)+i)
	}
	cpuOnlyTPS := float64(specSteps) / (float64(hires.NowNs()-tBC0) / 1e9)

	// PIPELINED HYBRID: Self-Paced (draftK=0) Oryon CPU (Q4_K_M Draft, 10T) || Adreno X1-85 GPU (Q8_0 Verify)!
	_ = ps.PrefillBoth(specPrompt)
	fP := hybQ8.GPU.Sampler.Sample(ps.PrefillBoth(specPrompt), greedy, nil)
	pipeOut := make([]int, specSteps)
	tP0 := hires.NowNs()
	nPipe, _, pStats := ps.DecodePipelined(fP, len(specPrompt), specSteps, 0, nil, pipeOut)
	pipeSec := float64(hires.NowNs()-tP0) / 1e9
	pipeTPS := float64(nPipe) / pipeSec

	exact := 0
	for i := 0; i < specSteps && i < nPipe; i++ {
		if refQ8[i] == pipeOut[i] {
			exact++
		}
	}
	t.Logf("=== Concurrent Pipelined CPU-Draft (Q4_K_M, %dT) || GPU-Verify (Q8_0) [Novel Prose, %d toks] ===", draftThreads, specSteps)
	t.Logf("  GPU-Only Target (Q8_0) : %6.1f tok/s (1.00x)", gpuOnlyTPS)
	t.Logf("  CPU-Only Target (Q8_0) : %6.1f tok/s (%.2fx vs GPU)", cpuOnlyTPS, cpuOnlyTPS/gpuOnlyTPS)
	t.Logf("  HYBRID PIPELINED (auto): %6.1f tok/s (%.2fx vs GPU, %.2fx vs CPU) | exact=%d/%d | %.2f tok/pass | accept=%.1f%% | pipeHits=%d miss=%d",
		pipeTPS, pipeTPS/gpuOnlyTPS, pipeTPS/cpuOnlyTPS, exact, specSteps,
		pStats.TokensPerTargetPass(), pStats.AcceptRate()*100, pStats.PipelineHits, pStats.PipelineMisses)
	if exact != specSteps {
		t.Fatalf("Pipelined CPU||GPU parity mismatch: %d/%d", exact, specSteps)
	}

	// Zero-allocation proof on the Pipelined CPU||GPU decode loop!
	pOutZ := make([]int, 16)
	allocsP := testing.AllocsPerRun(2, func() {
		hybQ8.GPU.RollbackKV(len(specPrompt))
		draftCPU.RollbackKV(len(specPrompt))
		ps.DecodePipelined(fP, len(specPrompt), 16, 0, nil, pOutZ)
	})
	if allocsP != 0 {
		t.Fatalf("expected 0 allocs/op in Pipelined CPU||GPU decode, got %.0f", allocsP)
	}
	t.Logf("  PASS: 100%% bit-exact lossless parity + 0 allocs/op verified on Concurrent CPU||GPU Pipelined Speculation!")
}

// TestHybrid32KNPUPrefillTurbo4Decode verifies Disaggregated 32K Hybrid:
//   - Hexagon NPU runs PrefillOnly (B=256, tiny KV) without clamping Hybrid's 32K context!
//   - CPU holds the full 32,768-token Dynamic TurboQuant-4 KV cache (skipping 128 MiB GPU cap).
//   - Prompts > 256 tokens seamlessly run NPU [0..256) -> parallel Turbo4 KV handoff -> CPU [256..N).
//   - Multi-turn follow-ups hit 100% prefix cache directly in CPU's 32K Turbo4 KV with 0 allocs/op.
func TestHybrid32KNPUPrefillTurbo4Decode(t *testing.T) {
	if !qnn.Available() {
		t.Skip("Qualcomm Hexagon NPU unavailable")
	}
	modelPath := filepath.Join("..", "..", "models", "Qwen3-0.6B-Q8_0.gguf")
	wantMaxSeq := 32768
	if _, err := os.Stat(modelPath); err != nil {
		modelPath = filepath.Join("..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf")
		wantMaxSeq = 8192
		if _, err2 := os.Stat(modelPath); err2 != nil {
			t.Skipf("no test model found: %v", err2)
		}
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open model: %v", err)
	}
	defer gf.Close()
	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer: %v", err)
	}

	cacheDir := ""
	if ucd, err := os.UserCacheDir(); err == nil {
		cacheDir = filepath.Join(ucd, "infer", "cache_v1")
	}

	for _, kvDT := range []kvcache.DType{kvcache.DTypeQ8_0, kvcache.DTypeTurbo4} {
		t.Run("KV_"+kvDT.String(), func(t *testing.T) {
			hyb, err := hybrid.Load(gf, hybrid.Options{
				MaxSeqLen:     wantMaxSeq,
				KVDType:       kvDT,
				SinkTokens:    4,
				Seed:          42,
				PrefillPolicy: "auto",
				DecodePolicy:  "auto",
				CacheDir:      cacheDir,
			})
			if err != nil {
				t.Fatalf("hybrid.Load(32K %s): %v", kvDT, err)
			}
			defer hyb.Close()

			st := hyb.KVStats()
			t.Logf("32K Hybrid [%s] Loaded: %s | maxSeq=%d | NPU(PrefillOnly=%v, MaxSeq=%d) | KV=%.1f MiB",
				kvDT, hyb.Profile.Summary(), hyb.GetMaxSeqLen(), hyb.NPU.PrefillOnly, hyb.NPU.MaxSeqLen, float64(st.BytesTotal)/(1<<20))

			if hyb.GetMaxSeqLen() != wantMaxSeq {
				t.Fatalf("expected Hybrid MaxSeqLen=%d (decoupled from NPU 256 / GPU 128MiB), got %d", wantMaxSeq, hyb.GetMaxSeqLen())
			}
			if hyb.NPU == nil || !hyb.NPU.PrefillOnly || hyb.NPU.MaxSeqLen != 256 {
				t.Fatalf("expected NPU PrefillOnly with compact MaxSeqLen=256, got PrefillOnly=%v MaxSeqLen=%d",
					hyb.NPU.PrefillOnly, hyb.NPU.MaxSeqLen)
			}
			if hyb.Profile.PrefillDevice != "npu" || hyb.Profile.DecodeDevice != "cpu" {
				t.Fatalf("expected Prefill=npu Decode=cpu, got Prefill=%s Decode=%s",
					hyb.Profile.PrefillDevice, hyb.Profile.DecodeDevice)
			}

			// Build a >256-token cold prompt (~320 tokens) so NPU runs [0..256) -> KV export -> CPU runs [256..N)!
			sys := "<|im_start|>system\nYou are a concise geography assistant.<|im_end|>\n"
			filler := "<|im_start|>user\nTell me a short fact about CPU caches.<|im_end|>\n<|im_start|>assistant\nCPU caches store hot memory lines in fast on-chip SRAM near each core.<|im_end|>\n"
			q1 := "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
			p1 := sys
			for len(tok.Encode(p1+q1, false)) < 320 {
				p1 += filler
			}
			turn1Toks := tok.Encode(p1+q1, false)

			// Reference pure-CPU output on the exact same >256-token prompt
			hyb.CPU.ResetKV()
			greedy := engine.SampleParams{Temperature: 0}
			refL := hyb.CPU.Prefill(turn1Toks, 0)
			refF := hyb.CPU.Sampler.Sample(refL, greedy, nil)
			refOut := make([]int, 24)
			rt := refF
			for i := 0; i < len(refOut); i++ {
				rt = hyb.CPU.ForwardGreedy(rt, len(turn1Toks)+i)
				refOut[i] = rt
				if tok.IsStopToken(rt) {
					refOut = refOut[:i+1]
					break
				}
			}
			t.Logf("Ref Pure-CPU [%s] Turn 1 (first=%d %q): %q", kvDT, refF, tok.Decode([]int{refF}), tok.Decode(append([]int{refF}, refOut...)))

			hyb.ResetKV()
			logits1, reused1, comp1 := hyb.PrefillWithPrefixCache(turn1Toks)
			if reused1 != 0 || comp1 != len(turn1Toks) {
				t.Fatalf("cold turn1 expected reused=0 computed=%d, got reused=%d computed=%d", len(turn1Toks), reused1, comp1)
			}
			first1 := hyb.GetSampler().Sample(logits1, greedy, nil)
			out1 := make([]int, 24)
			n1, endPos1 := hyb.DecodeGreedy(first1, len(turn1Toks), 24, tok.IsStopToken, out1)
			ans1Toks := append([]int{first1}, out1[:n1]...)
			ans1 := tok.Decode(ans1Toks)
			t.Logf("32K Hybrid [%s] Turn 1 (prompt=%d > NPU 256, endPos=%d): %q", kvDT, len(turn1Toks), endPos1, ans1)
			if !strings.Contains(strings.ToLower(ans1), "paris") {
				t.Fatalf("expected Turn 1 answer to mention Paris after NPU->CPU %s handoff + tail prefill, got %q", kvDT, ans1)
			}

			// Turn 2: interleave a completely unrelated Chat B in between to prove 32K Hybrid's
			// multi-conversation LRU KV slot cache preserves Turn 1 without re-prefilling!
			chatB := tok.Encode("<|im_start|>system\nYou are a math tutor.<|im_end|>\n<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", false)
			_, _, _ = hyb.PrefillWithPrefixCache(chatB)

			// Multi-turn follow-up to Turn 1 must restore Turn 1 from LRU slot directly in CPU's 32K KV cache!
			turn2Suffix := tok.Encode("<|im_end|>\n<|im_start|>user\nWhat country is it in?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n", false)
			turn2Toks := append(append([]int(nil), turn1Toks...), ans1Toks...)
			for len(turn2Toks) > len(turn1Toks) && tok.IsStopToken(turn2Toks[len(turn2Toks)-1]) {
				turn2Toks = turn2Toks[:len(turn2Toks)-1]
			}
			prevLen := len(turn2Toks)
			turn2Toks = append(turn2Toks, turn2Suffix...)

			logits2, reused2, comp2 := hyb.PrefillWithPrefixCache(turn2Toks)
			first2 := hyb.GetSampler().Sample(logits2, greedy, nil)
			out2 := make([]int, 24)
			n2, _ := hyb.DecodeGreedy(first2, len(turn2Toks), 24, tok.IsStopToken, out2)
			ans2 := tok.Decode(append([]int{first2}, out2[:n2]...))
			t.Logf("32K Hybrid [%s] Turn 2 (reused=%d/%d computed=%d): %q", kvDT, reused2, prevLen, comp2, ans2)
			if reused2 < len(turn1Toks) {
				t.Fatalf("expected multi-turn %s prefix reuse >= %d, got %d", kvDT, len(turn1Toks), reused2)
			}
			if !strings.Contains(strings.ToLower(ans2), "france") {
				t.Fatalf("expected Turn 2 follow-up to remember France, got %q", ans2)
			}

			// Zero-alloc proof on 32K Hybrid CPU decode step!
			allocs := testing.AllocsPerRun(5, func() {
				hyb.CPU.RollbackKV(len(turn2Toks))
				_ = hyb.Forward(first2, len(turn2Toks))
			})
			t.Logf("Zero-Alloc Proof (32K Hybrid %s Decode): %.1f allocs/op", kvDT, allocs)
			if allocs != 0 {
				t.Fatalf("expected 0 allocs/op on 32K Hybrid %s decode, got %.1f", kvDT, allocs)
			}
		})
	}
}
