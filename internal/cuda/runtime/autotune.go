package runtime

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/cdlus/infer/internal/cache"
	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/kvcache"
)

const cudaTunePlanVersion = 36

// CUDATunePlan stores the empirically discovered, GPU-specific optimal dispatch plan
// produced by our 3-stage combinatorial autotuner (analytical feasibility/Pareto pruning ->
// CUDA Event median micro-tournament -> persistent disk cache). All fields are plain scalars
// read at zero allocation cost during inference.
type CUDATunePlan struct {
	Version    int     `json:"version"`
	GPUName    string  `json:"gpu_name"`
	SMVersion  int     `json:"sm_version"`
	SMCount    int     `json:"sm_count"`
	TuneTimeMs float64 `json:"tune_time_ms"`
	FromCache  bool    `json:"-"`

	// B=1 W4G128 Persistent Megakernel occupancy, B=1 W4A8 Graph + dp4a MatVecs, Fused W4 LM-Head / Decoupled MIPS-LM, & Split-K attention crossover
	W4CTAsPerSM      int    `json:"w4_ctas_per_sm"`
	UseB1W4A8Graph   bool   `json:"use_b1_w4a8_graph"`
	UseB1Dp4aQKV     bool   `json:"use_b1_dp4a_qkv"`
	UseB1Dp4aWo      bool   `json:"use_b1_dp4a_wo"`
	UseB1Dp4aDualGU  bool   `json:"use_b1_dp4a_dual_gu"`
	UseB1Dp4aW2      bool   `json:"use_b1_dp4a_w2"`
	UseFusedW4LMHead bool   `json:"use_fused_w4_lmhead"`
	UseDecoupledMIPS bool   `json:"use_decoupled_mips"`
	SplitKAttnSeq    uint32 `json:"splitk_attn_seq"`

	// B=1..8 & B=9..16 empirical winners
	UseDualGateUp8 bool `json:"use_dual_gateup_8"` // Fused Dual-GEMM GateUp+SwiGLU + single-input Had32 (Kernel Lab winner!)
	QKV16Mode      int  `json:"qkv16_mode"`        // 0=QKVReg16, 1=QKV16 TC, 2=separate TC16
	GateUp16Mode   int  `json:"gateup16_mode"`     // 0=GateUpReg16, 1=GateUp16 TC, 2=separate TC16, 3=DualGateUp+SwiGLU16
	UseWoReg16     bool `json:"use_wo_reg16"`      // true=Reg16, false=TC16
	UseW2Reg16     bool `json:"use_w2_reg16"`      // true=Reg16, false=TC16

	// B=17..32 empirical winners
	UseQKVReg32  bool   `json:"use_qkv_reg32"`  // true=QKVReg32, false=QKV64
	GateUp32Mode int    `json:"gateup32_mode"`  // 0=separate TC32, 1=GateUpReg32, 2=fused GateUp64
	UseWoReg32   bool   `json:"use_wo_reg32"`   // true=Reg32, false=Split-K TC32
	UseW2Reg32   bool   `json:"use_w2_reg32"`   // true=Reg32, false=Split-K TC32
	WoSplitK32   uint32 `json:"wo_splitk_32"`   // optimal Split-K when !UseWoReg32
	W2SplitK32   uint32 `json:"w2_splitk_32"`   // optimal Split-K when !UseW2Reg32

	// B=33..64 empirical winners
	QKV64Mode      int    `json:"qkv64_mode"`        // 0=QKV64 TC, 1=QKVReg64, 2=separate TC64
	GateUp64Mode   int    `json:"gateup64_mode"`     // 0=separate TC64, 1=GateUp64 TC, 2=GateUpReg64, 3=DualGateUp+SwiGLU64, 4=FlashFFN64 TC
	WoSplitK64     uint32 `json:"wo_splitk_64"`      // optimal Split-K for Wo
	W2SplitK64     uint32 `json:"w2_splitk_64"`      // optimal Split-K for W2
	UseWoStreamK64 bool   `json:"use_wo_streamk_64"` // Marlin Stream-K vs discrete Split-K for Wo
	UseW2StreamK64 bool   `json:"use_w2_streamk_64"` // Marlin Stream-K vs discrete Split-K for W2

	// Multi-seq attention (split-regime B<=16, B=17..32, B=33..64) & B>=65 prefill empirical winners
	UseTCAttnDecSmall   bool   `json:"use_tc_attn_dec_small"`  // B<=16: Tensor-Core XQA decode vs CUDA-core
	UseW4AttnDecSmall   bool   `json:"use_w4_attn_dec_small"`  // B<=16: 4-warp GQA decode vs 8-warp
	UseTCAttnDec        bool   `json:"use_tc_attn_dec"`        // B=17..32: Tensor-Core XQA decode vs CUDA-core multi-seq decode
	UseW4AttnDec        bool   `json:"use_w4_attn_dec"`        // B=17..32: 4-warp high-occupancy (.minnctapersm 2) GQA decode vs 8-warp (.minnctapersm 3)
	UseTCAttnDec64      bool   `json:"use_tc_attn_dec_64"`     // B>=33: Tensor-Core XQA decode vs CUDA-core
	UseW4AttnDec64      bool   `json:"use_w4_attn_dec_64"`     // B>=33: 4-warp high-occupancy (.minnctapersm 2) GQA decode vs 8-warp
	UsePrefill128       bool   `json:"use_prefill_128"`        // B>=65: 64x128 vs 64x64 W4A8 TC prefill GEMM
	UsePrefillQKV       bool   `json:"use_prefill_qkv"`        // B>=65: Fused 1-launch QKV vs 3 separate projections
	UsePrefillGateUp128 bool   `json:"use_prefill_gateup_128"` // B>=65 (UsePrefill128): Fused 1-launch GateUp128 vs separate w1/w3
	UsePrefillGateUp64  bool   `json:"use_prefill_gateup_64"`  // B>=65 (!UsePrefill128): Fused GateUp64 vs separate w1/w3
	UsePrefillFlashFFN  bool   `json:"use_prefill_flash_ffn"`  // B>=65: Ping-Pong Pipelined Flash-FFN 64x64 + Had32 vs GateUp+SwiGLU
	UsePrefillFusedEpi  bool   `json:"use_prefill_fused_epi"`  // B>=65: Fused FP16 epilogue + SplitKAddRMSNormI8 for Wo/W2
	WoPrefillSplitK     uint32 `json:"wo_prefill_splitk"`      // B>=65 optimal Split-K for Wo (when UsePrefillFusedEpi)
	W2PrefillSplitK     uint32 `json:"w2_prefill_splitk"`      // B>=65 optimal Split-K for W2 (when UsePrefillFusedEpi)

	// TEAL mode winner (persisted so warm loads skip the 100ms TEAL probe)
	TEALUseMPK bool `json:"teal_use_mpk"`
}

func (e *Engine) defaultTunePlan() CUDATunePlan {
	ctas := 2
	if e.Info.SMMajor >= 8 {
		ctas = 3
	}
	var woSK64, w2SK64 uint32 = 1, 5
	if len(e.layers) > 0 {
		woSK64 = e.optimalSplitKW4(uint32(e.layers[0].wo.Rows), uint32(e.layers[0].wo.Cols), 64)
		w2SK64 = e.optimalSplitKW4(uint32(e.layers[0].w2.Rows), uint32(e.layers[0].w2.Cols), 64)
		if w2SK64 < 2 {
			w2SK64 = 2
		}
	}
	return CUDATunePlan{
		Version:            cudaTunePlanVersion,
		GPUName:            e.Info.Name,
		SMVersion:          e.Info.SMVersion(),
		SMCount:            e.Info.MultiProcessorCount,
		W4CTAsPerSM:        ctas,
		SplitKAttnSeq:      160,
		QKV16Mode:          0,
		GateUp16Mode:       0,
		UseWoReg16:         true,
		UseW2Reg16:         true,
		UseQKVReg32:        true,
		GateUp32Mode:       0,
		UseWoReg32:         true,
		UseW2Reg32:         true,
		WoSplitK32:         1,
		W2SplitK32:         2,
		QKV64Mode:          0,
		GateUp64Mode:       0,
		WoSplitK64:         woSK64,
		W2SplitK64:         w2SK64,
		UsePrefill128:       true,
		UsePrefillQKV:       true,
		UsePrefillGateUp128: true,
		UsePrefillGateUp64:  false,
		UsePrefillFusedEpi:  true,
		WoPrefillSplitK:     1,
		W2PrefillSplitK:     1,
	}
}

func (e *Engine) tunePlanCachePath() string {
	if os.Getenv("GO_INFER_NO_CACHE") != "" {
		return ""
	}
	dir := cache.DefaultDir()
	if dir == "" {
		return ""
	}
	key := fmt.Sprintf("v%d|%s|sm%d|%d|%d|%.0f|L%d|D%d|Q%d|KV%d|H%d|V%d|nh%d|nkv%d|hd%d|mk%d|kv%s|teal%v_%d|rs%d",
		cudaTunePlanVersion, e.Info.Name, e.Info.SMVersion(), e.Info.MultiProcessorCount,
		e.Info.L2CacheBytes, e.Info.PeakBWGBs,
		len(e.layers), e.Spec.Dim, e.qDim, e.kvDim, e.Spec.HiddenDim, e.Spec.VocabSize,
		e.Spec.NHeads, e.Spec.NKVHeads, e.Spec.HeadDim, e.megakernelMode, e.kvDType,
		e.useTEAL, int(e.tealTauW2*100+0.5), e.rsparseRank)
	sum := sha256.Sum256([]byte(key))
	return filepath.Join(dir, "cuda_plan_"+hex.EncodeToString(sum[:8])+".json")
}

func medianF32(xs []float32) float32 {
	if len(xs) == 0 {
		return 1e30
	}
	sort.Slice(xs, func(i, j int) bool { return xs[i] < xs[j] })
	return xs[len(xs)/2]
}

// runCombinatorialAutoTune executes our 3-stage hardware-discovery pipeline:
//  1. Check persistent disk cache (0 ms warm start!)
//  2. Stage 1: Analytical hardware-feasibility & Pareto pruning (true hardware limits only)
//  3. Stage 2: CUDA Hardware Event (cuEventElapsedTime) median micro-tournament on live layers
//  4. Stage 3: Save discovered CUDATunePlan to disk cache for future runs.
// peekCachedTunePlan checks if a valid cached CUDATunePlan already exists on disk without mutating e.tunePlan.
func (e *Engine) peekCachedTunePlan() (CUDATunePlan, bool) {
	cachePath := e.tunePlanCachePath()
	if cachePath == "" {
		return CUDATunePlan{}, false
	}
	raw, err := os.ReadFile(cachePath)
	if err != nil {
		return CUDATunePlan{}, false
	}
	var cached CUDATunePlan
	if json.Unmarshal(raw, &cached) == nil &&
		cached.Version == cudaTunePlanVersion &&
		cached.SMVersion == e.Info.SMVersion() &&
		cached.SMCount == e.Info.MultiProcessorCount &&
		cached.W4CTAsPerSM >= 1 && cached.W4CTAsPerSM <= 3 {
		cached.FromCache = true
		return cached, true
	}
	return CUDATunePlan{}, false
}

func (e *Engine) runCombinatorialAutoTune() {
	e.tunePlan = e.defaultTunePlan()
	if len(e.layers) == 0 {
		return
	}

	cachePath := e.tunePlanCachePath()
	if cached, ok := e.peekCachedTunePlan(); ok {
		e.tunePlan = cached
		return
	}
	// Ensure initial VMM KV capacity covers AutoTune's B=1 attention probes (at least 1024 slots).
	if e.kvVMM {
		probeSlots := 1024
		if probeSlots > e.maxSeqLen {
			probeSlots = e.maxSeqLen
		}
		_ = e.ensureKVCapacity(probeSlots)
	}

	evStart, err := driver.EventCreate(0)
	if err != nil {
		return
	}
	defer driver.EventDestroy(evStart)
	evEnd, err := driver.EventCreate(0)
	if err != nil {
		return
	}
	defer driver.EventDestroy(evEnd)

	t0 := time.Now()

	// Helper: measure exact GPU hardware latency (ms) via CUDA Events (median of reps after warmup).
	timeGPU := func(reps int, fn func()) float32 {
		fn() // warmup (clocks + instruction cache)
		_ = driver.StreamSynchronize(e.stream)
		samples := make([]float32, 0, reps)
		for r := 0; r < reps; r++ {
			_ = driver.EventRecord(evStart, e.stream)
			fn()
			_ = driver.EventRecord(evEnd, e.stream)
			_ = driver.EventSynchronize(evEnd)
			if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
				samples = append(samples, ms)
			}
		}
		return medianF32(samples)
	}

	// Sustained Cold-DRAM Multi-Layer Burst Timer: executes N consecutive distinct transformer layers
	// inside ONE CUDA Event bracket (captured as a CUDA Graph when enabled) and returns the MEDIAN
	// across reps, rejecting boost-clock jitter without artificial bias handicaps.
	layerCursor := 0
	nextLayer := func() *cudaLayer {
		cl := &e.layers[layerCursor%len(e.layers)]
		layerCursor++
		return cl
	}
	burstLayers := 6
	if len(e.layers) < burstLayers {
		burstLayers = len(e.layers)
	}
	timeGPUCold := func(reps int, fn func(cl *cudaLayer)) float32 {
		if e.useGraphs {
			if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err == nil {
				for i := 0; i < burstLayers; i++ {
					fn(nextLayer())
				}
				if g, err := driver.StreamEndCapture(e.stream); err == nil {
					if exec, err := driver.GraphInstantiate(g); err == nil {
						_ = driver.GraphLaunch(exec, e.stream) // warmup
						_ = driver.StreamSynchronize(e.stream)
						samples := make([]float32, 0, reps)
						for r := 0; r < reps; r++ {
							_ = driver.EventRecord(evStart, e.stream)
							_ = driver.GraphLaunch(exec, e.stream)
							_ = driver.EventRecord(evEnd, e.stream)
							_ = driver.EventSynchronize(evEnd)
							if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
								samples = append(samples, ms)
							}
						}
						driver.GraphExecDestroy(exec)
						driver.GraphDestroy(g)
						return medianF32(samples)
					}
					driver.GraphDestroy(g)
				}
			}
		}
		for i := 0; i < 2; i++ {
			fn(nextLayer())
		}
		_ = driver.StreamSynchronize(e.stream)
		samples := make([]float32, 0, reps)
		for r := 0; r < reps; r++ {
			_ = driver.EventRecord(evStart, e.stream)
			for i := 0; i < burstLayers; i++ {
				fn(nextLayer())
			}
			_ = driver.EventRecord(evEnd, e.stream)
			_ = driver.EventSynchronize(evEnd)
			if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
				samples = append(samples, ms)
			}
		}
		return medianF32(samples)
	}

	// Interleaved Forward+Reverse Round-Robin CUDA Graph Tournament:
	// Captures each candidate as a CUDA Graph, warms up all candidates, then alternates
	// forward (0..k-1) and reverse (k-1..0) rounds so linear GPU boost/thermal clock drift
	// cancels out completely! Returns the index of the lowest-median candidate.
	competeGraphs := func(numLayers, rounds int, cands ...func(cl *cudaLayer)) int {
		k := len(cands)
		if k <= 1 {
			return 0
		}
		if numLayers > len(e.layers) {
			numLayers = len(e.layers)
		}
		if !e.useGraphs {
			bestIdx := 0
			bestMs := float32(1e30)
			for i, fn := range cands {
				ms := timeGPUCold(rounds, fn)
				if ms < bestMs {
					bestMs = ms
					bestIdx = i
				}
			}
			return bestIdx
		}
		execs := make([]driver.GraphExec, k)
		graphs := make([]driver.Graph, k)
		for i, fn := range cands {
			if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err != nil {
				continue
			}
			for l := 0; l < numLayers; l++ {
				fn(&e.layers[l])
			}
			g, err := driver.StreamEndCapture(e.stream)
			if err != nil {
				continue
			}
			exec, err := driver.GraphInstantiate(g)
			if err != nil {
				driver.GraphDestroy(g)
				continue
			}
			graphs[i] = g
			execs[i] = exec
		}
		defer func() {
			for i := 0; i < k; i++ {
				if execs[i] != 0 {
					driver.GraphExecDestroy(execs[i])
				}
				if graphs[i] != 0 {
					driver.GraphDestroy(graphs[i])
				}
			}
		}()

		// Warmup all candidates once to lock clocks & instruction cache
		for i := 0; i < k; i++ {
			if execs[i] != 0 {
				_ = driver.GraphLaunch(execs[i], e.stream)
			}
		}
		_ = driver.StreamSynchronize(e.stream)

		samples := make([][]float32, k)
		for i := range samples {
			samples[i] = make([]float32, 0, rounds*2)
		}
		for r := 0; r < rounds; r++ {
			// Forward pass: 0 .. k-1
			for i := 0; i < k; i++ {
				if execs[i] == 0 {
					continue
				}
				_ = driver.EventRecord(evStart, e.stream)
				_ = driver.GraphLaunch(execs[i], e.stream)
				_ = driver.EventRecord(evEnd, e.stream)
				_ = driver.EventSynchronize(evEnd)
				if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
					samples[i] = append(samples[i], ms)
				}
			}
			// Reverse pass: k-1 .. 0 (cancels any monotonic clock/thermal ramp!)
			for i := k - 1; i >= 0; i-- {
				if execs[i] == 0 {
					continue
				}
				_ = driver.EventRecord(evStart, e.stream)
				_ = driver.GraphLaunch(execs[i], e.stream)
				_ = driver.EventRecord(evEnd, e.stream)
				_ = driver.EventSynchronize(evEnd)
				if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
					samples[i] = append(samples[i], ms)
				}
			}
		}

		bestIdx := 0
		bestMs := float32(1e30)
		for i := 0; i < k; i++ {
			m := medianF32(samples[i])
			if m < bestMs {
				bestMs = m
				bestIdx = i
			}
		}
		return bestIdx
	}

	cl := &e.layers[0]
	dim := uint32(e.Spec.Dim)
	qDim := uint32(e.qDim)
	kvDim := uint32(e.kvDim)
	hidden := uint32(e.Spec.HiddenDim)
	nHeads := uint32(e.Spec.NHeads)
	nKV := uint32(e.Spec.NKVHeads)
	hd := uint32(e.Spec.HeadDim)
	rdim := uint32(e.Spec.RotDim)
	maxSeq := uint32(e.maxSeqLen)
	eps := e.Spec.RMSNormEps
	neox := uint32(0)
	if e.Spec.RopeNeoX {
		neox = 1
	}

	// --- 0. Empirically compete Monolithic MIPS-LM vs Decoupled MIPS-LM vs Fused Persistent dp4a W4A8 LM-Head ---
	if e.Spec.FinalSoftCap == 0 && (e.useMIPSLM || (e.useI8Prefill && e.lmHead.PtrW4 != 0 && dim <= 4096 && dim%128 == 0)) {
		ctrl := e.hCtrl.Int32s()
		ctrl[0] = 100
		ctrl[1] = 0
		ctrl[2] = 1
		_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
		e.launchEmbed(e.tokEmb, e.dCtrl, e.dX, dim, e.Spec.EmbedScale, 1)
		_ = driver.StreamSynchronize(e.stream)
		if e.useMIPSLM {
			// Run once to seed hot ring with real winner, then compete interleaved!
			e.launchLMHeadMIPSMonolithic(dim, eps)
			_ = driver.StreamSynchronize(e.stream)
			e.tunePlan.UseDecoupledMIPS = competeGraphs(1, 5,
				func(_ *cudaLayer) { e.launchLMHeadMIPSMonolithic(dim, eps) },
				func(_ *cudaLayer) { e.launchLMHeadMIPSDecoupled(dim, eps) },
			) == 1
		}
		if e.useI8Prefill && e.lmHead.PtrW4 != 0 && dim <= 4096 && dim%128 == 0 {
			baselineLM := func(_ *cudaLayer) {
				e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1)
				e.launchMatVecI8Slim(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, 1, 3, 1)
				e.launchArgMaxBatchF16(e.dLogits, e.dArgMax, uint32(e.lmHead.Rows), 1)
			}
			if e.useMIPSLM {
				baselineLM = func(_ *cudaLayer) { e.launchLMHeadMIPS(dim, eps) }
			}
			e.tunePlan.UseFusedW4LMHead = competeGraphs(1, 5,
				baselineLM,
				func(_ *cudaLayer) { e.launchLMHeadW4ArgMax(e.lmHead, dim, eps, false) },
			) == 1
		}
	}

	// --- 0b. Empirically compete B=1 dp4a W4A8 MatVecs vs Reg16x8 MMA BEFORE Megakernel vs B1-W4A8Graph ---
	if e.useI8Prefill && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 &&
		cl.wo.PtrW4 != 0 && cl.w1.PtrW4 != 0 && cl.w2.PtrW4 != 0 && cl.w3.PtrW4 != 0 {
		ctrl := e.hCtrl.Int32s()
		ctrl[0] = 100
		ctrl[1] = 0
		ctrl[2] = 1
		_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
		e.launchEmbed(e.tokEmb, e.dCtrl, e.dX, dim, e.Spec.EmbedScale, 1)
		e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1)
		_ = driver.StreamSynchronize(e.stream)

		if dim <= 4096 && dim%128 == 0 && qDim%16 == 0 && kvDim%16 == 0 {
			e.tunePlan.UseB1Dp4aQKV = competeGraphs(burstLayers, 2,
				func(l *cudaLayer) { e.launchMatVecW4A8QKVReg8(l, e.dXFP16, e.dXScale, 1) },
				func(l *cudaLayer) { e.launchMatVecW4A8B1QKV(l, e.dXFP16, e.dXScale) },
			) == 1
		}
		if !e.Spec.UseGeGLU && dim <= 4096 && dim%128 == 0 && hidden <= 16384 && hidden%256 == 0 {
			e.tunePlan.UseB1Dp4aDualGU = competeGraphs(burstLayers, 2,
				func(l *cudaLayer) { e.launchMatVecW4A8DualGateUpSwiGLU8(l, e.dXFP16, e.dXScale, 1) },
				func(l *cudaLayer) { e.launchMatVecW4A8B1DualGU(l, e.dXFP16, e.dXScale) },
			) == 1
		}
		if qDim%128 == 0 && !cl.postAttnNorm.Present {
			e.launchQuantF32ToI8(e.dQ, e.dXFP16, e.dXScale, qDim, 1)
			_ = driver.StreamSynchronize(e.stream)
			e.tunePlan.UseB1Dp4aWo = competeGraphs(burstLayers, 2,
				func(l *cudaLayer) { e.launchMatVecI8Slim(l.wo, l.bo, e.dXFP16, e.dXScale, e.dXB, 1, 0, 1) },
				func(l *cudaLayer) { e.launchMatVecW4A8B1(l.wo, l.bo, e.dXFP16, e.dXScale, e.dXB, 0) },
			) == 1
		}
		if hidden%128 == 0 && !cl.postFFNNorm.Present {
			e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 1)
			_ = driver.StreamSynchronize(e.stream)
			e.tunePlan.UseB1Dp4aW2 = competeGraphs(burstLayers, 2,
				func(l *cudaLayer) { e.launchMatVecI8Slim(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dXB, 1, 0, 1) },
				func(l *cudaLayer) { e.launchMatVecW4A8B1(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dXB, 0) },
			) == 1
		}
	}

	// --- 1. Discover optimal B=1 W4G128 Megakernel Occupancy & Split-K Attention Crossover ---
	if e.useMegakernel && e.megakernelMode == 3 && e.maxSeqLen >= 32 {
		ctrl := e.hCtrl.Int32s()
		ctrl[0] = 1
		ctrl[1] = 16
		ctrl[2] = 17
		ctrl[3] = 0
		ctrl[4] = 0
		ctrl[5] = 0
		_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
		e.launchEmbed(e.tokEmb, e.dCtrl, e.dX, dim, e.Spec.EmbedScale, 1)

		// Hardware-safe cooperative grid occupancy: megakernel_decode_w4g128 uses 80 regs x 256 threads
		// (= 20,480 regs/CTA -> max 3 CTAs/SM on 65,536-reg SM) and 18,560 B SMEM (-> max 3 CTAs/SM on 64KB SMEM).
		// Test interleaved forward+reverse at mid-context (seq=min(128, maxSeq-1)) so attention & GEMM are both active!
		probeSeq := uint32(128)
		if int(probeSeq) >= e.maxSeqLen {
			probeSeq = uint32(e.maxSeqLen - 1)
		}
		ctrl[1] = int32(probeSeq - 1)
		ctrl[2] = int32(probeSeq)
		_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
		var ctaCands []int
		for _, ctas := range []int{1, 2, 3} {
			if e.Spec.NHeads <= e.Info.MultiProcessorCount*ctas {
				ctaCands = append(ctaCands, ctas)
			}
		}
		if len(ctaCands) > 0 {
			// 10 warmups across all CTA candidates to lock steady-state L2/boost clocks before interleaved timing
			for w := 0; w < 10; w++ {
				for _, ctas := range ctaCands {
					e.tunePlan.W4CTAsPerSM = ctas
					e.launchMegakernel(dim, qDim, kvDim, hidden, nHeads, nKV, hd, rdim, maxSeq, neox, eps, false, true)
				}
			}
			_ = driver.StreamSynchronize(e.stream)
			ctaSamples := make([][]float32, len(ctaCands))
			for r := 0; r < 5; r++ {
				for i, ctas := range ctaCands {
					e.tunePlan.W4CTAsPerSM = ctas
					_ = driver.EventRecord(evStart, e.stream)
					e.launchMegakernel(dim, qDim, kvDim, hidden, nHeads, nKV, hd, rdim, maxSeq, neox, eps, false, true)
					_ = driver.EventRecord(evEnd, e.stream)
					_ = driver.EventSynchronize(evEnd)
					if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
						ctaSamples[i] = append(ctaSamples[i], ms)
					}
				}
				for i := len(ctaCands) - 1; i >= 0; i-- {
					e.tunePlan.W4CTAsPerSM = ctaCands[i]
					_ = driver.EventRecord(evStart, e.stream)
					e.launchMegakernel(dim, qDim, kvDim, hidden, nHeads, nKV, hd, rdim, maxSeq, neox, eps, false, true)
					_ = driver.EventRecord(evEnd, e.stream)
					_ = driver.EventSynchronize(evEnd)
					if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
						ctaSamples[i] = append(ctaSamples[i], ms)
					}
				}
			}
			bestCTAs := ctaCands[0]
			bestMs := float32(1e30)
			for i, ctas := range ctaCands {
				if m := medianF32(ctaSamples[i]); m < bestMs {
					bestMs = m
					bestCTAs = ctas
				}
			}
			e.tunePlan.W4CTAsPerSM = bestCTAs
		}

		// Empirically discover Split-K attention crossover seqLen (instead of hardcoded 160)!
		if e.maxSeqLen >= 256 {
			discoveredSplit := uint32(384)
			for _, seq := range []uint32{64, 128, 192, 256, 384} {
				if int(seq) >= e.maxSeqLen {
					break
				}
				ctrl[0] = 1
				ctrl[1] = int32(seq - 1)
				ctrl[2] = int32(seq)
				_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
				e.tunePlan.SplitKAttnSeq = 1 << 20 // force Split-K OFF
				msOff := timeGPU(2, func() {
					e.launchMegakernel(dim, qDim, kvDim, hidden, nHeads, nKV, hd, rdim, maxSeq, neox, eps, false, true)
				})
				e.tunePlan.SplitKAttnSeq = 1 // force Split-K ON
				msOn := timeGPU(2, func() {
					e.launchMegakernel(dim, qDim, kvDim, hidden, nHeads, nKV, hd, rdim, maxSeq, neox, eps, false, true)
				})
				if msOn < msOff {
					discoveredSplit = seq
					break
				}
			}
			e.tunePlan.SplitKAttnSeq = discoveredSplit
		}

		// Empirically compete CUDA-Graphed Megakernel-W4G128 vs CUDA-Graphed B=1 W4A8 Reg8 + MIPS-LM!
		// Zero hardcoded GPU assumptions: whichever runs faster in steady-state CUDA Graph replay wins!
		if e.useGraphs && e.canB1W4A8Graph() {
			ctrl[0] = 100
			ctrl[1] = int32(probeSeq - 1)
			ctrl[2] = int32(probeSeq)
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			capB1 := func(useW4 bool) (driver.Graph, driver.GraphExec, bool) {
				e.tunePlan.UseB1W4A8Graph = useW4
				if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err != nil {
					return 0, 0, false
				}
				e.enqueueDecodePass(true)
				g, err := driver.StreamEndCapture(e.stream)
				if err != nil {
					return 0, 0, false
				}
				ex, err := driver.GraphInstantiate(g)
				if err != nil {
					driver.GraphDestroy(g)
					return 0, 0, false
				}
				return g, ex, true
			}
			gMPK, exMPK, okMPK := capB1(false)
			gW4, exW4, okW4 := capB1(true)
			if okMPK && okW4 {
				for w := 0; w < 10; w++ {
					_ = driver.GraphLaunch(exMPK, e.stream)
					_ = driver.GraphLaunch(exW4, e.stream)
				}
				_ = driver.StreamSynchronize(e.stream)
				var sMPK, sW4 []float32
				for r := 0; r < 5; r++ {
					_ = driver.EventRecord(evStart, e.stream)
					_ = driver.GraphLaunch(exMPK, e.stream)
					_ = driver.EventRecord(evEnd, e.stream)
					_ = driver.EventSynchronize(evEnd)
					if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
						sMPK = append(sMPK, ms)
					}
					_ = driver.EventRecord(evStart, e.stream)
					_ = driver.GraphLaunch(exW4, e.stream)
					_ = driver.EventRecord(evEnd, e.stream)
					_ = driver.EventSynchronize(evEnd)
					if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
						sW4 = append(sW4, ms)
					}
					_ = driver.EventRecord(evStart, e.stream)
					_ = driver.GraphLaunch(exW4, e.stream)
					_ = driver.EventRecord(evEnd, e.stream)
					_ = driver.EventSynchronize(evEnd)
					if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
						sW4 = append(sW4, ms)
					}
					_ = driver.EventRecord(evStart, e.stream)
					_ = driver.GraphLaunch(exMPK, e.stream)
					_ = driver.EventRecord(evEnd, e.stream)
					_ = driver.EventSynchronize(evEnd)
					if ms, err := driver.EventElapsedTime(evStart, evEnd); err == nil && ms > 0 {
						sMPK = append(sMPK, ms)
					}
				}
				e.tunePlan.UseB1W4A8Graph = medianF32(sW4) < medianF32(sMPK)
			} else {
				e.tunePlan.UseB1W4A8Graph = false
			}
			if exMPK != 0 {
				driver.GraphExecDestroy(exMPK)
			}
			if gMPK != 0 {
				driver.GraphDestroy(gMPK)
			}
			if exW4 != 0 {
				driver.GraphExecDestroy(exW4)
			}
			if gW4 != 0 {
				driver.GraphDestroy(gW4)
			}
		}
		e.ResetKV()
	}

	// --- 2. Discover optimal W4A8 Multi-Seq & Prefill Dispatch across ALL batch regimes (B=16, 32, 64, 512) ---
	if e.useI8Prefill && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 &&
		cl.wo.PtrW4 != 0 && cl.w1.PtrW4 != 0 && cl.w2.PtrW4 != 0 && cl.w3.PtrW4 != 0 {
		// Prime dX with REAL non-zero token embeddings for B=64 so activations match real inference!
		hToks := e.hToks.Int32s()
		for i := 0; i < 64; i++ {
			hToks[i] = int32((100 + i*17) % e.Spec.VocabSize)
		}
		_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, 64*4, e.stream)
		e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, 64)
		e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
		_ = driver.StreamSynchronize(e.stream)

		// 2a. B=16 Interleaved Tournament
		if qDim%16 == 0 && kvDim%16 == 0 {
			cands := []func(*cudaLayer){
				func(l *cudaLayer) { e.launchMatVecW4A8QKVReg16(l, e.dXFP16, e.dXScale, 16) },
			}
			modes := []int{0}
			if qDim%64 == 0 && kvDim%64 == 0 {
				cands = append(cands, func(l *cudaLayer) { e.launchMatVecW4A8QKV16(l, e.dXFP16, e.dXScale, 16) })
				modes = append(modes, 1)
			}
			cands = append(cands, func(l *cudaLayer) {
				e.launchMatVecI8SlimForceTC(l.wq, l.bq, e.dXFP16, e.dXScale, e.dQ, 16, 0, 1)
				e.launchMatVecI8SlimForceTC(l.wk, l.bk, e.dXFP16, e.dXScale, e.dK, 16, 0, 1)
				e.launchMatVecI8SlimForceTC(l.wv, l.bv, e.dXFP16, e.dXScale, e.dV, 16, 0, 1)
			})
			modes = append(modes, 2)
			e.tunePlan.QKV16Mode = modes[competeGraphs(burstLayers, 2, cands...)]
		}
		if hidden%16 == 0 && !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
			e.tunePlan.UseDualGateUp8 = competeGraphs(burstLayers, 2,
				func(l *cudaLayer) {
					e.launchMatVecW4A8GateUpReg8(l, e.dXFP16, e.dXScale, 8)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 8)
				},
				func(l *cudaLayer) {
					e.launchMatVecW4A8DualGateUpSwiGLU8(l, e.dXFP16, e.dXScale, 8)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 8)
				},
			) == 1
		}
		if hidden%16 == 0 {
			if e.tunePlan.UseDualGateUp8 && !e.Spec.UseGeGLU {
				// Keep B=9..16 bit-exact with B=1..8 DualGateUp (both use KSlices=8 in-register SwiGLU -> Had32!)
				e.tunePlan.GateUp16Mode = 3
			} else {
				cands := []func(*cudaLayer){
					func(l *cudaLayer) {
						e.launchMatVecW4A8GateUpReg16(l, e.dXFP16, e.dXScale, 16)
						e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 16)
					},
				}
				modes := []int{0}
				if hidden%64 == 0 {
					cands = append(cands, func(l *cudaLayer) {
						e.launchMatVecW4A8GateUp16(l, e.dXFP16, e.dXScale, 16)
						e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 16)
					})
					modes = append(modes, 1)
				}
				cands = append(cands, func(l *cudaLayer) {
					e.launchMatVecI8SlimForceTC(l.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, 16, 3, 1)
					e.launchMatVecI8SlimForceTC(l.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, 16, 3, 1)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 16)
				})
				modes = append(modes, 2)
				e.tunePlan.GateUp16Mode = modes[competeGraphs(burstLayers, 2, cands...)]
			}
		}
		e.tunePlan.UseWoReg16 = competeGraphs(burstLayers, 2,
			func(l *cudaLayer) { e.launchMatVecI8Slim(l.wo, l.bo, e.dXFP16, e.dXScale, e.dX, 16, 1, 1) },
			func(l *cudaLayer) { e.launchMatVecI8SlimForceTC(l.wo, l.bo, e.dXFP16, e.dXScale, e.dX, 16, 1, 1) },
		) == 0
		e.tunePlan.UseW2Reg16 = competeGraphs(burstLayers, 2,
			func(l *cudaLayer) { e.launchMatVecI8Slim(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, 16, 1, 1) },
			func(l *cudaLayer) { e.launchMatVecI8SlimForceTC(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, 16, 1, 1) },
		) == 0

		// 2b. B=32 Interleaved Tournament (complete FFN incl. RMSNormI8 so dXFP16 matches real inference!)
		if qDim%64 == 0 && kvDim%64 == 0 {
			e.tunePlan.UseQKVReg32 = competeGraphs(burstLayers, 2,
				func(l *cudaLayer) { e.launchMatVecW4A8QKVReg32(l, e.dXFP16, e.dXScale, 32) },
				func(l *cudaLayer) { e.launchMatVecW4A8QKV64(l, e.dXFP16, e.dXScale, 32) },
			) == 0
		}
		if hidden%16 == 0 {
			// Interleaved forward+reverse full-model CUDA Graph tournament (cancels boost/thermal drift!)
			cands := []func(*cudaLayer){
				func(l *cudaLayer) {
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 32)
					e.launchMatVecI8SlimForceTC(l.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, 32, 3, 1)
					e.launchMatVecI8SlimForceTC(l.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, 32, 3, 1)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 32)
				},
				func(l *cudaLayer) {
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 32)
					e.launchMatVecW4A8GateUpReg32(l, e.dXFP16, e.dXScale, 32)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 32)
				},
			}
			modes := []int{0, 1}
			if hidden%64 == 0 {
				cands = append(cands, func(l *cudaLayer) {
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 32)
					e.launchMatVecW4A8GateUp64(l, e.dXFP16, e.dXScale, 32)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 32)
				})
				modes = append(modes, 2)
			}
			if !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
				cands = append(cands, func(l *cudaLayer) {
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 32)
					e.launchMatVecW4A8DualGateUpSwiGLU32(l, e.dXFP16, e.dXScale, 32)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 32)
				})
				modes = append(modes, 3)
			}
			e.tunePlan.GateUp32Mode = modes[competeGraphs(len(e.layers), 2, cands...)]
		}
		{
			cands := []func(*cudaLayer){
				func(l *cudaLayer) {
					e.launchMatVecI8Slim(l.wo, l.bo, e.dXFP16, e.dXScale, e.dX, 32, 1, 1)
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 32)
				},
			}
			skList := []uint32{0} // 0 sentinel = Reg32
			if !cl.bo.Present {
				for _, sk := range e.paretoSplitKCandidates(uint32(cl.wo.Rows), uint32(cl.wo.Cols), 32) {
					skVal := sk
					cands = append(cands, func(l *cudaLayer) {
						e.launchMatVecI8SlimForceTC(l.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, 32, 3, skVal)
						e.launchSplitKAddRMSNormI8(e.dX, e.dHB, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, 32, dim, skVal, eps)
					})
					skList = append(skList, skVal)
				}
			}
			win := skList[competeGraphs(burstLayers, 2, cands...)]
			if win == 0 {
				e.tunePlan.UseWoReg32 = true
				e.tunePlan.WoSplitK32 = 1
			} else {
				e.tunePlan.UseWoReg32 = false
				e.tunePlan.WoSplitK32 = win
			}
		}
		{
			cands := []func(*cudaLayer){
				func(l *cudaLayer) {
					e.launchMatVecI8Slim(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, 32, 1, 1)
					e.launchRMSNormI8(e.dX, l.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 32)
				},
			}
			skList := []uint32{0}
			for _, sk := range e.paretoSplitKCandidates(uint32(cl.w2.Rows), uint32(cl.w2.Cols), 32) {
				skVal := sk
				cands = append(cands, func(l *cudaLayer) {
					e.launchMatVecI8SlimForceTC(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, 32, 3, skVal)
					e.launchSplitKAddRMSNormI8(e.dX, e.dHB, l.attnNorm.Ptr, e.dXFP16, e.dXScale, 32, dim, skVal, eps)
				})
				skList = append(skList, skVal)
			}
			win := skList[competeGraphs(burstLayers, 2, cands...)]
			if win == 0 {
				e.tunePlan.UseW2Reg32 = true
				e.tunePlan.W2SplitK32 = 1
			} else {
				e.tunePlan.UseW2Reg32 = false
				e.tunePlan.W2SplitK32 = win
			}
		}

		// 2c. B=64 Interleaved Forward+Reverse Cold-DRAM Tournament (re-seed clean dX; full model for GateUp64!)
		e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, 64)
		e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
		_ = driver.StreamSynchronize(e.stream)
		b64Layers := 12
		if len(e.layers) < b64Layers {
			b64Layers = len(e.layers)
		}
		if qDim%64 == 0 && kvDim%64 == 0 {
			e.tunePlan.QKV64Mode = competeGraphs(b64Layers, 2,
				func(l *cudaLayer) { e.launchMatVecW4A8QKV64(l, e.dXFP16, e.dXScale, 64) },
				func(l *cudaLayer) { e.launchMatVecW4A8QKVReg64(l, e.dXFP16, e.dXScale, 64) },
				func(l *cudaLayer) {
					e.launchMatVecI8SlimForceTC(l.wq, l.bq, e.dXFP16, e.dXScale, e.dQ, 64, 0, 1)
					e.launchMatVecI8SlimForceTC(l.wk, l.bk, e.dXFP16, e.dXScale, e.dK, 64, 0, 1)
					e.launchMatVecI8SlimForceTC(l.wv, l.bv, e.dXFP16, e.dXScale, e.dV, 64, 0, 1)
				},
			)
		}
		if hidden%16 == 0 {
			cands := []func(*cudaLayer){
				func(l *cudaLayer) {
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
					e.launchMatVecI8SlimForceTC(l.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, 64, 3, 1)
					e.launchMatVecI8SlimForceTC(l.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, 64, 3, 1)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 64)
				},
			}
			modes := []int{0}
			if hidden%64 == 0 {
				cands = append(cands, func(l *cudaLayer) {
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
					e.launchMatVecW4A8GateUp64(l, e.dXFP16, e.dXScale, 64)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 64)
				})
				modes = append(modes, 1)
			}
			cands = append(cands, func(l *cudaLayer) {
				e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
				e.launchMatVecW4A8GateUpReg64(l, e.dXFP16, e.dXScale, 64)
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, 64)
			})
			modes = append(modes, 2)
			if !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
				cands = append(cands, func(l *cudaLayer) {
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
					e.launchMatVecW4A8DualGateUpSwiGLU64(l, e.dXFP16, e.dXScale, 64)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 64)
				})
				modes = append(modes, 3)
				cands = append(cands, func(l *cudaLayer) {
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
					e.launchMatVecW4A8FlashFFN64(l, e.dXFP16, e.dXScale, 64)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 64)
				})
				modes = append(modes, 4)
			}
			e.tunePlan.GateUp64Mode = modes[competeGraphs(len(e.layers), 2, cands...)]
		}
		if !cl.bo.Present {
			cands := []func(*cudaLayer){
				func(l *cudaLayer) {
					e.launchMatVecI8SlimForceTC(l.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, 64, 1, 1)
					e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
				},
			}
			skList := []uint32{1}
			for _, sk := range e.paretoSplitKCandidates(uint32(cl.wo.Rows), uint32(cl.wo.Cols), 64) {
				if sk <= 1 {
					continue
				}
				skVal := sk
				cands = append(cands, func(l *cudaLayer) {
					e.launchMatVecI8SlimForceTC(l.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, 64, 3, skVal)
					e.launchSplitKAddRMSNormI8(e.dX, e.dHB, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, 64, dim, skVal, eps)
				})
				skList = append(skList, skVal)
			}
			cands = append(cands, func(l *cudaLayer) {
				e.launchMatVecW4A8StreamK(l.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, 64, 1)
				e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
			})
			skList = append(skList, 999) // Stream-K sentinel
			win := skList[competeGraphs(b64Layers, 2, cands...)]
			if win == 999 {
				e.tunePlan.UseWoStreamK64 = true
				e.tunePlan.WoSplitK64 = 2
			} else {
				e.tunePlan.UseWoStreamK64 = false
				e.tunePlan.WoSplitK64 = win
			}
		}
		{
			cands := []func(*cudaLayer){
				func(l *cudaLayer) {
					e.launchMatVecI8SlimForceTC(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, 64, 1, 1)
					e.launchRMSNormI8(e.dX, l.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
				},
			}
			skList := []uint32{1}
			for _, sk := range e.paretoSplitKCandidates(uint32(cl.w2.Rows), uint32(cl.w2.Cols), 64) {
				if sk <= 1 {
					continue
				}
				skVal := sk
				cands = append(cands, func(l *cudaLayer) {
					e.launchMatVecI8SlimForceTC(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, 64, 3, skVal)
					e.launchSplitKAddRMSNormI8(e.dX, e.dHB, l.attnNorm.Ptr, e.dXFP16, e.dXScale, 64, dim, skVal, eps)
				})
				skList = append(skList, skVal)
			}
			cands = append(cands, func(l *cudaLayer) {
				e.launchMatVecW4A8StreamK(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, 64, 1)
				e.launchRMSNormI8(e.dX, l.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
			})
			skList = append(skList, 999)
			win := skList[competeGraphs(b64Layers, 2, cands...)]
			if win == 999 {
				e.tunePlan.UseW2StreamK64 = true
				e.tunePlan.W2SplitK64 = 2
			} else {
				e.tunePlan.UseW2StreamK64 = false
				e.tunePlan.W2SplitK64 = win
			}
		}

		// 2d. Prefill (B=512) Interleaved Tournament (compete 64x64 vs 64x128 directly without locking out GateUp128!)
		if cl.w1.PtrI8 == 0 && MaxPrefillBatch >= 128 {
			prefillB := uint32(MaxPrefillBatch)
			for i := 0; i < int(prefillB); i++ {
				hToks[i] = int32((100 + i*17) % e.Spec.VocabSize)
			}
			_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(prefillB)*4, e.stream)
			e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, prefillB)
			e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, prefillB)
			_ = driver.StreamSynchronize(e.stream)

			// Compete full 4-way GateUp directly (TC64 unfused, TC128 unfused, GateUp64, GateUp128) so 64x128 is never locked out!
			if hidden%64 == 0 {
				winGU := competeGraphs(burstLayers, 2,
					func(l *cudaLayer) {
						e.launchMatVecI8CachedTile(l.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, prefillB, 3, 1, false)
						e.launchMatVecI8CachedTile(l.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, prefillB, 3, 1, false)
					},
					func(l *cudaLayer) {
						e.launchMatVecI8CachedTile(l.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, prefillB, 3, 1, true)
						e.launchMatVecI8CachedTile(l.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, prefillB, 3, 1, true)
					},
					func(l *cudaLayer) { e.launchMatVecW4A8GateUp64(l, e.dXFP16, e.dXScale, prefillB) },
					func(l *cudaLayer) { e.launchMatVecW4A8GateUp128(l, e.dXFP16, e.dXScale, prefillB) },
				)
				e.tunePlan.UsePrefill128 = (winGU == 1 || winGU == 3)
				e.tunePlan.UsePrefillGateUp128 = (winGU == 3)
				e.tunePlan.UsePrefillGateUp64 = (winGU == 2)
			} else {
				e.tunePlan.UsePrefill128 = competeGraphs(burstLayers, 2,
					func(l *cudaLayer) { e.launchMatVecI8CachedTile(l.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, prefillB, 3, 1, false) },
					func(l *cudaLayer) { e.launchMatVecI8CachedTile(l.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, prefillB, 3, 1, true) },
				) == 1
				e.tunePlan.UsePrefillGateUp128 = false
				e.tunePlan.UsePrefillGateUp64 = false
			}
			// Wave v35: Compete Ping-Pong Pipelined Flash-FFN 64x64 + Had32 head-to-head vs winning GateUp + SwiGLU!
			if !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
				tmpI8 := e.dHB2
				tmpSc := e.dXB
				e.tunePlan.UsePrefillFlashFFN = competeGraphs(burstLayers, 2,
					func(l *cudaLayer) {
						if e.tunePlan.UsePrefill128 && e.tunePlan.UsePrefillGateUp128 {
							e.launchMatVecW4A8GateUp128(l, e.dXFP16, e.dXScale, prefillB)
						} else if !e.tunePlan.UsePrefill128 && e.tunePlan.UsePrefillGateUp64 {
							e.launchMatVecW4A8GateUp64(l, e.dXFP16, e.dXScale, prefillB)
						} else {
							e.launchMatVecI8CachedTile(l.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, prefillB, 3, 1, e.tunePlan.UsePrefill128)
							e.launchMatVecI8CachedTile(l.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, prefillB, 3, 1, e.tunePlan.UsePrefill128)
						}
						e.launchSwiGLUI8IO(e.dHB, e.dHB2, tmpI8, tmpSc, hidden, prefillB)
					},
					func(l *cudaLayer) {
						e.launchMatVecW4A8FlashFFN64(l, e.dXFP16, e.dXScale, prefillB)
						e.launchHad32QuantF16ToI8(e.dHB, tmpI8, tmpSc, hidden, prefillB)
					},
				) == 1
			} else {
				e.tunePlan.UsePrefillFlashFFN = false
			}

			if qDim%64 == 0 && kvDim%64 == 0 {
				e.tunePlan.UsePrefillQKV = competeGraphs(burstLayers, 2,
					func(l *cudaLayer) {
						e.launchMatVecI8CachedTile(l.wq, l.bq, e.dXFP16, e.dXScale, e.dQ, prefillB, 0, 1, e.tunePlan.UsePrefill128)
						e.launchMatVecI8CachedTile(l.wk, l.bk, e.dXFP16, e.dXScale, e.dK, prefillB, 0, 1, e.tunePlan.UsePrefill128)
						e.launchMatVecI8CachedTile(l.wv, l.bv, e.dXFP16, e.dXScale, e.dV, prefillB, 0, 1, e.tunePlan.UsePrefill128)
					},
					func(l *cudaLayer) {
						if e.tunePlan.UsePrefill128 {
							e.launchMatVecW4A8QKV128(l, e.dXFP16, e.dXScale, prefillB)
						} else {
							e.launchMatVecW4A8QKV64(l, e.dXFP16, e.dXScale, prefillB)
						}
					},
				) == 1
			} else {
				e.tunePlan.UsePrefillQKV = false
			}

			maxBuf := uint64(MaxPrefillBatch) * uint64(e.Spec.HiddenDim) * 4
			if !cl.bo.Present && uint64(prefillB)*uint64(dim)*2 <= maxBuf {
				cands := []func(*cudaLayer){
					func(l *cudaLayer) {
						e.launchMatVecI8CachedTile(l.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, prefillB, 1, 1, e.tunePlan.UsePrefill128)
						e.launchRMSNormI8(e.dX, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, prefillB)
					},
				}
				skVals := []uint32{0} // 0 = unfused mode=1
				for _, sk := range []uint32{1, 2, 3} {
					if uint64(sk)*uint64(prefillB)*uint64(dim)*2 > maxBuf || uint32(cl.wo.Cols)/128 < sk {
						continue
					}
					skV := sk
					cands = append(cands, func(l *cudaLayer) {
						e.launchMatVecI8CachedTile(l.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, prefillB, 3, skV, e.tunePlan.UsePrefill128)
						e.launchSplitKAddRMSNormI8(e.dX, e.dHB, l.ffnNorm.Ptr, e.dXFP16, e.dXScale, prefillB, dim, skV, eps)
					})
					skVals = append(skVals, skV)
				}
				win := skVals[competeGraphs(burstLayers, 2, cands...)]
				if win == 0 {
					e.tunePlan.UsePrefillFusedEpi = false
					e.tunePlan.WoPrefillSplitK = 1
					e.tunePlan.W2PrefillSplitK = 1
				} else {
					e.tunePlan.UsePrefillFusedEpi = true
					e.tunePlan.WoPrefillSplitK = win
					w2Cands := []func(*cudaLayer){}
					w2SKs := []uint32{}
					for _, sk := range []uint32{1, 2, 3} {
						if uint64(sk)*uint64(prefillB)*uint64(dim)*2 > maxBuf || uint32(cl.w2.Cols)/128 < sk {
							continue
						}
						skV := sk
						w2Cands = append(w2Cands, func(l *cudaLayer) {
							e.launchMatVecI8CachedTile(l.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, prefillB, 3, skV, e.tunePlan.UsePrefill128)
							e.launchSplitKAddRMSNormI8(e.dX, e.dHB, l.attnNorm.Ptr, e.dXFP16, e.dXScale, prefillB, dim, skV, eps)
						})
						w2SKs = append(w2SKs, skV)
					}
					if len(w2Cands) > 0 {
						e.tunePlan.W2PrefillSplitK = w2SKs[competeGraphs(burstLayers, 2, w2Cands...)]
					} else {
						e.tunePlan.W2PrefillSplitK = 1
					}
				}
			} else {
				e.tunePlan.UsePrefillFusedEpi = false
				e.tunePlan.WoPrefillSplitK = 1
				e.tunePlan.W2PrefillSplitK = 1
			}
		}

		// 2e. Split-Regime Multi-Seq Decode Attention (B<=16, B=17..32, B=33..64): 3-way competition!
		//     0 = 8-warp split GQA (.minnctapersm 3) | 1 = Tensor-Core XQA | 2 = 4-warp high-occupancy W4 GQA (.minnctapersm 2)
		if e.kvDType == kvcache.DTypeF16 && len(e.layerKVDType) > 0 && e.layerKVDType[0] == kvcache.DTypeF16 && hd == 128 &&
			nHeads/nKV >= 4 && e.maxSeqLen >= 2048 {
			cap8 := uint32(e.maxSeqLen / 8)
			if cap8 > 256 {
				cap8 = 256
			}
			cap32 := uint32(e.maxSeqLen / 32)
			if cap32 > 64 {
				cap32 = 64
			}
			cap64 := uint32(e.maxSeqLen / 64)
			if cap64 > 32 {
				cap64 = 32
			}
			needSlots := int(8 * cap8)
			if int(32*cap32) > needSlots {
				needSlots = int(32 * cap32)
			}
			if int(64*cap64) > needSlots {
				needSlots = int(64 * cap64)
			}
			_ = e.ensureKVCapacity(needSlots)
			seq8 := uint32(64)
			if seq8 > cap8 {
				seq8 = cap8
			}
			ctrl := e.hCtrl.Int32s()
			ctrl[0] = 1
			ctrl[1] = int32(seq8 - 1)
			ctrl[2] = int32(seq8)
			ctrl[3] = 0
			ctrl[4] = 0
			ctrl[5] = 0
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			_ = driver.StreamSynchronize(e.stream)

			// Low concurrency (B=8)
			lA, lB, lC := 0, 0, 0
			winSmall := competeGraphs(burstLayers, 2,
				func(_ *cudaLayer) {
					e.tunePlan.UseTCAttnDecSmall = false
					e.tunePlan.UseW4AttnDecSmall = false
					e.launchAttnDecodeMultiSeq(lA%len(e.layers), nHeads, nKV, hd, cap8, e.Spec.AttnScale, 8)
					lA++
				},
				func(_ *cudaLayer) {
					e.tunePlan.UseTCAttnDecSmall = true
					e.tunePlan.UseW4AttnDecSmall = false
					e.launchAttnDecodeMultiSeq(lB%len(e.layers), nHeads, nKV, hd, cap8, e.Spec.AttnScale, 8)
					lB++
				},
				func(_ *cudaLayer) {
					e.tunePlan.UseTCAttnDecSmall = false
					e.tunePlan.UseW4AttnDecSmall = true
					e.launchAttnDecodeMultiSeq(lC%len(e.layers), nHeads, nKV, hd, cap8, e.Spec.AttnScale, 8)
					lC++
				},
			)
			e.tunePlan.UseTCAttnDecSmall = (winSmall == 1)
			e.tunePlan.UseW4AttnDecSmall = (winSmall == 2)

			// Mid concurrency (B=32)
			ctrl[1] = int32(cap32 - 1)
			ctrl[2] = int32(cap32)
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			_ = driver.StreamSynchronize(e.stream)
			lA, lB, lC = 0, 0, 0
			win := competeGraphs(len(e.layers), 2,
				func(_ *cudaLayer) {
					e.tunePlan.UseTCAttnDec = false
					e.tunePlan.UseW4AttnDec = false
					e.launchAttnDecodeMultiSeq(lA%len(e.layers), nHeads, nKV, hd, cap32, e.Spec.AttnScale, 32)
					lA++
				},
				func(_ *cudaLayer) {
					e.tunePlan.UseTCAttnDec = true
					e.tunePlan.UseW4AttnDec = false
					e.launchAttnDecodeMultiSeq(lB%len(e.layers), nHeads, nKV, hd, cap32, e.Spec.AttnScale, 32)
					lB++
				},
				func(_ *cudaLayer) {
					e.tunePlan.UseTCAttnDec = false
					e.tunePlan.UseW4AttnDec = true
					e.launchAttnDecodeMultiSeq(lC%len(e.layers), nHeads, nKV, hd, cap32, e.Spec.AttnScale, 32)
					lC++
				},
			)
			e.tunePlan.UseTCAttnDec = (win == 1)
			e.tunePlan.UseW4AttnDec = (win == 2)

			// High concurrency (B=64)
			ctrl[1] = int32(cap64 - 1)
			ctrl[2] = int32(cap64)
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			_ = driver.StreamSynchronize(e.stream)
			lA, lB, lC = 0, 0, 0
			win64 := competeGraphs(len(e.layers), 2,
				func(_ *cudaLayer) {
					e.tunePlan.UseTCAttnDec64 = false
					e.tunePlan.UseW4AttnDec64 = false
					e.launchAttnDecodeMultiSeq(lA%len(e.layers), nHeads, nKV, hd, cap64, e.Spec.AttnScale, 64)
					lA++
				},
				func(_ *cudaLayer) {
					e.tunePlan.UseTCAttnDec64 = true
					e.tunePlan.UseW4AttnDec64 = false
					e.launchAttnDecodeMultiSeq(lB%len(e.layers), nHeads, nKV, hd, cap64, e.Spec.AttnScale, 64)
					lB++
				},
				func(_ *cudaLayer) {
					e.tunePlan.UseTCAttnDec64 = false
					e.tunePlan.UseW4AttnDec64 = true
					e.launchAttnDecodeMultiSeq(lC%len(e.layers), nHeads, nKV, hd, cap64, e.Spec.AttnScale, 64)
					lC++
				},
			)
			e.tunePlan.UseTCAttnDec64 = (win64 == 1)
			e.tunePlan.UseW4AttnDec64 = (win64 == 2)
			e.ResetKV()
		}
	}

	e.tunePlan.TuneTimeMs = float64(time.Since(t0).Microseconds()) / 1000.0
	if cachePath != "" {
		_ = os.MkdirAll(filepath.Dir(cachePath), 0o755)
		if data, err := json.MarshalIndent(e.tunePlan, "", "  "); err == nil {
			_ = os.WriteFile(cachePath, data, 0o644)
		}
	}
}

// paretoSplitKCandidates uses an analytical wave-quantization & DRAM-budget filter (Stage 1)
// to prune dominated splitK values before running GPU hardware events, returning only the top <=4 candidates.
func (e *Engine) paretoSplitKCandidates(M, K, B uint32) []uint32 {
	sm := uint32(e.Info.MultiProcessorCount)
	if sm == 0 {
		return []uint32{1}
	}
	tileB := uint32(64)
	if B <= 32 {
		tileB = 32
	}
	baseCTAs := ((B + tileB - 1) / tileB) * ((M + 63) / 64)
	if baseCTAs == 0 {
		return []uint32{1}
	}
	maxSK := uint32(6)
	if K < 4096 {
		maxSK = 4
	}
	if maxK := K / 1024; maxK < maxSK {
		maxSK = maxK
	}
	// Check scratch buffer bound for Split-K FP16 partials inside e.dHB
	hbBytes := uint64(MaxPrefillBatch) * uint64(e.Spec.HiddenDim) * 4
	partBytes := uint64(B) * uint64(M) * 2
	if partBytes > 0 {
		if capSK := uint32(hbBytes / partBytes); capSK < maxSK {
			maxSK = capSK
		}
	}
	if maxSK < 1 {
		return []uint32{1}
	}

	type cand struct {
		sk   uint32
		cost float64
	}
	var all []cand
	for sk := uint32(1); sk <= maxSK; sk++ {
		totalCTAs := baseCTAs * sk
		waves := (totalCTAs + sm - 1) / sm
		// Analytical cost: wave cycles + small linear Split-K reduction overhead
		cost := float64(waves)/float64(sk) + 0.04*float64(sk-1)
		all = append(all, cand{sk: sk, cost: cost})
	}
	// Sort by analytical cost ascending and take top 4 Pareto survivors
	for i := 0; i < len(all); i++ {
		for j := i + 1; j < len(all); j++ {
			if all[j].cost < all[i].cost {
				all[i], all[j] = all[j], all[i]
			}
		}
	}
	limit := 4
	if len(all) < limit {
		limit = len(all)
	}
	out := make([]uint32, limit)
	for i := 0; i < limit; i++ {
		out[i] = all[i].sk
	}
	return out
}
