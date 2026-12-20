package runtime

import (
	"fmt"
	"math"
	"os"
	goruntime "runtime"
	"sort"
	"strings"
	"testing"
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/cuda/ptx"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kvcache"
)

// TestCUDAKernelLabRound2 sweeps the next 3 major measured bottleneck families:
//   - Suite E (reg32, tc64): B=32 Reg-Direct W4A8 (KSlices=2 vs 4!) & B=64 TC 64x64 (Swizzle, MinCTA)
//   - Suite F (norm): Zero-SMEM Register-Cached RMSNormI8, QuantF32ToI8 & Had32Quant (B=1, 8, 32, 64)
//   - Suite G (lmhead): B=1 Fused Persistent dp4a W4A8 LM-Head + In-Register ArgMax vs Prod MIPS-LM & Dense W4A8!
//
// Usage:
//   GO_INFER_LAB=1 GO_INFER_TEST_MODEL=/path/to/Qwen3-4B-Q4_K_M.gguf go test -v -timeout 360s -run TestCUDAKernelLabRound2 ./internal/cuda/runtime
// Optional filter: GO_INFER_LAB_SUITE=reg32|tc64|norm|lmhead
func TestCUDAKernelLabRound2(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Kernel Lab Round 2 sweeps")
	}
	if !driver.Available() {
		t.Skip("no NVIDIA CUDA GPU available")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf")
	}
	suiteFilter := strings.ToLower(os.Getenv("GO_INFER_LAB_SUITE"))
	wantSuite := func(tag string) bool {
		return suiteFilter == "" || strings.Contains(suiteFilter, tag)
	}

	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer gf.Close()

	e, err := Load(gf, Options{MaxSeqLen: 4096, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("CUDA Load: %v", err)
	}
	defer e.Close()

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)

	evS, err := driver.EventCreate(0)
	if err != nil {
		t.Fatalf("EventCreate: %v", err)
	}
	defer driver.EventDestroy(evS)
	evE, err := driver.EventCreate(0)
	if err != nil {
		t.Fatalf("EventCreate: %v", err)
	}
	defer driver.EventDestroy(evE)

	targetSM := e.Info.SMVersion()
	dim := uint32(e.Spec.Dim)
	qDim := uint32(e.qDim)
	hidden := uint32(e.Spec.HiddenDim)
	vocab := uint32(e.Spec.VocabSize)
	eps := e.Spec.RMSNormEps

	fmt.Printf("\n=== CUDA KERNEL LAB ROUND 2 [%s sm_%d | %d SMs | L=%d D=%d H=%d Q=%d V=%d] ===\n",
		e.Info.Name, targetSM, e.Info.MultiProcessorCount, len(e.layers), dim, hidden, qDim, vocab)

	// Populate realistic activations in e.dX (B=64)
	hToks := e.hToks.Int32s()
	for i := 0; i < MaxBatchDecode; i++ {
		hToks[i] = int32(100 + i*11)
	}
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(MaxBatchDecode*4), e.stream)
	e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, uint32(MaxBatchDecode))
	_ = driver.StreamSynchronize(e.stream)

	// Scratch buffers for isolated parity comparisons
	maxElems := int(MaxBatchDecode) * int(hidden)
	dRefOut, err := driver.MemAlloc(uint64(maxElems * 4))
	if err != nil {
		t.Fatalf("MemAlloc dRefOut: %v", err)
	}
	defer driver.MemFree(dRefOut)
	dCandOut, err := driver.MemAlloc(uint64(maxElems * 4))
	if err != nil {
		t.Fatalf("MemAlloc dCandOut: %v", err)
	}
	defer driver.MemFree(dCandOut)
	dRefSc, err := driver.MemAlloc(4096 + uint64(MaxBatchDecode)*uint64(hidden/128)*4)
	if err != nil {
		t.Fatalf("MemAlloc dRefSc: %v", err)
	}
	defer driver.MemFree(dRefSc)
	dCandSc, err := driver.MemAlloc(4096 + uint64(MaxBatchDecode)*uint64(hidden/128)*4)
	if err != nil {
		t.Fatalf("MemAlloc dCandSc: %v", err)
	}
	defer driver.MemFree(dCandSc)

	readF32 := func(ptr driver.DevicePtr, n int) []float32 {
		buf := make([]float32, n)
		_ = driver.StreamSynchronize(e.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&buf[0]), ptr, uint64(n*4))
		return buf
	}
	readBytes := func(ptr driver.DevicePtr, n int) []byte {
		buf := make([]byte, n)
		_ = driver.StreamSynchronize(e.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&buf[0]), ptr, uint64(n))
		return buf
	}
	readI32 := func(ptr driver.DevicePtr, n int) []int32 {
		buf := make([]int32, n)
		_ = driver.StreamSynchronize(e.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&buf[0]), ptr, uint64(n*4))
		return buf
	}
	f16BitsToF32 := func(h uint16) float32 {
		sign := uint32(h>>15) << 31
		exp := uint32((h >> 10) & 0x1f)
		mant := uint32(h & 0x3ff)
		if exp == 0 {
			if mant == 0 {
				return math.Float32frombits(sign)
			}
			return float32(math.Ldexp(float64(mant), -24)) * (1 - 2*float32(h>>15))
		}
		if exp == 31 {
			return math.Float32frombits(sign | (0xff << 23) | (mant << 13))
		}
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
	readF16AsF32 := func(ptr driver.DevicePtr, n int) []float32 {
		raw := make([]uint16, n)
		_ = driver.StreamSynchronize(e.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&raw[0]), ptr, uint64(n*2))
		out := make([]float32, n)
		for i, h := range raw {
			out[i] = f16BitsToF32(h)
		}
		return out
	}

	// Compare INT8 quantizer outputs (dequantized I8*scale + exact xSum8 int32 check!)
	compareQuantOutputs := func(refI8, gotI8 []byte, refSc, gotSc []float32, refSum, gotSum []int32, B, K int) (float64, float64, error) {
		n := B * K
		rF := make([]float32, n)
		gF := make([]float32, n)
		for b := 0; b < B; b++ {
			rs, gs := refSc[b], gotSc[b]
			base := b * K
			for i := 0; i < K; i++ {
				rF[base+i] = float32(int8(refI8[base+i])) * rs
				gF[base+i] = float32(int8(gotI8[base+i])) * gs
			}
		}
		maxDiff, cos := compareF32Slices(rF, gF)
		maxSumDiff := 0
		for i := range refSum {
			d := int(refSum[i] - gotSum[i])
			if d < 0 {
				d = -d
			}
			if d > maxSumDiff {
				maxSumDiff = d
			}
		}
		if maxSumDiff > 256 { // allow +-1 LSB rounding per element -> at most ~16-64 in 8*sum
			return maxDiff, cos, fmt.Errorf("xSum8 mismatch maxDiff=%d", maxSumDiff)
		}
		return maxDiff, cos, nil
	}

	// =========================================================================
	// SUITE E1: B=32 Reg-Direct W4A8 Sweep (KSlices=2 vs 4, UnsignedNibble, MinCTA)
	// =========================================================================
	if wantSuite("reg32") {
		var r32Cfgs []ptx.LabW4Reg32Cfg
		for _, ks := range []int{2, 4} {
			for _, un := range []bool{true, false} {
				for _, mc := range []int{0, 2} {
					uTag := "u"
					if !un {
						uTag = "s"
					}
					r32Cfgs = append(r32Cfgs, ptx.LabW4Reg32Cfg{
						Name:           fmt.Sprintf("reg16x32_k%d_%s_c%d", ks, uTag, mc),
						KSlices:        ks,
						UnsignedNibble: un,
						MinCTA:         mc,
					})
				}
			}
		}
		compiled := make([]labCompiledKernel, len(r32Cfgs))
		for i, cfg := range r32Cfgs {
			cfgCopy := cfg
			compiled[i] = compileLabCandidate(cfgCopy.Name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabW4Reg32(b, sm, cfgCopy)
			})
			if compiled[i].Mod != 0 {
				defer driver.UnloadModule(compiled[i].Mod)
			}
		}

		runReg32Suite := func(opLabel string, getW func(*cudaLayer) cudaTensor) {
			const B = 32
			uB := uint32(B)
			cl0 := &e.layers[0]
			w0 := getW(cl0)
			M, K := uint32(w0.Rows), uint32(w0.Cols)

			_ = driver.MemsetD8Async(e.dXScale, 0, 4096+uint64(B)*uint64(K/128)*4, e.stream)
			if K == dim {
				e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			} else {
				e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
				e.launchMatVecW4A8GateUpReg32(cl0, e.dXFP16, e.dXScale, uB)
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
			}
			_ = driver.StreamSynchronize(e.stream)

			prodOp := func(cl *cudaLayer) {
				w := getW(cl)
				e.launchMatVecI8Slim(w, cudaTensor{}, e.dXFP16, e.dXScale, dRefOut, uB, 0, 1)
			}
			prodOp(cl0)
			refVals := readF32(dRefOut, B*int(M))

			entries := make([]labBenchEntry, 0, len(r32Cfgs))
			for i, cfg := range r32Cfgs {
				ck := compiled[i]
				if ck.Mod == 0 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				threads := uint32(2 * cfg.KSlices * 32)
				launchCand := func(cl *cudaLayer) {
					w := getW(cl)
					e.setPtr(0, w.PtrW4)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, w.ScaleW4)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, dCandOut)
					e.setPtr(5, 0)
					e.setU32(6, M)
					e.setU32(7, K)
					e.setU32(8, uB)
					e.setU32(9, 0)
					e.launch(ck.Fn, 1, (M+15)/16, 1, threads, 1, 1, 10)
				}
				launchCand(cl0)
				candVals := readF32(dCandOut, B*int(M))
				maxDiff, cos := compareF32Slices(refVals, candVals)
				if cos < 0.9999 || maxDiff > 5e-2 || math.IsInf(maxDiff, 0) {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, DropNote: fmt.Sprintf("PARITY FAIL cos=%.6f", cos)})
					continue
				}
				entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, LaunchFn: launchCand})
			}
			runLabTournament(e, evS, evE, fmt.Sprintf("Family E1: %s [%dx%d] Reg16x32 (B=32)", opLabel, M, K), prodOp, entries, 7)
		}

		runReg32Suite("W1", func(cl *cudaLayer) cudaTensor { return cl.w1 })
		runReg32Suite("W2", func(cl *cudaLayer) cudaTensor { return cl.w2 })
	}

	// =========================================================================
	// SUITE E2: B=64 TC 64x64 Sweep (SwizzleM=0 vs 8, MinCTA=0/2/3)
	// =========================================================================
	if wantSuite("tc64") {
		var tc64Cfgs []ptx.LabW4TC64Cfg
		for _, swz := range []int{0, 8} {
			for _, mc := range []int{0, 2, 3} {
				tc64Cfgs = append(tc64Cfgs, ptx.LabW4TC64Cfg{
					Name:     fmt.Sprintf("tc64x64_s%d_c%d", swz, mc),
					SwizzleM: swz,
					MinCTA:   mc,
				})
			}
		}
		compiled := make([]labCompiledKernel, len(tc64Cfgs))
		for i, cfg := range tc64Cfgs {
			cfgCopy := cfg
			compiled[i] = compileLabCandidate(cfgCopy.Name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabW4TC64F16(b, sm, cfgCopy)
			})
			if compiled[i].Mod != 0 {
				defer driver.UnloadModule(compiled[i].Mod)
			}
		}

		runTC64Suite := func(opLabel string, getW func(*cudaLayer) cudaTensor, splitK uint32) {
			const B = 64
			uB := uint32(B)
			cl0 := &e.layers[0]
			w0 := getW(cl0)
			M, K := uint32(w0.Rows), uint32(w0.Cols)

			if K == dim {
				e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			} else {
				e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
				e.launchMatVecW4A8GateUp64(cl0, e.dXFP16, e.dXScale, uB)
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
			}
			_ = driver.StreamSynchronize(e.stream)

			prodOp := func(cl *cudaLayer) {
				w := getW(cl)
				e.launchMatVecI8SlimForceTC(w, cudaTensor{}, e.dXFP16, e.dXScale, dRefOut, uB, 3, splitK)
			}
			prodOp(cl0)
			refVals := readF16AsF32(dRefOut, int(splitK)*B*int(M))

			entries := make([]labBenchEntry, 0, len(tc64Cfgs))
			for i, cfg := range tc64Cfgs {
				ck := compiled[i]
				if ck.Mod == 0 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				launchCand := func(cl *cudaLayer) {
					w := getW(cl)
					e.setPtr(0, w.PtrW4)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, w.ScaleW4)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, dCandOut)
					e.setPtr(5, 0)
					e.setU32(6, M)
					e.setU32(7, K)
					e.setU32(8, uB)
					e.setU32(9, 3)
					e.launch(ck.Fn, (uB+63)/64, (M+63)/64, splitK, 256, 1, 1, 10)
				}
				launchCand(cl0)
				candVals := readF16AsF32(dCandOut, int(splitK)*B*int(M))
				maxDiff, cos := compareF32Slices(refVals, candVals)
				if cos < 0.9999 || maxDiff > 5e-2 || math.IsInf(maxDiff, 0) {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, DropNote: fmt.Sprintf("PARITY FAIL cos=%.6f", cos)})
					continue
				}
				entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, LaunchFn: launchCand})
			}
			runLabTournament(e, evS, evE, fmt.Sprintf("Family E2: %s [%dx%d] TC64x64 (B=64, SK=%d)", opLabel, M, K, splitK), prodOp, entries, 7)
		}

		runTC64Suite("W1", func(cl *cudaLayer) cudaTensor { return cl.w1 }, 1)
		runTC64Suite("W2", func(cl *cudaLayer) cudaTensor { return cl.w2 }, 1)
		runTC64Suite("W2", func(cl *cudaLayer) cudaTensor { return cl.w2 }, 4)
	}

	// =========================================================================
	// SUITE F: Zero-SMEM Register-Cached RMSNormI8, QuantF32ToI8 & Had32Quant
	// =========================================================================
	if wantSuite("norm") {
		// F1: RMSNormI8 (K=2560)
		var rnCfgs []ptx.LabNormQuantCfg
		for _, nw := range []int{2, 4, 8} {
			for _, rc := range []bool{false, true} {
				for _, mc := range []int{0, 2} {
					if nw == 2 && !rc {
						continue
					}
					rcTag := "smem"
					if rc {
						rcTag = "reg"
					}
					rnCfgs = append(rnCfgs, ptx.LabNormQuantCfg{
						Name: fmt.Sprintf("rmsnorm_w%d_%s_c%d", nw, rcTag, mc),
						NWarps: nw, RegCache: rc, MinCTA: mc, MaxK: int(dim),
					})
				}
			}
		}
		rnComp := make([]labCompiledKernel, len(rnCfgs))
		for i, cfg := range rnCfgs {
			cfgCopy := cfg
			rnComp[i] = compileLabCandidate(cfgCopy.Name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabRMSNormI8(b, sm, cfgCopy)
			})
			if rnComp[i].Mod != 0 {
				defer driver.UnloadModule(rnComp[i].Mod)
			}
		}

		for _, B := range []int{1, 8, 32, 64} {
			uB := uint32(B)
			nGrp := int(dim / 128)
			_ = driver.MemsetD8Async(dRefSc, 0, 4096+uint64(B*nGrp*4), e.stream)
			prodOp := func(cl *cudaLayer) {
				e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, dRefOut, dRefSc, dim, eps, uB)
			}
			prodOp(&e.layers[0])
			refI8 := readBytes(dRefOut, B*int(dim))
			refSc := readF32(dRefSc, B)
			refSum := readI32(dRefSc+4096, B*nGrp)

			entries := make([]labBenchEntry, 0, len(rnCfgs))
			for i, cfg := range rnCfgs {
				ck := rnComp[i]
				if ck.Mod == 0 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				threads := uint32(cfg.NWarps * 32)
				launchCand := func(cl *cudaLayer) {
					e.setPtr(0, e.dX)
					e.setPtr(1, cl.attnNorm.Ptr)
					e.setPtr(2, dCandOut)
					e.setPtr(3, dCandSc)
					e.setU32(4, dim)
					e.setF32(5, eps)
					e.setU32(6, 0)
					e.launch(ck.Fn, uB, 1, 1, threads, 1, 1, 7)
				}
				_ = driver.MemsetD8Async(dCandSc, 0, 4096+uint64(B*nGrp*4), e.stream)
				launchCand(&e.layers[0])
				gotI8 := readBytes(dCandOut, B*int(dim))
				gotSc := readF32(dCandSc, B)
				gotSum := readI32(dCandSc+4096, B*nGrp)
				maxDiff, cos, err := compareQuantOutputs(refI8, gotI8, refSc, gotSc, refSum, gotSum, B, int(dim))
				if err != nil || cos < 0.99999 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, DropNote: fmt.Sprintf("PARITY FAIL %v cos=%.6f", err, cos)})
					continue
				}
				entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, LaunchFn: launchCand})
			}
			runLabTournament(e, evS, evE, fmt.Sprintf("Family F1: RMSNormI8 [K=%d] (B=%d)", dim, B), prodOp, entries, 7)
		}

		// F2: QuantF32ToI8 (K=4096)
		e.launchRMSNormI8(e.dX, e.layers[0].attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
		e.launchMatVecW4A8QKV64(&e.layers[0], e.dXFP16, e.dXScale, 64)
		_ = driver.StreamSynchronize(e.stream)

		var qCfgs []ptx.LabNormQuantCfg
		for _, nw := range []int{4, 8} {
			for _, rc := range []bool{false, true} {
				for _, mc := range []int{0, 2} {
					rcTag := "smem"
					if rc {
						rcTag = "reg"
					}
					qCfgs = append(qCfgs, ptx.LabNormQuantCfg{
						Name: fmt.Sprintf("quant_w%d_%s_c%d", nw, rcTag, mc),
						NWarps: nw, RegCache: rc, MinCTA: mc, MaxK: int(qDim),
					})
				}
			}
		}
		qComp := make([]labCompiledKernel, len(qCfgs))
		for i, cfg := range qCfgs {
			cfgCopy := cfg
			qComp[i] = compileLabCandidate(cfgCopy.Name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabQuantF32ToI8(b, sm, cfgCopy)
			})
			if qComp[i].Mod != 0 {
				defer driver.UnloadModule(qComp[i].Mod)
			}
		}

		for _, B := range []int{1, 8, 32, 64} {
			uB := uint32(B)
			nGrp := int(qDim / 128)
			_ = driver.MemsetD8Async(dRefSc, 0, 4096+uint64(B*nGrp*4), e.stream)
			prodOp := func(_ *cudaLayer) {
				e.launchQuantF32ToI8(e.dQ, dRefOut, dRefSc, qDim, uB)
			}
			prodOp(&e.layers[0])
			refI8 := readBytes(dRefOut, B*int(qDim))
			refSc := readF32(dRefSc, B)
			refSum := readI32(dRefSc+4096, B*nGrp)

			entries := make([]labBenchEntry, 0, len(qCfgs))
			for i, cfg := range qCfgs {
				ck := qComp[i]
				if ck.Mod == 0 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				threads := uint32(cfg.NWarps * 32)
				launchCand := func(_ *cudaLayer) {
					e.setPtr(0, e.dQ)
					e.setPtr(1, dCandOut)
					e.setPtr(2, dCandSc)
					e.setU32(3, qDim)
					e.launch(ck.Fn, uB, 1, 1, threads, 1, 1, 4)
				}
				_ = driver.MemsetD8Async(dCandSc, 0, 4096+uint64(B*nGrp*4), e.stream)
				launchCand(&e.layers[0])
				gotI8 := readBytes(dCandOut, B*int(qDim))
				gotSc := readF32(dCandSc, B)
				gotSum := readI32(dCandSc+4096, B*nGrp)
				maxDiff, cos, err := compareQuantOutputs(refI8, gotI8, refSc, gotSc, refSum, gotSum, B, int(qDim))
				if err != nil || cos < 0.99999 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, DropNote: fmt.Sprintf("PARITY FAIL %v cos=%.6f", err, cos)})
					continue
				}
				entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, LaunchFn: launchCand})
			}
			runLabTournament(e, evS, evE, fmt.Sprintf("Family F2: QuantF32ToI8 [K=%d] (B=%d)", qDim, B), prodOp, entries, 7)
		}

		// F3: Had32QuantF16ToI8 (K=9728) — ZERO-SMEM Register-Cache + 16-warp (512 thr)!
		e.launchRMSNormI8(e.dX, e.layers[0].ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
		e.launchMatVecW4A8GateUp64(&e.layers[0], e.dXFP16, e.dXScale, 64)
		_ = driver.StreamSynchronize(e.stream)

		var hCfgs []ptx.LabNormQuantCfg
		for _, nw := range []int{8, 16} {
			for _, rc := range []bool{false, true} {
				for _, mc := range []int{0, 2} {
					rcTag := "smem"
					if rc {
						rcTag = "reg"
					}
					hCfgs = append(hCfgs, ptx.LabNormQuantCfg{
						Name: fmt.Sprintf("had32_w%d_%s_c%d", nw, rcTag, mc),
						NWarps: nw, RegCache: rc, MinCTA: mc, MaxK: int(hidden),
					})
				}
			}
		}
		hComp := make([]labCompiledKernel, len(hCfgs))
		for i, cfg := range hCfgs {
			cfgCopy := cfg
			hComp[i] = compileLabCandidate(cfgCopy.Name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabHad32QuantSweep(b, sm, cfgCopy)
			})
			if hComp[i].Mod != 0 {
				defer driver.UnloadModule(hComp[i].Mod)
			}
		}

		for _, B := range []int{1, 8, 32, 64} {
			uB := uint32(B)
			nGrp := int(hidden / 128)
			_ = driver.MemsetD8Async(dRefSc, 0, 4096+uint64(B*nGrp*4), e.stream)
			prodOp := func(_ *cudaLayer) {
				e.launchHad32QuantF16ToI8(e.dHB, dRefOut, dRefSc, hidden, uB)
			}
			prodOp(&e.layers[0])
			refI8 := readBytes(dRefOut, B*int(hidden))
			refSc := readF32(dRefSc, B)
			refSum := readI32(dRefSc+4096, B*nGrp)

			entries := make([]labBenchEntry, 0, len(hCfgs))
			for i, cfg := range hCfgs {
				ck := hComp[i]
				if ck.Mod == 0 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				threads := uint32(cfg.NWarps * 32)
				launchCand := func(_ *cudaLayer) {
					e.setPtr(0, e.dHB)
					e.setPtr(1, dCandOut)
					e.setPtr(2, dCandSc)
					e.setU32(3, hidden)
					e.launch(ck.Fn, uB, 1, 1, threads, 1, 1, 4)
				}
				_ = driver.MemsetD8Async(dCandSc, 0, 4096+uint64(B*nGrp*4), e.stream)
				launchCand(&e.layers[0])
				gotI8 := readBytes(dCandOut, B*int(hidden))
				gotSc := readF32(dCandSc, B)
				gotSum := readI32(dCandSc+4096, B*nGrp)
				maxDiff, cos, err := compareQuantOutputs(refI8, gotI8, refSc, gotSc, refSum, gotSum, B, int(hidden))
				if err != nil || cos < 0.99999 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, DropNote: fmt.Sprintf("PARITY FAIL %v cos=%.6f", err, cos)})
					continue
				}
				entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, LaunchFn: launchCand})
			}
			runLabTournament(e, evS, evE, fmt.Sprintf("Family F3: Had32QuantF16ToI8 [K=%d] (B=%d)", hidden, B), prodOp, entries, 7)
		}
	}

	// =========================================================================
	// SUITE G: B=1 Fused Persistent dp4a W4A8 LM-Head + In-Register ArgMax
	// Competes directly vs Prod MIPS-LM AND Prod Dense W4A8 (Reg16x8 + ArgMaxF16)!
	// =========================================================================
	if wantSuite("lmhead") && e.lmHead.PtrW4 != 0 {
		// Run a real layer-0..35 forward pass so e.dX holds real final hidden state!
		_ = e.Forward(100, 0)
		e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1)
		_ = driver.StreamSynchronize(e.stream)

		// Reference 1: Prod Dense W4A8 + ArgMaxF16
		denseOp := func() {
			e.launchMatVecI8Slim(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, 1, 3, 1)
			e.launchArgMaxBatchF16(e.dLogits, e.dArgMax, vocab, 1)
		}
		denseOp()
		var denseTok int32
		_ = driver.StreamSynchronize(e.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&denseTok), e.dArgMax, 4)

		// Reference 2: Prod MIPS-LM (if available)
		var mipsTok int32 = -1
		if e.useMIPSLM {
			e.launchLMHeadMIPS(dim, eps)
			_ = driver.StreamSynchronize(e.stream)
			_ = driver.MemcpyDtoH(unsafe.Pointer(&mipsTok), e.dArgMax, 4)
		}
		fmt.Printf("\n[Family G Ref] Dense W4A8 top1=%d | MIPS-LM top1=%d\n", denseTok, mipsTok)

		type lmEntry struct {
			Name     string
			Ms       float64
			Top1     int32
			Stats    map[int]labPTXStats
			DropNote string
			Fn       func()
		}
		var entries []lmEntry
		entries = append(entries, lmEntry{Name: "PROD_DENSE_W4A8_ARGMAX", Top1: denseTok, Fn: denseOp})
		if e.useMIPSLM {
			entries = append(entries, lmEntry{
				Name: "PROD_MIPS_LM",
				Top1: mipsTok,
				Fn:   func() { e.launchLMHeadMIPS(dim, eps) },
			})
		}

		var mods []driver.Module
		defer func() {
			for _, m := range mods {
				driver.UnloadModule(m)
			}
		}()

		smCnt := uint32(e.Info.MultiProcessorCount)
		for _, nw := range []int{4, 8} {
			for _, nr := range []int{1, 2} {
				for _, un := range []bool{true, false} {
					for _, mc := range []int{0, 2} {
						if !un && mc == 2 {
							continue
						}
						uTag := "u"
						if !un {
							uTag = "s"
						}
						name := fmt.Sprintf("lm_dp4a_w%d_r%d_%s_c%d", nw, nr, uTag, mc)
						cfg := ptx.LabLMHeadW4Cfg{
							Name: name, NWarps: nw, NRowsPerWarp: nr, Unsigned: un, MinCTA: mc,
						}
						ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
							ptx.EmitLabLMHeadW4ArgMax(b, sm, cfg)
						})
						if ck.Mod == 0 {
							entries = append(entries, lmEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
							continue
						}
						mods = append(mods, ck.Mod)

						for _, cpm := range []uint32{2, 4} {
							nCTAs := smCnt * cpm
							candName := fmt.Sprintf("%s_g%dx", name, cpm)
							fnCopy := ck.Fn
							nwU32 := uint32(nw)
							runCand := func() {
								e.setPtr(0, e.lmHead.PtrW4)
								e.setPtr(1, e.lmHead.ScaleW4)
								e.setPtr(2, e.dXFP16)
								e.setPtr(3, e.dXScale)
								e.setPtr(4, dCandOut)
								e.setU32(5, vocab)
								e.setU32(6, dim)
								e.launch(fnCopy, nCTAs, 1, 1, 32, nwU32, 1, 7)

								// Finish reduction over nCTAs (val, idx) pairs using prod lmHeadMIPSFinish!
								e.setPtr(0, dCandOut)
								e.setPtr(1, e.dArgMax)
								e.setPtr(2, e.dMipsHot)
								e.setPtr(3, e.dMipsState)
								e.setU32(4, nCTAs)
								e.launch(e.k.lmHeadMIPSFinish, 1, 1, 1, 32, 1, 1, 5)
							}
							runCand()
							var gotTok int32
							_ = driver.StreamSynchronize(e.stream)
							_ = driver.MemcpyDtoH(unsafe.Pointer(&gotTok), e.dArgMax, 4)
							if gotTok != denseTok {
								entries = append(entries, lmEntry{
									Name: candName, Top1: gotTok, Stats: ck.Stats,
									DropNote: fmt.Sprintf("TOP1 MISMATCH got=%d want=%d", gotTok, denseTok),
								})
								continue
							}
							entries = append(entries, lmEntry{Name: candName, Top1: gotTok, Stats: ck.Stats, Fn: runCand})
						}
					}
				}
			}
		}

		// Interleaved forward+reverse tournament over active LM-Head candidates (1-call cold-DRAM!)
		var active, dropped []lmEntry
		for _, en := range entries {
			if en.DropNote != "" || en.Fn == nil {
				dropped = append(dropped, en)
			} else {
				active = append(active, en)
			}
		}
		k := len(active)
		samples := make([][]float32, k)
		for i := range active {
			active[i].Fn()
		}
		_ = driver.StreamSynchronize(e.stream)
		const rounds = 5
		measure := func(i int) {
			_ = driver.EventRecord(evS, e.stream)
			active[i].Fn()
			_ = driver.EventRecord(evE, e.stream)
			_ = driver.EventSynchronize(evE)
			if ms, err := driver.EventElapsedTime(evS, evE); err == nil && ms > 0 {
				samples[i] = append(samples[i], ms)
			}
		}
		for r := 0; r < rounds; r++ {
			for i := 0; i < k; i++ {
				measure(i)
			}
			for i := k - 1; i >= 0; i-- {
				measure(i)
			}
		}
		prodDenseMs := 0.0
		prodMIPSMs := 0.0
		for i := range active {
			active[i].Ms = float64(medianF32(samples[i]))
			if active[i].Name == "PROD_DENSE_W4A8_ARGMAX" {
				prodDenseMs = active[i].Ms
			}
			if active[i].Name == "PROD_MIPS_LM" {
				prodMIPSMs = active[i].Ms
			}
		}
		sort.Slice(active, func(i, j int) bool { return active[i].Ms < active[j].Ms })
		refMs := prodDenseMs
		if prodMIPSMs > 0 && prodMIPSMs < refMs {
			refMs = prodMIPSMs
		}

		fmt.Printf("\n==============================================================================================================\n")
		fmt.Printf("KERNEL LAB LEADERBOARD: Family G: B=1 LM-Head+ArgMax [V=%d, K=%d] (Dense=%.3f ms, MIPS=%.3f ms)\n",
			vocab, dim, prodDenseMs, prodMIPSMs)
		fmt.Printf("--------------------------------------------------------------------------------------------------------------\n")
		fmt.Printf("%-4s %-30s %8s %9s %-14s %-12s %8s %s\n",
			"Rank", "Candidate", "1-Call ms", "vs Best", "Regs(75/80/89)", "Spill(75/80/89)", "Top1", "Verdict")
		fmt.Printf("--------------------------------------------------------------------------------------------------------------\n")
		for rank, c := range active {
			pct := (refMs - c.Ms) / refMs * 100.0
			regStr, spillStr := "-", "-"
			allZero := true
			if c.Stats != nil {
				s75, s80, s89 := c.Stats[75], c.Stats[80], c.Stats[89]
				regStr = fmt.Sprintf("%d/%d/%d", s75.Regs, s80.Regs, s89.Regs)
				spillStr = fmt.Sprintf("%d/%d/%d", s75.spills(), s80.spills(), s89.spills())
				if !s75.CompileOK || !s80.CompileOK || !s89.CompileOK || s75.spills()+s80.spills()+s89.spills() > 0 {
					allZero = false
				}
			}
			verdict := "BASELINE"
			if !strings.HasPrefix(c.Name, "PROD_") {
				if pct >= 2.0 && allZero {
					verdict = "PROMOTE ***"
				} else if pct > -2.0 {
					verdict = "TIE"
				} else {
					verdict = "DROP"
				}
			}
			fmt.Printf("%-4d %-30s %8.3f %+8.2f%% %-14s %-12s %8d %s\n",
				rank+1, c.Name, c.Ms, pct, regStr, spillStr, c.Top1, verdict)
		}
		if len(dropped) > 0 {
			fmt.Printf("  Dropped (%d):", len(dropped))
			for _, d := range dropped {
				fmt.Printf(" [%s: %s]", d.Name, d.DropNote)
			}
			fmt.Println()
		}
	}
}
