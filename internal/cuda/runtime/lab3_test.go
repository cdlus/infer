package runtime

import (
	"fmt"
	"math"
	"os"
	goruntime "runtime"
	"strings"
	"testing"
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/cuda/ptx"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kvcache"
)

// TestCUDAKernelLabRound3 sweeps the top 5 remaining Wave v27 bottlenecks:
//   - Suite H (b1): B=1 Dedicated dp4a W4A8 MatVecs (DualGateUp+SwiGLU, W2/Wo, QKV — 76.4% of B=1!)
//   - Suite I (gu32): B=32 Fused DualGateUp+SwiGLU 16x32 Reg-Direct vs Prod 2x TC 64x32 + SwiGLUI8IO (40.6% of B=32!)
//   - Suite J (sk_qkv64): B=64 QKV head-to-head + Zero-SMEM Register-Cached SplitKAddRMSNormI8 (B=32/64/512)
//   - Suite K (pp512): pp512 Prefill 64x128 TC GEMM (MinCTA x SwizzleM — 86.3% of pp512!)
//   - Suite L (tcattn): TC-GQA Multi-Seq Attention occupancy (.maxntid + .minnctapersm — 12% of B=16/32/64!)
//
// Usage:
//   GO_INFER_LAB=1 GO_INFER_TEST_MODEL=/path/to/Qwen3-4B-Q4_K_M.gguf go test -v -timeout 420s -run TestCUDAKernelLabRound3 ./internal/cuda/runtime
func TestCUDAKernelLabRound3(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Kernel Lab Round 3 sweeps")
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
	kvDim := uint32(e.kvDim)
	hidden := uint32(e.Spec.HiddenDim)
	eps := e.Spec.RMSNormEps

	fmt.Printf("\n=== CUDA KERNEL LAB ROUND 3 [%s sm_%d | %d SMs | L=%d D=%d H=%d Q=%d KV=%d] ===\n",
		e.Info.Name, targetSM, e.Info.MultiProcessorCount, len(e.layers), dim, hidden, qDim, kvDim)

	// Populate realistic activations in e.dX (B=512)
	hToks := e.hToks.Int32s()
	for i := 0; i < MaxPrefillBatch; i++ {
		hToks[i] = int32((100 + i*17) % e.Spec.VocabSize)
	}
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(MaxPrefillBatch*4), e.stream)
	e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, MaxPrefillBatch)
	e.launchRMSNormI8(e.dX, e.layers[0].attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, MaxPrefillBatch)
	_ = driver.StreamSynchronize(e.stream)

	readF32 := func(ptr driver.DevicePtr, n int) []float32 {
		out := make([]float32, n)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&out[0]), ptr, uint64(n*4))
		return out
	}
	f16BitsToF32 := func(h uint16) float32 {
		s := uint32(h>>15) << 31
		exp := uint32((h >> 10) & 0x1f)
		mant := uint32(h & 0x3ff)
		if exp == 0 {
			if mant == 0 {
				return math.Float32frombits(s)
			}
			for (mant & 0x400) == 0 {
				mant <<= 1
				exp--
			}
			exp++
			mant &= 0x3ff
			return math.Float32frombits(s | ((exp + 112) << 23) | (mant << 13))
		}
		if exp == 31 {
			return math.Float32frombits(s | (0xff << 23) | (mant << 13))
		}
		return math.Float32frombits(s | ((exp + 112) << 23) | (mant << 13))
	}
	readF16AsF32 := func(ptr driver.DevicePtr, n int) []float32 {
		raw := make([]uint16, n)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&raw[0]), ptr, uint64(n*2))
		out := make([]float32, n)
		for i, h := range raw {
			out[i] = f16BitsToF32(h)
		}
		return out
	}

	// =========================================================================
	// SUITE H: B=1 Dedicated dp4a W4A8 MatVecs (DualGateUp, W2, Wo, QKV)
	// =========================================================================
	if wantSuite("b1") {
		cl0 := &e.layers[0]

		// --- H1: B=1 DualGateUp+SwiGLU -> FP16 ---
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8DualGateUpSwiGLU8(cl0, e.dXFP16, e.dXScale, 1)
		_ = driver.StreamSynchronize(e.stream)
		refGU := readF16AsF32(e.dHB, int(hidden))

		var h1Cands []labBenchEntry
		var h1Mods []driver.Module
		for _, nw := range []int{4, 8} {
			for _, nr := range []int{1, 2} {
				for _, uns := range []bool{true, false} {
					for _, mc := range []int{0, 2} {
						if nw == 8 && mc == 2 && nr == 2 && !uns {
							continue
						}
						uTag := "s"
						if uns {
							uTag = "u"
						}
						name := fmt.Sprintf("mv_gu_w%d_r%d_%s_c%d", nw, nr, uTag, mc)
						cfg := ptx.LabB1MatVecCfg{Name: name, NWarps: nw, NRowsPerWarp: nr, Unsigned: uns, SmemX: true, MinCTA: mc}
						ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
							ptx.EmitLabMatVecW4DualGU(b, sm, cfg)
						})
						if ck.ErrMsg != "" {
							h1Cands = append(h1Cands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
							continue
						}
						h1Mods = append(h1Mods, ck.Mod)
						fn := ck.Fn
						nWarps := uint32(nw)
						rowsCTA := uint32(nw * nr)
						launch := func(cl *cudaLayer) {
							e.setPtr(0, cl.w1.PtrW4)
							e.setPtr(1, cl.w3.PtrW4)
							e.setPtr(2, cl.w1.ScaleW4)
							e.setPtr(3, cl.w3.ScaleW4)
							e.setPtr(4, e.dXFP16)
							e.setPtr(5, e.dXScale)
							e.setPtr(6, e.dHB)
							e.setU32(7, hidden)
							e.setU32(8, dim)
							e.launch(fn, (hidden+rowsCTA-1)/rowsCTA, 1, 1, 32, nWarps, 1, 9)
						}
						_ = driver.MemsetD8Async(e.dHB, 0, uint64(hidden*2), e.stream)
						launch(cl0)
						_ = driver.StreamSynchronize(e.stream)
						got := readF16AsF32(e.dHB, int(hidden))
						md, cos := compareF32Slices(refGU, got)
						drop := ""
						if cos < 0.9999 {
							drop = fmt.Sprintf("PARITY FAIL cos=%.6f maxDiff=%.4f", cos, md)
						}
						h1Cands = append(h1Cands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
					}
				}
			}
		}
		runLabTournament(e, evS, evE, "H1: B=1 dp4a DualGateUp+SwiGLU [9728x2560] vs Prod DualGU8",
			func(cl *cudaLayer) { e.launchMatVecW4A8DualGateUpSwiGLU8(cl, e.dXFP16, e.dXScale, 1) },
			h1Cands, 5)
		for _, m := range h1Mods {
			driver.UnloadModule(m)
		}

		// --- H2: B=1 dp4a W2 [2560x9728] & Wo [2560x4096] ---
		e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 1)
		_ = driver.StreamSynchronize(e.stream)
		_ = driver.MemsetD8Async(e.dXB, 0, uint64(dim*4), e.stream)
		e.launchMatVecI8Slim(cl0.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dXB, 1, 0, 1)
		_ = driver.StreamSynchronize(e.stream)
		refW2 := readF32(e.dXB, int(dim))

		var h2Cands []labBenchEntry
		var h2Mods []driver.Module
		for _, smemX := range []bool{true, false} {
			for _, nw := range []int{4, 8} {
				for _, nr := range []int{1, 2} {
					for _, uns := range []bool{true, false} {
						for _, mc := range []int{0, 2} {
							if mc == 2 && nw == 8 && smemX {
								continue // 16KB SMEM x 2 CTAs fits easily, keep sweep focused
							}
							if !uns && nr == 1 {
								continue
							}
							sTag := "l2"
							if smemX {
								sTag = "sm"
							}
							uTag := "s"
							if uns {
								uTag = "u"
							}
							name := fmt.Sprintf("mv_w2_%s_w%d_r%d_%s_c%d", sTag, nw, nr, uTag, mc)
							cfg := ptx.LabB1MatVecCfg{Name: name, NWarps: nw, NRowsPerWarp: nr, Unsigned: uns, SmemX: smemX, MinCTA: mc}
							ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
								ptx.EmitLabMatVecW4(b, sm, cfg)
							})
							if ck.ErrMsg != "" {
								h2Cands = append(h2Cands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
								continue
							}
							h2Mods = append(h2Mods, ck.Mod)
							fn := ck.Fn
							nWarps := uint32(nw)
							rowsCTA := uint32(nw * nr)
							launch := func(cl *cudaLayer) {
								e.setPtr(0, cl.w2.PtrW4)
								e.setPtr(1, e.dXFP16)
								e.setPtr(2, cl.w2.ScaleW4)
								e.setPtr(3, e.dXScale)
								e.setPtr(4, e.dXB)
								e.setPtr(5, 0)
								e.setU32(6, dim)
								e.setU32(7, hidden)
								e.setU32(8, 0)
								e.launch(fn, (dim+rowsCTA-1)/rowsCTA, 1, 1, 32, nWarps, 1, 9)
							}
							_ = driver.MemsetD8Async(e.dXB, 0, uint64(dim*4), e.stream)
							launch(cl0)
							_ = driver.StreamSynchronize(e.stream)
							got := readF32(e.dXB, int(dim))
							md, cos := compareF32Slices(refW2, got)
							drop := ""
							if cos < 0.99999 {
								drop = fmt.Sprintf("PARITY FAIL cos=%.6f maxDiff=%.4f", cos, md)
							}
							h2Cands = append(h2Cands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
						}
					}
				}
			}
		}
		runLabTournament(e, evS, evE, "H2a: B=1 dp4a W2 [2560x9728] vs Prod Reg16x8",
			func(cl *cudaLayer) { e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dXB, 1, 0, 1) },
			h2Cands, 5)

		// Reuse compiled H2 modules on Wo [2560x4096]!
		e.launchQuantF32ToI8(e.dQ, e.dXFP16, e.dXScale, qDim, 1)
		_ = driver.StreamSynchronize(e.stream)
		_ = driver.MemsetD8Async(e.dXB, 0, uint64(dim*4), e.stream)
		e.launchMatVecI8Slim(cl0.wo, cl0.bo, e.dXFP16, e.dXScale, e.dXB, 1, 0, 1)
		_ = driver.StreamSynchronize(e.stream)
		refWo := readF32(e.dXB, int(dim))

		var h2bCands []labBenchEntry
		modIdx := 0
		for _, c := range h2Cands {
			if c.DropNote != "" {
				continue
			}
			fn, err := driver.GetFunction(h2Mods[modIdx], c.Name)
			modIdx++
			if err != nil {
				continue
			}
			nw := uint32(4)
			if strings.Contains(c.Name, "_w8_") {
				nw = 8
			}
			nr := uint32(1)
			if strings.Contains(c.Name, "_r2_") {
				nr = 2
			}
			rowsCTA := nw * nr
			launch := func(cl *cudaLayer) {
				var bPtr driver.DevicePtr
				if cl.bo.Present {
					bPtr = cl.bo.Ptr
				}
				e.setPtr(0, cl.wo.PtrW4)
				e.setPtr(1, e.dXFP16)
				e.setPtr(2, cl.wo.ScaleW4)
				e.setPtr(3, e.dXScale)
				e.setPtr(4, e.dXB)
				e.setPtr(5, bPtr)
				e.setU32(6, dim)
				e.setU32(7, qDim)
				e.setU32(8, 0)
				e.launch(fn, (dim+rowsCTA-1)/rowsCTA, 1, 1, 32, nw, 1, 9)
			}
			_ = driver.MemsetD8Async(e.dXB, 0, uint64(dim*4), e.stream)
			launch(cl0)
			_ = driver.StreamSynchronize(e.stream)
			got := readF32(e.dXB, int(dim))
			md, cos := compareF32Slices(refWo, got)
			h2bCands = append(h2bCands, labBenchEntry{Name: strings.Replace(c.Name, "mv_w2_", "mv_wo_", 1), Stats: c.Stats, MaxDiff: md, Cosine: cos, LaunchFn: launch})
		}
		runLabTournament(e, evS, evE, "H2b: B=1 dp4a Wo [2560x4096] vs Prod Reg16x8",
			func(cl *cudaLayer) { e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dXB, 1, 0, 1) },
			h2bCands, 5)
		for _, m := range h2Mods {
			driver.UnloadModule(m)
		}

		// --- H3: B=1 dp4a Fused QKV [6144x2560] ---
		e.launchRMSNormI8(e.dX, cl0.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8QKVReg8(cl0, e.dXFP16, e.dXScale, 1)
		_ = driver.StreamSynchronize(e.stream)
		refQ := readF32(e.dQ, int(qDim))
		refK := readF32(e.dK, int(kvDim))
		refV := readF32(e.dV, int(kvDim))

		var h3Cands []labBenchEntry
		var h3Mods []driver.Module
		totQKV := qDim + 2*kvDim
		for _, nw := range []int{4, 8} {
			for _, nr := range []int{1, 2} {
				for _, uns := range []bool{true, false} {
					for _, mc := range []int{0, 2} {
						if !uns && mc == 0 {
							continue
						}
						uTag := "s"
						if uns {
							uTag = "u"
						}
						name := fmt.Sprintf("mv_qkv_w%d_r%d_%s_c%d", nw, nr, uTag, mc)
						cfg := ptx.LabB1MatVecCfg{Name: name, NWarps: nw, NRowsPerWarp: nr, Unsigned: uns, SmemX: true, MinCTA: mc}
						ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
							ptx.EmitLabMatVecW4QKV(b, sm, cfg)
						})
						if ck.ErrMsg != "" {
							h3Cands = append(h3Cands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
							continue
						}
						h3Mods = append(h3Mods, ck.Mod)
						fn := ck.Fn
						nWarps := uint32(nw)
						rowsCTA := uint32(nw * nr)
						launch := func(cl *cudaLayer) {
							var bq, bk, bv driver.DevicePtr
							if cl.bq.Present {
								bq = cl.bq.Ptr
							}
							if cl.bk.Present {
								bk = cl.bk.Ptr
							}
							if cl.bv.Present {
								bv = cl.bv.Ptr
							}
							e.setPtr(0, cl.wq.PtrW4)
							e.setPtr(1, cl.wk.PtrW4)
							e.setPtr(2, cl.wv.PtrW4)
							e.setPtr(3, cl.wq.ScaleW4)
							e.setPtr(4, cl.wk.ScaleW4)
							e.setPtr(5, cl.wv.ScaleW4)
							e.setPtr(6, bq)
							e.setPtr(7, bk)
							e.setPtr(8, bv)
							e.setPtr(9, e.dXFP16)
							e.setPtr(10, e.dXScale)
							e.setPtr(11, e.dQ)
							e.setPtr(12, e.dK)
							e.setPtr(13, e.dV)
							e.setU32(14, qDim)
							e.setU32(15, kvDim)
							e.setU32(16, dim)
							e.launch(fn, (totQKV+rowsCTA-1)/rowsCTA, 1, 1, 32, nWarps, 1, 17)
						}
						_ = driver.MemsetD8Async(e.dQ, 0, uint64(qDim*4), e.stream)
						_ = driver.MemsetD8Async(e.dK, 0, uint64(kvDim*4), e.stream)
						_ = driver.MemsetD8Async(e.dV, 0, uint64(kvDim*4), e.stream)
						launch(cl0)
						_ = driver.StreamSynchronize(e.stream)
						mdQ, cosQ := compareF32Slices(refQ, readF32(e.dQ, int(qDim)))
						mdK, cosK := compareF32Slices(refK, readF32(e.dK, int(kvDim)))
						mdV, cosV := compareF32Slices(refV, readF32(e.dV, int(kvDim)))
						md := max(mdQ, max(mdK, mdV))
						cos := min(cosQ, min(cosK, cosV))
						drop := ""
						if cos < 0.99999 {
							drop = fmt.Sprintf("PARITY FAIL cos=%.6f maxDiff=%.4f", cos, md)
						}
						h3Cands = append(h3Cands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
					}
				}
			}
		}
		runLabTournament(e, evS, evE, "H3: B=1 dp4a Fused QKV [6144x2560] vs Prod QKVReg8",
			func(cl *cudaLayer) { e.launchMatVecW4A8QKVReg8(cl, e.dXFP16, e.dXScale, 1) },
			h3Cands, 5)
		for _, m := range h3Mods {
			driver.UnloadModule(m)
		}
	}

	// =========================================================================
	// SUITE I: B=32 Fused DualGateUp+SwiGLU 16x32 + Had32 vs Prod (40.6% of B=32!)
	// =========================================================================
	if wantSuite("gu32") {
		const B32 = uint32(32)
		cl0 := &e.layers[0]
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B32)
		_ = driver.StreamSynchronize(e.stream)

		// Reference: Prod GateUpReg32 + SwiGLUI8IO -> dXFP16? Wait: compare dHB FP16 directly against W1*x * SiLU!
		// Even better: compare final INT8 output (dXFP16 -> float32 via scale) end-to-end against Prod (2x TC32 + SwiGLUI8IO)!
		prodFFN32 := func(cl *cudaLayer) {
			e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, B32, 3, 1)
			e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, B32, 3, 1)
			e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B32)
		}
		// Keep a clean copy of normalized input in e.dXB2 / e.dQ8? Use separate input buffer e.dWFP16 for xI8 and e.dWScale for xScale!
		// Wait: dWFP16 is huge (hundreds of MB) and dWScale is at least 16KB -> perfect non-clobbered input buffers!
		xIn32 := e.dWFP16
		xSc32 := e.dWScale
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, xIn32, xSc32, dim, eps, B32)
		_ = driver.StreamSynchronize(e.stream)

		e.launchMatVecI8SlimForceTC(cl0.w1, cudaTensor{}, xIn32, xSc32, e.dHB, B32, 3, 1)
		e.launchMatVecI8SlimForceTC(cl0.w3, cudaTensor{}, xIn32, xSc32, e.dHB2, B32, 3, 1)
		e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B32)
		_ = driver.StreamSynchronize(e.stream)
		refI8 := make([]int8, int(B32*hidden))
		_ = driver.MemcpyDtoH(unsafe.Pointer(&refI8[0]), e.dXFP16, uint64(len(refI8)))
		refSc := readF32(e.dXScale, int(B32))
		refOut := make([]float32, len(refI8))
		for bIdx := 0; bIdx < int(B32); bIdx++ {
			sc := refSc[bIdx]
			base := bIdx * int(hidden)
			for j := 0; j < int(hidden); j++ {
				refOut[base+j] = float32(refI8[base+j]) * sc
			}
		}

		var iCands []labBenchEntry
		var iMods []driver.Module
		// Also include existing Prod GateUpReg32 + SwiGLUI8IO and GateUp64 + SwiGLUI8IO in the exact same tournament!
		iCands = append(iCands,
			labBenchEntry{
				Name:   "prod_gu_reg32_k4+swiglu",
				Cosine: 1.0,
				LaunchFn: func(cl *cudaLayer) {
					e.launchMatVecW4A8GateUpReg32(cl, xIn32, xSc32, B32)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B32)
				},
			},
			labBenchEntry{
				Name:   "prod_gu_tc64_c2+swiglu",
				Cosine: 1.0,
				LaunchFn: func(cl *cudaLayer) {
					e.launchMatVecW4A8GateUp64(cl, xIn32, xSc32, B32)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B32)
				},
			},
		)

		for _, ks := range []int{2, 4} {
			for _, uns := range []bool{false, true} {
				for _, mc := range []int{0, 2} {
					if ks == 4 && mc == 2 {
						continue
					}
					uTag := "s"
					if uns {
						uTag = "u"
					}
					name := fmt.Sprintf("dual_gu32_k%d_%s_c%d", ks, uTag, mc)
					cfg := ptx.LabDualGU32Cfg{Name: name, KSlices: ks, UnsignedNibble: uns, MinCTA: mc}
					ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
						ptx.EmitLabDualGateUp32(b, sm, cfg)
					})
					if ck.ErrMsg != "" {
						iCands = append(iCands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
						continue
					}
					iMods = append(iMods, ck.Mod)
					fn := ck.Fn
					thr := uint32(2 * ks * 32)
					launch := func(cl *cudaLayer) {
						e.setPtr(0, cl.w1.PtrW4)
						e.setPtr(1, cl.w3.PtrW4)
						e.setPtr(2, cl.w1.ScaleW4)
						e.setPtr(3, cl.w3.ScaleW4)
						e.setPtr(4, xIn32)
						e.setPtr(5, xSc32)
						e.setPtr(6, e.dHB)
						e.setU32(7, hidden)
						e.setU32(8, dim)
						e.setU32(9, B32)
						e.launch(fn, 1, (hidden+15)/16, 1, thr, 1, 1, 10)
						e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, B32)
					}
					_ = driver.MemsetD8Async(e.dHB, 0, uint64(B32*hidden*2), e.stream)
					launch(cl0)
					_ = driver.StreamSynchronize(e.stream)
					gotI8 := make([]int8, int(B32*hidden))
					_ = driver.MemcpyDtoH(unsafe.Pointer(&gotI8[0]), e.dXFP16, uint64(len(gotI8)))
					gotSc := readF32(e.dXScale, int(B32))
					gotOut := make([]float32, len(gotI8))
					for bIdx := 0; bIdx < int(B32); bIdx++ {
						sc := gotSc[bIdx]
						base := bIdx * int(hidden)
						for j := 0; j < int(hidden); j++ {
							gotOut[base+j] = float32(gotI8[base+j]) * sc
						}
					}
					md, cos := compareF32Slices(refOut, gotOut)
					drop := ""
					if cos < 0.999 {
						drop = fmt.Sprintf("PARITY FAIL cos=%.6f maxDiff=%.4f", cos, md)
					}
					iCands = append(iCands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
				}
			}
		}
		_ = prodFFN32
		runLabTournament(e, evS, evE, "I: B=32 FFN GateUp+SwiGLU+Had32 [9728x2560] vs Prod (2x TC32 + SwiGLU)",
			func(cl *cudaLayer) {
				e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, xIn32, xSc32, e.dHB, B32, 3, 1)
				e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, xIn32, xSc32, e.dHB2, B32, 3, 1)
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B32)
			},
			iCands, 4)
		for _, m := range iMods {
			driver.UnloadModule(m)
		}
	}

	// =========================================================================
	// SUITE J: B=64 QKV Diagnostic + Zero-SMEM SplitKAddRMSNormI8 (B=32, 64, 512)
	// =========================================================================
	if wantSuite("sk_qkv64") {
		const B64 = uint32(64)
		e.launchRMSNormI8(e.dX, e.layers[0].attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B64)
		_ = driver.StreamSynchronize(e.stream)

		j1Cands := []labBenchEntry{
			{
				Name:     "fused_qkv_tc64_c2",
				Cosine:   1.0,
				LaunchFn: func(cl *cudaLayer) { e.launchMatVecW4A8QKV64(cl, e.dXFP16, e.dXScale, B64) },
			},
			{
				Name:     "fused_qkv_reg16x64",
				Cosine:   1.0,
				LaunchFn: func(cl *cudaLayer) { e.launchMatVecW4A8QKVReg64(cl, e.dXFP16, e.dXScale, B64) },
			},
		}
		runLabTournament(e, evS, evE, "J1: B=64 QKV [6144x2560] vs Prod Separate 3x TC64",
			func(cl *cudaLayer) {
				e.launchMatVecI8SlimForceTC(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, B64, 0, 1)
				e.launchMatVecI8SlimForceTC(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, B64, 0, 1)
				e.launchMatVecI8SlimForceTC(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, B64, 0, 1)
			},
			j1Cands, 5)

		// J2: Zero-SMEM SplitKAddRMSNormI8 across B=32, B=64, B=512!
		// Populate dHB with realistic FP16 partials (splitK=2)
		e.launchMatVecI8SlimForceTC(e.layers[0].wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, 64, 3, 2)
		_ = driver.StreamSynchronize(e.stream)

		var skMods []driver.Module
		type skEntry struct {
			name string
			fn   driver.Function
			nw   int
			st   map[int]labPTXStats
		}
		var skCompiled []skEntry
		for _, nw := range []int{4, 8} {
			for _, mc := range []int{0, 2} {
				name := fmt.Sprintf("skrn_w%d_reg_c%d", nw, mc)
				cfg := ptx.LabSplitKRNICfg{Name: name, NWarps: nw, MinCTA: mc}
				ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabSplitKAddRMSNormI8(b, sm, cfg)
				})
				if ck.ErrMsg != "" {
					fmt.Printf("  DROP %s: %s\n", name, ck.ErrMsg)
					continue
				}
				skMods = append(skMods, ck.Mod)
				skCompiled = append(skCompiled, skEntry{name: name, fn: ck.Fn, nw: nw, st: ck.Stats})
			}
		}

		// Save dX snapshot to compare parity on B=64 (since splitk_add_rmsnorm_i8 updates dX in-place!)
		dXBackup := make([]float32, int(64*dim))
		_ = driver.MemcpyDtoH(unsafe.Pointer(&dXBackup[0]), e.dX, uint64(len(dXBackup)*4))
		e.launchSplitKAddRMSNormI8(e.dX, e.dHB, e.layers[0].ffnNorm.Ptr, e.dXFP16, e.dXScale, 64, dim, 2, eps)
		_ = driver.StreamSynchronize(e.stream)
		refDX := readF32(e.dX, int(64*dim))
		refI8 := make([]int8, int(64*dim))
		_ = driver.MemcpyDtoH(unsafe.Pointer(&refI8[0]), e.dXFP16, uint64(len(refI8)))

		for _, B := range []uint32{32, 64, 512} {
			var j2Cands []labBenchEntry
			for _, sc := range skCompiled {
				fn := sc.fn
				thr := uint32(sc.nw * 32)
				var md, cos float64 = 0, 1.0
				drop := ""
				if B == 64 {
					_ = driver.MemcpyHtoD(e.dX, unsafe.Pointer(&dXBackup[0]), uint64(len(dXBackup)*4))
					e.setPtr(0, e.dX)
					e.setPtr(1, e.dHB)
					e.setPtr(2, e.layers[0].ffnNorm.Ptr)
					e.setPtr(3, e.dXFP16)
					e.setPtr(4, e.dXScale)
					e.setU32(5, 64)
					e.setU32(6, dim)
					e.setU32(7, 2)
					e.setF32(8, eps)
					e.setU32(9, 0)
					e.launch(fn, 64, 1, 1, thr, 1, 1, 10)
					_ = driver.StreamSynchronize(e.stream)
					md, cos = compareF32Slices(refDX, readF32(e.dX, int(64*dim)))
					gotI8 := make([]int8, int(64*dim))
					_ = driver.MemcpyDtoH(unsafe.Pointer(&gotI8[0]), e.dXFP16, uint64(len(gotI8)))
					i8Diff := 0
					for k := range refI8 {
						if refI8[k] != gotI8[k] {
							i8Diff++
						}
					}
					if cos < 0.999999 || i8Diff > 0 {
						drop = fmt.Sprintf("PARITY FAIL cos=%.6f i8Diff=%d", cos, i8Diff)
					}
				}
				bVal := B
				j2Cands = append(j2Cands, labBenchEntry{
					Name: sc.name, Stats: sc.st, MaxDiff: md, Cosine: cos, DropNote: drop,
					LaunchFn: func(cl *cudaLayer) {
						e.setPtr(0, e.dXB2) // scratch so dX doesn't blow up across bursts!
						e.setPtr(1, e.dHB)
						e.setPtr(2, cl.ffnNorm.Ptr)
						e.setPtr(3, e.dXFP16)
						e.setPtr(4, e.dXScale)
						e.setU32(5, bVal)
						e.setU32(6, dim)
						e.setU32(7, 2)
						e.setF32(8, eps)
						e.setU32(9, 0)
						e.launch(fn, bVal, 1, 1, thr, 1, 1, 10)
					},
				})
			}
			bVal := B
			runLabTournament(e, evS, evE, fmt.Sprintf("J2: Zero-SMEM SplitKAddRMSNormI8 [B=%d, K=%d, SK=2] vs Prod", B, dim),
				func(cl *cudaLayer) {
					e.launchSplitKAddRMSNormI8(e.dXB2, e.dHB, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, bVal, dim, 2, eps)
				},
				j2Cands, 5)
		}
		// Restore dX
		_ = driver.MemcpyHtoD(e.dX, unsafe.Pointer(&dXBackup[0]), uint64(len(dXBackup)*4))
		for _, m := range skMods {
			driver.UnloadModule(m)
		}
	}

	// =========================================================================
	// SUITE K: pp512 Prefill 64x128 TC GEMM (MinCTA x SwizzleM)
	// =========================================================================
	if wantSuite("pp512") {
		const B512 = uint32(512)
		cl0 := &e.layers[0]
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B512)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecI8CachedTile(cl0.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, B512, 3, 1, true)
		_ = driver.StreamSynchronize(e.stream)
		refW1 := readF16AsF32(e.dHB, int(B512*hidden))

		var kCands []labBenchEntry
		var kMods []driver.Module
		for _, swz := range []int{0, 4, 8} {
			for _, mc := range []int{0, 2} {
				name := fmt.Sprintf("tc128_s%d_c%d", swz, mc)
				cfg := ptx.LabTC64x128Cfg{Name: name, SwizzleM: swz, MinCTA: mc}
				ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabW4TC64x128F16(b, sm, cfg)
				})
				if ck.ErrMsg != "" {
					kCands = append(kCands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				kMods = append(kMods, ck.Mod)
				fn := ck.Fn
				launch := func(cl *cudaLayer) {
					e.setPtr(0, cl.w1.PtrW4)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, cl.w1.ScaleW4)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, e.dHB)
					e.setPtr(5, 0)
					e.setU32(6, hidden)
					e.setU32(7, dim)
					e.setU32(8, B512)
					e.setU32(9, 3)
					e.launch(fn, (B512+127)/128, (hidden+63)/64, 1, 256, 1, 1, 10)
				}
				_ = driver.MemsetD8Async(e.dHB, 0, uint64(B512*hidden*2), e.stream)
				launch(cl0)
				_ = driver.StreamSynchronize(e.stream)
				md, cos := compareF32Slices(refW1, readF16AsF32(e.dHB, int(B512*hidden)))
				drop := ""
				if cos < 0.99999 {
					drop = fmt.Sprintf("PARITY FAIL cos=%.6f maxDiff=%.4f", cos, md)
				}
				kCands = append(kCands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
			}
		}
		runLabTournament(e, evS, evE, "K: pp512 64x128 TC GEMM W1 [9728x2560, B=512] vs Prod 64x128_f16",
			func(cl *cudaLayer) { e.launchMatVecI8CachedTile(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, B512, 3, 1, true) },
			kCands, 3)
		for _, m := range kMods {
			driver.UnloadModule(m)
		}
	}

	// =========================================================================
	// SUITE L: TC-GQA Multi-Seq Attention Occupancy (.maxntid + .minnctapersm)
	// =========================================================================
	if wantSuite("tcattn") {
		nHeads := uint32(e.Spec.NHeads)
		nKV := uint32(e.Spec.NKVHeads)
		hd := uint32(e.Spec.HeadDim)
		attnScale := e.Spec.AttnScale

		var lMods []driver.Module
		type lEntry struct {
			name string
			fn   driver.Function
			st   map[int]labPTXStats
		}
		var lCompiled []lEntry
		for _, mc := range []int{0, 2, 3} {
			name := fmt.Sprintf("tcattn_c%d", mc)
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabTCDecodeAttn(b, sm, name, mc)
			})
			if ck.ErrMsg != "" {
				fmt.Printf("  DROP %s: %s\n", name, ck.ErrMsg)
				continue
			}
			lMods = append(lMods, ck.Mod)
			lCompiled = append(lCompiled, lEntry{name: name, fn: ck.Fn, st: ck.Stats})
		}

		for _, cfg := range []struct {
			B      uint32
			seqCap uint32
			seqLen int32
		}{
			{16, 256, 192},
			{32, 128, 96},
			{64, 64, 48},
		} {
			ctrl := e.hCtrl.Int32s()
			ctrl[0] = 0
			ctrl[1] = cfg.seqLen - 1
			ctrl[2] = cfg.seqLen
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			_ = driver.StreamSynchronize(e.stream)

			launchTC := func(fn driver.Function, l int) {
				e.setPtr(0, e.dQ)
				e.setPtr(1, e.dKCache[l])
				e.setPtr(2, e.dVCache[l])
				e.setPtr(3, e.dAttnOut)
				e.setPtr(4, e.dCtrl)
				e.setPtr(5, 0)
				e.setPtr(6, 0)
				e.setU32(7, nHeads)
				e.setU32(8, nKV)
				e.setU32(9, hd)
				e.setU32(10, cfg.seqCap)
				e.setU32(11, 0)
				e.setU32(12, 1)
				e.setU32(13, 0)
				e.setF32(14, attnScale)
				e.launch(fn, nKV, cfg.B, 1, 128, 1, 1, 15)
			}

			launchTC(e.k.attnDecodeMultiSeqF16TC, 0)
			_ = driver.StreamSynchronize(e.stream)
			refA := readF32(e.dAttnOut, int(cfg.B*qDim))

			var lCands []labBenchEntry
			for _, lc := range lCompiled {
				fn := lc.fn
				_ = driver.MemsetD8Async(e.dAttnOut, 0, uint64(cfg.B*qDim*4), e.stream)
				launchTC(fn, 0)
				_ = driver.StreamSynchronize(e.stream)
				md, cos := compareF32Slices(refA, readF32(e.dAttnOut, int(cfg.B*qDim)))
				lIdx := 0
				lCands = append(lCands, labBenchEntry{
					Name: lc.name, Stats: lc.st, MaxDiff: md, Cosine: cos,
					LaunchFn: func(_ *cudaLayer) {
						launchTC(fn, lIdx%len(e.layers))
						lIdx++
					},
				})
			}
			pIdx := 0
			runLabTournament(e, evS, evE, fmt.Sprintf("L: TC-GQA MultiSeq Attn [B=%d, L=%d] vs Prod TCAttn", cfg.B, cfg.seqLen),
				func(_ *cudaLayer) {
					launchTC(e.k.attnDecodeMultiSeqF16TC, pIdx%len(e.layers))
					pIdx++
				},
				lCands, 5)
		}
		for _, m := range lMods {
			driver.UnloadModule(m)
		}
	}
}
