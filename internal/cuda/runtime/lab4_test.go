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

// TestCUDAKernelLabRound4 sweeps the next 5 major Wave v28 bottlenecks:
//   - Suite M (gu64): B=64 DualGateUp+SwiGLU 16x64 (KSlices=1 Zero-SMEM & KSlices=2) + B=32 KSlices=1 Zero-SMEM!
//   - Suite N (b1_l2): B=1 Zero-SMEM L2-Direct dp4a (DualGU, QKV, LM-Head) + 16/32-warp B=1 Norm/Quant/Had32!
//   - Suite O (gu8_16): B=8 & B=16 DualGateUp+SwiGLU (KSlices=2/4/8 x Inline-Sign vs Unsigned)!
//   - Suite P (lm_batch): B=32 & B=64 LM-Head [151936x2560] (unblocked Reg16x32 vs TC32 vs TC64_f16)!
//   - Suite Q (prefill_attn): pp512 attn_prefill_f16_tc (.maxntid 128, 1, 1 + .minnctapersm)!
func TestCUDAKernelLabRound4(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Kernel Lab Round 4 sweeps")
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
	vocab := uint32(e.Spec.VocabSize)
	eps := e.Spec.RMSNormEps

	fmt.Printf("\n=== CUDA KERNEL LAB ROUND 4 [%s sm_%d | %d SMs | L=%d D=%d H=%d Q=%d KV=%d V=%d] ===\n",
		e.Info.Name, targetSM, e.Info.MultiProcessorCount, len(e.layers), dim, hidden, qDim, kvDim, vocab)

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
	readI8Scaled := func(pI8, pSc driver.DevicePtr, B, K uint32) []float32 {
		raw := make([]int8, int(B*K))
		_ = driver.MemcpyDtoH(unsafe.Pointer(&raw[0]), pI8, uint64(len(raw)))
		sc := readF32(pSc, int(B))
		out := make([]float32, len(raw))
		for b := 0; b < int(B); b++ {
			s := sc[b]
			base := b * int(K)
			for j := 0; j < int(K); j++ {
				out[base+j] = float32(raw[base+j]) * s
			}
		}
		return out
	}

	cl0 := &e.layers[0]

	// =========================================================================
	// SUITE M: B=64 DualGateUp+SwiGLU 16x64 (KSlices=1 Zero-SMEM & KSlices=2)
	//          + B=32 KSlices=1 Zero-SMEM vs v28 KSlices=2 Winner!
	// =========================================================================
	if wantSuite("gu64") {
		xIn := e.dWFP16
		xSc := e.dWScale

		// M1: B=32 KSlices=1 Zero-SMEM vs v28 DualGU32 (KSlices=2)
		const B32 = uint32(32)
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, xIn, xSc, dim, eps, B32)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8DualGateUpSwiGLU32(cl0, xIn, xSc, B32)
		e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, B32)
		_ = driver.StreamSynchronize(e.stream)
		ref32 := readI8Scaled(e.dXFP16, e.dXScale, B32, hidden)

		var m1Cands []labBenchEntry
		var m1Mods []driver.Module
		for _, uns := range []bool{false, true} {
			for _, mc := range []int{0, 2, 4} {
				uTag := "s"
				if uns {
					uTag = "u"
				}
				name := fmt.Sprintf("dual_gu32_k1_%s_c%d", uTag, mc)
				cfg := ptx.LabDualGUNSCfg{Name: name, NSlices: 2, KSlices: 1, UnsignedNibble: uns, MinCTA: mc}
				ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabDualGateUpNS(b, sm, cfg)
				})
				if ck.ErrMsg != "" {
					m1Cands = append(m1Cands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				m1Mods = append(m1Mods, ck.Mod)
				fn := ck.Fn
				launch := func(cl *cudaLayer) {
					e.setPtr(0, cl.w1.PtrW4)
					e.setPtr(1, cl.w3.PtrW4)
					e.setPtr(2, cl.w1.ScaleW4)
					e.setPtr(3, cl.w3.ScaleW4)
					e.setPtr(4, xIn)
					e.setPtr(5, xSc)
					e.setPtr(6, e.dHB)
					e.setU32(7, hidden)
					e.setU32(8, dim)
					e.setU32(9, B32)
					e.launch(fn, 1, (hidden+15)/16, 1, 64, 1, 1, 10)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, B32)
				}
				_ = driver.MemsetD8Async(e.dHB, 0, uint64(B32*hidden*2), e.stream)
				launch(cl0)
				_ = driver.StreamSynchronize(e.stream)
				md, cos := compareF32Slices(ref32, readI8Scaled(e.dXFP16, e.dXScale, B32, hidden))
				drop := ""
				if cos < 0.999 {
					drop = fmt.Sprintf("PARITY FAIL cos=%.6f maxDiff=%.4f", cos, md)
				}
				m1Cands = append(m1Cands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
			}
		}
		runLabTournament(e, evS, evE, "M1: B=32 Zero-SMEM DualGU32 (KSlices=1) vs v28 DualGU32 (KSlices=2)",
			func(cl *cudaLayer) {
				e.launchMatVecW4A8DualGateUpSwiGLU32(cl, xIn, xSc, B32)
				e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, B32)
			},
			m1Cands, 5)
		for _, m := range m1Mods {
			driver.UnloadModule(m)
		}

		// M2: B=64 DualGateUp+SwiGLU 16x64 (KSlices=1 & 2) vs Prod GateUp64 + SwiGLUI8IO!
		const B64 = uint32(64)
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, xIn, xSc, dim, eps, B64)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8GateUp64(cl0, xIn, xSc, B64)
		e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B64)
		_ = driver.StreamSynchronize(e.stream)
		ref64 := readI8Scaled(e.dXFP16, e.dXScale, B64, hidden)

		var m2Cands []labBenchEntry
		var m2Mods []driver.Module
		m2Cands = append(m2Cands, labBenchEntry{
			Name:   "prod_2x_tc64_c2+swiglu",
			Cosine: 1.0,
			LaunchFn: func(cl *cudaLayer) {
				e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, xIn, xSc, e.dHB, B64, 3, 1)
				e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, xIn, xSc, e.dHB2, B64, 3, 1)
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B64)
			},
		})
		for _, ks := range []int{1, 2} {
			for _, uns := range []bool{false, true} {
				for _, mc := range []int{0, 2} {
					if ks == 2 && mc == 2 {
						continue
					}
					uTag := "s"
					if uns {
						uTag = "u"
					}
					name := fmt.Sprintf("dual_gu64_k%d_%s_c%d", ks, uTag, mc)
					cfg := ptx.LabDualGUNSCfg{Name: name, NSlices: 4, KSlices: ks, UnsignedNibble: uns, MinCTA: mc}
					ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
						ptx.EmitLabDualGateUpNS(b, sm, cfg)
					})
					if ck.ErrMsg != "" {
						m2Cands = append(m2Cands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
						continue
					}
					m2Mods = append(m2Mods, ck.Mod)
					fn := ck.Fn
					thr := uint32(4 * ks * 32)
					launch := func(cl *cudaLayer) {
						e.setPtr(0, cl.w1.PtrW4)
						e.setPtr(1, cl.w3.PtrW4)
						e.setPtr(2, cl.w1.ScaleW4)
						e.setPtr(3, cl.w3.ScaleW4)
						e.setPtr(4, xIn)
						e.setPtr(5, xSc)
						e.setPtr(6, e.dHB)
						e.setU32(7, hidden)
						e.setU32(8, dim)
						e.setU32(9, B64)
						e.launch(fn, 1, (hidden+15)/16, 1, thr, 1, 1, 10)
						e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, B64)
					}
					_ = driver.MemsetD8Async(e.dHB, 0, uint64(B64*hidden*2), e.stream)
					launch(cl0)
					_ = driver.StreamSynchronize(e.stream)
					md, cos := compareF32Slices(ref64, readI8Scaled(e.dXFP16, e.dXScale, B64, hidden))
					drop := ""
					if cos < 0.999 {
						drop = fmt.Sprintf("PARITY FAIL cos=%.6f maxDiff=%.4f", cos, md)
					}
					m2Cands = append(m2Cands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
				}
			}
		}
		runLabTournament(e, evS, evE, "M2: B=64 DualGateUp+SwiGLU 16x64 vs v28 GateUp64+SwiGLU",
			func(cl *cudaLayer) {
				e.launchMatVecW4A8GateUp64(cl, xIn, xSc, B64)
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B64)
			},
			m2Cands, 4)
		for _, m := range m2Mods {
			driver.UnloadModule(m)
		}
	}

	// =========================================================================
	// SUITE N: B=1 Zero-SMEM L2-Direct dp4a (DualGU, QKV, LM-Head) + 16/32w Norm/Quant/Had32
	// =========================================================================
	if wantSuite("b1_l2") {
		// N1: B=1 Zero-SMEM L2-Direct DualGU vs v28 SMEM DualGU
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8B1DualGU(cl0, e.dXFP16, e.dXScale)
		_ = driver.StreamSynchronize(e.stream)
		refGU := readF16AsF32(e.dHB, int(hidden))

		var n1Cands []labBenchEntry
		var n1Mods []driver.Module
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
						name := fmt.Sprintf("mv_gu_l2_w%d_r%d_%s_c%d", nw, nr, uTag, mc)
						cfg := ptx.LabB1MatVecCfg{Name: name, NWarps: nw, NRowsPerWarp: nr, Unsigned: uns, MinCTA: mc}
						ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
							ptx.EmitLabMatVecW4DualGU_L2(b, sm, cfg)
						})
						if ck.ErrMsg != "" {
							n1Cands = append(n1Cands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
							continue
						}
						n1Mods = append(n1Mods, ck.Mod)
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
						md, cos := compareF32Slices(refGU, readF16AsF32(e.dHB, int(hidden)))
						drop := ""
						if cos < 0.99999 {
							drop = fmt.Sprintf("PARITY FAIL cos=%.6f maxDiff=%.4f", cos, md)
						}
						n1Cands = append(n1Cands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
					}
				}
			}
		}
		runLabTournament(e, evS, evE, "N1: B=1 Zero-SMEM L2-Direct DualGU vs v28 SMEM DualGU",
			func(cl *cudaLayer) { e.launchMatVecW4A8B1DualGU(cl, e.dXFP16, e.dXScale) },
			n1Cands, 5)
		for _, m := range n1Mods {
			driver.UnloadModule(m)
		}

		// N2: B=1 Zero-SMEM L2-Direct QKV vs v28 SMEM QKV
		e.launchRMSNormI8(e.dX, cl0.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8B1QKV(cl0, e.dXFP16, e.dXScale)
		_ = driver.StreamSynchronize(e.stream)
		refQ := readF32(e.dQ, int(qDim))
		refK := readF32(e.dK, int(kvDim))
		refV := readF32(e.dV, int(kvDim))

		var n2Cands []labBenchEntry
		var n2Mods []driver.Module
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
						name := fmt.Sprintf("mv_qkv_l2_w%d_r%d_%s_c%d", nw, nr, uTag, mc)
						cfg := ptx.LabB1MatVecCfg{Name: name, NWarps: nw, NRowsPerWarp: nr, Unsigned: uns, MinCTA: mc}
						ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
							ptx.EmitLabMatVecW4QKV_L2(b, sm, cfg)
						})
						if ck.ErrMsg != "" {
							n2Cands = append(n2Cands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
							continue
						}
						n2Mods = append(n2Mods, ck.Mod)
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
						n2Cands = append(n2Cands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
					}
				}
			}
		}
		runLabTournament(e, evS, evE, "N2: B=1 Zero-SMEM L2-Direct QKV vs v28 SMEM QKV",
			func(cl *cudaLayer) { e.launchMatVecW4A8B1QKV(cl, e.dXFP16, e.dXScale) },
			n2Cands, 5)
		for _, m := range n2Mods {
			driver.UnloadModule(m)
		}

		// N3: B=1 Zero-X-SMEM L2-Direct LM-Head vs v28 lmhead_w4a8_argmax
		e.launchLMHeadW4ArgMax(e.lmHead, dim, eps, false)
		_ = driver.StreamSynchronize(e.stream)
		var refTok int32
		_ = driver.MemcpyDtoH(unsafe.Pointer(&refTok), e.dArgMax, 4)

		var n3Cands []labBenchEntry
		var n3Mods []driver.Module
		for _, nw := range []int{4, 8} {
			for _, nr := range []int{1, 2} {
				for _, gMul := range []int{2, 4, 8} {
					if nw == 4 && gMul == 2 {
						continue
					}
					name := fmt.Sprintf("lm_l2_w%d_r%d_g%dx", nw, nr, gMul)
					cfg := ptx.LabLMHeadW4Cfg{Name: name, NWarps: nw, NRowsPerWarp: nr, Unsigned: true, MinCTA: 2}
					ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
						ptx.EmitLabLMHeadW4ArgMax_L2(b, sm, cfg)
					})
					if ck.ErrMsg != "" {
						n3Cands = append(n3Cands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
						continue
					}
					n3Mods = append(n3Mods, ck.Mod)
					fn := ck.Fn
					nWarps := uint32(nw)
					nCTAs := uint32(e.Info.MultiProcessorCount * gMul)
					launch := func(_ *cudaLayer) {
						e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1)
						e.setPtr(0, e.lmHead.PtrW4)
						e.setPtr(1, e.lmHead.ScaleW4)
						e.setPtr(2, e.dXFP16)
						e.setPtr(3, e.dXScale)
						e.setPtr(4, e.dLogits)
						e.setU32(5, vocab)
						e.setU32(6, dim)
						e.launch(fn, nCTAs, 1, 1, 32, nWarps, 1, 7)
						e.setPtr(0, e.dLogits)
						e.setPtr(1, e.dArgMax)
						e.setPtr(2, 0)
						e.setPtr(3, 0)
						e.setU32(4, nCTAs)
						e.launch(e.k.lmHeadMIPSFinish, 1, 1, 1, 32, 1, 1, 5)
					}
					launch(cl0)
					_ = driver.StreamSynchronize(e.stream)
					var gotTok int32
					_ = driver.MemcpyDtoH(unsafe.Pointer(&gotTok), e.dArgMax, 4)
					drop := ""
					if gotTok != refTok {
						drop = fmt.Sprintf("TOP1 MISMATCH got=%d want=%d", gotTok, refTok)
					}
					n3Cands = append(n3Cands, labBenchEntry{Name: name, Stats: ck.Stats, Cosine: 1.0, DropNote: drop, LaunchFn: launch})
				}
			}
		}
		runLabTournament(e, evS, evE, "N3: B=1 Zero-X-SMEM L2-Direct LM-Head vs v28 W4LM-ArgMax (36x scaled!)",
			func(_ *cudaLayer) { e.launchLMHeadW4ArgMax(e.lmHead, dim, eps, false) },
			n3Cands, 5)
		for _, m := range n3Mods {
			driver.UnloadModule(m)
		}

		// N4: B=1 High-Warp (16/32w) RMSNormI8, QuantF32ToI8, Had32Quant
		var n4Mods []driver.Module
		var rnCands []labBenchEntry
		for _, nw := range []int{16, 32} {
			name := fmt.Sprintf("rn_b1_w%d", nw)
			cfg := ptx.LabNormQuantCfg{Name: name, NWarps: nw, RegCache: true, MaxK: 4096}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabRMSNormI8(b, sm, cfg)
			})
			if ck.ErrMsg != "" {
				rnCands = append(rnCands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
				continue
			}
			n4Mods = append(n4Mods, ck.Mod)
			fn := ck.Fn
			thr := uint32(nw * 32)
			rnCands = append(rnCands, labBenchEntry{
				Name: name, Stats: ck.Stats, Cosine: 1.0,
				LaunchFn: func(cl *cudaLayer) {
					e.setPtr(0, e.dX)
					e.setPtr(1, cl.attnNorm.Ptr)
					e.setPtr(2, e.dXFP16)
					e.setPtr(3, e.dXScale)
					e.setU32(4, dim)
					e.setF32(5, eps)
					e.setU32(6, 0)
					e.launch(fn, 1, 1, 1, thr, 1, 1, 7)
				},
			})
		}
		runLabTournament(e, evS, evE, "N4a: B=1 RMSNormI8 [K=2560] 16w/32w vs v27 8w",
			func(cl *cudaLayer) { e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1) },
			rnCands, 5)

		var qCands []labBenchEntry
		for _, nw := range []int{16, 32} {
			name := fmt.Sprintf("qi8_b1_w%d", nw)
			cfg := ptx.LabNormQuantCfg{Name: name, NWarps: nw, RegCache: true, MaxK: 4096}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabQuantF32ToI8(b, sm, cfg)
			})
			if ck.ErrMsg != "" {
				qCands = append(qCands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
				continue
			}
			n4Mods = append(n4Mods, ck.Mod)
			fn := ck.Fn
			thr := uint32(nw * 32)
			qCands = append(qCands, labBenchEntry{
				Name: name, Stats: ck.Stats, Cosine: 1.0,
				LaunchFn: func(_ *cudaLayer) {
					e.setPtr(0, e.dQ)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, e.dXScale)
					e.setU32(3, qDim)
					e.launch(fn, 1, 1, 1, thr, 1, 1, 4)
				},
			})
		}
		runLabTournament(e, evS, evE, "N4b: B=1 QuantF32ToI8 [K=4096] 16w/32w vs v27 8w",
			func(_ *cudaLayer) { e.launchQuantF32ToI8(e.dQ, e.dXFP16, e.dXScale, qDim, 1) },
			qCands, 5)

		var hCands []labBenchEntry
		for _, nw := range []int{32} {
			name := fmt.Sprintf("had32_b1_w%d", nw)
			cfg := ptx.LabNormQuantCfg{Name: name, NWarps: nw, RegCache: true, MaxK: 16384}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabHad32QuantSweep(b, sm, cfg)
			})
			if ck.ErrMsg != "" {
				hCands = append(hCands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
				continue
			}
			n4Mods = append(n4Mods, ck.Mod)
			fn := ck.Fn
			thr := uint32(nw * 32)
			hCands = append(hCands, labBenchEntry{
				Name: name, Stats: ck.Stats, Cosine: 1.0,
				LaunchFn: func(_ *cudaLayer) {
					e.setPtr(0, e.dHB)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, e.dXScale)
					e.setU32(3, hidden)
					e.launch(fn, 1, 1, 1, thr, 1, 1, 4)
				},
			})
		}
		runLabTournament(e, evS, evE, "N4c: B=1 Had32Quant [K=9728] 32w vs v27 16w",
			func(_ *cudaLayer) { e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 1) },
			hCands, 5)
		for _, m := range n4Mods {
			driver.UnloadModule(m)
		}
	}

	// =========================================================================
	// SUITE O: B=8 & B=16 DualGateUp+SwiGLU (KSlices=2/4/8 x Inline-Sign vs Unsigned)
	// =========================================================================
	if wantSuite("gu8_16") {
		for _, tileN := range []int{8, 16} {
			uB := uint32(tileN)
			e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			_ = driver.StreamSynchronize(e.stream)
			if tileN == 8 {
				e.launchMatVecW4A8DualGateUpSwiGLU8(cl0, e.dXFP16, e.dXScale, uB)
			} else {
				e.launchMatVecW4A8DualGateUpSwiGLU16(cl0, e.dXFP16, e.dXScale, uB)
			}
			_ = driver.StreamSynchronize(e.stream)
			refOut := readF16AsF32(e.dHB, int(uB*hidden))

			var oCands []labBenchEntry
			var oMods []driver.Module
			for _, ks := range []int{2, 4, 8} {
				for _, uns := range []bool{false, true} {
					for _, mc := range []int{0, 2} {
						if ks == 8 && mc == 2 && tileN == 8 {
							continue
						}
						uTag := "s"
						if uns {
							uTag = "u"
						}
						name := fmt.Sprintf("dgu%d_k%d_%s_c%d", tileN, ks, uTag, mc)
						cfg := ptx.LabDualGateUpCfg{Name: name, TileN: tileN, KSlices: ks, UnsignedNibble: uns, MinCTA: mc}
						ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
							ptx.EmitLabDualGateUpSwiGLU(b, sm, cfg)
						})
						if ck.ErrMsg != "" {
							oCands = append(oCands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
							continue
						}
						oMods = append(oMods, ck.Mod)
						fn := ck.Fn
						thr := uint32(ks * 32)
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
							e.setU32(9, uB)
							e.launch(fn, 1, (hidden+15)/16, 1, thr, 1, 1, 10)
						}
						_ = driver.MemsetD8Async(e.dHB, 0, uint64(uB*hidden*2), e.stream)
						launch(cl0)
						_ = driver.StreamSynchronize(e.stream)
						md, cos := compareF32Slices(refOut, readF16AsF32(e.dHB, int(uB*hidden)))
						drop := ""
						if cos < 0.9999 {
							drop = fmt.Sprintf("PARITY FAIL cos=%.6f maxDiff=%.4f", cos, md)
						}
						oCands = append(oCands, labBenchEntry{Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos, DropNote: drop, LaunchFn: launch})
					}
				}
			}
			tN := tileN
			runLabTournament(e, evS, evE, fmt.Sprintf("O: B=%d DualGateUp+SwiGLU 16x%d [9728x2560] vs Prod (KSlices=8, u)", tN, tN),
				func(cl *cudaLayer) {
					if tN == 8 {
						e.launchMatVecW4A8DualGateUpSwiGLU8(cl, e.dXFP16, e.dXScale, uB)
					} else {
						e.launchMatVecW4A8DualGateUpSwiGLU16(cl, e.dXFP16, e.dXScale, uB)
					}
				},
				oCands, 5)
			for _, m := range oMods {
				driver.UnloadModule(m)
			}
		}
	}

	// =========================================================================
	// SUITE P: B=32 LM-Head [151936x2560] (Unblocked Reg16x32 vs Prod TC 64x32 vs TC 64x64_f16)
	// =========================================================================
	if wantSuite("lm_batch") {
		const B32 = uint32(32)
		e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B32)
		_ = driver.StreamSynchronize(e.stream)

		pCands := []labBenchEntry{
			{
				Name:   "lm32_reg16x32_unblocked",
				Cosine: 1.0,
				LaunchFn: func(_ *cudaLayer) {
					e.setPtr(0, e.lmHead.PtrW4)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, e.lmHead.ScaleW4)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, e.dLogits)
					e.setPtr(5, 0)
					e.setU32(6, vocab)
					e.setU32(7, dim)
					e.setU32(8, B32)
					e.setU32(9, 3)
					e.launch(e.k.gemmW4A8Reg32, 1, (vocab+15)/16, 1, 128, 1, 1, 10)
				},
			},
			{
				Name:   "lm32_tc64x64_f16_c2",
				Cosine: 1.0,
				LaunchFn: func(_ *cudaLayer) {
					e.setPtr(0, e.lmHead.PtrW4)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, e.lmHead.ScaleW4)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, e.dLogits)
					e.setPtr(5, 0)
					e.setU32(6, vocab)
					e.setU32(7, dim)
					e.setU32(8, B32)
					e.setU32(9, 3)
					e.launch(e.k.gemmW4A8TC64F16, 1, (vocab+63)/64, 1, 256, 1, 1, 10)
				},
			},
		}
		runLabTournament(e, evS, evE, "P: B=32 LM-Head [151936x2560] vs Prod TC 64x32 (36x scaled!)",
			func(_ *cudaLayer) { e.launchMatVecI8Slim(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, B32, 3, 1) },
			pCands, 5)
	}

	// =========================================================================
	// SUITE Q: pp512 Prefill attn_prefill_f16_tc (.maxntid 128, 1, 1 + .minnctapersm)
	// =========================================================================
	if wantSuite("prefill_attn") {
		const B512 = uint32(512)
		nHeads := uint32(e.Spec.NHeads)
		nKV := uint32(e.Spec.NKVHeads)
		hd := uint32(e.Spec.HeadDim)
		maxSeq := uint32(e.maxSeqLen)
		attnScale := e.Spec.AttnScale

		launchPA := func(fn driver.Function, l int) {
			e.setPtr(0, e.dQ)
			e.setPtr(1, e.dKCache[l])
			e.setPtr(2, e.dVCache[l])
			e.setPtr(3, e.dAttnOut)
			e.setU32(4, 0)
			e.setU32(5, nHeads)
			e.setU32(6, nKV)
			e.setU32(7, hd)
			e.setU32(8, maxSeq)
			e.setU32(9, 0)
			e.setF32(10, attnScale)
			e.setF32(11, 0)
			e.setU32(12, B512)
			e.setU32(13, 0)
			e.launch(fn, nHeads, (B512+63)/64, 1, 128, 1, 1, 14)
		}
		launchPA(e.k.attnPrefillF16TC, 0)
		_ = driver.StreamSynchronize(e.stream)
		refPA := readF32(e.dAttnOut, int(B512*qDim))

		var qCands []labBenchEntry
		var qMods []driver.Module
		for _, mc := range []int{0, 2} {
			name := fmt.Sprintf("prefill_attn_c%d", mc)
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabAttnPrefillF16TC(b, sm, name, mc)
			})
			if ck.ErrMsg != "" {
				qCands = append(qCands, labBenchEntry{Name: name, Stats: ck.Stats, DropNote: ck.ErrMsg})
				continue
			}
			qMods = append(qMods, ck.Mod)
			fn := ck.Fn
			_ = driver.MemsetD8Async(e.dAttnOut, 0, uint64(B512*qDim*4), e.stream)
			launchPA(fn, 0)
			_ = driver.StreamSynchronize(e.stream)
			md, cos := compareF32Slices(refPA, readF32(e.dAttnOut, int(B512*qDim)))
			lIdx := 0
			qCands = append(qCands, labBenchEntry{
				Name: name, Stats: ck.Stats, MaxDiff: md, Cosine: cos,
				LaunchFn: func(_ *cudaLayer) {
					launchPA(fn, lIdx%len(e.layers))
					lIdx++
				},
			})
		}
		pIdx := 0
		runLabTournament(e, evS, evE, "Q: pp512 Prefill FlashAttn-2 TC [B=512] vs Prod attn_prefill_f16_tc",
			func(_ *cudaLayer) {
				launchPA(e.k.attnPrefillF16TC, pIdx%len(e.layers))
				pIdx++
			},
			qCands, 4)
		for _, m := range qMods {
			driver.UnloadModule(m)
		}
	}
}
