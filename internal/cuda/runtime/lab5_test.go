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
)

// TestCUDAKernelLabRound5 runs Round 5 automated PTX candidate sweeps across the top 5 Wave v29 bottlenecks:
//   - Suite R: B=64 Zero-SMEM 16x64 Inline-Sign Reg64 (W2, Wo, LM-Head) & QKVReg64 (QKV)
//   - Suite S: pp512 Prefill 64x128 (.minnctapersm 2 + SwizzleM) & 2D-Tiled Zero-SMEM DualGU 16x128/16x64 + Reg 16x128
//   - Suite T: B=32 & B=16 Reg16xN (KSlices=2/4/8 x s/u x MinCTA) on W2 & Wo
//   - Suite U: B=1 L2-Direct matvec_w4a8 (W4/W8 x R1/R2 x s/u x MinCTA) on W2 & Wo
//   - Suite V: B=32 & B=64 Low-Warp / Zero-s_red FlashDecode MultiSeq Attention (1w/2w/4w/8w x MinCTA)
//
// Run with: GO_INFER_LAB=1 GO_INFER_TEST_MODEL=/content/models/Qwen3-4B-Q4_K_M.gguf go test -v -timeout 420s -run TestCUDAKernelLabRound5 ./internal/cuda/runtime
func TestCUDAKernelLabRound5(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Kernel Lab Round 5 sweeps")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL to run CUDA Kernel Lab Round 5 sweeps")
	}

	f, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open failed: %v", err)
	}
	defer f.Close()
	e, err := Load(f, Options{MaxSeqLen: 2048})
	if err != nil {
		t.Fatalf("Load failed: %v", err)
	}
	defer e.Close()

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)

	evS, _ := driver.EventCreate(0)
	evE, _ := driver.EventCreate(0)
	defer driver.EventDestroy(evS)
	defer driver.EventDestroy(evE)

	targetSM := e.Info.SMVersion()
	dim := uint32(e.Spec.Dim)
	qDim := uint32(e.qDim)
	kvDim := uint32(e.kvDim)
	hidden := uint32(e.Spec.HiddenDim)
	nHeads := uint32(e.Spec.NHeads)
	nKV := uint32(e.Spec.NKVHeads)
	hd := uint32(e.Spec.HeadDim)
	vocab := uint32(e.Spec.VocabSize)
	eps := e.Spec.RMSNormEps
	cl0 := &e.layers[0]

	fmt.Printf("\n=== CUDA KERNEL LAB ROUND 5 [%s sm_%d | %d SMs | L=%d D=%d H=%d Q=%d KV=%d V=%d] ===\n",
		e.Info.Name, targetSM, e.Info.MultiProcessorCount, len(e.layers), dim, hidden, qDim, kvDim, vocab)

	readF32 := func(ptr driver.DevicePtr, n int) []float32 {
		out := make([]float32, n)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&out[0]), ptr, uint64(n*4))
		return out
	}
	readI8AsF32 := func(ptr driver.DevicePtr, n int) []float32 {
		raw := make([]int8, n)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&raw[0]), ptr, uint64(n))
		out := make([]float32, n)
		for i, v := range raw {
			out[i] = float32(v)
		}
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

	hToks := e.hToks.Int32s()
	for i := 0; i < MaxPrefillBatch; i++ {
		hToks[i] = int32((100 + i*17) % e.Spec.VocabSize)
	}
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(MaxPrefillBatch*4), e.stream)
	e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, uint32(MaxPrefillBatch))
	_ = driver.StreamSynchronize(e.stream)

	launchReg16xN := func(fn driver.Function, w cudaTensor, xI8, xSc, out driver.DevicePtr, B, mode uint32, nSlices, kSlices int, tiled2D bool) {
		e.setPtr(0, w.PtrW4)
		e.setPtr(1, xI8)
		e.setPtr(2, w.ScaleW4)
		e.setPtr(3, xSc)
		e.setPtr(4, out)
		e.setPtr(5, 0)
		e.setU32(6, uint32(w.Rows))
		e.setU32(7, uint32(w.Cols))
		e.setU32(8, B)
		e.setU32(9, mode)
		gx := uint32(1)
		if tiled2D {
			tileN := uint32(nSlices * 16)
			gx = (B + tileN - 1) / tileN
		}
		e.launch(fn, gx, (uint32(w.Rows)+15)/16, 1, uint32(nSlices*kSlices*32), 1, 1, 10)
	}

	// =========================================================================
	// SUITE R1 / R1b / R3: B=64 Zero-SMEM 16x64 Reg64 on W2, Wo, and LM-Head
	// =========================================================================
	{
		const B64 = uint32(64)
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B64)
		e.launchMatVecW4A8DualGateUpSwiGLU64(cl0, e.dXFP16, e.dXScale, B64)
		e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, B64)
		_ = driver.StreamSynchronize(e.stream)

		outBuf := e.dXB2
		e.launchMatVecW4A8StreamK(cl0.w2, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, B64, 0)
		_ = driver.StreamSynchronize(e.stream)
		refW2 := readF32(outBuf, int(B64*dim))

		type regCand struct {
			ck labCompiledKernel
			ks int
		}
		var compiled []regCand
		var entries []labBenchEntry
		entries = append(entries, labBenchEntry{
			Name:   "prod_tc64_sk1",
			Cosine: 1.0,
			LaunchFn: func(cl *cudaLayer) {
				e.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, B64, 0, 1)
			},
		})
		for _, ks := range []int{1, 2} {
			for _, uns := range []bool{false, true} {
				for _, mc := range []int{0, 2, 4} {
					if ks == 2 && mc == 4 {
						continue
					}
					uTag := "s"
					if uns {
						uTag = "u"
					}
					name := fmt.Sprintf("reg64_w2_k%d_%s_c%d", ks, uTag, mc)
					cfg := ptx.LabW4RegNCfg{Name: name, NSlices: 4, KSlices: ks, UnsignedNibble: uns, MinCTA: mc}
					ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
						ptx.EmitLabW4Reg16xN(b, sm, cfg)
					})
					ent := labBenchEntry{Name: name, Stats: ck.Stats}
					if ck.ErrMsg != "" {
						ent.DropNote = ck.ErrMsg
					} else {
						compiled = append(compiled, regCand{ck: ck, ks: ks})
						fn, ksL := ck.Fn, ks
						launchReg16xN(fn, cl0.w2, e.dXFP16, e.dXScale, outBuf, B64, 0, 4, ksL, false)
						_ = driver.StreamSynchronize(e.stream)
						got := readF32(outBuf, int(B64*dim))
						ent.MaxDiff, ent.Cosine = compareF32Slices(refW2, got)
						if ent.Cosine < 0.9995 {
							ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
						} else {
							ent.LaunchFn = func(cl *cudaLayer) {
								launchReg16xN(fn, cl.w2, e.dXFP16, e.dXScale, outBuf, B64, 0, 4, ksL, false)
							}
						}
					}
					entries = append(entries, ent)
				}
			}
		}
		runLabTournament(e, evS, evE, "R1: B=64 Zero-SMEM 16x64 Reg64 W2 [2560x9728] vs v29 Stream-K TC64",
			func(cl *cudaLayer) {
				e.launchMatVecW4A8StreamK(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, B64, 0)
			}, entries, 3)

		// R1b: Wo [2560x4096] vs v29 SplitK=2 TC64
		e.launchQuantF32ToI8(e.dQ, e.dXFP16, e.dXScale, qDim, B64)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecI8SlimForceTC(cl0.wo, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, B64, 0, 1)
		_ = driver.StreamSynchronize(e.stream)
		refWo := readF32(outBuf, int(B64*dim))

		var woEntries []labBenchEntry
		for _, rc := range compiled {
			fn, ksL := rc.ck.Fn, rc.ks
			launchReg16xN(fn, cl0.wo, e.dXFP16, e.dXScale, outBuf, B64, 0, 4, ksL, false)
			_ = driver.StreamSynchronize(e.stream)
			got := readF32(outBuf, int(B64*dim))
			md, cos := compareF32Slices(refWo, got)
			ent := labBenchEntry{
				Name:    strings.Replace(rc.ck.Name, "_w2_", "_wo_", 1),
				Stats:   rc.ck.Stats,
				MaxDiff: md,
				Cosine:  cos,
			}
			if cos < 0.9995 {
				ent.DropNote = fmt.Sprintf("PARITY cos=%.6f", cos)
			} else {
				ent.LaunchFn = func(cl *cudaLayer) {
					launchReg16xN(fn, cl.wo, e.dXFP16, e.dXScale, outBuf, B64, 0, 4, ksL, false)
				}
			}
			woEntries = append(woEntries, ent)
		}
		runLabTournament(e, evS, evE, "R1b: B=64 Zero-SMEM 16x64 Reg64 Wo [2560x4096] vs v29 SplitK=2 TC64+Norm",
			func(cl *cudaLayer) {
				e.launchMatVecI8SlimForceTC(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, B64, 3, 2)
				e.launchSplitKAddRMSNormI8(outBuf, e.dHB, cl.ffnNorm.Ptr, e.dXB, e.dK, B64, dim, 2, eps)
			}, woEntries, 3)

		// R3: B=64 LM-Head [151936x2560] F16-out (mode=3) vs Prod TC 64x64_f16
		e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B64)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecI8SlimForceTC(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, B64, 3, 1)
		_ = driver.StreamSynchronize(e.stream)
		refLM := readF16AsF32(e.dLogits, int(4*vocab))

		var lmEntries []labBenchEntry
		for _, rc := range compiled {
			if rc.ks != 1 {
				continue
			}
			fn := rc.ck.Fn
			launchReg16xN(fn, e.lmHead, e.dXFP16, e.dXScale, e.dLogits, B64, 3, 4, 1, false)
			_ = driver.StreamSynchronize(e.stream)
			got := readF16AsF32(e.dLogits, int(4*vocab))
			md, cos := compareF32Slices(refLM, got)
			ent := labBenchEntry{
				Name:    strings.Replace(rc.ck.Name, "_w2_", "_lm64_", 1),
				Stats:   rc.ck.Stats,
				MaxDiff: md,
				Cosine:  cos,
			}
			if cos < 0.999 {
				ent.DropNote = fmt.Sprintf("PARITY cos=%.6f", cos)
			} else {
				ent.LaunchFn = func(_ *cudaLayer) {
					launchReg16xN(fn, e.lmHead, e.dXFP16, e.dXScale, e.dLogits, B64, 3, 4, 1, false)
				}
			}
			lmEntries = append(lmEntries, ent)
		}
		runLabTournament(e, evS, evE, "R3: B=64 LM-Head [151936x2560] Zero-SMEM Reg64 vs Prod TC 64x64_f16 (36x scaled!)",
			func(_ *cudaLayer) {
				e.launchMatVecI8SlimForceTC(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, B64, 3, 1)
			}, lmEntries, 2)
		for _, rc := range compiled {
			if rc.ck.Mod != 0 {
				driver.UnloadModule(rc.ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE R2: B=64 Zero-SMEM 16x64 QKVReg64 vs v29 QKV64 TC [6144x2560]
	// =========================================================================
	{
		const B64 = uint32(64)
		e.launchRMSNormI8(e.dX, cl0.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B64)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8QKV64(cl0, e.dXFP16, e.dXScale, B64)
		_ = driver.StreamSynchronize(e.stream)
		refQ := readF32(e.dQ, int(B64*qDim))

		totDim := qDim + 2*kvDim
		launchQKV := func(fn driver.Function, cl *cudaLayer, ks int) {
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
			e.setU32(17, B64)
			e.launch(fn, 1, (totDim+15)/16, 1, uint32(4*ks*32), 1, 1, 18)
		}

		var compiled []labCompiledKernel
		var entries []labBenchEntry
		for _, ks := range []int{1, 2} {
			for _, uns := range []bool{false, true} {
				for _, mc := range []int{0, 2, 4} {
					if ks == 2 && mc == 4 {
						continue
					}
					uTag := "s"
					if uns {
						uTag = "u"
					}
					name := fmt.Sprintf("qkv64_k%d_%s_c%d", ks, uTag, mc)
					cfg := ptx.LabW4RegNCfg{Name: name, NSlices: 4, KSlices: ks, UnsignedNibble: uns, MinCTA: mc}
					ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
						ptx.EmitLabW4QKVReg16xN(b, sm, cfg)
					})
					ent := labBenchEntry{Name: name, Stats: ck.Stats}
					if ck.ErrMsg != "" {
						ent.DropNote = ck.ErrMsg
					} else {
						compiled = append(compiled, ck)
						fn, ksL := ck.Fn, ks
						launchQKV(fn, cl0, ksL)
						_ = driver.StreamSynchronize(e.stream)
						got := readF32(e.dQ, int(B64*qDim))
						ent.MaxDiff, ent.Cosine = compareF32Slices(refQ, got)
						if ent.Cosine < 0.9995 {
							ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
						} else {
							ent.LaunchFn = func(cl *cudaLayer) { launchQKV(fn, cl, ksL) }
						}
					}
					entries = append(entries, ent)
				}
			}
		}
		runLabTournament(e, evS, evE, "R2: B=64 Zero-SMEM 16x64 QKVReg64 vs v29 QKV64 TC [6144x2560]",
			func(cl *cudaLayer) { e.launchMatVecW4A8QKV64(cl, e.dXFP16, e.dXScale, B64) }, entries, 3)
		for _, ck := range compiled {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE S: pp512 Prefill — S1 (GateUp128 + SwiGLU vs DualGU Tiled) & S2 (W2 64x128)
	// =========================================================================
	{
		const B512 = uint32(512)
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B512)
		_ = driver.StreamSynchronize(e.stream)

		checkN := int(64 * hidden)
		tmpI8 := e.dLogits
		tmpSc := e.dXB

		e.launchMatVecW4A8GateUp128(cl0, e.dXFP16, e.dXScale, B512)
		e.launchSwiGLUI8IO(e.dHB, e.dHB2, tmpI8, tmpSc, hidden, B512)
		_ = driver.StreamSynchronize(e.stream)
		refI8 := readI8AsF32(tmpI8, checkN)

		var compiled []labCompiledKernel
		var s1Entries []labBenchEntry
		for _, mc := range []int{2} {
			for _, swz := range []int{0, 8} {
				name := fmt.Sprintf("gu128_c%d_swz%d", mc, swz)
				cfg := ptx.LabTC128Cfg{Name: name, MinCTA: mc, SwizzleM: swz}
				ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabW4TC64x128GateUp(b, sm, cfg)
				})
				ent := labBenchEntry{Name: name, Stats: ck.Stats}
				if ck.ErrMsg != "" {
					ent.DropNote = ck.ErrMsg
				} else {
					compiled = append(compiled, ck)
					fn := ck.Fn
					runGU128 := func(cl *cudaLayer) {
						e.setPtr(0, cl.w1.PtrW4)
						e.setPtr(1, cl.w3.PtrW4)
						e.setPtr(2, cl.w1.ScaleW4)
						e.setPtr(3, cl.w3.ScaleW4)
						e.setPtr(4, e.dXFP16)
						e.setPtr(5, e.dXScale)
						e.setPtr(6, e.dHB)
						e.setPtr(7, e.dHB2)
						e.setU32(8, hidden)
						e.setU32(9, dim)
						e.setU32(10, B512)
						e.launch(fn, (B512+127)/128, (2*hidden+63)/64, 1, 256, 1, 1, 11)
						e.launchSwiGLUI8IO(e.dHB, e.dHB2, tmpI8, tmpSc, hidden, B512)
					}
					runGU128(cl0)
					_ = driver.StreamSynchronize(e.stream)
					got := readI8AsF32(tmpI8, checkN)
					ent.MaxDiff, ent.Cosine = compareF32Slices(refI8, got)
					if ent.Cosine < 0.999 {
						ent.DropNote = fmt.Sprintf("PARITY cos=%.6f", ent.Cosine)
					} else {
						ent.LaunchFn = runGU128
					}
				}
				s1Entries = append(s1Entries, ent)
			}
		}
		for _, ns := range []int{4, 8} {
			for _, mc := range []int{0, 2} {
				name := fmt.Sprintf("dual_gu_t%d_c%d_had32", ns*16, mc)
				cfg := ptx.LabDualGUNSCfg{Name: name, NSlices: ns, KSlices: 1, UnsignedNibble: false, MinCTA: mc}
				ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabDualGateUpTiled(b, sm, cfg)
				})
				ent := labBenchEntry{Name: name, Stats: ck.Stats}
				if ck.ErrMsg != "" {
					ent.DropNote = ck.ErrMsg
				} else {
					compiled = append(compiled, ck)
					fn, nsL := ck.Fn, ns
					tileN := uint32(nsL * 16)
					runDual := func(cl *cudaLayer) {
						e.setPtr(0, cl.w1.PtrW4)
						e.setPtr(1, cl.w3.PtrW4)
						e.setPtr(2, cl.w1.ScaleW4)
						e.setPtr(3, cl.w3.ScaleW4)
						e.setPtr(4, e.dXFP16)
						e.setPtr(5, e.dXScale)
						e.setPtr(6, e.dHB)
						e.setU32(7, hidden)
						e.setU32(8, dim)
						e.setU32(9, B512)
						e.launch(fn, (B512+tileN-1)/tileN, (hidden+15)/16, 1, uint32(nsL*32), 1, 1, 10)
						e.launchHad32QuantF16ToI8(e.dHB, tmpI8, tmpSc, hidden, B512)
					}
					runDual(cl0)
					_ = driver.StreamSynchronize(e.stream)
					got := readI8AsF32(tmpI8, checkN)
					ent.MaxDiff, ent.Cosine = compareF32Slices(refI8, got)
					if ent.Cosine < 0.998 {
						ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
					} else {
						ent.LaunchFn = runDual
					}
				}
				s1Entries = append(s1Entries, ent)
			}
		}
		runLabTournament(e, evS, evE, "S1: pp512 GateUp+SwiGLU [B=512, 9728x2560] vs Prod GateUp128+SwiGLU",
			func(cl *cudaLayer) {
				e.launchMatVecW4A8GateUp128(cl, e.dXFP16, e.dXScale, B512)
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, tmpI8, tmpSc, hidden, B512)
			}, s1Entries, 2)
		for _, ck := range compiled {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}

		// S2: pp512 W2 [2560x9728, B=512]
		e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B512)
		_ = driver.StreamSynchronize(e.stream)
		outW2 := e.dXB2
		e.launchMatVecI8Cached(cl0.w2, cudaTensor{}, e.dXFP16, e.dXScale, outW2, B512, 0, 1)
		_ = driver.StreamSynchronize(e.stream)
		refW2 := readF32(outW2, int(64*dim))

		var s2Compiled []labCompiledKernel
		var s2Entries []labBenchEntry
		for _, mc := range []int{2} {
			for _, swz := range []int{0, 8} {
				name := fmt.Sprintf("tc128_w2_c%d_swz%d", mc, swz)
				cfg := ptx.LabTC128Cfg{Name: name, MinCTA: mc, SwizzleM: swz}
				ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabW4TC64x128(b, sm, cfg)
				})
				ent := labBenchEntry{Name: name, Stats: ck.Stats}
				if ck.ErrMsg != "" {
					ent.DropNote = ck.ErrMsg
				} else {
					s2Compiled = append(s2Compiled, ck)
					fn := ck.Fn
					runTC := func(cl *cudaLayer) {
						e.setPtr(0, cl.w2.PtrW4)
						e.setPtr(1, e.dXFP16)
						e.setPtr(2, cl.w2.ScaleW4)
						e.setPtr(3, e.dXScale)
						e.setPtr(4, outW2)
						e.setPtr(5, 0)
						e.setU32(6, uint32(cl.w2.Rows))
						e.setU32(7, uint32(cl.w2.Cols))
						e.setU32(8, B512)
						e.setU32(9, 0)
						e.launch(fn, (B512+127)/128, (uint32(cl.w2.Rows)+63)/64, 1, 256, 1, 1, 10)
					}
					runTC(cl0)
					_ = driver.StreamSynchronize(e.stream)
					got := readF32(outW2, int(64*dim))
					ent.MaxDiff, ent.Cosine = compareF32Slices(refW2, got)
					if ent.Cosine < 0.9995 {
						ent.DropNote = fmt.Sprintf("PARITY cos=%.6f", ent.Cosine)
					} else {
						ent.LaunchFn = runTC
					}
				}
				s2Entries = append(s2Entries, ent)
			}
		}
		for _, ns := range []int{4, 8} {
			for _, mc := range []int{0, 2} {
				name := fmt.Sprintf("reg_t%d_w2_c%d", ns*16, mc)
				cfg := ptx.LabW4RegNCfg{Name: name, NSlices: ns, KSlices: 1, UnsignedNibble: false, MinCTA: mc, Tiled2D: true}
				ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabW4Reg16xN(b, sm, cfg)
				})
				ent := labBenchEntry{Name: name, Stats: ck.Stats}
				if ck.ErrMsg != "" {
					ent.DropNote = ck.ErrMsg
				} else {
					s2Compiled = append(s2Compiled, ck)
					fn, nsL := ck.Fn, ns
					launchReg16xN(fn, cl0.w2, e.dXFP16, e.dXScale, outW2, B512, 0, nsL, 1, true)
					_ = driver.StreamSynchronize(e.stream)
					got := readF32(outW2, int(64*dim))
					ent.MaxDiff, ent.Cosine = compareF32Slices(refW2, got)
					if ent.Cosine < 0.9995 {
						ent.DropNote = fmt.Sprintf("PARITY cos=%.6f", ent.Cosine)
					} else {
						ent.LaunchFn = func(cl *cudaLayer) {
							launchReg16xN(fn, cl.w2, e.dXFP16, e.dXScale, outW2, B512, 0, nsL, 1, true)
						}
					}
				}
				s2Entries = append(s2Entries, ent)
			}
		}
		runLabTournament(e, evS, evE, "S2: pp512 W2 [B=512, 2560x9728] vs Prod gemm_w4a8_tc_64x128",
			func(cl *cudaLayer) { e.launchMatVecI8Cached(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, outW2, B512, 0, 1) }, s2Entries, 2)
		for _, ck := range s2Compiled {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE T: B=32 (NSlices=2) & B=16 (NSlices=1) Reg16xN KSlices=2/4/8 on W2 & Wo
	// =========================================================================
	for _, bsz := range []uint32{32, 16} {
		ns := int(bsz / 16)
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, bsz)
		if bsz == 32 {
			e.launchMatVecW4A8DualGateUpSwiGLU32(cl0, e.dXFP16, e.dXScale, bsz)
		} else {
			e.launchMatVecW4A8DualGateUpSwiGLU16(cl0, e.dXFP16, e.dXScale, bsz)
		}
		e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, bsz)
		_ = driver.StreamSynchronize(e.stream)

		outBuf := e.dXB2
		e.launchMatVecI8Slim(cl0.w2, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, bsz, 0, 1)
		_ = driver.StreamSynchronize(e.stream)
		refOut := readF32(outBuf, int(bsz*dim))

		type tCand struct {
			ck labCompiledKernel
			ks int
		}
		var compiled []tCand
		var entries []labBenchEntry
		for _, ks := range []int{2, 4, 8} {
			for _, uns := range []bool{false, true} {
				for _, mc := range []int{0, 2} {
					if ns*ks*32 > 512 {
						continue
					}
					uTag := "s"
					if uns {
						uTag = "u"
					}
					name := fmt.Sprintf("reg%d_w2_k%d_%s_c%d", bsz, ks, uTag, mc)
					cfg := ptx.LabW4RegNCfg{Name: name, NSlices: ns, KSlices: ks, UnsignedNibble: uns, MinCTA: mc}
					ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
						ptx.EmitLabW4Reg16xN(b, sm, cfg)
					})
					ent := labBenchEntry{Name: name, Stats: ck.Stats}
					if ck.ErrMsg != "" {
						ent.DropNote = ck.ErrMsg
					} else {
						compiled = append(compiled, tCand{ck: ck, ks: ks})
						fn, ksL, nsL := ck.Fn, ks, ns
						launchReg16xN(fn, cl0.w2, e.dXFP16, e.dXScale, outBuf, bsz, 0, nsL, ksL, false)
						_ = driver.StreamSynchronize(e.stream)
						got := readF32(outBuf, int(bsz*dim))
						ent.MaxDiff, ent.Cosine = compareF32Slices(refOut, got)
						if ent.Cosine < 0.9999 {
							ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
						} else {
							ent.LaunchFn = func(cl *cudaLayer) {
								launchReg16xN(fn, cl.w2, e.dXFP16, e.dXScale, outBuf, bsz, 0, nsL, ksL, false)
							}
						}
					}
					entries = append(entries, ent)
				}
			}
		}
		runLabTournament(e, evS, evE, fmt.Sprintf("T: B=%d Reg16x%d W2 [2560x9728] KSlices=2/4/8 vs Prod", bsz, bsz),
			func(cl *cudaLayer) { e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, bsz, 0, 1) }, entries, 3)

		e.launchQuantF32ToI8(e.dQ, e.dXFP16, e.dXScale, qDim, bsz)
		_ = driver.StreamSynchronize(e.stream)
		var woEntries []labBenchEntry
		for _, tc := range compiled {
			fn, ksL, nsL := tc.ck.Fn, tc.ks, ns
			woEntries = append(woEntries, labBenchEntry{
				Name:   strings.Replace(tc.ck.Name, "_w2_", "_wo_", 1),
				Stats:  tc.ck.Stats,
				Cosine: 1.0,
				LaunchFn: func(cl *cudaLayer) {
					launchReg16xN(fn, cl.wo, e.dXFP16, e.dXScale, outBuf, bsz, 0, nsL, ksL, false)
				},
			})
		}
		runLabTournament(e, evS, evE, fmt.Sprintf("T: B=%d Reg16x%d Wo [2560x4096] KSlices=2/4/8 vs Prod", bsz, bsz),
			func(cl *cudaLayer) { e.launchMatVecI8Slim(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, bsz, 0, 1) }, woEntries, 3)
		for _, tc := range compiled {
			if tc.ck.Mod != 0 {
				driver.UnloadModule(tc.ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE U: B=1 L2-Direct matvec_w4a8 on W2 [2560x9728] & Wo [2560x4096]
	// =========================================================================
	{
		e.launchRMSNormI8B1(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps)
		e.launchMatVecW4A8B1DualGU(cl0, e.dXFP16, e.dXScale)
		e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 1)
		_ = driver.StreamSynchronize(e.stream)

		outBuf := e.dXB2
		e.launchMatVecW4A8B1(cl0.w2, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, 0)
		_ = driver.StreamSynchronize(e.stream)
		refOut := readF32(outBuf, int(dim))

		launchMV := func(fn driver.Function, w cudaTensor, nw, nr int) {
			rowsPerCTA := uint32(nw * nr)
			e.setPtr(0, w.PtrW4)
			e.setPtr(1, e.dXFP16)
			e.setPtr(2, w.ScaleW4)
			e.setPtr(3, e.dXScale)
			e.setPtr(4, outBuf)
			e.setPtr(5, 0)
			e.setU32(6, uint32(w.Rows))
			e.setU32(7, uint32(w.Cols))
			e.setU32(8, 0)
			e.launch(fn, (uint32(w.Rows)+rowsPerCTA-1)/rowsPerCTA, 1, 1, 32, uint32(nw), 1, 9)
		}

		type uCand struct {
			ck labCompiledKernel
			nw int
			nr int
		}
		var compiled []uCand
		var entries []labBenchEntry
		for _, nw := range []int{4, 8} {
			for _, nr := range []int{1, 2} {
				for _, uns := range []bool{false, true} {
					for _, mc := range []int{0, 2, 4} {
						if nw == 8 && mc == 4 {
							continue
						}
						uTag := "s"
						if uns {
							uTag = "u"
						}
						name := fmt.Sprintf("mv_w2_w%d_r%d_%s_c%d", nw, nr, uTag, mc)
						cfg := ptx.LabB1MatVecCfg{Name: name, NWarps: nw, NRowsPerWarp: nr, Unsigned: uns, SmemX: false, MinCTA: mc}
						ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
							ptx.EmitLabMatVecW4(b, sm, cfg)
						})
						ent := labBenchEntry{Name: name, Stats: ck.Stats}
						if ck.ErrMsg != "" {
							ent.DropNote = ck.ErrMsg
						} else {
							compiled = append(compiled, uCand{ck: ck, nw: nw, nr: nr})
							fn, nwL, nrL := ck.Fn, nw, nr
							launchMV(fn, cl0.w2, nwL, nrL)
							_ = driver.StreamSynchronize(e.stream)
							got := readF32(outBuf, int(dim))
							ent.MaxDiff, ent.Cosine = compareF32Slices(refOut, got)
							if ent.Cosine < 0.99999 {
								ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
							} else {
								ent.LaunchFn = func(cl *cudaLayer) { launchMV(fn, cl.w2, nwL, nrL) }
							}
						}
						entries = append(entries, ent)
					}
				}
			}
		}
		runLabTournament(e, evS, evE, "U1: B=1 L2-Direct matvec_w4a8 W2 [2560x9728] vs v28 (w8_r2_u_c0)",
			func(cl *cudaLayer) { e.launchMatVecW4A8B1(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, 0) }, entries, 5)

		e.launchQuantF32ToI8(e.dQ, e.dXFP16, e.dXScale, qDim, 1)
		_ = driver.StreamSynchronize(e.stream)
		var woEntries []labBenchEntry
		for _, uc := range compiled {
			fn, nwL, nrL := uc.ck.Fn, uc.nw, uc.nr
			woEntries = append(woEntries, labBenchEntry{
				Name:     strings.Replace(uc.ck.Name, "_w2_", "_wo_", 1),
				Stats:    uc.ck.Stats,
				Cosine:   1.0,
				LaunchFn: func(cl *cudaLayer) { launchMV(fn, cl.wo, nwL, nrL) },
			})
		}
		runLabTournament(e, evS, evE, "U2: B=1 L2-Direct matvec_w4a8 Wo [2560x4096] vs v28 (w8_r2_u_c0)",
			func(cl *cudaLayer) { e.launchMatVecW4A8B1(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, 0) }, woEntries, 5)
		for _, uc := range compiled {
			if uc.ck.Mod != 0 {
				driver.UnloadModule(uc.ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE V: B=32 (seq=64) & B=64 (seq=32/64) Low-Warp / Zero-s_red FlashDecode MultiSeq Attn
	// =========================================================================
	{
		prompt64 := make([]int, 64)
		for i := range prompt64 {
			prompt64[i] = 100 + i
		}
		_ = e.Prefill(prompt64, 0)
		e.launchRMSNormI8(e.dX, cl0.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
		e.launchMatVecW4A8QKV64(cl0, e.dXFP16, e.dXScale, 64)
		_ = driver.StreamSynchronize(e.stream)

		gqa := nHeads / nKV
		gTiles := (gqa + 3) / 4
		gridX := nKV * gTiles

		type attnCfg struct {
			nw int
			mc int
		}
		cfgs := []attnCfg{
			{1, 0}, {1, 4}, {1, 8},
			{2, 0}, {2, 4},
			{4, 0}, {4, 2}, {4, 4},
			{8, 3},
		}
		type vCand struct {
			ck labCompiledKernel
			nw int
		}
		var compiled []vCand
		for _, ac := range cfgs {
			name := fmt.Sprintf("attn_ms_w%d_c%d", ac.nw, ac.mc)
			cfg := ptx.LabAttnMultiSeqCfg{Name: name, NWarps: ac.nw, MinCTA: ac.mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabAttnDecodeMultiSeqF16(b, sm, cfg)
			})
			compiled = append(compiled, vCand{ck: ck, nw: ac.nw})
		}

		for _, tc := range []struct {
			label  string
			B      uint32
			seqLen uint32
			seqCap uint32
		}{
			{"B=16 seq=128", 16, 128, 128},
			{"B=32 seq=64", 32, 64, 64},
			{"B=64 seq=32", 64, 32, 32},
		} {
			hCtrl := e.hCtrl.Int32s()
			hCtrl[0] = 100
			hCtrl[1] = int32(tc.seqLen - 1)
			hCtrl[2] = int32(tc.seqLen)
			hCtrl[3] = 0
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			_ = driver.StreamSynchronize(e.stream)

			runProdAttn := func(lIdx int) {
				e.setPtr(0, e.dQ)
				e.setPtr(1, e.dKCache[lIdx])
				e.setPtr(2, e.dVCache[lIdx])
				e.setPtr(3, e.dAttnOut)
				e.setPtr(4, e.dCtrl)
				e.setPtr(5, 0)
				e.setPtr(6, 0)
				e.setPtr(7, 0)
				e.setU32(8, nHeads)
				e.setU32(9, nKV)
				e.setU32(10, hd)
				e.setU32(11, tc.seqCap)
				e.setU32(12, 0)
				e.setU32(13, 1)
				e.setU32(14, 0)
				e.setF32(15, e.Spec.AttnScale)
				e.launch(e.k.attnDecodeMultiSeq, gridX, tc.B, 1, 32, 8, 1, 16)
			}
			runProdAttn(0)
			_ = driver.StreamSynchronize(e.stream)
			refA := readF32(e.dAttnOut, int(tc.B*qDim))

			var entries []labBenchEntry
			for _, vc := range compiled {
				ent := labBenchEntry{Name: vc.ck.Name, Stats: vc.ck.Stats}
				if vc.ck.ErrMsg != "" {
					ent.DropNote = vc.ck.ErrMsg
					entries = append(entries, ent)
					continue
				}
				fn, nwL := vc.ck.Fn, vc.nw
				runCand := func(lIdx int) {
					e.setPtr(0, e.dQ)
					e.setPtr(1, e.dKCache[lIdx])
					e.setPtr(2, e.dVCache[lIdx])
					e.setPtr(3, e.dAttnOut)
					e.setPtr(4, e.dCtrl)
					e.setPtr(5, 0)
					e.setPtr(6, 0)
					e.setPtr(7, 0)
					e.setU32(8, nHeads)
					e.setU32(9, nKV)
					e.setU32(10, hd)
					e.setU32(11, tc.seqCap)
					e.setU32(12, 0)
					e.setU32(13, 1)
					e.setU32(14, 0)
					e.setF32(15, e.Spec.AttnScale)
					e.launch(fn, gridX, tc.B, 1, 32, uint32(nwL), 1, 16)
				}
				runCand(0)
				_ = driver.StreamSynchronize(e.stream)
				got := readF32(e.dAttnOut, int(tc.B*qDim))
				ent.MaxDiff, ent.Cosine = compareF32Slices(refA, got)
				if ent.Cosine < 0.9999 {
					ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
				} else {
					lIdx := 0
					ent.LaunchFn = func(_ *cudaLayer) {
						runCand(lIdx % len(e.layers))
						lIdx++
					}
				}
				entries = append(entries, ent)
			}
			pIdx := 0
			runLabTournament(e, evS, evE, fmt.Sprintf("V: MultiSeq FlashDecode [%s] Low-Warp/Zero-s_red vs Prod (8w_c2)", tc.label),
				func(_ *cudaLayer) {
					runProdAttn(pIdx % len(e.layers))
					pIdx++
				}, entries, 3)
		}
		for _, vc := range compiled {
			if vc.ck.Mod != 0 {
				driver.UnloadModule(vc.ck.Mod)
			}
		}
	}
}
