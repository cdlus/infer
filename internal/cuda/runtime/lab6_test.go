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

// TestCUDAKernelLabRound6 runs Round 6 structural & fusion sweeps:
//   - Suite W1: 128M x 64N W4A8 TC (512 thr, 16 accs, 24KB SMEM, 2x fewer X loads) on B=64 (LM-Head, QKV, W2, Wo)
//   - Suite W2: 128M x 128N W4A8 TC (512 thr, 32 accs, 32KB SMEM, 1 v4.b32 X load/thr) on pp512 (W2, GateUp)
//   - Suite X:  Flash-FFN Fused TC 64x64 DualGateUp + In-Register SwiGLU (16KB SMEM, 3x less DRAM) on pp512 & B=64!
//   - Suite Y:  B=1 Long-Context attn_decode_f16_gqa_splitk (pos=512 & pos=1024: .maxntid + MinCTA + NWarps + nSplits)
//
// Run with: GO_INFER_LAB=1 GO_INFER_TEST_MODEL=/content/models/Qwen3-4B-Q4_K_M.gguf go test -v -timeout 420s -run TestCUDAKernelLabRound6 ./internal/cuda/runtime
func TestCUDAKernelLabRound6(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Kernel Lab Round 6 sweeps")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL to run CUDA Kernel Lab Round 6 sweeps")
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

	fmt.Printf("\n=== CUDA KERNEL LAB ROUND 6 [%s sm_%d | %d SMs | L=%d D=%d H=%d Q=%d KV=%d V=%d] ===\n",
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

	// =========================================================================
	// SUITE X: Flash-FFN Fused TC 64x64 DualGateUp + In-Register SwiGLU (16KB SMEM)
	//          Tested on BOTH pp512 (B=512, 42.3% of prefill!) AND B=64!
	// =========================================================================
	{
		var compiled []labCompiledKernel
		for _, mc := range []int{0, 2} {
			name := fmt.Sprintf("flash_ffn_64x64_c%d", mc)
			cfg := ptx.LabFlashFFNCfg{Name: name, MinCTA: mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabFlashFFN64x64(b, sm, cfg)
			})
			compiled = append(compiled, ck)
		}

		// X1: pp512 (B=512) vs Prod GateUp128 + SwiGLU
		{
			const B512 = uint32(512)
			e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B512)
			_ = driver.StreamSynchronize(e.stream)
			tmpI8 := e.dLogits
			tmpSc := e.dXB
			checkN := int(64 * hidden)
			e.launchMatVecW4A8GateUp128(cl0, e.dXFP16, e.dXScale, B512)
			e.launchSwiGLUI8IO(e.dHB, e.dHB2, tmpI8, tmpSc, hidden, B512)
			_ = driver.StreamSynchronize(e.stream)
			refI8 := readI8AsF32(tmpI8, checkN)

			var entries []labBenchEntry
			for _, ck := range compiled {
				ent := labBenchEntry{Name: ck.Name + "_had32", Stats: ck.Stats}
				if ck.ErrMsg != "" {
					ent.DropNote = ck.ErrMsg
				} else {
					fn := ck.Fn
					runFFN := func(cl *cudaLayer) {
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
						e.launch(fn, (B512+63)/64, (hidden+63)/64, 1, 256, 1, 1, 10)
						e.launchHad32QuantF16ToI8(e.dHB, tmpI8, tmpSc, hidden, B512)
					}
					runFFN(cl0)
					_ = driver.StreamSynchronize(e.stream)
					got := readI8AsF32(tmpI8, checkN)
					ent.MaxDiff, ent.Cosine = compareF32Slices(refI8, got)
					if ent.Cosine < 0.998 {
						ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
					} else {
						ent.LaunchFn = runFFN
					}
				}
				entries = append(entries, ent)
			}
			runLabTournament(e, evS, evE, "X1: pp512 Flash-FFN TC 64x64 DualGU+SwiGLU+Had32 vs Prod GateUp128+SwiGLU",
				func(cl *cudaLayer) {
					e.launchMatVecW4A8GateUp128(cl, e.dXFP16, e.dXScale, B512)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, tmpI8, tmpSc, hidden, B512)
				}, entries, 2)
		}

		// X2: B=64 Flash-FFN TC 64x64 vs v29 Zero-SMEM DualGU64
		{
			const B64 = uint32(64)
			e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B64)
			_ = driver.StreamSynchronize(e.stream)
			e.launchMatVecW4A8DualGateUpSwiGLU64(cl0, e.dXFP16, e.dXScale, B64)
			_ = driver.StreamSynchronize(e.stream)
			refF16 := readF16AsF32(e.dHB, int(B64*hidden))

			var entries []labBenchEntry
			for _, ck := range compiled {
				ent := labBenchEntry{Name: ck.Name, Stats: ck.Stats}
				if ck.ErrMsg != "" {
					ent.DropNote = ck.ErrMsg
				} else {
					fn := ck.Fn
					runFFN := func(cl *cudaLayer) {
						e.setPtr(0, cl.w1.PtrW4)
						e.setPtr(1, cl.w3.PtrW4)
						e.setPtr(2, cl.w1.ScaleW4)
						e.setPtr(3, cl.w3.ScaleW4)
						e.setPtr(4, e.dXFP16)
						e.setPtr(5, e.dXScale)
						e.setPtr(6, e.dHB)
						e.setU32(7, hidden)
						e.setU32(8, dim)
						e.setU32(9, B64)
						e.launch(fn, 1, (hidden+63)/64, 1, 256, 1, 1, 10)
					}
					runFFN(cl0)
					_ = driver.StreamSynchronize(e.stream)
					got := readF16AsF32(e.dHB, int(B64*hidden))
					ent.MaxDiff, ent.Cosine = compareF32Slices(refF16, got)
					if ent.Cosine < 0.999 {
						ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
					} else {
						ent.LaunchFn = runFFN
					}
				}
				entries = append(entries, ent)
			}
			runLabTournament(e, evS, evE, "X2: B=64 Flash-FFN TC 64x64 DualGU+SwiGLU vs v29 DualGU64",
				func(cl *cudaLayer) { e.launchMatVecW4A8DualGateUpSwiGLU64(cl, e.dXFP16, e.dXScale, B64) }, entries, 3)
		}
		for _, ck := range compiled {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE W2: 128M x 128N x 64K W4A8 TC (512 thr, 32KB SMEM, HALF X loads!) on pp512
	// =========================================================================
	{
		const B512 = uint32(512)
		// W2a: pp512 GateUp 128x128 vs Prod GateUp128 (64x128)
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B512)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8GateUp128(cl0, e.dXFP16, e.dXScale, B512)
		_ = driver.StreamSynchronize(e.stream)
		refG := readF16AsF32(e.dHB, int(32*hidden))

		var guCompiled []labCompiledKernel
		var guEntries []labBenchEntry
		for _, mc := range []int{0, 1} {
			name := fmt.Sprintf("tc128x128_gu_c%d", mc)
			cfg := ptx.LabTC128x128Cfg{Name: name, Mode: 3, MinCTA: mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabW4TC128x128(b, sm, cfg)
			})
			ent := labBenchEntry{Name: name, Stats: ck.Stats}
			if ck.ErrMsg != "" {
				ent.DropNote = ck.ErrMsg
			} else {
				guCompiled = append(guCompiled, ck)
				fn := ck.Fn
				runGU := func(cl *cudaLayer) {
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
					e.launch(fn, (B512+127)/128, (2*hidden+127)/128, 1, 512, 1, 1, 11)
				}
				runGU(cl0)
				_ = driver.StreamSynchronize(e.stream)
				got := readF16AsF32(e.dHB, int(32*hidden))
				ent.MaxDiff, ent.Cosine = compareF32Slices(refG, got)
				if ent.Cosine < 0.9995 {
					ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
				} else {
					ent.LaunchFn = runGU
				}
			}
			guEntries = append(guEntries, ent)
		}
		runLabTournament(e, evS, evE, "W2a: pp512 128x128 GateUp [B=512, 9728x2560] vs Prod 64x128 GateUp",
			func(cl *cudaLayer) { e.launchMatVecW4A8GateUp128(cl, e.dXFP16, e.dXScale, B512) }, guEntries, 2)
		for _, ck := range guCompiled {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}

		// W2b: pp512 W2 128x128 vs v30 64x128 (.minnctapersm 2)
		e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, B512)
		_ = driver.StreamSynchronize(e.stream)
		outW2 := e.dXB2
		e.launchMatVecI8Cached(cl0.w2, cudaTensor{}, e.dXFP16, e.dXScale, outW2, B512, 0, 1)
		_ = driver.StreamSynchronize(e.stream)
		refW2 := readF32(outW2, int(32*dim))

		var w2Compiled []labCompiledKernel
		var w2Entries []labBenchEntry
		for _, mc := range []int{0, 1} {
			name := fmt.Sprintf("tc128x128_w2_c%d", mc)
			cfg := ptx.LabTC128x128Cfg{Name: name, Mode: 0, MinCTA: mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabW4TC128x128(b, sm, cfg)
			})
			ent := labBenchEntry{Name: name, Stats: ck.Stats}
			if ck.ErrMsg != "" {
				ent.DropNote = ck.ErrMsg
			} else {
				w2Compiled = append(w2Compiled, ck)
				fn := ck.Fn
				runW2 := func(cl *cudaLayer) {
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
					e.launch(fn, (B512+127)/128, (uint32(cl.w2.Rows)+127)/128, 1, 512, 1, 1, 10)
				}
				runW2(cl0)
				_ = driver.StreamSynchronize(e.stream)
				got := readF32(outW2, int(32*dim))
				ent.MaxDiff, ent.Cosine = compareF32Slices(refW2, got)
				if ent.Cosine < 0.9995 {
					ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
				} else {
					ent.LaunchFn = runW2
				}
			}
			w2Entries = append(w2Entries, ent)
		}
		runLabTournament(e, evS, evE, "W2b: pp512 128x128 W2 [B=512, 2560x9728] vs v30 64x128 (.minnctapersm 2)",
			func(cl *cudaLayer) { e.launchMatVecI8Cached(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, outW2, B512, 0, 1) }, w2Entries, 2)
		for _, ck := range w2Compiled {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE W1: 128M x 64N W4A8 TC (512 thr, 16 accs, 24KB SMEM) on B=64 LM-Head & QKV & W2
	// =========================================================================
	{
		const B64 = uint32(64)
		// W1a: B=64 LM-Head [151936x2560] vs Prod TC 64x64_f16
		e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B64)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecI8SlimForceTC(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, B64, 3, 1)
		_ = driver.StreamSynchronize(e.stream)
		refLM := readF16AsF32(e.dLogits, int(4*vocab))

		var lmCompiled []labCompiledKernel
		var lmEntries []labBenchEntry
		for _, mc := range []int{0, 1} {
			name := fmt.Sprintf("tc128x64_lm_c%d", mc)
			cfg := ptx.LabTC128x64Cfg{Name: name, Mode: 1, MinCTA: mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabW4TC128x64(b, sm, cfg)
			})
			ent := labBenchEntry{Name: name, Stats: ck.Stats}
			if ck.ErrMsg != "" {
				ent.DropNote = ck.ErrMsg
			} else {
				lmCompiled = append(lmCompiled, ck)
				fn := ck.Fn
				runLM := func(_ *cudaLayer) {
					e.setPtr(0, e.lmHead.PtrW4)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, e.lmHead.ScaleW4)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, e.dLogits)
					e.setPtr(5, 0)
					e.setU32(6, vocab)
					e.setU32(7, dim)
					e.setU32(8, B64)
					e.setU32(9, 3)
					e.launch(fn, 1, (vocab+127)/128, 1, 512, 1, 1, 10)
				}
				runLM(cl0)
				_ = driver.StreamSynchronize(e.stream)
				got := readF16AsF32(e.dLogits, int(4*vocab))
				ent.MaxDiff, ent.Cosine = compareF32Slices(refLM, got)
				if ent.Cosine < 0.999 {
					ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
				} else {
					ent.LaunchFn = runLM
				}
			}
			lmEntries = append(lmEntries, ent)
		}
		runLabTournament(e, evS, evE, "W1a: B=64 128x64 LM-Head [151936x2560] vs Prod TC 64x64_f16 (36x scaled!)",
			func(_ *cudaLayer) {
				e.launchMatVecI8SlimForceTC(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, B64, 3, 1)
			}, lmEntries, 2)
		for _, ck := range lmCompiled {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}

		// W1b: B=64 QKV 128x64 vs Prod QKV64 (64x64)
		e.launchRMSNormI8(e.dX, cl0.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B64)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8QKV64(cl0, e.dXFP16, e.dXScale, B64)
		_ = driver.StreamSynchronize(e.stream)
		refQ := readF32(e.dQ, int(B64*qDim))

		totDim := qDim + 2*kvDim
		var qkvCompiled []labCompiledKernel
		var qkvEntries []labBenchEntry
		for _, mc := range []int{0, 1} {
			name := fmt.Sprintf("tc128x64_qkv_c%d", mc)
			cfg := ptx.LabTC128x64Cfg{Name: name, Mode: 2, MinCTA: mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabW4TC128x64(b, sm, cfg)
			})
			ent := labBenchEntry{Name: name, Stats: ck.Stats}
			if ck.ErrMsg != "" {
				ent.DropNote = ck.ErrMsg
			} else {
				qkvCompiled = append(qkvCompiled, ck)
				fn := ck.Fn
				runQKV := func(cl *cudaLayer) {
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
					e.launch(fn, 1, (totDim+127)/128, 1, 512, 1, 1, 18)
				}
				runQKV(cl0)
				_ = driver.StreamSynchronize(e.stream)
				got := readF32(e.dQ, int(B64*qDim))
				ent.MaxDiff, ent.Cosine = compareF32Slices(refQ, got)
				if ent.Cosine < 0.9995 {
					ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
				} else {
					ent.LaunchFn = runQKV
				}
			}
			qkvEntries = append(qkvEntries, ent)
		}
		runLabTournament(e, evS, evE, "W1b: B=64 128x64 QKV [6144x2560] vs Prod QKV64 TC",
			func(cl *cudaLayer) { e.launchMatVecW4A8QKV64(cl, e.dXFP16, e.dXScale, B64) }, qkvEntries, 3)
		for _, ck := range qkvCompiled {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE Y: B=1 Long-Context attn_decode_f16_gqa_splitk (pos=512 & pos=1024)
	//          Sweeps NWarps=2/4/8 x MinCTA=0/2/4 x nSplits=5/10/16 (+ attn_splitk_reduce!)
	// =========================================================================
	{
		prompt512 := make([]int, 512)
		for i := range prompt512 {
			prompt512[i] = 100 + (i % 500)
		}
		_ = e.Prefill(prompt512, 0)
		// Also populate 512..1023 so pos=1024 has real KV data
		_ = e.Prefill(prompt512, 512)
		e.launchRMSNormI8B1(e.dX, cl0.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps)
		e.launchMatVecW4A8B1QKV(cl0, e.dXFP16, e.dXScale)
		_ = driver.StreamSynchronize(e.stream)

		gqa := nHeads / nKV
		gTiles := (gqa + 3) / 4
		gridX := nKV * gTiles

		type yCfg struct {
			nw int
			mc int
		}
		yCfgs := []yCfg{
			{2, 0}, {2, 4},
			{4, 0}, {4, 2}, {4, 4},
			{8, 2}, {8, 3},
		}
		type yComp struct {
			ck labCompiledKernel
			nw int
		}
		var compiled []yComp
		for _, yc := range yCfgs {
			name := fmt.Sprintf("gqa_sk_w%d_c%d", yc.nw, yc.mc)
			cfg := ptx.LabAttnGQASplitKCfg{Name: name, NWarps: yc.nw, MinCTA: yc.mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabAttnGQASplitK(b, sm, cfg)
			})
			compiled = append(compiled, yComp{ck: ck, nw: yc.nw})
		}

		for _, seqLen := range []uint32{512, 1024} {
			hCtrl := e.hCtrl.Int32s()
			hCtrl[0] = 100
			hCtrl[1] = int32(seqLen - 1)
			hCtrl[2] = int32(seqLen)
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			_ = driver.StreamSynchronize(e.stream)

			// Baseline: current prod (w4 no maxntid, gqaSplits=5 on 40 SMs)
			prodSplits := uint32(5)
			runProd := func(lIdx int) {
				e.setPtr(0, e.dQ)
				e.setPtr(1, e.dKCache[lIdx])
				e.setPtr(2, e.dVCache[lIdx])
				e.setPtr(3, e.dAttnPart)
				e.setPtr(4, e.dCtrl+8)
				e.setU32(5, nHeads)
				e.setU32(6, nKV)
				e.setU32(7, hd)
				e.setU32(8, uint32(e.maxSeqLen))
				e.setU32(9, 0)
				e.setU32(10, prodSplits)
				e.setF32(11, e.Spec.AttnScale)
				e.launch(e.k.attnDecodeF16GQASplitK, gridX, prodSplits, 1, 32, 4, 1, 12)
				e.launchAttnSplitKReduceOut(e.dAttnOut, 0, 0, nHeads, hd, prodSplits)
			}
			runProd(0)
			_ = driver.StreamSynchronize(e.stream)
			refA := readF32(e.dAttnOut, int(qDim))

			var entries []labBenchEntry
			// First test Prod kernel itself at higher nSplits (10, 16)
			for _, sp := range []uint32{10, 16} {
				spL := sp
				lIdx := 0
				entries = append(entries, labBenchEntry{
					Name:   fmt.Sprintf("prod_w4_sp%d", spL),
					Cosine: 1.0,
					LaunchFn: func(_ *cudaLayer) {
						li := lIdx % len(e.layers)
						lIdx++
						e.setPtr(0, e.dQ)
						e.setPtr(1, e.dKCache[li])
						e.setPtr(2, e.dVCache[li])
						e.setPtr(3, e.dAttnPart)
						e.setPtr(4, e.dCtrl+8)
						e.setU32(5, nHeads)
						e.setU32(6, nKV)
						e.setU32(7, hd)
						e.setU32(8, uint32(e.maxSeqLen))
						e.setU32(9, 0)
						e.setU32(10, spL)
						e.setF32(11, e.Spec.AttnScale)
						e.launch(e.k.attnDecodeF16GQASplitK, gridX, spL, 1, 32, 4, 1, 12)
						e.launchAttnSplitKReduceOut(e.dAttnOut, 0, 0, nHeads, hd, spL)
					},
				})
			}
			for _, yc := range compiled {
				if yc.ck.ErrMsg != "" {
					entries = append(entries, labBenchEntry{Name: yc.ck.Name, Stats: yc.ck.Stats, DropNote: yc.ck.ErrMsg})
					continue
				}
				for _, sp := range []uint32{5, 10, 16} {
					fn, nwL, spL := yc.ck.Fn, yc.nw, sp
					name := fmt.Sprintf("%s_sp%d", yc.ck.Name, spL)
					runC := func(li int) {
						e.setPtr(0, e.dQ)
						e.setPtr(1, e.dKCache[li])
						e.setPtr(2, e.dVCache[li])
						e.setPtr(3, e.dAttnPart)
						e.setPtr(4, e.dCtrl+8)
						e.setU32(5, nHeads)
						e.setU32(6, nKV)
						e.setU32(7, hd)
						e.setU32(8, uint32(e.maxSeqLen))
						e.setU32(9, 0)
						e.setU32(10, spL)
						e.setF32(11, e.Spec.AttnScale)
						e.launch(fn, gridX, spL, 1, 32, uint32(nwL), 1, 12)
						e.launchAttnSplitKReduceOut(e.dAttnOut, 0, 0, nHeads, hd, spL)
					}
					runC(0)
					_ = driver.StreamSynchronize(e.stream)
					got := readF32(e.dAttnOut, int(qDim))
					md, cos := compareF32Slices(refA, got)
					ent := labBenchEntry{Name: name, Stats: yc.ck.Stats, MaxDiff: md, Cosine: cos}
					if cos < 0.9999 {
						ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", cos, md)
					} else {
						lIdx := 0
						ent.LaunchFn = func(_ *cudaLayer) {
							runC(lIdx % len(e.layers))
							lIdx++
						}
					}
					entries = append(entries, ent)
				}
			}
			pIdx := 0
			runLabTournament(e, evS, evE, fmt.Sprintf("Y: B=1 Long-Context GQA Split-K Attn [pos=%d] vs Prod (w4, sp=5)", seqLen),
				func(_ *cudaLayer) {
					runProd(pIdx % len(e.layers))
					pIdx++
				}, entries, 3)
		}
		for _, yc := range compiled {
			if yc.ck.Mod != 0 {
				driver.UnloadModule(yc.ck.Mod)
			}
		}
	}
}
