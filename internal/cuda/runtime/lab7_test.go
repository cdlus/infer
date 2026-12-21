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

// TestCUDAKernelLabRound7 runs Round 7 + 7b first-principles original PTX kernel sweeps:
//   - Suite Z1b/Z1e: B=1 8-Lane & 4-Lane (128-bit W4) Fused QKV vs Prod
//   - Suite Z1d/Z1g: B=1 8-Lane & 4-Lane (128-bit W4) SMEM-Pinned-X Persistent LM-Head vs Prod
//   - Suite Z4:      B=64 & B=640 Ping-Pong Pipelined Flash-FFN 64x64 vs Prod
//   - Suite Z2/Z2b:  32K FP8 Zero-SMEM & 1KB-sQ 8-Lane Sub-Warp f16x2 Overlapped-V FlashDecoding
//   - Suite Z3:      32K F16 Zero-SMEM 16-Lane Sub-Warp f16x2 FlashDecoding
//
// Run with: GO_INFER_LAB=1 GO_INFER_TEST_MODEL=/content/models/Qwen3-4B-Q4_K_M.gguf go test -v -timeout 420s -run TestCUDAKernelLabRound7 ./internal/cuda/runtime
func TestCUDAKernelLabRound7(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Kernel Lab Round 7 sweeps")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL to run CUDA Kernel Lab Round 7 sweeps")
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

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)

	evS, _ := driver.EventCreate(0)
	evE, _ := driver.EventCreate(0)
	defer driver.EventDestroy(evS)
	defer driver.EventDestroy(evE)

	targetSM := e.Info.SMVersion()
	smCount := uint32(e.Info.MultiProcessorCount)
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

	fmt.Printf("\n=== CUDA KERNEL LAB ROUND 7b (SECOND-GEN ORIGINAL INVENTIONS) [%s sm_%d | %d SMs] ===\n",
		e.Info.Name, targetSM, smCount)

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

	hToks := e.hToks.Int32s()
	for i := 0; i < MaxPrefillBatch; i++ {
		hToks[i] = int32((100 + i*17) % e.Spec.VocabSize)
	}
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(MaxPrefillBatch*4), e.stream)
	e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, uint32(MaxPrefillBatch))
	_ = driver.StreamSynchronize(e.stream)

	// =========================================================================
	// SUITE Z1b/Z1e: B=1 Fused QKV (8-Lane vs 4-Lane 128-bit W4)
	// =========================================================================
	{
		e.launchRMSNormI8B1(e.dX, cl0.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8B1QKV(cl0, e.dXFP16, e.dXScale)
		_ = driver.StreamSynchronize(e.stream)
		refQ := readF32(e.dQ, int(qDim))

		var entries []labBenchEntry
		var cks []labCompiledKernel
		totQKV := qDim + 2*kvDim
		addQKV := func(name string, nw, nr int, emit func(*strings.Builder, int)) {
			ck := compileLabCandidate(name, targetSM, emit)
			cks = append(cks, ck)
			ent := labBenchEntry{Name: name, Stats: ck.Stats}
			if ck.ErrMsg != "" {
				ent.DropNote = ck.ErrMsg
			} else {
				fn := ck.Fn
				unw, unr := uint32(nw), uint32(nr)
				rowsPerCTA := unw * unr
				runOp := func(cl *cudaLayer) {
					e.setPtr(0, cl.wq.PtrW4)
					e.setPtr(1, cl.wk.PtrW4)
					e.setPtr(2, cl.wv.PtrW4)
					e.setPtr(3, cl.wq.ScaleW4)
					e.setPtr(4, cl.wk.ScaleW4)
					e.setPtr(5, cl.wv.ScaleW4)
					e.setPtr(6, cl.bq.Ptr)
					e.setPtr(7, cl.bk.Ptr)
					e.setPtr(8, cl.bv.Ptr)
					e.setPtr(9, e.dXFP16)
					e.setPtr(10, e.dXScale)
					e.setPtr(11, e.dQ)
					e.setPtr(12, e.dK)
					e.setPtr(13, e.dV)
					e.setU32(14, qDim)
					e.setU32(15, kvDim)
					e.setU32(16, dim)
					e.launch(fn, (totQKV+rowsPerCTA-1)/rowsPerCTA, 1, 1, 32, unw, 1, 17)
				}
				runOp(cl0)
				_ = driver.StreamSynchronize(e.stream)
				gotQ := readF32(e.dQ, int(qDim))
				ent.MaxDiff, ent.Cosine = compareF32Slices(refQ, gotQ)
				if ent.Cosine < 0.99999 {
					ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
				} else {
					ent.LaunchFn = runOp
				}
			}
			entries = append(entries, ent)
		}
		addQKV("z1_qkv8_w4_r2_c2", 4, 2, func(b *strings.Builder, sm int) {
			ptx.EmitLabZ1QKV(b, sm, ptx.LabZ1QKVCfg{Name: "z1_qkv8_w4_r2_c2", NWarps: 4, NRowsPerWarp: 2, SmemX: false, MinCTA: 2})
		})
		for _, q4 := range []struct{ nw, nr, mc int }{{4, 1, 2}, {4, 2, 2}, {4, 2, 4}, {8, 1, 2}, {8, 2, 2}} {
			sp := q4
			nm := fmt.Sprintf("z1e_qkv4_w%d_r%d_c%d", sp.nw, sp.nr, sp.mc)
			addQKV(nm, sp.nw, sp.nr, func(b *strings.Builder, sm int) {
				ptx.EmitLabZ1eQKV4(b, sm, ptx.LabZ1eQKV4Cfg{Name: nm, NWarps: sp.nw, NRowsPerWarp: sp.nr, MinCTA: sp.mc})
			})
		}
		runLabTournament(e, evS, evE, "Z1e-QKV: B=1 8-Lane vs 4-Lane (128b W4) Fused QKV vs Prod",
			func(cl *cudaLayer) { e.launchMatVecW4A8B1QKV(cl, e.dXFP16, e.dXScale) }, entries, 8)
		for _, ck := range cks {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE Z1d/Z1g: B=1 Persistent SMEM-Pinned-X LM-Head (8-Lane vs 4-Lane 128b)
	// =========================================================================
	{
		e.launchRMSNormI8B1(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps)
		_ = driver.StreamSynchronize(e.stream)
		nCTAs := smCount * 4
		e.launchLMHeadW4ArgMax(e.lmHead, dim, eps, true)
		_ = driver.StreamSynchronize(e.stream)
		var refArg int32
		_ = driver.MemcpyDtoH(unsafe.Pointer(&refArg), e.dArgMax, 4)

		var entries []labBenchEntry
		var cks []labCompiledKernel
		addLM := func(name string, emit func(*strings.Builder, int)) {
			ck := compileLabCandidate(name, targetSM, emit)
			cks = append(cks, ck)
			ent := labBenchEntry{Name: name, Stats: ck.Stats}
			if ck.ErrMsg != "" {
				ent.DropNote = ck.ErrMsg
			} else {
				fn := ck.Fn
				runOp := func(_ *cudaLayer) {
					e.setPtr(0, e.lmHead.PtrW4)
					e.setPtr(1, e.lmHead.ScaleW4)
					e.setPtr(2, e.dXFP16)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, e.dLogits)
					e.setU32(5, vocab)
					e.setU32(6, dim)
					e.launch(fn, nCTAs, 1, 1, 32, 8, 1, 7)
					e.setPtr(0, e.dLogits)
					e.setPtr(1, e.dArgMax)
					e.setPtr(2, 0)
					e.setPtr(3, 0)
					e.setU32(4, nCTAs)
					e.launch(e.k.lmHeadMIPSFinish, 1, 1, 1, 32, 1, 1, 5)
				}
				runOp(cl0)
				_ = driver.StreamSynchronize(e.stream)
				var gotArg int32
				_ = driver.MemcpyDtoH(unsafe.Pointer(&gotArg), e.dArgMax, 4)
				if gotArg != refArg {
					ent.DropNote = fmt.Sprintf("ARGMAX MISMATCH got=%d ref=%d", gotArg, refArg)
				} else {
					ent.Cosine = 1.0
					ent.LaunchFn = runOp
				}
			}
			entries = append(entries, ent)
		}
		addLM("z1d_lm8_r2_u_c2", func(b *strings.Builder, sm int) {
			ptx.EmitLabZ1LMHead(b, sm, ptx.LabZ1LMHeadCfg{Name: "z1d_lm8_r2_u_c2", NWarps: 8, NRowsPerWarp: 2, Unsigned: true, MinCTA: 2})
		})
		for _, g4 := range []struct {
			nr, mc int
			uns    bool
		}{{2, 2, true}, {2, 4, true}, {2, 2, false}, {4, 2, true}} {
			sp := g4
			uTag := "s"
			if sp.uns {
				uTag = "u"
			}
			nm := fmt.Sprintf("z1g_lm4_r%d_%s_c%d", sp.nr, uTag, sp.mc)
			addLM(nm, func(b *strings.Builder, sm int) {
				ptx.EmitLabZ1gLM4SMEMX(b, sm, ptx.LabZ1gLM4Cfg{Name: nm, NRowsPerWarp: sp.nr, Unsigned: sp.uns, MinCTA: sp.mc})
			})
		}
		runLabTournament(e, evS, evE, "Z1g-LMHead: B=1 8-Lane vs 4-Lane (128b W4) SMEM-Pinned-X LM-Head vs Prod",
			func(_ *cudaLayer) {
				e.setPtr(0, e.lmHead.PtrW4)
				e.setPtr(1, e.lmHead.ScaleW4)
				e.setPtr(2, e.dXFP16)
				e.setPtr(3, e.dXScale)
				e.setPtr(4, e.dLogits)
				e.setU32(5, vocab)
				e.setU32(6, dim)
				e.launch(e.k.lmHeadW4ArgMax, nCTAs, 1, 1, 32, 8, 1, 7)
				e.setPtr(0, e.dLogits)
				e.setPtr(1, e.dArgMax)
				e.setPtr(2, 0)
				e.setPtr(3, 0)
				e.setU32(4, nCTAs)
				e.launch(e.k.lmHeadMIPSFinish, 1, 1, 1, 32, 1, 1, 5)
			}, entries, 4)
		for _, ck := range cks {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE Z4: Ping-Pong Pipelined Flash-FFN 64x64 on B=64 AND B=640 Prefill!
	// =========================================================================
	{
		ck := compileLabCandidate("z4_flash_ffn_pipe64_c0", targetSM, func(b *strings.Builder, sm int) {
			ptx.EmitLabZ4FlashFFNPipe64x64(b, sm, ptx.LabZ4FlashFFNPipeCfg{Name: "z4_flash_ffn_pipe64_c0", MinCTA: 0})
		})
		if ck.ErrMsg == "" {
			const B640 = uint32(640)
			e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B640)
			_ = driver.StreamSynchronize(e.stream)
			tmpI8 := e.dLogits
			tmpSc := e.dXB
			e.launchMatVecW4A8GateUp128(cl0, e.dXFP16, e.dXScale, B640)
			e.launchSwiGLUI8IO(e.dHB, e.dHB2, tmpI8, tmpSc, hidden, B640)
			_ = driver.StreamSynchronize(e.stream)
			refRaw := make([]int8, int(64*hidden))
			_ = driver.MemcpyDtoH(unsafe.Pointer(&refRaw[0]), tmpI8, uint64(len(refRaw)))
			refI8 := make([]float32, len(refRaw))
			for i, v := range refRaw {
				refI8[i] = float32(v)
			}
			ent := labBenchEntry{Name: "z4_pipe64_pp640_had32", Stats: ck.Stats}
			runOp := func(cl *cudaLayer) {
				e.setPtr(0, cl.w1.PtrW4)
				e.setPtr(1, cl.w3.PtrW4)
				e.setPtr(2, cl.w1.ScaleW4)
				e.setPtr(3, cl.w3.ScaleW4)
				e.setPtr(4, e.dXFP16)
				e.setPtr(5, e.dXScale)
				e.setPtr(6, e.dHB)
				e.setU32(7, hidden)
				e.setU32(8, dim)
				e.setU32(9, B640)
				e.launch(ck.Fn, (B640+63)/64, (hidden+63)/64, 1, 256, 1, 1, 10)
				e.launchHad32QuantF16ToI8(e.dHB, tmpI8, tmpSc, hidden, B640)
			}
			runOp(cl0)
			_ = driver.StreamSynchronize(e.stream)
			gotRaw := make([]int8, len(refRaw))
			_ = driver.MemcpyDtoH(unsafe.Pointer(&gotRaw[0]), tmpI8, uint64(len(gotRaw)))
			gotI8 := make([]float32, len(gotRaw))
			for i, v := range gotRaw {
				gotI8[i] = float32(v)
			}
			ent.MaxDiff, ent.Cosine = compareF32Slices(refI8, gotI8)
			if ent.Cosine < 0.998 {
				ent.DropNote = fmt.Sprintf("PARITY cos=%.6f", ent.Cosine)
			} else {
				ent.LaunchFn = runOp
			}
			runLabTournament(e, evS, evE, "Z4-pp640: Ping-Pong Pipelined Flash-FFN 64x64 + Had32 vs Prod GateUp128+SwiGLU",
				func(cl *cudaLayer) {
					e.launchMatVecW4A8GateUp128(cl, e.dXFP16, e.dXScale, B640)
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, tmpI8, tmpSc, hidden, B640)
				}, []labBenchEntry{ent}, 2)
			_ = readF16AsF32
			driver.UnloadModule(ck.Mod)
		}
	}

	e.Close()

	// =========================================================================
	// SUITE Z2/Z2b & Z3: 32K Long-Context FP8 & F16 with FIXED 4-arg attnSplitKReduce!
	// =========================================================================
	for _, isFP8 := range []bool{true, false} {
		dt := kvcache.DTypeF16
		dtLabel := "F16"
		if isFP8 {
			dt = kvcache.DTypeFP8
			dtLabel = "FP8"
		}
		e32, err := Load(f, Options{MaxSeqLen: 32768, KVDType: dt})
		if err != nil {
			t.Fatalf("Load 32K %s: %v", dtLabel, err)
		}
		_ = driver.SetCurrentContext(e32.ctx)
		if err := e32.ensureKVCapacity(32768); err != nil {
			e32.Close()
			t.Fatalf("ensureKVCapacity 32K %s: %v", dtLabel, err)
		}
		evS2, _ := driver.EventCreate(0)
		evE2, _ := driver.EventCreate(0)

		toks := make([]int, 256)
		for i := range toks {
			toks[i] = 100 + i
		}
		e32.Prefill(toks, 0)
		kvBytesPerTok := uint64(nKV * hd)
		if !isFP8 {
			kvBytesPerTok *= 2
		}
		chunkB := 256 * kvBytesPerTok
		for off := uint64(256); off < 32768; off += 256 {
			_ = driver.MemcpyDtoDAsync(e32.dKCache[0]+driver.DevicePtr(off*kvBytesPerTok), e32.dKCache[0], chunkB, e32.stream)
			_ = driver.MemcpyDtoDAsync(e32.dVCache[0]+driver.DevicePtr(off*kvBytesPerTok), e32.dVCache[0], chunkB, e32.stream)
			if isFP8 {
				scChunk := uint64(256 * nKV * 4)
				_ = driver.MemcpyDtoDAsync(e32.dKScale[0]+driver.DevicePtr(off*uint64(nKV*4)), e32.dKScale[0], scChunk, e32.stream)
				_ = driver.MemcpyDtoDAsync(e32.dVScale[0]+driver.DevicePtr(off*uint64(nKV*4)), e32.dVScale[0], scChunk, e32.stream)
			}
		}
		ctrl := e32.hCtrl.Int32s()
		ctrl[2] = 32768
		_ = driver.MemcpyHtoDAsync(e32.dCtrl, e32.hCtrl.Ptr, 24, e32.stream)
		_ = driver.StreamSynchronize(e32.stream)

		gqa := nHeads / nKV
		gTiles := (gqa + 3) / 4
		nGroups := nKV * gTiles
		scale := e32.Spec.AttnScale

		runProd := func() {
			e32.launchAttnDecode(0, dt, e32.dQ, e32.dKCache[0], e32.dVCache[0], e32.dAttnOut,
				e32.dCtrl+8, nHeads, nKV, hd, 32768, 0, scale, 0)
		}
		runProd()
		_ = driver.StreamSynchronize(e32.stream)
		refOut := make([]float32, qDim)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&refOut[0]), e32.dAttnOut, uint64(qDim*4))

		timeAttn := func(fn func()) float64 {
			for w := 0; w < 3; w++ {
				fn()
			}
			_ = driver.StreamSynchronize(e32.stream)
			samps := make([]float32, 0, 12)
			for r := 0; r < 12; r++ {
				_ = driver.EventRecord(evS2, e32.stream)
				fn()
				_ = driver.EventRecord(evE2, e32.stream)
				_ = driver.EventSynchronize(evE2)
				if ms, err := driver.EventElapsedTime(evS2, evE2); err == nil {
					samps = append(samps, ms)
				}
			}
			return float64(medianF32(samps))
		}

		prodMs := timeAttn(runProd)
		totBytes := float64(32768*nKV*hd*2) * 2.0
		if isFP8 {
			totBytes = float64(32768*nKV*hd*2) * 1.0
		}
		fmt.Printf("\n=== SUITE %s: 32K %s Long-Context Decode vs Prod (%.3f ms/L, 36L=%.2f ms, %.1f GB/s) ===\n",
			map[bool]string{true: "Z2b-FP8", false: "Z3-F16"}[isFP8], dtLabel, prodMs, prodMs*36, totBytes/(prodMs*1e6))

		if isFP8 {
			cands := []struct {
				name string
				emit func(*strings.Builder, int)
			}{
				{"z2_fp8_sub8_regQ_c0", func(b *strings.Builder, sm int) {
					ptx.EmitLabZ2FP8Sub8(b, sm, ptx.LabZ2FP8Sub8Cfg{Name: "z2_fp8_sub8_regQ_c0", MinCTA: 0})
				}},
				{"z2b_fp8_sub8_sQ_c0", func(b *strings.Builder, sm int) {
					ptx.EmitLabZ2bFP8Sub8SQ(b, sm, ptx.LabZ2bFP8Sub8SQCfg{Name: "z2b_fp8_sub8_sQ_c0", MinCTA: 0})
				}},
				{"z2b_fp8_sub8_sQ_c3", func(b *strings.Builder, sm int) {
					ptx.EmitLabZ2bFP8Sub8SQ(b, sm, ptx.LabZ2bFP8Sub8SQCfg{Name: "z2b_fp8_sub8_sQ_c3", MinCTA: 3})
				}},
				{"z2b_fp8_sub8_sQ_c4", func(b *strings.Builder, sm int) {
					ptx.EmitLabZ2bFP8Sub8SQ(b, sm, ptx.LabZ2bFP8Sub8SQCfg{Name: "z2b_fp8_sub8_sQ_c4", MinCTA: 4})
				}},
			}
			for _, c := range cands {
				ck := compileLabCandidate(c.name, targetSM, c.emit)
				if ck.ErrMsg != "" {
					fmt.Printf("  %-26s DROPPED: %s\n", c.name, ck.ErrMsg)
					continue
				}
				st75, st80, st89 := ck.Stats[75], ck.Stats[80], ck.Stats[89]
				for _, sp := range []uint32{10, 15, 20, 25} {
					runCand := func() {
						e32.setPtr(0, e32.dQ)
						e32.setPtr(1, e32.dKCache[0])
						e32.setPtr(2, e32.dVCache[0])
						e32.setPtr(3, e32.dKScale[0])
						e32.setPtr(4, e32.dVScale[0])
						e32.setPtr(5, e32.dAttnPart)
						e32.setPtr(6, e32.dCtrl+8)
						e32.setPtr(7, 0)
						e32.setPtr(8, 0)
						e32.setU32(9, nHeads)
						e32.setU32(10, nKV)
						e32.setU32(11, hd)
						e32.setU32(12, 32768)
						e32.setU32(13, 0)
						e32.setU32(14, sp)
						e32.setU32(15, 0)
						e32.setF32(16, scale)
						e32.launch(ck.Fn, nGroups, sp, 1, 32, 4, 1, 17)
						e32.setPtr(0, e32.dAttnPart)
						e32.setPtr(1, e32.dAttnOut)
						e32.setU32(2, hd)
						e32.setU32(3, sp)
						e32.launch(e32.k.attnSplitKReduce, nHeads, 1, 1, 128, 1, 1, 4)
					}
					runCand()
					_ = driver.StreamSynchronize(e32.stream)
					got := make([]float32, qDim)
					_ = driver.MemcpyDtoH(unsafe.Pointer(&got[0]), e32.dAttnOut, uint64(qDim*4))
					maxD, cos := compareF32Slices(refOut, got)
					ms := timeAttn(runCand)
					fmt.Printf("  %-24s sp=%2d | %.3f ms/L (36L=%5.2f ms) | %5.1f GB/s | %+5.1f%% | cos=%.6f max=%.2e | r=%d/%d/%d sp=%d/%d/%d\n",
						c.name, sp, ms, ms*36, totBytes/(ms*1e6), (prodMs/ms-1)*100, cos, maxD,
						st75.Regs, st80.Regs, st89.Regs, st75.spills(), st80.spills(), st89.spills())
				}
				if ck.Mod != 0 {
					driver.UnloadModule(ck.Mod)
				}
			}
		} else {
			for _, mc := range []int{4, 5} {
				name := fmt.Sprintf("z3_f16_sub16_np_c%d", mc)
				ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabZ3F16Sub16(b, sm, ptx.LabZ3F16Sub16Cfg{Name: name, Pipe: false, MinCTA: mc})
				})
				if ck.ErrMsg != "" {
					fmt.Printf("  %-26s DROPPED: %s\n", name, ck.ErrMsg)
					continue
				}
				st75, st80, st89 := ck.Stats[75], ck.Stats[80], ck.Stats[89]
				for _, sp := range []uint32{15, 20, 25} {
					runCand := func() {
						e32.setPtr(0, e32.dQ)
						e32.setPtr(1, e32.dKCache[0])
						e32.setPtr(2, e32.dVCache[0])
						e32.setPtr(3, e32.dAttnPart)
						e32.setPtr(4, e32.dCtrl+8)
						e32.setPtr(5, 0)
						e32.setPtr(6, 0)
						e32.setU32(7, nHeads)
						e32.setU32(8, nKV)
						e32.setU32(9, hd)
						e32.setU32(10, 32768)
						e32.setU32(11, 0)
						e32.setU32(12, sp)
						e32.setU32(13, 0)
						e32.setF32(14, scale)
						e32.launch(ck.Fn, nGroups, sp, 1, 32, 4, 1, 15)
						e32.setPtr(0, e32.dAttnPart)
						e32.setPtr(1, e32.dAttnOut)
						e32.setU32(2, hd)
						e32.setU32(3, sp)
						e32.launch(e32.k.attnSplitKReduce, nHeads, 1, 1, 128, 1, 1, 4)
					}
					runCand()
					_ = driver.StreamSynchronize(e32.stream)
					got := make([]float32, qDim)
					_ = driver.MemcpyDtoH(unsafe.Pointer(&got[0]), e32.dAttnOut, uint64(qDim*4))
					maxD, cos := compareF32Slices(refOut, got)
					ms := timeAttn(runCand)
					fmt.Printf("  %-24s sp=%2d | %.3f ms/L (36L=%5.2f ms) | %5.1f GB/s | %+5.1f%% | cos=%.6f max=%.2e | r=%d/%d/%d sp=%d/%d/%d\n",
						name, sp, ms, ms*36, totBytes/(ms*1e6), (prodMs/ms-1)*100, cos, maxD,
						st75.Regs, st80.Regs, st89.Regs, st75.spills(), st80.spills(), st89.spills())
				}
				if ck.Mod != 0 {
					driver.UnloadModule(ck.Mod)
				}
			}
		}
		driver.EventDestroy(evS2)
		driver.EventDestroy(evE2)
		e32.Close()
	}
}
