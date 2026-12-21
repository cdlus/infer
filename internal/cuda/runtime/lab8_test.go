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

// TestCUDAKernelLabRound8 runs Round 8 original first-principles sweeps:
//   - Suite R8A: Flash-FFN 64x128 (24KB SMEM, 2x less W1/W3 BW) on B=640 Prefill vs Wave v35 Flash-FFN 64x64!
//   - Suite R8B: 4-Lane (128-bit W4) + 2-Stage Software-Pipelined + SMEM-X on B=1 DualGateUp & W2!
//   - Suite R8C: Burst-MLP Cooperative TC_fp8 FlashDecoding on 36 REAL rotating layers (4.6GB KV, 16K & 32K)!
//
// Run with: GO_INFER_LAB=1 GO_INFER_TEST_MODEL=/content/models/Qwen3-4B-Q4_K_M.gguf go test -v -timeout 420s -run TestCUDAKernelLabRound8 ./internal/cuda/runtime
func TestCUDAKernelLabRound8(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Kernel Lab Round 8 sweeps")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL to run CUDA Kernel Lab Round 8 sweeps")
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
	dim := uint32(e.Spec.Dim)
	hidden := uint32(e.Spec.HiddenDim)
	nHeads := uint32(e.Spec.NHeads)
	nKV := uint32(e.Spec.NKVHeads)
	hd := uint32(e.Spec.HeadDim)
	eps := e.Spec.RMSNormEps
	cl0 := &e.layers[0]

	fmt.Printf("\n=== CUDA KERNEL LAB ROUND 8 [%s sm_%d | %d SMs] ===\n", e.Info.Name, targetSM, e.Info.MultiProcessorCount)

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
	// SUITE R8A: Flash-FFN 64x128 on B=640 Prefill vs Wave v35 Flash-FFN 64x64!
	// =========================================================================
	{
		const B640 = uint32(640)
		e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, B640)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8FlashFFN64(cl0, e.dXFP16, e.dXScale, B640)
		_ = driver.StreamSynchronize(e.stream)
		refF16 := readF16AsF32(e.dHB, int(64*hidden))

		var entries []labBenchEntry
		var cks []labCompiledKernel
		for _, mc := range []int{0, 2} {
			name := fmt.Sprintf("r8a_flash_ffn_64x128_c%d", mc)
			cfg := ptx.LabR8FlashFFN128Cfg{Name: name, MinCTA: mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabR8FlashFFN64x128(b, sm, cfg)
			})
			cks = append(cks, ck)
			ent := labBenchEntry{Name: name, Stats: ck.Stats}
			if ck.ErrMsg != "" {
				ent.DropNote = ck.ErrMsg
			} else {
				fn := ck.Fn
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
					e.launch(fn, (B640+127)/128, (hidden+63)/64, 1, 256, 1, 1, 10)
				}
				runOp(cl0)
				_ = driver.StreamSynchronize(e.stream)
				gotF16 := readF16AsF32(e.dHB, int(64*hidden))
				ent.MaxDiff, ent.Cosine = compareF32Slices(refF16, gotF16)
				if ent.Cosine < 0.9999 {
					ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
				} else {
					ent.LaunchFn = runOp
				}
			}
			entries = append(entries, ent)
		}
		runLabTournament(e, evS, evE, "R8A-pp640: Flash-FFN 64x128 vs Wave v35 Ping-Pong Flash-FFN 64x64",
			func(cl *cudaLayer) { e.launchMatVecW4A8FlashFFN64(cl, e.dXFP16, e.dXScale, B640) }, entries, 2)
		for _, ck := range cks {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE R8B-1: B=1 4-Lane (128b W4) Pipelined + SMEM-X DualGateUp!
	// =========================================================================
	{
		e.launchRMSNormI8B1(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps)
		_ = driver.StreamSynchronize(e.stream)
		e.launchMatVecW4A8B1DualGU(cl0, e.dXFP16, e.dXScale)
		_ = driver.StreamSynchronize(e.stream)
		refH := readF16AsF32(e.dHB, int(hidden))

		type dguSpec struct {
			nw, mc      int
			pipe, smemX bool
		}
		specs := []dguSpec{
			{4, 2, false, false},
			{4, 2, true, false},
			{8, 2, true, false},
			{8, 2, false, true},
			{8, 2, true, true},
			{4, 4, false, false},
		}
		var entries []labBenchEntry
		var cks []labCompiledKernel
		for _, sp := range specs {
			pTag, sTag := "np", "l2x"
			if sp.pipe {
				pTag = "pipe"
			}
			if sp.smemX {
				sTag = "smx"
			}
			name := fmt.Sprintf("r8b_dgu4_w%d_%s_%s_c%d", sp.nw, pTag, sTag, sp.mc)
			cfg := ptx.LabR8B1DualGUCfg{Name: name, NWarps: sp.nw, Pipe: sp.pipe, SmemX: sp.smemX, MinCTA: sp.mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabR8B1DualGU4(b, sm, cfg)
			})
			cks = append(cks, ck)
			ent := labBenchEntry{Name: name, Stats: ck.Stats}
			if ck.ErrMsg != "" {
				ent.DropNote = ck.ErrMsg
			} else {
				fn := ck.Fn
				nw := uint32(sp.nw)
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
					e.launch(fn, (hidden+nw-1)/nw, 1, 1, 32, nw, 1, 9)
				}
				runOp(cl0)
				_ = driver.StreamSynchronize(e.stream)
				gotH := readF16AsF32(e.dHB, int(hidden))
				ent.MaxDiff, ent.Cosine = compareF32Slices(refH, gotH)
				if ent.Cosine < 0.9999 {
					ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
				} else {
					ent.LaunchFn = runOp
				}
			}
			entries = append(entries, ent)
		}
		runLabTournament(e, evS, evE, "R8B-DualGU: B=1 4-Lane 128b Pipelined + SMEM-X DualGateUp vs Prod",
			func(cl *cudaLayer) { e.launchMatVecW4A8B1DualGU(cl, e.dXFP16, e.dXScale) }, entries, 8)
		for _, ck := range cks {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	// =========================================================================
	// SUITE R8B-2: B=1 4-Lane (128b W4) 2-Stage Software-Pipelined W2!
	// =========================================================================
	{
		e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 1)
		_ = driver.StreamSynchronize(e.stream)
		outBuf := e.dXB2
		e.launchMatVecW4A8B1(cl0.w2, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, 0)
		_ = driver.StreamSynchronize(e.stream)
		refW2 := readF32(outBuf, int(dim))

		var entries []labBenchEntry
		var cks []labCompiledKernel
		for _, sp := range []struct{ nw, mc int }{{4, 2}, {4, 4}, {8, 2}} {
			name := fmt.Sprintf("r8b_w2_4pipe_w%d_c%d", sp.nw, sp.mc)
			cfg := ptx.LabR8B1MV4Cfg{Name: name, NWarps: sp.nw, MinCTA: sp.mc}
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabR8B1MatVec4Pipe(b, sm, cfg)
			})
			cks = append(cks, ck)
			ent := labBenchEntry{Name: name, Stats: ck.Stats}
			if ck.ErrMsg != "" {
				ent.DropNote = ck.ErrMsg
			} else {
				fn := ck.Fn
				nw := uint32(sp.nw)
				runOp := func(cl *cudaLayer) {
					e.setPtr(0, cl.w2.PtrW4)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, cl.w2.ScaleW4)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, outBuf)
					e.setPtr(5, 0)
					e.setU32(6, dim)
					e.setU32(7, hidden)
					e.setU32(8, 0)
					e.launch(fn, (dim+nw-1)/nw, 1, 1, 32, nw, 1, 9)
				}
				runOp(cl0)
				_ = driver.StreamSynchronize(e.stream)
				gotW2 := readF32(outBuf, int(dim))
				ent.MaxDiff, ent.Cosine = compareF32Slices(refW2, gotW2)
				if ent.Cosine < 0.99999 {
					ent.DropNote = fmt.Sprintf("PARITY cos=%.6f max=%.2e", ent.Cosine, ent.MaxDiff)
				} else {
					ent.LaunchFn = runOp
				}
			}
			entries = append(entries, ent)
		}
		runLabTournament(e, evS, evE, "R8B-W2: B=1 4-Lane 128b Software-Pipelined W2 vs Prod matvec_w4a8",
			func(cl *cudaLayer) { e.launchMatVecW4A8B1(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, outBuf, 0) }, entries, 8)
		for _, ck := range cks {
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}

	e.Close()

	// =========================================================================
	// SUITE R8C: Burst-MLP Cooperative TC_fp8 FlashDecoding on 36 REAL ROTATING LAYERS!
	// =========================================================================
	{
		e32, err := Load(f, Options{MaxSeqLen: 65536, KVDType: kvcache.DTypeFP8})
		if err != nil {
			t.Fatalf("Load 64K FP8: %v", err)
		}
		defer e32.Close()
		_ = driver.SetCurrentContext(e32.ctx)
		if err := e32.ensureKVCapacity(32768); err != nil {
			t.Fatalf("ensureKVCapacity: %v", err)
		}
		evS2, _ := driver.EventCreate(0)
		evE2, _ := driver.EventCreate(0)
		defer driver.EventDestroy(evS2)
		defer driver.EventDestroy(evE2)

		toks := make([]int, 128)
		for i := range toks {
			toks[i] = 100 + i
		}
		e32.Prefill(toks, 0)
		ctrl := e32.hCtrl.Int32s()
		ctrl[2] = 32768
		_ = driver.MemcpyHtoDAsync(e32.dCtrl, e32.hCtrl.Ptr, 24, e32.stream)
		_ = driver.StreamSynchronize(e32.stream)

		gqa := nHeads / nKV
		gTiles := (gqa + 3) / 4
		nGroups := nKV * gTiles
		scale := e32.Spec.AttnScale

		run36 := func(fn driver.Function, sp uint32) {
			for l := 0; l < 36; l++ {
				e32.setPtr(0, e32.dQ)
				e32.setPtr(1, e32.dKCache[l])
				e32.setPtr(2, e32.dVCache[l])
				e32.setPtr(3, e32.dKScale[l])
				e32.setPtr(4, e32.dVScale[l])
				e32.setPtr(5, e32.dAttnPart)
				e32.setPtr(6, e32.dCtrl+8)
				e32.setPtr(7, 0)
				e32.setPtr(8, 0)
				e32.setU32(9, nHeads)
				e32.setU32(10, nKV)
				e32.setU32(11, hd)
				e32.setU32(12, 65536)
				e32.setU32(13, 0)
				e32.setU32(14, sp)
				e32.setU32(15, 0)
				e32.setF32(16, scale)
				e32.launch(fn, nGroups, sp, 1, 32, 4, 1, 17)
				e32.launchAttnSplitKReduceOut(e32.dAttnOut, 0, 0, nHeads, hd, sp)
			}
		}
		tm36 := func(fn func()) float64 {
			for w := 0; w < 2; w++ {
				fn()
			}
			_ = driver.StreamSynchronize(e32.stream)
			samps := make([]float32, 0, 6)
			for r := 0; r < 6; r++ {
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

		// Parity check on layer 0 at seq=128 (populated!)
		ctrl[2] = 128
		_ = driver.MemcpyHtoDAsync(e32.dCtrl, e32.hCtrl.Ptr, 24, e32.stream)
		_ = driver.StreamSynchronize(e32.stream)
		run36(e32.k.attnDecodeFP8GQATCSplitK, 20)
		_ = driver.StreamSynchronize(e32.stream)
		refOut := make([]float32, nHeads*hd)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&refOut[0]), e32.dAttnOut, uint64(len(refOut)*4))

		ctrl[2] = 32768
		_ = driver.MemcpyHtoDAsync(e32.dCtrl, e32.hCtrl.Ptr, 24, e32.stream)
		_ = driver.StreamSynchronize(e32.stream)
		prod20 := tm36(func() { run36(e32.k.attnDecodeFP8GQATCSplitK, 20) })
		fmt.Printf("\n=== SUITE R8C: 36-Layer Rotating 32K FP8 Decode vs Prod v34 TC_fp8 (sp=20: %.2f ms, %.1f GB/s) ===\n",
			prod20, float64(36*32768*nKV*hd*2)/(prod20*1e6))

		for _, mc := range []int{0, 3, 4} {
			name := fmt.Sprintf("r8c_tcfp8_burst_c%d", mc)
			ck := compileLabCandidate(name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabR8TCFP8Burst(b, sm, ptx.LabR8TCFP8Cfg{Name: name, MinCTA: mc})
			})
			if ck.ErrMsg != "" {
				fmt.Printf("  %-24s DROPPED: %s\n", name, ck.ErrMsg)
				continue
			}
			// Parity at seq=128
			ctrl[2] = 128
			_ = driver.MemcpyHtoDAsync(e32.dCtrl, e32.hCtrl.Ptr, 24, e32.stream)
			run36(ck.Fn, 20)
			_ = driver.StreamSynchronize(e32.stream)
			got := make([]float32, len(refOut))
			_ = driver.MemcpyDtoH(unsafe.Pointer(&got[0]), e32.dAttnOut, uint64(len(got)*4))
			maxD, cos := compareF32Slices(refOut, got)

			ctrl[2] = 32768
			_ = driver.MemcpyHtoDAsync(e32.dCtrl, e32.hCtrl.Ptr, 24, e32.stream)
			st75, st80, st89 := ck.Stats[75], ck.Stats[80], ck.Stats[89]
			for _, sp := range []uint32{15, 20} {
				ms := tm36(func() { run36(ck.Fn, sp) })
				fmt.Printf("  %-24s sp=%2d | 36L=%5.2f ms | %5.1f GB/s | %+5.1f%% | cos=%.6f max=%.2e | r=%d/%d/%d sp=%d/%d/%d\n",
					name, sp, ms, float64(36*32768*nKV*hd*2)/(ms*1e6), (prod20/ms-1)*100, cos, maxD,
					st75.Regs, st80.Regs, st89.Regs, st75.spills(), st80.spills(), st89.spills())
			}
			if ck.Mod != 0 {
				driver.UnloadModule(ck.Mod)
			}
		}
	}
}
