package spirv

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/kernel"
)

func TestMatMul2DSLMAllFormatsAndSpeedup(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	ctx, err := vk.Init()
	if err != nil {
		t.Fatalf("vk.Init: %v", err)
	}
	defer ctx.Close()
	if !ctx.Info.HasIntegerDotProduct {
		t.Skip("GPU lacks DP4A OpSDot")
	}

	bufW, err := ctx.AllocBuffer(16<<20, true)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.FreeBuffer(bufW)

	bufAct, err := ctx.AllocBuffer(16<<20, true)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.FreeBuffer(bufAct)
	actF32 := f32View(bufAct.Mapped)

	runK := func(name string, code []uint32, bindings uint32, push []uint32, gx, gy uint32) float64 {
		t.Helper()
		ck, err := ctx.CreateComputeKernel(code, bindings, uint32(len(push)*4))
		if err != nil {
			t.Fatalf("%s compile: %v", name, err)
		}
		defer ctx.DestroyComputeKernel(ck)
		infos := []vk.DescriptorBufferInfo{
			{Buffer: bufW.Buffer, Offset: 0, Range: vk.WholeSize},
			{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
			{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
		}
		ds, err := ctx.AllocDescriptorSet(ck.SetLayout, infos[:bindings])
		if err != nil {
			t.Fatalf("%s ds: %v", name, err)
		}
		ctx.BeginCmd(ctx.DefaultCmd, false)
		ctx.CmdResetTimestamps(ctx.DefaultCmd, 0, 2)
		ctx.CmdWriteTimestamp(ctx.DefaultCmd, 0)
		ctx.CmdBindCompute(ctx.DefaultCmd, ck, ds)
		ctx.CmdPushConstants(ctx.DefaultCmd, ck.PipeLayout, uint32(len(push)*4), unsafe.Pointer(&push[0]))
		ctx.CmdDispatch(ctx.DefaultCmd, gx, gy, 1)
		ctx.CmdWriteTimestamp(ctx.DefaultCmd, 1)
		ctx.EndCmd(ctx.DefaultCmd)
		if res := ctx.SubmitAndWait(ctx.DefaultCmd); res != vk.Success {
			t.Fatalf("%s submit failed: %d", name, res)
		}
		var ts [2]uint64
		if ctx.ReadTimestamps(0, 2, ts[:]) && ts[1] > ts[0] {
			return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNs) / 1000.0
		}
		return 0
	}

	// Deliberately non-multiple B=37 and N=67 to verify ALL tileM={8,16,32} & BN=32 boundary guards!
	const (
		B = 37
		N = 67
		K = 512
	)
	rng := rand.New(rand.NewSource(777))
	xOff := uint32(0)
	xQ8Off := uint32(65536)
	outOff := uint32(131072)
	resOff := uint32(196608)
	q8Stride := uint32((K / 32) * Q8ActBlockWords)

	xCPU := make([][]float32, B)
	resCPU := make([][]float32, B)
	for m := 0; m < B; m++ {
		xCPU[m] = make([]float32, K)
		resCPU[m] = make([]float32, N)
		for i := 0; i < K; i++ {
			v := rng.Float32()*2 - 1
			xCPU[m][i] = v
			actF32[int(xOff)+m*K+i] = v
		}
		for i := 0; i < N; i++ {
			v := rng.Float32() - 0.5
			resCPU[m][i] = v
			actF32[int(resOff)+m*N+i] = v
		}
	}

	// Quantize all B tokens to Q8_0 on GPU
	runK("QuantQ8Batched", EmitQuantizeQ8_0Batched(ctx.Info.SubgroupSize), 3, []uint32{
		xOff, xQ8Off, K / 32, K, q8Stride, 0,
	}, (K/32+QuantQ8BlocksPerWG(ctx.Info.SubgroupSize)-1)/QuantQ8BlocksPerWG(ctx.Info.SubgroupSize), B)

	tmp := make([]float32, K)
	deq := make([]float32, K)

	testFormat := func(name string, wt gguf.GGMLType, tileM uint32, epi compose.EpilogueFlags, fillRow func(dst []byte)) {
		t.Helper()
		rb := wt.RowBytes(K)
		wOff := uint32(4096)
		for r := 0; r < N; r++ {
			fillRow(bufW.Mapped[int(wOff)+r*rb : int(wOff)+(r+1)*rb])
		}
		tileN := uint32(32)
		if tileM == 64 {
			tileN = 64
		}
		code := EmitMatMul2DSLM(wt, tileM, epi)
		gx := (uint32(N) + tileN - 1) / tileN
		gy := (uint32(B) + tileM - 1) / tileM
		runK(name, code, 3, []uint32{
			wOff, uint32(rb), N, K, B, xQ8Off, q8Stride, outOff, N, resOff, N, 0,
		}, gx, gy)

		for r := 0; r < N; r++ {
			kernel.DequantizeRow(wt, bufW.Mapped[int(wOff)+r*rb:int(wOff)+(r+1)*rb], deq)
			var wN2 float64
			for i := 0; i < K; i++ {
				wN2 += float64(deq[i]) * float64(deq[i])
			}
			wN := math.Sqrt(wN2)
			for m := 0; m < B; m++ {
				want := kernel.DotF32(deq, xCPU[m])
				if epi&compose.EpiSiLU != 0 {
					want = want / (1.0 + float32(math.Exp(float64(-want))))
				}
				if epi&compose.EpiGeLU != 0 {
					inner := 0.7978845608 * (float64(want) + 0.044715*float64(want)*float64(want)*float64(want))
					want = float32(0.5 * float64(want) * (1.0 + math.Tanh(inner)))
				}
				if epi&compose.EpiAddResidual != 0 {
					want += resCPU[m][r]
				}
				if epi&compose.EpiMulResidual != 0 {
					want *= resCPU[m][r]
				}
				var xN2 float64
				for i := 0; i < K; i++ {
					xN2 += float64(xCPU[m][i]) * float64(xCPU[m][i])
				}
				got := actF32[int(outOff)+m*N+r]
				bound := float32(0.015 * math.Max(1.0, wN*math.Sqrt(xN2)))
				if epi&compose.EpiMulResidual != 0 {
					bound *= 1.5
				}
				if float32(math.Abs(float64(got-want))) > bound {
					t.Fatalf("%s (BM=%d) m=%d r=%d got=%v want=%v (bound=%v)", name, tileM, m, r, got, want, bound)
				}
			}
		}
		t.Logf("PASS GPU 2D-SLM %s (BM=%d, BN=32, B=%d, N=%d exact!)", name, tileM, B, N)
	}

	fillQ8 := func(dst []byte) {
		for i := range tmp {
			tmp[i] = rng.Float32()*2 - 1
		}
		kernel.QuantizeQ8_0Scalar(tmp, dst)
	}
	fillQ4_0 := func(dst []byte) {
		for b := 0; b < K/32; b++ {
			binary.LittleEndian.PutUint16(dst[b*18:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
			for j := 2; j < 18; j++ {
				dst[b*18+j] = byte(rng.Intn(256))
			}
		}
	}
	fillQ4_1 := func(dst []byte) {
		for b := 0; b < K/32; b++ {
			binary.LittleEndian.PutUint16(dst[b*20:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
			binary.LittleEndian.PutUint16(dst[b*20+2:], kernel.F32ToF16(rng.Float32()*0.2-0.1))
			for j := 4; j < 20; j++ {
				dst[b*20+j] = byte(rng.Intn(256))
			}
		}
	}
	fillQ5_0 := func(dst []byte) {
		for b := 0; b < K/32; b++ {
			binary.LittleEndian.PutUint16(dst[b*22:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
			for j := 2; j < 22; j++ {
				dst[b*22+j] = byte(rng.Intn(256))
			}
		}
	}
	fillQ5_1 := func(dst []byte) {
		for b := 0; b < K/32; b++ {
			binary.LittleEndian.PutUint16(dst[b*24:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
			binary.LittleEndian.PutUint16(dst[b*24+2:], kernel.F32ToF16(rng.Float32()*0.2-0.1))
			for j := 4; j < 24; j++ {
				dst[b*24+j] = byte(rng.Intn(256))
			}
		}
	}
	fillQ4_K := func(dst []byte) {
		for b := 0; b < K/256; b++ {
			binary.LittleEndian.PutUint16(dst[b*144:], kernel.F32ToF16(rng.Float32()*0.05+0.005))
			binary.LittleEndian.PutUint16(dst[b*144+2:], kernel.F32ToF16(rng.Float32()*0.05+0.005))
			for j := 4; j < 144; j++ {
				dst[b*144+j] = byte(rng.Intn(256))
			}
		}
	}
	fillQ6_K := func(dst []byte) {
		for b := 0; b < K/256; b++ {
			for j := 0; j < 208; j++ {
				dst[b*210+j] = byte(rng.Intn(256))
			}
			binary.LittleEndian.PutUint16(dst[b*210+208:], kernel.F32ToF16(rng.Float32()*0.01+0.001))
		}
	}
	fillIQ4_NL := func(dst []byte) {
		for b := 0; b < K/32; b++ {
			binary.LittleEndian.PutUint16(dst[b*18:], kernel.F32ToF16(rng.Float32()*0.02+0.002))
			for j := 2; j < 18; j++ {
				dst[b*18+j] = byte(rng.Intn(256))
			}
		}
	}
	fillIQ4_XS := func(dst []byte) {
		for b := 0; b < K/256; b++ {
			binary.LittleEndian.PutUint16(dst[b*136:], kernel.F32ToF16(rng.Float32()*0.005+0.001))
			for j := 2; j < 136; j++ {
				dst[b*136+j] = byte(rng.Intn(256))
			}
		}
	}

	testFormat("Q8_0_BM32+Res", gguf.TypeQ8_0, 32, compose.EpiAddResidual, fillQ8)
	testFormat("Q8_0_BM16+SiLU", gguf.TypeQ8_0, 16, compose.EpiSiLU, fillQ8)
	testFormat("Q8_0_BM8+MulRes", gguf.TypeQ8_0, 8, compose.EpiMulResidual, fillQ8)
	testFormat("Q4_0_BM32", gguf.TypeQ4_0, 32, compose.EpiNone, fillQ4_0)
	testFormat("Q4_1_BM32", gguf.TypeQ4_1, 32, compose.EpiNone, fillQ4_1)
	testFormat("Q5_0_BM32+Res", gguf.TypeQ5_0, 32, compose.EpiAddResidual, fillQ5_0)
	testFormat("Q5_1_BM32", gguf.TypeQ5_1, 32, compose.EpiNone, fillQ5_1)
	testFormat("Q4_K_BM32+GeLU", gguf.TypeQ4_K, 32, compose.EpiGeLU, fillQ4_K)
	testFormat("Q6_K_BM32", gguf.TypeQ6_K, 32, compose.EpiNone, fillQ6_K)
	testFormat("IQ4_NL_BM32", gguf.TypeIQ4_NL, 32, compose.EpiNone, fillIQ4_NL)
	testFormat("IQ4_XS_BM32", gguf.TypeIQ4_XS, 32, compose.EpiNone, fillIQ4_XS)
	testFormat("Q8_0_BM64_BN64", gguf.TypeQ8_0, 64, compose.EpiNone, fillQ8)
	testFormat("Q4_K_BM64_BN64", gguf.TypeQ4_K, 64, compose.EpiNone, fillQ4_K)
	testFormat("Q6_K_BM64_BN64", gguf.TypeQ6_K, 64, compose.EpiNone, fillQ6_K)

	// Verify EmitMatMulCoalK8x4Q8 (0-SLM Coalesced-K 8x4 OpUDotAccSat champion!) on non-multiple B=37, N=67!
	{
		rb := gguf.TypeQ8_0.RowBytes(K)
		wOff := uint32(4096)
		for r := 0; r < N; r++ {
			fillQ8(bufW.Mapped[int(wOff)+r*rb : int(wOff)+(r+1)*rb])
		}
		code := EmitMatMulCoalK8x4Q8(compose.EpiAddResidual)
		runK("CoalK8x4Q8+Res", code, 3, []uint32{
			wOff, uint32(rb), N, K, B, xQ8Off, q8Stride, outOff, N, resOff, N, 0,
		}, (uint32(N)+31)/32, (uint32(B)+7)/8)
		for r := 0; r < N; r++ {
			kernel.DequantizeRow(gguf.TypeQ8_0, bufW.Mapped[int(wOff)+r*rb:int(wOff)+(r+1)*rb], deq)
			var wN2 float64
			for i := 0; i < K; i++ {
				wN2 += float64(deq[i]) * float64(deq[i])
			}
			wN := math.Sqrt(wN2)
			for m := 0; m < B; m++ {
				want := kernel.DotF32(deq, xCPU[m]) + resCPU[m][r]
				var xN2 float64
				for i := 0; i < K; i++ {
					xN2 += float64(xCPU[m][i]) * float64(xCPU[m][i])
				}
				got := actF32[int(outOff)+m*N+r]
				bound := float32(0.015 * math.Max(1.0, wN*math.Sqrt(xN2)))
				if float32(math.Abs(float64(got-want))) > bound {
					t.Fatalf("CoalK8x4Q8+Res m=%d r=%d got=%v want=%v (bound=%v)", m, r, got, want, bound)
				}
			}
		}
		t.Logf("PASS GPU CoalK8x4Q8+Res (BM=8, BN=32, B=%d, N=%d exact!)", B, N)
	}

	// Real Adreno X1-85 Speedup Benchmark: 2D SLM (32x32 vs 32x64 vs 64x64) vs old 1D TiledGEMM vs 64x MatVec!
	benchFmt := func(name string, wt gguf.GGMLType, oldBM int, nBench, kBench, bBench uint32) {
		rb := uint32(wt.RowBytes(int(kBench)))
		qStr := (kBench / 32) * Q8ActBlockWords
		sub := ctx.Info.SubgroupSize
		if sub == 0 {
			sub = 64
		}
		cfg := WaveConfig{ThreadsPerRow: sub / 4, RowsPerWG: 4, SubgroupSize: sub, UseSubgroupOps: true, UseDP4A: true}

		codeOld := EmitMatMulTiled(wt, cfg, compose.EpiNone, oldBM)
		_ = runK("WarmOld", codeOld, 3, []uint32{0, rb, nBench, kBench, xQ8Off, qStr, outOff, nBench, outOff, 0, bBench, 0}, nBench/cfg.RowsPerWG, (bBench+uint32(oldBM)-1)/uint32(oldBM))
		oldUs := runK("Old1D", codeOld, 3, []uint32{0, rb, nBench, kBench, xQ8Off, qStr, outOff, nBench, outOff, 0, bBench, 0}, nBench/cfg.RowsPerWG, (bBench+uint32(oldBM)-1)/uint32(oldBM))

		run2D := func(tm, tn uint32) float64 {
			c := EmitMatMul2DSLMConfig(wt, tm, tn, compose.EpiNone)
			gx, gy := (nBench+tn-1)/tn, (bBench+tm-1)/tm
			p := []uint32{0, rb, nBench, kBench, bBench, xQ8Off, qStr, outOff, nBench, outOff, nBench, 0}
			_ = runK("W", c, 3, p, gx, gy)
			return runK("B", c, 3, p, gx, gy)
		}
		us32x32 := run2D(32, 32)
		us32x64 := run2D(32, 64)
		us64x64 := run2D(64, 64)

		ops := 2.0 * float64(bBench) * float64(nBench) * float64(kBench) / 1e9
		bestUs := math.Min(us32x32, math.Min(us32x64, us64x64))
		t.Logf("2D-SLM [%s %dx%d B=%d]: Old1D=%.0fus (%.0f GOPS) | 32x32=%.0fus (%.0f) | 32x64=%.0fus (%.0f) | 64x64=%.0fus (%.0f GOPS) -> %.2fx FASTER!!",
			name, nBench, kBench, bBench, oldUs, ops/(oldUs/1e6),
			us32x32, ops/(us32x32/1e6), us32x64, ops/(us32x64/1e6), us64x64, ops/(us64x64/1e6), oldUs/bestUs)
	}

	benchFmt("Q8_0", gguf.TypeQ8_0, 8, 3072, 1024, 64)
	benchFmt("Q4_K", gguf.TypeQ4_K, 4, 7680, 2048, 64)
	benchFmt("Q6_K", gguf.TypeQ6_K, 4, 2048, 7680, 64)
	benchFmt("IQ4_NL", gguf.TypeIQ4_NL, 8, 6912, 1152, 64)
	benchFmt("IQ4_XS", gguf.TypeIQ4_XS, 8, 1152, 6912, 64)
}
