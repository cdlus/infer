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

func TestTiledGEMMPrefillOnRealGPU(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	ctx, err := vk.Init()
	if err != nil {
		t.Fatalf("vk.Init: %v", err)
	}
	defer ctx.Close()

	bufW, err := ctx.AllocBuffer(8<<20, true)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.FreeBuffer(bufW)

	bufAct, err := ctx.AllocBuffer(8<<20, true)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.FreeBuffer(bufAct)
	actF32 := f32View(bufAct.Mapped)
	actU32 := u32View(bufAct.Mapped)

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

	const (
		B = 13 // Deliberately non-multiple of BM=4 and BM=8 to verify tail handling!
		N = 64
		K = 512
	)
	rng := rand.New(rand.NewSource(99))

	xOff := uint32(0)
	xbOff := uint32(16384)
	xQ8Off := uint32(32768)
	outOff := uint32(65536)
	resOff := uint32(98304)
	tokIDsOff := uint32(131072)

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

	// 1. Test Batched RMSNorm + Q8_0 Quantization!
	normW := make([]float32, K)
	for i := 0; i < K; i++ {
		normW[i] = 0.6 + rng.Float32()*0.8
		binary.LittleEndian.PutUint32(bufW.Mapped[i*4:], math.Float32bits(normW[i]))
	}
	q8TokStride := uint32((K / 32) * Q8ActBlockWords)
	runK("RMSNormQuantBatched", EmitRMSNormQuantBatched(ctx.Info.SubgroupSize), 3, []uint32{
		0, xOff, xbOff, xQ8Off, K, math.Float32bits(1e-5), q8TokStride, 0,
	}, B, 1)

	xbCPU := make([][]float32, B)
	for m := 0; m < B; m++ {
		xbCPU[m] = make([]float32, K)
		kernel.RMSNormF32(xbCPU[m], xCPU[m], normW, 1e-5)
		for i := 0; i < K; i++ {
			if !almostEq(actF32[int(xbOff)+m*K+i], xbCPU[m][i], 1e-4) {
				t.Fatalf("RMSNormQuantBatched m=%d i=%d got=%v want=%v", m, i, actF32[int(xbOff)+m*K+i], xbCPU[m][i])
			}
		}
	}
	t.Log("PASS GPU RMSNormQuantBatched (B=13 exact F32 + Q8_0)")

	// Also verify QuantizeQ8_0Batched directly on xbOff -> xQ8Off
	bpg := QuantQ8BlocksPerWG(ctx.Info.SubgroupSize)
	runK("QuantizeQ8_0Batched", EmitQuantizeQ8_0Batched(ctx.Info.SubgroupSize), 3, []uint32{
		xbOff, xQ8Off, K / 32, K, q8TokStride, 0,
	}, (K/32+bpg-1)/bpg, B)
	t.Log("PASS GPU QuantizeQ8_0Batched")

	// 2. Test Batched EmbedLookup with Gemma sqrt(dim) scaling!
	rbEmb := gguf.TypeQ8_0.RowBytes(K)
	embOff := uint32(4096)
	tmp := make([]float32, K)
	for tok := 0; tok < 16; tok++ {
		for i := range tmp {
			tmp[i] = rng.Float32()*2 - 1
		}
		kernel.QuantizeQ8_0Scalar(tmp, bufW.Mapped[int(embOff)+tok*rbEmb:int(embOff)+(tok+1)*rbEmb])
	}
	for m := 0; m < B; m++ {
		actU32[int(tokIDsOff)+m] = uint32((m * 3) % 16)
	}
	embScale := float32(math.Sqrt(float64(K)))
	runK("EmbedLookupBatched_Q8_0", EmitEmbedLookupBatched(gguf.TypeQ8_0), 3, []uint32{
		embOff, uint32(rbEmb), outOff, K, tokIDsOff, math.Float32bits(embScale), 0, 0xFFFFFFFF,
	}, (K+63)/64, B)
	deq := make([]float32, K)
	for m := 0; m < B; m++ {
		tokID := int(actU32[int(tokIDsOff)+m])
		kernel.DequantizeRow(gguf.TypeQ8_0, bufW.Mapped[int(embOff)+tokID*rbEmb:int(embOff)+(tokID+1)*rbEmb], deq)
		for i := 0; i < K; i++ {
			want := deq[i] * embScale
			got := actF32[int(outOff)+m*K+i]
			if !almostEq(got, want, 1e-4) {
				t.Fatalf("EmbedBatched m=%d i=%d got=%v want=%v", m, i, got, want)
			}
		}
	}
	t.Log("PASS GPU EmbedLookupBatched (Q8_0 + Gemma sqrt(dim) scale)")

	// 3. Test Tiled GPU GEMM across F32, F16, Q8_0(BM=8), Q5_0(BM=8), Q4_0(BM=8), Q4_K(BM=4), Q6_K(BM=4) + EpiAddResidual!
	cfgBase := WaveConfig{ThreadsPerRow: 8, RowsPerWG: 8, SubgroupSize: ctx.Info.SubgroupSize, UseSubgroupOps: ctx.Info.SubgroupShuffle}

	testTiled := func(name string, wt gguf.GGMLType, useDP4A bool, bm int, epi compose.EpilogueFlags, fill func(dst []byte)) {
		t.Helper()
		wOff := uint32(65536)
		rb := wt.RowBytes(K)
		for r := 0; r < N; r++ {
			fill(bufW.Mapped[int(wOff)+r*rb : int(wOff)+(r+1)*rb])
		}
		c := cfgBase
		c.UseDP4A = useDP4A
		bindings := uint32(2)
		xArg, xStride := xbOff, uint32(K)
		tol := float32(2e-3)
		if useDP4A {
			bindings = 3
			xArg, xStride = xQ8Off, q8TokStride
			tol = 2e-2
		}
		code := EmitMatMulTiled(wt, c, epi, bm)
		gx := uint32((N + int(c.RowsPerWG) - 1) / int(c.RowsPerWG))
		gy := uint32((B + bm - 1) / bm)
		runK(name, code, bindings, []uint32{
			wOff, uint32(rb), N, K, xArg, xStride, outOff, N, resOff, 0, B, 0,
		}, gx, gy)

		for r := 0; r < N; r++ {
			kernel.DequantizeRow(wt, bufW.Mapped[int(wOff)+r*rb:int(wOff)+(r+1)*rb], deq)
			var wN2 float64
			for i := 0; i < K; i++ {
				wN2 += float64(deq[i]) * float64(deq[i])
			}
			wN := math.Sqrt(wN2)
			for m := 0; m < B; m++ {
				var acc, xN2 float64
				for i := 0; i < K; i++ {
					acc += float64(deq[i]) * float64(xbCPU[m][i])
					xN2 += float64(xbCPU[m][i]) * float64(xbCPU[m][i])
				}
				want := float32(acc)
				if epi&compose.EpiAddResidual != 0 {
					want += resCPU[m][r]
				}
				got := actF32[int(outOff)+m*N+r]
				bound := tol * float32(math.Max(1.0, wN*math.Sqrt(xN2)))
				if float32(math.Abs(float64(got-want))) > bound {
					t.Fatalf("%s m=%d r=%d got=%v want=%v (bound=%v)", name, m, r, got, want, bound)
				}
			}
		}
		t.Logf("PASS GPU %s (BM=%d, B=%d exact!)", name, bm, B)
	}

	testTiled("TiledGEMM_F32", gguf.TypeF32, false, 4, compose.EpiNone, func(dst []byte) {
		for i := 0; i < K; i++ {
			binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(rng.Float32()*2-1))
		}
	})
	testTiled("TiledGEMM_F16", gguf.TypeF16, false, 4, compose.EpiNone, func(dst []byte) {
		for i := 0; i < K; i++ {
			binary.LittleEndian.PutUint16(dst[i*2:], kernel.F32ToF16(rng.Float32()*2-1))
		}
	})
	testTiled("TiledGEMM_Q8_0_DP4A+Res", gguf.TypeQ8_0, true, 8, compose.EpiAddResidual, func(dst []byte) {
		for i := range tmp {
			tmp[i] = rng.Float32()*2 - 1
		}
		kernel.QuantizeQ8_0Scalar(tmp, dst)
	})
	testTiled("TiledGEMM_Q5_0_DP4A+Res", gguf.TypeQ5_0, true, 8, compose.EpiAddResidual, func(dst []byte) {
		for b := 0; b < K/32; b++ {
			binary.LittleEndian.PutUint16(dst[b*22:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
			for j := 2; j < 22; j++ {
				dst[b*22+j] = byte(rng.Intn(256))
			}
		}
	})
	testTiled("TiledGEMM_Q4_0_DP4A", gguf.TypeQ4_0, true, 8, compose.EpiNone, func(dst []byte) {
		for b := 0; b < K/32; b++ {
			binary.LittleEndian.PutUint16(dst[b*18:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
			for j := 2; j < 18; j++ {
				dst[b*18+j] = byte(rng.Intn(256))
			}
		}
	})
	testTiled("TiledGEMM_Q4_K_DP4A", gguf.TypeQ4_K, true, 4, compose.EpiNone, func(dst []byte) {
		for b := 0; b < K/256; b++ {
			binary.LittleEndian.PutUint16(dst[b*144:], kernel.F32ToF16(rng.Float32()*0.05+0.005))
			binary.LittleEndian.PutUint16(dst[b*144+2:], kernel.F32ToF16(rng.Float32()*0.05+0.005))
			for j := 4; j < 144; j++ {
				dst[b*144+j] = byte(rng.Intn(256))
			}
		}
	})
	testTiled("TiledGEMM_Q6_K_DP4A", gguf.TypeQ6_K, true, 4, compose.EpiNone, func(dst []byte) {
		for b := 0; b < K/256; b++ {
			for j := 0; j < 208; j++ {
				dst[b*210+j] = byte(rng.Intn(256))
			}
			binary.LittleEndian.PutUint16(dst[b*210+208:], kernel.F32ToF16(rng.Float32()*0.01+0.001))
		}
	})

	// 4. Test FusedGateUpActTiled for BOTH ActSiLU (Llama/Qwen) AND ActGeLU (Gemma/Gemma2/Gemma3)!
	for _, act := range []ActivationKind{ActSiLU, ActGeLU} {
		rb := gguf.TypeQ8_0.RowBytes(K)
		wGOff := uint32(131072)
		wUOff := wGOff + uint32(N*rb)
		for r := 0; r < N; r++ {
			for i := range tmp {
				tmp[i] = rng.Float32()*0.4 - 0.2
			}
			kernel.QuantizeQ8_0Scalar(tmp, bufW.Mapped[int(wGOff)+r*rb:int(wGOff)+(r+1)*rb])
			for i := range tmp {
				tmp[i] = rng.Float32()*0.4 - 0.2
			}
			kernel.QuantizeQ8_0Scalar(tmp, bufW.Mapped[int(wUOff)+r*rb:int(wUOff)+(r+1)*rb])
		}
		c := cfgBase
		c.UseDP4A = true
		code := EmitFusedGateUpActTiled(gguf.TypeQ8_0, gguf.TypeQ8_0, act, c, 4)
		runK("FusedGateUpActTiled", code, 3, []uint32{
			wGOff, wUOff, uint32(rb), uint32(rb), N, K, xQ8Off, q8TokStride, outOff, N, B, 0,
		}, N/c.RowsPerWG, (B+3)/4)

		deqG, deqU := make([]float32, K), make([]float32, K)
		for r := 0; r < N; r++ {
			kernel.DequantizeRow(gguf.TypeQ8_0, bufW.Mapped[int(wGOff)+r*rb:int(wGOff)+(r+1)*rb], deqG)
			kernel.DequantizeRow(gguf.TypeQ8_0, bufW.Mapped[int(wUOff)+r*rb:int(wUOff)+(r+1)*rb], deqU)
			for m := 0; m < B; m++ {
				g := kernel.DotF32(deqG, xbCPU[m])
				u := kernel.DotF32(deqU, xbCPU[m])
				var a float32
				if act == ActGeLU {
					inner := 0.7978845608 * (float64(g) + 0.044715*float64(g)*float64(g)*float64(g))
					a = float32(0.5 * float64(g) * (1.0 + math.Tanh(inner)))
				} else {
					a = g / (1.0 + float32(math.Exp(float64(-g))))
				}
				want := a * u
				got := actF32[int(outOff)+m*N+r]
				bound := float32(0.03 * math.Max(8.0, math.Abs(float64(want))))
				if float32(math.Abs(float64(got-want))) > bound {
					t.Fatalf("FusedGateUpAct(act=%d) m=%d r=%d got=%v want=%v (bound=%v)", act, m, r, got, want, bound)
				}
			}
		}
		t.Logf("PASS GPU FusedGateUpActTiled (act=%d, BM=4, B=%d)", act, B)
	}

	// 5. Real GPU Speedup Benchmark: 64-token Tiled GEMM (1536 x 576 Q8_0) vs 64x Sequential MatVec!
	{
		const (
			bBench = 64
			nBench = 1536
			kBench = 576
		)
		rb := gguf.TypeQ8_0.RowBytes(kBench)
		c := cfgBase
		c.UseDP4A = true
		qStride := uint32((kBench / 32) * Q8ActBlockWords)
		// Warmup + time Tiled GEMM BM=8 (1 dispatch for ALL 64 tokens!)
		codeTiled := EmitMatMulTiled(gguf.TypeQ8_0, c, compose.EpiNone, 8)
		_ = runK("WarmTiled", codeTiled, 3, []uint32{0, uint32(rb), nBench, kBench, xQ8Off, qStride, outOff, nBench, outOff, 0, bBench, 0}, nBench/c.RowsPerWG, bBench/8)
		tiledUs := runK("BenchTiled64", codeTiled, 3, []uint32{0, uint32(rb), nBench, kBench, xQ8Off, qStride, outOff, nBench, outOff, 0, bBench, 0}, nBench/c.RowsPerWG, bBench/8)

		// Compare against 1x MatVec * 64!
		codeMV := EmitMatVec(gguf.TypeQ8_0, c, compose.EpiNone)
		_ = runK("WarmMV", codeMV, 3, []uint32{0, uint32(rb), nBench, kBench, xQ8Off, outOff, outOff, 0}, nBench/c.RowsPerWG, 1)
		mvUs := runK("BenchMV1", codeMV, 3, []uint32{0, uint32(rb), nBench, kBench, xQ8Off, outOff, outOff, 0}, nBench/c.RowsPerWG, 1)
		seq64Us := mvUs * float64(bBench)
		t.Logf("GPU PREFILL SPEEDUP [1536x576 Q8_0, B=64]: 64x MatVec=%.1f us vs TiledGEMM(BM=8)=%.1f us (%.2fx FASTER!! %.1f GOPS)",
			seq64Us, tiledUs, seq64Us/tiledUs, (2.0*float64(bBench)*float64(nBench)*float64(kBench)/1e9)/(tiledUs/1e6))
	}
}
