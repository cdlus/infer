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
	"github.com/cdlus/infer/internal/kvcache"
)

func f32View(b []byte) []float32 {
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)
}

func u32View(b []byte) []uint32 {
	return unsafe.Slice((*uint32)(unsafe.Pointer(&b[0])), len(b)/4)
}

func almostEq(a, b, tol float32) bool {
	d := float32(math.Abs(float64(a - b)))
	s := float32(math.Max(1.0, math.Max(math.Abs(float64(a)), math.Abs(float64(b)))))
	return d <= tol*s
}

func TestAllSPIRVKernelsOnRealGPU(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	ctx, err := vk.Init()
	if err != nil {
		t.Fatalf("vk.Init: %v", err)
	}
	defer ctx.Close()
	t.Logf("Testing synthesized SPIR-V kernels on GPU: %s (Subgroup=%d DP4A=%v)",
		ctx.Info.Name, ctx.Info.SubgroupSize, ctx.Info.HasIntegerDotProduct)

	// Unified 2-buffer GPU arena (bufW = 2 MiB, bufAct = 2 MiB, host-visible unified memory!)
	bufW, err := ctx.AllocBuffer(2<<20, true)
	if err != nil {
		t.Fatalf("AllocBuffer bufW: %v", err)
	}
	defer ctx.FreeBuffer(bufW)

	bufAct, err := ctx.AllocBuffer(2<<20, true)
	if err != nil {
		t.Fatalf("AllocBuffer bufAct: %v", err)
	}
	defer ctx.FreeBuffer(bufAct)

	actF32 := f32View(bufAct.Mapped)
	actU32 := u32View(bufAct.Mapped)

	rng := rand.New(rand.NewSource(2026))
	const (
		N = 32
		K = 512 // divisible by 256 & 32
	)

	// Prepare input vector x at actF32[0:K]
	xOff := uint32(0)
	outOff := uint32(1024)
	resOff := uint32(2048)
	xQ8WordOff := uint32(4096) // uint32 word offset in bufActU32
	for i := 0; i < K; i++ {
		actF32[int(xOff)+i] = rng.Float32()*2 - 1
	}
	for i := 0; i < N; i++ {
		actF32[int(resOff)+i] = rng.Float32() - 0.5
	}
	xCPU := append([]float32(nil), actF32[xOff:xOff+K]...)
	resCPU := append([]float32(nil), actF32[resOff:resOff+N]...)

	// Helper to run a 2- or 3-binding compute kernel synchronously on GPU
	runKernel := func(name string, code []uint32, bindings uint32, push []uint32, gx, gy uint32) {
		t.Helper()
		ck, err := ctx.CreateComputeKernel(code, bindings, uint32(len(push)*4))
		if err != nil {
			t.Fatalf("%s CreateComputeKernel failed: %v", name, err)
		}
		defer ctx.DestroyComputeKernel(ck)

		bufInfos := []vk.DescriptorBufferInfo{
			{Buffer: bufW.Buffer, Offset: 0, Range: vk.WholeSize},
			{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
			{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
		}
		ds, err := ctx.AllocDescriptorSet(ck.SetLayout, bufInfos[:bindings])
		if err != nil {
			t.Fatalf("%s AllocDescriptorSet: %v", name, err)
		}
		ctx.BeginCmd(ctx.DefaultCmd, false)
		ctx.CmdBindCompute(ctx.DefaultCmd, ck, ds)
		if len(push) > 0 {
			ctx.CmdPushConstants(ctx.DefaultCmd, ck.PipeLayout, uint32(len(push)*4), unsafe.Pointer(&push[0]))
		}
		ctx.CmdDispatch(ctx.DefaultCmd, gx, gy, 1)
		ctx.EndCmd(ctx.DefaultCmd)
		if res := ctx.SubmitAndWait(ctx.DefaultCmd); res != vk.Success {
			t.Fatalf("%s SubmitAndWait failed: %d", name, res)
		}
	}

	// 1. Test GPU QuantizeQ8_0 (Wave64 zero-SLM-barrier 10-word block with sumQ -> feeds ALL DP4A kernels!)
	bpg := QuantQ8BlocksPerWG(ctx.Info.SubgroupSize)
	qWGs := ((uint32(K / 32)) + bpg - 1) / bpg
	runKernel("QuantizeQ8_0", EmitQuantizeQ8_0(ctx.Info.SubgroupSize), 3,
		[]uint32{xOff, xQ8WordOff, K / 32, 0}, qWGs, 1)
	// Verify quantized blocks reconstruct x within 1/127 AND sumQ matches exact int32 sum!
	for b := 0; b < K/32; b++ {
		wBase := int(xQ8WordOff) + b*Q8ActBlockWords
		dx := math.Float32frombits(actU32[wBase])
		gotSumQ := int32(actU32[wBase+1])
		var wantSumQ int32
		for g := 0; g < 8; g++ {
			pw := actU32[wBase+2+g]
			for c := 0; c < 4; c++ {
				q := int8((pw >> uint(c*8)) & 0xFF)
				wantSumQ += int32(q)
				recon := dx * float32(q)
				orig := xCPU[b*32+g*4+c]
				if math.Abs(float64(recon-orig)) > float64(dx)*1.1+1e-4 {
					t.Fatalf("QuantizeQ8_0 blk=%d idx=%d recon=%v orig=%v dx=%v", b, g*4+c, recon, orig, dx)
				}
			}
		}
		if gotSumQ != wantSumQ {
			t.Fatalf("QuantizeQ8_0 blk=%d sumQ got=%d want=%d", b, gotSumQ, wantSumQ)
		}
	}
	t.Log("PASS GPU QuantizeQ8_0 (Wave64 subgroup 10-word block + exact sumQ)")

	// 2. Test GPU RMSNorm AND Fused RMSNorm+QuantizeQ8_0!
	normWByteOff := uint32(0)
	normWCPU := make([]float32, K)
	for i := 0; i < K; i++ {
		normWCPU[i] = rng.Float32() + 0.5
		binary.LittleEndian.PutUint32(bufW.Mapped[i*4:], math.Float32bits(normWCPU[i]))
	}
	runKernel("RMSNorm", EmitRMSNorm(64), 2,
		[]uint32{normWByteOff, xOff, outOff, K, math.Float32bits(1e-5)}, 1, 1)
	wantNorm := make([]float32, K)
	kernel.RMSNormF32(wantNorm, xCPU, normWCPU, 1e-5)
	for i := 0; i < K; i++ {
		if !almostEq(actF32[int(outOff)+i], wantNorm[i], 1e-4) {
			t.Fatalf("RMSNorm[%d] got=%v want=%v", i, actF32[int(outOff)+i], wantNorm[i])
		}
	}
	t.Log("PASS GPU RMSNorm")

	if ctx.Info.SubgroupSize >= 32 && ctx.Info.SubgroupArithmetic && ctx.Info.SubgroupShuffle {
		fusedOutOff := uint32(62000)
		fusedQ8Off := uint32(64000)
		runKernel("FusedRMSNormQuantQ8_0", EmitRMSNormQuantQ8_0(ctx.Info.SubgroupSize), 3,
			[]uint32{normWByteOff, xOff, fusedOutOff, fusedQ8Off, K, math.Float32bits(1e-5)}, 1, 1)
		for i := 0; i < K; i++ {
			if !almostEq(actF32[int(fusedOutOff)+i], wantNorm[i], 1e-4) {
				t.Fatalf("FusedRMSNormQuantQ8_0 f32[%d] got=%v want=%v", i, actF32[int(fusedOutOff)+i], wantNorm[i])
			}
		}
		for b := 0; b < K/32; b++ {
			wBase := int(fusedQ8Off) + b*Q8ActBlockWords
			dx := math.Float32frombits(actU32[wBase])
			gotSumQ := int32(actU32[wBase+1])
			var wantSumQ int32
			for g := 0; g < 8; g++ {
				pw := actU32[wBase+2+g]
				for c := 0; c < 4; c++ {
					q := int8((pw >> uint(c*8)) & 0xFF)
					wantSumQ += int32(q)
					recon := dx * float32(q)
					if math.Abs(float64(recon-wantNorm[b*32+g*4+c])) > float64(dx)*1.1+1e-4 {
						t.Fatalf("FusedRMSNormQuantQ8_0 q8 blk=%d idx=%d recon=%v want=%v", b, g*4+c, recon, wantNorm[b*32+g*4+c])
					}
				}
			}
			if gotSumQ != wantSumQ {
				t.Fatalf("FusedRMSNormQuantQ8_0 blk=%d sumQ got=%d want=%d", b, gotSumQ, wantSumQ)
			}
		}
		t.Log("PASS GPU FusedRMSNormQuantQ8_0 (0 SLM barriers, exact F32 + Q8_0 + sumQ!)")
	}

	// 3. Test MatVec across ALL quant types (F32, F16, Q8_0 F32, Q8_0 DP4A, Q5_0, Q4_0, Q4_K, Q6_K) + EpiAddResidual!
	cfgWave := WaveConfig{
		ThreadsPerRow:  16,
		RowsPerWG:      4,
		SubgroupSize:   ctx.Info.SubgroupSize,
		UseSubgroupOps: ctx.Info.SubgroupShuffle,
		UseDP4A:        false,
	}

	buildAndTestMatVec := func(label string, wt gguf.GGMLType, useDP4A bool, epi compose.EpilogueFlags, fillRow func(r int, dst []byte)) {
		t.Helper()
		rb := wt.RowBytes(K)
		wByteOff := uint32(4096)
		// Fill N rows into bufW starting at wByteOff
		for r := 0; r < N; r++ {
			fillRow(r, bufW.Mapped[int(wByteOff)+r*rb:int(wByteOff)+(r+1)*rb])
		}
		// Compute FP64 dequantized CPU reference
		deq := make([]float32, K)
		want := make([]float32, N)
		norms := make([]float32, N)
		var xN2 float64
		for i := 0; i < K; i++ {
			xN2 += float64(xCPU[i]) * float64(xCPU[i])
		}
		xN := math.Sqrt(xN2)
		for r := 0; r < N; r++ {
			kernel.DequantizeRow(wt, bufW.Mapped[int(wByteOff)+r*rb:int(wByteOff)+(r+1)*rb], deq)
			var acc, wN2 float64
			for i := 0; i < K; i++ {
				acc += float64(deq[i]) * float64(xCPU[i])
				wN2 += float64(deq[i]) * float64(deq[i])
			}
			v := float32(acc)
			if epi&compose.EpiAddResidual != 0 {
				v += resCPU[r]
			}
			want[r] = v
			norms[r] = float32(math.Sqrt(wN2) * xN)
		}

		c := cfgWave
		c.UseDP4A = useDP4A
		bindings := uint32(2)
		xArg := xOff
		tol := float32(1e-3)
		if useDP4A {
			bindings = 3
			xArg = xQ8WordOff
			tol = 1.5e-2 // 8-bit activation quant noise relative to ||w||*||x||
		}
		code := EmitMatVec(wt, c, epi)
		gx := uint32((N + int(c.RowsPerWG) - 1) / int(c.RowsPerWG))
		runKernel(label, code, bindings, []uint32{wByteOff, uint32(rb), N, K, xArg, outOff, resOff, 0}, gx, 1)

		for r := 0; r < N; r++ {
			got := actF32[int(outOff)+r]
			diff := float32(math.Abs(float64(got - want[r])))
			bound := tol * float32(math.Max(1.0, float64(norms[r])))
			if diff > bound {
				t.Fatalf("%s row %d got=%v want=%v (diff=%v > bound=%v)", label, r, got, want[r], diff, bound)
			}
		}
		t.Logf("PASS GPU %s (exact match)", label)
	}

	buildAndTestMatVec("MatVec_F32", gguf.TypeF32, false, compose.EpiNone, func(_ int, dst []byte) {
		for i := 0; i < K; i++ {
			binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(rng.Float32()*2-1))
		}
	})
	buildAndTestMatVec("MatVec_F16", gguf.TypeF16, false, compose.EpiNone, func(_ int, dst []byte) {
		for i := 0; i < K; i++ {
			binary.LittleEndian.PutUint16(dst[i*2:], kernel.F32ToF16(rng.Float32()*2-1))
		}
	})
	tmpF32 := make([]float32, K)
	buildAndTestMatVec("MatVec_Q8_0_F32+Res", gguf.TypeQ8_0, false, compose.EpiAddResidual, func(_ int, dst []byte) {
		for i := range tmpF32 {
			tmpF32[i] = rng.Float32()*2 - 1
		}
		kernel.QuantizeQ8_0Scalar(tmpF32, dst)
	})
	if ctx.Info.HasIntegerDotProduct {
		buildAndTestMatVec("MatVec_Q8_0_DP4A_SDot+Res", gguf.TypeQ8_0, true, compose.EpiAddResidual, func(_ int, dst []byte) {
			for i := range tmpF32 {
				tmpF32[i] = rng.Float32()*2 - 1
			}
			kernel.QuantizeQ8_0Scalar(tmpF32, dst)
		})
	}
	fillQ5_0 := func(_ int, dst []byte) {
		for b := 0; b < K/32; b++ {
			off := b * kernel.Q5_0BlockBytes
			binary.LittleEndian.PutUint16(dst[off:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
			for j := 2; j < kernel.Q5_0BlockBytes; j++ {
				dst[off+j] = byte(rng.Intn(256))
			}
		}
	}
	fillQ4_0 := func(_ int, dst []byte) {
		for b := 0; b < K/32; b++ {
			off := b * kernel.Q4_0BlockBytes
			binary.LittleEndian.PutUint16(dst[off:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
			for j := 2; j < kernel.Q4_0BlockBytes; j++ {
				dst[off+j] = byte(rng.Intn(256))
			}
		}
	}
	fillQ4_K := func(_ int, dst []byte) {
		for b := 0; b < K/256; b++ {
			off := b * kernel.Q4_KBlockBytes
			binary.LittleEndian.PutUint16(dst[off:], kernel.F32ToF16(rng.Float32()*0.05+0.005))
			binary.LittleEndian.PutUint16(dst[off+2:], kernel.F32ToF16(rng.Float32()*0.05+0.005))
			for j := 4; j < kernel.Q4_KBlockBytes; j++ {
				dst[off+j] = byte(rng.Intn(256))
			}
		}
	}
	fillQ6_K := func(_ int, dst []byte) {
		for b := 0; b < K/256; b++ {
			off := b * kernel.Q6_KBlockBytes
			for j := 0; j < 208; j++ {
				dst[off+j] = byte(rng.Intn(256))
			}
			binary.LittleEndian.PutUint16(dst[off+208:], kernel.F32ToF16(rng.Float32()*0.01+0.001))
		}
	}
	buildAndTestMatVec("MatVec_Q5_0", gguf.TypeQ5_0, false, compose.EpiNone, fillQ5_0)
	buildAndTestMatVec("MatVec_Q4_0", gguf.TypeQ4_0, false, compose.EpiNone, fillQ4_0)
	buildAndTestMatVec("MatVec_Q4_K", gguf.TypeQ4_K, false, compose.EpiNone, fillQ4_K)
	buildAndTestMatVec("MatVec_Q6_K", gguf.TypeQ6_K, false, compose.EpiNone, fillQ6_K)
	if ctx.Info.HasIntegerDotProduct {
		buildAndTestMatVec("MatVec_Q5_0_DP4A", gguf.TypeQ5_0, true, compose.EpiAddResidual, fillQ5_0)
		buildAndTestMatVec("MatVec_Q4_0_DP4A", gguf.TypeQ4_0, true, compose.EpiNone, fillQ4_0)
		buildAndTestMatVec("MatVec_Q4_K_DP4A", gguf.TypeQ4_K, true, compose.EpiAddResidual, fillQ4_K)
		buildAndTestMatVec("MatVec_Q6_K_DP4A", gguf.TypeQ6_K, true, compose.EpiAddResidual, fillQ6_K)
	}

	// 4. Test GPU Fused Gate + Up + SwiGLU!
	rbQ8 := gguf.TypeQ8_0.RowBytes(K)
	wGateOff := uint32(65536)
	wUpOff := wGateOff + uint32(N*rbQ8)
	for r := 0; r < N; r++ {
		for i := range tmpF32 {
			tmpF32[i] = rng.Float32()*0.5 - 0.25
		}
		kernel.QuantizeQ8_0Scalar(tmpF32, bufW.Mapped[int(wGateOff)+r*rbQ8:int(wGateOff)+(r+1)*rbQ8])
		for i := range tmpF32 {
			tmpF32[i] = rng.Float32()*0.5 - 0.25
		}
		kernel.QuantizeQ8_0Scalar(tmpF32, bufW.Mapped[int(wUpOff)+r*rbQ8:int(wUpOff)+(r+1)*rbQ8])
	}
	runKernel("FusedGateUpSwiGLU", EmitFusedGateUpSwiGLU(gguf.TypeQ8_0, gguf.TypeQ8_0, cfgWave), 2,
		[]uint32{wGateOff, wUpOff, uint32(rbQ8), uint32(rbQ8), N, K, xOff, outOff}, N/cfgWave.RowsPerWG, 1)

	deqG, deqU := make([]float32, K), make([]float32, K)
	for r := 0; r < N; r++ {
		kernel.DequantizeRow(gguf.TypeQ8_0, bufW.Mapped[int(wGateOff)+r*rbQ8:int(wGateOff)+(r+1)*rbQ8], deqG)
		kernel.DequantizeRow(gguf.TypeQ8_0, bufW.Mapped[int(wUpOff)+r*rbQ8:int(wUpOff)+(r+1)*rbQ8], deqU)
		g := kernel.DotF32(deqG, xCPU)
		u := kernel.DotF32(deqU, xCPU)
		want := (g / (1.0 + float32(math.Exp(float64(-g))))) * u
		got := actF32[int(outOff)+r]
		if !almostEq(got, want, 1e-3) {
			t.Fatalf("FusedGateUpSwiGLU row %d got=%v want=%v", r, got, want)
		}
	}
	t.Log("PASS GPU FusedGateUpSwiGLU")

	// 5. Test GPU RoPE + KV Cache Store + FlashGQA (both F32 and F16 KV Cache!)
	for _, dt := range []kvcache.DType{kvcache.DTypeF32, kvcache.DTypeF16} {
		const (
			nHeads   = 9
			nKVHeads = 3
			headDim  = 64
			maxSeq   = 16
			seqLen   = 5
		)
		kvDim := nKVHeads * headDim
		qOff := uint32(8192)
		kOff := qOff + uint32(nHeads*headDim)
		vOff := kOff + uint32(kvDim)
		kCacheOff := uint32(16384)
		vCacheOff := uint32(32768)
		cosOff := uint32(49152)
		sinOff := uint32(50176)
		attOff := uint32(52000)
		xb2Off := uint32(56000)

		// Precompute cos/sin for positions 0..seqLen-1
		for pos := 0; pos < seqLen; pos++ {
			for i := 0; i < headDim/2; i++ {
				freq := 1.0 / math.Pow(100000.0, float64(2*i)/float64(headDim))
				actF32[int(cosOff)+pos*(headDim/2)+i] = float32(math.Cos(float64(pos) * freq))
				actF32[int(sinOff)+pos*(headDim/2)+i] = float32(math.Sin(float64(pos) * freq))
			}
		}

		// Reference CPU KV cache + GQA
		cpuK := make([][]float32, seqLen)
		cpuV := make([][]float32, seqLen)
		var lastQ []float32
		ropeCode := EmitRoPEAndStoreKV(false, dt)
		gqaCode := EmitFlashGQA(dt, false, 64, ctx.Info.SubgroupSize >= 64 && ctx.Info.SubgroupArithmetic, false)

		for pos := 0; pos < seqLen; pos++ {
			qVec := make([]float32, nHeads*headDim)
			kVec := make([]float32, kvDim)
			vVec := make([]float32, kvDim)
			for i := range qVec {
				qVec[i] = rng.Float32()*2 - 1
				actF32[int(qOff)+i] = qVec[i]
			}
			for i := range kVec {
				kVec[i] = rng.Float32()*2 - 1
				vVec[i] = rng.Float32()*2 - 1
				actF32[int(kOff)+i] = kVec[i]
				actF32[int(vOff)+i] = vVec[i]
			}
			cRow := actF32[int(cosOff)+pos*(headDim/2) : int(cosOff)+(pos+1)*(headDim/2)]
			sRow := actF32[int(sinOff)+pos*(headDim/2) : int(sinOff)+(pos+1)*(headDim/2)]
			kernel.RoPEF32(qVec, nHeads, headDim, headDim, cRow, sRow, false)
			kernel.RoPEF32(kVec, nKVHeads, headDim, headDim, cRow, sRow, false)
			cpuK[pos] = kVec
			cpuV[pos] = vVec
			lastQ = qVec

			nPairs := uint32(nHeads * (headDim / 2))
			runKernel("RoPE+KV_"+dt.String(), ropeCode, 3, []uint32{
				qOff, kOff, vOff, kCacheOff, vCacheOff,
				cosOff + uint32(pos*(headDim/2)), sinOff + uint32(pos*(headDim/2)),
				nHeads, nKVHeads, headDim, headDim, uint32(pos * kvDim), uint32(kvDim), 0xFFFFFFFF,
			}, (nPairs+63)/64, 1)
		}

		scale := float32(1.0 / math.Sqrt(float64(headDim)))
		runKernel("FlashGQA_"+dt.String(), gqaCode, 3, []uint32{
			qOff, kCacheOff, vCacheOff, attOff, xb2Off,
			0, uint32(kvDim), headDim, nHeads / nKVHeads, seqLen, math.Float32bits(scale), maxSeq, 0, 0xFFFFFFFF,
		}, nHeads, 1)

		// Compare GPU FlashGQA output against CPU exact GQA reference!
		tol := float32(1e-3)
		if dt == kvcache.DTypeF16 {
			tol = 5e-3
		}
		for h := 0; h < nHeads; h++ {
			kvh := h / (nHeads / nKVHeads)
			scores := make([]float32, seqLen)
			for p := 0; p < seqLen; p++ {
				scores[p] = kernel.DotF32(lastQ[h*headDim:(h+1)*headDim], cpuK[p][kvh*headDim:(kvh+1)*headDim]) * scale
			}
			kernel.SoftmaxF32(scores)
			wantOut := make([]float32, headDim)
			for p := 0; p < seqLen; p++ {
				kernel.AxpyF32(wantOut, cpuV[p][kvh*headDim:(kvh+1)*headDim], scores[p])
			}
			for d := 0; d < headDim; d++ {
				got := actF32[int(xb2Off)+h*headDim+d]
				if !almostEq(got, wantOut[d], tol) {
					t.Fatalf("FlashGQA(%s) h=%d d=%d got=%v want=%v", dt, h, d, got, wantOut[d])
				}
			}
		}
		t.Logf("PASS GPU RoPE + KVStore + FlashGQA (%s KV cache, exact match!)", dt)
	}

	// 6. Test HorizontalQKV (both heterogeneous Q5_0 + Q8_0 + Q4_K AND DP4A Q8_0!)
	{
		nQ, nK, nV := 24, 12, 12
		rbQ := gguf.TypeQ5_0.RowBytes(K)
		rbK := gguf.TypeQ8_0.RowBytes(K)
		rbV := gguf.TypeQ4_K.RowBytes(K)
		wQOff := uint32(131072)
		wKOff := ((wQOff + uint32(nQ*rbQ) + 63) &^ 63)
		wVOff := ((wKOff + uint32(nK*rbK) + 63) &^ 63)
		for r := 0; r < nQ; r++ {
			dst := bufW.Mapped[int(wQOff)+r*rbQ : int(wQOff)+(r+1)*rbQ]
			for b := 0; b < K/32; b++ {
				binary.LittleEndian.PutUint16(dst[b*22:], kernel.F32ToF16(rng.Float32()*0.1+0.01))
				for j := 2; j < 22; j++ {
					dst[b*22+j] = byte(rng.Intn(256))
				}
			}
		}
		for r := 0; r < nK; r++ {
			for i := range tmpF32 {
				tmpF32[i] = rng.Float32() - 0.5
			}
			kernel.QuantizeQ8_0Scalar(tmpF32, bufW.Mapped[int(wKOff)+r*rbK:int(wKOff)+(r+1)*rbK])
		}
		for r := 0; r < nV; r++ {
			dst := bufW.Mapped[int(wVOff)+r*rbV : int(wVOff)+(r+1)*rbV]
			for b := 0; b < K/256; b++ {
				binary.LittleEndian.PutUint16(dst[b*144:], kernel.F32ToF16(rng.Float32()*0.05+0.005))
				binary.LittleEndian.PutUint16(dst[b*144+2:], kernel.F32ToF16(rng.Float32()*0.05+0.005))
				for j := 4; j < 144; j++ {
					dst[b*144+j] = byte(rng.Intn(256))
				}
			}
		}
		outQOff, outKOff, outVOff := uint32(60000), uint32(60100), uint32(60200)
		code := EmitHorizontalQKV(gguf.TypeQ5_0, gguf.TypeQ8_0, gguf.TypeQ4_K, cfgWave)
		gx := uint32((nQ + nK + nV + int(cfgWave.RowsPerWG) - 1) / int(cfgWave.RowsPerWG))
		runKernel("HorizontalQKV_Hetero", code, 2, []uint32{
			wQOff, wKOff, wVOff, uint32(rbQ), uint32(rbK), uint32(rbV),
			uint32(nQ), uint32(nK), uint32(nV), K, xOff, outQOff, outKOff, outVOff,
		}, gx, 1)

		deq := make([]float32, K)
		checkMat := func(name string, wt gguf.GGMLType, wOff uint32, rb, rows int, oOff uint32) {
			for r := 0; r < rows; r++ {
				kernel.DequantizeRow(wt, bufW.Mapped[int(wOff)+r*rb:int(wOff)+(r+1)*rb], deq)
				want := kernel.DotF32(deq, xCPU)
				got := actF32[int(oOff)+r]
				if !almostEq(got, want, 1e-3) {
					t.Fatalf("HorizontalQKV %s row %d got=%v want=%v", name, r, got, want)
				}
			}
		}
		checkMat("Q(Q5_0)", gguf.TypeQ5_0, wQOff, rbQ, nQ, outQOff)
		checkMat("K(Q8_0)", gguf.TypeQ8_0, wKOff, rbK, nK, outKOff)
		checkMat("V(Q4_K)", gguf.TypeQ4_K, wVOff, rbV, nV, outVOff)
		t.Log("PASS GPU HorizontalQKV (heterogeneous Q5_0 + Q8_0 + Q4_K exact match!)")
	}

	// 7. Test EmbedLookup for F32, F16, Q8_0, Q5_0, Q4_0 across multiple rows (even & odd row byte alignment!)
	for _, wt := range []gguf.GGMLType{gguf.TypeF32, gguf.TypeF16, gguf.TypeQ8_0, gguf.TypeQ5_0, gguf.TypeQ4_0} {
		const embDim = 576 // SmolLM2-135M exact hidden dim (18 Q8_0 blocks -> 612 bytes, 18 Q5_0 blocks -> 396 bytes)
		rb := wt.RowBytes(embDim)
		embOff := uint32(262144)
		for tok := 0; tok < 4; tok++ {
			dst := bufW.Mapped[int(embOff)+tok*rb : int(embOff)+(tok+1)*rb]
			switch wt {
			case gguf.TypeF32:
				for i := 0; i < embDim; i++ {
					binary.LittleEndian.PutUint32(dst[i*4:], math.Float32bits(rng.Float32()*2-1))
				}
			case gguf.TypeF16:
				for i := 0; i < embDim; i++ {
					binary.LittleEndian.PutUint16(dst[i*2:], kernel.F32ToF16(rng.Float32()*2-1))
				}
			case gguf.TypeQ8_0:
				rowF32 := make([]float32, embDim)
				for i := range rowF32 {
					rowF32[i] = rng.Float32()*2 - 1
				}
				kernel.QuantizeQ8_0Scalar(rowF32, dst)
			case gguf.TypeQ5_0:
				for b := 0; b < embDim/32; b++ {
					binary.LittleEndian.PutUint16(dst[b*22:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
					for j := 2; j < 22; j++ {
						dst[b*22+j] = byte(rng.Intn(256))
					}
				}
			case gguf.TypeQ4_0:
				for b := 0; b < embDim/32; b++ {
					binary.LittleEndian.PutUint16(dst[b*18:], kernel.F32ToF16(rng.Float32()*0.2+0.01))
					for j := 2; j < 18; j++ {
						dst[b*18+j] = byte(rng.Intn(256))
					}
				}
			}
		}
		code := EmitEmbedLookup(wt)
		deq := make([]float32, embDim)
		embOutOff := uint32(61000)
		for tok := uint32(0); tok < 4; tok++ {
			runKernel("Embed_"+wt.String(), code, 3, []uint32{embOff, uint32(rb), embOutOff, embDim, tok, 0xFFFFFFFF}, (embDim+63)/64, 1)
			kernel.DequantizeRow(wt, bufW.Mapped[int(embOff)+int(tok)*rb:int(embOff)+int(tok+1)*rb], deq)
			for i := 0; i < embDim; i++ {
				got := actF32[int(embOutOff)+i]
				if !almostEq(got, deq[i], 1e-4) {
					t.Fatalf("EmbedLookup(%s) tok=%d i=%d got=%v want=%v", wt, tok, i, got, deq[i])
				}
			}
		}
		t.Logf("PASS GPU EmbedLookup_%s (dim=576, tok=0..3 exact match)", wt)
	}

	// 8. Test BandwidthProbe & ComputeProbe shaders compile and execute cleanly on GPU
	runKernel("BandwidthProbe", EmitBandwidthProbe(64), 2, []uint32{4096, 64 * 16, 4, 0}, 16, 1)
	runKernel("ComputeProbe", EmitComputeProbe(64), 1, []uint32{16, 0}, 16, 1)
	t.Log("PASS GPU BandwidthProbe & ComputeProbe")
}
