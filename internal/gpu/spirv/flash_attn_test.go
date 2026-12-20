package spirv

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
)

func TestFlashAttention2AllModesOnRealGPU(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	ctx, err := vk.Init()
	if err != nil {
		t.Fatalf("vk.Init: %v", err)
	}
	defer ctx.Close()

	bufW, err := ctx.AllocBuffer(1<<20, true)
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

	runK := func(name string, code []uint32, push []uint32, gx, gy, gz uint32) {
		t.Helper()
		ck, err := ctx.CreateComputeKernel(code, 3, uint32(len(push)*4))
		if err != nil {
			t.Fatalf("%s compile: %v", name, err)
		}
		defer ctx.DestroyComputeKernel(ck)
		ds, err := ctx.AllocDescriptorSet(ck.SetLayout, []vk.DescriptorBufferInfo{
			{Buffer: bufW.Buffer, Offset: 0, Range: vk.WholeSize},
			{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
			{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
		})
		if err != nil {
			t.Fatalf("%s ds: %v", name, err)
		}
		ctx.BeginCmd(ctx.DefaultCmd, false)
		ctx.CmdBindCompute(ctx.DefaultCmd, ck, ds)
		ctx.CmdPushConstants(ctx.DefaultCmd, ck.PipeLayout, uint32(len(push)*4), unsafe.Pointer(&push[0]))
		ctx.CmdDispatch(ctx.DefaultCmd, gx, gy, gz)
		ctx.EndCmd(ctx.DefaultCmd)
		if res := ctx.SubmitAndWait(ctx.DefaultCmd); res != vk.Success {
			t.Fatalf("%s submit failed: %d", name, res)
		}
	}

	const (
		nHeads   = 6
		nKVHeads = 2
		headDim  = 64
		rotDim   = 64
		maxSeq   = 256
		seqLen   = 150 // Spans 3 online softmax tiles of 64!
		batchSz  = 6   // Test batched causal prefill of 6 tokens simultaneously!
	)
	kvDim := nKVHeads * headDim
	useSub := ctx.Info.SubgroupSize >= 64 && ctx.Info.SubgroupArithmetic
	rng := rand.New(rand.NewSource(777))

	// Put QK-Norm weights into bufW[0..256] and [256..512]
	qNormW := make([]float32, headDim)
	kNormW := make([]float32, headDim)
	for i := 0; i < headDim; i++ {
		qNormW[i] = 0.7 + rng.Float32()*0.6
		kNormW[i] = 0.7 + rng.Float32()*0.6
		binary.LittleEndian.PutUint32(bufW.Mapped[i*4:], math.Float32bits(qNormW[i]))
		binary.LittleEndian.PutUint32(bufW.Mapped[256+i*4:], math.Float32bits(kNormW[i]))
	}

	// Precompute RoPE tables at cosOff / sinOff
	cosOff := uint32(0)
	sinOff := uint32(maxSeq * (rotDim / 2))
	for pos := 0; pos < maxSeq; pos++ {
		for i := 0; i < rotDim/2; i++ {
			freq := 1.0 / math.Pow(10000.0, float64(2*i)/float64(rotDim))
			actF32[int(cosOff)+pos*(rotDim/2)+i] = float32(math.Cos(float64(pos) * freq))
			actF32[int(sinOff)+pos*(rotDim/2)+i] = float32(math.Sin(float64(pos) * freq))
		}
	}

	qOff := uint32(32768)
	kOff := uint32(65536)
	vOff := uint32(98304)
	outOff := uint32(131072)
	splitOff := uint32(196608)
	kCacheOff := uint32(262144)
	vCacheOff := uint32(524288)
	scale := float32(1.0 / math.Sqrt(float64(headDim)))

	// Reference CPU attention helper (supports slidingWindow and softCap)
	cpuAttn := func(qVec []float32, cpuK, cpuV [][]float32, sLen, slideWin int, softCap float32) []float32 {
		out := make([]float32, nHeads*headDim)
		tStart := 0
		if slideWin > 0 && sLen > slideWin {
			tStart = sLen - slideWin
		}
		for h := 0; h < nHeads; h++ {
			kvh := h / (nHeads / nKVHeads)
			scores := make([]float32, sLen-tStart)
			for t := tStart; t < sLen; t++ {
				sc := kernel.DotF32(qVec[h*headDim:(h+1)*headDim], cpuK[t][kvh*headDim:(kvh+1)*headDim]) * scale
				if softCap > 0 {
					sc = softCap * float32(math.Tanh(float64(sc/softCap)))
				}
				scores[t-tStart] = sc
			}
			kernel.SoftmaxF32(scores)
			dst := out[h*headDim : (h+1)*headDim]
			for t := tStart; t < sLen; t++ {
				kernel.AxpyF32(dst, cpuV[t][kvh*headDim:(kvh+1)*headDim], scores[t-tStart])
			}
		}
		return out
	}

	// Test ALL 4 KV dtypes (F32, F16, Q8_0, Turbo4), including QK-Norm, Multi-Tile Online Softmax, Split-K, SlidingWindow, SoftCap, and Batched Causal!
	for _, dt := range []kvcache.DType{kvcache.DTypeF32, kvcache.DTypeF16, kvcache.DTypeQ8_0, kvcache.DTypeTurbo4} {
		rowWords := uint32(dt.RowWords(kvDim))
		hasQKNorm := (dt == kvcache.DTypeQ8_0 || dt == kvcache.DTypeTurbo4) // Exercise QK-Norm + NeoX on Q8_0 & Turbo4, Interleaved on F32/F16!
		neoX := hasQKNorm
		ropeCode := EmitRoPEQKNormStoreKV(neoX, dt, hasQKNorm, useSub)
		faSingle := EmitFlashAttention2(dt, 64, useSub, false, false)
		faSplit := EmitFlashAttention2(dt, 64, useSub, false, true)
		faRed := EmitFlashAttnReduce(64, useSub, false)

		// Fill seqLen tokens into GPU KV cache using batched chunks of batchSz!
		cpuK := make([][]float32, seqLen)
		cpuV := make([][]float32, seqLen)
		cpuQ := make([][]float32, seqLen)
		for base := 0; base < seqLen; base += batchSz {
			curB := batchSz
			if base+curB > seqLen {
				curB = seqLen - base
			}
			for b := 0; b < curB; b++ {
				pos := base + b
				qv := make([]float32, nHeads*headDim)
				kv := make([]float32, kvDim)
				vv := make([]float32, kvDim)
				for i := range qv {
					qv[i] = rng.Float32()*1.5 - 0.75
					actF32[int(qOff)+b*nHeads*headDim+i] = qv[i]
				}
				for i := range kv {
					kv[i] = rng.Float32()*1.5 - 0.75
					vv[i] = rng.Float32()*1.5 - 0.75
					actF32[int(kOff)+b*kvDim+i] = kv[i]
					actF32[int(vOff)+b*kvDim+i] = vv[i]
				}
				if hasQKNorm {
					for h := 0; h < nHeads; h++ {
						kernel.RMSNormF32(qv[h*headDim:(h+1)*headDim], qv[h*headDim:(h+1)*headDim], qNormW, 1e-5)
					}
					for h := 0; h < nKVHeads; h++ {
						kernel.RMSNormF32(kv[h*headDim:(h+1)*headDim], kv[h*headDim:(h+1)*headDim], kNormW, 1e-5)
					}
				}
				cRow := actF32[int(cosOff)+pos*(rotDim/2) : int(cosOff)+(pos+1)*(rotDim/2)]
				sRow := actF32[int(sinOff)+pos*(rotDim/2) : int(sinOff)+(pos+1)*(rotDim/2)]
				kernel.RoPEF32(qv, nHeads, headDim, rotDim, cRow, sRow, neoX)
				kernel.RoPEF32(kv, nKVHeads, headDim, rotDim, cRow, sRow, neoX)
				cpuQ[pos] = qv
				cpuK[pos] = kv
				cpuV[pos] = vv
			}
			runK("RoPEQKNormStoreKV_"+dt.String(), ropeCode, []uint32{
				qOff, kOff, vOff, kCacheOff, vCacheOff, cosOff, sinOff,
				nHeads, nKVHeads, headDim, rotDim, 0, rowWords, uint32(base), 0xFFFFFFFF,
				0, 256, math.Float32bits(1e-5), 0, 0,
			}, nHeads, uint32(curB), 1)
		}

		// A) Test Batched Causal FlashAttention-2 on the last `batchSz` tokens simultaneously!
		lastBase := seqLen - batchSz
		for b := 0; b < batchSz; b++ {
			copy(actF32[int(qOff)+b*nHeads*headDim:], cpuQ[lastBase+b])
		}
		runK("FlashAttn2_BatchedCausal_"+dt.String(), faSingle, []uint32{
			qOff, kCacheOff, vCacheOff, outOff, 0,
			0, rowWords, nHeads, headDim, nHeads / nKVHeads, uint32(lastBase + 1), math.Float32bits(scale),
			0, 0, 0xFFFFFFFF, 1, 0, 0,
		}, nHeads, batchSz, 1)

		tol := float32(1e-3)
		if dt == kvcache.DTypeF16 {
			tol = 5e-3
		} else if dt == kvcache.DTypeQ8_0 {
			tol = 2e-2
		} else if dt == kvcache.DTypeTurbo4 {
			tol = 8e-2 // 4-bit Hadamard Lloyd-Max (~6.4x smaller KV!)
		}
		for b := 0; b < batchSz; b++ {
			want := cpuAttn(cpuQ[lastBase+b], cpuK, cpuV, lastBase+b+1, 0, 0)
			for i, w := range want {
				got := actF32[int(outOff)+b*nHeads*headDim+i]
				if !almostEq(got, w, tol) {
					t.Fatalf("FlashAttn2(%s) batch=%d idx=%d got=%v want=%v", dt, b, i, got, w)
				}
			}
		}
		t.Logf("PASS GPU FlashAttention2 Batched Causal (dt=%s, seqLen=%d, batch=%d, QKNorm=%v)", dt, seqLen, batchSz, hasQKNorm)

		// B) Test Split-K FlashDecoding (numSplits=4) + Sliding Window (win=40) + Gemma2 Soft-Cap (cap=30.0)!
		copy(actF32[int(qOff):], cpuQ[seqLen-1])
		const numSplits = 4
		const slideWin = 40
		const softCap = float32(30.0)
		runK("FlashAttn2_SplitK_"+dt.String(), faSplit, []uint32{
			qOff, kCacheOff, vCacheOff, outOff, splitOff,
			0, rowWords, nHeads, headDim, nHeads / nKVHeads, seqLen, math.Float32bits(scale),
			slideWin, math.Float32bits(softCap), 0xFFFFFFFF, numSplits, 0, 0,
		}, nHeads, 1, numSplits)
		runK("FlashAttnReduce_"+dt.String(), faRed, []uint32{
			splitOff, outOff, 0, nHeads, headDim, numSplits, 0,
		}, nHeads, 1, 1)

		wantSW := cpuAttn(cpuQ[seqLen-1], cpuK, cpuV, seqLen, slideWin, softCap)
		for i, w := range wantSW {
			got := actF32[int(outOff)+i]
			if !almostEq(got, w, tol) {
				t.Fatalf("FlashAttn2 SplitK+SlideWin+SoftCap(%s) idx=%d got=%v want=%v", dt, i, got, w)
			}
		}
		t.Logf("PASS GPU FlashAttention2 Split-K(%d) + SlidingWindow(%d) + SoftCap(%.0f) (dt=%s)", numSplits, slideWin, softCap, dt)
	}
}
