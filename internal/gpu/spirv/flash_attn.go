package spirv

import (
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
)

// emitTanh computes numerically stable tanh(x) = (exp(2*clamp(x,-10,10)) - 1) / (exp(2*clamp(x,-10,10)) + 1).
func emitTanh(b *Builder, x uint32) uint32 {
	cl := b.FMax(b.ConstF32(-10.0), b.FMin(b.ConstF32(10.0), x))
	e2 := b.Exp(b.FMul(b.ConstF32(2.0), cl))
	return b.FDiv(b.FSub(e2, b.ConstF32(1.0)), b.FAdd(e2, b.ConstF32(1.0)))
}

// emitGeLUTanh computes exact Gemma/GPT-2 tanh-approximated GeLU:
//   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
func emitGeLUTanh(b *Builder, x uint32) uint32 {
	x2 := b.FMul(x, x)
	x3 := b.FMul(x2, x)
	inner := b.FMul(b.ConstF32(0.7978845608), b.Fma(b.ConstF32(0.044715), x3, x))
	return b.FMul(b.FMul(b.ConstF32(0.5), x), b.FAdd(b.ConstF32(1.0), emitTanh(b, inner)))
}

// emitQuantKVBlockSubgroup quantizes 32 floats held across 32 consecutive lanes (`subLane` in [0..31])
// into 9 aligned uint32 words (1 f32 scale + 8 packed int8x4 words) at bufActU32[outBlk..outBlk+8].
// Matches kvcache.DTypeQ8_0 (Q8KVBlockWords = 9) bit-for-bit with ZERO shared memory & ZERO barriers!
func emitQuantKVBlockSubgroup(b *Builder, bufActU32, xVal, subLane, outBlk uint32) {
	amax := b.FAbs(xVal)
	for mask := uint32(16); mask >= 1; mask >>= 1 {
		amax = b.FMax(amax, b.SubgroupShuffleXor(amax, b.ConstU32(mask)))
	}
	d := b.FMul(amax, b.ConstF32(1.0/127.0))
	invD := b.Select(b.TypeF32, b.FGt(amax, b.ConstF32(0.0)), b.FDiv(b.ConstF32(127.0), amax), b.ConstF32(0.0))

	scaled := b.FMul(xVal, invD)
	adj := b.Select(b.TypeF32, b.FGt(scaled, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
	clamped := b.FMax(b.ConstF32(-127.0), b.FMin(b.ConstF32(127.0), b.FAdd(scaled, adj)))
	qi := b.FToS(clamped)

	qByte := b.AndU32(b.Bitcast(b.TypeU32, qi), b.ConstU32(0xFF))
	b1 := b.SubgroupShuffleXorU32(qByte, b.ConstU32(1))
	p2 := b.OrU32(qByte, b.ShlU32(b1, b.ConstU32(8)))
	hi2 := b.SubgroupShuffleXorU32(p2, b.ConstU32(2))
	p4 := b.OrU32(p2, b.ShlU32(hi2, b.ConstU32(16)))

	b.If(b.IEq(subLane, b.ConstU32(0)), func() {
		b.StoreBufU32(bufActU32, outBlk, b.Bitcast(b.TypeU32, d))
	})
	b.If(b.IEq(b.AndU32(subLane, b.ConstU32(3)), b.ConstU32(0)), func() {
		g := b.ShrU32(subLane, b.ConstU32(2))
		b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.IAddU32(g, b.ConstU32(1))), p4)
	})
}

// =========================================================================
// Unified Fused Kernel: Per-Head QK-Norm (Qwen3/Gemma3) + RoPE + KV Cache Store (F32 / F16 / Q8_0)
// Supports BOTH single-token decode (dynamic pos from dynOff) AND batched prefill (WorkgroupID.y = b)!
//
// 1 Workgroup of 64 threads per (head h, batch token b).
// Push Constants (20 x uint32 = 80 bytes, well under Vulkan 128B minimum!):
//   [0]  qOff            (float32 base of Q[batch, nHeads*headDim])
//   [1]  kOff            (float32 base of K[batch, kvDim])
//   [2]  vOff            (float32 base of V[batch, kvDim])
//   [3]  kCacheOff       (uint32/f32 word base of kCache in bufAct)
//   [4]  vCacheOff       (uint32/f32 word base of vCache in bufAct)
//   [5]  cosBaseOff      (float32 base of ropeCos[maxSeq, halfRot])
//   [6]  sinBaseOff      (float32 base of ropeSin[maxSeq, halfRot])
//   [7]  nHeads
//   [8]  nKVHeads
//   [9]  headDim         (multiple of 32, <= 256)
//   [10] rotDim
//   [11] layerWordBase   (layer * maxSeq * rowWords in bufAct words!)
//   [12] rowWords        (kvDType.RowWords(kvDim))
//   [13] startPos        (static pos for prefill; ignored if dynOff != 0xFFFFFFFF)
//   [14] dynOff          (0xFFFFFFFF = static startPos+b; else reads pos from bufActU32[dynOff+1])
//   [15] qNormByteOff    (byte offset in bufW of attn_q_norm.weight, when hasQKNorm)
//   [16] kNormByteOff    (byte offset in bufW of attn_k_norm.weight, when hasQKNorm)
//   [17] epsBits         (RMSNorm epsilon for QK-Norm)
//   [18] seqKVSlotStride (0 = single sequence; >0 = multi-seq decode, slot = batchIdx*stride + pos!)
//   [19] unused
// Dispatch: (nHeads, batchSize, 1)
// =========================================================================

func EmitRoPEQKNormStoreKV(neoXStyle bool, kvDType kvcache.DType, hasQKNorm bool, useSubgroup bool) []uint32 {
	const wgSize = uint32(64)
	b := NewBuilder(wgSize, 1, kvDType == kvcache.DTypeQ8_0 || kvDType == kvcache.DTypeTurbo4)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(20)

	sHead := b.AddSharedF32(256) // Holds up to headDim=256 floats for fast QK-norm + RoPE + Q8_0 packing!
	var sRed uint32
	if !useSubgroup {
		sRed = b.AddSharedF32(wgSize)
	}

	wgID := b.WorkgroupID()
	h := b.ExtractU32(wgID, 0)
	batchIdx := b.ExtractU32(wgID, 1)
	lane := b.ExtractU32(b.LocalInvocationID(), 0)

	qBaseAll := b.LoadPushU32(0)
	kBaseAll := b.LoadPushU32(1)
	vBaseAll := b.LoadPushU32(2)
	kCacheOff := b.LoadPushU32(3)
	vCacheOff := b.LoadPushU32(4)
	cosBase := b.LoadPushU32(5)
	sinBase := b.LoadPushU32(6)
	nHeads := b.LoadPushU32(7)
	nKVHeads := b.LoadPushU32(8)
	headDim := b.LoadPushU32(9)
	rotDim := b.LoadPushU32(10)
	layerWordBase := b.LoadPushU32(11)
	rowWords := b.LoadPushU32(12)
	startPos := b.LoadPushU32(13)
	dynOff := b.LoadPushU32(14)
	qNormByteOff := b.LoadPushU32(15)
	kNormByteOff := b.LoadPushU32(16)
	eps := b.LoadPushF32(17)
	seqKVSlotStride := b.LoadPushU32(18)

	isMultiSeq := b.INe(seqKVSlotStride, b.ConstU32(0))
	staticPos := b.Select(b.TypeU32, isMultiSeq, startPos, b.IAddU32(startPos, batchIdx))
	posVar := b.LocalVarU32(staticPos)
	b.If(b.INe(dynOff, b.ConstU32(0xFFFFFFFF)), func() {
		b.StoreVar(posVar, b.LoadBufU32(bufActU32, b.IAddU32(dynOff, b.ConstU32(1))))
	})
	pos := b.LoadVar(b.TypeU32, posVar)
	kvSlot := b.IAddU32(b.IMulU32(batchIdx, seqKVSlotStride), pos)

	halfHead := b.ShrU32(headDim, b.ConstU32(1))
	halfRot := b.ShrU32(rotDim, b.ConstU32(1))
	cosOff := b.IAddU32(cosBase, b.IMulU32(pos, halfRot))
	sinOff := b.IAddU32(sinBase, b.IMulU32(pos, halfRot))

	qStrideTok := b.IMulU32(nHeads, headDim)
	kvStrideTok := b.IMulU32(nKVHeads, headDim)
	qHeadBase := b.IAddU32(qBaseAll, b.IAddU32(b.IMulU32(batchIdx, qStrideTok), b.IMulU32(h, headDim)))

	// Helper to reduce sum across 64 lanes
	reduceSum64 := func(val uint32) uint32 {
		if useSubgroup {
			return b.SubgroupFAdd(val)
		}
		b.StoreSharedF32(sRed, lane, val)
		b.BarrierWorkgroup()
		for s := wgSize >> 1; s >= 1; s >>= 1 {
			b.If(b.ULt(lane, b.ConstU32(s)), func() {
				b.StoreSharedF32(sRed, lane, b.FAdd(b.LoadSharedF32(sRed, lane), b.LoadSharedF32(sRed, b.IAddU32(lane, b.ConstU32(s)))))
			})
			b.BarrierWorkgroup()
		}
		return b.LoadSharedF32(sRed, b.ConstU32(0))
	}

	// ---- Part 1: Q head h (optional QK-Norm + RoPE -> write back to qHeadBase) ----
	b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
		b.StoreSharedF32(sHead, d, b.LoadBufF32(bufActF32, b.IAddU32(qHeadBase, d)))
	})
	b.BarrierWorkgroup()

	if hasQKNorm {
		ss := b.LocalVarF32(b.ConstF32(0))
		b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
			v := b.LoadSharedF32(sHead, d)
			b.StoreVar(ss, b.Fma(v, v, b.LoadVar(b.TypeF32, ss)))
		})
		invRMS := b.InvSqrt(b.FAdd(b.FDiv(reduceSum64(b.LoadVar(b.TypeF32, ss)), b.UToF(headDim)), eps))
		wWord := b.ShrU32(qNormByteOff, b.ConstU32(2))
		b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
			v := b.LoadSharedF32(sHead, d)
			w := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wWord, d)))
			b.StoreSharedF32(sHead, d, b.FMul(b.FMul(v, invRMS), w))
		})
		b.BarrierWorkgroup()
	}

	b.ForU32(lane, halfRot, b.ConstU32(wgSize), func(p uint32) {
		var i0, i1 uint32
		if neoXStyle {
			i0 = p
			i1 = b.IAddU32(p, halfRot)
		} else {
			i0 = b.ShlU32(p, b.ConstU32(1))
			i1 = b.IAddU32(i0, b.ConstU32(1))
		}
		x0 := b.LoadSharedF32(sHead, i0)
		x1 := b.LoadSharedF32(sHead, i1)
		c := b.LoadBufF32(bufActF32, b.IAddU32(cosOff, p))
		s := b.LoadBufF32(bufActF32, b.IAddU32(sinOff, p))
		b.StoreSharedF32(sHead, i0, b.FSub(b.FMul(x0, c), b.FMul(x1, s)))
		b.StoreSharedF32(sHead, i1, b.FAdd(b.FMul(x0, s), b.FMul(x1, c)))
	})
	b.BarrierWorkgroup()

	b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
		b.StoreBufF32(bufActF32, b.IAddU32(qHeadBase, d), b.LoadSharedF32(sHead, d))
	})

	// ---- Part 2: K & V for KV head h (when h < nKVHeads) ----
	// Note: Entire workgroup shares the exact same `h`, so `b.If(h < nKVHeads)` is 100% subgroup-uniform!
	b.If(b.ULt(h, nKVHeads), func() {
		kHeadBase := b.IAddU32(kBaseAll, b.IAddU32(b.IMulU32(batchIdx, kvStrideTok), b.IMulU32(h, headDim)))
		vHeadBase := b.IAddU32(vBaseAll, b.IAddU32(b.IMulU32(batchIdx, kvStrideTok), b.IMulU32(h, headDim)))

		b.BarrierWorkgroup()
		b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
			b.StoreSharedF32(sHead, d, b.LoadBufF32(bufActF32, b.IAddU32(kHeadBase, d)))
		})
		b.BarrierWorkgroup()

		if hasQKNorm {
			ss := b.LocalVarF32(b.ConstF32(0))
			b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
				v := b.LoadSharedF32(sHead, d)
				b.StoreVar(ss, b.Fma(v, v, b.LoadVar(b.TypeF32, ss)))
			})
			invRMS := b.InvSqrt(b.FAdd(b.FDiv(reduceSum64(b.LoadVar(b.TypeF32, ss)), b.UToF(headDim)), eps))
			wWord := b.ShrU32(kNormByteOff, b.ConstU32(2))
			b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
				v := b.LoadSharedF32(sHead, d)
				w := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wWord, d)))
				b.StoreSharedF32(sHead, d, b.FMul(b.FMul(v, invRMS), w))
			})
			b.BarrierWorkgroup()
		}

		b.ForU32(lane, halfRot, b.ConstU32(wgSize), func(p uint32) {
			var i0, i1 uint32
			if neoXStyle {
				i0 = p
				i1 = b.IAddU32(p, halfRot)
			} else {
				i0 = b.ShlU32(p, b.ConstU32(1))
				i1 = b.IAddU32(i0, b.ConstU32(1))
			}
			x0 := b.LoadSharedF32(sHead, i0)
			x1 := b.LoadSharedF32(sHead, i1)
			c := b.LoadBufF32(bufActF32, b.IAddU32(cosOff, p))
			s := b.LoadBufF32(bufActF32, b.IAddU32(sinOff, p))
			b.StoreSharedF32(sHead, i0, b.FSub(b.FMul(x0, c), b.FMul(x1, s)))
			b.StoreSharedF32(sHead, i1, b.FAdd(b.FMul(x0, s), b.FMul(x1, c)))
		})
		b.BarrierWorkgroup()

		// Store rotated K & raw V into GPU KV Cache according to kvDType!
		slotWordBase := b.IAddU32(layerWordBase, b.IMulU32(kvSlot, rowWords))
		switch kvDType {
		case kvcache.DTypeF32:
			headWordOff := b.IAddU32(slotWordBase, b.IMulU32(h, headDim))
			b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
				b.StoreBufF32(bufActF32, b.IAddU32(kCacheOff, b.IAddU32(headWordOff, d)), b.LoadSharedF32(sHead, d))
				b.StoreBufF32(bufActF32, b.IAddU32(vCacheOff, b.IAddU32(headWordOff, d)), b.LoadBufF32(bufActF32, b.IAddU32(vHeadBase, d)))
			})
		case kvcache.DTypeF16:
			// Store contiguous adjacent pairs (2p, 2p+1) packed into uint32!
			headWordOff := b.IAddU32(slotWordBase, b.IMulU32(h, halfHead))
			b.ForU32(lane, halfHead, b.ConstU32(wgSize), func(p uint32) {
				d0 := b.ShlU32(p, b.ConstU32(1))
				d1 := b.IAddU32(d0, b.ConstU32(1))
				k0 := b.LoadSharedF32(sHead, d0)
				k1 := b.LoadSharedF32(sHead, d1)
				v0 := b.LoadBufF32(bufActF32, b.IAddU32(vHeadBase, d0))
				v1 := b.LoadBufF32(bufActF32, b.IAddU32(vHeadBase, d1))
				b.StoreBufU32(bufActU32, b.IAddU32(kCacheOff, b.IAddU32(headWordOff, p)), b.PackHalf2x16(k0, k1))
				b.StoreBufU32(bufActU32, b.IAddU32(vCacheOff, b.IAddU32(headWordOff, p)), b.PackHalf2x16(v0, v1))
			})
		case kvcache.DTypeQ8_0:
			// Quantize rotated K (in sHead) AND V (loaded from vHeadBase) into aligned 9-word Q8_0 KV blocks!
			// 2 blocks of 32 elements quantized simultaneously per Wave64 iteration (0 SLM barriers!).
			headBlks := b.ShrU32(headDim, b.ConstU32(5))
			headWordOff := b.IAddU32(slotWordBase, b.IMulU32(h, b.IMulU32(headBlks, b.ConstU32(kvcache.Q8KVBlockWords))))
			halfWG := b.ShrU32(lane, b.ConstU32(5))
			subLane := b.AndU32(lane, b.ConstU32(31))
			loopEnd := b.AndU32(b.IAddU32(headBlks, b.ConstU32(1)), b.ConstU32(^uint32(1)))
			b.ForU32(halfWG, loopEnd, b.ConstU32(2), func(lb uint32) {
				inB := b.ULt(lb, headBlks)
				kValVar := b.LocalVarF32(b.ConstF32(0))
				vValVar := b.LocalVarF32(b.ConstF32(0))
				b.If(inB, func() {
					dIdx := b.IAddU32(b.ShlU32(lb, b.ConstU32(5)), subLane)
					b.StoreVar(kValVar, b.LoadSharedF32(sHead, dIdx))
					b.StoreVar(vValVar, b.LoadBufF32(bufActF32, b.IAddU32(vHeadBase, dIdx)))
				})
				// Quantize K block
				kBlkOff := b.IAddU32(kCacheOff, b.IAddU32(headWordOff, b.IMulU32(lb, b.ConstU32(kvcache.Q8KVBlockWords))))
				vBlkOff := b.IAddU32(vCacheOff, b.IAddU32(headWordOff, b.IMulU32(lb, b.ConstU32(kvcache.Q8KVBlockWords))))
				kv := b.LoadVar(b.TypeF32, kValVar)
				vv := b.LoadVar(b.TypeF32, vValVar)
				// Execute subgroup shuffles uniformly across all 64 lanes, guard stores with inB!
				emitQuantKVBlockGuarded(b, bufActU32, kv, subLane, kBlkOff, inB)
				emitQuantKVBlockGuarded(b, bufActU32, vv, subLane, vBlkOff, inB)
			})
		case kvcache.DTypeTurbo4:
			// TurboQuant (ICLR 2026): FWHT32 Hadamard rotation + 4-bit Lloyd-Max quantization (5 u32 words / 32 dims)!
			headBlks := b.ShrU32(headDim, b.ConstU32(5))
			headWordOff := b.IAddU32(slotWordBase, b.IMulU32(h, b.IMulU32(headBlks, b.ConstU32(kvcache.Turbo4KVBlockWords))))
			halfWG := b.ShrU32(lane, b.ConstU32(5))
			subLane := b.AndU32(lane, b.ConstU32(31))
			loopEnd := b.AndU32(b.IAddU32(headBlks, b.ConstU32(1)), b.ConstU32(^uint32(1)))
			b.ForU32(halfWG, loopEnd, b.ConstU32(2), func(lb uint32) {
				inB := b.ULt(lb, headBlks)
				kValVar := b.LocalVarF32(b.ConstF32(0))
				vValVar := b.LocalVarF32(b.ConstF32(0))
				b.If(inB, func() {
					dIdx := b.IAddU32(b.ShlU32(lb, b.ConstU32(5)), subLane)
					b.StoreVar(kValVar, b.LoadSharedF32(sHead, dIdx))
					b.StoreVar(vValVar, b.LoadBufF32(bufActF32, b.IAddU32(vHeadBase, dIdx)))
				})
				kBlkOff := b.IAddU32(kCacheOff, b.IAddU32(headWordOff, b.IMulU32(lb, b.ConstU32(kvcache.Turbo4KVBlockWords))))
				vBlkOff := b.IAddU32(vCacheOff, b.IAddU32(headWordOff, b.IMulU32(lb, b.ConstU32(kvcache.Turbo4KVBlockWords))))
				emitQuantTurbo4BlockGuarded(b, bufActU32, b.LoadVar(b.TypeF32, kValVar), subLane, kBlkOff, inB)
				emitQuantTurbo4BlockGuarded(b, bufActU32, b.LoadVar(b.TypeF32, vValVar), subLane, vBlkOff, inB)
			})
		}
	})

	return b.Build()
}

// emitFWHT32Subgroup executes the orthogonal 32-element signed Fast Walsh-Hadamard Transform
// across 32 consecutive lanes (`subLane` in [0..31]) using 5 SubgroupShuffleXor instructions (0 SLM, 0 barriers!).
func emitFWHT32Subgroup(b *Builder, xVal, subLane uint32, forward bool) uint32 {
	bit := b.AndU32(b.ShrU32(b.ConstU32(kernel.Turbo4SignMask), subLane), b.ConstU32(1))
	sign := b.Select(b.TypeF32, b.INe(bit, b.ConstU32(0)), b.ConstF32(1.0), b.ConstF32(-1.0))
	if forward {
		xVal = b.FMul(xVal, sign)
	}
	for _, mask := range []uint32{1, 2, 4, 8, 16} {
		partner := b.SubgroupShuffleXor(xVal, b.ConstU32(mask))
		isHi := b.INe(b.AndU32(subLane, b.ConstU32(mask)), b.ConstU32(0))
		xVal = b.Select(b.TypeF32, isHi, b.FSub(partner, xVal), b.FAdd(xVal, partner))
	}
	if forward {
		return b.FMul(xVal, b.ConstF32(kernel.Turbo4InvSqrt32))
	}
	return b.FMul(xVal, b.FMul(sign, b.ConstF32(kernel.Turbo4InvSqrt32)))
}

// emitQuantTurbo4BlockGuarded rotates 32 floats via FWHT32 and quantizes into 5 aligned uint32 words
// matching kernel.QuantizeTurbo4Row bit-for-bit (0 SLM, 0 barriers!).
func emitQuantTurbo4BlockGuarded(b *Builder, bufActU32, xVal, subLane, outBlk, inBounds uint32) {
	xRot := emitFWHT32Subgroup(b, xVal, subLane, true)
	ss := b.FMul(xRot, xRot)
	for mask := uint32(16); mask >= 1; mask >>= 1 {
		ss = b.FAdd(ss, b.SubgroupShuffleXor(ss, b.ConstU32(mask)))
	}
	sigma := b.Sqrt(b.FMul(ss, b.ConstF32(1.0/32.0)))
	invSigma := b.Select(b.TypeF32, b.FGt(sigma, b.ConstF32(1e-12)), b.FDiv(b.ConstF32(1.0), sigma), b.ConstF32(0.0))
	z := b.FMul(xRot, invSigma)

	// Branchless symmetric 3-level binary search over exact 4-bit Gaussian Lloyd-Max thresholds!
	absZ := b.FAbs(z)
	neg := b.FLt(z, b.ConstF32(0.0))
	lo01 := b.Select(b.TypeU32, b.FGe(absZ, b.ConstF32(kernel.Turbo4Thresholds[8])), b.ConstU32(1), b.ConstU32(0))
	lo23 := b.Select(b.TypeU32, b.FGe(absZ, b.ConstF32(kernel.Turbo4Thresholds[10])), b.ConstU32(3), b.ConstU32(2))
	lo := b.Select(b.TypeU32, b.FGe(absZ, b.ConstF32(kernel.Turbo4Thresholds[9])), lo23, lo01)
	hi45 := b.Select(b.TypeU32, b.FGe(absZ, b.ConstF32(kernel.Turbo4Thresholds[12])), b.ConstU32(5), b.ConstU32(4))
	hi67 := b.Select(b.TypeU32, b.FGe(absZ, b.ConstF32(kernel.Turbo4Thresholds[14])), b.ConstU32(7), b.ConstU32(6))
	hi := b.Select(b.TypeU32, b.FGe(absZ, b.ConstF32(kernel.Turbo4Thresholds[13])), hi67, hi45)
	mag := b.Select(b.TypeU32, b.FGe(absZ, b.ConstF32(kernel.Turbo4Thresholds[11])), hi, lo)
	q := b.Select(b.TypeU32, neg, b.ISubU32(b.ConstU32(7), mag), b.IAddU32(b.ConstU32(8), mag))

	// Pack 8 x 4-bit nibbles across 8 lanes into 1 uint32 word (4 words per 32-element block)
	n1 := b.SubgroupShuffleXorU32(q, b.ConstU32(1))
	p2 := b.OrU32(q, b.ShlU32(n1, b.ConstU32(4)))
	p2hi := b.SubgroupShuffleXorU32(p2, b.ConstU32(2))
	p4 := b.OrU32(p2, b.ShlU32(p2hi, b.ConstU32(8)))
	p4hi := b.SubgroupShuffleXorU32(p4, b.ConstU32(4))
	p8 := b.OrU32(p4, b.ShlU32(p4hi, b.ConstU32(16)))

	b.If(inBounds, func() {
		b.If(b.IEq(subLane, b.ConstU32(0)), func() {
			b.StoreBufU32(bufActU32, outBlk, b.Bitcast(b.TypeU32, sigma))
		})
		b.If(b.IEq(b.AndU32(subLane, b.ConstU32(7)), b.ConstU32(0)), func() {
			g := b.ShrU32(subLane, b.ConstU32(3))
			b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.IAddU32(g, b.ConstU32(1))), p8)
		})
	})
}

func emitQuantKVBlockGuarded(b *Builder, bufActU32, xVal, subLane, outBlk, inBounds uint32) {
	amax := b.FAbs(xVal)
	for mask := uint32(16); mask >= 1; mask >>= 1 {
		amax = b.FMax(amax, b.SubgroupShuffleXor(amax, b.ConstU32(mask)))
	}
	d := b.FMul(amax, b.ConstF32(1.0/127.0))
	invD := b.Select(b.TypeF32, b.FGt(amax, b.ConstF32(0.0)), b.FDiv(b.ConstF32(127.0), amax), b.ConstF32(0.0))
	scaled := b.FMul(xVal, invD)
	adj := b.Select(b.TypeF32, b.FGt(scaled, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
	clamped := b.FMax(b.ConstF32(-127.0), b.FMin(b.ConstF32(127.0), b.FAdd(scaled, adj)))
	qi := b.FToS(clamped)
	qByte := b.AndU32(b.Bitcast(b.TypeU32, qi), b.ConstU32(0xFF))
	b1 := b.SubgroupShuffleXorU32(qByte, b.ConstU32(1))
	p2 := b.OrU32(qByte, b.ShlU32(b1, b.ConstU32(8)))
	hi2 := b.SubgroupShuffleXorU32(p2, b.ConstU32(2))
	p4 := b.OrU32(p2, b.ShlU32(hi2, b.ConstU32(16)))

	b.If(inBounds, func() {
		b.If(b.IEq(subLane, b.ConstU32(0)), func() {
			b.StoreBufU32(bufActU32, outBlk, b.Bitcast(b.TypeU32, d))
		})
		b.If(b.IEq(b.AndU32(subLane, b.ConstU32(3)), b.ConstU32(0)), func() {
			g := b.ShrU32(subLane, b.ConstU32(2))
			b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.IAddU32(g, b.ConstU32(1))), p4)
		})
	})
}

// =========================================================================
// True Streaming FlashAttention-2 (Online Softmax, O(1) Scratch, Split-K, Sliding Window, Soft-Cap!)
// Supports:
//   - F32, F16, and Q8_0 KV Cache (reads directly from unified bufAct!)
//   - Zero O(maxSeq) att[] scratch buffer — scales effortlessly to 32K–128K context!
//   - Single-token decode (dynamic seqLen via dynOff) AND Causal Batched Prefill (WorkgroupID.y = b)!
//   - Split-K parallelism across sequence length (WorkgroupID.z = splitIdx in [0..numSplits-1])!
//   - Sliding-Window Attention (slidingWindow > 0) and Gemma-2 Attention Logit Soft-Capping (softCap > 0)!
//   - Fused Q8_0 output quantization (quantOut=true when splitK=false) for zero-barrier AttnO DP4A!
//
// Push Constants (18 x uint32 = 72 bytes):
//   [0]  qOff           (float32 base of Q[batch, nHeads*headDim])
//   [1]  kCacheOff      (word base of kCache in bufAct)
//   [2]  vCacheOff      (word base of vCache in bufAct)
//   [3]  outOff         (float32 base of output xb2[batch, nHeads*headDim]; 0xFFFFFFFF skips f32 write when quantOut)
//   [4]  outQ8WordOff   (uint32 word base of Q8_0 output when quantOut=true; or splitScratchOff when splitK=true!)
//   [5]  layerWordBase  (layer * maxSeq * rowWords)
//   [6]  rowWords       (kvDType.RowWords(kvDim))
//   [7]  nHeads
//   [8]  headDim        (multiple of 32, <= 256)
//   [9]  kvMul          (nHeads / nKVHeads)
//   [10] baseSeqLen     (static seqLen for b=0; actual seqLen for batch b is baseSeqLen + b)
//   [11] scaleBits      (float32bits(1/sqrt(headDim)))
//   [12] slidingWindow  (0 = full causal attention; >0 = attend only to last slidingWindow tokens!)
//   [13] softCapBits    (0 = disabled; >0 = float32bits(attnSoftCap) for Gemma-2!)
//   [14] dynOff         (0xFFFFFFFF = use [10]+b; else reads seqLen from bufActU32[dynOff+2])
//   [15] numSplits      (1 for standard FlashAttention-2; >1 for FlashDecoding Split-K!)
//   [16] unused
//   [17] unused
// Dispatch: (nHeads, batchSize, numSplits)
// =========================================================================

func EmitFlashAttention2(kvDType kvcache.DType, wgSize uint32, useSubgroup bool, quantOut bool, splitK bool) []uint32 {
	// FlashAttention-2 tile size equals wgSize (64 keys per online softmax tile!)
	// For DTypeQ8_0 KV cache, quantize Q ONCE into fast SLM Q8_0 blocks and compute Q*K^T
	// via hardware DP4A (OpSDotAccSat) — 16x fewer ALU ops per key than scalar int8 unpacking!
	useQ8DP4A := kvDType == kvcache.DTypeQ8_0 && useSubgroup
	useTurbo4 := kvDType == kvcache.DTypeTurbo4
	useTurbo4DP4A := useTurbo4 && useSubgroup
	b := NewBuilder(wgSize, 1, quantOut || useQ8DP4A || useTurbo4)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(18)

	var sQ, sQ8, sTurboLUT, sTurboPair uint32
	if useQ8DP4A || useTurbo4DP4A {
		sQ8 = b.AddSharedU32(8 * kvcache.Q8KVBlockWords) // Up to headDim=256 (8 blocks x 9 u32 words = 288 B SLM!)
	} else {
		sQ = b.AddSharedF32(256) // Q[h, 0..headDim-1] cached in fast SLM!
	}
	if useTurbo4 {
		sTurboLUT = b.AddSharedF32(16) // 16-entry Lloyd-Max Gaussian codebook in 64 B SLM (for V dequant)
	}
	if useTurbo4DP4A {
		sTurboPair = b.AddSharedU32(256) // 256-entry 2-nibble -> packed int8x2 LUT in 1 KiB SLM (for DP4A Q*K^T!)
	}
	sOut := b.AddSharedF32(256)       // Running unnormalized output O[0..headDim-1] in SLM!
	sScores := b.AddSharedF32(wgSize) // Tile attention scores / probs [0..wgSize-1]
	var sRed uint32
	if !useSubgroup {
		sRed = b.AddSharedF32(wgSize)
	}

	wgID := b.WorkgroupID()
	h := b.ExtractU32(wgID, 0)
	batchIdx := b.ExtractU32(wgID, 1)
	splitIdx := b.ExtractU32(wgID, 2)
	lane := b.ExtractU32(b.LocalInvocationID(), 0)

	qOff := b.LoadPushU32(0)
	kCacheOff := b.LoadPushU32(1)
	vCacheOff := b.LoadPushU32(2)
	outOff := b.LoadPushU32(3)
	auxOff := b.LoadPushU32(4) // outQ8WordOff (if quantOut) or splitScratchOff (if splitK)
	layerWordBase := b.LoadPushU32(5)
	rowWords := b.LoadPushU32(6)
	nHeads := b.LoadPushU32(7)
	headDim := b.LoadPushU32(8)
	kvMul := b.LoadPushU32(9)
	baseSeqLen := b.LoadPushU32(10)
	scale := b.LoadPushF32(11)
	slidingWin := b.LoadPushU32(12)
	softCapBits := b.LoadPushU32(13)
	softCap := b.Bitcast(b.TypeF32, softCapBits)
	dynOff := b.LoadPushU32(14)
	numSplits := b.LoadPushU32(15)
	seqKVSlotStride := b.LoadPushU32(16)

	// Multi-sequence mode (seqKVSlotStride > 0): each batchIdx attends ONLY to its own KV slice
	// starting at layerWordBase + batchIdx * seqKVSlotStride * rowWords!
	isMultiSeq := b.INe(seqKVSlotStride, b.ConstU32(0))
	layerWordBase = b.IAddU32(layerWordBase, b.IMulU32(b.IMulU32(batchIdx, seqKVSlotStride), rowWords))

	// Determine effective seqLen for this (head, batchIdx)
	staticSeqLen := b.Select(b.TypeU32, isMultiSeq, baseSeqLen, b.IAddU32(baseSeqLen, batchIdx))
	seqLenVar := b.LocalVarU32(staticSeqLen)
	b.If(b.INe(dynOff, b.ConstU32(0xFFFFFFFF)), func() {
		b.StoreVar(seqLenVar, b.LoadBufU32(bufActU32, b.IAddU32(dynOff, b.ConstU32(2))))
	})
	seqLen := b.LoadVar(b.TypeU32, seqLenVar)

	// Apply Sliding-Window Attention start bound: winStart = (slidingWin > 0 && seqLen > slidingWin) ? seqLen - slidingWin : 0
	winStartVar := b.LocalVarU32(b.ConstU32(0))
	b.If(b.UGt(slidingWin, b.ConstU32(0)), func() {
		b.If(b.UGt(seqLen, slidingWin), func() {
			b.StoreVar(winStartVar, b.ISubU32(seqLen, slidingWin))
		})
	})
	winStart := b.LoadVar(b.TypeU32, winStartVar)

	// Partition [winStart, seqLen) across Split-K splits if splitK=true
	tLoVar := b.LocalVarU32(winStart)
	tHiVar := b.LocalVarU32(seqLen)
	if splitK {
		totalLen := b.ISubU32(seqLen, winStart)
		perSplit := b.UDiv(b.ISubU32(b.IAddU32(totalLen, numSplits), b.ConstU32(1)), numSplits)
		sLo := b.IAddU32(winStart, b.IMulU32(splitIdx, perSplit))
		sHi := b.IAddU32(sLo, perSplit)
		sLoClamped := b.Select(b.TypeU32, b.ULt(sLo, seqLen), sLo, seqLen)
		sHiClamped := b.Select(b.TypeU32, b.ULt(sHi, seqLen), sHi, seqLen)
		b.StoreVar(tLoVar, sLoClamped)
		b.StoreVar(tHiVar, sHiClamped)
	}
	tLo := b.LoadVar(b.TypeU32, tLoVar)
	tHi := b.LoadVar(b.TypeU32, tHiVar)

	kvHead := b.UDiv(h, kvMul)
	qStrideTok := b.IMulU32(nHeads, headDim)
	qHeadBase := b.IAddU32(qOff, b.IAddU32(b.IMulU32(batchIdx, qStrideTok), b.IMulU32(h, headDim)))
	outHeadBase := b.IAddU32(outOff, b.IAddU32(b.IMulU32(batchIdx, qStrideTok), b.IMulU32(h, headDim)))
	halfHead := b.ShrU32(headDim, b.ConstU32(1))
	headBlks := b.ShrU32(headDim, b.ConstU32(5))

	var kvHeadWordOff uint32
	switch kvDType {
	case kvcache.DTypeF16:
		kvHeadWordOff = b.IMulU32(kvHead, halfHead)
	case kvcache.DTypeQ8_0:
		kvHeadWordOff = b.IMulU32(kvHead, b.IMulU32(headBlks, b.ConstU32(kvcache.Q8KVBlockWords)))
	case kvcache.DTypeTurbo4:
		kvHeadWordOff = b.IMulU32(kvHead, b.IMulU32(headBlks, b.ConstU32(kvcache.Turbo4KVBlockWords)))
	default:
		kvHeadWordOff = b.IMulU32(kvHead, headDim)
	}

	// Preload Q[b, h, 0..headDim-1] into fast SLM (or directly quantize Q ONCE into SLM Q8_0 for DP4A,
	// or Hadamard-rotate Q ONCE via FWHT32 for Turbo4!) and zero-initialize running O[0..headDim-1]!
	if useTurbo4 {
		// Initialize 16-entry Lloyd-Max float codebook in SLM (lanes 0..15 in parallel!)
		b.If(b.IEq(lane, b.ConstU32(0)), func() {
			for i := 0; i < 16; i++ {
				b.StoreSharedF32(sTurboLUT, b.ConstU32(uint32(i)), b.ConstF32(kernel.Turbo4Centroids[i]))
			}
		})
		if useTurbo4DP4A {
			// Populate 256-entry 2-nibble -> packed int8x2 LUT in SLM in parallel across 64 lanes (4 entries/lane)!
			// Centroids scaled by 127 / 2.732596 = 46.47595 for hardware OpSDotAccSat DP4A!
			b.BarrierWorkgroup()
			b.ForU32(lane, b.ConstU32(256), b.ConstU32(wgSize), func(pair uint32) {
				lo := b.AndU32(pair, b.ConstU32(0xF))
				hi := b.ShrU32(pair, b.ConstU32(4))
				fLo := b.FMul(b.LoadSharedF32(sTurboLUT, lo), b.ConstF32(127.0/2.732596))
				fHi := b.FMul(b.LoadSharedF32(sTurboLUT, hi), b.ConstF32(127.0/2.732596))
				adjLo := b.Select(b.TypeF32, b.FGt(fLo, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
				adjHi := b.Select(b.TypeF32, b.FGt(fHi, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
				qLo := b.AndU32(b.Bitcast(b.TypeU32, b.FToS(b.FAdd(fLo, adjLo))), b.ConstU32(0xFF))
				qHi := b.AndU32(b.Bitcast(b.TypeU32, b.FToS(b.FAdd(fHi, adjHi))), b.ConstU32(0xFF))
				b.StoreSharedU32(sTurboPair, pair, b.OrU32(qLo, b.ShlU32(qHi, b.ConstU32(8))))
			})
		}
		b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
			b.StoreSharedF32(sOut, d, b.ConstF32(0.0))
		})
		// Load Q and apply orthogonal FWHT32 ONCE via 5 SubgroupShuffleXor ops!
		subLane := b.AndU32(lane, b.ConstU32(31))
		halfWave := b.ShrU32(lane, b.ConstU32(5))
		b.ForU32(b.ConstU32(0), headBlks, b.ConstU32(2), func(blkPair uint32) {
			lb := b.IAddU32(blkPair, halfWave)
			inRange := b.ULt(lb, headBlks)
			dIdx := b.IAddU32(b.ShlU32(lb, b.ConstU32(5)), subLane)
			safeOff := b.Select(b.TypeU32, inRange, b.IAddU32(qHeadBase, dIdx), qHeadBase)
			xVal := b.Select(b.TypeF32, inRange, b.LoadBufF32(bufActF32, safeOff), b.ConstF32(0.0))
			xRot := emitFWHT32Subgroup(b, xVal, subLane, true)
			if useTurbo4DP4A {
				// Quantize rotated Q_rot ONCE into sQ8 (incorporating 2.732596/127.0 factor directly into dq!)
				amax := b.FAbs(xRot)
				for mask := uint32(16); mask >= 1; mask >>= 1 {
					amax = b.FMax(amax, b.SubgroupShuffleXor(amax, b.ConstU32(mask)))
				}
				dScale := b.FMul(amax, b.ConstF32((1.0/127.0)*(2.732596/127.0)))
				invD := b.Select(b.TypeF32, b.FGt(amax, b.ConstF32(0.0)), b.FDiv(b.ConstF32(127.0), amax), b.ConstF32(0.0))
				scaled := b.FMul(xRot, invD)
				adj := b.Select(b.TypeF32, b.FGt(scaled, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
				clamped := b.FMax(b.ConstF32(-127.0), b.FMin(b.ConstF32(127.0), b.FAdd(scaled, adj)))
				qi := b.FToS(clamped)
				qByte := b.AndU32(b.Bitcast(b.TypeU32, qi), b.ConstU32(0xFF))
				b1 := b.SubgroupShuffleXorU32(qByte, b.ConstU32(1))
				p2 := b.OrU32(qByte, b.ShlU32(b1, b.ConstU32(8)))
				hi2 := b.SubgroupShuffleXorU32(p2, b.ConstU32(2))
				p4 := b.OrU32(p2, b.ShlU32(hi2, b.ConstU32(16)))
				b.If(inRange, func() {
					qBlkW := b.IMulU32(lb, b.ConstU32(kvcache.Q8KVBlockWords))
					b.If(b.IEq(subLane, b.ConstU32(0)), func() {
						b.StoreSharedU32(sQ8, qBlkW, b.Bitcast(b.TypeU32, dScale))
					})
					b.If(b.IEq(b.AndU32(subLane, b.ConstU32(3)), b.ConstU32(0)), func() {
						g := b.ShrU32(subLane, b.ConstU32(2))
						b.StoreSharedU32(sQ8, b.IAddU32(qBlkW, b.IAddU32(g, b.ConstU32(1))), p4)
					})
				})
			} else {
				b.If(inRange, func() {
					b.StoreSharedF32(sQ, dIdx, xRot)
				})
			}
		})
	} else if useQ8DP4A {
		b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
			b.StoreSharedF32(sOut, d, b.ConstF32(0.0))
		})
		// Quantize Q into Q8_0 blocks inside sQ8 using two 32-lane sub-waves in parallel (0 extra barriers!)
		subLane := b.AndU32(lane, b.ConstU32(31))
		halfWave := b.ShrU32(lane, b.ConstU32(5))
		b.ForU32(b.ConstU32(0), headBlks, b.ConstU32(2), func(blkPair uint32) {
			lb := b.IAddU32(blkPair, halfWave)
			inRange := b.ULt(lb, headBlks)
			dIdx := b.IAddU32(b.ShlU32(lb, b.ConstU32(5)), subLane)
			safeOff := b.Select(b.TypeU32, inRange, b.IAddU32(qHeadBase, dIdx), qHeadBase)
			xVal := b.Select(b.TypeF32, inRange, b.LoadBufF32(bufActF32, safeOff), b.ConstF32(0.0))

			amax := b.FAbs(xVal)
			for mask := uint32(16); mask >= 1; mask >>= 1 {
				amax = b.FMax(amax, b.SubgroupShuffleXor(amax, b.ConstU32(mask)))
			}
			dScale := b.FMul(amax, b.ConstF32(1.0/127.0))
			invD := b.Select(b.TypeF32, b.FGt(amax, b.ConstF32(0.0)), b.FDiv(b.ConstF32(127.0), amax), b.ConstF32(0.0))
			scaled := b.FMul(xVal, invD)
			adj := b.Select(b.TypeF32, b.FGt(scaled, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
			clamped := b.FMax(b.ConstF32(-127.0), b.FMin(b.ConstF32(127.0), b.FAdd(scaled, adj)))
			qi := b.FToS(clamped)

			qByte := b.AndU32(b.Bitcast(b.TypeU32, qi), b.ConstU32(0xFF))
			b1 := b.SubgroupShuffleXorU32(qByte, b.ConstU32(1))
			p2 := b.OrU32(qByte, b.ShlU32(b1, b.ConstU32(8)))
			hi2 := b.SubgroupShuffleXorU32(p2, b.ConstU32(2))
			p4 := b.OrU32(p2, b.ShlU32(hi2, b.ConstU32(16)))

			b.If(inRange, func() {
				qBlkW := b.IMulU32(lb, b.ConstU32(kvcache.Q8KVBlockWords))
				b.If(b.IEq(subLane, b.ConstU32(0)), func() {
					b.StoreSharedU32(sQ8, qBlkW, b.Bitcast(b.TypeU32, dScale))
				})
				b.If(b.IEq(b.AndU32(subLane, b.ConstU32(3)), b.ConstU32(0)), func() {
					g := b.ShrU32(subLane, b.ConstU32(2))
					b.StoreSharedU32(sQ8, b.IAddU32(qBlkW, b.IAddU32(g, b.ConstU32(1))), p4)
				})
			})
		})
	} else {
		b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
			b.StoreSharedF32(sQ, d, b.LoadBufF32(bufActF32, b.IAddU32(qHeadBase, d)))
			b.StoreSharedF32(sOut, d, b.ConstF32(0.0))
		})
	}
	b.BarrierWorkgroup()

	mVar := b.LocalVarF32(b.ConstF32(-1e30))
	lVar := b.LocalVarF32(b.ConstF32(0.0))

	// Helper reductions over wgSize
	reduceMax := func(v uint32) uint32 {
		if useSubgroup {
			return b.SubgroupFMax(v)
		}
		b.StoreSharedF32(sRed, lane, v)
		b.BarrierWorkgroup()
		for s := wgSize >> 1; s >= 1; s >>= 1 {
			b.If(b.ULt(lane, b.ConstU32(s)), func() {
				b.StoreSharedF32(sRed, lane, b.FMax(b.LoadSharedF32(sRed, lane), b.LoadSharedF32(sRed, b.IAddU32(lane, b.ConstU32(s)))))
			})
			b.BarrierWorkgroup()
		}
		return b.LoadSharedF32(sRed, b.ConstU32(0))
	}
	reduceSum := func(v uint32) uint32 {
		if useSubgroup {
			return b.SubgroupFAdd(v)
		}
		b.StoreSharedF32(sRed, lane, v)
		b.BarrierWorkgroup()
		for s := wgSize >> 1; s >= 1; s >>= 1 {
			b.If(b.ULt(lane, b.ConstU32(s)), func() {
				b.StoreSharedF32(sRed, lane, b.FAdd(b.LoadSharedF32(sRed, lane), b.LoadSharedF32(sRed, b.IAddU32(lane, b.ConstU32(s)))))
			})
			b.BarrierWorkgroup()
		}
		return b.LoadSharedF32(sRed, b.ConstU32(0))
	}

	// ---- Online FlashAttention-2 Main Loop: streams tiles of wgSize (64) keys/values! ----
	b.ForU32(tLo, tHi, b.ConstU32(wgSize), func(tBase uint32) {
		t := b.IAddU32(tBase, lane)
		validT := b.ULt(t, tHi)

		// Phase A: Compute Q * K[t] * scale in parallel across 64 keys
		scoreVar := b.LocalVarF32(b.ConstF32(-1e30))
		b.If(validT, func() {
			tWordBase := b.IAddU32(layerWordBase, b.IAddU32(b.IMulU32(t, rowWords), kvHeadWordOff))
			dot := b.LocalVarF32(b.ConstF32(0))
			switch kvDType {
			case kvcache.DTypeF16:
				kPtr := b.IAddU32(kCacheOff, tWordBase)
				b.ForU32(b.ConstU32(0), halfHead, b.ConstU32(1), func(p uint32) {
					kv2 := b.UnpackHalf2x16(b.LoadBufU32(bufActU32, b.IAddU32(kPtr, p)))
					d0 := b.ShlU32(p, b.ConstU32(1))
					q0 := b.LoadSharedF32(sQ, d0)
					q1 := b.LoadSharedF32(sQ, b.IAddU32(d0, b.ConstU32(1)))
					cur := b.LoadVar(b.TypeF32, dot)
					cur = b.Fma(q0, b.ExtractF32(kv2, 0), cur)
					cur = b.Fma(q1, b.ExtractF32(kv2, 1), cur)
					b.StoreVar(dot, cur)
				})
			case kvcache.DTypeQ8_0:
				kPtr := b.IAddU32(kCacheOff, tWordBase)
				if useQ8DP4A {
					// Hardware DP4A (OpSDotAccSat) quantized FlashAttention: 8 DP4A ops per 32 dims!
					b.ForU32(b.ConstU32(0), headBlks, b.ConstU32(1), func(lb uint32) {
						blkW := b.IAddU32(kPtr, b.IMulU32(lb, b.ConstU32(kvcache.Q8KVBlockWords)))
						qBlkW := b.IMulU32(lb, b.ConstU32(kvcache.Q8KVBlockWords))
						dk := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, blkW))
						dq := b.Bitcast(b.TypeF32, b.LoadSharedU32(sQ8, qBlkW))
						accI := b.ConstI32(0)
						for g := uint32(0); g < 8; g++ {
							kw := b.LoadBufU32(bufActU32, b.IAddU32(blkW, b.ConstU32(1+g)))
							qw := b.LoadSharedU32(sQ8, b.IAddU32(qBlkW, b.ConstU32(1+g)))
							accI = b.SDotAcc4x8(kw, qw, accI)
						}
						b.StoreVar(dot, b.Fma(b.FMul(dk, dq), b.SToF(accI), b.LoadVar(b.TypeF32, dot)))
					})
				} else {
					b.ForU32(b.ConstU32(0), headBlks, b.ConstU32(1), func(lb uint32) {
						blkW := b.IAddU32(kPtr, b.IMulU32(lb, b.ConstU32(kvcache.Q8KVBlockWords)))
						dk := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, blkW))
						qBaseD := b.ShlU32(lb, b.ConstU32(5))
						sub := b.ConstF32(0)
						for g := uint32(0); g < 8; g++ {
							qw := b.LoadBufU32(bufActU32, b.IAddU32(blkW, b.ConstU32(1+g)))
							for c := uint32(0); c < 4; c++ {
								qi := b.SToF(b.SExtractI32(qw, b.ConstU32(c*8), b.ConstU32(8)))
								qv := b.LoadSharedF32(sQ, b.IAddU32(qBaseD, b.ConstU32(g*4+c)))
								sub = b.Fma(qi, qv, sub)
							}
						}
						b.StoreVar(dot, b.Fma(dk, sub, b.LoadVar(b.TypeF32, dot)))
					})
				}
			case kvcache.DTypeTurbo4:
				// TurboQuant 4-bit dot directly in Hadamard-rotated domain: 5 u32 words (20 B) per 32 dims!
				kPtr := b.IAddU32(kCacheOff, tWordBase)
				if useTurbo4DP4A {
					// Hardware DP4A (OpSDotAccSat) TurboQuant: 2-nibble SLM LUT -> 8 DP4A ops per 32 dims!
					b.ForU32(b.ConstU32(0), headBlks, b.ConstU32(1), func(lb uint32) {
						blkW := b.IAddU32(kPtr, b.IMulU32(lb, b.ConstU32(kvcache.Turbo4KVBlockWords)))
						qBlkW := b.IMulU32(lb, b.ConstU32(kvcache.Q8KVBlockWords))
						sigmaK := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, blkW))
						dq := b.Bitcast(b.TypeF32, b.LoadSharedU32(sQ8, qBlkW))
						accI := b.ConstI32(0)
						for g := uint32(0); g < 4; g++ {
							pw := b.LoadBufU32(bufActU32, b.IAddU32(blkW, b.ConstU32(1+g)))
							p0 := b.LoadSharedU32(sTurboPair, b.AndU32(pw, b.ConstU32(0xFF)))
							p1 := b.LoadSharedU32(sTurboPair, b.AndU32(b.ShrU32(pw, b.ConstU32(8)), b.ConstU32(0xFF)))
							kw0 := b.OrU32(p0, b.ShlU32(p1, b.ConstU32(16)))
							qw0 := b.LoadSharedU32(sQ8, b.IAddU32(qBlkW, b.ConstU32(1+g*2)))
							accI = b.SDotAcc4x8(kw0, qw0, accI)

							p2 := b.LoadSharedU32(sTurboPair, b.AndU32(b.ShrU32(pw, b.ConstU32(16)), b.ConstU32(0xFF)))
							p3 := b.LoadSharedU32(sTurboPair, b.ShrU32(pw, b.ConstU32(24)))
							kw1 := b.OrU32(p2, b.ShlU32(p3, b.ConstU32(16)))
							qw1 := b.LoadSharedU32(sQ8, b.IAddU32(qBlkW, b.ConstU32(2+g*2)))
							accI = b.SDotAcc4x8(kw1, qw1, accI)
						}
						b.StoreVar(dot, b.Fma(b.FMul(sigmaK, dq), b.SToF(accI), b.LoadVar(b.TypeF32, dot)))
					})
				} else {
					b.ForU32(b.ConstU32(0), headBlks, b.ConstU32(1), func(lb uint32) {
						blkW := b.IAddU32(kPtr, b.IMulU32(lb, b.ConstU32(kvcache.Turbo4KVBlockWords)))
						sigmaK := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, blkW))
						qBaseD := b.ShlU32(lb, b.ConstU32(5))
						sub := b.ConstF32(0)
						for g := uint32(0); g < 4; g++ {
							pw := b.LoadBufU32(bufActU32, b.IAddU32(blkW, b.ConstU32(1+g)))
							for c := uint32(0); c < 8; c++ {
								nib := b.AndU32(b.ShrU32(pw, b.ConstU32(c*4)), b.ConstU32(0xF))
								kv := b.LoadSharedF32(sTurboLUT, nib)
								qv := b.LoadSharedF32(sQ, b.IAddU32(qBaseD, b.ConstU32(g*8+c)))
								sub = b.Fma(kv, qv, sub)
							}
						}
						b.StoreVar(dot, b.Fma(sigmaK, sub, b.LoadVar(b.TypeF32, dot)))
					})
				}
			default: // F32
				kPtr := b.IAddU32(kCacheOff, tWordBase)
				b.ForU32(b.ConstU32(0), headDim, b.ConstU32(1), func(d uint32) {
					qv := b.LoadSharedF32(sQ, d)
					kv := b.LoadBufF32(bufActF32, b.IAddU32(kPtr, d))
					b.StoreVar(dot, b.Fma(qv, kv, b.LoadVar(b.TypeF32, dot)))
				})
			}
			sc := b.FMul(b.LoadVar(b.TypeF32, dot), scale)
			// Optional Gemma-2 attention logit soft-capping: cap * tanh(sc / cap)
			b.IfElse(b.INe(softCapBits, b.ConstU32(0)), func() {
				capped := b.FMul(softCap, emitTanh(b, b.FDiv(sc, softCap)))
				b.StoreVar(scoreVar, capped)
			}, func() {
				b.StoreVar(scoreVar, sc)
			})
		})

		// Phase B: Online Softmax Update (O(1) memory, zero global scratch!)
		sc := b.LoadVar(b.TypeF32, scoreVar)
		tileMax := reduceMax(sc)
		mOld := b.LoadVar(b.TypeF32, mVar)
		mNew := b.FMax(mOld, tileMax)
		alpha := b.Exp(b.FSub(mOld, mNew))
		pVal := b.Select(b.TypeF32, validT, b.Exp(b.FSub(sc, mNew)), b.ConstF32(0.0))
		b.StoreSharedF32(sScores, lane, pVal)
		tileSum := reduceSum(pVal)
		b.StoreVar(mVar, mNew)
		b.StoreVar(lVar, b.Fma(b.LoadVar(b.TypeF32, lVar), alpha, tileSum))
		b.BarrierWorkgroup()

		// Phase C: Rescale running O by alpha and accumulate tile's weighted V!
		rem := b.ISubU32(tHi, tBase)
		tileLen := b.Select(b.TypeU32, b.ULt(rem, b.ConstU32(wgSize)), rem, b.ConstU32(wgSize))

		switch kvDType {
		case kvcache.DTypeF16:
			b.ForU32(lane, halfHead, b.ConstU32(wgSize), func(p uint32) {
				d0 := b.ShlU32(p, b.ConstU32(1))
				d1 := b.IAddU32(d0, b.ConstU32(1))
				a0 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d0), alpha))
				a1 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d1), alpha))
				b.ForU32(b.ConstU32(0), tileLen, b.ConstU32(1), func(j uint32) {
					w := b.LoadSharedF32(sScores, j)
					tt := b.IAddU32(tBase, j)
					tWordBase := b.IAddU32(layerWordBase, b.IAddU32(b.IMulU32(tt, rowWords), kvHeadWordOff))
					vv2 := b.UnpackHalf2x16(b.LoadBufU32(bufActU32, b.IAddU32(b.IAddU32(vCacheOff, tWordBase), p)))
					b.StoreVar(a0, b.Fma(w, b.ExtractF32(vv2, 0), b.LoadVar(b.TypeF32, a0)))
					b.StoreVar(a1, b.Fma(w, b.ExtractF32(vv2, 1), b.LoadVar(b.TypeF32, a1)))
				})
				b.StoreSharedF32(sOut, d0, b.LoadVar(b.TypeF32, a0))
				b.StoreSharedF32(sOut, d1, b.LoadVar(b.TypeF32, a1))
			})
		case kvcache.DTypeQ8_0:
			// Packed 4-element-per-lane V accumulation: loads dv & packed int8x4 word ONCE for 4 outputs
			// (4x fewer vCache memory reads + hoisted stride addition!)
			headWords4 := b.ShrU32(headDim, b.ConstU32(2))
			b.ForU32(lane, headWords4, b.ConstU32(wgSize), func(p uint32) {
				d0 := b.ShlU32(p, b.ConstU32(2))
				d1 := b.IAddU32(d0, b.ConstU32(1))
				d2 := b.IAddU32(d0, b.ConstU32(2))
				d3 := b.IAddU32(d0, b.ConstU32(3))
				lb := b.ShrU32(p, b.ConstU32(3))
				wInBlk := b.IAddU32(b.ConstU32(1), b.AndU32(p, b.ConstU32(7)))
				blkOffInHead := b.IMulU32(lb, b.ConstU32(kvcache.Q8KVBlockWords))

				a0 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d0), alpha))
				a1 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d1), alpha))
				a2 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d2), alpha))
				a3 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d3), alpha))
				vBaseVar := b.LocalVarU32(b.IAddU32(vCacheOff, b.IAddU32(layerWordBase, b.IAddU32(b.IMulU32(tBase, rowWords), b.IAddU32(kvHeadWordOff, blkOffInHead)))))
				b.ForU32(b.ConstU32(0), tileLen, b.ConstU32(1), func(j uint32) {
					w := b.LoadSharedF32(sScores, j)
					vBlk := b.LoadVar(b.TypeU32, vBaseVar)
					dv := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, vBlk))
					wd := b.FMul(w, dv)
					vw := b.LoadBufU32(bufActU32, b.IAddU32(vBlk, wInBlk))
					q0 := b.SToF(b.SExtractI32(vw, b.ConstU32(0), b.ConstU32(8)))
					q1 := b.SToF(b.SExtractI32(vw, b.ConstU32(8), b.ConstU32(8)))
					q2 := b.SToF(b.SExtractI32(vw, b.ConstU32(16), b.ConstU32(8)))
					q3 := b.SToF(b.SExtractI32(vw, b.ConstU32(24), b.ConstU32(8)))
					b.StoreVar(a0, b.Fma(wd, q0, b.LoadVar(b.TypeF32, a0)))
					b.StoreVar(a1, b.Fma(wd, q1, b.LoadVar(b.TypeF32, a1)))
					b.StoreVar(a2, b.Fma(wd, q2, b.LoadVar(b.TypeF32, a2)))
					b.StoreVar(a3, b.Fma(wd, q3, b.LoadVar(b.TypeF32, a3)))
					b.StoreVar(vBaseVar, b.IAddU32(vBlk, rowWords))
				})
				b.StoreSharedF32(sOut, d0, b.LoadVar(b.TypeF32, a0))
				b.StoreSharedF32(sOut, d1, b.LoadVar(b.TypeF32, a1))
				b.StoreSharedF32(sOut, d2, b.LoadVar(b.TypeF32, a2))
				b.StoreSharedF32(sOut, d3, b.LoadVar(b.TypeF32, a3))
			})
		case kvcache.DTypeTurbo4:
			// Packed 4-nibble-per-lane V accumulation in rotated space (loads sigma_v & packed word ONCE for 4 outputs!)
			headWords4 := b.ShrU32(headDim, b.ConstU32(2))
			b.ForU32(lane, headWords4, b.ConstU32(wgSize), func(p uint32) {
				d0 := b.ShlU32(p, b.ConstU32(2))
				d1 := b.IAddU32(d0, b.ConstU32(1))
				d2 := b.IAddU32(d0, b.ConstU32(2))
				d3 := b.IAddU32(d0, b.ConstU32(3))
				lb := b.ShrU32(p, b.ConstU32(3))
				wInBlk := b.IAddU32(b.ConstU32(1), b.ShrU32(b.AndU32(p, b.ConstU32(7)), b.ConstU32(1)))
				hiHalf := b.ShlU32(b.AndU32(p, b.ConstU32(1)), b.ConstU32(4)) // 0 or 16 bit shift within u32!
				blkOffInHead := b.IMulU32(lb, b.ConstU32(kvcache.Turbo4KVBlockWords))

				a0 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d0), alpha))
				a1 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d1), alpha))
				a2 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d2), alpha))
				a3 := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d3), alpha))
				vBaseVar := b.LocalVarU32(b.IAddU32(vCacheOff, b.IAddU32(layerWordBase, b.IAddU32(b.IMulU32(tBase, rowWords), b.IAddU32(kvHeadWordOff, blkOffInHead)))))
				b.ForU32(b.ConstU32(0), tileLen, b.ConstU32(1), func(j uint32) {
					w := b.LoadSharedF32(sScores, j)
					vBlk := b.LoadVar(b.TypeU32, vBaseVar)
					sigmaV := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, vBlk))
					ws := b.FMul(w, sigmaV)
					vw := b.ShrU32(b.LoadBufU32(bufActU32, b.IAddU32(vBlk, wInBlk)), hiHalf)
					v0 := b.LoadSharedF32(sTurboLUT, b.AndU32(vw, b.ConstU32(0xF)))
					v1 := b.LoadSharedF32(sTurboLUT, b.AndU32(b.ShrU32(vw, b.ConstU32(4)), b.ConstU32(0xF)))
					v2 := b.LoadSharedF32(sTurboLUT, b.AndU32(b.ShrU32(vw, b.ConstU32(8)), b.ConstU32(0xF)))
					v3 := b.LoadSharedF32(sTurboLUT, b.AndU32(b.ShrU32(vw, b.ConstU32(12)), b.ConstU32(0xF)))
					b.StoreVar(a0, b.Fma(ws, v0, b.LoadVar(b.TypeF32, a0)))
					b.StoreVar(a1, b.Fma(ws, v1, b.LoadVar(b.TypeF32, a1)))
					b.StoreVar(a2, b.Fma(ws, v2, b.LoadVar(b.TypeF32, a2)))
					b.StoreVar(a3, b.Fma(ws, v3, b.LoadVar(b.TypeF32, a3)))
					b.StoreVar(vBaseVar, b.IAddU32(vBlk, rowWords))
				})
				b.StoreSharedF32(sOut, d0, b.LoadVar(b.TypeF32, a0))
				b.StoreSharedF32(sOut, d1, b.LoadVar(b.TypeF32, a1))
				b.StoreSharedF32(sOut, d2, b.LoadVar(b.TypeF32, a2))
				b.StoreSharedF32(sOut, d3, b.LoadVar(b.TypeF32, a3))
			})
		default: // F32
			b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
				acc := b.LocalVarF32(b.FMul(b.LoadSharedF32(sOut, d), alpha))
				b.ForU32(b.ConstU32(0), tileLen, b.ConstU32(1), func(j uint32) {
					w := b.LoadSharedF32(sScores, j)
					tt := b.IAddU32(tBase, j)
					vIdx := b.IAddU32(vCacheOff, b.IAddU32(layerWordBase, b.IAddU32(b.IMulU32(tt, rowWords), b.IAddU32(kvHeadWordOff, d))))
					b.StoreVar(acc, b.Fma(w, b.LoadBufF32(bufActF32, vIdx), b.LoadVar(b.TypeF32, acc)))
				})
				b.StoreSharedF32(sOut, d, b.LoadVar(b.TypeF32, acc))
			})
		}
		b.BarrierWorkgroup()
	})

	// ---- Finalize Output ----
	if useTurbo4 {
		// Apply exact Inverse FWHT32 (R^T) ONCE to sOut[0..headDim-1]!
		// Linearity guarantees R^T(O_rot) works identically for both Split-K and single-split!
		subLane := b.AndU32(lane, b.ConstU32(31))
		halfWave := b.ShrU32(lane, b.ConstU32(5))
		b.ForU32(b.ConstU32(0), headBlks, b.ConstU32(2), func(blkPair uint32) {
			lb := b.IAddU32(blkPair, halfWave)
			inRange := b.ULt(lb, headBlks)
			dIdx := b.IAddU32(b.ShlU32(lb, b.ConstU32(5)), subLane)
			safeD := b.Select(b.TypeU32, inRange, dIdx, b.ConstU32(0))
			xVal := b.Select(b.TypeF32, inRange, b.LoadSharedF32(sOut, safeD), b.ConstF32(0.0))
			xOrig := emitFWHT32Subgroup(b, xVal, subLane, false)
			b.If(inRange, func() {
				b.StoreSharedF32(sOut, dIdx, xOrig)
			})
		})
		b.BarrierWorkgroup()
	}
	if splitK {
		// Write partial (m, l, O[0..headDim-1]) into auxOff[ (h * numSplits + splitIdx) * (headDim + 2) ]
		stride := b.IAddU32(headDim, b.ConstU32(2))
		slot := b.IAddU32(auxOff, b.IMulU32(b.IAddU32(b.IMulU32(h, numSplits), splitIdx), stride))
		b.If(b.IEq(lane, b.ConstU32(0)), func() {
			b.StoreBufF32(bufActF32, slot, b.LoadVar(b.TypeF32, mVar))
			b.StoreBufF32(bufActF32, b.IAddU32(slot, b.ConstU32(1)), b.LoadVar(b.TypeF32, lVar))
		})
		b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
			b.StoreBufF32(bufActF32, b.IAddU32(slot, b.IAddU32(b.ConstU32(2), d)), b.LoadSharedF32(sOut, d))
		})
		return b.Build()
	}

	// Single-split final normalization: O[d] /= lVar
	lFinal := b.LoadVar(b.TypeF32, lVar)
	invL := b.Select(b.TypeF32, b.FGt(lFinal, b.ConstF32(0.0)), b.FDiv(b.ConstF32(1.0), lFinal), b.ConstF32(0.0))
	b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
		val := b.FMul(b.LoadSharedF32(sOut, d), invL)
		if quantOut {
			b.StoreSharedF32(sOut, d, val)
			b.If(b.INe(outOff, b.ConstU32(0xFFFFFFFF)), func() {
				b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d), val)
			})
		} else {
			b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d), val)
		}
	})

	if quantOut {
		b.BarrierWorkgroup()
		halfWG := b.ShrU32(lane, b.ConstU32(5))
		subLane := b.AndU32(lane, b.ConstU32(31))
		blocksPerIter := wgSize / 32
		tokBlkStride := b.IMulU32(nHeads, headBlks)
		headBlkBase := b.IAddU32(b.IMulU32(batchIdx, tokBlkStride), b.IMulU32(h, headBlks))
		loopEnd := b.AndU32(b.IAddU32(headBlks, b.ConstU32(blocksPerIter-1)), b.ConstU32(^(blocksPerIter - 1)))
		b.ForU32(halfWG, loopEnd, b.ConstU32(blocksPerIter), func(lb uint32) {
			inB := b.ULt(lb, headBlks)
			valVar := b.LocalVarF32(b.ConstF32(0))
			b.If(inB, func() {
				dIdx := b.IAddU32(b.ShlU32(lb, b.ConstU32(5)), subLane)
				b.StoreVar(valVar, b.LoadSharedF32(sOut, dIdx))
			})
			val := b.LoadVar(b.TypeF32, valVar)
			amax := b.FAbs(val)
			for mask := uint32(16); mask >= 1; mask >>= 1 {
				amax = b.FMax(amax, b.SubgroupShuffleXor(amax, b.ConstU32(mask)))
			}
			d := b.FMul(amax, b.ConstF32(1.0/127.0))
			invD := b.Select(b.TypeF32, b.FGt(amax, b.ConstF32(0.0)), b.FDiv(b.ConstF32(127.0), amax), b.ConstF32(0.0))
			scaled := b.FMul(val, invD)
			adj := b.Select(b.TypeF32, b.FGt(scaled, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
			clamped := b.FMax(b.ConstF32(-127.0), b.FMin(b.ConstF32(127.0), b.FAdd(scaled, adj)))
			qi := b.FToS(clamped)
			sumQ := qi
			for mask := uint32(16); mask >= 1; mask >>= 1 {
				sumQ = b.IAddI32(sumQ, b.SubgroupShuffleXorI32(sumQ, b.ConstU32(mask)))
			}
			qByte := b.AndU32(b.Bitcast(b.TypeU32, qi), b.ConstU32(0xFF))
			b1 := b.SubgroupShuffleXorU32(qByte, b.ConstU32(1))
			p2 := b.OrU32(qByte, b.ShlU32(b1, b.ConstU32(8)))
			hi2 := b.SubgroupShuffleXorU32(p2, b.ConstU32(2))
			p4 := b.OrU32(p2, b.ShlU32(hi2, b.ConstU32(16)))
			b.If(inB, func() {
				outBlk := b.IAddU32(auxOff, b.IMulU32(b.IAddU32(headBlkBase, lb), b.ConstU32(Q8ActBlockWords)))
				b.If(b.IEq(subLane, b.ConstU32(0)), func() {
					b.StoreBufU32(bufActU32, outBlk, b.Bitcast(b.TypeU32, d))
					b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.ConstU32(1)), b.Bitcast(b.TypeU32, sumQ))
				})
				b.If(b.IEq(b.AndU32(subLane, b.ConstU32(3)), b.ConstU32(0)), func() {
					g := b.ShrU32(subLane, b.ConstU32(2))
					b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.IAddU32(g, b.ConstU32(2))), p4)
				})
			})
		})
	}

	return b.Build()
}

// =========================================================================
// FlashDecoding Split-K Reduction Kernel: merges S partial (m_s, l_s, O_s) splits!
// Push Constants (7 x uint32):
//   [0] splitScratchOff, [1] outOff (0xFFFFFFFF skips f32 write), [2] outQ8WordOff,
//   [3] nHeads, [4] headDim, [5] numSplits, [6] unused
// Dispatch: (nHeads, 1, 1)
// =========================================================================

func EmitFlashAttnReduce(wgSize uint32, useSubgroup bool, quantOut bool) []uint32 {
	b := NewBuilder(wgSize, 1, quantOut)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(7)

	sOut := b.AddSharedF32(256)
	h := b.ExtractU32(b.WorkgroupID(), 0)
	lane := b.ExtractU32(b.LocalInvocationID(), 0)

	splitOff := b.LoadPushU32(0)
	outOff := b.LoadPushU32(1)
	outQ8Off := b.LoadPushU32(2)
	_ = b.LoadPushU32(3)
	headDim := b.LoadPushU32(4)
	numSplits := b.LoadPushU32(5)

	stride := b.IAddU32(headDim, b.ConstU32(2))
	headSplitBase := b.IAddU32(splitOff, b.IMulU32(b.IMulU32(h, numSplits), stride))

	// 1. Find global max mGlobal across all numSplits
	mGlob := b.LocalVarF32(b.ConstF32(-1e30))
	b.ForU32(b.ConstU32(0), numSplits, b.ConstU32(1), func(s uint32) {
		ms := b.LoadBufF32(bufActF32, b.IAddU32(headSplitBase, b.IMulU32(s, stride)))
		b.StoreVar(mGlob, b.FMax(b.LoadVar(b.TypeF32, mGlob), ms))
	})
	gM := b.LoadVar(b.TypeF32, mGlob)

	// 2. Compute global denominator lGlobal = sum_s(l_s * exp(m_s - gM))
	lGlob := b.LocalVarF32(b.ConstF32(0))
	b.ForU32(b.ConstU32(0), numSplits, b.ConstU32(1), func(s uint32) {
		slot := b.IAddU32(headSplitBase, b.IMulU32(s, stride))
		ms := b.LoadBufF32(bufActF32, slot)
		ls := b.LoadBufF32(bufActF32, b.IAddU32(slot, b.ConstU32(1)))
		b.StoreVar(lGlob, b.Fma(ls, b.Exp(b.FSub(ms, gM)), b.LoadVar(b.TypeF32, lGlob)))
	})
	gL := b.LoadVar(b.TypeF32, lGlob)
	invL := b.Select(b.TypeF32, b.FGt(gL, b.ConstF32(0.0)), b.FDiv(b.ConstF32(1.0), gL), b.ConstF32(0.0))

	// 3. Merge O[d] across splits in parallel over d!
	outHeadBase := b.IAddU32(outOff, b.IMulU32(h, headDim))
	b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
		acc := b.LocalVarF32(b.ConstF32(0))
		b.ForU32(b.ConstU32(0), numSplits, b.ConstU32(1), func(s uint32) {
			slot := b.IAddU32(headSplitBase, b.IMulU32(s, stride))
			ms := b.LoadBufF32(bufActF32, slot)
			scaleS := b.Exp(b.FSub(ms, gM))
			os := b.LoadBufF32(bufActF32, b.IAddU32(slot, b.IAddU32(b.ConstU32(2), d)))
			b.StoreVar(acc, b.Fma(scaleS, os, b.LoadVar(b.TypeF32, acc)))
		})
		val := b.FMul(b.LoadVar(b.TypeF32, acc), invL)
		if quantOut {
			b.StoreSharedF32(sOut, d, val)
			b.If(b.INe(outOff, b.ConstU32(0xFFFFFFFF)), func() {
				b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d), val)
			})
		} else {
			b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d), val)
		}
	})

	if quantOut {
		b.BarrierWorkgroup()
		halfWG := b.ShrU32(lane, b.ConstU32(5))
		subLane := b.AndU32(lane, b.ConstU32(31))
		headBlks := b.ShrU32(headDim, b.ConstU32(5))
		blocksPerIter := wgSize / 32
		headBlkBase := b.IMulU32(h, headBlks)
		b.ForU32(halfWG, headBlks, b.ConstU32(blocksPerIter), func(lb uint32) {
			dIdx := b.IAddU32(b.ShlU32(lb, b.ConstU32(5)), subLane)
			val := b.LoadSharedF32(sOut, dIdx)
			outBlk := b.IAddU32(outQ8Off, b.IMulU32(b.IAddU32(headBlkBase, lb), b.ConstU32(Q8ActBlockWords)))
			emitQuantBlockSubgroup(b, bufActU32, val, subLane, outBlk)
		})
	}

	return b.Build()
}
