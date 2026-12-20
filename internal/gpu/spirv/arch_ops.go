package spirv

import (
	"github.com/cdlus/infer/internal/gguf"
)

// =========================================================================
// Architecture Extensions: Gemma 1/2/3, Qwen3, Phi-3/4, Sparse MoE
// =========================================================================

// EmitEmbedLookupWithScale dequantizes token embedding row `token` directly on GPU and
// optionally multiplies by `embedScale` (e.g. sqrt(dim) for Gemma / Gemma 2 / Gemma 3).
// Supports row-sharded embedding tables across <= MaxStorageBufferRange SSBO windows via [tokStart, tokEnd):
// when tokID falls outside [tokStart, tokEnd), the dispatch is a fast no-op!
// Push Constants (8 x uint32 = 32 bytes):
//   [0] embByteOff, [1] embRowBytes, [2] outOff, [3] dim, [4] tokenID, [5] dynOff, [6] tokStart, [7] tokEnd
// Dispatch: (ceil(dim / 64), 1, 1)
func EmitEmbedLookupWithScale(wt gguf.GGMLType, embedScale float32) []uint32 {
	b := NewBuilder(64, 1, false)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(8)

	idx := b.ExtractU32(b.GlobalInvocationID(), 0)
	embOff := b.LoadPushU32(0)
	rowBytes := b.LoadPushU32(1)
	outOff := b.LoadPushU32(2)
	dim := b.LoadPushU32(3)
	tokArg := b.LoadPushU32(4)
	dynOff := b.LoadPushU32(5)
	tokStart := b.LoadPushU32(6)
	tokEnd := b.LoadPushU32(7)

	tokVar := b.LocalVarU32(tokArg)
	b.If(b.INe(dynOff, b.ConstU32(0xFFFFFFFF)), func() {
		b.StoreVar(tokVar, b.LoadBufU32(bufActU32, dynOff))
	})
	tokID := b.LoadVar(b.TypeU32, tokVar)

	b.If(b.ULt(idx, dim), func() {
		b.If(b.ULe(tokStart, tokID), func() {
			b.If(b.ULt(tokID, tokEnd), func() {
				localTok := b.ISubU32(tokID, tokStart)
				rowByte := b.IAddU32(embOff, b.IMulU32(localTok, rowBytes))
				val := emitDequantSingleElem(b, wt, bufW, rowByte, idx, dim)
				if embedScale != 0 && embedScale != 1.0 {
					val = b.FMul(val, b.ConstF32(embedScale))
				}
				b.StoreBufF32(bufActF32, b.IAddU32(outOff, idx), val)
			})
		})
	})
	return b.Build()
}

// EmitPostNormAddResidual computes Gemma 2 / Gemma 3 post-sublayer RMSNorm + residual addition:
//   res[b*dim + i] += RMSNorm(in[b*dim + i], postNormW[i], eps)
// Works for BOTH single-token decode (dispatch (1, 1, 1)) and batched prefill (dispatch (B, 1, 1))!
// Push Constants (6 x uint32):
//   [0] wByteOff, [1] inBaseOff, [2] resBaseOff, [3] dim, [4] epsBits, [5] unused
// Dispatch: (batchSize, 1, 1)
func EmitPostNormAddResidual(subgroupSize uint32) []uint32 {
	const wgSize uint32 = 64
	useSub := subgroupSize >= 32
	if subgroupSize == 0 {
		subgroupSize = 32
	}
	nWaves := wgSize / subgroupSize
	if nWaves < 1 {
		nWaves = 1
	}

	b := NewBuilder(wgSize, 1, false)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	b.AddPushConstantsU32(6)

	var sRed uint32
	if useSub {
		sRed = b.AddSharedF32(nWaves)
	} else {
		sRed = b.AddSharedF32(wgSize)
	}

	batchIdx := b.ExtractU32(b.WorkgroupID(), 0)
	lane := b.ExtractU32(b.LocalInvocationID(), 0)

	wByteOff := b.LoadPushU32(0)
	inBase := b.LoadPushU32(1)
	resBase := b.LoadPushU32(2)
	dim := b.LoadPushU32(3)
	eps := b.LoadPushF32(4)

	inOff := b.IAddU32(inBase, b.IMulU32(batchIdx, dim))
	resOff := b.IAddU32(resBase, b.IMulU32(batchIdx, dim))

	ss := b.LocalVarF32(b.ConstF32(0))
	b.ForU32(lane, dim, b.ConstU32(wgSize), func(i uint32) {
		v := b.LoadBufF32(bufActF32, b.IAddU32(inOff, i))
		b.StoreVar(ss, b.Fma(v, v, b.LoadVar(b.TypeF32, ss)))
	})

	var totalSS uint32
	if useSub {
		wSum := b.SubgroupFAdd(b.LoadVar(b.TypeF32, ss))
		if nWaves == 1 {
			totalSS = wSum
		} else {
			waveID := b.UDiv(lane, b.ConstU32(subgroupSize))
			laneInWave := b.UMod(lane, b.ConstU32(subgroupSize))
			b.If(b.IEq(laneInWave, b.ConstU32(0)), func() {
				b.StoreSharedF32(sRed, waveID, wSum)
			})
			b.BarrierWorkgroup()
			acc := b.ConstF32(0)
			for w := uint32(0); w < nWaves; w++ {
				acc = b.FAdd(acc, b.LoadSharedF32(sRed, b.ConstU32(w)))
			}
			totalSS = acc
		}
	} else {
		b.StoreSharedF32(sRed, lane, b.LoadVar(b.TypeF32, ss))
		b.BarrierWorkgroup()
		for s := wgSize >> 1; s >= 1; s >>= 1 {
			b.If(b.ULt(lane, b.ConstU32(s)), func() {
				a := b.LoadSharedF32(sRed, lane)
				c := b.LoadSharedF32(sRed, b.IAddU32(lane, b.ConstU32(s)))
				b.StoreSharedF32(sRed, lane, b.FAdd(a, c))
			})
			b.BarrierWorkgroup()
		}
		totalSS = b.LoadSharedF32(sRed, b.ConstU32(0))
	}

	invRMS := b.InvSqrt(b.FAdd(b.FDiv(totalSS, b.UToF(dim)), eps))
	wBaseWord := b.ShrU32(wByteOff, b.ConstU32(2))

	b.ForU32(lane, dim, b.ConstU32(wgSize), func(i uint32) {
		v := b.LoadBufF32(bufActF32, b.IAddU32(inOff, i))
		w := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wBaseWord, i)))
		r := b.LoadBufF32(bufActF32, b.IAddU32(resOff, i))
		nv := b.FMul(b.FMul(v, invRMS), w)
		b.StoreBufF32(bufActF32, b.IAddU32(resOff, i), b.FAdd(r, nv))
	})

	return b.Build()
}

// EmitSoftCapLogits applies Gemma-2 final logit soft-capping in-place:
//   logits[i] = cap * tanh(logits[i] / cap)
// Push Constants (4 x uint32): [0] logitsOff, [1] n, [2] capBits, [3] unused
// Dispatch: (ceil(n / 64), 1, 1)
func EmitSoftCapLogits() []uint32 {
	b := NewBuilder(64, 1, false)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	b.AddPushConstantsU32(4)

	idx := b.ExtractU32(b.GlobalInvocationID(), 0)
	logitsOff := b.LoadPushU32(0)
	n := b.LoadPushU32(1)
	capF := b.LoadPushF32(2)

	b.If(b.ULt(idx, n), func() {
		addr := b.IAddU32(logitsOff, idx)
		v := b.LoadBufF32(bufActF32, addr)
		capped := b.FMul(capF, emitTanh(b, b.FDiv(v, capF)))
		b.StoreBufF32(bufActF32, addr, capped)
	})
	return b.Build()
}

// EmitFusedGateUpAct computes out[row] = act(dot(W_gate[row], x)) * dot(W_up[row], x) in ONE dispatch!
// Supports BOTH ActSiLU (SwiGLU: Llama/Qwen/Mistral/Phi) and ActGeLU (GeGLU: Gemma 1/2/3)!
// Push Constants (8 x uint32):
//   [0] wGateByteOff, [1] wUpByteOff, [2] gRB, [3] uRB, [4] N, [5] K, [6] xOff, [7] outOff
func EmitFusedGateUpAct(gateType, upType gguf.GGMLType, act ActivationKind, cfg WaveConfig) []uint32 {
	useDP4A := cfg.UseDP4A && SupportsDP4A(gateType) && SupportsDP4A(upType)
	useVec4 := useDP4A && allVec4Weights(gateType, upType)
	b := NewBuilder(cfg.ThreadsPerRow, cfg.RowsPerWG, useDP4A)
	var bufW uint32
	if useVec4 {
		bufW = b.AddStorageBufferUVec4(0)
	} else {
		bufW = b.AddStorageBufferU32(0)
	}
	bufActF32 := b.AddStorageBufferF32(1)
	var bufActU32 uint32
	if useDP4A {
		bufActU32 = b.AddStorageBufferU32(2)
	}
	b.AddPushConstantsU32(8)

	var shared uint32
	if !cfg.UseSubgroupOps || cfg.ThreadsPerRow > cfg.SubgroupSize {
		shared = b.AddSharedF32(cfg.ThreadsPerRow * cfg.RowsPerWG)
	}
	var sIQ4 uint32
	if useDP4A && needsIQ4Shared(gateType, upType) {
		sIQ4 = b.AddSharedU32(256)
		emitInitIQ4LUTShared(b, sIQ4, cfg.ThreadsPerRow*cfg.RowsPerWG)
	}

	wgID := b.ExtractU32(b.WorkgroupID(), 0)
	lid := b.LocalInvocationID()
	lane := b.ExtractU32(lid, 0)
	rowInWG := b.ExtractU32(lid, 1)
	row := b.IAddU32(b.IMulU32(wgID, b.ConstU32(cfg.RowsPerWG)), rowInWG)

	wGateOff := b.LoadPushU32(0)
	wUpOff := b.LoadPushU32(1)
	gRB := b.LoadPushU32(2)
	uRB := b.LoadPushU32(3)
	nVal := b.LoadPushU32(4)
	kVal := b.LoadPushU32(5)
	xOff := b.LoadPushU32(6)
	outOff := b.LoadPushU32(7)

	gPart := b.LocalVarF32(b.ConstF32(0))
	uPart := b.LocalVarF32(b.ConstF32(0))
	b.If(b.ULt(row, nVal), func() {
		gRow := b.IAddU32(wGateOff, b.IMulU32(row, gRB))
		uRow := b.IAddU32(wUpOff, b.IMulU32(row, uRB))
		if useVec4 && gateType == upType {
			res := emitMultiRowDotSOA16(b, gateType, bufW, true, bufActU32, []uint32{gRow, uRow}, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow))
			b.StoreVar(gPart, res[0])
			b.StoreVar(uPart, res[1])
		} else if useVec4 {
			b.StoreVar(gPart, emitMultiRowDotSOA16(b, gateType, bufW, true, bufActU32, []uint32{gRow}, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow))[0])
			b.StoreVar(uPart, emitMultiRowDotSOA16(b, upType, bufW, true, bufActU32, []uint32{uRow}, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow))[0])
		} else if useDP4A && gateType == upType {
			// Single K-loop: loads xQ8 ONCE for BOTH W_gate and W_up simultaneously!
			res := emitMultiRowDotDP4A(b, gateType, bufW, bufActU32, []uint32{gRow, uRow}, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow), sIQ4)
			b.StoreVar(gPart, res[0])
			b.StoreVar(uPart, res[1])
		} else {
			b.StoreVar(gPart, emitRowDot(b, gateType, useDP4A, bufW, bufActF32, bufActU32, gRow, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow)))
			b.StoreVar(uPart, emitRowDot(b, upType, useDP4A, bufW, bufActF32, bufActU32, uRow, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow)))
		}
	})

	gSum := emitRowReduce(b, b.LoadVar(b.TypeF32, gPart), lane, rowInWG, cfg, shared)
	uSum := emitRowReduce(b, b.LoadVar(b.TypeF32, uPart), lane, rowInWG, cfg, shared)

	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		b.If(b.ULt(row, nVal), func() {
			a := emitActivation(b, act, gSum)
			b.StoreBufF32(bufActF32, b.IAddU32(outOff, row), b.FMul(a, uSum))
		})
	})

	return b.Build()
}

// EmitFusedGateUpActQuant triple-composes Gate + Up + (SiLU|GeLU) + Q8_0 activation quantization!
// Push Constants (8 x uint32):
//   [0] wGateByteOff, [1] wUpByteOff, [2] gRB, [3] uRB, [4] N (mult of 32), [5] K, [6] xOff, [7] outQ8WordOff
func EmitFusedGateUpActQuant(gateType, upType gguf.GGMLType, act ActivationKind, cfg WaveConfig) []uint32 {
	useDP4A := cfg.UseDP4A && SupportsDP4A(gateType) && SupportsDP4A(upType)
	useVec4 := useDP4A && allVec4Weights(gateType, upType)
	qCfg := WaveConfig{
		ThreadsPerRow:  8,
		RowsPerWG:      32,
		SubgroupSize:   cfg.SubgroupSize,
		UseSubgroupOps: cfg.UseSubgroupOps,
		UseDP4A:        useDP4A,
	}
	b := NewBuilder(qCfg.ThreadsPerRow, qCfg.RowsPerWG, true)
	var bufW uint32
	if useVec4 {
		bufW = b.AddStorageBufferUVec4(0)
	} else {
		bufW = b.AddStorageBufferU32(0)
	}
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(8)

	var sharedRed uint32
	if !qCfg.UseSubgroupOps || qCfg.ThreadsPerRow > qCfg.SubgroupSize {
		sharedRed = b.AddSharedF32(qCfg.ThreadsPerRow * qCfg.RowsPerWG)
	}
	sOut := b.AddSharedF32(32)
	var sIQ4 uint32
	if useDP4A && needsIQ4Shared(gateType, upType) {
		sIQ4 = b.AddSharedU32(256)
		emitInitIQ4LUTShared(b, sIQ4, qCfg.ThreadsPerRow*qCfg.RowsPerWG)
	}

	wgID := b.ExtractU32(b.WorkgroupID(), 0)
	lid := b.LocalInvocationID()
	lane := b.ExtractU32(lid, 0)
	rowInWG := b.ExtractU32(lid, 1)
	localIdx := b.LocalInvocationIndex()
	row := b.IAddU32(b.ShlU32(wgID, b.ConstU32(5)), rowInWG)

	wGateOff := b.LoadPushU32(0)
	wUpOff := b.LoadPushU32(1)
	gRB := b.LoadPushU32(2)
	uRB := b.LoadPushU32(3)
	nVal := b.LoadPushU32(4)
	kVal := b.LoadPushU32(5)
	xOff := b.LoadPushU32(6)
	outQ8WordOff := b.LoadPushU32(7)

	gPart := b.LocalVarF32(b.ConstF32(0))
	uPart := b.LocalVarF32(b.ConstF32(0))
	b.If(b.ULt(row, nVal), func() {
		gRow := b.IAddU32(wGateOff, b.IMulU32(row, gRB))
		uRow := b.IAddU32(wUpOff, b.IMulU32(row, uRB))
		if useVec4 && gateType == upType {
			res := emitMultiRowDotSOA16(b, gateType, bufW, true, bufActU32, []uint32{gRow, uRow}, xOff, kVal, lane, b.ConstU32(qCfg.ThreadsPerRow))
			b.StoreVar(gPart, res[0])
			b.StoreVar(uPart, res[1])
		} else if useVec4 {
			b.StoreVar(gPart, emitMultiRowDotSOA16(b, gateType, bufW, true, bufActU32, []uint32{gRow}, xOff, kVal, lane, b.ConstU32(qCfg.ThreadsPerRow))[0])
			b.StoreVar(uPart, emitMultiRowDotSOA16(b, upType, bufW, true, bufActU32, []uint32{uRow}, xOff, kVal, lane, b.ConstU32(qCfg.ThreadsPerRow))[0])
		} else if useDP4A && gateType == upType {
			res := emitMultiRowDotDP4A(b, gateType, bufW, bufActU32, []uint32{gRow, uRow}, xOff, kVal, lane, b.ConstU32(qCfg.ThreadsPerRow), sIQ4)
			b.StoreVar(gPart, res[0])
			b.StoreVar(uPart, res[1])
		} else {
			b.StoreVar(gPart, emitRowDot(b, gateType, useDP4A, bufW, bufActF32, bufActU32, gRow, xOff, kVal, lane, b.ConstU32(qCfg.ThreadsPerRow)))
			b.StoreVar(uPart, emitRowDot(b, upType, useDP4A, bufW, bufActF32, bufActU32, uRow, xOff, kVal, lane, b.ConstU32(qCfg.ThreadsPerRow)))
		}
	})

	gSum := emitRowReduce(b, b.LoadVar(b.TypeF32, gPart), lane, rowInWG, qCfg, sharedRed)
	uSum := emitRowReduce(b, b.LoadVar(b.TypeF32, uPart), lane, rowInWG, qCfg, sharedRed)

	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		a := emitActivation(b, act, gSum)
		b.StoreSharedF32(sOut, rowInWG, b.FMul(a, uSum))
	})
	b.BarrierWorkgroup()

	// Uniform subgroup quantization of the 32 outputs -> 10-word Q8_0 block!
	subLane := b.AndU32(localIdx, b.ConstU32(31))
	val := b.LoadSharedF32(sOut, subLane)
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

	outBlk := b.IAddU32(outQ8WordOff, b.IMulU32(wgID, b.ConstU32(Q8ActBlockWords)))
	b.If(b.IEq(localIdx, b.ConstU32(0)), func() {
		b.StoreBufU32(bufActU32, outBlk, b.Bitcast(b.TypeU32, d))
		b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.ConstU32(1)), b.Bitcast(b.TypeU32, sumQ))
	})
	b.If(b.ULt(localIdx, b.ConstU32(32)), func() {
		b.If(b.IEq(b.AndU32(localIdx, b.ConstU32(3)), b.ConstU32(0)), func() {
			g := b.ShrU32(localIdx, b.ConstU32(2))
			b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.IAddU32(g, b.ConstU32(2))), p4)
		})
	})

	return b.Build()
}

// =========================================================================
// GPU Sparse Mixture-of-Experts (MoE) Kernels
// Zero CPU round-trips! Works inside pre-recorded decodeCmd and batched prefill!
// =========================================================================

// EmitMoETopKRouter performs GPU-resident softmax + top-K expert selection + optional renormalization.
// Reads router logits from bufActF32[logitsBase + b*nExperts .. +nExperts-1],
// writes top-K expert indices to bufActU32[idxBase + b*topK .. +topK-1] and
// top-K weights to bufActF32[wBase + b*topK .. +topK-1].
// Push Constants (6 x uint32):
//   [0] logitsBaseOff, [1] outIdxBaseOff, [2] outWBaseOff, [3] nExperts, [4] topK, [5] scaleBits
// Dispatch: (batchSize, 1, 1)
func EmitMoETopKRouter(renorm bool) []uint32 {
	b := NewBuilder(1, 1, false)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(6)

	batchIdx := b.ExtractU32(b.WorkgroupID(), 0)
	logitsBase := b.LoadPushU32(0)
	idxBase := b.LoadPushU32(1)
	wBase := b.LoadPushU32(2)
	nExperts := b.LoadPushU32(3)
	topK := b.LoadPushU32(4)
	scale := b.LoadPushF32(5)

	logitsOff := b.IAddU32(logitsBase, b.IMulU32(batchIdx, nExperts))
	idxOff := b.IAddU32(idxBase, b.IMulU32(batchIdx, topK))
	wOff := b.IAddU32(wBase, b.IMulU32(batchIdx, topK))

	// 1. Numerically stable softmax over router logits[0..nExperts-1]
	maxVar := b.LocalVarF32(b.ConstF32(-1e30))
	b.ForU32(b.ConstU32(0), nExperts, b.ConstU32(1), func(e uint32) {
		v := b.LoadBufF32(bufActF32, b.IAddU32(logitsOff, e))
		b.StoreVar(maxVar, b.FMax(b.LoadVar(b.TypeF32, maxVar), v))
	})
	mVal := b.LoadVar(b.TypeF32, maxVar)

	expSum := b.LocalVarF32(b.ConstF32(0))
	b.ForU32(b.ConstU32(0), nExperts, b.ConstU32(1), func(e uint32) {
		addr := b.IAddU32(logitsOff, e)
		ev := b.Exp(b.FSub(b.LoadBufF32(bufActF32, addr), mVal))
		b.StoreBufF32(bufActF32, addr, ev)
		b.StoreVar(expSum, b.FAdd(b.LoadVar(b.TypeF32, expSum), ev))
	})
	invSum := b.FDiv(b.ConstF32(1.0), b.LoadVar(b.TypeF32, expSum))
	b.ForU32(b.ConstU32(0), nExperts, b.ConstU32(1), func(e uint32) {
		addr := b.IAddU32(logitsOff, e)
		b.StoreBufF32(bufActF32, addr, b.FMul(b.LoadBufF32(bufActF32, addr), invSum))
	})

	// 2. Greedy Top-K selection (marks chosen experts with -1.0 in scratch logits buffer!)
	topSum := b.LocalVarF32(b.ConstF32(0))
	b.ForU32(b.ConstU32(0), topK, b.ConstU32(1), func(k uint32) {
		bestIdx := b.LocalVarU32(b.ConstU32(0))
		bestVal := b.LocalVarF32(b.ConstF32(-2.0))
		b.ForU32(b.ConstU32(0), nExperts, b.ConstU32(1), func(e uint32) {
			v := b.LoadBufF32(bufActF32, b.IAddU32(logitsOff, e))
			b.If(b.FGt(v, b.LoadVar(b.TypeF32, bestVal)), func() {
				b.StoreVar(bestVal, v)
				b.StoreVar(bestIdx, e)
			})
		})
		bi := b.LoadVar(b.TypeU32, bestIdx)
		bv := b.LoadVar(b.TypeF32, bestVal)
		b.StoreBufF32(bufActF32, b.IAddU32(logitsOff, bi), b.ConstF32(-1.0))
		b.StoreBufU32(bufActU32, b.IAddU32(idxOff, k), bi)
		b.StoreBufF32(bufActF32, b.IAddU32(wOff, k), bv)
		b.StoreVar(topSum, b.FAdd(b.LoadVar(b.TypeF32, topSum), bv))
	})

	// 3. Optional top-K renormalization + scaling
	if renorm {
		ts := b.LoadVar(b.TypeF32, topSum)
		mult := b.Select(b.TypeF32, b.FGt(ts, b.ConstF32(0.0)), b.FDiv(scale, ts), b.ConstF32(0.0))
		b.ForU32(b.ConstU32(0), topK, b.ConstU32(1), func(k uint32) {
			addr := b.IAddU32(wOff, k)
			b.StoreBufF32(bufActF32, addr, b.FMul(b.LoadBufF32(bufActF32, addr), mult))
		})
	} else {
		b.ForU32(b.ConstU32(0), topK, b.ConstU32(1), func(k uint32) {
			addr := b.IAddU32(wOff, k)
			b.StoreBufF32(bufActF32, addr, b.FMul(b.LoadBufF32(bufActF32, addr), scale))
		})
	}

	return b.Build()
}

// EmitMoEExpertGateUpAct runs Gate + Up + (SiLU|GeLU) for the expert index stored dynamically in
// bufActU32[expertIdxWordOff], indexing into stacked 3D (or uniformly strided) expert weight tables!
// Push Constants (12 x uint32 = 48 bytes):
//   [0] wGateBaseByteOff, [1] wUpBaseByteOff, [2] gRB, [3] uRB,
//   [4] gateExpertBytes, [5] upExpertBytes, [6] N (expertHidden), [7] K (dim),
//   [8] xOff, [9] outOff, [10] expertIdxWordOff, [11] unused
// Dispatch: (ceil(N / RowsPerWG), 1, 1)
func EmitMoEExpertGateUpAct(gateType, upType gguf.GGMLType, act ActivationKind, cfg WaveConfig) []uint32 {
	useDP4A := cfg.UseDP4A && SupportsDP4A(gateType) && SupportsDP4A(upType)
	b := NewBuilder(cfg.ThreadsPerRow, cfg.RowsPerWG, useDP4A)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(12)

	var shared uint32
	if !cfg.UseSubgroupOps || cfg.ThreadsPerRow > cfg.SubgroupSize {
		shared = b.AddSharedF32(cfg.ThreadsPerRow * cfg.RowsPerWG)
	}

	wgID := b.ExtractU32(b.WorkgroupID(), 0)
	lid := b.LocalInvocationID()
	lane := b.ExtractU32(lid, 0)
	rowInWG := b.ExtractU32(lid, 1)
	row := b.IAddU32(b.IMulU32(wgID, b.ConstU32(cfg.RowsPerWG)), rowInWG)

	wGateBase := b.LoadPushU32(0)
	wUpBase := b.LoadPushU32(1)
	gRB := b.LoadPushU32(2)
	uRB := b.LoadPushU32(3)
	gateExpBytes := b.LoadPushU32(4)
	upExpBytes := b.LoadPushU32(5)
	nVal := b.LoadPushU32(6)
	kVal := b.LoadPushU32(7)
	xOff := b.LoadPushU32(8)
	outOff := b.LoadPushU32(9)
	expIdxWord := b.LoadPushU32(10)

	expIdx := b.LoadBufU32(bufActU32, expIdxWord)
	wGateOff := b.IAddU32(wGateBase, b.IMulU32(expIdx, gateExpBytes))
	wUpOff := b.IAddU32(wUpBase, b.IMulU32(expIdx, upExpBytes))

	gPart := b.LocalVarF32(b.ConstF32(0))
	uPart := b.LocalVarF32(b.ConstF32(0))
	b.If(b.ULt(row, nVal), func() {
		gRow := b.IAddU32(wGateOff, b.IMulU32(row, gRB))
		uRow := b.IAddU32(wUpOff, b.IMulU32(row, uRB))
		b.StoreVar(gPart, emitRowDot(b, gateType, useDP4A, bufW, bufActF32, bufActU32, gRow, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow)))
		b.StoreVar(uPart, emitRowDot(b, upType, useDP4A, bufW, bufActF32, bufActU32, uRow, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow)))
	})

	gSum := emitRowReduce(b, b.LoadVar(b.TypeF32, gPart), lane, rowInWG, cfg, shared)
	uSum := emitRowReduce(b, b.LoadVar(b.TypeF32, uPart), lane, rowInWG, cfg, shared)

	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		b.If(b.ULt(row, nVal), func() {
			a := emitActivation(b, act, gSum)
			b.StoreBufF32(bufActF32, b.IAddU32(outOff, row), b.FMul(a, uSum))
		})
	})
	return b.Build()
}

// EmitMoEExpertDownAccum computes out[row] += expertWeight * dot(W_down[expertIdx][row], h),
// reading both expertIdx and expertWeight dynamically from GPU memory (zero CPU round-trip!).
// Push Constants (10 x uint32 = 40 bytes):
//   [0] wBaseByteOff, [1] wRowBytes, [2] expertBytes, [3] N (dim), [4] K (expertHidden),
//   [5] hOff, [6] outAccumOff, [7] expertIdxWordOff, [8] expertWeightF32Off, [9] unused
// Dispatch: (ceil(N / RowsPerWG), 1, 1)
func EmitMoEExpertDownAccum(downType gguf.GGMLType, cfg WaveConfig) []uint32 {
	useDP4A := cfg.UseDP4A && SupportsDP4A(downType)
	b := NewBuilder(cfg.ThreadsPerRow, cfg.RowsPerWG, useDP4A)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(10)

	var shared uint32
	if !cfg.UseSubgroupOps || cfg.ThreadsPerRow > cfg.SubgroupSize {
		shared = b.AddSharedF32(cfg.ThreadsPerRow * cfg.RowsPerWG)
	}

	wgID := b.ExtractU32(b.WorkgroupID(), 0)
	lid := b.LocalInvocationID()
	lane := b.ExtractU32(lid, 0)
	rowInWG := b.ExtractU32(lid, 1)
	row := b.IAddU32(b.IMulU32(wgID, b.ConstU32(cfg.RowsPerWG)), rowInWG)

	wBase := b.LoadPushU32(0)
	wRB := b.LoadPushU32(1)
	expBytes := b.LoadPushU32(2)
	nVal := b.LoadPushU32(3)
	kVal := b.LoadPushU32(4)
	hOff := b.LoadPushU32(5)
	outOff := b.LoadPushU32(6)
	expIdxWord := b.LoadPushU32(7)
	expWeightOff := b.LoadPushU32(8)

	expIdx := b.LoadBufU32(bufActU32, expIdxWord)
	wOff := b.IAddU32(wBase, b.IMulU32(expIdx, expBytes))

	part := b.LocalVarF32(b.ConstF32(0))
	b.If(b.ULt(row, nVal), func() {
		wRow := b.IAddU32(wOff, b.IMulU32(row, wRB))
		b.StoreVar(part, emitRowDot(b, downType, useDP4A, bufW, bufActF32, bufActU32, wRow, hOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow)))
	})

	sum := emitRowReduce(b, b.LoadVar(b.TypeF32, part), lane, rowInWG, cfg, shared)

	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		b.If(b.ULt(row, nVal), func() {
			w := b.LoadBufF32(bufActF32, expWeightOff)
			addr := b.IAddU32(outOff, row)
			cur := b.LoadBufF32(bufActF32, addr)
			b.StoreBufF32(bufActF32, addr, b.Fma(w, sum, cur))
		})
	})
	return b.Build()
}

// EmitSharedExpertGateAccum computes Qwen2-MoE's optional gated shared expert addition:
//   g = sigmoid(dot(wGate[0:dim], xb[0:dim]));  x[i] += g * sharedOut[i]
// Push Constants (6 x uint32): [0] wByteOff, [1] xbOff, [2] sharedOutOff, [3] xOff, [4] dim, [5] unused
// Dispatch: (1, 1, 1) with 64 threads
func EmitSharedExpertGateAccum(subgroupSize uint32) []uint32 {
	const wgSize uint32 = 64
	useSub := subgroupSize >= 32
	if subgroupSize == 0 {
		subgroupSize = 32
	}
	nWaves := wgSize / subgroupSize
	if nWaves < 1 {
		nWaves = 1
	}

	b := NewBuilder(wgSize, 1, false)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	b.AddPushConstantsU32(6)

	var sRed uint32
	if useSub {
		sRed = b.AddSharedF32(nWaves)
	} else {
		sRed = b.AddSharedF32(wgSize)
	}

	lane := b.ExtractU32(b.LocalInvocationID(), 0)
	wByteOff := b.LoadPushU32(0)
	xbOff := b.LoadPushU32(1)
	shOff := b.LoadPushU32(2)
	xOff := b.LoadPushU32(3)
	dim := b.LoadPushU32(4)

	wBaseWord := b.ShrU32(wByteOff, b.ConstU32(2))
	dot := b.LocalVarF32(b.ConstF32(0))
	b.ForU32(lane, dim, b.ConstU32(wgSize), func(i uint32) {
		wv := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wBaseWord, i)))
		xv := b.LoadBufF32(bufActF32, b.IAddU32(xbOff, i))
		b.StoreVar(dot, b.Fma(wv, xv, b.LoadVar(b.TypeF32, dot)))
	})

	var totalDot uint32
	if useSub {
		wSum := b.SubgroupFAdd(b.LoadVar(b.TypeF32, dot))
		if nWaves == 1 {
			totalDot = wSum
		} else {
			waveID := b.UDiv(lane, b.ConstU32(subgroupSize))
			laneInWave := b.UMod(lane, b.ConstU32(subgroupSize))
			b.If(b.IEq(laneInWave, b.ConstU32(0)), func() {
				b.StoreSharedF32(sRed, waveID, wSum)
			})
			b.BarrierWorkgroup()
			acc := b.ConstF32(0)
			for w := uint32(0); w < nWaves; w++ {
				acc = b.FAdd(acc, b.LoadSharedF32(sRed, b.ConstU32(w)))
			}
			totalDot = acc
		}
	} else {
		b.StoreSharedF32(sRed, lane, b.LoadVar(b.TypeF32, dot))
		b.BarrierWorkgroup()
		for s := wgSize >> 1; s >= 1; s >>= 1 {
			b.If(b.ULt(lane, b.ConstU32(s)), func() {
				a := b.LoadSharedF32(sRed, lane)
				c := b.LoadSharedF32(sRed, b.IAddU32(lane, b.ConstU32(s)))
				b.StoreSharedF32(sRed, lane, b.FAdd(a, c))
			})
			b.BarrierWorkgroup()
		}
		totalDot = b.LoadSharedF32(sRed, b.ConstU32(0))
	}

	g := b.FDiv(b.ConstF32(1.0), b.FAdd(b.ConstF32(1.0), b.Exp(b.FNeg(totalDot))))
	b.ForU32(lane, dim, b.ConstU32(wgSize), func(i uint32) {
		addr := b.IAddU32(xOff, i)
		xv := b.LoadBufF32(bufActF32, addr)
		sv := b.LoadBufF32(bufActF32, b.IAddU32(shOff, i))
		b.StoreBufF32(bufActF32, addr, b.Fma(g, sv, xv))
	})
	return b.Build()
}

// =========================================================================
// Liquid AI LFM2 / LFM3 Tri-Hybrid Kernels: Gated ShortConv + Headwise AttnGate
// =========================================================================

// EmitShortConvStep executes one causal token step of Liquid AI's gated ShortConv block
// directly inside pre-recorded decodeCmd with coalesced [dConv, dim] state layout!
//   B = bcx[0:dim], C = bcx[dim:2*dim], x = bcx[2*dim:3*dim]
//   bx = B * x; y[c] = sum_{k=0..dConv-1} state[k*dim+c]*w[c*lCache+k] + bx[c]*w[c*lCache+dConv]
//   shifts FIFO conv state in-place, writes out[c] = C[c] * y[c].
// Push Constants (6 x uint32 = 24 bytes):
//   [0] wByteOff, [1] bcxOff, [2] stateOff, [3] outOff, [4] dim, [5] stateStride (floats/seq for multi-seq WG.y > 1)
// Dispatch: (ceil(dim / 64), batchSize, 1)
func EmitShortConvStep(lCache uint32) []uint32 {
	if lCache < 2 {
		lCache = 2
	}
	dConv := lCache - 1
	b := NewBuilder(64, 1, false)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	b.AddPushConstantsU32(6)

	gid := b.GlobalInvocationID()
	c := b.ExtractU32(gid, 0)
	batchIdx := b.ExtractU32(b.WorkgroupID(), 1)
	wByteOff := b.LoadPushU32(0)
	bcxBase := b.LoadPushU32(1)
	stateBase := b.LoadPushU32(2)
	outBase := b.LoadPushU32(3)
	dim := b.LoadPushU32(4)
	stateStride := b.LoadPushU32(5)

	dim3 := b.IAddU32(b.ShlU32(dim, b.ConstU32(1)), dim)
	bcxOff := b.IAddU32(bcxBase, b.IMulU32(batchIdx, dim3))
	stateOff := b.IAddU32(stateBase, b.IMulU32(batchIdx, stateStride))
	outOff := b.IAddU32(outBase, b.IMulU32(batchIdx, dim))

	b.If(b.ULt(c, dim), func() {
		bVal := b.LoadBufF32(bufActF32, b.IAddU32(bcxOff, c))
		cVal := b.LoadBufF32(bufActF32, b.IAddU32(b.IAddU32(bcxOff, dim), c))
		xVal := b.LoadBufF32(bufActF32, b.IAddU32(b.IAddU32(bcxOff, b.ShlU32(dim, b.ConstU32(1))), c))
		bx := b.FMul(bVal, xVal)

		wBaseWord := b.IAddU32(b.ShrU32(wByteOff, b.ConstU32(2)), b.IMulU32(c, b.ConstU32(lCache)))
		sVals := make([]uint32, dConv)
		acc := b.ConstF32(0)
		for k := uint32(0); k < dConv; k++ {
			stIdx := b.IAddU32(b.IAddU32(stateOff, b.IMulU32(b.ConstU32(k), dim)), c)
			sv := b.LoadBufF32(bufActF32, stIdx)
			sVals[k] = sv
			wv := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wBaseWord, b.ConstU32(k))))
			acc = b.Fma(sv, wv, acc)
		}
		wCur := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wBaseWord, b.ConstU32(dConv))))
		acc = b.Fma(bx, wCur, acc)

		for k := uint32(0); k+1 < dConv; k++ {
			stIdx := b.IAddU32(b.IAddU32(stateOff, b.IMulU32(b.ConstU32(k), dim)), c)
			b.StoreBufF32(bufActF32, stIdx, sVals[k+1])
		}
		stLast := b.IAddU32(b.IAddU32(stateOff, b.IMulU32(b.ConstU32(dConv-1), dim)), c)
		b.StoreBufF32(bufActF32, stLast, bx)

		b.StoreBufF32(bufActF32, b.IAddU32(outOff, c), b.FMul(cVal, acc))
	})
	return b.Build()
}

// EmitShortConvBatched executes causal depthwise ShortConv across `batchLen` consecutive tokens
// in ONE GPU dispatch — keeps the lCache weights and dConv recurrent state in registers across the
// entire prefill batch with ZERO intermediate state writes and ZERO barriers!
// Push Constants (6 x uint32 = 24 bytes):
//   [0] wByteOff, [1] bcxBaseOff, [2] stateOff, [3] outBaseOff, [4] dim, [5] batchLen
// Dispatch: (ceil(dim / 64), 1, 1)
func EmitShortConvBatched(lCache uint32) []uint32 {
	if lCache < 2 {
		lCache = 2
	}
	dConv := lCache - 1
	b := NewBuilder(64, 1, false)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	b.AddPushConstantsU32(6)

	c := b.ExtractU32(b.GlobalInvocationID(), 0)
	wByteOff := b.LoadPushU32(0)
	bcxBaseOff := b.LoadPushU32(1)
	stateOff := b.LoadPushU32(2)
	outBaseOff := b.LoadPushU32(3)
	dim := b.LoadPushU32(4)
	batchLen := b.LoadPushU32(5)

	dim2 := b.ShlU32(dim, b.ConstU32(1))
	dim3 := b.IAddU32(dim2, dim)

	b.If(b.ULt(c, dim), func() {
		wBaseWord := b.IAddU32(b.ShrU32(wByteOff, b.ConstU32(2)), b.IMulU32(c, b.ConstU32(lCache)))
		wVals := make([]uint32, lCache)
		for k := uint32(0); k < lCache; k++ {
			wVals[k] = b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wBaseWord, b.ConstU32(k))))
		}

		sVars := make([]uint32, dConv)
		for k := uint32(0); k < dConv; k++ {
			stIdx := b.IAddU32(b.IAddU32(stateOff, b.IMulU32(b.ConstU32(k), dim)), c)
			sVars[k] = b.LocalVarF32(b.LoadBufF32(bufActF32, stIdx))
		}

		b.ForU32(b.ConstU32(0), batchLen, b.ConstU32(1), func(t uint32) {
			tokBcx := b.IAddU32(bcxBaseOff, b.IMulU32(t, dim3))
			bVal := b.LoadBufF32(bufActF32, b.IAddU32(tokBcx, c))
			cVal := b.LoadBufF32(bufActF32, b.IAddU32(b.IAddU32(tokBcx, dim), c))
			xVal := b.LoadBufF32(bufActF32, b.IAddU32(b.IAddU32(tokBcx, dim2), c))
			bx := b.FMul(bVal, xVal)

			sCur := make([]uint32, dConv)
			acc := b.ConstF32(0)
			for k := uint32(0); k < dConv; k++ {
				sCur[k] = b.LoadVar(b.TypeF32, sVars[k])
				acc = b.Fma(sCur[k], wVals[k], acc)
			}
			acc = b.Fma(bx, wVals[dConv], acc)

			for k := uint32(0); k+1 < dConv; k++ {
				b.StoreVar(sVars[k], sCur[k+1])
			}
			b.StoreVar(sVars[dConv-1], bx)

			outIdx := b.IAddU32(b.IAddU32(outBaseOff, b.IMulU32(t, dim)), c)
			b.StoreBufF32(bufActF32, outIdx, b.FMul(cVal, acc))
		})

		for k := uint32(0); k < dConv; k++ {
			stIdx := b.IAddU32(b.IAddU32(stateOff, b.IMulU32(b.ConstU32(k), dim)), c)
			b.StoreBufF32(bufActF32, stIdx, b.LoadVar(b.TypeF32, sVars[k]))
		}
	})
	return b.Build()
}

// EmitApplyHeadGate applies LFM3's learned per-head sigmoid attention output gate in-place:
//   xb2[b, h, d] *= sigmoid(gate[b, h])
// Works for BOTH single-token decode (dispatch (ceil(qDim/64), 1, 1)) and batched prefill ((ceil(qDim/64), B, 1))!
// Push Constants (6 x uint32 = 24 bytes):
//   [0] xb2BaseOff, [1] gateBaseOff, [2] nHeads, [3] headDim, [4] qDim, [5] unused
// Dispatch: (ceil(qDim / 64), batchSize, 1)
func EmitApplyHeadGate() []uint32 {
	b := NewBuilder(64, 1, false)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	b.AddPushConstantsU32(6)

	wgID := b.WorkgroupID()
	idx := b.IAddU32(b.IMulU32(b.ExtractU32(wgID, 0), b.ConstU32(64)), b.ExtractU32(b.LocalInvocationID(), 0))
	batchIdx := b.ExtractU32(wgID, 1)

	xb2Base := b.LoadPushU32(0)
	gateBase := b.LoadPushU32(1)
	nHeads := b.LoadPushU32(2)
	headDim := b.LoadPushU32(3)
	qDim := b.LoadPushU32(4)

	b.If(b.ULt(idx, qDim), func() {
		h := b.UDiv(idx, headDim)
		gLogit := b.LoadBufF32(bufActF32, b.IAddU32(b.IAddU32(gateBase, b.IMulU32(batchIdx, nHeads)), h))
		g := b.FDiv(b.ConstF32(1.0), b.FAdd(b.ConstF32(1.0), b.Exp(b.FNeg(gLogit))))
		addr := b.IAddU32(b.IAddU32(xb2Base, b.IMulU32(batchIdx, qDim)), idx)
		b.StoreBufF32(bufActF32, addr, b.FMul(b.LoadBufF32(bufActF32, addr), g))
	})
	return b.Build()
}
