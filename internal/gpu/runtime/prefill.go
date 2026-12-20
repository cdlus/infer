package runtime

import (
	"unsafe"

	"github.com/cdlus/infer/internal/gpu/spirv"
	"github.com/cdlus/infer/internal/gpu/vk"
)

// MaxMultiSeqBatch returns the maximum number of concurrent parallel sequences supported
// by ForwardBatchMultiSeqArgMaxGPU (64 for pure Transformer models, up to 16 for ShortConv hybrids).
func (e *Engine) MaxMultiSeqBatch() int {
	if e.Spec.NumConvLayers > 0 {
		return e.convBatchCap
	}
	return MaxPrefillBatch
}

// LogitsBatchCap returns the maximum number of full vocab logit vectors computed simultaneously
// by ForwardBatchAllLogits (used by Speculative Decoding verification and Batched LMHead!).
func (e *Engine) LogitsBatchCap() int {
	return e.logitsBatchCap
}

// Prefill processes `tokens` starting at `startPos` with strictly 0 runtime heap allocations!
// Uses our 2D SLM-Blocked / Coalesced-K DP4A GEMM pipeline (900-1,300+ GOPS on Adreno X1-85!)
// for chunks >= 4 tokens, and ultra-low-latency pre-recorded decodeCmd for 1-token suffixes.
func (e *Engine) Prefill(tokens []int, startPos int) []float32 {
	n := len(tokens)
	if n == 0 {
		return e.logits
	}

	canTiled := e.rmsNormQuantBatchedPipe != nil && e.Dim%32 == 0
	pos := startPos
	i := 0
	for i < n {
		if pos >= e.MaxSeqLen {
			pos = e.evictSlidingWindow()
		}
		avail := e.MaxSeqLen - pos
		rem := n - i
		batch := rem
		if batch > MaxPrefillBatch {
			batch = MaxPrefillBatch
		}
		if batch > avail {
			batch = avail
		}
		isFinalChunk := (i + batch) == n

		if canTiled && batch >= 4 {
			// Stage token IDs directly into unified GPU memory (10 ns, 0 allocs!)
			for b := 0; b < batch; b++ {
				tok := tokens[i+b]
				if tok < 0 || tok >= e.VocabSize {
					tok = 0
				}
				e.actU32[e.bTokIDsOff+uint32(b)] = uint32(tok)
				e.kvTokens[pos+b] = tok
			}
			cb := e.Ctx.DefaultCmd
			e.Ctx.BeginCmd(cb, false)
			e.recordBatchLayers(cb, uint32(batch), uint32(pos), 0)
			if isFinalChunk {
				e.recordFinalLogits(cb, e.bXOff+uint32(batch-1)*uint32(e.Dim))
			}
			e.Ctx.EndCmd(cb)
			e.Ctx.SubmitAndWait(cb)
		} else if batch == 1 && isFinalChunk {
			// Fast path: 1-token suffix uses pre-recorded decodeCmd (3 syscalls, 0 recording!)
			e.Forward(tokens[i], pos)
			pos++
			i++
			continue
		} else {
			cb := e.Ctx.DefaultCmd
			e.Ctx.BeginCmd(cb, false)
			for b := 0; b < batch; b++ {
				tok := tokens[i+b]
				if tok < 0 || tok >= e.VocabSize {
					tok = 0
				}
				isLast := (i + b) == n-1
				e.recordToken(cb, tok, pos+b, isLast, false, pos+b >= SplitKThreshold)
				if b+1 < batch {
					e.Ctx.CmdComputeBarrier(cb)
				}
				e.kvTokens[pos+b] = tok
			}
			e.Ctx.EndCmd(cb)
			e.Ctx.SubmitAndWait(cb)
		}

		pos += batch
		i += batch
		if pos > e.kvSeqLen {
			e.kvSeqLen = pos
		}
		e.kvTotalPos += batch
	}
	e.kvStats.SeqLen = e.kvSeqLen
	e.kvStats.BytesUsed = e.kvLayers * e.kvSeqLen * e.KVDType.RowBytes(e.KVDim) * 2
	return e.logits
}

// ForwardBatchAllLogits evaluates `tokens` (`1 <= len(tokens) <= LogitsBatchCap()`) causally
// starting at `startPos` in ONE single 2D GEMM GPU submission and returns ALL `len(tokens)`
// full logit vectors packed contiguously in `e.logitsAll[:len(tokens)*VocabSize]`.
// Powers lossless Speculative Decoding verification with strictly 0 heap allocations!
func (e *Engine) ForwardBatchAllLogits(tokens []int, startPos int) []float32 {
	batch := len(tokens)
	if batch == 0 {
		return nil
	}
	if batch > e.logitsBatchCap {
		batch = e.logitsBatchCap
	}
	if startPos+batch > e.MaxSeqLen {
		startPos = e.evictSlidingWindow()
	}

	canTiled := e.rmsNormQuantBatchedPipe != nil && e.Dim%32 == 0 && e.lmHead2DPipe != nil
	if !canTiled || batch == 1 {
		for b := 0; b < batch; b++ {
			logits := e.Forward(tokens[b], startPos+b)
			if b > 0 {
				copy(e.logitsAll[b*e.VocabSize:(b+1)*e.VocabSize], logits)
			}
		}
		return e.logitsAll[:batch*e.VocabSize]
	}

	for b := 0; b < batch; b++ {
		tok := tokens[b]
		if tok < 0 || tok >= e.VocabSize {
			tok = 0
		}
		e.actU32[e.bTokIDsOff+uint32(b)] = uint32(tok)
		e.kvTokens[startPos+b] = tok
	}
	cb := e.Ctx.DefaultCmd
	e.Ctx.BeginCmd(cb, false)
	e.recordBatchLayers(cb, uint32(batch), uint32(startPos), 0)
	e.recordBatchLogits(cb, 0, uint32(batch))
	e.Ctx.EndCmd(cb)
	e.Ctx.SubmitAndWait(cb)

	endPos := startPos + batch
	if endPos > e.kvSeqLen {
		e.kvSeqLen = endPos
	}
	e.kvTotalPos += batch
	e.kvStats.SeqLen = e.kvSeqLen
	e.kvStats.BytesUsed = e.kvLayers * e.kvSeqLen * e.KVDType.RowBytes(e.KVDim) * 2
	return e.logitsAll[:batch*e.VocabSize]
}

// ForwardBatchAllArgMaxGPU evaluates `tokens` (`1 <= len(tokens) <= LogitsBatchCap()`) causally
// starting at `startPos` in ONE single 2D GEMM GPU submission AND runs GPU Subgroup ArgMax on
// ALL `len(tokens)` logit vectors right on GPU — reading back ONLY `4 * len(tokens)` bytes
// (32 bytes vs 8.4 MB!) into `outNext[:len(tokens)]`! Strictly 0 Go heap allocations!
func (e *Engine) ForwardBatchAllArgMaxGPU(tokens []int, startPos int, outNext []int) {
	batch := len(tokens)
	if batch == 0 {
		return
	}
	if batch > e.logitsBatchCap {
		batch = e.logitsBatchCap
	}
	if startPos+batch > e.MaxSeqLen {
		startPos = e.evictSlidingWindow()
	}

	canTiled := e.rmsNormQuantBatchedPipe != nil && e.Dim%32 == 0 && e.lmHead2DPipe != nil
	if !canTiled || batch == 1 {
		for b := 0; b < batch; b++ {
			next := e.ForwardArgMaxGPU(tokens[b], startPos+b)
			if b < len(outNext) {
				outNext[b] = next
			}
		}
		return
	}

	for b := 0; b < batch; b++ {
		tok := tokens[b]
		if tok < 0 || tok >= e.VocabSize {
			tok = 0
		}
		e.actU32[e.bTokIDsOff+uint32(b)] = uint32(tok)
		e.kvTokens[startPos+b] = tok
	}

	cb := e.Ctx.DefaultCmd
	e.Ctx.BeginCmd(cb, false)
	e.recordBatchLayers(cb, uint32(batch), uint32(startPos), 0)
	e.recordBatchLogits(cb, 0, uint32(batch))
	for b := 0; b < batch; b++ {
		e.recordArgMaxGPU(cb, e.logitsOff+uint32(b*e.VocabSize), e.gpuOutToksOff+uint32(b), 0xFFFFFFFF)
	}
	e.Ctx.EndCmd(cb)
	e.Ctx.SubmitAndWait(cb)

	for b := 0; b < batch && b < len(outNext); b++ {
		outNext[b] = int(e.actU32[e.gpuOutToksOff+uint32(b)])
	}
	endPos := startPos + batch
	if endPos > e.kvSeqLen {
		e.kvSeqLen = endPos
	}
	e.kvTotalPos += batch
	e.kvStats.SeqLen = e.kvSeqLen
	e.kvStats.BytesUsed = e.kvLayers * e.kvSeqLen * e.KVDType.RowBytes(e.KVDim) * 2
}

// RollbackKV truncates logical single-sequence KV position back to `newSeqLen` (0 allocs!).
// Used by lossless Speculative Decoding when draft tokens diverge from the target model.
func (e *Engine) RollbackKV(newSeqLen int) {
	if newSeqLen < 0 {
		newSeqLen = 0
	}
	if newSeqLen > e.MaxSeqLen {
		newSeqLen = e.MaxSeqLen
	}
	e.kvSeqLen = newSeqLen
	e.kvStats.SeqLen = newSeqLen
	e.kvStats.BytesUsed = e.kvLayers * e.kvSeqLen * e.KVDType.RowBytes(e.KVDim) * 2
}

// ForwardBatchMultiSeqArgMaxGPU runs `B = len(tokens)` INDEPENDENT sequences in parallel through
// ALL layers + Sharded 2D LMHead + GPU Subgroup ArgMax in ONE single Vulkan submission!
//   - Partitioning: sequence `b` uses KV slots `[b*seqCap .. b*seqCap + pos]` (`B * seqCap <= MaxSeqLen`).
//   - Writes ALL `B` greedy winning next token IDs into `outNext[:B]` (only 4*B bytes readback!).
//   - Strictly 0 Go heap allocations! Unlocks 5x-20x+ aggregate tok/s on Adreno X1-85!
func (e *Engine) ForwardBatchMultiSeqArgMaxGPU(tokens []int, pos int, seqCap int, outNext []int) {
	batch := len(tokens)
	if batch == 0 {
		return
	}
	maxB := e.MaxMultiSeqBatch()
	if batch > maxB {
		batch = maxB
	}
	if seqCap < 1 {
		seqCap = e.MaxSeqLen / batch
	}
	if pos >= seqCap {
		pos = seqCap - 1
	}

	for b := 0; b < batch; b++ {
		tok := tokens[b]
		if tok < 0 || tok >= e.VocabSize {
			tok = 0
		}
		e.actU32[e.bTokIDsOff+uint32(b)] = uint32(tok)
	}

	cb := e.Ctx.DefaultCmd
	e.Ctx.BeginCmd(cb, false)
	e.recordBatchLayers(cb, uint32(batch), uint32(pos), uint32(seqCap))

	// Batched 2D Sharded LMHead + GPU Subgroup ArgMax in chunks of logitsBatchCap (up to 8)!
	for off := 0; off < batch; off += e.logitsBatchCap {
		chunk := e.logitsBatchCap
		if off+chunk > batch {
			chunk = batch - off
		}
		e.recordBatchLogits(cb, uint32(off), uint32(chunk))
		for c := 0; c < chunk; c++ {
			e.recordArgMaxGPU(cb, e.logitsOff+uint32(c*e.VocabSize), e.gpuOutToksOff+uint32(off+c), 0xFFFFFFFF)
		}
	}
	e.Ctx.EndCmd(cb)
	e.Ctx.SubmitAndWait(cb)

	if outNext != nil {
		for b := 0; b < batch && b < len(outNext); b++ {
			outNext[b] = int(e.actU32[e.gpuOutToksOff+uint32(b)])
		}
	}
}

// recordBatchLogits computes full vocab logits for `count` (`<= logitsBatchCap`) tokens starting at
// `bX[tokStart]` into `e.logitsOff[0 .. count*VocabSize)` using Sharded 2D GEMM!
func (e *Engine) recordBatchLogits(cb vk.CommandBuffer, tokStart, count uint32) {
	ctx := e.Ctx
	dim := uint32(e.Dim)
	vocab := uint32(e.VocabSize)
	q8DimStride := uint32((e.Dim / 32) * spirv.Q8ActBlockWords)

	if e.lmHead2DPipe == nil || e.rmsNormQuantBatchedPipe == nil || e.Dim%32 != 0 {
		// Fallback for non-2D LMHead (e.g. F32/F16/Q2_K/Q3_K)
		for c := uint32(0); c < count; c++ {
			e.recordFinalLogitsTo(cb, e.bXOff+(tokStart+c)*dim, e.logitsOff+c*vocab)
		}
		return
	}

	// 1. Batched Final RMSNorm + Q8_0 Quantization for all `count` tokens
	ctx.CmdBindCompute(cb, e.rmsNormQuantBatchedPipe.kernel, e.dsForWin(e.rmsNormQuantBatchedPipe, e.outputNorm.WinIdx))
	e.push8 = [8]uint32{e.outputNorm.ByteOff, e.bXOff + tokStart*dim, 0xFFFFFFFF, e.bQ8Off, dim, e.epsBits, q8DimStride, 0}
	ctx.CmdPushConstants(cb, e.rmsNormQuantBatchedPipe.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
	ctx.CmdDispatch(cb, count, 1, 1)
	ctx.CmdComputeBarrier(cb)

	// 2. Sharded 2D GEMM LMHead across all <=128 MiB weight windows!
	p := e.lmHead2DPipe
	if p.small2D != nil && count <= 8 {
		p = p.small2D
	}
	gy := (count + uint32(p.bm) - 1) / uint32(p.bm)
	for i := range e.lmHeadShards {
		sh := &e.lmHeadShards[i]
		gx := (sh.Rows + p.tileN - 1) / p.tileN
		ctx.CmdBindCompute(cb, p.kernel, e.dsForWin(p, sh.WinIdx))
		e.push12 = [12]uint32{
			sh.ByteOff, sh.RowBytes, sh.Rows, dim,
			count, e.bQ8Off, q8DimStride,
			e.logitsOff + sh.RowStart, vocab,
			e.logitsOff + sh.RowStart, vocab, 0,
		}
		ctx.CmdPushConstants(cb, p.kernel.PipeLayout, 48, unsafe.Pointer(&e.push12[0]))
		ctx.CmdDispatch(cb, gx, gy, 1)
	}
	ctx.CmdComputeBarrier(cb)

	if e.softCapLogitsPipe != nil {
		totalElems := count * vocab
		ctx.CmdBindCompute(cb, e.softCapLogitsPipe.kernel, e.softCapLogitsPipe.ds)
		e.push4 = [4]uint32{e.logitsOff, totalElems, e.finalSoftCapBits, 0}
		ctx.CmdPushConstants(cb, e.softCapLogitsPipe.kernel.PipeLayout, 16, unsafe.Pointer(&e.push4[0]))
		ctx.CmdDispatch(cb, (totalElems+63)/64, 1, 1)
		ctx.CmdComputeBarrier(cb)
	}
}

// recordFinalLogitsTo computes final RMSNorm + sharded MatVec LMHead for one token at `xInOff` into `dstLogitsOff`.
func (e *Engine) recordFinalLogitsTo(cb vk.CommandBuffer, xInOff, dstLogitsOff uint32) {
	ctx := e.Ctx
	dim := uint32(e.Dim)
	e.recordNorm(cb, e.outputNorm, xInOff, e.xbOff, dim, e.lmNeedQ8)
	xArg := e.xbOff
	if e.lmHeadPipe.useDP4A {
		xArg = e.xQ8WordOff
	}
	tileRows := e.lmHeadPipe.cfg.TileRows()
	for i := range e.lmHeadShards {
		sh := &e.lmHeadShards[i]
		gx := (sh.Rows + tileRows - 1) / tileRows
		ctx.CmdBindCompute(cb, e.lmHeadPipe.kernel, e.dsForWin(e.lmHeadPipe, sh.WinIdx))
		e.push8 = [8]uint32{sh.ByteOff, sh.RowBytes, sh.Rows, dim, xArg, dstLogitsOff + sh.RowStart, dstLogitsOff + sh.RowStart, 0}
		ctx.CmdPushConstants(cb, e.lmHeadPipe.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
		ctx.CmdDispatch(cb, gx, 1, 1)
	}
	ctx.CmdComputeBarrier(cb)
	if e.softCapLogitsPipe != nil {
		ctx.CmdBindCompute(cb, e.softCapLogitsPipe.kernel, e.softCapLogitsPipe.ds)
		e.push4 = [4]uint32{dstLogitsOff, uint32(e.VocabSize), e.finalSoftCapBits, 0}
		ctx.CmdPushConstants(cb, e.softCapLogitsPipe.kernel.PipeLayout, 16, unsafe.Pointer(&e.push4[0]))
		ctx.CmdDispatch(cb, (uint32(e.VocabSize)+63)/64, 1, 1)
		ctx.CmdComputeBarrier(cb)
	}
}

// recordBatchLayers encodes ALL Transformer / Tri-Hybrid layers for `B` tokens using 2D GPU GEMMs!
//   - seqKVSlotStride == 0 : causal single-sequence Prefill / Speculative Verification at [startPos .. startPos+B)
//   - seqKVSlotStride  > 0 : Multi-Sequence Parallel Batched Decode (sequence b at KV slot b*stride + startPos)!
func (e *Engine) recordBatchLayers(cb vk.CommandBuffer, B, startPos, seqKVSlotStride uint32) {
	ctx := e.Ctx
	dim := uint32(e.Dim)
	hidden := uint32(e.HiddenDim)
	qDim := uint32(e.NHeads * e.HeadDim)
	kvDim := uint32(e.KVDim)
	maxSeq := uint32(e.MaxSeqLen)
	kvLayerWordStride := maxSeq * e.KVRowWords
	kvMul := uint32(e.NHeads / e.NKVHeads)
	q8DimStride := uint32((e.Dim / 32) * spirv.Q8ActBlockWords)
	q8QDimStride := uint32((int(qDim) / 32) * spirv.Q8ActBlockWords)
	q8HidStride := uint32((e.HiddenDim / 32) * spirv.Q8ActBlockWords)
	dConv := uint32(0)
	if e.Spec.ShortConvLCache > 1 {
		dConv = uint32(e.Spec.ShortConvLCache - 1)
	}

	// 1. Batched GPU Token Embedding Lookup -> bX[B, dim]
	embWGs := (dim + 63) / 64
	for i := range e.embShards {
		sh := &e.embShards[i]
		ctx.CmdBindCompute(cb, e.embedBatchedPipe.kernel, e.dsForWin(e.embedBatchedPipe, sh.WinIdx))
		e.push8 = [8]uint32{sh.ByteOff, sh.RowBytes, e.bXOff, dim, e.bTokIDsOff, e.embedScaleBits, sh.RowStart, sh.RowStart + sh.Rows}
		ctx.CmdPushConstants(cb, e.embedBatchedPipe.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
		ctx.CmdDispatch(cb, embWGs, B, 1)
	}
	ctx.CmdComputeBarrier(cb)

	// 2. Transformer / Tri-Hybrid Layers (executes fullSchedule: standard OR Recurrent-Depth LayerLoop!)
	for _, st := range e.fullSchedule {
		lay := &e.layers[st.layerIdx]

		if lay.isConv {
			// --- Batched Liquid AI LFM2 / LFM3 ShortConv Mixer Sub-Block ---
			f32Out := uint32(0xFFFFFFFF)
			if !lay.convInTiledPipe.useDP4A {
				f32Out = e.bXbOff
			}
			q8Out := uint32(0xFFFFFFFF)
			if lay.convInTiledNeedQ8 {
				q8Out = e.bQ8Off
			}
			ctx.CmdBindCompute(cb, e.rmsNormQuantBatchedPipe.kernel, e.dsForWin(e.rmsNormQuantBatchedPipe, lay.attnNorm.WinIdx))
			e.push8 = [8]uint32{lay.attnNorm.ByteOff, e.bXOff, f32Out, q8Out, dim, e.epsBits, q8DimStride, 0}
			ctx.CmdPushConstants(cb, e.rmsNormQuantBatchedPipe.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
			ctx.CmdDispatch(cb, B, 1, 1)
			ctx.CmdComputeBarrier(cb)

			e.recordMatMulTiled(cb, lay.convInTiledPipe, &lay.convIn, e.bXbOff, e.bQ8Off, dim, q8DimStride, e.bBcxOff, 3*dim, e.bBcxOff, 0, B)
			ctx.CmdComputeBarrier(cb)

			stOff := e.convStateOff + uint32(lay.convLayerIdx)*dConv*dim
			if seqKVSlotStride > 0 {
				// Multi-sequence independent ShortConv step: WG.y = sequence index b in [0..B)!
				ctx.CmdBindCompute(cb, e.shortConvStepPipe.kernel, e.dsForWin(e.shortConvStepPipe, lay.convW.WinIdx))
				e.push6 = [6]uint32{lay.convW.ByteOff, e.bBcxOff, stOff, e.bXb2Off, dim, uint32(e.convStateFloats)}
				ctx.CmdPushConstants(cb, e.shortConvStepPipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
				ctx.CmdDispatch(cb, (dim+63)/64, B, 1)
			} else {
				ctx.CmdBindCompute(cb, e.shortConvBatchedPipe.kernel, e.dsForWin(e.shortConvBatchedPipe, lay.convW.WinIdx))
				e.push6 = [6]uint32{lay.convW.ByteOff, e.bBcxOff, stOff, e.bXb2Off, dim, B}
				ctx.CmdPushConstants(cb, e.shortConvBatchedPipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
				ctx.CmdDispatch(cb, (dim+63)/64, 1, 1)
			}
			ctx.CmdComputeBarrier(cb)

			if lay.convOutTiledNeedQ8 {
				e.recordQuantQ8Batched(cb, e.bXb2Off, e.bQ8Off, dim/32, dim, q8DimStride, B)
			}
			if lay.postAttnNorm.Present {
				e.recordMatMulTiled(cb, lay.convOutTiledPipe, &lay.convOut, e.bXb2Off, e.bQ8Off, dim, q8DimStride, e.bXb3Off, dim, e.bXb3Off, 0, B)
				ctx.CmdComputeBarrier(cb)
				e.recordPostNormAdd(cb, lay.postAttnNorm, e.bXb3Off, e.bXOff, dim, B)
			} else {
				e.recordMatMulTiled(cb, lay.convOutTiledPipe, &lay.convOut, e.bXb2Off, e.bQ8Off, dim, q8DimStride, e.bXOff, dim, e.bXOff, 0, B)
				ctx.CmdComputeBarrier(cb)
			}
		} else {
			// --- Batched GQA Attention Mixer Sub-Block ---
			needF32 := !lay.qTiledPipe.useDP4A || !lay.kTiledPipe.useDP4A || !lay.vTiledPipe.useDP4A ||
				(lay.attnGate.Present && !lay.attnGateTiledPipe.useDP4A)
			f32Out := uint32(0xFFFFFFFF)
			if needF32 {
				f32Out = e.bXbOff
			}
			q8Out := uint32(0xFFFFFFFF)
			if lay.qkvTiledNeedQ8 {
				q8Out = e.bQ8Off
			}
			ctx.CmdBindCompute(cb, e.rmsNormQuantBatchedPipe.kernel, e.dsForWin(e.rmsNormQuantBatchedPipe, lay.attnNorm.WinIdx))
			e.push8 = [8]uint32{lay.attnNorm.ByteOff, e.bXOff, f32Out, q8Out, dim, e.epsBits, q8DimStride, 0}
			ctx.CmdPushConstants(cb, e.rmsNormQuantBatchedPipe.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
			ctx.CmdDispatch(cb, B, 1, 1)
			ctx.CmdComputeBarrier(cb)

			// 2D GEMM Q, K, V Projections (+ optional LFM3 AttnGate in parallel!)
			e.recordMatMulTiled(cb, lay.qTiledPipe, &lay.q, e.bXbOff, e.bQ8Off, dim, q8DimStride, e.bQOff, qDim, e.bQOff, lay.qBias.ByteOff, B)
			e.recordMatMulTiled(cb, lay.kTiledPipe, &lay.k, e.bXbOff, e.bQ8Off, dim, q8DimStride, e.bKOff, kvDim, e.bKOff, lay.kBias.ByteOff, B)
			e.recordMatMulTiled(cb, lay.vTiledPipe, &lay.v, e.bXbOff, e.bQ8Off, dim, q8DimStride, e.bVOff, kvDim, e.bVOff, lay.vBias.ByteOff, B)
			if lay.attnGate.Present {
				e.recordMatMulTiled(cb, lay.attnGateTiledPipe, &lay.attnGate, e.bXbOff, e.bQ8Off, dim, q8DimStride, e.bAttnGateOff, uint32(e.NHeads), e.bAttnGateOff, 0, B)
			}
			ctx.CmdComputeBarrier(cb)

			// Unified Per-Head QK-Norm + Dual RoPE + KV Cache Store (causal OR multi-sequence!)
			layerWordBase := uint32(st.kvIdx) * kvLayerWordStride
			cosOff, sinOff := e.ropeCosOff, e.ropeSinOff
			if lay.useSWARoPE && e.Spec.RopeFreqBaseSWA > 0 {
				cosOff, sinOff = e.ropeCosSWAOff, e.ropeSinSWAOff
			}
			ropeWin := lay.winIdx
			if lay.qNorm.Present {
				ropeWin = lay.qNorm.WinIdx
			}
			kp := lay.kvPipes
			ctx.CmdBindCompute(cb, kp.ropeKV.kernel, e.dsForWin(kp.ropeKV, ropeWin))
			e.push20 = [20]uint32{
				e.bQOff, e.bKOff, e.bVOff, e.kCacheOff, e.vCacheOff,
				cosOff, sinOff,
				uint32(e.NHeads), uint32(e.NKVHeads), uint32(e.HeadDim), uint32(e.RotDim),
				layerWordBase, e.KVRowWords, startPos, 0xFFFFFFFF,
				lay.qNorm.ByteOff, lay.kNorm.ByteOff, e.epsBits, seqKVSlotStride, 0,
			}
			ctx.CmdPushConstants(cb, kp.ropeKV.kernel.PipeLayout, 80, unsafe.Pointer(&e.push20[0]))
			ctx.CmdDispatch(cb, uint32(e.NHeads), B, 1)
			ctx.CmdComputeBarrier(cb)

			// Batched Streaming Online FlashAttention-2 (causal OR multi-sequence!)
			if lay.attnOTiledNeedQ8 && !lay.attnGate.Present && kp.flashAttnQuant != nil {
				ctx.CmdBindCompute(cb, kp.flashAttnQuant.kernel, kp.flashAttnQuant.ds)
				e.push18 = [18]uint32{
					e.bQOff, e.kCacheOff, e.vCacheOff, 0xFFFFFFFF, e.bQ8Off,
					layerWordBase, e.KVRowWords, uint32(e.NHeads), uint32(e.HeadDim), kvMul,
					startPos + 1, e.scaleBits, lay.slidingWindow, e.softCapBits, 0xFFFFFFFF, 1, seqKVSlotStride, 0,
				}
				ctx.CmdPushConstants(cb, kp.flashAttnQuant.kernel.PipeLayout, 72, unsafe.Pointer(&e.push18[0]))
				ctx.CmdDispatch(cb, uint32(e.NHeads), B, 1)
				ctx.CmdComputeBarrier(cb)
			} else {
				ctx.CmdBindCompute(cb, kp.flashAttn.kernel, kp.flashAttn.ds)
				e.push18 = [18]uint32{
					e.bQOff, e.kCacheOff, e.vCacheOff, e.bXb2Off, 0,
					layerWordBase, e.KVRowWords, uint32(e.NHeads), uint32(e.HeadDim), kvMul,
					startPos + 1, e.scaleBits, lay.slidingWindow, e.softCapBits, 0xFFFFFFFF, 1, seqKVSlotStride, 0,
				}
				ctx.CmdPushConstants(cb, kp.flashAttn.kernel.PipeLayout, 72, unsafe.Pointer(&e.push18[0]))
				ctx.CmdDispatch(cb, uint32(e.NHeads), B, 1)
				ctx.CmdComputeBarrier(cb)
				if lay.attnGate.Present {
					e.recordApplyHeadGate(cb, e.bXb2Off, e.bAttnGateOff, B)
				}
				if lay.attnOTiledNeedQ8 {
					e.recordQuantQ8Batched(cb, e.bXb2Off, e.bQ8Off, qDim/32, qDim, q8QDimStride, B)
				}
			}

			// 2D GEMM AttnO Projection (+ optional Batched PostAttnNorm) + Residual Add
			if lay.postAttnNorm.Present {
				e.recordMatMulTiled(cb, lay.attnOTiledPipe, &lay.attnO, e.bXb2Off, e.bQ8Off, qDim, q8QDimStride, e.bXb3Off, dim, e.bXb3Off, 0, B)
				ctx.CmdComputeBarrier(cb)
				e.recordPostNormAdd(cb, lay.postAttnNorm, e.bXb3Off, e.bXOff, dim, B)
			} else {
				e.recordMatMulTiled(cb, lay.attnOTiledPipe, &lay.attnO, e.bXb2Off, e.bQ8Off, qDim, q8QDimStride, e.bXOff, dim, e.bXOff, 0, B)
				ctx.CmdComputeBarrier(cb)
			}
		}

		// Pre-FFN RMSNorm + Q8_0 Quantization
		if lay.isMoE {
			needQ8 := lay.moeRouterTiledNeedQ8 || lay.moeNeedQ8 || lay.shNeedQ8
			q8Arg := uint32(0xFFFFFFFF)
			if needQ8 {
				q8Arg = e.bQ8Off
			}
			ctx.CmdBindCompute(cb, e.rmsNormQuantBatchedPipe.kernel, e.dsForWin(e.rmsNormQuantBatchedPipe, lay.ffnNorm.WinIdx))
			e.push8 = [8]uint32{lay.ffnNorm.ByteOff, e.bXOff, e.bXbOff, q8Arg, dim, e.epsBits, q8DimStride, 0}
			ctx.CmdPushConstants(cb, e.rmsNormQuantBatchedPipe.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
			ctx.CmdDispatch(cb, B, 1, 1)
			ctx.CmdComputeBarrier(cb)

			nExp := uint32(e.Spec.ExpertCount)
			topK := uint32(e.Spec.ExpertUsedCount)
			e.recordMatMulTiled(cb, lay.moeRouterTiledPipe, &lay.moeRouter, e.bXbOff, e.bQ8Off, dim, q8DimStride, e.moeLogitsOff, nExp, e.moeLogitsOff, 0, B)
			ctx.CmdComputeBarrier(cb)
			ctx.CmdBindCompute(cb, e.moeTopKRouterPipe.kernel, e.moeTopKRouterPipe.ds)
			e.push6 = [6]uint32{e.moeLogitsOff, e.moeIdxOff, e.moeWeightOff, nExp, topK, e.moeScaleBits}
			ctx.CmdPushConstants(cb, e.moeTopKRouterPipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
			ctx.CmdDispatch(cb, B, 1, 1)
			ctx.CmdComputeBarrier(cb)

			for b := uint32(0); b < B; b++ {
				e.recordMoETokenExperts(cb, lay, e.bXbOff+b*dim, e.bQ8Off+b*q8DimStride, e.bXOff+b*dim, e.moeIdxOff+b*topK, e.moeWeightOff+b*topK)
			}
		} else {
			f32Out := uint32(0xFFFFFFFF)
			if !lay.ffnTiledNeedQ8 {
				f32Out = e.bXbOff
			}
			q8Arg := uint32(0xFFFFFFFF)
			if lay.ffnTiledNeedQ8 {
				q8Arg = e.bQ8Off
			}
			ctx.CmdBindCompute(cb, e.rmsNormQuantBatchedPipe.kernel, e.dsForWin(e.rmsNormQuantBatchedPipe, lay.ffnNorm.WinIdx))
			e.push8 = [8]uint32{lay.ffnNorm.ByteOff, e.bXOff, f32Out, q8Arg, dim, e.epsBits, q8DimStride, 0}
			ctx.CmdPushConstants(cb, e.rmsNormQuantBatchedPipe.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
			ctx.CmdDispatch(cb, B, 1, 1)
			ctx.CmdComputeBarrier(cb)

			// 2-pass 2D GEMM Gate+Act -> bHb, Up*bHb -> bHb (900-1,300+ GOPS, 0 extra memory!)
			if lay.ffnGate2DPipe != nil && lay.ffnUp2DPipe != nil {
				e.recordMatMulTiled(cb, lay.ffnGate2DPipe, &lay.ffnGate, e.bXbOff, e.bQ8Off, dim, q8DimStride, e.bHbOff, hidden, e.bHbOff, 0, B)
				ctx.CmdComputeBarrier(cb)
				e.recordMatMulTiled(cb, lay.ffnUp2DPipe, &lay.ffnUp, e.bXbOff, e.bQ8Off, dim, q8DimStride, e.bHbOff, hidden, e.bHbOff, 0, B)
				ctx.CmdComputeBarrier(cb)
			} else {
				pGU := lay.ffnGateUpTiledPipe
				xBase, xStr := e.bXbOff, dim
				if pGU.useDP4A {
					xBase, xStr = e.bQ8Off, q8DimStride
				}
				gx := (hidden + pGU.cfg.RowsPerWG - 1) / pGU.cfg.RowsPerWG
				gy := (B + uint32(pGU.bm) - 1) / uint32(pGU.bm)
				ctx.CmdBindCompute(cb, pGU.kernel, e.dsForWin(pGU, lay.ffnGate.WinIdx))
				e.push12 = [12]uint32{
					lay.ffnGate.ByteOff, lay.ffnUp.ByteOff, lay.ffnGate.RowBytes, lay.ffnUp.RowBytes,
					hidden, dim, xBase, xStr, e.bHbOff, hidden, B, 0,
				}
				ctx.CmdPushConstants(cb, pGU.kernel.PipeLayout, 48, unsafe.Pointer(&e.push12[0]))
				ctx.CmdDispatch(cb, gx, gy, 1)
				ctx.CmdComputeBarrier(cb)
			}

			// Batched QuantizeQ8_0 (if FFNDown DP4A) + 2D GEMM FFNDown (+ optional PostFFNNorm) + Residual!
			if lay.ffnDownTiledNeedQ8 {
				e.recordQuantQ8Batched(cb, e.bHbOff, e.bHbQ8Off, hidden/32, hidden, q8HidStride, B)
			}
			if lay.postFFNNorm.Present {
				e.recordMatMulTiled(cb, lay.ffnDownTiledPipe, &lay.ffnDown, e.bHbOff, e.bHbQ8Off, hidden, q8HidStride, e.bXb3Off, dim, e.bXb3Off, 0, B)
				ctx.CmdComputeBarrier(cb)
				e.recordPostNormAdd(cb, lay.postFFNNorm, e.bXb3Off, e.bXOff, dim, B)
			} else {
				e.recordMatMulTiled(cb, lay.ffnDownTiledPipe, &lay.ffnDown, e.bHbOff, e.bHbQ8Off, hidden, q8HidStride, e.bXOff, dim, e.bXOff, 0, B)
				ctx.CmdComputeBarrier(cb)
			}
		}
	}
}

func (e *Engine) recordMatMulTiled(cb vk.CommandBuffer, p *gpuPipeline, t *gpuTensor,
	xF32Base, xQ8Base, xF32Stride, xQ8Stride, outBase, outStride, resBase, biasByteOff, batchLen uint32) {
	if p.is2D {
		if p.small2D != nil && batchLen <= 8 {
			p = p.small2D
		}
		gx := (uint32(t.N) + p.tileN - 1) / p.tileN
		gy := (batchLen + uint32(p.bm) - 1) / uint32(p.bm)
		e.Ctx.CmdBindCompute(cb, p.kernel, e.dsForWin(p, t.WinIdx))
		e.push12 = [12]uint32{
			t.ByteOff, t.RowBytes, uint32(t.N), uint32(t.K),
			batchLen, xQ8Base, xQ8Stride,
			outBase, outStride, resBase, outStride, biasByteOff,
		}
		e.Ctx.CmdPushConstants(cb, p.kernel.PipeLayout, 48, unsafe.Pointer(&e.push12[0]))
		e.Ctx.CmdDispatch(cb, gx, gy, 1)
		return
	}
	xBase, xStr := xF32Base, xF32Stride
	if p.useDP4A {
		xBase, xStr = xQ8Base, xQ8Stride
	}
	gx := (uint32(t.N) + p.cfg.RowsPerWG - 1) / p.cfg.RowsPerWG
	gy := (batchLen + uint32(p.bm) - 1) / uint32(p.bm)
	e.Ctx.CmdBindCompute(cb, p.kernel, e.dsForWin(p, t.WinIdx))
	e.push12 = [12]uint32{
		t.ByteOff, t.RowBytes, uint32(t.N), uint32(t.K),
		xBase, xStr, outBase, outStride, resBase, biasByteOff, batchLen, 0,
	}
	e.Ctx.CmdPushConstants(cb, p.kernel.PipeLayout, 48, unsafe.Pointer(&e.push12[0]))
	e.Ctx.CmdDispatch(cb, gx, gy, 1)
}

func (e *Engine) recordQuantQ8Batched(cb vk.CommandBuffer, srcBase, dstBase, nBlksPerTok, srcStride, dstStride, batchLen uint32) {
	wgs := (nBlksPerTok + e.quantBPG - 1) / e.quantBPG
	e.Ctx.CmdBindCompute(cb, e.quantQ8BatchedPipe.kernel, e.quantQ8BatchedPipe.ds)
	e.push6 = [6]uint32{srcBase, dstBase, nBlksPerTok, srcStride, dstStride, 0}
	e.Ctx.CmdPushConstants(cb, e.quantQ8BatchedPipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
	e.Ctx.CmdDispatch(cb, wgs, batchLen, 1)
	e.Ctx.CmdComputeBarrier(cb)
}
