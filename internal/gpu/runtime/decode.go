package runtime

import (
	"unsafe"

	"github.com/cdlus/infer/internal/gpu/spirv"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/hires"
)

// MatchPrefix compares promptTokens against cached GPU KV token history and returns how many
// prefix tokens can be reused without GPU recomputation (leaving at least the final token to evaluate).
// Strictly 0 heap allocations!
func (e *Engine) MatchPrefix(promptTokens []int) int {
	if e.Spec.NumConvLayers > 0 || len(promptTokens) == 0 || e.kvSeqLen == 0 {
		e.ResetKV()
		return 0
	}
	maxMatch := e.kvSeqLen
	if len(promptTokens)-1 < maxMatch {
		maxMatch = len(promptTokens) - 1
	}
	matched := 0
	for matched < maxMatch && e.kvTokens[matched] == promptTokens[matched] {
		matched++
	}
	e.kvSeqLen = matched
	e.kvTotalPos = matched
	e.kvStats.SeqLen = matched
	e.kvStats.BytesUsed = e.kvLayers * matched * e.KVDType.RowBytes(e.KVDim) * 2
	if matched > 0 {
		e.kvStats.PrefixHits++
		e.kvStats.PrefixTokens += matched
	}
	return matched
}

// evictSlidingWindow preserves the first SinkTokens + recent window in GPU KV cache when full.
// Operates in-place directly on unified GPU memory for F32, F16, and Q8_0 KV caches (0 allocs!).
func (e *Engine) evictSlidingWindow() int {
	sink := e.SinkTokens
	drop := (e.MaxSeqLen - sink) / 2
	if drop < 1 {
		drop = 1
	}
	keep := e.MaxSeqLen - sink - drop
	rowBytes := e.KVDType.RowBytes(e.KVDim)
	layerBytes := e.MaxSeqLen * rowBytes

	kBaseByte := int(e.kCacheOff) * 4
	vBaseByte := int(e.vCacheOff) * 4
	for l := 0; l < e.kvLayers; l++ {
		lOff := l * layerBytes
		dstOff := lOff + sink*rowBytes
		srcOff := lOff + (sink+drop)*rowBytes
		nBytes := keep * rowBytes
		copy(e.bufAct.Mapped[kBaseByte+dstOff:kBaseByte+dstOff+nBytes], e.bufAct.Mapped[kBaseByte+srcOff:kBaseByte+srcOff+nBytes])
		copy(e.bufAct.Mapped[vBaseByte+dstOff:vBaseByte+dstOff+nBytes], e.bufAct.Mapped[vBaseByte+srcOff:vBaseByte+srcOff+nBytes])
	}
	copy(e.kvTokens[sink:sink+keep], e.kvTokens[sink+drop:sink+drop+keep])
	e.kvSeqLen = sink + keep
	e.kvStats.SeqLen = e.kvSeqLen
	e.kvStats.BytesUsed = e.kvLayers * e.kvSeqLen * rowBytes * 2
	e.kvStats.Evictions++
	return e.kvSeqLen
}

// Forward runs a complete single-token GPU forward pass using pre-recorded static command buffers
// (writes 3 uint32s to unified memory + ONE SubmitAndWait — 0 command recording, 0 Go heap allocations!).
// Automatically switches to Split-K FlashDecoding when context length >= SplitKThreshold!
func (e *Engine) Forward(token int, pos int) []float32 {
	if token < 0 || token >= e.VocabSize {
		token = 0
	}
	slot := pos
	if slot < 0 {
		slot = 0
	}
	if slot >= e.MaxSeqLen {
		slot = e.evictSlidingWindow()
	}

	e.actU32[e.dynOff+0] = uint32(token)
	e.actU32[e.dynOff+1] = uint32(slot)
	e.actU32[e.dynOff+2] = uint32(slot + 1)
	if slot >= SplitKThreshold {
		e.Ctx.SubmitAndWait(e.decodeSplitCmd)
	} else {
		e.Ctx.SubmitAndWait(e.decodeCmd)
	}

	e.kvTokens[slot] = token
	if slot+1 > e.kvSeqLen {
		e.kvSeqLen = slot + 1
	}
	e.kvTotalPos++
	e.kvStats.SeqLen = e.kvSeqLen
	e.kvStats.BytesUsed = e.kvLayers * e.kvSeqLen * e.KVDType.RowBytes(e.KVDim) * 2
	return e.logits
}

// recordArgMaxGPU dispatches 2-stage Subgroup GPU ArgMax over logitsOff[0..VocabSize),
// writes the winning token ID to outTokOff, and optionally advances dynOff[0..2] right on GPU!
func (e *Engine) recordArgMaxGPU(cb vk.CommandBuffer, logitsOff, outTokOff, dynArg uint32) {
	ctx := e.Ctx
	numGroups := spirv.ArgMaxNumGroups
	maxUseful := (uint32(e.VocabSize) + 63) / 64
	if maxUseful < numGroups {
		numGroups = maxUseful
	}
	if numGroups < 1 {
		numGroups = 1
	}

	ctx.CmdBindCompute(cb, e.argMaxStage1Pipe.kernel, e.argMaxStage1Pipe.ds)
	e.push6 = [6]uint32{logitsOff, uint32(e.VocabSize), e.argmaxValOff, e.argmaxIdxOff, numGroups * 64, 0}
	ctx.CmdPushConstants(cb, e.argMaxStage1Pipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
	ctx.CmdDispatch(cb, numGroups, 1, 1)
	ctx.CmdComputeBarrier(cb)

	ctx.CmdBindCompute(cb, e.argMaxStage2Pipe.kernel, e.argMaxStage2Pipe.ds)
	e.push6 = [6]uint32{e.argmaxValOff, e.argmaxIdxOff, numGroups, outTokOff, dynArg, 0}
	ctx.CmdPushConstants(cb, e.argMaxStage2Pipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
	ctx.CmdDispatch(cb, 1, 1, 1)
	ctx.CmdComputeBarrier(cb)
}

// ForwardArgMaxGPU runs a single-token GPU forward pass + GPU-resident Subgroup ArgMax,
// returning ONLY the 4-byte winning token ID (0 MB logit readback, 0 Go heap allocations!).
func (e *Engine) ForwardArgMaxGPU(token int, pos int) int {
	if token < 0 || token >= e.VocabSize {
		token = 0
	}
	slot := pos
	if slot < 0 {
		slot = 0
	}
	if slot >= e.MaxSeqLen {
		slot = e.evictSlidingWindow()
	}

	e.actU32[e.dynOff+0] = uint32(token)
	e.actU32[e.dynOff+1] = uint32(slot)
	e.actU32[e.dynOff+2] = uint32(slot + 1)
	if slot >= SplitKThreshold {
		e.Ctx.SubmitAndWait(e.decodeArgMaxSplitCmd)
	} else {
		e.Ctx.SubmitAndWait(e.decodeArgMaxCmd)
	}

	e.kvTokens[slot] = token
	if slot+1 > e.kvSeqLen {
		e.kvSeqLen = slot + 1
	}
	e.kvTotalPos++
	e.kvStats.SeqLen = e.kvSeqLen
	e.kvStats.BytesUsed = e.kvLayers * e.kvSeqLen * e.KVDType.RowBytes(e.KVDim) * 2
	return int(e.actU32[e.gpuOutToksOff])
}

// DecodeGreedyBurstGPU autonomously generates up to `maxSteps` greedy tokens directly on the GPU
// in 8-token bursts (ONE Vulkan submit per 8 tokens, 32-byte readback, 0 CPU logit scans, 0 allocs!).
// Feeds `startTok` at `startPos`, writes each predicted token to `outBuf` (if non-nil), and stops
// immediately when `stopFn(tok)` returns true (rolling back kvSeqLen cleanly).
// Returns (numGenerated, lastPos).
func (e *Engine) DecodeGreedyBurstGPU(startTok int, startPos int, maxSteps int, stopFn func(int) bool, outBuf []int) (int, int) {
	tok := startTok
	pos := startPos
	generated := 0
	for generated < maxSteps {
		rem := maxSteps - generated
		slot := pos
		if slot < 0 {
			slot = 0
		}
		if slot >= e.MaxSeqLen {
			slot = e.evictSlidingWindow()
			pos = slot
		}
		if rem >= DecodeBurstSize && slot+DecodeBurstSize <= e.MaxSeqLen {
			if tok < 0 || tok >= e.VocabSize {
				tok = 0
			}
			e.actU32[e.dynOff+0] = uint32(tok)
			e.actU32[e.dynOff+1] = uint32(slot)
			e.actU32[e.dynOff+2] = uint32(slot + 1)
			if slot >= SplitKThreshold {
				e.Ctx.SubmitAndWait(e.decodeBurstSplitCmd)
			} else {
				e.Ctx.SubmitAndWait(e.decodeBurstCmd)
			}
			stopped := false
			curInput := tok
			for s := 0; s < DecodeBurstSize; s++ {
				e.kvTokens[slot+s] = curInput
				nextTok := int(e.actU32[e.gpuOutToksOff+uint32(s)])
				if outBuf != nil && generated < len(outBuf) {
					outBuf[generated] = nextTok
				}
				generated++
				pos = slot + s + 1
				curInput = nextTok
				if stopFn != nil && stopFn(nextTok) {
					stopped = true
					break
				}
			}
			tok = curInput
			if pos > e.kvSeqLen {
				e.kvSeqLen = pos
			}
			e.kvTotalPos += pos - slot
			e.kvStats.SeqLen = e.kvSeqLen
			e.kvStats.BytesUsed = e.kvLayers * e.kvSeqLen * e.KVDType.RowBytes(e.KVDim) * 2
			if stopped {
				break
			}
		} else {
			nextTok := e.ForwardArgMaxGPU(tok, pos)
			if outBuf != nil && generated < len(outBuf) {
				outBuf[generated] = nextTok
			}
			generated++
			pos = e.kvSeqLen
			tok = nextTok
			if stopFn != nil && stopFn(nextTok) {
				break
			}
		}
	}
	return generated, pos
}

// PrefillWithPrefixCache reuses any matching GPU KV-cache prefix from previous prompts
// and only runs Tiled GPU GEMM Prefill on the non-matching suffix! Strictly 0 heap allocations!
func (e *Engine) PrefillWithPrefixCache(promptTokens []int) (logits []float32, reused int, computed int) {
	reused = e.MatchPrefix(promptTokens)
	suffix := promptTokens[reused:]
	computed = len(suffix)
	if computed > 0 {
		logits = e.Prefill(suffix, reused)
	} else {
		logits = e.logits
	}
	return logits, reused, computed
}

func (e *Engine) recordEmbed(cb vk.CommandBuffer, token uint32, dynArg uint32) {
	ctx := e.Ctx
	dim := uint32(e.Dim)
	wgs := (dim + 63) / 64
	for i := range e.embShards {
		sh := &e.embShards[i]
		ctx.CmdBindCompute(cb, e.embedPipe.kernel, e.dsForWin(e.embedPipe, sh.WinIdx))
		e.push8 = [8]uint32{sh.ByteOff, sh.RowBytes, e.xOff, dim, token, dynArg, sh.RowStart, sh.RowStart + sh.Rows}
		ctx.CmdPushConstants(cb, e.embedPipe.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
		ctx.CmdDispatch(cb, wgs, 1, 1)
	}
	ctx.CmdComputeBarrier(cb)
}

// recordToken encodes the ENTIRE Transformer / Tri-Hybrid forward pass for one token into cb (0 heap allocations).
func (e *Engine) recordToken(cb vk.CommandBuffer, token int, pos int, computeLogits bool, dynamicState bool, useSplitK bool) {
	e.recordTokenWithSchedule(cb, token, pos, computeLogits, dynamicState, useSplitK, e.fullSchedule)
}

func (e *Engine) recordTokenWithSchedule(cb vk.CommandBuffer, token int, pos int, computeLogits bool, dynamicState bool, useSplitK bool, sched []layerStep) {
	ctx := e.Ctx
	dim := uint32(e.Dim)
	hidden := uint32(e.HiddenDim)
	qDim := uint32(e.NHeads * e.HeadDim)
	maxSeq := uint32(e.MaxSeqLen)
	kvLayerWordStride := maxSeq * e.KVRowWords
	dynArg := uint32(0xFFFFFFFF)
	if dynamicState {
		dynArg = e.dynOff
	}

	// 1. GPU Token Embedding Lookup (sharded across <= MaxStorageBufferRange windows, Gemma scale baked in) -> bufAct[xOff]
	e.recordEmbed(cb, uint32(token), dynArg)

	kvMul := uint32(e.NHeads / e.NKVHeads)
	seqLen := uint32(pos + 1)
	dConv := uint32(0)
	if e.Spec.ShortConvLCache > 1 {
		dConv = uint32(e.Spec.ShortConvLCache - 1)
	}

	// 2. Transformer / Tri-Hybrid Layers (supports standard, LayerSkip, and Recurrent-Depth LayerLoop schedules!)
	for _, st := range sched {
		lay := &e.layers[st.layerIdx]

		if lay.isConv {
			// --- Liquid AI LFM2 / LFM3 Gated ShortConv Mixer Sub-Block ---
			normOut := e.xbOff
			if lay.convInPipe.useDP4A {
				normOut = 0xFFFFFFFF
			}
			e.recordNorm(cb, lay.attnNorm, e.xOff, normOut, dim, lay.convInNeedQ8)
			e.recordMatVec(cb, lay.convInPipe, &lay.convIn, e.xbOff, e.bcxOff, e.bcxOff, 0)
			ctx.CmdComputeBarrier(cb)

			stOff := e.convStateOff + uint32(lay.convLayerIdx)*dConv*dim
			ctx.CmdBindCompute(cb, e.shortConvStepPipe.kernel, e.dsForWin(e.shortConvStepPipe, lay.convW.WinIdx))
			e.push6 = [6]uint32{lay.convW.ByteOff, e.bcxOff, stOff, e.xb2Off, dim, 0}
			ctx.CmdPushConstants(cb, e.shortConvStepPipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
			ctx.CmdDispatch(cb, (dim+63)/64, 1, 1)
			ctx.CmdComputeBarrier(cb)

			if lay.convOutNeedQ8 {
				e.recordQuantQ8(cb, e.xb2Off, dim)
			}
			if lay.postAttnNorm.Present {
				e.recordMatVec(cb, lay.convOutPipe, &lay.convOut, e.xb2Off, e.xb3Off, e.xb3Off, 0)
				ctx.CmdComputeBarrier(cb)
				e.recordPostNormAdd(cb, lay.postAttnNorm, e.xb3Off, e.xOff, dim, 1)
			} else {
				e.recordMatVec(cb, lay.convOutPipe, &lay.convOut, e.xb2Off, e.xOff, e.xOff, 0)
				ctx.CmdComputeBarrier(cb)
			}
		} else {
			// --- GQA Attention Mixer Sub-Block ---
			// 2a. Pre-Attention RMSNorm (+ fused QuantizeQ8_0 when DP4A!)
			normOut := e.xbOff
			if lay.useFusedQKV && lay.qkvPipe.useDP4A && (!lay.attnGate.Present || lay.attnGatePipe.useDP4A) {
				normOut = 0xFFFFFFFF
			}
			e.recordNorm(cb, lay.attnNorm, e.xOff, normOut, dim, lay.qkvNeedQ8)

			// 2b. Attention Q, K, V projections (+ optional LFM3 Headwise AttnGate in parallel!)
			if lay.useFusedQKV {
				p := lay.qkvPipe
				xArg := e.xbOff
				if p.useDP4A {
					xArg = e.xQ8WordOff
				}
				totalN := uint32(lay.q.N + lay.k.N + lay.v.N)
				gx := (totalN + p.cfg.RowsPerWG - 1) / p.cfg.RowsPerWG
				ctx.CmdBindCompute(cb, p.kernel, e.dsForWin(p, lay.q.WinIdx))
				e.push14 = [14]uint32{
					lay.q.ByteOff, lay.k.ByteOff, lay.v.ByteOff,
					lay.q.RowBytes, lay.k.RowBytes, lay.v.RowBytes,
					uint32(lay.q.N), uint32(lay.k.N), uint32(lay.v.N), dim,
					xArg, e.qOff, e.kOff, e.vOff,
				}
				ctx.CmdPushConstants(cb, p.kernel.PipeLayout, 56, unsafe.Pointer(&e.push14[0]))
				ctx.CmdDispatch(cb, gx, 1, 1)
			} else {
				e.recordMatVec(cb, lay.qPipe, &lay.q, e.xbOff, e.qOff, e.qOff, lay.qBias.ByteOff)
				e.recordMatVec(cb, lay.kPipe, &lay.k, e.xbOff, e.kOff, e.kOff, lay.kBias.ByteOff)
				e.recordMatVec(cb, lay.vPipe, &lay.v, e.xbOff, e.vOff, e.vOff, lay.vBias.ByteOff)
			}
			if lay.attnGate.Present {
				e.recordMatVec(cb, lay.attnGatePipe, &lay.attnGate, e.xbOff, e.attnGateOff, e.attnGateOff, 0)
			}
			ctx.CmdComputeBarrier(cb)

			// 2c. Unified Fused Per-Head QK-Norm (Qwen3/Gemma3/LFM3) + Dual RoPE + KV Cache Store (F32 / F16 / Q8_0!)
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
				e.qOff, e.kOff, e.vOff, e.kCacheOff, e.vCacheOff,
				cosOff, sinOff,
				uint32(e.NHeads), uint32(e.NKVHeads), uint32(e.HeadDim), uint32(e.RotDim),
				layerWordBase, e.KVRowWords, uint32(pos), dynArg,
				lay.qNorm.ByteOff, lay.kNorm.ByteOff, e.epsBits, 0, 0,
			}
			ctx.CmdPushConstants(cb, kp.ropeKV.kernel.PipeLayout, 80, unsafe.Pointer(&e.push20[0]))
			ctx.CmdDispatch(cb, uint32(e.NHeads), 1, 1)
			ctx.CmdComputeBarrier(cb)

			// 2d. Streaming Online FlashAttention-2 (O(1) scratch, SlidingWindow, SoftCap, optional Split-K + HeadGate!)
			canFusedAttnQuant := lay.attnONeedQ8 && !lay.attnGate.Present
			if useSplitK {
				ctx.CmdBindCompute(cb, kp.flashAttnSplit.kernel, kp.flashAttnSplit.ds)
				e.push18 = [18]uint32{
					e.qOff, e.kCacheOff, e.vCacheOff, e.xb2Off, e.splitScratchOff,
					layerWordBase, e.KVRowWords, uint32(e.NHeads), uint32(e.HeadDim), kvMul,
					seqLen, e.scaleBits, lay.slidingWindow, e.softCapBits, dynArg, SplitKNumSplits, 0, 0,
				}
				ctx.CmdPushConstants(cb, kp.flashAttnSplit.kernel.PipeLayout, 72, unsafe.Pointer(&e.push18[0]))
				ctx.CmdDispatch(cb, uint32(e.NHeads), 1, SplitKNumSplits)
				ctx.CmdComputeBarrier(cb)

				if canFusedAttnQuant && e.flashAttnReduceQuantPipe != nil {
					ctx.CmdBindCompute(cb, e.flashAttnReduceQuantPipe.kernel, e.flashAttnReduceQuantPipe.ds)
					e.push7 = [7]uint32{e.splitScratchOff, 0xFFFFFFFF, e.xQ8WordOff, uint32(e.NHeads), uint32(e.HeadDim), SplitKNumSplits, 0}
					ctx.CmdPushConstants(cb, e.flashAttnReduceQuantPipe.kernel.PipeLayout, 28, unsafe.Pointer(&e.push7[0]))
					ctx.CmdDispatch(cb, uint32(e.NHeads), 1, 1)
					ctx.CmdComputeBarrier(cb)
				} else {
					ctx.CmdBindCompute(cb, e.flashAttnReducePipe.kernel, e.flashAttnReducePipe.ds)
					e.push7 = [7]uint32{e.splitScratchOff, e.xb2Off, 0, uint32(e.NHeads), uint32(e.HeadDim), SplitKNumSplits, 0}
					ctx.CmdPushConstants(cb, e.flashAttnReducePipe.kernel.PipeLayout, 28, unsafe.Pointer(&e.push7[0]))
					ctx.CmdDispatch(cb, uint32(e.NHeads), 1, 1)
					ctx.CmdComputeBarrier(cb)
					if lay.attnGate.Present {
						e.recordApplyHeadGate(cb, e.xb2Off, e.attnGateOff, 1)
					}
					if lay.attnONeedQ8 {
						e.recordQuantQ8(cb, e.xb2Off, qDim)
					}
				}
			} else if canFusedAttnQuant && kp.flashAttnQuant != nil {
				ctx.CmdBindCompute(cb, kp.flashAttnQuant.kernel, kp.flashAttnQuant.ds)
				e.push18 = [18]uint32{
					e.qOff, e.kCacheOff, e.vCacheOff, 0xFFFFFFFF, e.xQ8WordOff,
					layerWordBase, e.KVRowWords, uint32(e.NHeads), uint32(e.HeadDim), kvMul,
					seqLen, e.scaleBits, lay.slidingWindow, e.softCapBits, dynArg, 1, 0, 0,
				}
				ctx.CmdPushConstants(cb, kp.flashAttnQuant.kernel.PipeLayout, 72, unsafe.Pointer(&e.push18[0]))
				ctx.CmdDispatch(cb, uint32(e.NHeads), 1, 1)
				ctx.CmdComputeBarrier(cb)
			} else {
				ctx.CmdBindCompute(cb, kp.flashAttn.kernel, kp.flashAttn.ds)
				e.push18 = [18]uint32{
					e.qOff, e.kCacheOff, e.vCacheOff, e.xb2Off, 0,
					layerWordBase, e.KVRowWords, uint32(e.NHeads), uint32(e.HeadDim), kvMul,
					seqLen, e.scaleBits, lay.slidingWindow, e.softCapBits, dynArg, 1, 0, 0,
				}
				ctx.CmdPushConstants(cb, kp.flashAttn.kernel.PipeLayout, 72, unsafe.Pointer(&e.push18[0]))
				ctx.CmdDispatch(cb, uint32(e.NHeads), 1, 1)
				ctx.CmdComputeBarrier(cb)
				if lay.attnGate.Present {
					e.recordApplyHeadGate(cb, e.xb2Off, e.attnGateOff, 1)
				}
				if lay.attnONeedQ8 {
					e.recordQuantQ8(cb, e.xb2Off, qDim)
				}
			}

			// 2e. Attention Output Projection (+ optional Gemma 2/3 / LFM3 PostAttnNorm) + Residual Add
			if lay.postAttnNorm.Present {
				e.recordMatVec(cb, lay.attnOPipe, &lay.attnO, e.xb2Off, e.xb3Off, e.xb3Off, 0)
				ctx.CmdComputeBarrier(cb)
				e.recordPostNormAdd(cb, lay.postAttnNorm, e.xb3Off, e.xOff, dim, 1)
			} else {
				e.recordMatVec(cb, lay.attnOPipe, &lay.attnO, e.xb2Off, e.xOff, e.xOff, 0)
				ctx.CmdComputeBarrier(cb)
			}
		}

		// 2f. Pre-FFN RMSNorm
		if lay.isMoE {
			needQ8 := lay.moeRouterNeedQ8 || lay.moeNeedQ8 || lay.shNeedQ8
			e.recordNorm(cb, lay.ffnNorm, e.xOff, e.xbOff, dim, needQ8)

			// 2g-MoE: Router MatVec -> TopK Softmax -> K Active Experts (+ Optional Shared Expert)!
			e.recordMatVec(cb, lay.moeRouterPipe, &lay.moeRouter, e.xbOff, e.moeLogitsOff, e.moeLogitsOff, 0)
			ctx.CmdComputeBarrier(cb)
			ctx.CmdBindCompute(cb, e.moeTopKRouterPipe.kernel, e.moeTopKRouterPipe.ds)
			e.push6 = [6]uint32{e.moeLogitsOff, e.moeIdxOff, e.moeWeightOff, uint32(e.Spec.ExpertCount), uint32(e.Spec.ExpertUsedCount), e.moeScaleBits}
			ctx.CmdPushConstants(cb, e.moeTopKRouterPipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
			ctx.CmdDispatch(cb, 1, 1, 1)
			ctx.CmdComputeBarrier(cb)

			e.recordMoETokenExperts(cb, lay, e.xbOff, e.xQ8WordOff, e.xOff, e.moeIdxOff, e.moeWeightOff)
		} else {
			ffnNormOut := e.xbOff
			if lay.useFusedSwiGLU && lay.swigluPipe.useDP4A {
				ffnNormOut = 0xFFFFFFFF
			}
			e.recordNorm(cb, lay.ffnNorm, e.xOff, ffnNormOut, dim, lay.ffnNeedQ8)

			// 2g. Fused Gate + Up + (SiLU|GeLU) (+ optional Q8_0 output quantization -> hbQ8WordOff!)
			if lay.useFusedSwiGLU {
				p := lay.swigluPipe
				xArg := e.xbOff
				if p.useDP4A {
					xArg = e.xQ8WordOff
				}
				outArg := e.hbOff
				gx := (hidden + p.cfg.RowsPerWG - 1) / p.cfg.RowsPerWG
				if lay.swigluQuantOut {
					outArg = e.hbQ8WordOff
					gx = hidden / 32
				}
				ctx.CmdBindCompute(cb, p.kernel, e.dsForWin(p, lay.ffnGate.WinIdx))
				e.push8 = [8]uint32{
					lay.ffnGate.ByteOff, lay.ffnUp.ByteOff, lay.ffnGate.RowBytes, lay.ffnUp.RowBytes,
					hidden, dim, xArg, outArg,
				}
				ctx.CmdPushConstants(cb, p.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
				ctx.CmdDispatch(cb, gx, 1, 1)
				ctx.CmdComputeBarrier(cb)
			} else {
				e.recordMatVec(cb, lay.gatePipe, &lay.ffnGate, e.xbOff, e.hbOff, e.hbOff, 0)
				e.recordMatVec(cb, lay.upPipe, &lay.ffnUp, e.xbOff, e.hb2Off, e.hb2Off, 0)
				ctx.CmdComputeBarrier(cb)
				ctx.CmdBindCompute(cb, e.mulPipe.kernel, e.mulPipe.ds)
				e.push3 = [3]uint32{e.hbOff, e.hb2Off, hidden}
				ctx.CmdPushConstants(cb, e.mulPipe.kernel.PipeLayout, 12, unsafe.Pointer(&e.push3[0]))
				ctx.CmdDispatch(cb, (hidden+63)/64, 1, 1)
				ctx.CmdComputeBarrier(cb)
			}

			// 2h. FFN Down Projection (+ optional Gemma 2/3 / LFM3 PostFFNNorm) + Residual Add
			dstOff := e.xOff
			if lay.postFFNNorm.Present {
				dstOff = e.xb3Off
			}
			if lay.swigluQuantOut {
				e.recordMatVecQ8(cb, lay.ffnDownPipe, &lay.ffnDown, e.hbQ8WordOff, dstOff, dstOff, 0)
			} else {
				if lay.ffnDownNeedQ8 {
					e.recordQuantQ8To(cb, e.hbOff, e.hbQ8WordOff, hidden)
					e.recordMatVecQ8(cb, lay.ffnDownPipe, &lay.ffnDown, e.hbQ8WordOff, dstOff, dstOff, 0)
				} else {
					e.recordMatVec(cb, lay.ffnDownPipe, &lay.ffnDown, e.hbOff, dstOff, dstOff, 0)
				}
			}
			ctx.CmdComputeBarrier(cb)
			if lay.postFFNNorm.Present {
				e.recordPostNormAdd(cb, lay.postFFNNorm, e.xb3Off, e.xOff, dim, 1)
			}
		}
	}

	// 3. Final RMSNorm + Sharded LM Head (+ optional Gemma 2 Final Logit Soft-Capping!)
	if computeLogits {
		e.recordFinalLogits(cb, e.xOff)
	}
}

func (e *Engine) recordApplyHeadGate(cb vk.CommandBuffer, xb2Base, gateBase, batchSize uint32) {
	ctx := e.Ctx
	qDim := uint32(e.NHeads * e.HeadDim)
	ctx.CmdBindCompute(cb, e.applyHeadGatePipe.kernel, e.applyHeadGatePipe.ds)
	e.push6 = [6]uint32{xb2Base, gateBase, uint32(e.NHeads), uint32(e.HeadDim), qDim, 0}
	ctx.CmdPushConstants(cb, e.applyHeadGatePipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
	ctx.CmdDispatch(cb, (qDim+63)/64, batchSize, 1)
	ctx.CmdComputeBarrier(cb)
}

func (e *Engine) recordMoETokenExperts(cb vk.CommandBuffer, lay *gpuLayer, xbOff, xQ8Off, xAccumOff, idxBaseOff, wBaseOff uint32) {
	ctx := e.Ctx
	dim := uint32(e.Dim)
	expH := uint32(lay.moeGate.N)
	pGU := lay.moeGateUpPipe
	pD := lay.moeDownPipe
	xArg := xbOff
	if pGU.useDP4A {
		xArg = xQ8Off
	}
	gxGU := (expH + pGU.cfg.RowsPerWG - 1) / pGU.cfg.RowsPerWG
	gxD := (dim + pD.cfg.RowsPerWG - 1) / pD.cfg.RowsPerWG

	for k := uint32(0); k < uint32(e.Spec.ExpertUsedCount); k++ {
		ctx.CmdBindCompute(cb, pGU.kernel, e.dsForWin(pGU, lay.moeGate.WinIdx))
		e.push12 = [12]uint32{
			lay.moeGate.ByteOff, lay.moeUp.ByteOff, lay.moeGate.RowBytes, lay.moeUp.RowBytes,
			lay.moeGate.ExpertBytes, lay.moeUp.ExpertBytes, expH, dim,
			xArg, e.hbOff, idxBaseOff + k, 0,
		}
		ctx.CmdPushConstants(cb, pGU.kernel.PipeLayout, 48, unsafe.Pointer(&e.push12[0]))
		ctx.CmdDispatch(cb, gxGU, 1, 1)
		ctx.CmdComputeBarrier(cb)

		hArg := e.hbOff
		if lay.moeDownNeedQ8 {
			e.recordQuantQ8To(cb, e.hbOff, e.hbQ8WordOff, expH)
			hArg = e.hbQ8WordOff
		}
		ctx.CmdBindCompute(cb, pD.kernel, e.dsForWin(pD, lay.moeDown.WinIdx))
		e.push10 = [10]uint32{
			lay.moeDown.ByteOff, lay.moeDown.RowBytes, lay.moeDown.ExpertBytes,
			dim, expH, hArg, xAccumOff, idxBaseOff + k, wBaseOff + k, 0,
		}
		ctx.CmdPushConstants(cb, pD.kernel.PipeLayout, 40, unsafe.Pointer(&e.push10[0]))
		ctx.CmdDispatch(cb, gxD, 1, 1)
		ctx.CmdComputeBarrier(cb)
	}

	if lay.hasSharedExp {
		shH := uint32(lay.shGate.N)
		pShGU := lay.shGateUpPipe
		shXArg := xbOff
		if pShGU.useDP4A {
			shXArg = xQ8Off
		}
		gxSh := (shH + pShGU.cfg.RowsPerWG - 1) / pShGU.cfg.RowsPerWG
		ctx.CmdBindCompute(cb, pShGU.kernel, e.dsForWin(pShGU, lay.shGate.WinIdx))
		e.push8 = [8]uint32{
			lay.shGate.ByteOff, lay.shUp.ByteOff, lay.shGate.RowBytes, lay.shUp.RowBytes,
			shH, dim, shXArg, e.hbOff,
		}
		ctx.CmdPushConstants(cb, pShGU.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
		ctx.CmdDispatch(cb, gxSh, 1, 1)
		ctx.CmdComputeBarrier(cb)

		shHArg := e.hbOff
		if lay.shDownNeedQ8 {
			e.recordQuantQ8To(cb, e.hbOff, e.hbQ8WordOff, shH)
			shHArg = e.hbQ8WordOff
		}
		if lay.shGateInp.Present {
			e.recordMatVecQ8(cb, lay.shDownPipe, &lay.shDown, shHArg, e.xb3Off, e.xb3Off, 0)
			ctx.CmdComputeBarrier(cb)
			ctx.CmdBindCompute(cb, e.shExpGateAccumPipe.kernel, e.dsForWin(e.shExpGateAccumPipe, lay.shGateInp.WinIdx))
			e.push6 = [6]uint32{lay.shGateInp.ByteOff, xbOff, e.xb3Off, xAccumOff, dim, 0}
			ctx.CmdPushConstants(cb, e.shExpGateAccumPipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
			ctx.CmdDispatch(cb, 1, 1, 1)
			ctx.CmdComputeBarrier(cb)
		} else {
			e.recordMatVecQ8(cb, lay.shDownPipe, &lay.shDown, shHArg, xAccumOff, xAccumOff, 0)
			ctx.CmdComputeBarrier(cb)
		}
	}
}

func (e *Engine) recordFinalLogits(cb vk.CommandBuffer, xInOff uint32) {
	ctx := e.Ctx
	dim := uint32(e.Dim)
	lmNormOut := e.xbOff
	if e.lmNeedQ8 {
		lmNormOut = 0xFFFFFFFF
	}
	e.recordNorm(cb, e.outputNorm, xInOff, lmNormOut, dim, e.lmNeedQ8)

	p := e.lmHeadPipe
	xArg := e.xbOff
	if p.useDP4A {
		xArg = e.xQ8WordOff
	}
	for i := range e.lmHeadShards {
		sh := &e.lmHeadShards[i]
		gx := (sh.Rows + p.cfg.TileRows() - 1) / p.cfg.TileRows()
		outOff := e.logitsOff + sh.RowStart
		ctx.CmdBindCompute(cb, p.kernel, e.dsForWin(p, sh.WinIdx))
		e.push8 = [8]uint32{sh.ByteOff, sh.RowBytes, sh.Rows, dim, xArg, outOff, outOff, 0}
		ctx.CmdPushConstants(cb, p.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
		ctx.CmdDispatch(cb, gx, 1, 1)
	}
	if e.softCapLogitsPipe != nil {
		ctx.CmdComputeBarrier(cb)
		ctx.CmdBindCompute(cb, e.softCapLogitsPipe.kernel, e.softCapLogitsPipe.ds)
		e.push4 = [4]uint32{e.logitsOff, uint32(e.VocabSize), e.finalSoftCapBits, 0}
		ctx.CmdPushConstants(cb, e.softCapLogitsPipe.kernel.PipeLayout, 16, unsafe.Pointer(&e.push4[0]))
		ctx.CmdDispatch(cb, (uint32(e.VocabSize)+63)/64, 1, 1)
	}
}

func (e *Engine) recordPostNormAdd(cb vk.CommandBuffer, w gpuTensor, inBaseOff, resBaseOff, dim, batchSize uint32) {
	ctx := e.Ctx
	ctx.CmdBindCompute(cb, e.postNormResPipe.kernel, e.dsForWin(e.postNormResPipe, w.WinIdx))
	e.push6 = [6]uint32{w.ByteOff, inBaseOff, resBaseOff, dim, e.epsBits, 0}
	ctx.CmdPushConstants(cb, e.postNormResPipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
	ctx.CmdDispatch(cb, batchSize, 1, 1)
	ctx.CmdComputeBarrier(cb)
}

func (e *Engine) recordNorm(cb vk.CommandBuffer, w gpuTensor, xOff, outOff, dim uint32, needQ8 bool) {
	ctx := e.Ctx
	if needQ8 && e.rmsNormQuantPipe != nil {
		ctx.CmdBindCompute(cb, e.rmsNormQuantPipe.kernel, e.dsForWin(e.rmsNormQuantPipe, w.WinIdx))
		e.push6 = [6]uint32{w.ByteOff, xOff, outOff, e.xQ8WordOff, dim, e.epsBits}
		ctx.CmdPushConstants(cb, e.rmsNormQuantPipe.kernel.PipeLayout, 24, unsafe.Pointer(&e.push6[0]))
		ctx.CmdDispatch(cb, 1, 1, 1)
		ctx.CmdComputeBarrier(cb)
		return
	}
	effOut := outOff
	if effOut == 0xFFFFFFFF {
		effOut = e.xbOff
	}
	ctx.CmdBindCompute(cb, e.rmsNormPipe.kernel, e.dsForWin(e.rmsNormPipe, w.WinIdx))
	e.push5 = [5]uint32{w.ByteOff, xOff, effOut, dim, e.epsBits}
	ctx.CmdPushConstants(cb, e.rmsNormPipe.kernel.PipeLayout, 20, unsafe.Pointer(&e.push5[0]))
	ctx.CmdDispatch(cb, 1, 1, 1)
	ctx.CmdComputeBarrier(cb)
	if needQ8 {
		e.recordQuantQ8(cb, effOut, dim)
	}
}

func (e *Engine) recordQuantQ8(cb vk.CommandBuffer, srcOff, nElems uint32) {
	e.recordQuantQ8To(cb, srcOff, e.xQ8WordOff, nElems)
}

func (e *Engine) recordQuantQ8To(cb vk.CommandBuffer, srcOff, dstWordOff, nElems uint32) {
	nBlk := nElems / 32
	wgs := (nBlk + e.quantBPG - 1) / e.quantBPG
	e.Ctx.CmdBindCompute(cb, e.quantQ8Pipe.kernel, e.quantQ8Pipe.ds)
	e.push4 = [4]uint32{srcOff, dstWordOff, nBlk, 0}
	e.Ctx.CmdPushConstants(cb, e.quantQ8Pipe.kernel.PipeLayout, 16, unsafe.Pointer(&e.push4[0]))
	e.Ctx.CmdDispatch(cb, wgs, 1, 1)
	e.Ctx.CmdComputeBarrier(cb)
}

func (e *Engine) recordMatVec(cb vk.CommandBuffer, p *gpuPipeline, t *gpuTensor, xF32Off, outOff, resOff, biasByteOff uint32) {
	xArg := xF32Off
	if p.useDP4A {
		xArg = e.xQ8WordOff
	}
	e.recordMatVecQ8(cb, p, t, xArg, outOff, resOff, biasByteOff)
}

func (e *Engine) recordMatVecQ8(cb vk.CommandBuffer, p *gpuPipeline, t *gpuTensor, xArg, outOff, resOff, biasByteOff uint32) {
	gx := (uint32(t.N) + p.cfg.TileRows() - 1) / p.cfg.TileRows()
	e.Ctx.CmdBindCompute(cb, p.kernel, e.dsForWin(p, t.WinIdx))
	e.push8 = [8]uint32{t.ByteOff, t.RowBytes, uint32(t.N), uint32(t.K), xArg, outOff, resOff, biasByteOff}
	e.Ctx.CmdPushConstants(cb, p.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
	e.Ctx.CmdDispatch(cb, gx, 1, 1)
}

// ProfileToken runs one token forward pass with hardware Vulkan GPU timestamp queries around
// Embed, Layer 0's individual stages (extrapolated across NLayers), and LMHead!
func (e *Engine) ProfileToken(token int, pos int) StageBreakdown {
	var br StageBreakdown
	if e.Ctx.QueryPool == 0 || e.Spec.IsMoE() || e.Spec.NumConvLayers > 0 {
		return br
	}
	ctx := e.Ctx
	dim := uint32(e.Dim)
	hidden := uint32(e.HiddenDim)
	qDim := uint32(e.NHeads * e.HeadDim)
	maxSeq := uint32(e.MaxSeqLen)
	kvLayerWordStride := maxSeq * e.KVRowWords
	kvMul := uint32(e.NHeads / e.NKVHeads)
	seqLen := uint32(pos + 1)

	cb := ctx.DefaultCmd
	t0Wall := hires.NowNs()
	ctx.BeginCmd(cb, false)
	ctx.CmdResetTimestamps(cb, 0, 14)

	ctx.CmdWriteTimestamp(cb, 0)
	e.recordEmbed(cb, uint32(token), 0xFFFFFFFF)
	ctx.CmdWriteTimestamp(cb, 1)

	for l := 0; l < e.NLayers; l++ {
		lay := &e.layers[l]
		e.recordNorm(cb, lay.attnNorm, e.xOff, e.xbOff, dim, lay.qkvNeedQ8)
		if l == 0 {
			ctx.CmdWriteTimestamp(cb, 2)
		}
		if lay.useFusedQKV {
			p := lay.qkvPipe
			xArg := e.xbOff
			if p.useDP4A {
				xArg = e.xQ8WordOff
			}
			totalN := uint32(lay.q.N + lay.k.N + lay.v.N)
			gx := (totalN + p.cfg.RowsPerWG - 1) / p.cfg.RowsPerWG
			ctx.CmdBindCompute(cb, p.kernel, e.dsForWin(p, lay.q.WinIdx))
			e.push14 = [14]uint32{
				lay.q.ByteOff, lay.k.ByteOff, lay.v.ByteOff,
				lay.q.RowBytes, lay.k.RowBytes, lay.v.RowBytes,
				uint32(lay.q.N), uint32(lay.k.N), uint32(lay.v.N), dim,
				xArg, e.qOff, e.kOff, e.vOff,
			}
			ctx.CmdPushConstants(cb, p.kernel.PipeLayout, 56, unsafe.Pointer(&e.push14[0]))
			ctx.CmdDispatch(cb, gx, 1, 1)
		} else {
			e.recordMatVec(cb, lay.qPipe, &lay.q, e.xbOff, e.qOff, e.qOff, lay.qBias.ByteOff)
			e.recordMatVec(cb, lay.kPipe, &lay.k, e.xbOff, e.kOff, e.kOff, lay.kBias.ByteOff)
			e.recordMatVec(cb, lay.vPipe, &lay.v, e.xbOff, e.vOff, e.vOff, lay.vBias.ByteOff)
		}
		ctx.CmdComputeBarrier(cb)
		if l == 0 {
			ctx.CmdWriteTimestamp(cb, 3)
		}

		layerWordBase := uint32(lay.kvLayerIdx) * kvLayerWordStride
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
			e.qOff, e.kOff, e.vOff, e.kCacheOff, e.vCacheOff,
			cosOff, sinOff,
			uint32(e.NHeads), uint32(e.NKVHeads), uint32(e.HeadDim), uint32(e.RotDim),
			layerWordBase, e.KVRowWords, uint32(pos), 0xFFFFFFFF,
			lay.qNorm.ByteOff, lay.kNorm.ByteOff, e.epsBits, 0, 0,
		}
		ctx.CmdPushConstants(cb, kp.ropeKV.kernel.PipeLayout, 80, unsafe.Pointer(&e.push20[0]))
		ctx.CmdDispatch(cb, uint32(e.NHeads), 1, 1)
		ctx.CmdComputeBarrier(cb)
		if l == 0 {
			ctx.CmdWriteTimestamp(cb, 4)
		}

		if lay.attnONeedQ8 && kp.flashAttnQuant != nil {
			ctx.CmdBindCompute(cb, kp.flashAttnQuant.kernel, kp.flashAttnQuant.ds)
			e.push18 = [18]uint32{
				e.qOff, e.kCacheOff, e.vCacheOff, 0xFFFFFFFF, e.xQ8WordOff,
				layerWordBase, e.KVRowWords, uint32(e.NHeads), uint32(e.HeadDim), kvMul,
				seqLen, e.scaleBits, lay.slidingWindow, e.softCapBits, 0xFFFFFFFF, 1, 0, 0,
			}
			ctx.CmdPushConstants(cb, kp.flashAttnQuant.kernel.PipeLayout, 72, unsafe.Pointer(&e.push18[0]))
			ctx.CmdDispatch(cb, uint32(e.NHeads), 1, 1)
			ctx.CmdComputeBarrier(cb)
		} else {
			ctx.CmdBindCompute(cb, kp.flashAttn.kernel, kp.flashAttn.ds)
			e.push18 = [18]uint32{
				e.qOff, e.kCacheOff, e.vCacheOff, e.xb2Off, 0,
				layerWordBase, e.KVRowWords, uint32(e.NHeads), uint32(e.HeadDim), kvMul,
				seqLen, e.scaleBits, lay.slidingWindow, e.softCapBits, 0xFFFFFFFF, 1, 0, 0,
			}
			ctx.CmdPushConstants(cb, kp.flashAttn.kernel.PipeLayout, 72, unsafe.Pointer(&e.push18[0]))
			ctx.CmdDispatch(cb, uint32(e.NHeads), 1, 1)
			ctx.CmdComputeBarrier(cb)
			if lay.attnONeedQ8 {
				e.recordQuantQ8(cb, e.xb2Off, qDim)
			}
		}
		if l == 0 {
			ctx.CmdWriteTimestamp(cb, 5)
		}

		if lay.postAttnNorm.Present {
			e.recordMatVec(cb, lay.attnOPipe, &lay.attnO, e.xb2Off, e.xb3Off, e.xb3Off, 0)
			ctx.CmdComputeBarrier(cb)
			e.recordPostNormAdd(cb, lay.postAttnNorm, e.xb3Off, e.xOff, dim, 1)
		} else {
			e.recordMatVec(cb, lay.attnOPipe, &lay.attnO, e.xb2Off, e.xOff, e.xOff, 0)
			ctx.CmdComputeBarrier(cb)
		}
		if l == 0 {
			ctx.CmdWriteTimestamp(cb, 6)
		}

		e.recordNorm(cb, lay.ffnNorm, e.xOff, e.xbOff, dim, lay.ffnNeedQ8)
		if l == 0 {
			ctx.CmdWriteTimestamp(cb, 7)
		}

		if lay.useFusedSwiGLU {
			p := lay.swigluPipe
			xArg := e.xbOff
			if p.useDP4A {
				xArg = e.xQ8WordOff
			}
			outArg := e.hbOff
			gx := (hidden + p.cfg.RowsPerWG - 1) / p.cfg.RowsPerWG
			if lay.swigluQuantOut {
				outArg = e.hbQ8WordOff
				gx = hidden / 32
			}
			ctx.CmdBindCompute(cb, p.kernel, e.dsForWin(p, lay.ffnGate.WinIdx))
			e.push8 = [8]uint32{
				lay.ffnGate.ByteOff, lay.ffnUp.ByteOff, lay.ffnGate.RowBytes, lay.ffnUp.RowBytes,
				hidden, dim, xArg, outArg,
			}
			ctx.CmdPushConstants(cb, p.kernel.PipeLayout, 32, unsafe.Pointer(&e.push8[0]))
			ctx.CmdDispatch(cb, gx, 1, 1)
			ctx.CmdComputeBarrier(cb)
		} else {
			e.recordMatVec(cb, lay.gatePipe, &lay.ffnGate, e.xbOff, e.hbOff, e.hbOff, 0)
			e.recordMatVec(cb, lay.upPipe, &lay.ffnUp, e.xbOff, e.hb2Off, e.hb2Off, 0)
			ctx.CmdComputeBarrier(cb)
			ctx.CmdBindCompute(cb, e.mulPipe.kernel, e.mulPipe.ds)
			e.push3 = [3]uint32{e.hbOff, e.hb2Off, hidden}
			ctx.CmdPushConstants(cb, e.mulPipe.kernel.PipeLayout, 12, unsafe.Pointer(&e.push3[0]))
			ctx.CmdDispatch(cb, (hidden+63)/64, 1, 1)
			ctx.CmdComputeBarrier(cb)
		}
		if l == 0 {
			ctx.CmdWriteTimestamp(cb, 8)
		}

		dstOff := e.xOff
		if lay.postFFNNorm.Present {
			dstOff = e.xb3Off
		}
		if lay.swigluQuantOut {
			e.recordMatVecQ8(cb, lay.ffnDownPipe, &lay.ffnDown, e.hbQ8WordOff, dstOff, dstOff, 0)
		} else {
			if lay.ffnDownNeedQ8 {
				e.recordQuantQ8To(cb, e.hbOff, e.hbQ8WordOff, hidden)
				e.recordMatVecQ8(cb, lay.ffnDownPipe, &lay.ffnDown, e.hbQ8WordOff, dstOff, dstOff, 0)
			} else {
				e.recordMatVec(cb, lay.ffnDownPipe, &lay.ffnDown, e.hbOff, dstOff, dstOff, 0)
			}
		}
		ctx.CmdComputeBarrier(cb)
		if lay.postFFNNorm.Present {
			e.recordPostNormAdd(cb, lay.postFFNNorm, e.xb3Off, e.xOff, dim, 1)
		}
		if l == 0 {
			ctx.CmdWriteTimestamp(cb, 9)
		}
	}
	ctx.CmdWriteTimestamp(cb, 10)
	e.recordFinalLogits(cb, e.xOff)
	ctx.CmdWriteTimestamp(cb, 11)
	ctx.EndCmd(cb)
	ctx.SubmitAndWait(cb)
	br.TotalWallUs = float64(hires.NowNs()-t0Wall) / 1000.0

	if ctx.ReadTimestamps(0, 12, e.tsBuf[:12]) {
		p := float64(ctx.Info.TimestampPeriodNs) / 1000.0
		nl := float64(e.NLayers)
		br.EmbedUs = float64(e.tsBuf[1]-e.tsBuf[0]) * p
		br.NormQuantUs = float64((e.tsBuf[2]-e.tsBuf[1])+(e.tsBuf[7]-e.tsBuf[6])) * p * nl
		br.QKVUs = float64(e.tsBuf[3]-e.tsBuf[2]) * p * nl
		br.RoPEKVUs = float64(e.tsBuf[4]-e.tsBuf[3]) * p * nl
		br.FlashGQAUs = float64(e.tsBuf[5]-e.tsBuf[4]) * p * nl
		br.AttnOUs = float64(e.tsBuf[6]-e.tsBuf[5]) * p * nl
		br.SwiGLUUs = float64(e.tsBuf[8]-e.tsBuf[7]) * p * nl
		br.FFNDownUs = float64(e.tsBuf[9]-e.tsBuf[8]) * p * nl
		br.LMHeadUs = float64(e.tsBuf[11]-e.tsBuf[10]) * p
		br.TotalGPUUs = float64(e.tsBuf[11]-e.tsBuf[0]) * p
	}
	return br
}
