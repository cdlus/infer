package runtime

import (
	goruntime "runtime"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/kvcache"
)

// launchSampleTopKPMinP launches our FlashInfer-style sorting-free GPU Dual-Pivot Rejection Sampler.
// Returns 4 bytes (uint32 token ID) per sequence directly in outToks, eliminating full-vocab D2H copies!
func (e *Engine) launchSampleTopKPMinP(logits, outToks driver.DevicePtr, vocab uint32, temp float32, topK uint32, topP, minP float32, seed uint64, B uint32) {
	e.setPtr(0, logits)
	e.setPtr(1, outToks)
	e.setU32(2, vocab)
	e.setF32(3, temp)
	e.setU32(4, topK)
	e.setF32(5, topP)
	e.setF32(6, minP)
	e.setU64(7, seed)
	e.launch(e.k.sampleTopKP, B, 1, 1, 256, 1, 1, 8)
}

// ForwardSample runs a B=1 decode step and samples the next token entirely on GPU using
// FlashInfer Dual-Pivot Rejection Sampling (temp, topK, topP, minP) — copying only 4 bytes D2H
// instead of the full 608 KB vocab logits (0 allocs/op)!
func (e *Engine) ForwardSample(token, pos int, temp float32, topK int, topP, minP float32, seed uint64) int {
	if temp <= 0 || topK == 1 {
		return e.ForwardGreedy(token, pos)
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)

	seqLen := pos + 1
	if seqLen > e.maxSeqLen {
		seqLen = e.maxSeqLen
	}
	_ = e.ensureKVCapacity(seqLen)
	ctrl := e.hCtrl.Int32s()
	ctrl[0] = int32(token)
	ctrl[1] = int32(pos)
	ctrl[2] = int32(seqLen)
	ctrl[3] = 0
	ctrl[4] = 0
	ctrl[5] = 0
	_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)

	if e.useGraphs {
		if e.decodeGraphExec == 0 {
			if err := e.captureDecodeGraph(false); err != nil {
				e.enqueueDecodePass(false)
			} else {
				_ = driver.GraphLaunch(e.decodeGraphExec, e.stream)
			}
		} else {
			_ = driver.GraphLaunch(e.decodeGraphExec, e.stream)
		}
	} else {
		e.enqueueDecodePass(false)
	}

	if topK < 0 {
		topK = 0
	}
	e.launchSampleTopKPMinP(e.dLogits, e.dArgMax, uint32(e.Spec.VocabSize), temp, uint32(topK), topP, minP, seed, 1)
	_ = driver.MemcpyDtoHAsync(e.hArgMax.Ptr, e.dArgMax, 4, e.stream)
	_ = driver.StreamSynchronize(e.stream)

	e.seqLen = seqLen
	return int(e.hArgMax.Int32s()[0])
}

// ForwardBatchMultiSeqSample runs a B-stream batched decode step and samples all B next tokens
// entirely on GPU via FlashInfer Dual-Pivot Rejection Sampling (copying 4*B bytes instead of 39 MB at B=64!).
func (e *Engine) ForwardBatchMultiSeqSample(tokens []int, pos, seqCap int, temp float32, topK int, topP, minP float32, seed uint64, outNext []int) {
	if temp <= 0 || topK == 1 {
		e.ForwardBatchMultiSeqGreedy(tokens, pos, seqCap, outNext)
		return
	}
	B := len(tokens)
	if B == 0 || B > MaxBatchDecode || len(outNext) < B {
		return
	}
	if seqCap <= 0 || B*seqCap > e.maxSeqLen {
		seqCap = e.maxSeqLen / B
		if seqCap < 1 {
			seqCap = 1
		}
	}
	seqLen := pos + 1
	if seqLen > seqCap {
		seqLen = seqCap
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = e.ensureKVCapacity(B * seqCap)

	ctrl := e.hCtrl.Int32s()
	ctrl[0] = int32(tokens[0])
	ctrl[1] = int32(pos)
	ctrl[2] = int32(seqLen)
	ctrl[3] = 0
	ctrl[4] = 0
	ctrl[5] = 0
	_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)

	hToks := e.hToks.Int32s()
	for i := 0; i < B; i++ {
		hToks[i] = int32(tokens[i])
	}
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(B*4), e.stream)

	if e.useGraphs {
		if e.batchGraphExec == 0 || e.batchGraphB != B || e.batchGraphSeqCap != seqCap || !e.batchGraphWantF32 {
			if e.batchGraphExec != 0 {
				driver.GraphExecDestroy(e.batchGraphExec)
				e.batchGraphExec = 0
			}
			if e.batchGraph != 0 {
				driver.GraphDestroy(e.batchGraph)
				e.batchGraph = 0
			}
			if err := e.captureBatchGraph(B, seqCap, true); err != nil {
				e.enqueueBatchDecodePass(B, seqCap, 1, 0, 0, true)
			} else {
				_ = driver.GraphLaunch(e.batchGraphExec, e.stream)
			}
		} else {
			_ = driver.GraphLaunch(e.batchGraphExec, e.stream)
		}
	} else {
		e.enqueueBatchDecodePass(B, seqCap, 1, 0, 0, true)
	}

	if topK < 0 {
		topK = 0
	}
	e.launchSampleTopKPMinP(e.dLogits, e.dArgMax, uint32(e.Spec.VocabSize), temp, uint32(topK), topP, minP, seed, uint32(B))
	_ = driver.MemcpyDtoHAsync(e.hArgMax.Ptr, e.dArgMax, uint64(B*4), e.stream)
	_ = driver.StreamSynchronize(e.stream)

	res := e.hArgMax.Int32s()
	for i := 0; i < B; i++ {
		outNext[i] = int(res[i])
	}
	e.seqLen = B * seqLen
	if e.seqLen > e.maxSeqLen {
		e.seqLen = e.maxSeqLen
	}
}

// launchFusedQKNormRoPEKVFP8 launches fused QK-Norm + RoPE + Native OCP FP8 E4M3FN KV Store!
func (e *Engine) launchFusedQKNormRoPEKVFP8(cl *cudaLayer, layer int, cosTab, sinTab driver.DevicePtr, startPos uint32, useCtrl bool, nHeads, nKV, hd, rdim, maxSeq, neox uint32, eps float32, B uint32) {
	var qn, kn driver.DevicePtr
	if cl.qNorm.Present {
		qn = cl.qNorm.Ptr
	}
	if cl.kNorm.Present {
		kn = cl.kNorm.Ptr
	}
	uc := uint32(0)
	if useCtrl {
		uc = 1
	}
	e.setPtr(0, e.dQ)
	e.setPtr(1, e.dK)
	e.setPtr(2, e.dV)
	e.setPtr(3, qn)
	e.setPtr(4, kn)
	e.setPtr(5, cosTab)
	e.setPtr(6, sinTab)
	e.setPtr(7, e.dKCache[layer])
	e.setPtr(8, e.dVCache[layer])
	e.setPtr(9, e.dKScale[layer])
	e.setPtr(10, e.dVScale[layer])
	e.setPtr(11, e.dCtrl)
	e.setU32(12, startPos)
	e.setU32(13, uc)
	e.setU32(14, nHeads)
	e.setU32(15, nKV)
	e.setU32(16, hd)
	e.setU32(17, rdim)
	e.setU32(18, maxSeq)
	e.setU32(19, neox)
	e.setF32(20, eps)
	e.launch(e.k.fusedQKNormRoPEKVFP8, (nHeads+nKV+3)/4, B, 1, 32, 4, 1, 21)
}

// launchMatVecW4A8StreamK launches Marlin-style Striped / Stream-K Persistent W4A8 Tensor Core GEMM
// saturating all SMs evenly with ZERO tail waves and in-place L2 global reduction.
func (e *Engine) launchMatVecW4A8StreamK(w, bias cudaTensor, xI8, xScale, out driver.DevicePtr, B, mode uint32) {
	var bPtr driver.DevicePtr
	if bias.Present {
		bPtr = bias.Ptr
	}
	mTiles := (uint32(w.Rows) + 63) / 64
	bTiles := (B + 63) / 64
	totalGrp := uint32(w.Cols) / 128
	totalWork := mTiles * bTiles * totalGrp
	numCTAs := uint32(e.Info.MultiProcessorCount * 2)
	if numCTAs < 1 {
		numCTAs = 1
	}
	if numCTAs > totalWork {
		numCTAs = totalWork
	}
	e.setPtr(0, w.PtrW4)
	e.setPtr(1, xI8)
	e.setPtr(2, w.ScaleW4)
	e.setPtr(3, xScale)
	e.setPtr(4, out)
	e.setPtr(5, bPtr)
	e.setPtr(6, e.dStreamKLocks)
	e.setU32(7, uint32(w.Rows))
	e.setU32(8, uint32(w.Cols))
	e.setU32(9, B)
	e.setU32(10, mode)
	e.launch(e.k.gemmW4A8TC64StreamK, numCTAs, 1, 1, 256, 1, 1, 11)
}

// launchAttnRaggedPagedF16TC launches unified FlashInfer-style Ragged Chunked-Prefill + Decode
// Paged Tensor-Core Attention mixing arbitrary q_len>1 prefills and q_len==1 decodes in ONE CTA grid!
func (e *Engine) launchAttnRaggedPagedF16TC(layer int, qIndptr, kvLens, seqSlots, tileMap, blockTable driver.DevicePtr, nHeads, nKV, hd, seqCap, maxBlks, sharedPrefix uint32, attnScale float32, totalMTiles uint32) {
	e.setPtr(0, e.dQ)
	e.setPtr(1, e.dKCache[layer])
	e.setPtr(2, e.dVCache[layer])
	e.setPtr(3, e.dAttnOut)
	e.setPtr(4, qIndptr)
	e.setPtr(5, kvLens)
	e.setPtr(6, seqSlots)
	e.setPtr(7, tileMap)
	e.setPtr(8, blockTable)
	e.setU32(9, nHeads)
	e.setU32(10, nKV)
	e.setU32(11, hd)
	e.setU32(12, seqCap)
	e.setU32(13, maxBlks)
	e.setU32(14, sharedPrefix)
	e.setF32(15, attnScale)
	e.launch(e.k.attnRaggedPagedF16TC, nKV, totalMTiles, 1, 128, 1, 1, 16)
}

// ForwardBatchRagged executes a unified mixed Chunked-Prefill + Decode pass across `numSeqs`
// heterogeneous requests in a single batched GEMM + single Tensor-Core ragged attention pass!
//
// Parameters:
//   - tokens:   flat packed token IDs [totalTokens] where sequence s occupies [qIndptr[s] .. qIndptr[s+1])
//   - qIndptr:  [numSeqs+1] starting offsets into `tokens` (qLen_s = qIndptr[s+1] - qIndptr[s])
//   - kvLens:   [numSeqs] total KV length of sequence s AFTER appending its qLen_s tokens
//   - seqSlots: [numSeqs] isolated KV stream slot index for each sequence (partition size = seqCap)
//   - seqCap:   KV capacity per stream slot
//   - outNext:  [totalTokens] greedy next-token predictions (last token of each seq s is outNext[qIndptr[s+1]-1])
func (e *Engine) ForwardBatchRagged(tokens, qIndptr, kvLens, seqSlots []int, seqCap int, outNext []int) {
	numSeqs := len(kvLens)
	if numSeqs <= 0 || len(qIndptr) < numSeqs+1 || len(seqSlots) < numSeqs {
		return
	}
	totalTokens := qIndptr[numSeqs]
	if totalTokens <= 0 || totalTokens > MaxPrefillBatch || len(tokens) < totalTokens || len(outNext) < totalTokens {
		return
	}
	if e.kvDType != kvcache.DTypeF16 || (e.Spec.HeadDim != 64 && e.Spec.HeadDim != 128) {
		return
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	maxNeed := 0
	for s := 0; s < numSeqs; s++ {
		if need := (seqSlots[s] + 1) * seqCap; need > maxNeed {
			maxNeed = need
		}
	}
	_ = e.ensureKVCapacity(maxNeed)

	// Pack flat tokens, per-token posArr, and ragged metadata (qIndptr, kvLens, seqSlots, tileMap) into pinned buffers.
	hToks := e.hToks.Int32s()
	hPos := e.hPosArr.Int32s()
	meta := e.hRaggedMeta.Int32s()

	gqa := e.Spec.NHeads / e.Spec.NKVHeads
	offQInd := 0
	offKvLen := numSeqs + 1
	offSlots := offKvLen + numSeqs
	offTiles := offSlots + numSeqs

	totalMTiles := 0
	for s := 0; s < numSeqs; s++ {
		qStart := qIndptr[s]
		qEnd := qIndptr[s+1]
		qLen := qEnd - qStart
		kvLen := kvLens[s]
		startPos := kvLen - qLen
		meta[offQInd+s] = int32(qStart)
		meta[offKvLen+s] = int32(kvLen)
		meta[offSlots+s] = int32(seqSlots[s])
		for j := 0; j < qLen; j++ {
			tokIdx := qStart + j
			hToks[tokIdx] = int32(tokens[tokIdx])
			hPos[tokIdx] = int32(startPos + j)
		}
		mTiles := (qLen*gqa + 15) / 16
		for mt := 0; mt < mTiles; mt++ {
			meta[offTiles+totalMTiles*2] = int32(s)
			meta[offTiles+totalMTiles*2+1] = int32(mt)
			totalMTiles++
		}
	}
	meta[offQInd+numSeqs] = int32(totalTokens)
	metaWords := offTiles + totalMTiles*2

	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(totalTokens*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dRaggedMeta, e.hRaggedMeta.Ptr, uint64(metaWords*4), e.stream)

	dQInd := e.dRaggedMeta + driver.DevicePtr(offQInd*4)
	dKvLen := e.dRaggedMeta + driver.DevicePtr(offKvLen*4)
	dSlots := e.dRaggedMeta + driver.DevicePtr(offSlots*4)
	dTiles := e.dRaggedMeta + driver.DevicePtr(offTiles*4)

	uB := uint32(totalTokens)
	dim := uint32(e.Spec.Dim)
	qDim := uint32(e.qDim)
	kvDim := uint32(e.kvDim)
	hidden := uint32(e.Spec.HiddenDim)
	nHeads := uint32(e.Spec.NHeads)
	nKV := uint32(e.Spec.NKVHeads)
	hd := uint32(e.Spec.HeadDim)
	rdim := uint32(e.Spec.RotDim)
	uSeqCap := uint32(seqCap)
	eps := e.Spec.RMSNormEps
	neox := uint32(0)
	if e.Spec.RopeNeoX {
		neox = 1
	}

	e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, uB)

	for l := range e.layers {
		cl := &e.layers[l]
		useI8Attn := e.useI8Prefill && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0
		useI8FFN := e.useI8Prefill && !e.Spec.UseGeGLU && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && cl.w2.PtrW4 != 0

		if useI8Attn {
			e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			if uB <= 8 && qDim%16 == 0 && kvDim%16 == 0 {
				e.launchMatVecW4A8QKVReg8(cl, e.dXFP16, e.dXScale, uB)
			} else if uB <= 16 && qDim%16 == 0 && kvDim%16 == 0 {
				if e.tunePlan.QKV16Mode == 1 && qDim%64 == 0 && kvDim%64 == 0 {
					e.launchMatVecW4A8QKV16(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.QKV16Mode == 2 {
					e.launchMatVecI8SlimForceTC(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
					e.launchMatVecI8SlimForceTC(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
					e.launchMatVecI8SlimForceTC(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
				} else {
					e.launchMatVecW4A8QKVReg16(cl, e.dXFP16, e.dXScale, uB)
				}
			} else if uB <= 32 && e.tunePlan.UseQKVReg32 && qDim%16 == 0 && kvDim%16 == 0 {
				e.launchMatVecW4A8QKVReg32(cl, e.dXFP16, e.dXScale, uB)
			} else if uB > 64 && e.tunePlan.UsePrefillQKV && e.tunePlan.UsePrefill128 && qDim%64 == 0 && kvDim%64 == 0 {
				e.launchMatVecW4A8QKV128(cl, e.dXFP16, e.dXScale, uB)
			} else if uB > 32 && uB <= 64 && e.tunePlan.QKV64Mode == 1 && qDim%16 == 0 && kvDim%16 == 0 {
				e.launchMatVecW4A8QKVReg64(cl, e.dXFP16, e.dXScale, uB)
			} else if qDim%64 == 0 && kvDim%64 == 0 {
				e.launchMatVecW4A8QKV64(cl, e.dXFP16, e.dXScale, uB)
			} else {
				e.launchMatVecI8Slim(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
				e.launchMatVecI8Slim(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
				e.launchMatVecI8Slim(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
			}
		} else {
			e.launchRMSNormQuant(e.dX, cl.attnNorm.Ptr, e.dQ8, e.dXB, dim, eps, uB)
			e.launchMatVecBatchDecode(cl.wq, cl.bq, e.dXB, e.dQ8, e.dQ, uB, false)
			e.launchMatVecBatchDecode(cl.wk, cl.bk, e.dXB, e.dQ8, e.dK, uB, false)
			e.launchMatVecBatchDecode(cl.wv, cl.bv, e.dXB, e.dQ8, e.dV, uB, false)
		}

		// Store K, V for each sequence's slice into its isolated KV slot [slot * seqCap + pos]
		cosTab, sinTab := e.dRopeCos, e.dRopeSin
		if cl.isSWA {
			cosTab, sinTab = e.dRopeCosSWA, e.dRopeSinSWA
		}
		for s := 0; s < numSeqs; s++ {
			qStart := qIndptr[s]
			qLen := qIndptr[s+1] - qStart
			startPos := kvLens[s] - qLen
			slotBase := seqSlots[s] * seqCap
			// Offset dQ/dK/dV/dKCache/dVCache to this sequence's contiguous chunk
			e.launchFusedQKNormRoPEKVF16Offset(cl, l, cosTab, sinTab,
				e.dQ+driver.DevicePtr(qStart*e.qDim*4),
				e.dK+driver.DevicePtr(qStart*e.kvDim*4),
				e.dV+driver.DevicePtr(qStart*e.kvDim*4),
				e.dKCache[l]+driver.DevicePtr(slotBase*e.kvDim*2),
				e.dVCache[l]+driver.DevicePtr(slotBase*e.kvDim*2),
				uint32(startPos), nHeads, nKV, hd, rdim, uSeqCap, neox, eps, uint32(qLen))
		}

		// Single unified Tensor-Core Ragged Attention across ALL mixed prefill + decode sequences!
		e.launchAttnRaggedPagedF16TC(l, dQInd, dKvLen, dSlots, dTiles, 0,
			nHeads, nKV, hd, uSeqCap, 0, 0, e.Spec.AttnScale, uint32(totalMTiles))

		// Wo projection + residual
		if e.useI8Prefill && cl.wo.PtrW4 != 0 {
			e.launchQuantF32ToI8(e.dAttnOut, e.dXFP16, e.dXScale, qDim, uB)
			if cl.postAttnNorm.Present {
				e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dXB2, uB, 0, 1)
				e.launchRMSNorm(e.dXB2, cl.postAttnNorm.Ptr, e.dXB2, dim, eps, uB)
				e.launchAddInplace(e.dX, e.dXB2, uB*dim)
			} else if uB > 32 && e.tunePlan.UseWoStreamK64 && !cl.bo.Present {
				e.launchMatVecW4A8StreamK(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1)
			} else {
				e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			}
		} else {
			e.launchQuantQ8_1(e.dAttnOut, e.dQ8, qDim, uB)
			e.launchMatVecBatchDecode(cl.wo, cl.bo, e.dAttnOut, e.dQ8, e.dX, uB, true)
		}

		// FFN
		if useI8FFN {
			e.launchRMSNormI8(e.dX, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			usedDualGU := false
			if uB <= 8 && hidden%16 == 0 {
				if e.tunePlan.UseDualGateUp8 && !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
					e.launchMatVecW4A8DualGateUpSwiGLU8(cl, e.dXFP16, e.dXScale, uB)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
					usedDualGU = true
				} else {
					e.launchMatVecW4A8GateUpReg8(cl, e.dXFP16, e.dXScale, uB)
				}
			} else if uB <= 16 && hidden%16 == 0 {
				if e.tunePlan.GateUp16Mode == 3 && !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
					e.launchMatVecW4A8DualGateUpSwiGLU16(cl, e.dXFP16, e.dXScale, uB)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp16Mode == 1 && hidden%64 == 0 {
					e.launchMatVecW4A8GateUp16(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.GateUp16Mode == 2 {
					e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
					e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
				} else {
					e.launchMatVecW4A8GateUpReg16(cl, e.dXFP16, e.dXScale, uB)
				}
			} else if uB <= 32 && hidden%16 == 0 {
				if e.tunePlan.GateUp32Mode == 3 && !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
					e.launchMatVecW4A8DualGateUpSwiGLU32(cl, e.dXFP16, e.dXScale, uB)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp32Mode == 1 {
					e.launchMatVecW4A8GateUpReg32(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.GateUp32Mode == 2 && hidden%64 == 0 {
					e.launchMatVecW4A8GateUp64(cl, e.dXFP16, e.dXScale, uB)
				} else {
					e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
					e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
				}
			} else if uB <= 64 && hidden%16 == 0 {
				if e.tunePlan.GateUp64Mode == 4 && !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
					e.launchMatVecW4A8FlashFFN64(cl, e.dXFP16, e.dXScale, uB)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp64Mode == 3 && !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
					e.launchMatVecW4A8DualGateUpSwiGLU64(cl, e.dXFP16, e.dXScale, uB)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp64Mode == 1 && hidden%64 == 0 {
					e.launchMatVecW4A8GateUp64(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.GateUp64Mode == 2 {
					e.launchMatVecW4A8GateUpReg64(cl, e.dXFP16, e.dXScale, uB)
				} else {
					e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
					e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
				}
			} else {
				e.launchMatVecI8Cached(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
				e.launchMatVecI8Cached(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
			}
			if !usedDualGU {
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
			}
			if cl.postFFNNorm.Present {
				e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dXB2, uB, 0, 1)
				e.launchRMSNorm(e.dXB2, cl.postFFNNorm.Ptr, e.dXB2, dim, eps, uB)
				e.launchAddInplace(e.dX, e.dXB2, uB*dim)
			} else if uB > 32 && e.tunePlan.UseW2StreamK64 {
				e.launchMatVecW4A8StreamK(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1)
			} else {
				e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			}
		} else {
			e.launchRMSNormQuant(e.dX, cl.ffnNorm.Ptr, e.dQ8, e.dXB, dim, eps, uB)
			e.launchMatVecBatchDecode(cl.w1, cudaTensor{}, e.dXB, e.dQ8, e.dHB, uB, false)
			e.launchMatVecBatchDecode(cl.w3, cudaTensor{}, e.dXB, e.dQ8, e.dHB2, uB, false)
			e.launchActivation(e.dHB, e.dHB2, uB*hidden)
			e.launchQuantQ8_1(e.dHB, e.dQ8, hidden, uB)
			e.launchMatVecBatchDecode(cl.w2, cudaTensor{}, e.dHB, e.dQ8, e.dX, uB, true)
		}
	}

	// Compute logits + argmax for the last token of each sequence (only numSeqs LM-Head rows, not all prefill tokens!)
	vocab := uint32(e.Spec.VocabSize)
	for s := 0; s < numSeqs; s++ {
		lastTok := qIndptr[s+1] - 1
		xOff := e.dX + driver.DevicePtr(lastTok*e.Spec.Dim*4)
		if e.lmHead.DType.isQuant() {
			e.launchRMSNormQuant(xOff, e.outputNorm.Ptr, e.dQ8, 0, dim, eps, 1)
		} else {
			e.launchRMSNorm(xOff, e.outputNorm.Ptr, e.dXB, dim, eps, 1)
		}
		e.launchMatVec(e.lmHead, cudaTensor{}, e.dXB, e.dQ8, e.dLogits, 1, false)
		if e.Spec.FinalSoftCap > 0 {
			e.launchSoftCap(e.dLogits, vocab, e.Spec.FinalSoftCap)
		}
		e.launchArgMax(e.dLogits, e.dArgMax+driver.DevicePtr(s*4), vocab)
	}
	_ = driver.MemcpyDtoHAsync(e.hArgMax.Ptr, e.dArgMax, uint64(numSeqs*4), e.stream)
	_ = driver.StreamSynchronize(e.stream)

	res := e.hArgMax.Int32s()
	for s := 0; s < numSeqs; s++ {
		outNext[qIndptr[s+1]-1] = int(res[s])
	}
}

func (e *Engine) launchFusedQKNormRoPEKVF16Offset(cl *cudaLayer, layer int, cosTab, sinTab, dQ, dK, dV, kCache, vCache driver.DevicePtr, startPos, nHeads, nKV, hd, rdim, maxSeq, neox uint32, eps float32, B uint32) {
	var qn, kn driver.DevicePtr
	if cl.qNorm.Present {
		qn = cl.qNorm.Ptr
	}
	if cl.kNorm.Present {
		kn = cl.kNorm.Ptr
	}
	e.setPtr(0, dQ)
	e.setPtr(1, dK)
	e.setPtr(2, dV)
	e.setPtr(3, qn)
	e.setPtr(4, kn)
	e.setPtr(5, cosTab)
	e.setPtr(6, sinTab)
	e.setPtr(7, kCache)
	e.setPtr(8, vCache)
	e.setU32(9, startPos)
	e.setU32(10, nHeads)
	e.setU32(11, nKV)
	e.setU32(12, hd)
	e.setU32(13, rdim)
	e.setU32(14, maxSeq)
	e.setU32(15, neox)
	e.setF32(16, eps)
	e.launch(e.k.fusedQKNormRoPEKVF16, (nHeads+nKV+3)/4, B, 1, 32, 4, 1, 17)
}

func uint32ToInt32(u uint32) int32 {
	return int32(u)
}
