package runtime

import (
	"math"
	goruntime "runtime"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/kvcache"
)

// Forward executes a single-token decode pass on GPU and returns the full-vocab logits slice (0 allocs).
// On the first call, captures the entire Transformer decode graph into a CUgraphExec so all subsequent
// decode steps execute via a single cuGraphLaunch!
func (e *Engine) Forward(token int, pos int) []float32 {
	return e.ForwardSkip(token, pos, 0)
}

// ForwardSkip executes a single-token decode pass skipping any layers whose bit is set in skipMask
// (used by lossless Layer-Skip Self-Speculative Decoding inside the same captured CUDA Graph, 0 allocs!).
func (e *Engine) ForwardSkip(token int, pos int, skipMask uint64) []float32 {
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
	ctrl[4] = int32(uint32(skipMask))
	ctrl[5] = int32(uint32(skipMask >> 32))

	_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)

	if skipMask != 0 && e.useB1W4A8Graph() {
		// SWIFT (ICLR 2025) calibration path for B1-W4A8Graph: skip masked layers in eager mode
		e.enqueueBatchDecodePassFull(e.dCtrl, 1, e.maxSeqLen, 1, 0, 0, 0, 0, skipMask, true, false)
	} else if e.useGraphs {
		if e.decodeGraphExec == 0 {
			if err := e.captureDecodeGraph(false); err != nil {
				e.useGraphs = false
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

	_ = driver.MemcpyDtoHAsync(e.hLogits.Ptr, e.dLogits, uint64(e.Spec.VocabSize*4), e.stream)
	_ = driver.StreamSynchronize(e.stream)

	e.seqLen = seqLen
	if skipMask == 0 && pos == len(e.prefixTokens) && len(e.prefixTokens) < e.maxSeqLen {
		e.prefixTokens = append(e.prefixTokens, token)
	}
	return e.logits
}

// ForwardGreedy executes a single-token decode pass + on-GPU parallel ArgMax, transferring ONLY
// 24 bytes H2D and 4 bytes D2H via a single cuGraphLaunch (0 allocs/op, zero vocab PCIe traffic!).
func (e *Engine) ForwardGreedy(token int, pos int) int {
	return e.ForwardGreedySkip(token, pos, 0)
}

// ForwardGreedySkip executes a fast greedy megakernel decode pass skipping layers in skipMask
// inside the exact same captured CUDA Graph (0 extra VRAM, 0 allocs/op!).
func (e *Engine) ForwardGreedySkip(token int, pos int, skipMask uint64) int {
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
	ctrl[4] = int32(uint32(skipMask))
	ctrl[5] = int32(uint32(skipMask >> 32))

	_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)

	if e.useGraphs {
		if e.greedyGraphExec == 0 {
			if err := e.captureDecodeGraph(true); err != nil {
				e.useGraphs = false
				e.enqueueDecodePass(true)
			} else {
				_ = driver.GraphLaunch(e.greedyGraphExec, e.stream)
			}
		} else {
			_ = driver.GraphLaunch(e.greedyGraphExec, e.stream)
		}
	} else {
		e.enqueueDecodePass(true)
	}

	_ = driver.MemcpyDtoHAsync(e.hArgMax.Ptr, e.dArgMax, 4, e.stream)
	_ = driver.StreamSynchronize(e.stream)

	e.seqLen = seqLen
	if skipMask == 0 && pos == len(e.prefixTokens) && len(e.prefixTokens) < e.maxSeqLen {
		e.prefixTokens = append(e.prefixTokens, token)
	}
	return int(e.hArgMax.Int32s()[0])
}

func (e *Engine) captureDecodeGraph(withArgMax bool) error {
	if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err != nil {
		return err
	}
	e.enqueueDecodePass(withArgMax)
	g, err := driver.StreamEndCapture(e.stream)
	if err != nil {
		return err
	}
	exec, err := driver.GraphInstantiate(g)
	if err != nil {
		driver.GraphDestroy(g)
		return err
	}
	if withArgMax {
		e.greedyGraph = g
		e.greedyGraphExec = exec
	} else {
		e.decodeGraph = g
		e.decodeGraphExec = exec
	}
	return nil
}

func (e *Engine) captureBurstGraph() error {
	if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err != nil {
		return err
	}
	maxSeq := uint32(e.maxSeqLen)
	for s := 0; s < DecodeBurstSize; s++ {
		e.enqueueDecodePass(true)
		e.launchCtrlAdvance(s, maxSeq)
	}
	g, err := driver.StreamEndCapture(e.stream)
	if err != nil {
		return err
	}
	exec, err := driver.GraphInstantiate(g)
	if err != nil {
		driver.GraphDestroy(g)
		return err
	}
	e.burstGraph = g
	e.burstGraphExec = exec
	return nil
}

func (e *Engine) captureDraftGraph(k int) error {
	if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err != nil {
		return err
	}
	maxSeq := uint32(e.maxSeqLen)
	for s := 0; s < k; s++ {
		e.enqueueDecodePass(true)
		e.launchCtrlAdvance(s, maxSeq)
	}
	g, err := driver.StreamEndCapture(e.stream)
	if err != nil {
		return err
	}
	exec, err := driver.GraphInstantiate(g)
	if err != nil {
		driver.GraphDestroy(g)
		return err
	}
	e.draftGraphs[k] = g
	e.draftGraphExecs[k] = exec
	return nil
}

// DraftBurstGreedy executes k autonomous greedy draft steps (1 <= k <= DecodeBurstSize)
// inside ONE single cuGraphLaunch + ONE k*4-byte D2H sync (used by SparseSpec MLSys 2026, 0 allocs!).
func (e *Engine) DraftBurstGreedy(startTok, startPos, k int, dst []int) {
	if k <= 0 {
		return
	}
	if k > DecodeBurstSize {
		k = DecodeBurstSize
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = e.ensureKVCapacity(startPos + k)

	if e.useGraphs && startPos >= 0 && startPos+k <= e.maxSeqLen {
		if e.draftGraphExecs[k] == 0 {
			if err := e.captureDraftGraph(k); err != nil {
				e.useGraphs = false
			}
		}
		if e.draftGraphExecs[k] != 0 {
			seqLen := startPos + 1
			if seqLen > e.maxSeqLen {
				seqLen = e.maxSeqLen
			}
			ctrl := e.hCtrl.Int32s()
			ctrl[0] = int32(startTok)
			ctrl[1] = int32(startPos)
			ctrl[2] = int32(seqLen)
			ctrl[3] = 0
			ctrl[4] = 0
			ctrl[5] = 0
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			_ = driver.GraphLaunch(e.draftGraphExecs[k], e.stream)
			_ = driver.MemcpyDtoHAsync(e.hBurstToks.Ptr, e.dBurstToks, uint64(k*4), e.stream)
			_ = driver.StreamSynchronize(e.stream)
			res := e.hBurstToks.Int32s()
			for i := 0; i < k; i++ {
				dst[i] = int(res[i])
			}
			return
		}
	}
	cur := startTok
	for i := 0; i < k; i++ {
		cur = e.ForwardGreedy(cur, startPos+i)
		dst[i] = cur
	}
}

// DraftBurstSkipGreedy executes k autonomous greedy draft steps on B1-W4A8Graph while omitting all
// layers in skipMask inside ONE cached CUDA Graph (SWIFT ICLR 2025: 0 extra VRAM, 0 allocs!).
func (e *Engine) DraftBurstSkipGreedy(startTok, startPos, k int, skipMask uint64, dst []int) {
	if k <= 0 {
		return
	}
	if skipMask == 0 || !e.useB1W4A8Graph() {
		e.DraftBurstGreedy(startTok, startPos, k, dst)
		return
	}
	if k > DecodeBurstSize {
		k = DecodeBurstSize
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = e.ensureKVCapacity(startPos + k)

	if e.useGraphs && startPos >= 0 && startPos+k <= e.maxSeqLen {
		if e.swiftDraftGraphExec == 0 || e.swiftDraftMask != skipMask || e.swiftDraftK != k {
			if e.swiftDraftGraphExec != 0 {
				driver.GraphExecDestroy(e.swiftDraftGraphExec)
				e.swiftDraftGraphExec = 0
			}
			if e.swiftDraftGraph != 0 {
				driver.GraphDestroy(e.swiftDraftGraph)
				e.swiftDraftGraph = 0
			}
			if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err == nil {
				maxSeq := uint32(e.maxSeqLen)
				for s := 0; s < k; s++ {
					e.enqueueBatchDecodePassFull(e.dCtrl, 1, e.maxSeqLen, 1, 0, 0, 0, 0, skipMask, false, false)
					e.launchCtrlAdvance(s, maxSeq)
				}
				if g, err := driver.StreamEndCapture(e.stream); err == nil {
					if exec, err := driver.GraphInstantiate(g); err == nil {
						e.swiftDraftGraph = g
						e.swiftDraftGraphExec = exec
						e.swiftDraftMask = skipMask
						e.swiftDraftK = k
					} else {
						driver.GraphDestroy(g)
					}
				}
			}
		}
		if e.swiftDraftGraphExec != 0 {
			seqLen := startPos + 1
			if seqLen > e.maxSeqLen {
				seqLen = e.maxSeqLen
			}
			ctrl := e.hCtrl.Int32s()
			ctrl[0] = int32(startTok)
			ctrl[1] = int32(startPos)
			ctrl[2] = int32(seqLen)
			ctrl[3] = 0
			ctrl[4] = 0
			ctrl[5] = 0
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			_ = driver.GraphLaunch(e.swiftDraftGraphExec, e.stream)
			_ = driver.MemcpyDtoHAsync(e.hBurstToks.Ptr, e.dBurstToks, uint64(k*4), e.stream)
			_ = driver.StreamSynchronize(e.stream)
			res := e.hBurstToks.Int32s()
			for i := 0; i < k; i++ {
				dst[i] = int(res[i])
			}
			return
		}
	}
	cur := startTok
	for i := 0; i < k; i++ {
		cur = e.ForwardGreedy(cur, startPos+i)
		dst[i] = cur
	}
}

// ForwardGreedyExact executes a 100% lossless dense greedy step even when TEAL is enabled on the engine.
func (e *Engine) ForwardGreedyExact(token int, pos int) int {
	if !e.useTEAL {
		return e.ForwardGreedy(token, pos)
	}
	var in [1]int
	var out [1]int
	in[0] = token
	e.VerifyBatchGreedy(in[:], pos, out[:])
	return out[0]
}

// DecodeGreedyBurst autonomously generates up to maxSteps greedy tokens directly on GPU
// in 8-token CUDA Graph bursts (ONE cuGraphLaunch + ONE 32-byte D2H sync per 8 tokens, 0 allocs!).
// Feeds startTok at startPos, writes each predicted token into outBuf (if non-nil), stops immediately
// when stopFn(tok) returns true, and returns (numGenerated, newPos).
func (e *Engine) DecodeGreedyBurst(startTok int, startPos int, maxSteps int, stopFn func(int) bool, outBuf []int) (int, int) {
	if maxSteps <= 0 {
		return 0, startPos
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = e.ensureKVCapacity(startPos + maxSteps)

	tok := startTok
	pos := startPos
	generated := 0
	ctrl := e.hCtrl.Int32s()

	for generated < maxSteps {
		rem := maxSteps - generated
		if e.useGraphs && rem >= DecodeBurstSize && pos >= 0 && pos+DecodeBurstSize <= e.maxSeqLen {
			if e.burstGraphExec == 0 {
				if err := e.captureBurstGraph(); err != nil {
					e.useGraphs = false
					continue
				}
			}
			seqLen := pos + 1
			if seqLen > e.maxSeqLen {
				seqLen = e.maxSeqLen
			}
			ctrl[0] = int32(tok)
			ctrl[1] = int32(pos)
			ctrl[2] = int32(seqLen)
			ctrl[3] = 0
			ctrl[4] = 0
			ctrl[5] = 0
			_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
			_ = driver.GraphLaunch(e.burstGraphExec, e.stream)
			_ = driver.MemcpyDtoHAsync(e.hBurstToks.Ptr, e.dBurstToks, uint64(DecodeBurstSize*4), e.stream)
			_ = driver.StreamSynchronize(e.stream)

			res := e.hBurstToks.Int32s()
			curIn := tok
			stopped := false
			for s := 0; s < DecodeBurstSize; s++ {
				if pos == len(e.prefixTokens) && len(e.prefixTokens) < e.maxSeqLen {
					e.prefixTokens = append(e.prefixTokens, curIn)
				}
				nextTok := int(res[s])
				if outBuf != nil && generated < len(outBuf) {
					outBuf[generated] = nextTok
				}
				generated++
				pos++
				curIn = nextTok
				if stopFn != nil && stopFn(nextTok) {
					stopped = true
					break
				}
			}
			tok = curIn
			if pos > e.maxSeqLen {
				e.seqLen = e.maxSeqLen
			} else {
				e.seqLen = pos
			}
			if stopped {
				break
			}
		} else {
			p := pos
			if p >= e.maxSeqLen {
				p = p % e.maxSeqLen
			}
			nextTok := e.ForwardGreedy(tok, p)
			if outBuf != nil && generated < len(outBuf) {
				outBuf[generated] = nextTok
			}
			generated++
			pos++
			tok = nextTok
			if stopFn != nil && stopFn(nextTok) {
				break
			}
		}
	}
	return generated, pos
}

// Prefill processes a prompt sequence in batched GPU chunks (up to MaxPrefillBatch=64 tokens
// in parallel per launch) and returns logits for the final token (0 allocs).
func (e *Engine) Prefill(tokens []int, startPos int) []float32 {
	if len(tokens) == 0 {
		return e.logits
	}
	if len(tokens) == 1 {
		return e.Forward(tokens[0], startPos)
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = e.ensureKVCapacity(startPos + len(tokens))

	n := len(tokens)
	hToks := e.hToks.Int32s()

	for off := 0; off < n; off += MaxPrefillBatch {
		end := off + MaxPrefillBatch
		if end > n {
			end = n
		}
		B := end - off
		isLastChunk := end == n
		chunkStart := startPos + off

		for i := 0; i < B; i++ {
			hToks[i] = int32(tokens[off+i])
		}
		_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(B*4), e.stream)
		e.enqueuePrefillChunk(B, chunkStart, isLastChunk)
	}

	_ = driver.MemcpyDtoHAsync(e.hLogits.Ptr, e.dLogits, uint64(e.Spec.VocabSize*4), e.stream)
	_ = driver.StreamSynchronize(e.stream)

	endPos := startPos + n
	if endPos > e.maxSeqLen {
		e.seqLen = e.maxSeqLen
	} else {
		e.seqLen = endPos
	}
	return e.logits
}

// TruncateKV rewinds the logical KV cache length to newSeqLen in O(1) with zero GPU work
// (subsequent writes cleanly overwrite discarded speculative KV slots).
func (e *Engine) TruncateKV(newSeqLen int) {
	if newSeqLen < 0 {
		newSeqLen = 0
	}
	if newSeqLen > e.maxSeqLen {
		newSeqLen = e.maxSeqLen
	}
	e.seqLen = newSeqLen
	if newSeqLen < len(e.prefixTokens) {
		e.prefixTokens = e.prefixTokens[:newSeqLen]
	}
}

// VerifyBatchGreedy executes a single parallel verification pass over B tokens (1 <= B <= MaxSpecVerify),
// reading every weight matrix and the LM-head ONLY ONCE across all B tokens, running on-GPU batched ArgMax,
// and returning only B*4 bytes D2H into outNext[:B] (0 allocations!).
// Uses a per-B cached CUDA Graph (specVerifyGraphExecs[B]) with W4A8 Reg8/16 + fused QK-RoPE-KV + multi-seq
// causal attention + W4A8 LM-Head when eligible (~9.7-10.0ms on L4 for B=2..8 — faster than B=1!).
func (e *Engine) VerifyBatchGreedy(tokens []int, startPos int, outNext []int) {
	B := len(tokens)
	if B == 0 {
		return
	}
	if B == 1 && !e.useTEAL {
		outNext[0] = e.ForwardGreedy(tokens[0], startPos)
		return
	}
	if B > MaxSpecVerify {
		for off := 0; off < B; off += MaxSpecVerify {
			end := off + MaxSpecVerify
			if end > B {
				end = B
			}
			e.VerifyBatchGreedy(tokens[off:end], startPos+off, outNext[off:end])
		}
		return
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = e.ensureKVCapacity(startPos + B)

	canGraph := e.useGraphs && e.useI8Prefill && e.Spec.HeadDim <= 128 &&
		e.Spec.AttnSoftCap == 0 && e.questBudgetPages == 0 &&
		startPos >= 0 && startPos+B <= e.maxSeqLen &&
		(e.kvDType == kvcache.DTypeF16 || e.kvDType == kvcache.DTypeFP8 || e.kvDType == kvcache.DTypeTurbo4)
	if canGraph {
		for i := range e.layers {
			if e.layers[i].slidingWindow != 0 || e.layerKVDType[i] != e.kvDType {
				canGraph = false
				break
			}
		}
	}

	if canGraph {
		hToks := e.hToks.Int32s()
		hPos := e.hPosArr.Int32s()
		hSeq := e.hSeqLens.Int32s()
		for i := 0; i < B; i++ {
			hToks[i] = int32(tokens[i])
			hPos[i] = int32(startPos + i)
			hSeq[i] = int32(startPos + i + 1)
		}
		_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(B*4), e.stream)
		_ = driver.MemcpyHtoDAsync(e.dPosArr, e.hPosArr.Ptr, uint64(B*4), e.stream)
		_ = driver.MemcpyHtoDAsync(e.dSeqLens, e.hSeqLens.Ptr, uint64(B*4), e.stream)

		if e.specVerifyGraphExecs[B] == 0 {
			if err := e.captureSpecVerifyGraph(B); err != nil {
				e.enqueueBatchDecodePass(B, e.maxSeqLen, uint32(B), e.dPosArr, e.dSeqLens, false)
			} else {
				_ = driver.GraphLaunch(e.specVerifyGraphExecs[B], e.stream)
			}
		} else {
			_ = driver.GraphLaunch(e.specVerifyGraphExecs[B], e.stream)
		}

		_ = driver.MemcpyDtoHAsync(e.hArgMax.Ptr, e.dArgMax, uint64(B*4), e.stream)
		_ = driver.StreamSynchronize(e.stream)

		res := e.hArgMax.Int32s()
		for i := 0; i < B; i++ {
			outNext[i] = int(res[i])
		}
		endPos := startPos + B
		if endPos > e.maxSeqLen {
			e.seqLen = e.maxSeqLen
		} else {
			e.seqLen = endPos
		}
		return
	}

	hToks := e.hToks.Int32s()
	for i := 0; i < B; i++ {
		hToks[i] = int32(tokens[i])
	}
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(B*4), e.stream)

	e.enqueuePrefillChunk(B, startPos, false)

	uB := uint32(B)
	dim := uint32(e.Spec.Dim)
	vocab := uint32(e.Spec.VocabSize)
	if e.useI8Prefill && e.lmHead.PtrW4 != 0 {
		e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, e.Spec.RMSNormEps, uB)
		e.launchMatVecI8Slim(e.lmHead, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, uB, 0, 1)
	} else {
		if e.lmHead.DType.isQuant() {
			outF := driver.DevicePtr(0)
			if uB >= 32 && e.lmHead.DType.usesFP16TC() {
				outF = e.dXB
			}
			e.launchRMSNormQuant(e.dX, e.outputNorm.Ptr, e.dQ8, outF, dim, e.Spec.RMSNormEps, uB)
		} else {
			e.launchRMSNorm(e.dX, e.outputNorm.Ptr, e.dXB, dim, e.Spec.RMSNormEps, uB)
		}
		e.launchMatVec(e.lmHead, cudaTensor{}, e.dXB, e.dQ8, e.dLogits, uB, false)
	}
	if e.Spec.FinalSoftCap > 0 {
		e.launchSoftCap(e.dLogits, uB*vocab, e.Spec.FinalSoftCap)
	}
	e.launchArgMaxBatch(e.dLogits, e.dArgMax, vocab, uB)

	_ = driver.MemcpyDtoHAsync(e.hArgMax.Ptr, e.dArgMax, uint64(B*4), e.stream)
	_ = driver.StreamSynchronize(e.stream)

	res := e.hArgMax.Int32s()
	for i := 0; i < B; i++ {
		outNext[i] = int(res[i])
	}

	endPos := startPos + B
	if endPos > e.maxSeqLen {
		e.seqLen = e.maxSeqLen
	} else {
		e.seqLen = endPos
	}
}

func (e *Engine) captureSpecVerifyGraph(B int) error {
	if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err != nil {
		return err
	}
	e.enqueueBatchDecodePass(B, e.maxSeqLen, uint32(B), e.dPosArr, e.dSeqLens, false)
	g, err := driver.StreamEndCapture(e.stream)
	if err != nil {
		return err
	}
	exec, err := driver.GraphInstantiate(g)
	if err != nil {
		driver.GraphDestroy(g)
		return err
	}
	e.specVerifyGraphs[B] = g
	e.specVerifyGraphExecs[B] = exec
	return nil
}

// VerifyBatchTreeGreedy executes a single CUDA-Graphed SpecInfer/Sequoia bitmask token-tree
// verification pass over B tree nodes (1 <= B <= MaxSpecVerify, 0 allocs/op!).
// Each node i uses independent RoPE position ropePos[i], stores its K/V at kvSlots[i],
// attends to all prefix tokens [0..treeBase-1] plus tree tokens t >= treeBase whose bit
// (t - treeBase) is set in treeMasks[i], and returns greedy target argmax in outNext[i].
func (e *Engine) VerifyBatchTreeGreedy(tokens, ropePos, kvSlots []int, treeBase, totalSeqLen int, treeMasks []uint32, outNext []int) {
	B := len(tokens)
	if B <= 0 || B > MaxSpecVerify {
		return
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	maxSlot := totalSeqLen
	for i := 0; i < B; i++ {
		if kvSlots[i]+1 > maxSlot {
			maxSlot = kvSlots[i] + 1
		}
	}
	_ = e.ensureKVCapacity(maxSlot)

	ctrl := e.hCtrl.Int32s()
	ctrl[0] = 0
	ctrl[1] = int32(treeBase)
	ctrl[2] = int32(totalSeqLen)
	ctrl[3] = int32(treeBase)
	ctrl[4] = 0
	ctrl[5] = 0
	hToks := e.hToks.Int32s()
	hPos := e.hPosArr.Int32s()
	hSlot := e.hSlotArr.Int32s()
	hSeq := e.hSeqLens.Int32s()
	hMask := e.hTreeMask.Int32s()
	for i := 0; i < B; i++ {
		hToks[i] = int32(tokens[i])
		hPos[i] = int32(ropePos[i])
		hSlot[i] = int32(kvSlots[i])
		hSeq[i] = int32(totalSeqLen)
		hMask[i] = int32(treeMasks[i])
	}
	_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(B*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dPosArr, e.hPosArr.Ptr, uint64(B*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dSlotArr, e.hSlotArr.Ptr, uint64(B*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dSeqLens, e.hSeqLens.Ptr, uint64(B*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dTreeMask, e.hTreeMask.Ptr, uint64(B*4), e.stream)

	if e.useGraphs {
		if e.treeVerifyGraphExecs[B] == 0 {
			if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err == nil {
				e.enqueueBatchDecodePassFull(e.dToks, B, e.maxSeqLen, uint32(B), e.dPosArr, e.dSlotArr, e.dSeqLens, e.dTreeMask, 0, false, false)
				if g, err := driver.StreamEndCapture(e.stream); err == nil {
					if exec, err := driver.GraphInstantiate(g); err == nil {
						e.treeVerifyGraphs[B] = g
						e.treeVerifyGraphExecs[B] = exec
					} else {
						driver.GraphDestroy(g)
					}
				}
			}
		}
		if e.treeVerifyGraphExecs[B] != 0 {
			_ = driver.GraphLaunch(e.treeVerifyGraphExecs[B], e.stream)
		} else {
			e.enqueueBatchDecodePassFull(e.dToks, B, e.maxSeqLen, uint32(B), e.dPosArr, e.dSlotArr, e.dSeqLens, e.dTreeMask, 0, false, false)
		}
	} else {
		e.enqueueBatchDecodePassFull(e.dToks, B, e.maxSeqLen, uint32(B), e.dPosArr, e.dSlotArr, e.dSeqLens, e.dTreeMask, 0, false, false)
	}

	_ = driver.MemcpyDtoHAsync(e.hArgMax.Ptr, e.dArgMax, uint64(B*4), e.stream)
	_ = driver.StreamSynchronize(e.stream)

	res := e.hArgMax.Int32s()
	for i := 0; i < B; i++ {
		outNext[i] = int(res[i])
	}
	if totalSeqLen > e.maxSeqLen {
		e.seqLen = e.maxSeqLen
	} else {
		e.seqLen = totalSeqLen
	}
}

// DraftTreeStepTop2 executes a single CUDA-Graphed parallel tree-expansion pass returning BOTH
// Top-1 and Top-2 distinct draft tokens per input node (0 allocs/op!).
func (e *Engine) DraftTreeStepTop2(tokens, ropePos, kvSlots []int, treeBase, totalSeqLen int, treeMasks []uint32, outTop1, outTop2 []int) {
	e.DraftTreeStepTop2Margin(tokens, ropePos, kvSlots, treeBase, totalSeqLen, treeMasks, outTop1, outTop2, nil)
}

// DraftTreeStepTop2Margin executes a single CUDA-Graphed parallel tree-expansion pass returning
// Top-1, Top-2 distinct draft tokens AND exact log-odds confidence margin (logit[top1] - logit[top2])
// per input node (0 allocs/op!) for OPT-Tree / DEAGLE dynamic speculative tree construction.
func (e *Engine) DraftTreeStepTop2Margin(tokens, ropePos, kvSlots []int, treeBase, totalSeqLen int, treeMasks []uint32, outTop1, outTop2 []int, outMargin []float32) {
	B := len(tokens)
	if B <= 0 || B > MaxSpecVerify {
		return
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	maxSlot := totalSeqLen
	for i := 0; i < B; i++ {
		if kvSlots[i]+1 > maxSlot {
			maxSlot = kvSlots[i] + 1
		}
	}
	_ = e.ensureKVCapacity(maxSlot)

	ctrl := e.hCtrl.Int32s()
	ctrl[0] = 0
	ctrl[1] = int32(treeBase)
	ctrl[2] = int32(totalSeqLen)
	ctrl[3] = int32(treeBase)
	ctrl[4] = 0
	ctrl[5] = 0
	hToks := e.hToks.Int32s()
	hPos := e.hPosArr.Int32s()
	hSlot := e.hSlotArr.Int32s()
	hSeq := e.hSeqLens.Int32s()
	hMask := e.hTreeMask.Int32s()
	for i := 0; i < B; i++ {
		hToks[i] = int32(tokens[i])
		hPos[i] = int32(ropePos[i])
		hSlot[i] = int32(kvSlots[i])
		hSeq[i] = int32(totalSeqLen)
		hMask[i] = int32(treeMasks[i])
	}
	_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(B*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dPosArr, e.hPosArr.Ptr, uint64(B*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dSlotArr, e.hSlotArr.Ptr, uint64(B*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dSeqLens, e.hSeqLens.Ptr, uint64(B*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dTreeMask, e.hTreeMask.Ptr, uint64(B*4), e.stream)

	if e.useGraphs {
		if e.treeTop2GraphExecs[B] == 0 {
			if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err == nil {
				e.enqueueBatchDecodePassFull(e.dToks, B, e.maxSeqLen, uint32(B), e.dPosArr, e.dSlotArr, e.dSeqLens, e.dTreeMask, 0, false, true)
				if g, err := driver.StreamEndCapture(e.stream); err == nil {
					if exec, err := driver.GraphInstantiate(g); err == nil {
						e.treeTop2Graphs[B] = g
						e.treeTop2GraphExecs[B] = exec
					} else {
						driver.GraphDestroy(g)
					}
				}
			}
		}
		if e.treeTop2GraphExecs[B] != 0 {
			_ = driver.GraphLaunch(e.treeTop2GraphExecs[B], e.stream)
		} else {
			e.enqueueBatchDecodePassFull(e.dToks, B, e.maxSeqLen, uint32(B), e.dPosArr, e.dSlotArr, e.dSeqLens, e.dTreeMask, 0, false, true)
		}
	} else {
		e.enqueueBatchDecodePassFull(e.dToks, B, e.maxSeqLen, uint32(B), e.dPosArr, e.dSlotArr, e.dSeqLens, e.dTreeMask, 0, false, true)
	}

	_ = driver.MemcpyDtoHAsync(e.hArgMax.Ptr, e.dArgMax, uint64(B*12), e.stream)
	_ = driver.StreamSynchronize(e.stream)

	res := e.hArgMax.Int32s()
	for i := 0; i < B; i++ {
		outTop1[i] = int(res[i*3])
		if outTop2 != nil {
			outTop2[i] = int(res[i*3+1])
		}
		if outMargin != nil {
			outMargin[i] = math.Float32frombits(uint32(res[i*3+2]))
		}
	}
	if totalSeqLen > e.maxSeqLen {
		e.seqLen = e.maxSeqLen
	} else {
		e.seqLen = totalSeqLen
	}
}

// CompactTreeKV compacts an accepted non-contiguous tree path srcSlots[0..count-1] into contiguous
// KV slots [dstBase .. dstBase+count-1] across ALL layers in ONE GPU kernel launch (~3us, 0 allocs!).
// No-op when srcSlots[k] == dstBase+k for every k (primary branch win).
func (e *Engine) CompactTreeKV(srcSlots []int, dstBase int) {
	count := len(srcSlots)
	if count == 0 || len(e.layers) == 0 {
		return
	}
	needCopy := false
	for k := 0; k < count; k++ {
		if srcSlots[k] != dstBase+k {
			needCopy = true
			break
		}
	}
	if !needCopy {
		return
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)

	hSlot := e.hSlotArr.Int32s()
	for k := 0; k < count; k++ {
		hSlot[k] = int32(srcSlots[k])
	}
	_ = driver.MemcpyHtoDAsync(e.dSlotArr, e.hSlotArr.Ptr, uint64(count*4), e.stream)
	if e.kvDType == kvcache.DTypeFP8 {
		e.setPtr(0, e.dKCachePtrs)
		e.setPtr(1, e.dVCachePtrs)
		e.setPtr(2, e.dKScalePtrs)
		e.setPtr(3, e.dVScalePtrs)
		e.setPtr(4, e.dSlotArr)
		e.setU32(5, uint32(dstBase))
		e.setU32(6, uint32(count))
		e.setU32(7, uint32(e.kvDim))
		e.setU32(8, uint32(e.Spec.NKVHeads))
		e.setU32(9, uint32(e.maxSeqLen))
		e.launch(e.k.kvCompactTreeFP8, uint32(len(e.layers)), 1, 1, 256, 1, 1, 10)
	} else {
		e.setPtr(0, e.dKCachePtrs)
		e.setPtr(1, e.dVCachePtrs)
		e.setPtr(2, e.dSlotArr)
		e.setU32(3, uint32(dstBase))
		e.setU32(4, uint32(count))
		e.setU32(5, uint32(e.kvDim))
		e.setU32(6, uint32(e.maxSeqLen))
		e.launch(e.k.kvCompactTreeF16, uint32(len(e.layers)), 1, 1, 256, 1, 1, 7)
	}
	_ = driver.StreamSynchronize(e.stream)
}

// ForwardBatchMultiSeqGreedy executes ONE parallel greedy decode step across B independent
// concurrent sequences (1 <= B <= MaxBatchDecode), reading every model weight matrix ONCE per
// 8-token tile via zero-SMEM dp4a kernels inside a single captured CUDA Graph (0 allocs/op!).
// Each stream b in [0..B-1] reads/writes its isolated KV partition [b*seqCap .. (b+1)*seqCap-1].
func (e *Engine) ForwardBatchMultiSeqGreedy(tokens []int, pos int, seqCap int, outNext []int) {
	B := len(tokens)
	if B <= 0 {
		return
	}
	if B > MaxBatchDecode {
		B = MaxBatchDecode
	}
	if seqCap <= 0 || B*seqCap > e.maxSeqLen {
		seqCap = e.maxSeqLen / B
		if seqCap < 1 {
			seqCap = 1
		}
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = e.ensureKVCapacity(B * seqCap)

	seqLen := pos + 1
	if seqLen > seqCap {
		seqLen = seqCap
	}
	ctrl := e.hCtrl.Int32s()
	ctrl[0] = 0
	ctrl[1] = int32(pos)
	ctrl[2] = int32(seqLen)
	ctrl[3] = 0
	ctrl[4] = 0
	ctrl[5] = 0
	hToks := e.hToks.Int32s()
	for i := 0; i < B; i++ {
		hToks[i] = int32(tokens[i])
	}
	_ = driver.MemcpyHtoDAsync(e.dCtrl, e.hCtrl.Ptr, 24, e.stream)
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(B*4), e.stream)

	if e.useGraphs {
		if e.batchGraphExec == 0 || e.batchGraphB != B || e.batchGraphSeqCap != seqCap || e.batchGraphWantF32 {
			if e.batchGraphExec != 0 {
				driver.GraphExecDestroy(e.batchGraphExec)
				e.batchGraphExec = 0
			}
			if e.batchGraph != 0 {
				driver.GraphDestroy(e.batchGraph)
				e.batchGraph = 0
			}
			if err := e.captureBatchGraph(B, seqCap, false); err != nil {
				e.enqueueBatchDecodePass(B, seqCap, 1, 0, 0, false)
			} else {
				_ = driver.GraphLaunch(e.batchGraphExec, e.stream)
			}
		} else {
			_ = driver.GraphLaunch(e.batchGraphExec, e.stream)
		}
	} else {
		e.enqueueBatchDecodePass(B, seqCap, 1, 0, 0, false)
	}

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

func (e *Engine) captureBatchGraph(B, seqCap int, wantF32 bool) error {
	if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err != nil {
		return err
	}
	e.enqueueBatchDecodePass(B, seqCap, 1, 0, 0, wantF32)
	g, err := driver.StreamEndCapture(e.stream)
	if err != nil {
		return err
	}
	exec, err := driver.GraphInstantiate(g)
	if err != nil {
		driver.GraphDestroy(g)
		return err
	}
	e.batchGraph = g
	e.batchGraphExec = exec
	e.batchGraphB = B
	e.batchGraphSeqCap = seqCap
	e.batchGraphWantF32 = wantF32
	return nil
}

// ForwardBatchMultiSeqVerifyGreedy executes an EQSPEC-style (2025/2026) lossless parallel speculative
// verification pass across B concurrent streams x K draft tokens (N = B*K <= MaxBatchDecode) in ONE
// captured CUDA Graph launch (0 allocs/op)!
// Each token idx = b*K + k uses its own independent position posArr[idx] and causal length seqLens[idx]
// inside stream b's isolated KV partition [b*seqCap .. (b+1)*seqCap-1], solving the ragged-tensor problem!
func (e *Engine) ForwardBatchMultiSeqVerifyGreedy(tokens, posArr, seqLens []int, B, K, seqCap int, outNext []int) {
	N := B * K
	if B <= 0 || K <= 0 || N > MaxBatchDecode || len(tokens) < N || len(posArr) < N || len(seqLens) < N || len(outNext) < N {
		return
	}
	if seqCap <= 0 || B*seqCap > e.maxSeqLen {
		seqCap = e.maxSeqLen / B
		if seqCap < 1 {
			seqCap = 1
		}
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = e.ensureKVCapacity(B * seqCap)

	hToks := e.hToks.Int32s()
	hPos := e.hPosArr.Int32s()
	hSeq := e.hSeqLens.Int32s()
	for i := 0; i < N; i++ {
		hToks[i] = int32(tokens[i])
		hPos[i] = int32(posArr[i])
		hSeq[i] = int32(seqLens[i])
	}
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(N*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dPosArr, e.hPosArr.Ptr, uint64(N*4), e.stream)
	_ = driver.MemcpyHtoDAsync(e.dSeqLens, e.hSeqLens.Ptr, uint64(N*4), e.stream)

	if e.useGraphs {
		slot := 0
		if K > 1 {
			slot = 1
		}
		if e.verifyGraphExecs[slot] == 0 || e.verifyGraphB[slot] != B || e.verifyGraphK[slot] != K || e.verifyGraphSeqCap[slot] != seqCap {
			if e.verifyGraphExecs[slot] != 0 {
				driver.GraphExecDestroy(e.verifyGraphExecs[slot])
				e.verifyGraphExecs[slot] = 0
			}
			if e.verifyGraphs[slot] != 0 {
				driver.GraphDestroy(e.verifyGraphs[slot])
				e.verifyGraphs[slot] = 0
			}
			if err := e.captureVerifyGraph(slot, B, K, seqCap); err != nil {
				e.enqueueBatchDecodePass(N, seqCap, uint32(K), e.dPosArr, e.dSeqLens, false)
			} else {
				_ = driver.GraphLaunch(e.verifyGraphExecs[slot], e.stream)
			}
		} else {
			_ = driver.GraphLaunch(e.verifyGraphExecs[slot], e.stream)
		}
	} else {
		e.enqueueBatchDecodePass(N, seqCap, uint32(K), e.dPosArr, e.dSeqLens, false)
	}

	_ = driver.MemcpyDtoHAsync(e.hArgMax.Ptr, e.dArgMax, uint64(N*4), e.stream)
	_ = driver.StreamSynchronize(e.stream)

	res := e.hArgMax.Int32s()
	for i := 0; i < N; i++ {
		outNext[i] = int(res[i])
	}
}

func (e *Engine) captureVerifyGraph(slot, B, K, seqCap int) error {
	if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err != nil {
		return err
	}
	e.enqueueBatchDecodePass(B*K, seqCap, uint32(K), e.dPosArr, e.dSeqLens, false)
	g, err := driver.StreamEndCapture(e.stream)
	if err != nil {
		return err
	}
	exec, err := driver.GraphInstantiate(g)
	if err != nil {
		driver.GraphDestroy(g)
		return err
	}
	e.verifyGraphs[slot] = g
	e.verifyGraphExecs[slot] = exec
	e.verifyGraphB[slot] = B
	e.verifyGraphK[slot] = K
	e.verifyGraphSeqCap[slot] = seqCap
	return nil
}

// canB1W4A8Graph reports whether all layers & KV caches are eligible for the unified CUDA-Graphed
// B=1 W4A8 Reg8 decode path (works natively with F16, OCP FP8 E4M3, and Turbo4 KV caches!).
func (e *Engine) canB1W4A8Graph() bool {
	if e.useTEAL || !e.useI8Prefill || e.Spec.UseGeGLU || e.Spec.AttnSoftCap > 0 ||
		e.Spec.HeadDim > 128 || e.lmHead.PtrW4 == 0 {
		return false
	}
	if e.kvDType != kvcache.DTypeF16 && e.kvDType != kvcache.DTypeFP8 && e.kvDType != kvcache.DTypeTurbo4 {
		return false
	}
	for l := range e.layers {
		cl := &e.layers[l]
		if cl.slidingWindow != 0 {
			return false
		}
		ldt := e.layerKVDType[l]
		if ldt != kvcache.DTypeF16 && ldt != kvcache.DTypeFP8 && ldt != kvcache.DTypeTurbo4 {
			return false
		}
		if cl.wq.PtrW4 == 0 || cl.wk.PtrW4 == 0 || cl.wv.PtrW4 == 0 || cl.wo.PtrW4 == 0 ||
			cl.w1.PtrW4 == 0 || cl.w2.PtrW4 == 0 || cl.w3.PtrW4 == 0 {
			return false
		}
	}
	return true
}

func (e *Engine) useB1W4A8Graph() bool {
	return e.canB1W4A8Graph() && (!e.useMegakernel || e.tunePlan.UseB1W4A8Graph)
}

// enqueueBatchDecodePass enqueues a multi-stream batched decode or EQSPEC speculative verify pass
// (N = B*groupK <= MaxBatchDecode) reading dynamic positions/lengths from VRAM (100% CUDA-Graph compatible!).
func (e *Engine) enqueueBatchDecodePass(B, seqCap int, groupK uint32, posArr, seqLens driver.DevicePtr, wantF32 bool) {
	e.enqueueBatchDecodePassToks(e.dToks, B, seqCap, groupK, posArr, seqLens, wantF32)
}

func (e *Engine) enqueueBatchDecodePassToks(tokPtr driver.DevicePtr, B, seqCap int, groupK uint32, posArr, seqLens driver.DevicePtr, wantF32 bool) {
	e.enqueueBatchDecodePassFull(tokPtr, B, seqCap, groupK, posArr, 0, seqLens, 0, 0, wantF32, false)
}

func (e *Engine) enqueueBatchDecodePassFull(tokPtr driver.DevicePtr, B, seqCap int, groupK uint32, posArr, slotArr, seqLens, treeMask driver.DevicePtr, skipMask uint64, wantF32, wantTop2 bool) {
	uB := uint32(B)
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

	e.launchEmbed(e.tokEmb, tokPtr, e.dX, dim, e.Spec.EmbedScale, uB)

	attnNormReady := false
	outNormReady := false
	for l := range e.layers {
		if skipMask != 0 && l < 64 && (skipMask&(uint64(1)<<uint(l))) != 0 {
			attnNormReady = false
			continue
		}
		cl := &e.layers[l]
		useI8Attn := e.useI8Prefill && uB >= 1 && (cl.wq.PtrW4 != 0 || (uB >= 2 && cl.wq.PtrI8 != 0)) && (cl.wk.PtrW4 != 0 || (uB >= 2 && cl.wk.PtrI8 != 0)) && (cl.wv.PtrW4 != 0 || (uB >= 2 && cl.wv.PtrI8 != 0))
		useI8FFN := e.useI8Prefill && uB >= 1 && !e.Spec.UseGeGLU && (cl.w1.PtrW4 != 0 || (uB >= 2 && cl.w1.PtrI8 != 0)) && (cl.w3.PtrW4 != 0 || (uB >= 2 && cl.w3.PtrI8 != 0)) && (cl.w2.PtrW4 != 0 || (uB >= 2 && cl.w2.PtrI8 != 0))

		if useI8Attn {
			if !attnNormReady {
				if uB == 1 && tokPtr == e.dCtrl {
					e.launchRMSNormI8B1(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps)
				} else {
					e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
				}
			}
			attnNormReady = false
			if uB == 1 && tokPtr == e.dCtrl && e.tunePlan.UseB1Dp4aQKV && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 && dim <= 4096 && dim%128 == 0 && qDim%16 == 0 && kvDim%16 == 0 {
				e.launchMatVecW4A8B1QKV(cl, e.dXFP16, e.dXScale)
			} else if uB <= 8 && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 && qDim%16 == 0 && kvDim%16 == 0 {
				e.launchMatVecW4A8QKVReg8(cl, e.dXFP16, e.dXScale, uB)
			} else if uB <= 16 && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 && qDim%16 == 0 && kvDim%16 == 0 {
				if e.tunePlan.QKV16Mode == 1 && qDim%64 == 0 && kvDim%64 == 0 {
					e.launchMatVecW4A8QKV16(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.QKV16Mode == 2 {
					e.launchMatVecI8SlimForceTC(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
					e.launchMatVecI8SlimForceTC(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
					e.launchMatVecI8SlimForceTC(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
				} else {
					e.launchMatVecW4A8QKVReg16(cl, e.dXFP16, e.dXScale, uB)
				}
			} else if uB <= 32 && e.tunePlan.UseQKVReg32 && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 && qDim%16 == 0 && kvDim%16 == 0 {
				e.launchMatVecW4A8QKVReg32(cl, e.dXFP16, e.dXScale, uB)
			} else if uB > 32 && e.tunePlan.QKV64Mode == 1 && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 && qDim%16 == 0 && kvDim%16 == 0 {
				e.launchMatVecW4A8QKVReg64(cl, e.dXFP16, e.dXScale, uB)
			} else if uB > 32 && e.tunePlan.QKV64Mode == 2 && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 {
				e.launchMatVecI8SlimForceTC(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
				e.launchMatVecI8SlimForceTC(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
				e.launchMatVecI8SlimForceTC(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
			} else if uB > 16 && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 && qDim%64 == 0 && kvDim%64 == 0 {
				e.launchMatVecW4A8QKV64(cl, e.dXFP16, e.dXScale, uB)
			} else {
				e.launchMatVecI8Slim(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
				e.launchMatVecI8Slim(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
				e.launchMatVecI8Slim(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
			}
		} else {
			attnNormReady = false
			if cl.anyAttnQuant {
				outF := driver.DevicePtr(0)
				if cl.anyAttnFloat {
					outF = e.dXB
				}
				e.launchRMSNormQuant(e.dX, cl.attnNorm.Ptr, e.dQ8, outF, dim, eps, uB)
			} else {
				e.launchRMSNorm(e.dX, cl.attnNorm.Ptr, e.dXB, dim, eps, uB)
			}
			e.launchMatVecBatchDecode(cl.wq, cl.bq, e.dXB, e.dQ8, e.dQ, uB, false)
			e.launchMatVecBatchDecode(cl.wk, cl.bk, e.dXB, e.dQ8, e.dK, uB, false)
			e.launchMatVecBatchDecode(cl.wv, cl.bv, e.dXB, e.dQ8, e.dV, uB, false)
		}

		cosTab, sinTab := e.dRopeCos, e.dRopeSin
		if cl.isSWA {
			cosTab, sinTab = e.dRopeCosSWA, e.dRopeSinSWA
		}
		if e.questBudgetPages > 0 && uB == 1 && tokPtr == e.dCtrl && posArr == 0 && slotArr == 0 {
			ldt := e.layerKVDType[l]
			if ldt == kvcache.DTypeFP8 && hd <= 128 {
				e.launchFusedQKNormRoPEKVFP8(cl, l, cosTab, sinTab, 0, true, nHeads, nKV, hd, rdim, uSeqCap, neox, eps, 1)
			} else {
				if cl.qNorm.Present {
					e.launchRMSNormHeads(e.dQ, cl.qNorm.Ptr, nHeads, hd, eps, 1)
				}
				if cl.kNorm.Present {
					e.launchRMSNormHeads(e.dK, cl.kNorm.Ptr, nKV, hd, eps, 1)
				}
				e.launchRoPE(e.dQ, e.dK, cosTab, sinTab, e.dCtrl+4, 0, nHeads, nKV, hd, rdim, neox, 1)
				e.launchKVStore(ldt, e.dK, e.dV, e.dKCache[l], e.dVCache[l], e.dCtrl+4, 0, kvDim, uSeqCap, 1)
			}
			e.launchKVUpdateQuest(l, e.dK, e.dCtrl+4, 0, kvDim, uSeqCap, 1)
		} else {
			e.launchFusedQKNormRoPEKVMultiSeqTree(cl, l, cosTab, sinTab, 0, posArr, slotArr, nHeads, nKV, hd, rdim, uSeqCap, 0, groupK, neox, eps, uB)
		}
		useI8Wo := e.useI8Prefill && uB >= 1 && (cl.wo.PtrW4 != 0 || (uB >= 2 && cl.wo.PtrI8 != 0))
		attnQuantReady := false
		if uB == 1 && tokPtr == e.dCtrl && posArr == 0 && seqLens == 0 && treeMask == 0 && e.dAttnPart != 0 {
			e.launchAttnDecode(l, e.layerKVDType[l], e.dQ, e.dKCache[l], e.dVCache[l], e.dAttnOut, e.dCtrl+8, nHeads, nKV, hd, uSeqCap, cl.slidingWindow, e.Spec.AttnScale, e.Spec.AttnSoftCap)
		} else {
			e.launchAttnDecodeMultiSeqTree(l, 0, seqLens, treeMask, nHeads, nKV, hd, uSeqCap, 0, groupK, e.Spec.AttnScale, uB)
		}

		ffnNormReady := false
		if useI8Wo {
			if !attnQuantReady {
				e.launchQuantF32ToI8(e.dAttnOut, e.dXFP16, e.dXScale, qDim, uB)
			}
			if cl.postAttnNorm.Present {
				e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dXB2, uB, 0, 1)
				e.launchRMSNorm(e.dXB2, cl.postAttnNorm.Ptr, e.dXB2, dim, eps, uB)
				e.launchAddInplace(e.dX, e.dXB2, uB*dim)
			} else if uB == 1 && tokPtr == e.dCtrl && e.tunePlan.UseB1Dp4aWo && cl.wo.PtrW4 != 0 && qDim%128 == 0 {
				e.launchMatVecW4A8B1(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, 1)
			} else if uB <= 8 && cl.wo.PtrW4 != 0 {
				e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			} else if uB <= 16 && cl.wo.PtrW4 != 0 {
				if e.tunePlan.UseWoReg16 {
					e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				} else {
					e.launchMatVecI8SlimForceTC(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				}
			} else if uB <= 32 && cl.wo.PtrW4 != 0 {
				if e.tunePlan.UseWoReg32 || cl.bo.Present || !useI8FFN {
					e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				} else {
					sk := e.tunePlan.WoSplitK32
					if sk < 1 {
						sk = 1
					}
					maxBufBytes := uint64(MaxPrefillBatch) * uint64(e.Spec.HiddenDim) * 4
					if uint64(sk)*uint64(uB)*uint64(cl.wo.Rows)*2 <= maxBufBytes {
						e.launchMatVecI8SlimForceTC(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, sk)
						e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, sk, eps)
						ffnNormReady = true
					} else {
						e.launchMatVecI8SlimForceTC(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
					}
				}
			} else if uB > 32 && cl.wo.PtrW4 != 0 {
				if e.tunePlan.UseWoStreamK64 && !cl.bo.Present {
					e.launchMatVecW4A8StreamK(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1)
				} else {
					sk := e.tunePlan.WoSplitK64
					if sk == 0 {
						sk = e.optimalSplitKW4(uint32(cl.wo.Rows), uint32(cl.wo.Cols), uB)
					}
					maxBufBytes := uint64(MaxPrefillBatch) * uint64(e.Spec.HiddenDim) * 4
					if sk > 1 && !cl.bo.Present && useI8FFN && uint64(sk)*uint64(uB)*uint64(cl.wo.Rows)*2 <= maxBufBytes {
						// Empirically discovered Split-K + Fused Residual-Add + RMSNorm + INT8 Quant!
						e.launchMatVecI8SlimForceTC(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, sk)
						e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, sk, eps)
						ffnNormReady = true
					} else {
						e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
					}
				}
			} else if !cl.bo.Present && cl.wo.Cols >= 2048 && uint64(4)*uint64(uB)*uint64(cl.wo.Rows)*2 <= uint64(MaxPrefillBatch)*uint64(e.Spec.HiddenDim)*4 {
				e.launchMatVecI8Slim(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 4)
				if useI8FFN {
					e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, 4, eps)
					ffnNormReady = true
				} else {
					e.launchSplitKAddF16ToF32(e.dX, e.dHB, uB*dim, 4)
				}
			} else {
				e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			}
		} else {
			if cl.wo.DType.isQuant() {
				e.launchQuantQ8_1(e.dAttnOut, e.dQ8, qDim, uB)
			}
			if cl.postAttnNorm.Present {
				e.launchMatVecBatchDecode(cl.wo, cl.bo, e.dAttnOut, e.dQ8, e.dXB2, uB, false)
				e.launchRMSNorm(e.dXB2, cl.postAttnNorm.Ptr, e.dXB2, dim, eps, uB)
				e.launchAddInplace(e.dX, e.dXB2, uB*dim)
			} else {
				e.launchMatVecBatchDecode(cl.wo, cl.bo, e.dAttnOut, e.dQ8, e.dX, uB, true)
			}
		}

		if useI8FFN {
			if !ffnNormReady {
				if uB == 1 && tokPtr == e.dCtrl {
					e.launchRMSNormI8B1(e.dX, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps)
				} else {
					e.launchRMSNormI8(e.dX, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
				}
			}
			usedDualGU := false
			if uB == 1 && tokPtr == e.dCtrl && e.tunePlan.UseB1Dp4aDualGU && !e.Spec.UseGeGLU && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && dim <= 4096 && dim%128 == 0 && hidden <= 16384 && hidden%256 == 0 {
				e.launchMatVecW4A8B1DualGU(cl, e.dXFP16, e.dXScale)
				e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, 1)
				usedDualGU = true
			} else if uB <= 8 && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && hidden%16 == 0 {
				if e.tunePlan.UseDualGateUp8 && !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
					e.launchMatVecW4A8DualGateUpSwiGLU8(cl, e.dXFP16, e.dXScale, uB)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
					usedDualGU = true
				} else {
					e.launchMatVecW4A8GateUpReg8(cl, e.dXFP16, e.dXScale, uB)
				}
			} else if uB <= 16 && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && hidden%16 == 0 {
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
			} else if uB > 16 && uB <= 32 && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && hidden%16 == 0 {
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
			} else if uB > 32 && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && hidden%16 == 0 {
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
				e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
				e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
			}
			if !usedDualGU {
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
			}
			if cl.postFFNNorm.Present {
				e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dXB2, uB, 0, 1)
				e.launchRMSNorm(e.dXB2, cl.postFFNNorm.Ptr, e.dXB2, dim, eps, uB)
				e.launchAddInplace(e.dX, e.dXB2, uB*dim)
			} else if uB == 1 && tokPtr == e.dCtrl && e.tunePlan.UseB1Dp4aW2 && cl.w2.PtrW4 != 0 && hidden%128 == 0 {
				e.launchMatVecW4A8B1(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, 1)
			} else if uB <= 8 && cl.w2.PtrW4 != 0 {
				e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			} else if uB <= 16 && cl.w2.PtrW4 != 0 {
				if e.tunePlan.UseW2Reg16 {
					e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				} else {
					e.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				}
			} else if uB <= 32 && e.tunePlan.UseW2Reg32 && cl.w2.PtrW4 != 0 {
				e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			} else if uB > 32 && e.tunePlan.UseW2StreamK64 && cl.w2.PtrW4 != 0 {
				e.launchMatVecW4A8StreamK(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1)
			} else if cl.w2.PtrW4 != 0 || cl.w2.Cols >= 4096 {
				sk := uint32(5)
				if uB <= 32 && cl.w2.PtrW4 != 0 {
					sk = e.tunePlan.W2SplitK32
					if sk < 1 {
						sk = 1
					}
				} else if uB > 32 && cl.w2.PtrW4 != 0 {
					sk = e.tunePlan.W2SplitK64
					if sk == 0 {
						sk = e.optimalSplitKW4(uint32(cl.w2.Rows), uint32(cl.w2.Cols), uB)
					}
					if sk < 1 {
						sk = 1
					}
				}
				maxBufBytes := uint64(MaxPrefillBatch) * uint64(e.Spec.HiddenDim) * 4
				if uint64(sk)*uint64(uB)*uint64(cl.w2.Rows)*2 <= maxBufBytes {
					e.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, sk)
					// Fuse Split-K reduction + residual-add + next layer's RMSNorm+INT8 (or final outputNorm+INT8)!
					if l+1 < len(e.layers) {
						nl := &e.layers[l+1]
						if (nl.wq.PtrW4 != 0 || nl.wq.PtrI8 != 0) && (nl.wk.PtrW4 != 0 || nl.wk.PtrI8 != 0) && (nl.wv.PtrW4 != 0 || nl.wv.PtrI8 != 0) {
							e.launchSplitKAddRMSNormI8(e.dX, e.dHB, nl.attnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, sk, eps)
							attnNormReady = true
						} else {
							e.launchSplitKAddF16ToF32(e.dX, e.dHB, uB*dim, sk)
						}
					} else if e.lmHead.PtrW4 != 0 || e.lmHead.PtrI8 != 0 {
						e.launchSplitKAddRMSNormI8(e.dX, e.dHB, e.outputNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, sk, eps)
						outNormReady = true
					} else {
						e.launchSplitKAddF16ToF32(e.dX, e.dHB, uB*dim, sk)
					}
				} else {
					e.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				}
			} else {
				e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			}
		} else {
			if cl.anyFFNQuant {
				outF := driver.DevicePtr(0)
				if cl.anyFFNFloat {
					outF = e.dXB
				}
				e.launchRMSNormQuant(e.dX, cl.ffnNorm.Ptr, e.dQ8, outF, dim, eps, uB)
			} else {
				e.launchRMSNorm(e.dX, cl.ffnNorm.Ptr, e.dXB, dim, eps, uB)
			}
			e.launchMatVecBatchDecode(cl.w1, cudaTensor{}, e.dXB, e.dQ8, e.dHB, uB, false)
			e.launchMatVecBatchDecode(cl.w3, cudaTensor{}, e.dXB, e.dQ8, e.dHB2, uB, false)
			e.launchActivation(e.dHB, e.dHB2, uB*hidden)

			if cl.w2.DType.isQuant() {
				e.launchQuantQ8_1(e.dHB, e.dQ8, hidden, uB)
			}
			if cl.postFFNNorm.Present {
				e.launchMatVecBatchDecode(cl.w2, cudaTensor{}, e.dHB, e.dQ8, e.dXB2, uB, false)
				e.launchRMSNorm(e.dXB2, cl.postFFNNorm.Ptr, e.dXB2, dim, eps, uB)
				e.launchAddInplace(e.dX, e.dXB2, uB*dim)
			} else {
				e.launchMatVecBatchDecode(cl.w2, cudaTensor{}, e.dHB, e.dQ8, e.dX, uB, true)
			}
		}
	}

	vocab := uint32(e.Spec.VocabSize)
	lmT := e.lmHead
	if !wantF32 && e.draftVocabLimit > 0 && e.draftVocabLimit < e.Spec.VocabSize {
		vocab = uint32(e.draftVocabLimit)
		lmT.Rows = e.draftVocabLimit
	}
	useF16LMHead := !wantF32 && e.useI8Prefill && lmT.PtrW4 != 0 && e.Spec.FinalSoftCap == 0 && vocab%8 == 0 && (uB >= 1 || wantTop2)
	if !wantF32 && !wantTop2 && uB == 1 && tokPtr == e.dCtrl && !e.disableMIPS && e.tunePlan.UseFusedW4LMHead && lmT.PtrW4 != 0 && dim <= 4096 && dim%128 == 0 && e.Spec.FinalSoftCap == 0 {
		// Kernel Lab Round 2 Winner: Fused Persistent 2-Row/Warp dp4a W4A8 LM-Head + In-Register ArgMax (+43% vs MIPS-LM, +11% vs Dense W4A8!)
		e.launchLMHeadW4ArgMax(lmT, dim, eps, outNormReady)
	} else if !wantF32 && !wantTop2 && uB == 1 && tokPtr == e.dCtrl && e.useMIPSLM && e.Spec.FinalSoftCap == 0 {
		// Exact Cauchy-Schwarz Branch-and-Bound MIPS-LM skips ~85% of vocab rows (~0.25ms vs ~0.75ms dense)!
		e.launchLMHeadMIPS(dim, eps)
	} else if useF16LMHead {
		if !outNormReady {
			e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
		}
		// FP16 LM-Head (mode=3) + 128-bit vectorized argmax_f16 / argmax_top2_f16: halves logits DRAM traffic across B=1..64!
		if uB > 32 {
			e.launchMatVecI8SlimForceTC(lmT, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, uB, 3, 1)
		} else {
			e.launchMatVecI8Slim(lmT, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, uB, 3, 1)
		}
		if wantTop2 {
			e.launchArgMaxTop2BatchF16(e.dLogits, e.dArgMax, vocab, uB)
		} else {
			e.launchArgMaxBatchF16(e.dLogits, e.dArgMax, vocab, uB)
		}
	} else {
		if e.useI8Prefill && ((uB >= 1 && tokPtr != e.dCtrl && lmT.PtrW4 != 0) || (uB >= 2 && (lmT.PtrW4 != 0 || lmT.PtrI8 != 0))) {
			if !outNormReady {
				e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			}
			e.launchMatVecI8Slim(lmT, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, uB, 0, 1)
		} else {
			if lmT.DType.isQuant() {
				e.launchRMSNormQuant(e.dX, e.outputNorm.Ptr, e.dQ8, 0, dim, eps, uB)
			} else {
				e.launchRMSNorm(e.dX, e.outputNorm.Ptr, e.dXB, dim, eps, uB)
			}
			e.launchMatVecBatchDecode(lmT, cudaTensor{}, e.dXB, e.dQ8, e.dLogits, uB, false)
		}
		if e.Spec.FinalSoftCap > 0 {
			e.launchSoftCap(e.dLogits, uB*vocab, e.Spec.FinalSoftCap)
		}
		if wantTop2 {
			e.launchArgMaxTop2Batch(e.dLogits, e.dArgMax, vocab, uB)
		} else if !wantF32 {
			e.launchArgMaxBatch(e.dLogits, e.dArgMax, vocab, uB)
		}
	}
	_ = kvDim
}

// PrefillWithPrefixCache reuses the longest matching KV prefix from previous turns (0 allocs).
func (e *Engine) PrefillWithPrefixCache(promptTokens []int) ([]float32, int, int) {
	if len(promptTokens) == 0 {
		return e.logits, 0, 0
	}
	reused := 0
	maxMatch := len(e.prefixTokens)
	if len(promptTokens)-1 < maxMatch {
		maxMatch = len(promptTokens) - 1
	}
	for reused < maxMatch && e.prefixTokens[reused] == promptTokens[reused] {
		reused++
	}
	if reused > 0 {
		e.prefixHits += reused
	}
	computed := len(promptTokens) - reused
	e.prefixMisses += computed

	logits := e.Prefill(promptTokens[reused:], reused)

	// Record cached prefix history without reallocating.
	e.prefixTokens = e.prefixTokens[:0]
	limit := len(promptTokens)
	if limit > e.maxSeqLen {
		limit = e.maxSeqLen
	}
	e.prefixTokens = append(e.prefixTokens, promptTokens[:limit]...)
	return logits, reused, computed
}

// enqueueDecodePass enqueues the entire B=1 decode pass reading dynamic [tok, pos, seqLen] from e.dCtrl.
func (e *Engine) enqueueDecodePass(withArgMax bool) {
	if e.useB1W4A8Graph() {
		e.enqueueBatchDecodePassToks(e.dCtrl, 1, e.maxSeqLen, 1, 0, 0, !withArgMax)
		return
	}
	dim := uint32(e.Spec.Dim)
	qDim := uint32(e.qDim)
	kvDim := uint32(e.kvDim)
	hidden := uint32(e.Spec.HiddenDim)
	nHeads := uint32(e.Spec.NHeads)
	nKV := uint32(e.Spec.NKVHeads)
	hd := uint32(e.Spec.HeadDim)
	rdim := uint32(e.Spec.RotDim)
	maxSeq := uint32(e.maxSeqLen)
	eps := e.Spec.RMSNormEps
	neox := uint32(0)
	if e.Spec.RopeNeoX {
		neox = 1
	}

	// 1. Token embedding lookup (reads tok from dCtrl + 0)
	e.launchEmbed(e.tokEmb, e.dCtrl, e.dX, dim, e.Spec.EmbedScale, 1)

	// 2. Transformer layers: Persistent Single-Kernel Megakernel (Lossless MPK or TEAL-MPK) when eligible!
	useMIPS := withArgMax && e.useMIPSLM && e.Spec.FinalSoftCap == 0
	if e.useTEAL && e.useTEALMegakernel {
		e.launchMegakernelTEAL(dim, qDim, kvDim, hidden, nHeads, nKV, hd, rdim, maxSeq, neox, eps)
	} else if e.useMegakernel {
		fuseLM := !useMIPS && e.Spec.FinalSoftCap == 0 &&
			((e.megakernelMode == 1 && e.lmHead.DType == dtQ8_0SOA) ||
				(e.megakernelMode == 2 && e.lmHead.DType == dtQ6_KA))
		e.launchMegakernel(dim, qDim, kvDim, hidden, nHeads, nKV, hd, rdim, maxSeq, neox, eps, fuseLM, withArgMax)
		if fuseLM {
			return
		}
	} else {
		for l := range e.layers {
		cl := &e.layers[l]

		// Pre-Attention RMSNorm + Q, K, V projections:
		// Use 100%-Occupancy Fused Split-K TEAL QKV on models with dim >= 1536 (keeps small Q8_0 models' QKV lossless/crisp!)
		tauScale := e.layerTauScale(l)
		tauAttn := e.tealTauAttn * tauScale
		tauFFN := e.tealTauFFN * tauScale
		tauW2 := e.tealTauW2 * tauScale
		useTEALQKV := e.useTEAL && dim >= 1536 && cl.wq.PtrColQ != 0 && cl.wk.PtrColQ != 0 && cl.wv.PtrColQ != 0 &&
			dim <= 4096 && qDim%256 == 0 && kvDim%256 == 0
		woFusedEligible := e.layerKVDType[l] == kvcache.DTypeF16 && e.maxSeqLen <= 2048 && hd <= 128 && e.Spec.AttnSoftCap == 0 && cl.slidingWindow == 0
		woInlineComp := useTEALQKV && woFusedEligible && e.rsparseRank == 0 && cl.wo.PtrColQ != 0 && !cl.postAttnNorm.Present && e.dLayerRMS != 0
		var woRMSSlot driver.DevicePtr
		if woInlineComp {
			woRMSSlot = e.dLayerRMS + driver.DevicePtr(l*16)
		}
		if useTEALQKV {
			e.launchRMSNormCompactTEAL(e.dX, cl.attnNorm.Ptr, dim, eps, tauAttn, e.dTEALAux, woRMSSlot)
			nTiles := (qDim + 2*kvDim) / 256
			splitK := uint32(e.Info.MultiProcessorCount*8) / nTiles
			if splitK < 1 {
				splitK = 1
			}
			if splitK > 16 {
				splitK = 16
			}
			e.launchMatVecTEALQKVSplitK(cl, qDim, kvDim, splitK)
		} else {
			if cl.anyAttnQuant {
				outF := driver.DevicePtr(0)
				if cl.anyAttnFloat {
					outF = e.dXB
				}
				e.launchRMSNormQuant(e.dX, cl.attnNorm.Ptr, e.dQ8, outF, dim, eps, 1)
			} else {
				e.launchRMSNorm(e.dX, cl.attnNorm.Ptr, e.dXB, dim, eps, 1)
			}

			// Q, K, V projections (fused 1-launch QKV when uniform, or fused QK + V on mixed Q4_K/Q6_K layers!)
			if cl.canFuseQKV {
				e.launchQKV(cl)
			} else if cl.canFuseQK {
				e.launchQK(cl)
				e.launchMatVec(cl.wv, cl.bv, e.dXB, e.dQ8, e.dV, 1, false)
			} else {
				e.launchMatVec(cl.wq, cl.bq, e.dXB, e.dQ8, e.dQ, 1, false)
				e.launchMatVec(cl.wk, cl.bk, e.dXB, e.dQ8, e.dK, 1, false)
				e.launchMatVec(cl.wv, cl.bv, e.dXB, e.dQ8, e.dV, 1, false)
			}
		}

		// Fused QK-Norm + RoPE + F16 KV-Store + 8-Warp f16x2 FlashDecode (1 launch instead of 4-6!)
		// When woInlineComp is active, compacts Wo directly from registers (0 dAttnOut write, 0 CompWo launch!).
		cosTab, sinTab := e.dRopeCos, e.dRopeSin
		if cl.isSWA {
			cosTab, sinTab = e.dRopeCosSWA, e.dRopeSinSWA
		}
		woParReady := false
		if woFusedEligible {
			var auxPtr driver.DevicePtr
			if useTEALQKV && cl.wo.PtrColQ != 0 && !cl.postAttnNorm.Present {
				auxPtr = e.dTEALAux
				woParReady = true
			}
			e.launchFusedQKRoPEKVAttn(cl, l, cosTab, sinTab, auxPtr, woRMSSlot, tauAttn, nHeads, nKV, hd, rdim, maxSeq, neox, eps)
		} else if e.layerKVDType[l] == kvcache.DTypeFP8 && hd <= 128 {
			e.launchFusedQKNormRoPEKVFP8(cl, l, cosTab, sinTab, 0, true, nHeads, nKV, hd, rdim, maxSeq, neox, eps, 1)
			e.launchAttnDecode(l, e.layerKVDType[l], e.dQ, e.dKCache[l], e.dVCache[l], e.dAttnOut, e.dCtrl+8,
				nHeads, nKV, hd, maxSeq, cl.slidingWindow, e.Spec.AttnScale, e.Spec.AttnSoftCap)
		} else {
			if cl.qNorm.Present {
				e.launchRMSNormHeads(e.dQ, cl.qNorm.Ptr, nHeads, hd, eps, 1)
			}
			if cl.kNorm.Present {
				e.launchRMSNormHeads(e.dK, cl.kNorm.Ptr, nKV, hd, eps, 1)
			}
			e.launchRoPE(e.dQ, e.dK, cosTab, sinTab, e.dCtrl+4, 0, nHeads, nKV, hd, rdim, neox, 1)
			e.launchKVStore(e.layerKVDType[l], e.dK, e.dV, e.dKCache[l], e.dVCache[l], e.dCtrl+4, 0, kvDim, maxSeq, 1)
			if e.questBudgetPages > 0 {
				e.launchKVUpdateQuest(l, e.dK, e.dCtrl+4, 0, kvDim, maxSeq, 1)
			}
			e.launchAttnDecode(l, e.layerKVDType[l], e.dQ, e.dKCache[l], e.dVCache[l], e.dAttnOut, e.dCtrl+8,
				nHeads, nKV, hd, maxSeq, cl.slidingWindow, e.Spec.AttnScale, e.Spec.AttnSoftCap)
		}

		// Wo projection + optional PostAttnNorm + residual add into dX
		if e.useTEAL && cl.wo.PtrColQ != 0 && !cl.postAttnNorm.Present {
			if woInlineComp {
				e.launchMatVecTEALWithCnt(cl.wo, cl.bo, e.dTEALAux+4, e.dX, true, 16)
			} else if woParReady {
				e.launchCompactTEALParallel(e.dAttnOut, qDim, tauAttn)
				e.launchMatVecTEALWithCnt(cl.wo, cl.bo, e.dTEALAux+4, e.dX, true, 16)
			} else {
				e.launchCompactTEAL(e.dAttnOut, qDim, tauAttn)
				e.launchMatVecTEAL(cl.wo, cl.bo, e.dX, true, 16)
			}
		} else {
			if cl.wo.DType.isQuant() {
				e.launchQuantQ8_1(e.dAttnOut, e.dQ8, qDim, 1)
			}
			if cl.postAttnNorm.Present {
				e.launchMatVec(cl.wo, cl.bo, e.dAttnOut, e.dQ8, e.dXB2, 1, false)
				e.launchRMSNorm(e.dXB2, cl.postAttnNorm.Ptr, e.dXB2, dim, eps, 1)
				e.launchAddInplace(e.dX, e.dXB2, dim)
			} else {
				e.launchMatVec(cl.wo, cl.bo, e.dAttnOut, e.dQ8, e.dX, 1, true)
			}
		}

		// Pre-FFN RMSNorm + FFN Gate (W1) + Up (W3) + Activation + W2
		w2Done := false
		if e.useTEAL && !e.Spec.UseGeGLU && cl.w1.PtrColQ != 0 && cl.w3.PtrColQ != 0 {
			if dim <= 4096 && hidden >= 2048 && hidden%256 == 0 && cl.w2.PtrColQ != 0 && !cl.postFFNNorm.Present {
				// 100%-Occupancy Fused TEAL FFN:
				//   1. Vectorized RMSNorm+Compact (zeroes dTEALAux[0..1], rolls W2 RMS EMA!)
				//   2. 256-row Split-K Gate+Up (8 CTAs/SM = 1,280 warps, 128B full cache lines, 0 atomics!)
				//   3. SwiGLU Split-K Reduce + inline register compaction (0 dHB write, 0 CompW2 launch!)
				//   4. 128B-Cacheline W2 + Residual(dX)!
				var w2RMSSlot driver.DevicePtr
				if e.rsparseRank == 0 && e.dLayerRMS != 0 {
					w2RMSSlot = e.dLayerRMS + driver.DevicePtr(l*16+8)
				}
				e.launchRMSNormCompactTEAL(e.dX, cl.ffnNorm.Ptr, dim, eps, tauFFN, e.dTEALAux, w2RMSSlot)
				nTiles := uint32(hidden / 256)
				splitK := uint32(e.Info.MultiProcessorCount*8) / nTiles
				if splitK < 1 {
					splitK = 1
				}
				if splitK > 16 {
					splitK = 16
				}
				e.launchMatVecTEALGateUpSplitK(cl, splitK, w2RMSSlot, 0, tauW2)
				if w2RMSSlot == 0 {
					e.launchCompactTEALParallel(e.dHB, hidden, tauW2)
				}
				e.launchMatVecTEALWithCnt(cl.w2, cudaTensor{}, e.dTEALAux+4, e.dX, true, 24)
				w2Done = true
			} else {
				if dim <= 4096 {
					e.launchRMSNormCompactTEAL(e.dX, cl.ffnNorm.Ptr, dim, eps, tauFFN, 0, 0)
				} else {
					e.launchRMSNorm(e.dX, cl.ffnNorm.Ptr, e.dXB, dim, eps, 1)
					e.launchCompactTEAL(e.dXB, dim, tauFFN)
				}
				e.launchMatVecTEALGateUp(cl)
			}
		} else {
			if cl.anyFFNQuant {
				outF := driver.DevicePtr(0)
				if cl.anyFFNFloat {
					outF = e.dXB
				}
				e.launchRMSNormQuant(e.dX, cl.ffnNorm.Ptr, e.dQ8, outF, dim, eps, 1)
			} else {
				e.launchRMSNorm(e.dX, cl.ffnNorm.Ptr, e.dXB, dim, eps, 1)
			}

			// FFN Gate (W1) + Up (W3) + Activation (fused 1-launch when uniform Q8_0/Q4_K!)
			if cl.canFuseGateUp {
				e.launchGateUpAct(cl)
			} else {
				e.launchMatVec(cl.w1, cudaTensor{}, e.dXB, e.dQ8, e.dHB, 1, false)
				e.launchMatVec(cl.w3, cudaTensor{}, e.dXB, e.dQ8, e.dHB2, 1, false)
				e.launchActivation(e.dHB, e.dHB2, hidden)
			}
		}

		// FFN Down (W2) + optional PostFFNNorm + residual add into dX
		if w2Done {
			// Already executed via parallel-compact Fused TEAL FFN path above.
		} else if e.useTEAL && cl.w2.PtrColQ != 0 && !cl.postFFNNorm.Present {
			e.launchCompactTEAL(e.dHB, hidden, e.tealTauW2)
			e.launchMatVecTEAL(cl.w2, cudaTensor{}, e.dX, true, 24)
		} else {
			if cl.w2.DType.isQuant() {
				e.launchQuantQ8_1(e.dHB, e.dQ8, hidden, 1)
			}
			if cl.postFFNNorm.Present {
				e.launchMatVec(cl.w2, cudaTensor{}, e.dHB, e.dQ8, e.dXB2, 1, false)
				e.launchRMSNorm(e.dXB2, cl.postFFNNorm.Ptr, e.dXB2, dim, eps, 1)
				e.launchAddInplace(e.dX, e.dXB2, dim)
			} else {
				e.launchMatVec(cl.w2, cudaTensor{}, e.dHB, e.dQ8, e.dX, 1, true)
			}
		}
		}
	}

	// 3. Final OutputNorm + LM-Head + optional SoftCap + optional ArgMax
	if withArgMax && e.useTEAL && e.dLMColQ != 0 && e.Spec.FinalSoftCap == 0 && dim <= 4096 {
		e.launchLMHeadTEALArgMax(dim, eps)
		return
	}
	if withArgMax && e.tunePlan.UseFusedW4LMHead && e.lmHead.PtrW4 != 0 && dim <= 4096 && dim%128 == 0 && e.Spec.FinalSoftCap == 0 {
		lmT := e.lmHead
		if e.draftVocabLimit > 0 && e.draftVocabLimit < e.Spec.VocabSize {
			lmT.Rows = e.draftVocabLimit
		}
		if !e.disableMIPS {
			e.launchLMHeadW4ArgMax(lmT, dim, eps, false)
			return
		}
		// Dense W4A8 reference for DisableMIPS parity test (exact same W4G128 dot products!)
		e.launchRMSNormI8(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 1)
		e.launchMatVecI8Slim(lmT, cudaTensor{}, e.dXFP16, e.dXScale, e.dLogits, 1, 3, 1)
		e.launchArgMaxBatchF16(e.dLogits, e.dArgMax, uint32(lmT.Rows), 1)
		return
	}
	if useMIPS {
		e.launchLMHeadMIPS(dim, eps)
		return
	}
	if e.lmHead.DType.isQuant() {
		e.launchRMSNormQuant(e.dX, e.outputNorm.Ptr, e.dQ8, 0, dim, eps, 1)
	} else {
		e.launchRMSNorm(e.dX, e.outputNorm.Ptr, e.dXB, dim, eps, 1)
	}
	e.launchMatVec(e.lmHead, cudaTensor{}, e.dXB, e.dQ8, e.dLogits, 1, false)
	if e.Spec.FinalSoftCap > 0 {
		e.launchSoftCap(e.dLogits, uint32(e.Spec.VocabSize), e.Spec.FinalSoftCap)
	}
	if withArgMax {
		e.launchArgMax(e.dLogits, e.dArgMax, uint32(e.Spec.VocabSize))
	}
}

// enqueuePrefillChunk processes B prompt tokens in parallel on GPU.
func (e *Engine) enqueuePrefillChunk(B int, startPos int, computeLogits bool) {
	uB := uint32(B)
	dim := uint32(e.Spec.Dim)
	qDim := uint32(e.qDim)
	kvDim := uint32(e.kvDim)
	hidden := uint32(e.Spec.HiddenDim)
	nHeads := uint32(e.Spec.NHeads)
	nKV := uint32(e.Spec.NKVHeads)
	hd := uint32(e.Spec.HeadDim)
	rdim := uint32(e.Spec.RotDim)
	maxSeq := uint32(e.maxSeqLen)
	eps := e.Spec.RMSNormEps
	neox := uint32(0)
	if e.Spec.RopeNeoX {
		neox = 1
	}

	e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, uB)

	prefillAttnNormReady := false
	for l := range e.layers {
		cl := &e.layers[l]
		w4Attn := e.useI8Prefill && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0
		w4FFN := e.useI8Prefill && !e.Spec.UseGeGLU && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && cl.w2.PtrW4 != 0
		useI8Attn := (w4Attn && uB >= 2) || (e.useI8Prefill && uB >= 128 && (cl.wq.PtrW4 != 0 || cl.wq.PtrI8 != 0) && (cl.wk.PtrW4 != 0 || cl.wk.PtrI8 != 0) && (cl.wv.PtrW4 != 0 || cl.wv.PtrI8 != 0))
		useI8FFN := (w4FFN && uB >= 2) || (e.useI8Prefill && uB >= 128 && !e.Spec.UseGeGLU && (cl.w1.PtrW4 != 0 || cl.w1.PtrI8 != 0) && (cl.w3.PtrW4 != 0 || cl.w3.PtrI8 != 0) && (cl.w2.PtrW4 != 0 || cl.w2.PtrI8 != 0))

		// Attention Q/K/V projections: unified W4A8 path across B=2..512 (Reg8/16/32 -> QKV64 -> QKV128)!
		if useI8Attn {
			if !prefillAttnNormReady {
				e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			}
			prefillAttnNormReady = false
			if uB <= 64 && w4Attn {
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
				} else if uB > 32 && e.tunePlan.QKV64Mode == 1 && qDim%16 == 0 && kvDim%16 == 0 {
					e.launchMatVecW4A8QKVReg64(cl, e.dXFP16, e.dXScale, uB)
				} else if uB > 32 && e.tunePlan.QKV64Mode == 2 {
					e.launchMatVecI8SlimForceTC(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
					e.launchMatVecI8SlimForceTC(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
					e.launchMatVecI8SlimForceTC(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
				} else if qDim%64 == 0 && kvDim%64 == 0 {
					e.launchMatVecW4A8QKV64(cl, e.dXFP16, e.dXScale, uB)
				} else {
					e.launchMatVecI8Slim(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
					e.launchMatVecI8Slim(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
					e.launchMatVecI8Slim(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
				}
			} else if e.tunePlan.UsePrefillQKV && cl.wq.PtrI8 == 0 && cl.wq.PtrW4 != 0 && cl.wk.PtrW4 != 0 && cl.wv.PtrW4 != 0 && qDim%64 == 0 && kvDim%64 == 0 {
				if e.tunePlan.UsePrefill128 {
					e.launchMatVecW4A8QKV128(cl, e.dXFP16, e.dXScale, uB)
				} else {
					e.launchMatVecW4A8QKV64(cl, e.dXFP16, e.dXScale, uB)
				}
			} else {
				e.launchMatVecI8Cached(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
				e.launchMatVecI8Cached(cl.wk, cl.bk, e.dXFP16, e.dXScale, e.dK, uB, 0, 1)
				e.launchMatVecI8Cached(cl.wv, cl.bv, e.dXFP16, e.dXScale, e.dV, uB, 0, 1)
			}
		} else if e.useI8Prefill && uB >= 128 && (cl.wq.PtrW4 != 0 || cl.wq.PtrI8 != 0) && e.usesTwoStageF16(cl.wk) && e.usesTwoStageF16(cl.wv) {
			prefillAttnNormReady = false
			// Small-M wk/wv (e.g. M=256) run on 32x64 FP16 TC, then wq (M=2048) runs on 130-TOPS INT8 TC!
			e.launchRMSNormF16(e.dX, cl.attnNorm.Ptr, e.dXFP16, dim, eps, uB)
			e.launchMatVec(cl.wk, cl.bk, e.dXB, e.dQ8, e.dK, uB, false)
			e.launchMatVec(cl.wv, cl.bv, e.dXB, e.dQ8, e.dV, uB, false)
			e.launchRMSNormI8(e.dX, cl.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			e.launchMatVecI8Cached(cl.wq, cl.bq, e.dXFP16, e.dXScale, e.dQ, uB, 0, 1)
		} else {
			if uB >= 32 && e.usesTwoStageF16(cl.wq) && e.usesTwoStageF16(cl.wk) && e.usesTwoStageF16(cl.wv) {
				e.launchRMSNormF16(e.dX, cl.attnNorm.Ptr, e.dXFP16, dim, eps, uB)
			} else if uB < 32 && cl.anyAttnQuant {
				outF := driver.DevicePtr(0)
				if cl.anyAttnFloat {
					outF = e.dXB
				}
				e.launchRMSNormQuant(e.dX, cl.attnNorm.Ptr, e.dQ8, outF, dim, eps, uB)
			} else {
				if cl.prefillAttnNeedsQ8 {
					e.launchRMSNormQuant(e.dX, cl.attnNorm.Ptr, e.dQ8, e.dXB, dim, eps, uB)
				} else {
					e.launchRMSNorm(e.dX, cl.attnNorm.Ptr, e.dXB, dim, eps, uB)
				}
				if uB >= 32 {
					e.launchCastF32ToF16(e.dXB, e.dXFP16, uB*dim)
				}
			}
			e.launchMatVec(cl.wq, cl.bq, e.dXB, e.dQ8, e.dQ, uB, false)
			e.launchMatVec(cl.wk, cl.bk, e.dXB, e.dQ8, e.dK, uB, false)
			e.launchMatVec(cl.wv, cl.bv, e.dXB, e.dQ8, e.dV, uB, false)
		}

		cosTab, sinTab := e.dRopeCos, e.dRopeSin
		if cl.isSWA {
			cosTab, sinTab = e.dRopeCosSWA, e.dRopeSinSWA
		}
		ldt := e.layerKVDType[l]
		if ldt == kvcache.DTypeF16 && hd <= 128 && e.questBudgetPages == 0 {
			e.launchFusedQKNormRoPEKVF16(cl, l, cosTab, sinTab, uint32(startPos), nHeads, nKV, hd, rdim, maxSeq, neox, eps, uB)
		} else if ldt == kvcache.DTypeFP8 && hd <= 128 {
			e.launchFusedQKNormRoPEKVFP8(cl, l, cosTab, sinTab, uint32(startPos), false, nHeads, nKV, hd, rdim, maxSeq, neox, eps, uB)
		} else {
			if cl.qNorm.Present {
				e.launchRMSNormHeads(e.dQ, cl.qNorm.Ptr, nHeads, hd, eps, uB)
			}
			if cl.kNorm.Present {
				e.launchRMSNormHeads(e.dK, cl.kNorm.Ptr, nKV, hd, eps, uB)
			}
			e.launchRoPE(e.dQ, e.dK, cosTab, sinTab, 0, uint32(startPos), nHeads, nKV, hd, rdim, neox, uB)
			e.launchKVStore(ldt, e.dK, e.dV, e.dKCache[l], e.dVCache[l], 0, uint32(startPos), kvDim, maxSeq, uB)
		}
		if e.questBudgetPages > 0 {
			e.launchKVUpdateQuest(l, e.dK, 0, uint32(startPos), kvDim, maxSeq, uB)
		}

		prefillFFNNormReady := false
		if (e.useI8Prefill && uB >= 2 && cl.wo.PtrW4 != 0) || (e.useI8Prefill && uB >= 128 && cl.wo.PtrI8 != 0) {
			e.launchAttnPrefill(l, ldt, e.dQ, e.dKCache[l], e.dVCache[l], e.dAttnOut,
				uint32(startPos), nHeads, nKV, hd, maxSeq, cl.slidingWindow, e.Spec.AttnScale, e.Spec.AttnSoftCap, uB, false)
			e.launchQuantF32ToI8(e.dAttnOut, e.dXFP16, e.dXScale, qDim, uB)
			if uB <= 64 && cl.wo.PtrW4 != 0 {
				if cl.postAttnNorm.Present {
					e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dXB2, uB, 0, 1)
					e.launchRMSNorm(e.dXB2, cl.postAttnNorm.Ptr, e.dXB2, dim, eps, uB)
					e.launchAddInplace(e.dX, e.dXB2, uB*dim)
				} else if uB > 8 && uB <= 16 && !e.tunePlan.UseWoReg16 {
					e.launchMatVecI8SlimForceTC(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				} else {
					e.launchMatVecI8Slim(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				}
			} else if cl.postAttnNorm.Present {
				e.launchMatVecI8Cached(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dXB2, uB, 0, 1)
				e.launchRMSNorm(e.dXB2, cl.postAttnNorm.Ptr, e.dXB2, dim, eps, uB)
				e.launchAddInplace(e.dX, e.dXB2, uB*dim)
			} else if e.tunePlan.UsePrefillFusedEpi && !cl.bo.Present && cl.wo.PtrI8 == 0 && cl.wo.PtrW4 != 0 && useI8FFN &&
				uint64(uB)*uint64(dim)*2 <= uint64(MaxPrefillBatch)*uint64(e.Spec.HiddenDim)*4 {
				// 1-pass coalesced FP16 epilogue + tuned Split-K + fused residual-add + RMSNorm + INT8 quant!
				sk := e.tunePlan.WoPrefillSplitK
				if sk < 1 {
					sk = 1
				}
				maxBuf := uint64(MaxPrefillBatch) * uint64(e.Spec.HiddenDim) * 4
				for sk > 1 && uint64(sk)*uint64(uB)*uint64(dim)*2 > maxBuf {
					sk--
				}
				e.launchMatVecI8Cached(cl.wo, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, sk)
				e.launchSplitKAddRMSNormI8(e.dX, e.dHB, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, sk, eps)
				prefillFFNNormReady = true
			} else {
				e.launchMatVecI8Cached(cl.wo, cl.bo, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
			}
		} else {
			attnDirectF16 := uB >= 32 && ldt == kvcache.DTypeF16 && (hd == 64 || hd == 128) && e.usesTwoStageF16(cl.wo)
			if attnDirectF16 {
				e.launchAttnPrefill(l, ldt, e.dQ, e.dKCache[l], e.dVCache[l], e.dXFP16,
					uint32(startPos), nHeads, nKV, hd, maxSeq, cl.slidingWindow, e.Spec.AttnScale, e.Spec.AttnSoftCap, uB, true)
			} else {
				e.launchAttnPrefill(l, ldt, e.dQ, e.dKCache[l], e.dVCache[l], e.dAttnOut,
					uint32(startPos), nHeads, nKV, hd, maxSeq, cl.slidingWindow, e.Spec.AttnScale, e.Spec.AttnSoftCap, uB, false)
				if cl.wo.DType.isQuant() && (uB < 32 || !cl.wo.DType.usesFP16TC()) {
					e.launchQuantQ8_1(e.dAttnOut, e.dQ8, qDim, uB)
				}
				if uB >= 32 && e.usesTwoStageF16(cl.wo) {
					e.launchCastF32ToF16(e.dAttnOut, e.dXFP16, uB*qDim)
				}
			}
			if cl.postAttnNorm.Present {
				e.launchMatVec(cl.wo, cl.bo, e.dAttnOut, e.dQ8, e.dXB2, uB, false)
				e.launchRMSNorm(e.dXB2, cl.postAttnNorm.Ptr, e.dXB2, dim, eps, uB)
				e.launchAddInplace(e.dX, e.dXB2, uB*dim)
			} else {
				e.launchMatVec(cl.wo, cl.bo, e.dAttnOut, e.dQ8, e.dX, uB, true)
			}
		}

		// FFN w1 + w3 + SwiGLU + w2: unified W4A8 path across B=2..512!
		if useI8FFN {
			if !prefillFFNNormReady {
				e.launchRMSNormI8(e.dX, cl.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			}
			if uB <= 64 && w4FFN {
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
				} else if e.tunePlan.GateUp64Mode == 4 && !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
					e.launchMatVecW4A8FlashFFN64(cl, e.dXFP16, e.dXScale, uB)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp64Mode == 3 && !e.Spec.UseGeGLU && hidden <= 16384 && hidden%256 == 0 {
					e.launchMatVecW4A8DualGateUpSwiGLU64(cl, e.dXFP16, e.dXScale, uB)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
					usedDualGU = true
				} else if e.tunePlan.GateUp64Mode == 1 && hidden%64 == 0 {
					e.launchMatVecW4A8GateUp64(cl, e.dXFP16, e.dXScale, uB)
				} else if e.tunePlan.GateUp64Mode == 2 && hidden%16 == 0 {
					e.launchMatVecW4A8GateUpReg64(cl, e.dXFP16, e.dXScale, uB)
				} else {
					e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
					e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
				}
				if !usedDualGU {
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
				}
				if cl.postFFNNorm.Present {
					e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dXB2, uB, 0, 1)
					e.launchRMSNorm(e.dXB2, cl.postFFNNorm.Ptr, e.dXB2, dim, eps, uB)
					e.launchAddInplace(e.dX, e.dXB2, uB*dim)
				} else if uB > 8 && uB <= 16 && !e.tunePlan.UseW2Reg16 {
					e.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				} else {
					e.launchMatVecI8Slim(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				}
			} else {
				if e.tunePlan.UsePrefillFlashFFN && !e.Spec.UseGeGLU && cl.w1.PtrI8 == 0 && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && hidden <= 16384 && hidden%256 == 0 {
					e.launchMatVecW4A8FlashFFN64(cl, e.dXFP16, e.dXScale, uB)
					e.launchHad32QuantF16ToI8(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
				} else {
					if e.tunePlan.UsePrefill128 && e.tunePlan.UsePrefillGateUp128 && cl.w1.PtrI8 == 0 && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && hidden%64 == 0 {
						e.launchMatVecW4A8GateUp128(cl, e.dXFP16, e.dXScale, uB)
					} else if !e.tunePlan.UsePrefill128 && e.tunePlan.UsePrefillGateUp64 && cl.w1.PtrI8 == 0 && cl.w1.PtrW4 != 0 && cl.w3.PtrW4 != 0 && hidden%64 == 0 {
						e.launchMatVecW4A8GateUp64(cl, e.dXFP16, e.dXScale, uB)
					} else {
						e.launchMatVecI8Cached(cl.w1, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 1)
						e.launchMatVecI8Cached(cl.w3, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB2, uB, 3, 1)
					}
					e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
				}
				if cl.postFFNNorm.Present {
					e.launchMatVecI8Cached(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dXB2, uB, 0, 1)
					e.launchRMSNorm(e.dXB2, cl.postFFNNorm.Ptr, e.dXB2, dim, eps, uB)
					e.launchAddInplace(e.dX, e.dXB2, uB*dim)
				} else if e.tunePlan.UsePrefillFusedEpi && cl.w2.PtrI8 == 0 && cl.w2.PtrW4 != 0 && l+1 < len(e.layers) &&
					(e.layers[l+1].wq.PtrW4 != 0 || e.layers[l+1].wq.PtrI8 != 0) &&
					(e.layers[l+1].wk.PtrW4 != 0 || e.layers[l+1].wk.PtrI8 != 0) &&
					(e.layers[l+1].wv.PtrW4 != 0 || e.layers[l+1].wv.PtrI8 != 0) &&
					uint64(uB)*uint64(dim)*2 <= uint64(MaxPrefillBatch)*uint64(e.Spec.HiddenDim)*4 {
					// 1-pass coalesced FP16 epilogue + tuned Split-K + fused residual-add + next layer's RMSNorm + INT8 quant!
					sk := e.tunePlan.W2PrefillSplitK
					if sk < 1 {
						sk = 1
					}
					maxBuf := uint64(MaxPrefillBatch) * uint64(e.Spec.HiddenDim) * 4
					for sk > 1 && uint64(sk)*uint64(uB)*uint64(dim)*2 > maxBuf {
						sk--
					}
					e.launchMatVecI8Cached(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, sk)
					e.launchSplitKAddRMSNormI8(e.dX, e.dHB, e.layers[l+1].attnNorm.Ptr, e.dXFP16, e.dXScale, uB, dim, sk, eps)
					prefillAttnNormReady = true
				} else if func() bool {
					tileB, tileM := uint32(128), uint32(128)
					if cl.w2.PtrI8 == 0 && cl.w2.PtrW4 != 0 {
						tileM = 64
						if !e.tunePlan.UsePrefill128 {
							tileB = 64
						}
					}
					return ((uB+tileB-1)/tileB)*((uint32(cl.w2.Rows)+tileM-1)/tileM) < uint32(e.Info.MultiProcessorCount*2) &&
						cl.w2.Cols >= 4096 && uint64(5)*uint64(uB)*uint64(cl.w2.Rows)*2 <= uint64(MaxPrefillBatch)*uint64(e.Spec.HiddenDim)*4
				}() {
					e.launchMatVecI8Cached(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dHB, uB, 3, 5)
					e.launchSplitKAddF16ToF32(e.dX, e.dHB, uB*dim, 5)
				} else {
					e.launchMatVecI8Cached(cl.w2, cudaTensor{}, e.dXFP16, e.dXScale, e.dX, uB, 1, 1)
				}
			}
		} else {
			if uB >= 32 && e.usesTwoStageF16(cl.w1) && e.usesTwoStageF16(cl.w3) {
				e.launchRMSNormF16(e.dX, cl.ffnNorm.Ptr, e.dXFP16, dim, eps, uB)
			} else if uB < 32 && cl.anyFFNQuant {
				outF := driver.DevicePtr(0)
				if cl.anyFFNFloat {
					outF = e.dXB
				}
				e.launchRMSNormQuant(e.dX, cl.ffnNorm.Ptr, e.dQ8, outF, dim, eps, uB)
			} else {
				if cl.prefillFFNNeedsQ8 {
					e.launchRMSNormQuant(e.dX, cl.ffnNorm.Ptr, e.dQ8, e.dXB, dim, eps, uB)
				} else {
					e.launchRMSNorm(e.dX, cl.ffnNorm.Ptr, e.dXB, dim, eps, uB)
				}
				if uB >= 32 {
					e.launchCastF32ToF16(e.dXB, e.dXFP16, uB*dim)
				}
			}

			// Wave 13-14 Coalesced FP16 FFN: w1 & w3 output coalesced 128-bit FP16 directly to dHB/dHB2 (halving DRAM writes!),
			// followed by FP16-in FP16-out swiglu_f16_io (halving DRAM reads!) -> dXFP16!
			if uB >= 128 && !e.Spec.UseGeGLU && cl.w1.Rows >= 3072 && cl.w1.Rows%8 == 0 && e.usesTwoStageF16(cl.w1) && e.usesTwoStageF16(cl.w3) && e.usesTwoStageF16(cl.w2) {
				e.launchMatVec256F16Out(cl.w1, e.dXFP16, e.dHB, uB)
				e.launchMatVec256F16Out(cl.w3, e.dXFP16, e.dHB2, uB)
				e.launchSwiGLUF16IO(e.dHB, e.dHB2, e.dXFP16, uB*hidden)
			} else {
				e.launchMatVec(cl.w1, cudaTensor{}, e.dXB, e.dQ8, e.dHB, uB, false)
				e.launchMatVec(cl.w3, cudaTensor{}, e.dXB, e.dQ8, e.dHB2, uB, false)

				if uB >= 32 && !e.Spec.UseGeGLU && e.usesTwoStageF16(cl.w2) {
					e.launchSwiGLUF16(e.dHB, e.dHB2, e.dXFP16, uB*hidden)
				} else {
					e.launchActivation(e.dHB, e.dHB2, uB*hidden)
					if cl.w2.DType.isQuant() && (uB < 32 || !cl.w2.DType.usesFP16TC()) {
						e.launchQuantQ8_1(e.dHB, e.dQ8, hidden, uB)
					}
					if uB >= 32 && e.usesTwoStageF16(cl.w2) {
						e.launchCastF32ToF16(e.dHB, e.dXFP16, uB*hidden)
					}
				}
			}
			if cl.postFFNNorm.Present {
				e.launchMatVec(cl.w2, cudaTensor{}, e.dHB, e.dQ8, e.dXB2, uB, false)
				e.launchRMSNorm(e.dXB2, cl.postFFNNorm.Ptr, e.dXB2, dim, eps, uB)
				e.launchAddInplace(e.dX, e.dXB2, uB*dim)
			} else {
				e.launchMatVec(cl.w2, cudaTensor{}, e.dHB, e.dQ8, e.dX, uB, true)
			}
		}
	}

	if computeLogits {
		lastX := e.dX + driver.DevicePtr((B-1)*e.Spec.Dim*4)
		if e.lmHead.DType.isQuant() {
			e.launchRMSNormQuant(lastX, e.outputNorm.Ptr, e.dQ8, 0, dim, eps, 1)
		} else {
			e.launchRMSNorm(lastX, e.outputNorm.Ptr, e.dXB, dim, eps, 1)
		}
		e.launchMatVec(e.lmHead, cudaTensor{}, e.dXB, e.dQ8, e.dLogits, 1, false)
		if e.Spec.FinalSoftCap > 0 {
			e.launchSoftCap(e.dLogits, uint32(e.Spec.VocabSize), e.Spec.FinalSoftCap)
		}
	}
}

// ============================================================================
// Zero-allocation, cgo-safe kernel launchers (scalar driver.KernelArgs)
// ============================================================================

func (e *Engine) setPtr(idx int, p driver.DevicePtr) {
	e.kargs.Vals[idx] = uint64(p)
}

func (e *Engine) setU32(idx int, v uint32) {
	e.kargs.Vals[idx] = uint64(v)
}

func (e *Engine) setU64(idx int, v uint64) {
	e.kargs.Vals[idx] = v
}

func (e *Engine) setF32(idx int, v float32) {
	e.kargs.Vals[idx] = uint64(math.Float32bits(v))
}

func (e *Engine) launch(fn driver.Function, gx, gy, gz, bx, by, bz, nArgs uint32) {
	e.kargs.Count = nArgs
	_ = driver.LaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, e.stream, &e.kargs)
}

func (e *Engine) launchEmbed(t cudaTensor, tokPtr, out driver.DevicePtr, dim uint32, scale float32, B uint32) {
	var fn driver.Function
	switch t.DType {
	case dtF32:
		fn = e.k.embedF32
	case dtF16:
		fn = e.k.embedF16
	case dtBF16:
		fn = e.k.embedBF16
	case dtQ8_0SOA:
		fn = e.k.embedQ8_0SOA
	case dtQ4_0A:
		fn = e.k.embedQ4_0A
	case dtQ5_0A:
		fn = e.k.embedQ5_0A
	case dtQ4_K:
		fn = e.k.embedQ4_K
	case dtQ6_KA:
		fn = e.k.embedQ6_KA
	case dtIQ4NLA:
		fn = e.k.embedIQ4_NLA
	case dtIQ4XS:
		fn = e.k.embedIQ4_XS
	}
	e.setPtr(0, t.Ptr)
	e.setPtr(1, tokPtr)
	e.setPtr(2, out)
	e.setU32(3, dim)
	e.setF32(4, scale)
	e.launch(fn, (dim+255)/256, B, 1, 256, 1, 1, 5)
}

func (e *Engine) usesTwoStageF16(w cudaTensor) bool {
	return (w.DType.usesFP16TC() || w.DType == dtF16) && w.Rows*w.Cols <= e.maxWFP16Elems
}

func (e *Engine) launchRMSNorm(x, w, out driver.DevicePtr, K uint32, eps float32, B uint32) {
	e.setPtr(0, x)
	e.setPtr(1, w)
	e.setPtr(2, out)
	e.setU32(3, K)
	e.setF32(4, eps)
	e.setU32(5, 0)
	e.launch(e.k.rmsNorm, B, 1, 1, 256, 1, 1, 6)
}

func (e *Engine) launchRMSNormF16(x, w, outF16 driver.DevicePtr, K uint32, eps float32, B uint32) {
	e.setPtr(0, x)
	e.setPtr(1, w)
	e.setPtr(2, outF16)
	e.setU32(3, K)
	e.setF32(4, eps)
	e.setU32(5, 0)
	e.launch(e.k.rmsNormF16, B, 1, 1, 256, 1, 1, 6)
}

func (e *Engine) launchRMSNormQuant(x, w, outQ8, outF32 driver.DevicePtr, K uint32, eps float32, B uint32) {
	e.setPtr(0, x)
	e.setPtr(1, w)
	e.setPtr(2, outQ8)
	e.setPtr(3, outF32)
	e.setU32(4, K)
	e.setF32(5, eps)
	e.setU32(6, 0)
	e.launch(e.k.rmsNormQuantQ8_1, B, 1, 1, 256, 1, 1, 7)
}

func (e *Engine) launchQuantQ8_1(x, outQ8 driver.DevicePtr, K uint32, B uint32) {
	e.setPtr(0, x)
	e.setPtr(1, outQ8)
	e.setU32(2, K)
	e.launch(e.k.quantQ8_1, B, 1, 1, 256, 1, 1, 3)
}

func (e *Engine) launchRMSNormHeads(x, w driver.DevicePtr, nHeads, hd uint32, eps float32, B uint32) {
	e.setPtr(0, x)
	e.setPtr(1, w)
	e.setU32(2, nHeads)
	e.setU32(3, hd)
	e.setF32(4, eps)
	e.setU32(5, 0)
	e.launch(e.k.rmsNormHeads, nHeads, B, 1, 32, 1, 1, 6)
}

func (e *Engine) launchCastF32ToF16(in, out driver.DevicePtr, N uint32) {
	e.setPtr(0, in)
	e.setPtr(1, out)
	e.setU32(2, N)
	e.launch(e.k.castF32ToF16, (N+2047)/2048, 1, 1, 256, 1, 1, 3)
}

func (e *Engine) dequantToFP16(w cudaTensor) driver.DevicePtr {
	if w.DType != dtF16 && e.dWFP16 == 0 && e.maxWFP16Elems > 0 {
		e.dWFP16, _ = e.allocVRAM(uint64(e.maxWFP16Elems * 2))
	}
	switch w.DType {
	case dtF16:
		return w.Ptr
	case dtQ8_0SOA:
		e.setPtr(0, w.Ptr)
		e.setPtr(1, e.dWFP16)
		e.setU32(2, uint32(w.Rows))
		e.setU32(3, uint32(w.Cols))
		e.launch(e.k.dequantQ8_0SOA, (uint32(w.Cols)+1023)/1024, uint32(w.Rows), 1, 256, 1, 1, 4)
		return e.dWFP16
	case dtQ4_K:
		e.setPtr(0, w.Ptr)
		e.setPtr(1, e.dWFP16)
		e.setU32(2, uint32(w.Rows))
		e.setU32(3, uint32(w.Cols))
		nSB := uint32(w.Cols) >> 8
		e.launch(e.k.dequantQ4_K, (nSB+3)/4, uint32(w.Rows), 1, 32, 4, 1, 4)
		return e.dWFP16
	case dtQ6_KA:
		e.setPtr(0, w.Ptr)
		e.setPtr(1, e.dWFP16)
		e.setU32(2, uint32(w.Rows))
		e.setU32(3, uint32(w.Cols))
		nSB := uint32(w.Cols) >> 8
		e.launch(e.k.dequantQ6_KA, (nSB+3)/4, uint32(w.Rows), 1, 32, 4, 1, 4)
		return e.dWFP16
	}
	return 0
}

// launchMatVecF16Mode runs the 128x128x32 FP16 Tensor Core GEMM with custom input xF16 & epilogue mode
// (mode=0: FP32 store, mode=1: FP32 residual add, mode=2: fused SwiGLU->FP16 reading FP16 gate from auxPtr, mode=3: direct FP16 store).
func (e *Engine) launchMatVecF16Mode(w cudaTensor, xF16, auxPtr, out driver.DevicePtr, B, outMode uint32) {
	wF16 := e.dequantToFP16(w)
	e.setPtr(0, wF16)
	e.setPtr(1, xF16)
	e.setPtr(2, out)
	e.setPtr(3, auxPtr)
	e.setU32(4, uint32(w.Rows))
	e.setU32(5, uint32(w.Cols))
	e.setU32(6, B)
	e.setU32(7, outMode)
	e.launch(e.k.gemmF16TC, (B+127)/128, (uint32(w.Rows)+127)/128, 1, 256, 1, 1, 8)
}

// launchMatVec256F16Out runs 256x128x32 FP16 TC GEMM with coalesced 128-bit FP16 output (mode=3).
func (e *Engine) launchMatVec256F16Out(w cudaTensor, xF16, outF16 driver.DevicePtr, B uint32) {
	wF16 := e.dequantToFP16(w)
	e.setPtr(0, wF16)
	e.setPtr(1, xF16)
	e.setPtr(2, outF16)
	e.setPtr(3, 0)
	e.setU32(4, uint32(w.Rows))
	e.setU32(5, uint32(w.Cols))
	e.setU32(6, B)
	e.setU32(7, 3)
	e.launch(e.k.gemmF16TC256, (B+127)/128, (uint32(w.Rows)+255)/256, 1, 256, 1, 1, 8)
}

func (e *Engine) launchMatVec(w, bias cudaTensor, xF32, xQ8, out driver.DevicePtr, B uint32, addRes bool) {
	var bPtr driver.DevicePtr
	if bias.Present {
		bPtr = bias.Ptr
	}
	ar := uint32(0)
	if addRes {
		ar = 1
	}

	// Fast Path 0 (Wave 4-10): Two-Stage Streaming Dequant -> Double-Buffered XOR-Swizzled FP16 Tensor Core GEMM!
	// For B >= 32, dequantizing W ONCE to dWFP16 eliminates redundant dequant across B-tiles and removes all ALU stalls from the MMA loop!
	if B >= 32 && w.Rows*w.Cols <= e.maxWFP16Elems {
		if wF16 := e.dequantToFP16(w); wF16 != 0 {
			e.setPtr(0, wF16)
			e.setPtr(1, e.dXFP16)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			if w.Rows <= 512 && B >= 128 && w.Rows%4 == 0 {
				// Wave 15 High-SM-Occupancy 32x64x32 for small-M (wk/wv M=256 -> 64 CTAs saturating all 40 SMs!)
				e.launch(e.k.gemmF16TC32x64, (B+63)/64, (uint32(w.Rows)+31)/32, 1, 128, 1, 1, 8)
			} else if w.Rows <= 512 || B <= 64 {
				e.launch(e.k.gemmF16TC64, (B+63)/64, (uint32(w.Rows)+127)/128, 1, 256, 1, 1, 8)
			} else if B >= 128 && w.Rows >= 4096 && w.Rows%4 == 0 {
				// 256x128x32 CUTLASS flagship tile for large M (w1/w3): 8:1 HMMA:LDSM & 87.4 FLOP/B!
				e.launch(e.k.gemmF16TC256, (B+127)/128, (uint32(w.Rows)+255)/256, 1, 256, 1, 1, 8)
			} else if B >= 128 && w.Rows >= 1024 && w.Rows%8 == 0 && w.Cols >= 4096 && addRes && !bias.Present && out != e.dHB && uint64(5)*uint64(B)*uint64(w.Rows)*2 <= uint64(MaxPrefillBatch)*uint64(e.Spec.HiddenDim)*4 {
				// Wave 14 Non-Atomic FP16 Split-K=5 for deep-K residual-add (w2 2048x11008):
				// 160 CTAs = exact 4.00 waves on 40 SMs writing coalesced 128-bit FP16 slices into free dHB,
				// followed by vectorized FP32 accumulation + residual add into out (ZERO atomic contention!).
				e.setPtr(2, e.dHB)
				e.setU32(7, 3)
				e.launch(e.k.gemmF16TC256, (B+127)/128, (uint32(w.Rows)+255)/256, 5, 256, 1, 1, 8)
				e.launchSplitKAddF16ToF32(out, e.dHB, B*uint32(w.Rows), 5)
			} else if B >= 128 && w.Rows >= 1024 && w.Rows%4 == 0 && w.Cols >= 4096 && addRes && !bias.Present {
				e.launch(e.k.gemmF16TC256, (B+127)/128, (uint32(w.Rows)+255)/256, 5, 256, 1, 1, 8)
			} else {
				e.launch(e.k.gemmF16TC, (B+127)/128, (uint32(w.Rows)+127)/128, 1, 256, 1, 1, 8)
			}
			return
		}
	}

	// Fast Path 1A (Speculative Verification B = 2..31): 4-Warp Split-K 130-TOPS INT8 Tensor Core (mma.m8n8k16.s8)!
	if B > 1 && B < 32 {
		switch w.DType {
		case dtQ8_0SOA:
			e.setPtr(0, w.Ptr)
			e.setPtr(1, xQ8)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			e.launch(e.k.matvecQ8_0SOAB8, (uint32(w.Rows)+7)/8, (B+7)/8, 1, 32, 4, 1, 8)
			return
		case dtQ4_K:
			e.setPtr(0, w.Ptr)
			e.setPtr(1, xQ8)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			e.launch(e.k.matvecQ4_KB8, (uint32(w.Rows)+31)/32, (B+31)/32, 1, 32, 4, 1, 8)
			return
		case dtQ6_KA:
			e.setPtr(0, w.Ptr)
			e.setPtr(1, xQ8)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			e.launch(e.k.matvecQ6_KAB8, (uint32(w.Rows)+31)/32, (B+31)/32, 1, 32, 4, 1, 8)
			return
		}
	}

	// Fast Path 1B: 65-TFLOPS 64x128x32 Fused FP16 Tensor Core GEMM (fallback for large-weight B >= 32)
	if B >= 32 {
		switch w.DType {
		case dtQ8_0SOA:
			e.setPtr(0, w.Ptr)
			e.setPtr(1, xF32)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			e.launch(e.k.gemmQ8_0SOA, (uint32(w.Rows)+63)/64, (B+127)/128, 1, 256, 1, 1, 8)
			return
		case dtQ4_K:
			e.setPtr(0, w.Ptr)
			e.setPtr(1, xF32)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			e.launch(e.k.gemmQ4_K, (uint32(w.Rows)+63)/64, (B+127)/128, 1, 256, 1, 1, 8)
			return
		case dtQ6_KA:
			e.setPtr(0, w.Ptr)
			e.setPtr(1, xF32)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			e.launch(e.k.gemmQ6_KA, (uint32(w.Rows)+63)/64, (B+127)/128, 1, 256, 1, 1, 8)
			return
		}
	}

	// Fast Path 2: Coalesced Decode MatVec!
	var fn driver.Function
	xPtr := xQ8
	rowsPerBlock := uint32(4)
	switch w.DType {
	case dtQ8_0SOA:
		fn = e.k.matvecQ8_0SOA
		rowsPerBlock = 8
	case dtQ4_0A:
		fn = e.k.matvecQ4_0A
	case dtQ5_0A:
		fn = e.k.matvecQ5_0A
	case dtQ4_K:
		fn = e.k.matvecQ4_K
		rowsPerBlock = 4
	case dtQ6_KA:
		fn = e.k.matvecQ6_KA
		rowsPerBlock = 4
	case dtIQ4NLA:
		fn = e.k.matvecIQ4_NLA
	case dtIQ4XS:
		fn = e.k.matvecIQ4_XS
	case dtF16:
		fn = e.k.matvecF16
		xPtr = xF32
	case dtBF16:
		fn = e.k.matvecBF16
		xPtr = xF32
	case dtF32:
		fn = e.k.matvecF32
		xPtr = xF32
	}
	e.setPtr(0, w.Ptr)
	e.setPtr(1, xPtr)
	e.setPtr(2, out)
	e.setPtr(3, bPtr)
	e.setU32(4, uint32(w.Rows))
	e.setU32(5, uint32(w.Cols))
	e.setU32(6, ar)
	e.launch(fn, (uint32(w.Rows)+rowsPerBlock-1)/rowsPerBlock, B, 1, 32, 4, 1, 7)
}

// launchMatVecBatchDecode dispatches multi-stream concurrent decode (B = 1..32) using zero-SMEM
// dp4a 8-token batched kernels for Q4_K / Q6_KA / Q8_0_SOA (zero FP16 weight dequant overhead!).
func (e *Engine) launchMatVecBatchDecode(w, bias cudaTensor, xF32, xQ8, out driver.DevicePtr, B uint32, addRes bool) {
	if B > 1 && B <= MaxBatchDecode {
		var bPtr driver.DevicePtr
		if bias.Present {
			bPtr = bias.Ptr
		}
		ar := uint32(0)
		if addRes {
			ar = 1
		}
		switch w.DType {
		case dtQ8_0SOA:
			e.setPtr(0, w.Ptr)
			e.setPtr(1, xQ8)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			e.launch(e.k.matvecQ8_0SOAB8, (uint32(w.Rows)+7)/8, (B+7)/8, 1, 32, 4, 1, 8)
			return
		case dtQ4_K:
			e.setPtr(0, w.Ptr)
			e.setPtr(1, xQ8)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			e.launch(e.k.matvecQ4_KB8, (uint32(w.Rows)+31)/32, (B+31)/32, 1, 32, 4, 1, 8)
			return
		case dtQ6_KA:
			e.setPtr(0, w.Ptr)
			e.setPtr(1, xQ8)
			e.setPtr(2, out)
			e.setPtr(3, bPtr)
			e.setU32(4, uint32(w.Rows))
			e.setU32(5, uint32(w.Cols))
			e.setU32(6, B)
			e.setU32(7, ar)
			e.launch(e.k.matvecQ6_KAB8, (uint32(w.Rows)+31)/32, (B+31)/32, 1, 32, 4, 1, 8)
			return
		}
	}
	e.launchMatVec(w, bias, xF32, xQ8, out, B, addRes)
}

func (e *Engine) launchFusedQKNormRoPEKVMultiSeq(cl *cudaLayer, layer int, cosTab, sinTab driver.DevicePtr, nHeads, nKV, hd, rdim, seqCap, neox uint32, eps float32, B uint32) {
	e.launchFusedQKNormRoPEKVMultiSeqPaged(cl, layer, cosTab, sinTab, 0, 0, nHeads, nKV, hd, rdim, seqCap, 0, 1, neox, eps, B)
}

func (e *Engine) launchFusedQKNormRoPEKVMultiSeqPaged(cl *cudaLayer, layer int, cosTab, sinTab, blockTable, posArr driver.DevicePtr, nHeads, nKV, hd, rdim, seqCap, maxBlks, groupK, neox uint32, eps float32, B uint32) {
	e.launchFusedQKNormRoPEKVMultiSeqTree(cl, layer, cosTab, sinTab, blockTable, posArr, 0, nHeads, nKV, hd, rdim, seqCap, maxBlks, groupK, neox, eps, B)
}

func (e *Engine) launchFusedQKNormRoPEKVMultiSeqTree(cl *cudaLayer, layer int, cosTab, sinTab, blockTable, posArr, slotArr driver.DevicePtr, nHeads, nKV, hd, rdim, seqCap, maxBlks, groupK, neox uint32, eps float32, B uint32) {
	var qn, kn driver.DevicePtr
	if cl.qNorm.Present {
		qn = cl.qNorm.Ptr
	}
	if cl.kNorm.Present {
		kn = cl.kNorm.Ptr
	}
	if e.layerKVDType[layer] == kvcache.DTypeFP8 {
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
		e.setPtr(12, blockTable)
		e.setPtr(13, posArr)
		e.setPtr(14, slotArr)
		e.setU32(15, nHeads)
		e.setU32(16, nKV)
		e.setU32(17, hd)
		e.setU32(18, rdim)
		e.setU32(19, seqCap)
		e.setU32(20, maxBlks)
		e.setU32(21, groupK)
		e.setU32(22, neox)
		e.setF32(23, eps)
		e.launch(e.k.fusedQKNormRoPEKVMultiSeqFP8, (nHeads+nKV+3)/4, B, 1, 32, 4, 1, 24)
		return
	}
	fn := e.k.fusedQKNormRoPEKVMultiSeq
	if e.layerKVDType[layer] == kvcache.DTypeTurbo4 {
		fn = e.k.fusedQKNormRoPEKVMultiSeqTurbo4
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
	e.setPtr(9, e.dCtrl)
	e.setPtr(10, blockTable)
	e.setPtr(11, posArr)
	e.setPtr(12, slotArr)
	e.setU32(13, nHeads)
	e.setU32(14, nKV)
	e.setU32(15, hd)
	e.setU32(16, rdim)
	e.setU32(17, seqCap)
	e.setU32(18, maxBlks)
	e.setU32(19, groupK)
	e.setU32(20, neox)
	e.setF32(21, eps)
	e.launch(fn, (nHeads+nKV+3)/4, B, 1, 32, 4, 1, 22)
}

func (e *Engine) launchAttnDecodeMultiSeq(layer int, nHeads, nKV, hd, seqCap uint32, attnScale float32, B uint32) {
	e.launchAttnDecodeMultiSeqTree(layer, 0, 0, 0, nHeads, nKV, hd, seqCap, 0, 1, attnScale, B)
}

func (e *Engine) launchAttnDecodeMultiSeqPaged(layer int, blockTable, seqLens driver.DevicePtr, nHeads, nKV, hd, seqCap, maxBlks, groupK uint32, attnScale float32, B uint32) {
	e.launchAttnDecodeMultiSeqTree(layer, blockTable, seqLens, 0, nHeads, nKV, hd, seqCap, maxBlks, groupK, attnScale, B)
}

func (e *Engine) launchAttnDecodeMultiSeqTree(layer int, blockTable, seqLens, treeMask driver.DevicePtr, nHeads, nKV, hd, seqCap, maxBlks, groupK uint32, attnScale float32, B uint32) {
	ldt := e.layerKVDType[layer]
	if ldt == kvcache.DTypeFP8 {
		gqa := nHeads / nKV
		gTiles := (gqa + 3) / 4
		e.setPtr(0, e.dQ)
		e.setPtr(1, e.dKCache[layer])
		e.setPtr(2, e.dVCache[layer])
		e.setPtr(3, e.dKScale[layer])
		e.setPtr(4, e.dVScale[layer])
		e.setPtr(5, e.dAttnOut)
		e.setPtr(6, e.dCtrl)
		e.setPtr(7, blockTable)
		e.setPtr(8, seqLens)
		e.setPtr(9, treeMask)
		e.setU32(10, nHeads)
		e.setU32(11, nKV)
		e.setU32(12, hd)
		e.setU32(13, seqCap)
		e.setU32(14, maxBlks)
		e.setU32(15, groupK)
		e.setU32(16, 0)
		e.setF32(17, attnScale)
		e.launch(e.k.attnDecodeMultiSeqFP8, nKV*gTiles, B, 1, 32, 8, 1, 18)
		return
	}
	// XQA / FlashInfer Tensor-Core GQA Decode & Speculative-Verify (packs groupK*gqa query rows into 16-row MMA tiles!).
	// Split-regime dispatch (Kernel Lab Winner): B<=16 uses Small, B=17..32 uses 32, B>=33 uses 64!
	wantTC := e.tunePlan.UseTCAttnDec
	wantW4 := e.tunePlan.UseW4AttnDec
	if B <= 16 {
		wantTC = e.tunePlan.UseTCAttnDecSmall
		wantW4 = e.tunePlan.UseW4AttnDecSmall
	} else if B > 32 {
		wantTC = e.tunePlan.UseTCAttnDec64
		wantW4 = e.tunePlan.UseW4AttnDec64
	}
	if treeMask == 0 && ldt == kvcache.DTypeF16 && (hd == 64 || hd == 128) {
		bStreams := B
		if groupK > 1 {
			bStreams = B / groupK
		}
		if (groupK > 1 && bStreams*nKV >= uint32(e.Info.MultiProcessorCount)) || (wantTC && bStreams*nKV >= 32) {
			gqa := nHeads / nKV
			mTiles := (groupK*gqa + 15) / 16
			e.setPtr(0, e.dQ)
			e.setPtr(1, e.dKCache[layer])
			e.setPtr(2, e.dVCache[layer])
			e.setPtr(3, e.dAttnOut)
			e.setPtr(4, e.dCtrl)
			e.setPtr(5, blockTable)
			e.setPtr(6, seqLens)
			e.setU32(7, nHeads)
			e.setU32(8, nKV)
			e.setU32(9, hd)
			e.setU32(10, seqCap)
			e.setU32(11, maxBlks)
			e.setU32(12, groupK)
			e.setU32(13, 0)
			e.setF32(14, attnScale)
			e.launch(e.k.attnDecodeMultiSeqF16TC, nKV*mTiles, bStreams, 1, 128, 1, 1, 15)
			return
		}
	}
	// 4-Warp High-Occupancy GQA FlashDecode (9.5KB SMEM + .minnctapersm 2 -> 4-6 CTAs/SM on T4, 8-10 CTAs/SM on L4,
	// 0 idle warps, 2x faster merge, Canonical-Warp bit-exact Tree FlashDecoding across B=1..64!)
	if ldt == kvcache.DTypeF16 && wantW4 {
		gqa := nHeads / nKV
		gTiles := (gqa + 3) / 4
		e.setPtr(0, e.dQ)
		e.setPtr(1, e.dKCache[layer])
		e.setPtr(2, e.dVCache[layer])
		e.setPtr(3, e.dAttnOut)
		e.setPtr(4, e.dCtrl)
		e.setPtr(5, blockTable)
		e.setPtr(6, seqLens)
		e.setPtr(7, treeMask)
		e.setU32(8, nHeads)
		e.setU32(9, nKV)
		e.setU32(10, hd)
		e.setU32(11, seqCap)
		e.setU32(12, maxBlks)
		e.setU32(13, groupK)
		e.setU32(14, 0)
		e.setF32(15, attnScale)
		e.launch(e.k.attnDecodeMultiSeqW4, nKV*gTiles, B, 1, 32, 4, 1, 16)
		return
	}
	fn := e.k.attnDecodeMultiSeq
	if ldt == kvcache.DTypeTurbo4 {
		fn = e.k.attnDecodeMultiSeqTurbo4
	}
	gqa := nHeads / nKV
	gTiles := (gqa + 3) / 4
	e.setPtr(0, e.dQ)
	e.setPtr(1, e.dKCache[layer])
	e.setPtr(2, e.dVCache[layer])
	e.setPtr(3, e.dAttnOut)
	e.setPtr(4, e.dCtrl)
	e.setPtr(5, blockTable)
	e.setPtr(6, seqLens)
	e.setPtr(7, treeMask)
	e.setU32(8, nHeads)
	e.setU32(9, nKV)
	e.setU32(10, hd)
	e.setU32(11, seqCap)
	e.setU32(12, maxBlks)
	e.setU32(13, groupK)
	e.setU32(14, 0) // sharedPrefixLen (0 = isolated/paged; >0 = FlashInfer Cascade shared-prefix reuse)
	e.setF32(15, attnScale)
	e.launch(fn, nKV*gTiles, B, 1, 32, 8, 1, 16)
}

func (e *Engine) launchQKV(cl *cudaLayer) {
	fn := e.k.matvecQKVQ8_0
	if cl.wq.DType == dtQ4_K {
		fn = e.k.matvecQKVQ4_K
	}
	var bq, bk, bv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	totDim := uint32(e.qDim + 2*e.kvDim)
	e.setPtr(0, cl.wq.Ptr)
	e.setPtr(1, cl.wk.Ptr)
	e.setPtr(2, cl.wv.Ptr)
	e.setPtr(3, bq)
	e.setPtr(4, bk)
	e.setPtr(5, bv)
	e.setPtr(6, e.dQ8)
	e.setPtr(7, e.dQ)
	e.setPtr(8, e.dK)
	e.setPtr(9, e.dV)
	e.setU32(10, uint32(e.qDim))
	e.setU32(11, uint32(e.kvDim))
	e.setU32(12, uint32(e.Spec.Dim))
	e.launch(fn, (totDim+3)/4, 1, 1, 32, 4, 1, 13)
}

func (e *Engine) launchQK(cl *cudaLayer) {
	fn := e.k.matvecQKVQ8_0
	if cl.wq.DType == dtQ4_K {
		fn = e.k.matvecQKVQ4_K
	}
	var bq, bk driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	qkDim := uint32(e.qDim + e.kvDim)
	e.setPtr(0, cl.wq.Ptr)
	e.setPtr(1, cl.wk.Ptr)
	e.setPtr(2, 0)
	e.setPtr(3, bq)
	e.setPtr(4, bk)
	e.setPtr(5, 0)
	e.setPtr(6, e.dQ8)
	e.setPtr(7, e.dQ)
	e.setPtr(8, e.dK)
	e.setPtr(9, 0)
	e.setU32(10, uint32(e.qDim))
	e.setU32(11, uint32(e.kvDim))
	e.setU32(12, uint32(e.Spec.Dim))
	e.launch(fn, qkDim/4, 1, 1, 32, 4, 1, 13)
}

func (e *Engine) launchGateUpAct(cl *cudaLayer) {
	fn := e.k.matvecGateUpQ8
	if cl.w1.DType == dtQ4_K {
		fn = e.k.matvecGateUpQ4K
	}
	useGe := uint32(0)
	if e.Spec.UseGeGLU {
		useGe = 1
	}
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.Ptr)
	e.setPtr(1, cl.w3.Ptr)
	e.setPtr(2, e.dQ8)
	e.setPtr(3, e.dHB)
	e.setU32(4, hidden)
	e.setU32(5, uint32(e.Spec.Dim))
	e.setU32(6, useGe)
	e.launch(fn, (hidden+3)/4, 1, 1, 32, 4, 1, 7)
}

func (e *Engine) launchRoPE(q, k, cos, sin, posPtr driver.DevicePtr, startPos, nQ, nKV, hd, rdim, neox, B uint32) {
	e.setPtr(0, q)
	e.setPtr(1, k)
	e.setPtr(2, cos)
	e.setPtr(3, sin)
	e.setPtr(4, posPtr)
	e.setU32(5, startPos)
	e.setU32(6, nQ)
	e.setU32(7, nKV)
	e.setU32(8, hd)
	e.setU32(9, rdim)
	e.setU32(10, neox)
	gx := nQ
	if nKV > gx {
		gx = nKV
	}
	e.launch(e.k.rope, gx, B, 1, 64, 1, 1, 11)
}

func (e *Engine) launchKVStore(ldt kvcache.DType, kIn, vIn, kCache, vCache, posPtr driver.DevicePtr, startPos, kvDim, maxSeq, B uint32) {
	e.setPtr(0, kIn)
	e.setPtr(1, vIn)
	e.setPtr(2, kCache)
	e.setPtr(3, vCache)
	e.setPtr(4, posPtr)
	e.setU32(5, startPos)
	e.setU32(6, kvDim)
	e.setU32(7, maxSeq)
	if ldt == kvcache.DTypeTurbo4 {
		e.launch(e.k.kvStoreTurbo4, kvDim/32, B, 1, 32, 1, 1, 8)
	} else if ldt == kvcache.DTypeQ8_0 {
		e.launch(e.k.kvStoreQ8_0, kvDim/32, B, 1, 32, 1, 1, 8)
	} else {
		e.launch(e.k.kvStoreF16, (kvDim+255)/256, B, 1, 256, 1, 1, 8)
	}
}

func (e *Engine) launchKVUpdateQuest(layer int, kIn, posPtr driver.DevicePtr, startPos, kvDim, maxSeq, B uint32) {
	e.setPtr(0, kIn)
	e.setPtr(1, e.dQuestMin[layer])
	e.setPtr(2, e.dQuestMax[layer])
	e.setPtr(3, posPtr)
	e.setU32(4, startPos)
	e.setU32(5, kvDim)
	e.setU32(6, maxSeq)
	e.setU32(7, B)
	e.launch(e.k.kvUpdateQuest, (kvDim+127)/128, 1, 1, 128, 1, 1, 8)
}

func (e *Engine) launchAttnQuestScore(layer int, q, seqLenPtr driver.DevicePtr, nQ, nKV, hd uint32) {
	// Stage 1: 128-CTA page scoring across all SMs (~0.07 ms/layer at 128K!)
	e.setPtr(0, q)
	e.setPtr(1, e.dQuestMin[layer])
	e.setPtr(2, e.dQuestMax[layer])
	e.setPtr(3, seqLenPtr)
	e.setPtr(4, e.dQuestScores)
	e.setPtr(5, e.dQuestActive)
	e.setU32(6, nQ)
	e.setU32(7, nKV)
	e.setU32(8, hd)
	e.setU32(9, uint32(e.questMaxPages))
	e.setU32(10, uint32(e.questBudgetPages))
	e.launch(e.k.attnQuestScore, nKV, 16, 1, 32, 8, 1, 11)

	// Stage 2: L2-hot SMEM Top-K page extraction (~0.02 ms/layer!)
	e.setPtr(0, seqLenPtr)
	e.setPtr(1, e.dQuestScores)
	e.setPtr(2, e.dQuestPages)
	e.setU32(3, uint32(e.questMaxPages))
	e.setU32(4, uint32(e.questBudgetPages))
	e.launch(e.k.attnQuestTopK, nKV, 1, 1, 32, 8, 1, 5)
}

func (e *Engine) launchAttnDecode(layer int, ldt kvcache.DType, q, kCache, vCache, out, seqLenPtr driver.DevicePtr, nQ, nKV, hd, maxSeq, win uint32, scale, softcap float32) {
	e.launchAttnDecodeWithI8(layer, ldt, q, kCache, vCache, out, 0, 0, seqLenPtr, nQ, nKV, hd, maxSeq, win, scale, softcap)
}

func (e *Engine) launchAttnSplitKReduceOut(out, outI8, outScale driver.DevicePtr, nQ, hd, splits uint32) {
	if outI8 != 0 && outScale != 0 && nQ*hd <= 4096 && hd <= 128 && hd%4 == 0 {
		e.setPtr(0, e.dAttnPart)
		e.setPtr(1, outI8)
		e.setPtr(2, outScale)
		e.setU32(3, nQ)
		e.setU32(4, hd)
		e.setU32(5, splits)
		e.launch(e.k.attnSplitKReduceI8, 1, 1, 1, 32, 8, 1, 6)
		return
	}
	e.setPtr(0, e.dAttnPart)
	e.setPtr(1, out)
	e.setU32(2, hd)
	e.setU32(3, splits)
	e.launch(e.k.attnSplitKReduce, nQ, 1, 1, 128, 1, 1, 4)
}

func (e *Engine) launchAttnDecodeWithI8(layer int, ldt kvcache.DType, q, kCache, vCache, out, outI8, outScale, seqLenPtr driver.DevicePtr, nQ, nKV, hd, maxSeq, win uint32, scale, softcap float32) {
	// SM-matched split count: saturates every SM with 3+ CTAs/SM while avoiding 32-split reduce waste at short/mid ctx!
	nSplits := uint32(AttnSplitK)
	if sm := uint32(e.Info.MultiProcessorCount); sm > 0 && nQ > 0 {
		s := (sm*3 + nQ - 1) / nQ
		if s < 4 {
			s = 4
		}
		if s < nSplits {
			nSplits = s
		}
	}
	if ldt == kvcache.DTypeFP8 {
		if gqa := nQ / nKV; gqa >= 2 && hd <= 128 && hd%8 == 0 && softcap == 0 {
			var pageIdx, activeToks driver.DevicePtr
			budgetPages := uint32(0)
			if e.questBudgetPages > 0 {
				e.launchAttnQuestScore(layer, q, seqLenPtr, nQ, nKV, hd)
				pageIdx = e.dQuestPages
				activeToks = e.dQuestActive
				budgetPages = uint32(e.questBudgetPages)
			}
			gTiles := (gqa + 3) / 4
			gqaSplits := uint32(AttnSplitK)
			if sm := uint32(e.Info.MultiProcessorCount); sm > 0 && nKV*gTiles > 0 {
				waves := uint32(3)
				if maxSeq >= 4096 {
					waves = 4
				}
				s := (waves*sm + nKV*gTiles - 1) / (nKV * gTiles)
				if s < 4 {
					s = 4
				}
				if s < gqaSplits {
					gqaSplits = s
				}
			}
			e.setPtr(0, q)
			e.setPtr(1, kCache)
			e.setPtr(2, vCache)
			e.setPtr(3, e.dKScale[layer])
			e.setPtr(4, e.dVScale[layer])
			e.setPtr(5, e.dAttnPart)
			e.setPtr(6, seqLenPtr)
			e.setPtr(7, pageIdx)
			e.setPtr(8, activeToks)
			e.setU32(9, nQ)
			e.setU32(10, nKV)
			e.setU32(11, hd)
			e.setU32(12, maxSeq)
			e.setU32(13, win)
			e.setU32(14, gqaSplits)
			e.setU32(15, budgetPages)
			e.setF32(16, scale)
			fn := e.k.attnDecodeFP8GQASplitK
			if hd == 64 || hd == 128 {
				fn = e.k.attnDecodeFP8GQATCSplitK
			}
			e.launch(fn, nKV*gTiles, gqaSplits, 1, 32, 4, 1, 17)

			e.launchAttnSplitKReduceOut(out, outI8, outScale, nQ, hd, gqaSplits)
			return
		}
		e.setPtr(0, q)
		e.setPtr(1, kCache)
		e.setPtr(2, vCache)
		e.setPtr(3, e.dKScale[layer])
		e.setPtr(4, e.dVScale[layer])
		e.setPtr(5, e.dAttnPart)
		e.setPtr(6, e.dCtrl)
		e.setU32(7, nQ)
		e.setU32(8, nKV)
		e.setU32(9, hd)
		e.setU32(10, maxSeq)
		e.setU32(11, win)
		e.setU32(12, nSplits)
		e.setF32(13, scale)
		e.setF32(14, softcap)
		e.launch(e.k.attnDecodeFP8SplitK, nQ, nSplits, 1, 32, 4, 1, 15)

		e.launchAttnSplitKReduceOut(out, outI8, outScale, nQ, hd, nSplits)
		return
	}
	if ldt == kvcache.DTypeTurbo4 {
		var pageIdx, activeToks driver.DevicePtr
		budgetPages := uint32(0)
		if e.questBudgetPages > 0 {
			e.launchAttnQuestScore(layer, q, seqLenPtr, nQ, nKV, hd)
			pageIdx = e.dQuestPages
			activeToks = e.dQuestActive
			budgetPages = uint32(e.questBudgetPages)
		}
		gqa := nQ / nKV
		gTiles := (gqa + 3) / 4
		e.setPtr(0, q)
		e.setPtr(1, kCache)
		e.setPtr(2, vCache)
		e.setPtr(3, e.dAttnPart)
		e.setPtr(4, seqLenPtr)
		e.setPtr(5, pageIdx)
		e.setPtr(6, activeToks)
		e.setU32(7, nQ)
		e.setU32(8, nKV)
		e.setU32(9, hd)
		e.setU32(10, maxSeq)
		e.setU32(11, win)
		e.setU32(12, AttnSplitK)
		e.setU32(13, budgetPages)
		e.setF32(14, scale)
		e.setF32(15, softcap)
		e.launch(e.k.attnDecodeTurbo4Split, nKV*gTiles, AttnSplitK, 1, 32, 8, 1, 16)

		e.launchAttnSplitKReduceOut(out, outI8, outScale, nQ, hd, AttnSplitK)
		return
	}
	if ldt == kvcache.DTypeQ8_0 {
		e.setPtr(0, q)
		e.setPtr(1, kCache)
		e.setPtr(2, vCache)
		e.setPtr(3, out)
		e.setPtr(4, seqLenPtr)
		e.setU32(5, nQ)
		e.setU32(6, nKV)
		e.setU32(7, hd)
		e.setU32(8, maxSeq)
		e.setU32(9, win)
		e.setF32(10, scale)
		e.setF32(11, softcap)
		e.launch(e.k.attnDecodeQ8_0, nQ, 1, 1, 256, 1, 1, 12)
		return
	}
	// Wave v33 16-Lane Sub-Warp GQA-Grouped Split-K FlashDecoding + Native Quest Sparse Support!
	if gqa := nQ / nKV; gqa >= 2 && hd <= 128 && hd%8 == 0 && softcap == 0 {
		var pageIdx, activeToks driver.DevicePtr
		budgetPages := uint32(0)
		if e.questBudgetPages > 0 {
			e.launchAttnQuestScore(layer, q, seqLenPtr, nQ, nKV, hd)
			pageIdx = e.dQuestPages
			activeToks = e.dQuestActive
			budgetPages = uint32(e.questBudgetPages)
		}
		gTiles := (gqa + 3) / 4
		gqaSplits := uint32(AttnSplitK)
		if sm := uint32(e.Info.MultiProcessorCount); sm > 0 && nKV*gTiles > 0 {
			s := (3*sm + nKV*gTiles - 1) / (nKV * gTiles)
			if s < 4 {
				s = 4
			}
			if s < gqaSplits {
				gqaSplits = s
			}
		}
		e.setPtr(0, q)
		e.setPtr(1, kCache)
		e.setPtr(2, vCache)
		e.setPtr(3, e.dAttnPart)
		e.setPtr(4, seqLenPtr)
		e.setPtr(5, pageIdx)
		e.setPtr(6, activeToks)
		e.setU32(7, nQ)
		e.setU32(8, nKV)
		e.setU32(9, hd)
		e.setU32(10, maxSeq)
		e.setU32(11, win)
		e.setU32(12, gqaSplits)
		e.setU32(13, budgetPages)
		e.setF32(14, scale)
		e.launch(e.k.attnDecodeF16GQASplitK, nKV*gTiles, gqaSplits, 1, 32, 4, 1, 15)

		e.launchAttnSplitKReduceOut(out, outI8, outScale, nQ, hd, gqaSplits)
		return
	}
	// Vectorized v4.b16 Split-K FlashDecoding (saturates all SMs + early V load + 1-ex2 softmax!)
	e.setPtr(0, q)
	e.setPtr(1, kCache)
	e.setPtr(2, vCache)
	e.setPtr(3, e.dAttnPart)
	e.setPtr(4, seqLenPtr)
	e.setU32(5, nQ)
	e.setU32(6, nKV)
	e.setU32(7, hd)
	e.setU32(8, maxSeq)
	e.setU32(9, win)
	e.setU32(10, nSplits)
	e.setF32(11, scale)
	e.setF32(12, softcap)
	e.launch(e.k.attnDecodeF16SplitK, nQ, nSplits, 1, 128, 1, 1, 13)

	e.launchAttnSplitKReduceOut(out, outI8, outScale, nQ, hd, nSplits)
}

func (e *Engine) launchAttnPrefill(layer int, ldt kvcache.DType, q, kCache, vCache, out driver.DevicePtr, startPos, nQ, nKV, hd, maxSeq, win uint32, scale, softcap float32, B uint32, outF16 bool) {
	gqa := uint32(0)
	if nKV > 0 {
		gqa = nQ / nKV
	}
	gqaTCOK := gqa >= 4 && gqa%4 == 0 && (hd == 64 || hd == 128) && B >= 16
	f16Flag := uint32(0)
	if outF16 {
		f16Flag = 1
	}
	if ldt == kvcache.DTypeFP8 {
		if gqaTCOK {
			// Wave v33 GQA-Packed Tensor-Core FlashAttention-2 on OCP FP8 KV Cache (10x-18x faster FP8 prefill!)
			e.setPtr(0, q)
			e.setPtr(1, kCache)
			e.setPtr(2, vCache)
			e.setPtr(3, e.dKScale[layer])
			e.setPtr(4, e.dVScale[layer])
			e.setPtr(5, out)
			e.setU32(6, startPos)
			e.setU32(7, nQ)
			e.setU32(8, nKV)
			e.setU32(9, hd)
			e.setU32(10, maxSeq)
			e.setU32(11, win)
			e.setF32(12, scale)
			e.setF32(13, softcap)
			e.setU32(14, B)
			e.setU32(15, f16Flag)
			e.launch(e.k.attnPrefillFP8GQATC, nKV*(gqa/4), (B+15)/16, 1, 128, 1, 1, 16)
			return
		}
		e.setPtr(0, q)
		e.setPtr(1, kCache)
		e.setPtr(2, vCache)
		e.setPtr(3, e.dKScale[layer])
		e.setPtr(4, e.dVScale[layer])
		e.setPtr(5, out)
		e.setU32(6, startPos)
		e.setU32(7, nQ)
		e.setU32(8, nKV)
		e.setU32(9, hd)
		e.setU32(10, maxSeq)
		e.setU32(11, win)
		e.setF32(12, scale)
		e.setF32(13, softcap)
		e.launch(e.k.attnPrefillFP8, nQ, B, 1, 32, 4, 1, 14)
		return
	}
	e.setPtr(0, q)
	e.setPtr(1, kCache)
	e.setPtr(2, vCache)
	e.setPtr(3, out)
	e.setU32(4, startPos)
	e.setU32(5, nQ)
	e.setU32(6, nKV)
	e.setU32(7, hd)
	e.setU32(8, maxSeq)
	e.setU32(9, win)
	e.setF32(10, scale)
	e.setF32(11, softcap)
	if ldt == kvcache.DTypeTurbo4 {
		if gqaTCOK && !outF16 {
			// Wave v33 GQA-Packed Tensor-Core FlashAttention-2 in FWHT32-rotated TurboQuant-4 space (13x-15x faster!)
			e.setU32(12, B)
			e.setU32(13, 0)
			e.launch(e.k.attnPrefillTurbo4GQATC, nKV*(gqa/4), (B+15)/16, 1, 128, 1, 1, 14)
			return
		}
		e.launch(e.k.attnPrefillTurbo4, nQ, B, 1, 32, 4, 1, 12)
		return
	}
	if ldt == kvcache.DTypeQ8_0 {
		e.launch(e.k.attnPrefillQ8, nQ, B, 1, 128, 1, 1, 12)
		return
	}
	e.setU32(12, B)
	if gqaTCOK && B < 64 {
		// Wave v33 GQA-Packed Tensor-Core FlashAttention-2 F16 for small chunks (16<=B<64 -> zero Br=64 row waste!)
		e.setU32(13, f16Flag)
		e.launch(e.k.attnPrefillF16GQATC, nKV*(gqa/4), (B+15)/16, 1, 128, 1, 1, 14)
		return
	}
	if (hd == 64 || hd == 128) && B >= 16 {
		e.setU32(13, f16Flag)
		e.launch(e.k.attnPrefillF16TC, nQ, (B+63)/64, 1, 128, 1, 1, 14)
		return
	}
	e.launch(e.k.attnPrefillF16, nQ, (B+7)/8, 1, 256, 1, 1, 13)
}

func (e *Engine) launchActivation(gate, up driver.DevicePtr, N uint32) {
	e.setPtr(0, gate)
	e.setPtr(1, up)
	e.setU32(2, N)
	fn := e.k.swiglu
	if e.Spec.UseGeGLU {
		fn = e.k.geglu
	}
	e.launch(fn, (N+255)/256, 1, 1, 256, 1, 1, 3)
}

func (e *Engine) launchSwiGLUF16(gate, up, outF16 driver.DevicePtr, N uint32) {
	e.setPtr(0, gate)
	e.setPtr(1, up)
	e.setPtr(2, outF16)
	e.setU32(3, N)
	e.launch(e.k.swigluF16, (N+1023)/1024, 1, 1, 256, 1, 1, 4)
}

func (e *Engine) launchSwiGLUF16IO(gateF16, upF16, outF16 driver.DevicePtr, N uint32) {
	e.setPtr(0, gateF16)
	e.setPtr(1, upF16)
	e.setPtr(2, outF16)
	e.setU32(3, N)
	e.launch(e.k.swigluF16IO, (N+1023)/1024, 1, 1, 256, 1, 1, 4)
}

func (e *Engine) launchSplitKAddF16ToF32(dstF32, partialsF16 driver.DevicePtr, N, splitK uint32) {
	e.setPtr(0, dstF32)
	e.setPtr(1, partialsF16)
	e.setU32(2, N)
	e.setU32(3, splitK)
	e.launch(e.k.splitKAddF16ToF32, (N+1023)/1024, 1, 1, 256, 1, 1, 4)
}

// --- Native 130-TOPS INT8 Tensor Core Prefill Launchers ---

func (e *Engine) launchRMSNormI8(x, w, outI8, outScale driver.DevicePtr, K uint32, eps float32, B uint32) {
	e.setPtr(0, x)
	e.setPtr(1, w)
	e.setPtr(2, outI8)
	e.setPtr(3, outScale)
	e.setU32(4, K)
	e.setF32(5, eps)
	e.setU32(6, 0)
	e.launch(e.k.rmsNormI8, B, 1, 1, 256, 1, 1, 7)
}

func (e *Engine) launchRMSNormI8B1(x, w, outI8, outScale driver.DevicePtr, K uint32, eps float32) {
	e.setPtr(0, x)
	e.setPtr(1, w)
	e.setPtr(2, outI8)
	e.setPtr(3, outScale)
	e.setU32(4, K)
	e.setF32(5, eps)
	e.setU32(6, 0)
	if K <= 4096 && e.k.rmsNormI8B1 != 0 {
		e.launch(e.k.rmsNormI8B1, 1, 1, 1, 1024, 1, 1, 7)
		return
	}
	e.launch(e.k.rmsNormI8, 1, 1, 1, 256, 1, 1, 7)
}

func (e *Engine) launchSplitKAddRMSNormI8(dX, dPart, normW, outI8, outScale driver.DevicePtr, B, K, splitK uint32, eps float32) {
	e.setPtr(0, dX)
	e.setPtr(1, dPart)
	e.setPtr(2, normW)
	e.setPtr(3, outI8)
	e.setPtr(4, outScale)
	e.setU32(5, B)
	e.setU32(6, K)
	e.setU32(7, splitK)
	e.setF32(8, eps)
	e.setU32(9, 0)
	e.launch(e.k.splitKAddRMSNormI8, B, 1, 1, 256, 1, 1, 10)
}

// optimalSplitKW4 selects the SM-aware Split-K factor for 64x64 W4A8 batched decode (B=33..64)
// so small-M projections (e.g. Wo/W2 M=2560 -> 40 base CTAs) saturate 2 CTAs/SM on L4 (58 SMs -> sk=3 = 120 CTAs)
// and T4 (40 SMs -> sk=2 = 80 CTAs) while guaranteeing dHB fits all FP16 partials.
func (e *Engine) optimalSplitKW4(rows, cols, B uint32) uint32 {
	if cols < 2048 || B == 0 || rows == 0 {
		return 1
	}
	baseCTAs := ((rows + 63) / 64) * ((B + 63) / 64)
	target := uint32(e.Info.MultiProcessorCount * 2)
	if baseCTAs >= target {
		return 1
	}
	sk := (target + baseCTAs - 1) / baseCTAs
	if sk > 4 {
		sk = 4
	}
	maxGroups := cols / 128
	if sk > maxGroups {
		sk = maxGroups
	}
	maxBufBytes := uint64(MaxPrefillBatch) * uint64(e.Spec.HiddenDim) * 4
	for sk > 1 && uint64(sk)*uint64(B)*uint64(rows)*2 > maxBufBytes {
		sk--
	}
	if sk < 1 {
		sk = 1
	}
	return sk
}

func (e *Engine) launchQuantF32ToI8(x, outI8, outScale driver.DevicePtr, K, B uint32) {
	e.setPtr(0, x)
	e.setPtr(1, outI8)
	e.setPtr(2, outScale)
	e.setU32(3, K)
	if B == 1 && K <= 4096 && e.k.quantF32ToI8B1 != 0 {
		e.launch(e.k.quantF32ToI8B1, 1, 1, 1, 1024, 1, 1, 4)
		return
	}
	e.launch(e.k.quantF32ToI8, B, 1, 1, 256, 1, 1, 4)
}

func (e *Engine) launchSwiGLUI8IO(gateF16, upF16, outI8, outScale driver.DevicePtr, K, B uint32) {
	e.setPtr(0, gateF16)
	e.setPtr(1, upF16)
	e.setPtr(2, outI8)
	e.setPtr(3, outScale)
	e.setU32(4, K)
	e.launch(e.k.swigluI8IO, B, 1, 1, 256, 1, 1, 5)
}

func (e *Engine) dequantToI8(w cudaTensor) bool {
	var fn driver.Function
	switch w.DType {
	case dtQ8_0SOA:
		fn = e.k.dequantQ8ToI8
	case dtQ4_K:
		fn = e.k.dequantQ4KToI8
	case dtQ6_KA:
		fn = e.k.dequantQ6KAToI8
	default:
		return false
	}
	e.setPtr(0, w.Ptr)
	e.setPtr(1, e.dWFP16)
	e.setPtr(2, e.dWScale)
	e.setU32(3, uint32(w.Rows))
	e.setU32(4, uint32(w.Cols))
	e.launch(fn, uint32(w.Rows), 1, 1, 128, 1, 1, 5)
	return true
}

func (e *Engine) launchMatVecI8Cached(w, bias cudaTensor, xI8, xScale, out driver.DevicePtr, B, mode, splitK uint32) {
	e.launchMatVecI8CachedTile(w, bias, xI8, xScale, out, B, mode, splitK, e.tunePlan.UsePrefill128)
}

func (e *Engine) launchMatVecI8CachedTile(w, bias cudaTensor, xI8, xScale, out driver.DevicePtr, B, mode, splitK uint32, use128 bool) {
	if w.PtrI8 == 0 && w.PtrW4 != 0 {
		var bPtr driver.DevicePtr
		if bias.Present {
			bPtr = bias.Ptr
		}
		e.setPtr(0, w.PtrW4)
		e.setPtr(1, xI8)
		e.setPtr(2, w.ScaleW4)
		e.setPtr(3, xScale)
		e.setPtr(4, out)
		e.setPtr(5, bPtr)
		e.setU32(6, uint32(w.Rows))
		e.setU32(7, uint32(w.Cols))
		e.setU32(8, B)
		e.setU32(9, mode)
		if use128 && B >= 65 {
			fn := e.k.gemmW4A8TC128
			if mode == 3 {
				fn = e.k.gemmW4A8TC128F16
			}
			e.launch(fn, (B+127)/128, (uint32(w.Rows)+63)/64, splitK, 256, 1, 1, 10)
			return
		}
		fn := e.k.gemmW4A8TC64
		if mode == 3 {
			fn = e.k.gemmW4A8TC64F16
		}
		e.launch(fn, (B+63)/64, (uint32(w.Rows)+63)/64, splitK, 256, 1, 1, 10)
		return
	}
	var bPtr driver.DevicePtr
	if bias.Present {
		bPtr = bias.Ptr
	}
	e.setPtr(0, w.PtrI8)
	e.setPtr(1, xI8)
	e.setPtr(2, w.ScaleI8)
	e.setPtr(3, xScale)
	e.setPtr(4, out)
	e.setPtr(5, bPtr)
	e.setU32(6, uint32(w.Rows))
	e.setU32(7, uint32(w.Cols))
	e.setU32(8, B)
	e.setU32(9, mode)
	e.launch(e.k.gemmI8TC, (B+127)/128, (uint32(w.Rows)+127)/128, splitK, 256, 1, 1, 10)
}

func (e *Engine) launchMatVecW4A8QKV16(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	var bq, bk, bv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	totDim := uint32(e.qDim + 2*e.kvDim)
	e.setPtr(0, cl.wq.PtrW4)
	e.setPtr(1, cl.wk.PtrW4)
	e.setPtr(2, cl.wv.PtrW4)
	e.setPtr(3, cl.wq.ScaleW4)
	e.setPtr(4, cl.wk.ScaleW4)
	e.setPtr(5, cl.wv.ScaleW4)
	e.setPtr(6, bq)
	e.setPtr(7, bk)
	e.setPtr(8, bv)
	e.setPtr(9, xI8)
	e.setPtr(10, xScale)
	e.setPtr(11, e.dQ)
	e.setPtr(12, e.dK)
	e.setPtr(13, e.dV)
	e.setU32(14, uint32(e.qDim))
	e.setU32(15, uint32(e.kvDim))
	e.setU32(16, uint32(e.Spec.Dim))
	e.setU32(17, B)
	e.launch(e.k.gemmW4A8QKV16, (B+15)/16, totDim/64, 1, 128, 1, 1, 18)
}

func (e *Engine) launchMatVecW4A8GateUp16(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setPtr(7, e.dHB2)
	e.setU32(8, hidden)
	e.setU32(9, uint32(e.Spec.Dim))
	e.setU32(10, B)
	e.launch(e.k.gemmW4A8GateUp16, (B+15)/16, (2*hidden)/64, 1, 128, 1, 1, 11)
}

func (e *Engine) launchMatVecW4A8QKVReg8(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	var bq, bk, bv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	totDim := uint32(e.qDim + 2*e.kvDim)
	e.setPtr(0, cl.wq.PtrW4)
	e.setPtr(1, cl.wk.PtrW4)
	e.setPtr(2, cl.wv.PtrW4)
	e.setPtr(3, cl.wq.ScaleW4)
	e.setPtr(4, cl.wk.ScaleW4)
	e.setPtr(5, cl.wv.ScaleW4)
	e.setPtr(6, bq)
	e.setPtr(7, bk)
	e.setPtr(8, bv)
	e.setPtr(9, xI8)
	e.setPtr(10, xScale)
	e.setPtr(11, e.dQ)
	e.setPtr(12, e.dK)
	e.setPtr(13, e.dV)
	e.setU32(14, uint32(e.qDim))
	e.setU32(15, uint32(e.kvDim))
	e.setU32(16, uint32(e.Spec.Dim))
	e.setU32(17, B)
	e.launch(e.k.gemmW4A8QKVReg8, 1, totDim/16, 1, 128, 1, 1, 18)
}

func (e *Engine) launchMatVecW4A8GateUpReg8(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setPtr(7, e.dHB2)
	e.setU32(8, hidden)
	e.setU32(9, uint32(e.Spec.Dim))
	e.setU32(10, B)
	e.launch(e.k.gemmW4A8GateUpReg8, 1, (2*hidden)/16, 1, 128, 1, 1, 11)
}

func (e *Engine) launchMatVecW4A8DualGateUpSwiGLU8(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setU32(7, hidden)
	e.setU32(8, uint32(e.Spec.Dim))
	e.setU32(9, B)
	e.launch(e.k.gemmW4A8DualGU8, 1, (hidden+15)/16, 1, 128, 1, 1, 10)
}

func (e *Engine) launchMatVecW4A8DualGateUpSwiGLU16(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setU32(7, hidden)
	e.setU32(8, uint32(e.Spec.Dim))
	e.setU32(9, B)
	e.launch(e.k.gemmW4A8DualGU16, 1, (hidden+15)/16, 1, 128, 1, 1, 10)
}

func (e *Engine) launchMatVecW4A8DualGateUpSwiGLU32(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setU32(7, hidden)
	e.setU32(8, uint32(e.Spec.Dim))
	e.setU32(9, B)
	e.launch(e.k.gemmW4A8DualGU32, 1, (hidden+15)/16, 1, 128, 1, 1, 10)
}

func (e *Engine) launchMatVecW4A8DualGateUpSwiGLU64(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setU32(7, hidden)
	e.setU32(8, uint32(e.Spec.Dim))
	e.setU32(9, B)
	e.launch(e.k.gemmW4A8DualGU64, 1, (hidden+15)/16, 1, 128, 1, 1, 10)
}

func (e *Engine) launchMatVecW4A8B1DualGU(cl *cudaLayer, xI8, xScale driver.DevicePtr) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setU32(7, hidden)
	e.setU32(8, uint32(e.Spec.Dim))
	e.launch(e.k.matvecW4A8DualGU, (hidden+7)/8, 1, 1, 32, 8, 1, 9)
}

func (e *Engine) launchMatVecW4A8B1(w, bias cudaTensor, xI8, xScale, out driver.DevicePtr, mode uint32) {
	var bPtr driver.DevicePtr
	if bias.Present {
		bPtr = bias.Ptr
	}
	e.setPtr(0, w.PtrW4)
	e.setPtr(1, xI8)
	e.setPtr(2, w.ScaleW4)
	e.setPtr(3, xScale)
	e.setPtr(4, out)
	e.setPtr(5, bPtr)
	e.setU32(6, uint32(w.Rows))
	e.setU32(7, uint32(w.Cols))
	e.setU32(8, mode)
	e.launch(e.k.matvecW4A8, (uint32(w.Rows)+3)/4, 1, 1, 32, 4, 1, 9)
}

func (e *Engine) launchMatVecW4A8B1QKV(cl *cudaLayer, xI8, xScale driver.DevicePtr) {
	var bq, bk, bv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	totDim := uint32(e.qDim + 2*e.kvDim)
	e.setPtr(0, cl.wq.PtrW4)
	e.setPtr(1, cl.wk.PtrW4)
	e.setPtr(2, cl.wv.PtrW4)
	e.setPtr(3, cl.wq.ScaleW4)
	e.setPtr(4, cl.wk.ScaleW4)
	e.setPtr(5, cl.wv.ScaleW4)
	e.setPtr(6, bq)
	e.setPtr(7, bk)
	e.setPtr(8, bv)
	e.setPtr(9, xI8)
	e.setPtr(10, xScale)
	e.setPtr(11, e.dQ)
	e.setPtr(12, e.dK)
	e.setPtr(13, e.dV)
	e.setU32(14, uint32(e.qDim))
	e.setU32(15, uint32(e.kvDim))
	e.setU32(16, uint32(e.Spec.Dim))
	e.launch(e.k.matvecW4A8QKV, (totDim+3)/4, 1, 1, 32, 4, 1, 17)
}

func (e *Engine) launchHad32QuantF16ToI8(inF16, outI8, outScale driver.DevicePtr, K, B uint32) {
	e.setPtr(0, inF16)
	e.setPtr(1, outI8)
	e.setPtr(2, outScale)
	e.setU32(3, K)
	if B == 1 && K <= 16384 && e.k.had32QuantF16ToI8B1 != 0 {
		e.launch(e.k.had32QuantF16ToI8B1, 1, 1, 1, 1024, 1, 1, 4)
		return
	}
	e.launch(e.k.had32QuantF16ToI8, B, 1, 1, 512, 1, 1, 4)
}

func (e *Engine) launchMatVecW4A8QKVReg16(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	var bq, bk, bv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	totDim := uint32(e.qDim + 2*e.kvDim)
	e.setPtr(0, cl.wq.PtrW4)
	e.setPtr(1, cl.wk.PtrW4)
	e.setPtr(2, cl.wv.PtrW4)
	e.setPtr(3, cl.wq.ScaleW4)
	e.setPtr(4, cl.wk.ScaleW4)
	e.setPtr(5, cl.wv.ScaleW4)
	e.setPtr(6, bq)
	e.setPtr(7, bk)
	e.setPtr(8, bv)
	e.setPtr(9, xI8)
	e.setPtr(10, xScale)
	e.setPtr(11, e.dQ)
	e.setPtr(12, e.dK)
	e.setPtr(13, e.dV)
	e.setU32(14, uint32(e.qDim))
	e.setU32(15, uint32(e.kvDim))
	e.setU32(16, uint32(e.Spec.Dim))
	e.setU32(17, B)
	e.launch(e.k.gemmW4A8QKVReg16, 1, totDim/16, 1, 128, 1, 1, 18)
}

func (e *Engine) launchMatVecW4A8GateUpReg16(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setPtr(7, e.dHB2)
	e.setU32(8, hidden)
	e.setU32(9, uint32(e.Spec.Dim))
	e.setU32(10, B)
	e.launch(e.k.gemmW4A8GateUpReg16, 1, (2*hidden)/16, 1, 128, 1, 1, 11)
}

func (e *Engine) launchMatVecW4A8QKVReg32(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	var bq, bk, bv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	totDim := uint32(e.qDim + 2*e.kvDim)
	e.setPtr(0, cl.wq.PtrW4)
	e.setPtr(1, cl.wk.PtrW4)
	e.setPtr(2, cl.wv.PtrW4)
	e.setPtr(3, cl.wq.ScaleW4)
	e.setPtr(4, cl.wk.ScaleW4)
	e.setPtr(5, cl.wv.ScaleW4)
	e.setPtr(6, bq)
	e.setPtr(7, bk)
	e.setPtr(8, bv)
	e.setPtr(9, xI8)
	e.setPtr(10, xScale)
	e.setPtr(11, e.dQ)
	e.setPtr(12, e.dK)
	e.setPtr(13, e.dV)
	e.setU32(14, uint32(e.qDim))
	e.setU32(15, uint32(e.kvDim))
	e.setU32(16, uint32(e.Spec.Dim))
	e.setU32(17, B)
	e.launch(e.k.gemmW4A8QKVReg32, 1, totDim/16, 1, 256, 1, 1, 18)
}

func (e *Engine) launchMatVecW4A8GateUpReg32(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setPtr(7, e.dHB2)
	e.setU32(8, hidden)
	e.setU32(9, uint32(e.Spec.Dim))
	e.setU32(10, B)
	e.launch(e.k.gemmW4A8GateUpReg32, 1, (2*hidden)/16, 1, 256, 1, 1, 11)
}

func (e *Engine) launchMatVecW4A8QKVReg64(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	var bq, bk, bv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	totDim := uint32(e.qDim + 2*e.kvDim)
	e.setPtr(0, cl.wq.PtrW4)
	e.setPtr(1, cl.wk.PtrW4)
	e.setPtr(2, cl.wv.PtrW4)
	e.setPtr(3, cl.wq.ScaleW4)
	e.setPtr(4, cl.wk.ScaleW4)
	e.setPtr(5, cl.wv.ScaleW4)
	e.setPtr(6, bq)
	e.setPtr(7, bk)
	e.setPtr(8, bv)
	e.setPtr(9, xI8)
	e.setPtr(10, xScale)
	e.setPtr(11, e.dQ)
	e.setPtr(12, e.dK)
	e.setPtr(13, e.dV)
	e.setU32(14, uint32(e.qDim))
	e.setU32(15, uint32(e.kvDim))
	e.setU32(16, uint32(e.Spec.Dim))
	e.setU32(17, B)
	e.launch(e.k.gemmW4A8QKVReg64, 1, totDim/16, 1, 256, 1, 1, 18)
}

func (e *Engine) launchMatVecW4A8GateUpReg64(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setPtr(7, e.dHB2)
	e.setU32(8, hidden)
	e.setU32(9, uint32(e.Spec.Dim))
	e.setU32(10, B)
	e.launch(e.k.gemmW4A8GateUpReg64, 1, (2*hidden)/16, 1, 256, 1, 1, 11)
}

func (e *Engine) launchMatVecW4A8QKV128(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	var bq, bk, bv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	totDim := uint32(e.qDim + 2*e.kvDim)
	e.setPtr(0, cl.wq.PtrW4)
	e.setPtr(1, cl.wk.PtrW4)
	e.setPtr(2, cl.wv.PtrW4)
	e.setPtr(3, cl.wq.ScaleW4)
	e.setPtr(4, cl.wk.ScaleW4)
	e.setPtr(5, cl.wv.ScaleW4)
	e.setPtr(6, bq)
	e.setPtr(7, bk)
	e.setPtr(8, bv)
	e.setPtr(9, xI8)
	e.setPtr(10, xScale)
	e.setPtr(11, e.dQ)
	e.setPtr(12, e.dK)
	e.setPtr(13, e.dV)
	e.setU32(14, uint32(e.qDim))
	e.setU32(15, uint32(e.kvDim))
	e.setU32(16, uint32(e.Spec.Dim))
	e.setU32(17, B)
	e.launch(e.k.gemmW4A8QKV128, (B+127)/128, totDim/64, 1, 256, 1, 1, 18)
}

func (e *Engine) launchMatVecW4A8GateUp128(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setPtr(7, e.dHB2)
	e.setU32(8, hidden)
	e.setU32(9, uint32(e.Spec.Dim))
	e.setU32(10, B)
	e.launch(e.k.gemmW4A8GateUp128, (B+127)/128, (2*hidden)/64, 1, 256, 1, 1, 11)
}

func (e *Engine) launchMatVecW4A8QKV64(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	var bq, bk, bv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	totDim := uint32(e.qDim + 2*e.kvDim)
	e.setPtr(0, cl.wq.PtrW4)
	e.setPtr(1, cl.wk.PtrW4)
	e.setPtr(2, cl.wv.PtrW4)
	e.setPtr(3, cl.wq.ScaleW4)
	e.setPtr(4, cl.wk.ScaleW4)
	e.setPtr(5, cl.wv.ScaleW4)
	e.setPtr(6, bq)
	e.setPtr(7, bk)
	e.setPtr(8, bv)
	e.setPtr(9, xI8)
	e.setPtr(10, xScale)
	e.setPtr(11, e.dQ)
	e.setPtr(12, e.dK)
	e.setPtr(13, e.dV)
	e.setU32(14, uint32(e.qDim))
	e.setU32(15, uint32(e.kvDim))
	e.setU32(16, uint32(e.Spec.Dim))
	e.setU32(17, B)
	e.launch(e.k.gemmW4A8QKV64, (B+63)/64, totDim/64, 1, 256, 1, 1, 18)
}

func (e *Engine) launchMatVecW4A8GateUp64(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setPtr(7, e.dHB2)
	e.setU32(8, hidden)
	e.setU32(9, uint32(e.Spec.Dim))
	e.setU32(10, B)
	e.launch(e.k.gemmW4A8GateUp64, (B+63)/64, (2*hidden)/64, 1, 256, 1, 1, 11)
}

func (e *Engine) launchMatVecW4A8FlashFFN64(cl *cudaLayer, xI8, xScale driver.DevicePtr, B uint32) {
	hidden := uint32(e.Spec.HiddenDim)
	e.setPtr(0, cl.w1.PtrW4)
	e.setPtr(1, cl.w3.PtrW4)
	e.setPtr(2, cl.w1.ScaleW4)
	e.setPtr(3, cl.w3.ScaleW4)
	e.setPtr(4, xI8)
	e.setPtr(5, xScale)
	e.setPtr(6, e.dHB)
	e.setU32(7, hidden)
	e.setU32(8, uint32(e.Spec.Dim))
	e.setU32(9, B)
	e.launch(e.k.gemmW4A8FlashFFN64, (B+63)/64, (hidden+63)/64, 1, 256, 1, 1, 10)
}

// launchMatVecI8SlimForceTC forces the SMEM Tensor Core W4A8 kernels (bypassing Reg8/16/32)
// for empirical autotuning and tuned Split-K execution.
func (e *Engine) launchMatVecI8SlimForceTC(w, bias cudaTensor, xI8, xScale, out driver.DevicePtr, B, mode, splitK uint32) {
	if w.PtrW4 == 0 {
		e.launchMatVecI8Slim(w, bias, xI8, xScale, out, B, mode, splitK)
		return
	}
	var bPtr driver.DevicePtr
	if bias.Present {
		bPtr = bias.Ptr
	}
	e.setPtr(0, w.PtrW4)
	e.setPtr(1, xI8)
	e.setPtr(2, w.ScaleW4)
	e.setPtr(3, xScale)
	e.setPtr(4, out)
	e.setPtr(5, bPtr)
	e.setU32(6, uint32(w.Rows))
	e.setU32(7, uint32(w.Cols))
	e.setU32(8, B)
	e.setU32(9, mode)
	if B <= 16 {
		e.launch(e.k.gemmW4A8TC16, (B+15)/16, (uint32(w.Rows)+63)/64, splitK, 128, 1, 1, 10)
	} else if B <= 32 {
		e.launch(e.k.gemmW4A8TC, (B+31)/32, (uint32(w.Rows)+63)/64, splitK, 128, 1, 1, 10)
	} else if mode == 3 && splitK == 1 && B <= 64 && w.Rows >= 32768 && w.Rows%8 == 0 && e.k.gemmW4A8TC128x64F16 != 0 {
		e.launch(e.k.gemmW4A8TC128x64F16, (B+63)/64, (uint32(w.Rows)+127)/128, 1, 512, 1, 1, 10)
	} else if mode == 3 {
		e.launch(e.k.gemmW4A8TC64F16, (B+63)/64, (uint32(w.Rows)+63)/64, splitK, 256, 1, 1, 10)
	} else {
		e.launch(e.k.gemmW4A8TC64, (B+63)/64, (uint32(w.Rows)+63)/64, splitK, 256, 1, 1, 10)
	}
}

func (e *Engine) launchMatVecI8Slim(w, bias cudaTensor, xI8, xScale, out driver.DevicePtr, B, mode, splitK uint32) {
	// Marlin-style W4A8 (4.125 bpw -> 130-TOPS INT8 TC): HALF the DRAM bytes of W8 across B=2..64!
	if w.PtrW4 != 0 {
		var bPtr driver.DevicePtr
		if bias.Present {
			bPtr = bias.Ptr
		}
		e.setPtr(0, w.PtrW4)
		e.setPtr(1, xI8)
		e.setPtr(2, w.ScaleW4)
		e.setPtr(3, xScale)
		e.setPtr(4, out)
		e.setPtr(5, bPtr)
		e.setU32(6, uint32(w.Rows))
		e.setU32(7, uint32(w.Cols))
		e.setU32(8, B)
		e.setU32(9, mode)
		if B <= 8 && splitK == 1 {
			e.launch(e.k.gemmW4A8Reg8, 1, (uint32(w.Rows)+15)/16, 1, 128, 1, 1, 10)
		} else if B <= 16 && splitK == 1 {
			e.launch(e.k.gemmW4A8Reg16, 1, (uint32(w.Rows)+15)/16, 1, 128, 1, 1, 10)
		} else if B <= 16 {
			e.launch(e.k.gemmW4A8TC16, (B+15)/16, (uint32(w.Rows)+63)/64, splitK, 128, 1, 1, 10)
		} else if B <= 32 && splitK == 1 && w.Rows <= 1048560 {
			e.launch(e.k.gemmW4A8Reg32, 1, (uint32(w.Rows)+15)/16, 1, 128, 1, 1, 10)
		} else if B <= 32 {
			e.launch(e.k.gemmW4A8TC, (B+31)/32, (uint32(w.Rows)+63)/64, splitK, 128, 1, 1, 10)
		} else if mode == 3 && splitK == 1 && B <= 64 && w.Rows >= 32768 && w.Rows%8 == 0 && e.k.gemmW4A8TC128x64F16 != 0 {
			e.launch(e.k.gemmW4A8TC128x64F16, (B+63)/64, (uint32(w.Rows)+127)/128, 1, 512, 1, 1, 10)
		} else if mode == 3 {
			e.launch(e.k.gemmW4A8TC64F16, (B+63)/64, (uint32(w.Rows)+63)/64, splitK, 256, 1, 1, 10)
		} else {
			e.launch(e.k.gemmW4A8TC64, (B+63)/64, (uint32(w.Rows)+63)/64, splitK, 256, 1, 1, 10)
		}
		return
	}
	// At B >= 64, 128x128 reads W8 weights ONCE across all 64 tokens!
	if B >= 64 {
		e.launchMatVecI8Cached(w, bias, xI8, xScale, out, B, mode, splitK)
		return
	}
	var bPtr driver.DevicePtr
	if bias.Present {
		bPtr = bias.Ptr
	}
	e.setPtr(0, w.PtrI8)
	e.setPtr(1, xI8)
	e.setPtr(2, w.ScaleI8)
	e.setPtr(3, xScale)
	e.setPtr(4, out)
	e.setPtr(5, bPtr)
	e.setU32(6, uint32(w.Rows))
	e.setU32(7, uint32(w.Cols))
	e.setU32(8, B)
	e.setU32(9, mode)
	e.launch(e.k.gemmI8TC32, (B+31)/32, (uint32(w.Rows)+63)/64, splitK, 128, 1, 1, 10)
}

func (e *Engine) launchMatVecI8(w, bias cudaTensor, xI8, xScale, out driver.DevicePtr, B, mode, splitK uint32) {
	if !e.dequantToI8(w) {
		return
	}
	var bPtr driver.DevicePtr
	if bias.Present {
		bPtr = bias.Ptr
	}
	e.setPtr(0, e.dWFP16)
	e.setPtr(1, xI8)
	e.setPtr(2, e.dWScale)
	e.setPtr(3, xScale)
	e.setPtr(4, out)
	e.setPtr(5, bPtr)
	e.setU32(6, uint32(w.Rows))
	e.setU32(7, uint32(w.Cols))
	e.setU32(8, B)
	e.setU32(9, mode)
	e.launch(e.k.gemmI8TC, (B+127)/128, (uint32(w.Rows)+127)/128, splitK, 256, 1, 1, 10)
}

func (e *Engine) launchAddInplace(dst, src driver.DevicePtr, N uint32) {
	e.setPtr(0, dst)
	e.setPtr(1, src)
	e.setU32(2, N)
	e.launch(e.k.addInplace, (N+255)/256, 1, 1, 256, 1, 1, 3)
}

func (e *Engine) launchSoftCap(x driver.DevicePtr, N uint32, capVal float32) {
	e.setPtr(0, x)
	e.setU32(1, N)
	e.setF32(2, capVal)
	e.launch(e.k.softcap, (N+255)/256, 1, 1, 256, 1, 1, 3)
}

func (e *Engine) launchArgMax(logits, outIdx driver.DevicePtr, N uint32) {
	e.launchArgMaxBatch(logits, outIdx, N, 1)
}

func (e *Engine) launchArgMaxBatch(logits, outIdx driver.DevicePtr, N, B uint32) {
	e.setPtr(0, logits)
	e.setPtr(1, outIdx)
	e.setU32(2, N)
	e.launch(e.k.argmax, 1, B, 1, 256, 1, 1, 3)
}

func (e *Engine) launchArgMaxBatchF16(logitsF16, outIdx driver.DevicePtr, N, B uint32) {
	e.setPtr(0, logitsF16)
	e.setPtr(1, outIdx)
	e.setU32(2, N)
	e.launch(e.k.argmaxF16, 1, B, 1, 256, 1, 1, 3)
}

func (e *Engine) launchArgMaxTop2Batch(logits, outTop2 driver.DevicePtr, N, B uint32) {
	e.setPtr(0, logits)
	e.setPtr(1, outTop2)
	e.setU32(2, N)
	e.launch(e.k.argmaxTop2, 1, B, 1, 256, 1, 1, 3)
}

func (e *Engine) launchArgMaxTop2BatchF16(logitsF16, outTop2 driver.DevicePtr, N, B uint32) {
	e.setPtr(0, logitsF16)
	e.setPtr(1, outTop2)
	e.setU32(2, N)
	e.launch(e.k.argmaxTop2F16, 1, B, 1, 256, 1, 1, 3)
}

func (e *Engine) launchCtrlAdvance(slotIdx int, maxSeq uint32) {
	e.setPtr(0, e.dCtrl)
	e.setPtr(1, e.dArgMax)
	e.setPtr(2, e.dBurstToks+driver.DevicePtr(slotIdx*4))
	e.setU32(3, maxSeq)
	e.launch(e.k.ctrlAdvance, 1, 1, 1, 1, 1, 1, 4)
}

// --- TEAL (ICLR 2025) + R-Sparse (ICLR 2025) Activation-Sparse + Low-Rank SVD Launchers ---

func (e *Engine) launchCompactTEAL(x driver.DevicePtr, K uint32, tau float32) {
	var dropPtr driver.DevicePtr
	if e.rsparseRank > 0 {
		dropPtr = e.dDropped
	}
	e.setPtr(0, x)
	e.setPtr(1, e.dActiveIdx)
	e.setPtr(2, e.dActiveVal)
	e.setPtr(3, e.dActiveCnt)
	e.setPtr(4, dropPtr)
	e.setU32(5, K)
	e.setF32(6, tau)
	e.launch(e.k.compactTEAL, 1, 1, 1, 256, 1, 1, 7)
}

func (e *Engine) launchRSparseProjV(vPtr, zOut driver.DevicePtr, K uint32) {
	e.setPtr(0, vPtr)
	e.setPtr(1, e.dDropped)
	e.setPtr(2, zOut)
	e.setU32(3, K)
	e.launch(e.k.rsparseProjV, uint32(e.rsparseRank), 1, 1, 256, 1, 1, 4)
}

func (e *Engine) launchRSparseAddU(uPtr, zIn, out driver.DevicePtr, M uint32) {
	e.setPtr(0, uPtr)
	e.setPtr(1, zIn)
	e.setPtr(2, out)
	e.setU32(3, M)
	e.setU32(4, uint32(e.rsparseRank))
	e.launch(e.k.rsparseAddU, (M+255)/256, 1, 1, 256, 1, 1, 5)
}

func (e *Engine) launchMatVecTEAL(w, bias cudaTensor, out driver.DevicePtr, addRes bool, splitK uint32) {
	e.launchMatVecTEALWithCnt(w, bias, e.dActiveCnt, out, addRes, splitK)
}

func (e *Engine) launchMatVecTEALWithCnt(w, bias cudaTensor, cntPtr, out driver.DevicePtr, addRes bool, splitK uint32) {
	var bPtr driver.DevicePtr
	if bias.Present {
		bPtr = bias.Ptr
	}
	ar := uint32(0)
	if addRes {
		ar = 1
	}
	e.setPtr(0, w.PtrColQ)
	e.setPtr(1, w.PtrColD)
	e.setPtr(2, e.dActiveIdx)
	e.setPtr(3, e.dActiveVal)
	e.setPtr(4, cntPtr)
	e.setPtr(5, bPtr)
	e.setPtr(6, out)
	e.setU32(7, uint32(w.Rows))
	e.setU32(8, ar)
	e.launch(e.k.matvecTEALQ4_0, uint32(w.Rows/256), splitK, 1, 32, 4, 1, 9)
	if e.rsparseRank > 0 && w.PtrRSU != 0 && w.PtrRSV != 0 {
		e.launchRSparseProjV(w.PtrRSV, e.dRSZ1, uint32(w.Cols))
		e.launchRSparseAddU(w.PtrRSU, e.dRSZ1, out, uint32(w.Rows))
	}
}

// layerTauScale implements TEAL (ICLR 2025) / TopK-Guided (2026) per-layer sensitivity scheduling:
// protects sensitive edge layers (0, 1, N-2, N-1) while harvesting extra sparsity in redundant middle layers!
func (e *Engine) layerTauScale(l int) float32 {
	n := len(e.layers)
	if n < 8 {
		return 1.0
	}
	if l == 0 || l == n-1 {
		return 0.75
	}
	if l == 1 || l == n-2 {
		return 0.90
	}
	if e.Spec.Dim < 1536 {
		return 1.0
	}
	return 1.06
}

func (e *Engine) launchRMSNormCompactTEAL(x, normW driver.DevicePtr, K uint32, eps, tau float32, auxZero, rmsSlot driver.DevicePtr) {
	var dropPtr driver.DevicePtr
	if e.rsparseRank > 0 {
		dropPtr = e.dDropped
	}
	e.setPtr(0, x)
	e.setPtr(1, normW)
	e.setPtr(2, e.dActiveIdx)
	e.setPtr(3, e.dActiveVal)
	e.setPtr(4, e.dActiveCnt)
	e.setPtr(5, dropPtr)
	e.setPtr(6, auxZero)
	e.setU32(7, K)
	e.setF32(8, eps)
	e.setF32(9, tau)
	e.setPtr(10, rmsSlot)
	e.launch(e.k.rmsNormCompactTEAL, 1, 1, 1, 256, 1, 1, 11)
}

func (e *Engine) launchCompactTEALParallel(x driver.DevicePtr, K uint32, tau float32) {
	var dropPtr driver.DevicePtr
	if e.rsparseRank > 0 {
		dropPtr = e.dDropped
	}
	e.setPtr(0, x)
	e.setPtr(1, e.dActiveIdx)
	e.setPtr(2, e.dActiveVal)
	e.setPtr(3, e.dTEALAux)
	e.setPtr(4, dropPtr)
	e.setU32(5, K)
	e.setF32(6, tau)
	e.launch(e.k.compactTEALParallel, (K+255)/256, 1, 1, 256, 1, 1, 7)
}

func (e *Engine) launchLMHeadTEALArgMax(dim uint32, eps float32) {
	e.launchRMSNormCompactTEAL(e.dX, e.outputNorm.Ptr, dim, eps, e.tealTauLM, 0, 0)
	V := uint32(e.lmHead.Rows)
	vPad := uint32(e.lmVPad)
	nCTAs := vPad / 256
	e.setPtr(0, e.dLMColQ)
	e.setPtr(1, e.dLMColD)
	e.setPtr(2, e.dActiveIdx)
	e.setPtr(3, e.dActiveVal)
	e.setPtr(4, e.dActiveCnt)
	e.setPtr(5, e.dLogits)
	e.setU32(6, V)
	e.setU32(7, vPad)
	e.launch(e.k.lmHeadTEALArgMax, nCTAs, 1, 1, 32, 4, 1, 8)

	e.setPtr(0, e.dLogits)
	e.setPtr(1, e.dArgMax)
	e.setPtr(2, e.dMipsHot)
	e.setPtr(3, e.dMipsState)
	e.setU32(4, nCTAs)
	e.launch(e.k.lmHeadMIPSFinish, 1, 1, 1, 32, 1, 1, 5)
}

func (e *Engine) launchMatVecTEALGateUpSplitK(cl *cudaLayer, splitK uint32, rmsSlot, muPtr driver.DevicePtr, tauW2 float32) {
	var u1Ptr, u3Ptr driver.DevicePtr
	var rank uint32
	if e.rsparseRank > 0 && cl.w1.PtrRSU != 0 && cl.w3.PtrRSU != 0 {
		e.launchRSparseProjV(cl.w1.PtrRSV, e.dRSZ1, uint32(cl.w1.Cols))
		e.launchRSparseProjV(cl.w3.PtrRSV, e.dRSZ3, uint32(cl.w3.Cols))
		u1Ptr = cl.w1.PtrRSU
		u3Ptr = cl.w3.PtrRSU
		rank = uint32(e.rsparseRank)
	}
	M := uint32(cl.w1.Rows)
	e.setPtr(0, cl.w1.PtrColQ)
	e.setPtr(1, cl.w1.PtrColD)
	e.setPtr(2, cl.w3.PtrColQ)
	e.setPtr(3, cl.w3.PtrColD)
	e.setPtr(4, e.dActiveIdx)
	e.setPtr(5, e.dActiveVal)
	e.setPtr(6, e.dActiveCnt)
	e.setPtr(7, e.dHB)
	e.setPtr(8, e.dHB2)
	e.setU32(9, M)
	e.launch(e.k.matvecTEALGateUpSplit, M/256, splitK, 1, 32, 4, 1, 10)

	e.setPtr(0, e.dHB)
	e.setPtr(1, e.dHB2)
	e.setPtr(2, e.dHB)
	e.setPtr(3, e.dTEALAux)
	e.setPtr(4, u1Ptr)
	e.setPtr(5, e.dRSZ1)
	e.setPtr(6, u3Ptr)
	e.setPtr(7, e.dRSZ3)
	e.setU32(8, M)
	e.setU32(9, splitK)
	e.setU32(10, rank)
	e.setPtr(11, e.dActiveIdx)
	e.setPtr(12, e.dActiveVal)
	e.setPtr(13, rmsSlot)
	e.setPtr(14, muPtr)
	e.setF32(15, tauW2)
	e.launch(e.k.swigluSplitKReduce, (M+255)/256, 1, 1, 256, 1, 1, 16)
}

func (e *Engine) launchMatVecTEALQKVSplitK(cl *cudaLayer, qDim, kvDim, splitK uint32) {
	var bq, bk, bv, uq, uk, uv driver.DevicePtr
	if cl.bq.Present {
		bq = cl.bq.Ptr
	}
	if cl.bk.Present {
		bk = cl.bk.Ptr
	}
	if cl.bv.Present {
		bv = cl.bv.Ptr
	}
	var rank uint32
	if e.rsparseRank > 0 && cl.wq.PtrRSU != 0 && cl.wk.PtrRSU != 0 && cl.wv.PtrRSU != 0 {
		e.launchRSparseProjV(cl.wq.PtrRSV, e.dRSZ1, uint32(cl.wq.Cols))
		e.launchRSparseProjV(cl.wk.PtrRSV, e.dRSZ1+256, uint32(cl.wk.Cols))
		e.launchRSparseProjV(cl.wv.PtrRSV, e.dRSZ1+512, uint32(cl.wv.Cols))
		uq = cl.wq.PtrRSU
		uk = cl.wk.PtrRSU
		uv = cl.wv.PtrRSU
		rank = uint32(e.rsparseRank)
	}
	totQKV := qDim + 2*kvDim
	e.setPtr(0, cl.wq.PtrColQ)
	e.setPtr(1, cl.wq.PtrColD)
	e.setPtr(2, cl.wk.PtrColQ)
	e.setPtr(3, cl.wk.PtrColD)
	e.setPtr(4, cl.wv.PtrColQ)
	e.setPtr(5, cl.wv.PtrColD)
	e.setPtr(6, e.dActiveIdx)
	e.setPtr(7, e.dActiveVal)
	e.setPtr(8, e.dActiveCnt)
	e.setPtr(9, e.dHB) // Free during attention (size >= 512 * hidden * 4B >> 16 * totQKV * 4B)
	e.setU32(10, qDim)
	e.setU32(11, kvDim)
	e.launch(e.k.matvecTEALQKVSplit, totQKV/256, splitK, 1, 32, 4, 1, 12)

	e.setPtr(0, e.dHB)
	e.setPtr(1, e.dQ)
	e.setPtr(2, e.dK)
	e.setPtr(3, e.dV)
	e.setPtr(4, bq)
	e.setPtr(5, bk)
	e.setPtr(6, bv)
	e.setPtr(7, uq)
	e.setPtr(8, uk)
	e.setPtr(9, uv)
	e.setPtr(10, e.dRSZ1)
	e.setU32(11, qDim)
	e.setU32(12, kvDim)
	e.setU32(13, splitK)
	e.setU32(14, rank)
	e.launch(e.k.reduceSplitKQKV, totQKV/256, 1, 1, 256, 1, 1, 15)
}

func (e *Engine) launchFusedQKNormRoPEKVF16(cl *cudaLayer, layer int, cosTab, sinTab driver.DevicePtr, startPos, nHeads, nKV, hd, rdim, maxSeq, neox uint32, eps float32, B uint32) {
	var qNorm, kNorm driver.DevicePtr
	if cl.qNorm.Present {
		qNorm = cl.qNorm.Ptr
	}
	if cl.kNorm.Present {
		kNorm = cl.kNorm.Ptr
	}
	e.setPtr(0, e.dQ)
	e.setPtr(1, e.dK)
	e.setPtr(2, e.dV)
	e.setPtr(3, qNorm)
	e.setPtr(4, kNorm)
	e.setPtr(5, cosTab)
	e.setPtr(6, sinTab)
	e.setPtr(7, e.dKCache[layer])
	e.setPtr(8, e.dVCache[layer])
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

func (e *Engine) launchFusedQKRoPEKVAttn(cl *cudaLayer, layer int, cosTab, sinTab, auxPtr, rmsSlot driver.DevicePtr, tauWo float32, nHeads, nKV, hd, rdim, maxSeq, neox uint32, eps float32) {
	var qNorm, kNorm driver.DevicePtr
	if cl.qNorm.Present {
		qNorm = cl.qNorm.Ptr
	}
	if cl.kNorm.Present {
		kNorm = cl.kNorm.Ptr
	}
	e.setPtr(0, e.dQ)
	e.setPtr(1, e.dK)
	e.setPtr(2, e.dV)
	e.setPtr(3, qNorm)
	e.setPtr(4, kNorm)
	e.setPtr(5, cosTab)
	e.setPtr(6, sinTab)
	e.setPtr(7, e.dKCache[layer])
	e.setPtr(8, e.dVCache[layer])
	e.setPtr(9, e.dAttnOut)
	e.setPtr(10, e.dCtrl)
	e.setPtr(11, auxPtr)
	e.setU32(12, nHeads)
	e.setU32(13, nKV)
	e.setU32(14, hd)
	e.setU32(15, rdim)
	e.setU32(16, maxSeq)
	e.setU32(17, neox)
	e.setF32(18, eps)
	e.setF32(19, e.Spec.AttnScale)
	e.setPtr(20, e.dActiveIdx)
	e.setPtr(21, e.dActiveVal)
	e.setPtr(22, rmsSlot)
	e.setF32(23, tauWo)
	e.launch(e.k.fusedQKRoPEKVAttn, nHeads, 1, 1, 32, 8, 1, 24)
}

func (e *Engine) launchMatVecTEALGateUp(cl *cudaLayer) {
	var u1Ptr, u3Ptr driver.DevicePtr
	var rank uint32
	if e.rsparseRank > 0 && cl.w1.PtrRSU != 0 && cl.w3.PtrRSU != 0 {
		e.launchRSparseProjV(cl.w1.PtrRSV, e.dRSZ1, uint32(cl.w1.Cols))
		e.launchRSparseProjV(cl.w3.PtrRSV, e.dRSZ3, uint32(cl.w3.Cols))
		u1Ptr = cl.w1.PtrRSU
		u3Ptr = cl.w3.PtrRSU
		rank = uint32(e.rsparseRank)
	}
	e.setPtr(0, cl.w1.PtrColQ)
	e.setPtr(1, cl.w1.PtrColD)
	e.setPtr(2, cl.w3.PtrColQ)
	e.setPtr(3, cl.w3.PtrColD)
	e.setPtr(4, e.dActiveIdx)
	e.setPtr(5, e.dActiveVal)
	e.setPtr(6, e.dActiveCnt)
	e.setPtr(7, e.dHB)
	e.setPtr(8, u1Ptr)
	e.setPtr(9, e.dRSZ1)
	e.setPtr(10, u3Ptr)
	e.setPtr(11, e.dRSZ3)
	e.setU32(12, uint32(cl.w1.Rows))
	e.setU32(13, rank)
	e.setU32(14, 0)
	e.launch(e.k.matvecTEALGateUp, uint32(cl.w1.Rows/128), 1, 1, 32, 8, 1, 15)
}

func (e *Engine) launchMegakernel(dim, qDim, kvDim, hidden, nHeads, nKV, hd, rdim, maxSeq, neox uint32, eps float32, fuseLM, withArgMax bool) {
	if e.megakernelMode == 3 {
		splitMinSeq := e.tunePlan.SplitKAttnSeq
		if splitMinSeq == 0 {
			splitMinSeq = 160
		}
		e.setPtr(0, e.dLayerDesc)
		e.setPtr(1, e.dX)
		e.setPtr(2, e.dQ)
		e.setPtr(3, e.dK)
		e.setPtr(4, e.dV)
		e.setPtr(5, e.dAttnOut)
		e.setPtr(6, e.dAttnPart)
		e.setPtr(7, e.dHB)
		e.setPtr(8, e.dRopeCos)
		e.setPtr(9, e.dRopeSin)
		e.setPtr(10, e.dCtrl)
		e.setPtr(11, e.dBar)
		e.setU32(12, uint32(len(e.layers)))
		e.setU32(13, dim)
		e.setU32(14, qDim)
		e.setU32(15, kvDim)
		e.setU32(16, hidden)
		e.setU32(17, nHeads)
		e.setU32(18, nKV)
		e.setU32(19, hd)
		e.setU32(20, rdim)
		e.setU32(21, maxSeq)
		e.setU32(22, neox)
		e.setU32(23, splitMinSeq)
		e.setF32(24, eps)
		e.setF32(25, e.Spec.AttnScale)
		ctasPerSM := e.tunePlan.W4CTAsPerSM
		if ctasPerSM < 1 {
			ctasPerSM = 2
			if e.Info.SMMajor >= 8 {
				ctasPerSM = 3
			}
		}
		e.launch(e.k.megakernelW4G128, uint32(e.Info.MultiProcessorCount*ctasPerSM), 1, 1, 32, 8, 1, 26)
		return
	}
	fn := e.k.megakernelQ8_0
	if e.megakernelMode == 2 {
		fn = e.k.megakernelQ4_K
	}
	var lmPtr driver.DevicePtr
	if fuseLM {
		lmPtr = e.lmHead.Ptr
	}
	am := uint32(0)
	if withArgMax {
		am = 1
	}
	e.setPtr(0, e.dLayerDesc)
	e.setPtr(1, e.dX)
	e.setPtr(2, e.dQ)
	e.setPtr(3, e.dK)
	e.setPtr(4, e.dV)
	e.setPtr(5, e.dAttnOut)
	e.setPtr(6, e.dHB)
	e.setPtr(7, e.dRopeCos)
	e.setPtr(8, e.dRopeSin)
	e.setPtr(9, e.dCtrl)
	e.setPtr(10, e.dBar)
	e.setPtr(11, e.outputNorm.Ptr)
	e.setPtr(12, lmPtr)
	e.setPtr(13, e.dLogits)
	e.setPtr(14, e.dArgMax)
	e.setU32(15, uint32(len(e.layers)))
	e.setU32(16, dim)
	e.setU32(17, qDim)
	e.setU32(18, kvDim)
	e.setU32(19, hidden)
	e.setU32(20, nHeads)
	e.setU32(21, nKV)
	e.setU32(22, hd)
	e.setU32(23, rdim)
	e.setU32(24, maxSeq)
	e.setU32(25, neox)
	e.setU32(26, uint32(e.Spec.VocabSize))
	e.setU32(27, am)
	e.setF32(28, eps)
	e.setF32(29, e.Spec.AttnScale)
	// 2 CTAs/SM = 80 CTAs x 8 warps = 640 warps co-resident (.minnctapersm 2 + 64KB SMEM carveout!)
	e.launch(fn, uint32(e.Info.MultiProcessorCount*2), 1, 1, 32, 8, 1, 30)
}

func (e *Engine) launchMegakernelTEAL(dim, qDim, kvDim, hidden, nHeads, nKV, hd, rdim, maxSeq, neox uint32, eps float32) {
	e.setPtr(0, e.dTEALLayerDesc)
	e.setPtr(1, e.dX)
	e.setPtr(2, e.dXB)
	e.setPtr(3, e.dTEALPart)
	e.setPtr(4, e.dAttnOut)
	e.setPtr(5, e.dHB)
	e.setPtr(6, e.dActiveIdx)
	e.setPtr(7, e.dActiveVal)
	e.setPtr(8, e.dDropped)
	e.setPtr(9, e.dRSZ1)
	e.setPtr(10, e.dTEALAux)
	e.setPtr(11, e.dRopeCos)
	e.setPtr(12, e.dRopeSin)
	e.setPtr(13, e.dCtrl)
	e.setPtr(14, e.dBar)
	e.setU32(15, uint32(len(e.layers)))
	e.setU32(16, dim)
	e.setU32(17, qDim)
	e.setU32(18, kvDim)
	e.setU32(19, hidden)
	e.setU32(20, nHeads)
	e.setU32(21, nKV)
	e.setU32(22, hd)
	e.setU32(23, rdim)
	e.setU32(24, maxSeq)
	e.setU32(25, neox)
	e.setU32(26, uint32(e.rsparseRank))
	e.setF32(27, eps)
	e.setF32(28, e.Spec.AttnScale)
	e.setF32(29, e.tealTauAttn)
	e.setF32(30, e.tealTauFFN)
	e.setF32(31, e.tealTauW2)
	// 3 CTAs/SM = 120 CTAs x 8 warps = 960 warps co-resident (.minnctapersm 3 + 8.7KB SMEM -> 32KB L1!)
	e.launch(e.k.megakernelTEAL, uint32(e.Info.MultiProcessorCount*3), 1, 1, 32, 8, 1, 32)
}

func (e *Engine) launchLMHeadW4ArgMax(lmT cudaTensor, dim uint32, eps float32, outNormReady bool) {
	if !outNormReady {
		e.launchRMSNormI8B1(e.dX, e.outputNorm.Ptr, e.dXFP16, e.dXScale, dim, eps)
	}
	nCTAs := uint32(e.Info.MultiProcessorCount * 4)
	if nCTAs < 32 {
		nCTAs = 32
	}
	if maxCTAs := uint32(lmT.Rows / 2); maxCTAs > 0 && nCTAs > maxCTAs {
		nCTAs = maxCTAs
	}
	e.setPtr(0, lmT.PtrW4)
	e.setPtr(1, lmT.ScaleW4)
	e.setPtr(2, e.dXFP16)
	e.setPtr(3, e.dXScale)
	e.setPtr(4, e.dLogits)
	e.setU32(5, uint32(lmT.Rows))
	e.setU32(6, dim)
	e.launch(e.k.lmHeadW4ArgMax, nCTAs, 1, 1, 32, 8, 1, 7)

	e.setPtr(0, e.dLogits)
	e.setPtr(1, e.dArgMax)
	e.setPtr(2, 0)
	e.setPtr(3, 0)
	e.setU32(4, nCTAs)
	e.launch(e.k.lmHeadMIPSFinish, 1, 1, 1, 32, 1, 1, 5)
}

func (e *Engine) launchLMHeadMIPS(dim uint32, eps float32) {
	if e.tunePlan.UseDecoupledMIPS {
		e.launchLMHeadMIPSDecoupled(dim, eps)
		return
	}
	e.launchLMHeadMIPSMonolithic(dim, eps)
}

func (e *Engine) launchLMHeadMIPSMonolithic(dim uint32, eps float32) {
	nCTAs := uint32(e.Info.MultiProcessorCount * 2)
	if nCTAs < 32 {
		nCTAs = 32
	}
	// Stage 1: Fused OutputNorm -> Q8_1 (with xs & ||x~||_2) + 64-token exact hot warm-start (~3 us)
	e.setPtr(0, e.dX)
	e.setPtr(1, e.outputNorm.Ptr)
	e.setPtr(2, e.dQ8)
	e.setPtr(3, e.dMipsState)
	e.setPtr(4, e.lmHead.Ptr)
	e.setPtr(5, e.dMipsHot)
	e.setPtr(6, e.dLogits)
	e.setU32(7, dim)
	e.setF32(8, eps)
	e.setU32(9, e.mipsExactMode)
	e.launch(e.k.lmHeadMIPSPrep, 1, 1, 1, 32, 8, 1, 10)

	// Stage 2: Single-pass warp-uniform Q4_0_SOA Cauchy-Schwarz Branch-and-Bound exact MIPS scan
	scanV := uint32(e.Spec.VocabSize)
	if e.draftVocabLimit > 0 && e.draftVocabLimit < e.Spec.VocabSize {
		scanV = uint32(e.draftVocabLimit)
	}
	e.setPtr(0, e.dLMCoarse)
	e.setPtr(1, e.dLMErrNorm)
	e.setPtr(2, e.lmHead.Ptr)
	e.setPtr(3, e.dQ8)
	e.setPtr(4, e.dMipsState)
	e.setPtr(5, e.dLogits)
	e.setU32(6, scanV)
	e.setU32(7, dim)
	e.setU32(8, e.mipsExactMode)
	e.launch(e.k.lmHeadMIPSScan, nCTAs, 1, 1, 32, 8, 1, 9)

	// Stage 3: Final exact CTA reduction -> dArgMax + GPU hot-token ring update (~1 us)
	e.setPtr(0, e.dLogits)
	e.setPtr(1, e.dArgMax)
	e.setPtr(2, e.dMipsHot)
	e.setPtr(3, e.dMipsState)
	e.setU32(4, nCTAs+1)
	e.launch(e.k.lmHeadMIPSFinish, 1, 1, 1, 32, 1, 1, 5)
}

// launchLMHeadMIPSDecoupled executes the 40-register high-occupancy decoupled exact MIPS-LM:
//   1) lmhead_mips_prep (64 hot tokens + resets candCount=0)
//   2) lmhead_mips_scan_coarse (3-4 CTAs/SM, ~40 regs, pure Q4_0_SOA scan -> appends survivors to dLogits+1024)
//   3) lmhead_mips_verify (32 CTAs = 256 warps, exact Q6_K/Q8_0 dot on surviving candidates only!)
//   4) lmhead_mips_finish (1 warp reduction over 33 slots -> dArgMax + hot ring update)
func (e *Engine) launchLMHeadMIPSDecoupled(dim uint32, eps float32) {
	nScanCTAs := uint32(e.Info.MultiProcessorCount * 3)
	if nScanCTAs < 48 {
		nScanCTAs = 48
	}
	const nVerifyCTAs = uint32(32)
	dCand := e.dLogits + 1024

	e.setPtr(0, e.dX)
	e.setPtr(1, e.outputNorm.Ptr)
	e.setPtr(2, e.dQ8)
	e.setPtr(3, e.dMipsState)
	e.setPtr(4, e.lmHead.Ptr)
	e.setPtr(5, e.dMipsHot)
	e.setPtr(6, e.dLogits)
	e.setU32(7, dim)
	e.setF32(8, eps)
	e.setU32(9, e.mipsExactMode)
	e.launch(e.k.lmHeadMIPSPrep, 1, 1, 1, 32, 8, 1, 10)

	scanV := uint32(e.Spec.VocabSize)
	if e.draftVocabLimit > 0 && e.draftVocabLimit < e.Spec.VocabSize {
		scanV = uint32(e.draftVocabLimit)
	}
	e.setPtr(0, e.dLMCoarse)
	e.setPtr(1, e.dLMErrNorm)
	e.setPtr(2, e.dQ8)
	e.setPtr(3, e.dMipsState)
	e.setPtr(4, dCand)
	e.setU32(5, scanV)
	e.setU32(6, dim)
	e.launch(e.k.lmHeadMIPSScanCoarse, nScanCTAs, 1, 1, 32, 8, 1, 7)

	e.setPtr(0, e.lmHead.Ptr)
	e.setPtr(1, e.dQ8)
	e.setPtr(2, e.dMipsState)
	e.setPtr(3, dCand)
	e.setPtr(4, e.dLogits)
	e.setU32(5, dim)
	e.setU32(6, e.mipsExactMode)
	e.launch(e.k.lmHeadMIPSVerify, nVerifyCTAs, 1, 1, 32, 8, 1, 7)

	e.setPtr(0, e.dLogits)
	e.setPtr(1, e.dArgMax)
	e.setPtr(2, e.dMipsHot)
	e.setPtr(3, e.dMipsState)
	e.setU32(4, nVerifyCTAs+1)
	e.launch(e.k.lmHeadMIPSFinish, 1, 1, 1, 32, 1, 1, 5)
}
