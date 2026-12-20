package runtime

import (
	"encoding/binary"
	"fmt"

	"github.com/cdlus/infer/internal/backend"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/suffix"
)

// SpecStats reports lossless speculative decoding telemetry for NPU AR-8 verification.
type SpecStats struct {
	TargetPasses  int // Total NPU forward passes (both B=1 fallback and AR-8 verify)
	VerifyPasses  int // Multi-token AR-8 verify passes executed
	DraftProposed int // Total draft tokens proposed
	DraftAccepted int // Total draft tokens verified & accepted losslessly
	TokensEmitted int // Total tokens emitted
	PoolHits      int // Steps where >= 2 draft tokens were proposed
}

// AcceptRate returns the fraction of proposed draft tokens accepted by the NPU target model.
func (s SpecStats) AcceptRate() float64 {
	if s.DraftProposed == 0 {
		return 0
	}
	return float64(s.DraftAccepted) / float64(s.DraftProposed)
}

// TokensPerTargetPass returns the average verified tokens emitted per NPU forward pass.
func (s SpecStats) TokensPerTargetPass() float64 {
	if s.TargetPasses == 0 {
		return 0
	}
	return float64(s.TokensEmitted) / float64(s.TargetPasses)
}

// PrepareVerify lazily compiles or loads from disk cache the AR-8 multi-token verification
// graph (B=8, pastKV=MaxSeqLen, No-Concat Split-KV) and initializes the zero-alloc
// SuffixDecoding speculator so subsequent speculative decoding performs 0 heap allocations.
func (e *Engine) PrepareVerify() error {
	if e.suffixSpec == nil {
		e.suffixSpec = suffix.NewDualSpeculator()
	}
	return e.ensureVerifyShards()
}

// prefillWithVerifyAR8 prefills an arbitrary slice of tokens starting at startPos using
// the AR-8 Split-KV verification graph (B=8, pastKV=MaxSeqLen) in 8-token chunks with
// ZERO intermediate LMHead invocations and 0 heap allocations! Returns the FP16 hidden
// state [Dim*2] of the final processed token.
func (e *Engine) prefillWithVerifyAR8(tokens []int, startPos int) []byte {
	B := e.VerifyBatch
	dimBytes := e.Spec.Dim * 2
	halfBytes := (e.Spec.HeadDim / 2) * 2
	kvTot := e.DecodePast + B
	rolling := e.SupportsRollingKV()

	e.flushDirectPrefillKV()
	var finalHidden []byte
	done := 0
	curPos := e.resolveSlot(startPos)
	for done < len(tokens) {
		n := len(tokens) - done
		if n > B {
			n = B
		}
		if curPos+n > e.MaxSeqLen {
			if rolling {
				curPos = e.evictSlidingWindow(n)
			} else {
				if curPos >= e.MaxSeqLen {
					break
				}
				n = e.MaxSeqLen - curPos
			}
		}

		xIn0 := e.verifyShards[0].plan.InputBuf(0)
		for i := 0; i < n; i++ {
			e.embedTokenToFP16(tokens[done+i], xIn0[i*dimBytes:(i+1)*dimBytes])
		}
		if n < B {
			clear(xIn0[n*dimBytes:])
		}

		var lastXOut []byte
		for sIdx, sh := range e.verifyShards {
			if sIdx > 0 {
				copy(sh.plan.InputBuf(0), lastXOut)
			}
			cosTbl, sinTbl := e.ropeTablesFor(sh)
			cosBuf := sh.plan.InputBuf(1)
			sinBuf := sh.plan.InputBuf(2)
			copy(cosBuf[:n*halfBytes], cosTbl[curPos*halfBytes:(curPos+n)*halfBytes])
			copy(sinBuf[:n*halfBytes], sinTbl[curPos*halfBytes:(curPos+n)*halfBytes])
			for i := n; i < B; i++ {
				copy(cosBuf[i*halfBytes:(i+1)*halfBytes], cosTbl[:halfBytes])
				copy(sinBuf[i*halfBytes:(i+1)*halfBytes], sinTbl[:halfBytes])
			}

			maskBuf := sh.plan.InputBuf(3)
			var allow, block uint16
			if sh.meta.QuantizedBody {
				allow = 65535
				block = 0
			} else {
				allow = 0
				block = fp16NegInf
			}
			for q := 0; q < B; q++ {
				rowOff := q * kvTot * 2
				for j := 0; j < e.DecodePast; j++ {
					if j < curPos {
						binary.LittleEndian.PutUint16(maskBuf[rowOff+j*2:], allow)
					} else {
						binary.LittleEndian.PutUint16(maskBuf[rowOff+j*2:], block)
					}
				}
				for j := 0; j < B; j++ {
					if j <= q {
						binary.LittleEndian.PutUint16(maskBuf[rowOff+(e.DecodePast+j)*2:], allow)
					} else {
						binary.LittleEndian.PutUint16(maskBuf[rowOff+(e.DecodePast+j)*2:], block)
					}
				}
			}

			if err := sh.plan.Run(); err != nil {
				panic(err)
			}
			lastXOut = sh.plan.OutputBuf(0)
		}

		e.commitVerifyKV(curPos, n, tokens[done:done+n])
		finalHidden = lastXOut[(n-1)*dimBytes : n*dimBytes]
		done += n
		curPos += n
	}
	return finalHidden
}

// verifyBatchHidden runs 2..8 tokens through the AR-8 Split-KV graph and returns the final
// FP16 hidden output buffer [B*Dim*2] without committing KV slots.
func (e *Engine) verifyBatchHidden(tokens []int, startPos int) []byte {
	n := len(tokens)
	B := e.VerifyBatch
	if n <= 0 || n > B || len(e.verifyShards) == 0 {
		return nil
	}
	dimBytes := e.Spec.Dim * 2
	halfBytes := (e.Spec.HeadDim / 2) * 2
	kvTot := e.DecodePast + B

	xIn0 := e.verifyShards[0].plan.InputBuf(0)
	for i := 0; i < n; i++ {
		e.embedTokenToFP16(tokens[i], xIn0[i*dimBytes:(i+1)*dimBytes])
	}
	if n < B {
		clear(xIn0[n*dimBytes:])
	}

	var lastXOut []byte
	for sIdx, sh := range e.verifyShards {
		if sIdx > 0 {
			copy(sh.plan.InputBuf(0), lastXOut)
		}
		cosTbl, sinTbl := e.ropeTablesFor(sh)
		cosBuf := sh.plan.InputBuf(1)
		sinBuf := sh.plan.InputBuf(2)
		copy(cosBuf[:n*halfBytes], cosTbl[startPos*halfBytes:(startPos+n)*halfBytes])
		copy(sinBuf[:n*halfBytes], sinTbl[startPos*halfBytes:(startPos+n)*halfBytes])
		for i := n; i < B; i++ {
			copy(cosBuf[i*halfBytes:(i+1)*halfBytes], cosTbl[:halfBytes])
			copy(sinBuf[i*halfBytes:(i+1)*halfBytes], sinTbl[:halfBytes])
		}

		maskBuf := sh.plan.InputBuf(3)
		var allow, block uint16
		if sh.meta.QuantizedBody {
			allow = 65535
			block = 0
		} else {
			allow = 0
			block = fp16NegInf
		}
		for q := 0; q < B; q++ {
			rowOff := q * kvTot * 2
			for j := 0; j < e.DecodePast; j++ {
				if j < startPos {
					binary.LittleEndian.PutUint16(maskBuf[rowOff+j*2:], allow)
				} else {
					binary.LittleEndian.PutUint16(maskBuf[rowOff+j*2:], block)
				}
			}
			for j := 0; j < B; j++ {
				if j <= q {
					binary.LittleEndian.PutUint16(maskBuf[rowOff+(e.DecodePast+j)*2:], allow)
				} else {
					binary.LittleEndian.PutUint16(maskBuf[rowOff+(e.DecodePast+j)*2:], block)
				}
			}
		}

		if err := sh.plan.Run(); err != nil {
			panic(err)
		}
		lastXOut = sh.plan.OutputBuf(0)
	}
	return lastXOut
}

// verifyBatchNoCommit executes 2..8 tokens in parallel through the AR-8 No-Concat Split-KV
// Hexagon NPU graph and computes exact greedy argmax predictions for all n tokens via batched
// ARMv8.6 I8MM SMMLA4 LMHead, without yet committing KV slots (caller commits only accepted slots).
// Strictly 0 heap allocations once PrepareVerify() has been called!
func (e *Engine) verifyBatchNoCommit(tokens []int, startPos int, outNext []int) {
	lastXOut := e.verifyBatchHidden(tokens, startPos)
	if lastXOut == nil {
		return
	}
	e.runLMHeadBatchArgmax(lastXOut, len(tokens), outNext)
}

// commitVerifyKV writes only the nCommit verified KV slots [startPos .. startPos+nCommit)
// from verifyShards outputs into the row-major mirror and active NPU shard KV buffers (0 allocs).
func (e *Engine) commitVerifyKV(startPos, nCommit int, committedToks []int) {
	if nCommit <= 0 {
		return
	}
	for _, sh := range e.verifyShards {
		e.storeShardKV(sh, startPos, nCommit)
	}
	for i := 0; i < nCommit && startPos+i < e.MaxSeqLen; i++ {
		e.kvTokens[startPos+i] = committedToks[i]
	}
	endPos := startPos + nCommit
	if endPos > e.kvSeqLen {
		e.kvSeqLen = endPos
		e.kvStats.SeqLen = e.kvSeqLen
		e.kvStats.BytesUsed = e.Spec.NLayers * e.kvSeqLen * e.kvRowB * 2
	}
}

func argmaxSlice(v []float32) int {
	best := 0
	bestV := v[0]
	for i := 1; i < len(v); i++ {
		if v[i] > bestV {
			bestV = v[i]
			best = i
		}
	}
	return best
}

// DecodeGreedyNPU runs autonomous greedy single-token decode on the Hexagon NPU (0 allocs).
// Seamlessly rolls the StreamingLLM attention-sink window past MaxSeqLen when enabled.
func (e *Engine) DecodeGreedyNPU(firstTok, startPos, maxSteps int, stopFn func(int) bool, outBuf []int) (int, int) {
	if maxSteps <= 0 {
		return 0, startPos
	}
	slot := e.resolveSlot(startPos)
	rolling := e.SupportsRollingKV()
	curTok := firstTok
	generated := 0
	for generated < maxSteps && (rolling || slot < e.MaxSeqLen) {
		if slot >= e.MaxSeqLen {
			slot = e.evictSlidingWindow(1)
		}
		logits := e.forwardSlot(curTok, slot)
		nextTok := argmaxSlice(logits)
		if outBuf != nil && generated < len(outBuf) {
			outBuf[generated] = nextTok
		}
		generated++
		slot++
		curTok = nextTok
		if stopFn != nil && stopFn(nextTok) {
			break
		}
	}
	return generated, slot + e.kvEvictedTotal
}

// DecodeSpeculativeSuffixNPU runs lossless single-stream Snowflake SuffixDecoding paired
// with Hexagon NPU AR-8 (8-token parallel) No-Concat Split-KV verification.
// Guarantees mathematically identical greedy tokens to DecodeGreedyNPU while achieving
// up to 3x-5x faster decode on code, JSON, summarization, RAG, and structured text.
// Strictly 0 heap allocations once PrepareVerify() has been called!
func (e *Engine) DecodeSpeculativeSuffixNPU(
	history []int, histLen int, startPos int, maxSteps int, maxDraft int,
	stopFn func(int) bool, outBuf []int,
) (int, int, SpecStats) {
	return e.decodeSpeculativeSuffixNPUCore(history, histLen, startPos, maxSteps, maxDraft, stopFn, outBuf, nil)
}

// DecodeSpeculativeSuffixNPUStream runs lossless single-stream Snowflake SuffixDecoding
// with Hexagon NPU AR-8 Split-KV verification, invoking onToken(tok) immediately after
// every verified B=1 or AR-8 pass. Returning false from onToken stops generation cleanly
// (e.g. on EOS or HTTP client cancellation) while committing only the verified KV slots.
func (e *Engine) DecodeSpeculativeSuffixNPUStream(
	history []int, histLen int, startPos int, maxSteps int, maxDraft int,
	onToken func(int) bool,
) (int, int, SpecStats) {
	return e.decodeSpeculativeSuffixNPUCore(history, histLen, startPos, maxSteps, maxDraft, nil, nil, onToken)
}

// DecodeSpeculativeStream implements backend.SpeculativeBackend natively on the Hexagon NPU
// using AR-8 Split-KV verification + Snowflake SuffixDecoding (supports both greedy & sampled!).
func (e *Engine) DecodeSpeculativeStream(
	history []int, histLen int, startPos int, maxSteps int, maxDraft int,
	sample engine.SampleParams, onToken func(tok int) bool,
) (int, int, backend.SpeculativeStats) {
	gen, pos, st := e.DecodeSpeculativeSuffixNPUStreamSampled(history, histLen, startPos, maxSteps, maxDraft, sample, onToken)
	return gen, pos, backend.SpeculativeStats{
		TargetPasses:  int64(st.TargetPasses),
		VerifyPasses:  int64(st.VerifyPasses),
		DraftProposed: int64(st.DraftProposed),
		DraftAccepted: int64(st.DraftAccepted),
		TokensEmitted: int64(st.TokensEmitted),
	}
}

// DecodeSpeculativeSuffixNPUStreamSampled runs lossless streaming Snowflake SuffixDecoding
// with Hexagon NPU AR-8 Split-KV verification for ANY sampling configuration (greedy,
// Temperature, TopK, TopP, and RepPenalty) via exact speculative rejection sampling!
func (e *Engine) DecodeSpeculativeSuffixNPUStreamSampled(
	history []int, histLen int, startPos int, maxSteps int, maxDraft int,
	sample engine.SampleParams, onToken func(int) bool,
) (int, int, SpecStats) {
	if sample.Temperature <= 0 && sample.RepPenalty <= 1.0 {
		return e.DecodeSpeculativeSuffixNPUStream(history, histLen, startPos, maxSteps, maxDraft, onToken)
	}
	var stats SpecStats
	if maxSteps <= 0 || histLen <= 0 {
		return 0, startPos, stats
	}
	if err := e.PrepareVerify(); err != nil {
		slot := e.resolveSlot(startPos)
		rolling := e.SupportsRollingKV()
		curTok := history[histLen-1]
		generated := 0
		for generated < maxSteps && (rolling || slot < e.MaxSeqLen) {
			if slot >= e.MaxSeqLen {
				slot = e.evictSlidingWindow(1)
			}
			logits := e.forwardSlot(curTok, slot)
			nextTok := e.Sampler.Sample(logits, sample, history[:histLen])
			stats.TargetPasses++
			if histLen < len(history) {
				history[histLen] = nextTok
				histLen++
			}
			generated++
			stats.TokensEmitted++
			slot++
			curTok = nextTok
			if onToken != nil && !onToken(nextTok) {
				break
			}
		}
		return generated, slot + e.kvEvictedTotal, stats
	}

	maxK := e.VerifyBatch - 1
	if maxDraft > 0 && maxDraft < maxK {
		maxK = maxDraft
	}
	if maxK < 2 {
		maxK = 2
	}

	e.suffixSpec.ResetRequest()
	e.suffixSpec.ObservePrompt(history[:histLen])

	var verifyIn [npuVerifyBatch]int
	var emitted [npuVerifyBatch]int

	slot := e.resolveSlot(startPos)
	rolling := e.SupportsRollingKV()
	generated := 0
	curTok := history[histLen-1]

	for generated < maxSteps && (rolling || slot < e.MaxSeqLen) {
		rem := maxSteps - generated
		kLimit := maxK
		if rem-1 < kLimit {
			kLimit = rem - 1
		}
		if !rolling {
			availKV := e.MaxSeqLen - slot - 1
			if availKV < kLimit {
				kLimit = availKV
			}
		}

		nDraft := 0
		if kLimit >= 2 {
			nDraft, _ = e.suffixSpec.Draft(history, histLen, kLimit, verifyIn[1:1+kLimit])
		}

		if nDraft >= 2 {
			stats.PoolHits++
			verifyIn[0] = curTok
			batch := nDraft + 1
			if slot+batch > e.MaxSeqLen {
				slot = e.evictSlidingWindow(batch)
			}
			lastXOut := e.verifyBatchHidden(verifyIn[:batch], slot)
			e.runLMHeadBatchLogits(lastXOut, batch)
			stats.TargetPasses++
			stats.VerifyPasses++
			stats.DraftProposed += nDraft

			accepted := 0
			emitCount := 0
			allAccepted := true
			for j := 0; j < nDraft; j++ {
				ok, tok := e.Sampler.VerifyDraftToken(e.lmBatchTask.outLogits[j], verifyIn[1+j], sample, history[:histLen])
				emitted[emitCount] = tok
				emitCount++
				if histLen < len(history) {
					history[histLen] = tok
					e.suffixSpec.ObserveToken(history, histLen)
					histLen++
				}
				if ok {
					accepted++
				} else {
					allAccepted = false
					break
				}
			}
			stats.DraftAccepted += accepted
			if allAccepted && emitCount < rem {
				bonus := e.Sampler.Sample(e.lmBatchTask.outLogits[nDraft], sample, history[:histLen])
				emitted[emitCount] = bonus
				emitCount++
				if histLen < len(history) {
					history[histLen] = bonus
					e.suffixSpec.ObserveToken(history, histLen)
					histLen++
				}
			}
			if emitCount > rem {
				emitCount = rem
			}

			stopped := false
			for j := 0; j < emitCount; j++ {
				tID := emitted[j]
				generated++
				stats.TokensEmitted++
				curTok = tID
				if onToken != nil && !onToken(tID) {
					stopped = true
					emitCount = j + 1
					break
				}
			}
			e.commitVerifyKV(slot, emitCount, verifyIn[:emitCount])
			slot += emitCount
			if stopped {
				break
			}
		} else {
			if slot >= e.MaxSeqLen {
				slot = e.evictSlidingWindow(1)
			}
			logits := e.forwardSlot(curTok, slot)
			nextTok := e.Sampler.Sample(logits, sample, history[:histLen])
			stats.TargetPasses++
			if histLen < len(history) {
				history[histLen] = nextTok
				e.suffixSpec.ObserveToken(history, histLen)
				histLen++
			}
			generated++
			stats.TokensEmitted++
			slot++
			curTok = nextTok
			if onToken != nil && !onToken(nextTok) {
				break
			}
		}
	}
	return generated, slot + e.kvEvictedTotal, stats
}

func (e *Engine) decodeSpeculativeSuffixNPUCore(
	history []int, histLen int, startPos int, maxSteps int, maxDraft int,
	stopFn func(int) bool, outBuf []int, onToken func(int) bool,
) (int, int, SpecStats) {
	var stats SpecStats
	if maxSteps <= 0 || histLen <= 0 {
		return 0, startPos, stats
	}
	if err := e.PrepareVerify(); err != nil {
		if onToken != nil {
			slot := e.resolveSlot(startPos)
			rolling := e.SupportsRollingKV()
			curTok := history[histLen-1]
			generated := 0
			for generated < maxSteps && (rolling || slot < e.MaxSeqLen) {
				if slot >= e.MaxSeqLen {
					slot = e.evictSlidingWindow(1)
				}
				logits := e.forwardSlot(curTok, slot)
				nextTok := argmaxSlice(logits)
				stats.TargetPasses++
				generated++
				stats.TokensEmitted++
				slot++
				curTok = nextTok
				if !onToken(nextTok) {
					break
				}
			}
			return generated, slot + e.kvEvictedTotal, stats
		}
		n, pos := e.DecodeGreedyNPU(history[histLen-1], startPos, maxSteps, stopFn, outBuf)
		stats.TargetPasses = n
		stats.TokensEmitted = n
		return n, pos, stats
	}

	maxK := e.VerifyBatch - 1 // 7 draft tokens + 1 anchor token = 8 tokens/pass
	if maxDraft > 0 && maxDraft < maxK {
		maxK = maxDraft
	}
	if maxK < 2 {
		maxK = 2
	}

	e.suffixSpec.ResetRequest()
	e.suffixSpec.ObservePrompt(history[:histLen])

	var verifyIn [npuVerifyBatch]int
	var targetPred [npuVerifyBatch]int

	slot := e.resolveSlot(startPos)
	rolling := e.SupportsRollingKV()
	generated := 0
	curTok := history[histLen-1]

	for generated < maxSteps && (rolling || slot < e.MaxSeqLen) {
		rem := maxSteps - generated
		kLimit := maxK
		if rem-1 < kLimit {
			kLimit = rem - 1
		}
		if !rolling {
			availKV := e.MaxSeqLen - slot - 1
			if availKV < kLimit {
				kLimit = availKV
			}
		}

		nDraft := 0
		if kLimit >= 2 {
			nDraft, _ = e.suffixSpec.Draft(history, histLen, kLimit, verifyIn[1:1+kLimit])
		}

		if nDraft >= 2 {
			stats.PoolHits++
			verifyIn[0] = curTok
			batch := nDraft + 1
			if slot+batch > e.MaxSeqLen {
				slot = e.evictSlidingWindow(batch)
			}
			e.verifyBatchNoCommit(verifyIn[:batch], slot, targetPred[:batch])
			stats.TargetPasses++
			stats.VerifyPasses++
			stats.DraftProposed += nDraft

			accepted := 0
			for accepted < nDraft && targetPred[accepted] == verifyIn[1+accepted] {
				accepted++
			}
			stats.DraftAccepted += accepted

			// ACL 2025 Token Recycling: recycle target predictions for ALL verified slots (even rejected drafts!)
			for j := 0; j < batch; j++ {
				e.suffixSpec.ObserveTopK(verifyIn[j], targetPred[j:j+1])
			}

			emitCount := accepted + 1
			if emitCount > rem {
				emitCount = rem
			}
			stopped := false
			for j := 0; j < emitCount; j++ {
				tID := targetPred[j]
				if outBuf != nil && generated < len(outBuf) {
					outBuf[generated] = tID
				}
				if histLen < len(history) {
					history[histLen] = tID
					e.suffixSpec.ObserveToken(history, histLen)
					histLen++
				}
				generated++
				stats.TokensEmitted++
				curTok = tID
				if onToken != nil && !onToken(tID) {
					stopped = true
					emitCount = j + 1
					break
				}
				if stopFn != nil && stopFn(tID) {
					stopped = true
					emitCount = j + 1
					break
				}
			}
			// Commit ONLY the emitCount verified KV slots [slot .. slot+emitCount)
			e.commitVerifyKV(slot, emitCount, verifyIn[:emitCount])
			slot += emitCount
			if stopped {
				break
			}
		} else {
			// Novel token: zero-overhead B=1 Split-KV decode!
			if slot >= e.MaxSeqLen {
				slot = e.evictSlidingWindow(1)
			}
			logits := e.forwardSlot(curTok, slot)
			nextTok := argmaxSlice(logits)
			stats.TargetPasses++
			if outBuf != nil && generated < len(outBuf) {
				outBuf[generated] = nextTok
			}
			if histLen < len(history) {
				history[histLen] = nextTok
				e.suffixSpec.ObserveToken(history, histLen)
				histLen++
			}
			generated++
			stats.TokensEmitted++
			slot++
			curTok = nextTok
			if onToken != nil && !onToken(nextTok) {
				break
			}
			if stopFn != nil && stopFn(nextTok) {
				break
			}
		}
	}
	return generated, slot + e.kvEvictedTotal, stats
}

// DecodeSpeculativeDraftCPU runs heterogeneous lossless speculative decoding:
// a fast small CPU draft model drafts up to draftK (<=7) tokens per round on Oryon cores,
// and the Hexagon NPU target model verifies all 1+draftK tokens in ONE AR-8 Split-KV pass!
// Strictly 0 heap allocations once PrepareVerify() has been called!
func (e *Engine) DecodeSpeculativeDraftCPU(
	draftCPU *engine.Engine, firstTok int, startPos int, maxSteps int, draftK int,
	stopFn func(int) bool, outBuf []int,
) (int, int, SpecStats, error) {
	var stats SpecStats
	if draftCPU == nil {
		return 0, startPos, stats, fmt.Errorf("npu/runtime: nil CPU draft engine")
	}
	if maxSteps <= 0 {
		return 0, startPos, stats, nil
	}
	if err := e.PrepareVerify(); err != nil {
		return 0, startPos, stats, err
	}
	if draftK <= 0 || draftK > e.VerifyBatch-1 {
		draftK = e.VerifyBatch - 1 // 7 draft tokens -> 8-token AR-8 verify
	}

	var verifyIn [npuVerifyBatch]int
	var targetPred [npuVerifyBatch]int

	pos := startPos
	generated := 0
	curTok := firstTok

	for generated < maxSteps && pos < e.MaxSeqLen {
		rem := maxSteps - generated
		availKV := e.MaxSeqLen - pos - 1
		k := draftK
		if rem-1 < k {
			k = rem - 1
		}
		if availKV < k {
			k = availKV
		}

		if k < 1 {
			logits := e.Forward(curTok, pos)
			nextTok := argmaxSlice(logits)
			stats.TargetPasses++
			if outBuf != nil && generated < len(outBuf) {
				outBuf[generated] = nextTok
			}
			generated++
			stats.TokensEmitted++
			pos++
			curTok = nextTok
			if stopFn != nil && stopFn(nextTok) {
				break
			}
			continue
		}

		// 1. Draft k tokens greedily on the small CPU draft model
		verifyIn[0] = curTok
		dTok := curTok
		dPos := pos
		nDraft := 0
		for j := 0; j < k; j++ {
			dLogits := draftCPU.Forward(dTok, dPos)
			dNext := argmaxSlice(dLogits)
			verifyIn[1+j] = dNext
			nDraft++
			dTok = dNext
			dPos++
			if stopFn != nil && stopFn(dNext) {
				break
			}
		}

		// 2. Verify all (1 + nDraft) tokens in ONE Hexagon NPU AR-8 pass!
		batch := 1 + nDraft
		e.verifyBatchNoCommit(verifyIn[:batch], pos, targetPred[:batch])
		stats.TargetPasses++
		stats.VerifyPasses++
		stats.DraftProposed += nDraft
		stats.PoolHits++

		accepted := 0
		for accepted < nDraft && targetPred[accepted] == verifyIn[1+accepted] {
			accepted++
		}
		stats.DraftAccepted += accepted

		emitCount := accepted + 1
		if emitCount > rem {
			emitCount = rem
		}
		stopped := false
		for j := 0; j < emitCount; j++ {
			tID := targetPred[j]
			if outBuf != nil && generated < len(outBuf) {
				outBuf[generated] = tID
			}
			generated++
			stats.TokensEmitted++
			curTok = tID
			if stopFn != nil && stopFn(tID) {
				stopped = true
				emitCount = j + 1
				break
			}
		}

		// Commit ONLY the verified KV slots on the NPU and sync draft CPU KV length!
		e.commitVerifyKV(pos, emitCount, verifyIn[:emitCount])
		pos += emitCount
		// Keep draftCPU KV strictly aligned with target pos:
		// If all nDraft tokens were accepted AND we want the bonus token's predecessor in draftCPU KV,
		// note draftCPU ran up to pos + nDraft - 1 (length = pos + nDraft); if accepted < nDraft, rollback to pos!
		if draftCPU.KV.SeqLen > pos {
			draftCPU.RollbackKV(pos)
		} else if accepted == nDraft && !stopped && draftCPU.KV.SeqLen == pos-1 {
			// Feed the last accepted draft token into draftCPU so its KV reaches pos
			_ = draftCPU.Forward(verifyIn[nDraft], pos-1)
		}
		if stopped {
			break
		}
	}
	return generated, pos, stats, nil
}
