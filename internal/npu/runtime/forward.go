package runtime

import (
	"encoding/binary"
	"math"
	"unsafe"

	"github.com/cdlus/infer/internal/hires"
)

// ResetKV resets sequence tracking and clears multi-conversation KV snapshots with 0 allocations.
func (e *Engine) ResetKV() {
	e.kvSeqLen = 0
	e.kvEvictedTotal = 0
	e.directPrefillValid = false
	e.directPrefillN = 0
	e.kvStats.SeqLen = 0
	e.kvStats.BytesUsed = 0
	e.clearKVSlots()
}

// RollbackKV rewinds logical KV length to newLen with 0 allocations.
func (e *Engine) RollbackKV(newLen int) {
	if newLen <= 0 {
		newLen = 0
		e.kvEvictedTotal = 0
	}
	if newLen < e.kvSeqLen {
		e.kvSeqLen = newLen
		if e.directPrefillValid && newLen < e.directPrefillN {
			e.directPrefillN = newLen
		}
		e.kvStats.SeqLen = newLen
		e.kvStats.BytesUsed = e.Spec.NLayers * newLen * e.kvRowB * 2
	}
}

// resolveSlot maps a caller's logical sequence position to the current physical NPU KV slot
// accounting for any StreamingLLM rolling evictions performed during this conversation.
func (e *Engine) resolveSlot(pos int) int {
	if pos < 0 {
		return 0
	}
	if e.kvEvictedTotal > 0 {
		if pos >= e.kvEvictedTotal {
			return pos - e.kvEvictedTotal
		}
		// Caller explicitly started a fresh low position without ResetKV.
		e.kvEvictedTotal = 0
	}
	return pos
}

// evictSlidingWindow performs exact StreamingLLM (ICLR 2024) rolling attention-sink eviction
// with R(-drop) key re-rotation across all layers in parallel (0 heap allocations!),
// freeing at least minFree physical KV slots and returning the new write slot (e.kvSeqLen).
func (e *Engine) evictSlidingWindow(minFree int) int {
	e.flushDirectPrefillKV()
	sink := e.SinkTokens
	if sink < 0 {
		sink = 0
	}
	if sink >= e.MaxSeqLen/2 {
		sink = e.MaxSeqLen / 4
	}
	oldLen := e.kvSeqLen
	if oldLen > e.MaxSeqLen {
		oldLen = e.MaxSeqLen
	}
	if oldLen <= sink {
		return oldLen
	}
	if minFree < 1 {
		minFree = 1
	}
	// Amortized eviction: drop ~12.5% of the non-sink window (retains ~87.5% recent context!)
	// so eviction runs only once every ~255 tokens at MaxSeqLen=2048 (~0.01 ms/tok amortized).
	drop := (e.MaxSeqLen - sink) / 8
	if drop < 16 {
		drop = 16
	}
	if drop < minFree {
		drop = minFree
	}
	// Ensure at least minFree slots are actually free relative to MaxSeqLen.
	if need := oldLen + minFree - e.MaxSeqLen; need > drop {
		drop = need
	}
	maxDrop := oldLen - sink
	if drop > maxDrop {
		drop = maxDrop
	}
	if drop <= 0 {
		return oldLen
	}
	keep := oldLen - sink - drop
	newLen := sink + keep

	if keep > 0 {
		copy(e.kvTokens[sink:newLen], e.kvTokens[sink+drop:oldLen])
	}

	e.kvShiftTask.e = e
	e.kvShiftTask.sink = sink
	e.kvShiftTask.drop = drop
	e.kvShiftTask.keep = keep
	half := e.Spec.HeadDim / 2
	dF := float64(drop)
	for j := 0; j < half; j++ {
		ang := dF * e.ropeFreq[j]
		e.kvShiftTask.cosD[j] = float32(math.Cos(ang))
		e.kvShiftTask.sinD[j] = float32(math.Sin(ang))
	}
	if keep > 0 {
		if e.lmPool != nil && e.Spec.NLayers >= 4 {
			e.lmPool.Run(e.kvThreads, runKVShiftWorker, unsafe.Pointer(&e.kvShiftTask))
		} else {
			runKVShiftWorker(0, 1, unsafe.Pointer(&e.kvShiftTask))
		}
	}

	e.kvSeqLen = newLen
	e.kvEvictedTotal += drop
	e.kvStats.SeqLen = newLen
	e.kvStats.BytesUsed = e.Spec.NLayers * newLen * e.kvRowB * 2
	e.kvStats.Evictions++
	return newLen
}

// MatchPrefix returns the longest cached token prefix matching promptTokens (always leaving >=1 token).
func (e *Engine) MatchPrefix(promptTokens []int) int {
	maxMatch := e.kvSeqLen
	if len(promptTokens)-1 < maxMatch {
		maxMatch = len(promptTokens) - 1
	}
	if maxMatch <= 0 {
		return 0
	}
	matched := 0
	for matched < maxMatch && e.kvTokens[matched] == promptTokens[matched] {
		matched++
	}
	if matched > 0 {
		e.kvStats.PrefixHits++
		e.kvStats.PrefixTokens += matched
	}
	e.RollbackKV(matched)
	return matched
}

func (e *Engine) ropeTablesFor(sh *compiledShard) (cosTbl, sinTbl []byte) {
	if sh.meta.QuantizedBody {
		return e.ropeCosU16, e.ropeSinU16
	}
	return e.ropeCosF16, e.ropeSinF16
}

// Forward runs single-token autoregressive decode on the Hexagon NPU with zero-copy rpcmem (0 allocs!).
// Automatically performs StreamingLLM rolling sink-window eviction when pos reaches MaxSeqLen.
func (e *Engine) Forward(token int, pos int) []float32 {
	if len(e.decodeShards) == 0 {
		var one [1]int
		one[0] = token
		return e.Prefill(one[:], pos)
	}
	slot := e.resolveSlot(pos)
	if slot >= e.MaxSeqLen {
		if e.SupportsRollingKV() {
			slot = e.evictSlidingWindow(1)
		} else {
			slot = e.MaxSeqLen - 1
		}
	}
	return e.forwardSlot(token, slot)
}

// forwardSlot executes single-token NPU decode directly at physical KV slot [0..MaxSeqLen-1] (0 allocs!).
func (e *Engine) forwardSlot(token int, pos int) []float32 {
	if pos < 0 {
		pos = 0
	}
	if pos >= e.MaxSeqLen {
		pos = e.MaxSeqLen - 1
	}

	e.flushDirectPrefillKV()
	halfBytes := (e.Spec.HeadDim / 2) * 2
	e.embedTokenToFP16(token, e.decodeShards[0].plan.InputBuf(0))

	kvTot := e.DecodePast + 1
	var lastXOut []byte
	for sIdx, sh := range e.decodeShards {
		if sIdx > 0 {
			copy(sh.plan.InputBuf(0), lastXOut)
		}
		cosTbl, sinTbl := e.ropeTablesFor(sh)
		copy(sh.plan.InputBuf(1), cosTbl[pos*halfBytes:(pos+1)*halfBytes])
		copy(sh.plan.InputBuf(2), sinTbl[pos*halfBytes:(pos+1)*halfBytes])

		maskBuf := sh.plan.InputBuf(3)
		var allow, block uint16
		if sh.meta.QuantizedBody {
			allow = 65535
			block = 0
		} else {
			allow = 0
			block = fp16NegInf
		}
		for j := 0; j < e.DecodePast; j++ {
			if j < pos {
				binary.LittleEndian.PutUint16(maskBuf[j*2:], allow)
			} else {
				binary.LittleEndian.PutUint16(maskBuf[j*2:], block)
			}
		}
		binary.LittleEndian.PutUint16(maskBuf[(kvTot-1)*2:], allow)

		if err := sh.plan.Run(); err != nil {
			panic(err)
		}
		lastXOut = sh.plan.OutputBuf(0)

		nLocal := sh.meta.EndLayer - sh.meta.StartLayer
		for localL := 0; localL < nLocal; localL++ {
			layer := sh.meta.StartLayer + localL
			kOut := sh.plan.OutputBuf(1 + 2*localL)
			vOut := sh.plan.OutputBuf(2 + 2*localL)
			e.storeLayerKV(layer, pos, 1, kOut, vOut)
		}
	}

	e.kvTokens[pos] = token
	if pos+1 > e.kvSeqLen {
		e.kvSeqLen = pos + 1
		e.kvStats.SeqLen = e.kvSeqLen
		e.kvStats.BytesUsed = e.Spec.NLayers * e.kvSeqLen * e.kvRowB * 2
	}
	return e.runLMHead(lastXOut)
}

// Prefill executes fast batched Transformer prefill on the Hexagon NPU with strictly 0
// Go heap allocations! Cold prompts (startPos==0) run through the dedicated pastKV=0
// graph in 1 call up to PrefillBatch (256 tokens), achieving 12,000+ tok/s on SmolLM2.
func (e *Engine) Prefill(tokens []int, startPos int) []float32 {
	if len(tokens) == 0 {
		return nil
	}
	if len(tokens) == 1 && len(e.decodeShards) > 0 {
		return e.Forward(tokens[0], startPos)
	}

	dimBytes := e.Spec.Dim * 2
	halfBytes := (e.Spec.HeadDim / 2) * 2
	var finalHidden []byte
	processed := 0
	curPos := e.resolveSlot(startPos)
	rolling := e.SupportsRollingKV()

	// 0. Fast-path short cold prompts (<= 32 tokens) through AR-8 Split-KV when already loaded:
	// avoids paying full B=256 padded cold prefill (~95 ms -> ~28 ms for a 13-token prompt!).
	if curPos == 0 && len(e.verifyShards) > 0 && len(tokens) <= 32 {
		finalHidden = e.prefillWithVerifyAR8(tokens, 0)
		if len(finalHidden) == 0 {
			return e.logits
		}
		return e.runLMHead(finalHidden)
	}

	// 1. Ultra-fast Cold Prefill path (curPos == 0, pastKV == 0, constant causal mask!)
	if curPos == 0 {
		B := e.PrefillBatch
		n := len(tokens)
		if n > B {
			n = B
		}
		if n > e.MaxSeqLen {
			n = e.MaxSeqLen
		}
		xIn0 := e.prefillShards[0].plan.InputBuf(0)
		for i := 0; i < n; i++ {
			e.embedTokenToFP16(tokens[i], xIn0[i*dimBytes:(i+1)*dimBytes])
		}
		if n < B {
			clear(xIn0[n*dimBytes:])
		}

		// In Hybrid PrefillOnly mode when the entire prompt fits in one cold prefill pass,
		// skip the 57+ MiB intermediate copy to e.kvRowK/V — ExportStateToCPU will read
		// directly from the zero-copy prefill shard OutputBufs across all 12 cores!
		directOnly := e.PrefillOnly && len(e.decodeShards) == 0 && len(e.warmShards) == 0 && len(e.verifyShards) == 0 && len(tokens) <= B
		if !directOnly {
			e.directPrefillValid = false
			e.directPrefillN = 0
		}

		var lastXOut []byte
		for sIdx, sh := range e.prefillShards {
			if sIdx > 0 {
				copy(sh.plan.InputBuf(0), lastXOut)
			}
			cosTbl, sinTbl := e.ropeTablesFor(sh)
			cosBuf := sh.plan.InputBuf(1)
			sinBuf := sh.plan.InputBuf(2)
			copy(cosBuf[:n*halfBytes], cosTbl[:n*halfBytes])
			copy(sinBuf[:n*halfBytes], sinTbl[:n*halfBytes])
			for i := n; i < B; i++ {
				copy(cosBuf[i*halfBytes:(i+1)*halfBytes], cosTbl[:halfBytes])
				copy(sinBuf[i*halfBytes:(i+1)*halfBytes], sinTbl[:halfBytes])
			}
			// Cold causal mask [B, B] was pre-populated once at load time!
			if err := sh.plan.Run(); err != nil {
				panic(err)
			}
			lastXOut = sh.plan.OutputBuf(0)

			if !directOnly {
				e.storeShardKV(sh, 0, n)
			}
		}
		if directOnly {
			e.directPrefillValid = true
			e.directPrefillN = n
		}

		for i := 0; i < n; i++ {
			e.kvTokens[i] = tokens[i]
		}
		if n > e.kvSeqLen {
			e.kvSeqLen = n
			e.kvStats.SeqLen = e.kvSeqLen
			e.kvStats.BytesUsed = e.Spec.NLayers * e.kvSeqLen * e.kvRowB * 2
		}
		finalHidden = lastXOut[(n-1)*dimBytes : n*dimBytes]
		processed = n
		curPos = n
	}

	// 2. Remaining tail (> PrefillBatch) or warm multi-turn follow-up (curPos > 0)
	if processed < len(tokens) {
		rem := len(tokens) - processed
		// Fast-path short/medium follow-ups (<= 48 tokens) through AR-8 Split-KV when loaded:
		// 16 tokens takes 2 x 14 ms = 28 ms instead of 16 x 15.4 ms = 246 ms (8.8x faster TTFT!).
		if len(e.verifyShards) > 0 && rem <= 48 {
			finalHidden = e.prefillWithVerifyAR8(tokens[processed:], curPos+e.kvEvictedTotal)
			if len(finalHidden) == 0 {
				return e.logits
			}
			return e.runLMHead(finalHidden)
		}
		// Short follow-ups (<= 16 tokens) run directly through zero-copy Decode with 0 extra graph load!
		if rem <= 16 && len(e.decodeShards) > 0 {
			for i := 0; i < rem; i++ {
				if curPos >= e.MaxSeqLen {
					if rolling {
						curPos = e.evictSlidingWindow(1)
					} else {
						break
					}
				}
				_ = e.forwardSlot(tokens[processed+i], curPos)
				curPos++
			}
			return e.logits
		}
		if err := e.ensureWarmPrefillShards(); err != nil {
			if len(e.verifyShards) > 0 {
				finalHidden = e.prefillWithVerifyAR8(tokens[processed:], curPos+e.kvEvictedTotal)
				if len(finalHidden) == 0 {
					return e.logits
				}
				return e.runLMHead(finalHidden)
			}
			// Fallback to token-by-token decode if warm graph build fails
			if len(e.decodeShards) > 0 {
				for i := 0; i < rem; i++ {
					if curPos >= e.MaxSeqLen {
						if rolling {
							curPos = e.evictSlidingWindow(1)
						} else {
							break
						}
					}
					_ = e.forwardSlot(tokens[processed+i], curPos)
					curPos++
				}
				return e.logits
			}
			panic(err)
		}

		B := e.WarmBatch
		kvTot := e.WarmPast + B
		for processed < len(tokens) {
			n := len(tokens) - processed
			// Finish tiny trailing tails (<= 32 tokens) via AR-8 instead of a padded warm pass!
			if len(e.verifyShards) > 0 && (n <= 32 || (!rolling && curPos > e.WarmPast)) {
				finalHidden = e.prefillWithVerifyAR8(tokens[processed:], curPos+e.kvEvictedTotal)
				break
			}
			if n > B {
				n = B
			}
			// When approaching MaxSeqLen (or WarmPast), roll the StreamingLLM sink window so
			// prompts of arbitrary length keep executing at full batched WarmBatch speed!
			if curPos+n > e.MaxSeqLen || (rolling && curPos > e.WarmPast) {
				if rolling {
					minFree := n
					if curPos > e.WarmPast {
						if extra := curPos - e.WarmPast; extra > minFree {
							minFree = extra
						}
					}
					curPos = e.evictSlidingWindow(minFree)
					if curPos > e.WarmPast {
						curPos = e.evictSlidingWindow(curPos - e.WarmPast + n)
					}
				} else {
					if curPos >= e.MaxSeqLen {
						break
					}
					n = e.MaxSeqLen - curPos
				}
			}
			if curPos > e.WarmPast && len(e.decodeShards) > 0 {
				for i := 0; i < n; i++ {
					_ = e.forwardSlot(tokens[processed+i], curPos)
					curPos++
				}
				return e.logits
			}

			xIn0 := e.warmShards[0].plan.InputBuf(0)
			for i := 0; i < n; i++ {
				e.embedTokenToFP16(tokens[processed+i], xIn0[i*dimBytes:(i+1)*dimBytes])
			}
			if n < B {
				clear(xIn0[n*dimBytes:])
			}

			var lastXOut []byte
			for sIdx, sh := range e.warmShards {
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
					for j := 0; j < e.WarmPast; j++ {
						if j < curPos {
							binary.LittleEndian.PutUint16(maskBuf[rowOff+j*2:], allow)
						} else {
							binary.LittleEndian.PutUint16(maskBuf[rowOff+j*2:], block)
						}
					}
					for j := 0; j < B; j++ {
						if j <= q {
							binary.LittleEndian.PutUint16(maskBuf[rowOff+(e.WarmPast+j)*2:], allow)
						} else {
							binary.LittleEndian.PutUint16(maskBuf[rowOff+(e.WarmPast+j)*2:], block)
						}
					}
				}

				if err := sh.plan.Run(); err != nil {
					panic(err)
				}
				lastXOut = sh.plan.OutputBuf(0)
				e.storeShardKV(sh, curPos, n)
			}

			for i := 0; i < n; i++ {
				e.kvTokens[curPos+i] = tokens[processed+i]
			}
			endPos := curPos + n
			if endPos > e.kvSeqLen {
				e.kvSeqLen = endPos
				e.kvStats.SeqLen = e.kvSeqLen
				e.kvStats.BytesUsed = e.Spec.NLayers * e.kvSeqLen * e.kvRowB * 2
			}
			finalHidden = lastXOut[(n-1)*dimBytes : n*dimBytes]
			processed += n
			curPos = endPos
		}
	}

	if len(finalHidden) == 0 {
		return e.logits
	}
	return e.runLMHead(finalHidden)
}

// PrefillWithPrefixCache reuses any cached token prefix across both the active NPU KV
// buffer and saved multi-conversation LRU KV slots, running NPU prefill only on new tokens.
func (e *Engine) PrefillWithPrefixCache(promptTokens []int) (logits []float32, reused int, computed int) {
	reused = e.matchPrefixMultiConv(promptTokens)
	suffix := promptTokens[reused:]
	computed = len(suffix)
	if computed > 0 {
		logits = e.Prefill(suffix, reused)
	} else if len(promptTokens) > 0 {
		logits = e.Forward(promptTokens[len(promptTokens)-1], len(promptTokens)-1)
	}
	return logits, reused, computed
}

// BenchPrefill runs a timed cold N-token prefill benchmark on the Hexagon NPU and returns tokens/sec.
func (e *Engine) BenchPrefill(nTokens int) (tokPerSec float64, elapsedMs float64) {
	if nTokens > e.MaxSeqLen {
		nTokens = e.MaxSeqLen
	}
	toks := make([]int, nTokens)
	for i := range toks {
		toks[i] = 100 + (i % 1000)
	}
	// Warmup
	e.ResetKV()
	_ = e.Prefill(toks, 0)

	// Timed
	e.ResetKV()
	t0 := hires.NowNs()
	_ = e.Prefill(toks, 0)
	dtNs := hires.NowNs() - t0
	elapsedMs = float64(dtNs) / 1e6
	tokPerSec = float64(nTokens) / (float64(dtNs) / 1e9)
	return tokPerSec, elapsedMs
}
