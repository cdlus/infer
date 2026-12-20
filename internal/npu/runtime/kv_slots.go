package runtime

import "unsafe"

const (
	npuMaxKVSlots      = 8
	npuMinSaveSlotToks = 16
	npuMaxKVSlotsBytes = 512 << 20 // Cap total saved multi-conversation KV snapshot RAM at 512 MiB
)

// kvConvSlot stores a snapshot of one conversation's NPU KV state in unified RAM so
// switching chats in Open WebUI (or background title/tag tasks) never evicts an active
// conversation's KV cache. Restoring a slot takes ~1-3 ms in parallel vs ~450 ms re-prefill!
type kvConvSlot struct {
	tokens  []int
	seqLen  int
	rowK    [][]byte
	rowV    [][]byte
	lastUse uint64
}

type kvRestoreTask struct {
	e     *Engine
	slot  *kvConvSlot
	count int
}

func runKVRestoreWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	t := (*kvRestoreTask)(arg)
	e := t.e
	sl := t.slot
	nLayers := e.Spec.NLayers
	startL := (workerID * nLayers) / numWorkers
	endL := ((workerID + 1) * nLayers) / numWorkers
	if startL >= endL {
		return
	}
	nBytes := t.count * e.kvRowB
	for l := startL; l < endL; l++ {
		dstK := e.kvRowK[l][:nBytes]
		dstV := e.kvRowV[l][:nBytes]
		copy(dstK, sl.rowK[l][:nBytes])
		copy(dstV, sl.rowV[l][:nBytes])
		if len(e.warmShards) > 0 {
			e.scatterToShards(e.warmShards, e.WarmPast, l, 0, t.count, dstK, dstV)
		}
		if len(e.decodeShards) > 0 {
			e.scatterToShards(e.decodeShards, e.DecodePast, l, 0, t.count, dstK, dstV)
		}
		if len(e.verifyShards) > 0 {
			e.scatterToShards(e.verifyShards, e.DecodePast, l, 0, t.count, dstK, dstV)
		}
	}
}

func prefixMatchLen(cached []int, cachedLen int, prompt []int) int {
	maxM := cachedLen
	if len(prompt)-1 < maxM {
		maxM = len(prompt) - 1
	}
	if maxM <= 0 {
		return 0
	}
	m := 0
	for m < maxM && cached[m] == prompt[m] {
		m++
	}
	return m
}

// clearKVSlots drops all saved conversation snapshots (called by explicit ResetKV).
func (e *Engine) clearKVSlots() {
	for i := range e.kvSlots {
		e.kvSlots[i].seqLen = 0
	}
}

// saveActiveKVToSlot snapshots the current active NPU KV conversation into an LRU slot
// (updating an existing slot that shares the same conversation prefix, or replacing the LRU slot).
func (e *Engine) saveActiveKVToSlot() {
	e.flushDirectPrefillKV()
	// Skip snapshotting windows that underwent StreamingLLM eviction (their slot indices
	// no longer align with prefix indices [4..] of a raw multi-turn prompt).
	if e.kvEvictedTotal > 0 {
		return
	}
	n := e.kvSeqLen
	if n < npuMinSaveSlotToks {
		return
	}
	if len(e.kvSlots) == 0 {
		e.kvSlots = make([]kvConvSlot, npuMaxKVSlots)
	}

	// Prefer updating a slot that is already a prefix/descendant of this conversation
	// (avoids duplicating the same chat across multiple slots as turns grow!).
	targetIdx := -1
	bestOverlap := 0
	for i := range e.kvSlots {
		sl := &e.kvSlots[i]
		if sl.seqLen == 0 {
			continue
		}
		ov := 0
		lim := sl.seqLen
		if n < lim {
			lim = n
		}
		for ov < lim && sl.tokens[ov] == e.kvTokens[ov] {
			ov++
		}
		if ov >= npuMinSaveSlotToks && ov > bestOverlap {
			bestOverlap = ov
			targetIdx = i
		}
	}
	if targetIdx < 0 {
		// Pick first free slot or least-recently-used slot.
		oldestUse := ^uint64(0)
		for i := range e.kvSlots {
			if e.kvSlots[i].seqLen == 0 {
				targetIdx = i
				break
			}
			if e.kvSlots[i].lastUse < oldestUse {
				oldestUse = e.kvSlots[i].lastUse
				targetIdx = i
			}
		}
	}

	sl := &e.kvSlots[targetIdx]
	nBytes := n * e.kvRowB
	if cap(sl.tokens) < n {
		sl.tokens = make([]int, n)
	} else {
		sl.tokens = sl.tokens[:n]
	}
	copy(sl.tokens, e.kvTokens[:n])

	if len(sl.rowK) != e.Spec.NLayers {
		sl.rowK = make([][]byte, e.Spec.NLayers)
		sl.rowV = make([][]byte, e.Spec.NLayers)
	}
	for l := 0; l < e.Spec.NLayers; l++ {
		if cap(sl.rowK[l]) < nBytes {
			sl.rowK[l] = make([]byte, nBytes)
			sl.rowV[l] = make([]byte, nBytes)
		} else {
			sl.rowK[l] = sl.rowK[l][:nBytes]
			sl.rowV[l] = sl.rowV[l][:nBytes]
		}
		copy(sl.rowK[l], e.kvRowK[l][:nBytes])
		copy(sl.rowV[l], e.kvRowV[l][:nBytes])
	}
	sl.seqLen = n
	e.kvSlotClock++
	sl.lastUse = e.kvSlotClock

	// Enforce total saved snapshot RAM budget by evicting oldest LRU slots (never evicting targetIdx).
	bytesPerTok := e.Spec.NLayers * e.kvRowB * 2
	for {
		totalBytes := 0
		oldestIdx := -1
		oldestUse := ^uint64(0)
		for i := range e.kvSlots {
			if e.kvSlots[i].seqLen == 0 {
				continue
			}
			totalBytes += e.kvSlots[i].seqLen * bytesPerTok
			if i != targetIdx && e.kvSlots[i].lastUse < oldestUse {
				oldestUse = e.kvSlots[i].lastUse
				oldestIdx = i
			}
		}
		if totalBytes <= npuMaxKVSlotsBytes || oldestIdx < 0 {
			break
		}
		e.kvSlots[oldestIdx] = kvConvSlot{}
	}
}

// restoreKVFromSlot loads [0..count) from sl into active NPU KV buffers in parallel.
func (e *Engine) restoreKVFromSlot(sl *kvConvSlot, count int) {
	if count <= 0 {
		return
	}
	e.directPrefillValid = false
	e.directPrefillN = 0
	e.kvEvictedTotal = 0
	copy(e.kvTokens[:count], sl.tokens[:count])
	e.kvRestoreTask = kvRestoreTask{e: e, slot: sl, count: count}
	if e.lmPool != nil && count >= 16 && e.Spec.NLayers >= 4 {
		e.lmPool.Run(e.lmThreads, runKVRestoreWorker, unsafe.Pointer(&e.kvRestoreTask))
	} else {
		runKVRestoreWorker(0, 1, unsafe.Pointer(&e.kvRestoreTask))
	}
	e.kvSeqLen = count
	e.kvStats.SeqLen = count
	e.kvStats.BytesUsed = e.Spec.NLayers * count * e.kvRowB * 2
	e.kvSlotClock++
	sl.lastUse = e.kvSlotClock
}

// matchPrefixMultiConv checks both the active NPU KV buffer and all saved multi-conversation
// LRU slots, transparently saving/swapping conversations so switching chats or running
// background title/tag tasks never evicts an active conversation's prefix KV cache!
func (e *Engine) matchPrefixMultiConv(promptTokens []int) int {
	activeMatch := 0
	if e.kvEvictedTotal == 0 {
		activeMatch = prefixMatchLen(e.kvTokens, e.kvSeqLen, promptTokens)
	}

	bestSlot := -1
	bestSlotMatch := activeMatch
	for i := range e.kvSlots {
		sl := &e.kvSlots[i]
		if sl.seqLen == 0 {
			continue
		}
		m := prefixMatchLen(sl.tokens, sl.seqLen, promptTokens)
		if m > bestSlotMatch {
			bestSlotMatch = m
			bestSlot = i
		}
	}

	if bestSlot >= 0 {
		// Pin bestSlot before saving active KV so LRU replacement can never evict bestSlot!
		e.kvSlotClock++
		e.kvSlots[bestSlot].lastUse = e.kvSlotClock
		if e.kvSeqLen >= npuMinSaveSlotToks {
			e.saveActiveKVToSlot()
		}
		e.restoreKVFromSlot(&e.kvSlots[bestSlot], bestSlotMatch)
		e.kvStats.PrefixHits++
		e.kvStats.PrefixTokens += bestSlotMatch
		return bestSlotMatch
	}

	// If a brand-new conversation arrived (tiny overlap with active KV) and active KV holds
	// a real conversation, snapshot active KV into an LRU slot before rolling back!
	if e.kvSeqLen >= npuMinSaveSlotToks && activeMatch < npuMinSaveSlotToks {
		e.saveActiveKVToSlot()
	}

	// If only a tiny <= SinkTokens prefix matched on a medium/long prompt, rollback to 0
	// so cold B=256 prefill handles the first 256 tokens in 1 fast call instead of warm chunks.
	if activeMatch > 0 && activeMatch <= e.SinkTokens && len(promptTokens) >= 64 {
		activeMatch = 0
	}

	if activeMatch > 0 {
		e.kvStats.PrefixHits++
		e.kvStats.PrefixTokens += activeMatch
	}
	e.RollbackKV(activeMatch)
	return activeMatch
}
