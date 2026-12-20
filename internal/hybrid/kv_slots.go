package hybrid

import "github.com/cdlus/infer/internal/kvcache"

const (
	hybridMaxKVSlots      = 4
	hybridMinSaveSlotToks = 16
	hybridMaxKVSlotsBytes = 512 << 20 // Cap total saved multi-conversation KV snapshot RAM at 512 MiB
)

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

func (e *Engine) clearKVSlots() {
	for i := range e.kvSlots {
		e.kvSlots[i].SeqLen = 0
	}
}

func (e *Engine) saveActiveCPUKVToSlot() {
	kv := e.CPU.KV
	if kv == nil || kv.EvictedTotal > 0 || kv.SeqLen < hybridMinSaveSlotToks {
		return
	}
	if len(e.kvSlots) == 0 {
		e.kvSlots = make([]kvcache.Snapshot, hybridMaxKVSlots)
	}

	activeToks := kv.Tokens()
	targetIdx := -1
	bestOverlap := 0
	for i := range e.kvSlots {
		sl := &e.kvSlots[i]
		if sl.SeqLen == 0 {
			continue
		}
		ov := 0
		lim := sl.SeqLen
		if len(activeToks) < lim {
			lim = len(activeToks)
		}
		for ov < lim && sl.Tokens[ov] == activeToks[ov] {
			ov++
		}
		if ov >= hybridMinSaveSlotToks && ov > bestOverlap {
			bestOverlap = ov
			targetIdx = i
		}
	}
	if targetIdx < 0 {
		oldestUse := ^uint64(0)
		for i := range e.kvSlots {
			if e.kvSlots[i].SeqLen == 0 {
				targetIdx = i
				break
			}
			if e.kvSlots[i].LastUse < oldestUse {
				oldestUse = e.kvSlots[i].LastUse
				targetIdx = i
			}
		}
	}

	sl := &e.kvSlots[targetIdx]
	kv.SaveSnapshot(sl)
	e.kvSlotClock++
	sl.LastUse = e.kvSlotClock

	// Enforce total saved snapshot RAM cap via LRU eviction (never evicting targetIdx).
	for {
		totalBytes := 0
		oldestIdx := -1
		oldestUse := ^uint64(0)
		for i := range e.kvSlots {
			if e.kvSlots[i].SeqLen == 0 {
				continue
			}
			totalBytes += e.kvSlots[i].ByteSize()
			if i != targetIdx && e.kvSlots[i].LastUse < oldestUse {
				oldestUse = e.kvSlots[i].LastUse
				oldestIdx = i
			}
		}
		if totalBytes <= hybridMaxKVSlotsBytes || oldestIdx < 0 {
			break
		}
		e.kvSlots[oldestIdx] = kvcache.Snapshot{}
	}
}

// matchCPUKVMultiConv checks both the active CPU KV cache and saved multi-conversation LRU
// snapshots so switching between chats in Open WebUI on 32K Hybrid preserves prefix KV caches!
func (e *Engine) matchCPUKVMultiConv(promptTokens []int) int {
	kv := e.CPU.KV
	activeMatch := 0
	if kv.EvictedTotal == 0 {
		activeMatch = prefixMatchLen(kv.Tokens(), kv.SeqLen, promptTokens)
	}

	bestSlot := -1
	bestSlotMatch := activeMatch
	for i := range e.kvSlots {
		sl := &e.kvSlots[i]
		if sl.SeqLen == 0 {
			continue
		}
		m := prefixMatchLen(sl.Tokens, sl.SeqLen, promptTokens)
		if m > bestSlotMatch {
			bestSlotMatch = m
			bestSlot = i
		}
	}

	if bestSlot >= 0 {
		// Pin bestSlot before saving active KV so LRU eviction never drops it.
		e.kvSlotClock++
		e.kvSlots[bestSlot].LastUse = e.kvSlotClock
		if kv.SeqLen >= hybridMinSaveSlotToks {
			e.saveActiveCPUKVToSlot()
		}
		kv.RestoreSnapshot(&e.kvSlots[bestSlot], bestSlotMatch)
		kv.RecordPrefixHit(bestSlotMatch)
		return bestSlotMatch
	}

	if kv.SeqLen >= hybridMinSaveSlotToks && activeMatch < hybridMinSaveSlotToks {
		e.saveActiveCPUKVToSlot()
	}
	return kv.MatchPrefix(promptTokens)
}
