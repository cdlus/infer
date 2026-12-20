package suffix

// =========================================================================
// Token Recycling (ACL 2025, "Turning Trash into Treasure"):
// Zero-Allocation Flat Open-Addressed Token Adjacency Matrix
//
// Stores the top-K predicted next tokens (including runner-up candidates that
// standard decoding discards) for recently seen token IDs in a compact flat
// array (< 1 MiB, 0 pointers, 0 runtime allocations, O(used) Reset).
// Complements SuffixDecoding when no >=2-gram suffix match exists!
// =========================================================================

const (
	// RecycleTopK is the number of recycled candidate next tokens stored per token ID.
	RecycleTopK = 4

	// DefaultRecyclePow2 is the flat open-addressed capacity (16,384 token keys, ~512 KiB).
	DefaultRecyclePow2 = 14
	recycleMaxProbes   = 12
)

type recycleSlot struct {
	key   int32
	cands [RecycleTopK]int32
	nCand uint8
	used  uint8
	_pad  [2]byte
}

// RecycleTable is a fixed-capacity, zero-allocation adjacency table for Token Recycling.
type RecycleTable struct {
	slots     []recycleSlot
	mask      uint32
	usedSlots []uint32
	nUsed     int
}

// NewRecycleTable allocates a zero-alloc Token Recycling table with (1 << capPow2) slots.
func NewRecycleTable(capPow2 int) *RecycleTable {
	if capPow2 < 10 {
		capPow2 = DefaultRecyclePow2
	}
	if capPow2 > 17 {
		capPow2 = 17
	}
	sz := 1 << uint(capPow2)
	return &RecycleTable{
		slots:     make([]recycleSlot, sz),
		mask:      uint32(sz - 1),
		usedSlots: make([]uint32, sz),
	}
}

// Reset clears all active entries in O(nUsed) time with 0 heap allocations.
func (r *RecycleTable) Reset() {
	for i := 0; i < r.nUsed; i++ {
		r.slots[r.usedSlots[i]] = recycleSlot{}
	}
	r.nUsed = 0
}

// Size returns the number of distinct token keys currently tracked.
func (r *RecycleTable) Size() int { return r.nUsed }

//go:inline
func hashTok(tok int32) uint32 {
	x := uint64(uint32(tok)) * 0x9E3779B185EBCA87
	x ^= x >> 33
	x *= 0xFF51AFD7ED558CCD
	x ^= x >> 33
	return uint32(x)
}

func (r *RecycleTable) findOrInsert(key int32) *recycleSlot {
	maxLoad := (len(r.slots) * 85) / 100
	h := hashTok(key) & r.mask
	for p := 0; p < recycleMaxProbes; p++ {
		idx := (h + uint32(p)) & r.mask
		sl := &r.slots[idx]
		if sl.used == 0 {
			if r.nUsed >= maxLoad {
				return nil
			}
			sl.used = 1
			sl.key = key
			r.usedSlots[r.nUsed] = idx
			r.nUsed++
			return sl
		}
		if sl.key == key {
			return sl
		}
	}
	// Table full/probed out: overwrite slot 0 of probe sequence cleanly (LRU-like eviction, 0 allocs)
	sl := &r.slots[h]
	sl.key = key
	sl.nCand = 0
	return sl
}

func (r *RecycleTable) find(key int32) *recycleSlot {
	h := hashTok(key) & r.mask
	for p := 0; p < recycleMaxProbes; p++ {
		idx := (h + uint32(p)) & r.mask
		sl := &r.slots[idx]
		if sl.used == 0 {
			return nil
		}
		if sl.key == key {
			return sl
		}
	}
	return nil
}

// ObserveTopK records the ordered top-k predicted next tokens for `prevTok` (0 allocs).
// Calling this with the runner-up candidates from each target LM-Head pass implements
// Token Recycling (ACL 2025) with zero extra model forward passes!
func (r *RecycleTable) ObserveTopK(prevTok int, topCands []int) {
	if r == nil || prevTok < 0 || len(topCands) == 0 {
		return
	}
	sl := r.findOrInsert(int32(prevTok))
	if sl == nil {
		return
	}
	n := len(topCands)
	if n > RecycleTopK {
		n = RecycleTopK
	}
	for i := 0; i < n; i++ {
		sl.cands[i] = int32(topCands[i])
	}
	sl.nCand = uint8(n)
}

// ObserveTransition promotes an observed ground-truth transition prevTok -> nextTok to slot 0 (0 allocs).
func (r *RecycleTable) ObserveTransition(prevTok, nextTok int) {
	if r == nil || prevTok < 0 || nextTok < 0 {
		return
	}
	sl := r.findOrInsert(int32(prevTok))
	if sl == nil {
		return
	}
	nt := int32(nextTok)
	// If already present, bubble to slot 0
	for i := 0; i < int(sl.nCand); i++ {
		if sl.cands[i] == nt {
			for j := i; j > 0; j-- {
				sl.cands[j] = sl.cands[j-1]
			}
			sl.cands[0] = nt
			return
		}
	}
	// Shift right and insert at slot 0
	limit := int(sl.nCand)
	if limit >= RecycleTopK {
		limit = RecycleTopK - 1
	} else {
		sl.nCand++
	}
	for j := limit; j > 0; j-- {
		sl.cands[j] = sl.cands[j-1]
	}
	sl.cands[0] = nt
}

// BestNext returns the highest-priority recycled candidate following `tok` (0 allocs).
func (r *RecycleTable) BestNext(tok int) (nextTok int, ok bool) {
	if r == nil || tok < 0 {
		return 0, false
	}
	sl := r.find(int32(tok))
	if sl == nil || sl.nCand == 0 {
		return 0, false
	}
	return int(sl.cands[0]), true
}

// DraftChain greedily chains recycled predictions starting from `seedTok` into draftOut[:maxK]
// while avoiding immediate self-loops (tok -> tok -> tok). Returns count drafted (0 allocs).
func (r *RecycleTable) DraftChain(seedTok int, maxK int, draftOut []int) int {
	if r == nil || maxK <= 0 || len(draftOut) == 0 {
		return 0
	}
	if maxK > len(draftOut) {
		maxK = len(draftOut)
	}
	cur := seedTok
	n := 0
	for n < maxK {
		nxt, ok := r.BestNext(cur)
		if !ok {
			break
		}
		// Prevent trivial cycles (self-loop or repeating any token already in this short chain)
		if nxt == seedTok || nxt == cur {
			break
		}
		dup := false
		for j := 0; j < n; j++ {
			if draftOut[j] == nxt {
				dup = true
				break
			}
		}
		if dup {
			break
		}
		draftOut[n] = nxt
		n++
		cur = nxt
	}
	return n
}
