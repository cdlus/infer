package kvcache

// RadixStats tracks live SGLang-style RadixAttention prefix-tree performance with 0 allocations.
type RadixStats struct {
	ActiveNodes       int
	CachedBlocks      int
	TotalLookups      int64
	PrefixHits        int64
	TotalPromptTokens int64
	CachedTokens      int64
	EvictedBlocks     int64
}

// radixNode is a fixed-size, zero-allocation node in the block-aligned Radix Tree.
// Each non-root node owns exactly one immutable 16-token KV page (PageBlockSize tokens).
type radixNode struct {
	tokens     [PageBlockSize]int
	hash       uint64
	blockID    int32
	parent     int32
	childCount int32
	lockRef    int32 // >0 while any active request depends on this prefix branch (cannot be evicted!)
	lastUsed   uint64
	inUse      bool
}

type radixSlot struct {
	parent int32
	hash   uint64
	nodeID int32 // -1 = empty, -2 = tombstone
}

// RadixTree implements a strictly zero-allocation SGLang-style RadixAttention prefix cache
// directly over a PagedPool.
//
// Features:
//   - Block-aligned 16-token nodes (immutable physical KV blocks -> zero-copy multi-request sharing!)
//   - O(promptBlocks) longest-prefix matching via open-addressed hash table + exact token verification
//   - Branch reference locking (Lock/Unlock) so in-flight requests' prefixes are never evicted
//   - Deterministic LRU leaf eviction returning physical KV blocks cleanly to PagedPool
type RadixTree struct {
	pool     *PagedPool
	nodes    []radixNode
	freeList []int32
	freeTop  int
	table    []radixSlot
	tableMsk uint64
	clock    uint64

	activeNodes   int
	totalLookups  int64
	prefixHits    int64
	totalPrompts  int64
	cachedTokens  int64
	evictedBlocks int64
}

// NewRadixTree creates a pre-allocated RadixTree sized to index up to pool.TotalBlocks() cached pages.
// After initialization, MatchPrefix, Insert, Unlock, and EvictLRU perform 0 heap allocations.
func NewRadixTree(pool *PagedPool) *RadixTree {
	// Node 0 is the permanent root; nodes 1..maxNodes hold cached KV blocks.
	maxNodes := pool.TotalBlocks() + 2
	// Power-of-2 hash table sized >= 4x maxNodes to keep load factor <= 0.25 even with tombstones.
	capPow2 := 64
	for capPow2 < maxNodes*4 {
		capPow2 <<= 1
	}
	rt := &RadixTree{
		pool:     pool,
		nodes:    make([]radixNode, maxNodes),
		freeList: make([]int32, maxNodes-1),
		freeTop:  maxNodes - 1,
		table:    make([]radixSlot, capPow2),
		tableMsk: uint64(capPow2 - 1),
	}
	// Initialize root node 0
	rt.nodes[0] = radixNode{blockID: -1, parent: -1, inUse: true}
	for i := 0; i < maxNodes-1; i++ {
		rt.freeList[i] = int32(maxNodes - 1 - i)
	}
	for i := range rt.table {
		rt.table[i].nodeID = -1
	}
	return rt
}

// hashBlock computes a fast 64-bit FNV-1a hash of a 16-token block.
func hashBlock(toks []int) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	h := uint64(offset64)
	for i := 0; i < PageBlockSize; i++ {
		v := uint64(toks[i])
		h ^= v & 0xff
		h *= prime64
		h ^= (v >> 8) & 0xff
		h *= prime64
		h ^= (v >> 16) & 0xff
		h *= prime64
		h ^= (v >> 24) & 0xff
		h *= prime64
	}
	return h
}

func (rt *RadixTree) mixSlot(parent int32, hash uint64) uint64 {
	return (hash ^ (uint64(parent+1) * 0x9e3779b97f4a7c15)) & rt.tableMsk
}

func (rt *RadixTree) findChild(parent int32, toks []int, hash uint64) int32 {
	idx := rt.mixSlot(parent, hash)
	for probes := 0; probes < len(rt.table); probes++ {
		sl := &rt.table[idx]
		if sl.nodeID == -1 {
			return -1
		}
		if sl.nodeID >= 0 && sl.parent == parent && sl.hash == hash {
			nd := &rt.nodes[sl.nodeID]
			if nd.inUse && tokensEqual16(&nd.tokens, toks) {
				return sl.nodeID
			}
		}
		idx = (idx + 1) & rt.tableMsk
	}
	return -1
}

func (rt *RadixTree) insertTable(parent int32, hash uint64, nodeID int32) {
	idx := rt.mixSlot(parent, hash)
	for probes := 0; probes < len(rt.table); probes++ {
		sl := &rt.table[idx]
		if sl.nodeID < 0 {
			sl.parent = parent
			sl.hash = hash
			sl.nodeID = nodeID
			return
		}
		idx = (idx + 1) & rt.tableMsk
	}
}

func (rt *RadixTree) removeTable(parent int32, hash uint64, nodeID int32) {
	idx := rt.mixSlot(parent, hash)
	for probes := 0; probes < len(rt.table); probes++ {
		sl := &rt.table[idx]
		if sl.nodeID == -1 {
			return
		}
		if sl.nodeID == nodeID && sl.parent == parent && sl.hash == hash {
			sl.nodeID = -2 // tombstone
			return
		}
		idx = (idx + 1) & rt.tableMsk
	}
}

func tokensEqual16(a *[PageBlockSize]int, b []int) bool {
	for i := 0; i < PageBlockSize; i++ {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// MatchPrefix finds the longest cached block-aligned prefix of promptTokens, always leaving
// at least 1 uncached token so the engine computes fresh logits for the final prompt token.
//
// Matched physical blockIDs are written into dstBlocks (up to len(dstBlocks)), each matched
// block's PagedPool RefCount is incremented (zero-copy sharing!), and the matched tree branch
// is locked via lockRef++ until Unlock(lastNodeID) is called. Strictly 0 heap allocations!
func (rt *RadixTree) MatchPrefix(promptTokens []int, dstBlocks []int32) (matchedBlocks int, lastNodeID int32) {
	rt.totalLookups++
	rt.totalPrompts += int64(len(promptTokens))
	rt.clock++

	// Leave at least 1 token uncached so prefill produces final logits.
	maxComplete := (len(promptTokens) - 1) / PageBlockSize
	if maxComplete > len(dstBlocks) {
		maxComplete = len(dstBlocks)
	}
	if maxComplete <= 0 {
		return 0, 0
	}

	cur := int32(0)
	for b := 0; b < maxComplete; b++ {
		chunk := promptTokens[b*PageBlockSize : (b+1)*PageBlockSize]
		h := hashBlock(chunk)
		child := rt.findChild(cur, chunk, h)
		if child < 0 {
			break
		}
		nd := &rt.nodes[child]
		nd.lastUsed = rt.clock
		nd.lockRef++
		rt.pool.IncRef(nd.blockID)
		dstBlocks[b] = nd.blockID
		matchedBlocks++
		cur = child
	}
	if matchedBlocks > 0 {
		rt.prefixHits++
		rt.cachedTokens += int64(matchedBlocks * PageBlockSize)
	}
	return matchedBlocks, cur
}

// Unlock releases the lockRef pins acquired along the path from lastNodeID back to root.
// Call this once the request finishes (after optionally calling Insert). Strictly 0 allocs!
func (rt *RadixTree) Unlock(lastNodeID int32) {
	cur := lastNodeID
	for cur > 0 {
		nd := &rt.nodes[cur]
		if nd.lockRef > 0 {
			nd.lockRef--
		}
		cur = nd.parent
	}
}

// Insert commits complete 16-token blocks of a prompt/sequence into the RadixTree so future
// requests sharing any prefix reuse the KV pages with zero recomputation.
//
// If a block prefix already exists in the tree (e.g., concurrent requests computed the same
// new prefix simultaneously), Insert keeps the existing cached node and leaves the caller's
// duplicate block unreferenced by the tree. Otherwise, it increments pool.IncRef(blockID)
// so the tree retains ownership even after the request frees its own references.
// Returns the number of newly cached blocks inserted. Strictly 0 allocs!
func (rt *RadixTree) Insert(tokens []int, blocks []int32) (inserted int) {
	nComplete := len(tokens) / PageBlockSize
	if nComplete > len(blocks) {
		nComplete = len(blocks)
	}
	if nComplete <= 0 {
		return 0
	}
	rt.clock++
	cur := int32(0)
	for b := 0; b < nComplete; b++ {
		chunk := tokens[b*PageBlockSize : (b+1)*PageBlockSize]
		h := hashBlock(chunk)
		child := rt.findChild(cur, chunk, h)
		if child >= 0 {
			rt.nodes[child].lastUsed = rt.clock
			cur = child
			continue
		}
		if rt.freeTop <= 0 {
			// Node pool full; evict 1 unlocked LRU leaf if possible.
			if rt.EvictLRU(1) == 0 || rt.freeTop <= 0 {
				break
			}
		}
		rt.freeTop--
		nid := rt.freeList[rt.freeTop]
		nd := &rt.nodes[nid]
		copy(nd.tokens[:], chunk)
		nd.hash = h
		nd.blockID = blocks[b]
		nd.parent = cur
		nd.childCount = 0
		nd.lockRef = 0
		nd.lastUsed = rt.clock
		nd.inUse = true

		rt.nodes[cur].childCount++
		rt.insertTable(cur, h, nid)
		rt.pool.IncRef(blocks[b])
		rt.activeNodes++
		inserted++
		cur = nid
	}
	return inserted
}

// EvictLRU evicts up to neededBlocks least-recently-used unlocked leaf nodes from the RadixTree,
// releasing their physical KV pages back to PagedPool. Returns the number of blocks evicted.
// Strictly 0 heap allocations!
func (rt *RadixTree) EvictLRU(neededBlocks int) (evicted int) {
	for evicted < neededBlocks {
		bestID := int32(-1)
		bestTime := ^uint64(0)
		for i := 1; i < len(rt.nodes); i++ {
			nd := &rt.nodes[i]
			if nd.inUse && nd.childCount == 0 && nd.lockRef == 0 {
				if nd.lastUsed < bestTime {
					bestTime = nd.lastUsed
					bestID = int32(i)
				}
			}
		}
		if bestID < 0 {
			break
		}
		nd := &rt.nodes[bestID]
		parent := nd.parent
		rt.removeTable(parent, nd.hash, bestID)
		if parent >= 0 {
			rt.nodes[parent].childCount--
		}
		rt.pool.DecRef(nd.blockID)
		nd.inUse = false
		nd.blockID = -1
		nd.parent = -1
		rt.freeList[rt.freeTop] = bestID
		rt.freeTop++
		rt.activeNodes--
		rt.evictedBlocks++
		evicted++
	}
	return evicted
}

// Stats returns a zero-allocation snapshot of RadixAttention cache hit rate and occupancy.
func (rt *RadixTree) Stats() RadixStats {
	return RadixStats{
		ActiveNodes:       rt.activeNodes,
		CachedBlocks:      rt.activeNodes,
		TotalLookups:      rt.totalLookups,
		PrefixHits:        rt.prefixHits,
		TotalPromptTokens: rt.totalPrompts,
		CachedTokens:      rt.cachedTokens,
		EvictedBlocks:     rt.evictedBlocks,
	}
}
