package kvcache

import (
	"math"
	"math/rand"
	"testing"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/kernel"
)

func TestPagedPoolAndAttentionMatchesContiguous(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	const (
		nLayers  = 2
		nKVHeads = 3
		headDim  = 64
		seqLen   = 41 // spans 3 physical pages (16 + 16 + 9)
	)
	for _, dt := range []DType{DTypeF16, DTypeF32} {
		// Reference contiguous KV cache
		cfg := Config{NLayers: nLayers, MaxSeqLen: 64, NKVHeads: nKVHeads, HeadDim: headDim, DType: dt}
		a := arena.New(RequiredBytes(cfg))
		ref := New(a, cfg)

		// PagedPool
		pool, err := NewPagedPool(PagedConfig{
			NLayers: nLayers, NumBlocks: 16, NKVHeads: nKVHeads, HeadDim: headDim, DType: dt,
		})
		if err != nil {
			t.Fatalf("NewPagedPool(%s): %v", dt, err)
		}

		// Allocate 3 non-contiguous pages (interleave dummy allocations to verify non-sequential blockIDs!)
		var blockTable [3]int32
		d0, _ := pool.AllocBlock()
		blockTable[0], _ = pool.AllocBlock()
		d1, _ := pool.AllocBlock()
		blockTable[1], _ = pool.AllocBlock()
		blockTable[2], _ = pool.AllocBlock()
		pool.DecRef(d0)
		pool.DecRef(d1)

		kvDim := nKVHeads * headDim
		kVec := make([]float32, kvDim)
		vVec := make([]float32, kvDim)
		for pos := 0; pos < seqLen; pos++ {
			blkID := blockTable[pos/PageBlockSize]
			slot := pos % PageBlockSize
			for l := 0; l < nLayers; l++ {
				for i := range kVec {
					kVec[i] = (rng.Float32() - 0.5) * 2.0
					vVec[i] = (rng.Float32() - 0.5) * 2.0
				}
				ref.StoreKV(l, pos, kVec, vVec)
				pool.StoreToken(blkID, slot, l, kVec, vVec)
			}
		}

		q := make([]float32, headDim)
		for i := range q {
			q[i] = (rng.Float32() - 0.5) * 1.5
		}
		scale := float32(1.0 / math.Sqrt(float64(headDim)))
		scoresRef := make([]float32, seqLen)
		scoresPaged := make([]float32, seqLen)
		outRef := make([]float32, headDim)
		outPaged := make([]float32, headDim)

		for l := 0; l < nLayers; l++ {
			for h := 0; h < nKVHeads; h++ {
				ref.ComputeScores(l, h, 0, seqLen, q, scale, 0, scoresRef)
				kernel.SoftmaxF32(scoresRef)
				for i := range outRef {
					outRef[i] = 0
				}
				ref.WeightedSumV(l, h, 0, seqLen, scoresRef, outRef)
				pool.AttentionHeadPaged(l, h, blockTable[:], seqLen, q, scale, 0, 0, scoresPaged, outPaged)
				for i := 0; i < headDim; i++ {
					if diff := math.Abs(float64(outPaged[i] - outRef[i])); diff > 1e-4 {
						t.Fatalf("dt=%s layer=%d head=%d i=%d paged=%v ref=%v diff=%v",
							dt, l, h, i, outPaged[i], outRef[i], diff)
					}
				}
			}
		}

		// Zero-allocation proof for StoreToken + AttentionHeadPaged
		allocs := testing.AllocsPerRun(50, func() {
			pool.StoreToken(blockTable[0], 0, 0, kVec, vVec)
			pool.AttentionHeadPaged(0, 0, blockTable[:], seqLen, q, scale, 0, 0, scoresPaged, outPaged)
		})
		if allocs != 0 {
			t.Fatalf("dt=%s PagedPool hot path allocs=%v want 0", dt, allocs)
		}
	}
}

func TestRadixTreePrefixSharingLockingAndLRUEvictionZeroAlloc(t *testing.T) {
	pool, err := NewPagedPool(PagedConfig{
		NLayers: 2, NumBlocks: 6, NKVHeads: 2, HeadDim: 32, DType: DTypeF16,
	})
	if err != nil {
		t.Fatal(err)
	}
	rt := NewRadixTree(pool)

	// Build shared system prompt (32 tokens = 2 blocks) + two distinct user suffixes (16 tokens each = 1 block)
	sysA := make([]int, 48) // blocks 0, 1 (shared), 2 (user A)
	sysB := make([]int, 48) // blocks 0, 1 (shared), 2 (user B)
	for i := 0; i < 32; i++ {
		sysA[i] = 100 + i
		sysB[i] = 100 + i
	}
	for i := 32; i < 48; i++ {
		sysA[i] = 500 + i
		sysB[i] = 900 + i
	}

	// Request A allocates 3 blocks and inserts into RadixTree
	var blkA [4]int32
	for i := 0; i < 3; i++ {
		id, ok := pool.AllocBlock()
		if !ok {
			t.Fatalf("alloc %d failed", i)
		}
		blkA[i] = id
	}
	if ins := rt.Insert(sysA, blkA[:3]); ins != 3 {
		t.Fatalf("Insert A = %d want 3", ins)
	}
	// Request A finishes and releases its own refs -> RadixTree still owns 3 blocks (refCount=1 each)
	for i := 0; i < 3; i++ {
		pool.DecRef(blkA[i])
	}
	if pool.FreeBlocks() != 3 {
		t.Fatalf("free blocks after A cached = %d want 3", pool.FreeBlocks())
	}

	// Request B matches the 2 shared system-prompt blocks with 0 recomputation!
	var matchedB [4]int32
	mB, nodeB := rt.MatchPrefix(sysB, matchedB[:])
	if mB != 2 {
		t.Fatalf("MatchPrefix B = %d blocks want 2", mB)
	}
	if matchedB[0] != blkA[0] || matchedB[1] != blkA[1] {
		t.Fatalf("shared blocks mismatch: got %v want [%d %d]", matchedB[:2], blkA[0], blkA[1])
	}
	// Branch [0->1] is locked while B is active; only leaf A[2] can be evicted!
	ev := rt.EvictLRU(2)
	if ev != 1 {
		t.Fatalf("EvictLRU while B locked = %d want 1 (only unlocked leaf A[2])", ev)
	}
	if pool.FreeBlocks() != 4 {
		t.Fatalf("free blocks after evicting A[2] = %d want 4", pool.FreeBlocks())
	}

	// Unlock B & drop its refs -> now ALL remaining cached blocks can be evicted cleanly back to 6 free!
	rt.Unlock(nodeB)
	for i := 0; i < mB; i++ {
		pool.DecRef(matchedB[i])
	}
	if ev2 := rt.EvictLRU(10); ev2 != 2 {
		t.Fatalf("EvictLRU after unlock = %d want 2", ev2)
	}
	if pool.FreeBlocks() != 6 {
		t.Fatalf("free blocks after full eviction = %d want 6 (leak!)", pool.FreeBlocks())
	}

	// Zero-allocation proof across MatchPrefix + Insert + Unlock + EvictLRU
	allocs := testing.AllocsPerRun(50, func() {
		var tmp [4]int32
		id0, _ := pool.AllocBlock()
		id1, _ := pool.AllocBlock()
		tmp[0], tmp[1] = id0, id1
		rt.Insert(sysA[:32], tmp[:2])
		pool.DecRef(id0)
		pool.DecRef(id1)
		m, nd := rt.MatchPrefix(sysB, tmp[:])
		rt.Unlock(nd)
		for i := 0; i < m; i++ {
			pool.DecRef(tmp[i])
		}
		rt.EvictLRU(2)
	})
	if allocs != 0 {
		t.Fatalf("RadixTree lifecycle allocs=%v want 0", allocs)
	}
}
