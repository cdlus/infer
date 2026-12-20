package kvcache

import (
	"math"
	"testing"

	"github.com/cdlus/infer/internal/arena"
)

func TestKVCacheF16F32Q8PrefixAndSlidingWindowZeroAlloc(t *testing.T) {
	for _, dt := range []DType{DTypeF32, DTypeF16, DTypeQ8_0, DTypeTurbo4} {
		const headDim = 64
		const nKVHeads = 2
		kvDim := nKVHeads * headDim
		cfg := Config{
			NLayers:    2,
			MaxSeqLen:  16,
			NKVHeads:   nKVHeads,
			HeadDim:    headDim,
			DType:      dt,
			SinkTokens: 4,
		}
		a := arena.New(RequiredBytes(cfg) + 4096)
		c := New(a, cfg)

		// Fill 10 tokens
		kVec := make([]float32, kvDim)
		vVec := make([]float32, kvDim)
		for pos := 0; pos < 10; pos++ {
			slot := c.PrepareSlot(100+pos, pos)
			for i := range kVec {
				kVec[i] = float32(pos)*0.1 + float32(i)*0.005
				vVec[i] = float32(pos)*0.2 - float32(i)*0.005
			}
			c.StoreKV(0, slot, kVec, vVec)
			c.StoreKV(1, slot, kVec, vVec)
		}

		// Verify dot & axpy accuracy
		q := make([]float32, headDim)
		for i := range q {
			q[i] = 1.0
		}
		gotDot := c.DotKey(0, 5, 0, q)
		wantDot := float32(0)
		for i := 0; i < headDim; i++ {
			wantDot += 0.5 + float32(i)*0.005
		}
		tol := 0.05
		if dt == DTypeQ8_0 {
			tol = 0.25
		} else if dt == DTypeTurbo4 {
			tol = 2.0 // 4-bit Lloyd-Max (~4% on sum=42.08)
		}
		if math.Abs(float64(gotDot-wantDot)) > tol {
			t.Fatalf("%s DotKey = %v, want %v", dt, gotDot, wantDot)
		}

		// Prefix match test: matching first 6 tokens should reuse 6 and truncate divergent tail!
		prompt := []int{100, 101, 102, 103, 104, 105, 999, 888}
		reused := c.MatchPrefix(prompt)
		if reused != 6 {
			t.Fatalf("%s MatchPrefix = %d, want 6", dt, reused)
		}
		if c.SeqLen != 6 {
			t.Fatalf("%s SeqLen after MatchPrefix = %d, want 6", dt, c.SeqLen)
		}

		// Sliding window eviction test past MaxSeqLen=16 with BOTH monotonic logical pos++ and SetRoPE!
		c.SetRoPE(10000.0, headDim, true, nil)
		evStart := c.Stats().Evictions
		for pos := 6; pos < 26; pos++ {
			slot := c.PrepareSlot(200+pos, pos)
			c.StoreKV(0, slot, kVec, vVec)
		}
		// 20 new tokens past MaxSeqLen=16 with drop=3 should evict a bounded number of times (NOT every step!)
		evs := c.Stats().Evictions - evStart
		if evs == 0 || evs > 6 {
			t.Fatalf("%s expected bounded rolling evictions (1..6) for monotonic pos++ past MaxSeqLen, got %d", dt, evs)
		}
		// Verify first 4 sink tokens (100..103) survived eviction!
		for i := 0; i < 4; i++ {
			if c.tokens[i] != 100+i {
				t.Fatalf("%s sink token[%d]=%d, want %d", dt, i, c.tokens[i], 100+i)
			}
		}

		// Verify Snapshot save & bit-exact restore (0 allocs on restore!)
		c.Reset()
		for pos := 0; pos < 8; pos++ {
			sl := c.PrepareSlot(300+pos, pos)
			c.StoreKV(0, sl, kVec, vVec)
			c.StoreKV(1, sl, kVec, vVec)
		}
		var snap Snapshot
		c.SaveSnapshot(&snap)
		refDot := c.DotKey(0, 5, 0, q)
		c.Reset()
		restoreAllocs := testing.AllocsPerRun(5, func() {
			c.RestoreSnapshot(&snap, 8)
		})
		if restoreAllocs != 0 {
			t.Fatalf("%s RestoreSnapshot allocated %v times/op, want 0", dt, restoreAllocs)
		}
		gotSnapDot := c.DotKey(0, 5, 0, q)
		if gotSnapDot != refDot {
			t.Fatalf("%s RestoreSnapshot DotKey mismatch: got %v want %v", dt, gotSnapDot, refDot)
		}

		// Strictly 0 allocations on runtime hot path!
		outHead := make([]float32, headDim)
		allocs := testing.AllocsPerRun(500, func() {
			c.StoreKV(0, 3, kVec, vVec)
			_ = c.DotKey(0, 3, 0, q)
			c.AxpyVal(0, 3, 0, 0.5, outHead)
		})
		if allocs != 0 {
			t.Fatalf("%s runtime KV ops allocated %v times/op, want 0", dt, allocs)
		}
		t.Logf("PASS %s KV Cache: BytesTotal=%d B, DotKey=%.3f (want=%.3f), 0 allocs/op", dt, c.Stats().BytesTotal, gotDot, wantDot)
	}
}
