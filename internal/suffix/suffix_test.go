package suffix

import "testing"

func TestSuffixDecodingFrequencyAdaptiveAndZeroAlloc(t *testing.T) {
	ds := NewDualSpeculator()

	// 1. Test frequency-weighted disambiguation (repeated branch where A->B->C occurs 3x vs A->B->Z 1x!)
	// Linear backward scan would blindly pick the LAST occurrence (Z), whereas SuffixDecoding picks C (75% prob)!
	seq := []int{
		10, 20, 30, 40, 50, // C=30 (1)
		99,
		10, 20, 30, 40, 50, // C=30 (2)
		98,
		10, 20, 30, 40, 50, // C=30 (3)
		97,
		10, 20, 888, 999, // Z=888 (1, most recent!)
		96,
		10, 20, // Current suffix!
	}
	ds.ObservePrompt(seq)

	var out [16]int
	n, d := ds.Draft(seq, len(seq), 12, out[:])
	if n < 3 || d < 2 {
		t.Fatalf("expected >=3 draft tokens with matchDepth>=2, got n=%d d=%d out=%v", n, d, out[:n])
	}
	if out[0] != 30 || out[1] != 40 || out[2] != 50 {
		t.Fatalf("expected frequency-weighted winner [30 40 50], got %v", out[:n])
	}
	t.Logf("PASS Frequency Disambiguation: picked 75%% path %v (depth=%d) instead of stale 25%% tail!", out[:n], d)

	// 2. Test Adaptive MAX_SPEC = alpha * matchLen:
	// Short 2-token match -> capped around int(2.5*2)=5; long 6-token match -> up to 15!
	longSeq := []int{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 999, 1, 2, 3, 4, 5, 6}
	ds.ResetRequest()
	ds.ObservePrompt(longSeq)
	nLong, dLong := ds.Draft(longSeq, len(longSeq), 15, out[:])
	if dLong != 6 || nLong < 12 {
		t.Fatalf("expected deep adaptive speculation for 6-gram match, got d=%d n=%d out=%v", dLong, nLong, out[:nLong])
	}
	t.Logf("PASS Adaptive MAX_SPEC: 6-gram match speculated %d tokens: %v", nLong, out[:nLong])

	// 3. Test Global Cross-Turn Memory persistence after ResetRequest()!
	ds.ResetRequest()
	if ds.Req.Size() != 0 {
		t.Fatalf("expected Req tree cleared after ResetRequest, got %d", ds.Req.Size())
	}
	newPrompt := []int{500, 501, 1, 2, 3, 4, 5, 6} // Never appeared in new request, ONLY in Global tree!
	ds.ObservePrompt(newPrompt)
	nGlob, dGlob := ds.Draft(newPrompt, len(newPrompt), 15, out[:])
	if dGlob < 6 || nGlob < 10 || out[0] != 7 {
		t.Fatalf("expected Global cross-turn hit starting with 7, got d=%d n=%d out=%v", dGlob, nGlob, out[:nGlob])
	}
	t.Logf("PASS Global Cross-Turn Suffix Memory: recovered %d tokens from prior turn after ResetRequest!", nGlob)

	// 4. Strictly 0 heap allocations on Observe + Draft + ResetRequest!
	hist := make([]int, 0, 64)
	hist = append(hist, longSeq...)
	allocs := testing.AllocsPerRun(500, func() {
		ds.ResetRequest()
		ds.ObservePrompt(hist)
		ds.ObserveToken(hist, len(hist)-1)
		_, _ = ds.Draft(hist, len(hist), 15, out[:])
	})
	if allocs != 0 {
		t.Fatalf("SuffixDecoding allocated %v times/op, want strictly 0", allocs)
	}
	t.Log("PASS Zero-Allocation Proof: ResetRequest + ObservePrompt + ObserveToken + Draft = 0 allocs/op!")
}

func TestTokenRecyclingAndZeroAlloc(t *testing.T) {
	ds := NewDualSpeculator()

	// Feed top-k candidates from prior target LM-Head passes (no >=2-gram suffix match!)
	ds.ObserveTopK(100, []int{200, 201, 202, 203})
	ds.ObserveTopK(200, []int{300, 301})
	ds.ObserveTopK(300, []int{400})
	// Introduce a cycle 400 -> 200 to verify cycle guard stops cleanly
	ds.ObserveTopK(400, []int{200})

	var out [8]int
	hist := []int{777, 100}
	n, d := ds.Draft(hist, len(hist), 8, out[:])
	if d != 1 || n != 3 || out[0] != 200 || out[1] != 300 || out[2] != 400 {
		t.Fatalf("expected recycled chain [200 300 400] with depth=1, got n=%d d=%d out=%v", n, d, out[:n])
	}

	// Verify ResetRequest preserves RecycleTable (cross-turn adjacency memory!)
	ds.ResetRequest()
	if ds.Recycle.Size() != 4 {
		t.Fatalf("expected RecycleTable preserved across ResetRequest, got size=%d", ds.Recycle.Size())
	}

	// Verify Reset clears RecycleTable in O(nUsed) with 0 allocs
	cands := []int{200, 201, 202, 203}
	allocs := testing.AllocsPerRun(500, func() {
		ds.Recycle.Reset()
		ds.ObserveTopK(100, cands)
		ds.ObserveTopK(200, cands)
		_, _ = ds.Draft(hist, len(hist), 4, out[:])
	})
	if allocs != 0 {
		t.Fatalf("Token Recycling allocated %v times/op, want strictly 0", allocs)
	}
	t.Logf("PASS Token Recycling: chained %v (depth=%d), cycle-safe, 0 allocs/op!", out[:n], d)
}
