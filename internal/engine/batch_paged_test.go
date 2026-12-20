package engine

import (
	"math"
	"os"
	"runtime"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
)

func TestForwardBatchPagedMatchesSingleStreamAndZeroAlloc(t *testing.T) {
	modelPath := "../../models/SmolLM2-135M-Instruct-Q8_0.gguf"
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model %s not present", modelPath)
	}
	f, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	p := pool.New(0)
	defer p.Close()
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(f, hw, p, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(f, hw, mp, 256)
	if err != nil {
		t.Fatal(err)
	}
	eng, err := NewWithOptions(plan, p, Options{Seed: 42, KVDType: kvcache.DTypeF16, SinkTokens: 4})
	if err != nil {
		t.Fatal(err)
	}

	// Create PagedPool + RadixTree
	kvLayers := plan.Spec.NumAttnLayers
	if kvLayers <= 0 {
		kvLayers = plan.NLayers
	}
	pagedPool, err := kvcache.NewPagedPool(kvcache.PagedConfig{
		NLayers:   kvLayers,
		NumBlocks: 64,
		NKVHeads:  plan.NKVHeads,
		HeadDim:   plan.HeadDim,
		DType:     kvcache.DTypeF16,
	})
	if err != nil {
		t.Fatal(err)
	}

	// Build 8 distinct sequences (sharing a 16-token prefix block + diverging at token 16..20!)
	const B = 8
	prompts := make([][]int, B)
	for s := 0; s < B; s++ {
		prompts[s] = make([]int, 20)
		for i := 0; i < 16; i++ {
			prompts[s][i] = 100 + i // shared system prefix block!
		}
		for i := 16; i < 20; i++ {
			prompts[s][i] = 500 + s*30 + i
		}
	}

	// 1. Reference single-stream logits for each of the 8 sequences
	refLogits := make([][]float32, B)
	for s := 0; s < B; s++ {
		eng.ResetKV()
		lg := eng.Prefill(prompts[s], 0)
		refLogits[s] = append([]float32(nil), lg...)
	}

	// 2. Shared-prefix Paged + Radix execution:
	// First prefill the shared 16-token prefix block ONCE into block0, commit to RadixTree!
	rt := kvcache.NewRadixTree(pagedPool)
	sharedBlk, _ := pagedPool.AllocBlock()
	sharedTable := []int32{sharedBlk}
	prefillReqs := make([]PagedTokenInput, 16)
	for i := 0; i < 16; i++ {
		prefillReqs[i] = PagedTokenInput{
			TokenID:    prompts[0][i],
			Pos:        i,
			BlockTable: sharedTable,
			WriteBlock: sharedBlk,
			WriteSlot:  i,
			WantLogits: false,
		}
	}
	eng.ForwardBatchPaged(pagedPool, prefillReqs)
	rt.Insert(prompts[0][:16], sharedTable)
	pagedPool.DecRef(sharedBlk)

	// Now all 8 concurrent sequences match the shared prefix block (0 recomputation!) and prefill
	// only their 4 unique suffix tokens simultaneously in ONE batched ForwardBatchPaged call!
	seqTables := make([][]int32, B)
	seqNodes := make([]int32, B)
	batchLogits := make([][]float32, B)
	suffixReqs := make([]PagedTokenInput, 0, B*4)
	for s := 0; s < B; s++ {
		seqTables[s] = make([]int32, 4)
		m, nd := rt.MatchPrefix(prompts[s], seqTables[s])
		if m != 1 {
			t.Fatalf("seq %d expected 1 shared prefix block, got %d", s, m)
		}
		seqNodes[s] = nd
		blk1, _ := pagedPool.AllocBlock()
		seqTables[s][1] = blk1
		batchLogits[s] = make([]float32, plan.VocabSize)
		for i := 16; i < 20; i++ {
			suffixReqs = append(suffixReqs, PagedTokenInput{
				TokenID:    prompts[s][i],
				Pos:        i,
				BlockTable: seqTables[s],
				WriteBlock: blk1,
				WriteSlot:  i - 16,
				WantLogits: i == 19,
				OutLogits:  batchLogits[s],
			})
		}
	}
	eng.ForwardBatchPaged(pagedPool, suffixReqs)

	// Verify exact top-1 token match & tiny numerical diff across ALL 8 concurrent sequences!
	for s := 0; s < B; s++ {
		var maxDiff float64
		bestRef, bestGot := 0, 0
		for v := 0; v < plan.VocabSize; v++ {
			if refLogits[s][v] > refLogits[s][bestRef] {
				bestRef = v
			}
			if batchLogits[s][v] > batchLogits[s][bestGot] {
				bestGot = v
			}
			if d := math.Abs(float64(batchLogits[s][v] - refLogits[s][v])); d > maxDiff {
				maxDiff = d
			}
		}
		if bestGot != bestRef {
			t.Fatalf("seq %d argmax mismatch: got=%d want=%d (maxDiff=%.4f)", s, bestGot, bestRef, maxDiff)
		}
		if maxDiff > 0.25 {
			t.Fatalf("seq %d max logit diff too large: %.4f", s, maxDiff)
		}
	}

	// 3. Benchmark B=8 concurrent decode steps + prove STRICTLY 0 runtime heap allocations!
	decodeReqs := make([]PagedTokenInput, B)
	for s := 0; s < B; s++ {
		decodeReqs[s] = PagedTokenInput{
			TokenID:    200 + s,
			Pos:        20,
			BlockTable: seqTables[s],
			WriteBlock: seqTables[s][1],
			WriteSlot:  4,
			WantLogits: true,
			OutLogits:  batchLogits[s],
		}
	}
	// Warmup
	eng.ForwardBatchPaged(pagedPool, decodeReqs)

	const steps = 8
	runtime.GC()
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	t0 := hires.NowNs()
	for step := 0; step < steps; step++ {
		for s := 0; s < B; s++ {
			pos := 20 + step
			decodeReqs[s].Pos = pos
			decodeReqs[s].WriteBlock = seqTables[s][pos/kvcache.PageBlockSize]
			decodeReqs[s].WriteSlot = pos % kvcache.PageBlockSize
		}
		eng.ForwardBatchPaged(pagedPool, decodeReqs)
	}
	dtSec := float64(hires.NowNs()-t0) / 1e9
	runtime.ReadMemStats(&m1)
	tps := float64(B*steps) / dtSec
	t.Logf("PASS B=%d Paged+Radix CPU Decode: %.1f tok/s aggregate (%.1f tok/s/stream) | Mallocs=%d TotalAlloc=%d B NumGC=%d",
		B, tps, tps/B, m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
	if m1.Mallocs-m0.Mallocs != 0 {
		t.Fatalf("ForwardBatchPaged B=%d allocated %d times, want 0", B, m1.Mallocs-m0.Mallocs)
	}

	for s := 0; s < B; s++ {
		rt.Unlock(seqNodes[s])
		pagedPool.DecRef(seqTables[s][0])
		pagedPool.DecRef(seqTables[s][1])
	}
}
