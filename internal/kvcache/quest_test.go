package kvcache

import (
	"math"
	"math/rand"
	"testing"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/kernel"
)

func TestQuestNEONUpperBoundParityAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(202624))
	const (
		nLayers  = 14
		maxSeq   = 1024
		nKVHeads = 4
		headDim  = 128
		seqLen   = 700
		budget   = 256
	)

	for _, dt := range []DType{DTypeF32, DTypeF16, DTypeQ8_0, DTypeTurbo4} {
		t.Run(dt.String(), func(t *testing.T) {
			cfg := Config{
				NLayers:     nLayers,
				MaxSeqLen:   maxSeq,
				NKVHeads:    nKVHeads,
				HeadDim:     headDim,
				DType:       dt,
				SinkTokens:  4,
				QuestBudget: budget,
			}
			a := arena.New(RequiredBytes(cfg) + 65536)
			c := New(a, cfg)

			kVec := make([]float32, nKVHeads*headDim)
			vVec := make([]float32, nKVHeads*headDim)
			for pos := 0; pos < seqLen; pos++ {
				c.PrepareSlot(pos+10, pos)
				for l := 0; l < nLayers; l++ {
					for i := range kVec {
						kVec[i] = float32(rng.NormFloat64()) * 0.4
						vVec[i] = float32(rng.NormFloat64()) * 0.4
					}
					// Plant a bright needle key at pos=311 (page 19) for head 2!
					if pos == 311 {
						for d := 0; d < headDim; d++ {
							kVec[2*headDim+d] = 2.5
						}
					}
					c.StoreKV(l, pos, kVec, vVec)
				}
			}

			// 1. Verify exact Quest upper bound property on anchor layer 1, head 2:
			//    s_hat(p) >= max_{t in page p} (q . k_t) * scale for ALL pages!
			qHead := make([]float32, headDim)
			for d := 0; d < headDim; d++ {
				qHead[d] = 1.0 // Strongly aligned with planted needle at pos=311 (page 19)!
			}
			scale := float32(1.0 / math.Sqrt(float64(headDim)))

			nPages := (seqLen + QuestPageSize - 1) / QuestPageSize
			pageScores := make([]float32, nPages)
			aIdx := c.QuestAnchorIdx(1)
			if aIdx != 0 {
				t.Fatalf("expected layer 1 to be anchor 0, got %d", aIdx)
			}
			baseOff := (aIdx * c.questMaxPages) * c.KVDim + 2*headDim
			kernel.QuestPageScoresF32(qHead, c.questKMin[baseOff:], c.questKMax[baseOff:], c.KVDim, headDim, nPages, scale, pageScores)

			// Compare against exact full scores on F32 (or quantized on F16/Q8/Turbo4)
			fullScores := make([]float32, seqLen)
			c.ComputeScores(1, 2, 0, seqLen, qHead, scale, 0, fullScores)
			for p := 0; p < nPages; p++ {
				pEnd := (p + 1) * QuestPageSize
				if pEnd > seqLen {
					pEnd = seqLen
				}
				maxExact := float32(math.Inf(-1))
				for pos := p * QuestPageSize; pos < pEnd; pos++ {
					if fullScores[pos] > maxExact {
						maxExact = fullScores[pos]
					}
				}
				// Allow tiny quantization slack for Turbo4/Q8; F32 must satisfy exact >=!
				tol := float32(1e-3)
				if dt == DTypeTurbo4 {
					tol = 2.0
				} else if dt == DTypeQ8_0 {
					tol = 0.25
				}
				if !(pageScores[p]+tol >= maxExact) {
					t.Fatalf("dtype=%s page=%d violated Quest upper bound: s_hat=%v < maxExact=%v", dt, p, pageScores[p], maxExact)
				}
			}

			// 2. Verify SelectQuestPages ALWAYS catches the planted needle page 19 AND keeps sorted order!
			outPages := make([]int32, nPages)
			scoreScratch := make([]float32, seqLen)
			nSel := c.SelectQuestPages(1, 2, seqLen, qHead, scale, scoreScratch, outPages)
			foundNeedle := false
			for i := 0; i < nSel; i++ {
				if i > 0 && outPages[i] <= outPages[i-1] {
					t.Fatalf("outPages not strictly ascending: %v", outPages[:nSel])
				}
				if outPages[i] == 311/QuestPageSize {
					foundNeedle = true
				}
			}
			if !foundNeedle {
				t.Fatalf("dtype=%s: SelectQuestPages missed planted needle page 19! selected=%v", dt, outPages[:nSel])
			}

			// 3. Verify ComputeScoresPages + WeightedSumVPages match exact full attention when ALL pages selected!
			allPages := make([]int32, nPages)
			for p := 0; p < nPages; p++ {
				allPages[p] = int32(p)
			}
			pageSc := make([]float32, seqLen)
			nToks := c.ComputeScoresPages(1, 2, allPages, seqLen, qHead, scale, 0, pageSc)
			if nToks != seqLen {
				t.Fatalf("ComputeScoresPages wrote %d toks, want %d", nToks, seqLen)
			}
			for i := 0; i < seqLen; i++ {
				if d := math.Abs(float64(pageSc[i] - fullScores[i])); !(d <= 1e-4) {
					t.Fatalf("dtype=%s ComputeScoresPages[%d]=%v != ComputeScores=%v (diff=%v)", dt, i, pageSc[i], fullScores[i], d)
				}
			}
			kernel.SoftmaxF32(fullScores)
			kernel.SoftmaxF32(pageSc)
			outFull := make([]float32, headDim)
			outPage := make([]float32, headDim)
			c.WeightedSumV(1, 2, 0, seqLen, fullScores, outFull)
			c.WeightedSumVPages(1, 2, allPages, seqLen, pageSc, outPage)
			for d := 0; d < headDim; d++ {
				if diff := math.Abs(float64(outPage[d] - outFull[d])); !(diff <= 1e-4) {
					t.Fatalf("dtype=%s WeightedSumVPages[%d]=%v != WeightedSumV=%v (diff=%v)", dt, d, outPage[d], outFull[d], diff)
				}
			}

			// 4. Verify strictly 0 allocs/op on SelectQuestPages + ComputeScoresPages + WeightedSumVPages!
			allocs := testing.AllocsPerRun(100, func() {
				kSel := c.SelectQuestPages(1, 2, seqLen, qHead, scale, scoreScratch, outPages)
				nt := c.ComputeScoresPages(1, 2, outPages[:kSel], seqLen, qHead, scale, 0, scoreScratch)
				kernel.SoftmaxF32(scoreScratch[:nt])
				c.WeightedSumVPages(1, 2, outPages[:kSel], seqLen, scoreScratch[:nt], outPage)
			})
			if allocs != 0 {
				t.Fatalf("dtype=%s Quest sparse attention allocated %v times/op, want strictly 0", dt, allocs)
			}
		})
	}
}
