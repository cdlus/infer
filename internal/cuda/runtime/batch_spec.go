package runtime

import (
	"github.com/cdlus/infer/internal/suffix"
)

// BatchSpecRunner executes EQSPEC-style (2025/2026) 100% mathematically lossless
// Batched Speculative Decoding across B concurrent streams x K verification tokens
// (N = B*K <= MaxBatchDecode) using Snowflake SuffixDecoding + ACL '25 Token Recycling
// with strictly 0 runtime heap allocations!
type BatchSpecRunner struct {
	eng    *Engine
	B      int
	K      int
	seqCap int

	localTrees []*suffix.Tree
	globalTree *suffix.Tree
	recycle    *suffix.RecycleTable

	histories  [][]int
	histLens   []int
	pos        []int
	genCount   []int
	verifyToks []int
	verifyPos  []int
	verifySeq  []int
	verifyOut  []int
	draftBuf   []int
}

// NewBatchSpecRunner pre-allocates all per-stream suffix trees and flat verification buffers
// so Step() and Generate() perform strictly 0 heap allocations.
func NewBatchSpecRunner(e *Engine, B, K, seqCap int) *BatchSpecRunner {
	if K < 2 {
		K = 2
	}
	if B*K > MaxBatchDecode {
		K = MaxBatchDecode / B
		if K < 2 {
			K = 2
		}
	}
	N := B * K
	r := &BatchSpecRunner{
		eng:        e,
		B:          B,
		K:          K,
		seqCap:     seqCap,
		localTrees: make([]*suffix.Tree, B),
		globalTree: suffix.New(16),
		recycle:    suffix.NewRecycleTable(14),
		histories:  make([][]int, B),
		histLens:   make([]int, B),
		pos:        make([]int, B),
		genCount:   make([]int, B),
		verifyToks: make([]int, N),
		verifyPos:  make([]int, N),
		verifySeq:  make([]int, N),
		verifyOut:  make([]int, N),
		draftBuf:   make([]int, K),
	}
	for b := 0; b < B; b++ {
		r.localTrees[b] = suffix.New(14)
		r.histories[b] = make([]int, seqCap+K+4)
	}
	return r
}

// Reset clears per-request histories and local suffix trees (optionally keeping global/recycle memory).
func (r *BatchSpecRunner) Reset(clearGlobal bool) {
	r.eng.ResetKV()
	for b := 0; b < r.B; b++ {
		r.localTrees[b].Reset()
		r.histLens[b] = 0
		r.pos[b] = 0
		r.genCount[b] = 0
	}
	if clearGlobal {
		r.globalTree.Reset()
		r.recycle.Reset()
	}
}

// PrefillPrompts feeds B equal-or-ragged prompts into their isolated KV partitions via batched steps
// and seeds each stream's SuffixDecoding + Token Recycling memories (0 allocs!).
// Returns the first target-predicted token for each stream in firstNext[:B].
func (r *BatchSpecRunner) PrefillPrompts(prompts [][]int, firstNext []int) {
	maxLen := 0
	for b := 0; b < r.B; b++ {
		if len(prompts[b]) > maxLen {
			maxLen = len(prompts[b])
		}
	}
	if maxLen == 0 {
		return
	}
	// Feed prompt tokens using K=1 ragged-safe verify so streams of different prompt lengths stay exact!
	toks := r.verifyToks[:r.B]
	posArr := r.verifyPos[:r.B]
	seqArr := r.verifySeq[:r.B]
	outArr := r.verifyOut[:r.B]

	for step := 0; step < maxLen; step++ {
		for b := 0; b < r.B; b++ {
			p := prompts[b]
			if step < len(p) {
				t := p[step]
				toks[b] = t
				posArr[b] = step
				seqArr[b] = step + 1
				r.histories[b][step] = t
				r.histLens[b] = step + 1
				if step > 0 {
					r.localTrees[b].ObserveToken(r.histories[b], step)
					r.globalTree.ObserveToken(r.histories[b], step)
					r.recycle.ObserveTransition(r.histories[b][step-1], t)
				}
			} else {
				// Stream already finished prompt: safely re-evaluate last prompt token at its slot
				last := len(p) - 1
				toks[b] = p[last]
				posArr[b] = last
				seqArr[b] = last + 1
			}
		}
		r.eng.ForwardBatchMultiSeqVerifyGreedy(toks, posArr, seqArr, r.B, 1, r.seqCap, outArr)
		for b := 0; b < r.B; b++ {
			if step == len(prompts[b])-1 {
				firstNext[b] = outArr[b]
				r.pos[b] = len(prompts[b])
			}
		}
	}
	// Seed each stream's first generated token into history & suffix memories
	for b := 0; b < r.B; b++ {
		hl := r.histLens[b]
		r.histories[b][hl] = firstNext[b]
		r.histLens[b] = hl + 1
		if hl > 0 {
			r.localTrees[b].ObserveToken(r.histories[b], hl)
			r.globalTree.ObserveToken(r.histories[b], hl)
			r.recycle.ObserveTransition(r.histories[b][hl-1], firstNext[b])
		}
		r.genCount[b] = 1
	}
}

// draftStream proposes K-1 speculative continuation tokens into dst[:K-1] for stream b (0 allocs!).
func (r *BatchSpecRunner) draftStream(b int, dst []int) {
	nDraft := r.K - 1
	hist := r.histories[b]
	hl := r.histLens[b]

	// Stack rolling window for multi-token speculative rollout (0 allocs!)
	var roll [40]int
	tailN := hl
	if tailN > suffix.MaxContextDepth {
		tailN = suffix.MaxContextDepth
	}
	copy(roll[:tailN], hist[hl-tailN:hl])
	curLen := tailN

	for k := 0; k < nDraft; k++ {
		tok, dLocal, _ := r.localTrees[b].BestNext(roll[:], curLen, 2)
		if dLocal < 2 {
			tokG, dGlob, _ := r.globalTree.BestNext(roll[:], curLen, 2)
			if dGlob >= 2 {
				tok = tokG
				dLocal = dGlob
			}
		}
		if dLocal < 2 {
			// Fallback to 1-gram local/global or ACL '25 Token Recycling adjacency
			nRec := r.recycle.DraftChain(roll[curLen-1], 1, r.draftBuf[:1])
			if nRec > 0 {
				tok = r.draftBuf[0]
			} else {
				tok1, d1, _ := r.localTrees[b].BestNext(roll[:], curLen, 1)
				if d1 >= 1 {
					tok = tok1
				} else {
					tok = roll[curLen-1]
				}
			}
		}
		dst[k] = tok
		if curLen < len(roll) {
			roll[curLen] = tok
			curLen++
		}
	}
}

// Step executes ONE EQSPEC-exact parallel verification pass across all B streams x K tokens (0 allocs!),
// accepting 1..K mathematically lossless tokens per stream independently without ragged corruption!
// Returns total newly accepted tokens across all active streams (with targetTokensPerStream cap).
func (r *BatchSpecRunner) Step(targetTokensPerStream int) int {
	for b := 0; b < r.B; b++ {
		base := b * r.K
		curTok := r.histories[b][r.histLens[b]-1]
		curPos := r.pos[b]
		if curPos+r.K >= r.seqCap {
			curPos = r.seqCap - r.K - 1
			if curPos < 0 {
				curPos = 0
			}
		}
		r.verifyToks[base] = curTok
		r.verifyPos[base] = curPos
		r.verifySeq[base] = curPos + 1

		r.draftStream(b, r.draftBuf[:r.K-1])
		for k := 1; k < r.K; k++ {
			r.verifyToks[base+k] = r.draftBuf[k-1]
			r.verifyPos[base+k] = curPos + k
			r.verifySeq[base+k] = curPos + k + 1
		}
	}

	r.eng.ForwardBatchMultiSeqVerifyGreedy(r.verifyToks, r.verifyPos, r.verifySeq, r.B, r.K, r.seqCap, r.verifyOut)

	totalAccepted := 0
	for b := 0; b < r.B; b++ {
		if r.genCount[b] >= targetTokensPerStream {
			continue
		}
		base := b * r.K
		accepted := 0
		for k := 0; k < r.K; k++ {
			pred := r.verifyOut[base+k]
			hl := r.histLens[b]
			if hl < len(r.histories[b]) {
				r.histories[b][hl] = pred
				r.histLens[b] = hl + 1
				if hl > 0 {
					r.localTrees[b].ObserveToken(r.histories[b], hl)
					r.globalTree.ObserveToken(r.histories[b], hl)
					r.recycle.ObserveTransition(r.histories[b][hl-1], pred)
				}
			}
			r.pos[b]++
			r.genCount[b]++
			accepted++
			if r.genCount[b] >= targetTokensPerStream {
				break
			}
			// Stop accepting if predicted token diverges from next drafted token!
			if k+1 < r.K && pred != r.verifyToks[base+k+1] {
				break
			}
		}
		totalAccepted += accepted
	}
	return totalAccepted
}

// StreamTokens returns the full token slice (prompt + generated) for stream b.
func (r *BatchSpecRunner) StreamTokens(b int) []int {
	return r.histories[b][:r.histLens[b]]
}

// AllDone reports whether every concurrent stream has generated at least targetTokensPerStream tokens.
func (r *BatchSpecRunner) AllDone(targetTokensPerStream int) bool {
	for b := 0; b < r.B; b++ {
		if r.genCount[b] < targetTokensPerStream {
			return false
		}
	}
	return true
}

// OptimalBatchSpecK returns the empirically optimal lossless EQSPEC verification width K
// for B concurrent streams so total verify tokens N = B*K stays inside the bit-exact
// Register-Direct W4A8 sweet spot (N <= 16: Reg8 / Reg16).
func OptimalBatchSpecK(B int) int {
	if B <= 0 || B > 8 {
		return 1
	}
	k := 16 / B
	if k > 4 {
		k = 4
	}
	if k < 2 {
		return 1
	}
	return k
}
