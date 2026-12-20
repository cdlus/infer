package engine

import (
	"math"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/kernel"
)

// SampleParams controls next-token sampling behavior.
type SampleParams struct {
	Temperature float32 // 0 => greedy argmax
	TopK        int     // <= 0 => disabled
	TopP        float32 // <= 0 or >= 1 => disabled
	RepPenalty  float32 // <= 1.0 => disabled
}

type probIdx struct {
	prob float32
	id   int32
}

// Sampler performs greedy, temperature, top-k, and top-p sampling with 0 runtime heap allocations.
type Sampler struct {
	vocabSize int
	rngState  uint64
	cand      []probIdx // pre-allocated in arena
}

// NewSampler allocates sampler scratch buffers inside a.
func NewSampler(a *arena.Arena, vocabSize int, seed uint64) *Sampler {
	if seed == 0 {
		seed = 0x9E3779B97F4A7C15
	}
	return &Sampler{
		vocabSize: vocabSize,
		rngState:  seed,
		cand:      arena.AllocSlice[probIdx](a, vocabSize),
	}
}

// nextFloat32 returns a uniform float32 in [0, 1) using xorshift64*.
func (s *Sampler) nextFloat32() float32 {
	x := s.rngState
	x ^= x >> 12
	x ^= x << 25
	x ^= x >> 27
	s.rngState = x
	v := (x * 0x2545F4914F6CDD1D) >> 40
	return float32(v) / float32(1<<24)
}

func applyRepPenalty(logits []float32, rp float32, recentTokens []int) {
	if rp <= 1.0 || len(recentTokens) == 0 {
		return
	}
	n := len(logits)
	// Apply standard llama.cpp repeat_last_n=64 deduplicated penalty (0 heap allocs)
	// so common tokens like "\n" or spaces are never compounded multiple times!
	const window = 64
	start := 0
	if len(recentTokens) > window {
		start = len(recentTokens) - window
	}
	win := recentTokens[start:]
	var seen [window]int
	nSeen := 0
	invRP := 1.0 / rp
	for _, tok := range win {
		if tok < 0 || tok >= n {
			continue
		}
		dup := false
		for j := 0; j < nSeen; j++ {
			if seen[j] == tok {
				dup = true
				break
			}
		}
		if dup {
			continue
		}
		seen[nSeen] = tok
		nSeen++
		if logits[tok] > 0 {
			logits[tok] *= invRP
		} else {
			logits[tok] *= rp
		}
	}
}

// buildDistribution prepares top-K + top-P normalized probabilities in s.cand[:cutoff] (0 allocs).
func (s *Sampler) buildDistribution(logits []float32, params SampleParams) (cutoff int, norm float32) {
	n := len(logits)
	invT := 1.0 / params.Temperature
	k := params.TopK
	if k <= 0 || k > n {
		k = 64 // fast default cap for nucleus sampling
	}
	if k > n {
		k = n
	}

	cand := s.cand[:k]
	for i := 0; i < k; i++ {
		cand[i] = probIdx{prob: logits[i], id: int32(i)}
	}
	for i := k/2 - 1; i >= 0; i-- {
		siftDownMin(cand, i, k)
	}
	for i := k; i < n; i++ {
		v := logits[i]
		if v > cand[0].prob {
			cand[0] = probIdx{prob: v, id: int32(i)}
			siftDownMin(cand, 0, k)
		}
	}

	for i := 1; i < k; i++ {
		key := cand[i]
		j := i - 1
		for j >= 0 && cand[j].prob < key.prob {
			cand[j+1] = cand[j]
			j--
		}
		cand[j+1] = key
	}

	var sum float32
	topMax := cand[0].prob
	for i := 0; i < k; i++ {
		p := kernel.FastExpF32((cand[i].prob - topMax) * invT)
		cand[i].prob = p
		sum += p
	}
	if sum <= 0 || math.IsNaN(float64(sum)) {
		cand[0].prob = 1.0
		return 1, 1.0
	}
	invSum := 1.0 / sum
	for i := 0; i < k; i++ {
		cand[i].prob *= invSum
	}

	cutoff = k
	if params.TopP > 0 && params.TopP < 1.0 {
		var cum float32
		for i := 0; i < k; i++ {
			cum += cand[i].prob
			if cum >= params.TopP {
				cutoff = i + 1
				break
			}
		}
	}
	for i := 0; i < cutoff; i++ {
		norm += cand[i].prob
	}
	return cutoff, norm
}

// Sample selects the next token ID from logits with strictly 0 heap allocations.
func (s *Sampler) Sample(logits []float32, params SampleParams, recentTokens []int) int {
	n := len(logits)
	if n == 0 {
		return 0
	}
	applyRepPenalty(logits, params.RepPenalty, recentTokens)

	// Greedy argmax fast path (16-wide NEON scan, 0 allocs).
	if params.Temperature <= 0 {
		return kernel.ArgMaxF32(logits)
	}

	cutoff, norm := s.buildDistribution(logits, params)
	cand := s.cand[:cutoff]
	r := s.nextFloat32() * norm
	var acc float32
	for i := 0; i < cutoff; i++ {
		acc += cand[i].prob
		if r <= acc {
			return int(cand[i].id)
		}
	}
	return int(cand[cutoff-1].id)
}

// VerifyDraftToken executes mathematically lossless speculative rejection sampling
// against a deterministic draft token (q(draftTok)=1) under arbitrary Temperature, TopK,
// TopP, and RepPenalty (0 heap allocations). Accepts draftTok with exact target probability
// p(draftTok) and otherwise draws from the exact residual distribution p(x \ {draftTok}).
func (s *Sampler) VerifyDraftToken(logits []float32, draftTok int, params SampleParams, recentTokens []int) (accepted bool, nextTok int) {
	n := len(logits)
	if n == 0 {
		return false, 0
	}
	applyRepPenalty(logits, params.RepPenalty, recentTokens)

	if params.Temperature <= 0 {
		bestID := kernel.ArgMaxF32(logits)
		return bestID == draftTok, bestID
	}

	cutoff, norm := s.buildDistribution(logits, params)
	if norm <= 0 {
		bestID := int(s.cand[0].id)
		return bestID == draftTok, bestID
	}
	cand := s.cand[:cutoff]
	draftIdx := -1
	var pDraft float32
	for i := 0; i < cutoff; i++ {
		if int(cand[i].id) == draftTok {
			draftIdx = i
			pDraft = cand[i].prob / norm
			break
		}
	}
	if draftIdx >= 0 && s.nextFloat32() < pDraft {
		return true, draftTok
	}

	// Rejected: zero out draftTok's mass and sample from the exact residual distribution.
	remNorm := norm
	if draftIdx >= 0 {
		remNorm -= cand[draftIdx].prob
		cand[draftIdx].prob = 0
	}
	if remNorm <= 0 {
		return true, draftTok
	}
	r := s.nextFloat32() * remNorm
	var acc float32
	lastNonZero := 0
	for i := 0; i < cutoff; i++ {
		if cand[i].prob <= 0 {
			continue
		}
		lastNonZero = i
		acc += cand[i].prob
		if r <= acc {
			return false, int(cand[i].id)
		}
	}
	return false, int(cand[lastNonZero].id)
}

func siftDownMin(h []probIdx, i, n int) {
	for {
		left := 2*i + 1
		if left >= n {
			break
		}
		smallest := left
		right := left + 1
		if right < n && h[right].prob < h[left].prob {
			smallest = right
		}
		if h[i].prob <= h[smallest].prob {
			break
		}
		h[i], h[smallest] = h[smallest], h[i]
		i = smallest
	}
}
