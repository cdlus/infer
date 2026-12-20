package runtime

import (
	"math"
	"sort"
	"time"
)

// SpecStats tracks lossless speculative decoding efficiency and timing breakdown.
type SpecStats struct {
	TokensGenerated int
	Rounds          int
	DraftProposed   int
	DraftAccepted   int
	DraftNs         int64
	VerifyNs        int64
	TotalNs         int64
}

// AcceptRate returns the fraction of drafted tokens accepted by the target verifier [0..1].
func (s SpecStats) AcceptRate() float64 {
	if s.DraftProposed == 0 {
		return 0
	}
	return float64(s.DraftAccepted) / float64(s.DraftProposed)
}

// TokensPerRound returns the mean number of exact target tokens emitted per verification round.
func (s SpecStats) TokensPerRound() float64 {
	if s.Rounds == 0 {
		return 0
	}
	return float64(s.TokensGenerated) / float64(s.Rounds)
}

// TokPerSec returns effective output tokens per second over the decode loop.
func (s SpecStats) TokPerSec() float64 {
	if s.TotalNs <= 0 {
		return 0
	}
	return float64(s.TokensGenerated) / (float64(s.TotalNs) / 1e9)
}

func argmaxSlice(vals []float32) int {
	bestI := 0
	bestV := vals[0]
	for i := 1; i < len(vals); i++ {
		if vals[i] > bestV {
			bestV = vals[i]
			bestI = i
		}
	}
	return bestI
}

// SpeculativeDecodeGreedy runs zero-allocation dual-model lossless greedy speculative decoding on CUDA.
// Both target and draft engines are reset and prefilled on prompt, then draft proposes specK tokens via
// CUDA Graphs and target verifies all specK+1 tokens in a single parallel Tensor Core pass (reading
// target weights and LM-head ONLY ONCE per round!).
// If outBuf has capacity >= maxNewTokens, zero heap allocations occur during the entire decode loop.
func SpeculativeDecodeGreedy(
	target, draft *Engine,
	prompt []int,
	maxNewTokens, specK int,
	stopCheck func(int) bool,
	outBuf []int,
) ([]int, SpecStats) {
	out := outBuf[:0]
	if len(prompt) == 0 || maxNewTokens <= 0 {
		return out, SpecStats{}
	}
	target.ResetKV()
	draft.ResetKV()

	tLogits := target.Prefill(prompt, 0)
	firstTok := argmaxSlice(tLogits)
	_ = draft.Prefill(prompt, 0)

	out = append(out, firstTok)
	if len(out) >= maxNewTokens || (stopCheck != nil && stopCheck(firstTok)) {
		return out, SpecStats{TokensGenerated: len(out)}
	}

	return SpeculativeDecodeContinueWithPrompt(target, draft, prompt, len(prompt), firstTok, maxNewTokens, specK, true, true, stopCheck, out)
}

// SpeculativeDecodeContinue runs the zero-alloc dual-model speculative decode loop starting after
// both target and draft have been prefilled through [0..startPos-1] and firstTok is ready to be fed at startPos.
// out must already contain any previously emitted tokens (e.g. firstTok); decode stops when len(out) == maxNewTokens.
func SpeculativeDecodeContinue(
	target, draft *Engine,
	startPos, firstTok int,
	maxNewTokens, specK int,
	stopCheck func(int) bool,
	out []int,
) ([]int, SpecStats) {
	return SpeculativeDecodeContinueWithPrompt(target, draft, nil, startPos, firstTok, maxNewTokens, specK, false, false, stopCheck, out)
}

// SpeculativeDecodeContinueWithPrompt runs zero-alloc dual-model lossless speculative decoding with:
//   - Optional 0ms Prompt/History Suffix + Lookahead N-Gram Pool pre-drafting (skips draft model on hits!)
//   - Unified lazy draftKVPos parallel catch-up via CUDA-Graphed draft.VerifyBatchGreedy (fuses full-accept
//     draft sync [draftBuf[k-1], bonus] into 1 pass, saving 1 full draft step whenever all k tokens match!)
//   - Optional Dynamic Acceptance-Adaptive K (ramps up on high-agreement spans, tightens down on uncertain spans)
func SpeculativeDecodeContinueWithPrompt(
	target, draft *Engine,
	prompt []int,
	startPos, firstTok int,
	maxNewTokens, specK int,
	adaptive, useSuffixPool bool,
	stopCheck func(int) bool,
	out []int,
) ([]int, SpecStats) {
	if specK < 1 {
		specK = 4
	}
	if specK > MaxSpecVerify-1 {
		specK = MaxSpecVerify - 1
	}

	var stats SpecStats
	var draftBuf [MaxSpecVerify]int
	var verifyIn [MaxSpecVerify]int
	var verifyOut [MaxSpecVerify]int
	var catchupIn [MaxSpecVerify]int
	var catchupOut [MaxSpecVerify]int

	// Zero-alloc history window covering recent prompt + all generated tokens (for suffix match & lazy draft catch-up)
	var histBuf [4096]int
	histOffset := 0
	hLen := 0
	if len(prompt) > 0 {
		pStart := 0
		if len(prompt) > 2048 {
			pStart = len(prompt) - 2048
		}
		histOffset = startPos - (len(prompt) - pStart)
		copy(histBuf[:], prompt[pStart:])
		hLen = len(prompt) - pStart
	} else {
		histOffset = startPos
	}
	appendHist := func(tok int) {
		if hLen >= len(histBuf) {
			copy(histBuf[:2048], histBuf[2048:])
			histOffset += 2048
			hLen -= 2048
		}
		histBuf[hLen] = tok
		hLen++
	}
	appendHist(firstTok)

	pos := startPos
	draftKVPos := startPos
	lastTok := firstTok
	curK := specK
	maxNeuralK := DecodeBurstSize
	if specK > maxNeuralK {
		maxNeuralK = specK
	}
	if maxNeuralK > MaxSpecVerify-1 {
		maxNeuralK = MaxSpecVerify - 1
	}
	maxSeq := target.maxSeqLen
	if draft.maxSeqLen < maxSeq {
		maxSeq = draft.maxSeqLen
	}

	tStart := time.Now()

	for len(out) < maxNewTokens && pos < maxSeq-1 {
		remaining := maxNewTokens - len(out)
		if remaining == 1 {
			tV := time.Now()
			nextTok := target.ForwardGreedy(lastTok, pos)
			stats.VerifyNs += time.Since(tV).Nanoseconds()
			stats.Rounds++
			out = append(out, nextTok)
			stats.TokensGenerated++
			break
		}

		maxAvail := remaining - 1
		if pos+maxAvail+1 >= maxSeq {
			maxAvail = maxSeq - pos - 2
		}
		if maxAvail > MaxSpecVerify-1 {
			maxAvail = MaxSpecVerify - 1
		}
		if maxAvail <= 0 {
			tV := time.Now()
			nextTok := target.ForwardGreedy(lastTok, pos)
			stats.VerifyNs += time.Since(tV).Nanoseconds()
			stats.Rounds++
			out = append(out, nextTok)
			appendHist(nextTok)
			stats.TokensGenerated++
			pos++
			lastTok = nextTok
			if stopCheck != nil && stopCheck(nextTok) {
				break
			}
			continue
		}

		// 1. Optional 0ms High-Precision Suffix pre-draft (requires >=3-token exact suffix match so we
		//    never hijack the neural drafter with noisy 1-2 token common-word bigrams!)
		k := 0
		usedSuffix := false
		if useSuffixPool && hLen >= 5 {
			sufMax := maxAvail
			if sufMax > 12 {
				sufMax = 12
			}
			kSuf := matchSuffixDraftMinGram(histBuf[:hLen], 3, sufMax, draftBuf[:])
			if kSuf >= 3 {
				k = kSuf
				usedSuffix = true
			}
		}

		// 2. Neural Draft (with unified lazy draftKVPos parallel catch-up + single cuGraphLaunch DraftBurstGreedy!)
		if !usedSuffix {
			k = curK
			if k > maxAvail {
				k = maxAvail
			}
			tD := time.Now()
			lag := pos - draftKVPos
			if lag > 0 {
				// Catch up draft KV [draftKVPos .. pos] in parallel via CUDA-Graphed VerifyBatchGreedy!
				// Handles BOTH full-accept sync (lag==1 -> 1 fused 2-tok pass!) AND post-suffix lag in 1 weight read!
				dPos := draftKVPos
				for dPos <= pos {
					chunk := pos - dPos + 1
					if chunk > MaxSpecVerify {
						chunk = MaxSpecVerify
					}
					for i := 0; i < chunk; i++ {
						catchupIn[i] = histBuf[(dPos+i)-histOffset]
					}
					draft.VerifyBatchGreedy(catchupIn[:chunk], dPos, catchupOut[:chunk])
					dPos += chunk
				}
				// catchupOut[last] is the draft prediction after lastTok at pos!
				lastChunk := (pos - draftKVPos + 1) % MaxSpecVerify
				if lastChunk == 0 {
					lastChunk = MaxSpecVerify
				}
				draftBuf[0] = catchupOut[lastChunk-1]
				draftKVPos = pos + 1
				if k > 1 {
					remDraft := k - 1
					if remDraft <= DecodeBurstSize {
						draft.DraftBurstGreedy(draftBuf[0], pos+1, remDraft, draftBuf[1:k])
					} else {
						cur := draftBuf[0]
						for i := 0; i < remDraft; i++ {
							cur = draft.ForwardGreedy(cur, pos+1+i)
							draftBuf[1+i] = cur
						}
					}
					draftKVPos = pos + k
				}
			} else {
				if k <= DecodeBurstSize {
					draft.DraftBurstGreedy(lastTok, pos, k, draftBuf[:k])
				} else {
					cur := lastTok
					dPos := pos
					for i := 0; i < k; i++ {
						dTok := draft.ForwardGreedy(cur, dPos)
						draftBuf[i] = dTok
						cur = dTok
						dPos++
					}
				}
				draftKVPos = pos + k
			}
			stats.DraftNs += time.Since(tD).Nanoseconds()
		}
		stats.DraftProposed += k

		// 3. Verify all k+1 tokens in ONE CUDA-Graphed parallel target pass!
		verifyIn[0] = lastTok
		for i := 0; i < k; i++ {
			verifyIn[i+1] = draftBuf[i]
		}
		tV := time.Now()
		target.VerifyBatchGreedy(verifyIn[:k+1], pos, verifyOut[:k+1])
		stats.VerifyNs += time.Since(tV).Nanoseconds()
		stats.Rounds++

		// 4. Accept longest matching prefix + 1 exact bonus/correction token
		accepted := 0
		stopped := false
		for accepted < k && verifyOut[accepted] == draftBuf[accepted] {
			tok := draftBuf[accepted]
			out = append(out, tok)
			appendHist(tok)
			stats.TokensGenerated++
			stats.DraftAccepted++
			accepted++
			if stopCheck != nil && stopCheck(tok) {
				stopped = true
				break
			}
			if len(out) >= maxNewTokens {
				stopped = true
				break
			}
		}

		newPos := pos + accepted + 1
		if !stopped {
			bonus := verifyOut[accepted]
			out = append(out, bonus)
			appendHist(bonus)
			stats.TokensGenerated++
			lastTok = bonus
			if stopCheck != nil && stopCheck(bonus) {
				stopped = true
			}
		}

		// 5. Dynamic Acceptance-Adaptive K update (fast ramp on streaks, gentle -1 shrink on misses!)
		if adaptive && !usedSuffix {
			if accepted == k {
				curK += 2
				if curK > maxNeuralK {
					curK = maxNeuralK
				}
			} else if accepted >= k-1 && k >= 2 {
				curK++
				if curK > maxNeuralK {
					curK = maxNeuralK
				}
			} else if accepted == 0 || accepted*2 < k {
				curK--
				if curK < 2 {
					curK = 2
				}
			}
		}

		// 6. Rewind KV caches to exact accepted boundary (O(1) zero GPU work! Full-accept draft sync is fused lazily next round!)
		target.TruncateKV(newPos)
		if draftKVPos > newPos {
			draft.TruncateKV(newPos)
			draftKVPos = newPos
		}

		pos = newPos
		if stopped {
			break
		}
	}

	stats.TotalNs = time.Since(tStart).Nanoseconds()
	return out, stats
}

// SpeculativeDecodeSelfGreedy runs zero-extra-VRAM lossless Prompt/N-gram Suffix Speculative Decoding
// on a single CUDA engine. Whenever the recent 1..4-token suffix matches an earlier span in the prompt
// or generated history, it proposes up to specK continuation tokens and verifies them in ONE parallel pass.
func SpeculativeDecodeSelfGreedy(
	target *Engine,
	prompt []int,
	maxNewTokens, specK int,
	stopCheck func(int) bool,
	outBuf []int,
) ([]int, SpecStats) {
	out := outBuf[:0]
	if len(prompt) == 0 || maxNewTokens <= 0 {
		return out, SpecStats{}
	}
	if specK < 1 {
		specK = 6
	}
	if specK > MaxSpecVerify-1 {
		specK = MaxSpecVerify - 1
	}

	target.ResetKV()
	tLogits := target.Prefill(prompt, 0)
	firstTok := argmaxSlice(tLogits)
	out = append(out, firstTok)
	if len(out) >= maxNewTokens || (stopCheck != nil && stopCheck(firstTok)) {
		return out, SpecStats{TokensGenerated: len(out)}
	}

	return SpeculativeDecodeSelfContinue(target, prompt, len(prompt), firstTok, maxNewTokens, specK, stopCheck, out)
}

// SpeculativeDecodeSelfContinue runs zero-extra-VRAM lossless Prompt/History Suffix + Lookahead Pool
// speculative decoding starting from an already-prefilled KV state.
func SpeculativeDecodeSelfContinue(
	target *Engine,
	prompt []int,
	startPos, firstTok, maxNewTokens, specK int,
	stopCheck func(int) bool,
	out []int,
) ([]int, SpecStats) {
	if specK < 1 {
		specK = 6
	}
	if specK > MaxSpecVerify-1 {
		specK = MaxSpecVerify - 1
	}

	hist := make([]int, 0, len(prompt)+maxNewTokens)
	hist = append(hist, prompt...)
	hist = append(hist, firstTok)

	// Zero-alloc Lookahead/Token-Recycling N-Gram ring pool
	const poolCap = 128
	const gramLen = 5
	var pool [poolCap][gramLen]int
	poolN, poolHead := 0, 0
	addPool := func(seq []int) {
		if len(seq) < 3 {
			return
		}
		var entry [gramLen]int
		for i := range entry {
			entry[i] = -1
		}
		n := len(seq)
		if n > gramLen {
			n = gramLen
		}
		copy(entry[:n], seq[:n])
		pool[poolHead] = entry
		poolHead = (poolHead + 1) % poolCap
		if poolN < poolCap {
			poolN++
		}
	}
	matchPool := func(last int, maxK int, dst []int) int {
		for idx := 0; idx < poolN; idx++ {
			e := &pool[(poolHead-1-idx+poolCap)%poolCap]
			if e[0] == last && e[1] >= 0 {
				cnt := 0
				for j := 1; j < gramLen && cnt < maxK && e[j] >= 0; j++ {
					dst[cnt] = e[j]
					cnt++
				}
				if cnt >= 2 {
					return cnt
				}
			}
		}
		return 0
	}

	var stats SpecStats
	var draftBuf [MaxSpecVerify]int
	var verifyIn [MaxSpecVerify]int
	var verifyOut [MaxSpecVerify]int

	pos := startPos
	lastTok := firstTok
	tStart := time.Now()

	for len(out) < maxNewTokens && pos < target.maxSeqLen-1 {
		remaining := maxNewTokens - len(out)
		k := 0
		if remaining > 1 {
			k = matchSuffixDraft(hist, specK, draftBuf[:])
			if k == 0 {
				k = matchPool(lastTok, specK, draftBuf[:])
			}
			if k > remaining-1 {
				k = remaining - 1
			}
			if pos+k+1 >= target.maxSeqLen {
				k = target.maxSeqLen - pos - 2
			}
		}

		if k <= 0 {
			tV := time.Now()
			var oneIn, onePos, oneSeq, oneOut [1]int
			oneIn[0] = lastTok
			onePos[0] = pos
			oneSeq[0] = pos + 1
			target.ForwardBatchMultiSeqVerifyGreedy(oneIn[:], onePos[:], oneSeq[:], 1, 1, target.maxSeqLen, oneOut[:])
			nextTok := oneOut[0]
			stats.VerifyNs += time.Since(tV).Nanoseconds()
			stats.Rounds++
			out = append(out, nextTok)
			hist = append(hist, nextTok)
			stats.TokensGenerated++
			pos++
			lastTok = nextTok
			if stopCheck != nil && stopCheck(nextTok) {
				break
			}
			continue
		}

		stats.DraftProposed += k
		verifyIn[0] = lastTok
		for i := 0; i < k; i++ {
			verifyIn[i+1] = draftBuf[i]
		}
		tV := time.Now()
		target.VerifyBatchGreedy(verifyIn[:k+1], pos, verifyOut[:k+1])
		stats.VerifyNs += time.Since(tV).Nanoseconds()
		stats.Rounds++
		if k >= 2 {
			addPool(verifyOut[:k+1])
		}

		accepted := 0
		stopped := false
		for accepted < k && verifyOut[accepted] == draftBuf[accepted] {
			tok := draftBuf[accepted]
			out = append(out, tok)
			hist = append(hist, tok)
			stats.TokensGenerated++
			stats.DraftAccepted++
			accepted++
			if (stopCheck != nil && stopCheck(tok)) || len(out) >= maxNewTokens {
				stopped = true
				break
			}
		}

		newPos := pos + accepted + 1
		if !stopped {
			bonus := verifyOut[accepted]
			out = append(out, bonus)
			hist = append(hist, bonus)
			stats.TokensGenerated++
			lastTok = bonus
			if stopCheck != nil && stopCheck(bonus) {
				stopped = true
			}
		}

		target.TruncateKV(newPos)
		pos = newPos
		if stopped {
			break
		}
	}

	stats.TotalNs = time.Since(tStart).Nanoseconds()
	return out, stats
}

// CalibrateLayerSkipMask measures each middle layer's logit cosine sensitivity on GPU
// (layers [2..nLayers-3]) and returns a bitmask of the skipCount least-sensitive layers
// for lossless Layer-Skip Self-Speculative Megakernel Decoding (0 extra VRAM!).
func (e *Engine) CalibrateLayerSkipMask(prompt []int, skipCount int) uint64 {
	nLayers := len(e.layers)
	if (!e.useMegakernel && !e.useB1W4A8Graph()) || skipCount <= 0 || nLayers < 6 || nLayers > 63 {
		return 0
	}
	maxSkip := nLayers - 4
	if skipCount > maxSkip {
		skipCount = maxSkip
	}
	e.ResetKV()
	_ = e.Prefill(prompt, 0)
	pos := len(prompt)
	probeTok := prompt[len(prompt)-1]

	ref := make([]float32, e.Spec.VocabSize)
	copy(ref, e.ForwardSkip(probeTok, pos, 0))
	e.TruncateKV(pos)

	type layerScore struct {
		idx int
		cos float64
	}
	scores := make([]layerScore, 0, maxSkip)
	for l := 2; l < nLayers-2; l++ {
		mask := uint64(1) << uint(l)
		lg := e.ForwardSkip(probeTok, pos, mask)
		e.TruncateKV(pos)
		var dot, nA, nB float64
		for i := range ref {
			a, b := float64(ref[i]), float64(lg[i])
			dot += a * b
			nA += a * a
			nB += b * b
		}
		cos := dot / (math.Sqrt(nA)*math.Sqrt(nB) + 1e-12)
		scores = append(scores, layerScore{idx: l, cos: cos})
	}
	sort.Slice(scores, func(i, j int) bool { return scores[i].cos > scores[j].cos })
	var mask uint64
	for i := 0; i < skipCount && i < len(scores); i++ {
		mask |= uint64(1) << uint(scores[i].idx)
	}
	return mask
}

// SpeculativeDecodeLayerSkipGreedy runs 100% lossless, 0-extra-VRAM Layer-Skip Self-Speculative
// Decoding on CUDA: drafts specK tokens inside the SAME megakernel CUDA Graph skipping layers in
// skipMask, then verifies all specK+1 tokens in ONE 130-TOPS INT8 TC pass (VerifyBatchGreedy).
func SpeculativeDecodeLayerSkipGreedy(
	target *Engine,
	prompt []int,
	maxNewTokens, specK int,
	skipMask uint64,
	stopCheck func(int) bool,
	outBuf []int,
) ([]int, SpecStats) {
	return SpeculativeDecodeHybridSelfGreedy(target, prompt, maxNewTokens, specK, skipMask, false, stopCheck, outBuf)
}

// SpeculativeDecodeHybridSelfGreedy combines 0ms Prompt/History Suffix + Lookahead N-Gram Pool
// with Megakernel Layer-Skip Self-Drafting (when skipMask != 0), verified in ONE parallel pass.
// Strictly 100% lossless (exact greedy output of target) and 0 extra VRAM!
func SpeculativeDecodeHybridSelfGreedy(
	target *Engine,
	prompt []int,
	maxNewTokens, specK int,
	skipMask uint64,
	useSuffixPool bool,
	stopCheck func(int) bool,
	outBuf []int,
) ([]int, SpecStats) {
	out := outBuf[:0]
	if len(prompt) == 0 || maxNewTokens <= 0 {
		return out, SpecStats{}
	}
	if specK < 1 {
		specK = 4
	}
	if specK > MaxSpecVerify-1 {
		specK = MaxSpecVerify - 1
	}

	target.ResetKV()
	tLogits := target.Prefill(prompt, 0)
	firstTok := argmaxSlice(tLogits)
	out = append(out, firstTok)
	if len(out) >= maxNewTokens || (stopCheck != nil && stopCheck(firstTok)) {
		return out, SpecStats{TokensGenerated: len(out)}
	}

	hist := make([]int, 0, len(prompt)+maxNewTokens)
	hist = append(hist, prompt...)
	hist = append(hist, firstTok)

	// Zero-alloc Lookahead/Jacobi N-Gram ring pool harvested from parallel verify outputs!
	const poolCap = 128
	const gramLen = 5
	var pool [poolCap][gramLen]int
	poolN := 0
	poolHead := 0
	addPool := func(seq []int) {
		if len(seq) < 3 {
			return
		}
		var entry [gramLen]int
		for i := range entry {
			entry[i] = -1
		}
		n := len(seq)
		if n > gramLen {
			n = gramLen
		}
		copy(entry[:n], seq[:n])
		pool[poolHead] = entry
		poolHead = (poolHead + 1) % poolCap
		if poolN < poolCap {
			poolN++
		}
	}
	matchPool := func(last int, maxK int, dst []int) int {
		for idx := 0; idx < poolN; idx++ {
			e := &pool[(poolHead-1-idx+poolCap)%poolCap]
			if e[0] == last && e[1] >= 0 {
				cnt := 0
				for j := 1; j < gramLen && cnt < maxK && e[j] >= 0; j++ {
					dst[cnt] = e[j]
					cnt++
				}
				if cnt >= 2 {
					return cnt
				}
			}
		}
		return 0
	}

	var stats SpecStats
	var draftBuf [MaxSpecVerify]int
	var verifyIn [MaxSpecVerify]int
	var verifyOut [MaxSpecVerify]int

	pos := len(prompt)
	lastTok := firstTok
	tStart := time.Now()

	for len(out) < maxNewTokens && pos < target.maxSeqLen-1 {
		remaining := maxNewTokens - len(out)
		maxK := specK
		if maxK > remaining-1 {
			maxK = remaining - 1
		}
		if pos+maxK+1 >= target.maxSeqLen {
			maxK = target.maxSeqLen - pos - 2
		}

		k := 0
		if maxK > 0 {
			// Priority 1: 0ms Prompt/History Suffix or Lookahead N-Gram Pool hit!
			if useSuffixPool {
				k = matchSuffixDraft(hist, maxK, draftBuf[:])
				if k == 0 {
					k = matchPool(lastTok, maxK, draftBuf[:])
				}
			}
			// Priority 2: Fast Megakernel Layer-Skip Self-Drafting (0 extra VRAM!)
			if k == 0 && skipMask != 0 {
				tD := time.Now()
				cur := lastTok
				dPos := pos
				for i := 0; i < maxK; i++ {
					dTok := target.ForwardGreedySkip(cur, dPos, skipMask)
					draftBuf[i] = dTok
					cur = dTok
					dPos++
				}
				target.TruncateKV(pos) // discard approximate draft KV before exact VerifyBatch!
				stats.DraftNs += time.Since(tD).Nanoseconds()
				k = maxK
			}
		}

		if k <= 0 {
			tV := time.Now()
			var oneIn, onePos, oneSeq, oneOut [1]int
			oneIn[0] = lastTok
			onePos[0] = pos
			oneSeq[0] = pos + 1
			target.ForwardBatchMultiSeqVerifyGreedy(oneIn[:], onePos[:], oneSeq[:], 1, 1, target.maxSeqLen, oneOut[:])
			nextTok := oneOut[0]
			stats.VerifyNs += time.Since(tV).Nanoseconds()
			stats.Rounds++
			out = append(out, nextTok)
			hist = append(hist, nextTok)
			stats.TokensGenerated++
			pos++
			lastTok = nextTok
			if stopCheck != nil && stopCheck(nextTok) {
				break
			}
			continue
		}

		stats.DraftProposed += k
		verifyIn[0] = lastTok
		for i := 0; i < k; i++ {
			verifyIn[i+1] = draftBuf[i]
		}
		tV := time.Now()
		target.VerifyBatchGreedy(verifyIn[:k+1], pos, verifyOut[:k+1])
		stats.VerifyNs += time.Since(tV).Nanoseconds()
		stats.Rounds++

		// Harvest parallel verify trajectories into the Lookahead N-Gram pool!
		if useSuffixPool && k >= 2 {
			addPool(verifyOut[:k+1])
		}

		accepted := 0
		stopped := false
		for accepted < k && verifyOut[accepted] == draftBuf[accepted] {
			tok := draftBuf[accepted]
			out = append(out, tok)
			hist = append(hist, tok)
			stats.TokensGenerated++
			stats.DraftAccepted++
			accepted++
			if (stopCheck != nil && stopCheck(tok)) || len(out) >= maxNewTokens {
				stopped = true
				break
			}
		}

		newPos := pos + accepted + 1
		if !stopped {
			bonus := verifyOut[accepted]
			out = append(out, bonus)
			hist = append(hist, bonus)
			stats.TokensGenerated++
			lastTok = bonus
			if stopCheck != nil && stopCheck(bonus) {
				stopped = true
			}
		}

		target.TruncateKV(newPos)
		pos = newPos
		if stopped {
			break
		}
	}

	stats.TotalNs = time.Since(tStart).Nanoseconds()
	return out, stats
}

// SpeculativeDecodeSparseSelfGreedy implements SparseSpec (MLSys 2026) lossless sparse self-speculative
// decoding on a single CUDA Engine with TEAL enabled:
//   1. Drafts specK tokens in ONE cuGraphLaunch via ultra-fast TEAL DraftBurstGreedy (sharing KV cache!)
//   2. Verifies all specK+1 tokens in parallel via 100% exact lossless VerifyBatchGreedy (overwriting KV with exact K/V!)
//   3. Guarantees 100% bit-exact lossless output identical to the dense target model with 0 extra VRAM beyond TEAL!
func SpeculativeDecodeSparseSelfGreedy(
	target *Engine,
	prompt []int,
	maxNewTokens, specK int,
	useSuffixPool bool,
	stopCheck func(int) bool,
	outBuf []int,
) ([]int, SpecStats) {
	out := outBuf[:0]
	if len(prompt) == 0 || maxNewTokens <= 0 {
		return out, SpecStats{}
	}
	if specK < 1 {
		specK = 4
	}
	if specK > DecodeBurstSize {
		specK = DecodeBurstSize
	}
	if specK > MaxSpecVerify-1 {
		specK = MaxSpecVerify - 1
	}

	target.ResetKV()
	tLogits := target.Prefill(prompt, 0)
	firstTok := argmaxSlice(tLogits)
	out = append(out, firstTok)
	if len(out) >= maxNewTokens || (stopCheck != nil && stopCheck(firstTok)) {
		return out, SpecStats{TokensGenerated: len(out)}
	}

	return SpeculativeDecodeSparseSelfContinue(target, prompt, len(prompt), firstTok, maxNewTokens, specK, useSuffixPool, stopCheck, out)
}

// SpeculativeDecodeSparseSelfContinue runs SparseSpec decode starting from an already-prefilled KV state
// (0 runtime heap allocations on the decode hot loop when outBuf has capacity >= maxNewTokens).
func SpeculativeDecodeSparseSelfContinue(
	target *Engine,
	prompt []int,
	startPos, firstTok, maxNewTokens, specK int,
	useSuffixPool bool,
	stopCheck func(int) bool,
	outBuf []int,
) ([]int, SpecStats) {
	out := outBuf
	var histBuf [4096]int
	hLen := 0
	if useSuffixPool {
		for i := 0; i < len(prompt) && hLen < len(histBuf); i++ {
			histBuf[hLen] = prompt[i]
			hLen++
		}
		if hLen < len(histBuf) {
			histBuf[hLen] = firstTok
			hLen++
		}
	}

	var stats SpecStats
	var draftBuf [MaxSpecVerify]int
	var verifyIn [MaxSpecVerify]int
	var verifyOut [MaxSpecVerify]int

	pos := startPos
	lastTok := firstTok
	curK := specK
	if curK < 2 {
		curK = 2
	}
	tStart := time.Now()

	for len(out) < maxNewTokens && pos < target.maxSeqLen-1 {
		remaining := maxNewTokens - len(out)
		maxAvail := remaining - 1
		if pos+maxAvail+1 >= target.maxSeqLen {
			maxAvail = target.maxSeqLen - pos - 2
		}
		if maxAvail > MaxSpecVerify-1 {
			maxAvail = MaxSpecVerify - 1
		}

		k := 0
		usedSuffix := false
		if maxAvail > 0 {
			if useSuffixPool && hLen >= 5 {
				sufMax := maxAvail
				if sufMax > 12 {
					sufMax = 12
				}
				// Require >=3-token exact suffix match (high precision; avoids false bigram hits on dense prose!)
				kSuf := matchSuffixDraftMinGram(histBuf[:hLen], 3, sufMax, draftBuf[:])
				if kSuf >= 3 {
					k = kSuf
					usedSuffix = true
				}
			}
			if !usedSuffix {
				maxK := curK
				if maxK > DecodeBurstSize {
					maxK = DecodeBurstSize
				}
				if maxK > maxAvail {
					maxK = maxAvail
				}
				tD := time.Now()
				target.DraftBurstGreedy(lastTok, pos, maxK, draftBuf[:maxK])
				target.TruncateKV(pos)
				stats.DraftNs += time.Since(tD).Nanoseconds()
				k = maxK
			}
		}

		if k <= 0 {
			tV := time.Now()
			nextTok := target.ForwardGreedyExact(lastTok, pos)
			stats.VerifyNs += time.Since(tV).Nanoseconds()
			stats.Rounds++
			out = append(out, nextTok)
			if useSuffixPool && hLen < len(histBuf) {
				histBuf[hLen] = nextTok
				hLen++
			}
			stats.TokensGenerated++
			pos++
			lastTok = nextTok
			if stopCheck != nil && stopCheck(nextTok) {
				break
			}
			continue
		}

		stats.DraftProposed += k
		verifyIn[0] = lastTok
		for i := 0; i < k; i++ {
			verifyIn[i+1] = draftBuf[i]
		}
		tV := time.Now()
		target.VerifyBatchGreedy(verifyIn[:k+1], pos, verifyOut[:k+1])
		stats.VerifyNs += time.Since(tV).Nanoseconds()
		stats.Rounds++

		accepted := 0
		stopped := false
		for accepted < k && verifyOut[accepted] == draftBuf[accepted] {
			tok := draftBuf[accepted]
			out = append(out, tok)
			if useSuffixPool && hLen < len(histBuf) {
				histBuf[hLen] = tok
				hLen++
			}
			stats.TokensGenerated++
			stats.DraftAccepted++
			accepted++
			if (stopCheck != nil && stopCheck(tok)) || len(out) >= maxNewTokens {
				stopped = true
				break
			}
		}

		newPos := pos + accepted + 1
		if !stopped {
			bonus := verifyOut[accepted]
			out = append(out, bonus)
			if useSuffixPool && hLen < len(histBuf) {
				histBuf[hLen] = bonus
				hLen++
			}
			stats.TokensGenerated++
			lastTok = bonus
			if stopCheck != nil && stopCheck(bonus) {
				stopped = true
			}
		}

		// Adaptive K for SparseSpec: keep K tightly bounded around specK+1 since TEAL draft is ~5ms/tok!
		if useSuffixPool && !usedSuffix {
			maxSparseK := specK + 1
			if maxSparseK > DecodeBurstSize {
				maxSparseK = DecodeBurstSize
			}
			if accepted == k && curK < maxSparseK {
				curK++
			} else if accepted*2 < k && curK > 2 {
				curK--
			}
		}

		target.TruncateKV(newPos)
		pos = newPos
		if stopped {
			break
		}
	}

	stats.TotalNs = time.Since(tStart).Nanoseconds()
	return out, stats
}

// SpeculativeDecodeSWIFTContinue implements SWIFT (ICLR 2025) zero-extra-VRAM lossless self-speculative
// decoding on B1-W4A8Graph: drafts K tokens in ONE cached layer-skipped CUDA Graph burst
// (DraftBurstSkipGreedy, skipping layers in skipMask -> 0 extra VRAM!), then verifies all K+1 tokens
// in ONE 100% exact full-36-layer VerifyBatchGreedy pass (0 allocs/step!).
func SpeculativeDecodeSWIFTContinue(
	target *Engine,
	prompt []int,
	startPos, firstTok, maxNewTokens, specK int,
	skipMask uint64,
	useSuffixPool bool,
	stopCheck func(int) bool,
	outBuf []int,
) ([]int, SpecStats) {
	out := outBuf
	var histBuf [4096]int
	hLen := 0
	if useSuffixPool {
		for i := 0; i < len(prompt) && hLen < len(histBuf); i++ {
			histBuf[hLen] = prompt[i]
			hLen++
		}
		if hLen < len(histBuf) {
			histBuf[hLen] = firstTok
			hLen++
		}
	}

	var stats SpecStats
	var draftBuf [MaxSpecVerify]int
	var verifyIn [MaxSpecVerify]int
	var verifyOut [MaxSpecVerify]int

	pos := startPos
	lastTok := firstTok
	curK := specK
	if curK < 2 {
		curK = 2
	}
	if curK > DecodeBurstSize {
		curK = DecodeBurstSize
	}
	tStart := time.Now()

	for len(out) < maxNewTokens && pos < target.maxSeqLen-1 {
		remaining := maxNewTokens - len(out)
		maxAvail := remaining - 1
		if pos+maxAvail+1 >= target.maxSeqLen {
			maxAvail = target.maxSeqLen - pos - 2
		}
		if maxAvail > MaxSpecVerify-1 {
			maxAvail = MaxSpecVerify - 1
		}

		k := 0
		usedSuffix := false
		if maxAvail > 0 {
			if useSuffixPool && hLen >= 5 {
				sufMax := maxAvail
				if sufMax > 12 {
					sufMax = 12
				}
				kSuf := matchSuffixDraftMinGram(histBuf[:hLen], 3, sufMax, draftBuf[:])
				if kSuf >= 3 {
					k = kSuf
					usedSuffix = true
				}
			}
			if !usedSuffix && skipMask != 0 {
				maxK := curK
				if maxK > DecodeBurstSize {
					maxK = DecodeBurstSize
				}
				if maxK > maxAvail {
					maxK = maxAvail
				}
				tD := time.Now()
				target.DraftBurstSkipGreedy(lastTok, pos, maxK, skipMask, draftBuf[:maxK])
				target.TruncateKV(pos)
				stats.DraftNs += time.Since(tD).Nanoseconds()
				k = maxK
			}
		}

		if k <= 0 {
			tV := time.Now()
			nextTok := target.ForwardGreedy(lastTok, pos)
			stats.VerifyNs += time.Since(tV).Nanoseconds()
			stats.Rounds++
			out = append(out, nextTok)
			if useSuffixPool && hLen < len(histBuf) {
				histBuf[hLen] = nextTok
				hLen++
			}
			stats.TokensGenerated++
			pos++
			lastTok = nextTok
			if stopCheck != nil && stopCheck(nextTok) {
				break
			}
			continue
		}

		stats.DraftProposed += k
		verifyIn[0] = lastTok
		for i := 0; i < k; i++ {
			verifyIn[i+1] = draftBuf[i]
		}
		tV := time.Now()
		target.VerifyBatchGreedy(verifyIn[:k+1], pos, verifyOut[:k+1])
		stats.VerifyNs += time.Since(tV).Nanoseconds()
		stats.Rounds++

		accepted := 0
		stopped := false
		for accepted < k && verifyOut[accepted] == draftBuf[accepted] {
			tok := draftBuf[accepted]
			out = append(out, tok)
			if useSuffixPool && hLen < len(histBuf) {
				histBuf[hLen] = tok
				hLen++
			}
			stats.TokensGenerated++
			stats.DraftAccepted++
			accepted++
			if (stopCheck != nil && stopCheck(tok)) || len(out) >= maxNewTokens {
				stopped = true
				break
			}
		}

		newPos := pos + accepted + 1
		if !stopped {
			bonus := verifyOut[accepted]
			out = append(out, bonus)
			if useSuffixPool && hLen < len(histBuf) {
				histBuf[hLen] = bonus
				hLen++
			}
			stats.TokensGenerated++
			lastTok = bonus
			if stopCheck != nil && stopCheck(bonus) {
				stopped = true
			}
		}

		if useSuffixPool && !usedSuffix {
			maxSwiftK := specK + 1
			if maxSwiftK > DecodeBurstSize {
				maxSwiftK = DecodeBurstSize
			}
			if accepted == k && curK < maxSwiftK {
				curK++
			} else if accepted*2 < k && curK > 2 {
				curK--
			}
		}

		target.TruncateKV(newPos)
		pos = newPos
		if stopped {
			break
		}
	}

	stats.TotalNs = time.Since(tStart).Nanoseconds()
	return out, stats
}

// SpeculativeDecodeTreeContinue implements SpecInfer/Sequoia-style Multi-Branch Top-2 Token-Tree
// Speculative Decoding on CUDA (100% bit-exact lossless, 0 runtime allocations!):
//   - treeSize = 8:  depth-3 tree (1 -> 2 -> 3 -> 2) drafted in 3 parallel draft passes (B=1, 2, 3)
//     and verified in ONE 8-node W4A8 Reg8 bitmask-attention CUDA Graph pass (~9.9ms on L4!).
//   - treeSize = 12: depth-4 tree (1 -> 2 -> 3 -> 3 -> 3) drafted in 4 parallel passes (B=1, 2, 3, 3)
//     and verified in ONE 12-node CUDA Graph pass (~10.3ms on L4!).
//   - Optional 0ms >=3-gram exact suffix pre-draft bypasses neural drafting on verbatim repeats.
//   - When an alternate Top-2 branch wins, CompactTreeKV compacts accepted KV slots in ~3us across all layers!
func SpeculativeDecodeTreeContinue(
	target, draft *Engine,
	prompt []int,
	startPos, firstTok, maxNewTokens, treeSize int,
	useSuffixPool bool,
	stopCheck func(int) bool,
	out []int,
) ([]int, SpecStats) {
	if treeSize != 12 {
		treeSize = 8
	}

	var stats SpecStats
	var histBuf [4096]int
	histOffset := 0
	hLen := 0
	if len(prompt) > 0 {
		pStart := 0
		if len(prompt) > 2048 {
			pStart = len(prompt) - 2048
		}
		histOffset = startPos - (len(prompt) - pStart)
		copy(histBuf[:], prompt[pStart:])
		hLen = len(prompt) - pStart
	} else {
		histOffset = startPos
	}
	appendHist := func(tok int) {
		if hLen >= len(histBuf) {
			copy(histBuf[:2048], histBuf[2048:])
			histOffset += 2048
			hLen -= 2048
		}
		histBuf[hLen] = tok
		hLen++
	}
	appendHist(firstTok)

	// Fixed stack arrays (0 heap allocations!)
	var dToks [MaxSpecVerify]int
	var dPos [MaxSpecVerify]int
	var dSlot [MaxSpecVerify]int
	var dMask [MaxSpecVerify]uint32
	var dTop1 [MaxSpecVerify]int
	var dTop2 [MaxSpecVerify]int

	var tToks [MaxSpecVerify]int
	var tPos [MaxSpecVerify]int
	var tSlot [MaxSpecVerify]int
	var tMask [MaxSpecVerify]uint32
	var tParent [MaxSpecVerify]int
	var vOut [MaxSpecVerify]int
	var sufBuf [MaxSpecVerify]int
	var accSlots [MaxSpecVerify]int
	var accNodes [MaxSpecVerify]int

	pos := startPos
	draftKVPos := startPos
	lastTok := firstTok
	maxSeq := target.maxSeqLen
	if draft.maxSeqLen < maxSeq {
		maxSeq = draft.maxSeqLen
	}
	tStart := time.Now()

	for len(out) < maxNewTokens && pos < maxSeq-1 {
		remaining := maxNewTokens - len(out)
		maxAvail := remaining - 1
		if pos+maxAvail+1 >= maxSeq {
			maxAvail = maxSeq - pos - 2
		}
		if maxAvail > MaxSpecVerify-1 {
			maxAvail = MaxSpecVerify - 1
		}

		// Tail fallback when too few tokens remain for a full tree
		if remaining <= 2 || pos+treeSize >= maxSeq {
			tV := time.Now()
			nextTok := target.ForwardGreedy(lastTok, pos)
			stats.VerifyNs += time.Since(tV).Nanoseconds()
			stats.Rounds++
			out = append(out, nextTok)
			appendHist(nextTok)
			stats.TokensGenerated++
			pos++
			lastTok = nextTok
			if stopCheck != nil && stopCheck(nextTok) {
				break
			}
			continue
		}

		// 1. Optional 0ms >=3-gram exact suffix match (linear verify is faster than tree on verbatim repeats!)
		if useSuffixPool && hLen >= 5 {
			sufMax := maxAvail
			if sufMax > 12 {
				sufMax = 12
			}
			kSuf := matchSuffixDraftMinGram(histBuf[:hLen], 3, sufMax, sufBuf[:])
			if kSuf >= 3 {
				stats.DraftProposed += kSuf
				tToks[0] = lastTok
				for i := 0; i < kSuf; i++ {
					tToks[i+1] = sufBuf[i]
				}
				tV := time.Now()
				target.VerifyBatchGreedy(tToks[:kSuf+1], pos, vOut[:kSuf+1])
				stats.VerifyNs += time.Since(tV).Nanoseconds()
				stats.Rounds++

				accepted := 0
				stopped := false
				for accepted < kSuf && vOut[accepted] == sufBuf[accepted] {
					tok := sufBuf[accepted]
					out = append(out, tok)
					appendHist(tok)
					stats.TokensGenerated++
					stats.DraftAccepted++
					accepted++
					if (stopCheck != nil && stopCheck(tok)) || len(out) >= maxNewTokens {
						stopped = true
						break
					}
				}
				newPos := pos + accepted + 1
				if !stopped {
					bonus := vOut[accepted]
					out = append(out, bonus)
					appendHist(bonus)
					stats.TokensGenerated++
					lastTok = bonus
					if stopCheck != nil && stopCheck(bonus) {
						stopped = true
					}
				}
				target.TruncateKV(newPos)
				if draftKVPos > newPos {
					draft.TruncateKV(newPos)
					draftKVPos = newPos
				}
				pos = newPos
				if stopped {
					break
				}
				continue
			}
		}

		// 2. Parallel Top-2 Draft Tree Expansion on draft engine (0 allocs!)
		tD := time.Now()
		// Step 1: Catch up draft KV [draftKVPos..pos] and get Top-2 (t1a, t1b) for lastTok at pos!
		dCur := draftKVPos
		var t1a, t1b int
		for dCur <= pos {
			chunk := pos - dCur + 1
			if chunk > MaxSpecVerify {
				chunk = MaxSpecVerify
			}
			for i := 0; i < chunk; i++ {
				dToks[i] = histBuf[(dCur+i)-histOffset]
				dPos[i] = dCur + i
				dSlot[i] = dCur + i
				dMask[i] = (uint32(1) << uint(i+1)) - 1
			}
			draft.DraftTreeStepTop2(dToks[:chunk], dPos[:chunk], dSlot[:chunk], dCur, dCur+chunk, dMask[:chunk], dTop1[:chunk], dTop2[:chunk])
			t1a = dTop1[chunk-1]
			t1b = dTop2[chunk-1]
			dCur += chunk
		}

		// Step 2 (B=2 parallel): Expand [t1a, t1b] at pos+1 -> (t2aa, t2ab) and (t2ba, t2bb)
		dToks[0], dToks[1] = t1a, t1b
		dPos[0], dPos[1] = pos+1, pos+1
		dSlot[0], dSlot[1] = pos+1, pos+2
		dMask[0], dMask[1] = 0b01, 0b10
		draft.DraftTreeStepTop2(dToks[:2], dPos[:2], dSlot[:2], pos+1, pos+3, dMask[:2], dTop1[:2], dTop2[:2])
		t2aa, t2ab := dTop1[0], dTop2[0]
		t2ba := dTop1[1]

		// Step 3 (B=3 parallel): Expand [t2aa, t2ab, t2ba] at pos+2 -> t3aaa, t3aba, t3baa
		dToks[0], dToks[1], dToks[2] = t2aa, t2ab, t2ba
		dPos[0], dPos[1], dPos[2] = pos+2, pos+2, pos+2
		dSlot[0], dSlot[1], dSlot[2] = pos+3, pos+4, pos+5
		dMask[0] = (1 << 0) | (1 << 2)
		dMask[1] = (1 << 0) | (1 << 3)
		dMask[2] = (1 << 1) | (1 << 4)
		draft.DraftTreeStepTop2(dToks[:3], dPos[:3], dSlot[:3], pos+1, pos+6, dMask[:3], dTop1[:3], dTop2[:3])
		t3aaa, t3aba, t3baa := dTop1[0], dTop1[1], dTop1[2]

		var t4aaaa, t4abaa, t4baaa int
		draftMaxNode := 6 // nodes 0..5 reside in draft KV slots pos+0..pos+5
		if treeSize == 12 {
			// Step 4 (B=3 parallel): Expand [t3aaa, t3aba, t3baa] at pos+3 -> t4aaaa, t4abaa, t4baaa
			dToks[0], dToks[1], dToks[2] = t3aaa, t3aba, t3baa
			dPos[0], dPos[1], dPos[2] = pos+3, pos+3, pos+3
			dSlot[0], dSlot[1], dSlot[2] = pos+6, pos+7, pos+8
			dMask[0] = (1 << 0) | (1 << 2) | (1 << 5)
			dMask[1] = (1 << 0) | (1 << 3) | (1 << 6)
			dMask[2] = (1 << 1) | (1 << 4) | (1 << 7)
			draft.DraftTreeStepTop2(dToks[:3], dPos[:3], dSlot[:3], pos+1, pos+9, dMask[:3], dTop1[:3], dTop2[:3])
			t4aaaa, t4abaa, t4baaa = dTop1[0], dTop1[1], dTop1[2]
			draftMaxNode = 9 // nodes 0..8 reside in draft KV slots pos+0..pos+8
		}
		stats.DraftNs += time.Since(tD).Nanoseconds()

		// 3. Assemble topological target verification tree (node 0 = root lastTok)
		N := treeSize
		tToks[0], tPos[0], tSlot[0], tParent[0], tMask[0] = lastTok, pos, pos+0, -1, 1<<0
		tToks[1], tPos[1], tSlot[1], tParent[1], tMask[1] = t1a, pos+1, pos+1, 0, tMask[0]|(1<<1)
		tToks[2], tPos[2], tSlot[2], tParent[2], tMask[2] = t1b, pos+1, pos+2, 0, tMask[0]|(1<<2)
		tToks[3], tPos[3], tSlot[3], tParent[3], tMask[3] = t2aa, pos+2, pos+3, 1, tMask[1]|(1<<3)
		tToks[4], tPos[4], tSlot[4], tParent[4], tMask[4] = t2ab, pos+2, pos+4, 1, tMask[1]|(1<<4)
		tToks[5], tPos[5], tSlot[5], tParent[5], tMask[5] = t2ba, pos+2, pos+5, 2, tMask[2]|(1<<5)
		if N == 8 {
			tToks[6], tPos[6], tSlot[6], tParent[6], tMask[6] = t3aaa, pos+3, pos+6, 3, tMask[3]|(1<<6)
			tToks[7], tPos[7], tSlot[7], tParent[7], tMask[7] = t3baa, pos+3, pos+7, 5, tMask[5]|(1<<7)
		} else {
			tToks[6], tPos[6], tSlot[6], tParent[6], tMask[6] = t3aaa, pos+3, pos+6, 3, tMask[3]|(1<<6)
			tToks[7], tPos[7], tSlot[7], tParent[7], tMask[7] = t3aba, pos+3, pos+7, 4, tMask[4]|(1<<7)
			tToks[8], tPos[8], tSlot[8], tParent[8], tMask[8] = t3baa, pos+3, pos+8, 5, tMask[5]|(1<<8)
			tToks[9], tPos[9], tSlot[9], tParent[9], tMask[9] = t4aaaa, pos+4, pos+9, 6, tMask[6]|(1<<9)
			tToks[10], tPos[10], tSlot[10], tParent[10], tMask[10] = t4abaa, pos+4, pos+10, 7, tMask[7]|(1<<10)
			tToks[11], tPos[11], tSlot[11], tParent[11], tMask[11] = t4baaa, pos+4, pos+11, 8, tMask[8]|(1<<11)
		}
		stats.DraftProposed += N - 1

		// 4. Verify entire token tree in ONE CUDA-Graphed target pass!
		tV := time.Now()
		target.VerifyBatchTreeGreedy(tToks[:N], tPos[:N], tSlot[:N], pos, pos+N, tMask[:N], vOut[:N])
		stats.VerifyNs += time.Since(tV).Nanoseconds()
		stats.Rounds++

		// 5. Walk exact winning greedy path through the tree (100% lossless!)
		curNode := 0
		accNodes[0] = 0
		accSlots[0] = pos
		accLen := 1
		stopped := false
		var bonusTok int
		for {
			pred := vOut[curNode]
			// Check if any child of curNode matches target's exact greedy prediction pred
			nextNode := -1
			for c := curNode + 1; c < N; c++ {
				if tParent[c] == curNode && tToks[c] == pred {
					nextNode = c
					break
				}
			}
			if nextNode < 0 {
				// Bonus/correction token (not in tree): emit and end round!
				bonusTok = pred
				out = append(out, bonusTok)
				appendHist(bonusTok)
				stats.TokensGenerated++
				lastTok = bonusTok
				if (stopCheck != nil && stopCheck(bonusTok)) || len(out) >= maxNewTokens {
					stopped = true
				}
				break
			}
			// Child nextNode matched! Accept it and keep descending!
			out = append(out, pred)
			appendHist(pred)
			stats.TokensGenerated++
			stats.DraftAccepted++
			accNodes[accLen] = nextNode
			accSlots[accLen] = pos + nextNode
			accLen++
			curNode = nextNode
			if (stopCheck != nil && stopCheck(pred)) || len(out) >= maxNewTokens {
				stopped = true
				break
			}
		}

		// 6. Compact winning tree path into contiguous KV slots [pos .. pos+accLen-1] (~3us if alt branch won!)
		target.CompactTreeKV(accSlots[:accLen], pos)
		newPos := pos + accLen
		target.TruncateKV(newPos)

		draftKeep := 0
		for draftKeep < accLen && accNodes[draftKeep] < draftMaxNode {
			draftKeep++
		}
		draft.CompactTreeKV(accSlots[:draftKeep], pos)
		draftKVPos = pos + draftKeep
		draft.TruncateKV(draftKVPos)

		pos = newPos
		if stopped {
			break
		}
	}

	stats.TotalNs = time.Since(tStart).Nanoseconds()
	return out, stats
}

// sigmoidF32 converts a Top-1/Top-2 logit margin (v1 - v2) into the exact 2-way posterior probability
// p1 = 1 / (1 + exp(-margin)) used by OPT-Tree / DEAGLE survival scoring (0 allocs).
func sigmoidF32(x float32) float32 {
	if x > 12 {
		return 1.0
	}
	if x < -12 {
		return 0.0
	}
	return float32(1.0 / (1.0 + math.Exp(float64(-x))))
}

// SpeculativeDecodeOPTTreeContinue implements OPT-Tree (2025) + DEAGLE (2026) Dynamic
// Confidence-Gated Speculative Decoding on CUDA (100% lossless, 0 runtime allocations!):
//   - Uses the FREE exact Top-1/Top-2 log-odds margin (v1 - v2) from argmax_top2_f16 at every node:
//     * High-Confidence Root (margin1 >= 2.8 -> p1 > 94%): bypasses wide multi-branch drafting and
//       launches a single 0-sync CUDA-Graphed DraftBurstGreedy(K=5) deep chain (up to 7 tok/rnd!).
//     * Uncertain Root (margin1 < 2.8): expands [t1a, t1b] in parallel (B=2), computes exact
//       cumulative survival probability p_parent * sigmoid(margin) for all 4 depth-2 children
//       [t2aa, t2ab, t2ba, t2bb], optionally DEAGLE early-stops at a 6-node tree if all branches
//       have very low survival, otherwise expands the TOP-3 highest-survival depth-2 children (B=3)
//       and fills leaf slots [6, 7] with the TOP-2 highest-survival depth-3 continuations!
func SpeculativeDecodeOPTTreeContinue(
	target, draft *Engine,
	prompt []int,
	startPos, firstTok, maxNewTokens int,
	useSuffixPool bool,
	stopCheck func(int) bool,
	out []int,
) ([]int, SpecStats) {
	var stats SpecStats
	var histBuf [4096]int
	histOffset := 0
	hLen := 0
	if len(prompt) > 0 {
		pStart := 0
		if len(prompt) > 2048 {
			pStart = len(prompt) - 2048
		}
		histOffset = startPos - (len(prompt) - pStart)
		copy(histBuf[:], prompt[pStart:])
		hLen = len(prompt) - pStart
	} else {
		histOffset = startPos
	}
	appendHist := func(tok int) {
		if hLen >= len(histBuf) {
			copy(histBuf[:2048], histBuf[2048:])
			histOffset += 2048
			hLen -= 2048
		}
		histBuf[hLen] = tok
		hLen++
	}
	appendHist(firstTok)

	var dToks [MaxSpecVerify]int
	var dPos [MaxSpecVerify]int
	var dSlot [MaxSpecVerify]int
	var dMask [MaxSpecVerify]uint32
	var dTop1 [MaxSpecVerify]int
	var dTop2 [MaxSpecVerify]int
	var dMargin [MaxSpecVerify]float32

	var tToks [MaxSpecVerify]int
	var tPos [MaxSpecVerify]int
	var tSlot [MaxSpecVerify]int
	var tMask [MaxSpecVerify]uint32
	var tParent [MaxSpecVerify]int
	var vOut [MaxSpecVerify]int
	var sufBuf [MaxSpecVerify]int
	var burstBuf [MaxSpecVerify]int
	var accSlots [MaxSpecVerify]int
	var accNodes [MaxSpecVerify]int

	const confDeepThresh = float32(3.5)
	const earlyStopSurv = float32(0.22)

	pos := startPos
	draftKVPos := startPos
	lastTok := firstTok
	maxSeq := target.maxSeqLen
	if draft.maxSeqLen < maxSeq {
		maxSeq = draft.maxSeqLen
	}
	tStart := time.Now()

	for len(out) < maxNewTokens && pos < maxSeq-1 {
		remaining := maxNewTokens - len(out)
		maxAvail := remaining - 1
		if pos+maxAvail+1 >= maxSeq {
			maxAvail = maxSeq - pos - 2
		}
		if maxAvail > MaxSpecVerify-1 {
			maxAvail = MaxSpecVerify - 1
		}

		if remaining <= 2 || pos+8 >= maxSeq {
			tV := time.Now()
			nextTok := target.ForwardGreedy(lastTok, pos)
			stats.VerifyNs += time.Since(tV).Nanoseconds()
			stats.Rounds++
			out = append(out, nextTok)
			appendHist(nextTok)
			stats.TokensGenerated++
			pos++
			lastTok = nextTok
			if stopCheck != nil && stopCheck(nextTok) {
				break
			}
			continue
		}

		// 1. Optional 0ms >=3-gram exact suffix match
		if useSuffixPool && hLen >= 5 {
			sufMax := maxAvail
			if sufMax > 12 {
				sufMax = 12
			}
			kSuf := matchSuffixDraftMinGram(histBuf[:hLen], 3, sufMax, sufBuf[:])
			if kSuf >= 3 {
				stats.DraftProposed += kSuf
				tToks[0] = lastTok
				for i := 0; i < kSuf; i++ {
					tToks[i+1] = sufBuf[i]
				}
				tV := time.Now()
				target.VerifyBatchGreedy(tToks[:kSuf+1], pos, vOut[:kSuf+1])
				stats.VerifyNs += time.Since(tV).Nanoseconds()
				stats.Rounds++

				accepted := 0
				stopped := false
				for accepted < kSuf && vOut[accepted] == sufBuf[accepted] {
					tok := sufBuf[accepted]
					out = append(out, tok)
					appendHist(tok)
					stats.TokensGenerated++
					stats.DraftAccepted++
					accepted++
					if (stopCheck != nil && stopCheck(tok)) || len(out) >= maxNewTokens {
						stopped = true
						break
					}
				}
				newPos := pos + accepted + 1
				if !stopped {
					bonus := vOut[accepted]
					out = append(out, bonus)
					appendHist(bonus)
					stats.TokensGenerated++
					lastTok = bonus
					if stopCheck != nil && stopCheck(bonus) {
						stopped = true
					}
				}
				target.TruncateKV(newPos)
				if draftKVPos > newPos {
					draft.TruncateKV(newPos)
					draftKVPos = newPos
				}
				pos = newPos
				if stopped {
					break
				}
				continue
			}
		}

		// 2. Step 1: Catch up draft KV [draftKVPos..pos] & get Top-2 + exact margin m1 for lastTok
		tD := time.Now()
		dCur := draftKVPos
		var t1a, t1b int
		var m1 float32
		for dCur <= pos {
			chunk := pos - dCur + 1
			if chunk > MaxSpecVerify {
				chunk = MaxSpecVerify
			}
			for i := 0; i < chunk; i++ {
				dToks[i] = histBuf[(dCur+i)-histOffset]
				dPos[i] = dCur + i
				dSlot[i] = dCur + i
				dMask[i] = (uint32(1) << uint(i+1)) - 1
			}
			draft.DraftTreeStepTop2Margin(dToks[:chunk], dPos[:chunk], dSlot[:chunk], dCur, dCur+chunk, dMask[:chunk], dTop1[:chunk], dTop2[:chunk], dMargin[:chunk])
			t1a = dTop1[chunk-1]
			t1b = dTop2[chunk-1]
			m1 = dMargin[chunk-1]
			dCur += chunk
		}

		// Case A: High-Confidence Root (m1 >= 3.5 -> p1 > 97%) -> Deep 0-sync DraftBurst chain!
		if m1 >= confDeepThresh && maxAvail >= 4 {
			kBurst := 4
			if kBurst > maxAvail-1 {
				kBurst = maxAvail - 1
			}
			if kBurst > 6 {
				kBurst = 6
			}
			draft.DraftBurstGreedy(t1a, pos+1, kBurst, burstBuf[:kBurst])
			stats.DraftNs += time.Since(tD).Nanoseconds()

			kChain := 1 + kBurst
			stats.DraftProposed += kChain
			tToks[0] = lastTok
			tToks[1] = t1a
			for i := 0; i < kBurst; i++ {
				tToks[2+i] = burstBuf[i]
			}
			tV := time.Now()
			target.VerifyBatchGreedy(tToks[:kChain+1], pos, vOut[:kChain+1])
			stats.VerifyNs += time.Since(tV).Nanoseconds()
			stats.Rounds++

			accepted := 0
			stopped := false
			for accepted < kChain && vOut[accepted] == tToks[accepted+1] {
				tok := tToks[accepted+1]
				out = append(out, tok)
				appendHist(tok)
				stats.TokensGenerated++
				stats.DraftAccepted++
				accepted++
				if (stopCheck != nil && stopCheck(tok)) || len(out) >= maxNewTokens {
					stopped = true
					break
				}
			}
			newPos := pos + accepted + 1
			if !stopped {
				bonus := vOut[accepted]
				out = append(out, bonus)
				appendHist(bonus)
				stats.TokensGenerated++
				lastTok = bonus
				if stopCheck != nil && stopCheck(bonus) {
					stopped = true
				}
			}
			target.TruncateKV(newPos)
			draftKVPos = pos + 1 + kBurst
			if draftKVPos > newPos {
				draftKVPos = newPos
				draft.TruncateKV(draftKVPos)
			}
			pos = newPos
			if stopped {
				break
			}
			continue
		}

		// Case B: Uncertain Root (m1 < 2.8) -> Probability-Guided OPT-Tree-8 with DEAGLE Early Stop!
		dToks[0], dToks[1] = t1a, t1b
		dPos[0], dPos[1] = pos+1, pos+1
		dSlot[0], dSlot[1] = pos+1, pos+2
		dMask[0], dMask[1] = 0b01, 0b10
		draft.DraftTreeStepTop2Margin(dToks[:2], dPos[:2], dSlot[:2], pos+1, pos+3, dMask[:2], dTop1[:2], dTop2[:2], dMargin[:2])
		t2aa, t2ab, m2a := dTop1[0], dTop2[0], dMargin[0]
		t2ba, t2bb, m2b := dTop1[1], dTop2[1], dMargin[1]

		p1a := sigmoidF32(m1)
		p1b := 1.0 - p1a
		p2aa := sigmoidF32(m2a)
		p2ba := sigmoidF32(m2b)

		var cTok = [4]int{t2aa, t2ab, t2ba, t2bb}
		var cPar = [4]int{1, 1, 2, 2}
		var cSurv = [4]float32{
			p1a * p2aa,
			p1a * (1.0 - p2aa),
			p1b * p2ba,
			p1b * (1.0 - p2ba),
		}
		var ord = [4]int{0, 1, 2, 3}
		for i := 0; i < 3; i++ {
			best := i
			for j := i + 1; j < 4; j++ {
				if cSurv[ord[j]] > cSurv[ord[best]] {
					best = j
				}
			}
			ord[i], ord[best] = ord[best], ord[i]
		}

		tToks[0], tPos[0], tSlot[0], tParent[0], tMask[0] = lastTok, pos, pos+0, -1, 1<<0
		tToks[1], tPos[1], tSlot[1], tParent[1], tMask[1] = t1a, pos+1, pos+1, 0, tMask[0]|(1<<1)
		tToks[2], tPos[2], tSlot[2], tParent[2], tMask[2] = t1b, pos+1, pos+2, 0, tMask[0]|(1<<2)
		for j := 0; j < 3; j++ {
			ci := ord[j]
			par := cPar[ci]
			node := 3 + j
			tToks[node] = cTok[ci]
			tPos[node] = pos + 2
			tSlot[node] = pos + node
			tParent[node] = par
			tMask[node] = tMask[par] | (uint32(1) << uint(node))
		}

		N := 6
		draftMaxNode := 3
		if cSurv[ord[0]] >= earlyStopSurv {
			for j := 0; j < 3; j++ {
				ci := ord[j]
				dToks[j] = cTok[ci]
				dPos[j] = pos + 2
				dSlot[j] = pos + 3 + j
				parBit := uint32(1 << 0)
				if cPar[ci] == 2 {
					parBit = uint32(1 << 1)
				}
				dMask[j] = parBit | (uint32(1) << uint(2+j))
			}
			draft.DraftTreeStepTop2Margin(dToks[:3], dPos[:3], dSlot[:3], pos+1, pos+6, dMask[:3], dTop1[:3], dTop2[:3], dMargin[:3])
			draftMaxNode = 6

			var s3 [3]float32
			for j := 0; j < 3; j++ {
				s3[j] = cSurv[ord[j]] * sigmoidF32(dMargin[j])
			}
			bestA, bestB := 0, 1
			if s3[1] > s3[0] {
				bestA, bestB = 1, 0
			}
			if s3[2] > s3[bestA] {
				bestB = bestA
				bestA = 2
			} else if s3[2] > s3[bestB] {
				bestB = 2
			}
			parA := 3 + bestA
			parB := 3 + bestB
			tToks[6], tPos[6], tSlot[6], tParent[6], tMask[6] = dTop1[bestA], pos+3, pos+6, parA, tMask[parA]|(1<<6)
			tToks[7], tPos[7], tSlot[7], tParent[7], tMask[7] = dTop1[bestB], pos+3, pos+7, parB, tMask[parB]|(1<<7)
			N = 8
		}
		stats.DraftNs += time.Since(tD).Nanoseconds()
		stats.DraftProposed += N - 1

		tV := time.Now()
		target.VerifyBatchTreeGreedy(tToks[:N], tPos[:N], tSlot[:N], pos, pos+N, tMask[:N], vOut[:N])
		stats.VerifyNs += time.Since(tV).Nanoseconds()
		stats.Rounds++

		curNode := 0
		accNodes[0] = 0
		accSlots[0] = pos
		accLen := 1
		stopped := false
		for {
			pred := vOut[curNode]
			nextNode := -1
			for c := curNode + 1; c < N; c++ {
				if tParent[c] == curNode && tToks[c] == pred {
					nextNode = c
					break
				}
			}
			if nextNode < 0 {
				out = append(out, pred)
				appendHist(pred)
				stats.TokensGenerated++
				lastTok = pred
				if (stopCheck != nil && stopCheck(pred)) || len(out) >= maxNewTokens {
					stopped = true
				}
				break
			}
			out = append(out, pred)
			appendHist(pred)
			stats.TokensGenerated++
			stats.DraftAccepted++
			accNodes[accLen] = nextNode
			accSlots[accLen] = pos + nextNode
			accLen++
			curNode = nextNode
			if (stopCheck != nil && stopCheck(pred)) || len(out) >= maxNewTokens {
				stopped = true
				break
			}
		}

		target.CompactTreeKV(accSlots[:accLen], pos)
		newPos := pos + accLen
		target.TruncateKV(newPos)

		draftKeep := 0
		for draftKeep < accLen && accNodes[draftKeep] < draftMaxNode {
			draftKeep++
		}
		draft.CompactTreeKV(accSlots[:draftKeep], pos)
		draftKVPos = pos + draftKeep
		draft.TruncateKV(draftKVPos)

		pos = newPos
		if stopped {
			break
		}
	}

	stats.TotalNs = time.Since(tStart).Nanoseconds()
	return out, stats
}

// matchSuffixDraft finds the most recent matching n-gram (n = 4, 3, 2) in hist and writes up to maxK
// continuation tokens into dst. Zero allocations!
func matchSuffixDraft(hist []int, maxK int, dst []int) int {
	return matchSuffixDraftMinGram(hist, 2, maxK, dst)
}

func matchSuffixDraftMinGram(hist []int, minGram, maxK int, dst []int) int {
	n := len(hist)
	if n < minGram+2 || maxK <= 0 {
		return 0
	}
	for gram := 4; gram >= minGram; gram-- {
		if n < gram+2 {
			continue
		}
		// Search backwards for most recent occurrence of hist[n-gram : n]
		for start := n - gram - 1; start >= 0; start-- {
			match := true
			for j := 0; j < gram; j++ {
				if hist[start+j] != hist[n-gram+j] {
					match = false
					break
				}
			}
			if match {
				avail := n - (start + gram)
				if avail > maxK {
					avail = maxK
				}
				if avail > 0 {
					copy(dst[:avail], hist[start+gram:start+gram+avail])
					return avail
				}
			}
		}
	}
	return 0
}
