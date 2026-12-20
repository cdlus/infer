package server

import (
	"fmt"
	"sync"
	"sync/atomic"
	"time"
	"unicode/utf8"

	"github.com/cdlus/infer/internal/backend"
	"github.com/cdlus/infer/internal/chat"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/scheduler"
	"github.com/cdlus/infer/internal/tokenizer"
)

// DeviceInfo describes the active inference accelerator and live KV cache state.
type DeviceInfo struct {
	DeviceName   string `json:"device_name"`
	Backend      string `json:"backend"`
	MaxSeqLen    int    `json:"max_seq_len"`
	RollingKV    bool   `json:"rolling_kv,omitempty"`
	Speculative  bool   `json:"speculative"`
	KVSeqLen     int    `json:"kv_seq_len"`
	KVUsedBytes  int64  `json:"kv_used_bytes"`
	KVTotalBytes int64  `json:"kv_total_bytes"`
}

// RollingKVBackend is an alias for backend.RollingKVBackend.
type RollingKVBackend = backend.RollingKVBackend

// SpeculativeStats is an alias for backend.SpeculativeStats.
type SpeculativeStats = backend.SpeculativeStats

// SpeculativeStreamer is an alias for backend.SpeculativeBackend.
type SpeculativeStreamer = backend.SpeculativeBackend

// Runner abstracts request execution across both CPU continuous-batching Scheduler
// and single-stream hardware accelerators (Qualcomm Hexagon NPU, Hybrid NPU/GPU/CPU, Adreno GPU).
type Runner interface {
	Submit(req scheduler.Request) (<-chan scheduler.TokenEvent, error)
	Stats() scheduler.Stats
	DeviceInfo() DeviceInfo
	ResetKV()
}

// StreamBackend is an alias for the canonical zero-allocation backend.Backend interface.
type StreamBackend = backend.Backend

// SchedulerRunner wraps the continuous-batching CPU Scheduler as a Runner.
type SchedulerRunner struct {
	sched      *scheduler.Scheduler
	deviceName string
	maxSeqLen  int
}

// NewSchedulerRunner constructs a Runner backed by the continuous-batching CPU Scheduler.
func NewSchedulerRunner(sched *scheduler.Scheduler, deviceName string, maxSeqLen int) *SchedulerRunner {
	if deviceName == "" {
		deviceName = "CPU (Continuous Batching + RadixAttention)"
	}
	return &SchedulerRunner{
		sched:      sched,
		deviceName: deviceName,
		maxSeqLen:  maxSeqLen,
	}
}

func (r *SchedulerRunner) Submit(req scheduler.Request) (<-chan scheduler.TokenEvent, error) {
	return r.sched.Submit(req)
}

func (r *SchedulerRunner) Stats() scheduler.Stats {
	return r.sched.Stats()
}

func (r *SchedulerRunner) DeviceInfo() DeviceInfo {
	st := r.sched.Stats()
	usedBytes := int64(0)
	if st.Paged.TotalBlocks > 0 {
		usedBytes = (int64(st.Paged.BytesTotal) * int64(st.Paged.UsedBlocks)) / int64(st.Paged.TotalBlocks)
	}
	return DeviceInfo{
		DeviceName:   r.deviceName,
		Backend:      "cpu",
		MaxSeqLen:    r.maxSeqLen,
		KVSeqLen:     st.Paged.UsedBlocks * kvcache.PageBlockSize,
		KVUsedBytes:  usedBytes,
		KVTotalBytes: int64(st.Paged.BytesTotal),
	}
}

func (r *SchedulerRunner) ResetKV() {
	// Continuous-batching scheduler manages Paged/Radix blocks automatically per request.
}

// EngineRunner executes streaming OpenAI requests directly on NPU, Hybrid, or GPU backends
// with serialized exclusive access, prefix KV cache reuse across chat turns, optional
// streaming AR-8 lossless speculative decoding, and clean cancellation.
type EngineRunner struct {
	be         StreamBackend
	tok        *tokenizer.Tokenizer
	backendTag string
	deviceName string
	spec       SpeculativeStreamer

	mu                   sync.Mutex
	activeRequests       atomic.Int64
	queuedRequests       atomic.Int64
	totalRequests        atomic.Int64
	completedRequests    atomic.Int64
	totalSteps           atomic.Int64
	totalPromptTokens    atomic.Int64
	totalCachedTokens    atomic.Int64
	totalGeneratedTokens atomic.Int64
	prefixHits           atomic.Int64
	totalLookups         atomic.Int64
	specTargetPasses     atomic.Int64
	specVerifyPasses     atomic.Int64
	specDraftProposed    atomic.Int64
	specDraftAccepted    atomic.Int64
	specTokensEmitted    atomic.Int64
}

// NewEngineRunner wraps an NPU, Hybrid, or GPU engine for live HTTP SSE serving.
func NewEngineRunner(be StreamBackend, tok *tokenizer.Tokenizer, backendTag, deviceName string) *EngineRunner {
	if backendTag == "" {
		backendTag = "accelerator"
	}
	if deviceName == "" {
		deviceName = backendTag
	}
	return &EngineRunner{
		be:         be,
		tok:        tok,
		backendTag: backendTag,
		deviceName: deviceName,
	}
}

// EnableSpeculative attaches a streaming lossless multi-token speculative verifier
// (e.g. Hexagon NPU AR-8 Split-KV + SuffixDecoding) used automatically on greedy requests.
func (r *EngineRunner) EnableSpeculative(spec SpeculativeStreamer) {
	r.spec = spec
}

// SpecStats returns cumulative lossless speculative decoding metrics for /metrics.
func (r *EngineRunner) SpecStats() SpeculativeStats {
	return SpeculativeStats{
		TargetPasses:  r.specTargetPasses.Load(),
		VerifyPasses:  r.specVerifyPasses.Load(),
		DraftProposed: r.specDraftProposed.Load(),
		DraftAccepted: r.specDraftAccepted.Load(),
		TokensEmitted: r.specTokensEmitted.Load(),
	}
}

func (r *EngineRunner) supportsRollingKV() bool {
	if rb, ok := r.be.(RollingKVBackend); ok {
		return rb.SupportsRollingKV()
	}
	return false
}

func (r *EngineRunner) DeviceInfo() DeviceInfo {
	st := r.be.KVStats()
	return DeviceInfo{
		DeviceName:   r.deviceName,
		Backend:      r.backendTag,
		MaxSeqLen:    r.be.GetMaxSeqLen(),
		RollingKV:    r.supportsRollingKV(),
		Speculative:  r.spec != nil,
		KVSeqLen:     st.SeqLen,
		KVUsedBytes:  int64(st.BytesUsed),
		KVTotalBytes: int64(st.BytesTotal),
	}
}

func (r *EngineRunner) ResetKV() {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.be.ResetKV()
}

func (r *EngineRunner) Stats() scheduler.Stats {
	kv := r.be.KVStats()
	usedBlocks := (kv.SeqLen + kvcache.PageBlockSize - 1) / kvcache.PageBlockSize
	totalBlocks := (kv.MaxSeqLen + kvcache.PageBlockSize - 1) / kvcache.PageBlockSize
	return scheduler.Stats{
		ActiveRequests:       r.activeRequests.Load(),
		QueuedRequests:       r.queuedRequests.Load(),
		TotalRequests:        r.totalRequests.Load(),
		CompletedRequests:    r.completedRequests.Load(),
		TotalSteps:           r.totalSteps.Load(),
		TotalPromptTokens:    r.totalPromptTokens.Load(),
		TotalCachedTokens:    r.totalCachedTokens.Load(),
		TotalGeneratedTokens: r.totalGeneratedTokens.Load(),
		Radix: kvcache.RadixStats{
			TotalLookups:      r.totalLookups.Load(),
			PrefixHits:        r.prefixHits.Load(),
			TotalPromptTokens: r.totalPromptTokens.Load(),
			CachedTokens:      r.totalCachedTokens.Load(),
			CachedBlocks:      usedBlocks,
		},
		Paged: kvcache.PagedStats{
			UsedBlocks:  usedBlocks,
			TotalBlocks: totalBlocks,
			BytesTotal:  kv.BytesTotal,
		},
	}
}

func decodeStreamTokenBytes(tok *tokenizer.Tokenizer, id int) []byte {
	return chat.DecodeStreamTokenBytes(tok, id)
}

func (r *EngineRunner) isStop(tok int, extra []int) bool {
	if r.tok.IsStopToken(tok) {
		return true
	}
	for _, st := range extra {
		if tok == st {
			return true
		}
	}
	return false
}

func (r *EngineRunner) Submit(req scheduler.Request) (<-chan scheduler.TokenEvent, error) {
	if len(req.PromptTokens) == 0 {
		return nil, fmt.Errorf("prompt must not be empty")
	}
	maxSeq := r.be.GetMaxSeqLen()
	rolling := r.supportsRollingKV()
	promptTokens := req.PromptTokens
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		if rolling {
			maxTok = 4096
		} else {
			maxTok = 256
		}
	}
	if rolling {
		// Rolling attention-sink KV streams arbitrarily long prompts & completions without
		// truncating at the physical window size; keep a generous sanity bound on single-turn cap.
		if len(promptTokens) > 32768 {
			promptTokens = promptTokens[len(promptTokens)-32768:]
		}
		if maxTok > 16384 {
			maxTok = 16384
		}
	} else {
		// Keep prompt safely within fixed KV capacity (leave room for generation) by keeping newest suffix if needed.
		if maxSeq > 8 && len(promptTokens) >= maxSeq-4 {
			keep := maxSeq - 32
			if keep < 4 {
				keep = maxSeq - 4
			}
			promptTokens = promptTokens[len(promptTokens)-keep:]
		}
		avail := maxSeq - len(promptTokens) - 1
		if avail < 1 {
			return nil, fmt.Errorf("prompt length (%d) exceeds engine max-seq (%d)", len(req.PromptTokens), maxSeq)
		}
		if maxTok > avail {
			maxTok = avail
		}
	}

	ch := make(chan scheduler.TokenEvent, 64)
	r.totalRequests.Add(1)
	r.queuedRequests.Add(1)

	go func() {
		defer close(ch)

		r.mu.Lock()
		r.queuedRequests.Add(-1)
		if req.Ctx != nil && req.Ctx.Err() != nil {
			r.mu.Unlock()
			ch <- scheduler.TokenEvent{Done: true, FinishReason: "cancelled"}
			return
		}
		r.activeRequests.Add(1)
		defer func() {
			r.activeRequests.Add(-1)
			r.completedRequests.Add(1)
			r.mu.Unlock()
		}()

		start := time.Now()
		r.totalLookups.Add(1)
		r.totalPromptTokens.Add(int64(len(promptTokens)))

		logits, reused, _ := r.be.PrefillWithPrefixCache(promptTokens)
		if reused > 0 {
			r.prefixHits.Add(1)
			r.totalCachedTokens.Add(int64(reused))
		}
		r.totalSteps.Add(1)

		sampler := r.be.GetSampler()
		recent := make([]int, 0, len(promptTokens)+maxTok)
		recent = append(recent, promptTokens...)

		nextTok := sampler.Sample(logits, req.Sample, recent)
		ttftMs := float64(time.Since(start).Microseconds()) / 1000.0

		var pendingUTF8 []byte
		flushUTF8 := func(force bool) string {
			if len(pendingUTF8) == 0 {
				return ""
			}
			if force || utf8.Valid(pendingUTF8) {
				s := string(pendingUTF8)
				pendingUTF8 = pendingUTF8[:0]
				return s
			}
			// Emit all complete leading runes while holding back incomplete trailing UTF-8 bytes.
			cut := 0
			for cut < len(pendingUTF8) {
				if !utf8.FullRune(pendingUTF8[cut:]) {
					break
				}
				_, sz := utf8.DecodeRune(pendingUTF8[cut:])
				cut += sz
			}
			if cut == 0 {
				return ""
			}
			s := string(pendingUTF8[:cut])
			n := copy(pendingUTF8, pendingUTF8[cut:])
			pendingUTF8 = pendingUTF8[:n]
			return s
		}

		pos := len(promptTokens)
		genCount := 0

		// Fast path: lossless streaming AR-8 speculative decode (greedy OR sampled via rejection sampling)!
		if r.spec != nil {
			if r.isStop(nextTok, req.StopTokens) {
				ch <- scheduler.TokenEvent{
					Done:             true,
					FinishReason:     "stop",
					PromptTokens:     len(promptTokens),
					CachedTokens:     reused,
					CompletionTokens: 0,
					TTFTMs:           ttftMs,
					TotalMs:          float64(time.Since(start).Microseconds()) / 1000.0,
				}
				return
			}
			genCount = 1
			r.totalGeneratedTokens.Add(1)
			pendingUTF8 = append(pendingUTF8, decodeStreamTokenBytes(r.tok, nextTok)...)
			if maxTok == 1 || (!rolling && pos >= maxSeq-1) {
				ch <- scheduler.TokenEvent{
					TokenID:          nextTok,
					Text:             flushUTF8(true),
					Done:             true,
					FinishReason:     "length",
					PromptTokens:     len(promptTokens),
					CachedTokens:     reused,
					CompletionTokens: genCount,
					TTFTMs:           ttftMs,
					TotalMs:          float64(time.Since(start).Microseconds()) / 1000.0,
				}
				return
			}
			if text := flushUTF8(false); text != "" {
				ch <- scheduler.TokenEvent{
					TokenID:          nextTok,
					Text:             text,
					PromptTokens:     len(promptTokens),
					CachedTokens:     reused,
					CompletionTokens: genCount,
					TTFTMs:           ttftMs,
				}
			}

			hist := make([]int, len(promptTokens)+maxTok+1)
			copy(hist, promptTokens)
			hist[len(promptTokens)] = nextTok

			finishReason := "length"
			_, _, st := r.spec.DecodeSpeculativeStream(hist, len(promptTokens)+1, pos, maxTok-1, 7, req.Sample, func(tokID int) bool {
				if req.Ctx != nil && req.Ctx.Err() != nil {
					finishReason = "cancelled"
					return false
				}
				if r.isStop(tokID, req.StopTokens) {
					finishReason = "stop"
					return false
				}
				genCount++
				r.totalGeneratedTokens.Add(1)
				pendingUTF8 = append(pendingUTF8, decodeStreamTokenBytes(r.tok, tokID)...)
				if text := flushUTF8(false); text != "" {
					ch <- scheduler.TokenEvent{
						TokenID:          tokID,
						Text:             text,
						PromptTokens:     len(promptTokens),
						CachedTokens:     reused,
						CompletionTokens: genCount,
						TTFTMs:           ttftMs,
					}
				}
				return true
			})
			r.totalSteps.Add(st.TargetPasses)
			r.specTargetPasses.Add(st.TargetPasses)
			r.specVerifyPasses.Add(st.VerifyPasses)
			r.specDraftProposed.Add(st.DraftProposed)
			r.specDraftAccepted.Add(st.DraftAccepted)
			r.specTokensEmitted.Add(st.TokensEmitted)

			ch <- scheduler.TokenEvent{
				Text:             flushUTF8(true),
				Done:             true,
				FinishReason:     finishReason,
				PromptTokens:     len(promptTokens),
				CachedTokens:     reused,
				CompletionTokens: genCount,
				TTFTMs:           ttftMs,
				TotalMs:          float64(time.Since(start).Microseconds()) / 1000.0,
			}
			return
		}

		for {
			if req.Ctx != nil && req.Ctx.Err() != nil {
				ch <- scheduler.TokenEvent{
					Text:             flushUTF8(true),
					Done:             true,
					FinishReason:     "cancelled",
					PromptTokens:     len(promptTokens),
					CachedTokens:     reused,
					CompletionTokens: genCount,
					TTFTMs:           ttftMs,
					TotalMs:          float64(time.Since(start).Microseconds()) / 1000.0,
				}
				return
			}

			isStop := r.isStop(nextTok, req.StopTokens)
			if isStop {
				ch <- scheduler.TokenEvent{
					Text:             flushUTF8(true),
					Done:             true,
					FinishReason:     "stop",
					PromptTokens:     len(promptTokens),
					CachedTokens:     reused,
					CompletionTokens: genCount,
					TTFTMs:           ttftMs,
					TotalMs:          float64(time.Since(start).Microseconds()) / 1000.0,
				}
				return
			}

			genCount++
			r.totalGeneratedTokens.Add(1)
			recent = append(recent, nextTok)
			pendingUTF8 = append(pendingUTF8, decodeStreamTokenBytes(r.tok, nextTok)...)

			isLen := genCount >= maxTok || (!rolling && pos >= maxSeq-1)
			if isLen {
				ch <- scheduler.TokenEvent{
					TokenID:          nextTok,
					Text:             flushUTF8(true),
					Done:             true,
					FinishReason:     "length",
					PromptTokens:     len(promptTokens),
					CachedTokens:     reused,
					CompletionTokens: genCount,
					TTFTMs:           ttftMs,
					TotalMs:          float64(time.Since(start).Microseconds()) / 1000.0,
				}
				return
			}

			if text := flushUTF8(false); text != "" {
				ch <- scheduler.TokenEvent{
					TokenID:          nextTok,
					Text:             text,
					PromptTokens:     len(promptTokens),
					CachedTokens:     reused,
					CompletionTokens: genCount,
					TTFTMs:           ttftMs,
				}
			}

			logits = r.be.Forward(nextTok, pos)
			pos++
			r.totalSteps.Add(1)
			nextTok = sampler.Sample(logits, req.Sample, recent)
		}
	}()

	return ch, nil
}
