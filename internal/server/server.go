package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"runtime"
	"strings"
	"sync/atomic"
	"time"

	"github.com/cdlus/infer/internal/chat"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/scheduler"
	"github.com/cdlus/infer/internal/tokenizer"
)

// Server exposes a zero-dependency OpenAI-compatible HTTP API (/v1/chat/completions,
// /v1/completions, /v1/models, /health, /metrics) backed by CPU continuous batching,
// Qualcomm Hexagon NPU, Hybrid NPU/GPU/CPU, or Adreno GPU.
type Server struct {
	runner    Runner
	tok       *tokenizer.Tokenizer
	modelID   string
	arch      string
	createdAt int64
	reqSeq    atomic.Uint64
	mux       *http.ServeMux
}

// New constructs an OpenAI-compatible HTTP server around a CPU continuous-batching Scheduler.
func New(sched *scheduler.Scheduler, tok *tokenizer.Tokenizer, modelID, arch string) *Server {
	return NewWithRunner(NewSchedulerRunner(sched, "", 0), tok, modelID, arch)
}

// NewWithRunner constructs an OpenAI-compatible HTTP server around any Runner
// (CPU continuous batching, Qualcomm Hexagon NPU, Hybrid NPU/GPU/CPU, or Adreno GPU).
func NewWithRunner(runner Runner, tok *tokenizer.Tokenizer, modelID, arch string) *Server {
	if modelID == "" {
		modelID = "infer"
	}
	s := &Server{
		runner:    runner,
		tok:       tok,
		modelID:   modelID,
		arch:      strings.ToLower(arch),
		createdAt: time.Now().Unix(),
		mux:       http.NewServeMux(),
	}
	s.mux.HandleFunc("/api/info", s.handleInfo)
	s.mux.HandleFunc("/api/reset-kv", s.handleResetKV)
	s.mux.HandleFunc("/health", s.handleHealth)
	s.mux.HandleFunc("/metrics", s.handleMetrics)
	s.mux.HandleFunc("/v1/models", s.handleModels)
	s.mux.HandleFunc("/v1/chat/completions", s.handleChatCompletions)
	s.mux.HandleFunc("/v1/completions", s.handleCompletions)
	return s
}

// Handler returns the root http.Handler (with permissive CORS headers for local web clients).
func (s *Server) Handler() http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Access-Control-Allow-Origin", "*")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		s.mux.ServeHTTP(w, r)
	})
}

// ListenAndServe starts the HTTP server on addr and shuts down cleanly when ctx is cancelled.
func (s *Server) ListenAndServe(ctx context.Context, addr string) error {
	httpSrv := &http.Server{
		Addr:              addr,
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}
	errCh := make(chan error, 1)
	go func() {
		if err := httpSrv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			errCh <- err
		}
		close(errCh)
	}()
	select {
	case <-ctx.Done():
		shutCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(shutCtx)
		return nil
	case err := <-errCh:
		return err
	}
}

// --- Wire DTOs (OpenAI Chat & Completions API v1) ---

type chatMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

func (m chatMessage) textContent() string {
	if len(m.Content) == 0 {
		return ""
	}
	var s string
	if err := json.Unmarshal(m.Content, &s); err == nil {
		return s
	}
	// OpenAI multi-part array content (used by Open WebUI and modern clients):
	// [{"type":"text","text":"..."}]
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(m.Content, &parts); err == nil {
		var sb strings.Builder
		for _, p := range parts {
			if p.Text != "" {
				if sb.Len() > 0 {
					sb.WriteByte('\n')
				}
				sb.WriteString(p.Text)
			}
		}
		return sb.String()
	}
	return ""
}

type chatCompletionReq struct {
	Model               string         `json:"model"`
	Messages            []chatMessage  `json:"messages"`
	MaxTokens           int            `json:"max_tokens"`
	MaxCompletionTokens int            `json:"max_completion_tokens"`
	Temperature         *float32       `json:"temperature"`
	TopP                *float32       `json:"top_p"`
	TopK                *int           `json:"top_k"`
	RepetitionPenalty   *float32       `json:"repetition_penalty"`
	EnableThinking      *bool          `json:"enable_thinking"`
	ChatTemplateKwargs  map[string]any `json:"chat_template_kwargs"`
	Stream              bool           `json:"stream"`
}

type completionReq struct {
	Model             string   `json:"model"`
	Prompt            string   `json:"prompt"`
	MaxTokens         int      `json:"max_tokens"`
	Temperature       *float32 `json:"temperature"`
	TopP              *float32 `json:"top_p"`
	TopK              *int     `json:"top_k"`
	RepetitionPenalty *float32 `json:"repetition_penalty"`
	Stream            bool     `json:"stream"`
}

type promptTokensDetails struct {
	CachedTokens int `json:"cached_tokens"`
}

type usageStats struct {
	PromptTokens        int                 `json:"prompt_tokens"`
	CompletionTokens    int                 `json:"completion_tokens"`
	TotalTokens         int                 `json:"total_tokens"`
	PromptTokensDetails promptTokensDetails `json:"prompt_tokens_details"`
	ResponseTokPerSec   float64             `json:"response_token/s,omitempty"`
	PromptTokPerSec     float64             `json:"prompt_token/s,omitempty"`
	TotalDurationNs     int64               `json:"total_duration,omitempty"`
	PromptEvalDurNs     int64               `json:"prompt_eval_duration,omitempty"`
	EvalDurationNs      int64               `json:"eval_duration,omitempty"`
	ApproximateTotal    string              `json:"approximate_total,omitempty"`
}

// llamaTimings mirrors llama.cpp's timings object so Open WebUI's info popup
// automatically folds in cache hits, prompt/decode TPS, and ms timings!
type llamaTimings struct {
	CacheN             int     `json:"cache_n"`
	PromptN            int     `json:"prompt_n"`
	PromptMs           float64 `json:"prompt_ms"`
	PromptPerSecond    float64 `json:"prompt_per_second"`
	PredictedN         int     `json:"predicted_n"`
	PredictedMs        float64 `json:"predicted_ms"`
	PredictedPerSecond float64 `json:"predicted_per_second"`
}

func round2(v float64) float64 {
	return float64(int64(v*100+0.5)) / 100.0
}

func buildUsageAndTimings(ev scheduler.TokenEvent) (usageStats, llamaTimings, float64) {
	computedPrompt := ev.PromptTokens - ev.CachedTokens
	if computedPrompt < 0 {
		computedPrompt = 0
	}
	evalMs := ev.TotalMs - ev.TTFTMs
	if evalMs < 0 {
		evalMs = 0
	}
	decodeTPS := 0.0
	if ev.CompletionTokens > 1 && evalMs > 0 {
		decodeTPS = float64(ev.CompletionTokens-1) / (evalMs / 1000.0)
	} else if ev.CompletionTokens > 0 && ev.TotalMs > 0 {
		decodeTPS = float64(ev.CompletionTokens) / (ev.TotalMs / 1000.0)
	}
	promptTPS := 0.0
	if computedPrompt > 0 && ev.TTFTMs > 0 {
		promptTPS = float64(computedPrompt) / (ev.TTFTMs / 1000.0)
	} else if ev.PromptTokens > 0 && ev.TTFTMs > 0 {
		promptTPS = float64(ev.PromptTokens) / (ev.TTFTMs / 1000.0)
	}
	totSec := int64(ev.TotalMs / 1000.0)
	approx := fmt.Sprintf("%dh%dm%ds", totSec/3600, (totSec%3600)/60, totSec%60)

	u := usageStats{
		PromptTokens:     ev.PromptTokens,
		CompletionTokens: ev.CompletionTokens,
		TotalTokens:      ev.PromptTokens + ev.CompletionTokens,
		PromptTokensDetails: promptTokensDetails{
			CachedTokens: ev.CachedTokens,
		},
		ResponseTokPerSec: round2(decodeTPS),
		PromptTokPerSec:   round2(promptTPS),
		TotalDurationNs:   int64(ev.TotalMs * 1e6),
		PromptEvalDurNs:   int64(ev.TTFTMs * 1e6),
		EvalDurationNs:    int64(evalMs * 1e6),
		ApproximateTotal:  approx,
	}
	tm := llamaTimings{
		CacheN:             ev.CachedTokens,
		PromptN:            computedPrompt,
		PromptMs:           round2(ev.TTFTMs),
		PromptPerSecond:    round2(promptTPS),
		PredictedN:         ev.CompletionTokens,
		PredictedMs:        round2(evalMs),
		PredictedPerSecond: round2(decodeTPS),
	}
	return u, tm, decodeTPS
}

type timingExt struct {
	TTFTMs    float64 `json:"ttft_ms"`
	TotalMs   float64 `json:"total_ms"`
	TokPerSec float64 `json:"tok_per_sec"`
	Device    string  `json:"device,omitempty"`
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeOpenAIError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    "invalid_request_error",
			"code":    code,
		},
	})
}

func (s *Server) activeModelMeta() (modelID, arch string, tok *tokenizer.Tokenizer) {
	if sw, ok := s.runner.(ModelSwitcher); ok {
		id, a, t := sw.ActiveModel()
		if id != "" {
			return id, a, t
		}
	}
	return s.modelID, s.arch, s.tok
}

func (s *Server) ensureModel(reqModel string) (modelID, arch string, tok *tokenizer.Tokenizer, err error) {
	if sw, ok := s.runner.(ModelSwitcher); ok {
		return sw.EnsureModel(reqModel)
	}
	return s.modelID, s.arch, s.tok, nil
}

func (s *Server) handleInfo(w http.ResponseWriter, r *http.Request) {
	id, arch, _ := s.activeModelMeta()
	writeJSON(w, http.StatusOK, map[string]any{
		"model":  id,
		"arch":   arch,
		"device": s.runner.DeviceInfo(),
	})
}

func (s *Server) handleResetKV(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeOpenAIError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	s.runner.ResetKV()
	writeJSON(w, http.StatusOK, map[string]any{"status": "ok"})
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	st := s.runner.Stats()
	dev := s.runner.DeviceInfo()
	id, _, _ := s.activeModelMeta()
	writeJSON(w, http.StatusOK, map[string]any{
		"status":          "ok",
		"model":           id,
		"device":          dev.DeviceName,
		"backend":         dev.Backend,
		"active_requests": st.ActiveRequests,
		"queued_requests": st.QueuedRequests,
	})
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	if sw, ok := s.runner.(ModelSwitcher); ok {
		entries := sw.ListModels()
		data := make([]map[string]any, len(entries))
		for i, e := range entries {
			data[i] = map[string]any{
				"id":       e.ID,
				"object":   "model",
				"created":  s.createdAt,
				"owned_by": "infer",
			}
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"object": "list",
			"data":   data,
		})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data": []map[string]any{
			{
				"id":       s.modelID,
				"object":   "model",
				"created":  s.createdAt,
				"owned_by": "infer",
			},
		},
	})
}

func (s *Server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	st := s.runner.Stats()
	dev := s.runner.DeviceInfo()
	id, _, _ := s.activeModelMeta()
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	hitRate := 0.0
	if st.Radix.TotalPromptTokens > 0 {
		hitRate = float64(st.Radix.CachedTokens) / float64(st.Radix.TotalPromptTokens)
	}
	m := map[string]any{
		"model":                  id,
		"device":                 dev.DeviceName,
		"backend":                dev.Backend,
		"speculative_enabled":    dev.Speculative,
		"active_requests":        st.ActiveRequests,
		"queued_requests":        st.QueuedRequests,
		"total_requests":         st.TotalRequests,
		"completed_requests":     st.CompletedRequests,
		"total_steps":            st.TotalSteps,
		"total_prompt_tokens":    st.TotalPromptTokens,
		"total_cached_tokens":    st.TotalCachedTokens,
		"total_generated_tokens": st.TotalGeneratedTokens,
		"radix_prefix_hits":      st.Radix.PrefixHits,
		"radix_total_lookups":    st.Radix.TotalLookups,
		"radix_token_hit_rate":   hitRate,
		"radix_cached_blocks":    st.Radix.CachedBlocks,
		"radix_evicted_blocks":   st.Radix.EvictedBlocks,
		"paged_kv_used_blocks":   st.Paged.UsedBlocks,
		"paged_kv_total_blocks":  st.Paged.TotalBlocks,
		"paged_kv_bytes":         st.Paged.BytesTotal,
		"go_heap_alloc_bytes":    ms.HeapAlloc,
		"go_num_gc":              ms.NumGC,
	}
	if er, ok := s.runner.(*EngineRunner); ok && dev.Speculative {
		ss := er.SpecStats()
		tpp, acc := 0.0, 0.0
		if ss.TargetPasses > 0 {
			tpp = float64(ss.TokensEmitted) / float64(ss.TargetPasses)
		}
		if ss.DraftProposed > 0 {
			acc = float64(ss.DraftAccepted) / float64(ss.DraftProposed)
		}
		m["spec_target_passes"] = ss.TargetPasses
		m["spec_verify_passes"] = ss.VerifyPasses
		m["spec_draft_proposed"] = ss.DraftProposed
		m["spec_draft_accepted"] = ss.DraftAccepted
		m["spec_tokens_per_pass"] = tpp
		m["spec_accept_rate"] = acc
	}
	writeJSON(w, http.StatusOK, m)
}

func formatChatMessagesFor(arch string, tok *tokenizer.Tokenizer, msgs []chatMessage, enableThinking bool) string {
	cm := make([]chat.Message, len(msgs))
	for i, m := range msgs {
		cm[i] = chat.Message{Role: m.Role, Content: m.textContent()}
	}
	tpl := ""
	if tok != nil {
		tpl = tok.ChatTemplate
	}
	kind := chat.DetectTemplate(arch, tpl)
	return chat.Format(kind, cm, chat.FormatOptions{
		EnableThinking:      enableThinking,
		AddGenerationPrompt: true,
	})
}

func buildSampleParams(arch string, temp, topP, rep *float32, topK *int) engine.SampleParams {
	sp := chat.DefaultSampleParams(arch)
	if temp != nil {
		sp.Temperature = *temp
		if *temp <= 0 && rep == nil {
			// Explicit greedy request (temperature=0): keep pure greedy unless rep_penalty was also set.
			sp.RepPenalty = 1.0
		}
	}
	if topP != nil {
		sp.TopP = *topP
	}
	if topK != nil {
		sp.TopK = *topK
	}
	if rep != nil {
		sp.RepPenalty = *rep
	}
	return sp
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeOpenAIError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req chatCompletionReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid json: "+err.Error())
		return
	}
	if len(req.Messages) == 0 {
		writeOpenAIError(w, http.StatusBadRequest, "messages must not be empty")
		return
	}
	modelID, arch, tok, err := s.ensureModel(req.Model)
	if err != nil {
		writeOpenAIError(w, http.StatusNotFound, err.Error())
		return
	}
	maxTok := req.MaxTokens
	if req.MaxCompletionTokens > 0 {
		maxTok = req.MaxCompletionTokens
	}
	if maxTok <= 0 {
		dev := s.runner.DeviceInfo()
		if dev.RollingKV {
			maxTok = dev.MaxSeqLen * 2
			if maxTok < 4096 {
				maxTok = 4096
			}
		} else if dev.MaxSeqLen > 0 {
			maxTok = dev.MaxSeqLen
			if maxTok > 8192 {
				maxTok = 8192
			}
		} else {
			maxTok = 2048
		}
	}

	enableThinking := true
	if req.EnableThinking != nil {
		enableThinking = *req.EnableThinking
	} else if req.ChatTemplateKwargs != nil {
		if v, ok := req.ChatTemplateKwargs["enable_thinking"].(bool); ok {
			enableThinking = v
		}
	}

	promptText := formatChatMessagesFor(arch, tok, req.Messages, enableThinking)
	promptIDs := tok.Encode(promptText, true)
	sp := buildSampleParams(arch, req.Temperature, req.TopP, req.RepetitionPenalty, req.TopK)

	ch, err := s.runner.Submit(scheduler.Request{
		Ctx:          r.Context(),
		PromptTokens: promptIDs,
		MaxTokens:    maxTok,
		Sample:       sp,
	})
	if err != nil {
		writeOpenAIError(w, http.StatusBadRequest, err.Error())
		return
	}

	reqID := fmt.Sprintf("chatcmpl-%d", s.reqSeq.Add(1))
	created := time.Now().Unix()

	if req.Stream {
		s.streamChatSSE(w, reqID, created, modelID, ch)
		return
	}

	var content strings.Builder
	var lastEv scheduler.TokenEvent
	for ev := range ch {
		if ev.Err != nil {
			writeOpenAIError(w, http.StatusInternalServerError, ev.Err.Error())
			return
		}
		content.WriteString(ev.Text)
		lastEv = ev
	}
	u, tm, tps := buildUsageAndTimings(lastEv)
	writeJSON(w, http.StatusOK, map[string]any{
		"id":      reqID,
		"object":  "chat.completion",
		"created": created,
		"model":   modelID,
		"choices": []map[string]any{
			{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": content.String(),
				},
				"finish_reason": lastEv.FinishReason,
			},
		},
		"usage":   u,
		"timings": tm,
		"x_go_infer": timingExt{
			TTFTMs:    lastEv.TTFTMs,
			TotalMs:   lastEv.TotalMs,
			TokPerSec: tps,
			Device:    s.runner.DeviceInfo().DeviceName,
		},
	})
}

func (s *Server) streamChatSSE(w http.ResponseWriter, reqID string, created int64, modelID string, ch <-chan scheduler.TokenEvent) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	flusher, canFlush := w.(http.Flusher)

	enc := json.NewEncoder(w)
	first := true
	devName := s.runner.DeviceInfo().DeviceName
	for ev := range ch {
		if ev.Err != nil {
			break
		}
		if ev.Text != "" || first {
			delta := map[string]any{}
			if first {
				delta["role"] = "assistant"
				first = false
			}
			if ev.Text != "" {
				delta["content"] = ev.Text
			}
			_, _ = w.Write([]byte("data: "))
			_ = enc.Encode(map[string]any{
				"id":      reqID,
				"object":  "chat.completion.chunk",
				"created": created,
				"model":   modelID,
				"choices": []map[string]any{
					{"index": 0, "delta": delta, "finish_reason": nil},
				},
			})
			_, _ = w.Write([]byte("\n"))
			if canFlush {
				flusher.Flush()
			}
		}
		if ev.Done {
			u, tm, tps := buildUsageAndTimings(ev)
			_, _ = w.Write([]byte("data: "))
			_ = enc.Encode(map[string]any{
				"id":      reqID,
				"object":  "chat.completion.chunk",
				"created": created,
				"model":   modelID,
				"choices": []map[string]any{
					{"index": 0, "delta": map[string]any{}, "finish_reason": ev.FinishReason},
				},
				"usage":   u,
				"timings": tm,
				"x_go_infer": timingExt{
					TTFTMs:    ev.TTFTMs,
					TotalMs:   ev.TotalMs,
					TokPerSec: tps,
					Device:    devName,
				},
			})
			_, _ = w.Write([]byte("\ndata: [DONE]\n\n"))
			if canFlush {
				flusher.Flush()
			}
		}
	}
}

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeOpenAIError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req completionReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		writeOpenAIError(w, http.StatusBadRequest, "invalid json: "+err.Error())
		return
	}
	if req.Prompt == "" {
		writeOpenAIError(w, http.StatusBadRequest, "prompt must not be empty")
		return
	}
	modelID, arch, tok, err := s.ensureModel(req.Model)
	if err != nil {
		writeOpenAIError(w, http.StatusNotFound, err.Error())
		return
	}
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		dev := s.runner.DeviceInfo()
		if dev.RollingKV {
			maxTok = dev.MaxSeqLen * 2
			if maxTok < 4096 {
				maxTok = 4096
			}
		} else if dev.MaxSeqLen > 0 {
			maxTok = dev.MaxSeqLen
			if maxTok > 8192 {
				maxTok = 8192
			}
		} else {
			maxTok = 2048
		}
	}
	promptIDs := tok.Encode(req.Prompt, true)
	sp := buildSampleParams(arch, req.Temperature, req.TopP, req.RepetitionPenalty, req.TopK)

	ch, err := s.runner.Submit(scheduler.Request{
		Ctx:          r.Context(),
		PromptTokens: promptIDs,
		MaxTokens:    maxTok,
		Sample:       sp,
	})
	if err != nil {
		writeOpenAIError(w, http.StatusBadRequest, err.Error())
		return
	}

	reqID := fmt.Sprintf("cmpl-%d", s.reqSeq.Add(1))
	created := time.Now().Unix()

	if req.Stream {
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		flusher, canFlush := w.(http.Flusher)
		enc := json.NewEncoder(w)
		for ev := range ch {
			if ev.Err != nil {
				break
			}
			var fr any
			if ev.Done {
				fr = ev.FinishReason
			}
			_, _ = w.Write([]byte("data: "))
			_ = enc.Encode(map[string]any{
				"id":      reqID,
				"object":  "text_completion",
				"created": created,
				"model":   modelID,
				"choices": []map[string]any{
					{"index": 0, "text": ev.Text, "finish_reason": fr},
				},
			})
			_, _ = w.Write([]byte("\n"))
			if ev.Done {
				_, _ = w.Write([]byte("data: [DONE]\n\n"))
			}
			if canFlush {
				flusher.Flush()
			}
		}
		return
	}

	var content strings.Builder
	var lastEv scheduler.TokenEvent
	for ev := range ch {
		if ev.Err != nil {
			writeOpenAIError(w, http.StatusInternalServerError, ev.Err.Error())
			return
		}
		content.WriteString(ev.Text)
		lastEv = ev
	}
	u, tm, tps := buildUsageAndTimings(lastEv)
	writeJSON(w, http.StatusOK, map[string]any{
		"id":      reqID,
		"object":  "text_completion",
		"created": created,
		"model":   modelID,
		"choices": []map[string]any{
			{"index": 0, "text": content.String(), "finish_reason": lastEv.FinishReason},
		},
		"usage":   u,
		"timings": tm,
		"x_go_infer": timingExt{
			TTFTMs:    lastEv.TTFTMs,
			TotalMs:   lastEv.TotalMs,
			TokPerSec: tps,
			Device:    s.runner.DeviceInfo().DeviceName,
		},
	})
}
