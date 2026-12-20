package server

import (
	"bufio"
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/scheduler"
	"github.com/cdlus/infer/internal/tokenizer"
)

func TestOpenAIServerConcurrentSSEAndRadixMetrics(t *testing.T) {
	modelPath := "../../models/SmolLM2-135M-Instruct-Q4_K_M.gguf"
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model %s not present", modelPath)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	defer gf.Close()

	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatal(err)
	}
	p := pool.New(0)
	defer p.Close()
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(gf, hw, mp, 512)
	if err != nil {
		t.Fatal(err)
	}
	eng, err := engine.NewWithOptions(plan, p, engine.Options{Seed: 42, KVDType: kvcache.DTypeF16, SinkTokens: 4})
	if err != nil {
		t.Fatal(err)
	}
	sched, err := scheduler.New(eng, tok, scheduler.Config{
		MaxBatchSize:         16,
		ChunkedPrefillTokens: 128,
		MaxTotalTokens:       2048,
		KVDType:              kvcache.DTypeF16,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer sched.Close()

	srv := New(sched, tok, "SmolLM2-135M-Instruct", plan.Spec.Arch)
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. Check /api/info, /health, and /v1/models
	resp, err := http.Get(ts.URL + "/api/info")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/api/info failed: err=%v status=%v", err, resp)
	}
	resp.Body.Close()

	resp, err = http.Get(ts.URL + "/health")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/health failed: err=%v status=%v", err, resp)
	}
	resp.Body.Close()

	resp, err = http.Get(ts.URL + "/v1/models")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("/v1/models failed: err=%v", err)
	}
	resp.Body.Close()

	// Verify Open WebUI multi-part array message content parses cleanly
	mpBody, _ := json.Marshal(map[string]any{
		"model":       "SmolLM2-135M-Instruct",
		"max_tokens":  16,
		"temperature": 0.0,
		"stream":      false,
		"messages": []map[string]any{
			{"role": "user", "content": []map[string]string{{"type": "text", "text": "What is the capital of France?"}}},
		},
	})
	mpResp, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(mpBody))
	if err != nil || mpResp.StatusCode != 200 {
		t.Fatalf("multi-part OpenAI content failed: err=%v resp=%v", err, mpResp)
	}
	mpResp.Body.Close()

	sharedSys := "You are a concise computer architecture tutor who answers clearly in one short sentence about CPUs, caches, memory, and compilers."

	// 2. Non-streaming /v1/chat/completions (also primes RadixAttention prefix cache!)
	body1, _ := json.Marshal(map[string]any{
		"model":       "SmolLM2-135M-Instruct",
		"max_tokens":  24,
		"temperature": 0.0,
		"stream":      false,
		"messages": []map[string]string{
			{"role": "system", "content": sharedSys},
			{"role": "user", "content": "What is the capital of France?"},
		},
	})
	resp, err = http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body1))
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		t.Fatalf("chat completion status=%d", resp.StatusCode)
	}
	var out1 struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage usageStats `json:"usage"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out1); err != nil {
		t.Fatal(err)
	}
	if len(out1.Choices) == 0 || !strings.Contains(out1.Choices[0].Message.Content, "Paris") {
		t.Fatalf("unexpected non-stream reply: %+v", out1)
	}
	t.Logf("Non-stream /v1/chat/completions reply: %q (prompt=%d completion=%d)",
		strings.TrimSpace(out1.Choices[0].Message.Content), out1.Usage.PromptTokens, out1.Usage.CompletionTokens)

	// 3. Blast 8 concurrent SSE streaming HTTP clients simultaneously!
	questions := []string{
		"What is an L1 cache?",
		"What is a CPU pipeline?",
		"What is SIMD?",
		"What is a TLB?",
		"What is virtual memory?",
		"What is DRAM?",
		"What is branch prediction?",
		"What is a cache line?",
	}
	const B = 8
	var wg sync.WaitGroup
	var mu sync.Mutex
	totalGen := 0
	totalCached := 0

	t0 := time.Now()
	for i := 0; i < B; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			payload, _ := json.Marshal(map[string]any{
				"model":       "SmolLM2-135M-Instruct",
				"max_tokens":  32,
				"temperature": 0.0,
				"stream":      true,
				"messages": []map[string]string{
					{"role": "system", "content": sharedSys},
					{"role": "user", "content": questions[idx]},
				},
			})
			r, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
			if err != nil {
				t.Errorf("SSE client %d post: %v", idx, err)
				return
			}
			defer r.Body.Close()
			if r.StatusCode != 200 {
				t.Errorf("SSE client %d status=%d", idx, r.StatusCode)
				return
			}
			sc := bufio.NewScanner(r.Body)
			var text strings.Builder
			sawDone := false
			var cached, comp int
			for sc.Scan() {
				line := sc.Text()
				if !strings.HasPrefix(line, "data: ") {
					continue
				}
				data := strings.TrimPrefix(line, "data: ")
				if data == "[DONE]" {
					sawDone = true
					break
				}
				var chunk struct {
					Choices []struct {
						Delta struct {
							Content string `json:"content"`
						} `json:"delta"`
					} `json:"choices"`
					Usage *usageStats `json:"usage"`
				}
				if err := json.Unmarshal([]byte(data), &chunk); err == nil {
					if len(chunk.Choices) > 0 {
						text.WriteString(chunk.Choices[0].Delta.Content)
					}
					if chunk.Usage != nil {
						cached = chunk.Usage.PromptTokensDetails.CachedTokens
						comp = chunk.Usage.CompletionTokens
					}
				}
			}
			if !sawDone || comp == 0 || cached < 16 {
				t.Errorf("SSE client %d incomplete: sawDone=%v comp=%d cached=%d text=%q", idx, sawDone, comp, cached, text.String())
				return
			}
			mu.Lock()
			totalGen += comp
			totalCached += cached
			mu.Unlock()
		}(i)
	}
	wg.Wait()
	elapsed := time.Since(t0)

	// 4. Verify /metrics endpoint
	mResp, err := http.Get(ts.URL + "/metrics")
	if err != nil || mResp.StatusCode != 200 {
		t.Fatalf("/metrics failed: %v", err)
	}
	var metrics map[string]any
	_ = json.NewDecoder(mResp.Body).Decode(&metrics)
	mResp.Body.Close()

	t.Logf("PASS OpenAI HTTP Server (B=%d concurrent SSE streams): %d tokens in %.1f ms (%.1f agg tok/s) | Radix cached=%d toks (hit_rate=%.1f%%)",
		B, totalGen, float64(elapsed.Microseconds())/1000.0, float64(totalGen)/elapsed.Seconds(),
		totalCached, metrics["radix_token_hit_rate"].(float64)*100.0)
}

func TestMultiModelHotSwapServer(t *testing.T) {
	m1 := "../../models/SmolLM2-135M-Instruct-Q4_K_M.gguf"
	m2 := "../../models/SmolLM2-135M-Instruct-Q8_0.gguf"
	if _, err := os.Stat(m1); err != nil {
		t.Skipf("models not present: %v", err)
	}
	if _, err := os.Stat(m2); err != nil {
		t.Skipf("second model not present: %v", err)
	}

	loader := func(modelPath string) (Runner, *tokenizer.Tokenizer, string, func(), error) {
		gf, err := gguf.Open(modelPath)
		if err != nil {
			return nil, nil, "", nil, err
		}
		tok, err := tokenizer.FromGGUF(gf)
		if err != nil {
			_ = gf.Close()
			return nil, nil, "", nil, err
		}
		p := pool.New(4)
		hw := hwprobe.Probe(p, hwprobe.Options{Quick: true, MaxThreads: 4})
		mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: true})
		plan, err := planner.Compile(gf, hw, mp, 256)
		if err != nil {
			p.Close()
			_ = gf.Close()
			return nil, nil, "", nil, err
		}
		eng, err := engine.NewWithOptions(plan, p, engine.Options{Seed: 42, KVDType: kvcache.DTypeQ8_0, SinkTokens: 4})
		if err != nil {
			p.Close()
			_ = gf.Close()
			return nil, nil, "", nil, err
		}
		arch, _ := gf.GetString("general.architecture")
		runner := NewEngineRunner(eng, tok, "cpu", "CPU Test")
		return runner, tok, arch, func() {
			p.Close()
			_ = gf.Close()
		}, nil
	}

	mm, err := NewMultiModelRunner("../../models", m1, loader)
	if err != nil {
		t.Fatalf("NewMultiModelRunner: %v", err)
	}
	defer mm.Close()

	srv := NewWithRunner(mm, nil, "", "")
	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	// 1. /v1/models must advertise multiple GGUFs from models/
	resp, err := http.Get(ts.URL + "/v1/models")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("GET /v1/models failed: err=%v resp=%v", err, resp)
	}
	var list struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&list)
	resp.Body.Close()
	if len(list.Data) < 2 {
		t.Fatalf("expected >= 2 models in /v1/models, got %d", len(list.Data))
	}

	// 2. Request against initial model (Q4_K_M), then hot-swap to Q8_0!
	for _, target := range []string{"SmolLM2-135M-Instruct-Q4_K_M.gguf", "SmolLM2-135M-Instruct-Q8_0.gguf"} {
		body, _ := json.Marshal(map[string]any{
			"model":       target,
			"max_tokens":  16,
			"temperature": 0.0,
			"stream":      false,
			"messages":    []map[string]string{{"role": "user", "content": "What is the capital of France?"}},
		})
		r, err := http.Post(ts.URL+"/v1/chat/completions", "application/json", bytes.NewReader(body))
		if err != nil || r.StatusCode != 200 {
			t.Fatalf("chat against %s failed: err=%v resp=%v", target, err, r)
		}
		var out struct {
			Model   string `json:"model"`
			Choices []struct {
				Message struct {
					Content string `json:"content"`
				} `json:"message"`
			} `json:"choices"`
		}
		_ = json.NewDecoder(r.Body).Decode(&out)
		r.Body.Close()
		if out.Model != target || len(out.Choices) == 0 || !strings.Contains(strings.ToLower(out.Choices[0].Message.Content), "paris") {
			t.Fatalf("hot-swap %s unexpected response: model=%q reply=%+v", target, out.Model, out.Choices)
		}
		t.Logf("Hot-swap PASS [%s]: %q", out.Model, strings.TrimSpace(out.Choices[0].Message.Content))
	}
}
