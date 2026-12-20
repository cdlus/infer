package scheduler

import (
	"context"
	"fmt"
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
	"github.com/cdlus/infer/internal/tokenizer"
)

func TestContinuousBatchingWithRadixPrefixSharing(t *testing.T) {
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

	sched, err := New(eng, tok, Config{
		MaxBatchSize:         16,
		ChunkedPrefillTokens: 128,
		MaxTotalTokens:       2048,
		KVDType:              kvcache.DTypeF16,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer sched.Close()

	// Shared long system prompt (~64 tokens -> 4 KV pages) so RadixTree gets high prefix hit rate!
	sharedSys := "You are a concise, technically rigorous computer architecture assistant specializing in memory hierarchies, SIMD instruction sets, cache coherence protocols, and low-latency systems engineering. Answer every question directly in one clear sentence."
	questions := []string{
		"What is the capital of France?",
		"What is an L1 data cache?",
		"What does SIMD stand for?",
		"Why does branch misprediction hurt pipelines?",
		"What is a TLB in virtual memory?",
		"What is false sharing in multithreading?",
		"What does DRAM refresh do?",
		"What is a write-back cache?",
	}

	formatChat := func(sys, user string) string {
		return fmt.Sprintf("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", sys, user)
	}

	// 1. Prime the shared system prefix with Request 0 so RadixTree caches the shared system pages.
	primePrompt := formatChat(sharedSys, questions[0])
	primeCh, err := sched.Submit(Request{
		Ctx:          context.Background(),
		PromptTokens: tok.Encode(primePrompt, true),
		MaxTokens:    24,
		Sample:       engine.SampleParams{Temperature: 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	var primeOut strings.Builder
	for ev := range primeCh {
		primeOut.WriteString(ev.Text)
	}
	t.Logf("Prime seq 0 output: %q", strings.TrimSpace(primeOut.String()))

	// 2. Blast ALL 8 concurrent requests simultaneously -> continuous batching + Radix prefix reuse!
	const B = 8
	var wg sync.WaitGroup
	outputs := make([]string, B)
	cachedCounts := make([]int, B)
	genCounts := make([]int, B)

	t0 := time.Now()
	for i := 0; i < B; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			prompt := formatChat(sharedSys, questions[idx])
			ch, err := sched.Submit(Request{
				Ctx:          context.Background(),
				PromptTokens: tok.Encode(prompt, true),
				MaxTokens:    32,
				Sample:       engine.SampleParams{Temperature: 0},
			})
			if err != nil {
				t.Errorf("submit %d: %v", idx, err)
				return
			}
			var sb strings.Builder
			for ev := range ch {
				sb.WriteString(ev.Text)
				if ev.Done {
					cachedCounts[idx] = ev.CachedTokens
					genCounts[idx] = ev.CompletionTokens
				}
			}
			outputs[idx] = strings.TrimSpace(sb.String())
		}(i)
	}
	wg.Wait()
	elapsed := time.Since(t0)

	totGen := 0
	totCached := 0
	for i := 0; i < B; i++ {
		totGen += genCounts[i]
		totCached += cachedCounts[i]
		if genCounts[i] == 0 {
			t.Fatalf("req %d generated 0 tokens", i)
		}
		if cachedCounts[i] < 32 {
			t.Fatalf("req %d expected >=32 RadixAttention cached tokens, got %d", i, cachedCounts[i])
		}
	}

	st := sched.Stats()
	t.Logf("PASS Continuous Batching B=%d: %d gen toks in %.1f ms (%.1f agg tok/s) | Radix cached=%d toks (hits=%d/%d) | Paged used=%d/%d blocks",
		B, totGen, float64(elapsed.Microseconds())/1000.0, float64(totGen)/elapsed.Seconds(),
		totCached, st.Radix.PrefixHits, st.Radix.TotalLookups, st.Paged.UsedBlocks, st.Paged.TotalBlocks)
	t.Logf("Sample concurrent outputs: [0]=%q | [2]=%q", outputs[0], outputs[2])
}
