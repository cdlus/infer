package engine

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/tokenizer"
)

func testEndToEndModel(t *testing.T, modelFile string) {
	modelPath := filepath.Join("..", "..", "models", modelFile)
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("%s not present", modelFile)
	}

	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer.FromGGUF: %v", err)
	}

	p := pool.New(0)
	defer p.Close()

	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(gf, hw, mp, 512)
	if err != nil {
		t.Fatalf("planner.Compile: %v", err)
	}
	t.Log("\n" + mp.Summary() + "\n" + plan.Summary())

	eng, err := New(plan, p, 42)
	if err != nil {
		t.Fatalf("engine.New: %v", err)
	}
	t.Logf("Arena allocated once at init: %.2f MiB (used %.2f MiB)",
		float64(eng.Arena.Capacity())/(1024*1024), float64(eng.Arena.Used())/(1024*1024))

	// 1. Test ChatML prompt generation & verify coherent English answer!
	prompt := "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n"
	promptIDs := tok.Encode(prompt, true)
	t.Logf("Prompt encoded to %d tokens: %v", len(promptIDs), promptIDs)

	tPrefill := time.Now()
	logits := eng.Prefill(promptIDs, 0)
	prefillDur := time.Since(tPrefill)

	// Generate up to 48 tokens greedily while measuring runtime allocations via ReadMemStats!
	greedy := SampleParams{Temperature: 0}
	var genIDs [48]int
	genCount := 0
	pos := len(promptIDs)

	// Measure runtime allocations during active generation loop!
	runtime.GC()
	var mBefore, mAfter runtime.MemStats
	runtime.ReadMemStats(&mBefore)

	tDecode := time.Now()
	next := eng.Sampler.Sample(logits, greedy, nil)
	for genCount < len(genIDs) {
		if tok.IsStopToken(next) {
			break
		}
		genIDs[genCount] = next
		genCount++
		_ = tok.DecodeTokenBytes(next)
		logits = eng.Forward(next, pos)
		pos++
		next = eng.Sampler.Sample(logits, greedy, nil)
	}
	decodeDur := time.Since(tDecode)
	runtime.ReadMemStats(&mAfter)

	text := tok.Decode(genIDs[:genCount])
	t.Logf("Generated (%d tokens, prefill=%.1f tok/s, decode=%.1f tok/s): %q",
		genCount,
		float64(len(promptIDs))/prefillDur.Seconds(),
		float64(genCount)/decodeDur.Seconds(),
		text)
	t.Logf("Runtime MemStats delta over %d decode steps: Mallocs=%d TotalAlloc=%d B NumGC=%d",
		genCount, mAfter.Mallocs-mBefore.Mallocs, mAfter.TotalAlloc-mBefore.TotalAlloc, mAfter.NumGC-mBefore.NumGC)

	if !strings.Contains(strings.ToLower(text), "paris") {
		t.Fatalf("expected coherent answer mentioning Paris, got %q", text)
	}

	// 2. Strict testing.AllocsPerRun == 0 verification on Forward + Sample + DecodeTokenBytes!
	// Let background pool workers finish their 50ms spin-to-park transition before AllocsPerRun
	// drops GOMAXPROCS(1), otherwise workers parking mid-test allocate runtime sudogs.
	time.Sleep(65 * time.Millisecond)
	// Also test temperature + top-k + top-p sampling for 0 allocs!
	stoch := SampleParams{Temperature: 0.7, TopK: 40, TopP: 0.9, RepPenalty: 1.1}
	recent := genIDs[:genCount]
	allocs := testing.AllocsPerRun(5, func() {
		l := eng.Forward(next, 16)
		id := eng.Sampler.Sample(l, stoch, recent)
		_ = tok.DecodeTokenBytes(id)
	})
	if allocs != 0 {
		t.Fatalf("Forward+Sample+DecodeTokenBytes allocated %v times/token, want strictly 0", allocs)
	}
	// Verify ForwardGreedy matches argmax(Forward) bit-for-bit with 0 allocs!
	wantGreedy := eng.Sampler.Sample(eng.Forward(next, 17), greedy, nil)
	gotGreedy := eng.ForwardGreedy(next, 17)
	if gotGreedy != wantGreedy {
		t.Fatalf("ForwardGreedy mismatch: got=%d want=%d", gotGreedy, wantGreedy)
	}
	time.Sleep(65 * time.Millisecond)
	if gAllocs := testing.AllocsPerRun(5, func() { _ = eng.ForwardGreedy(next, 17) }); gAllocs != 0 {
		t.Fatalf("ForwardGreedy allocated %v times/token, want strictly 0", gAllocs)
	}
	t.Logf("VERIFIED: Forward + TopK/TopP Sample + ForwardGreedy + DecodeTokenBytes = 0 allocs/token!")
}

func TestEndToEndSmolLM2Q8_0(t *testing.T) {
	testEndToEndModel(t, "SmolLM2-135M-Instruct-Q8_0.gguf")
}

func TestEndToEndSmolLM2Q4_K_M(t *testing.T) {
	testEndToEndModel(t, "SmolLM2-135M-Instruct-Q4_K_M.gguf")
}

func TestBatch4SMMLAPrefillMatchesSingleToken(t *testing.T) {
	modelPath := filepath.Join("..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model not present: %v", err)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer gf.Close()
	p := pool.New(0)
	defer p.Close()
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(gf, hw, mp, 128)
	if err != nil {
		t.Fatalf("compile: %v", err)
	}
	prompt := []int{1, 9690, 198, 2683, 359, 253, 5356, 5646, 11173, 30, 2, 198} // 12 tokens
	for _, dt := range []kvcache.DType{kvcache.DTypeF32, kvcache.DTypeF16, kvcache.DTypeQ8_0} {
		eng2, _ := NewWithOptions(plan, p, Options{Seed: 42, KVDType: dt, SinkTokens: 4})
		for _, plen := range []int{4, 8, 12} {
			pr := prompt[:plen]
			eng2.ResetKV()
			g := make([]float32, len(eng2.logits))
			copy(g, eng2.Prefill(pr, 0))
			eng2.ResetKV()
			var r []float32
			for i, tokID := range pr {
				r = eng2.Forward(tokID, i)
			}
			var md float32
			for i := range g {
				d := g[i] - r[i]
				if d < 0 {
					d = -d
				}
				if d > md {
					md = d
				}
			}
			t.Logf("diag kv=%s len=%d maxDiff=%.6f (g1=%.4f r1=%.4f)", dt, plen, md, g[1], r[1])
		}
	}
	eng, err := NewWithOptions(plan, p, Options{Seed: 42, KVDType: kvcache.DTypeQ8_0, SinkTokens: 4})
	if err != nil {
		t.Fatalf("new: %v", err)
	}

	// 1. Batched B=4 SMMLA Prefill
	eng.ResetKV()
	got := make([]float32, len(eng.logits))
	copy(got, eng.Prefill(prompt, 0))

	// 2. Token-by-token reference
	eng.ResetKV()
	var ref []float32
	for i, tokID := range prompt {
		ref = eng.Forward(tokID, i)
	}
	var maxDiff float32
	for i := range got {
		d := got[i] - ref[i]
		if d < 0 {
			d = -d
		}
		if d > maxDiff {
			maxDiff = d
		}
	}
	// Verify strictly 0 heap allocations on large tiled SMMLA Prefill!
	// Let pool workers finish their 50ms spin-to-park transition before AllocsPerRun drops GOMAXPROCS(1).
	time.Sleep(65 * time.Millisecond)
	allocs := testing.AllocsPerRun(5, func() {
		eng.ResetKV()
		eng.Prefill(prompt, 0)
	})
	if allocs != 0 {
		t.Fatalf("Batched SMMLA Prefill allocated %v times/op (want 0)", allocs)
	}
	t.Logf("SMMLA Batched Prefill vs 1-by-1 Forward max logit diff = %.6f (0 allocs/op, HasI8MM=%v)",
		maxDiff, kernel.ActiveFeatures.HasARM64I8MM)
	if maxDiff > 1e-3 {
		t.Fatalf("Batch4 SMMLA Prefill diverged from 1-by-1 Forward: maxDiff=%v", maxDiff)
	}
}

func benchmarkModelDecode(b *testing.B, modelFile string) {
	modelPath := filepath.Join("..", "..", "models", modelFile)
	if _, err := os.Stat(modelPath); err != nil {
		b.Skipf("%s not present", modelFile)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		b.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	p := pool.New(0)
	defer p.Close()

	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(gf, hw, mp, 512)
	if err != nil {
		b.Fatalf("planner.Compile: %v", err)
	}
	eng, err := New(plan, p, 42)
	if err != nil {
		b.Fatalf("engine.New: %v", err)
	}
	// Warmup KV cache to pos 32
	for i := 0; i < 32; i++ {
		eng.Forward(100+i, i)
	}

	greedy := SampleParams{Temperature: 0}
	b.ReportAllocs()
	b.ResetTimer()
	t0 := time.Now()
	for i := 0; i < b.N; i++ {
		pos := 32 + (i % 128)
		logits := eng.Forward(100+(i%500), pos)
		_ = eng.Sampler.Sample(logits, greedy, nil)
	}
	el := time.Since(t0)
	b.ReportMetric(float64(b.N)/el.Seconds(), "tok/s")
}

func BenchmarkDecodeQ8_0(b *testing.B) {
	benchmarkModelDecode(b, "SmolLM2-135M-Instruct-Q8_0.gguf")
}

func BenchmarkDecodeQ4_K_M(b *testing.B) {
	benchmarkModelDecode(b, "SmolLM2-135M-Instruct-Q4_K_M.gguf")
}
