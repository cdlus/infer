package engine

import (
	"os"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/tokenizer"
)

func loadTestCPUEngineQuest(t *testing.T, modelPath string, maxSeq int, kvDType kvcache.DType, questBudget int) (*Engine, *tokenizer.Tokenizer, func()) {
	t.Helper()
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model not present (%s): %v", modelPath, err)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open gguf: %v", err)
	}
	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		_ = gf.Close()
		t.Fatalf("tokenizer: %v", err)
	}
	p := pool.New(0)
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(gf, hw, mp, maxSeq)
	if err != nil {
		p.Close()
		_ = gf.Close()
		t.Fatalf("compile plan: %v", err)
	}
	eng, err := NewWithOptions(plan, p, Options{Seed: 42, KVDType: kvDType, SinkTokens: 4, QuestBudget: questBudget})
	if err != nil {
		p.Close()
		_ = gf.Close()
		t.Fatalf("new engine: %v", err)
	}
	return eng, tok, func() {
		p.Close()
		_ = gf.Close()
	}
}

func TestQuestTidalDecodeNeedleAndLongContextSpeed(t *testing.T) {
	// 1. Needle-in-a-Haystack Retrieval Test at ~2,400 tokens on Qwen3-0.6B-Q8_0!
	filler := "The quick archival log records routine sensor telemetry from weather station alpha including barometric pressure, ambient humidity, wind direction, and solar irradiance across coastal buoys. "
	var sb strings.Builder
	sb.WriteString("<|im_start|>system\nYou are a precise assistant. Answer using only the exact fact from the text.<|im_end|>\n<|im_start|>user\n")
	for i := 0; i < 28; i++ {
		sb.WriteString(filler)
	}
	sb.WriteString("\nIMPORTANT SECRET FACT: The emerald vault access passkey is ORION-7492.\n")
	for i := 0; i < 42; i++ {
		sb.WriteString(filler)
	}
	sb.WriteString("\nQuestion: What is the emerald vault access passkey? Reply with just the passkey.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n")
	needlePrompt := sb.String()

	for _, dt := range []kvcache.DType{kvcache.DTypeQ8_0, kvcache.DTypeTurbo4} {
		// Dense baseline
		engFull, tok, cleanFull := loadTestCPUEngineQuest(t, "../../models/Qwen3-0.6B-Q8_0.gguf", 8192, dt, 0)
		promptIDs := tok.Encode(needlePrompt, true)
		engFull.ResetKV()
		logits := engFull.Prefill(promptIDs, 0)
		tokID := engFull.Sampler.Sample(logits, SampleParams{Temperature: 0}, nil)
		var outFull []int
		outFull = append(outFull, tokID)
		pos := len(promptIDs)
		t0 := hires.NowNs()
		for i := 0; i < 24; i++ {
			tokID = engFull.ForwardGreedy(tokID, pos)
			pos++
			if tok.IsStopToken(tokID) {
				break
			}
			outFull = append(outFull, tokID)
		}
		fullSec := float64(hires.NowNs()-t0) / 1e9
		fullText := tok.Decode(outFull)
		fullTPS := float64(len(outFull)-1) / fullSec

		// Measure decode @ 4096 and @ 8000 on Dense
		benchAtPos := func(e *Engine, targetPos int) float64 {
			e.KV.SeqLen = targetPos
			e.KV.TotalPos = targetPos
			// Ensure Quest bounds exist up to targetPos for sparse timing
			if e.KV.QuestEnabled() {
				e.KV.RebuildQuestBounds(0, targetPos)
			}
			const steps = 20
			ts := hires.NowNs()
			cur := 100
			for i := 0; i < steps; i++ {
				cur = e.ForwardGreedy(cur, targetPos+i)
			}
			return float64(steps) / (float64(hires.NowNs()-ts) / 1e9)
		}
		full4K := benchAtPos(engFull, 4096)
		full8K := benchAtPos(engFull, 8000)
		cleanFull()

		// Quest + TidalDecode (budget=512 tokens = 32 pages!)
		engQ, _, cleanQ := loadTestCPUEngineQuest(t, "../../models/Qwen3-0.6B-Q8_0.gguf", 8192, dt, 512)
		engQ.ResetKV()
		logitsQ := engQ.Prefill(promptIDs, 0)
		tokQ := engQ.Sampler.Sample(logitsQ, SampleParams{Temperature: 0}, nil)
		var outQ []int
		outQ = append(outQ, tokQ)
		posQ := len(promptIDs)
		t1 := hires.NowNs()
		for i := 0; i < 24; i++ {
			tokQ = engQ.ForwardGreedy(tokQ, posQ)
			posQ++
			if tok.IsStopToken(tokQ) {
				break
			}
			outQ = append(outQ, tokQ)
		}
		qSec := float64(hires.NowNs()-t1) / 1e9
		qText := tok.Decode(outQ)
		qTPS := float64(len(outQ)-1) / qSec

		if !strings.Contains(qText, "ORION-7492") {
			t.Errorf("dtype=%s Quest+TidalDecode missed needle ORION-7492 at promptLen=%d! full=%q quest=%q", dt, len(promptIDs), fullText, qText)
		}

		// Zero-alloc proof at long context (pos=len(promptIDs) > 2000 -> Quest+TidalDecode active!)
		time.Sleep(65 * time.Millisecond)
		runtime.GC()
		var sink int
		allocs := testing.AllocsPerRun(3, func() {
			engQ.KV.Truncate(len(promptIDs))
			sink ^= engQ.ForwardGreedy(tokQ, len(promptIDs))
		})
		if allocs != 0 {
			t.Errorf("dtype=%s Quest+TidalDecode ForwardGreedy allocated %v times/op (sink=%d), want 0", dt, allocs, sink)
		}

		q4K := benchAtPos(engQ, 4096)
		q8K := benchAtPos(engQ, 8000)
		cleanQ()

		t.Logf("[%s] Needle (%d toks, buried ~1000t): full=%q | quest512=%q (PASS=%v, 0 allocs!)",
			dt, len(promptIDs), strings.TrimSpace(fullText), strings.TrimSpace(qText), strings.Contains(qText, "ORION-7492"))
		t.Logf("[%s] Speed @2.4K: Full=%5.1f -> Quest512=%5.1f tok/s (%.2fx) | @4K: Full=%5.1f -> Quest512=%5.1f tok/s (%.2fx) | @8K: Full=%5.1f -> Quest512=%5.1f tok/s (%.2fx)",
			dt, fullTPS, qTPS, qTPS/fullTPS, full4K, q4K, q4K/full4K, full8K, q8K, q8K/full8K)
	}
}
