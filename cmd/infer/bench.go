package main

import (
	"context"
	"fmt"
	"math"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/cdlus/infer/internal/backend"
	cudaruntime "github.com/cdlus/infer/internal/cuda/runtime"
	"github.com/cdlus/infer/internal/engine"
	gpuruntime "github.com/cdlus/infer/internal/gpu/runtime"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hybrid"
	"github.com/cdlus/infer/internal/kvcache"
	npuruntime "github.com/cdlus/infer/internal/npu/runtime"
	"github.com/cdlus/infer/internal/scheduler"
	"github.com/cdlus/infer/internal/tokenizer"
)

func meanStdF64(xs []float64) (mean, sd float64) {
	if len(xs) == 0 {
		return 0, 0
	}
	for _, x := range xs {
		mean += x
	}
	mean /= float64(len(xs))
	var ss float64
	for _, x := range xs {
		d := x - mean
		ss += d * d
	}
	return mean, math.Sqrt(ss / float64(len(xs)))
}

func runBenchmark(be backend.Backend, gpuEng *gpuruntime.Engine, npuEng *npuruntime.Engine, hybEng *hybrid.Engine, totalWeightBytes uint64, nTokens, reps int) {
	if reps < 1 {
		reps = 1
	}
	// Warmup (ramps NPU/GPU/CPU boost clocks, captures CUDA graphs, and primes caches)
	for i := 0; i < 16; i++ {
		be.Forward(100+i, i)
	}
	if gbb, ok := be.(backend.GreedyBurstBackend); ok {
		gbb.DecodeGreedyBurst(100, 16, 8, nil, nil)
		be.ResetKV()
		for i := 0; i < 16; i++ {
			be.Forward(100+i, i)
		}
	}

	tpsVals := make([]float64, reps)
	runtime.GC()
	if gpuEng == nil && npuEng == nil && hybEng == nil {
		// Re-prime CPU spin pool in case runtime.GC() paused longer than pool idleTimeoutNs (25ms).
		be.Forward(100, 15)
	}
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)

	greedy := engine.SampleParams{Temperature: 0}
	sampler := be.GetSampler()
	maxSeq := be.GetMaxSeqLen()

	var lastDurSec float64
	for r := 0; r < reps; r++ {
		if r > 0 {
			be.ResetKV()
			for i := 0; i < 16; i++ {
				be.Forward(100+i, i)
			}
		}
		t0 := hires.NowNs()
		if hybEng != nil {
			hybEng.DecodeGreedy(100, 16, nTokens, nil, nil)
		} else if gpuEng != nil {
			// Autonomous 8-token GPU burst decode (GPU Subgroup ArgMax + 0 MB logit readback + 0 allocs!)
			gpuEng.DecodeGreedyBurstGPU(100, 16, nTokens, nil, nil)
		} else if gbb, ok := be.(backend.GreedyBurstBackend); ok {
			// Autonomous 8-token CUDA Graph burst decode (1 launch + 32B sync per 8 tokens, 0 allocs!)
			gbb.DecodeGreedyBurst(100, 16, nTokens, nil, nil)
		} else if gb, ok := be.(backend.GreedyBackend); ok {
			// Fused parallel L1 LM-Head + ArgMax (eliminates full-vocab logits DRAM write + scan!)
			tok := 100
			for i := 0; i < nTokens; i++ {
				pos := 16 + (i % (maxSeq - 32))
				tok = gb.ForwardGreedy(tok, pos)
			}
		} else {
			tok := 100
			for i := 0; i < nTokens; i++ {
				pos := 16 + (i % (maxSeq - 32))
				logits := be.Forward(tok, pos)
				tok = sampler.Sample(logits, greedy, nil)
			}
		}
		durSec := float64(hires.NowNs()-t0) / 1e9
		lastDurSec = durSec
		tpsVals[r] = float64(nTokens) / durSec
	}
	runtime.ReadMemStats(&m1)

	meanTPS, stdTPS := meanStdF64(tpsVals)
	effBW := (float64(totalWeightBytes) * meanTPS) / 1e9
	mode := "CPU"
	if hybEng != nil {
		mode = fmt.Sprintf("HYBRID (Prefill=%s -> Decode=%s)", strings.ToUpper(hybEng.Profile.PrefillDevice), strings.ToUpper(hybEng.Profile.DecodeDevice))
	} else if npuEng != nil {
		mode = fmt.Sprintf("NPU (%s, %s, power=%s)", npuEng.Session.PlatformInfo().ArchString(), strings.ToUpper(string(npuEng.DecodePrec)), npuEng.Session.PowerMode())
	} else if ce, ok := be.(*cudaruntime.Engine); ok {
		mode = "CUDA (" + ce.Info.Name + ")"
	} else if gpuEng != nil {
		mode = "GPU (" + gpuEng.GPUProfile.DeviceName + ")"
	}
	if reps == 1 {
		fmt.Printf("Benchmark [%s] (%d decode tokens): %.2f ms/tok | %.2f tok/s | %.2f GB/s effective weight BW\n",
			mode, nTokens, (lastDurSec*1000.0)/float64(nTokens), meanTPS, effBW)
	} else {
		fmt.Printf("Benchmark [%s] (%d decode tokens, %d reps): %.2f ms/tok | %.2f +/- %.2f tok/s | %.2f GB/s effective weight BW | runs=%v\n",
			mode, nTokens, reps, 1000.0/meanTPS, meanTPS, stdTPS, effBW, formatFloats2(tpsVals))
	}
	fmt.Printf("Runtime Allocation Proof: Mallocs=%d | TotalAlloc=%d B | NumGC=%d\n",
		m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
	st := be.KVStats()
	fmt.Printf("KV Cache State: seq=%d/%d | used=%.2f/%.2f MiB | evictions=%d\n",
		st.SeqLen, st.MaxSeqLen, float64(st.BytesUsed)/(1<<20), float64(st.BytesTotal)/(1<<20), st.Evictions)

	if gpuEng != nil {
		if br := gpuEng.ProfileToken(100, 32); br.TotalGPUUs > 0 {
			fmt.Printf("GPU Hardware Timestamp Breakdown (pos=32): TotalGPU=%.2f ms (Wall=%.2f ms, Host=%.2f ms)\n",
				br.TotalGPUUs/1000, br.TotalWallUs/1000, (br.TotalWallUs-br.TotalGPUUs)/1000)
			fmt.Printf("  Stages: Embed=%.0fus | Norm+Quant=%.0fus | QKV=%.0fus | RoPE+KV=%.0fus | FlashGQA=%.0fus | AttnO=%.0fus | SwiGLU=%.0fus | FFNDown=%.0fus | LMHead=%.0fus\n",
				br.EmbedUs, br.NormQuantUs, br.QKVUs, br.RoPEKVUs, br.FlashGQAUs, br.AttnOUs, br.SwiGLUUs, br.FFNDownUs, br.LMHeadUs)
		}
	}
}

func formatFloats2(xs []float64) string {
	var sb strings.Builder
	sb.WriteByte('[')
	for i, x := range xs {
		if i > 0 {
			sb.WriteByte(',')
		}
		fmt.Fprintf(&sb, "%.2f", x)
	}
	sb.WriteByte(']')
	return sb.String()
}

func runPrefillBenchmark(be backend.Backend, gpuEng *gpuruntime.Engine, npuEng *npuruntime.Engine, hybEng *hybrid.Engine, nPrompt, reps int) {
	if reps < 1 {
		reps = 1
	}
	maxSeq := be.GetMaxSeqLen()
	if nPrompt >= maxSeq {
		nPrompt = maxSeq - 32
	}
	if nPrompt < 1 {
		nPrompt = 1
	}
	promptIDs := make([]int, nPrompt)
	for i := range promptIDs {
		promptIDs[i] = 100 + (i % 500)
	}

	// Warmup clocks, caches, shaders, and OS pages (matches llama-bench warmup)
	be.ResetKV()
	be.Prefill(promptIDs, 0)

	if gpuEng != nil || npuEng != nil || hybEng != nil {
		time.Sleep(35 * time.Millisecond)
	}
	ppVals := make([]float64, reps)
	decVals := make([]float64, reps)
	runtime.GC()
	if gpuEng == nil && npuEng == nil && hybEng == nil {
		// Re-prime ALL CPU spin-pool workers (including N-1 compute-prefill workers) after runtime.GC()
		// so workers never park past idleTimeoutNs (25ms) before timed measurement begins.
		be.ResetKV()
		primeN := 32
		if len(promptIDs) < primeN {
			primeN = len(promptIDs)
		}
		be.Prefill(promptIDs[:primeN], 0)
	}
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)

	greedy := engine.SampleParams{Temperature: 0}
	sampler := be.GetSampler()
	const decSteps = 32

	var lastPrefillSec, lastDecSec float64
	for r := 0; r < reps; r++ {
		be.ResetKV()
		t0 := hires.NowNs()
		logits := be.Prefill(promptIDs, 0)
		prefillSec := float64(hires.NowNs()-t0) / 1e9
		lastPrefillSec = prefillSec
		ppVals[r] = float64(nPrompt) / prefillSec

		// Run 32 decode tokens right at pos = nPrompt (exercises Split-K FlashDecoding when nPrompt >= 512!)
		nextTok := sampler.Sample(logits, greedy, nil)
		t1 := hires.NowNs()
		if hybEng != nil {
			hybEng.DecodeGreedy(nextTok, nPrompt, decSteps, nil, nil)
		} else if gpuEng != nil {
			gpuEng.DecodeGreedyBurstGPU(nextTok, nPrompt, decSteps, nil, nil)
		} else if gb, ok := be.(backend.GreedyBackend); ok {
			for s := 0; s < decSteps && nPrompt+s < maxSeq; s++ {
				nextTok = gb.ForwardGreedy(nextTok, nPrompt+s)
			}
		} else {
			for s := 0; s < decSteps && nPrompt+s < maxSeq; s++ {
				logits = be.Forward(nextTok, nPrompt+s)
				nextTok = sampler.Sample(logits, greedy, nil)
			}
		}
		decSec := float64(hires.NowNs()-t1) / 1e9
		lastDecSec = decSec
		decVals[r] = float64(decSteps) / decSec
	}
	runtime.ReadMemStats(&m1)

	meanPP, stdPP := meanStdF64(ppVals)
	meanDec, stdDec := meanStdF64(decVals)
	mode := "CPU"
	if hybEng != nil {
		mode = fmt.Sprintf("HYBRID (Prefill=%s -> Decode=%s)", strings.ToUpper(hybEng.Profile.PrefillDevice), strings.ToUpper(hybEng.Profile.DecodeDevice))
	} else if npuEng != nil {
		mode = fmt.Sprintf("NPU (%s, %s, power=%s)", npuEng.Session.PlatformInfo().ArchString(), strings.ToUpper(string(npuEng.PrefillPrec)), npuEng.Session.PowerMode())
	} else if ce, ok := be.(*cudaruntime.Engine); ok {
		mode = "CUDA (" + ce.Info.Name + ")"
	} else if gpuEng != nil {
		mode = "GPU (" + gpuEng.GPUProfile.DeviceName + ")"
	}
	if reps == 1 {
		fmt.Printf("Tiled Prefill [%s] (%d tokens): %.2f ms | %.1f tok/s\n",
			mode, nPrompt, lastPrefillSec*1000.0, meanPP)
		fmt.Printf("Long-Context Decode @ pos=%d (%d tokens): %.2f ms/tok | %.1f tok/s\n",
			nPrompt, decSteps, (lastDecSec*1000.0)/decSteps, meanDec)
	} else {
		fmt.Printf("Tiled Prefill [%s] (%d tokens, %d reps): %.2f ms | %.1f +/- %.1f tok/s | runs=%v\n",
			mode, nPrompt, reps, (float64(nPrompt)/meanPP)*1000.0, meanPP, stdPP, formatFloats2(ppVals))
		fmt.Printf("Long-Context Decode @ pos=%d (%d tokens, %d reps): %.2f ms/tok | %.1f +/- %.1f tok/s | runs=%v\n",
			nPrompt, decSteps, reps, 1000.0/meanDec, meanDec, stdDec, formatFloats2(decVals))
	}
	fmt.Printf("Runtime Allocation Proof: Mallocs=%d | TotalAlloc=%d B | NumGC=%d\n",
		m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
	st := be.KVStats()
	fmt.Printf("KV Cache State: seq=%d/%d | used=%.2f/%.2f MiB | evictions=%d\n",
		st.SeqLen, st.MaxSeqLen, float64(st.BytesUsed)/(1<<20), float64(st.BytesTotal)/(1<<20), st.Evictions)
}

func runBatchDecodeBenchmarkCUDA(cudaEng *cudaruntime.Engine, totalWeightBytes uint64, reqBatch, reps int) {
	if reps < 1 {
		reps = 1
	}
	maxB := cudaEng.MaxMultiSeqBatch()
	B := reqBatch
	if B > maxB {
		B = maxB
	}
	if B < 1 {
		B = 1
	}
	maxSeq := cudaEng.GetMaxSeqLen()
	seqCap := maxSeq / B
	if seqCap < 16 {
		B = maxSeq / 16
		if B < 1 {
			B = 1
		}
		seqCap = maxSeq / B
	}
	const promptSteps = 16
	decodeSteps := 128
	if promptSteps+decodeSteps > seqCap {
		decodeSteps = seqCap - promptSteps
		if decodeSteps < 8 {
			decodeSteps = seqCap
		}
	}

	toks := make([]int, B)
	nextToks := make([]int, B)
	for b := 0; b < B; b++ {
		toks[b] = 100 + (b * 17)
	}

	// Warmup GPU boost clocks & capture batched CUDA Graph.
	cudaEng.ResetKV()
	for s := 0; s < 8; s++ {
		cudaEng.ForwardBatchMultiSeqGreedy(toks, s, seqCap, nextToks)
		copy(toks, nextToks)
	}

	aggRates := make([]float64, 0, reps)
	var lastMallocs, lastAlloc uint64
	var lastGC uint32
	for r := 0; r < reps; r++ {
		cudaEng.ResetKV()
		for b := 0; b < B; b++ {
			toks[b] = 100 + (b * 17) + r
		}
		for s := 0; s < promptSteps; s++ {
			cudaEng.ForwardBatchMultiSeqGreedy(toks, s, seqCap, nextToks)
			copy(toks, nextToks)
		}

		runtime.GC()
		var m0, m1 runtime.MemStats
		runtime.ReadMemStats(&m0)

		t0 := hires.NowNs()
		for s := 0; s < decodeSteps; s++ {
			cudaEng.ForwardBatchMultiSeqGreedy(toks, promptSteps+s, seqCap, nextToks)
			copy(toks, nextToks)
		}
		durSec := float64(hires.NowNs()-t0) / 1e9
		runtime.ReadMemStats(&m1)

		aggRates = append(aggRates, float64(B*decodeSteps)/durSec)
		lastMallocs = m1.Mallocs - m0.Mallocs
		lastAlloc = m1.TotalAlloc - m0.TotalAlloc
		lastGC = m1.NumGC - m0.NumGC
	}

	meanAgg, sdAgg := meanStdF64(aggRates)
	perStream := meanAgg / float64(B)
	stepMs := 1000.0 / perStream
	totalToks := B * decodeSteps
	fmt.Printf("Batched Multi-Seq Decode [CUDA (%s)] (B=%d concurrent streams x %d steps = %d toks, seqCap=%d, reps=%d):\n",
		cudaEng.Info.Name, B, decodeSteps, totalToks, seqCap, reps)
	fmt.Printf("  Aggregate Throughput: %.2f +/- %.2f tok/s | Per-Stream: %.2f tok/s (%.2f ms/batch-step)\n",
		meanAgg, sdAgg, perStream, stepMs)
	fmt.Printf("  Runtime Allocation Proof: Mallocs=%d | TotalAlloc=%d B | NumGC=%d\n",
		lastMallocs, lastAlloc, lastGC)
	_ = totalWeightBytes
}

func runBatchSpecBenchmarkCUDA(cudaEng *cudaruntime.Engine, tok *tokenizer.Tokenizer, reqBatch, reps int) {
	if reps < 1 {
		reps = 1
	}
	B := reqBatch
	if B < 1 {
		B = 1
	}
	if B > 8 {
		fmt.Printf("Note: EQSPEC batched speculative decode targets B<=8 (N=B*K<=16 Reg8/Reg16); clamping B=%d -> 8\n", B)
		B = 8
	}
	K := cudaruntime.OptimalBatchSpecK(B)
	maxSeq := cudaEng.GetMaxSeqLen()
	seqCap := maxSeq / B
	if seqCap < 192 {
		fatal("-batch-bench %d -speculate requires -max-seq >= %d (got %d)", B, B*192, maxSeq)
	}

	samplePrompts := []string{
		"Refactor this Go function by adding a context.Context first parameter and keeping the exact logic:\nfunc loadConfig(path string) (*Config, error) {\n\tdata, err := os.ReadFile(path)\n\tif err != nil {\n\t\treturn nil, fmt.Errorf(\"read config: %w\", err)\n\t}\n\tvar cfg Config\n\tif err := json.Unmarshal(data, &cfg); err != nil {\n\t\treturn nil, fmt.Errorf(\"parse config: %w\", err)\n\t}\n\tif cfg.Port == 0 {\n\t\tcfg.Port = 8080\n\t}\n\treturn &cfg, nil\n}\nRefactored function:\n```go\n",
		"Update this Go struct to add yaml tags matching the json tags:\ntype ServerConfig struct {\n\tHost         string `json:\"host\"`\n\tPort         int    `json:\"port\"`\n\tReadTimeout  int    `json:\"read_timeout\"`\n\tWriteTimeout int    `json:\"write_timeout\"`\n\tMaxConns     int    `json:\"max_conns\"`\n\tEnableTLS    bool   `json:\"enable_tls\"`\n}\nUpdated struct:\n```go\n",
		"Extend this JSON array of service health checks from id 1..3 up to id 8:\n[\n  {\"id\": 1, \"service\": \"auth-api\", \"status\": \"healthy\", \"latency_ms\": 12, \"region\": \"us-east-1\"},\n  {\"id\": 2, \"service\": \"billing-api\", \"status\": \"healthy\", \"latency_ms\": 18, \"region\": \"us-east-1\"},\n  {\"id\": 3, \"service\": \"search-api\", \"status\": \"healthy\", \"latency_ms\": 24, \"region\": \"us-east-1\"},\n",
		"Rewrite this Go HTTP handler to log the request method and path before responding:\nfunc handleHealth(w http.ResponseWriter, r *http.Request) {\n\tw.Header().Set(\"Content-Type\", \"application/json\")\n\tw.WriteHeader(http.StatusOK)\n\tw.Write([]byte(`{\"status\":\"ok\",\"version\":\"1.0\"}`))\n}\nUpdated handler:\n```go\n",
		"Add a field `updated_at TIMESTAMP` to this SQL schema and output the full updated CREATE TABLE:\nCREATE TABLE orders (\n  order_id BIGINT PRIMARY KEY,\n  customer_id BIGINT NOT NULL,\n  total_cents INT NOT NULL,\n  currency VARCHAR(3) NOT NULL,\n  status VARCHAR(32) NOT NULL,\n  created_at TIMESTAMP NOT NULL\n);\nUpdated SQL:\n```sql\n",
		"Copy this Go interface and add a Close() error method:\ntype Cache interface {\n\tGet(key string) ([]byte, bool)\n\tSet(key string, val []byte, ttl int) error\n\tDelete(key string) error\n\tLen() int\n}\nUpdated interface:\n```go\n",
		"Continue this markdown benchmark table with 5 more rows:\n| Batch | Kernel | Latency_ms | Throughput_tps | Allocs |\n|---|---|---|---|---|\n| B=2 | Reg-Direct 16x8 | 12.02 | 166.4 | 0 |\n| B=4 | Reg-Direct 16x8 | 12.32 | 324.6 | 0 |\n| B=8 | Reg-Direct 16x8 | 12.88 | 621.3 | 0 |\n",
		"Fix the typo in this Go middleware and output the full function:\nfunc withLogging(next http.Handler) http.Handler {\n\treturn http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {\n\t\tstart := time.Now()\n\t\tnext.ServeHTTP(w, r)\n\t\tlog.Printf(\"%s %s %v\", r.Method, r.URL.Path, time.Since(start))\n\t})\n}\nFixed middleware:\n```go\n",
	}

	prompts := make([][]int, B)
	for b := 0; b < B; b++ {
		prompts[b] = tok.Encode(samplePrompts[b%len(samplePrompts)], false)
	}
	const genPerStream = 128

	runner := cudaruntime.NewBatchSpecRunner(cudaEng, B, K, seqCap)
	firstNext := make([]int, B)

	// Warmup CUDA graphs (K=1 prefill/baseline + K verify)
	runner.Reset(true)
	runner.PrefillPrompts(prompts, firstNext)
	runner.Step(genPerStream)

	// 1. Exact K=1 baseline
	curToks := make([]int, B)
	curPos := make([]int, B)
	curSeq := make([]int, B)
	curOut := make([]int, B)
	baseRates := make([]float64, 0, reps)
	for r := 0; r < reps; r++ {
		runner.Reset(true)
		runner.PrefillPrompts(prompts, firstNext)
		for b := 0; b < B; b++ {
			curToks[b] = firstNext[b]
			curPos[b] = len(prompts[b])
			curSeq[b] = curPos[b] + 1
		}
		t0 := hires.NowNs()
		for s := 1; s < genPerStream; s++ {
			cudaEng.ForwardBatchMultiSeqVerifyGreedy(curToks, curPos, curSeq, B, 1, seqCap, curOut)
			for b := 0; b < B; b++ {
				curToks[b] = curOut[b]
				curPos[b]++
				curSeq[b] = curPos[b] + 1
			}
		}
		durSec := float64(hires.NowNs()-t0) / 1e9
		baseRates = append(baseRates, float64(B*(genPerStream-1))/durSec)
	}
	baseMean, baseSD := meanStdF64(baseRates)

	fmt.Printf("EQSPEC Lossless Batched Speculative Decode [CUDA (%s)] (B=%d x K=%d -> N=%d verify, %d toks/stream, reps=%d):\n",
		cudaEng.Info.Name, B, K, B*K, genPerStream, reps)
	fmt.Printf("  Baseline (Exact K=1)    : %7.2f +/- %5.2f tok/s | Per-Stream: %6.2f tok/s\n",
		baseMean, baseSD, baseMean/float64(B))

	// 2. EQSPEC Cold Turn-1 & Warm Multi-Turn
	for _, mode := range []struct {
		label       string
		clearGlobal bool
	}{
		{"EQSPEC Cold Turn-1     ", true},
		{"EQSPEC Warm Multi-Turn ", false},
	} {
		specRates := make([]float64, 0, reps)
		var lastAcc float64
		var lastMallocs, lastAlloc uint64
		var lastGC uint32
		for r := 0; r < reps; r++ {
			runner.Reset(mode.clearGlobal)
			runner.PrefillPrompts(prompts, firstNext)
			runtime.GC()
			var m0, m1 runtime.MemStats
			runtime.ReadMemStats(&m0)
			t0 := hires.NowNs()
			steps, totAcc := 0, 0
			for !runner.AllDone(genPerStream) {
				totAcc += runner.Step(genPerStream)
				steps++
			}
			durSec := float64(hires.NowNs()-t0) / 1e9
			runtime.ReadMemStats(&m1)
			specRates = append(specRates, float64(totAcc)/durSec)
			lastAcc = float64(totAcc) / float64(steps*B)
			lastMallocs = m1.Mallocs - m0.Mallocs
			lastAlloc = m1.TotalAlloc - m0.TotalAlloc
			lastGC = m1.NumGC - m0.NumGC
		}
		specMean, specSD := meanStdF64(specRates)
		fmt.Printf("  %s : %7.2f +/- %5.2f tok/s (%.2fx) | Per-Stream: %6.2f tok/s | accept=%.2f/%d | allocs=%d (%d B, GC=%d)\n",
			mode.label, specMean, specSD, specMean/baseMean, specMean/float64(B), lastAcc, K, lastMallocs, lastAlloc, lastGC)
	}
}

func runBatchDecodeBenchmark(gpuEng *gpuruntime.Engine, totalWeightBytes uint64, reqBatch int) {
	maxB := gpuEng.MaxMultiSeqBatch()
	B := reqBatch
	if B > maxB {
		B = maxB
	}
	if B < 1 {
		B = 1
	}
	seqCap := gpuEng.MaxSeqLen / B
	if seqCap < 8 {
		B = gpuEng.MaxSeqLen / 8
		if B < 1 {
			B = 1
		}
		seqCap = gpuEng.MaxSeqLen / B
	}
	steps := 16
	if steps > seqCap-2 {
		steps = seqCap - 2
	}
	if steps < 4 {
		steps = 4
	}

	toks := make([]int, B)
	nextToks := make([]int, B)
	for b := 0; b < B; b++ {
		toks[b] = 100 + (b * 17)
	}

	// Warmup GPU boost clocks & pipelines
	gpuEng.ResetKV()
	for s := 0; s < 4; s++ {
		gpuEng.ForwardBatchMultiSeqArgMaxGPU(toks, s, seqCap, nextToks)
		copy(toks, nextToks)
	}

	runtime.GC()
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)

	gpuEng.ResetKV()
	for b := 0; b < B; b++ {
		toks[b] = 100 + (b * 17)
	}
	t0 := hires.NowNs()
	for s := 0; s < steps; s++ {
		gpuEng.ForwardBatchMultiSeqArgMaxGPU(toks, s, seqCap, nextToks)
		copy(toks, nextToks)
	}
	durSec := float64(hires.NowNs()-t0) / 1e9
	runtime.ReadMemStats(&m1)

	totalToks := B * steps
	aggTPS := float64(totalToks) / durSec
	perStreamTPS := float64(steps) / durSec
	stepMs := (durSec * 1000.0) / float64(steps)
	fmt.Printf("Batched Multi-Seq Decode [GPU (%s)] (B=%d concurrent streams x %d steps = %d toks):\n",
		gpuEng.GPUProfile.DeviceName, B, steps, totalToks)
	fmt.Printf("  Aggregate Throughput: %.1f tok/s | Per-Stream: %.1f tok/s (%.2f ms/batch-step)\n",
		aggTPS, perStreamTPS, stepMs)
	fmt.Printf("  Runtime Allocation Proof: Mallocs=%d | TotalAlloc=%d B | NumGC=%d\n",
		m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
	_ = totalWeightBytes
}

func runBatchDecodeBenchmarkCPU(cpuEng *engine.Engine, reqBatch, reps int) {
	if reqBatch < 1 {
		reqBatch = 1
	}
	if reps < 1 {
		reps = 1
	}
	const (
		promptLen = 16
		genSteps  = 64
	)
	plan := cpuEng.Plan
	kvLayers := plan.Spec.NumAttnLayers
	if kvLayers <= 0 {
		kvLayers = plan.NLayers
	}
	blksPerSeq := (promptLen + genSteps + kvcache.PageBlockSize - 1) / kvcache.PageBlockSize
	pagedPool, err := kvcache.NewPagedPool(kvcache.PagedConfig{
		NLayers:   kvLayers,
		NumBlocks: reqBatch*blksPerSeq + 8,
		NKVHeads:  plan.NKVHeads,
		HeadDim:   plan.HeadDim,
		DType:     kvcache.DTypeF16,
	})
	if err != nil {
		fatal("init PagedPool: %v", err)
	}

	seqTables := make([][]int32, reqBatch)
	logitsBufs := make([][]float32, reqBatch)
	for b := 0; b < reqBatch; b++ {
		seqTables[b] = make([]int32, blksPerSeq)
		for k := 0; k < blksPerSeq; k++ {
			id, ok := pagedPool.AllocBlock()
			if !ok {
				fatal("PagedPool out of blocks")
			}
			seqTables[b][k] = id
		}
		logitsBufs[b] = make([]float32, plan.VocabSize)
	}

	// Build prompt prefill inputs (B x 16 distinct tokens -> matches vLLM/SGLang B=8 x 64 benchmark!)
	prefillReqs := make([]engine.PagedTokenInput, 0, reqBatch*promptLen)
	for b := 0; b < reqBatch; b++ {
		for p := 0; p < promptLen; p++ {
			prefillReqs = append(prefillReqs, engine.PagedTokenInput{
				TokenID:    100 + b*31 + p,
				Pos:        p,
				BlockTable: seqTables[b],
				WriteBlock: seqTables[b][p/kvcache.PageBlockSize],
				WriteSlot:  p % kvcache.PageBlockSize,
				WantLogits: p == promptLen-1,
				OutLogits:  logitsBufs[b],
			})
		}
	}
	decReqs := make([]engine.PagedTokenInput, reqBatch)
	greedy := engine.SampleParams{Temperature: 0}

	// Warmup
	cpuEng.ForwardBatchPaged(pagedPool, prefillReqs)
	for s := 0; s < 4; s++ {
		pos := promptLen + s
		for b := 0; b < reqBatch; b++ {
			decReqs[b] = engine.PagedTokenInput{
				TokenID:    cpuEng.Sampler.Sample(logitsBufs[b], greedy, nil),
				Pos:        pos,
				BlockTable: seqTables[b],
				WriteBlock: seqTables[b][pos/kvcache.PageBlockSize],
				WriteSlot:  pos % kvcache.PageBlockSize,
				WantLogits: true,
				OutLogits:  logitsBufs[b],
			}
		}
		cpuEng.ForwardBatchPaged(pagedPool, decReqs)
	}

	tpsVals := make([]float64, reps)
	runtime.GC()
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)

	var lastDurSec float64
	for r := 0; r < reps; r++ {
		t0 := hires.NowNs()
		cpuEng.ForwardBatchPaged(pagedPool, prefillReqs)
		for s := 0; s < genSteps; s++ {
			pos := promptLen + s
			for b := 0; b < reqBatch; b++ {
				decReqs[b] = engine.PagedTokenInput{
					TokenID:    cpuEng.Sampler.Sample(logitsBufs[b], greedy, nil),
					Pos:        pos,
					BlockTable: seqTables[b],
					WriteBlock: seqTables[b][pos/kvcache.PageBlockSize],
					WriteSlot:  pos % kvcache.PageBlockSize,
					WantLogits: true,
					OutLogits:  logitsBufs[b],
				}
			}
			cpuEng.ForwardBatchPaged(pagedPool, decReqs)
		}
		durSec := float64(hires.NowNs()-t0) / 1e9
		lastDurSec = durSec
		tpsVals[r] = float64(reqBatch*genSteps) / durSec
	}
	runtime.ReadMemStats(&m1)

	meanTPS, stdTPS := meanStdF64(tpsVals)
	fmt.Printf("Batched Multi-Seq Decode [CPU Paged 4xB Panel] (B=%d concurrent streams x %d steps = %d toks, %d reps):\n",
		reqBatch, genSteps, reqBatch*genSteps, reps)
	fmt.Printf("  Aggregate Throughput: %.1f +/- %.1f tok/s | Per-Stream: %.1f tok/s (%.1f ms total) | runs=%v\n",
		meanTPS, stdTPS, meanTPS/float64(reqBatch), lastDurSec*1000.0, formatFloats2(tpsVals))
	fmt.Printf("  Runtime Allocation Proof: Mallocs=%d | TotalAlloc=%d B | NumGC=%d\n",
		m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
	pst := pagedPool.Stats()
	fmt.Printf("  Paged KV Pool: used=%d/%d blocks (%.2f MiB)\n", pst.UsedBlocks, pst.TotalBlocks, float64(pst.BytesTotal)/(1<<20))
}

func runRadixBatchBenchmark(cpuEng *engine.Engine, tok *tokenizer.Tokenizer, arch string, maxBatch, maxKVTokens int, kvDType kvcache.DType, seed uint64) {
	sched, err := scheduler.New(cpuEng, tok, scheduler.Config{
		MaxBatchSize:         maxBatch,
		ChunkedPrefillTokens: 128,
		MaxTotalTokens:       maxKVTokens,
		KVDType:              kvDType,
		BaseSeed:             seed,
	})
	if err != nil {
		fatal("init scheduler: %v", err)
	}
	defer sched.Close()

	sharedSys := "You are an expert computer architecture and systems performance engineer. " +
		"Your analysis covers ARM64 NEON, I8MM matrix instructions, cache hierarchies, memory bandwidth ceilings, " +
		"PagedAttention KV block tables, RadixAttention shared prefix trees, continuous batching schedulers, and zero-allocation Go runtimes. " +
		"Provide crisp, accurate, quantitative answers to every question."
	wrap := func(user string) string {
		switch arch {
		case "gemma", "gemma2", "gemma3":
			return fmt.Sprintf("<start_of_turn>user\n%s\n\n%s<end_of_turn>\n<start_of_turn>model\n", sharedSys, user)
		default:
			return fmt.Sprintf("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", sharedSys, user)
		}
	}
	questions := []string{
		"Explain L1 data cache associativity in one sentence.",
		"Explain branch prediction in one sentence.",
		"Explain SIMD vectorization in one sentence.",
		"Explain TLB shootdowns in one sentence.",
		"Explain false sharing in one sentence.",
		"Explain write-back caching in one sentence.",
		"Explain memory bandwidth bottlenecks in one sentence.",
		"Explain PagedAttention KV blocks in one sentence.",
	}

	runWave := func(label string) (aggTPS float64, wallMs float64, cachedToks int, genToks int) {
		var wg sync.WaitGroup
		var mu sync.Mutex
		t0 := hires.NowNs()
		for i := 0; i < len(questions); i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				ids := tok.Encode(wrap(questions[idx]), true)
				ch, err := sched.Submit(scheduler.Request{
					Ctx:          context.Background(),
					PromptTokens: ids,
					MaxTokens:    48,
					Sample:       engine.SampleParams{Temperature: 0},
				})
				if err != nil {
					fatal("submit %d: %v", idx, err)
				}
				var last scheduler.TokenEvent
				for ev := range ch {
					last = ev
				}
				mu.Lock()
				cachedToks += last.CachedTokens
				genToks += last.CompletionTokens
				mu.Unlock()
			}(i)
		}
		wg.Wait()
		durSec := float64(hires.NowNs()-t0) / 1e9
		return float64(genToks) / durSec, durSec * 1000.0, cachedToks, genToks
	}

	coldTPS, coldMs, coldCached, coldGen := runWave("Cold")
	warmTPS, warmMs, warmCached, warmGen := runWave("Warm-Radix")
	st := sched.Stats()
	fmt.Printf("RadixAttention + Continuous Batching Benchmark (B=%d concurrent requests x ~48 tokens):\n", len(questions))
	fmt.Printf("  Wave 1 (Cold Prefill)  : %d gen toks in %.1f ms | %.1f agg tok/s | Radix cached=%d toks\n",
		coldGen, coldMs, coldTPS, coldCached)
	fmt.Printf("  Wave 2 (Radix Hit!)    : %d gen toks in %.1f ms | %.1f agg tok/s | Radix cached=%d toks (%.2fx faster wave!)\n",
		warmGen, warmMs, warmTPS, warmCached, coldMs/warmMs)
	fmt.Printf("  RadixTree Stats        : hits=%d/%d | cached_blocks=%d | paged_used=%d/%d blocks\n",
		st.Radix.PrefixHits, st.Radix.TotalLookups, st.Radix.CachedBlocks, st.Paged.UsedBlocks, st.Paged.TotalBlocks)
}

func runPrefixBenchmark(be backend.Backend, tok *tokenizer.Tokenizer, sysPrompt string) {
	// Long shared system prompt + 2 different user questions to demonstrate KV Cache Prompt Prefix Reuse!
	longSys := sysPrompt + " You specialize in computer architecture, GPU compute shaders, Vulkan SPIR-V, memory hierarchies, quantized matrix multiplication, and zero-allocation Go systems engineering. Always give clear, accurate, concise technical explanations."
	p1 := fmt.Sprintf("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n", longSys)
	p2 := fmt.Sprintf("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\nWhat is the capital of Japan?<|im_end|>\n<|im_start|>assistant\n", longSys)
	id1 := tok.Encode(p1, true)
	id2 := tok.Encode(p2, true)

	// Warmup
	be.ResetKV()
	_, _, _ = be.PrefillWithPrefixCache(id1)

	runtime.GC()
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)

	// Cold prefill
	be.ResetKV()
	t0 := hires.NowNs()
	_, r1, c1 := be.PrefillWithPrefixCache(id1)
	coldMs := float64(hires.NowNs()-t0) / 1e6

	// Prefix-hit prefill (reuses entire shared system prompt KV!)
	t1 := hires.NowNs()
	_, r2, c2 := be.PrefillWithPrefixCache(id2)
	hitMs := float64(hires.NowNs()-t1) / 1e6

	runtime.ReadMemStats(&m1)
	fmt.Printf("Cold Prefill       : %d tokens (reused=%d, computed=%d) in %.2f ms (%.1f tok/s)\n",
		len(id1), r1, c1, coldMs, float64(len(id1))/(coldMs/1000.0))
	fmt.Printf("KV Prefix-Hit      : %d tokens (reused=%d, computed=%d) in %.2f ms (%.1f effective tok/s | %.2fx speedup!)\n",
		len(id2), r2, c2, hitMs, float64(len(id2))/(hitMs/1000.0), coldMs/hitMs)
	st := be.KVStats()
	fmt.Printf("KV Prefix Stats    : PrefixHits=%d | PrefixTokensReused=%d | Mallocs=%d | TotalAlloc=%d B\n",
		st.PrefixHits, st.PrefixTokens, m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc)
}
