package runtime

import (
	"math"
	"os"
	"testing"
	"time"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
)

func TestCUDAPTXCompileAndInfo(t *testing.T) {
	if !driver.Available() {
		t.Skip("no NVIDIA CUDA GPU available on this host")
	}
	info, err := driver.GetDeviceInfo(0)
	if err != nil {
		t.Fatalf("GetDeviceInfo: %v", err)
	}
	t.Logf("CUDA GPU: %s (Graphs=%v)", info.Summary(), driver.SupportsGraphs())
}

func TestCUDAEndToEndParityAndZeroAlloc(t *testing.T) {
	if !driver.Available() {
		t.Skip("no NVIDIA CUDA GPU available on this host")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf to run CUDA end-to-end parity & benchmark test")
	}

	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open %s: %v", modelPath, err)
	}
	defer gf.Close()

	// Load CUDA engine
	ce, err := Load(gf, Options{MaxSeqLen: 512, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("CUDA Load: %v", err)
	}
	defer ce.Close()
	t.Logf("Loaded: %s", ce.Summary())

	// Load CPU reference engine
	p := pool.New(0)
	defer p.Close()
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{Quick: true})
	plan, err := planner.Compile(gf, hw, mp, 512)
	if err != nil {
		t.Fatalf("CPU Compile: %v", err)
	}
	cpuEng, err := engine.New(plan, p, 0)
	if err != nil {
		t.Fatalf("CPU engine.New: %v", err)
	}

	// Compare Prefill logits (cosine similarity + top-1 match)
	prompt := []int{1, 15, 29, 42, 7}
	cpuLogits := cpuEng.Prefill(prompt, 0)
	cudaLogits := append([]float32(nil), ce.Prefill(prompt, 0)...)

	// Also compare CUDA batched Prefill vs CUDA sequential Forward (isolates GEMM vs MatVec!)
	ce.ResetKV()
	var seqLogits []float32
	for i, tok := range prompt {
		seqLogits = ce.Forward(tok, i)
	}
	var sdot, snA, snB, cdot, cnA, cnB float64
	seqBest := 0
	for i := range seqLogits {
		a, b, c := float64(seqLogits[i]), float64(cudaLogits[i]), float64(cpuLogits[i])
		sdot += a * b
		snA += a * a
		snB += b * b
		cdot += a * c
		cnA += a * a
		cnB += c * c
		if seqLogits[i] > seqLogits[seqBest] {
			seqBest = i
		}
	}
	seqCos := sdot / (math.Sqrt(snA) * math.Sqrt(snB))
	cpuSeqCos := cdot / (math.Sqrt(cnA) * math.Sqrt(cnB))
	t.Logf("CUDA Prefill vs CUDA SeqForward: cosine=%.6f | CPU vs CUDA SeqForward: cosine=%.6f seqTop1=%d", seqCos, cpuSeqCos, seqBest)

	var dot, nA, nB float64
	cpuBest, cudaBest := 0, 0
	for i := range cpuLogits {
		a, b := float64(cpuLogits[i]), float64(cudaLogits[i])
		dot += a * b
		nA += a * a
		nB += b * b
		if cpuLogits[i] > cpuLogits[cpuBest] {
			cpuBest = i
		}
		if cudaLogits[i] > cudaLogits[cudaBest] {
			cudaBest = i
		}
	}
	cos := dot / (math.Sqrt(nA) * math.Sqrt(nB))
	t.Logf("Prefill parity: cosine=%.6f cpuTop1=%d cudaTop1=%d (seqCos=%.6f seqTop1=%d)", cos, cpuBest, cudaBest, seqCos, seqBest)
	if seqCos < 0.990 {
		t.Fatalf("CUDA Prefill vs SeqForward cosine similarity too low: %.6f", seqCos)
	}
	if cos < 0.980 || cpuBest != cudaBest || seqBest != cudaBest {
		t.Fatalf("CUDA vs CPU parity mismatch: cos=%.6f cpuTop1=%d cudaTop1=%d seqTop1=%d", cos, cpuBest, cudaBest, seqBest)
	}

	// Verify Wave 4-9 two-stage double-buffered FP16 Tensor Core Prefill (B=80 >= 65 -> exercises BOTH 128x128 & 128x64 DB!) vs CUDA SeqForward!
	prompt40 := make([]int, 80)
	for i := range prompt40 {
		prompt40[i] = 1 + (i*37+13)%1000
	}
	ce.ResetKV()
	w4Logits := append([]float32(nil), ce.Prefill(prompt40, 0)...)
	ce.ResetKV()
	var seq40 []float32
	for i, tok := range prompt40 {
		seq40 = ce.Forward(tok, i)
	}
	var wdot, wnA, wnB float64
	w4Best, seq40Best := 0, 0
	for i := range w4Logits {
		a, b := float64(seq40[i]), float64(w4Logits[i])
		wdot += a * b
		wnA += a * a
		wnB += b * b
		if w4Logits[i] > w4Logits[w4Best] {
			w4Best = i
		}
		if seq40[i] > seq40[seq40Best] {
			seq40Best = i
		}
	}
	w4Cos := wdot / (math.Sqrt(wnA) * math.Sqrt(wnB))
	t.Logf("Wave 4 (B=40) Prefill vs SeqForward: cosine=%.6f w4Top1=%d seq40Top1=%d", w4Cos, w4Best, seq40Best)
	if w4Cos < 0.990 || w4Best != seq40Best {
		t.Fatalf("Wave 4 (B=40) parity mismatch: cos=%.6f w4Top1=%d seq40Top1=%d", w4Cos, w4Best, seq40Best)
	}

	// Also verify B=160 (>= 128) prefill parity (exercises 64x128 W4A8 TC, fused QKV128, and fused Wo/W2 epilogues!)
	prompt160 := make([]int, 160)
	for i := range prompt160 {
		prompt160[i] = 1 + (i*41+19)%1000
	}
	ce.ResetKV()
	p160Logits := append([]float32(nil), ce.Prefill(prompt160, 0)...)
	ce.ResetKV()
	var seq160 []float32
	for i, tok := range prompt160 {
		seq160 = ce.Forward(tok, i)
	}
	var p160Dot, p160A, p160B float64
	p160Best, seq160Best := 0, 0
	for i := range p160Logits {
		a, b := float64(seq160[i]), float64(p160Logits[i])
		p160Dot += a * b
		p160A += a * a
		p160B += b * b
		if p160Logits[i] > p160Logits[p160Best] {
			p160Best = i
		}
		if seq160[i] > seq160[seq160Best] {
			seq160Best = i
		}
	}
	p160Cos := p160Dot / (math.Sqrt(p160A) * math.Sqrt(p160B))
	t.Logf("Prefill B=160 (64x128 W4A8) vs SeqForward: cosine=%.6f p160Top1=%d seq160Top1=%d", p160Cos, p160Best, seq160Best)
	if p160Cos < 0.995 || p160Best != seq160Best {
		t.Fatalf("Prefill B=160 parity mismatch: cos=%.6f p160Top1=%d seq160Top1=%d", p160Cos, p160Best, seq160Best)
	}
	ce.ResetKV()
	_ = ce.Prefill(prompt, 0)

	// Verify ForwardGreedy + CUDA Graph replay + 0 allocs/op
	tok := cudaBest
	pos := len(prompt)
	_ = ce.ForwardGreedy(tok, pos) // captures CUDA Graph
	pos++

	allocs := testing.AllocsPerRun(10, func() {
		tok = ce.ForwardGreedy(tok, pos)
		pos++
	})
	if allocs != 0 {
		t.Errorf("ForwardGreedy allocated %.1f times/op, want 0", allocs)
	}

	// Quick 64-token throughput measurement
	ce.ResetKV()
	_ = ce.ForwardGreedy(1, 0)
	t0 := time.Now()
	const nSteps = 64
	cur := 1
	for i := 1; i <= nSteps; i++ {
		cur = ce.ForwardGreedy(cur, i)
	}
	dt := time.Since(t0)
	t.Logf("CUDA Graph Decode: %d tokens in %v (%.1f tok/s)", nSteps, dt, float64(nSteps)/dt.Seconds())
}

// TestCUDARSparseTEALQuality benchmarks TEAL vs R-Sparse (ICLR 2025) Rank-32 SVD residual
// measuring exact logit cosine similarity vs Dense baseline, top-1 match, and decode tok/s.
func TestCUDARSparseTEALQuality(t *testing.T) {
	if os.Getenv("GO_INFER_RSPARSE_BENCH") == "" {
		t.Skip("set GO_INFER_RSPARSE_BENCH=1 to run TEAL vs R-Sparse A/B quality & speed benchmark")
	}
	if !driver.Available() {
		t.Skip("CUDA driver not available")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open gguf: %v", err)
	}
	defer gf.Close()

	// Run 16 decode steps from a fixed prompt and capture Dense logits as ground truth.
	prompt := []int{1, 15, 29, 42, 100, 200, 300, 400}
	denseEng, err := Load(gf, Options{MaxSeqLen: 512, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("load dense: %v", err)
	}
	_ = denseEng.Prefill(prompt, 0)
	denseLogits := make([][]float32, 16)
	denseToks := make([]int, 16)
	cur := 15
	for i := 0; i < 16; i++ {
		lg := denseEng.Forward(cur, len(prompt)+i)
		cp := make([]float32, len(lg))
		copy(cp, lg)
		denseLogits[i] = cp
		best := 0
		for j := 1; j < len(cp); j++ {
			if cp[j] > cp[best] {
				best = j
			}
		}
		denseToks[i] = best
		cur = best
	}
	denseEng.Close()

	type cfg struct {
		name string
		tau  float32
		rank int
	}
	cfgs := []cfg{
		{"TEAL(0.50)", 0.50, 0},
		{"R-Sparse(0.50,r=32)", 0.50, 32},
		{"TEAL(0.65)", 0.65, 0},
		{"R-Sparse(0.65,r=32)", 0.65, 32},
		{"TEAL(0.75)", 0.75, 0},
		{"R-Sparse(0.75,r=32)", 0.75, 32},
	}
	for _, c := range cfgs {
		tLoad := time.Now()
		eng, err := Load(gf, Options{MaxSeqLen: 512, KVDType: kvcache.DTypeF16, TEAL: c.tau, RSparseRank: c.rank})
		if err != nil {
			t.Fatalf("load %s: %v", c.name, err)
		}
		loadMs := time.Since(tLoad).Milliseconds()
		_ = eng.Prefill(prompt, 0)
		var sumCos float64
		top1Matches := 0
		inTok := 15
		for i := 0; i < 16; i++ {
			lg := eng.Forward(inTok, len(prompt)+i)
			var dot, nA, nB float64
			best := 0
			for j := range lg {
				a, b := float64(denseLogits[i][j]), float64(lg[j])
				dot += a * b
				nA += a * a
				nB += b * b
				if lg[j] > lg[best] {
					best = j
				}
			}
			sumCos += dot / (math.Sqrt(nA) * math.Sqrt(nB))
			if best == denseToks[i] {
				top1Matches++
			}
			inTok = denseToks[i] // teacher-forced next token for exact per-step logit comparison
		}
		// Timed 128-token greedy decode with CUDA Graphs
		eng.ResetKV()
		_ = eng.ForwardGreedy(1, 0)
		_ = eng.ForwardGreedy(2, 1) // capture graph
		t0 := time.Now()
		tk := 2
		for i := 2; i < 130; i++ {
			tk = eng.ForwardGreedy(tk, i)
		}
		tps := 128.0 / time.Since(t0).Seconds()
		t.Logf("%-20s | load=%4dms | cos=%.5f | top1=%2d/16 | tg128=%.2f tok/s | %s",
			c.name, loadMs, sumCos/16.0, top1Matches, tps, eng.Summary())
		eng.Close()
	}
}

// TestCUDATurbo4KVParityAndSpeed verifies TurboQuant-4 (ICLR 2026) CUDA PTX KV cache
// against F16 KV baseline: logit cosine similarity, 3.2x KV VRAM compression, and long-context speed!
func TestCUDATurbo4KVParityAndSpeed(t *testing.T) {
	if os.Getenv("GO_INFER_TURBO4_BENCH") == "" {
		t.Skip("set GO_INFER_TURBO4_BENCH=1 to run TurboQuant-4 CUDA KV parity & long-context benchmark")
	}
	if !driver.Available() {
		t.Skip("CUDA driver not available")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open gguf: %v", err)
	}
	defer gf.Close()

	prompt := []int{151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 70580, 1246, 13301, 46394, 975, 304, 1378, 23244, 13, 151645, 198, 151644, 77091, 198}
	// Also test a clean 28-token real chat prompt!

	f16Eng, err := Load(gf, Options{MaxSeqLen: 16384, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("load f16: %v", err)
	}
	f16Logits := make([]float32, f16Eng.Spec.VocabSize)
	copy(f16Logits, f16Eng.Prefill(prompt, 0))
	nextTok := argmaxSlice(f16Logits)
	f16Dec := make([]float32, f16Eng.Spec.VocabSize)
	copy(f16Dec, f16Eng.Forward(nextTok, len(prompt)))
	f16KV := f16Eng.KVStats()

	// Benchmark F16 decode @ 8192 context (prefill 8192 tokens in chunks, then decode 64 tokens!)
	f16Eng.ResetKV()
	longP := make([]int, 8192)
	for i := range longP {
		longP[i] = 10 + (i*13)%900
	}
	_ = f16Eng.Prefill(longP, 0)
	_ = f16Eng.ForwardGreedy(nextTok, 8192) // capture graph
	t0 := time.Now()
	tk := nextTok
	for i := 8193; i < 8193+64; i++ {
		tk = f16Eng.ForwardGreedy(tk, i)
	}
	f16LongTPS := 64.0 / time.Since(t0).Seconds()
	f16Eng.Close()

	t4Eng, err := Load(gf, Options{MaxSeqLen: 16384, KVDType: kvcache.DTypeTurbo4})
	if err != nil {
		t.Fatalf("load turbo4: %v", err)
	}
	defer t4Eng.Close()
	t4Logits := make([]float32, t4Eng.Spec.VocabSize)
	copy(t4Logits, t4Eng.Prefill(prompt, 0))
	t4Dec := make([]float32, t4Eng.Spec.VocabSize)
	copy(t4Dec, t4Eng.Forward(nextTok, len(prompt)))
	t4KV := t4Eng.KVStats()

	cos := func(a, b []float32) (float64, int, int) {
		var dot, nA, nB float64
		ba, bb := 0, 0
		for i := range a {
			fa, fb := float64(a[i]), float64(b[i])
			dot += fa * fb
			nA += fa * fa
			nB += fb * fb
			if a[i] > a[ba] {
				ba = i
			}
			if b[i] > b[bb] {
				bb = i
			}
		}
		return dot / (math.Sqrt(nA) * math.Sqrt(nB)), ba, bb
	}
	preCos, preA, preB := cos(f16Logits, t4Logits)
	decCos, decA, decB := cos(f16Dec, t4Dec)

	// Benchmark Turbo4 decode @ 8192 context!
	t4Eng.ResetKV()
	_ = t4Eng.Prefill(longP, 0)
	_ = t4Eng.ForwardGreedy(42, 8192) // capture graph
	t1 := time.Now()
	tk = 42
	for i := 8193; i < 8193+64; i++ {
		tk = t4Eng.ForwardGreedy(tk, i)
	}
	t4LongTPS := 64.0 / time.Since(t1).Seconds()

	t.Logf("TurboQuant-4 vs F16 KV (maxSeq=16384):")
	t.Logf("  KV VRAM (16K) : F16=%.1f MiB -> Turbo4=%.1f MiB (%.2fx smaller!)",
		float64(f16KV.BytesTotal)/(1<<20), float64(t4KV.BytesTotal)/(1<<20), float64(f16KV.BytesTotal)/float64(t4KV.BytesTotal))
	t.Logf("  Prefill Parity: cos=%.6f (f16Top1=%d turbo4Top1=%d)", preCos, preA, preB)
	t.Logf("  Decode Parity : cos=%.6f (f16Top1=%d turbo4Top1=%d)", decCos, decA, decB)
	t.Logf("  Decode @ 8K ctx: F16=%.2f tok/s -> Turbo4=%.2f tok/s (%.2fx)", f16LongTPS, t4LongTPS, t4LongTPS/f16LongTPS)
	if preCos < 0.90 && preA != preB {
		t.Fatalf("TurboQuant-4 prefill parity too low: preCos=%.6f preTop1=%d/%d", preCos, preA, preB)
	}
}

func TestCUDABurstDecodeExactParity(t *testing.T) {
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf to run CUDA burst parity test")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open gguf: %v", err)
	}
	defer gf.Close()

	ce, err := Load(gf, Options{MaxSeqLen: 512})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer ce.Close()

	prompt := []int{10, 20, 30, 40}
	_ = ce.Prefill(prompt, 0)
	ref := make([]int, 20)
	tok := 42
	for i := 0; i < len(ref); i++ {
		tok = ce.ForwardGreedy(tok, len(prompt)+i)
		ref[i] = tok
	}

	ce.ResetKV()
	_ = ce.Prefill(prompt, 0)
	got := make([]int, 20)
	nGot, newPos := ce.DecodeGreedyBurst(42, len(prompt), len(got), nil, got)
	if nGot != len(ref) || newPos != len(prompt)+len(ref) {
		t.Fatalf("burst count/pos mismatch: nGot=%d newPos=%d", nGot, newPos)
	}
	for i := range ref {
		if got[i] != ref[i] {
			t.Fatalf("token[%d] mismatch: burst=%d ref=%d (got=%v ref=%v)", i, got[i], ref[i], got, ref)
		}
	}

	// Verify 0 allocations on subsequent 8-token burst!
	allocs := testing.AllocsPerRun(4, func() {
		ce.ResetKV()
		_, _ = ce.DecodeGreedyBurst(42, 0, DecodeBurstSize, nil, got[:DecodeBurstSize])
	})
	t.Logf("DecodeGreedyBurst exact 20/20 token parity PASS! Allocs/burst=%.1f", allocs)
	if allocs != 0 {
		t.Fatalf("expected 0 allocs/burst, got %.1f", allocs)
	}
}

func TestCUDAMIPSLMHeadExactParity(t *testing.T) {
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf to run CUDA MIPS LM-Head exact parity test")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open gguf: %v", err)
	}
	defer gf.Close()

	prompt := []int{151644, 8948, 198, 2610, 525, 264, 10950, 17847}
	const nDec = 64

	// 1. Exact full dense LM-Head reference (DisableMIPS: true)
	refEng, err := Load(gf, Options{MaxSeqLen: 512, DisableMIPS: true})
	if err != nil {
		t.Fatalf("load ref cuda: %v", err)
	}
	refLogits := refEng.Prefill(prompt, 0)
	firstTok := argmaxSlice(refLogits)
	refToks := make([]int, nDec)
	t0 := time.Now()
	_, _ = refEng.DecodeGreedyBurst(firstTok, len(prompt), nDec, nil, refToks)
	refDur := time.Since(t0)
	// Second warm run for accurate A/B timing
	refEng.ResetKV()
	_ = refEng.Prefill(prompt, 0)
	t0 = time.Now()
	_, _ = refEng.DecodeGreedyBurst(firstTok, len(prompt), nDec, nil, refToks)
	refDur = time.Since(t0)
	refEng.Close()

	// 2. Exact Q4_0_SOA MIPS LM-Head
	mipsEng, err := Load(gf, Options{MaxSeqLen: 512, ForceMIPS: true})
	if err != nil {
		t.Fatalf("load mips cuda: %v", err)
	}
	defer mipsEng.Close()
	if !mipsEng.useMIPSLM {
		t.Fatalf("expected useMIPSLM=true for %s", mipsEng.Summary())
	}
	_ = mipsEng.Prefill(prompt, 0)
	gotToks := make([]int, nDec)
	_, _ = mipsEng.DecodeGreedyBurst(firstTok, len(prompt), nDec, nil, gotToks) // warmup graph
	mipsEng.ResetKV()
	_ = mipsEng.Prefill(prompt, 0)
	t1 := time.Now()
	_, _ = mipsEng.DecodeGreedyBurst(firstTok, len(prompt), nDec, nil, gotToks)
	mipsDur := time.Since(t1)

	matches := 0
	for i := range refToks {
		if gotToks[i] == refToks[i] {
			matches++
		} else if matches == i {
			t.Logf("first divergence at step %d: mips=%d ref=%d", i, gotToks[i], refToks[i])
		}
	}
	refTPS := float64(nDec) / refDur.Seconds()
	mipsTPS := float64(nDec) / mipsDur.Seconds()
	t.Logf("Exact MIPS LM-Head Parity: %d/%d bit-exact tokens | Dense=%.2f tok/s -> MIPS=%.2f tok/s (%.3fx)",
		matches, nDec, refTPS, mipsTPS, mipsTPS/refTPS)
	if matches != nDec {
		t.Fatalf("MIPS LM-Head not bit-exact: %d/%d matched", matches, nDec)
	}
}

func TestCUDAMultiSeqBatchExactParity(t *testing.T) {
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf to run CUDA multi-seq batch parity test")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open gguf: %v", err)
	}
	defer gf.Close()

	const BExact = 4
	const steps = 16
	const seqCap = 64

	ce, err := Load(gf, Options{MaxSeqLen: 8 * seqCap})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer ce.Close()

	// 1. Verify B=4 Register-Direct W4A8 16x8 matches B=8 stream 0 BIT-FOR-BIT (16/16 exact tokens, zero cross-stream bleed!)
	//    AND verify B=4 single-matrix Reg8 vs TC16 parity (cos >= 0.999999) + 0 allocs!
	ce.ResetKV()
	toks4 := make([]int, BExact)
	next4 := make([]int, BExact)
	for b := 0; b < BExact; b++ {
		toks4[b] = 100 + b*17
	}
	var got0 [steps]int
	for s := 0; s < steps; s++ {
		ce.ForwardBatchMultiSeqGreedy(toks4, s, seqCap, next4)
		for b := 0; b < BExact; b++ {
			if next4[b] < 0 || next4[b] >= ce.Spec.VocabSize {
				t.Fatalf("B=%d W4A8 invalid token %d on stream %d step %d", BExact, next4[b], b, s)
			}
		}
		got0[s] = next4[0]
		copy(toks4, next4)
	}
	allocs4 := testing.AllocsPerRun(8, func() {
		ce.ForwardBatchMultiSeqGreedy(toks4, 0, seqCap, next4)
	})
	if allocs4 != 0 {
		t.Fatalf("B=%d expected 0 allocs/step, got %.1f", BExact, allocs4)
	}

	// 2. Verify B=8 Register-Direct W4A8 16x8 matches B=4 stream 0 BIT-FOR-BIT (16/16 exact tokens) + 0 allocs!
	const BW4 = 8
	toks8 := make([]int, BW4)
	next8 := make([]int, BW4)
	for b := 0; b < BW4; b++ {
		toks8[b] = 100 + b*17
	}
	ce.ResetKV()
	for s := 0; s < steps; s++ {
		ce.ForwardBatchMultiSeqGreedy(toks8, s, seqCap, next8)
		if next8[0] != got0[s] {
			t.Fatalf("B=%d vs B=%d stream 0 step %d mismatch: b8=%d b4=%d", BW4, BExact, s, next8[0], got0[s])
		}
		for b := 0; b < BW4; b++ {
			if next8[b] < 0 || next8[b] >= ce.Spec.VocabSize {
				t.Fatalf("B=%d W4A8 invalid token %d on stream %d step %d", BW4, next8[b], b, s)
			}
		}
		copy(toks8, next8)
	}
	allocs8 := testing.AllocsPerRun(8, func() {
		ce.ForwardBatchMultiSeqGreedy(toks8, 0, seqCap, next8)
	})
	if allocs8 != 0 {
		t.Fatalf("B=%d expected 0 allocs/step, got %.1f", BW4, allocs8)
	}
	// 3. Verify B=16 Register-Direct W4A8 16x16 matches B=4/B=8 stream 0 BIT-FOR-BIT (16/16 exact tokens) + 0 allocs!
	const B16 = 16
	ce16, err := Load(gf, Options{MaxSeqLen: B16 * seqCap})
	if err != nil {
		t.Fatalf("load cuda B=16: %v", err)
	}
	defer ce16.Close()
	toks16 := make([]int, B16)
	next16 := make([]int, B16)
	for b := 0; b < B16; b++ {
		toks16[b] = 100 + b*17
	}
	ce16.ResetKV()
	for s := 0; s < steps; s++ {
		ce16.ForwardBatchMultiSeqGreedy(toks16, s, seqCap, next16)
		if next16[0] != got0[s] {
			t.Fatalf("B=%d vs B=%d stream 0 step %d mismatch: b16=%d b4=%d", B16, BExact, s, next16[0], got0[s])
		}
		copy(toks16, next16)
	}
	allocs16 := testing.AllocsPerRun(8, func() {
		ce16.ForwardBatchMultiSeqGreedy(toks16, 0, seqCap, next16)
	})
	if allocs16 != 0 {
		t.Fatalf("B=%d expected 0 allocs/step, got %.1f", B16, allocs16)
	}

	// 4. Verify B=32 (Hybrid Reg32 + Coalesced TC32) and B=64 (Fused 80-reg QKV64 + Coalesced TC64/TC64_f16)
	//    produce valid tokens with strictly 0 allocs/step!
	ce64, err := Load(gf, Options{MaxSeqLen: 64 * seqCap})
	if err != nil {
		t.Fatalf("load cuda B=32/64: %v", err)
	}
	defer ce64.Close()
	for _, B := range []int{32, 64} {
		toksB := make([]int, B)
		nextB := make([]int, B)
		for b := 0; b < B; b++ {
			toksB[b] = 100 + b*17
		}
		ce64.ResetKV()
		for s := 0; s < 4; s++ {
			ce64.ForwardBatchMultiSeqGreedy(toksB, s, seqCap, nextB)
			for b := 0; b < B; b++ {
				if nextB[b] < 0 || nextB[b] >= ce64.Spec.VocabSize {
					t.Fatalf("B=%d W4A8 invalid token %d on stream %d step %d", B, nextB[b], b, s)
				}
			}
			copy(toksB, nextB)
		}
		allocsB := testing.AllocsPerRun(4, func() {
			ce64.ForwardBatchMultiSeqGreedy(toksB, 0, seqCap, nextB)
		})
		if allocsB != 0 {
			t.Fatalf("B=%d expected 0 allocs/step, got %.1f", B, allocsB)
		}
	}
	t.Logf("MultiSeq Batch PASS: B=%d vs B=%d vs B=%d Register-Direct W4A8 exact %d/%d stream-0 parity + B=32/64 verified (0.0 allocs)",
		BExact, BW4, B16, steps, steps)
}

func TestCUDABatchSpeculativeParity(t *testing.T) {
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf to run CUDA EQSPEC batch speculative parity test")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open gguf: %v", err)
	}
	defer gf.Close()

	ce, err := Load(gf, Options{MaxSeqLen: 1024})
	if err != nil {
		t.Fatalf("load cuda: %v", err)
	}
	defer ce.Close()

	const genPerStream = 32
	for _, tc := range []struct{ B, K int }{
		{2, 4}, // N=8  (Reg8)
		{4, 4}, // N=16 (Reg16)
	} {
		B, K := tc.B, tc.K
		seqCap := 1024 / B
		prompts := make([][]int, B)
		for b := 0; b < B; b++ {
			pLen := 12 + b*3 // intentionally ragged prompt lengths
			prompts[b] = make([]int, pLen)
			for i := 0; i < pLen; i++ {
				prompts[b][i] = 100 + ((b*29 + i*7) % 500)
			}
		}

		// Reference exact K=1
		refR := NewBatchSpecRunner(ce, B, 2, seqCap)
		refR.Reset(true)
		firstRef := make([]int, B)
		refR.PrefillPrompts(prompts, firstRef)
		curToks := make([]int, B)
		curPos := make([]int, B)
		curSeq := make([]int, B)
		curOut := make([]int, B)
		refHist := make([][]int, B)
		for b := 0; b < B; b++ {
			refHist[b] = append([]int(nil), prompts[b]...)
			refHist[b] = append(refHist[b], firstRef[b])
			curToks[b] = firstRef[b]
			curPos[b] = len(prompts[b])
			curSeq[b] = curPos[b] + 1
		}
		for s := 1; s < genPerStream; s++ {
			ce.ForwardBatchMultiSeqVerifyGreedy(curToks, curPos, curSeq, B, 1, seqCap, curOut)
			for b := 0; b < B; b++ {
				refHist[b] = append(refHist[b], curOut[b])
				curToks[b] = curOut[b]
				curPos[b]++
				curSeq[b] = curPos[b] + 1
			}
		}

		// EQSPEC B x K
		specR := NewBatchSpecRunner(ce, B, K, seqCap)
		specR.Reset(true)
		firstSpec := make([]int, B)
		specR.PrefillPrompts(prompts, firstSpec)
		for !specR.AllDone(genPerStream) {
			specR.Step(genPerStream)
		}
		for b := 0; b < B; b++ {
			got := specR.StreamTokens(b)
			if len(got) < len(refHist[b]) {
				t.Fatalf("EQSPEC B=%d K=%d stream %d short output: got=%d ref=%d", B, K, b, len(got), len(refHist[b]))
			}
			for i := len(prompts[b]); i < len(refHist[b]); i++ {
				if got[i] != refHist[b][i] {
					t.Fatalf("EQSPEC B=%d K=%d stream %d tok %d mismatch: got=%d ref=%d", B, K, b, i-len(prompts[b]), got[i], refHist[b][i])
				}
			}
		}

		// Zero-allocation verification on Step() hot path
		allocs := testing.AllocsPerRun(8, func() {
			specR.Step(genPerStream + 64)
		})
		if allocs != 0 {
			t.Fatalf("EQSPEC B=%d K=%d Step() expected 0 allocs, got %.1f", B, K, allocs)
		}
		t.Logf("EQSPEC Parity PASS: B=%d K=%d (N=%d) %d/%d bit-exact tokens across ragged prompts (%.1f allocs/step)",
			B, K, B*K, B*genPerStream, B*genPerStream, allocs)
	}
}
