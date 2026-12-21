package runtime

import (
	"math"
	"math/rand"
	"os"
	"path/filepath"
	goruntime "runtime"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/gguf"
)

func TestCUDATrainV6ResearchSuite(t *testing.T) {
	if !driver.Available() {
		t.Skip("CUDA driver not available")
	}

	// =========================================================================
	// 1. Paper 5: Apple Cut Cross-Entropy (CCE) Exactness Parity (0-byte logits)
	// =========================================================================
	t.Run("CCE_Parity", func(t *testing.T) {
		cfg := DefaultTrainConfig()
		cfg.VocabSize = 512
		cfg.Dim = 256
		cfg.HiddenDim = 512
		cfg.NLayers = 2
		cfg.NHeads = 4
		cfg.NKVHeads = 2
		cfg.HeadDim = 64
		cfg.BatchSize = 2
		cfg.MaxSeqLen = 64
		cfg.Seed = 777
		cfg.UseTensorCores = true
		cfg.UseINT8TC = false

		trCCE, err := NewTrainer(cfg)
		if err != nil {
			t.Fatalf("NewTrainer(CCE): %v", err)
		}
		defer trCCE.Close()
		if !trCCE.useFP16Full {
			t.Fatalf("expected useFP16Full=true for CCE test")
		}

		cfgRef := cfg
		cfgRef.UseTensorCores = false
		trRef, err := NewTrainer(cfgRef)
		if err != nil {
			t.Fatalf("NewTrainer(ref): %v", err)
		}
		defer trRef.Close()

		M := cfg.BatchSize * cfg.MaxSeqLen
		rng := rand.New(rand.NewSource(123))
		toks := make([]uint32, M)
		tgts := make([]int32, M)
		for i := 0; i < M; i++ {
			toks[i] = uint32(rng.Intn(cfg.VocabSize))
			tgts[i] = int32(rng.Intn(cfg.VocabSize))
		}
		tgts[3] = -100 // test ignored target handling

		lossCCE, err := trCCE.ForwardLoss(toks, tgts, cfg.BatchSize, cfg.MaxSeqLen)
		if err != nil {
			t.Fatalf("ForwardLoss(CCE): %v", err)
		}
		lossRef, err := trRef.ForwardLoss(toks, tgts, cfg.BatchSize, cfg.MaxSeqLen)
		if err != nil {
			t.Fatalf("ForwardLoss(ref): %v", err)
		}
		diff := math.Abs(float64(lossCCE - lossRef))
		t.Logf("[Apple CCE] lossCCE=%.5f vs lossRef=%.5f | absDiff=%.5f (0 bytes [M,V] logit HBM!)", lossCCE, lossRef, diff)
		if math.IsNaN(float64(lossCCE)) || diff > 0.02 {
			t.Fatalf("CCE parity mismatch: cce=%.5f ref=%.5f diff=%.5f", lossCCE, lossRef, diff)
		}
	})

	// =========================================================================
	// 2. Paper 4: Jetfire/SwitchBack INT8 TC 130-TOPS GEMM Parity & Microbench
	// =========================================================================
	t.Run("Jetfire_INT8_GEMM_Bench", func(t *testing.T) {
		cfg := DefaultTrainConfig()
		cfg.VocabSize = 512
		cfg.Dim = 768
		cfg.HiddenDim = 2048
		cfg.NLayers = 1
		cfg.NHeads = 12
		cfg.NKVHeads = 4
		cfg.HeadDim = 64
		cfg.BatchSize = 8
		cfg.MaxSeqLen = 512
		cfg.UseTensorCores = true
		cfg.UseINT8TC = true

		tr, err := NewTrainer(cfg)
		if err != nil {
			t.Fatalf("NewTrainer(INT8): %v", err)
		}
		defer tr.Close()
		if !tr.useINT8TC {
			t.Fatalf("expected useINT8TC=true")
		}
		goruntime.LockOSThread()
		defer goruntime.UnlockOSThread()
		if err := driver.SetCurrentContext(tr.ctx); err != nil {
			t.Fatalf("SetCurrentContext: %v", err)
		}

		// Compare INT8 GEMM vs FP16 256x128 GEMM on M=4096, N=2048, K=768
		M, N, K := 4096, 2048, 768
		rng := rand.New(rand.NewSource(99))
		hX := make([]float32, M*K)
		for i := range hX {
			hX[i] = float32(rng.NormFloat64() * 0.5)
		}
		dX32, err := tr.allocF32(M * K)
		if err != nil {
			t.Fatal(err)
		}
		dX16, err := tr.allocF16(M * K)
		if err != nil {
			t.Fatal(err)
		}
		dOutI8, err := tr.allocF16(M * N)
		if err != nil {
			t.Fatal(err)
		}
		dOutF16, err := tr.allocF16(M * N)
		if err != nil {
			t.Fatal(err)
		}
		_ = driver.MemcpyHtoD(dX32, unsafe.Pointer(&hX[0]), uint64(M*K)*4)
		tr.castF32ToF16(dX32, dX16, M*K)
		lp := &tr.layers[0]
		tr.castF32ToF16(lp.w1.w, tr.dTmpW16, N*K)

		// Run both once for parity
		tr.quantF16ToI8Row(dX16, tr.dTmpXI8, tr.dTmpXSc, M, K)
		tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.w1.wI8, lp.w1.wI8Scale, dOutI8, M, N, K, 0.0)
		tr.gemmFwdF16Ptr(dX16, tr.dTmpW16, dOutF16, M, N, K, 0.0)
		_ = driver.StreamSynchronize(tr.stream)

		gotI8 := make([]uint16, M*N)
		gotF16 := make([]uint16, M*N)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&gotI8[0]), dOutI8, uint64(M*N)*2)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&gotF16[0]), dOutF16, uint64(M*N)*2)

		var dot, n1, n2 float64
		for i := 0; i < M*N; i += 7 {
			a := float64(fp16BitsToF32(gotI8[i]))
			b := float64(fp16BitsToF32(gotF16[i]))
			dot += a * b
			n1 += a * a
			n2 += b * b
		}
		cos := dot / (math.Sqrt(n1*n2) + 1e-12)

		// Also verify mode=4 (beta=1.0 residual accumulate) parity!
		tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.w1.wI8, lp.w1.wI8Scale, dOutI8, M, N, K, 1.0)
		_ = driver.StreamSynchronize(tr.stream)
		gotI8Add := make([]uint16, M*N)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&gotI8Add[0]), dOutI8, uint64(M*N)*2)
		var maxAddErr float64
		worstI := -1
		var worstA, worstC float64
		for i := 0; i < 4096; i++ {
			a := float64(fp16BitsToF32(gotI8[i]))
			c := float64(fp16BitsToF32(gotI8Add[i]))
			if e := math.Abs(a*2.0 - c); e > maxAddErr {
				maxAddErr = e
				worstI = i
				worstA = a
				worstC = c
			}
		}
		if maxAddErr > 0.05 {
			t.Logf("  [debug mode4] worstI=%d a=%.5f got=%.5f want=%.5f", worstI, worstA, worstC, worstA*2.0)
		}

		// Time 30 iters of FP16 256x128 vs INT8 128x128 (pure GEMM and quant+GEMM)
		iters := 30
		for i := 0; i < 5; i++ {
			tr.gemmFwdF16Ptr(dX16, tr.dTmpW16, dOutF16, M, N, K, 0.0)
		}
		_ = driver.StreamSynchronize(tr.stream)
		t0 := time.Now()
		for i := 0; i < iters; i++ {
			tr.gemmFwdF16Ptr(dX16, tr.dTmpW16, dOutF16, M, N, K, 0.0)
		}
		_ = driver.StreamSynchronize(tr.stream)
		fp16Ms := float64(time.Since(t0).Microseconds()) / 1000.0 / float64(iters)

		for i := 0; i < 5; i++ {
			tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.w1.wI8, lp.w1.wI8Scale, dOutI8, M, N, K, 0.0)
		}
		_ = driver.StreamSynchronize(tr.stream)
		t1 := time.Now()
		for i := 0; i < iters; i++ {
			tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.w1.wI8, lp.w1.wI8Scale, dOutI8, M, N, K, 0.0)
		}
		_ = driver.StreamSynchronize(tr.stream)
		i8PureMs := float64(time.Since(t1).Microseconds()) / 1000.0 / float64(iters)

		t2 := time.Now()
		for i := 0; i < iters; i++ {
			tr.quantF16ToI8Row(dX16, tr.dTmpXI8, tr.dTmpXSc, M, K)
			tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.w1.wI8, lp.w1.wI8Scale, dOutI8, M, N, K, 0.0)
		}
		_ = driver.StreamSynchronize(tr.stream)
		i8QuantMs := float64(time.Since(t2).Microseconds()) / 1000.0 / float64(iters)

		flops := 2.0 * float64(M) * float64(N) * float64(K)
		t.Logf("[Jetfire INT8 GEMM %dx%dx%d] cos=%.6f mode4MaxErr=%.5f | FP16 256x128: %.3f ms (%.1f TF) | INT8 pure: %.3f ms (%.1f TOPS, %.2fx) | INT8+quant: %.3f ms (%.1f TOPS, %.2fx)",
			M, N, K, cos, maxAddErr,
			fp16Ms, flops/(fp16Ms*1e9),
			i8PureMs, flops/(i8PureMs*1e9), fp16Ms/i8PureMs,
			i8QuantMs, flops/(i8QuantMs*1e9), fp16Ms/i8QuantMs)
		if cos < 0.995 {
			t.Fatalf("INT8 GEMM cosine similarity too low: %.6f", cos)
		}
		if maxAddErr > 0.05 {
			t.Fatalf("INT8 GEMM mode=4 residual add error too high: %.5f", maxAddErr)
		}
	})

	// =========================================================================
	// 3. Papers 1-4 Real From-Scratch Convergence Comparison (140 Steps!)
	// =========================================================================
	t.Run("Convergence_Comparison", func(t *testing.T) {
		const (
			B     = 4
			T     = 128
			V     = 512
			steps = 140
		)
		// Structured repeatable corpus with rich local + long-range patterns
		corpus := make([]int, 2048)
		for i := range corpus {
			corpus[i] = (i*7 + (i/13)*19 + (i%5)*31 + (i/32)*3) % V
		}

		type variant struct {
			name           string
			optimizer      string
			muonSteps      int
			useINT8TC      bool
			masterlessFP16 bool
			lr             float32
		}
		variants := []variant{
			{"v5 AdamW (FP32)", TrainOptAdamW, 0, false, false, 3e-3},
			{"v6 COAT 8-bit AdamW", TrainOptAdamW8Bit, 0, false, false, 3e-3},
			{"v6 COAT 8-bit + SR-FP16", TrainOptAdamW8Bit, 0, false, true, 3e-3},
			{"v6 Adam-mini", TrainOptAdamMini, 0, false, false, 1.5e-3},
			{"v6 Muon (NS-5)", TrainOptMuon, 5, false, false, 3e-3},
			{"v6.5 Muon (PE-3)", TrainOptMuon, 3, false, false, 3e-3},
			{"v6.5 SMuon 8b (PE-3)", TrainOptMuon8Bit, 3, false, false, 3e-3},
			{"v6.5 SMuon 8b+SR16", TrainOptMuon8Bit, 3, false, true, 3e-3},
			{"v6.5 SMuon 8b+INT8", TrainOptMuon8Bit, 3, true, false, 3e-3},
			{"v6 Jetfire INT8 TC", TrainOptAdamW, 0, true, false, 3e-3},
		}

		t.Logf("\n%-26s | %7s | %7s | %7s | %7s | %8s | %9s | %8s | %7s",
			"Variant", "Step1", "Step40", "Step80", "Step140", "Step<1.0", "Time<1(ms)", "VRAM_MiB", "ms/step")
		t.Logf("---------------------------+---------+---------+---------+---------+----------+-----------+----------+--------")

		for _, v := range variants {
			cfg := DefaultTrainConfig()
			cfg.VocabSize = V
			cfg.Dim = 256
			cfg.HiddenDim = 768
			cfg.NLayers = 4
			cfg.NHeads = 4
			cfg.NKVHeads = 2
			cfg.HeadDim = 64
			cfg.BatchSize = B
			cfg.MaxSeqLen = T
			cfg.MaxSteps = steps
			cfg.WarmupSteps = 10
			cfg.LR = v.lr
			cfg.MinLR = v.lr * 0.1
			cfg.Optimizer = v.optimizer
			cfg.MuonSteps = v.muonSteps
			cfg.UseTensorCores = true
			cfg.UseINT8TC = v.useINT8TC
			cfg.MasterlessFP16 = v.masterlessFP16
			cfg.Seed = 42

			tr, err := NewTrainer(cfg)
			if err != nil {
				t.Fatalf("%s: NewTrainer: %v", v.name, err)
			}
			var l1, l40, l80, l140 float32
			stepUnder1 := -1
			var stepTimeSum time.Duration
			var stepTimeCnt int
			tPrev := time.Now()
			err = tr.TrainOnTokenStream(corpus, func(s TrainStepStats) {
				dt := time.Since(tPrev)
				tPrev = time.Now()
				if s.Step > 10 {
					stepTimeSum += dt
					stepTimeCnt++
				}
				if stepUnder1 < 0 && s.Loss < 1.0 {
					stepUnder1 = s.Step
				}
				switch s.Step {
				case 1:
					l1 = s.Loss
				case 40:
					l40 = s.Loss
				case 80:
					l80 = s.Loss
				case steps:
					l140 = s.Loss
				}
			})
			if err != nil {
				tr.Close()
				t.Fatalf("%s: train failed: %v", v.name, err)
			}

			// Verify SaveGGUF works even for Masterless SR-FP16 (both COAT and Super-Muon)!
			if v.masterlessFP16 {
				tmpGGUF := filepath.Join(t.TempDir(), "masterless.gguf")
				if err := tr.SaveGGUF(tmpGGUF, nil, true); err != nil {
					tr.Close()
					t.Fatalf("%s Masterless SaveGGUF failed: %v", v.name, err)
				}
				gf, err := gguf.Open(tmpGGUF)
				if err != nil {
					tr.Close()
					t.Fatalf("%s Masterless gguf.Open failed: %v", v.name, err)
				}
				gf.Close()
				_ = os.Remove(tmpGGUF)
			}

			vramMiB := float64(tr.TotalVRAM) / (1 << 20)
			avgMs := float64(stepTimeSum.Microseconds()) / 1000.0 / float64(max(stepTimeCnt, 1))
			timeTo1 := float64(stepUnder1) * avgMs
			tr.Close()

			t.Logf("%-26s | %7.4f | %7.4f | %7.4f | %7.4f | %8d | %9.1f | %8.1f | %7.2f",
				v.name, l1, l40, l80, l140, stepUnder1, timeTo1, vramMiB, avgMs)
			if math.IsNaN(float64(l140)) || math.IsInf(float64(l140), 0) {
				t.Errorf("%s produced NaN/Inf loss", v.name)
			}
			if l140 > 0.60 {
				t.Errorf("%s failed to converge cleanly: step1=%.4f step140=%.4f", v.name, l1, l140)
			}
		}
	})

	// =========================================================================
	// 4. Full 3-Workload Production Speed & VRAM Benchmark (T4 / L4 / A100)
	// =========================================================================
	t.Run("Production_3Workload_Bench", func(t *testing.T) {
		type workload struct {
			name            string
			dim, hidden     int
			layers, heads   int
			kvHeads, vocab  int
			B, T            int
		}
		workloads := []workload{
			{"42M Standard (B=8,T=512)", 768, 2048, 6, 12, 4, 8192, 8, 512},
			{"42M Long-Seq (B=4,T=1024)", 768, 2048, 6, 12, 4, 8192, 4, 1024},
			{"81.81M Wider (B=4,T=512)", 768, 2048, 12, 12, 4, 8192, 4, 512},
		}
		type mode struct {
			name           string
			optimizer      string
			muonSteps      int
			useINT8TC      bool
			masterlessFP16 bool
		}
		modes := []mode{
			{"v5 AdamW (FP32)", TrainOptAdamW, 0, false, false},
			{"v6 COAT 8-bit", TrainOptAdamW8Bit, 0, false, false},
			{"v6 COAT 8b + SR16", TrainOptAdamW8Bit, 0, false, true},
			{"v6 Adam-mini", TrainOptAdamMini, 0, false, false},
			{"v6 Muon (NS-5)", TrainOptMuon, 5, false, false},
			{"v6.5 Muon (PE-3)", TrainOptMuon, 3, false, false},
			{"v6.5 SMuon 8b", TrainOptMuon8Bit, 3, false, false},
			{"v6.5 SMuon 8b+SR16", TrainOptMuon8Bit, 3, false, true},
			{"v6.5 SMuon 8b+INT8", TrainOptMuon8Bit, 3, true, false},
			{"v6 INT8 + COAT 8b", TrainOptAdamW8Bit, 0, true, false},
		}

		for _, wl := range workloads {
			t.Logf("\n=== %s ===", wl.name)
			t.Logf("%-20s | %9s | %10s | %10s | %10s", "Mode", "ms/step", "tok/s", "Alloc_MiB", "Loss")
			t.Logf("---------------------+-----------+------------+------------+-----------")

			M := wl.B * wl.T
			toks := make([]uint32, M)
			tgts := make([]int32, M)
			for i := 0; i < M; i++ {
				toks[i] = uint32((i*31 + 7) % wl.vocab)
				tgts[i] = int32((i*31 + 38) % wl.vocab)
			}

			for _, md := range modes {
				cfg := DefaultTrainConfig()
				cfg.VocabSize = wl.vocab
				cfg.Dim = wl.dim
				cfg.HiddenDim = wl.hidden
				cfg.NLayers = wl.layers
				cfg.NHeads = wl.heads
				cfg.NKVHeads = wl.kvHeads
				cfg.HeadDim = 64
				cfg.BatchSize = wl.B
				cfg.MaxSeqLen = wl.T
				cfg.MaxSteps = 100
				cfg.Optimizer = md.optimizer
				cfg.MuonSteps = md.muonSteps
				cfg.UseTensorCores = true
				cfg.UseINT8TC = md.useINT8TC
				cfg.MasterlessFP16 = md.masterlessFP16

				tr, err := NewTrainer(cfg)
				if err != nil {
					t.Fatalf("%s / %s: NewTrainer: %v", wl.name, md.name, err)
				}

				// Warmup 3 steps (graph capture + JIT + clocks)
				var lastLoss float32
				for w := 0; w < 3; w++ {
					tr.ZeroGrad()
					lastLoss, err = tr.ForwardBackward(toks, tgts, wl.B, wl.T, 1.0)
					if err != nil {
						tr.Close()
						t.Fatalf("%s / %s warmup FB: %v", wl.name, md.name, err)
					}
					if _, _, err := tr.Step(); err != nil {
						tr.Close()
						t.Fatalf("%s / %s warmup Step: %v", wl.name, md.name, err)
					}
				}

				const benchSteps = 10
				tStart := time.Now()
				for s := 0; s < benchSteps; s++ {
					tr.ZeroGrad()
					lastLoss, err = tr.ForwardBackward(toks, tgts, wl.B, wl.T, 1.0)
					if err != nil {
						tr.Close()
						t.Fatalf("%s / %s FB: %v", wl.name, md.name, err)
					}
					if _, _, err := tr.Step(); err != nil {
						tr.Close()
						t.Fatalf("%s / %s Step: %v", wl.name, md.name, err)
					}
				}
				dt := time.Since(tStart)
				ms := float64(dt.Microseconds()) / 1000.0 / float64(benchSteps)
				tps := float64(M) / (ms / 1000.0)
				vramMiB := float64(tr.TotalVRAM) / (1 << 20)
				tr.Close()

				t.Logf("%-20s | %9.2f | %10.0f | %10.1f | %10.4f", md.name, ms, tps, vramMiB, lastLoss)
				if math.IsNaN(float64(lastLoss)) || math.IsInf(float64(lastLoss), 0) {
					t.Fatalf("%s / %s produced NaN/Inf loss", wl.name, md.name)
				}
			}
		}
	})

	// =========================================================================
	// 5. Real Wall-Clock Time-to-Target-Loss Race on 81.81M (B=4, T=512)
	// =========================================================================
	t.Run("WallClock_TimeToLoss_82M", func(t *testing.T) {
		const (
			B          = 4
			T          = 512
			V          = 8192
			maxSteps   = 45
			targetLoss = float32(2.0)
		)
		M := B * T
		// Multi-pattern structured token stream (deterministic, same across all racers)
		toks := make([]uint32, M)
		tgts := make([]int32, M)
		for i := 0; i < M; i++ {
			toks[i] = uint32((i*37 + (i/17)*113 + (i%11)*251) % V)
			tgts[i] = int32((i*37 + (i/17)*113 + (i%11)*251 + 79) % V)
		}

		type racer struct {
			name           string
			optimizer      string
			muonSteps      int
			useINT8TC      bool
			masterlessFP16 bool
		}
		racers := []racer{
			{"v5 AdamW (FP32)", TrainOptAdamW, 0, false, false},
			{"v6 COAT 8b + SR16", TrainOptAdamW8Bit, 0, false, true},
			{"v6.5 SMuon 8b+SR16", TrainOptMuon8Bit, 3, false, true},
			{"v6.5 SMuon 8b+INT8", TrainOptMuon8Bit, 3, true, false},
		}

		t.Logf("\n=== 81.81M Wall-Clock Race to Loss < %.1f (B=%d, T=%d, V=%d) ===", targetLoss, B, T, V)
		t.Logf("%-20s | %10s | %10s | %9s | %10s | %9s", "Racer", "Steps<2.0", "Time<2(s)", "ms/step", "Alloc_MiB", "EndLoss")
		t.Logf("---------------------+------------+------------+-----------+------------+----------")

		for _, r := range racers {
			cfg := DefaultTrainConfig()
			cfg.VocabSize = V
			cfg.Dim = 768
			cfg.HiddenDim = 2048
			cfg.NLayers = 12
			cfg.NHeads = 12
			cfg.NKVHeads = 4
			cfg.HeadDim = 64
			cfg.BatchSize = B
			cfg.MaxSeqLen = T
			cfg.MaxSteps = 100
			cfg.WarmupSteps = 5
			cfg.LR = 1e-3
			cfg.MinLR = 1e-4
			cfg.Optimizer = r.optimizer
			cfg.MuonSteps = r.muonSteps
			cfg.UseTensorCores = true
			cfg.UseINT8TC = r.useINT8TC
			cfg.MasterlessFP16 = r.masterlessFP16
			cfg.Seed = 42

			tr, err := NewTrainer(cfg)
			if err != nil {
				t.Fatalf("%s: NewTrainer: %v", r.name, err)
			}
			vramMiB := float64(tr.TotalVRAM) / (1 << 20)

			var hitStep int = -1
			var hitSec float64
			var lastLoss float32
			var steadySum time.Duration
			var steadyCnt int
			tStart := time.Now()
			for s := 1; s <= maxSteps; s++ {
				tS := time.Now()
				tr.ZeroGrad()
				lastLoss, err = tr.ForwardBackward(toks, tgts, B, T, 1.0)
				if err != nil {
					tr.Close()
					t.Fatalf("%s step %d FB: %v", r.name, s, err)
				}
				if _, _, err := tr.Step(); err != nil {
					tr.Close()
					t.Fatalf("%s step %d Step: %v", r.name, s, err)
				}
				dt := time.Since(tS)
				if s > 2 {
					steadySum += dt
					steadyCnt++
				}
				if hitStep < 0 && lastLoss < targetLoss {
					hitStep = s
					hitSec = time.Since(tStart).Seconds()
					break
				}
			}
			avgMs := float64(steadySum.Microseconds()) / 1000.0 / float64(max(steadyCnt, 1))
			if hitStep < 0 {
				hitSec = time.Since(tStart).Seconds()
			}
			tr.Close()
			t.Logf("%-20s | %10d | %10.2f | %9.2f | %10.1f | %9.4f", r.name, hitStep, hitSec, avgMs, vramMiB, lastLoss)
		}
	})

	// =========================================================================
	// 6. Live GPU Auto-VRAM Fallback & Estimator Accuracy Verification
	// =========================================================================
	t.Run("AutoVRAM_LiveFallback", func(t *testing.T) {
		cfg := DefaultTrainConfig()
		cfg.VocabSize = 8192
		cfg.Dim = 768
		cfg.HiddenDim = 2048
		cfg.NLayers = 12
		cfg.NHeads = 12
		cfg.NKVHeads = 4
		cfg.HeadDim = 64
		cfg.BatchSize = 4
		cfg.MaxSeqLen = 512
		// Default is muon8bit+int8-tc (~1,201 MiB); constrain budget to 1,050 MiB -> must transparently switch to muon8bit+masterless-fp16 (~984 MiB)!
		cfg.VRAMBudgetBytes = 1050 << 20

		tr, err := NewTrainer(cfg)
		if err != nil {
			t.Fatalf("NewTrainer(auto-vram): %v", err)
		}
		defer tr.Close()

		est := EstimateTrainVRAM(tr.Cfg)
		errPct := math.Abs(float64(est)-float64(tr.TotalVRAM)) / float64(tr.TotalVRAM) * 100.0
		t.Logf("[Auto-VRAM Live] switched=%v note=%q | est=%.1f MiB actual=%.1f MiB (err=%.2f%%)",
			tr.VRAMAutoSwitched, tr.VRAMAutoNote, float64(est)/(1<<20), float64(tr.TotalVRAM)/(1<<20), errPct)
		if !tr.VRAMAutoSwitched || !tr.Cfg.MasterlessFP16 || tr.Cfg.UseINT8TC {
			t.Fatalf("expected auto-vram switch to masterless-fp16, got switched=%v opt=%s sr16=%v int8=%v",
				tr.VRAMAutoSwitched, tr.Cfg.Optimizer, tr.Cfg.MasterlessFP16, tr.Cfg.UseINT8TC)
		}
		if tr.TotalVRAM > cfg.VRAMBudgetBytes {
			t.Fatalf("actual VRAM %.1f MiB exceeded budget %.1f MiB after fallback",
				float64(tr.TotalVRAM)/(1<<20), float64(cfg.VRAMBudgetBytes)/(1<<20))
		}
		if errPct > 2.0 {
			t.Fatalf("EstimateTrainVRAM error too high: %.2f%% (est=%d actual=%d)", errPct, est, tr.TotalVRAM)
		}
		if !strings.Contains(tr.VRAMAutoNote, "auto-switched") {
			t.Fatalf("expected clear auto-vram note, got %q", tr.VRAMAutoNote)
		}
	})
}

// TestTrainAutoVRAMFallback verifies the deterministic auto-VRAM fallback ladder on CPU (no GPU needed).
func TestTrainAutoVRAMFallback(t *testing.T) {
	base := DefaultTrainConfig()
	base.VocabSize = 8192
	base.Dim = 768
	base.HiddenDim = 2048
	base.NLayers = 12
	base.NHeads = 12
	base.NKVHeads = 4
	base.HeadDim = 64
	base.BatchSize = 4
	base.MaxSeqLen = 512

	// 1. Default speed preset (muon8bit + int8-tc) fits comfortably on 15 GiB -> NO switch
	cfg1 := base
	sw, note := applyAutoVRAMFallback(&cfg1, 14<<30, 12<<30)
	if sw || note != "" {
		t.Fatalf("expected no switch on 12 GiB budget, got sw=%v note=%q", sw, note)
	}
	if cfg1.Optimizer != TrainOptMuon8Bit || !cfg1.UseINT8TC || cfg1.MasterlessFP16 {
		t.Fatalf("default speed preset unexpected: opt=%s int8=%v sr16=%v", cfg1.Optimizer, cfg1.UseINT8TC, cfg1.MasterlessFP16)
	}

	// 2. Tight 1,050 MiB budget on default muon8bit+int8-tc (~1,201 MiB) -> auto-switches to muon8bit+masterless-fp16 (~984 MiB)
	cfg2 := base
	sw, note = applyAutoVRAMFallback(&cfg2, 1200<<20, 1050<<20)
	if !sw || !cfg2.MasterlessFP16 || cfg2.UseINT8TC || cfg2.Optimizer != TrainOptMuon8Bit {
		t.Fatalf("expected muon8bit+masterless-fp16, got sw=%v opt=%s int8=%v sr16=%v note=%q",
			sw, cfg2.Optimizer, cfg2.UseINT8TC, cfg2.MasterlessFP16, note)
	}
	if EstimateTrainVRAM(cfg2) > (1050 << 20) {
		t.Fatalf("expected fallback estimate <= 1050 MiB, got %.1f MiB", float64(EstimateTrainVRAM(cfg2))/(1<<20))
	}

	// 3. Explicit adamw (~1,774 MiB) on 1,400 MiB budget -> Stage 1 switches adamw -> adamw8bit (~1,311 MiB) WITHOUT masterless!
	cfg3 := base
	cfg3.Optimizer = TrainOptAdamW
	cfg3.UseINT8TC = false
	sw, note = applyAutoVRAMFallback(&cfg3, 1600<<20, 1400<<20)
	if !sw || cfg3.Optimizer != TrainOptAdamW8Bit || cfg3.MasterlessFP16 {
		t.Fatalf("expected stage-1 adamw->adamw8bit, got sw=%v opt=%s sr16=%v note=%q",
			sw, cfg3.Optimizer, cfg3.MasterlessFP16, note)
	}

	// 4. DisableAutoVRAM=true must NEVER switch
	cfg4 := base
	cfg4.DisableAutoVRAM = true
	sw, note = applyAutoVRAMFallback(&cfg4, 1000<<20, 900<<20)
	if sw || note != "" || cfg4.MasterlessFP16 {
		t.Fatalf("DisableAutoVRAM=true should not switch, got sw=%v note=%q", sw, note)
	}
}
