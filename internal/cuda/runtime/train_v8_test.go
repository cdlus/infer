package runtime

import (
	"math"
	"math/rand"
	goruntime "runtime"
	"testing"
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
)

func TestCUDATrainV8ArchSuite(t *testing.T) {
	if !driver.Available() {
		t.Skip("CUDA driver not available")
	}

	makeCfg := func() TrainConfig {
		cfg := DefaultTrainConfig()
		cfg.VocabSize = 256
		cfg.Dim = 128
		cfg.HiddenDim = 256
		cfg.NLayers = 4 // even layers for CLA pairs (0,1), (2,3) & U-Net skip 1->3!
		cfg.NHeads = 2
		cfg.NKVHeads = 1 // MQA 2:1!
		cfg.HeadDim = 64
		cfg.BatchSize = 2
		cfg.MaxSeqLen = 128
		cfg.Seed = 2027
		cfg.UseTensorCores = true
		cfg.UseINT8TC = false
		cfg.Optimizer = TrainOptAdamW
		cfg.LR = 3e-3
		cfg.MinLR = 3e-4
		cfg.WarmupSteps = 5
		cfg.MaxSteps = 40
		// Enable ALL v7 + ALL v8 features simultaneously!
		cfg.UseReLUSq = true
		cfg.UseQKNorm = true
		cfg.UseValueResid = true
		cfg.UseCanonConv = true
		cfg.UseAttnGate = true
		cfg.AttnGateInitBias = 0.5
		cfg.SlidingWindow = 64
		cfg.GlobalAttnEvery = 2
		cfg.UseCanonC = true
		cfg.UseX0Resid = true
		cfg.UseUNetSkip = true
		cfg.UseKVShare = true
		cfg.BigramHashBuckets = 512
		cfg.BigramHashDim = 64
		return cfg
	}

	checkGrad := func(t *testing.T, tr *Trainer, toks []uint32, tgts []int32, p *trainParam, idx int, eps float32, tol float64) {
		t.Helper()
		B, T := tr.Cfg.BatchSize, tr.Cfg.MaxSeqLen
		tr.ZeroGrad()
		_, err := tr.ForwardBackward(toks, tgts, B, T, 1.0)
		if err != nil {
			t.Fatalf("ForwardBackward(%s): %v", p.name, err)
		}
		var analGrad float32
		goruntime.LockOSThread()
		_ = driver.SetCurrentContext(tr.ctx)
		_ = driver.StreamSynchronize(tr.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&analGrad), p.g+driver.DevicePtr(uint64(idx)*4), 4)
		analGrad /= tr.fp16GradScale

		var origW float32
		_ = driver.MemcpyDtoH(unsafe.Pointer(&origW), p.w+driver.DevicePtr(uint64(idx)*4), 4)
		setW := func(v float32) {
			_ = driver.SetCurrentContext(tr.ctx)
			_ = driver.MemcpyHtoD(p.w+driver.DevicePtr(uint64(idx)*4), unsafe.Pointer(&v), 4)
			if p.w16 != 0 {
				h := f32ToF16Bits(v)
				_ = driver.MemcpyHtoD(p.w16+driver.DevicePtr(uint64(idx)*2), unsafe.Pointer(&h), 2)
			}
		}
		setW(origW + eps)
		goruntime.UnlockOSThread()
		lossPlus, err := tr.ForwardLoss(toks, tgts, B, T)
		if err != nil {
			t.Fatalf("ForwardLoss+ (%s): %v", p.name, err)
		}
		goruntime.LockOSThread()
		setW(origW - eps)
		goruntime.UnlockOSThread()
		lossMinus, err := tr.ForwardLoss(toks, tgts, B, T)
		if err != nil {
			t.Fatalf("ForwardLoss- (%s): %v", p.name, err)
		}
		goruntime.LockOSThread()
		setW(origW)
		goruntime.UnlockOSThread()

		numGrad := (lossPlus - lossMinus) / (2.0 * eps)
		absDiff := math.Abs(float64(analGrad - numGrad))
		denom := math.Max(1e-4, math.Max(math.Abs(float64(analGrad)), math.Abs(float64(numGrad))))
		relErr := absDiff / denom
		t.Logf("  grad[%s][%d]: anal=%+.6f num=%+.6f absDiff=%.6f relErr=%.2f%%", p.name, idx, analGrad, numGrad, absDiff, relErr*100)
		if math.IsNaN(float64(analGrad)) || (absDiff > 2.5e-3 && relErr > tol) {
			t.Fatalf("gradient mismatch on %s[%d]: anal=%+.6f num=%+.6f relErr=%.2f%%", p.name, idx, analGrad, numGrad, relErr*100)
		}
	}

	rng := rand.New(rand.NewSource(99))
	toks := make([]uint32, 2*128)
	tgts := make([]int32, 2*128)
	for i := range toks {
		toks[i] = uint32(rng.Intn(256))
		tgts[i] = int32(rng.Intn(256))
	}

	t.Run("AllV8_VRAM_And_Gradients", func(t *testing.T) {
		cfg := makeCfg()
		est := EstimateTrainVRAM(cfg)
		tr, err := NewTrainer(cfg)
		if err != nil {
			t.Fatalf("NewTrainer(all v8): %v", err)
		}
		defer tr.Close()

		if est != tr.TotalVRAM {
			t.Fatalf("EstimateTrainVRAM=%d != TotalVRAM=%d (diff=%d)", est, tr.TotalVRAM, int64(est)-int64(tr.TotalVRAM))
		}
		t.Logf("[v8 All-11 VRAM] Exact match: %.2f MiB (%d bytes, 0.00%% error)", float64(tr.TotalVRAM)/(1<<20), tr.TotalVRAM)

		for s := 0; s < 4; s++ {
			tr.ZeroGrad()
			l, err := tr.ForwardBackward(toks, tgts, cfg.BatchSize, cfg.MaxSeqLen, 1.0)
			if err != nil {
				t.Fatalf("warmup step %d: %v", s, err)
			}
			if _, _, err := tr.Step(); err != nil {
				t.Fatalf("Step %d: %v", s, err)
			}
			t.Logf("  warmup step %d loss=%.4f", s+1, l)
		}

		// Verify exact gradients through EVERY new v8 module!
		checkGrad(t, tr, toks, tgts, tr.layers[0].canonCW, 5, 2e-2, 0.10)        // Canon-C pre-MLP tap 0
		checkGrad(t, tr, toks, tgts, tr.layers[0].canonCW, cfg.Dim+5, 2e-2, 0.10) // Canon-C pre-MLP tap 1
		checkGrad(t, tr, toks, tgts, tr.layers[1].x0Alpha, 0, 2e-2, 0.10)         // x0Mix lam0 (layer 1, also UNet src!)
		checkGrad(t, tr, toks, tgts, tr.layers[1].x0Alpha, 1, 2e-2, 0.10)         // x0Mix lam1
		checkGrad(t, tr, toks, tgts, tr.layers[3].uSkipGamma, 0, 2e-2, 0.10)      // U-Net skip 1->3 gamma
		checkGrad(t, tr, toks, tgts, tr.layers[0].wk, 7, 2e-2, 0.10)              // CLA shared K (L0 + L1!)
		checkGrad(t, tr, toks, tgts, tr.layers[0].wv, 7, 2e-2, 0.10)              // CLA shared V + VRes (L0+L1+L2+L3!)
		checkGrad(t, tr, toks, tgts, tr.layers[2].vResAlpha, 0, 2e-2, 0.10)       // CLA + Value Residual on L2/L3!
		// Find a bigram hash bucket actually hit by toks[1]
		h1 := ((toks[0] * 0x9e3779b1) ^ (toks[1] * 0x85ebca6b)) & 511
		checkGrad(t, tr, toks, tgts, tr.bigramEmb, int(h1)*64+3, 5e-2, 0.10) // Bigram Hash Embedding!
	})

	t.Run("AllV8_Muon8Bit_INT8TC_Converges", func(t *testing.T) {
		cfg := makeCfg()
		cfg.Optimizer = TrainOptMuon8Bit
		cfg.UseINT8TC = true
		cfg.LR = 3e-3
		tr, err := NewTrainer(cfg)
		if err != nil {
			t.Fatalf("NewTrainer(v8+muon8bit+int8): %v", err)
		}
		defer tr.Close()

		var l0, lEnd float32
		for s := 0; s < 30; s++ {
			tr.ZeroGrad()
			l, err := tr.ForwardBackward(toks, tgts, cfg.BatchSize, cfg.MaxSeqLen, 1.0)
			if err != nil {
				t.Fatalf("step %d: %v", s, err)
			}
			if math.IsNaN(float64(l)) || math.IsInf(float64(l), 0) {
				t.Fatalf("NaN/Inf loss at step %d", s)
			}
			if s == 0 {
				l0 = l
			}
			lEnd = l
			if _, _, err := tr.Step(); err != nil {
				t.Fatalf("Step %d: %v", s, err)
			}
		}
		t.Logf("[v8 All-11 + Super-Muon + INT8 TC] 30 steps: loss %.4f -> %.4f (drop %.4f)", l0, lEnd, l0-lEnd)
		if lEnd >= l0-0.5 {
			t.Fatalf("expected strong convergence drop, got %.4f -> %.4f", l0, lEnd)
		}
	})
}
