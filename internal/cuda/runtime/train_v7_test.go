package runtime

import (
	"math"
	"math/rand"
	goruntime "runtime"
	"testing"
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
)

func TestCUDATrainV7ArchSuite(t *testing.T) {
	if !driver.Available() {
		t.Skip("CUDA driver not available")
	}

	makeCfg := func() TrainConfig {
		cfg := DefaultTrainConfig()
		cfg.VocabSize = 256
		cfg.Dim = 128
		cfg.HiddenDim = 256
		cfg.NLayers = 3
		cfg.NHeads = 2
		cfg.NKVHeads = 2
		cfg.HeadDim = 64
		cfg.BatchSize = 2
		cfg.MaxSeqLen = 128
		cfg.Seed = 2026
		cfg.UseTensorCores = true
		cfg.UseINT8TC = false // exact FP16 TC for finite-difference verification
		cfg.Optimizer = TrainOptAdamW
		cfg.LR = 3e-3
		cfg.MinLR = 3e-4
		cfg.WarmupSteps = 5
		cfg.MaxSteps = 40
		return cfg
	}

	// Helper: central finite-difference check on a single scalar weight inside param p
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
		if math.IsNaN(float64(analGrad)) || (absDiff > 2e-3 && relErr > tol) {
			t.Fatalf("gradient mismatch on %s[%d]: anal=%+.6f num=%+.6f relErr=%.2f%%", p.name, idx, analGrad, numGrad, relErr*100)
		}
	}

	// Deterministic batch
	rng := rand.New(rand.NewSource(42))
	toks := make([]uint32, 2*128)
	tgts := make([]int32, 2*128)
	for i := range toks {
		toks[i] = uint32(rng.Intn(256))
		tgts[i] = int32(rng.Intn(256))
	}

	// 1. Exact VRAM Estimate + Finite-Difference Gradients with ALL 6 v7 Features Enabled!
	t.Run("AllV7_VRAM_And_Gradients", func(t *testing.T) {
		cfg := makeCfg()
		cfg.UseReLUSq = true
		cfg.UseQKNorm = true
		cfg.UseValueResid = true
		cfg.UseCanonConv = true
		cfg.UseAttnGate = true
		cfg.SlidingWindow = 64
		cfg.GlobalAttnEvery = 2

		est := EstimateTrainVRAM(cfg)
		tr, err := NewTrainer(cfg)
		if err != nil {
			t.Fatalf("NewTrainer(all v7): %v", err)
		}
		defer tr.Close()

		if est != tr.TotalVRAM {
			t.Fatalf("EstimateTrainVRAM=%d != TotalVRAM=%d (diff=%d)", est, tr.TotalVRAM, int64(est)-int64(tr.TotalVRAM))
		}
		t.Logf("[v7 All-6 VRAM] Exact match: %.2f MiB (%d bytes, 0.00%% error)", float64(tr.TotalVRAM)/(1<<20), tr.TotalVRAM)

		// Take 2 small steps first so canonW / attnGateW / vResAlpha move off 0.0 and carry non-zero gradients!
		for s := 0; s < 3; s++ {
			tr.ZeroGrad()
			l, err := tr.ForwardBackward(toks, tgts, cfg.BatchSize, cfg.MaxSeqLen, 1.0)
			if err != nil {
				t.Fatalf("warmup step %d: %v", s, err)
			}
			_, _, err = tr.Step()
			if err != nil {
				t.Fatalf("Step %d: %v", s, err)
			}
			t.Logf("  warmup step %d loss=%.4f", s+1, l)
		}

		// Verify exact gradients through every single new v7 module!
		checkGrad(t, tr, toks, tgts, tr.layers[0].canonW, 5, 2e-2, 0.08)          // Canon-A Conv1d tap 0
		checkGrad(t, tr, toks, tgts, tr.layers[0].canonW, cfg.Dim+5, 2e-2, 0.08)  // Canon-A Conv1d tap 1
		checkGrad(t, tr, toks, tgts, tr.layers[1].vResAlpha, 0, 2e-2, 0.08)       // Value Residual alpha
		checkGrad(t, tr, toks, tgts, tr.layers[0].wv, 7, 2e-2, 0.08)              // Layer-0 wv (receives dV0!)
		checkGrad(t, tr, toks, tgts, tr.layers[0].attnGateB, 0, 2e-2, 0.08)       // G1 AttnGate bias
		checkGrad(t, tr, toks, tgts, tr.layers[0].attnGateW, 3, 2e-2, 0.08)       // G1 AttnGate weight
		checkGrad(t, tr, toks, tgts, tr.layers[0].wq, 11, 2e-2, 0.08)             // QK-Norm + SWA FA2 (W=64)
		checkGrad(t, tr, toks, tgts, tr.layers[1].wq, 11, 2e-2, 0.08)             // QK-Norm + Global FA2
		checkGrad(t, tr, toks, tgts, tr.layers[0].w3, 9, 2e-2, 0.08)              // ReLU² FFN up
		checkGrad(t, tr, toks, tgts, tr.layers[0].w2, 9, 2e-2, 0.08)              // ReLU² FFN down
	})

	// 2. Full Super-Muon + INT8 TC Convergence Smoke Test with ALL v7 Features!
	t.Run("AllV7_Muon8Bit_INT8TC_Converges", func(t *testing.T) {
		cfg := makeCfg()
		cfg.UseReLUSq = true
		cfg.UseQKNorm = true
		cfg.UseValueResid = true
		cfg.UseCanonConv = true
		cfg.UseAttnGate = true
		cfg.SlidingWindow = 64
		cfg.GlobalAttnEvery = 2
		cfg.Optimizer = TrainOptMuon8Bit
		cfg.UseINT8TC = true
		cfg.LR = 3e-3

		tr, err := NewTrainer(cfg)
		if err != nil {
			t.Fatalf("NewTrainer(v7+muon8bit+int8): %v", err)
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
		t.Logf("[v7 All-6 + Super-Muon + INT8 TC] 30 steps: loss %.4f -> %.4f (drop %.4f)", l0, lEnd, l0-lEnd)
		if lEnd >= l0-0.5 {
			t.Fatalf("expected strong convergence drop, got %.4f -> %.4f", l0, lEnd)
		}
	})
}

func f32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}
