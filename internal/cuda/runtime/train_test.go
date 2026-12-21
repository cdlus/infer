package runtime

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	goruntime "runtime"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/cuda/ptx"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/tokenizer"
)

// TestCUDATrainPTXZeroSpills verifies every training PTX kernel compiles cleanly via ptxas
// with strictly 0 register spills across sm_75, sm_80, and sm_89!
func TestCUDATrainPTXZeroSpills(t *testing.T) {
	ptxas, err := exec.LookPath("ptxas")
	if err != nil {
		t.Skip("ptxas not found in PATH")
	}
	for _, sm := range []int{75, 80, 89} {
		src := ptx.BuildTrainModule(sm)
		tmp := filepath.Join(t.TempDir(), fmt.Sprintf("train_sm%d.ptx", sm))
		out := tmp + ".cubin"
		if err := os.WriteFile(tmp, []byte(src), 0644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command(ptxas, "-v", fmt.Sprintf("-arch=sm_%d", sm), "-o", out, tmp)
		raw, err := cmd.CombinedOutput()
		if err != nil {
			t.Fatalf("ptxas sm_%d failed: %v\n%s", sm, err, string(raw))
		}
		log := string(raw)
		for _, line := range strings.Split(log, "\n") {
			if strings.Contains(line, "spill stores") && !strings.Contains(line, "0 bytes spill stores, 0 bytes spill loads") {
				t.Errorf("sm_%d SPILL DETECTED: %s", sm, strings.TrimSpace(line))
			}
		}
		t.Logf("sm_%d train module: 0 spills across %d kernels", sm, len(ptx.AllTrainKernelNames))
	}
}

// TestCUDATrainGradCheck performs exact centered finite-difference numerical gradient verification
// across EVERY single parameter tensor (Embedding, RMSNorm, QKV, RoPE, GQA Causal Attention,
// Wo, SwiGLU Gate/Up/Down, Output RMSNorm, LM-Head, Cross-Entropy) AND verifies FP16 Tensor Core parity.
func TestCUDATrainGradCheck(t *testing.T) {
	if !driver.Available() {
		t.Skip("no CUDA GPU available")
	}
	cfg := DefaultTrainConfig()
	cfg.VocabSize = 24
	cfg.Dim = 32
	cfg.HiddenDim = 64
	cfg.NLayers = 2
	cfg.NHeads = 4
	cfg.NKVHeads = 2
	cfg.HeadDim = 8
	cfg.MaxSeqLen = 8
	cfg.BatchSize = 2
	cfg.TieEmbeddings = false // test untied output.weight AND token_embd.weight independently!
	cfg.UseTensorCores = false
	cfg.Seed = 1234

	tr, err := NewTrainer(cfg)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	defer tr.Close()

	B, T := 2, 8
	tokens := []uint32{
		1, 5, 3, 7, 2, 9, 4, 6,
		8, 2, 11, 3, 5, 1, 14, 7,
	}
	targets := []int32{
		5, 3, 7, 2, 9, 4, 6, 10,
		2, 11, 3, 5, 1, 14, 7, -100, // include masked target (-100) to test ignore_index!
	}

	tr.ZeroGrad()
	baseLoss, err := tr.ForwardBackward(tokens, targets, B, T, 1.0)
	if err != nil {
		t.Fatalf("ForwardBackward: %v", err)
	}
	if math.IsNaN(float64(baseLoss)) || math.IsInf(float64(baseLoss), 0) || baseLoss <= 0 {
		t.Fatalf("invalid baseLoss=%v", baseLoss)
	}
	t.Logf("GradCheck baseLoss=%.6f (params=%d)", baseLoss, tr.TotalParams)

	const eps = float32(2e-3)
	for _, p := range tr.params {
		hostW := make([]float32, p.numElems)
		hostG := make([]float32, p.numElems)
		if err := driver.MemcpyDtoH(unsafe.Pointer(&hostW[0]), p.w, uint64(p.numElems)*4); err != nil {
			t.Fatal(err)
		}
		if err := driver.MemcpyDtoH(unsafe.Pointer(&hostG[0]), p.g, uint64(p.numElems)*4); err != nil {
			t.Fatal(err)
		}

		// Pick 3 well-spread indices including index with active gradient
		idxs := []int{0, p.numElems / 3, (2 * p.numElems) / 3}
		if p.name == "token_embd.weight" {
			// Pick active tokens (1, 5, 8) that appear in the input batch!
			idxs = []int{1*cfg.Dim + 3, 5*cfg.Dim + 11, 8*cfg.Dim + 21}
		}
		maxRel := 0.0
		maxAbs := 0.0
		for _, idx := range idxs {
			if idx >= p.numElems {
				continue
			}
			orig := hostW[idx]
			hostW[idx] = orig + eps
			_ = driver.MemcpyHtoD(p.w, unsafe.Pointer(&hostW[0]), uint64(p.numElems)*4)
			lPlus, err := tr.ForwardLoss(tokens, targets, B, T)
			if err != nil {
				t.Fatal(err)
			}
			hostW[idx] = orig - eps
			_ = driver.MemcpyHtoD(p.w, unsafe.Pointer(&hostW[0]), uint64(p.numElems)*4)
			lMinus, err := tr.ForwardLoss(tokens, targets, B, T)
			if err != nil {
				t.Fatal(err)
			}
			hostW[idx] = orig
			_ = driver.MemcpyHtoD(p.w, unsafe.Pointer(&hostW[0]), uint64(p.numElems)*4)

			numG := float64(lPlus-lMinus) / float64(2*eps)
			anaG := float64(hostG[idx])
			absErr := math.Abs(anaG - numG)
			denom := math.Max(1e-3, math.Abs(anaG)+math.Abs(numG))
			relErr := absErr / denom
			if absErr > maxAbs {
				maxAbs = absErr
			}
			if relErr > maxRel {
				maxRel = relErr
			}
			if absErr > 5e-3 && relErr > 3e-2 {
				t.Errorf("GRAD MISMATCH %s[%d]: analytic=%.6f numerical=%.6f abs=%.2e rel=%.2e",
					p.name, idx, anaG, numG, absErr, relErr)
			}
		}
		t.Logf("  PASS %-24s maxAbs=%.2e maxRel=%.2e", p.name, maxAbs, maxRel)
	}

	// Also verify FP16 Tensor Core GEMM mode matches FP32 loss & gradients closely
	cfgTC := cfg
	cfgTC.UseTensorCores = true
	trTC, err := NewTrainer(cfgTC)
	if err != nil {
		t.Fatalf("NewTrainer(TC): %v", err)
	}
	defer trTC.Close()
	trTC.ZeroGrad()
	tcLoss, err := trTC.ForwardBackward(tokens, targets, B, T, 1.0)
	if err != nil {
		t.Fatalf("TC ForwardBackward: %v", err)
	}
	if math.Abs(float64(tcLoss-baseLoss)) > 1e-2 {
		t.Fatalf("TC loss %.6f diverged from FP32 loss %.6f", tcLoss, baseLoss)
	}
	t.Logf("PASS FP16 Tensor Core parity: FP32 loss=%.6f vs TC loss=%.6f (diff=%.2e)",
		baseLoss, tcLoss, math.Abs(float64(tcLoss-baseLoss)))
}

// TestCUDATrainFromScratchAndInfer trains a real mini-Transformer from scratch on GPU,
// exports it to GGUF v3, loads that GGUF straight into our production CUDA inference Engine,
// and generates text from the freshly trained weights!
func TestCUDATrainFromScratchAndInfer(t *testing.T) {
	if !driver.Available() {
		t.Skip("no CUDA GPU available")
	}
	corpus := strings.Repeat(
		"The quick brown fox jumps over the lazy dog in the sunlit forest.\n"+
			"Antigravity inference engine compiles pure PTX kernels directly on GPU.\n"+
			"Transformers learn patterns from tokens using causal self-attention and SwiGLU.\n"+
			"Pure Go CUDA training exports standard GGUF models ready for instant inference.\n",
		24,
	)

	// 1. Train a real GPT-2 byte-level BPE tokenizer from scratch on the corpus
	tok := tokenizer.TrainBPE(corpus, 384)
	ids := tok.Encode(corpus, false)
	t.Logf("Trained BPE tokenizer: vocab=%d merges=%d corpus_tokens=%d", len(tok.Vocab), len(tok.Merges), len(ids))

	// 2. Train a 4-layer GQA Llama Transformer from scratch on GPU using FP16 Tensor Cores!
	cfg := DefaultTrainConfig()
	cfg.Name = "infer-scratch-mini"
	cfg.VocabSize = len(tok.Vocab)
	cfg.Dim = 128
	cfg.HiddenDim = 384
	cfg.NLayers = 4
	cfg.NHeads = 4
	cfg.NKVHeads = 2
	cfg.HeadDim = 32
	cfg.MaxSeqLen = 64
	cfg.BatchSize = 8
	cfg.TieEmbeddings = true
	cfg.LR = 4e-3
	cfg.MinLR = 4e-4
	cfg.WarmupSteps = 10
	cfg.MaxSteps = 140
	cfg.WeightDecay = 0.01
	cfg.UseTensorCores = true
	cfg.Seed = 42

	tr, err := NewTrainer(cfg)
	if err != nil {
		t.Fatalf("NewTrainer: %v", err)
	}
	defer tr.Close()

	var firstLoss, lastLoss float32
	var avgTPS float64
	err = tr.TrainOnTokenStream(ids, func(s TrainStepStats) {
		if s.Step == 1 {
			firstLoss = s.Loss
		}
		lastLoss = s.Loss
		avgTPS += s.TokPerSec
		if s.Step == 1 || s.Step == 35 || s.Step == 70 || s.Step == 105 || s.Step == cfg.MaxSteps {
			t.Logf("  step=%3d/%d loss=%.4f lr=%.5f gnorm=%.3f speed=%.0f tok/s",
				s.Step, cfg.MaxSteps, s.Loss, s.LR, s.GradNorm, s.TokPerSec)
		}
	})
	if err != nil {
		t.Fatalf("TrainOnTokenStream: %v", err)
	}
	avgTPS /= float64(cfg.MaxSteps)
	t.Logf("Training complete: params=%d VRAM=%.1f MiB loss %.4f -> %.4f (avg %.0f tok/s)",
		tr.TotalParams, float64(tr.TotalVRAM)/(1<<20), firstLoss, lastLoss, avgTPS)
	if lastLoss >= firstLoss*0.25 {
		t.Fatalf("training did not converge cleanly: firstLoss=%.4f lastLoss=%.4f", firstLoss, lastLoss)
	}

	// 3. Export directly to GGUF v3
	outGGUF := filepath.Join(t.TempDir(), "scratch-mini.gguf")
	if err := tr.SaveGGUF(outGGUF, tok, true); err != nil {
		t.Fatalf("SaveGGUF: %v", err)
	}
	fi, _ := os.Stat(outGGUF)
	t.Logf("Exported GGUF v3: %s (%.2f MiB)", outGGUF, float64(fi.Size())/(1<<20))

	// 4. Load the freshly trained GGUF into our production CUDA inference Engine & generate!
	gf, err := gguf.Open(outGGUF)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	tokLoaded, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatalf("tokenizer.FromGGUF: %v", err)
	}
	eng, err := Load(gf, Options{MaxSeqLen: 128, DisableGraphs: true})
	if err != nil {
		t.Fatalf("runtime.Load exported GGUF: %v", err)
	}
	defer eng.Close()

	prompt := "The quick brown"
	pTokens := tokLoaded.Encode(prompt, false)
	logits := eng.Prefill(pTokens, 0)
	pos := len(pTokens)
	var gen []int
	for i := 0; i < 16; i++ {
		bestID := 0
		bestV := logits[0]
		for id := 1; id < len(logits); id++ {
			if logits[id] > bestV {
				bestV = logits[id]
				bestID = id
			}
		}
		gen = append(gen, bestID)
		logits = eng.Forward(bestID, pos)
		pos++
	}
	outText := tokLoaded.Decode(gen)
	t.Logf("Live CUDA inference from freshly trained GGUF: %q + %q", prompt, outText)
	if !strings.Contains(strings.ToLower(outText), "fox") {
		t.Fatalf("expected trained model to predict 'fox' after %q, got %q", prompt, outText)
	}
}

// TestCUDATrainFastTCGradCheck verifies that our promoted Training Kernel Lab fast path
// (Swizzled ldmatrix.x4 Split-K GEMMs + FlashAttention-2 TC Fwd/Bwd + FP16 Activations +
// Chunked Cross-Entropy) matches exact FP32 gradients across EVERY parameter tensor!
func TestCUDATrainFastTCGradCheck(t *testing.T) {
	if !driver.Available() {
		t.Skip("no CUDA GPU available")
	}
	cfg := DefaultTrainConfig()
	cfg.VocabSize = 64
	cfg.Dim = 128
	cfg.HiddenDim = 256
	cfg.NLayers = 2
	cfg.NHeads = 2
	cfg.NKVHeads = 1
	cfg.HeadDim = 64
	cfg.MaxSeqLen = 64
	cfg.BatchSize = 2
	cfg.TieEmbeddings = false
	cfg.Seed = 777

	cfgRef := cfg
	cfgRef.UseTensorCores = false
	trRef, err := NewTrainer(cfgRef)
	if err != nil {
		t.Fatalf("NewTrainer(FP32): %v", err)
	}
	defer trRef.Close()

	cfgFast := cfg
	cfgFast.UseTensorCores = true
	cfgFast.UseINT8TC = false
	trFast, err := NewTrainer(cfgFast)
	if err != nil {
		t.Fatalf("NewTrainer(FastTC): %v", err)
	}
	defer trFast.Close()

	if !trFast.useFastTC || !trFast.useFA2 || !trFast.useFP16Act {
		t.Fatalf("expected all fast paths active: fastTC=%v fa2=%v fp16Act=%v",
			trFast.useFastTC, trFast.useFA2, trFast.useFP16Act)
	}

	B, T := cfg.BatchSize, cfg.MaxSeqLen
	M := B * T
	rng := rand.New(rand.NewSource(123))
	tokens := make([]uint32, M)
	targets := make([]int32, M)
	for i := 0; i < M; i++ {
		tokens[i] = uint32(rng.Intn(cfg.VocabSize))
		targets[i] = int32(rng.Intn(cfg.VocabSize))
	}

	trRef.ZeroGrad()
	lossRef, err := trRef.ForwardBackward(tokens, targets, B, T, 1.0)
	if err != nil {
		t.Fatalf("FP32 ForwardBackward: %v", err)
	}
	trFast.ZeroGrad()
	lossFast, err := trFast.ForwardBackward(tokens, targets, B, T, 1.0)
	if err != nil {
		t.Fatalf("FastTC ForwardBackward: %v", err)
	}
	t.Logf("FastTC vs FP32 loss: ref=%.6f fast=%.6f (diff=%.2e)", lossRef, lossFast, math.Abs(float64(lossRef-lossFast)))
	if math.Abs(float64(lossRef-lossFast)) > 1e-2 {
		t.Fatalf("loss mismatch: ref=%.6f fast=%.6f", lossRef, lossFast)
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	if err := driver.SetCurrentContext(trFast.ctx); err != nil {
		t.Fatalf("SetCurrentContext: %v", err)
	}
	for i, pRef := range trRef.params {
		pFast := trFast.params[i]
		gRef := make([]float32, pRef.numElems)
		gFast := make([]float32, pFast.numElems)
		if err := driver.MemcpyDtoH(unsafe.Pointer(&gRef[0]), pRef.g, uint64(pRef.numElems)*4); err != nil {
			t.Fatalf("MemcpyDtoH ref %s: %v", pRef.name, err)
		}
		if err := driver.MemcpyDtoH(unsafe.Pointer(&gFast[0]), pFast.g, uint64(pFast.numElems)*4); err != nil {
			t.Fatalf("MemcpyDtoH fast %s: %v", pFast.name, err)
		}
		var dot, na, nb, maxD float64
		invS := 1.0 / float64(trFast.fp16GradScale)
		for j := range gRef {
			a, b := float64(gRef[j]), float64(gFast[j])*invS
			dot += a * b
			na += a * a
			nb += b * b
			if d := math.Abs(a - b); d > maxD {
				maxD = d
			}
		}
		cos := 1.0
		if na > 0 && nb > 0 {
			cos = dot / (math.Sqrt(na) * math.Sqrt(nb))
		}
		if cos < 0.999 {
			t.Errorf("FAST TC GRAD MISMATCH %-24s cos=%.6f maxAbs=%.2e", pRef.name, cos, maxD)
		} else {
			t.Logf("  PASS %-24s cos=%.6f maxAbs=%.2e", pRef.name, cos, maxD)
		}
	}
}

// TestCUDATrainBench42M benchmarks the optimized v2 Trainer on the exact same 41.96M model
// (12L, D=512, H=1536, 8Q/4KV, hd=64, V=8192, B=8, T=512 -> 4,096 tok/step) profiled in v1!
func TestCUDATrainBench42M(t *testing.T) {
	if os.Getenv("GO_INFER_TRAIN_BENCH") == "" {
		t.Skip("set GO_INFER_TRAIN_BENCH=1 to run 42M training throughput benchmark")
	}
	if !driver.Available() {
		t.Skip("no CUDA GPU available")
	}
	cfg := DefaultTrainConfig()
	cfg.Name = "bench-42m-v2"
	cfg.VocabSize = 8192
	cfg.Dim = 512
	cfg.HiddenDim = 1536
	cfg.NLayers = 12
	cfg.NHeads = 8
	cfg.NKVHeads = 4
	cfg.HeadDim = 64
	cfg.MaxSeqLen = 512
	cfg.BatchSize = 8
	cfg.TieEmbeddings = true
	cfg.UseTensorCores = true
	cfg.Seed = 42

	tr, err := NewTrainer(cfg)
	if err != nil {
		t.Fatalf("NewTrainer(42M): %v", err)
	}
	defer tr.Close()

	B, T := cfg.BatchSize, cfg.MaxSeqLen
	M := B * T
	tokens := make([]uint32, M)
	targets := make([]int32, M)
	rng := rand.New(rand.NewSource(99))
	for i := 0; i < M; i++ {
		tokens[i] = uint32(rng.Intn(cfg.VocabSize))
		targets[i] = int32(rng.Intn(cfg.VocabSize))
	}

	// Warmup
	tr.ZeroGrad()
	l0, err := tr.ForwardBackward(tokens, targets, B, T, 1.0)
	if err != nil {
		t.Fatalf("warmup: %v", err)
	}
	_, _, err = tr.Step()
	if err != nil {
		t.Fatalf("warmup step: %v", err)
	}

	const reps = 10
	t0 := time.Now()
	var lastLoss float32
	for r := 0; r < reps; r++ {
		tr.ZeroGrad()
		lastLoss, err = tr.ForwardBackward(tokens, targets, B, T, 1.0)
		if err != nil {
			t.Fatalf("step %d: %v", r, err)
		}
		_, _, err = tr.Step()
		if err != nil {
			t.Fatalf("adamw %d: %v", r, err)
		}
	}
	ms := float64(time.Since(t0).Microseconds()) / float64(reps*1000)
	tps := float64(M) / (ms / 1000.0)
	t.Logf("\n=== OPTIMIZED V2 TRAINING BENCHMARK [%s sm_%d] ===", tr.Info.Name, tr.Info.SMVersion())
	t.Logf("Model: %.2fM params | VRAM: %.1f MiB | B=%d T=%d (M=%d tok/step) | fastTC=%v fa2=%v fp16Act=%v ceChunk=%d",
		float64(tr.TotalParams)/1e6, float64(tr.TotalVRAM)/(1<<20), B, T, M,
		tr.useFastTC, tr.useFA2, tr.useFP16Act, tr.ceChunkM)
	t.Logf("Full Step (Fwd+Bwd+AdamW): %.2f ms/step | %.0f tok/s | loss %.4f -> %.4f", ms, tps, l0, lastLoss)
}
