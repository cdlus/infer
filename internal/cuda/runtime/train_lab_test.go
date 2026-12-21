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
)

// TestCUDATrainLabRound1 profiles the current v1 Trainer on a realistic ~50M Transformer
// (12L, D=512, H=1536, 8Q/4KV heads, hd=64, V=8192, B=8, T=512 -> 4,096 tok/step)
// and runs head-to-head Kernel Lab tournaments for:
//   - Suite T1: Native-FP16 Tensor Core GEMMs (TN Fwd, NN dX, NT dW) vs v1 train_gemm_f16tc_f32
//   - Suite T2: Hardware TC FlashAttention-2 Fwd & Zero-Atomic KV-Outer Bwd vs v1 scalar Attention
//   - Suite T3: 128-bit v4.f32 Mixed-Precision AdamW vs v1 scalar AdamW
func TestCUDATrainLabRound1(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Training Kernel Lab Round 1")
	}
	if !driver.Available() {
		t.Skip("no CUDA GPU available")
	}

	// =========================================================================
	// PART 1: Per-Component Profiler on Realistic ~50M Model (B=8, T=512, M=4096)
	// =========================================================================
	cfg := DefaultTrainConfig()
	cfg.Name = "profile-50m"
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
		t.Fatalf("NewTrainer(50M): %v", err)
	}
	defer tr.Close()

	B, T := cfg.BatchSize, cfg.MaxSeqLen
	M := B * T
	D, H, V := cfg.Dim, cfg.HiddenDim, cfg.VocabSize
	tokens := make([]uint32, M)
	targets := make([]int32, M)
	rng := rand.New(rand.NewSource(99))
	for i := 0; i < M; i++ {
		tokens[i] = uint32(rng.Intn(V))
		targets[i] = int32(rng.Intn(V))
	}

	// Warmup + full step timing
	tr.ZeroGrad()
	if _, err := tr.ForwardBackward(tokens, targets, B, T, 1.0); err != nil {
		t.Fatalf("warmup ForwardBackward: %v", err)
	}
	if _, _, err := tr.Step(); err != nil {
		t.Fatalf("warmup Step: %v", err)
	}
	const stepReps = 5
	t0 := time.Now()
	for r := 0; r < stepReps; r++ {
		tr.ZeroGrad()
		_, _ = tr.ForwardBackward(tokens, targets, B, T, 1.0)
		_, _, _ = tr.Step()
	}
	v1StepMs := float64(time.Since(t0).Milliseconds()) / float64(stepReps)
	v1TPS := float64(M) / (v1StepMs / 1000.0)
	fmt.Printf("\n=== V1 BASELINE TRAINING PROFILE [%s sm_%d] ===\n", tr.Info.Name, tr.Info.SMVersion())
	fmt.Printf("Model: %.2fM params | VRAM: %.1f MiB | B=%d T=%d (M=%d tok/step)\n",
		float64(tr.TotalParams)/1e6, float64(tr.TotalVRAM)/(1<<20), B, T, M)
	fmt.Printf("Full Step (Fwd+Bwd+AdamW): %.2f ms/step | %.0f tok/s\n", v1StepMs, v1TPS)

	// Measure per-op CUDA Event breakdown across 12 layers!
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(tr.ctx)
	ev0, _ := driver.EventCreate(0)
	ev1, _ := driver.EventCreate(0)
	defer driver.EventDestroy(ev0)
	defer driver.EventDestroy(ev1)

	timeOp := func(reps int, fn func()) float64 {
		fn()
		_ = driver.StreamSynchronize(tr.stream)
		_ = driver.EventRecord(ev0, tr.stream)
		for i := 0; i < reps; i++ {
			fn()
		}
		_ = driver.EventRecord(ev1, tr.stream)
		_ = driver.EventSynchronize(ev1)
		ms, _ := driver.EventElapsedTime(ev0, ev1)
		return float64(ms) / float64(reps)
	}

	lp0 := &tr.layers[0]
	a0 := &tr.acts[0]
	attnScale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))

	tGemmFwd := 12 * (timeOp(5, func() { tr.gemm(a0.xNorm1, lp0.wq.w, a0.q, M, tr.qDim, D, gemmTransB, 0) }) +
		2*timeOp(5, func() { tr.gemm(a0.xNorm1, lp0.wk.w, a0.k, M, tr.kvDim, D, gemmTransB, 0) }) +
		timeOp(5, func() { tr.gemm(a0.attnOut, lp0.wo.w, a0.xMid, M, D, tr.qDim, gemmTransB, 1) }) +
		2*timeOp(5, func() { tr.gemm(a0.xNorm2, lp0.w1.w, a0.gate, M, H, D, gemmTransB, 0) }) +
		timeOp(5, func() { tr.gemm(a0.ffnAct, lp0.w2.w, tr.dXLast, M, D, H, gemmTransB, 1) }))
	tGemmBwd := 12 * (timeOp(5, func() { tr.gemm(tr.dX, a0.ffnAct, lp0.w2.g, D, H, M, gemmTransA, 1) }) +
		timeOp(5, func() { tr.gemm(tr.dX, lp0.w2.w, tr.dFfnAct, M, H, D, 0, 0) }) +
		2*timeOp(5, func() { tr.gemm(tr.dGate, a0.xNorm2, lp0.w1.g, H, D, M, gemmTransA, 1) }) +
		2*timeOp(5, func() { tr.gemm(tr.dGate, lp0.w1.w, tr.dXNorm, M, D, H, 0, 0) }) +
		timeOp(5, func() { tr.gemm(tr.dX, a0.attnOut, lp0.wo.g, D, tr.qDim, M, gemmTransA, 1) }) +
		timeOp(5, func() { tr.gemm(tr.dX, lp0.wo.w, tr.dAttnOut, M, tr.qDim, D, 0, 0) }) +
		timeOp(5, func() { tr.gemm(tr.dQ, a0.xNorm1, lp0.wq.g, tr.qDim, D, M, gemmTransA, 1) }) +
		2*timeOp(5, func() { tr.gemm(tr.dK, a0.xNorm1, lp0.wk.g, tr.kvDim, D, M, gemmTransA, 1) }) +
		timeOp(5, func() { tr.gemm(tr.dQ, lp0.wq.w, tr.dXNorm, M, D, tr.qDim, 0, 0) }) +
		2*timeOp(5, func() { tr.gemm(tr.dK, lp0.wk.w, tr.dXNorm, M, D, tr.kvDim, 0, 1) }))
	tLMGemm := timeOp(5, func() { tr.gemm(tr.dXFinalNorm, tr.lmHead.w, tr.dLogits, M, V, D, gemmTransB, 0) }) +
		timeOp(5, func() { tr.gemm(tr.dLogits, tr.dXFinalNorm, tr.lmHead.g, V, D, M, gemmTransA, 1) }) +
		timeOp(5, func() { tr.gemm(tr.dLogits, tr.lmHead.w, tr.dXNorm, M, D, V, 0, 0) })
	tAttnFwd := 12 * timeOp(3, func() {
		tr.kargs.Vals[0] = uint64(a0.q); tr.kargs.Vals[1] = uint64(a0.k); tr.kargs.Vals[2] = uint64(a0.v)
		tr.kargs.Vals[3] = uint64(a0.attnOut); tr.kargs.Vals[4] = uint64(a0.lse)
		tr.kargs.Vals[5] = uint64(uint32(B)); tr.kargs.Vals[6] = uint64(uint32(T))
		tr.kargs.Vals[7] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[8] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[9] = uint64(uint32(cfg.HeadDim)); tr.kargs.Vals[10] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(tr.fnAttnFwd, uint32(T), uint32(B*cfg.NHeads), 1, 32, 1, 1, 11)
	})
	tAttnBwd := 12 * timeOp(3, func() {
		_ = driver.MemsetD32Async(tr.dK, 0, uint64(M*tr.kvDim), tr.stream)
		_ = driver.MemsetD32Async(tr.dV, 0, uint64(M*tr.kvDim), tr.stream)
		tr.kargs.Vals[0] = uint64(a0.q); tr.kargs.Vals[1] = uint64(a0.k); tr.kargs.Vals[2] = uint64(a0.v)
		tr.kargs.Vals[3] = uint64(a0.attnOut); tr.kargs.Vals[4] = uint64(a0.lse); tr.kargs.Vals[5] = uint64(tr.dAttnOut)
		tr.kargs.Vals[6] = uint64(tr.dQ); tr.kargs.Vals[7] = uint64(tr.dK); tr.kargs.Vals[8] = uint64(tr.dV)
		tr.kargs.Vals[9] = uint64(uint32(B)); tr.kargs.Vals[10] = uint64(uint32(T))
		tr.kargs.Vals[11] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[12] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[13] = uint64(uint32(cfg.HeadDim)); tr.kargs.Vals[14] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(tr.fnAttnBwd, uint32(T), uint32(B*cfg.NHeads), 1, 32, 1, 1, 15)
	})
	tNormSwiRoPE := 24*timeOp(5, func() { tr.rmsNormFwd(a0.xIn, lp0.attnNorm.w, a0.xNorm1, a0.invRms1, M, D) }) +
		24*timeOp(5, func() { tr.rmsNormBwd(tr.dXNorm, a0.xIn, lp0.attnNorm.w, a0.invRms1, tr.dX, lp0.attnNorm.g, M, D, 1) }) +
		24*timeOp(5, func() { tr.rope(a0.q, M, T, cfg.NHeads, 1.0) }) +
		12*timeOp(5, func() {
			mh := uint32(M * H)
			tr.kargs.Vals[0] = uint64(a0.gate); tr.kargs.Vals[1] = uint64(a0.up); tr.kargs.Vals[2] = uint64(a0.ffnAct); tr.kargs.Vals[3] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUFwd, (mh+255)/256, 1, 1, 256, 1, 1, 4)
		}) +
		12*timeOp(5, func() {
			mh := uint32(M * H)
			tr.kargs.Vals[0] = uint64(tr.dFfnAct); tr.kargs.Vals[1] = uint64(a0.gate); tr.kargs.Vals[2] = uint64(a0.up)
			tr.kargs.Vals[3] = uint64(tr.dGate); tr.kargs.Vals[4] = uint64(tr.dUp); tr.kargs.Vals[5] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUBwd, (mh+255)/256, 1, 1, 256, 1, 1, 6)
		})
	tCrossEnt := timeOp(5, func() {
		tr.kargs.Vals[0] = uint64(tr.dLogits); tr.kargs.Vals[1] = uint64(tr.dTargets); tr.kargs.Vals[2] = uint64(tr.dLogits)
		tr.kargs.Vals[3] = uint64(tr.dLoss); tr.kargs.Vals[4] = uint64(uint32(M)); tr.kargs.Vals[5] = uint64(uint32(V))
		tr.kargs.Vals[6] = uint64(math.Float32bits(1.0 / float32(M)))
		_ = tr.launch(tr.fnCrossEnt, uint32(M), 1, 1, 256, 1, 1, 7)
	})
	tAdamW := timeOp(3, func() {
		for _, p := range tr.params {
			blocks := uint32((p.numElems + 255) / 256)
			tr.kargs.Vals[0] = uint64(p.w); tr.kargs.Vals[1] = uint64(p.g); tr.kargs.Vals[2] = uint64(p.m); tr.kargs.Vals[3] = uint64(p.v)
			tr.kargs.Vals[4] = uint64(uint32(p.numElems)); tr.kargs.Vals[5] = uint64(math.Float32bits(1e-3))
			tr.kargs.Vals[6] = uint64(math.Float32bits(0.9)); tr.kargs.Vals[7] = uint64(math.Float32bits(0.95))
			tr.kargs.Vals[8] = uint64(math.Float32bits(1e-8)); tr.kargs.Vals[9] = uint64(math.Float32bits(0.1))
			tr.kargs.Vals[10] = uint64(math.Float32bits(1.0)); tr.kargs.Vals[11] = uint64(math.Float32bits(1.0))
			tr.kargs.Vals[12] = uint64(math.Float32bits(1.0))
			_ = tr.launch(tr.fnAdamW, blocks, 1, 1, 256, 1, 1, 13)
		}
	})

	fmt.Printf("  Breakdown (12L, B=%d, T=%d):\n", B, T)
	fmt.Printf("    Layer GEMM Fwd (v1 F32->F16 TC) : %7.2f ms (%4.1f%%)\n", tGemmFwd, 100*tGemmFwd/v1StepMs)
	fmt.Printf("    Layer GEMM Bwd (v1 F32->F16 TC) : %7.2f ms (%4.1f%%)\n", tGemmBwd, 100*tGemmBwd/v1StepMs)
	fmt.Printf("    LM-Head GEMM Fwd+Bwd            : %7.2f ms (%4.1f%%)\n", tLMGemm, 100*tLMGemm/v1StepMs)
	fmt.Printf("    Attn Fwd (v1 scalar warp)       : %7.2f ms (%4.1f%%)\n", tAttnFwd, 100*tAttnFwd/v1StepMs)
	fmt.Printf("    Attn Bwd (v1 scalar + atomic)   : %7.2f ms (%4.1f%%)\n", tAttnBwd, 100*tAttnBwd/v1StepMs)
	fmt.Printf("    RMSNorm + RoPE + SwiGLU         : %7.2f ms (%4.1f%%)\n", tNormSwiRoPE, 100*tNormSwiRoPE/v1StepMs)
	fmt.Printf("    Cross-Entropy Fwd+Bwd           : %7.2f ms (%4.1f%%)\n", tCrossEnt, 100*tCrossEnt/v1StepMs)
	fmt.Printf("    AdamW Step (all params)         : %7.2f ms (%4.1f%%)\n", tAdamW, 100*tAdamW/v1StepMs)

	// =========================================================================
	// PART 2: Build & Compile Training Kernel Lab Round 1 PTX Module + Spill Audit
	// =========================================================================
	gemmCfgs := []ptx.TrainLabGemmCfg{
		{Name: "t1_64x64_k16", TileM: 64, TileN: 64, BK: 16, DoubleBuf: false, MinCTA: 0},
		{Name: "t1_64x64_k32", TileM: 64, TileN: 64, BK: 32, DoubleBuf: false, MinCTA: 0},
		{Name: "t1_128x64_k16", TileM: 128, TileN: 64, BK: 16, DoubleBuf: false, MinCTA: 0},
		{Name: "t1_128x64_k16_pp", TileM: 128, TileN: 64, BK: 16, DoubleBuf: true, MinCTA: 0},
		{Name: "t1_128x64_k32", TileM: 128, TileN: 64, BK: 32, DoubleBuf: false, MinCTA: 0},
		{Name: "t1_128x128_k16", TileM: 128, TileN: 128, BK: 16, DoubleBuf: false, MinCTA: 0},
		{Name: "t1_128x128_k16_pp", TileM: 128, TileN: 128, BK: 16, DoubleBuf: true, MinCTA: 0},
		{Name: "t1_128x128_k32", TileM: 128, TileN: 128, BK: 32, DoubleBuf: false, MinCTA: 0},
	}

	buildLabMod := func(sm int) string {
		ptxVer := "7.8"
		if sm >= 89 {
			ptxVer = "8.1"
		}
		var sb strings.Builder
		fmt.Fprintf(&sb, ".version %s\n.target sm_%d\n.address_size 64\n\n", ptxVer, sm)
		for _, gc := range gemmCfgs {
			ptx.EmitTrainLabGemmF16TC(&sb, sm, gc)
		}
		ptx.EmitTrainLabFA2FwdHD64(&sb, "t2_fa2_fwd_hd64")
		ptx.EmitTrainLabFA2BwdPre(&sb, "t2_fa2_bwd_pre")
		ptx.EmitTrainLabFA2BwdHD64(&sb, "t2_fa2_bwd_hd64")
		ptx.EmitTrainLabAdamWV4FP16(&sb, "t3_adamw_v4_fp16")
		ptx.EmitTrainLabCastF32ToF16(&sb, "t3_cast_f32_to_f16")
		ptx.EmitTrainLabGemmTN128x128Swz(&sb, "t1v2_tn_128x128_f32", false)
		ptx.EmitTrainLabGemmTN128x128Swz(&sb, "t1v2_tn_128x128_f16", true)
		ptx.EmitTrainLabTransposeF16(&sb, "t1v2_transpose_f16")
		return sb.String()
	}

	// ptxas register & spill inspection across sm_75, sm_80, sm_89!
	type ptxStat struct {
		regs   [3]int
		spills [3]int
	}
	stats := make(map[string]*ptxStat)
	if ptxas, err := exec.LookPath("ptxas"); err == nil {
		for si, sm := range []int{75, 80, 89} {
			tmp := filepath.Join(t.TempDir(), fmt.Sprintf("trainlab_sm%d.ptx", sm))
			_ = os.WriteFile(tmp, []byte(buildLabMod(sm)), 0644)
			out, err := exec.Command(ptxas, "-v", fmt.Sprintf("-arch=sm_%d", sm), "-o", tmp+".cubin", tmp).CombinedOutput()
			if err != nil {
				t.Fatalf("ptxas sm_%d failed: %v\n%s", sm, err, string(out))
			}
			curName := ""
			for _, line := range strings.Split(string(out), "\n") {
				if idx := strings.Index(line, "Compiling entry function '"); idx >= 0 {
					rest := line[idx+len("Compiling entry function '"):]
					if end := strings.IndexByte(rest, '\''); end > 0 {
						curName = rest[:end]
						if stats[curName] == nil {
							stats[curName] = &ptxStat{}
						}
					}
				}
				if curName != "" && strings.Contains(line, "Used ") && strings.Contains(line, "registers") {
					var r int
					fmt.Sscanf(line[strings.Index(line, "Used "):], "Used %d registers", &r)
					stats[curName].regs[si] = r
				}
				if curName != "" && strings.Contains(line, "spill stores") {
					var st, ld int
					if idx := strings.Index(line, "stack frame, "); idx >= 0 {
						fmt.Sscanf(line[idx+len("stack frame, "):], "%d bytes spill stores, %d bytes spill loads", &st, &ld)
						stats[curName].spills[si] = st + ld
					}
				}
			}
		}
	}

	labMod, buildLog, err := driver.LoadModulePTX(buildLabMod(tr.Info.SMVersion()))
	if err != nil {
		t.Fatalf("LoadModulePTX(train_lab): %v\n%s", err, buildLog)
	}
	defer driver.UnloadModule(labMod)

	fnCast, _ := driver.GetFunction(labMod, "t3_cast_f32_to_f16")
	castToF16 := func(srcF32, dstF16 driver.DevicePtr, n int) {
		tr.kargs.Vals[0] = uint64(srcF32)
		tr.kargs.Vals[1] = uint64(dstF16)
		tr.kargs.Vals[2] = uint64(uint32(n))
		_ = tr.launch(fnCast, uint32(((n+3)/4+255)/256), 1, 1, 256, 1, 1, 3)
	}

	// Helper: cosine similarity & max diff between two device FP32 buffers
	compareBuf := func(refPtr, testPtr driver.DevicePtr, n int) (float64, float64) {
		a := make([]float32, n)
		b := make([]float32, n)
		_ = driver.StreamSynchronize(tr.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&a[0]), refPtr, uint64(n)*4)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&b[0]), testPtr, uint64(n)*4)
		var dot, na, nb, maxD float64
		for i := 0; i < n; i++ {
			fa, fb := float64(a[i]), float64(b[i])
			dot += fa * fb
			na += fa * fa
			nb += fb * fb
			if d := math.Abs(fa - fb); d > maxD {
				maxD = d
			}
		}
		cos := 1.0
		if na > 0 && nb > 0 {
			cos = dot / (math.Sqrt(na) * math.Sqrt(nb))
		}
		return cos, maxD
	}

	// =========================================================================
	// SUITE T1: Native-FP16 Tensor Core GEMMs across TN (Fwd), NN (dX), NT (dW)
	// =========================================================================
	dX16, _ := driver.MemAlloc(uint64(M*H) * 2)
	defer driver.MemFree(dX16)
	dW16, _ := driver.MemAlloc(uint64(H*D) * 2)
	defer driver.MemFree(dW16)
	dG16, _ := driver.MemAlloc(uint64(M*H) * 2)
	defer driver.MemFree(dG16)
	dRefC, _ := driver.MemAlloc(uint64(M*H) * 4)
	defer driver.MemFree(dRefC)
	dTestC, _ := driver.MemAlloc(uint64(M*H) * 4)
	defer driver.MemFree(dTestC)

	castToF16(a0.xNorm2, dX16, M*D)
	castToF16(lp0.w1.w, dW16, H*D)
	castToF16(tr.dGate, dG16, M*H)
	_ = driver.StreamSynchronize(tr.stream)

	type gemmBenchCase struct {
		label         string
		A32, B32      driver.DevicePtr
		A16, B16      driver.DevicePtr
		M, N, K       int
		flags         uint32
	}
	cases := []gemmBenchCase{
		{"Fwd TN (4096x1536x512)", a0.xNorm2, lp0.w1.w, dX16, dW16, M, H, D, gemmTransB},
		{"Bwd dX NN (4096x512x1536)", tr.dGate, lp0.w1.w, dG16, dW16, M, D, H, 0},
		{"Bwd dW NT (1536x512x4096)", tr.dGate, a0.xNorm2, dG16, dX16, H, D, M, gemmTransA},
	}

	fmt.Printf("\n=== SUITE T1: NATIVE-FP16 TC GEMM TOURNAMENT ===\n")
	for _, tc := range cases {
		// Exact FP32 reference
		tr.Cfg.UseTensorCores = false
		tr.gemm(tc.A32, tc.B32, dRefC, tc.M, tc.N, tc.K, tc.flags, 0)
		// V1 baseline (F32->F16 on-the-fly TC)
		tr.Cfg.UseTensorCores = true
		v1Ms := timeOp(10, func() {
			tr.gemm(tc.A32, tc.B32, dTestC, tc.M, tc.N, tc.K, tc.flags, 0)
		})
		v1Cos, v1Max := compareBuf(dRefC, dTestC, tc.M*tc.N)
		flops := 2.0 * float64(tc.M) * float64(tc.N) * float64(tc.K)
		fmt.Printf("\n  [%s] v1 baseline: %.3f ms (%.1f TFLOPS) | cos=%.6f max=%.2e\n",
			tc.label, v1Ms, flops/(v1Ms*1e9), v1Cos, v1Max)
		for _, gc := range gemmCfgs {
			fn, err := driver.GetFunction(labMod, gc.Name)
			if err != nil {
				t.Fatalf("missing %s: %v", gc.Name, err)
			}
			gx := uint32((tc.N + gc.TileN - 1) / gc.TileN)
			gy := uint32((tc.M + gc.TileM - 1) / gc.TileM)
			bx := uint32(128)
			if gc.TileM == 128 {
				bx = 256
			}
			ms := timeOp(10, func() {
				tr.kargs.Vals[0] = uint64(tc.A16)
				tr.kargs.Vals[1] = uint64(tc.B16)
				tr.kargs.Vals[2] = uint64(dTestC)
				tr.kargs.Vals[3] = uint64(uint32(tc.M))
				tr.kargs.Vals[4] = uint64(uint32(tc.N))
				tr.kargs.Vals[5] = uint64(uint32(tc.K))
				tr.kargs.Vals[6] = uint64(tc.flags)
				tr.kargs.Vals[7] = uint64(math.Float32bits(0))
				_ = tr.launch(fn, gx, gy, 1, bx, 1, 1, 8)
			})
			cos, maxD := compareBuf(dRefC, dTestC, tc.M*tc.N)
			st := stats[gc.Name]
			rStr, spStr := "-", "-"
			if st != nil {
				rStr = fmt.Sprintf("%d/%d/%d", st.regs[0], st.regs[1], st.regs[2])
				spStr = fmt.Sprintf("%d/%d/%d", st.spills[0], st.spills[1], st.spills[2])
			}
			fmt.Printf("    %-18s | %6.3f ms (%5.1f TFLOPS) | %5.2fx vs v1 | cos=%.6f max=%.2e | r=%-10s sp=%s\n",
				gc.Name, ms, flops/(ms*1e9), v1Ms/ms, cos, maxD, rStr, spStr)
		}
	}

	// =========================================================================
	// SUITE T2: Hardware TC FlashAttention-2 Fwd & Zero-Atomic Bwd (B=8, T=512, hd=64)
	// =========================================================================
	fmt.Printf("\n=== SUITE T2: TENSOR CORE FLASHATTENTION-2 FWD & ZERO-ATOMIC BWD (B=%d T=%d nH=%d nKVH=%d hd=64) ===\n",
		B, T, cfg.NHeads, cfg.NKVHeads)
	dQ16, _ := driver.MemAlloc(uint64(M*tr.qDim) * 2)
	dK16, _ := driver.MemAlloc(uint64(M*tr.kvDim) * 2)
	dV16, _ := driver.MemAlloc(uint64(M*tr.kvDim) * 2)
	dDO16, _ := driver.MemAlloc(uint64(M*tr.qDim) * 2)
	dO2, _ := driver.MemAlloc(uint64(M*tr.qDim) * 4)
	dL2, _ := driver.MemAlloc(uint64(M*cfg.NHeads) * 4)
	dD2, _ := driver.MemAlloc(uint64(M*cfg.NHeads) * 4)
	dQ2, _ := driver.MemAlloc(uint64(M*tr.qDim) * 4)
	dK2, _ := driver.MemAlloc(uint64(M*tr.kvDim) * 4)
	dV2, _ := driver.MemAlloc(uint64(M*tr.kvDim) * 4)
	defer func() {
		for _, p := range []driver.DevicePtr{dQ16, dK16, dV16, dDO16, dO2, dL2, dD2, dQ2, dK2, dV2} {
			driver.MemFree(p)
		}
	}()
	castToF16(a0.q, dQ16, M*tr.qDim)
	castToF16(a0.k, dK16, M*tr.kvDim)
	castToF16(a0.v, dV16, M*tr.kvDim)
	castToF16(tr.dAttnOut, dDO16, M*tr.qDim)

	fnFA2F, _ := driver.GetFunction(labMod, "t2_fa2_fwd_hd64")
	fnFA2Pre, _ := driver.GetFunction(labMod, "t2_fa2_bwd_pre")
	fnFA2B, _ := driver.GetFunction(labMod, "t2_fa2_bwd_hd64")

	// Reference v1 Fwd & Bwd
	v1FwdMs := timeOp(5, func() {
		tr.kargs.Vals[0] = uint64(a0.q); tr.kargs.Vals[1] = uint64(a0.k); tr.kargs.Vals[2] = uint64(a0.v)
		tr.kargs.Vals[3] = uint64(a0.attnOut); tr.kargs.Vals[4] = uint64(a0.lse)
		tr.kargs.Vals[5] = uint64(uint32(B)); tr.kargs.Vals[6] = uint64(uint32(T))
		tr.kargs.Vals[7] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[8] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[9] = uint64(uint32(cfg.HeadDim)); tr.kargs.Vals[10] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(tr.fnAttnFwd, uint32(T), uint32(B*cfg.NHeads), 1, 32, 1, 1, 11)
	})
	fa2FwdMs := timeOp(10, func() {
		tr.kargs.Vals[0] = uint64(dQ16); tr.kargs.Vals[1] = uint64(dK16); tr.kargs.Vals[2] = uint64(dV16)
		tr.kargs.Vals[3] = uint64(dO2); tr.kargs.Vals[4] = uint64(dL2)
		tr.kargs.Vals[5] = uint64(uint32(B)); tr.kargs.Vals[6] = uint64(uint32(T))
		tr.kargs.Vals[7] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[8] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[9] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(fnFA2F, uint32((T+63)/64), uint32(B*cfg.NHeads), 1, 128, 1, 1, 10)
	})
	oCos, oMax := compareBuf(a0.attnOut, dO2, M*tr.qDim)
	lCos, lMax := compareBuf(a0.lse, dL2, M*cfg.NHeads)
	stF := stats["t2_fa2_fwd_hd64"]
	fmt.Printf("  Fwd (1L): v1=%.3f ms -> FA2_TC=%.3f ms (%.2fx faster!) | O cos=%.6f max=%.2e | L cos=%.6f max=%.2e | r=%v sp=%v\n",
		v1FwdMs, fa2FwdMs, v1FwdMs/fa2FwdMs, oCos, oMax, lCos, lMax, stF.regs, stF.spills)

	v1BwdMs := timeOp(3, func() {
		_ = driver.MemsetD32Async(tr.dK, 0, uint64(M*tr.kvDim), tr.stream)
		_ = driver.MemsetD32Async(tr.dV, 0, uint64(M*tr.kvDim), tr.stream)
		tr.kargs.Vals[0] = uint64(a0.q); tr.kargs.Vals[1] = uint64(a0.k); tr.kargs.Vals[2] = uint64(a0.v)
		tr.kargs.Vals[3] = uint64(a0.attnOut); tr.kargs.Vals[4] = uint64(a0.lse); tr.kargs.Vals[5] = uint64(tr.dAttnOut)
		tr.kargs.Vals[6] = uint64(tr.dQ); tr.kargs.Vals[7] = uint64(tr.dK); tr.kargs.Vals[8] = uint64(tr.dV)
		tr.kargs.Vals[9] = uint64(uint32(B)); tr.kargs.Vals[10] = uint64(uint32(T))
		tr.kargs.Vals[11] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[12] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[13] = uint64(uint32(cfg.HeadDim)); tr.kargs.Vals[14] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(tr.fnAttnBwd, uint32(T), uint32(B*cfg.NHeads), 1, 32, 1, 1, 15)
	})
	fa2BwdMs := timeOp(10, func() {
		_ = driver.MemsetD32Async(dQ2, 0, uint64(M*tr.qDim), tr.stream)
		tr.kargs.Vals[0] = uint64(dO2); tr.kargs.Vals[1] = uint64(tr.dAttnOut); tr.kargs.Vals[2] = uint64(dD2)
		tr.kargs.Vals[3] = uint64(uint32(T)); tr.kargs.Vals[4] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[5] = uint64(64)
		_ = tr.launch(fnFA2Pre, uint32(T), uint32(B*cfg.NHeads), 1, 32, 1, 1, 6)

		tr.kargs.Vals[0] = uint64(dQ16); tr.kargs.Vals[1] = uint64(dK16); tr.kargs.Vals[2] = uint64(dV16)
		tr.kargs.Vals[3] = uint64(dL2); tr.kargs.Vals[4] = uint64(dD2); tr.kargs.Vals[5] = uint64(dDO16)
		tr.kargs.Vals[6] = uint64(dQ2); tr.kargs.Vals[7] = uint64(dK2); tr.kargs.Vals[8] = uint64(dV2)
		tr.kargs.Vals[9] = uint64(uint32(B)); tr.kargs.Vals[10] = uint64(uint32(T))
		tr.kargs.Vals[11] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[12] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[13] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(fnFA2B, uint32((T+31)/32), uint32(B*cfg.NKVHeads), 1, 64, 1, 1, 14)
	})
	dqCos, dqMax := compareBuf(tr.dQ, dQ2, M*tr.qDim)
	dkCos, dkMax := compareBuf(tr.dK, dK2, M*tr.kvDim)
	dvCos, dvMax := compareBuf(tr.dV, dV2, M*tr.kvDim)
	stB := stats["t2_fa2_bwd_hd64"]
	fmt.Printf("  Bwd (1L): v1=%.3f ms -> FA2_TC=%.3f ms (%.2fx faster!) | dQ=%.6f(%.2e) dK=%.6f(%.2e) dV=%.6f(%.2e) | r=%v sp=%v\n",
		v1BwdMs, fa2BwdMs, v1BwdMs/fa2BwdMs, dqCos, dqMax, dkCos, dkMax, dvCos, dvMax, stB.regs, stB.spills)

	// =========================================================================
	// SUITE T3: Vectorized v4.f32 Mixed-Precision AdamW vs v1 scalar AdamW
	// =========================================================================
	fnAW4, _ := driver.GetFunction(labMod, "t3_adamw_v4_fp16")
	tAdamV4 := timeOp(5, func() {
		for _, p := range tr.params {
			blocks := uint32(((p.numElems+3)/4 + 255) / 256)
			tr.kargs.Vals[0] = uint64(p.w); tr.kargs.Vals[1] = 0; tr.kargs.Vals[2] = uint64(p.g)
			tr.kargs.Vals[3] = uint64(p.m); tr.kargs.Vals[4] = uint64(p.v)
			tr.kargs.Vals[5] = uint64(uint32(p.numElems)); tr.kargs.Vals[6] = uint64(math.Float32bits(1e-3))
			tr.kargs.Vals[7] = uint64(math.Float32bits(0.9)); tr.kargs.Vals[8] = uint64(math.Float32bits(0.95))
			tr.kargs.Vals[9] = uint64(math.Float32bits(1e-8)); tr.kargs.Vals[10] = uint64(math.Float32bits(0.1))
			tr.kargs.Vals[11] = uint64(math.Float32bits(1.0)); tr.kargs.Vals[12] = uint64(math.Float32bits(1.0))
			tr.kargs.Vals[13] = uint64(math.Float32bits(1.0))
			_ = tr.launch(fnAW4, blocks, 1, 1, 256, 1, 1, 14)
		}
	})
	stAW := stats["t3_adamw_v4_fp16"]
	fmt.Printf("\n=== SUITE T3: VECTORIZED v4.f32 MIXED-PRECISION ADAMW ===\n")
	fmt.Printf("  AdamW (all %.2fM params): v1=%.3f ms -> v4_fp16=%.3f ms (%.2fx faster!) | r=%v sp=%v\n",
		float64(tr.TotalParams)/1e6, tAdamW, tAdamV4, tAdamW/tAdamV4, stAW.regs, stAW.spills)

	// =========================================================================
	// SUITE T1v2: CUTLASS-Grade 128x128x32 Swizzled ldmatrix.x4 Split-K + Transpose!
	// =========================================================================
	fmt.Printf("\n=== SUITE T1v2: CUTLASS-GRADE SWIZZLED LDMATRIX.X4 SPLIT-K + TRANSPOSE ===\n")
	fnSwzF32, _ := driver.GetFunction(labMod, "t1v2_tn_128x128_f32")
	fnSwzF16, _ := driver.GetFunction(labMod, "t1v2_tn_128x128_f16")
	fnTrans, _ := driver.GetFunction(labMod, "t1v2_transpose_f16")
	dScratchT1, _ := driver.MemAlloc(uint64(M*H) * 2)
	dScratchT2, _ := driver.MemAlloc(uint64(M*H) * 2)
	defer driver.MemFree(dScratchT1)
	defer driver.MemFree(dScratchT2)

	runTrans := func(src, dst driver.DevicePtr, rows, cols int) {
		tr.kargs.Vals[0] = uint64(src); tr.kargs.Vals[1] = uint64(dst)
		tr.kargs.Vals[2] = uint64(uint32(rows)); tr.kargs.Vals[3] = uint64(uint32(cols))
		_ = tr.launch(fnTrans, uint32((cols+31)/32), uint32((rows+31)/32), 1, 32, 8, 1, 4)
	}
	runSwz := func(fn driver.Function, A, B, C driver.DevicePtr, m, n, k, splitK int) {
		addMode := uint32(0)
		if splitK > 1 {
			_ = driver.MemsetD32Async(C, 0, uint64(m*n), tr.stream)
			addMode = 2
		}
		tr.kargs.Vals[0] = uint64(A); tr.kargs.Vals[1] = uint64(B); tr.kargs.Vals[2] = uint64(C)
		tr.kargs.Vals[3] = uint64(uint32(m)); tr.kargs.Vals[4] = uint64(uint32(n)); tr.kargs.Vals[5] = uint64(uint32(k))
		tr.kargs.Vals[6] = uint64(addMode)
		_ = tr.launch(fn, uint32((m+127)/128), uint32((n+127)/128), uint32(splitK), 256, 1, 1, 7)
	}

	for _, variant := range []struct {
		name string
		fn   driver.Function
	}{
		{"t1v2_tn_128x128_f32", fnSwzF32},
		{"t1v2_tn_128x128_f16", fnSwzF16},
	} {
		st := stats[variant.name]
		// 1. Fwd TN (4096 x 1536 x 512)
		tr.Cfg.UseTensorCores = false
		tr.gemm(a0.xNorm2, lp0.w1.w, dRefC, M, H, D, gemmTransB, 0)
		msTN := timeOp(15, func() { runSwz(variant.fn, dX16, dW16, dTestC, M, H, D, 1) })
		cosTN, maxTN := compareBuf(dRefC, dTestC, M*H)
		flTN := 2.0 * float64(M) * float64(H) * float64(D)

		// 2. Bwd dX NN (4096 x 512 x 1536): transpose(W1[1536,512]->[512,1536]) + TN!
		tr.gemm(tr.dGate, lp0.w1.w, dRefC, M, D, H, 0, 0)
		msNN := timeOp(15, func() {
			runTrans(dW16, dScratchT1, H, D)
			runSwz(variant.fn, dG16, dScratchT1, dTestC, M, D, H, 1)
		})
		cosNN, maxNN := compareBuf(dRefC, dTestC, M*D)

		// 3. Bwd dW NT (1536 x 512 x 4096): transpose(dGate) + transpose(xNorm2) + Split-K=4 TN!
		tr.gemm(tr.dGate, a0.xNorm2, dRefC, H, D, M, gemmTransA, 0)
		msNT1 := timeOp(15, func() {
			runTrans(dG16, dScratchT1, M, H)
			runTrans(dX16, dScratchT2, M, D)
			runSwz(variant.fn, dScratchT1, dScratchT2, dTestC, H, D, M, 1)
		})
		msNT4 := timeOp(15, func() {
			runTrans(dG16, dScratchT1, M, H)
			runTrans(dX16, dScratchT2, M, D)
			runSwz(variant.fn, dScratchT1, dScratchT2, dTestC, H, D, M, 4)
		})
		cosNT, maxNT := compareBuf(dRefC, dTestC, H*D)

		fmt.Printf("  %-20s (r=%v sp=%v):\n", variant.name, st.regs, st.spills)
		fmt.Printf("    Fwd TN (4096x1536x512)           : %6.3f ms (%5.1f TFLOPS) | cos=%.6f max=%.2e\n", msTN, flTN/(msTN*1e9), cosTN, maxTN)
		fmt.Printf("    Bwd dX NN (trans+TN 4096x512x1536): %6.3f ms (%5.1f TFLOPS) | cos=%.6f max=%.2e\n", msNN, flTN/(msNN*1e9), cosNN, maxNN)
		fmt.Printf("    Bwd dW NT sk=1 (2xtrans+TN)      : %6.3f ms (%5.1f TFLOPS)\n", msNT1, flTN/(msNT1*1e9))
		fmt.Printf("    Bwd dW NT sk=4 (2xtrans+SplitK4) : %6.3f ms (%5.1f TFLOPS) | cos=%.6f max=%.2e\n", msNT4, flTN/(msNT4*1e9), cosNT, maxNT)
	}
}
