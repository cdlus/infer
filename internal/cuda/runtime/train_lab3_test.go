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

// TestCUDATrainLabRound3 profiles the v2 41.96M Trainer (136.2 ms/step = 30,070 tok/s)
// per-component and runs head-to-head Round 3 tournaments:
//   - Suite T3A: 256x128x32 (FP32-accum & FP16-accum) + 128x128x32 FP16-accum vs v2 128x128x32 FP32-accum
//   - Suite T3B: Zero-Copy Fused Ops (Add+RMSNorm->F16, SwiGLU Fwd/Bwd->F16, RoPE->F16, CE->F16)
//   - Suite T3C: 4-Warp Bc=64 Zero-Atomic FA2 Backward vs v2 2-Warp Bc=32 FA2 Backward
func TestCUDATrainLabRound3(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Training Kernel Lab Round 3")
	}
	if !driver.Available() {
		t.Skip("no CUDA GPU available")
	}

	cfg := DefaultTrainConfig()
	cfg.Name = "profile-42m-v2"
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
		t.Fatalf("NewTrainer: %v", err)
	}
	defer tr.Close()

	B, T := cfg.BatchSize, cfg.MaxSeqLen
	M, D, H, V := B*T, cfg.Dim, cfg.HiddenDim, cfg.VocabSize
	tokens := make([]uint32, M)
	targets := make([]int32, M)
	rng := rand.New(rand.NewSource(99))
	for i := 0; i < M; i++ {
		tokens[i] = uint32(rng.Intn(V))
		targets[i] = int32(rng.Intn(V))
	}

	tr.ZeroGrad()
	_, _ = tr.ForwardBackward(tokens, targets, B, T, 1.0)
	_, _, _ = tr.Step()
	const reps = 8
	t0 := time.Now()
	for r := 0; r < reps; r++ {
		tr.ZeroGrad()
		_, _ = tr.ForwardBackward(tokens, targets, B, T, 1.0)
		_, _, _ = tr.Step()
	}
	v2Ms := float64(time.Since(t0).Microseconds()) / float64(reps*1000)
	fmt.Printf("\n=== V2 TRAINING PROFILE [%s sm_%d] ===\n", tr.Info.Name, tr.Info.SMVersion())
	fmt.Printf("Full Step (41.96M, B=8, T=512): %.2f ms/step | %.0f tok/s | VRAM %.1f MiB\n",
		v2Ms, float64(M)/(v2Ms/1000.0), float64(tr.TotalVRAM)/(1<<20))

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(tr.ctx)
	ev0, _ := driver.EventCreate(0)
	ev1, _ := driver.EventCreate(0)
	defer driver.EventDestroy(ev0)
	defer driver.EventDestroy(ev1)

	timeOp := func(n int, fn func()) float64 {
		fn()
		_ = driver.StreamSynchronize(tr.stream)
		_ = driver.EventRecord(ev0, tr.stream)
		for i := 0; i < n; i++ {
			fn()
		}
		_ = driver.EventRecord(ev1, tr.stream)
		_ = driver.EventSynchronize(ev1)
		ms, _ := driver.EventElapsedTime(ev0, ev1)
		return float64(ms) / float64(n)
	}

	lp0 := &tr.layers[0]
	a0 := &tr.acts[0]
	attnScale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))

	// Per-component v2 breakdown (scaled to 12 layers!)
	tGemmFwd := 12 * (timeOp(8, func() { tr.gemmFwd(0, a0.xNorm1_16, lp0.wq, tr.dQ, M, tr.qDim, D, 0) }) +
		2*timeOp(8, func() { tr.gemmFwd(0, a0.xNorm1_16, lp0.wk, tr.dK, M, tr.kvDim, D, 0) }) +
		timeOp(8, func() { tr.gemmFwd(0, a0.attnOut16, lp0.wo, a0.xMid, M, D, tr.qDim, 1) }) +
		2*timeOp(8, func() { tr.gemmFwd(0, a0.xNorm2_16, lp0.w1, a0.gate, M, H, D, 0) }) +
		timeOp(8, func() { tr.gemmFwd(0, a0.ffnAct16, lp0.w2, tr.dXLast, M, D, H, 1) }))
	tGemmBwd := 12 * (timeOp(8, func() {
		tr.castF32ToF16(tr.dX, tr.dTmpA16, M*D)
		tr.transposeF16(a0.ffnAct16, tr.dTmpT216, M, H)
		tr.gemmBwdDW(0, tr.dTmpA16, 0, tr.dTmpT216, lp0.w2, D, H, M)
		tr.gemmBwdDX(0, tr.dTmpA16, lp0.w2, tr.dFfnAct, M, H, D, 0)
	}) + timeOp(8, func() {
		tr.transposeF16(a0.xNorm2_16, tr.dTmpT216, M, D)
		tr.castF32ToF16(tr.dGate, tr.dTmpA16, M*H)
		tr.gemmBwdDW(0, tr.dTmpA16, 0, tr.dTmpT216, lp0.w1, H, D, M)
		tr.gemmBwdDX(0, tr.dTmpA16, lp0.w1, tr.dXNorm, M, D, H, 0)
		tr.castF32ToF16(tr.dUp, tr.dTmpA16, M*H)
		tr.gemmBwdDW(0, tr.dTmpA16, 0, tr.dTmpT216, lp0.w3, H, D, M)
		tr.gemmBwdDX(0, tr.dTmpA16, lp0.w3, tr.dXNorm, M, D, H, 1)
	}) + timeOp(8, func() {
		tr.castF32ToF16(tr.dX, tr.dTmpA16, M*D)
		tr.transposeF16(a0.attnOut16, tr.dTmpT216, M, tr.qDim)
		tr.gemmBwdDW(0, tr.dTmpA16, 0, tr.dTmpT216, lp0.wo, D, tr.qDim, M)
		tr.gemmBwdDX(0, tr.dTmpA16, lp0.wo, tr.dAttnOut, M, tr.qDim, D, 0)
	}) + timeOp(8, func() {
		tr.transposeF16(a0.xNorm1_16, tr.dTmpT216, M, D)
		tr.castF32ToF16(tr.dQ, tr.dTmpA16, M*tr.qDim)
		tr.gemmBwdDW(0, tr.dTmpA16, 0, tr.dTmpT216, lp0.wq, tr.qDim, D, M)
		tr.gemmBwdDX(0, tr.dTmpA16, lp0.wq, tr.dXNorm, M, D, tr.qDim, 0)
		tr.castF32ToF16(tr.dK, tr.dTmpA16, M*tr.kvDim)
		tr.gemmBwdDW(0, tr.dTmpA16, 0, tr.dTmpT216, lp0.wk, tr.kvDim, D, M)
		tr.gemmBwdDX(0, tr.dTmpA16, lp0.wk, tr.dXNorm, M, D, tr.kvDim, 1)
		tr.castF32ToF16(tr.dV, tr.dTmpA16, M*tr.kvDim)
		tr.gemmBwdDW(0, tr.dTmpA16, 0, tr.dTmpT216, lp0.wv, tr.kvDim, D, M)
		tr.gemmBwdDX(0, tr.dTmpA16, lp0.wv, tr.dXNorm, M, D, tr.kvDim, 1)
	}))
	tFA2Fwd := 12 * timeOp(10, func() {
		tr.kargs.Vals[0] = uint64(a0.q16); tr.kargs.Vals[1] = uint64(a0.k16); tr.kargs.Vals[2] = uint64(a0.v16)
		tr.kargs.Vals[3] = uint64(a0.attnOut); tr.kargs.Vals[4] = uint64(a0.lse)
		tr.kargs.Vals[5] = uint64(uint32(B)); tr.kargs.Vals[6] = uint64(uint32(T))
		tr.kargs.Vals[7] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[8] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[9] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(tr.fnFA2Fwd64, uint32((T+63)/64), uint32(B*cfg.NHeads), 1, 128, 1, 1, 10)
	})
	tFA2Bwd := 12 * timeOp(8, func() {
		_ = driver.MemsetD32Async(tr.dQ, 0, uint64(M*tr.qDim), tr.stream)
		tr.kargs.Vals[0] = uint64(a0.attnOut); tr.kargs.Vals[1] = uint64(tr.dAttnOut); tr.kargs.Vals[2] = uint64(tr.dAttnD)
		tr.kargs.Vals[3] = uint64(uint32(T)); tr.kargs.Vals[4] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[5] = uint64(64)
		_ = tr.launch(tr.fnFA2BwdPre, uint32(T), uint32(B*cfg.NHeads), 1, 32, 1, 1, 6)
		tr.castF32ToF16(tr.dAttnOut, tr.dTmpA16, M*tr.qDim)
		tr.kargs.Vals[0] = uint64(a0.q16); tr.kargs.Vals[1] = uint64(a0.k16); tr.kargs.Vals[2] = uint64(a0.v16)
		tr.kargs.Vals[3] = uint64(a0.lse); tr.kargs.Vals[4] = uint64(tr.dAttnD); tr.kargs.Vals[5] = uint64(tr.dTmpA16)
		tr.kargs.Vals[6] = uint64(tr.dQ); tr.kargs.Vals[7] = uint64(tr.dK); tr.kargs.Vals[8] = uint64(tr.dV)
		tr.kargs.Vals[9] = uint64(uint32(B)); tr.kargs.Vals[10] = uint64(uint32(T))
		tr.kargs.Vals[11] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[12] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[13] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(tr.fnFA2Bwd64, uint32((T+31)/32), uint32(B*cfg.NKVHeads), 1, 64, 1, 1, 14)
	})
	tLMChunk := 4 * timeOp(8, func() {
		cm := tr.ceChunkM
		tr.castF32ToF16(tr.dXFinalNorm, tr.dTmpA16, cm*D)
		tr.gemmFwd(0, tr.dTmpA16, tr.lmHead, tr.dLogits, cm, V, D, 0)
		tr.kargs.Vals[0] = uint64(tr.dLogits); tr.kargs.Vals[1] = uint64(tr.dTargets); tr.kargs.Vals[2] = uint64(tr.dLogits)
		tr.kargs.Vals[3] = uint64(tr.dLoss); tr.kargs.Vals[4] = uint64(uint32(cm)); tr.kargs.Vals[5] = uint64(uint32(V))
		tr.kargs.Vals[6] = uint64(math.Float32bits(1024.0 / float32(M)))
		_ = tr.launch(tr.fnCrossEnt, uint32(cm), 1, 1, 256, 1, 1, 7)
		tr.castF32ToF16(tr.dXFinalNorm, tr.dTmpT16, cm*D)
		tr.transposeF16(tr.dTmpT16, tr.dTmpT216, cm, D)
		tr.castF32ToF16(tr.dLogits, tr.dTmpA16, cm*V)
		tr.gemmBwdDW(0, tr.dTmpA16, 0, tr.dTmpT216, tr.lmHead, V, D, cm)
		tr.gemmBwdDX(0, tr.dTmpA16, tr.lmHead, tr.dXNorm, cm, D, V, 0)
	})
	tMisc := 24*timeOp(8, func() { _ = driver.MemcpyDtoDAsync(a0.xMid, a0.xIn, uint64(M*D)*4, tr.stream) }) +
		24*timeOp(8, func() { tr.rmsNormFwd(a0.xIn, lp0.attnNorm.w, tr.dXNorm, a0.invRms1, M, D); tr.castF32ToF16(tr.dXNorm, a0.xNorm1_16, M*D) }) +
		24*timeOp(8, func() { tr.rmsNormBwd(tr.dXNorm, a0.xIn, lp0.attnNorm.w, a0.invRms1, tr.dX, lp0.attnNorm.g, M, D, 1) }) +
		24*timeOp(8, func() { tr.rope(tr.dQ, M, T, cfg.NHeads, 1.0); tr.castF32ToF16(tr.dQ, a0.q16, M*tr.qDim) }) +
		12*timeOp(8, func() {
			mh := uint32(M * H)
			tr.kargs.Vals[0] = uint64(a0.gate); tr.kargs.Vals[1] = uint64(a0.up); tr.kargs.Vals[2] = uint64(tr.dFfnAct); tr.kargs.Vals[3] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUFwd, (mh+255)/256, 1, 1, 256, 1, 1, 4)
			tr.castF32ToF16(tr.dFfnAct, a0.ffnAct16, M*H)
		}) +
		12*timeOp(8, func() {
			mh := uint32(M * H)
			tr.kargs.Vals[0] = uint64(tr.dFfnAct); tr.kargs.Vals[1] = uint64(a0.gate); tr.kargs.Vals[2] = uint64(a0.up)
			tr.kargs.Vals[3] = uint64(tr.dGate); tr.kargs.Vals[4] = uint64(tr.dUp); tr.kargs.Vals[5] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUBwd, (mh+255)/256, 1, 1, 256, 1, 1, 6)
		})
	tAdam := timeOp(5, func() {
		for _, p := range tr.params {
			blocks := uint32(((p.numElems+3)/4 + 255) / 256)
			tr.kargs.Vals[0] = uint64(p.w); tr.kargs.Vals[1] = uint64(p.w16); tr.kargs.Vals[2] = uint64(p.g)
			tr.kargs.Vals[3] = uint64(p.m); tr.kargs.Vals[4] = uint64(p.v)
			tr.kargs.Vals[5] = uint64(uint32(p.numElems)); tr.kargs.Vals[6] = uint64(math.Float32bits(1e-3))
			tr.kargs.Vals[7] = uint64(math.Float32bits(0.9)); tr.kargs.Vals[8] = uint64(math.Float32bits(0.95))
			tr.kargs.Vals[9] = uint64(math.Float32bits(1e-8)); tr.kargs.Vals[10] = uint64(math.Float32bits(0.1))
			tr.kargs.Vals[11] = uint64(math.Float32bits(1.0)); tr.kargs.Vals[12] = uint64(math.Float32bits(1.0))
			tr.kargs.Vals[13] = uint64(math.Float32bits(1.0 / 1024.0))
			_ = tr.launch(tr.fnAdamWV4F16, blocks, 1, 1, 256, 1, 1, 14)
		}
	})

	fmt.Printf("  V2 Breakdown (12L, B=8, T=512):\n")
	fmt.Printf("    Layer GEMM Fwd (128x128 F32acc)  : %6.2f ms (%4.1f%%)\n", tGemmFwd, 100*tGemmFwd/v2Ms)
	fmt.Printf("    Layer GEMM Bwd (trans+128x128)   : %6.2f ms (%4.1f%%)\n", tGemmBwd, 100*tGemmBwd/v2Ms)
	fmt.Printf("    LM-Head Chunked (Fwd+CE+Bwd)     : %6.2f ms (%4.1f%%)\n", tLMChunk, 100*tLMChunk/v2Ms)
	fmt.Printf("    FA2 TC Fwd (hd=64)               : %6.2f ms (%4.1f%%)\n", tFA2Fwd, 100*tFA2Fwd/v2Ms)
	fmt.Printf("    FA2 TC Bwd (Bc=32, 2w)           : %6.2f ms (%4.1f%%)\n", tFA2Bwd, 100*tFA2Bwd/v2Ms)
	fmt.Printf("    Memcpy+Norm+RoPE+SwiGLU+Casts    : %6.2f ms (%4.1f%%)\n", tMisc, 100*tMisc/v2Ms)
	fmt.Printf("    AdamW v4+F16                     : %6.2f ms (%4.1f%%)\n", tAdam, 100*tAdam/v2Ms)

	// =========================================================================
	// Build & Spill-Audit Round 3 Module
	// =========================================================================
	buildLab3 := func(sm int) string {
		ptxVer := "7.8"
		if sm >= 89 {
			ptxVer = "8.1"
		}
		var sb strings.Builder
		fmt.Fprintf(&sb, ".version %s\n.target sm_%d\n.address_size 64\n\n", ptxVer, sm)
		ptx.EmitTrainLabGemmTN128x128Swz(&sb, "t3a_128x128_f16", true)
		ptx.EmitTrainLab3GemmTN128x128CoalEpi(&sb, "t3a_128x128_f32_cepi", false)
		ptx.EmitTrainLab3GemmTN128x128CoalEpi(&sb, "t3a_128x128_f16_cepi", true)
		ptx.EmitTrainLab3GemmTN256x128Swz(&sb, "t3a_256x128_f32", false)
		ptx.EmitTrainLab3GemmTN256x128Swz(&sb, "t3a_256x128_f16", true)
		ptx.EmitTrainLab3AddRMSNormFwdF16(&sb, "t3b_add_rmsnorm_f16")
		ptx.EmitTrainLab3SwiGLUFwdF16(&sb, "t3b_swiglu_fwd_f16")
		ptx.EmitTrainLab3SwiGLUBwdF16(&sb, "t3b_swiglu_bwd_f16")
		ptx.EmitTrainLab3RoPEF32ToF16(&sb, "t3b_rope_f16")
		ptx.EmitTrainLab3CrossEntropyF16(&sb, "t3b_ce_f16")
		ptx.EmitTrainLab3FA2BwdPreF16(&sb, "t3b_fa2_pre_f16")
		ptx.EmitTrainLab3FA2BwdHD64BC64(&sb, "t3c_fa2_bwd_bc64")
		return sb.String()
	}

	type ptxStat struct {
		regs   [3]int
		spills [3]int
	}
	stats := make(map[string]*ptxStat)
	if ptxas, err := exec.LookPath("ptxas"); err == nil {
		for si, sm := range []int{75, 80, 89} {
			tmp := filepath.Join(t.TempDir(), fmt.Sprintf("trainlab3_sm%d.ptx", sm))
			_ = os.WriteFile(tmp, []byte(buildLab3(sm)), 0644)
			out, err := exec.Command(ptxas, "-v", fmt.Sprintf("-arch=sm_%d", sm), "-o", tmp+".cubin", tmp).CombinedOutput()
			if err != nil {
				t.Fatalf("ptxas sm_%d failed: %v\n%s", sm, err, string(out))
			}
			cur := ""
			for _, line := range strings.Split(string(out), "\n") {
				if idx := strings.Index(line, "Compiling entry function '"); idx >= 0 {
					rest := line[idx+len("Compiling entry function '"):]
					if end := strings.IndexByte(rest, '\''); end > 0 {
						cur = rest[:end]
						if stats[cur] == nil {
							stats[cur] = &ptxStat{}
						}
					}
				}
				if cur != "" && strings.Contains(line, "Used ") && strings.Contains(line, "registers") {
					var r int
					fmt.Sscanf(line[strings.Index(line, "Used "):], "Used %d registers", &r)
					stats[cur].regs[si] = r
				}
				if cur != "" && strings.Contains(line, "spill stores") {
					var st, ld int
					if idx := strings.Index(line, "stack frame, "); idx >= 0 {
						fmt.Sscanf(line[idx+len("stack frame, "):], "%d bytes spill stores, %d bytes spill loads", &st, &ld)
						stats[cur].spills[si] = st + ld
					}
				}
			}
		}
	}

	mod3, buildLog, err := driver.LoadModulePTX(buildLab3(tr.Info.SMVersion()))
	if err != nil {
		t.Fatalf("LoadModulePTX(lab3): %v\n%s", err, buildLog)
	}
	defer driver.UnloadModule(mod3)

	compareBuf := func(refPtr, testPtr driver.DevicePtr, n int) (float64, float64) {
		a := make([]float32, n)
		b := make([]float32, n)
		_ = driver.StreamSynchronize(tr.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&a[0]), refPtr, uint64(n)*4)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&b[0]), testPtr, uint64(n)*4)
		var dot, na, nb, maxD float64
		for i := 0; i < n; i++ {
			fa, fb := float64(a[i]), float64(b[i])
			dot += fa * fb; na += fa * fa; nb += fb * fb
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
	// SUITE T3A: 256x128x32 (F32 & F16 acc) + 128x128x32 F16 acc vs v2 128x128 F32 acc
	// =========================================================================
	fmt.Printf("\n=== SUITE T3A: 256x128 & FP16-ACCUM SWIZZLED LDMATRIX.X4 GEMMS ===\n")
	dRefC, _ := driver.MemAlloc(uint64(M*H) * 4)
	dTestC, _ := driver.MemAlloc(uint64(M*H) * 4)
	defer driver.MemFree(dRefC)
	defer driver.MemFree(dTestC)

	fn128F16, _ := driver.GetFunction(mod3, "t3a_128x128_f16")
	fn128F32CE, _ := driver.GetFunction(mod3, "t3a_128x128_f32_cepi")
	fn128F16CE, _ := driver.GetFunction(mod3, "t3a_128x128_f16_cepi")
	fn256F32, _ := driver.GetFunction(mod3, "t3a_256x128_f32")
	fn256F16, _ := driver.GetFunction(mod3, "t3a_256x128_f16")

	runTN := func(fn driver.Function, tileN int, A, B, C driver.DevicePtr, m, n, k, sk int) {
		am := uint32(0)
		if sk > 1 {
			_ = driver.MemsetD32Async(C, 0, uint64(m*n), tr.stream)
			am = 2
		}
		tr.kargs.Vals[0] = uint64(A); tr.kargs.Vals[1] = uint64(B); tr.kargs.Vals[2] = uint64(C)
		tr.kargs.Vals[3] = uint64(uint32(m)); tr.kargs.Vals[4] = uint64(uint32(n)); tr.kargs.Vals[5] = uint64(uint32(k))
		tr.kargs.Vals[6] = uint64(am)
		_ = tr.launch(fn, uint32((m+127)/128), uint32((n+tileN-1)/tileN), uint32(sk), 256, 1, 1, 7)
	}

	// Ensure fresh weights/activations
	tr.castF32ToF16(lp0.w1.w, lp0.w1.w16, H*D)
	tr.castF32ToF16(tr.dGate, tr.dTmpA16, M*H)

	type gemmCand struct {
		name  string
		fn    driver.Function
		tileN int
	}
	cands := []gemmCand{
		{"v2_128x128_f32", tr.fnGemmTN128, 128},
		{"t3a_128x128_f16", fn128F16, 128},
		{"t3a_128x128_f32_cepi", fn128F32CE, 128},
		{"t3a_128x128_f16_cepi", fn128F16CE, 128},
		{"t3a_256x128_f32", fn256F32, 256},
		{"t3a_256x128_f16", fn256F16, 256},
	}

	fl := 2.0 * float64(M) * float64(H) * float64(D)
	// Case 1: Fwd TN (4096 x 1536 x 512)
	runTN(tr.fnGemmTN128, 128, a0.xNorm2_16, lp0.w1.w16, dRefC, M, H, D, 1)
	fmt.Printf("  [Fwd TN 4096x1536x512]:\n")
	for _, c := range cands {
		ms := timeOp(20, func() { runTN(c.fn, c.tileN, a0.xNorm2_16, lp0.w1.w16, dTestC, M, H, D, 1) })
		cos, mx := compareBuf(dRefC, dTestC, M*H)
		st := stats[c.name]
		rStr, spStr := "128/128/128", "0/0/0"
		if st != nil {
			rStr = fmt.Sprintf("%d/%d/%d", st.regs[0], st.regs[1], st.regs[2])
			spStr = fmt.Sprintf("%d/%d/%d", st.spills[0], st.spills[1], st.spills[2])
		}
		fmt.Printf("    %-18s | %6.3f ms (%5.1f TFLOPS) | cos=%.6f max=%.2e | r=%-11s sp=%s\n",
			c.name, ms, fl/(ms*1e9), cos, mx, rStr, spStr)
	}

	// Case 2: Bwd dX NN (4096 x 512 x 1536)
	tr.transposeF16(lp0.w1.w16, tr.dTmpT16, H, D)
	runTN(tr.fnGemmTN128, 128, tr.dTmpA16, tr.dTmpT16, dRefC, M, D, H, 1)
	fmt.Printf("  [Bwd dX NN 4096x512x1536 (GEMM only)]:\n")
	for _, c := range cands {
		ms := timeOp(20, func() { runTN(c.fn, c.tileN, tr.dTmpA16, tr.dTmpT16, dTestC, M, D, H, 1) })
		cos, mx := compareBuf(dRefC, dTestC, M*D)
		fmt.Printf("    %-18s | %6.3f ms (%5.1f TFLOPS) | cos=%.6f max=%.2e\n", c.name, ms, fl/(ms*1e9), cos, mx)
	}

	// Case 3: Bwd dW NT (1536 x 512 x 4096, sk=4)
	tr.transposeF16(tr.dTmpA16, tr.dTmpT16, M, H)
	tr.transposeF16(a0.xNorm2_16, tr.dTmpT216, M, D)
	runTN(tr.fnGemmTN128, 128, tr.dTmpT16, tr.dTmpT216, dRefC, H, D, M, 4)
	fmt.Printf("  [Bwd dW NT 1536x512x4096 (sk=4, GEMM only)]:\n")
	for _, c := range cands {
		ms := timeOp(20, func() { runTN(c.fn, c.tileN, tr.dTmpT16, tr.dTmpT216, dTestC, H, D, M, 4) })
		cos, mx := compareBuf(dRefC, dTestC, H*D)
		fmt.Printf("    %-18s | %6.3f ms (%5.1f TFLOPS) | cos=%.6f max=%.2e\n", c.name, ms, fl/(ms*1e9), cos, mx)
	}

	// =========================================================================
	// SUITE T3B: Fused Add+RMSNorm->F16 & Fused SwiGLU->F16 vs Unfused v2
	// =========================================================================
	fmt.Printf("\n=== SUITE T3B: ZERO-COPY FUSED TRAINING OPS (24x / 12x) ===\n")
	fnAddRMS, _ := driver.GetFunction(mod3, "t3b_add_rmsnorm_f16")
	fnSwiF16, _ := driver.GetFunction(mod3, "t3b_swiglu_fwd_f16")
	fnSwiB16, _ := driver.GetFunction(mod3, "t3b_swiglu_bwd_f16")

	msUnfAddRMS := 24 * timeOp(10, func() {
		_ = driver.MemcpyDtoDAsync(a0.xMid, a0.xIn, uint64(M*D)*4, tr.stream)
		tr.rmsNormFwd(a0.xMid, lp0.ffnNorm.w, tr.dXNorm, a0.invRms2, M, D)
		tr.castF32ToF16(tr.dXNorm, a0.xNorm2_16, M*D)
	})
	msFusAddRMS := 24 * timeOp(10, func() {
		tr.kargs.Vals[0] = uint64(a0.xIn); tr.kargs.Vals[1] = uint64(tr.dXLast); tr.kargs.Vals[2] = uint64(lp0.ffnNorm.w)
		tr.kargs.Vals[3] = uint64(a0.xMid); tr.kargs.Vals[4] = uint64(a0.xNorm2_16); tr.kargs.Vals[5] = uint64(a0.invRms2)
		tr.kargs.Vals[6] = uint64(uint32(M)); tr.kargs.Vals[7] = uint64(uint32(D)); tr.kargs.Vals[8] = uint64(math.Float32bits(cfg.RMSNormEps))
		_ = tr.launch(fnAddRMS, uint32(M), 1, 1, 256, 1, 1, 9)
	})
	msUnfSwi := 12 * timeOp(10, func() {
		mh := uint32(M * H)
		tr.kargs.Vals[0] = uint64(a0.gate); tr.kargs.Vals[1] = uint64(a0.up); tr.kargs.Vals[2] = uint64(tr.dFfnAct); tr.kargs.Vals[3] = uint64(mh)
		_ = tr.launch(tr.fnSwiGLUFwd, (mh+255)/256, 1, 1, 256, 1, 1, 4)
		tr.castF32ToF16(tr.dFfnAct, a0.ffnAct16, M*H)
		tr.kargs.Vals[0] = uint64(tr.dFfnAct); tr.kargs.Vals[1] = uint64(a0.gate); tr.kargs.Vals[2] = uint64(a0.up)
		tr.kargs.Vals[3] = uint64(tr.dGate); tr.kargs.Vals[4] = uint64(tr.dUp); tr.kargs.Vals[5] = uint64(mh)
		_ = tr.launch(tr.fnSwiGLUBwd, (mh+255)/256, 1, 1, 256, 1, 1, 6)
		tr.castF32ToF16(tr.dGate, tr.dTmpA16, M*H)
		tr.castF32ToF16(tr.dUp, tr.dTmpT16, M*H)
	})
	msFusSwi := 12 * timeOp(10, func() {
		mh := uint32(M * H)
		tr.kargs.Vals[0] = uint64(a0.gate); tr.kargs.Vals[1] = uint64(a0.up); tr.kargs.Vals[2] = uint64(a0.ffnAct16); tr.kargs.Vals[3] = uint64(mh)
		_ = tr.launch(fnSwiF16, (mh+255)/256, 1, 1, 256, 1, 1, 4)
		tr.kargs.Vals[0] = uint64(tr.dFfnAct); tr.kargs.Vals[1] = uint64(a0.gate); tr.kargs.Vals[2] = uint64(a0.up)
		tr.kargs.Vals[3] = uint64(tr.dTmpA16); tr.kargs.Vals[4] = uint64(tr.dTmpT16); tr.kargs.Vals[5] = uint64(mh)
		_ = tr.launch(fnSwiB16, (mh+255)/256, 1, 1, 256, 1, 1, 6)
	})
	fmt.Printf("  Add+RMSNorm->F16 (24x): %.2f ms -> %.2f ms (%.2fx faster!) | sp=%v\n",
		msUnfAddRMS, msFusAddRMS, msUnfAddRMS/msFusAddRMS, stats["t3b_add_rmsnorm_f16"].spills)
	fmt.Printf("  SwiGLU Fwd+Bwd->F16 (12x): %.2f ms -> %.2f ms (%.2fx faster!) | sp=%v/%v\n",
		msUnfSwi, msFusSwi, msUnfSwi/msFusSwi, stats["t3b_swiglu_fwd_f16"].spills, stats["t3b_swiglu_bwd_f16"].spills)

	// =========================================================================
	// SUITE T3C: 4-Warp Bc=64 Zero-Atomic FA2 Backward vs v2 2-Warp Bc=32
	// =========================================================================
	fmt.Printf("\n=== SUITE T3C: 4-WARP Bc=64 ZERO-ATOMIC FA2 BACKWARD ===\n")
	fnBC64, _ := driver.GetFunction(mod3, "t3c_fa2_bwd_bc64")
	dQRef, _ := driver.MemAlloc(uint64(M*tr.qDim) * 4)
	dKRef, _ := driver.MemAlloc(uint64(M*tr.kvDim) * 4)
	dVRef, _ := driver.MemAlloc(uint64(M*tr.kvDim) * 4)
	defer driver.MemFree(dQRef)
	defer driver.MemFree(dKRef)
	defer driver.MemFree(dVRef)

	// Reference v2 Bc=32
	tr.castF32ToF16(tr.dAttnOut, tr.dTmpA16, M*tr.qDim)
	msBC32 := timeOp(10, func() {
		_ = driver.MemsetD32Async(dQRef, 0, uint64(M*tr.qDim), tr.stream)
		tr.kargs.Vals[0] = uint64(a0.q16); tr.kargs.Vals[1] = uint64(a0.k16); tr.kargs.Vals[2] = uint64(a0.v16)
		tr.kargs.Vals[3] = uint64(a0.lse); tr.kargs.Vals[4] = uint64(tr.dAttnD); tr.kargs.Vals[5] = uint64(tr.dTmpA16)
		tr.kargs.Vals[6] = uint64(dQRef); tr.kargs.Vals[7] = uint64(dKRef); tr.kargs.Vals[8] = uint64(dVRef)
		tr.kargs.Vals[9] = uint64(uint32(B)); tr.kargs.Vals[10] = uint64(uint32(T))
		tr.kargs.Vals[11] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[12] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[13] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(tr.fnFA2Bwd64, uint32((T+31)/32), uint32(B*cfg.NKVHeads), 1, 64, 1, 1, 14)
	})
	msBC64 := timeOp(10, func() {
		_ = driver.MemsetD32Async(tr.dQ, 0, uint64(M*tr.qDim), tr.stream)
		tr.kargs.Vals[0] = uint64(a0.q16); tr.kargs.Vals[1] = uint64(a0.k16); tr.kargs.Vals[2] = uint64(a0.v16)
		tr.kargs.Vals[3] = uint64(a0.lse); tr.kargs.Vals[4] = uint64(tr.dAttnD); tr.kargs.Vals[5] = uint64(tr.dTmpA16)
		tr.kargs.Vals[6] = uint64(tr.dQ); tr.kargs.Vals[7] = uint64(tr.dK); tr.kargs.Vals[8] = uint64(tr.dV)
		tr.kargs.Vals[9] = uint64(uint32(B)); tr.kargs.Vals[10] = uint64(uint32(T))
		tr.kargs.Vals[11] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[12] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[13] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(fnBC64, uint32((T+63)/64), uint32(B*cfg.NKVHeads), 1, 128, 1, 1, 14)
	})
	cQ, mQ := compareBuf(dQRef, tr.dQ, M*tr.qDim)
	cK, mK := compareBuf(dKRef, tr.dK, M*tr.kvDim)
	cV, mV := compareBuf(dVRef, tr.dV, M*tr.kvDim)
	stC := stats["t3c_fa2_bwd_bc64"]
	fmt.Printf("  FA2 Bwd (1L): Bc=32 %.3f ms -> Bc=64 %.3f ms (%.2fx faster! 12L: %.2f -> %.2f ms) | dQ=%.6f(%.1e) dK=%.6f(%.1e) dV=%.6f(%.1e) | r=%v sp=%v\n",
		msBC32, msBC64, msBC32/msBC64, msBC32*12, msBC64*12, cQ, mQ, cK, mK, cV, mV, stC.regs, stC.spills)
}
