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
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/cuda/ptx"
)

// TestCUDATrainLabRound4 benchmarks Round 4 kernels directly against v3 & cuBLAS/SDPA targets:
//   - Suite T4A: Coalesced C=A@B (128x128 & 64x64, TN/NN/NT, F32-out & F16-out, F32-acc & F16-acc)
//   - Suite T4B: Single-Load Zero-Transpose-SMEM 28.9KB 4-Warp Bc=64 FA2 Backward
//   - Suite T4C: 100% Native FP16-IO Fused Ops (SwiGLU F16-IO, AddRMSNorm F16-IO, 2-Pass Online CE)
func TestCUDATrainLabRound4(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Training Kernel Lab Round 4")
	}
	if !driver.Available() {
		t.Skip("no CUDA GPU available")
	}

	cfg := DefaultTrainConfig()
	cfg.Name = "lab4-42m"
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

	// Build Round 4 Lab Module & run ptxas spill audit across sm_75, sm_80, sm_89!
	gemmSpecs := []ptx.TrainLab4GemmCfg{
		{Name: "t4_tn_128_f32o_f32a", TileM: 128, TileN: 128, ColMajorA: false, ColMajorB: false, OutF16: false, FP16Acc: false, MinCTA: 2},
		{Name: "t4_tn_128_f16o_f32a", TileM: 128, TileN: 128, ColMajorA: false, ColMajorB: false, OutF16: true, FP16Acc: false, MinCTA: 2},
		{Name: "t4_tn_128_f16o_f16a", TileM: 128, TileN: 128, ColMajorA: false, ColMajorB: false, OutF16: true, FP16Acc: true, MinCTA: 2},
		{Name: "t4_tn_64_f16o_f32a", TileM: 64, TileN: 64, ColMajorA: false, ColMajorB: false, OutF16: true, FP16Acc: false, MinCTA: 3},
		{Name: "t4_tn_64_f16o_f16a", TileM: 64, TileN: 64, ColMajorA: false, ColMajorB: false, OutF16: true, FP16Acc: true, MinCTA: 4},
		{Name: "t4_nn_128_f16o_f32a", TileM: 128, TileN: 128, ColMajorA: false, ColMajorB: true, OutF16: true, FP16Acc: false, MinCTA: 2},
		{Name: "t4_nn_128_f16o_f16a", TileM: 128, TileN: 128, ColMajorA: false, ColMajorB: true, OutF16: true, FP16Acc: true, MinCTA: 2},
		{Name: "t4_nt_128_f32o_f32a", TileM: 128, TileN: 128, ColMajorA: true, ColMajorB: true, OutF16: false, FP16Acc: false, MinCTA: 2},
		{Name: "t4_nt_128_f32o_f16a", TileM: 128, TileN: 128, ColMajorA: true, ColMajorB: true, OutF16: false, FP16Acc: true, MinCTA: 2},
		{Name: "t4_nt_64_f32o_f32a", TileM: 64, TileN: 64, ColMajorA: true, ColMajorB: true, OutF16: false, FP16Acc: false, MinCTA: 3},
		{Name: "t4_nt_64_f32o_f16a", TileM: 64, TileN: 64, ColMajorA: true, ColMajorB: true, OutF16: false, FP16Acc: true, MinCTA: 4},
	}

	buildLab4 := func(sm int) string {
		ptxVer := "7.8"
		if sm >= 89 {
			ptxVer = "8.1"
		}
		var sb strings.Builder
		fmt.Fprintf(&sb, ".version %s\n.target sm_%d\n.address_size 64\n\n", ptxVer, sm)
		for _, g := range gemmSpecs {
			ptx.EmitTrainLab4GemmSwz(&sb, g)
		}
		ptx.EmitTrainLab4FA2BwdHD64V4(&sb, "t4b_fa2_bwd_v4")
		ptx.EmitTrainLab4SwiGLUFwdF16IO(&sb, "t4c_swiglu_fwd_f16io")
		ptx.EmitTrainLab4SwiGLUBwdF16IO(&sb, "t4c_swiglu_bwd_f16io")
		ptx.EmitTrainLab4AddRMSNormF16IO(&sb, "t4c_add_rms_f16io")
		ptx.EmitTrainLab4RMSNormBwdF16IO(&sb, "t4c_rms_bwd_f16io")
		ptx.EmitTrainLab4RoPEF16IO(&sb, "t4c_rope_f16io")
		ptx.EmitTrainLab4FA2BwdPreF16IO(&sb, "t4c_fa2_pre_f16io")
		ptx.EmitTrainLab4EmbedF16Kernels(&sb, "t4c_embed_fwd_f16", "t4c_embed_bwd_f16")
		ptx.EmitTrainLab4CrossEntropyOnlineF16(&sb, "t4c_ce_online_f16")
		ptx.EmitTrainLab4AdamWV4FP16Ptr(&sb, "t4c_adamw_ptr")
		return sb.String()
	}

	type ptxStat struct {
		regs   [3]int
		spills [3]int
	}
	stats := make(map[string]*ptxStat)
	if ptxas, err := exec.LookPath("ptxas"); err == nil {
		for si, sm := range []int{75, 80, 89} {
			tmp := filepath.Join(t.TempDir(), fmt.Sprintf("trainlab4_sm%d.ptx", sm))
			_ = os.WriteFile(tmp, []byte(buildLab4(sm)), 0644)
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

	mod4, buildLog, err := driver.LoadModulePTX(buildLab4(tr.Info.SMVersion()))
	if err != nil {
		t.Fatalf("LoadModulePTX(lab4): %v\n%s", err, buildLog)
	}
	defer driver.UnloadModule(mod4)

	fmt.Printf("\n=== ROUND 4 PTXAS REGISTER & SPILL AUDIT (sm_75/80/89) ===\n")
	for name, st := range stats {
		fmt.Printf("  %-24s | regs=%3d/%3d/%3d | spills=%d/%d/%d\n",
			name, st.regs[0], st.regs[1], st.regs[2], st.spills[0], st.spills[1], st.spills[2])
	}

	compareF32 := func(refPtr, testPtr driver.DevicePtr, n int) (float64, float64) {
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
	compareF32vsF16 := func(refF32, testF16 driver.DevicePtr, n int) (float64, float64) {
		a := make([]float32, n)
		h := make([]uint16, n)
		_ = driver.StreamSynchronize(tr.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&a[0]), refF32, uint64(n)*4)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&h[0]), testF16, uint64(n)*2)
		var dot, na, nb, maxD float64
		for i := 0; i < n; i++ {
			fa := float64(a[i])
			fb := float64(f16ToF32(h[i]))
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

	dRefC, _ := driver.MemAlloc(uint64(max(M*H, 1024*V)) * 4)
	dTestC, _ := driver.MemAlloc(uint64(max(M*H, 1024*V)) * 4)
	dTestC16, _ := driver.MemAlloc(uint64(max(M*H, 1024*V)) * 2)
	defer driver.MemFree(dRefC)
	defer driver.MemFree(dTestC)
	defer driver.MemFree(dTestC16)

	runGemm := func(fn driver.Function, tile, nThr int, A, B, C driver.DevicePtr, m, n, k, sk int) {
		am := uint32(0)
		if sk > 1 {
			_ = driver.MemsetD32Async(C, 0, uint64(m*n), tr.stream)
			am = 2
		}
		tr.kargs.Vals[0] = uint64(A); tr.kargs.Vals[1] = uint64(B); tr.kargs.Vals[2] = uint64(C)
		tr.kargs.Vals[3] = uint64(uint32(m)); tr.kargs.Vals[4] = uint64(uint32(n)); tr.kargs.Vals[5] = uint64(uint32(k))
		tr.kargs.Vals[6] = uint64(am)
		_ = tr.launch(fn, uint32((m+tile-1)/tile), uint32((n+tile-1)/tile), uint32(sk), uint32(nThr), 1, 1, 7)
	}

	lp0 := &tr.layers[0]
	a0 := &tr.acts[0]

	// =========================================================================
	// SUITE T4A: Coalesced C=A@B GEMMs vs v3 & cuBLAS targets!
	// =========================================================================
	fmt.Printf("\n=== SUITE T4A: COALESCED DOUBLE-BUFFERED GEMMS vs V3 & cuBLAS ===\n")
	getFn := func(name string) driver.Function {
		fn, err := driver.GetFunction(mod4, name)
		if err != nil {
			t.Fatalf("GetFunction(%s): %v", name, err)
		}
		return fn
	}

	// 1. Forward TN shapes
	type fwdShape struct {
		label string
		A, B  driver.DevicePtr
		m, n, k int
		cublas  float64
	}
	fwdShapes := []fwdShape{
		{"Fwd W1/W3 (4096x1536x512)", a0.xNorm2_16, lp0.w1.w16, M, H, D, 0.282},
		{"Fwd Wq/Wo (4096x512x512)", a0.xNorm1_16, lp0.wq.w16, M, D, D, 0.120},
		{"Fwd Wk/Wv (4096x256x512)", a0.xNorm1_16, lp0.wk.w16, M, tr.kvDim, D, 0.066},
		{"Fwd W2    (4096x512x1536)", a0.ffnAct16, lp0.w2.w16, M, D, H, 0.300},
	}
	for _, s := range fwdShapes {
		fl := 2.0 * float64(s.m) * float64(s.n) * float64(s.k)
		runGemm(tr.fnGemmTN128, 128, 256, s.A, s.B, dRefC, s.m, s.n, s.k, 1)
		fmt.Printf("  [%s | cuBLAS=%.3f ms (%.1f TF)]:\n", s.label, s.cublas, fl/(s.cublas*1e9))
		msV3 := timeOp(20, func() { runGemm(tr.fnGemmTN128, 128, 256, s.A, s.B, dTestC, s.m, s.n, s.k, 1) })
		fmt.Printf("    %-22s | %6.3f ms (%5.1f TF) | vs cuBLAS: %.2fx\n", "v3_tn_128_f32o", msV3, fl/(msV3*1e9), s.cublas/msV3)
		for _, spec := range []struct {
			name   string
			tile   int
			nthr   int
			outF16 bool
		}{
			{"t4_tn_128_f32o_f32a", 128, 256, false},
			{"t4_tn_128_f16o_f32a", 128, 256, true},
			{"t4_tn_128_f16o_f16a", 128, 256, true},
			{"t4_tn_64_f16o_f32a", 64, 128, true},
			{"t4_tn_64_f16o_f16a", 64, 128, true},
		} {
			fn := getFn(spec.name)
			dst := dTestC
			if spec.outF16 {
				dst = dTestC16
			}
			ms := timeOp(20, func() { runGemm(fn, spec.tile, spec.nthr, s.A, s.B, dst, s.m, s.n, s.k, 1) })
			var cos, mx float64
			if spec.outF16 {
				cos, mx = compareF32vsF16(dRefC, dst, s.m*s.n)
			} else {
				cos, mx = compareF32(dRefC, dst, s.m*s.n)
			}
			fmt.Printf("    %-22s | %6.3f ms (%5.1f TF) | vs cuBLAS: %.2fx | cos=%.6f max=%.2e\n",
				spec.name, ms, fl/(ms*1e9), s.cublas/ms, cos, mx)
		}
	}

	// 2. Backward NT shapes (Split-K dW)
	type bwdWShape struct {
		label   string
		A, B    driver.DevicePtr
		m, n, k int
		sk      int
		cublas  float64
	}
	bwdWShapes := []bwdWShape{
		{"Bwd dW1 (1536x512x4096)", tr.dGate16, a0.xNorm2_16, H, D, M, 4, 0.301},
		{"Bwd dWq (512x512x4096)", tr.dTmpA16, a0.xNorm1_16, D, D, M, 8, 0.123},
		{"Bwd dWk (256x512x4096)", tr.dTmpA16, a0.xNorm1_16, tr.kvDim, D, M, 8, 0.079},
	}
	for _, s := range bwdWShapes {
		fl := 2.0 * float64(s.m) * float64(s.n) * float64(s.k)
		runGemm(tr.fnGemmNT128, 128, 256, s.A, s.B, dRefC, s.m, s.n, s.k, 4)
		fmt.Printf("  [%s | cuBLAS=%.3f ms (%.1f TF)]:\n", s.label, s.cublas, fl/(s.cublas*1e9))
		msV3 := timeOp(20, func() { runGemm(tr.fnGemmNT128, 128, 256, s.A, s.B, dTestC, s.m, s.n, s.k, 4) })
		fmt.Printf("    %-22s | %6.3f ms (%5.1f TF) | vs cuBLAS: %.2fx\n", "v3_nt_128_sk4", msV3, fl/(msV3*1e9), s.cublas/msV3)
		for _, spec := range []struct {
			name string
			tile int
			nthr int
			sk   int
		}{
			{"t4_nt_128_f32o_f32a", 128, 256, s.sk},
			{"t4_nt_128_f32o_f16a", 128, 256, s.sk},
			{"t4_nt_64_f32o_f32a", 64, 128, s.sk},
			{"t4_nt_64_f32o_f16a", 64, 128, s.sk},
		} {
			fn := getFn(spec.name)
			ms := timeOp(20, func() { runGemm(fn, spec.tile, spec.nthr, s.A, s.B, dTestC, s.m, s.n, s.k, spec.sk) })
			cos, mx := compareF32(dRefC, dTestC, s.m*s.n)
			fmt.Printf("    %-22s (sk=%d) | %6.3f ms (%5.1f TF) | vs cuBLAS: %.2fx | cos=%.6f max=%.2e\n",
				spec.name, spec.sk, ms, fl/(ms*1e9), s.cublas/ms, cos, mx)
		}
	}

	// =========================================================================
	// SUITE T4B: Single-Load Zero-Transpose-SMEM 28.9KB 4-Warp Bc=64 FA2 Bwd!
	// =========================================================================
	fmt.Printf("\n=== SUITE T4B: SINGLE-LOAD LDMATRIX FA2 BACKWARD vs V3 & SDPA (1.815ms/L) ===\n")
	fnFA2V4 := getFn("t4b_fa2_bwd_v4")
	attnScale := float32(1.0 / math.Sqrt(float64(cfg.HeadDim)))
	dQRef, _ := driver.MemAlloc(uint64(M*tr.qDim) * 4)
	dKRef, _ := driver.MemAlloc(uint64(M*tr.kvDim) * 4)
	dVRef, _ := driver.MemAlloc(uint64(M*tr.kvDim) * 4)
	defer driver.MemFree(dQRef)
	defer driver.MemFree(dKRef)
	defer driver.MemFree(dVRef)

	tr.castF32ToF16(tr.dAttnOut, tr.dTmpA16, M*tr.qDim)
	msFAV3 := timeOp(12, func() {
		_ = driver.MemsetD32Async(dQRef, 0, uint64(M*tr.qDim), tr.stream)
		tr.kargs.Vals[0] = uint64(a0.q16); tr.kargs.Vals[1] = uint64(a0.k16); tr.kargs.Vals[2] = uint64(a0.v16)
		tr.kargs.Vals[3] = uint64(a0.lse); tr.kargs.Vals[4] = uint64(tr.dAttnD); tr.kargs.Vals[5] = uint64(tr.dTmpA16)
		tr.kargs.Vals[6] = uint64(dQRef); tr.kargs.Vals[7] = uint64(dKRef); tr.kargs.Vals[8] = uint64(dVRef)
		tr.kargs.Vals[9] = uint64(uint32(B)); tr.kargs.Vals[10] = uint64(uint32(T))
		tr.kargs.Vals[11] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[12] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[13] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(tr.fnFA2Bwd64, uint32((T+63)/64), uint32(B*cfg.NKVHeads), 1, 128, 1, 1, 14)
	})
	msFAV4 := timeOp(12, func() {
		_ = driver.MemsetD32Async(tr.dQ, 0, uint64(M*tr.qDim), tr.stream)
		tr.kargs.Vals[0] = uint64(a0.q16); tr.kargs.Vals[1] = uint64(a0.k16); tr.kargs.Vals[2] = uint64(a0.v16)
		tr.kargs.Vals[3] = uint64(a0.lse); tr.kargs.Vals[4] = uint64(tr.dAttnD); tr.kargs.Vals[5] = uint64(tr.dTmpA16)
		tr.kargs.Vals[6] = uint64(tr.dQ); tr.kargs.Vals[7] = uint64(tr.dK); tr.kargs.Vals[8] = uint64(tr.dV)
		tr.kargs.Vals[9] = uint64(uint32(B)); tr.kargs.Vals[10] = uint64(uint32(T))
		tr.kargs.Vals[11] = uint64(uint32(cfg.NHeads)); tr.kargs.Vals[12] = uint64(uint32(cfg.NKVHeads))
		tr.kargs.Vals[13] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(fnFA2V4, uint32((T+63)/64), uint32(B*cfg.NKVHeads), 1, 128, 1, 1, 14)
	})
	cQ, mQ := compareF32(dQRef, tr.dQ, M*tr.qDim)
	cK, mK := compareF32(dKRef, tr.dK, M*tr.kvDim)
	cV, mV := compareF32(dVRef, tr.dV, M*tr.kvDim)
	fmt.Printf("  FA2 Bwd (1L): v3=%.3f ms -> v4=%.3f ms (%.2fx faster! 12L: %.2f -> %.2f ms vs SDPA 21.78ms!) | dQ=%.6f(%.1e) dK=%.6f(%.1e) dV=%.6f(%.1e)\n",
		msFAV3, msFAV4, msFAV3/msFAV4, msFAV3*12, msFAV4*12, cQ, mQ, cK, mK, cV, mV)

	// =========================================================================
	// SUITE T4C: 100% Native FP16-IO SwiGLU + Online Softmax CE!
	// =========================================================================
	fmt.Printf("\n=== SUITE T4C: NATIVE FP16-IO FUSED OPS + 2-PASS ONLINE CE ===\n")
	fnSwiF := getFn("t4c_swiglu_fwd_f16io")
	fnSwiB := getFn("t4c_swiglu_bwd_f16io")
	fnCEOnl := getFn("t4c_ce_online_f16")

	msSwiV3 := 12 * timeOp(12, func() {
		mh := uint32(M * H)
		tr.kargs.Vals[0] = uint64(a0.gate); tr.kargs.Vals[1] = uint64(a0.up); tr.kargs.Vals[2] = uint64(a0.ffnAct16); tr.kargs.Vals[3] = uint64(mh)
		_ = tr.launch(tr.fnSwiGLUFwdF16, (mh+255)/256, 1, 1, 256, 1, 1, 4)
		tr.kargs.Vals[0] = uint64(tr.dFfnAct); tr.kargs.Vals[1] = uint64(a0.gate); tr.kargs.Vals[2] = uint64(a0.up)
		tr.kargs.Vals[3] = uint64(tr.dGate16); tr.kargs.Vals[4] = uint64(tr.dUp16); tr.kargs.Vals[5] = uint64(mh)
		_ = tr.launch(tr.fnSwiGLUBwdF16, (mh+255)/256, 1, 1, 256, 1, 1, 6)
	})
	msSwiV4 := 12 * timeOp(12, func() {
		mh := uint32(M * H)
		blocks := ((mh+3)/4 + 255) / 256
		tr.kargs.Vals[0] = uint64(tr.dGate16); tr.kargs.Vals[1] = uint64(tr.dUp16); tr.kargs.Vals[2] = uint64(a0.ffnAct16); tr.kargs.Vals[3] = uint64(mh)
		_ = tr.launch(fnSwiF, blocks, 1, 1, 256, 1, 1, 4)
		tr.kargs.Vals[0] = uint64(dTestC16); tr.kargs.Vals[1] = uint64(tr.dGate16); tr.kargs.Vals[2] = uint64(tr.dUp16)
		tr.kargs.Vals[3] = uint64(tr.dGate16); tr.kargs.Vals[4] = uint64(tr.dUp16); tr.kargs.Vals[5] = uint64(mh)
		_ = tr.launch(fnSwiB, blocks, 1, 1, 256, 1, 1, 6)
	})
	msCEV3 := 4 * timeOp(12, func() {
		cm := tr.ceChunkM
		tr.kargs.Vals[0] = uint64(tr.dLogits); tr.kargs.Vals[1] = uint64(tr.dTargets); tr.kargs.Vals[2] = uint64(tr.dTmpA16)
		tr.kargs.Vals[3] = uint64(tr.dLoss); tr.kargs.Vals[4] = uint64(uint32(cm)); tr.kargs.Vals[5] = uint64(uint32(V))
		tr.kargs.Vals[6] = uint64(math.Float32bits(1024.0 / float32(M)))
		_ = tr.launch(tr.fnCEF16, uint32(cm), 1, 1, 256, 1, 1, 7)
	})
	msCEV4 := 4 * timeOp(12, func() {
		cm := tr.ceChunkM
		tr.kargs.Vals[0] = uint64(tr.dLogits); tr.kargs.Vals[1] = uint64(tr.dTargets); tr.kargs.Vals[2] = uint64(dTestC16)
		tr.kargs.Vals[3] = uint64(tr.dLoss); tr.kargs.Vals[4] = uint64(uint32(cm)); tr.kargs.Vals[5] = uint64(uint32(V))
		tr.kargs.Vals[6] = uint64(math.Float32bits(1024.0 / float32(M)))
		_ = tr.launch(fnCEOnl, uint32(cm), 1, 1, 256, 1, 1, 7)
	})
	fmt.Printf("  SwiGLU Fwd+Bwd (12L): v3(F32-in) %.2f ms -> v4(F16-IO v2) %.2f ms (%.2fx faster!)\n", msSwiV3, msSwiV4, msSwiV3/msSwiV4)
	fmt.Printf("  CrossEntropy (4x1024x8192): v3(3-pass) %.2f ms -> v4(2-pass v4) %.2f ms (%.2fx faster!)\n", msCEV3, msCEV4, msCEV3/msCEV4)
}

func f16ToF32(h uint16) float32 {
	s := uint32(h>>15) << 31
	e := uint32((h >> 10) & 0x1f)
	m := uint32(h & 0x3ff)
	if e == 0 {
		if m == 0 {
			return math.Float32frombits(s)
		}
		for (m & 0x400) == 0 {
			m <<= 1
			e--
		}
		e++
		m &= 0x3ff
	} else if e == 31 {
		return math.Float32frombits(s | 0x7f800000 | (m << 13))
	}
	return math.Float32frombits(s | ((e + 112) << 23) | (m << 13))
}
