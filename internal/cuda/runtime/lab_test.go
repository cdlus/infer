package runtime

import (
	"fmt"
	"math"
	"os"
	"os/exec"
	"regexp"
	goruntime "runtime"
	"sort"
	"strconv"
	"strings"
	"testing"
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/cuda/ptx"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kvcache"
)

type labPTXStats struct {
	Regs     int
	SpillSt  int
	SpillLd  int
	Smem     int
	CompileOK bool
	ErrMsg   string
}

func (s labPTXStats) spills() int { return s.SpillSt + s.SpillLd }

type labCompiledKernel struct {
	Name   string
	Mod    driver.Module
	Fn     driver.Function
	Stats  map[int]labPTXStats // keyed by 75, 80, 89
	ErrMsg string
}

var (
	reLabRegs  = regexp.MustCompile(`Used\s+(\d+)\s+registers`)
	reLabSpill = regexp.MustCompile(`(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads`)
	reLabSmem  = regexp.MustCompile(`(\d+)\s+bytes\s+smem`)
)

func inspectPTXWithPTXAS(ptxSrc string, sm int) labPTXStats {
	ptxasPath, err := exec.LookPath("ptxas")
	if err != nil {
		return labPTXStats{CompileOK: true}
	}
	tmp, err := os.CreateTemp("", fmt.Sprintf("lab_sm%d_*.ptx", sm))
	if err != nil {
		return labPTXStats{CompileOK: false, ErrMsg: err.Error()}
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	_, _ = tmp.WriteString(ptxSrc)
	_ = tmp.Close()

	outPath := tmpPath + ".cubin"
	defer os.Remove(outPath)
	cmd := exec.Command(ptxasPath, "-v", fmt.Sprintf("-arch=sm_%d", sm), tmpPath, "-o", outPath)
	out, err := cmd.CombinedOutput()
	text := string(out)
	st := labPTXStats{CompileOK: err == nil}
	if err != nil {
		st.ErrMsg = strings.TrimSpace(text)
		return st
	}
	if m := reLabRegs.FindStringSubmatch(text); len(m) == 2 {
		st.Regs, _ = strconv.Atoi(m[1])
	}
	if m := reLabSpill.FindStringSubmatch(text); len(m) == 3 {
		st.SpillSt, _ = strconv.Atoi(m[1])
		st.SpillLd, _ = strconv.Atoi(m[2])
	}
	if m := reLabSmem.FindStringSubmatch(text); len(m) == 2 {
		st.Smem, _ = strconv.Atoi(m[1])
	}
	return st
}

// compileLabCandidate runs Stage 1: standalone PTX build -> ptxas -v spill/reg check on sm_75/80/89 ->
// cuModuleLoadDataEx JIT load on the active GPU. Drops any candidate that fails compile or spills on targetSM.
func compileLabCandidate(name string, targetSM int, emitFn func(*strings.Builder, int)) labCompiledKernel {
	res := labCompiledKernel{
		Name:  name,
		Stats: make(map[int]labPTXStats, 3),
	}
	checkSMs := []int{75, 80, 89}
	var targetSrc string
	for _, sm := range checkSMs {
		src := ptx.BuildStandaloneKernel(sm, emitFn)
		if sm == normalizeLabSM(targetSM) {
			targetSrc = src
		}
		res.Stats[sm] = inspectPTXWithPTXAS(src, sm)
	}
	if targetSrc == "" {
		targetSrc = ptx.BuildStandaloneKernel(targetSM, emitFn)
	}
	tSM := normalizeLabSM(targetSM)
	if st := res.Stats[tSM]; !st.CompileOK {
		res.ErrMsg = fmt.Sprintf("ptxas sm_%d failed: %s", tSM, firstLine(st.ErrMsg))
		return res
	} else if st.spills() > 0 {
		res.ErrMsg = fmt.Sprintf("SPILLED on sm_%d (%d st / %d ld, %d regs)", tSM, st.SpillSt, st.SpillLd, st.Regs)
		return res
	}

	mod, _, err := driver.LoadModulePTX(targetSrc)
	if err != nil {
		res.ErrMsg = fmt.Sprintf("JIT load failed: %s", firstLine(err.Error()))
		return res
	}
	fn, err := driver.GetFunction(mod, name)
	if err != nil {
		driver.UnloadModule(mod)
		res.ErrMsg = fmt.Sprintf("GetFunction failed: %v", err)
		return res
	}
	res.Mod = mod
	res.Fn = fn
	return res
}

func normalizeLabSM(sm int) int {
	if sm >= 89 {
		return 89
	}
	if sm >= 80 {
		return 80
	}
	return 75
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if idx := strings.IndexByte(s, '\n'); idx >= 0 {
		return s[:idx]
	}
	if len(s) > 120 {
		return s[:120]
	}
	return s
}

func compareF32Slices(ref, got []float32) (maxDiff float64, cosine float64) {
	var dot, nr, ng float64
	for i := range ref {
		a, b := float64(ref[i]), float64(got[i])
		if math.IsNaN(b) || math.IsInf(b, 0) {
			return math.Inf(1), 0
		}
		d := math.Abs(a - b)
		if d > maxDiff {
			maxDiff = d
		}
		dot += a * b
		nr += a * a
		ng += b * b
	}
	if nr > 0 && ng > 0 {
		cosine = dot / (math.Sqrt(nr) * math.Sqrt(ng))
	} else if nr == 0 && ng == 0 {
		cosine = 1.0
	}
	return maxDiff, cosine
}

type labBenchEntry struct {
	Name      string
	IsProd    bool
	Ms36L     float64
	MaxDiff   float64
	Cosine    float64
	Stats     map[int]labPTXStats
	DropNote  string
	LaunchFn  func(cl *cudaLayer)
}

// runLabTournament runs Stage 3 + Stage 4: interleaved forward+reverse CUDA Graph round-robin
// over 6 rotating layers (defeating L2 cache bias AND cancelling GPU thermal/clock drift!),
// then prints a sorted Pareto leaderboard against the production baseline.
func runLabTournament(e *Engine, evS, evE driver.Event, suiteTitle string, prodFn func(*cudaLayer), cands []labBenchEntry, rounds int) {
	numLayers := 6
	if len(e.layers) < numLayers {
		numLayers = len(e.layers)
	}
	scale36 := float64(len(e.layers)) / float64(numLayers)

	var active []labBenchEntry
	var dropped []labBenchEntry
	active = append(active, labBenchEntry{
		Name:     "PROD_BASELINE",
		IsProd:   true,
		Cosine:   1.0,
		LaunchFn: prodFn,
	})
	for _, c := range cands {
		if c.DropNote != "" || c.LaunchFn == nil {
			dropped = append(dropped, c)
		} else {
			active = append(active, c)
		}
	}

	k := len(active)
	graphs := make([]driver.Graph, k)
	execs := make([]driver.GraphExec, k)
	if e.useGraphs {
		for i := range active {
			if err := driver.StreamBeginCapture(e.stream, driver.StreamCaptureModeThreadLocal); err != nil {
				continue
			}
			for l := 0; l < numLayers; l++ {
				active[i].LaunchFn(&e.layers[l])
			}
			g, err := driver.StreamEndCapture(e.stream)
			if err != nil {
				continue
			}
			ex, err := driver.GraphInstantiate(g)
			if err != nil {
				driver.GraphDestroy(g)
				continue
			}
			graphs[i] = g
			execs[i] = ex
		}
	}
	defer func() {
		for i := range active {
			if execs[i] != 0 {
				driver.GraphExecDestroy(execs[i])
			}
			if graphs[i] != 0 {
				driver.GraphDestroy(graphs[i])
			}
		}
	}()

	runOnce := func(i int) {
		if execs[i] != 0 {
			_ = driver.GraphLaunch(execs[i], e.stream)
		} else {
			for l := 0; l < numLayers; l++ {
				active[i].LaunchFn(&e.layers[l])
			}
		}
	}

	// Warmup every candidate once
	for i := range active {
		runOnce(i)
	}
	_ = driver.StreamSynchronize(e.stream)

	samples := make([][]float32, k)
	for i := range samples {
		samples[i] = make([]float32, 0, rounds*2)
	}
	measureIdx := func(i int) {
		_ = driver.EventRecord(evS, e.stream)
		runOnce(i)
		_ = driver.EventRecord(evE, e.stream)
		_ = driver.EventSynchronize(evE)
		if ms, err := driver.EventElapsedTime(evS, evE); err == nil && ms > 0 {
			samples[i] = append(samples[i], ms)
		}
	}

	// Interleaved forward + reverse passes cancel linear clock drift!
	for r := 0; r < rounds; r++ {
		for i := 0; i < k; i++ {
			measureIdx(i)
		}
		for i := k - 1; i >= 0; i-- {
			measureIdx(i)
		}
	}

	prodMs := 0.0
	for i := range active {
		active[i].Ms36L = float64(medianF32(samples[i])) * scale36
		if active[i].IsProd {
			prodMs = active[i].Ms36L
		}
	}

	sort.Slice(active, func(i, j int) bool {
		return active[i].Ms36L < active[j].Ms36L
	})

	fmt.Printf("\n==============================================================================================================\n")
	fmt.Printf("KERNEL LAB LEADERBOARD: %s (Prod=%.3f ms / %dL | %d active, %d dropped)\n",
		suiteTitle, prodMs, len(e.layers), len(active)-1, len(dropped))
	fmt.Printf("--------------------------------------------------------------------------------------------------------------\n")
	fmt.Printf("%-4s %-30s %8s %9s %-14s %-12s %9s %9s %s\n",
		"Rank", "Candidate", "36L ms", "vs Prod", "Regs(75/80/89)", "Spill(75/80/89)", "MaxDiff", "Cosine", "Verdict")
	fmt.Printf("--------------------------------------------------------------------------------------------------------------\n")

	for rank, c := range active {
		speedupPct := 0.0
		if prodMs > 0 && c.Ms36L > 0 {
			speedupPct = (prodMs - c.Ms36L) / prodMs * 100.0
		}
		regStr := "-"
		spillStr := "-"
		allZeroSpill := true
		if c.Stats != nil {
			s75, s80, s89 := c.Stats[75], c.Stats[80], c.Stats[89]
			regStr = fmt.Sprintf("%d/%d/%d", s75.Regs, s80.Regs, s89.Regs)
			spillStr = fmt.Sprintf("%d/%d/%d", s75.spills(), s80.spills(), s89.spills())
			if !s75.CompileOK || !s80.CompileOK || !s89.CompileOK || s75.spills() > 0 || s80.spills() > 0 || s89.spills() > 0 {
				allZeroSpill = false
			}
		}
		verdict := "BASELINE"
		if !c.IsProd {
			if speedupPct >= 2.0 {
				if allZeroSpill {
					verdict = "PROMOTE ***"
				} else {
					verdict = "WIN(target)"
				}
			} else if speedupPct > -2.0 {
				verdict = "TIE"
			} else {
				verdict = "DROP"
			}
		}
		fmt.Printf("%-4d %-30s %8.3f %+8.2f%% %-14s %-12s %9.2e %9.6f %s\n",
			rank+1, c.Name, c.Ms36L, speedupPct, regStr, spillStr, c.MaxDiff, c.Cosine, verdict)
	}
	if len(dropped) > 0 {
		fmt.Printf("  Dropped (%d):", len(dropped))
		for _, d := range dropped {
			fmt.Printf(" [%s: %s]", d.Name, d.DropNote)
		}
		fmt.Println()
	}
}

// TestCUDAKernelLab is our standalone, zero-boilerplate CUDA Kernel Lab harness!
// It compiles 60+ parameterized PTX candidates in isolated CUmodules, auto-filters spills across
// sm_75/80/89, verifies real-weight numeric parity against production on Qwen3-4B Layer 0, and
// runs an interleaved cold-DRAM CUDA-Graph tournament to surface only clear Pareto winners.
//
// Usage:
//   GO_INFER_LAB=1 GO_INFER_TEST_MODEL=/path/to/Qwen3-4B-Q4_K_M.gguf go test -v -timeout 300s -run TestCUDAKernelLab ./internal/cuda/runtime
// Optional filter: GO_INFER_LAB_SUITE=dual|reg|attn
func TestCUDAKernelLab(t *testing.T) {
	if os.Getenv("GO_INFER_LAB") == "" {
		t.Skip("set GO_INFER_LAB=1 to run CUDA Kernel Lab batch sweeps")
	}
	if !driver.Available() {
		t.Skip("no NVIDIA CUDA GPU available")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf")
	}
	suiteFilter := strings.ToLower(os.Getenv("GO_INFER_LAB_SUITE"))
	wantSuite := func(tag string) bool {
		return suiteFilter == "" || strings.Contains(suiteFilter, tag)
	}

	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer gf.Close()

	e, err := Load(gf, Options{MaxSeqLen: 8192, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("CUDA Load: %v", err)
	}
	defer e.Close()

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)

	evS, err := driver.EventCreate(0)
	if err != nil {
		t.Fatalf("EventCreate: %v", err)
	}
	defer driver.EventDestroy(evS)
	evE, err := driver.EventCreate(0)
	if err != nil {
		t.Fatalf("EventCreate: %v", err)
	}
	defer driver.EventDestroy(evE)

	targetSM := e.Info.SMVersion()
	dim := uint32(e.Spec.Dim)
	qDim := uint32(e.qDim)
	hidden := uint32(e.Spec.HiddenDim)
	nHeads := uint32(e.Spec.NHeads)
	nKV := uint32(e.Spec.NKVHeads)
	hd := uint32(e.Spec.HeadDim)
	rdim := uint32(e.Spec.RotDim)
	eps := e.Spec.RMSNormEps
	neox := uint32(0)
	if e.Spec.RopeNeoX {
		neox = 1
	}

	fmt.Printf("\n=== CUDA KERNEL LAB [%s sm_%d | %d SMs | L=%d D=%d H=%d Q=%d KV=%d] ===\n",
		e.Info.Name, targetSM, e.Info.MultiProcessorCount, len(e.layers), dim, hidden, qDim, e.kvDim)

	// Prepare realistic activations from real token embeddings on GPU
	hToks := e.hToks.Int32s()
	for i := 0; i < MaxBatchDecode; i++ {
		hToks[i] = int32(100 + i*7)
	}
	_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(MaxBatchDecode*4), e.stream)
	e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, uint32(MaxBatchDecode))
	_ = driver.StreamSynchronize(e.stream)

	// Allocate isolated scratch output buffer for parity comparison so we never clobber dX!
	maxOutElems := int(MaxPrefillBatch) * int(hidden)
	dRefOut, err := driver.MemAlloc(uint64(maxOutElems * 4))
	if err != nil {
		t.Fatalf("MemAlloc dRefOut: %v", err)
	}
	defer driver.MemFree(dRefOut)
	dCandOut, err := driver.MemAlloc(uint64(maxOutElems * 4))
	if err != nil {
		t.Fatalf("MemAlloc dCandOut: %v", err)
	}
	defer driver.MemFree(dCandOut)

	// Dedicated scratch for Family B INT8 activation + scale+xSum8 so parity & timing don't collide with input dXFP16
	dLabXIn, err := driver.MemAlloc(uint64(MaxBatchDecode) * uint64(dim))
	if err != nil {
		t.Fatalf("MemAlloc dLabXIn: %v", err)
	}
	defer driver.MemFree(dLabXIn)
	dLabXInSc, err := driver.MemAlloc(4096 + uint64(MaxBatchDecode)*uint64(hidden/128)*4)
	if err != nil {
		t.Fatalf("MemAlloc dLabXInSc: %v", err)
	}
	defer driver.MemFree(dLabXInSc)

	readF32 := func(ptr driver.DevicePtr, n int) []float32 {
		buf := make([]float32, n)
		_ = driver.StreamSynchronize(e.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&buf[0]), ptr, uint64(n*4))
		return buf
	}

	// =========================================================================
	// SUITE 1 (Family B): Fused Dual-GEMM GateUp+SwiGLU + Had32QuantF16ToI8
	// Competes head-to-head vs Production (GateUp + SwiGLUI8IO) at B=1, 8, 12, 16!
	// End-to-end parity verified through Prod W2 (tests SwiGLU + Had32 + INT8 + xSum8!).
	// =========================================================================
	if wantSuite("dual") {
		hadK := compileLabCandidate("lab_had32_quant_f16_to_i8", targetSM, ptx.EmitLabHad32QuantF16ToI8)
		if hadK.Mod == 0 {
			t.Fatalf("Family B helper lab_had32_quant_f16_to_i8 failed: %s", hadK.ErrMsg)
		}
		defer driver.UnloadModule(hadK.Mod)
		fmt.Printf("\n[Family B Helper] lab_had32_quant_f16_to_i8: Regs(75/80/89)=%d/%d/%d Spills=%d/%d/%d\n",
			hadK.Stats[75].Regs, hadK.Stats[80].Regs, hadK.Stats[89].Regs,
			hadK.Stats[75].spills(), hadK.Stats[80].spills(), hadK.Stats[89].spills())

		launchHadQuant := func(inF16, outI8, outSc driver.DevicePtr, K, uB uint32) {
			e.setPtr(0, inF16)
			e.setPtr(1, outI8)
			e.setPtr(2, outSc)
			e.setU32(3, K)
			e.launch(hadK.Fn, uB, 1, 1, 256, 1, 1, 4)
		}

		runDualSuite := func(B int, tileN int) {
			uB := uint32(B)
			cl0 := &e.layers[0]
			// Quantize Layer 0 FFN input into isolated dLabXIn / dLabXInSc
			_ = driver.MemsetD8Async(dLabXInSc, 0, 4096+uint64(B)*uint64(dim/128)*4, e.stream)
			e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, dLabXIn, dLabXInSc, dim, eps, uB)
			_ = driver.StreamSynchronize(e.stream)

			// Prod baseline: GateUp (writes dHB + dHB2) -> SwiGLUI8IO (writes dXFP16 + dXScale)
			prodOp := func(cl *cudaLayer) {
				if uB <= 8 {
					e.launchMatVecW4A8GateUpReg8(cl, dLabXIn, dLabXInSc, uB)
				} else if e.tunePlan.GateUp16Mode == 1 {
					e.launchMatVecW4A8GateUp16(cl, dLabXIn, dLabXInSc, uB)
				} else if e.tunePlan.GateUp16Mode == 2 {
					e.launchMatVecI8SlimForceTC(cl.w1, cudaTensor{}, dLabXIn, dLabXInSc, e.dHB, uB, 3, 1)
					e.launchMatVecI8SlimForceTC(cl.w3, cudaTensor{}, dLabXIn, dLabXInSc, e.dHB2, uB, 3, 1)
				} else {
					e.launchMatVecW4A8GateUpReg16(cl, dLabXIn, dLabXInSc, uB)
				}
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
			}

			// Compute Prod end-to-end FFN reference via Prod W2 into dRefOut (mode=0)
			prodOp(cl0)
			e.launchMatVecI8Slim(cl0.w2, cudaTensor{}, e.dXFP16, e.dXScale, dRefOut, uB, 0, 1)
			refVals := readF32(dRefOut, B*int(dim))

			var cfgs []ptx.LabDualGateUpCfg
			for _, ks := range []int{2, 4, 8} {
				for _, un := range []bool{true, false} {
					for _, mc := range []int{0, 2} {
						uTag := "u"
						if !un {
							uTag = "s"
						}
						name := fmt.Sprintf("dual_gu_n%d_k%d_%s_c%d", tileN, ks, uTag, mc)
						cfgs = append(cfgs, ptx.LabDualGateUpCfg{
							Name:           name,
							TileN:          tileN,
							KSlices:        ks,
							UnsignedNibble: un,
							MinCTA:         mc,
						})
					}
				}
			}

			var mods []driver.Module
			defer func() {
				for _, m := range mods {
					driver.UnloadModule(m)
				}
			}()

			entries := make([]labBenchEntry, 0, len(cfgs))
			for _, cfg := range cfgs {
				cfgCopy := cfg
				ck := compileLabCandidate(cfgCopy.Name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabDualGateUpSwiGLU(b, sm, cfgCopy)
				})
				if ck.Mod == 0 {
					entries = append(entries, labBenchEntry{Name: cfgCopy.Name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				mods = append(mods, ck.Mod)

				launchCand := func(cl *cudaLayer) {
					e.setPtr(0, cl.w1.PtrW4)
					e.setPtr(1, cl.w3.PtrW4)
					e.setPtr(2, cl.w1.ScaleW4)
					e.setPtr(3, cl.w3.ScaleW4)
					e.setPtr(4, dLabXIn)
					e.setPtr(5, dLabXInSc)
					e.setPtr(6, e.dHB)
					e.setU32(7, hidden)
					e.setU32(8, dim)
					e.setU32(9, uB)
					e.launch(ck.Fn, 1, (hidden+15)/16, 1, uint32(cfgCopy.KSlices*32), 1, 1, 10)
					launchHadQuant(e.dHB, e.dXFP16, e.dXScale, hidden, uB)
				}

				// Stage 2: real-weight FFN end-to-end parity check through Prod W2!
				_ = driver.MemsetD8Async(e.dXScale, 0, 4096+uint64(B)*uint64(hidden/128)*4, e.stream)
				launchCand(cl0)
				e.launchMatVecI8Slim(cl0.w2, cudaTensor{}, e.dXFP16, e.dXScale, dCandOut, uB, 0, 1)
				candVals := readF32(dCandOut, B*int(dim))
				maxDiff, cos := compareF32Slices(refVals, candVals)
				if cos < 0.9990 || math.IsInf(maxDiff, 0) {
					entries = append(entries, labBenchEntry{
						Name: cfgCopy.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos,
						DropNote: fmt.Sprintf("PARITY FAIL (cos=%.5f maxDiff=%.3e)", cos, maxDiff),
					})
					continue
				}
				entries = append(entries, labBenchEntry{
					Name: cfgCopy.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, LaunchFn: launchCand,
				})
			}

			runLabTournament(e, evS, evE, fmt.Sprintf("Family B: Dual-GEMM GateUp+SwiGLU+Had32 (B=%d, TileN=%d)", B, tileN), prodOp, entries, 7)
		}

		runDualSuite(1, 8)
		runDualSuite(8, 8)
		runDualSuite(12, 16)
		runDualSuite(16, 16)
	}

	// =========================================================================
	// SUITE 2 (Family A): Parameterized Reg-Direct W4A8 Sweep on W2 & Wo
	// Sweeps TileM={8,16,32}, KSlices={2,4,8}, PrefetchW={false,true}, MinCTA={0,2}
	// at B=1, B=8 (TileN=8) and B=16 (TileN=16) against Production!
	// =========================================================================
	if wantSuite("reg") {
		runRegSuite := func(opLabel string, getW func(*cudaLayer) cudaTensor, B int, tileN int) {
			uB := uint32(B)
			cl0 := &e.layers[0]
			w0 := getW(cl0)
			M := uint32(w0.Rows)
			K := uint32(w0.Cols)

			// Quantize realistic F32 activations of length K into dXFP16 / dXScale
			_ = driver.MemsetD8Async(e.dXScale, 0, 4096+uint64(B)*uint64(K/128)*4, e.stream)
			if K == dim {
				e.launchRMSNormI8(e.dX, cl0.attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			} else if K == qDim {
				e.launchQuantF32ToI8(e.dQ, e.dXFP16, e.dXScale, qDim, uB)
			} else {
				// K == hidden: run prod GateUp + SwiGLU to produce realistic Had32-rotated INT8 activations!
				e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, dLabXIn, dLabXInSc, dim, eps, uB)
				if uB <= 8 {
					e.launchMatVecW4A8GateUpReg8(cl0, dLabXIn, dLabXInSc, uB)
				} else {
					e.launchMatVecW4A8GateUpReg16(cl0, dLabXIn, dLabXInSc, uB)
				}
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
			}
			_ = driver.StreamSynchronize(e.stream)

			prodOp := func(cl *cudaLayer) {
				w := getW(cl)
				if uB <= 8 {
					e.launchMatVecI8Slim(w, cudaTensor{}, e.dXFP16, e.dXScale, dRefOut, uB, 0, 1)
				} else if uB <= 16 {
					useReg := e.tunePlan.UseW2Reg16
					if opLabel == "Wo" {
						useReg = e.tunePlan.UseWoReg16
					}
					if useReg {
						e.launchMatVecI8Slim(w, cudaTensor{}, e.dXFP16, e.dXScale, dRefOut, uB, 0, 1)
					} else {
						e.launchMatVecI8SlimForceTC(w, cudaTensor{}, e.dXFP16, e.dXScale, dRefOut, uB, 0, 1)
					}
				}
			}

			prodOp(cl0)
			refVals := readF32(dRefOut, B*int(M))

			var cfgs []ptx.LabW4RegCfg
			if tileN == 8 {
				// TileM=8 (native m8n8k16, 2x CTAs, half regs!)
				for _, ks := range []int{2, 4, 8} {
					for _, mc := range []int{0, 2} {
						cfgs = append(cfgs, ptx.LabW4RegCfg{
							Name: fmt.Sprintf("reg_m8n8_k%d_u_c%d", ks, mc),
							TileM: 8, TileN: 8, KSlices: ks, UnsignedNibble: true, MinCTA: mc,
						})
					}
				}
				// TileM=16 (with and without 2-stage W4 software prefetch!)
				for _, ks := range []int{2, 4, 8} {
					for _, pf := range []bool{false, true} {
						for _, mc := range []int{0, 2} {
							pfTag := ""
							if pf {
								pfTag = "_pf"
							}
							cfgs = append(cfgs, ptx.LabW4RegCfg{
								Name: fmt.Sprintf("reg_m16n8_k%d%s_c%d", ks, pfTag, mc),
								TileM: 16, TileN: 8, KSlices: ks, UnsignedNibble: true, PrefetchW: pf, MinCTA: mc,
							})
						}
					}
				}
				// TileM=32 (2x rows per X load!)
				for _, ks := range []int{2, 4, 8} {
					for _, mc := range []int{0, 2} {
						cfgs = append(cfgs, ptx.LabW4RegCfg{
							Name: fmt.Sprintf("reg_m32n8_k%d_c%d", ks, mc),
							TileM: 32, TileN: 8, KSlices: ks, UnsignedNibble: true, MinCTA: mc,
						})
					}
				}
			} else {
				// TileN=16 (B=16)
				for _, ks := range []int{2, 4, 8} {
					for _, un := range []bool{true, false} {
						for _, mc := range []int{0, 2} {
							uTag := "u"
							if !un {
								uTag = "s"
							}
							cfgs = append(cfgs, ptx.LabW4RegCfg{
								Name: fmt.Sprintf("reg_m16n16_k%d_%s_c%d", ks, uTag, mc),
								TileM: 16, TileN: 16, KSlices: ks, UnsignedNibble: un, MinCTA: mc,
							})
						}
					}
				}
			}

			var mods []driver.Module
			defer func() {
				for _, m := range mods {
					driver.UnloadModule(m)
				}
			}()

			entries := make([]labBenchEntry, 0, len(cfgs))
			for _, cfg := range cfgs {
				cfgCopy := cfg
				ck := compileLabCandidate(cfgCopy.Name, targetSM, func(b *strings.Builder, sm int) {
					ptx.EmitLabW4RegGEMM(b, sm, cfgCopy)
				})
				if ck.Mod == 0 {
					entries = append(entries, labBenchEntry{Name: cfgCopy.Name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				mods = append(mods, ck.Mod)

				tileMU32 := uint32(cfgCopy.TileM)
				threads := uint32(cfgCopy.KSlices * 32)
				launchCand := func(cl *cudaLayer) {
					w := getW(cl)
					e.setPtr(0, w.PtrW4)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, w.ScaleW4)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, dCandOut)
					e.setPtr(5, 0)
					e.setU32(6, M)
					e.setU32(7, K)
					e.setU32(8, uB)
					e.setU32(9, 0)
					e.launch(ck.Fn, 1, (M+tileMU32-1)/tileMU32, 1, threads, 1, 1, 10)
				}

				launchCand(cl0)
				candVals := readF32(dCandOut, B*int(M))
				maxDiff, cos := compareF32Slices(refVals, candVals)
				if cos < 0.9999 || maxDiff > 5e-2 || math.IsInf(maxDiff, 0) {
					entries = append(entries, labBenchEntry{
						Name: cfgCopy.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos,
						DropNote: fmt.Sprintf("PARITY FAIL (cos=%.6f maxDiff=%.3e)", cos, maxDiff),
					})
					continue
				}
				entries = append(entries, labBenchEntry{
					Name: cfgCopy.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, LaunchFn: launchCand,
				})
			}

			runLabTournament(e, evS, evE, fmt.Sprintf("Family A: %s [%dx%d] Reg-Direct W4A8 (B=%d, TileN=%d)", opLabel, M, K, B, tileN), prodOp, entries, 7)
		}

		// Populate e.dQ once so Wo has realistic Q-like inputs
		e.launchRMSNormI8(e.dX, e.layers[0].attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 16)
		e.launchMatVecW4A8QKVReg16(&e.layers[0], e.dXFP16, e.dXScale, 16)
		_ = driver.StreamSynchronize(e.stream)

		getW2 := func(cl *cudaLayer) cudaTensor { return cl.w2 }
		getWo := func(cl *cudaLayer) cudaTensor { return cl.wo }
		runRegSuite("W2", getW2, 1, 8)
		runRegSuite("W2", getW2, 8, 8)
		runRegSuite("W2", getW2, 16, 16)
		runRegSuite("Wo", getWo, 1, 8)
		runRegSuite("Wo", getWo, 8, 8)
		runRegSuite("Wo", getWo, 16, 16)
	}

	// =========================================================================
	// SUITE 3 (Family C): Multi-Seq GQA Attention Sweep (NWarps=2/4/8, Unroll2, MinCTA)
	// =========================================================================
	if wantSuite("attn") {
		// Populate realistic Q and KV cache for layers 0..5 across all 8192 slots so every stream reads real non-zero K/V!
		e.launchRMSNormI8(e.dX, e.layers[0].attnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, 64)
		e.launchMatVecW4A8QKV64(&e.layers[0], e.dXFP16, e.dXScale, 64)
		for l := 0; l < 6 && l < len(e.layers); l++ {
			for p := 0; p < 128; p++ {
				e.launchFusedQKNormRoPEKVF16(&e.layers[l], l, e.dRopeCos, e.dRopeSin, uint32(p*64), nHeads, nKV, hd, rdim, 8192, neox, eps, 64)
			}
		}
		_ = driver.StreamSynchronize(e.stream)

		// Compile all 12 Family C candidates once and reuse across (B, seqLen) operating points!
		var attnCfgs []ptx.LabAttnCfg
		for _, nw := range []int{2, 4, 8} {
			for _, u2 := range []bool{false, true} {
				for _, mc := range []int{0, 2} {
					uTag := "u1"
					if u2 {
						uTag = "u2"
					}
					attnCfgs = append(attnCfgs, ptx.LabAttnCfg{
						Name:    fmt.Sprintf("attn_w%d_%s_c%d", nw, uTag, mc),
						NWarps:  nw,
						Unroll2: u2,
						MinCTA:  mc,
					})
				}
			}
		}
		compiled := make([]labCompiledKernel, len(attnCfgs))
		for i, cfg := range attnCfgs {
			cfgCopy := cfg
			compiled[i] = compileLabCandidate(cfgCopy.Name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabMultiSeqAttnF16(b, sm, cfgCopy)
			})
			if compiled[i].Mod != 0 {
				defer driver.UnloadModule(compiled[i].Mod)
			}
		}

		gqa := nHeads / nKV
		gTiles := (gqa + 3) / 4

		runAttnSuite := func(B int, seqLen int, seqCap int) {
			uB := uint32(B)
			hSeq := e.hSeqLens.Int32s()
			for i := 0; i < B; i++ {
				hSeq[i] = int32(seqLen)
			}
			_ = driver.MemcpyHtoDAsync(e.dSeqLens, e.hSeqLens.Ptr, uint64(B*4), e.stream)
			_ = driver.StreamSynchronize(e.stream)

			// Prod baseline: whatever prod currently dispatches for MultiSeq F16
			layerIdxMap := make(map[*cudaLayer]int, len(e.layers))
			for i := range e.layers {
				layerIdxMap[&e.layers[i]] = i
			}
			prodOp := func(cl *cudaLayer) {
				l := layerIdxMap[cl]
				e.launchAttnDecodeMultiSeqTree(l, 0, e.dSeqLens, 0, nHeads, nKV, hd, uint32(seqCap), 0, 1, e.Spec.AttnScale, uB)
			}

			// Compute Prod reference into dRefOut via copy from e.dAttnOut
			prodOp(&e.layers[0])
			refVals := readF32(e.dAttnOut, B*int(qDim))

			entries := make([]labBenchEntry, 0, len(attnCfgs))
			for i, cfg := range attnCfgs {
				ck := compiled[i]
				if ck.Mod == 0 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				nWarps := uint32(cfg.NWarps)
				launchCand := func(cl *cudaLayer) {
					l := layerIdxMap[cl]
					e.setPtr(0, e.dQ)
					e.setPtr(1, e.dKCache[l])
					e.setPtr(2, e.dVCache[l])
					e.setPtr(3, dCandOut)
					e.setPtr(4, e.dCtrl)
					e.setPtr(5, 0)
					e.setPtr(6, e.dSeqLens)
					e.setPtr(7, 0)
					e.setU32(8, nHeads)
					e.setU32(9, nKV)
					e.setU32(10, hd)
					e.setU32(11, uint32(seqCap))
					e.setU32(12, 0)
					e.setU32(13, 1)
					e.setU32(14, 0)
					e.setF32(15, e.Spec.AttnScale)
					e.launch(ck.Fn, nKV*gTiles, uB, 1, 32, nWarps, 1, 16)
				}

				launchCand(&e.layers[0])
				candVals := readF32(dCandOut, B*int(qDim))
				maxDiff, cos := compareF32Slices(refVals, candVals)
				if cos < 0.9999 || maxDiff > 5e-3 || math.IsInf(maxDiff, 0) {
					entries = append(entries, labBenchEntry{
						Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos,
						DropNote: fmt.Sprintf("PARITY FAIL (cos=%.6f maxDiff=%.3e)", cos, maxDiff),
					})
					continue
				}
				entries = append(entries, labBenchEntry{
					Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, LaunchFn: launchCand,
				})
			}

			runLabTournament(e, evS, evE, fmt.Sprintf("Family C: Multi-Seq GQA Attn (B=%d, L=%d, cap=%d)", B, seqLen, seqCap), prodOp, entries, 7)
		}

		runAttnSuite(8, 64, 512)
		runAttnSuite(32, 64, 128)
		runAttnSuite(64, 64, 64)
		runAttnSuite(32, 256, 256)
	}

	// =========================================================================
	// SUITE 4 (Family D): High-Batch (B=64) & Prefill (B=512) W4A8 TC GEMM Sweep
	// Sweeps symmetric 128M x 64N x 64K (8KB/CTA, 128-bit W4 loads, 1x cp.async!)
	// vs 64M x 128N x 64K across L2Hint, cp.async.ca vs .cg, SwizzleM, MinCTA!
	// =========================================================================
	if wantSuite("tc") {
		f16BitsToF32 := func(h uint16) float32 {
			sign := uint32(h>>15) << 31
			exp := uint32((h >> 10) & 0x1f)
			mant := uint32(h & 0x3ff)
			if exp == 0 {
				if mant == 0 {
					return math.Float32frombits(sign)
				}
				return float32(math.Ldexp(float64(mant), -24)) * (1 - 2*float32(h>>15))
			}
			if exp == 31 {
				return math.Float32frombits(sign | (0xff << 23) | (mant << 13))
			}
			return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
		}
		readF16AsF32 := func(ptr driver.DevicePtr, n int) []float32 {
			raw := make([]uint16, n)
			_ = driver.StreamSynchronize(e.stream)
			_ = driver.MemcpyDtoH(unsafe.Pointer(&raw[0]), ptr, uint64(n*2))
			out := make([]float32, n)
			for i, h := range raw {
				out[i] = f16BitsToF32(h)
			}
			return out
		}

		// Populate 512 realistic token embeddings in e.dX
		hT := e.hToks.Int32s()
		for i := 0; i < MaxPrefillBatch; i++ {
			hT[i] = int32(100 + (i*13)%3000)
		}
		_ = driver.MemcpyHtoDAsync(e.dToks, e.hToks.Ptr, uint64(MaxPrefillBatch*4), e.stream)
		e.launchEmbed(e.tokEmb, e.dToks, e.dX, dim, e.Spec.EmbedScale, uint32(MaxPrefillBatch))
		_ = driver.StreamSynchronize(e.stream)

		// Compile all Family D candidates once!
		var tcCfgs []ptx.LabW4TCCfg
		// Symmetric 128M x 64N x 64K candidates (works at BOTH B=64 and B=512!)
		for _, hint := range []string{"L2::256B", "L2::128B", ""} {
			hTag := "no"
			if hint == "L2::256B" {
				hTag = "256"
			} else if hint == "L2::128B" {
				hTag = "128"
			}
			for _, ca := range []bool{false, true} {
				aTag := "cg"
				if ca {
					aTag = "ca"
				}
				for _, swz := range []int{0, 4, 8} {
					if hint != "L2::256B" && (ca || swz == 4) {
						continue // keep sweep focused on ~18 high-value points
					}
					for _, mc := range []int{0, 2} {
						if mc == 2 && (ca || swz != 8) {
							continue
						}
						tcCfgs = append(tcCfgs, ptx.LabW4TCCfg{
							Name:     fmt.Sprintf("tc128x64_%s_%s_s%d_c%d", hTag, aTag, swz, mc),
							Tile128M: true, L2Hint: hint, AsyncCA: ca, SwizzleM: swz, MinCTA: mc,
						})
					}
				}
			}
		}
		// 64M x 128N x 64K variants (for B=512 Prefill!)
		for _, hint := range []string{"L2::256B", "L2::128B", ""} {
			hTag := "no"
			if hint == "L2::256B" {
				hTag = "256"
			} else if hint == "L2::128B" {
				hTag = "128"
			}
			for _, ca := range []bool{false, true} {
				if hint != "L2::256B" && ca {
					continue
				}
				aTag := "cg"
				if ca {
					aTag = "ca"
				}
				for _, swz := range []int{0, 8} {
					if hint != "L2::256B" && swz == 0 {
						continue
					}
					tcCfgs = append(tcCfgs, ptx.LabW4TCCfg{
						Name:     fmt.Sprintf("tc64x128_%s_%s_s%d_c0", hTag, aTag, swz),
						Tile128M: false, L2Hint: hint, AsyncCA: ca, SwizzleM: swz, MinCTA: 0,
					})
				}
			}
		}
		tcCfgs = append(tcCfgs, ptx.LabW4TCCfg{
			Name: "tc64x128_256_cg_s8_c2", Tile128M: false, L2Hint: "L2::256B", AsyncCA: false, SwizzleM: 8, MinCTA: 2,
		})

		compiledTC := make([]labCompiledKernel, len(tcCfgs))
		for i, cfg := range tcCfgs {
			cfgCopy := cfg
			compiledTC[i] = compileLabCandidate(cfgCopy.Name, targetSM, func(b *strings.Builder, sm int) {
				ptx.EmitLabW4TCF16(b, sm, cfgCopy)
			})
			if compiledTC[i].Mod != 0 {
				defer driver.UnloadModule(compiledTC[i].Mod)
			}
		}

		runTCSuite := func(opLabel string, getW func(*cudaLayer) cudaTensor, B int) {
			uB := uint32(B)
			cl0 := &e.layers[0]
			w0 := getW(cl0)
			M := uint32(w0.Rows)
			K := uint32(w0.Cols)

			if K == dim {
				e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
			} else {
				// K == hidden: generate realistic Had32 INT8 activations via Prod GateUp + SwiGLU
				e.launchRMSNormI8(e.dX, cl0.ffnNorm.Ptr, e.dXFP16, e.dXScale, dim, eps, uB)
				if uB <= 64 {
					e.launchMatVecW4A8GateUp64(cl0, e.dXFP16, e.dXScale, uB)
				} else {
					e.launchMatVecW4A8GateUp128(cl0, e.dXFP16, e.dXScale, uB)
				}
				e.launchSwiGLUI8IO(e.dHB, e.dHB2, e.dXFP16, e.dXScale, hidden, uB)
			}
			_ = driver.StreamSynchronize(e.stream)

			prodOp := func(cl *cudaLayer) {
				w := getW(cl)
				if uB <= 64 {
					e.launchMatVecI8SlimForceTC(w, cudaTensor{}, e.dXFP16, e.dXScale, dRefOut, uB, 3, 1)
				} else {
					e.launchMatVecI8Cached(w, cudaTensor{}, e.dXFP16, e.dXScale, dRefOut, uB, 3, 1)
				}
			}

			prodOp(cl0)
			refVals := readF16AsF32(dRefOut, B*int(M))

			entries := make([]labBenchEntry, 0, len(tcCfgs))
			for i, cfg := range tcCfgs {
				if B <= 64 && !cfg.Tile128M {
					continue // don't run 64x128 on B=64
				}
				ck := compiledTC[i]
				if ck.Mod == 0 {
					entries = append(entries, labBenchEntry{Name: cfg.Name, Stats: ck.Stats, DropNote: ck.ErrMsg})
					continue
				}
				tileM, tileN := uint32(64), uint32(128)
				if cfg.Tile128M {
					tileM, tileN = 128, 64
				}
				launchCand := func(cl *cudaLayer) {
					w := getW(cl)
					e.setPtr(0, w.PtrW4)
					e.setPtr(1, e.dXFP16)
					e.setPtr(2, w.ScaleW4)
					e.setPtr(3, e.dXScale)
					e.setPtr(4, dCandOut)
					e.setPtr(5, 0)
					e.setU32(6, M)
					e.setU32(7, K)
					e.setU32(8, uB)
					e.setU32(9, 3)
					e.launch(ck.Fn, (uB+tileN-1)/tileN, (M+tileM-1)/tileM, 1, 256, 1, 1, 10)
				}

				launchCand(cl0)
				candVals := readF16AsF32(dCandOut, B*int(M))
				maxDiff, cos := compareF32Slices(refVals, candVals)
				if cos < 0.9999 || maxDiff > 5e-2 || math.IsInf(maxDiff, 0) {
					entries = append(entries, labBenchEntry{
						Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos,
						DropNote: fmt.Sprintf("PARITY FAIL (cos=%.6f maxDiff=%.3e)", cos, maxDiff),
					})
					continue
				}
				entries = append(entries, labBenchEntry{
					Name: cfg.Name, Stats: ck.Stats, MaxDiff: maxDiff, Cosine: cos, LaunchFn: launchCand,
				})
			}

			runLabTournament(e, evS, evE, fmt.Sprintf("Family D: %s [%dx%d] W4A8 TC F16 (B=%d)", opLabel, M, K, B), prodOp, entries, 6)
		}

		getW1 := func(cl *cudaLayer) cudaTensor { return cl.w1 }
		getW2 := func(cl *cudaLayer) cudaTensor { return cl.w2 }
		runTCSuite("W1", getW1, 64)
		runTCSuite("W2", getW2, 64)
		runTCSuite("W1", getW1, 512)
		runTCSuite("W2", getW2, 512)
	}
}
