package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"runtime/pprof"
	"runtime/trace"
	"strings"

	"github.com/cdlus/infer/internal/backend"
	"github.com/cdlus/infer/internal/cache"
	cudadrv "github.com/cdlus/infer/internal/cuda/driver"
	cudaruntime "github.com/cdlus/infer/internal/cuda/runtime"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/opencl"
	gpuruntime "github.com/cdlus/infer/internal/gpu/runtime"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/hybrid"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/npu/npuprobe"
	"github.com/cdlus/infer/internal/npu/qnn"
	npuruntime "github.com/cdlus/infer/internal/npu/runtime"
	"github.com/cdlus/infer/internal/patch"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/scheduler"
	"github.com/cdlus/infer/internal/server"
	"github.com/cdlus/infer/internal/tokenizer"
)

func printSubcommandUsage() {
	fmt.Fprintf(os.Stderr, `infer — Zero-Allocation Pure-Go AI Inference Engine (CPU + Vulkan GPU + Hexagon NPU + Hybrid)

Subcommands (or pass flat flags directly for backward compatibility):
  infer serve [flags]   Start OpenAI-compatible HTTP SSE server (supports -models-dir hot-swap!)
  infer run   [flags]   Generate text from -prompt (default)
  infer bench [flags]   Run throughput benchmarks (-bench, -prefill-bench, -hybrid-bench, -spec-bench)
  infer train [flags]   Train a Transformer model from scratch on CUDA GPU and export to GGUF v3
  infer probe [flags]   Run hardware x model co-design probe and exit
  infer patch [flags]   Calibrate or inspect a .patch.json model patch

Examples:
  infer serve -models-dir .\models -model .\models\Qwen3-0.6B-Q8_0.gguf -device hybrid -max-seq 32768 -kv-dtype q8_0
  infer serve -model .\models\Qwen3-0.6B-Q8_0.gguf -device npu -speculate -max-seq 2048
  infer run   -model .\models\Qwen3-0.6B-Q8_0.gguf -device hybrid -prompt "Explain L1 caches briefly."
  infer bench -model .\models\Qwen3-0.6B-Q8_0.gguf -device hybrid -hybrid-bench

Flags:
`)
	flag.PrintDefaults()
}

// normalizeSubcommandArgs translates ergonomic subcommands ("serve", "run", "bench", "probe", "patch")
// into standard flags while keeping 100% backward compatibility with existing flat-flag invocations.
func normalizeSubcommandArgs(args []string) (subcmd string, flagArgs []string) {
	if len(args) == 0 || strings.HasPrefix(args[0], "-") {
		return "", args
	}
	switch strings.ToLower(args[0]) {
	case "serve", "run", "bench", "train", "probe", "patch", "help":
		return strings.ToLower(args[0]), args[1:]
	default:
		return "", args
	}
}

func main() {
	subcmd, flagArgs := normalizeSubcommandArgs(os.Args[1:])
	if subcmd == "train" {
		runTrainCommand(flagArgs)
		return
	}

	modelPath := flag.String("model", "models/SmolLM2-135M-Instruct-Q8_0.gguf", "Path to GGUF model file")
	modelsDir := flag.String("models-dir", "", "Directory of *.gguf models for multi-model hot-swap in serve mode (Open WebUI model dropdown)")
	device := flag.String("device", "auto", "Execution device: auto (prefer CUDA/GPU), cuda (NVIDIA CUDA + Graphs), gpu (Vulkan), cpu, npu (Qualcomm Hexagon NPU), or hybrid")
	hybridPrefill := flag.String("hybrid-prefill", "auto", "Hybrid prefill routing policy: auto (empirical NPU vs GPU vs CPU), npu, gpu, or cpu")
	hybridDecode := flag.String("hybrid-decode", "auto", "Hybrid decode routing policy: auto (empirical CPU vs GPU vs NPU), cpu, gpu, or npu")
	npuPowerStr := flag.String("npu-power", "burst", "Qualcomm Hexagon NPU power mode: burst (TURBO+9999us poll), balanced (NOM), or saver (SVS low-power)")
	npuDTypeStr := flag.String("npu-dtype", "auto", "Qualcomm Hexagon NPU weight precision: auto (SmartHyb A16W8), fp16, w8, or w4")
	hybridBench := flag.Bool("hybrid-bench", false, "Run head-to-head CPU-Only vs GPU-Only vs NPU-Only vs Hybrid E2E benchmark (+ Pipelined CPU||GPU if -draft-model is set)")
	kvDTypeStr := flag.String("kv-dtype", "f16", "KV cache storage precision: turbo4 (16% memory, Hadamard+Lloyd-Max+FP16 sinks), fp8 (26%, native OCP E4M3), q8_0 (28%), f16 (50%), or f32")
	kvSink := flag.Int("kv-sink", 4, "Attention-sink tokens preserved on StreamingLLM rolling KV eviction")
	kvSparse := flag.Int("kv-sparse", 0, "Quest (ICML 2024) + TidalDecode (ICLR 2025) sparse KV active token budget (e.g. 512; 0 = exact full attention)")
	prompt := flag.String("prompt", "Explain how CPU caches work in two concise sentences.", "User prompt")
	systemPrompt := flag.String("system", "You are a helpful, concise AI assistant.", "System prompt (when -chat is enabled)")
	chatMode := flag.Bool("chat", true, "Wrap prompt in auto-detected chat template")
	maxTokens := flag.Int("max-tokens", 128, "Maximum tokens to generate")
	maxSeq := flag.Int("max-seq", 2048, "Maximum KV cache sequence length")
	threads := flag.Int("threads", 0, "CPU worker threads (0 = auto; used in CPU, Hybrid, and NPU LMHead)")
	temp := flag.Float64("temp", 0.0, "Sampling temperature (0 = greedy)")
	topK := flag.Int("top-k", 40, "Top-K sampling cutoff")
	topP := flag.Float64("top-p", 0.9, "Top-P nucleus sampling cutoff")
	repPenalty := flag.Float64("rep-penalty", 1.1, "Repetition penalty (>1.0 discourages repeats)")
	seed := flag.Uint64("seed", 42, "PRNG seed")
	quickProbe := flag.Bool("quick-probe", false, "Use faster CPU hardware/model co-tuning trials")
	probeOnly := flag.Bool("probe-only", false, "Run hardware x model co-design probe and exit")
	saveHW := flag.String("save-hw", "", "Save discovered CPU HardwareProfile JSON to file")
	loadHW := flag.String("load-hw", "", "Load cached CPU HardwareProfile JSON instead of re-probing")
	noCache := flag.Bool("no-cache", false, "Bypass persistent disk cache for hardware/model co-design profiles and re-probe live")
	benchTokens := flag.Int("bench", 0, "If >0, run N decode steps in tight loop and print throughput + alloc proof")
	prefillBench := flag.Int("prefill-bench", 0, "If >0, benchmark cold prefill of N prompt tokens + long-context decode + alloc proof")
	benchReps := flag.Int("reps", 1, "Number of timed repetitions for -bench and -prefill-bench (matches llama-bench -r N)")
	batchBench := flag.Int("batch-bench", 0, "If >0, benchmark B parallel concurrent decode streams (CPU Paged or GPU 2D GEMM)")
	serveAddr := flag.String("serve", "", "Start OpenAI-compatible HTTP SSE server on addr (e.g. :8080) on CPU, GPU, NPU, or Hybrid")
	addrFlag := flag.String("addr", "", "Alias for -serve when using 'infer serve' subcommand (default :8080)")
	maxBatch := flag.Int("max-batch", 16, "Maximum concurrent sequences in -serve / -radix-bench continuous batching scheduler")
	maxKVTokens := flag.Int("max-kv-tokens", 4096, "Total PagedKV pool capacity in tokens for -serve / -radix-bench")
	radixBench := flag.Bool("radix-bench", false, "Benchmark concurrent B=8 Continuous Batching + RadixAttention shared-prefix KV reuse")
	specBench := flag.Bool("spec-bench", false, "Benchmark lossless single-stream Speculative Decoding vs baseline decode (GPU or NPU AR-8)")
	loopBench := flag.Bool("loop-bench", false, "Benchmark ALL lossless looping-speculative decoders (GPU)")
	openclBench := flag.Bool("opencl-bench", false, "Probe & benchmark built-in Qualcomm Adreno OpenCL 3.0 and exit")
	speculate := flag.Bool("speculate", false, "Enable lossless Speculative Decoding during generation/serving (GPU or NPU AR-8)")
	specMode := flag.String("spec-mode", "hybrid", "Lossless GPU speculative mode when -speculate is set: suffix, lookup, jacobi, layerskip, loop, or hybrid")
	patchPath := flag.String("patch", "", "Path to optional .patch.json model patch (auto-discovers <model>.patch.json if omitted)")
	noRepack := flag.Bool("no-repack", false, "Disable load-time 16B Row-SOA16 weight repacking patch (for A/B benchmarks)")
	repackIQ4 := flag.Bool("repack-iq4", false, "Enable load-time lossless IQ4_NL/IQ4_XS -> Q8_0_SOA16 codebook expansion patch")
	calibratePatch := flag.String("calibrate-patch", "", "Auto-calibrate Layer-Skip sensitivity on GPU and save reusable .patch.json to this path")
	skipFrac := flag.Float64("skip-frac", 0.25, "Target fraction of layers to skip during -calibrate-patch (e.g. 0.20..0.40)")
	draftModelPath := flag.String("draft-model", "", "Optional smaller/faster GGUF draft model for dual-model lossless Speculative Decoding")
	tealTau := flag.Float64("teal", 0.0, "Optional TEAL (ICLR 2025) CUDA activation-sparsity RMS threshold (0 = exact dense; e.g. 0.40..0.75)")
	tealMode := flag.String("teal-mode", "auto", "TEAL CUDA execution mode when -teal > 0: auto (empirical GPU benchmark), fused, or mpk")
	rsparseRank := flag.Int("rsparse", 0, "Optional R-Sparse (ICLR 2025) low-rank SVD residual rank on top of -teal (0 = off; e.g. 32)")
	prefixBench := flag.Bool("prefix-bench", false, "Benchmark cold prefill vs KV prefix-cache hit reuse")
	cpuProf := flag.String("cpuprofile", "", "Write CPU pprof profile to file")
	memProf := flag.String("memprofile", "", "Write heap/alloc pprof profile to file")
	traceFile := flag.String("trace", "", "Write Go execution trace to file")

	flag.Usage = printSubcommandUsage
	if subcmd == "help" {
		printSubcommandUsage()
		return
	}
	if err := flag.CommandLine.Parse(flagArgs); err != nil {
		os.Exit(2)
	}

	// Apply subcommand defaults when user used 'infer <subcmd> ...'
	switch subcmd {
	case "serve":
		if *serveAddr == "" {
			if *addrFlag != "" {
				*serveAddr = *addrFlag
			} else {
				*serveAddr = ":8080"
			}
		}
	case "probe":
		*probeOnly = true
	case "bench":
		if *benchTokens == 0 && *prefillBench == 0 && *batchBench == 0 && !*hybridBench && !*specBench && !*loopBench && !*radixBench && !*prefixBench && !*openclBench {
			*benchTokens = 64
		}
	}
	if *serveAddr == "" && *addrFlag != "" {
		*serveAddr = *addrFlag
	}

	if *openclBench {
		if !opencl.Available() {
			fatal("native OpenCL GPU unavailable on this host")
		}
		oclCtx, err := opencl.Init()
		if err != nil {
			fatal("opencl init: %v", err)
		}
		defer oclCtx.Close()
		rep, err := oclCtx.RunBenchmarkSuite()
		if err != nil {
			fatal("opencl benchmark: %v", err)
		}
		fmt.Print(rep.String())
		return
	}

	kvDType := kvcache.DTypeF16
	switch strings.ToLower(*kvDTypeStr) {
	case "turbo4", "tq4", "turbo":
		kvDType = kvcache.DTypeTurbo4
	case "fp8", "e4m3", "fp8_e4m3":
		kvDType = kvcache.DTypeFP8
	case "q8_0", "q8":
		kvDType = kvcache.DTypeQ8_0
	case "f16", "fp16":
		kvDType = kvcache.DTypeF16
	case "f32", "fp32":
		kvDType = kvcache.DTypeF32
	default:
		fatal("invalid -kv-dtype %q (expected turbo4, fp8, q8_0, f16, or f32)", *kvDTypeStr)
	}

	if *traceFile != "" {
		tf, err := os.Create(*traceFile)
		if err != nil {
			fatal("create trace file: %v", err)
		}
		if err := trace.Start(tf); err != nil {
			fatal("start trace: %v", err)
		}
		defer func() {
			trace.Stop()
			tf.Close()
		}()
	}

	npuPower, err := qnn.ParsePowerMode(*npuPowerStr)
	if err != nil {
		fatal("%v", err)
	}
	npuPrec, err := npuruntime.ParsePrecision(*npuDTypeStr)
	if err != nil {
		fatal("%v", err)
	}

	cacheDir := ""
	if !*noCache {
		cacheDir = cache.DefaultDir()
	} else {
		_ = os.Setenv("GO_INFER_NO_CACHE", "1")
	}

	// Multi-model hot-swap OpenAI server mode (-serve + -models-dir)
	if *serveAddr != "" && *modelsDir != "" {
		runMultiModelServe(serveOptions{
			addr:          *serveAddr,
			modelPath:     *modelPath,
			modelsDir:     *modelsDir,
			device:        *device,
			hybridPrefill: strings.ToLower(*hybridPrefill),
			hybridDecode:  strings.ToLower(*hybridDecode),
			npuPower:      npuPower,
			npuPrec:       npuPrec,
			kvDType:       kvDType,
			kvSink:        *kvSink,
			kvSparse:      *kvSparse,
			maxSeq:        *maxSeq,
			threads:       *threads,
			seed:          *seed,
			speculate:     *speculate,
			maxBatch:      *maxBatch,
			maxKVTokens:   *maxKVTokens,
			cacheDir:      cacheDir,
			quickProbe:    *quickProbe,
			patchPath:     *patchPath,
			noRepack:      *noRepack,
			repackIQ4:     *repackIQ4,
		})
		return
	}

	// Fast exit for -device npu -probe-only (no model file required!)
	if strings.ToLower(*device) == "npu" && *probeOnly {
		if !qnn.Available() {
			fatal("NPU mode requested but Qualcomm QNN HTP NPU is unavailable on this host")
		}
		sess, err := qnn.Open(npuPower)
		if err != nil {
			fatal("open NPU session: %v", err)
		}
		defer sess.Close()
		prof, err := npuprobe.Probe(sess, npuprobe.Options{Quick: *quickProbe})
		if err != nil {
			fatal("probe NPU: %v", err)
		}
		fmt.Fprint(os.Stderr, prof.Summary())
		return
	}

	// Resolve composable ModelPatch (explicit -patch, sidecar <model>.patch.json, or default SOA16)
	var modelPatch *patch.ModelPatch
	if *patchPath != "" {
		p, err := patch.LoadFile(*patchPath)
		if err != nil {
			fatal("%v", err)
		}
		modelPatch = p
	} else if p, foundPath, err := patch.AutoDiscover(*modelPath); err == nil && p != nil {
		modelPatch = p
		fmt.Fprintf(os.Stderr, "Auto-loaded sidecar model patch: %s (%s)\n", foundPath, p.Summary())
	} else {
		modelPatch = patch.Default()
	}
	if *noRepack {
		modelPatch.RepackSOA16 = false
		modelPatch.RepackIQ4ToQ8 = false
	}
	if *repackIQ4 {
		modelPatch.RepackIQ4ToQ8 = true
	}
	modelPatch.Normalize()

	// Open zero-copy mmap'd GGUF model
	gf, err := gguf.Open(*modelPath)
	if err != nil {
		fatal("open model %s: %v", *modelPath, err)
	}
	defer gf.Close()

	var totalWeightBytes uint64
	for _, ti := range gf.TensorList {
		totalWeightBytes += uint64(len(ti.Data))
	}

	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		fatal("load tokenizer: %v", err)
	}

	useCUDA := false
	useGPU := false
	useNPU := false
	useHybrid := false
	devMode := strings.ToLower(*device)
	if *hybridBench {
		devMode = "hybrid"
	}
	switch devMode {
	case "cuda":
		if !cudadrv.Available() {
			fatal("CUDA mode requested but no NVIDIA CUDA GPU/driver is available on this host")
		}
		useCUDA = true
	case "hybrid":
		if !vk.Available() && !qnn.Available() {
			fatal("hybrid mode requested but neither Vulkan GPU nor Qualcomm Hexagon NPU is available on this host")
		}
		useHybrid = true
	case "npu":
		if !qnn.Available() {
			fatal("NPU mode requested but Qualcomm QNN HTP NPU is unavailable on this host")
		}
		useNPU = true
	case "gpu":
		if !vk.Available() {
			fatal("GPU mode requested but Vulkan compute driver is unavailable on this host")
		}
		useGPU = true
	case "cpu":
		useGPU = false
	default:
		if cudadrv.Available() {
			useCUDA = true
		} else {
			useGPU = vk.Available()
		}
	}

	var be backend.Backend
	var cudaEng *cudaruntime.Engine
	var gpuEng *gpuruntime.Engine
	var npuEng *npuruntime.Engine
	var hybEng *hybrid.Engine
	var cpuEng *engine.Engine
	var cpuPool *pool.Pool

	if useCUDA {
		tLoad := hires.NowNs()
		cudaEng, err = cudaruntime.Load(gf, cudaruntime.Options{
			MaxSeqLen:      *maxSeq,
			KVDType:        kvDType,
			KVSparseBudget: *kvSparse,
			Seed:           *seed,
			TEAL:           float32(*tealTau),
			TEALMode:       *tealMode,
			RSparseRank:    *rsparseRank,
		})
		if err != nil {
			if devMode == "cuda" {
				fatal("init CUDA runtime: %v", err)
			}
			fmt.Fprintf(os.Stderr, "CUDA init failed (%v), falling back\n", err)
			useCUDA = false
			useGPU = vk.Available()
		} else {
			defer cudaEng.Close()
			loadMs := float64(hires.NowNs()-tLoad) / 1e6
			fmt.Fprintf(os.Stderr, "%s (loaded in %.0f ms)\n\n", cudaEng.Summary(), loadMs)
			be = cudaEng
		}
	}

	if useHybrid {
		tLoad := hires.NowNs()
		hybEng, err = hybrid.Load(gf, hybrid.Options{
			MaxSeqLen:       *maxSeq,
			KVDType:         kvDType,
			SinkTokens:      *kvSink,
			QuestBudget:     *kvSparse,
			Seed:            *seed,
			Threads:         *threads,
			QuickProbe:      true,
			PrefillPolicy:   strings.ToLower(*hybridPrefill),
			DecodePolicy:    strings.ToLower(*hybridDecode),
			CacheDir:        cacheDir,
			NPUPower:        npuPower,
			NPUPrecision:    npuPrec,
			LoadAllForBench: *hybridBench,
			Patch:           modelPatch,
		})
		if err != nil {
			fatal("init Hybrid runtime: %v", err)
		}
		defer hybEng.Close()
		loadMs := float64(hires.NowNs()-tLoad) / 1e6
		if hybEng.NPU != nil {
			fmt.Fprintln(os.Stderr, hybEng.NPU.NPUProfile.Summary())
			fmt.Fprintln(os.Stderr, hybEng.NPU.Summary())
		}
		if hybEng.GPU != nil {
			fmt.Fprintln(os.Stderr, hybEng.GPU.GPUProfile.Summary())
			fmt.Fprintln(os.Stderr, hybEng.GPU.ModelProfile.Summary())
		}
		fmt.Fprintln(os.Stderr, hybEng.Profile.Summary())
		st := hybEng.KVStats()
		fmt.Fprintf(os.Stderr, "Hybrid Runtime Ready in %.0f ms: %s Prefill + 0-alloc KV Handoff -> %s Decode | KV=%s (%.2f MiB, maxSeq=%d)\n\n",
			loadMs, strings.ToUpper(hybEng.Profile.PrefillDevice), strings.ToUpper(hybEng.Profile.DecodeDevice),
			kvDType, float64(st.BytesTotal)/(1<<20), hybEng.GetMaxSeqLen())
		be = hybEng
		gpuEng = hybEng.GPU
		npuEng = hybEng.NPU
	} else if useNPU {
		tLoad := hires.NowNs()
		npuEng, err = npuruntime.Load(gf, npuruntime.Options{
			MaxSeqLen:    *maxSeq,
			SinkTokens:   *kvSink,
			PrefillBatch: 0,
			PowerMode:    npuPower,
			Precision:    npuPrec,
			CacheDir:     cacheDir,
			Seed:         *seed,
			Threads:      *threads,
			QuickProbe:   *quickProbe,
		})
		if err != nil {
			fatal("init NPU runtime: %v", err)
		}
		defer npuEng.Close()
		loadMs := float64(hires.NowNs()-tLoad) / 1e6
		fmt.Fprintln(os.Stderr, npuEng.NPUProfile.Summary())
		fmt.Fprintf(os.Stderr, "%s (loaded in %.0f ms)\n\n", npuEng.Summary(), loadMs)
		be = npuEng
	} else if useGPU {
		tLoad := hires.NowNs()
		gpuEng, err = gpuruntime.Load(gf, gpuruntime.Options{
			MaxSeqLen:  *maxSeq,
			KVDType:    kvDType,
			SinkTokens: *kvSink,
			Seed:       *seed,
			CacheDir:   cacheDir,
			Patch:      modelPatch,
		})
		if err != nil {
			if strings.ToLower(*device) == "gpu" {
				fatal("init GPU runtime: %v", err)
			}
			fmt.Fprintf(os.Stderr, "GPU init failed (%v), falling back to CPU backend\n", err)
			useGPU = false
		} else {
			defer gpuEng.Close()
			loadMs := float64(hires.NowNs()-tLoad) / 1e6
			fmt.Fprintln(os.Stderr, gpuEng.GPUProfile.Summary())
			fmt.Fprintln(os.Stderr, gpuEng.ModelProfile.Summary())
			st := gpuEng.KVStats()
			fmt.Fprintf(os.Stderr, "GPU Runtime Ready in %.0f ms: %d synthesized SPIR-V pipelines | Patch=[%s] | KV Cache=%s (%.2f MiB, maxSeq=%d, sinks=%d)\n\n",
				loadMs, gpuEng.CompiledPipelineCount(), gpuEng.Patch.Summary(), kvDType, float64(st.BytesTotal)/(1<<20), gpuEng.MaxSeqLen, gpuEng.SinkTokens)
			be = gpuEng
		}
	}

	if !useCUDA && !useGPU && !useNPU && !useHybrid {
		cpuPool = pool.New(*threads)
		defer cpuPool.Close()

		var hw *hwprobe.HardwareProfile
		if *loadHW != "" {
			hw, err = hwprobe.LoadJSON(*loadHW)
			if err != nil {
				fatal("load hardware profile %s: %v", *loadHW, err)
			}
		} else {
			hw = cache.LoadOrProbeHW(cacheDir, cpuPool, *threads, *quickProbe)
		}
		if *saveHW != "" {
			if err := hw.SaveJSON(*saveHW); err != nil {
				fatal("save hardware profile: %v", err)
			}
		}
		fmt.Fprintln(os.Stderr, hw.Summary())

		mp := cache.LoadOrProbeModel(cacheDir, *threads, gf, hw, cpuPool, *quickProbe)
		fmt.Fprintln(os.Stderr, mp.Summary())

		plan, err := planner.Compile(gf, hw, mp, *maxSeq)
		if err != nil {
			fatal("compile plan: %v", err)
		}
		fmt.Fprintln(os.Stderr, plan.Summary())

		if *probeOnly {
			return
		}

		cpuEng, err = engine.NewWithOptions(plan, cpuPool, engine.Options{
			Seed:        *seed,
			KVDType:     kvDType,
			SinkTokens:  *kvSink,
			QuestBudget: *kvSparse,
		})
		if err != nil {
			fatal("init CPU engine: %v", err)
		}
		st := cpuEng.KVStats()
		fmt.Fprintf(os.Stderr, "CPU Arena: %.2f MiB (used %.2f MiB, 64B aligned) | KV Cache=%s (%.2f MiB, maxSeq=%d, sinks=%d)\n\n",
			float64(cpuEng.Arena.Capacity())/(1<<20), float64(cpuEng.Arena.Used())/(1<<20),
			kvDType, float64(st.BytesTotal)/(1<<20), plan.MaxSeqLen, *kvSink)
		be = cpuEng
	} else if *probeOnly {
		return
	}

	if *cpuProf != "" {
		cf, err := os.Create(*cpuProf)
		if err != nil {
			fatal("create cpuprofile: %v", err)
		}
		if err := pprof.StartCPUProfile(cf); err != nil {
			fatal("start cpuprofile: %v", err)
		}
		defer func() {
			pprof.StopCPUProfile()
			cf.Close()
		}()
	}

	arch, _ := gf.GetString("general.architecture")
	if *calibratePatch != "" {
		if gpuEng == nil {
			fatal("-calibrate-patch requires GPU backend")
		}
		calIDs := tok.Encode(*prompt, true)
		tCal := hires.NowNs()
		ls := gpuEng.CalibrateLayerSkip(calIDs, *skipFrac, 4)
		calMs := float64(hires.NowNs()-tCal) / 1e6
		outP := *gpuEng.Patch
		outP.LayerSkip = *ls
		if outP.Speculate.Mode == "" {
			outP.Speculate.Mode = "hybrid"
		}
		if err := patch.SaveFile(*calibratePatch, &outP); err != nil {
			fatal("save calibrated patch: %v", err)
		}
		fmt.Printf("Calibrated Layer-Skip Patch in %.1f ms -> saved %s\n", calMs, *calibratePatch)
		fmt.Printf("  Skip %d/%d layers: %v (draftK=%d)\n", len(ls.SkipLayers), gpuEng.NLayers, ls.SkipLayers, ls.DraftK)
		return
	}

	if *serveAddr != "" {
		modelID := filepath.Base(*modelPath)
		var runner server.Runner
		var closeRunner func()
		var modeDesc string

		if cpuEng != nil {
			if *speculate && cpuEng.CanBatchVerifyCPU() {
				cpuEng.EnsureSpeculator()
				devName := fmt.Sprintf("CPU (%dT SMMLA Speculative + Prefix KV)", cpuPool.MaxWorkers())
				er := server.NewEngineRunner(cpuEng, tok, "cpu", devName)
				er.EnableSpeculative(cpuEng)
				runner = er
				modeDesc = fmt.Sprintf("model=%s, device=%s, max_seq=%d, kv=%s, prefix_kv=enabled", modelID, devName, cpuEng.Plan.MaxSeqLen, kvDType)
			} else {
				sched, err := scheduler.New(cpuEng, tok, scheduler.Config{
					MaxBatchSize:         *maxBatch,
					ChunkedPrefillTokens: 128,
					MaxTotalTokens:       *maxKVTokens,
					KVDType:              kvDType,
					BaseSeed:             *seed,
				})
				if err != nil {
					fatal("init scheduler: %v", err)
				}
				closeRunner = sched.Close
				devName := fmt.Sprintf("CPU (%dT Continuous Batching + RadixAttention)", cpuPool.MaxWorkers())
				runner = server.NewSchedulerRunner(sched, devName, cpuEng.Plan.MaxSeqLen)
				modeDesc = fmt.Sprintf("model=%s, device=%s, max_batch=%d, paged_kv=%d tokens, RadixAttention=enabled",
					modelID, devName, *maxBatch, *maxKVTokens)
			}
		} else if hybEng != nil {
			specTag := ""
			if *speculate {
				if err := hybEng.PrepareSpeculative(); err != nil {
					fmt.Fprintf(os.Stderr, "warning: hybrid speculative init skipped (%v)\n", err)
				} else if hybEng.Profile.DecodeDevice == "cpu" && hybEng.CPU.CanBatchVerifyCPU() {
					specTag = ", SMMLA Spec"
				} else if hybEng.Profile.DecodeDevice == "npu" && hybEng.NPU != nil {
					specTag = fmt.Sprintf(", AR-%d Spec", hybEng.NPU.VerifyBatch)
				}
			}
			devName := fmt.Sprintf("Hybrid (%s Prefill -> %s Decode, KV=%s%s)",
				strings.ToUpper(hybEng.Profile.PrefillDevice), strings.ToUpper(hybEng.Profile.DecodeDevice), kvDType, specTag)
			er := server.NewEngineRunner(hybEng, tok, "hybrid", devName)
			if *speculate && specTag != "" {
				er.EnableSpeculative(hybEng)
			}
			runner = er
			modeDesc = fmt.Sprintf("model=%s, device=%s, max_seq=%d, kv=%s, prefix_kv=enabled", modelID, devName, hybEng.GetMaxSeqLen(), kvDType)
		} else if npuEng != nil {
			specTag := ""
			if err := npuEng.PrepareWarmPrefill(); err != nil {
				fmt.Fprintf(os.Stderr, "warning: NPU warm prefill preload skipped: %v\n", err)
			}
			if *speculate {
				if err := npuEng.PrepareVerify(); err != nil {
					fatal("prepare NPU AR-8 verify graph: %v", err)
				}
				specTag = fmt.Sprintf(", AR-%d Spec", npuEng.VerifyBatch)
			}
			devName := fmt.Sprintf("%s NPU (%s, %s%s, Rolling Sinks=%d)",
				npuEng.Session.PlatformInfo().ArchString(), strings.ToUpper(string(npuEng.DecodePrec)), npuEng.Session.PowerMode(), specTag, npuEng.SinkTokens)
			er := server.NewEngineRunner(npuEng, tok, "npu", devName)
			if *speculate {
				er.EnableSpeculative(npuEng)
			}
			_ = npuEng.Forward(0, 0)
			npuEng.ResetKV()
			runner = er
			modeDesc = fmt.Sprintf("model=%s, device=%s, max_seq=%d, rolling_kv=%v, prefix_kv=enabled", modelID, devName, npuEng.MaxSeqLen, npuEng.SupportsRollingKV())
		} else if gpuEng != nil {
			devName := fmt.Sprintf("GPU (%s)", gpuEng.GPUProfile.DeviceName)
			runner = server.NewEngineRunner(gpuEng, tok, "gpu", devName)
			modeDesc = fmt.Sprintf("model=%s, device=%s, max_seq=%d, prefix_kv=enabled", modelID, devName, gpuEng.MaxSeqLen)
		} else {
			fatal("-serve: no active inference backend initialized")
		}
		if closeRunner != nil {
			defer closeRunner()
		}
		srv := server.NewWithRunner(runner, tok, modelID, arch)
		listenAndServeHTTP(srv, *serveAddr, modeDesc)
		return
	}

	if *radixBench {
		if cpuEng == nil {
			fatal("-radix-bench requires CPU continuous-batching engine (use -device cpu or auto)")
		}
		runRadixBatchBenchmark(cpuEng, tok, arch, *maxBatch, *maxKVTokens, kvDType, *seed)
	} else if *hybridBench {
		runHybridBenchmark(hybEng, tok, arch, *draftModelPath, *maxTokens, kvDType, *kvSink, *seed)
	} else if *loopBench {
		if gpuEng == nil {
			fatal("-loop-bench requires GPU backend")
		}
		runLoopSpecBenchmark(gpuEng, tok, arch, *skipFrac)
	} else if *specBench {
		if cudaEng != nil {
			runSpecBenchmarkCUDA(cudaEng, *draftModelPath, tok, arch, *maxTokens, kvDType, *seed)
		} else if hybEng != nil {
			runSpecBenchmarkCPUOrHybrid(hybEng, fmt.Sprintf("Hybrid (%s->%s)", strings.ToUpper(hybEng.Profile.PrefillDevice), strings.ToUpper(hybEng.Profile.DecodeDevice)), tok, arch)
		} else if cpuEng != nil {
			runSpecBenchmarkCPUOrHybrid(cpuEng, fmt.Sprintf("CPU (%dT SMMLA)", cpuPool.MaxWorkers()), tok, arch)
		} else if gpuEng != nil {
			runSpecBenchmark(gpuEng, tok, arch)
		} else if npuEng != nil {
			runSpecBenchmarkNPU(npuEng, tok, arch)
		} else {
			fatal("-spec-bench requires CUDA, CPU, Hybrid, GPU, or NPU backend")
		}
	} else if *batchBench > 0 {
		if cudaEng != nil {
			if *speculate {
				runBatchSpecBenchmarkCUDA(cudaEng, tok, *batchBench, *benchReps)
			} else {
				runBatchDecodeBenchmarkCUDA(cudaEng, totalWeightBytes, *batchBench, *benchReps)
			}
		} else if gpuEng != nil {
			runBatchDecodeBenchmark(gpuEng, totalWeightBytes, *batchBench)
		} else if cpuEng != nil {
			runBatchDecodeBenchmarkCPU(cpuEng, *batchBench, *benchReps)
		} else {
			fatal("-batch-bench requires CUDA, CPU, or GPU engine")
		}
	} else if *prefillBench > 0 {
		runPrefillBenchmark(be, gpuEng, npuEng, hybEng, *prefillBench, *benchReps)
	} else if *prefixBench {
		runPrefixBenchmark(be, tok, *systemPrompt)
	} else if *benchTokens > 0 {
		runBenchmark(be, gpuEng, npuEng, hybEng, totalWeightBytes, *benchTokens, *benchReps)
	} else {
		var draftEng *gpuruntime.Engine
		var draftCUDA *cudaruntime.Engine
		var draftCPU *engine.Engine
		var draftCPUPool *pool.Pool
		if *draftModelPath != "" && cudaEng != nil {
			dgf, err := gguf.Open(*draftModelPath)
			if err != nil {
				fatal("open CUDA draft model %s: %v", *draftModelPath, err)
			}
			defer dgf.Close()
			draftCUDA, err = cudaruntime.Load(dgf, cudaruntime.Options{
				MaxSeqLen: cudaEng.GetMaxSeqLen(),
				KVDType:   kvDType,
				Seed:      *seed,
			})
			if err != nil {
				fatal("load draft CUDA engine: %v", err)
			}
			defer draftCUDA.Close()
		} else if *draftModelPath != "" && (hybEng != nil || npuEng != nil) {
			dgf, err := gguf.Open(*draftModelPath)
			if err != nil {
				fatal("open draft model %s: %v", *draftModelPath, err)
			}
			defer dgf.Close()
			dThreads := runtime.NumCPU() - 2
			if dThreads > 8 {
				dThreads = 8
			}
			if dThreads < 2 {
				dThreads = 2
			}
			draftCPUPool = pool.New(dThreads)
			defer draftCPUPool.Close()
			dhw := hwprobe.Probe(draftCPUPool, hwprobe.Options{Quick: true, MaxThreads: dThreads})
			dmp := modelprobe.Analyze(dgf, dhw, draftCPUPool, modelprobe.Options{Quick: true})
			draftMaxSeq := *maxSeq
			if hybEng != nil {
				draftMaxSeq = hybEng.GetMaxSeqLen()
			} else if npuEng != nil {
				draftMaxSeq = npuEng.GetMaxSeqLen()
			}
			dPlan, err := planner.Compile(dgf, dhw, dmp, draftMaxSeq)
			if err != nil {
				fatal("compile CPU draft plan: %v", err)
			}
			draftCPU, err = engine.NewWithOptions(dPlan, draftCPUPool, engine.Options{
				Seed:       *seed,
				KVDType:    kvDType,
				SinkTokens: *kvSink,
			})
			if err != nil {
				fatal("init CPU draft engine: %v", err)
			}
		} else if *draftModelPath != "" && gpuEng != nil {
			dgf, err := gguf.Open(*draftModelPath)
			if err != nil {
				fatal("open draft model %s: %v", *draftModelPath, err)
			}
			defer dgf.Close()
			draftEng, err = gpuruntime.Load(dgf, gpuruntime.Options{
				MaxSeqLen:  *maxSeq,
				KVDType:    kvDType,
				SinkTokens: *kvSink,
				Seed:       *seed,
				GPUProfile: gpuEng.GPUProfile,
			})
			if err != nil {
				fatal("load draft GPU engine: %v", err)
			}
			defer draftEng.Close()
		}
		effSpecMode := strings.ToLower(*specMode)
		if !*speculate && modelPatch.Speculate.Mode != "" && modelPatch.Speculate.Mode != "none" {
			*speculate = true
			effSpecMode = strings.ToLower(modelPatch.Speculate.Mode)
		}
		runGenerate(be, cudaEng, gpuEng, npuEng, hybEng, draftCUDA, draftEng, draftCPU, tok, arch, *prompt, *systemPrompt, *chatMode, *maxTokens, *speculate, effSpecMode, engine.SampleParams{
			Temperature: float32(*temp),
			TopK:        *topK,
			TopP:        float32(*topP),
			RepPenalty:  float32(*repPenalty),
		})
	}

	if *memProf != "" {
		mf, err := os.Create(*memProf)
		if err != nil {
			fatal("create memprofile: %v", err)
		}
		runtime.GC()
		if err := pprof.WriteHeapProfile(mf); err != nil {
			fatal("write memprofile: %v", err)
		}
		mf.Close()
	}
}

func fatal(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "error: "+format+"\n", args...)
	os.Exit(1)
}
