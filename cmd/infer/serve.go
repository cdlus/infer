package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"strings"

	"github.com/cdlus/infer/internal/cache"
	cudadrv "github.com/cdlus/infer/internal/cuda/driver"
	cudaruntime "github.com/cdlus/infer/internal/cuda/runtime"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	gpuruntime "github.com/cdlus/infer/internal/gpu/runtime"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hybrid"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/npu/qnn"
	npuruntime "github.com/cdlus/infer/internal/npu/runtime"
	"github.com/cdlus/infer/internal/patch"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/scheduler"
	"github.com/cdlus/infer/internal/server"
	"github.com/cdlus/infer/internal/tokenizer"
)

type serveOptions struct {
	addr          string
	modelPath     string
	modelsDir     string
	device        string
	hybridPrefill string
	hybridDecode  string
	npuPower      qnn.PowerMode
	npuPrec       npuruntime.Precision
	kvDType       kvcache.DType
	kvSink        int
	kvSparse      int
	maxSeq        int
	threads       int
	seed          uint64
	speculate     bool
	maxBatch      int
	maxKVTokens   int
	cacheDir      string
	quickProbe    bool
	patchPath     string
	noRepack      bool
	repackIQ4     bool
}

func resolvePatchForModel(modelPath string, opt serveOptions) *patch.ModelPatch {
	var p *patch.ModelPatch
	if opt.patchPath != "" {
		lp, err := patch.LoadFile(opt.patchPath)
		if err == nil {
			p = lp
		}
	} else if ap, _, err := patch.AutoDiscover(modelPath); err == nil && ap != nil {
		p = ap
	}
	if p == nil {
		p = patch.Default()
	}
	if opt.noRepack {
		p.RepackSOA16 = false
		p.RepackIQ4ToQ8 = false
	}
	if opt.repackIQ4 {
		p.RepackIQ4ToQ8 = true
	}
	p.Normalize()
	return p
}

// buildServerRunner loads a single GGUF file onto the configured accelerator backend
// and wraps it in a server.Runner with a clean closeFn for hot-swapping or shutdown.
func buildServerRunner(modelPath string, opt serveOptions) (server.Runner, *tokenizer.Tokenizer, string, func(), error) {
	gf, err := gguf.Open(modelPath)
	if err != nil {
		return nil, nil, "", nil, fmt.Errorf("open %s: %w", modelPath, err)
	}
	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		_ = gf.Close()
		return nil, nil, "", nil, fmt.Errorf("tokenizer: %w", err)
	}
	arch, _ := gf.GetString("general.architecture")
	modelPatch := resolvePatchForModel(modelPath, opt)
	tLoad := hires.NowNs()

	devMode := strings.ToLower(opt.device)
	switch devMode {
	case "hybrid":
		if vk.Available() || qnn.Available() {
			he, herr := hybrid.Load(gf, hybrid.Options{
				MaxSeqLen:     opt.maxSeq,
				KVDType:       opt.kvDType,
				SinkTokens:    opt.kvSink,
				QuestBudget:   opt.kvSparse,
				Seed:          opt.seed,
				Threads:       opt.threads,
				QuickProbe:    true,
				PrefillPolicy: opt.hybridPrefill,
				DecodePolicy:  opt.hybridDecode,
				CacheDir:      opt.cacheDir,
				NPUPower:      opt.npuPower,
				NPUPrecision:  opt.npuPrec,
				Patch:         modelPatch,
			})
			if herr == nil {
				loadMs := float64(hires.NowNs()-tLoad) / 1e6
				st := he.KVStats()
				fmt.Fprintf(os.Stderr, "Hybrid Ready in %.0f ms: %s | KV=%s (%.1f MiB, maxSeq=%d)\n",
					loadMs, he.Profile.Summary(), opt.kvDType, float64(st.BytesTotal)/(1<<20), he.GetMaxSeqLen())
				specTag := ""
				if opt.speculate {
					if err := he.PrepareSpeculative(); err != nil {
						fmt.Fprintf(os.Stderr, "warning: hybrid speculative init skipped (%v)\n", err)
					} else if he.Profile.DecodeDevice == "cpu" && he.CPU.CanBatchVerifyCPU() {
						specTag = ", SMMLA Spec"
					} else if he.Profile.DecodeDevice == "npu" && he.NPU != nil {
						specTag = fmt.Sprintf(", AR-%d Spec", he.NPU.VerifyBatch)
					}
				}
				devName := fmt.Sprintf("Hybrid (%s Prefill -> %s Decode, KV=%s%s)",
					strings.ToUpper(he.Profile.PrefillDevice), strings.ToUpper(he.Profile.DecodeDevice), opt.kvDType, specTag)
				r := server.NewEngineRunner(he, tok, "hybrid", devName)
				if opt.speculate && specTag != "" {
					r.EnableSpeculative(he)
				}
				return r, tok, arch, func() {
					he.Close()
					_ = gf.Close()
				}, nil
			}
			// Graceful fallback to CPU when model isn't supported on GPU/NPU (e.g. during hot-swap)
			fmt.Fprintf(os.Stderr, "warning: hybrid init failed for %s (%v), falling back to CPU\n", filepath.Base(modelPath), herr)
		}

	case "npu":
		if qnn.Available() {
			ne, nerr := npuruntime.Load(gf, npuruntime.Options{
				MaxSeqLen:  opt.maxSeq,
				SinkTokens: opt.kvSink,
				PowerMode:  opt.npuPower,
				Precision:  opt.npuPrec,
				CacheDir:   opt.cacheDir,
				Seed:       opt.seed,
				Threads:    opt.threads,
				QuickProbe: opt.quickProbe,
			})
			if nerr == nil {
				if err := ne.PrepareWarmPrefill(); err != nil {
					fmt.Fprintf(os.Stderr, "warning: NPU warm prefill preload skipped: %v\n", err)
				}
				specTag := ""
				if opt.speculate {
					if err := ne.PrepareVerify(); err != nil {
						fmt.Fprintf(os.Stderr, "warning: NPU AR-8 verify skipped (%v)\n", err)
					} else {
						specTag = fmt.Sprintf(", AR-%d Spec", ne.VerifyBatch)
					}
				}
				devName := fmt.Sprintf("%s NPU (%s, %s%s, Rolling Sinks=%d)",
					ne.Session.PlatformInfo().ArchString(), strings.ToUpper(string(ne.DecodePrec)), ne.Session.PowerMode(), specTag, ne.SinkTokens)
				er := server.NewEngineRunner(ne, tok, "npu", devName)
				if opt.speculate && specTag != "" {
					er.EnableSpeculative(ne)
				}
				// Silent 1-token warmup wakes Hexagon HMX clocks & zero-copy rpcmem pages at startup.
				_ = ne.Forward(0, 0)
				ne.ResetKV()
				fmt.Fprintf(os.Stderr, "%s (loaded in %.0f ms)\n", ne.Summary(), float64(hires.NowNs()-tLoad)/1e6)
				return er, tok, arch, func() {
					ne.Close()
					_ = gf.Close()
				}, nil
			}
			if opt.modelsDir == "" {
				_ = gf.Close()
				return nil, nil, "", nil, fmt.Errorf("init NPU: %w", nerr)
			}
			fmt.Fprintf(os.Stderr, "warning: NPU init failed for %s (%v), falling back to CPU\n", filepath.Base(modelPath), nerr)
		}

	case "cuda":
		if cudadrv.Available() {
			ce, cerr := cudaruntime.Load(gf, cudaruntime.Options{
				MaxSeqLen: opt.maxSeq,
				KVDType:   opt.kvDType,
				Seed:      opt.seed,
			})
			if cerr == nil {
				devName := fmt.Sprintf("CUDA (%s)", ce.Info.Name)
				r := server.NewEngineRunner(ce, tok, "cuda", devName)
				fmt.Fprintf(os.Stderr, "%s (loaded in %.0f ms)\n", ce.Summary(), float64(hires.NowNs()-tLoad)/1e6)
				return r, tok, arch, func() {
					ce.Close()
					_ = gf.Close()
				}, nil
			}
			if opt.modelsDir == "" {
				_ = gf.Close()
				return nil, nil, "", nil, fmt.Errorf("init CUDA: %w", cerr)
			}
			fmt.Fprintf(os.Stderr, "warning: CUDA init failed for %s (%v), falling back to CPU\n", filepath.Base(modelPath), cerr)
		}

	case "gpu", "auto":
		if devMode == "auto" && cudadrv.Available() {
			if ce, cerr := cudaruntime.Load(gf, cudaruntime.Options{
				MaxSeqLen: opt.maxSeq,
				KVDType:   opt.kvDType,
				Seed:      opt.seed,
			}); cerr == nil {
				devName := fmt.Sprintf("CUDA (%s)", ce.Info.Name)
				r := server.NewEngineRunner(ce, tok, "cuda", devName)
				fmt.Fprintf(os.Stderr, "%s (loaded in %.0f ms)\n", ce.Summary(), float64(hires.NowNs()-tLoad)/1e6)
				return r, tok, arch, func() {
					ce.Close()
					_ = gf.Close()
				}, nil
			}
		}
		if vk.Available() {
			ge, gerr := gpuruntime.Load(gf, gpuruntime.Options{
				MaxSeqLen:  opt.maxSeq,
				KVDType:    opt.kvDType,
				SinkTokens: opt.kvSink,
				Seed:       opt.seed,
				CacheDir:   opt.cacheDir,
				Patch:      modelPatch,
			})
			if gerr == nil {
				devName := fmt.Sprintf("GPU (%s)", ge.GPUProfile.DeviceName)
				r := server.NewEngineRunner(ge, tok, "gpu", devName)
				fmt.Fprintf(os.Stderr, "GPU Ready in %.0f ms: %s (maxSeq=%d, KV=%s)\n",
					float64(hires.NowNs()-tLoad)/1e6, devName, ge.MaxSeqLen, opt.kvDType)
				return r, tok, arch, func() {
					ge.Close()
					_ = gf.Close()
				}, nil
			}
			if devMode == "gpu" && opt.modelsDir == "" {
				_ = gf.Close()
				return nil, nil, "", nil, fmt.Errorf("init GPU: %w", gerr)
			}
			fmt.Fprintf(os.Stderr, "warning: GPU init failed for %s (%v), falling back to CPU\n", filepath.Base(modelPath), gerr)
		}
	}

	// CPU Continuous-Batching + RadixAttention Scheduler
	p := pool.New(opt.threads)
	hw := cache.LoadOrProbeHW(opt.cacheDir, p, opt.threads, opt.quickProbe)
	mp := cache.LoadOrProbeModel(opt.cacheDir, opt.threads, gf, hw, p, opt.quickProbe)
	plan, err := planner.Compile(gf, hw, mp, opt.maxSeq)
	if err != nil {
		p.Close()
		_ = gf.Close()
		return nil, nil, "", nil, fmt.Errorf("compile CPU plan: %w", err)
	}
	cpuEng, err := engine.NewWithOptions(plan, p, engine.Options{
		Seed:        opt.seed,
		KVDType:     opt.kvDType,
		SinkTokens:  opt.kvSink,
		QuestBudget: opt.kvSparse,
	})
	if err != nil {
		p.Close()
		_ = gf.Close()
		return nil, nil, "", nil, fmt.Errorf("init CPU engine: %w", err)
	}
	if opt.speculate && cpuEng.CanBatchVerifyCPU() {
		cpuEng.EnsureSpeculator()
		devName := fmt.Sprintf("CPU (%dT SMMLA Speculative + Prefix KV)", p.MaxWorkers())
		r := server.NewEngineRunner(cpuEng, tok, "cpu", devName)
		r.EnableSpeculative(cpuEng)
		fmt.Fprintf(os.Stderr, "CPU Ready in %.0f ms: %s (maxSeq=%d, KV=%s)\n",
			float64(hires.NowNs()-tLoad)/1e6, devName, cpuEng.Plan.MaxSeqLen, opt.kvDType)
		return r, tok, arch, func() {
			p.Close()
			_ = gf.Close()
		}, nil
	}
	sched, err := scheduler.New(cpuEng, tok, scheduler.Config{
		MaxBatchSize:         opt.maxBatch,
		ChunkedPrefillTokens: 128,
		MaxTotalTokens:       opt.maxKVTokens,
		KVDType:              opt.kvDType,
		BaseSeed:             opt.seed,
	})
	if err != nil {
		p.Close()
		_ = gf.Close()
		return nil, nil, "", nil, fmt.Errorf("init scheduler: %w", err)
	}
	devName := fmt.Sprintf("CPU (%dT Continuous Batching + RadixAttention)", p.MaxWorkers())
	r := server.NewSchedulerRunner(sched, devName, cpuEng.Plan.MaxSeqLen)
	fmt.Fprintf(os.Stderr, "CPU Ready in %.0f ms: %s (maxSeq=%d, KV=%s)\n",
		float64(hires.NowNs()-tLoad)/1e6, devName, cpuEng.Plan.MaxSeqLen, opt.kvDType)
	return r, tok, arch, func() {
		sched.Close()
		p.Close()
		_ = gf.Close()
	}, nil
}

func runMultiModelServe(opt serveOptions) {
	mm, err := server.NewMultiModelRunner(opt.modelsDir, opt.modelPath, func(p string) (server.Runner, *tokenizer.Tokenizer, string, func(), error) {
		return buildServerRunner(p, opt)
	})
	if err != nil {
		fatal("init multi-model server: %v", err)
	}
	defer mm.Close()

	activeID, activeArch, activeTok := mm.ActiveModel()
	models := mm.ListModels()
	dev := mm.DeviceInfo()
	srv := server.NewWithRunner(mm, activeTok, activeID, activeArch)
	listenAndServeHTTP(srv, opt.addr, fmt.Sprintf("models=%d (active=%s), device=%s, max_seq=%d, hot_swap=enabled",
		len(models), activeID, dev.DeviceName, dev.MaxSeqLen))
}

func listenAndServeHTTP(srv *server.Server, addr, desc string) {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	dispAddr := addr
	if strings.HasPrefix(dispAddr, ":") {
		dispAddr = "localhost" + dispAddr
	}
	port := strings.TrimPrefix(addr, ":")
	if idx := strings.LastIndex(addr, ":"); idx >= 0 {
		port = addr[idx+1:]
	}
	fmt.Fprintf(os.Stderr, "infer OpenAI Server listening on http://%s (%s)\n", dispAddr, desc)
	fmt.Fprintf(os.Stderr, "  OpenAI API URL: http://%s/v1  (connect Open WebUI to http://host.docker.internal:%s/v1)\n", dispAddr, port)
	fmt.Fprintf(os.Stderr, "  Endpoints     : POST /v1/chat/completions (SSE) | POST /v1/completions | GET /v1/models | GET /metrics | GET /health\n")
	if err := srv.ListenAndServe(ctx, addr); err != nil {
		fatal("http server: %v", err)
	}
}
