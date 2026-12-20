package hwprobe

import (
	"encoding/json"
	"fmt"
	"os"
	"runtime"
	"strings"
	"time"
	"unsafe"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/pool"
)

// BandwidthPoint records empirical bandwidth at a specific working-set size.
type BandwidthPoint struct {
	Bytes         int     `json:"bytes"`
	SingleGBs     float64 `json:"single_gbs"`
	MultiGBs      float64 `json:"multi_gbs"`
	MultiThreads  int     `json:"multi_threads"`
}

// ThreadScalePoint records DRAM-streaming bandwidth and barrier latency at a thread count.
type ThreadScalePoint struct {
	Threads       int     `json:"threads"`
	BandwidthGBs  float64 `json:"bandwidth_gbs"`
	BarrierNs     float64 `json:"barrier_ns"`
}

// TileShapeResult records measured performance of a specific micro-kernel & tile height NR.
type TileShapeResult struct {
	KernelName   string  `json:"kernel_name"`
	WeightType   string  `json:"weight_type"`
	Backend      string  `json:"backend"`
	NR           int     `json:"nr"`
	Regime       string  `json:"regime"` // "L1-compute" or "DRAM-stream"
	BandwidthGBs float64 `json:"bandwidth_gbs"`
	GFLOPS       float64 `json:"gflops"`
}

// HardwareProfile captures the empirically discovered "shape of the hardware":
// cache hierarchy knees, memory bandwidth curves, thread saturation, roofline ridge point,
// barrier latency, and micro-kernel tile throughput.
type HardwareProfile struct {
	Arch        string          `json:"arch"`
	OS          string          `json:"os"`
	NumCPU      int             `json:"num_cpu"`
	Features    kernel.Features `json:"features"`
	ProbeTimeMs float64         `json:"probe_time_ms"`

	// Empirically discovered cache hierarchy & bandwidths
	L1SizeBytes   int     `json:"l1_size_bytes"`
	L1BandwidthGB float64 `json:"l1_bandwidth_gbs"`
	L2SizeBytes   int     `json:"l2_size_bytes"`
	L2BandwidthGB float64 `json:"l2_bandwidth_gbs"`
	L3SizeBytes   int     `json:"l3_size_bytes"`
	L3BandwidthGB float64 `json:"l3_bandwidth_gbs"`

	DRAMSingleGBs float64 `json:"dram_single_gbs"`
	DRAMMultiGBs  float64 `json:"dram_multi_gbs"`

	// Compute & Roofline
	PeakF32GFLOPS        float64 `json:"peak_f32_gflops"`
	PeakQ8GOPS           float64 `json:"peak_q8_gops"`
	RidgePointFlopsByte  float64 `json:"ridge_point_flops_per_byte"`

	// Threading & Scheduling
	OptDRAMThreads       int     `json:"opt_dram_threads"`
	OptL2Threads         int     `json:"opt_l2_threads"`
	MaxLowLatencyThreads int     `json:"max_low_latency_threads"`
	BarrierLatencyNs     float64 `json:"barrier_latency_ns"`
	MinParallelBytes     int     `json:"min_parallel_bytes"`

	// Preferred tile shapes discovered across hardware micro-probes
	BestF32Kernel  string `json:"best_f32_kernel"`
	BestF16Kernel  string `json:"best_f16_kernel"`
	BestBF16Kernel string `json:"best_bf16_kernel"`
	BestQ8_0Kernel string `json:"best_q8_0_kernel"`
	BestQ4_0Kernel string `json:"best_q4_0_kernel"`
	BestQ4_KKernel string `json:"best_q4_k_kernel"`
	BestQ6_KKernel string `json:"best_q6_k_kernel"`

	// Full empirical sweeps for diagnostics / reporting
	BandwidthSweep []BandwidthPoint   `json:"bandwidth_sweep"`
	ThreadSweep    []ThreadScalePoint `json:"thread_sweep"`
	TileSweep      []TileShapeResult  `json:"tile_sweep"`
}

// Options controls probe thoroughness vs startup time.
type Options struct {
	Quick      bool // Shorter trials (~200ms) vs thorough (~700ms)
	MaxThreads int  // Cap max threads probed (0 = pool.MaxWorkers())
}

// Probe empirically discovers the host hardware's memory hierarchy, bandwidth saturation,
// dispatch latency, roofline ridge point, and optimal micro-kernel tile shapes.
func Probe(p *pool.Pool, opts Options) *HardwareProfile {
	start := time.Now()
	maxT := opts.MaxThreads
	if maxT <= 0 || maxT > p.MaxWorkers() {
		maxT = p.MaxWorkers()
	}
	// On high-core-count consumer OSes (Windows/macOS), avoid spinning every single core
	// during quick probes if >= 8 cores are present so OS interrupts don't stall barriers.
	probeMaxT := maxT
	if opts.MaxThreads <= 0 && probeMaxT >= 10 {
		probeMaxT = maxT - 2
	}

	prof := &HardwareProfile{
		Arch:     runtime.GOARCH,
		OS:       runtime.GOOS,
		NumCPU:   runtime.NumCPU(),
		Features: kernel.ActiveFeatures,
	}

	// Allocate a single 64-byte aligned arena for all hardware probes.
	maxWorkingSet := 64 << 20 // 64 MiB
	if opts.Quick {
		maxWorkingSet = 32 << 20
	}
	probeArena := arena.New(maxWorkingSet + (4 << 20))
	bufA := probeArena.AllocFloat32(maxWorkingSet / 4)
	// Touch every page so OS virtual memory commits physical pages before timing,
	// and briefly warm up CPU boost clocks before measuring cache knees.
	for i := 0; i < len(bufA); i += 1024 {
		bufA[i] = float32(i%7)*0.01 + 0.1
	}
	warmEnd := time.Now().Add(20 * time.Millisecond)
	for time.Now().Before(warmEnd) {
		_ = kernel.SumSqF32(bufA[:16384])
	}

	trialDur := 15 * time.Millisecond
	if opts.Quick {
		trialDur = 8 * time.Millisecond
	}

	// 1. Thread Scaling & Barrier Latency Sweep FIRST so we discover active unparked core
	// clusters before running multi-thread working-set sweeps!
	threadCounts := buildThreadCandidates(probeMaxT)
	dramBuf := bufA[:minInt(len(bufA), 32<<20/4)]
	bestDRAMBW := 0.0
	optDRAMThreads := 1
	maxLowLatT := 1
	for _, t := range threadCounts {
		bNs := measureBarrierNs(p, t)
		bw := measureStreamMulti(p, t, dramBuf, trialDur)
		prof.ThreadSweep = append(prof.ThreadSweep, ThreadScalePoint{
			Threads:      t,
			BandwidthGBs: bw,
			BarrierNs:    bNs,
		})
		if bNs < 15000 { // < 15us barrier => active unparked core cluster!
			maxLowLatT = t
		}
		// Prefer fewer threads if within 3% of peak bandwidth (reduces sync & energy).
		if bw > bestDRAMBW*1.03 {
			bestDRAMBW = bw
			optDRAMThreads = t
		}
	}
	prof.MaxLowLatencyThreads = maxLowLatT
	prof.OptDRAMThreads = optDRAMThreads
	prof.DRAMMultiGBs = bestDRAMBW
	if len(prof.ThreadSweep) > 0 {
		prof.DRAMSingleGBs = prof.ThreadSweep[0].BandwidthGBs
	}
	for _, pt := range prof.ThreadSweep {
		if pt.Threads == maxLowLatT {
			prof.BarrierLatencyNs = pt.BarrierNs
			break
		}
	}

	// 2. Working-Set Size Sweep (8 KiB .. maxWorkingSet) -> Cache Hierarchy Discovery!
	sizes := []int{
		8 << 10, 16 << 10, 32 << 10, 64 << 10, 128 << 10, 256 << 10,
		512 << 10, 1 << 20, 2 << 20, 4 << 20, 8 << 20, 16 << 20, 32 << 20,
	}
	if !opts.Quick {
		sizes = append(sizes, 64<<20)
	}
	sweepMT := optDRAMThreads
	if sweepMT < maxLowLatT {
		sweepMT = maxLowLatT
	}
	for _, sz := range sizes {
		if sz > maxWorkingSet {
			continue
		}
		nFloats := sz / 4
		sGB := measureStreamSingle(bufA[:nFloats], trialDur)
		mGB := sGB
		if sweepMT > 1 && sz >= 256<<10 {
			mGB = measureStreamMulti(p, sweepMT, bufA[:nFloats], trialDur)
		}
		prof.BandwidthSweep = append(prof.BandwidthSweep, BandwidthPoint{
			Bytes:        sz,
			SingleGBs:    sGB,
			MultiGBs:     mGB,
			MultiThreads: sweepMT,
		})
	}
	inferCacheHierarchy(prof)

	// Estimate L2-resident optimal thread count using a 2 MiB slice across low-latency active cores.
	l2ProbeSize := minInt(len(bufA), 2<<20/4)
	bestL2BW := 0.0
	optL2T := 1
	for _, t := range threadCounts {
		if t > maxLowLatT && maxLowLatT >= 2 {
			continue
		}
		bw := measureStreamMulti(p, t, bufA[:l2ProbeSize], trialDur/2)
		if bw > bestL2BW*1.04 {
			bestL2BW = bw
			optL2T = t
		}
	}
	prof.OptL2Threads = optL2T
	// Minimum bytes where parallel barrier pays off: barrierTime * 3 * singleThreadBW
	minPar := int(prof.BarrierLatencyNs * 1e-9 * prof.L2BandwidthGB * 1e9 * 3.0)
	if minPar < 16<<10 {
		minPar = 16 << 10
	}
	if minPar > 256<<10 {
		minPar = 256 << 10
	}
	prof.MinParallelBytes = minPar

	// 3. Compute Peak & Register-Tile Shape Sweep across all registered Micro-Kernels!
	probeMicroKernels(p, prof, optDRAMThreads, maxLowLatT, trialDur)

	if prof.DRAMMultiGBs > 0 {
		prof.RidgePointFlopsByte = prof.PeakF32GFLOPS / prof.DRAMMultiGBs
	}
	prof.ProbeTimeMs = float64(time.Since(start).Microseconds()) / 1000.0
	return prof
}

type streamArg struct {
	data []float32
	sink [64]float32
}

func streamWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	a := (*streamArg)(arg)
	n := len(a.data)
	start := ((workerID * n) / numWorkers) &^ 15
	end := (((workerID + 1) * n) / numWorkers) &^ 15
	if workerID == numWorkers-1 {
		end = n
	}
	if end <= start {
		return
	}
	a.sink[workerID] = kernel.SumSqF32(a.data[start:end])
}

func measureStreamSingle(buf []float32, target time.Duration) float64 {
	targetNs := target.Nanoseconds()
	_ = kernel.SumSqF32(buf) // warmup
	iters := 1
	for {
		t0 := hires.NowNs()
		var sink float32
		for i := 0; i < iters; i++ {
			sink += kernel.SumSqF32(buf)
		}
		el := hires.NowNs() - t0
		_ = sink
		if el >= targetNs || iters >= 1<<20 {
			if el <= 0 {
				el = 1
			}
			bytes := float64(len(buf)*4) * float64(iters)
			return bytes / float64(el) // bytes/ns == GB/s!
		}
		iters *= 2
	}
}

func measureStreamMulti(p *pool.Pool, threads int, buf []float32, target time.Duration) float64 {
	targetNs := target.Nanoseconds()
	var arg streamArg
	arg.data = buf
	p.Run(threads, streamWorker, unsafe.Pointer(&arg)) // warmup
	iters := 1
	for {
		t0 := hires.NowNs()
		for i := 0; i < iters; i++ {
			p.Run(threads, streamWorker, unsafe.Pointer(&arg))
		}
		el := hires.NowNs() - t0
		if el >= targetNs || iters >= 1<<18 {
			if el <= 0 {
				el = 1
			}
			bytes := float64(len(buf)*4) * float64(iters)
			return bytes / float64(el)
		}
		iters *= 2
	}
}

func noopWorker(_, _ int, _ unsafe.Pointer) {}

func measureBarrierNs(p *pool.Pool, threads int) float64 {
	if threads <= 1 {
		return 0
	}
	warmStart := hires.NowNs()
	for i := 0; i < 20 && hires.NowNs()-warmStart < 5_000_000; i++ {
		p.Run(threads, noopWorker, nil)
	}
	t0 := hires.NowNs()
	iters := 0
	for iters < 2000 {
		p.Run(threads, noopWorker, nil)
		iters++
		if iters >= 16 && hires.NowNs()-t0 >= 12_000_000 {
			break
		}
	}
	return float64(hires.NowNs()-t0) / float64(iters)
}

// inferCacheHierarchy finds empirical bandwidth knees in the single-thread working-set sweep.
func inferCacheHierarchy(prof *HardwareProfile) {
	sw := prof.BandwidthSweep
	if len(sw) == 0 {
		return
	}
	peak := sw[0].SingleGBs
	for _, pt := range sw {
		if pt.SingleGBs > peak {
			peak = pt.SingleGBs
		}
	}
	prof.L1BandwidthGB = peak
	prof.DRAMSingleGBs = sw[len(sw)-1].SingleGBs
	prof.DRAMMultiGBs = sw[len(sw)-1].MultiGBs

	// Detect L1 knee: largest working set keeping >= 75% of peak single-thread bandwidth (clamped <= 256 KiB).
	l1Size := 64 << 10
	for _, pt := range sw {
		if pt.Bytes <= 256<<10 && pt.SingleGBs >= peak*0.75 {
			l1Size = pt.Bytes
		}
	}
	prof.L1SizeBytes = l1Size

	// Detect L2 knee: largest working set with single-thread BW > 1.25x DRAM tail BW (or multi-thread BW > 1.25x DRAM multi BW).
	dramRef := sw[len(sw)-1].SingleGBs
	l2Size := 1 << 20
	l2BW := dramRef
	for _, pt := range sw {
		if pt.Bytes > l1Size && pt.SingleGBs > dramRef*1.20 {
			l2Size = pt.Bytes
			if pt.SingleGBs > l2BW {
				l2BW = pt.SingleGBs
			}
		}
	}
	// Also check multi-thread bandwidth curve for shared cluster L2/L3 caches (e.g. 12-36 MB on Oryon / Apple M-series).
	dramMulti := sw[len(sw)-1].MultiGBs
	l3Size := 0
	l3BW := 0.0
	for _, pt := range sw {
		if pt.Bytes > l2Size && pt.MultiGBs > dramMulti*1.15 {
			l3Size = pt.Bytes
			if pt.MultiGBs > l3BW {
				l3BW = pt.MultiGBs
			}
		}
	}
	prof.L2SizeBytes = l2Size
	prof.L2BandwidthGB = l2BW
	prof.L3SizeBytes = l3Size
	prof.L3BandwidthGB = l3BW
}

type gemmBenchArg struct {
	a, b, c []float32
	m, n, k int
}

func gemmBenchWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	g := (*gemmBenchArg)(arg)
	// Tile over M in blocks of 4
	mTiles := g.m / 4
	sTile := (workerID * mTiles) / numWorkers
	eTile := ((workerID + 1) * mTiles) / numWorkers
	for mt := sTile; mt < eTile; mt++ {
		m0 := mt * 4
		for n0 := 0; n0+4 <= g.n; n0 += 4 {
			kernel.GemmTileF32_4x4(
				g.a[m0*g.k:], g.k,
				g.b[n0*g.k:], g.k,
				g.c[m0*g.n+n0:], g.n,
				g.k,
			)
		}
	}
}

func probeMicroKernels(p *pool.Pool, prof *HardwareProfile, optThreads, probeMaxT int, trialDur time.Duration) {
	// 3a. Measure peak compute GFLOP/s using 4x4 register-blocked GEMM (high arithmetic intensity -> compute bound!)
	const (
		gm = 64
		gn = 64
		gk = 512
	)
	gArg := gemmBenchArg{
		a: make([]float32, gm*gk),
		b: make([]float32, gn*gk),
		c: make([]float32, gm*gn),
		m: gm, n: gn, k: gk,
	}
	for i := range gArg.a {
		gArg.a[i] = 0.01
		gArg.b[i] = 0.01
	}
	p.Run(probeMaxT, gemmBenchWorker, unsafe.Pointer(&gArg)) // warmup
	t0 := hires.NowNs()
	gIters := 0
	limitNs := (trialDur * 2).Nanoseconds()
	for hires.NowNs()-t0 < limitNs || gIters < 2 {
		p.Run(probeMaxT, gemmBenchWorker, unsafe.Pointer(&gArg))
		gIters++
	}
	flops := float64(2*gm*gn*gk) * float64(gIters)
	prof.PeakF32GFLOPS = flops / float64(hires.NowNs()-t0)

	// 3b. Benchmark all registered MatVec micro-kernels across (WeightType, Backend, NR) on a representative shape (N=1024, K=512)
	const (
		N = 1024
		K = 512
	)
	xF32 := make([]float32, K)
	for i := range xF32 {
		xF32[i] = float32((i%17)-8) * 0.05
	}
	xQ8_0 := make([]byte, (K/32)*kernel.Q8_0BlockBytes)
	kernel.QuantizeQ8_0(xF32, xQ8_0)
	xQ8_K := make([]byte, (K/256)*kernel.Q8_KBlockBytes)
	kernel.QuantizeQ8_K(xF32, xQ8_K)
	out := make([]float32, N)

	weightTypes := []gguf.GGMLType{
		gguf.TypeF32, gguf.TypeF16, gguf.TypeBF16, gguf.TypeQ8_0, gguf.TypeQ5_0, gguf.TypeQ4_0, gguf.TypeQ4_K, gguf.TypeQ6_K,
	}
	bestByType := map[gguf.GGMLType]TileShapeResult{}
	var candBuf [32]kernel.MicroKernelDescriptor

	for _, wt := range weightTypes {
		cands := kernel.CandidatesFor(wt, K, candBuf[:])
		if len(cands) == 0 {
			continue
		}
		rb := wt.RowBytes(K)
		wBuf := make([]byte, N*rb)
		for i := 0; i < len(wBuf); i += 17 {
			wBuf[i] = byte(i)
		}

		for _, kd := range cands {
			var xq []byte
			if kd.InputMode == kernel.InputQ8_0 {
				xq = xQ8_0
			} else if kd.InputMode == kernel.InputQ8_K {
				xq = xQ8_K
			}

			// Warmup
			runTileSweepOnce(kd, wBuf, rb, xF32, xq, K, out, N)
			iters := 0
			ts := hires.NowNs()
			limitNs := trialDur.Nanoseconds()
			if kd.Backend == kernel.BackendScalar {
				limitNs = trialDur.Nanoseconds() / 2
			}
			for hires.NowNs()-ts < limitNs || iters < 2 {
				runTileSweepOnce(kd, wBuf, rb, xF32, xq, K, out, N)
				iters++
				if iters >= 5000 {
					break
				}
			}
			elNs := float64(hires.NowNs() - ts)
			if elNs <= 0 {
				elNs = 1
			}
			gflops := (float64(2*N*K) * float64(iters)) / elNs
			gbs := (float64(N*rb) * float64(iters)) / elNs
			res := TileShapeResult{
				KernelName:   kd.Name,
				WeightType:   wt.String(),
				Backend:      kd.Backend.String(),
				NR:           kd.NR,
				Regime:       "single-core-L2",
				BandwidthGBs: gbs,
				GFLOPS:       gflops,
			}
			prof.TileSweep = append(prof.TileSweep, res)
			if cur, ok := bestByType[wt]; !ok || res.GFLOPS > cur.GFLOPS {
				bestByType[wt] = res
			}
		}
	}

	prof.BestF32Kernel = bestByType[gguf.TypeF32].KernelName
	prof.BestF16Kernel = bestByType[gguf.TypeF16].KernelName
	prof.BestBF16Kernel = bestByType[gguf.TypeBF16].KernelName
	prof.BestQ8_0Kernel = bestByType[gguf.TypeQ8_0].KernelName
	prof.BestQ4_0Kernel = bestByType[gguf.TypeQ4_0].KernelName
	prof.BestQ4_KKernel = bestByType[gguf.TypeQ4_K].KernelName
	prof.BestQ6_KKernel = bestByType[gguf.TypeQ6_K].KernelName

	// Estimate Peak Q8 GOPS across all optimal threads
	if bestQ8, ok := bestByType[gguf.TypeQ8_0]; ok {
		prof.PeakQ8GOPS = bestQ8.GFLOPS * float64(optThreads)
	}
}

func runTileSweepOnce(kd kernel.MicroKernelDescriptor, w []byte, rb int, xF32 []float32, xq []byte, k int, out []float32, n int) {
	nr := kd.NR
	if nr < 1 {
		nr = 1
	}
	for r := 0; r < n; r += nr {
		step := nr
		if r+step > n {
			step = n - r
		}
		kd.Fn(w[r*rb:], rb, xF32, xq, k, out[r:r+step], step)
	}
}

func buildThreadCandidates(maxT int) []int {
	if maxT <= 1 {
		return []int{1}
	}
	base := []int{1, 2, 3, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64}
	var out []int
	for _, v := range base {
		if v < maxT {
			out = append(out, v)
		}
	}
	out = append(out, maxT)
	return out
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// SaveJSON writes the hardware profile to path.
func (h *HardwareProfile) SaveJSON(path string) error {
	b, err := json.MarshalIndent(h, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// LoadJSON reads a cached hardware profile from path.
func LoadJSON(path string) (*HardwareProfile, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var h HardwareProfile
	if err := json.Unmarshal(b, &h); err != nil {
		return nil, err
	}
	return &h, nil
}

// Summary formats a human-readable diagnostic report of the discovered hardware shape.
func (h *HardwareProfile) Summary() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "=== Hardware Shape Profile (%.1f ms) ===\n", h.ProbeTimeMs)
	fmt.Fprintf(&sb, "Host: %s/%s | CPUs: %d | Features: NEON=%v SDOT=%v I8MM=%v BF16=%v FP16=%v FHM=%v FCMA=%v AVX2=%v Go127SIMD=%v\n",
		h.OS, h.Arch, h.NumCPU, h.Features.HasNEON, h.Features.HasARM64DP, h.Features.HasARM64I8MM, h.Features.HasARM64BF16,
		h.Features.HasARM64FP16, h.Features.HasARM64FHM, h.Features.HasARM64FCMA, h.Features.HasAVX2, h.Features.HasGo127SIMD)
	fmt.Fprintf(&sb, "Discovered Cache & Memory Hierarchy:\n")
	fmt.Fprintf(&sb, "  L1d working set : ~%d KiB  (%.1f GB/s 1T)\n", h.L1SizeBytes>>10, h.L1BandwidthGB)
	fmt.Fprintf(&sb, "  L2  working set : ~%d KiB  (%.1f GB/s 1T)\n", h.L2SizeBytes>>10, h.L2BandwidthGB)
	if h.L3SizeBytes > 0 {
		fmt.Fprintf(&sb, "  Shared L2/L3    : ~%d MiB  (%.1f GB/s MT)\n", h.L3SizeBytes>>20, h.L3BandwidthGB)
	}
	fmt.Fprintf(&sb, "  DRAM Bandwidth  : %.1f GB/s (1T) -> %.1f GB/s (%dT saturated)\n",
		h.DRAMSingleGBs, h.DRAMMultiGBs, h.OptDRAMThreads)
	fmt.Fprintf(&sb, "Roofline & Scheduling:\n")
	fmt.Fprintf(&sb, "  Peak Compute    : %.1f GFLOP/s (F32 GEMM) | ~%.1f GOPS (Q8_0)\n", h.PeakF32GFLOPS, h.PeakQ8GOPS)
	fmt.Fprintf(&sb, "  Ridge Point     : %.2f FLOPs/Byte\n", h.RidgePointFlopsByte)
	fmt.Fprintf(&sb, "  Opt Threads     : L2=%dT | DRAM=%dT | LowLatCluster=%dT | Barrier=%.0f ns | MinParallel=%d KiB\n",
		h.OptL2Threads, h.OptDRAMThreads, h.MaxLowLatencyThreads, h.BarrierLatencyNs, h.MinParallelBytes>>10)
	fmt.Fprintf(&sb, "Winning Micro-Kernels (single-core shape probe):\n")
	fmt.Fprintf(&sb, "  F32=%s | F16=%s | BF16=%s | Q8_0=%s | Q4_0=%s | Q4_K=%s | Q6_K=%s\n",
		h.BestF32Kernel, h.BestF16Kernel, h.BestBF16Kernel, h.BestQ8_0Kernel, h.BestQ4_0Kernel, h.BestQ4_KKernel, h.BestQ6_KKernel)
	return sb.String()
}
