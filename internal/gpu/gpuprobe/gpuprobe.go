package gpuprobe

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"unsafe"

	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/spirv"
	"github.com/cdlus/infer/internal/gpu/vk"
)

// BWPoint records one empirically probed GPU working-set bandwidth measurement.
type BWPoint struct {
	WorkingSetBytes int     `json:"working_set_bytes"`
	GBPerSec        float64 `json:"gb_per_sec"`
	GpuUs           float64 `json:"gpu_us"`
}

// GPUProfile captures the empirically discovered hardware shape of the active GPU
// measured via hardware Vulkan timestamp queries (nanosecond GPU clock, zero host overhead).
type GPUProfile struct {
	DeviceName           string    `json:"device_name"`
	VendorID             uint32    `json:"vendor_id"`
	APIVersion           string    `json:"api_version"`
	SubgroupSize         uint32    `json:"subgroup_size"`
	SubgroupShuffle      bool      `json:"subgroup_shuffle"`
	HasDP4A              bool      `json:"has_dp4a"`
	HasFloat16           bool      `json:"has_float16"`
	UnifiedMemory        bool      `json:"unified_memory"`
	MaxWorkGroupInvoc    uint32    `json:"max_workgroup_invoc"`
	MaxSharedMemBytes    uint32    `json:"max_shared_mem_bytes"`
	DeviceLocalHeapBytes uint64    `json:"device_local_heap_bytes"`
	TimestampPeriodNs    float32   `json:"timestamp_period_ns"`

	BWCurve             []BWPoint `json:"bw_curve"`
	CacheKneeBytes      int       `json:"cache_knee_bytes"`
	PeakCacheBWGBs      float64   `json:"peak_cache_bw_gbs"`
	MainMemBWGBs        float64   `json:"main_mem_bw_gbs"`
	PeakFP32GFLOPs      float64   `json:"peak_fp32_gflops"`
	RooflineRidgeFLOPB  float64   `json:"roofline_ridge_flop_per_byte"`
}

// Summary formats a concise diagnostic summary of the probed GPU hardware shape.
func (p *GPUProfile) Summary() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "GPU Hardware Profile (Empirical Vulkan Compute Timestamp Probe):\n")
	fmt.Fprintf(&sb, "  Device        : %s (Vulkan %s, UnifiedMem=%v, VRAM/Heap=%.2f GiB)\n",
		p.DeviceName, p.APIVersion, p.UnifiedMemory, float64(p.DeviceLocalHeapBytes)/(1<<30))
	fmt.Fprintf(&sb, "  Execution ISA : Wave/Subgroup=%d (Shuffle=%v), DP4A(OpSDot)=%v, FP16=%v, SLM=%d KiB, MaxWG=%d\n",
		p.SubgroupSize, p.SubgroupShuffle, p.HasDP4A, p.HasFloat16, p.MaxSharedMemBytes/1024, p.MaxWorkGroupInvoc)
	fmt.Fprintf(&sb, "  Memory Shape  : CacheKnee~=%d KiB (%.1f GB/s), Streaming=%.1f GB/s\n",
		p.CacheKneeBytes/1024, p.PeakCacheBWGBs, p.MainMemBWGBs)
	fmt.Fprintf(&sb, "  Compute Shape : Peak FP32=%.1f GFLOP/s, Roofline Ridge=%.2f FLOP/Byte (Timer=%.2f ns/tick)\n",
		p.PeakFP32GFLOPs, p.RooflineRidgeFLOPB, p.TimestampPeriodNs)
	return sb.String()
}

// ShapeKey uniquely identifies a matrix-vector projection class inside the model.
type ShapeKey struct {
	Role string
	N    int
	K    int
	Type gguf.GGMLType
}

// ShapePlan stores the empirically winning GPU WaveConfig & measured performance for one ShapeKey.
type ShapePlan struct {
	Key            ShapeKey         `json:"key"`
	Count          int              `json:"count"`
	WeightBytes    int              `json:"weight_bytes"`
	Residency      string           `json:"residency"`
	BestConfig     spirv.WaveConfig `json:"best_config"`
	BestGpuUs      float64          `json:"best_gpu_us"`
	BestGBs        float64          `json:"best_gbs"`
	DP4AGpuUs      float64          `json:"dp4a_gpu_us,omitempty"`
	F32GpuUs       float64          `json:"f32_gpu_us,omitempty"`
}

// FusionDecision captures an empirical GPU A/B benchmark of fused vs unfused kernel composition.
type FusionDecision struct {
	Name      string  `json:"name"`
	UnfusedUs float64 `json:"unfused_us"`
	FusedUs   float64 `json:"fused_us"`
	Speedup   float64 `json:"speedup"`
	UseFused  bool    `json:"use_fused"`
}

// GPUModelProfile captures the co-designed GPU execution plan derived from probing
// the actual model's unique weight shapes on the actual GPU hardware.
type GPUModelProfile struct {
	Shapes       []ShapePlan          `json:"shapes"`
	ByKey        map[ShapeKey]int     `json:"-"`
	QuantizeQ8Us float64              `json:"quantize_q8_us"`
	QKVFusion    FusionDecision       `json:"qkv_fusion"`
	SwiGLUFusion FusionDecision       `json:"swiglu_fusion"`
	QKVConfig       spirv.WaveConfig `json:"qkv_config"`
	SwiGLUConfig    spirv.WaveConfig `json:"swiglu_config"`
	SwiGLUQuantOut  bool             `json:"swiglu_quant_out"`
}

// PlanFor returns the tuned ShapePlan for a given (role, N, K, weightType).
func (m *GPUModelProfile) PlanFor(role string, n, k int, wt gguf.GGMLType) (ShapePlan, bool) {
	idx, ok := m.ByKey[ShapeKey{Role: role, N: n, K: k, Type: wt}]
	if !ok {
		return ShapePlan{}, false
	}
	return m.Shapes[idx], true
}

// Summary formats a concise report of the GPU × Model co-design decisions.
func (m *GPUModelProfile) Summary() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "GPU x Model Co-Design Profile (%d unique matrix shapes empirically tuned on GPU):\n", len(m.Shapes))
	for _, s := range m.Shapes {
		isa := "F32-FMA"
		if s.BestConfig.UseDP4A {
			isa = "DP4A-OpSDot"
		}
		rpt := s.BestConfig.RowsPerThread
		if rpt < 1 {
			rpt = 1
		}
		fmt.Fprintf(&sb, "  %-10s %5dx%-4d %-5s (x%-2d, %6.1f KiB, %-10s) -> Wave(%2dT x %dR x%d, %-11s) %.1f us (%.1f GB/s)\n",
			s.Key.Role, s.Key.N, s.Key.K, s.Key.Type.String(), s.Count,
			float64(s.WeightBytes)/1024.0, s.Residency,
			s.BestConfig.ThreadsPerRow, s.BestConfig.RowsPerWG, rpt, isa, s.BestGpuUs, s.BestGBs)
	}
	if m.QKVFusion.Name != "" {
		fmt.Fprintf(&sb, "  GPU Fusion A/B [%-12s]: unfused=%.1f us vs fused=%.1f us (%.2fx) -> UseFused=%v (Wave %dTx%dR DP4A=%v)\n",
			m.QKVFusion.Name, m.QKVFusion.UnfusedUs, m.QKVFusion.FusedUs, m.QKVFusion.Speedup,
			m.QKVFusion.UseFused, m.QKVConfig.ThreadsPerRow, m.QKVConfig.RowsPerWG, m.QKVConfig.UseDP4A)
	}
	if m.SwiGLUFusion.Name != "" {
		fmt.Fprintf(&sb, "  GPU Fusion A/B [%-12s]: unfused=%.1f us vs fused=%.1f us (%.2fx) -> UseFused=%v (Wave %dTx%dR DP4A=%v)\n",
			m.SwiGLUFusion.Name, m.SwiGLUFusion.UnfusedUs, m.SwiGLUFusion.FusedUs, m.SwiGLUFusion.Speedup,
			m.SwiGLUFusion.UseFused, m.SwiGLUConfig.ThreadsPerRow, m.SwiGLUConfig.RowsPerWG, m.SwiGLUConfig.UseDP4A)
	}
	return sb.String()
}

// ProbeGPUHardware empirically characterizes GPU memory hierarchy bandwidth and peak FP32 compute
// using Vulkan compute hardware timestamps (zero external shader compilers).
func ProbeGPUHardware(ctx *vk.Context) (*GPUProfile, error) {
	info := ctx.Info
	prof := &GPUProfile{
		DeviceName:           info.Name,
		VendorID:             info.VendorID,
		APIVersion:           fmt.Sprintf("%d.%d.%d", (info.APIVersion>>22)&0x3FF, (info.APIVersion>>12)&0x3FF, info.APIVersion&0xFFF),
		SubgroupSize:         info.SubgroupSize,
		SubgroupShuffle:      info.SubgroupShuffle,
		HasDP4A:              info.HasIntegerDotProduct,
		HasFloat16:           info.HasFloat16,
		UnifiedMemory:        info.UnifiedMemory,
		MaxWorkGroupInvoc:    info.MaxWorkGroupInvoc,
		MaxSharedMemBytes:    info.MaxSharedMemBytes,
		DeviceLocalHeapBytes: info.DeviceLocalHeapBytes,
		TimestampPeriodNs:    info.TimestampPeriodNs,
	}

	wgSize := uint32(64)
	if info.SubgroupSize == 32 {
		wgSize = 64 // 2 warps per WG keeps occupancy high
	}

	// 1. Bandwidth curve sweep: 32 KiB .. 32 MiB
	const maxBufBytes = 32 << 20
	bufIn, err := ctx.AllocBuffer(maxBufBytes, true)
	if err != nil {
		return nil, fmt.Errorf("gpuprobe: alloc bw input: %w", err)
	}
	defer ctx.FreeBuffer(bufIn)

	// Touch memory so OS commits physical pages cleanly before timing
	inU32 := unsafe.Slice((*uint32)(unsafe.Pointer(&bufIn.Mapped[0])), maxBufBytes/4)
	for i := 0; i < len(inU32); i += 1024 {
		inU32[i] = 0x3F800000 // 1.0f
	}

	const probeWGs = uint32(256)
	totalThreads := probeWGs * wgSize
	bufOut, err := ctx.AllocBuffer(uint64(totalThreads*4), true)
	if err != nil {
		return nil, fmt.Errorf("gpuprobe: alloc bw output: %w", err)
	}
	defer ctx.FreeBuffer(bufOut)

	bwKernel, err := ctx.CreateComputeKernel(spirv.EmitBandwidthProbe(wgSize), 2, 16)
	if err != nil {
		return nil, fmt.Errorf("gpuprobe: create bw kernel: %w", err)
	}
	defer ctx.DestroyComputeKernel(bwKernel)

	bwDS, err := ctx.AllocDescriptorSet(bwKernel.SetLayout, []vk.DescriptorBufferInfo{
		{Buffer: bufIn.Buffer, Offset: 0, Range: vk.WholeSize},
		{Buffer: bufOut.Buffer, Offset: 0, Range: vk.WholeSize},
	})
	if err != nil {
		return nil, err
	}

	sizes := []int{32 << 10, 128 << 10, 512 << 10, 2 << 20, 8 << 20, 32 << 20}
	for _, sz := range sizes {
		nFloats := uint32(sz / 4)
		// Scale iters so total bytes read per measurement is >= 64 MiB (long enough for clean GPU timing!)
		iters := uint32((64 << 20) / sz)
		if iters < 2 {
			iters = 2
		}
		if iters > 512 {
			iters = 512
		}
		push := [4]uint32{nFloats, totalThreads, iters, 0}

		// Warmup + 3 timed runs, take median
		bestUs := measureDispatchGPU(ctx, bwKernel, bwDS, push[:], probeWGs, 1, 3)
		totalBytes := float64(sz) * float64(iters)
		gbs := 0.0
		if bestUs > 0 {
			gbs = (totalBytes / 1e9) / (bestUs / 1e6)
		}
		prof.BWCurve = append(prof.BWCurve, BWPoint{
			WorkingSetBytes: sz,
			GBPerSec:        gbs,
			GpuUs:           bestUs,
		})
	}

	// Infer cache knee and streaming main memory bandwidth from curve
	if len(prof.BWCurve) > 0 {
		peakBW := 0.0
		peakIdx := 0
		for i, pt := range prof.BWCurve {
			if pt.GBPerSec > peakBW {
				peakBW = pt.GBPerSec
				peakIdx = i
			}
		}
		prof.PeakCacheBWGBs = peakBW
		prof.MainMemBWGBs = prof.BWCurve[len(prof.BWCurve)-1].GBPerSec
		// Find largest working set that stays >= 70% of peak cache bandwidth (or above 1.35x streaming BW)
		knee := prof.BWCurve[peakIdx].WorkingSetBytes
		threshold := math.Max(prof.MainMemBWGBs*1.25, peakBW*0.55)
		for _, pt := range prof.BWCurve {
			if pt.GBPerSec >= threshold {
				knee = pt.WorkingSetBytes
			}
		}
		prof.CacheKneeBytes = knee
	}

	// 2. Peak FP32 Compute Probe (8 independent FMA chains = 128 FLOPs/iter/thread)
	compKernel, err := ctx.CreateComputeKernel(spirv.EmitComputeProbe(wgSize), 1, 8)
	if err != nil {
		return nil, fmt.Errorf("gpuprobe: create compute kernel: %w", err)
	}
	defer ctx.DestroyComputeKernel(compKernel)

	compDS, err := ctx.AllocDescriptorSet(compKernel.SetLayout, []vk.DescriptorBufferInfo{
		{Buffer: bufOut.Buffer, Offset: 0, Range: vk.WholeSize},
	})
	if err != nil {
		return nil, err
	}

	const compWGs = uint32(256)
	const compIters = uint32(512)
	compPush := [2]uint32{compIters, 0}
	compUs := measureDispatchGPU(ctx, compKernel, compDS, compPush[:], compWGs, 1, 3)
	if compUs > 0 {
		totalFLOPs := float64(compWGs) * float64(wgSize) * float64(compIters) * 128.0
		prof.PeakFP32GFLOPs = (totalFLOPs / 1e9) / (compUs / 1e6)
		if prof.MainMemBWGBs > 0 {
			prof.RooflineRidgeFLOPB = prof.PeakFP32GFLOPs / prof.MainMemBWGBs
		}
	}

	return prof, nil
}

// measureDispatchGPU runs 1 warmup + `runs` hardware-timestamped dispatches and returns the median GPU microseconds.
func measureDispatchGPU(ctx *vk.Context, ck *vk.ComputeKernel, ds vk.DescriptorSet, push []uint32, gx, gy uint32, runs int) float64 {
	runOnce := func() float64 {
		ctx.BeginCmd(ctx.DefaultCmd, false)
		ctx.CmdResetTimestamps(ctx.DefaultCmd, 0, 2)
		ctx.CmdWriteTimestamp(ctx.DefaultCmd, 0)
		ctx.CmdBindCompute(ctx.DefaultCmd, ck, ds)
		if len(push) > 0 {
			ctx.CmdPushConstants(ctx.DefaultCmd, ck.PipeLayout, uint32(len(push)*4), unsafe.Pointer(&push[0]))
		}
		ctx.CmdDispatch(ctx.DefaultCmd, gx, gy, 1)
		ctx.CmdWriteTimestamp(ctx.DefaultCmd, 1)
		ctx.EndCmd(ctx.DefaultCmd)
		if res := ctx.SubmitAndWait(ctx.DefaultCmd); res != vk.Success {
			return 1e9
		}
		var ts [2]uint64
		if !ctx.ReadTimestamps(0, 2, ts[:]) || ts[1] <= ts[0] {
			return 0
		}
		return float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNs) / 1000.0
	}
	// Warmup
	_ = runOnce()
	if runs <= 1 {
		return runOnce()
	}
	samples := make([]float64, 0, runs)
	for i := 0; i < runs; i++ {
		if us := runOnce(); us > 0 {
			samples = append(samples, us)
		}
	}
	if len(samples) == 0 {
		return 0
	}
	sort.Float64s(samples)
	return samples[len(samples)/2]
}

// TensorRef describes one uploaded model weight tensor inside bufW for GPU model probing.
type TensorRef struct {
	Role      string
	Name      string
	WinOffset uint64 // Aligned byte offset of this tensor's <= MaxStorageBufferRange SSBO window inside bufW
	WinRange  uint64 // Byte range of this tensor's SSBO window (0 = vk.WholeSize)
	ByteOff   uint32 // Byte offset relative to WinOffset
	RowBytes  uint32
	N         int
	K         int
	Type      gguf.GGMLType
}

// ProbeGPUModel empirically co-tunes wave geometries, DP4A vs F32, and kernel fusion on the actual
// model weights already uploaded into bufW using hardware GPU timestamps!
func ProbeGPUModel(
	ctx *vk.Context,
	gpuHW *GPUProfile,
	tensors []TensorRef,
	bufW *vk.BufferAlloc,
	bufAct *vk.BufferAlloc,
	xF32Off, xQ8WordOff, outOff uint32,
	layer0Q, layer0K, layer0V *TensorRef,
	layer0Gate, layer0Up *TensorRef,
) (*GPUModelProfile, error) {
	prof := &GPUModelProfile{
		ByKey: make(map[ShapeKey]int),
	}

	// 1. Deduplicate unique (Role, N, K, Type) shapes
	type shapeGroup struct {
		key    ShapeKey
		sample TensorRef
		count  int
	}
	var groups []shapeGroup
	groupIdx := make(map[ShapeKey]int)
	for _, t := range tensors {
		key := ShapeKey{Role: t.Role, N: t.N, K: t.K, Type: t.Type}
		if idx, ok := groupIdx[key]; ok {
			groups[idx].count++
		} else {
			groupIdx[key] = len(groups)
			groups = append(groups, shapeGroup{key: key, sample: t, count: 1})
		}
	}

	actRange := bufAct.Size
	if ctx.Info.MaxStorageBufferRange > 0 && actRange > uint64(ctx.Info.MaxStorageBufferRange) {
		actRange = uint64(ctx.Info.MaxStorageBufferRange)
	}
	wInfosFor := func(winOff, winRng uint64, bindings uint32) []vk.DescriptorBufferInfo {
		rng := winRng
		if rng == 0 {
			rng = bufW.Size - winOff
			if ctx.Info.MaxStorageBufferRange > 0 && rng > uint64(ctx.Info.MaxStorageBufferRange) {
				rng = uint64(ctx.Info.MaxStorageBufferRange)
			}
		}
		if bindings == 2 {
			return []vk.DescriptorBufferInfo{
				{Buffer: bufW.Buffer, Offset: winOff, Range: rng},
				{Buffer: bufAct.Buffer, Offset: 0, Range: actRange},
			}
		}
		return []vk.DescriptorBufferInfo{
			{Buffer: bufW.Buffer, Offset: winOff, Range: rng},
			{Buffer: bufAct.Buffer, Offset: 0, Range: actRange},
			{Buffer: bufAct.Buffer, Offset: 0, Range: actRange},
		}
	}

	// Prepare Q8_0 activation quantization once (and time it so DP4A comparison is apples-to-apples!)
	quantK := 0
	if layer0Q != nil {
		quantK = layer0Q.K
	} else if len(tensors) > 0 {
		quantK = tensors[0].K
	}
	if gpuHW.HasDP4A && quantK >= 32 {
		qK, err := ctx.CreateComputeKernel(spirv.EmitQuantizeQ8_0(gpuHW.SubgroupSize), 3, 16)
		if err == nil {
			qDS, err2 := ctx.AllocDescriptorSet(qK.SetLayout, wInfosFor(0, 0, 3))
			if err2 == nil {
				nBlk := uint32(quantK / 32)
				bpg := spirv.QuantQ8BlocksPerWG(gpuHW.SubgroupSize)
				qWGs := (nBlk + bpg - 1) / bpg
				qPush := [4]uint32{xF32Off, xQ8WordOff, nBlk, 0}
				prof.QuantizeQ8Us = measureDispatchGPU(ctx, qK, qDS, qPush[:], qWGs, 1, 3)
			}
			ctx.DestroyComputeKernel(qK)
		}
	}

	// Candidate WaveConfigs derived strictly from discovered GPU SubgroupSize & MaxWorkGroupInvoc!
	sub := gpuHW.SubgroupSize
	if sub == 0 {
		sub = 32
	}
	baseCandidates := []spirv.WaveConfig{
		{ThreadsPerRow: sub, RowsPerWG: 1, SubgroupSize: sub, UseSubgroupOps: gpuHW.SubgroupShuffle},
		{ThreadsPerRow: sub / 2, RowsPerWG: 2, SubgroupSize: sub, UseSubgroupOps: gpuHW.SubgroupShuffle},
		{ThreadsPerRow: sub / 4, RowsPerWG: 4, SubgroupSize: sub, UseSubgroupOps: gpuHW.SubgroupShuffle},
		{ThreadsPerRow: sub / 8, RowsPerWG: 8, SubgroupSize: sub, UseSubgroupOps: gpuHW.SubgroupShuffle},
	}
	// Filter valid candidates (ThreadsPerRow >= 4)
	var validBase []spirv.WaveConfig
	for _, c := range baseCandidates {
		if c.ThreadsPerRow >= 4 && c.ThreadsPerRow*c.RowsPerWG <= gpuHW.MaxWorkGroupInvoc {
			validBase = append(validBase, c)
		}
	}
	// Also add 2-wave high-occupancy candidates for large-N matrices (like LMHead 49152 x 576!)
	largeNCandidates := append([]spirv.WaveConfig(nil), validBase...)
	if sub*2 <= gpuHW.MaxWorkGroupInvoc && sub/4 >= 8 {
		largeNCandidates = append(largeNCandidates,
			spirv.WaveConfig{ThreadsPerRow: sub / 4, RowsPerWG: 8, SubgroupSize: sub, UseSubgroupOps: gpuHW.SubgroupShuffle},
			spirv.WaveConfig{ThreadsPerRow: sub / 2, RowsPerWG: 4, SubgroupSize: sub, UseSubgroupOps: gpuHW.SubgroupShuffle},
		)
	}

	// 2. Benchmark each unique shape across candidate WaveConfigs (+ DP4A vs F32 for Q8_0!)
	for _, g := range groups {
		t := g.sample
		weightBytes := int(t.RowBytes) * t.N
		residency := "VRAM/Unified"
		if gpuHW.CacheKneeBytes > 0 && weightBytes <= gpuHW.CacheKneeBytes {
			residency = "GPU-L2"
		}

		cands := validBase
		if t.N >= 8192 {
			cands = largeNCandidates
		}
		var allCands []spirv.WaveConfig
		for _, c := range cands {
			if !gguf.IsSOA16(t.Type) {
				allCands = append(allCands, c)
			}
			if gpuHW.HasDP4A && spirv.SupportsDP4A(t.Type) {
				dp := c
				dp.UseDP4A = true
				allCands = append(allCands, dp)
				// Multi-row x-register-reuse candidates (load xQ8 ONCE for 2 or 4 weight rows!)
				if t.N >= 512 && c.RowsPerWG*c.ThreadsPerRow <= sub {
					dp2 := dp
					dp2.RowsPerThread = 2
					allCands = append(allCands, dp2)
					if t.N >= 1024 && t.Type != gguf.TypeQ6_K && t.Type != gguf.TypeQ6_K_SOA16 {
						dp4 := dp
						dp4.RowsPerThread = 4
						allCands = append(allCands, dp4)
					}
				}
			}
		}

		bestUs := 1e18
		bestF32Us := 1e18
		bestDP4AUs := 1e18
		bestCfg := allCands[0]

		for _, cfg := range allCands {
			bindings := uint32(2)
			xArg := xF32Off
			if cfg.UseDP4A {
				bindings = 3
				xArg = xQ8WordOff
			}
			infos := wInfosFor(t.WinOffset, t.WinRange, bindings)
			code := spirv.EmitMatVec(t.Type, cfg, compose.EpiNone)
			ck, err := ctx.CreateComputeKernel(code, bindings, 32)
			if err != nil {
				continue
			}
			ds, err := ctx.AllocDescriptorSet(ck.SetLayout, infos)
			if err != nil {
				ctx.DestroyComputeKernel(ck)
				continue
			}
			gx := uint32((t.N + int(cfg.TileRows()) - 1) / int(cfg.TileRows()))
			push := [8]uint32{t.ByteOff, t.RowBytes, uint32(t.N), uint32(t.K), xArg, outOff, outOff, 0}
			us := measureDispatchGPU(ctx, ck, ds, push[:], gx, 1, 3)
			ctx.DestroyComputeKernel(ck)

			if us <= 0 {
				continue
			}
			if cfg.UseDP4A {
				if us < bestDP4AUs {
					bestDP4AUs = us
				}
			} else {
				if us < bestF32Us {
					bestF32Us = us
				}
			}
			// Account for QuantizeQ8_0 overhead amortized over projections that share the input!
			// Single projections (attn_o, ffn_down, lm_head) pay 1.0x QuantizeQ8_0;
			// shared projections (QKV=3x, GateUp=2x) amortize QuantizeQ8_0 across 2-3 matrices.
			effectiveUs := us
			if cfg.UseDP4A {
				amort := 1.0
				switch t.Role {
				case "attn_q", "attn_k", "attn_v":
					amort = 1.0 / 3.0
				case "ffn_gate", "ffn_up":
					amort = 1.0 / 2.0
				}
				effectiveUs += prof.QuantizeQ8Us * amort
			}
			if effectiveUs < bestUs {
				bestUs = effectiveUs
				bestCfg = cfg
			}
		}

		// Record raw kernel execution time for winner
		rawWinUs := bestF32Us
		if bestCfg.UseDP4A {
			rawWinUs = bestDP4AUs
		}
		gbs := 0.0
		if rawWinUs > 0 && rawWinUs < 1e17 {
			gbs = (float64(weightBytes) / 1e9) / (rawWinUs / 1e6)
		}

		plan := ShapePlan{
			Key:         g.key,
			Count:       g.count,
			WeightBytes: weightBytes,
			Residency:   residency,
			BestConfig:  bestCfg,
			BestGpuUs:   rawWinUs,
			BestGBs:     gbs,
		}
		if bestF32Us < 1e17 {
			plan.F32GpuUs = bestF32Us
		}
		if bestDP4AUs < 1e17 {
			plan.DP4AGpuUs = bestDP4AUs
		}
		prof.ByKey[g.key] = len(prof.Shapes)
		prof.Shapes = append(prof.Shapes, plan)
	}

	// 3. Empirical GPU A/B Fusion Probe #1: Unfused Q + K + V vs HorizontalQKV (in a single cmd buffer!)
	if layer0Q != nil && layer0K != nil && layer0V != nil &&
		layer0Q.WinOffset == layer0K.WinOffset && layer0K.WinOffset == layer0V.WinOffset {
		qPlan, _ := prof.PlanFor(layer0Q.Role, layer0Q.N, layer0Q.K, layer0Q.Type)
		kPlan, _ := prof.PlanFor(layer0K.Role, layer0K.N, layer0K.K, layer0K.Type)
		vPlan, _ := prof.PlanFor(layer0V.Role, layer0V.N, layer0V.K, layer0V.Type)
		unfusedUs := qPlan.BestGpuUs + kPlan.BestGpuUs + vPlan.BestGpuUs

		// Test candidate WaveConfigs for HorizontalQKV (always single-row-per-thread)
		qkvDP4AOK := gpuHW.HasDP4A && spirv.SupportsDP4A(layer0Q.Type) && spirv.SupportsDP4A(layer0K.Type) && spirv.SupportsDP4A(layer0V.Type)
		qBase := qPlan.BestConfig
		qBase.RowsPerThread = 0
		kBase := kPlan.BestConfig
		kBase.RowsPerThread = 0
		qkvCands := []spirv.WaveConfig{qBase}
		if kBase != qBase {
			qkvCands = append(qkvCands, kBase)
		}
		if qkvDP4AOK {
			for _, c := range validBase {
				dp := c
				dp.UseDP4A = true
				qkvCands = append(qkvCands, dp)
			}
		} else {
			qkvCands = append(qkvCands, validBase...)
		}

		hasSOA16QKV := gguf.IsSOA16(layer0Q.Type) || gguf.IsSOA16(layer0K.Type) || gguf.IsSOA16(layer0V.Type)
		bestFusedUs := 1e18
		bestQKVCfg := qPlan.BestConfig
		seen := make(map[spirv.WaveConfig]bool)
		for _, cfg := range qkvCands {
			if cfg.UseDP4A && !qkvDP4AOK {
				cfg.UseDP4A = false
			}
			if hasSOA16QKV && !cfg.UseDP4A {
				continue
			}
			if seen[cfg] {
				continue
			}
			seen[cfg] = true
			bindings := uint32(2)
			xArg := xF32Off
			if cfg.UseDP4A {
				bindings = 3
				xArg = xQ8WordOff
			}
			infos := wInfosFor(layer0Q.WinOffset, layer0Q.WinRange, bindings)
			ck, err := ctx.CreateComputeKernel(spirv.EmitHorizontalQKV(layer0Q.Type, layer0K.Type, layer0V.Type, cfg), bindings, 56)
			if err != nil {
				continue
			}
			ds, err := ctx.AllocDescriptorSet(ck.SetLayout, infos)
			if err != nil {
				ctx.DestroyComputeKernel(ck)
				continue
			}
			totalN := layer0Q.N + layer0K.N + layer0V.N
			gx := uint32((totalN + int(cfg.RowsPerWG) - 1) / int(cfg.RowsPerWG))
			push := [14]uint32{
				layer0Q.ByteOff, layer0K.ByteOff, layer0V.ByteOff,
				layer0Q.RowBytes, layer0K.RowBytes, layer0V.RowBytes,
				uint32(layer0Q.N), uint32(layer0K.N), uint32(layer0V.N), uint32(layer0Q.K),
				xArg, outOff, outOff + uint32(layer0Q.N), outOff + uint32(layer0Q.N+layer0K.N),
			}
			us := measureDispatchGPU(ctx, ck, ds, push[:], gx, 1, 3)
			ctx.DestroyComputeKernel(ck)
			if us > 0 && us < bestFusedUs {
				bestFusedUs = us
				bestQKVCfg = cfg
			}
		}
		if bestFusedUs < 1e17 {
			prof.QKVConfig = bestQKVCfg
			prof.QKVFusion = FusionDecision{
				Name:      "Horiz-QKV",
				UnfusedUs: unfusedUs,
				FusedUs:   bestFusedUs,
				Speedup:   unfusedUs / bestFusedUs,
				UseFused:  bestFusedUs <= unfusedUs*1.02, // saves 2 dispatch barriers inside cmd buffer too!
			}
		}
	}

	// 4. Empirical GPU A/B Fusion Probe #2: Unfused Gate + Up vs FusedGateUpSwiGLU
	if layer0Gate != nil && layer0Up != nil && layer0Gate.WinOffset == layer0Up.WinOffset {
		gPlan, _ := prof.PlanFor(layer0Gate.Role, layer0Gate.N, layer0Gate.K, layer0Gate.Type)
		uPlan, _ := prof.PlanFor(layer0Up.Role, layer0Up.N, layer0Up.K, layer0Up.Type)
		unfusedUs := gPlan.BestGpuUs + uPlan.BestGpuUs

		swiDP4AOK := gpuHW.HasDP4A && spirv.SupportsDP4A(layer0Gate.Type) && spirv.SupportsDP4A(layer0Up.Type)
		gBase := gPlan.BestConfig
		gBase.RowsPerThread = 0
		swiCands := append([]spirv.WaveConfig{gBase}, validBase...)
		if swiDP4AOK {
			for _, c := range validBase {
				dp := c
				dp.UseDP4A = true
				swiCands = append(swiCands, dp)
			}
		}

		hasSOA16Swi := gguf.IsSOA16(layer0Gate.Type) || gguf.IsSOA16(layer0Up.Type)
		bestFusedUs := 1e18
		bestSwiCfg := gPlan.BestConfig
		seen := make(map[spirv.WaveConfig]bool)
		for _, cfg := range swiCands {
			if cfg.UseDP4A && !swiDP4AOK {
				cfg.UseDP4A = false
			}
			if hasSOA16Swi && !cfg.UseDP4A {
				continue
			}
			if seen[cfg] {
				continue
			}
			seen[cfg] = true
			bindings := uint32(2)
			xArg := xF32Off
			if cfg.UseDP4A {
				bindings = 3
				xArg = xQ8WordOff
			}
			infos := wInfosFor(layer0Gate.WinOffset, layer0Gate.WinRange, bindings)
			ck, err := ctx.CreateComputeKernel(spirv.EmitFusedGateUpSwiGLU(layer0Gate.Type, layer0Up.Type, cfg), bindings, 32)
			if err != nil {
				continue
			}
			ds, err := ctx.AllocDescriptorSet(ck.SetLayout, infos)
			if err != nil {
				ctx.DestroyComputeKernel(ck)
				continue
			}
			gx := uint32((layer0Gate.N + int(cfg.RowsPerWG) - 1) / int(cfg.RowsPerWG))
			push := [8]uint32{
				layer0Gate.ByteOff, layer0Up.ByteOff, layer0Gate.RowBytes, layer0Up.RowBytes,
				uint32(layer0Gate.N), uint32(layer0Gate.K), xArg, outOff,
			}
			us := measureDispatchGPU(ctx, ck, ds, push[:], gx, 1, 3)
			ctx.DestroyComputeKernel(ck)
			if us > 0 && us < bestFusedUs {
				bestFusedUs = us
				bestSwiCfg = cfg
			}
		}
		if bestFusedUs < 1e17 {
			prof.SwiGLUConfig = bestSwiCfg
			prof.SwiGLUFusion = FusionDecision{
				Name:      "Fused-SwiGLU",
				UnfusedUs: unfusedUs,
				FusedUs:   bestFusedUs,
				Speedup:   unfusedUs / bestFusedUs,
				UseFused:  bestFusedUs <= unfusedUs*1.05, // also eliminates SiLU*Mul pass + barrier!
			}
			// Empirical A/B check: does triple-fused Gate+Up+SwiGLU+QuantQ8 (RowsPerWG=32)
			// beat FusedSwiGLU + standalone QuantQ8(hb) for this exact quant type & GPU?
			if prof.SwiGLUFusion.UseFused && gpuHW.HasDP4A && gpuHW.SubgroupSize >= 32 && gpuHW.SubgroupShuffle && layer0Gate.N%32 == 0 {
				ckQ, err := ctx.CreateComputeKernel(spirv.EmitFusedGateUpSwiGLUQuant(layer0Gate.Type, layer0Up.Type, bestSwiCfg), 3, 32)
				if err == nil {
					if dsQ, err2 := ctx.AllocDescriptorSet(ckQ.SetLayout, wInfosFor(layer0Gate.WinOffset, layer0Gate.WinRange, 3)); err2 == nil {
						xArg := xF32Off
						if bestSwiCfg.UseDP4A {
							xArg = xQ8WordOff
						}
						pushQ := [8]uint32{
							layer0Gate.ByteOff, layer0Up.ByteOff, layer0Gate.RowBytes, layer0Up.RowBytes,
							uint32(layer0Gate.N), uint32(layer0Gate.K), xArg, outOff,
						}
						tripleUs := measureDispatchGPU(ctx, ckQ, dsQ, pushQ[:], uint32(layer0Gate.N/32), 1, 3)
						// Only enable triple-fused SwiGLUQuant when strictly faster than FusedSwiGLU + QuantQ8 (avoids high-reg-pressure cold DRAM stalls!)
						if tripleUs > 0 && tripleUs < bestFusedUs+prof.QuantizeQ8Us*0.75 {
							prof.SwiGLUQuantOut = true
						}
					}
					ctx.DestroyComputeKernel(ckQ)
				}
			}
		}
	}

	return prof, nil
}

// SaveJSON writes GPUProfile to disk for instant startup reuse.
func (p *GPUProfile) SaveJSON(path string) error {
	b, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// LoadGPUProfileJSON loads a cached GPUProfile from disk.
func LoadGPUProfileJSON(path string) (*GPUProfile, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var p GPUProfile
	if err := json.Unmarshal(b, &p); err != nil {
		return nil, err
	}
	return &p, nil
}

// SaveJSON writes GPUModelProfile to disk for instant startup reuse.
func (m *GPUModelProfile) SaveJSON(path string) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// LoadGPUModelProfileJSON loads a cached GPUModelProfile from disk and rebuilds ByKey.
func LoadGPUModelProfileJSON(path string) (*GPUModelProfile, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m GPUModelProfile
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	m.ByKey = make(map[ShapeKey]int, len(m.Shapes))
	for i, s := range m.Shapes {
		m.ByKey[s.Key] = i
	}
	return &m, nil
}
