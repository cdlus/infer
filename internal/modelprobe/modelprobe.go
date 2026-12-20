package modelprobe

import (
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
	"time"

	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/pool"
)

// ResidencyTier classifies where an operator's working set sits inside the host memory hierarchy.
type ResidencyTier string

const (
	ResidencyL1   ResidencyTier = "L1"
	ResidencyL2   ResidencyTier = "L2"
	ResidencyL3   ResidencyTier = "L3/Cluster"
	ResidencyDRAM ResidencyTier = "DRAM"
)

// ShapeKey uniquely identifies a distinct matrix operator geometry inside a model.
// A 30-layer Llama/SmolLM2 model has ~210 projection matrices, but typically only 5-8 unique ShapeKeys!
type ShapeKey struct {
	Role string        `json:"role"` // e.g. "attn_q", "attn_k", "attn_v", "attn_o", "ffn_gate", "ffn_up", "ffn_down", "lm_head"
	N    int           `json:"n"`
	K    int           `json:"k"`
	Type gguf.GGMLType `json:"type"`
}

func (k ShapeKey) String() string {
	return fmt.Sprintf("%s[%dx%d %s]", k.Role, k.N, k.K, k.Type)
}

// OpShapeProfile describes one unique operator shape inside the model and the winning
// hardware-specific execution recipe empirically discovered for it.
type OpShapeProfile struct {
	Key                 ShapeKey      `json:"key"`
	Count               int           `json:"count"` // How many layers share this exact shape
	WeightBytes         int           `json:"weight_bytes"`
	DecodeFLOPs         int64         `json:"decode_flops"`
	DecodeArithInt      float64       `json:"decode_arith_intensity"` // FLOPs/Byte at M=1
	Prefill32ArithInt   float64       `json:"prefill32_arith_intensity"`
	Residency           ResidencyTier `json:"residency"`
	Regime              string        `json:"regime"` // "memory-bound" or "compute-bound"

	// Empirically tuned winning recipe on the actual host hardware + actual tensor bytes!
	BestKernelName      string  `json:"best_kernel_name"`
	BestNR              int     `json:"best_nr"`
	BestBlockN          int     `json:"best_block_n"`
	BestThreads         int     `json:"best_threads"`
	MeasuredLatencyUs   float64 `json:"measured_latency_us"`
	MeasuredBandwidthGB float64 `json:"measured_bandwidth_gbs"`
	MeasuredGFLOPS      float64 `json:"measured_gflops"`
}

// FusionBenchmark records the empirical A/B comparison of unfused vs composed execution
// on a representative layer of this specific model.
type FusionBenchmark struct {
	Name          string  `json:"name"`
	UnfusedUs     float64 `json:"unfused_us"`
	FusedUs       float64 `json:"fused_us"`
	Speedup       float64 `json:"speedup"`
	RecommendFuse bool    `json:"recommend_fuse"`
	BestThreads   int     `json:"best_threads"`
	BestBlockN    int     `json:"best_block_n"`
}

// ModelProfile captures the empirical "shape of the model" jointly evaluated against a HardwareProfile.
type ModelProfile struct {
	Name              string            `json:"name"`
	Architecture      string            `json:"architecture"`
	ProbeTimeMs       float64           `json:"probe_time_ms"`

	// Architectural dimensions
	Dim               int               `json:"dim"`
	HiddenDim         int               `json:"hidden_dim"`
	NLayers           int               `json:"n_layers"`
	NHeads            int               `json:"n_heads"`
	NKVHeads          int               `json:"n_kv_heads"`
	HeadDim           int               `json:"head_dim"`
	VocabSize         int               `json:"vocab_size"`
	GQARatio          int               `json:"gqa_ratio"`
	TiedEmbeddings    bool              `json:"tied_embeddings"`

	// Memory footprint & residency analysis
	TotalWeightBytes  int64             `json:"total_weight_bytes"`
	LayerWeightBytes  int64             `json:"layer_weight_bytes"`
	LMHeadWeightBytes int64             `json:"lm_head_weight_bytes"`
	KVBytesPerToken   int               `json:"kv_bytes_per_token"`
	ModelResidency    ResidencyTier     `json:"model_residency"`
	LayerResidency    ResidencyTier     `json:"layer_residency"`
	QuantMix          map[string]int    `json:"quant_mix"`

	// Unique model operator shapes and their empirically tuned recipes
	UniqueShapes      []OpShapeProfile  `json:"unique_shapes"`
	QKVFusion         FusionBenchmark   `json:"qkv_fusion"`
	SwiGLUFusion      FusionBenchmark   `json:"swiglu_fusion"`

	// Theoretical vs empirical token/sec roofline estimate for decode (M=1)
	EstDecodeMs       float64           `json:"est_decode_ms"`
	EstDecodeTokPerS  float64           `json:"est_decode_tok_per_s"`
}

// Options controls model shape probing depth.
type Options struct {
	Quick       bool // Fast co-tuning (~150-300ms) vs thorough (~600ms)
	SkipLiveRun bool // Analytic-only classification without timing live model tensors
}

// Analyze inspects the GGUF model's exact tensor geometry, classifies every operator against
// the discovered HardwareProfile, and benchmarks candidate composable recipes directly on the
// model's representative mmap'd tensors.
func Analyze(gf *gguf.File, hw *hwprobe.HardwareProfile, p *pool.Pool, opts Options) *ModelProfile {
	start := time.Now()
	arch, _ := gf.GetString("general.architecture")
	if arch == "" {
		arch = "llama"
	}
	name, _ := gf.GetString("general.name")

	dim, _ := gf.GetInt(arch + ".embedding_length")
	hiddenDim, _ := gf.GetInt(arch + ".feed_forward_length")
	nLayers, _ := gf.GetInt(arch + ".block_count")
	nHeads, _ := gf.GetInt(arch + ".attention.head_count")
	nKVHeads, ok := gf.GetInt(arch + ".attention.head_count_kv")
	if !ok || nKVHeads == 0 {
		nKVHeads = nHeads
	}
	headDim := 0
	if nHeads > 0 {
		headDim = dim / nHeads
	}
	if kl, ok := gf.GetInt(arch + ".attention.key_length"); ok && kl > 0 {
		headDim = kl
	}
	spec, err := gguf.ParseArchSpec(gf)
	if err == nil {
		if hiddenDim == 0 {
			hiddenDim = spec.HiddenDim
		}
		if headDim == 0 {
			headDim = spec.HeadDim
		}
		if spec.NKVHeads > 0 {
			nKVHeads = spec.NKVHeads
		}
	}
	gqa := 1
	if nKVHeads > 0 {
		gqa = nHeads / nKVHeads
	}

	vocabSize := 0
	if emb, ok := gf.Tensors["token_embd.weight"]; ok {
		vocabSize = emb.Rows()
	}
	_, hasOutput := gf.Tensors["output.weight"]
	tied := !hasOutput

	mp := &ModelProfile{
		Name:           name,
		Architecture:   arch,
		Dim:            dim,
		HiddenDim:      hiddenDim,
		NLayers:        nLayers,
		NHeads:         nHeads,
		NKVHeads:       nKVHeads,
		HeadDim:        headDim,
		VocabSize:      vocabSize,
		GQARatio:       gqa,
		TiedEmbeddings: tied,
		QuantMix:       make(map[string]int),
	}

	// Inventory all tensors & deduplicate into unique operator ShapeKeys.
	shapeMap := make(map[ShapeKey]*OpShapeProfile)
	sampleTensor := make(map[ShapeKey]*gguf.TensorInfo)

	for _, ti := range gf.TensorList {
		mp.TotalWeightBytes += int64(len(ti.Data))
		mp.QuantMix[ti.Type.String()]++

		if len(ti.Dims) < 2 {
			continue
		}
		role := classifyTensorRole(ti.Name)
		if role == "" {
			continue
		}
		key := ShapeKey{
			Role: role,
			N:    ti.Rows(),
			K:    ti.Cols(),
			Type: ti.Type,
		}
		sp, exists := shapeMap[key]
		if !exists {
			wb := len(ti.Data)
			flops := int64(2) * int64(key.N) * int64(key.K)
			ai1 := float64(flops) / float64(maxInt(wb, 1))
			ai32 := float64(32*flops) / float64(maxInt(wb, 1))
			res := classifyResidency(wb, hw)
			regime := "memory-bound"
			if ai1 >= hw.RidgePointFlopsByte {
				regime = "compute-bound"
			}
			sp = &OpShapeProfile{
				Key:               key,
				WeightBytes:       wb,
				DecodeFLOPs:       flops,
				DecodeArithInt:    ai1,
				Prefill32ArithInt: ai32,
				Residency:         res,
				Regime:            regime,
			}
			shapeMap[key] = sp
			sampleTensor[key] = ti
		}
		sp.Count++
	}

	// Also account for tied output head (token_embd.weight reused as lm_head).
	if tied {
		if emb, ok := gf.Tensors["token_embd.weight"]; ok {
			key := ShapeKey{Role: "lm_head", N: emb.Rows(), K: emb.Cols(), Type: emb.Type}
			wb := len(emb.Data)
			flops := int64(2) * int64(key.N) * int64(key.K)
			shapeMap[key] = &OpShapeProfile{
				Key:               key,
				Count:             1,
				WeightBytes:       wb,
				DecodeFLOPs:       flops,
				DecodeArithInt:    float64(flops) / float64(maxInt(wb, 1)),
				Prefill32ArithInt: float64(32*flops) / float64(maxInt(wb, 1)),
				Residency:         classifyResidency(wb, hw),
				Regime:            "memory-bound",
			}
			sampleTensor[key] = emb
		}
	}

	// Compute per-layer weight footprint, LM head footprint, and KV cache footprint (F32 K + V per layer).
	for k, sp := range shapeMap {
		if k.Role == "lm_head" {
			mp.LMHeadWeightBytes = int64(sp.WeightBytes)
		} else if k.Role != "token_embd" {
			mp.LayerWeightBytes += int64(sp.WeightBytes)
		}
	}
	kvLayers := nLayers
	if err == nil && spec.NumAttnLayers > 0 {
		kvLayers = spec.NumAttnLayers
	}
	mp.KVBytesPerToken = kvLayers * 2 * nKVHeads * headDim * 4 // F32 K + V across attention layers
	mp.ModelResidency = classifyResidency(int(minInt64(mp.TotalWeightBytes, 1<<30)), hw)
	mp.LayerResidency = classifyResidency(int(minInt64(mp.LayerWeightBytes, 1<<30)), hw)

	// Sort unique shapes deterministically by role order.
	roleOrder := map[string]int{
		"attn_q": 1, "attn_k": 2, "attn_v": 3, "attn_gate": 4, "attn_o": 5,
		"conv_in": 6, "conv_out": 7,
		"ffn_gate": 8, "ffn_up": 9, "ffn_down": 10, "lm_head": 11,
	}
	keys := make([]ShapeKey, 0, len(shapeMap))
	for k := range shapeMap {
		if k.Role == "token_embd" {
			continue // Lookup only, not a MatVec
		}
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		oi, oj := roleOrder[keys[i].Role], roleOrder[keys[j].Role]
		if oi != oj {
			return oi < oj
		}
		if keys[i].N != keys[j].N {
			return keys[i].N < keys[j].N
		}
		return keys[i].Type < keys[j].Type
	})

	// Co-tune each unique shape empirically against the host hardware using actual model tensors!
	trialDur := 15 * time.Millisecond
	if opts.Quick {
		trialDur = 3 * time.Millisecond
	}

	tunedByKey := make(map[ShapeKey]OpShapeProfile, len(keys))
	for _, key := range keys {
		sp := shapeMap[key]
		ti := sampleTensor[key]
		if opts.SkipLiveRun || p == nil {
			assignAnalyticRecipe(sp, hw)
		} else {
			tuneShapeLive(sp, ti, hw, p, trialDur, opts.Quick)
		}
		mp.UniqueShapes = append(mp.UniqueShapes, *sp)
		tunedByKey[key] = *sp
	}

	// Empirical A/B Fusion Benchmarks on Layer 0 actual tensors:
	// 1) Horizontal Q+K+V fusion vs 3 separate projections
	// 2) Horizontal+Vertical Gate+Up+SwiGLU fusion vs separate Gate + Up + SwiGLU
	if !opts.SkipLiveRun && p != nil {
		mp.QKVFusion = benchmarkQKVFusion(gf, hw, p, tunedByKey, trialDur)
		mp.SwiGLUFusion = benchmarkSwiGLUFusion(gf, hw, p, tunedByKey, trialDur)
	} else {
		mp.QKVFusion = FusionBenchmark{Name: "HorizontalQKV", RecommendFuse: true, BestThreads: hw.OptL2Threads, BestBlockN: 32}
		mp.SwiGLUFusion = FusionBenchmark{Name: "FusedSwiGLU", RecommendFuse: true, BestThreads: hw.OptL2Threads, BestBlockN: 32}
	}

	// Estimate decode latency (ms/token) from empirical operator timings.
	var totalUs float64
	for _, sp := range mp.UniqueShapes {
		if mp.QKVFusion.RecommendFuse && (sp.Key.Role == "attn_q" || sp.Key.Role == "attn_k" || sp.Key.Role == "attn_v") {
			continue
		}
		if mp.SwiGLUFusion.RecommendFuse && (sp.Key.Role == "ffn_gate" || sp.Key.Role == "ffn_up") {
			continue
		}
		totalUs += sp.MeasuredLatencyUs * float64(sp.Count)
	}
	if mp.QKVFusion.RecommendFuse && mp.QKVFusion.FusedUs > 0 {
		totalUs += mp.QKVFusion.FusedUs * float64(mp.NLayers)
	}
	if mp.SwiGLUFusion.RecommendFuse && mp.SwiGLUFusion.FusedUs > 0 {
		totalUs += mp.SwiGLUFusion.FusedUs * float64(mp.NLayers)
	}
	if totalUs > 0 {
		// Add ~12% overhead budget for RMSNorm, RoPE, KV attention, and sampling
		mp.EstDecodeMs = (totalUs * 1.12) / 1000.0
		mp.EstDecodeTokPerS = 1000.0 / mp.EstDecodeMs
	}

	mp.ProbeTimeMs = float64(time.Since(start).Microseconds()) / 1000.0
	return mp
}

func classifyTensorRole(name string) string {
	switch {
	case name == "token_embd.weight":
		return "token_embd"
	case name == "output.weight":
		return "lm_head"
	case strings.HasSuffix(name, ".attn_q.weight"):
		return "attn_q"
	case strings.HasSuffix(name, ".attn_k.weight"):
		return "attn_k"
	case strings.HasSuffix(name, ".attn_v.weight"):
		return "attn_v"
	case strings.HasSuffix(name, ".attn_qkv.weight"):
		return "attn_qkv"
	case strings.HasSuffix(name, ".attn_output.weight"):
		return "attn_o"
	case strings.HasSuffix(name, ".attn_gate.weight"):
		return "attn_gate"
	case strings.HasSuffix(name, ".shortconv.in_proj.weight"):
		return "conv_in"
	case strings.HasSuffix(name, ".shortconv.out_proj.weight"):
		return "conv_out"
	case strings.HasSuffix(name, ".ffn_gate.weight"), strings.HasSuffix(name, ".ffn_gate_exps.weight"), strings.HasSuffix(name, ".ffn_gate_shexp.weight"):
		return "ffn_gate"
	case strings.HasSuffix(name, ".ffn_up.weight"), strings.HasSuffix(name, ".ffn_up_exps.weight"), strings.HasSuffix(name, ".ffn_up_shexp.weight"):
		return "ffn_up"
	case strings.HasSuffix(name, ".ffn_down.weight"), strings.HasSuffix(name, ".ffn_down_exps.weight"), strings.HasSuffix(name, ".ffn_down_shexp.weight"):
		return "ffn_down"
	case strings.HasSuffix(name, ".ffn_gate_inp.weight"):
		return "moe_router"
	default:
		return ""
	}
}

func classifyResidency(bytes int, hw *hwprobe.HardwareProfile) ResidencyTier {
	if hw == nil {
		return ResidencyDRAM
	}
	if bytes <= hw.L1SizeBytes {
		return ResidencyL1
	}
	if bytes <= hw.L2SizeBytes {
		return ResidencyL2
	}
	if hw.L3SizeBytes > 0 && bytes <= hw.L3SizeBytes {
		return ResidencyL3
	}
	return ResidencyDRAM
}

func assignAnalyticRecipe(sp *OpShapeProfile, hw *hwprobe.HardwareProfile) {
	kd := kernel.DefaultKernelFor(sp.Key.Type, sp.Key.K)
	sp.BestKernelName = kd.Name
	sp.BestNR = kd.NR
	sp.BestBlockN = 32
	if sp.WeightBytes < hw.MinParallelBytes {
		sp.BestThreads = 1
	} else if sp.Residency == ResidencyL1 || sp.Residency == ResidencyL2 {
		sp.BestThreads = hw.OptL2Threads
	} else {
		sp.BestThreads = hw.OptDRAMThreads
	}
}

// tuneShapeLive runs a fast empirical tournament directly on this model tensor's shape
// across candidate (MicroKernelDescriptor, NumThreads) combinations.
func tuneShapeLive(sp *OpShapeProfile, ti *gguf.TensorInfo, hw *hwprobe.HardwareProfile, p *pool.Pool, trialDur time.Duration, quick bool) {
	n := ti.Rows()
	k := ti.Cols()
	rb := ti.Type.RowBytes(k)

	var candBuf [32]kernel.MicroKernelDescriptor
	allCands := kernel.CandidatesFor(ti.Type, k, candBuf[:])
	// Prefer non-scalar candidates when accelerated kernels exist so tuning stays ultra-fast.
	var cands []kernel.MicroKernelDescriptor
	for _, c := range allCands {
		if c.Backend != kernel.BackendScalar {
			cands = append(cands, c)
		}
	}
	if len(cands) == 0 {
		cands = allCands
	}
	if len(cands) == 0 {
		return
	}

	xF32 := make([]float32, k)
	for i := range xF32 {
		xF32[i] = float32((i%13)-6) * 0.05
	}
	var xQ8_0, xQ8_K []byte
	if k%32 == 0 {
		xQ8_0 = make([]byte, (k/32)*kernel.Q8_0BlockBytes)
		kernel.QuantizeQ8_0(xF32, xQ8_0)
	}
	if k%256 == 0 {
		xQ8_K = make([]byte, (k/256)*kernel.Q8_KBlockBytes)
		kernel.QuantizeQ8_K(xF32, xQ8_K)
	}
	out := make([]float32, n)

	// Candidate thread counts informed by hardware profile:
	// - L1/L2 per-layer ops stay within MaxLowLatencyThreads (avoids parked-cluster stalls!)
	// - Large DRAM ops (like LM head) may explore up to OptDRAMThreads
	maxCandT := hw.MaxLowLatencyThreads
	if sp.Residency == ResidencyDRAM && hw.OptDRAMThreads > maxCandT {
		maxCandT = hw.OptDRAMThreads
	}
	if maxCandT < 1 {
		maxCandT = 1
	}
	if maxCandT > p.MaxWorkers() {
		maxCandT = p.MaxWorkers()
	}
	var threadSet []int
	if quick {
		threadSet = uniqueSortedInts([]int{hw.OptL2Threads, maxCandT}, maxCandT)
	} else {
		threadSet = uniqueSortedInts([]int{1, 2, 3, 4, 6, 8, hw.OptL2Threads, maxCandT}, maxCandT)
	}
	mv := compose.MatrixView{Data: ti.Data, Rows: n, Cols: k, RowBytes: rb, Type: ti.Type}

	// Stage 1: Find fastest micro-kernel (NR & backend) at the analytically predicted thread count.
	initT := hw.OptL2Threads
	if sp.Residency == ResidencyDRAM {
		initT = hw.OptDRAMThreads
	}
	if sp.WeightBytes < hw.MinParallelBytes {
		initT = 1
	}

	// Pre-warm tensor mmap pages & cache lines before tournament so first candidate isn't penalized.
	if len(cands) > 0 {
		warmKD := cands[len(cands)-1]
		warmOp := compose.MatVecOp{
			Weight: mv,
			Recipe: compose.Recipe{Kernel: warmKD, BlockN: 32, NumThreads: initT},
		}
		warmOp.Execute(p, xF32, pickXQuant(warmKD.InputMode, xQ8_0, xQ8_K), out, nil)
	}

	bestKD := cands[0]
	bestUs := 1e18
	for _, kd := range cands {
		xq := pickXQuant(kd.InputMode, xQ8_0, xQ8_K)
		op := compose.MatVecOp{
			Weight: mv,
			Recipe: compose.Recipe{Kernel: kd, BlockN: 32, NumThreads: initT},
		}
		us := measureOpUs(trialDur, func() {
			op.Execute(p, xF32, xq, out, nil)
		})
		// Tie-break within 2% in favor of higher NR (lower activation traffic & better ILP)
		if us < bestUs*0.98 || (kd.NR > bestKD.NR && us <= bestUs*1.02) {
			bestUs = us
			bestKD = kd
		}
	}

	// Stage 2: Sweep thread counts with the winning micro-kernel to discover the exact
	// sweet spot between barrier overhead, L2 sharing, and DRAM saturation for THIS matrix shape!
	xqBest := pickXQuant(bestKD.InputMode, xQ8_0, xQ8_K)
	bestT := initT
	bestUs = 1e18
	for _, t := range threadSet {
		if t > n {
			continue
		}
		op := compose.MatVecOp{
			Weight: mv,
			Recipe: compose.Recipe{Kernel: bestKD, BlockN: 32, NumThreads: t},
		}
		us := measureOpUs(trialDur, func() {
			op.Execute(p, xF32, xqBest, out, nil)
		})
		// Slight hysteresis (2%) favoring fewer threads at identical latency
		if us < bestUs*0.98 || (t < bestT && us < bestUs*1.01) {
			bestUs = us
			bestT = t
		}
	}

	sp.BestKernelName = bestKD.Name
	sp.BestNR = bestKD.NR
	sp.BestBlockN = 32
	if bestKD.NR > 32 {
		sp.BestBlockN = bestKD.NR
	}
	sp.BestThreads = bestT
	sp.MeasuredLatencyUs = bestUs
	if bestUs > 0 {
		sp.MeasuredBandwidthGB = (float64(sp.WeightBytes) / 1e9) / (bestUs * 1e-6)
		sp.MeasuredGFLOPS = (float64(sp.DecodeFLOPs) / 1e9) / (bestUs * 1e-6)
	}
}

func benchmarkQKVFusion(gf *gguf.File, hw *hwprobe.HardwareProfile, p *pool.Pool, tuned map[ShapeKey]OpShapeProfile, trialDur time.Duration) FusionBenchmark {
	fb := FusionBenchmark{Name: "HorizontalQKV", BestThreads: hw.OptL2Threads, BestBlockN: 32}
	var tq, tk, tv *gguf.TensorInfo
	for l := 0; l < 64; l++ {
		prefix := fmt.Sprintf("blk.%d.", l)
		if q := gf.Tensors[prefix+"attn_q.weight"]; q != nil {
			tq = q
			tk = gf.Tensors[prefix+"attn_k.weight"]
			tv = gf.Tensors[prefix+"attn_v.weight"]
			break
		}
	}
	if tq == nil || tk == nil || tv == nil {
		return fb
	}
	k := tq.Cols()
	xF32 := make([]float32, k)
	for i := range xF32 {
		xF32[i] = float32((i%11)-5) * 0.05
	}
	var xQ8_0, xQ8_K []byte
	if k%32 == 0 {
		xQ8_0 = make([]byte, (k/32)*kernel.Q8_0BlockBytes)
		kernel.QuantizeQ8_0(xF32, xQ8_0)
	}
	if k%256 == 0 {
		xQ8_K = make([]byte, (k/256)*kernel.Q8_KBlockBytes)
		kernel.QuantizeQ8_K(xF32, xQ8_K)
	}
	outQ, outK, outV := make([]float32, tq.Rows()), make([]float32, tk.Rows()), make([]float32, tv.Rows())

	kdQ, ntQ := resolveTunedKernel(tuned, ShapeKey{Role: "attn_q", N: tq.Rows(), K: k, Type: tq.Type}, hw.OptL2Threads)
	kdK, ntK := resolveTunedKernel(tuned, ShapeKey{Role: "attn_k", N: tk.Rows(), K: k, Type: tk.Type}, hw.OptL2Threads)
	kdV, ntV := resolveTunedKernel(tuned, ShapeKey{Role: "attn_v", N: tv.Rows(), K: k, Type: tv.Type}, hw.OptL2Threads)

	opQ := compose.MatVecOp{Weight: tensorView(tq), Recipe: compose.Recipe{Kernel: kdQ, BlockN: 32, NumThreads: ntQ}}
	opK := compose.MatVecOp{Weight: tensorView(tk), Recipe: compose.Recipe{Kernel: kdK, BlockN: 32, NumThreads: ntK}}
	opV := compose.MatVecOp{Weight: tensorView(tv), Recipe: compose.Recipe{Kernel: kdV, BlockN: 32, NumThreads: ntV}}

	xqQ := pickXQuant(kdQ.InputMode, xQ8_0, xQ8_K)
	xqK := pickXQuant(kdK.InputMode, xQ8_0, xQ8_K)
	xqV := pickXQuant(kdV.InputMode, xQ8_0, xQ8_K)

	fb.UnfusedUs = measureOpUs(trialDur, func() {
		opQ.Execute(p, xF32, xqQ, outQ, nil)
		opK.Execute(p, xF32, xqK, outK, nil)
		opV.Execute(p, xF32, xqV, outV, nil)
	})

	// Sweep thread counts for horizontally fused Q+K+V
	bestUs := 1e18
	bestT := hw.OptL2Threads
	maxCandT := hw.MaxLowLatencyThreads
	if maxCandT < 1 {
		maxCandT = 1
	}
	for _, t := range uniqueSortedInts([]int{1, 2, 3, 4, hw.OptL2Threads, maxCandT}, maxCandT) {
		fused := compose.HorizontalQKVOp{
			Projs: [3]compose.SubProjection{
				{Weight: tensorView(tq), Kernel: kdQ},
				{Weight: tensorView(tk), Kernel: kdK},
				{Weight: tensorView(tv), Kernel: kdV},
			},
			NumThreads: t,
			BlockN:     32,
		}
		us := measureOpUs(trialDur, func() {
			fused.Execute(p, xF32, xQ8_0, xQ8_K, outQ, outK, outV)
		})
		if us < bestUs {
			bestUs = us
			bestT = t
		}
	}
	fb.FusedUs = bestUs
	fb.BestThreads = bestT
	if fb.FusedUs > 0 {
		fb.Speedup = fb.UnfusedUs / fb.FusedUs
	}
	fb.RecommendFuse = fb.FusedUs <= fb.UnfusedUs*1.02
	return fb
}

func benchmarkSwiGLUFusion(gf *gguf.File, hw *hwprobe.HardwareProfile, p *pool.Pool, tuned map[ShapeKey]OpShapeProfile, trialDur time.Duration) FusionBenchmark {
	fb := FusionBenchmark{Name: "FusedGateUpSwiGLU", BestThreads: hw.OptL2Threads, BestBlockN: 32}
	tg := gf.Tensors["blk.0.ffn_gate.weight"]
	tu := gf.Tensors["blk.0.ffn_up.weight"]
	if tg == nil || tu == nil {
		return fb
	}
	k := tg.Cols()
	n := tg.Rows()
	xF32 := make([]float32, k)
	for i := range xF32 {
		xF32[i] = float32((i%11)-5) * 0.05
	}
	var xQ8_0, xQ8_K []byte
	if k%32 == 0 {
		xQ8_0 = make([]byte, (k/32)*kernel.Q8_0BlockBytes)
		kernel.QuantizeQ8_0(xF32, xQ8_0)
	}
	if k%256 == 0 {
		xQ8_K = make([]byte, (k/256)*kernel.Q8_KBlockBytes)
		kernel.QuantizeQ8_K(xF32, xQ8_K)
	}
	outGate, outUp, outSwi := make([]float32, n), make([]float32, n), make([]float32, n)

	kdG, ntG := resolveTunedKernel(tuned, ShapeKey{Role: "ffn_gate", N: n, K: k, Type: tg.Type}, hw.OptL2Threads)
	kdU, ntU := resolveTunedKernel(tuned, ShapeKey{Role: "ffn_up", N: n, K: k, Type: tu.Type}, hw.OptL2Threads)

	opG := compose.MatVecOp{Weight: tensorView(tg), Recipe: compose.Recipe{Kernel: kdG, BlockN: 32, NumThreads: ntG}}
	opU := compose.MatVecOp{Weight: tensorView(tu), Recipe: compose.Recipe{Kernel: kdU, BlockN: 32, NumThreads: ntU}}
	xqG := pickXQuant(kdG.InputMode, xQ8_0, xQ8_K)
	xqU := pickXQuant(kdU.InputMode, xQ8_0, xQ8_K)

	fb.UnfusedUs = measureOpUs(trialDur, func() {
		opG.Execute(p, xF32, xqG, outGate, nil)
		opU.Execute(p, xF32, xqU, outUp, nil)
		kernel.SwiGLUF32(outSwi, outGate, outUp)
	})

	bestUs := 1e18
	bestT := hw.OptL2Threads
	bestBlock := 32
	maxCandT := hw.MaxLowLatencyThreads
	if maxCandT < 1 {
		maxCandT = 1
	}
	for _, t := range uniqueSortedInts([]int{1, 2, 3, 4, hw.OptL2Threads, maxCandT}, maxCandT) {
		for _, bn := range []int{16, 32, 64} {
			fused := compose.FusedSwiGLUOp{
				Gate:       compose.SubProjection{Weight: tensorView(tg), Kernel: kdG},
				Up:         compose.SubProjection{Weight: tensorView(tu), Kernel: kdU},
				NumThreads: t,
				BlockN:     bn,
			}
			us := measureOpUs(trialDur, func() {
				fused.Execute(p, xF32, xQ8_0, xQ8_K, outSwi)
			})
			if us < bestUs {
				bestUs = us
				bestT = t
				bestBlock = bn
			}
		}
	}
	fb.FusedUs = bestUs
	fb.BestThreads = bestT
	fb.BestBlockN = bestBlock
	if fb.FusedUs > 0 {
		fb.Speedup = fb.UnfusedUs / fb.FusedUs
	}
	fb.RecommendFuse = fb.FusedUs <= fb.UnfusedUs*1.02
	return fb
}

func resolveTunedKernel(tuned map[ShapeKey]OpShapeProfile, key ShapeKey, fallbackT int) (kernel.MicroKernelDescriptor, int) {
	if sp, ok := tuned[key]; ok {
		for _, kd := range kernel.AllMicroKernels() {
			if kd.Name == sp.BestKernelName {
				return kd, sp.BestThreads
			}
		}
	}
	return kernel.DefaultKernelFor(key.Type, key.K), fallbackT
}

func tensorView(ti *gguf.TensorInfo) compose.MatrixView {
	return compose.MatrixView{
		Data:     ti.Data,
		Rows:     ti.Rows(),
		Cols:     ti.Cols(),
		RowBytes: ti.Type.RowBytes(ti.Cols()),
		Type:     ti.Type,
	}
}

func pickXQuant(mode kernel.InputQuantMode, q80, q8k []byte) []byte {
	switch mode {
	case kernel.InputQ8_0:
		return q80
	case kernel.InputQ8_K:
		return q8k
	default:
		return nil
	}
}

func measureOpUs(target time.Duration, fn func()) float64 {
	fn() // warmup 1
	fn() // warmup 2
	// Use 100ns monotonic QPC timer and take the minimum of 5 calibrated bursts
	// to reject Windows OS scheduling outliers cleanly!
	subTargetNs := target.Nanoseconds() / 5
	if subTargetNs < 1_500_000 {
		subTargetNs = 1_500_000
	}
	iters := 1
	for {
		t0 := hires.NowNs()
		for i := 0; i < iters; i++ {
			fn()
		}
		el := hires.NowNs() - t0
		if el >= subTargetNs || iters >= 4096 {
			if el <= 0 {
				el = 1
			}
			best := float64(el) / (float64(iters) * 1000.0)
			for round := 0; round < 4; round++ {
				t1 := hires.NowNs()
				for i := 0; i < iters; i++ {
					fn()
				}
				el2 := hires.NowNs() - t1
				if el2 > 0 {
					cur := float64(el2) / (float64(iters) * 1000.0)
					if cur < best {
						best = cur
					}
				}
			}
			return best
		}
		iters *= 2
	}
}

func uniqueSortedInts(vals []int, maxVal int) []int {
	seen := make(map[int]bool, len(vals))
	var out []int
	for _, v := range vals {
		if v < 1 {
			v = 1
		}
		if v > maxVal {
			v = maxVal
		}
		if !seen[v] {
			seen[v] = true
			out = append(out, v)
		}
	}
	sort.Ints(out)
	return out
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func minInt64(a, b int64) int64 {
	if a < b {
		return a
	}
	return b
}

// Summary formats a human-readable diagnostic report of the discovered model shape & co-tuned recipes.
func (m *ModelProfile) Summary() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "=== Model Shape Profile (%.1f ms) ===\n", m.ProbeTimeMs)
	fmt.Fprintf(&sb, "Model: %s (%s) | Layers=%d Dim=%d Hidden=%d Heads=%d/%d (GQA %dx) HeadDim=%d Vocab=%d Tied=%v\n",
		m.Name, m.Architecture, m.NLayers, m.Dim, m.HiddenDim, m.NHeads, m.NKVHeads, m.GQARatio, m.HeadDim, m.VocabSize, m.TiedEmbeddings)
	fmt.Fprintf(&sb, "Footprint: Total=%.1f MiB (%s) | Per-Layer=%.2f MiB (%s) | LM-Head=%.2f MiB | KV=%d KiB/tok\n",
		float64(m.TotalWeightBytes)/(1024*1024), m.ModelResidency,
		float64(m.LayerWeightBytes)/(1024*1024), m.LayerResidency,
		float64(m.LMHeadWeightBytes)/(1024*1024), m.KVBytesPerToken>>10)
	fmt.Fprintf(&sb, "Quantization Mix: %v\n", m.QuantMix)
	fmt.Fprintf(&sb, "Co-Tuned Unique Operator Shapes (%d distinct shapes across %d layers):\n", len(m.UniqueShapes), m.NLayers)
	for _, sp := range m.UniqueShapes {
		fmt.Fprintf(&sb, "  %-10s %5dx%-4d %-4s (x%-2d) %7.1f KiB [%-10s] -> %-16s %2dT | %7.1f us | %5.1f GB/s | %5.1f GFLOP/s\n",
			sp.Key.Role, sp.Key.N, sp.Key.K, sp.Key.Type, sp.Count,
			float64(sp.WeightBytes)/1024.0, sp.Residency,
			sp.BestKernelName, sp.BestThreads, sp.MeasuredLatencyUs, sp.MeasuredBandwidthGB, sp.MeasuredGFLOPS)
	}
	fmt.Fprintf(&sb, "Composable Fusion A/B Probes (Layer 0 real weights):\n")
	fmt.Fprintf(&sb, "  %-18s: unfused=%6.1f us vs fused=%6.1f us (%.2fx, %dT, blockN=%d) -> fuse=%v\n",
		m.QKVFusion.Name, m.QKVFusion.UnfusedUs, m.QKVFusion.FusedUs, m.QKVFusion.Speedup,
		m.QKVFusion.BestThreads, m.QKVFusion.BestBlockN, m.QKVFusion.RecommendFuse)
	fmt.Fprintf(&sb, "  %-18s: unfused=%6.1f us vs fused=%6.1f us (%.2fx, %dT, blockN=%d) -> fuse=%v\n",
		m.SwiGLUFusion.Name, m.SwiGLUFusion.UnfusedUs, m.SwiGLUFusion.FusedUs, m.SwiGLUFusion.Speedup,
		m.SwiGLUFusion.BestThreads, m.SwiGLUFusion.BestBlockN, m.SwiGLUFusion.RecommendFuse)
	if m.EstDecodeTokPerS > 0 {
		fmt.Fprintf(&sb, "Co-Design Roofline Forecast: ~%.2f ms/tok (~%.1f tok/s decode)\n", m.EstDecodeMs, m.EstDecodeTokPerS)
	}
	return sb.String()
}

// SaveJSON writes the discovered ModelProfile to disk for sub-millisecond startup caching.
func (m *ModelProfile) SaveJSON(path string) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// LoadJSON loads a previously cached ModelProfile from disk.
func LoadJSON(path string) (*ModelProfile, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m ModelProfile
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	return &m, nil
}
