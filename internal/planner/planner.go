package planner

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hires"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/modelprobe"
)

// ExpertPlan holds pre-compiled zero-alloc operators for one Sparse MoE expert.
type ExpertPlan struct {
	SwiGLU compose.FusedSwiGLUOp
	DownOp compose.MatVecOp
}

// LayerPlan holds the statically compiled, zero-allocation composable operators for one Transformer block.
type LayerPlan struct {
	LayerIdx int

	// Pre-attention & pre-FFN RMSNorm weights (zero-copy mmap slices)
	AttnNorm []float32
	FFNNorm  []float32

	// Optional QK-Norm (Qwen3 / Gemma 3 / LFM3) & Post-Norms (Gemma 2/3 / LFM3)
	QNorm         []float32
	KNorm         []float32
	PostAttnNorm  []float32
	PostFFNNorm   []float32
	SlidingWindow int  // > 0 limits attention to [pos - SlidingWindow + 1 .. pos]
	UseSWARoPE    bool // true = use local RopeFreqBaseSWA (Gemma 3 / LFM3 SWA layers)

	// Tri-Hybrid ShortConv layer support (Liquid AI LFM2 / LFM3)
	IsConv               bool
	ConvLayerIdx         int
	KVLayerIdx           int
	ShortConvInOp        compose.MatVecOp
	ShortConvInNeedQ8_0  bool
	ShortConvInNeedQ8_K  bool
	ShortConvW           []float32
	ShortConvOutOp       compose.MatVecOp
	ShortConvOutNeedQ8_0 bool
	ShortConvOutNeedQ8_K bool

	// Attention Q/K/V projection (horizontally fused OR individual; handles Phi-3 fused attn_qkv!)
	UseFusedQKV     bool
	QKV             compose.HorizontalQKVOp
	QOp             compose.MatVecOp
	KOp             compose.MatVecOp
	VOp             compose.MatVecOp
	QKVNeedQ8_0      bool
	QKVNeedQ8_K      bool
	QKVNeedF32       bool
	HasAttnGate      bool
	AttnGateOp      compose.MatVecOp
	AttnGateNeedQ8_0 bool
	AttnGateNeedQ8_K bool

	// Attention Output projection (vertically fused with + Residual unless PostAttnNorm != nil!)
	AttnOOp       compose.MatVecOp
	AttnONeedQ8_0 bool
	AttnONeedQ8_K bool

	// Dense FFN Gate + Up (+ SwiGLU/GeGLU horizontal+vertical fusion OR individual)
	UseFusedSwiGLU bool
	SwiGLU         compose.FusedSwiGLUOp
	GateOp         compose.MatVecOp
	UpOp           compose.MatVecOp
	FFNNeedQ8_0    bool
	FFNNeedQ8_K    bool
	FFNNeedF32     bool

	// Dense FFN Down projection (vertically fused with + Residual unless PostFFNNorm != nil!)
	FFNDownOp       compose.MatVecOp
	FFNDownNeedQ8_0 bool
	FFNDownNeedQ8_K bool

	// Sparse Mixture-of-Experts FFN (Mixtral, Qwen2/3-MoE, DeepSeek-MoE, OLMoE)
	IsMoE            bool
	RouterOp         compose.MatVecOp
	RouterNeedQ8_0   bool
	RouterNeedQ8_K   bool
	Experts          []ExpertPlan
	MoENeedQ8_0      bool
	MoENeedQ8_K      bool
	MoEDownNeedQ8_0  bool
	MoEDownNeedQ8_K  bool
	HasSharedExpert  bool
	SharedGateWeight []float32 // optional Qwen2-MoE ffn_gate_inp_shexp.weight
	SharedExpert     ExpertPlan
	SharedNeedQ8_0   bool
	SharedNeedQ8_K   bool
	SharedDownQ8_0   bool
	SharedDownQ8_K   bool
}

// ExecutionPlan is the complete, immutable (except runtime slot pointers), zero-allocation
// co-designed schedule produced from (HardwareProfile x ModelProfile).
type ExecutionPlan struct {
	Hardware *hwprobe.HardwareProfile
	Model    *modelprobe.ModelProfile
	Spec     gguf.ArchSpec

	// Model hyperparameters
	Arch         string
	Dim          int
	HiddenDim    int
	NLayers      int
	NHeads       int
	NKVHeads     int
	HeadDim      int
	RotDim       int
	VocabSize    int
	MaxSeqLen    int
	RMSNormEps   float32
	RopeFreqBase float32
	RopeNeoX     bool

	// Embeddings & final norm
	TokenEmbd  compose.MatrixView
	LMHeadRaw  compose.MatrixView // Original row-major mmap'd LM-Head (before I4/I8 repacking; 0 extra RAM)
	OutputNorm []float32
	LMHeadOp   compose.MatVecOp
	LMNeedQ8_0 bool
	LMNeedQ8_K bool
	LMNeedF32  bool

	// Per-layer compiled composable operator plans
	Layers []LayerPlan

	// Multi-head attention parallelism chosen by co-design planner
	AttnThreads     int // Short-context (pos < 128) attention workers (cluster-local)
	LongAttnThreads int // Long-context (pos >= 128) attention workers (scales across all hot cores!)

	// KleidiAI-style load-time CPU NR=4 weight interleaving telemetry
	RepackedTensors int
	RepackTimeMs    float64
}

// Compile joins HardwareProfile x ModelProfile x GGUF tensors into a static, zero-allocation ExecutionPlan.
func Compile(gf *gguf.File, hw *hwprobe.HardwareProfile, mp *modelprobe.ModelProfile, maxSeqLen int) (*ExecutionPlan, error) {
	spec, err := gguf.ParseArchSpec(gf)
	if err != nil {
		return nil, fmt.Errorf("planner: %w", err)
	}
	arch := spec.Arch
	eps := spec.RMSNormEps
	ropeBase := spec.RopeFreqBase
	rotDim := spec.RotDim
	ctxLen := spec.ContextLen
	if maxSeqLen <= 0 {
		maxSeqLen = ctxLen
		if maxSeqLen > 4096 {
			maxSeqLen = 4096 // Keep default KV cache arena compact unless caller explicitly asks for more
		}
	} else if ctxLen > 0 && maxSeqLen > ctxLen {
		maxSeqLen = ctxLen
	}
	ropeNeoX := spec.RopeNeoX

	// Index tuned recipes by ShapeKey.
	// Cluster Thread Harmonization: once a low-latency core cluster (e.g. 4T) is kept hot
	// by layer operators, letting other >=128 KiB parallel ops in the same layer drop to 2T/3T
	// wastes already-awake sibling cores spinning idle. Harmonize parallel ops >= 128 KiB to
	// the winning low-latency cluster width for maximum throughput and 0 mid-token park/wake!
	// Choose a single symmetric core-cluster thread count for per-layer decode ops so
	// workers stay hot on balanced L2/DRAM clusters (avoiding unbalanced 4+4+2 cluster skew
	// when a single noisy 15ms L2-warm probe briefly picks a higher thread count).
	// Compute the weight-byte-weighted majority thread count across layer shapes.
	votesByT := make(map[int]int64, 8)
	var totalLayerVotes int64
	for _, sp := range mp.UniqueShapes {
		if sp.Key.Role == "lm_head" || sp.BestThreads < 2 || sp.WeightBytes < 128<<10 {
			continue
		}
		w := int64(sp.WeightBytes) * int64(maxInt(1, sp.Count))
		votesByT[sp.BestThreads] += w
		totalLayerVotes += w
	}
	if mp.QKVFusion.RecommendFuse && mp.QKVFusion.BestThreads >= 2 && totalLayerVotes > 0 {
		votesByT[mp.QKVFusion.BestThreads] += totalLayerVotes / 6
	}
	if mp.SwiGLUFusion.RecommendFuse && mp.SwiGLUFusion.BestThreads >= 2 && totalLayerVotes > 0 {
		votesByT[mp.SwiGLUFusion.BestThreads] += totalLayerVotes / 4
	}
	clusterT := 1
	var bestVotes int64
	for t, v := range votesByT {
		if v > bestVotes || (v == bestVotes && t < clusterT) {
			bestVotes = v
			clusterT = t
		}
	}
	if bestVotes == 0 && hw != nil && hw.OptL2Threads > 1 {
		clusterT = hw.OptL2Threads
	}
	if hw != nil && hw.MaxLowLatencyThreads > 0 && clusterT > hw.MaxLowLatencyThreads {
		clusterT = hw.MaxLowLatencyThreads
	}

	recipeByShape := make(map[modelprobe.ShapeKey]compose.Recipe, len(mp.UniqueShapes))
	for _, sp := range mp.UniqueShapes {
		kd := findKernelByName(sp.BestKernelName, sp.Key.Type, sp.Key.K)
		nt := maxInt(1, sp.BestThreads)
		if sp.Key.Role != "lm_head" && nt >= 2 && sp.WeightBytes >= 128<<10 && clusterT >= 2 {
			nt = clusterT
		}
		// Coarse dynamic work-stealing pays off on large >=4 MiB layer matrices (e.g. Gemma-3 4.1 MiB
		// FFNDown, LFM3 6.9-12.6 MiB ConvIn/FFNDown); smaller <=3.3 MiB matrices (e.g. Qwen3) run
		// faster with static contiguous streams (zero atomic RMW contention).
		useDyn := false
		dynChunk := 0
		if sp.WeightBytes >= 4<<20 && nt >= 4 && sp.Key.N >= 1024 {
			useDyn = true
			dynChunk = 128
			if sp.Key.N >= 4096 {
				dynChunk = 256
			}
		}
		recipeByShape[sp.Key] = compose.Recipe{
			Kernel:       kd,
			BlockN:       clampBlockN(sp.BestBlockN, kd.NR),
			NumThreads:   nt,
			UseDynamic:   useDyn,
			DynamicChunk: dynChunk,
		}
	}

	embTI, ok := gf.Tensors["token_embd.weight"]
	if !ok {
		return nil, fmt.Errorf("planner: missing token_embd.weight")
	}
	outNormTI, ok := gf.Tensors["output_norm.weight"]
	if !ok {
		return nil, fmt.Errorf("planner: missing output_norm.weight")
	}
	outNorm, err := outNormTI.Float32Slice()
	if err != nil {
		return nil, fmt.Errorf("planner: output_norm.weight: %w", err)
	}
	lmTI := gf.Tensors["output.weight"]
	if lmTI == nil {
		lmTI = embTI // Tied word embeddings (e.g. SmolLM2-135M, Qwen2.5-0.5B)
	}

	lmRecipe := lookupRecipe(recipeByShape, modelprobe.ShapeKey{
		Role: "lm_head", N: lmTI.Rows(), K: lmTI.Cols(), Type: lmTI.Type,
	}, hw)
	// Enable coarse work-stealing on large vocab LM-Heads (e.g. Qwen3 151K = 161 MiB) so
	// OS timer/background jitter on one core never stalls 7-9 sibling cores at the final barrier!
	if lmTI.Rows() >= 16384 && lmRecipe.NumThreads >= 4 {
		lmRecipe.UseDynamic = true
		lmRecipe.DynamicChunk = 2048
	}

	attnThreads := mp.NHeads
	if hw != nil && hw.OptL2Threads > 0 && attnThreads > hw.OptL2Threads {
		attnThreads = hw.OptL2Threads
	}
	longAttnThreads := mp.NHeads
	if clusterT > 0 && longAttnThreads > clusterT {
		longAttnThreads = clusterT
	}
	if longAttnThreads < 1 {
		longAttnThreads = 1
	}
	if attnThreads > 4 {
		attnThreads = 4 // Keep small multi-head KV attention within a single L2 core cluster
	}
	if attnThreads < 1 {
		attnThreads = 1
	}

	plan := &ExecutionPlan{
		Hardware:     hw,
		Model:        mp,
		Spec:         spec,
		Arch:         arch,
		Dim:          spec.Dim,
		HiddenDim:    spec.HiddenDim,
		NLayers:      spec.NLayers,
		NHeads:       spec.NHeads,
		NKVHeads:     spec.NKVHeads,
		HeadDim:      spec.HeadDim,
		RotDim:       rotDim,
		VocabSize:    spec.VocabSize,
		MaxSeqLen:    maxSeqLen,
		RMSNormEps:   eps,
		RopeFreqBase: ropeBase,
		RopeNeoX:     ropeNeoX,
		TokenEmbd:    toMatrixView(embTI),
		LMHeadRaw:    toMatrixView(lmTI),
		OutputNorm:   outNorm,
		LMHeadOp: compose.MatVecOp{
			Weight:   toMatrixView(lmTI),
			Epilogue: compose.EpiNone,
			Recipe:   lmRecipe,
		},
		LMNeedQ8_0:      lmRecipe.Kernel.InputMode == kernel.InputQ8_0,
		LMNeedQ8_K:      lmRecipe.Kernel.InputMode == kernel.InputQ8_K,
		LMNeedF32:       lmRecipe.Kernel.InputMode == kernel.InputF32,
		Layers:          make([]LayerPlan, spec.NLayers),
		AttnThreads:     attnThreads,
		LongAttnThreads: longAttnThreads,
	}

	qDim := spec.NHeads * spec.HeadDim
	kvDim := spec.NKVHeads * spec.HeadDim
	kvIdx := 0
	convIdx := 0

	for l := 0; l < spec.NLayers; l++ {
		prefix := fmt.Sprintf("blk.%d.", l)
		lp := &plan.Layers[l]
		lp.LayerIdx = l
		lp.SlidingWindow = spec.LayerSlidingWindow(l)
		lp.UseSWARoPE = spec.LayerUsesSWARoPE(l)

		an, err := mustF32Tensor(gf, prefix+"attn_norm.weight")
		if err != nil {
			return nil, err
		}
		fn, err := mustF32Tensor(gf, prefix+"ffn_norm.weight")
		if err != nil {
			return nil, err
		}
		lp.AttnNorm = an
		lp.FFNNorm = fn
		lp.QNorm = optF32Tensor(gf, prefix+"attn_q_norm.weight")
		lp.KNorm = optF32Tensor(gf, prefix+"attn_k_norm.weight")
		lp.PostAttnNorm = optF32Tensor(gf, prefix+"post_attention_norm.weight")
		if pfn := gguf.ResolvePostFFNNorm(gf, l); pfn != nil {
			lp.PostFFNNorm, _ = pfn.Float32Slice()
		}

		if l < len(spec.LayerIsConv) && spec.LayerIsConv[l] {
			lp.IsConv = true
			lp.ConvLayerIdx = convIdx
			convIdx++
			tIn, err := mustTensor(gf, prefix+"shortconv.in_proj.weight")
			if err != nil {
				return nil, err
			}
			cw, err := mustF32Tensor(gf, prefix+"shortconv.conv.weight")
			if err != nil {
				return nil, err
			}
			tOut, err := mustTensor(gf, prefix+"shortconv.out_proj.weight")
			if err != nil {
				return nil, err
			}
			rIn := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "conv_in", N: tIn.Rows(), K: tIn.Cols(), Type: tIn.Type}, hw)
			rOut := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "conv_out", N: tOut.Rows(), K: tOut.Cols(), Type: tOut.Type}, hw)
			lp.ShortConvInOp = compose.MatVecOp{Weight: toMatrixView(tIn), Epilogue: compose.EpiNone, Recipe: rIn}
			lp.ShortConvInNeedQ8_0 = rIn.Kernel.InputMode == kernel.InputQ8_0
			lp.ShortConvInNeedQ8_K = rIn.Kernel.InputMode == kernel.InputQ8_K
			lp.ShortConvW = cw
			outEpi := compose.EpiAddResidual
			if lp.PostAttnNorm != nil {
				outEpi = compose.EpiNone
			}
			lp.ShortConvOutOp = compose.MatVecOp{Weight: toMatrixView(tOut), Epilogue: outEpi, Recipe: rOut}
			lp.ShortConvOutNeedQ8_0 = rOut.Kernel.InputMode == kernel.InputQ8_0
			lp.ShortConvOutNeedQ8_K = rOut.Kernel.InputMode == kernel.InputQ8_K
		} else {
			lp.KVLayerIdx = kvIdx
			kvIdx++
			// Resolve Q/K/V (handles both standalone tensors and Phi-3/Phi-4 fused attn_qkv!)
			sq, sk, sv, sqB, skB, svB, err := gguf.ResolveQKV(gf, l, qDim, kvDim)
			if err != nil {
				return nil, fmt.Errorf("planner: %w", err)
			}
			to, err := mustTensor(gf, prefix+"attn_output.weight")
			if err != nil {
				return nil, err
			}

			var qBias, kBias, vBias []float32
			if sqB != nil {
				qBias = sliceF32(sqB.Data, sqB.Rows)
			}
			if skB != nil {
				kBias = sliceF32(skB.Data, skB.Rows)
			}
			if svB != nil {
				vBias = sliceF32(svB.Data, svB.Rows)
			}

			rQ := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "attn_q", N: sq.Rows, K: sq.Cols, Type: sq.Type}, hw)
			rK := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "attn_k", N: sk.Rows, K: sk.Cols, Type: sk.Type}, hw)
			rV := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "attn_v", N: sv.Rows, K: sv.Cols, Type: sv.Type}, hw)
			rO := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "attn_o", N: to.Rows(), K: to.Cols(), Type: to.Type}, hw)

			qkvThreads := maxInt(1, mp.QKVFusion.BestThreads)
			if qkvThreads >= 2 && clusterT >= 2 {
				qkvThreads = clusterT
			}
			qkvBytes := len(sq.Data) + len(sk.Data) + len(sv.Data)
			lp.UseFusedQKV = mp.QKVFusion.RecommendFuse
			lp.QKV = compose.HorizontalQKVOp{
				Projs: [3]compose.SubProjection{
					{Weight: sliceToMatrixView(sq), Bias: qBias, Kernel: rQ.Kernel},
					{Weight: sliceToMatrixView(sk), Bias: kBias, Kernel: rK.Kernel},
					{Weight: sliceToMatrixView(sv), Bias: vBias, Kernel: rV.Kernel},
				},
				NumThreads: qkvThreads,
				BlockN:     clampBlockN(mp.QKVFusion.BestBlockN, 4),
				UseDynamic: qkvBytes >= 8<<20 && qkvThreads >= 4 && sq.Rows%8 == 0 && sk.Rows%8 == 0 && sv.Rows%8 == 0,
				DynChunk:   256,
			}
			qEpi, kEpi, vEpi := compose.EpiNone, compose.EpiNone, compose.EpiNone
			if qBias != nil {
				qEpi = compose.EpiAddBias
			}
			if kBias != nil {
				kEpi = compose.EpiAddBias
			}
			if vBias != nil {
				vEpi = compose.EpiAddBias
			}
			lp.QOp = compose.MatVecOp{Weight: sliceToMatrixView(sq), Bias: qBias, Epilogue: qEpi, Recipe: rQ}
			lp.KOp = compose.MatVecOp{Weight: sliceToMatrixView(sk), Bias: kBias, Epilogue: kEpi, Recipe: rK}
			lp.VOp = compose.MatVecOp{Weight: sliceToMatrixView(sv), Bias: vBias, Epilogue: vEpi, Recipe: rV}
			lp.QKVNeedQ8_0 = rQ.Kernel.InputMode == kernel.InputQ8_0 || rK.Kernel.InputMode == kernel.InputQ8_0 || rV.Kernel.InputMode == kernel.InputQ8_0
			lp.QKVNeedQ8_K = rQ.Kernel.InputMode == kernel.InputQ8_K || rK.Kernel.InputMode == kernel.InputQ8_K || rV.Kernel.InputMode == kernel.InputQ8_K
			lp.QKVNeedF32 = rQ.Kernel.InputMode == kernel.InputF32 || rK.Kernel.InputMode == kernel.InputF32 || rV.Kernel.InputMode == kernel.InputF32

			if agTI, ok := gf.Tensors[prefix+"attn_gate.weight"]; ok {
				rAG := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "attn_gate", N: agTI.Rows(), K: agTI.Cols(), Type: agTI.Type}, hw)
				lp.HasAttnGate = true
				lp.AttnGateOp = compose.MatVecOp{Weight: toMatrixView(agTI), Epilogue: compose.EpiNone, Recipe: rAG}
				lp.AttnGateNeedQ8_0 = rAG.Kernel.InputMode == kernel.InputQ8_0
				lp.AttnGateNeedQ8_K = rAG.Kernel.InputMode == kernel.InputQ8_K
				lp.QKVNeedQ8_0 = lp.QKVNeedQ8_0 || lp.AttnGateNeedQ8_0
				lp.QKVNeedQ8_K = lp.QKVNeedQ8_K || lp.AttnGateNeedQ8_K
				lp.QKVNeedF32 = lp.QKVNeedF32 || rAG.Kernel.InputMode == kernel.InputF32
			}

			// Vertically compose Attention Output with Residual Add unless PostAttnNorm runs first (Gemma 2/3, LFM3)!
			oEpi := compose.EpiAddResidual
			if lp.PostAttnNorm != nil {
				oEpi = compose.EpiNone
			}
			lp.AttnOOp = compose.MatVecOp{
				Weight:   toMatrixView(to),
				Epilogue: oEpi,
				Recipe:   rO,
			}
			lp.AttnONeedQ8_0 = rO.Kernel.InputMode == kernel.InputQ8_0
			lp.AttnONeedQ8_K = rO.Kernel.InputMode == kernel.InputQ8_K
		}

		swiThreads := maxInt(1, mp.SwiGLUFusion.BestThreads)
		if swiThreads >= 2 && clusterT >= 2 {
			swiThreads = clusterT
		}

		// Sparse MoE vs Dense FFN
		if routerTI, hasMoE := gf.Tensors[prefix+"ffn_gate_inp.weight"]; hasMoE && spec.IsMoE() {
			lp.IsMoE = true
			rR := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "moe_router", N: routerTI.Rows(), K: routerTI.Cols(), Type: routerTI.Type}, hw)
			lp.RouterOp = compose.MatVecOp{Weight: toMatrixView(routerTI), Epilogue: compose.EpiNone, Recipe: rR}
			lp.RouterNeedQ8_0 = rR.Kernel.InputMode == kernel.InputQ8_0
			lp.RouterNeedQ8_K = rR.Kernel.InputMode == kernel.InputQ8_K

			lp.Experts = make([]ExpertPlan, spec.ExpertCount)
			gExps := gf.Tensors[prefix+"ffn_gate_exps.weight"]
			uExps := gf.Tensors[prefix+"ffn_up_exps.weight"]
			dExps := gf.Tensors[prefix+"ffn_down_exps.weight"]
			for e := 0; e < spec.ExpertCount; e++ {
				var gMV, uMV, dMV compose.MatrixView
				if gExps != nil && uExps != nil && dExps != nil {
					gMV = stackedExpertView(gExps, e)
					uMV = stackedExpertView(uExps, e)
					dMV = stackedExpertView(dExps, e)
				} else {
					ge, err := mustTensor(gf, fmt.Sprintf("%sffn_gate.%d.weight", prefix, e))
					if err != nil {
						return nil, err
					}
					ue, err := mustTensor(gf, fmt.Sprintf("%sffn_up.%d.weight", prefix, e))
					if err != nil {
						return nil, err
					}
					de, err := mustTensor(gf, fmt.Sprintf("%sffn_down.%d.weight", prefix, e))
					if err != nil {
						return nil, err
					}
					gMV, uMV, dMV = toMatrixView(ge), toMatrixView(ue), toMatrixView(de)
				}
				rG := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "ffn_gate", N: gMV.Rows, K: gMV.Cols, Type: gMV.Type}, hw)
				rU := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "ffn_up", N: uMV.Rows, K: uMV.Cols, Type: uMV.Type}, hw)
				rD := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "ffn_down", N: dMV.Rows, K: dMV.Cols, Type: dMV.Type}, hw)
				lp.Experts[e] = ExpertPlan{
					SwiGLU: compose.FusedSwiGLUOp{
						Gate:       compose.SubProjection{Weight: gMV, Kernel: rG.Kernel},
						Up:         compose.SubProjection{Weight: uMV, Kernel: rU.Kernel},
						UseGeGLU:   spec.UseGeGLU,
						NumThreads: swiThreads,
						BlockN:     clampBlockN(mp.SwiGLUFusion.BestBlockN, 4),
					},
					DownOp: compose.MatVecOp{Weight: dMV, Epilogue: compose.EpiNone, Recipe: rD},
				}
				if rG.Kernel.InputMode == kernel.InputQ8_0 || rU.Kernel.InputMode == kernel.InputQ8_0 {
					lp.MoENeedQ8_0 = true
				}
				if rG.Kernel.InputMode == kernel.InputQ8_K || rU.Kernel.InputMode == kernel.InputQ8_K {
					lp.MoENeedQ8_K = true
				}
				if rD.Kernel.InputMode == kernel.InputQ8_0 {
					lp.MoEDownNeedQ8_0 = true
				}
				if rD.Kernel.InputMode == kernel.InputQ8_K {
					lp.MoEDownNeedQ8_K = true
				}
			}

			// Optional Shared Expert (Qwen2-MoE / DeepSeek-MoE)
			if sg, ok := gf.Tensors[prefix+"ffn_gate_shexp.weight"]; ok {
				su, err := mustTensor(gf, prefix+"ffn_up_shexp.weight")
				if err != nil {
					return nil, err
				}
				sd, err := mustTensor(gf, prefix+"ffn_down_shexp.weight")
				if err != nil {
					return nil, err
				}
				rSG := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "ffn_gate", N: sg.Rows(), K: sg.Cols(), Type: sg.Type}, hw)
				rSU := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "ffn_up", N: su.Rows(), K: su.Cols(), Type: su.Type}, hw)
				rSD := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "ffn_down", N: sd.Rows(), K: sd.Cols(), Type: sd.Type}, hw)
				lp.HasSharedExpert = true
				lp.SharedGateWeight = optF32Tensor(gf, prefix+"ffn_gate_inp_shexp.weight")
				lp.SharedExpert = ExpertPlan{
					SwiGLU: compose.FusedSwiGLUOp{
						Gate:       compose.SubProjection{Weight: toMatrixView(sg), Kernel: rSG.Kernel},
						Up:         compose.SubProjection{Weight: toMatrixView(su), Kernel: rSU.Kernel},
						UseGeGLU:   spec.UseGeGLU,
						NumThreads: swiThreads,
						BlockN:     clampBlockN(mp.SwiGLUFusion.BestBlockN, 4),
					},
					DownOp: compose.MatVecOp{Weight: toMatrixView(sd), Epilogue: compose.EpiNone, Recipe: rSD},
				}
				lp.SharedNeedQ8_0 = rSG.Kernel.InputMode == kernel.InputQ8_0 || rSU.Kernel.InputMode == kernel.InputQ8_0
				lp.SharedNeedQ8_K = rSG.Kernel.InputMode == kernel.InputQ8_K || rSU.Kernel.InputMode == kernel.InputQ8_K
				lp.SharedDownQ8_0 = rSD.Kernel.InputMode == kernel.InputQ8_0
				lp.SharedDownQ8_K = rSD.Kernel.InputMode == kernel.InputQ8_K
			}
		} else {
			sg, su, err := gguf.ResolveFFNGateUp(gf, l, spec.HiddenDim)
			if err != nil {
				return nil, fmt.Errorf("planner: %w", err)
			}
			td, err := mustTensor(gf, prefix+"ffn_down.weight")
			if err != nil {
				return nil, err
			}
			rG := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "ffn_gate", N: sg.Rows, K: sg.Cols, Type: sg.Type}, hw)
			rU := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "ffn_up", N: su.Rows, K: su.Cols, Type: su.Type}, hw)
			rD := lookupRecipe(recipeByShape, modelprobe.ShapeKey{Role: "ffn_down", N: td.Rows(), K: td.Cols(), Type: td.Type}, hw)

			swiBytes := len(sg.Data) + len(su.Data)
			lp.UseFusedSwiGLU = mp.SwiGLUFusion.RecommendFuse
			lp.SwiGLU = compose.FusedSwiGLUOp{
				Gate:       compose.SubProjection{Weight: sliceToMatrixView(sg), Kernel: rG.Kernel},
				Up:         compose.SubProjection{Weight: sliceToMatrixView(su), Kernel: rU.Kernel},
				UseGeGLU:   spec.UseGeGLU,
				NumThreads: swiThreads,
				BlockN:     clampBlockN(mp.SwiGLUFusion.BestBlockN, 4),
				UseDynamic: swiBytes >= 8<<20 && swiThreads >= 4 && sg.Rows%32 == 0,
				DynChunk:   256,
			}
			lp.GateOp = compose.MatVecOp{Weight: sliceToMatrixView(sg), Epilogue: compose.EpiNone, Recipe: rG}
			lp.UpOp = compose.MatVecOp{Weight: sliceToMatrixView(su), Epilogue: compose.EpiNone, Recipe: rU}
			lp.FFNNeedQ8_0 = rG.Kernel.InputMode == kernel.InputQ8_0 || rU.Kernel.InputMode == kernel.InputQ8_0
			lp.FFNNeedQ8_K = rG.Kernel.InputMode == kernel.InputQ8_K || rU.Kernel.InputMode == kernel.InputQ8_K
			lp.FFNNeedF32 = rG.Kernel.InputMode == kernel.InputF32 || rU.Kernel.InputMode == kernel.InputF32

			dEpi := compose.EpiAddResidual
			if lp.PostFFNNorm != nil {
				dEpi = compose.EpiNone
			}
			lp.FFNDownOp = compose.MatVecOp{
				Weight:   toMatrixView(td),
				Epilogue: dEpi,
				Recipe:   rD,
			}
			lp.FFNDownNeedQ8_0 = rD.Kernel.InputMode == kernel.InputQ8_0
			lp.FFNDownNeedQ8_K = rD.Kernel.InputMode == kernel.InputQ8_K
		}
	}

	// Load-time KleidiAI-style NR=4 CPU weight interleaving (single contiguous slab, streaming OS ReadAt
	// to avoid faulting unrepacked mmap pages into process Working Set, 0% accuracy loss!)
	repackPlanCPUWeightsI4(gf, plan)

	return plan, nil
}

// repackPlanCPUWeightsI4 repacks eligible CPU weight matrices (Q8_0, IQ4_NL, IQ4_XS, Q4_K, Q6_K)
// into ONE contiguous NR=4 interleaved slab once at plan-compile time, streaming bytes directly via
// OS ReadAt (bypassing mmap Working Set) across all CPU cores.
// Leaves plan.TokenEmbd untouched in lazy row-major mmap so embedding lookups remain zero-copy.
func repackPlanCPUWeightsI4(gf *gguf.File, plan *ExecutionPlan) {
	if !kernel.ActiveFeatures.HasARM64DP && !(kernel.ActiveFeatures.HasAVX2 && kernel.ActiveFeatures.HasFMA && kernel.ActiveFeatures.HasF16C) {
		return
	}
	t0 := hires.NowNs()

	type repackItem struct {
		w           *compose.MatrixView
		kd          *kernel.MicroKernelDescriptor
		op          *compose.MatVecOp // optional: clamp BlockN after repack
		syncProj    *compose.SubProjection
		srcType     gguf.GGMLType
		dstType     gguf.GGMLType
		i4KD        kernel.MicroKernelDescriptor
		srcData     []byte
		rows, cols  int
		dstRB       int
		slabOff     int
		dstBytes    int
		isLargeHead bool
	}

	var items []repackItem
	totalBytes := 0
	align64 := func(v int) int { return (v + 63) &^ 63 }

	enqueue := func(w *compose.MatrixView, kd *kernel.MicroKernelDescriptor, op *compose.MatVecOp, syncProj *compose.SubProjection, isLarge bool, allowI8 bool) bool {
		if w.Rows < 64 || w.Rows%4 != 0 {
			return false
		}
		var dt gguf.GGMLType
		var can bool
		if allowI8 {
			dt, can = gguf.CanRepackCPU(w.Type, w.Rows)
		} else {
			dt, can = gguf.CanRepackCPU4(w.Type)
		}
		if !can {
			return false
		}
		bs := w.Type.BlockSize()
		if bs <= 0 || w.Cols <= 0 || w.Cols%bs != 0 {
			return false
		}
		i4KD := kernel.DefaultKernelFor(dt, w.Cols)
		if i4KD.Fn == nil {
			return false
		}
		srcRB := w.Type.RowBytes(w.Cols)
		dstRB := dt.RowBytes(w.Cols)
		if len(w.Data) < w.Rows*srcRB {
			return false
		}
		sz := w.Rows * dstRB
		off := align64(totalBytes)
		totalBytes = off + sz
		items = append(items, repackItem{
			w:           w,
			kd:          kd,
			op:          op,
			syncProj:    syncProj,
			srcType:     w.Type,
			dstType:     dt,
			i4KD:        i4KD,
			srcData:     w.Data,
			rows:        w.Rows,
			cols:        w.Cols,
			dstRB:       dstRB,
			slabOff:     off,
			dstBytes:    sz,
			isLargeHead: isLarge,
		})
		return true
	}

	// Pass 1: Collect all eligible matrices (metadata-only, 0 bytes touched!)
	enqueue(&plan.LMHeadOp.Weight, &plan.LMHeadOp.Recipe.Kernel, &plan.LMHeadOp, nil, true, true)

	for l := range plan.Layers {
		lp := &plan.Layers[l]
		if lp.IsConv {
			enqueue(&lp.ShortConvInOp.Weight, &lp.ShortConvInOp.Recipe.Kernel, &lp.ShortConvInOp, nil, false, true)
			enqueue(&lp.ShortConvOutOp.Weight, &lp.ShortConvOutOp.Recipe.Kernel, &lp.ShortConvOutOp, nil, false, true)
		} else {
			qkvAligned := lp.QOp.Weight.Rows%4 == 0 && lp.KOp.Weight.Rows%4 == 0 && lp.VOp.Weight.Rows%4 == 0
			qkvAligned8 := lp.QOp.Weight.Rows%8 == 0 && lp.KOp.Weight.Rows%8 == 0 && lp.VOp.Weight.Rows%8 == 0
			if !lp.UseFusedQKV || qkvAligned {
				allowQKV8 := !lp.UseFusedQKV || qkvAligned8
				var p0, p1, p2 *compose.SubProjection
				if len(lp.QKV.Projs) >= 3 {
					p0, p1, p2 = &lp.QKV.Projs[0], &lp.QKV.Projs[1], &lp.QKV.Projs[2]
				}
				enqueue(&lp.QOp.Weight, &lp.QOp.Recipe.Kernel, &lp.QOp, p0, false, allowQKV8)
				enqueue(&lp.KOp.Weight, &lp.KOp.Recipe.Kernel, &lp.KOp, p1, false, allowQKV8)
				enqueue(&lp.VOp.Weight, &lp.VOp.Recipe.Kernel, &lp.VOp, p2, false, allowQKV8)
			}
			enqueue(&lp.AttnOOp.Weight, &lp.AttnOOp.Recipe.Kernel, &lp.AttnOOp, nil, false, true)
		}

		if lp.IsMoE {
			for e := range lp.Experts {
				enqueue(&lp.Experts[e].SwiGLU.Gate.Weight, &lp.Experts[e].SwiGLU.Gate.Kernel, nil, nil, false, true)
				enqueue(&lp.Experts[e].SwiGLU.Up.Weight, &lp.Experts[e].SwiGLU.Up.Kernel, nil, nil, false, true)
				enqueue(&lp.Experts[e].DownOp.Weight, &lp.Experts[e].DownOp.Recipe.Kernel, &lp.Experts[e].DownOp, nil, false, true)
			}
			if lp.HasSharedExpert {
				enqueue(&lp.SharedExpert.SwiGLU.Gate.Weight, &lp.SharedExpert.SwiGLU.Gate.Kernel, nil, nil, false, true)
				enqueue(&lp.SharedExpert.SwiGLU.Up.Weight, &lp.SharedExpert.SwiGLU.Up.Kernel, nil, nil, false, true)
				enqueue(&lp.SharedExpert.DownOp.Weight, &lp.SharedExpert.DownOp.Recipe.Kernel, &lp.SharedExpert.DownOp, nil, false, true)
			}
		} else {
			enqueue(&lp.GateOp.Weight, &lp.GateOp.Recipe.Kernel, &lp.GateOp, &lp.SwiGLU.Gate, false, true)
			enqueue(&lp.UpOp.Weight, &lp.UpOp.Recipe.Kernel, &lp.UpOp, &lp.SwiGLU.Up, false, true)
			enqueue(&lp.FFNDownOp.Weight, &lp.FFNDownOp.Recipe.Kernel, &lp.FFNDownOp, nil, false, true)
		}
	}

	if len(items) == 0 || totalBytes == 0 {
		return
	}

	// Single contiguous slab avoids 100-200 separate Go heap allocations & fragmentation.
	slab := make([]byte, align64(totalBytes))
	var count atomic.Int64

	applyItem := func(it *repackItem, scratch []byte, parallel bool) {
		dst := slab[it.slabOff : it.slabOff+it.dstBytes]
		if !gguf.RepackMatrixCPUTypeInto(gf, it.srcType, it.dstType, it.srcData, dst, it.rows, it.cols, scratch, parallel) {
			return
		}
		it.w.Type = it.dstType
		it.w.Data = dst
		it.w.RowBytes = it.dstRB
		*it.kd = it.i4KD
		if it.op != nil {
			it.op.Recipe.BlockN = clampBlockN(it.op.Recipe.BlockN, it.i4KD.NR)
		}
		if it.syncProj != nil {
			it.syncProj.Weight = *it.w
			it.syncProj.Kernel = it.i4KD
		}
		count.Add(1)
	}

	// Pass 2a: Repack LM Head in parallel across all cores (streaming <=2 MiB/worker chunks)
	startIdx := 0
	if items[0].isLargeHead {
		applyItem(&items[0], nil, true)
		startIdx = 1
	}

	// Pass 2b: Repack all layer matrices in parallel across CPU cores, reusing one 2 MiB read scratch per worker!
	rem := items[startIdx:]
	if len(rem) > 0 {
		workers := runtime.GOMAXPROCS(0)
		if workers > len(rem) {
			workers = len(rem)
		}
		if workers < 1 {
			workers = 1
		}
		var wg sync.WaitGroup
		var nextIdx atomic.Int64
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			go func() {
				defer wg.Done()
				scratch := make([]byte, 512<<10)
				for {
					i := int(nextIdx.Add(1) - 1)
					if i >= len(rem) {
						return
					}
					applyItem(&rem[i], scratch, false)
				}
			}()
		}
		wg.Wait()
	}

	plan.RepackedTensors = int(count.Load())
	plan.RepackTimeMs = float64(hires.NowNs()-t0) / 1e6
}

// Summary formats the compiled co-design execution strategy.
func (p *ExecutionPlan) Summary() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "=== Compiled Co-Design Execution Plan ===\n")
	if len(p.Layers) > 0 {
		l0 := &p.Layers[0]
		for i := range p.Layers {
			if !p.Layers[i].IsConv {
				l0 = &p.Layers[i]
				break
			}
		}
		qkvMode := "unfused"
		if l0.UseFusedQKV {
			qkvMode = fmt.Sprintf("FUSED HorizontalQKV (%dT, Q=%s K=%s V=%s)",
				l0.QKV.NumThreads, l0.QKV.Projs[0].Kernel.Name, l0.QKV.Projs[1].Kernel.Name, l0.QKV.Projs[2].Kernel.Name)
		}
		swiMode := "unfused"
		if l0.UseFusedSwiGLU {
			swiMode = fmt.Sprintf("FUSED Gate+Up+SwiGLU (%dT, blockN=%d, Gate=%s Up=%s)",
				l0.SwiGLU.NumThreads, l0.SwiGLU.BlockN, l0.SwiGLU.Gate.Kernel.Name, l0.SwiGLU.Up.Kernel.Name)
		}
		fmt.Fprintf(&sb, "  Attn QKV  : %s\n", qkvMode)
		fmt.Fprintf(&sb, "  Attn Head : Multi-Head GQA (%d/%d heads, %dT, RoPE neoX=%v base=%.0f)\n",
			p.NHeads, p.NKVHeads, p.AttnThreads, p.RopeNeoX, p.RopeFreqBase)
		fmt.Fprintf(&sb, "  Attn Out  : %s + Vertical(EpiAddResidual) (%dT)\n", l0.AttnOOp.Recipe.Kernel.Name, l0.AttnOOp.Recipe.NumThreads)
		fmt.Fprintf(&sb, "  FFN GateUp: %s\n", swiMode)
		fmt.Fprintf(&sb, "  FFN Down  : %s + Vertical(EpiAddResidual) (%dT)\n", l0.FFNDownOp.Recipe.Kernel.Name, l0.FFNDownOp.Recipe.NumThreads)
	}
	fmt.Fprintf(&sb, "  LM Head   : %s (%dx%d %s, %dT)\n",
		p.LMHeadOp.Recipe.Kernel.Name, p.LMHeadOp.Weight.Rows, p.LMHeadOp.Weight.Cols, p.LMHeadOp.Weight.Type, p.LMHeadOp.Recipe.NumThreads)
	if p.RepackedTensors > 0 {
		fmt.Fprintf(&sb, "  CPU Repack: %d tensors -> KleidiAI I4/I8 single-stream layout (%.1f ms)\n",
			p.RepackedTensors, p.RepackTimeMs)
	}
	return sb.String()
}

func mustTensor(gf *gguf.File, name string) (*gguf.TensorInfo, error) {
	ti, ok := gf.Tensors[name]
	if !ok {
		return nil, fmt.Errorf("planner: missing required tensor %s", name)
	}
	return ti, nil
}

func mustF32Tensor(gf *gguf.File, name string) ([]float32, error) {
	ti, err := mustTensor(gf, name)
	if err != nil {
		return nil, err
	}
	return ti.Float32Slice()
}

func optF32Tensor(gf *gguf.File, name string) []float32 {
	ti, ok := gf.Tensors[name]
	if !ok {
		return nil
	}
	s, err := ti.Float32Slice()
	if err != nil {
		return nil
	}
	return s
}

func toMatrixView(ti *gguf.TensorInfo) compose.MatrixView {
	return compose.MatrixView{
		Data:     ti.Data,
		Rows:     ti.Rows(),
		Cols:     ti.Cols(),
		RowBytes: ti.Type.RowBytes(ti.Cols()),
		Type:     ti.Type,
	}
}

func sliceToMatrixView(s gguf.TensorSlice) compose.MatrixView {
	return compose.MatrixView{
		Data:     s.Data,
		Rows:     s.Rows,
		Cols:     s.Cols,
		RowBytes: s.RowBytes,
		Type:     s.Type,
	}
}

func stackedExpertView(ti *gguf.TensorInfo, expertIdx int) compose.MatrixView {
	rb := ti.Type.RowBytes(ti.Cols())
	expBytes := ti.Rows() * rb
	off := expertIdx * expBytes
	return compose.MatrixView{
		Data:     ti.Data[off : off+expBytes],
		Rows:     ti.Rows(),
		Cols:     ti.Cols(),
		RowBytes: rb,
		Type:     ti.Type,
	}
}

func sliceF32(b []byte, n int) []float32 {
	if len(b) < n*4 || n <= 0 {
		return nil
	}
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), n)
}

func findKernelByName(name string, wt gguf.GGMLType, k int) kernel.MicroKernelDescriptor {
	for _, kd := range kernel.AllMicroKernels() {
		if kd.Name == name {
			return kd
		}
	}
	return kernel.DefaultKernelFor(wt, k)
}

func lookupRecipe(m map[modelprobe.ShapeKey]compose.Recipe, key modelprobe.ShapeKey, hw *hwprobe.HardwareProfile) compose.Recipe {
	if r, ok := m[key]; ok {
		return r
	}
	kd := kernel.DefaultKernelFor(key.Type, key.K)
	nt := 1
	if hw != nil && hw.OptL2Threads > 0 {
		nt = hw.OptL2Threads
	}
	return compose.Recipe{Kernel: kd, BlockN: clampBlockN(32, kd.NR), NumThreads: nt}
}

func clampBlockN(bn, nr int) int {
	if nr < 1 {
		nr = 1
	}
	if bn < nr {
		bn = nr
	}
	if bn > compose.MaxTileN {
		bn = compose.MaxTileN
	}
	// Round down to multiple of nr
	if bn%nr != 0 {
		bn = (bn / nr) * nr
		if bn < nr {
			bn = nr
		}
	}
	return bn
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
