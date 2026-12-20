package gguf

import (
	"fmt"
	"math"
)

// ArchSpec captures all model architecture parameters extracted from GGUF metadata and tensor presence.
// Shared cleanly by CPU planner/engine, modelprobe, gpuprobe, and GPU runtime so CPU and GPU have 100% parity.
type ArchSpec struct {
	Arch         string
	Name         string
	Dim          int
	HiddenDim    int
	NLayers      int
	NHeads       int
	NKVHeads     int
	HeadDim      int
	RotDim       int
	VocabSize    int
	ContextLen   int
	RMSNormEps      float32
	RopeFreqBase    float32
	RopeFreqBaseSWA float32   // Local SWA RoPE base (e.g. 10000 for Gemma 3 & LFM3; 0 = same as RopeFreqBase)
	RopeFreqFactors []float32 // Optional rope_freqs.weight per-frequency divisor (Llama-3 / LFM3 partial RoPE)
	RopeNeoX        bool

	// Architecture extensions (Qwen2/3, Gemma 1/2/3, Phi-3/4, Mistral, Liquid AI LFM2/LFM3)
	UseGeGLU        bool    // true for gemma / gemma2 / gemma3 (tanh-approximated GeGLU); false = SwiGLU (SiLU)
	EmbedScale      float32 // sqrt(dim) for gemma / gemma2 / gemma3; 1.0 otherwise
	HasQKNorm       bool    // true if any layer has attn_q_norm.weight (Qwen3, Gemma 3, LFM3, OLMo2)
	HasPostNorm     bool    // true if any layer has post_attention_norm.weight (Gemma 2/3, LFM3)
	HasAttnGate     bool    // true if any attention layer has attn_gate.weight (LFM3 headwise output gate!)
	AttnScale       float32 // 1/sqrt(query_pre_attn_scalar) if set (Gemma 2), else 1/sqrt(headDim)
	AttnSoftCap     float32 // Gemma 2 attention logit soft-cap (> 0 enables cap * tanh(score / cap))
	FinalSoftCap    float32 // Gemma 2 final logit soft-cap (> 0 enables cap * tanh(logit / cap))
	SlidingWindow   int     // > 0 enables local sliding-window attention (Mistral / Gemma 2 / Gemma 3 / LFM3 / Phi-3)

	// Tri-Hybrid ShortConv layers (Liquid AI LFM2 / LFM2.5 / LFM3)
	ShortConvLCache int    // Causal depthwise conv kernel width (e.g. 7 for LFM3, 3 for LFM2; 0 if none)
	LayerIsConv     []bool // Per-layer flag: true = ShortConv mixer, false = GQA Attention mixer
	LayerIsSWA      []bool // Per-layer flag: true = local SWA (uses SlidingWindow & RopeFreqBaseSWA)
	NumAttnLayers   int    // Count of attention layers (KV cache only allocates NumAttnLayers!)
	NumConvLayers   int    // Count of ShortConv layers (conv state only allocates NumConvLayers!)

	// Sparse Mixture-of-Experts (Mixtral, Qwen2-MoE, Qwen3-MoE, DeepSeek-MoE, OLMoE)
	ExpertCount           int     // 0 for dense models
	ExpertUsedCount       int     // Top-K active experts per token
	ExpertHiddenDim       int     // FFN hidden dim per routed expert
	HasSharedExpert       bool    // true if blk.0.ffn_gate_shexp.weight exists
	HasSharedExpertGate   bool    // true if blk.0.ffn_gate_inp_shexp.weight exists (Qwen2-MoE)
	SharedExpertHiddenDim int     // FFN hidden dim of shared expert
	MoEStacked            bool    // true if 3D stacked *_exps tensors are used; false if per-expert .0/.1 tensors
	MoENormWeights        bool    // renormalize top-K softmax weights so they sum to 1.0
	MoEWeightScale        float32 // optional router output scale (default 1.0)
}

// ParseArchSpec extracts a complete ArchSpec from a loaded GGUF file.
func ParseArchSpec(gf *File) (ArchSpec, error) {
	arch, ok := gf.GetString("general.architecture")
	if !ok || arch == "" {
		arch = "llama"
	}
	name, _ := gf.GetString("general.name")

	dim, ok := gf.GetInt(arch + ".embedding_length")
	if !ok || dim <= 0 {
		return ArchSpec{}, fmt.Errorf("gguf: missing %s.embedding_length", arch)
	}
	nLayers, ok := gf.GetInt(arch + ".block_count")
	if !ok || nLayers <= 0 {
		return ArchSpec{}, fmt.Errorf("gguf: missing %s.block_count", arch)
	}
	nHeads, ok := gf.GetInt(arch + ".attention.head_count")
	if !ok || nHeads <= 0 {
		return ArchSpec{}, fmt.Errorf("gguf: missing %s.attention.head_count", arch)
	}
	nKVHeads, ok := gf.GetInt(arch + ".attention.head_count_kv")
	kvHeadArr, hasKVArr := gf.GetIntArray(arch + ".attention.head_count_kv")
	if (!ok || nKVHeads <= 0) && hasKVArr {
		for _, h := range kvHeadArr {
			if h > 0 {
				nKVHeads = h
				break
			}
		}
	}
	if nKVHeads <= 0 {
		nKVHeads = nHeads
	}
	headDim, ok := gf.GetInt(arch + ".attention.key_length")
	if !ok || headDim <= 0 {
		headDim = dim / nHeads
	}
	rotDim, ok := gf.GetInt(arch + ".rope.dimension_count")
	if !ok || rotDim <= 0 {
		rotDim = headDim
	}
	hiddenDim, _ := gf.GetInt(arch + ".feed_forward_length")

	eps, ok := gf.GetFloat32(arch + ".attention.layer_norm_rms_epsilon")
	if !ok || eps == 0 {
		eps = 1e-5
	}
	ropeBase, ok := gf.GetFloat32(arch + ".rope.freq_base")
	if !ok || ropeBase == 0 {
		ropeBase = 10000.0
	}
	ropeBaseSWA, _ := gf.GetFloat32(arch + ".rope.freq_base_swa")
	if ropeBaseSWA == 0 {
		if lb, ok := gf.GetFloat32(arch + ".rope.freq_base_local"); ok && lb > 0 {
			ropeBaseSWA = lb
		} else if arch == "gemma3" && ropeBase > 10000.0 {
			// Gemma 3 uses 10,000 for local SWA layers and 1,000,000 for global layers!
			ropeBaseSWA = 10000.0
		}
	}
	var ropeFreqFactors []float32
	if rfTI, ok := gf.Tensors["rope_freqs.weight"]; ok && rfTI.Type == TypeF32 {
		ropeFreqFactors, _ = rfTI.Float32Slice()
	}
	ctxLen, ok := gf.GetInt(arch + ".context_length")
	if !ok || ctxLen <= 0 {
		ctxLen = 2048
	}

	vocabSize := 0
	if emb, ok := gf.Tensors["token_embd.weight"]; ok {
		vocabSize = emb.Rows()
	}

	ropeNeoX := arch == "qwen2" || arch == "qwen3" || arch == "qwen2moe" || arch == "qwen3moe" ||
		arch == "phi3" || arch == "phi4" || arch == "gemma" || arch == "gemma2" || arch == "gemma3" ||
		arch == "starcoder2" || arch == "olmoe" || arch == "command-r" || arch == "lfm2" || arch == "lfm3"

	isGemma := arch == "gemma" || arch == "gemma2" || arch == "gemma3"
	embedScale := float32(1.0)
	if isGemma {
		embedScale = float32(math.Sqrt(float64(dim)))
	}

	attnScale := float32(1.0 / math.Sqrt(float64(headDim)))
	if qScalar, ok := gf.GetFloat32(arch + ".attention.query_pre_attn_scalar"); ok && qScalar > 0 {
		attnScale = float32(1.0 / math.Sqrt(float64(qScalar)))
	}

	attnSoftCap, _ := gf.GetFloat32(arch + ".attn_logit_softcapping")
	finalSoftCap, _ := gf.GetFloat32(arch + ".final_logit_softcapping")
	slidingWin, _ := gf.GetInt(arch + ".attention.sliding_window")
	shortConvLCache, _ := gf.GetInt(arch + ".shortconv.l_cache")
	swaPattern, hasSWAPattern := gf.GetBoolArray(arch + ".attention.sliding_window_pattern")

	layerIsConv := make([]bool, nLayers)
	layerIsSWA := make([]bool, nLayers)
	numAttn, numConv := 0, 0
	hasQKNorm, hasPostNorm, hasAttnGate := false, false, false
	for l := 0; l < nLayers; l++ {
		p := fmt.Sprintf("blk.%d.", l)
		_, hasConvW := gf.Tensors[p+"shortconv.conv.weight"]
		if hasConvW || (hasKVArr && l < len(kvHeadArr) && kvHeadArr[l] == 0) {
			layerIsConv[l] = true
			numConv++
			if shortConvLCache == 0 {
				if cw, ok := gf.Tensors[p+"shortconv.conv.weight"]; ok && len(cw.Dims) >= 1 {
					shortConvLCache = int(cw.Dims[0])
				}
			}
		} else {
			numAttn++
			if hasSWAPattern && l < len(swaPattern) {
				layerIsSWA[l] = swaPattern[l]
			} else if slidingWin > 0 {
				switch arch {
				case "gemma2":
					layerIsSWA[l] = (l%2 == 0)
				case "gemma3":
					layerIsSWA[l] = ((l+1)%6 != 0)
				default:
					layerIsSWA[l] = true
				}
			}
		}
		if _, ok := gf.Tensors[p+"attn_q_norm.weight"]; ok {
			hasQKNorm = true
		}
		if _, ok := gf.Tensors[p+"post_attention_norm.weight"]; ok {
			hasPostNorm = true
		}
		if _, ok := gf.Tensors[p+"attn_gate.weight"]; ok {
			hasAttnGate = true
		}
	}

	// Sparse MoE metadata
	expertCount, _ := gf.GetInt(arch + ".expert_count")
	expertUsed, _ := gf.GetInt(arch + ".expert_used_count")
	if expertCount > 0 && expertUsed <= 0 {
		expertUsed = 2
	}
	expertHidden, ok := gf.GetInt(arch + ".expert_feed_forward_length")
	if !ok || expertHidden <= 0 {
		expertHidden = hiddenDim
	}
	_, moeStacked := gf.Tensors["blk.0.ffn_gate_exps.weight"]
	if expertCount > 0 && expertHidden == 0 {
		if ti, ok := gf.Tensors["blk.0.ffn_gate_exps.weight"]; ok {
			expertHidden = ti.Rows()
		} else if ti, ok := gf.Tensors["blk.0.ffn_gate.0.weight"]; ok {
			expertHidden = ti.Rows()
		}
	}
	if hiddenDim == 0 && expertHidden > 0 {
		hiddenDim = expertHidden
	}

	shGate, hasSharedExp := gf.Tensors["blk.0.ffn_gate_shexp.weight"]
	_, hasSharedGate := gf.Tensors["blk.0.ffn_gate_inp_shexp.weight"]
	sharedHidden := 0
	if hasSharedExp {
		sharedHidden = shGate.Rows()
	}

	moeNormWeights := true
	if v, ok := gf.Metadata[arch+".expert_weights_norm"]; ok {
		if b, ok := v.(bool); ok {
			moeNormWeights = b
		}
	}
	moeWeightScale := float32(1.0)
	if sc, ok := gf.GetFloat32(arch + ".expert_weights_scale"); ok && sc > 0 {
		moeWeightScale = sc
	}

	return ArchSpec{
		Arch:                  arch,
		Name:                  name,
		Dim:                   dim,
		HiddenDim:             hiddenDim,
		NLayers:               nLayers,
		NHeads:                nHeads,
		NKVHeads:              nKVHeads,
		HeadDim:               headDim,
		RotDim:                rotDim,
		VocabSize:             vocabSize,
		ContextLen:            ctxLen,
		RMSNormEps:            eps,
		RopeFreqBase:          ropeBase,
		RopeFreqBaseSWA:       ropeBaseSWA,
		RopeFreqFactors:       ropeFreqFactors,
		RopeNeoX:              ropeNeoX,
		UseGeGLU:              isGemma,
		EmbedScale:            embedScale,
		HasQKNorm:             hasQKNorm,
		HasPostNorm:           hasPostNorm,
		HasAttnGate:           hasAttnGate,
		AttnScale:             attnScale,
		AttnSoftCap:           attnSoftCap,
		FinalSoftCap:          finalSoftCap,
		SlidingWindow:         slidingWin,
		ShortConvLCache:       shortConvLCache,
		LayerIsConv:           layerIsConv,
		LayerIsSWA:            layerIsSWA,
		NumAttnLayers:         numAttn,
		NumConvLayers:         numConv,
		ExpertCount:           expertCount,
		ExpertUsedCount:       expertUsed,
		ExpertHiddenDim:       expertHidden,
		HasSharedExpert:       hasSharedExp,
		HasSharedExpertGate:   hasSharedGate,
		SharedExpertHiddenDim: sharedHidden,
		MoEStacked:            moeStacked,
		MoENormWeights:        moeNormWeights,
		MoEWeightScale:        moeWeightScale,
	}, nil
}

// LayerSlidingWindow returns the effective sliding window size for `layer` (0 = global causal attention).
func (s ArchSpec) LayerSlidingWindow(layer int) int {
	if s.SlidingWindow <= 0 {
		return 0
	}
	if layer >= 0 && layer < len(s.LayerIsSWA) {
		if s.LayerIsSWA[layer] {
			return s.SlidingWindow
		}
		return 0
	}
	switch s.Arch {
	case "gemma2":
		if layer%2 == 1 {
			return 0
		}
		return s.SlidingWindow
	case "gemma3":
		if (layer+1)%6 == 0 {
			return 0
		}
		return s.SlidingWindow
	default:
		return s.SlidingWindow
	}
}

// LayerUsesSWARoPE returns true if `layer` should use RopeFreqBaseSWA instead of global RopeFreqBase.
func (s ArchSpec) LayerUsesSWARoPE(layer int) bool {
	return s.RopeFreqBaseSWA > 0 && layer >= 0 && layer < len(s.LayerIsSWA) && s.LayerIsSWA[layer]
}

// IsMoE returns true if this model uses Sparse Mixture-of-Experts FFN layers.
func (s ArchSpec) IsMoE() bool {
	return s.ExpertCount > 0
}

// TensorSlice represents a zero-copy logical matrix view into a GGUF tensor
// (supports both standalone tensors and sliced views inside fused Phi-3/Phi-4 QKV or Gate+Up tensors!).
type TensorSlice struct {
	BaseName     string // Key in gf.Tensors (for GPU arena lookup)
	ExtraByteOff int    // Byte offset inside base tensor (0 for standalone tensors)
	Rows         int
	Cols         int
	RowBytes     int
	Type         GGMLType
	Data         []byte // Zero-copy sub-slice into gf.Tensors[BaseName].Data
}

func makeStandaloneSlice(ti *TensorInfo) TensorSlice {
	rb := ti.Type.RowBytes(ti.Cols())
	return TensorSlice{
		BaseName: ti.Name,
		Rows:     ti.Rows(),
		Cols:     ti.Cols(),
		RowBytes: rb,
		Type:     ti.Type,
		Data:     ti.Data,
	}
}

func makeSubRowSlice(ti *TensorInfo, startRow, nRows int) TensorSlice {
	rb := ti.Type.RowBytes(ti.Cols())
	off := startRow * rb
	end := off + nRows*rb
	return TensorSlice{
		BaseName:     ti.Name,
		ExtraByteOff: off,
		Rows:         nRows,
		Cols:         ti.Cols(),
		RowBytes:     rb,
		Type:         ti.Type,
		Data:         ti.Data[off:end],
	}
}

// ResolveQKV locates Q, K, V projection weights (and optional biases) for a layer,
// transparently handling both separate tensors (Llama/Qwen/Gemma/Mistral) and fused attn_qkv (Phi-3/Phi-4)!
func ResolveQKV(gf *File, layer, qDim, kvDim int) (q, k, v TensorSlice, qB, kB, vB *TensorSlice, err error) {
	prefix := fmt.Sprintf("blk.%d.", layer)
	if tq, ok := gf.Tensors[prefix+"attn_q.weight"]; ok {
		tk, okK := gf.Tensors[prefix+"attn_k.weight"]
		tv, okV := gf.Tensors[prefix+"attn_v.weight"]
		if !okK || !okV {
			return q, k, v, nil, nil, nil, fmt.Errorf("gguf: layer %d has attn_q but missing attn_k/attn_v", layer)
		}
		q = makeStandaloneSlice(tq)
		k = makeStandaloneSlice(tk)
		v = makeStandaloneSlice(tv)
		if b, ok := gf.Tensors[prefix+"attn_q.bias"]; ok {
			s := makeStandaloneSlice(b)
			qB = &s
		}
		if b, ok := gf.Tensors[prefix+"attn_k.bias"]; ok {
			s := makeStandaloneSlice(b)
			kB = &s
		}
		if b, ok := gf.Tensors[prefix+"attn_v.bias"]; ok {
			s := makeStandaloneSlice(b)
			vB = &s
		}
		return q, k, v, qB, kB, vB, nil
	}

	// Phi-3 / Phi-4 fused QKV tensor: rows [0:qDim] = Q, [qDim:qDim+kvDim] = K, [qDim+kvDim:qDim+2*kvDim] = V
	qkv, ok := gf.Tensors[prefix+"attn_qkv.weight"]
	if !ok {
		return q, k, v, nil, nil, nil, fmt.Errorf("gguf: layer %d missing attn_q.weight and attn_qkv.weight", layer)
	}
	if qkv.Rows() < qDim+2*kvDim {
		return q, k, v, nil, nil, nil, fmt.Errorf("gguf: layer %d attn_qkv rows %d < %d", layer, qkv.Rows(), qDim+2*kvDim)
	}
	q = makeSubRowSlice(qkv, 0, qDim)
	k = makeSubRowSlice(qkv, qDim, kvDim)
	v = makeSubRowSlice(qkv, qDim+kvDim, kvDim)

	if qkvB, ok := gf.Tensors[prefix+"attn_qkv.bias"]; ok && qkvB.Type == TypeF32 {
		sQ := TensorSlice{BaseName: qkvB.Name, ExtraByteOff: 0, Rows: qDim, Cols: 1, RowBytes: 4, Type: TypeF32, Data: qkvB.Data[0 : qDim*4]}
		sK := TensorSlice{BaseName: qkvB.Name, ExtraByteOff: qDim * 4, Rows: kvDim, Cols: 1, RowBytes: 4, Type: TypeF32, Data: qkvB.Data[qDim*4 : (qDim+kvDim)*4]}
		sV := TensorSlice{BaseName: qkvB.Name, ExtraByteOff: (qDim + kvDim) * 4, Rows: kvDim, Cols: 1, RowBytes: 4, Type: TypeF32, Data: qkvB.Data[(qDim+kvDim)*4 : (qDim+2*kvDim)*4]}
		qB, kB, vB = &sQ, &sK, &sV
	}
	return q, k, v, qB, kB, vB, nil
}

// ResolveFFNGateUp locates dense FFN Gate and Up matrices for a layer, transparently handling
// both separate tensors (Llama/Qwen/Gemma) and Phi-3/Phi-4's fused 2*hiddenDim ffn_up.weight!
func ResolveFFNGateUp(gf *File, layer, hiddenDim int) (gate, up TensorSlice, err error) {
	prefix := fmt.Sprintf("blk.%d.", layer)
	if tg, ok := gf.Tensors[prefix+"ffn_gate.weight"]; ok {
		tu, okU := gf.Tensors[prefix+"ffn_up.weight"]
		if !okU {
			return gate, up, fmt.Errorf("gguf: layer %d has ffn_gate but missing ffn_up", layer)
		}
		return makeStandaloneSlice(tg), makeStandaloneSlice(tu), nil
	}
	// Phi-3 / Phi-4 fused ffn_up.weight: rows [0:hiddenDim] = gate, [hiddenDim:2*hiddenDim] = up
	tu, ok := gf.Tensors[prefix+"ffn_up.weight"]
	if !ok {
		return gate, up, fmt.Errorf("gguf: layer %d missing ffn_gate.weight and ffn_up.weight", layer)
	}
	if tu.Rows() < 2*hiddenDim {
		return gate, up, fmt.Errorf("gguf: layer %d fused ffn_up rows %d < 2*%d", layer, tu.Rows(), hiddenDim)
	}
	return makeSubRowSlice(tu, 0, hiddenDim), makeSubRowSlice(tu, hiddenDim, hiddenDim), nil
}

// ResolvePostFFNNorm checks both llama.cpp's canonical `post_ffw_norm.weight` and `post_ffn_norm.weight`.
func ResolvePostFFNNorm(gf *File, layer int) *TensorInfo {
	prefix := fmt.Sprintf("blk.%d.", layer)
	if ti, ok := gf.Tensors[prefix+"post_ffw_norm.weight"]; ok {
		return ti
	}
	if ti, ok := gf.Tensors[prefix+"post_ffn_norm.weight"]; ok {
		return ti
	}
	return nil
}
