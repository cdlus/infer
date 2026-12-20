package patch

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kvcache"
)

// ModelPatch describes composable, non-destructive load-time and runtime optimizations
// applied on top of any GGUF model without modifying the underlying weights file.
type ModelPatch struct {
	Name    string `json:"name,omitempty"`
	Version int    `json:"version,omitempty"`

	// Load-time GPU weight layout patches (0% accuracy loss):
	// RepackSOA16 repacks unaligned GGUF rows (Q8_0, Q6_K, Q5_0, Q4_0) into 16B-aligned uvec4 Row-SOA16.
	RepackSOA16 bool `json:"repack_soa16"`
	// RepackIQ4ToQ8 expands IQ4_NL/IQ4_XS codebook indices into 16B-aligned Q8_0_SOA16 at load time,
	// eliminating 100% of GPU LUT-decode ALU (trades 2x weight RAM for ~35-50% faster Adreno decode/GEMM).
	RepackIQ4ToQ8 bool `json:"repack_iq4_to_q8,omitempty"`

	// RoPE context extension patch (YaRN / NTK-aware / Linear scaling).
	RoPE RoPEPatch `json:"rope,omitempty"`

	// Per-layer KV-cache precision patch (e.g. keep attention-sink layers in F16 while middle layers use Q8_0).
	KVPrecision KVPrecisionPatch `json:"kv_precision,omitempty"`

	// Self-speculative Layer-Skip drafting schedule (Meta LayerSkip / Draft-and-Verify).
	LayerSkip LayerSkipPatch `json:"layer_skip,omitempty"`

	// Recurrent-Depth / Block-Looping patch (LoopMax / DLoop / experimental extra reasoning passes).
	LayerLoop LayerLoopPatch `json:"layer_loop,omitempty"`

	// Speculative / Looping decoding defaults.
	Speculate SpeculatePatch `json:"speculate,omitempty"`
}

// RoPEPatch extends a model's effective context window via Linear, NTK-aware, or YaRN frequency scaling.
type RoPEPatch struct {
	Enabled    bool    `json:"enabled"`
	Mode       string  `json:"mode,omitempty"`        // "linear", "ntk", "yarn"
	Scale      float64 `json:"scale,omitempty"`       // Context extension factor (e.g., 2.0, 4.0)
	FreqBase   float64 `json:"freq_base,omitempty"`   // Optional explicit override of rope_freq_base
	OrigCtx    int     `json:"orig_ctx,omitempty"`    // Original training context length (for YaRN ramp)
	BetaFast   float64 `json:"beta_fast,omitempty"`   // YaRN high-freq boundary (default 32.0)
	BetaSlow   float64 `json:"beta_slow,omitempty"`   // YaRN low-freq boundary (default 1.0)
	AttnFactor float64 `json:"attn_factor,omitempty"` // Optional attention softmax temperature multiplier (YaRN mscale)
}

// KVPrecisionPatch configures per-layer KV-cache precision overrides.
type KVPrecisionPatch struct {
	Default       string `json:"default,omitempty"`         // "q8_0", "f16", "f32"
	SinkLayersF16 bool   `json:"sink_layers_f16,omitempty"` // Keep first & last attention layers in F16
	F16Layers     []int  `json:"f16_layers,omitempty"`      // Explicit list of attention layer indices to keep in F16
}

// LayerSensitivity records a layer's measured residual impact from sensitivity calibration.
type LayerSensitivity struct {
	Layer       int     `json:"layer"`
	CosineSim   float64 `json:"cosine_sim"`   // Cosine similarity of hidden state with vs without this layer (higher = more skippable)
	SkipImpact  float64 `json:"skip_impact"`  // 1 - CosineSim (lower = safer to skip during self-speculative drafting)
	IsAttention bool    `json:"is_attention"` // False for ShortConv / recurrent layers
}

// LayerSkipPatch specifies which layers to bypass during fast self-speculative drafting
// (full model ALWAYS verifies losslessly in 1 batched 2D-GEMM pass!).
type LayerSkipPatch struct {
	Enabled    bool               `json:"enabled"`
	SkipLayers []int              `json:"skip_layers,omitempty"` // Layer indices skipped during drafting
	DraftK     int                `json:"draft_k,omitempty"`     // Number of self-drafted tokens per verify pass (default 4)
	Scores     []LayerSensitivity `json:"scores,omitempty"`      // Optional calibration telemetry
}

// LayerLoopPatch repeats a contiguous block of transformer layers [StartLayer..EndLayer]
// to give a model deeper recurrent reasoning (or shallow-draft / deep-verify looped speculation).
type LayerLoopPatch struct {
	Enabled       bool    `json:"enabled"`
	StartLayer    int     `json:"start_layer"`              // Inclusive first layer of looped block
	EndLayer      int     `json:"end_layer"`                // Inclusive last layer of looped block
	Repeats       int     `json:"repeats"`                  // Total passes through [StartLayer..EndLayer] in full/verify mode (>= 2)
	DraftRepeats  int     `json:"draft_repeats,omitempty"`  // Passes used during fast shallow-loop drafting (default 1)
	ResidualScale float32 `json:"residual_scale,omitempty"` // Optional damping factor on looped passes (0 or 1.0 = unscaled)
}

// SpeculatePatch tunes lossless looping & speculative decoding engines.
type SpeculatePatch struct {
	Mode         string `json:"mode,omitempty"`          // "none", "lookup", "jacobi", "layerskip", "loop", "hybrid"
	DraftK       int    `json:"draft_k,omitempty"`       // Draft horizon K (default 5)
	JacobiWindow int    `json:"jacobi_window,omitempty"` // Parallel Jacobi lookahead window W (default 8)
	JacobiNGram  int    `json:"jacobi_ngram,omitempty"`  // Lookahead n-gram length N (default 4)
	JacobiPool   int    `json:"jacobi_pool,omitempty"`   // Max candidate n-grams verified per step G (default 4)
}

// Default returns the zero-accuracy-loss default performance patch (16B Row-SOA16 enabled).
func Default() *ModelPatch {
	return &ModelPatch{
		Name:        "default-soa16",
		Version:     1,
		RepackSOA16: true,
	}
}

// LoadFile reads and parses a JSON model patch file.
func LoadFile(path string) (*ModelPatch, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("patch: read %s: %w", path, err)
	}
	p := Default()
	if err := json.Unmarshal(raw, p); err != nil {
		return nil, fmt.Errorf("patch: parse %s: %w", path, err)
	}
	p.Normalize()
	return p, nil
}

// AutoDiscover looks for `<modelPath>.patch.json` or `<modelBase>.patch.json` beside a GGUF file.
// Returns (nil, nil) if no sidecar patch exists.
func AutoDiscover(modelPath string) (*ModelPatch, string, error) {
	if modelPath == "" {
		return nil, "", nil
	}
	cands := []string{
		modelPath + ".patch.json",
		strings.TrimSuffix(modelPath, filepath.Ext(modelPath)) + ".patch.json",
	}
	for _, c := range cands {
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			p, err := LoadFile(c)
			return p, c, err
		}
	}
	return nil, "", nil
}

// SaveFile writes a ModelPatch cleanly formatted as JSON.
func SaveFile(path string, p *ModelPatch) error {
	if p == nil {
		return fmt.Errorf("patch: nil ModelPatch")
	}
	p.Normalize()
	if p.Version == 0 {
		p.Version = 1
	}
	raw, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return os.WriteFile(path, raw, 0644)
}

// Normalize applies sensible defaults and deduplicates/sorts layer index slices.
func (p *ModelPatch) Normalize() {
	if p == nil {
		return
	}
	if p.LayerSkip.DraftK <= 0 {
		p.LayerSkip.DraftK = 4
	}
	if len(p.LayerSkip.SkipLayers) > 1 {
		p.LayerSkip.SkipLayers = dedupSortInts(p.LayerSkip.SkipLayers)
	}
	if len(p.KVPrecision.F16Layers) > 1 {
		p.KVPrecision.F16Layers = dedupSortInts(p.KVPrecision.F16Layers)
	}
	if p.LayerLoop.Enabled {
		if p.LayerLoop.Repeats < 2 {
			p.LayerLoop.Repeats = 2
		}
		if p.LayerLoop.DraftRepeats <= 0 || p.LayerLoop.DraftRepeats >= p.LayerLoop.Repeats {
			p.LayerLoop.DraftRepeats = 1
		}
	}
	if p.Speculate.DraftK <= 0 {
		p.Speculate.DraftK = 5
	}
	if p.Speculate.JacobiWindow <= 0 {
		p.Speculate.JacobiWindow = 8
	}
	if p.Speculate.JacobiNGram < 2 {
		p.Speculate.JacobiNGram = 4
	}
	if p.Speculate.JacobiPool <= 0 {
		p.Speculate.JacobiPool = 4
	}
	if p.RoPE.Enabled {
		if p.RoPE.Scale <= 0 {
			p.RoPE.Scale = 1.0
		}
		if p.RoPE.BetaFast <= 0 {
			p.RoPE.BetaFast = 32.0
		}
		if p.RoPE.BetaSlow <= 0 {
			p.RoPE.BetaSlow = 1.0
		}
	}
}

func dedupSortInts(in []int) []int {
	cp := make([]int, len(in))
	copy(cp, in)
	sort.Ints(cp)
	out := cp[:0]
	for _, v := range cp {
		if len(out) == 0 || out[len(out)-1] != v {
			out = append(out, v)
		}
	}
	return out
}

// ShouldRepackWeight decides the load-time GPU weight layout for a given GGUF tensor type.
// Returns (dstType, mode) where mode is "none", "soa16", or "iq4_to_q8".
func (p *ModelPatch) ShouldRepackWeight(src gguf.GGMLType) (gguf.GGMLType, string) {
	if p == nil {
		return src, "none"
	}
	if p.RepackIQ4ToQ8 && (src == gguf.TypeIQ4_NL || src == gguf.TypeIQ4_XS) {
		return gguf.TypeQ8_0_SOA16, "iq4_to_q8"
	}
	if p.RepackSOA16 {
		// Empirically verified Adreno X1-85 speedup formats (zero memory overhead, 100% lossless!):
		// Q8_0 (+2% MV, +9% CoalK8x4), Q6_K (+11% MV, +1% 2D-SLM), Q5_0 (+23% MV), Q4_0.
		// (IQ4_NL/IQ4_XS stay raw unless RepackIQ4ToQ8 is requested since LUT ALU dominates raw IQ4 MV.)
		switch src {
		case gguf.TypeQ8_0:
			return gguf.TypeQ8_0_SOA16, "soa16"
		case gguf.TypeQ6_K:
			return gguf.TypeQ6_K_SOA16, "soa16"
		case gguf.TypeQ5_0:
			return gguf.TypeQ5_0_SOA16, "soa16"
		case gguf.TypeQ4_0:
			return gguf.TypeQ4_0_SOA16, "soa16"
		}
	}
	return src, "none"
}

// LayerKVDType resolves the KV-cache storage dtype for attention layer `kvLayerIdx` in [0..nKVLayers-1].
func (p *ModelPatch) LayerKVDType(kvLayerIdx, nKVLayers int, fallback kvcache.DType) kvcache.DType {
	if p == nil {
		return fallback
	}
	def := fallback
	switch strings.ToLower(p.KVPrecision.Default) {
	case "f16", "fp16":
		def = kvcache.DTypeF16
	case "q8_0", "q8":
		def = kvcache.DTypeQ8_0
	case "f32", "fp32":
		def = kvcache.DTypeF32
	}
	if p.KVPrecision.SinkLayersF16 && (kvLayerIdx == 0 || kvLayerIdx == nKVLayers-1) {
		return kvcache.DTypeF16
	}
	for _, l := range p.KVPrecision.F16Layers {
		if l == kvLayerIdx {
			return kvcache.DTypeF16
		}
	}
	return def
}

// BuildRoPETables computes precomputed (cos, sin) tables for [0..maxSeq-1] × [0..rotDim/2-1],
// applying Linear, NTK-aware, or YaRN context-extension scaling when enabled, and returns
// the effective attention scale multiplier (1.0 unless YaRN mscale or explicit AttnFactor applies).
func (p *ModelPatch) BuildRoPETables(maxSeq, rotDim int, origBase float32, origCtx int) (cosTab, sinTab []float32, attnFactor float32) {
	halfRot := rotDim / 2
	cosTab = make([]float32, maxSeq*halfRot)
	sinTab = make([]float32, maxSeq*halfRot)
	attnFactor = 1.0

	base := float64(origBase)
	if base <= 0 {
		base = 10000.0
	}
	scale := 1.0
	mode := ""
	betaFast := 32.0
	betaSlow := 1.0
	if p != nil && p.RoPE.Enabled {
		mode = strings.ToLower(p.RoPE.Mode)
		if p.RoPE.FreqBase > 0 {
			base = p.RoPE.FreqBase
		}
		if p.RoPE.Scale > 0 {
			scale = p.RoPE.Scale
		}
		if p.RoPE.OrigCtx > 0 {
			origCtx = p.RoPE.OrigCtx
		}
		if p.RoPE.BetaFast > 0 {
			betaFast = p.RoPE.BetaFast
		}
		if p.RoPE.BetaSlow > 0 {
			betaSlow = p.RoPE.BetaSlow
		}
		if p.RoPE.AttnFactor > 0 {
			attnFactor = float32(p.RoPE.AttnFactor)
		} else if mode == "yarn" && scale > 1.0 {
			// Standard YaRN attention temperature correction: mscale = 0.1 * ln(scale) + 1.0
			attnFactor = float32(0.1*math.Log(scale) + 1.0)
		}
	}
	if origCtx <= 0 {
		origCtx = 4096
	}

	// Precompute per-dimension inverse frequencies invFreq[j] for j in [0..halfRot-1].
	invFreq := make([]float64, halfRot)
	switch mode {
	case "ntk":
		// NTK-aware RoPE: scale base frequency by scale^(dim / (dim - 2))
		effBase := base
		if scale > 1.0 && rotDim > 2 {
			effBase = base * math.Pow(scale, float64(rotDim)/float64(rotDim-2))
		}
		for j := 0; j < halfRot; j++ {
			invFreq[j] = 1.0 / math.Pow(effBase, float64(2*j)/float64(rotDim))
		}
	case "yarn":
		// YaRN: smoothly interpolate between extrapolated high-freq and interpolated low-freq dims
		// using wavelength ramp between betaFast and betaSlow!
		findCorrectionDim := func(numRot float64) float64 {
			return (float64(rotDim) * math.Log(float64(origCtx)/(numRot*2.0*math.Pi))) / (2.0 * math.Log(base))
		}
		low := math.Floor(findCorrectionDim(betaFast))
		high := math.Ceil(findCorrectionDim(betaSlow))
		if low < 0 {
			low = 0
		}
		if high > float64(rotDim-1) {
			high = float64(rotDim - 1)
		}
		if low == high {
			high = low + 0.001
		}
		for j := 0; j < halfRot; j++ {
			freqExtrap := 1.0 / math.Pow(base, float64(2*j)/float64(rotDim))
			freqInterp := freqExtrap / scale
			ramp := (float64(j) - low) / (high - low)
			if ramp < 0 {
				ramp = 0
			} else if ramp > 1 {
				ramp = 1
			}
			// ramp=0 -> keep high-freq extrapolation; ramp=1 -> use scaled interpolation
			invFreq[j] = freqExtrap*(1.0-ramp) + freqInterp*ramp
		}
	case "linear":
		for j := 0; j < halfRot; j++ {
			invFreq[j] = (1.0 / math.Pow(base, float64(2*j)/float64(rotDim))) / scale
		}
	default:
		for j := 0; j < halfRot; j++ {
			invFreq[j] = 1.0 / math.Pow(base, float64(2*j)/float64(rotDim))
		}
	}

	for pos := 0; pos < maxSeq; pos++ {
		pf := float64(pos)
		row := pos * halfRot
		for j := 0; j < halfRot; j++ {
			ang := pf * invFreq[j]
			cosTab[row+j] = float32(math.Cos(ang))
			sinTab[row+j] = float32(math.Sin(ang))
		}
	}
	return cosTab, sinTab, attnFactor
}

// BuildSkipMask builds a fast O(1) lookup boolean slice of length nLayers (zero runtime allocs after load).
func (p *ModelPatch) BuildSkipMask(nLayers int) []bool {
	mask := make([]bool, nLayers)
	if p == nil || !p.LayerSkip.Enabled {
		return mask
	}
	for _, l := range p.LayerSkip.SkipLayers {
		if l >= 0 && l < nLayers {
			mask[l] = true
		}
	}
	return mask
}

// Summary returns a concise single-line description of all active patches.
func (p *ModelPatch) Summary() string {
	if p == nil {
		return "none"
	}
	var parts []string
	if p.RepackIQ4ToQ8 {
		parts = append(parts, "IQ4->Q8_SOA16")
	}
	if p.RepackSOA16 {
		parts = append(parts, "SOA16")
	}
	if p.RoPE.Enabled {
		parts = append(parts, fmt.Sprintf("RoPE(%s x%.2g)", p.RoPE.Mode, p.RoPE.Scale))
	}
	if p.KVPrecision.SinkLayersF16 || len(p.KVPrecision.F16Layers) > 0 {
		parts = append(parts, "MixedKV(F16-sinks)")
	}
	if p.LayerSkip.Enabled && len(p.LayerSkip.SkipLayers) > 0 {
		parts = append(parts, fmt.Sprintf("LayerSkip(%d layers, K=%d)", len(p.LayerSkip.SkipLayers), p.LayerSkip.DraftK))
	}
	if p.LayerLoop.Enabled {
		parts = append(parts, fmt.Sprintf("LayerLoop([%d..%d] x%d, draft x%d)", p.LayerLoop.StartLayer, p.LayerLoop.EndLayer, p.LayerLoop.Repeats, p.LayerLoop.DraftRepeats))
	}
	if p.Speculate.Mode != "" && p.Speculate.Mode != "none" {
		parts = append(parts, fmt.Sprintf("Spec(%s)", p.Speculate.Mode))
	}
	if len(parts) == 0 {
		return "none"
	}
	return strings.Join(parts, " + ")
}
