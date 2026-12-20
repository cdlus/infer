package runtime

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/tokenizer"
)

const calibSchemaVersion = "npu_cal_v2"

// LayerCalib holds calibrated per-layer activation dynamic ranges collected from a
// fast 1-pass SIMD CPU forward pass over representative text tokens.
type LayerCalib struct {
	AttnNormOut float32 `json:"attn_norm_out"`
	QKVOut      float32 `json:"qkv_out"`
	QNormOut    float32 `json:"q_norm_out"`
	KNormOut    float32 `json:"k_norm_out"`
	QRot        float32 `json:"q_rot"`
	KRot        float32 `json:"k_rot"`
	VOut        float32 `json:"v_out"`
	QKScoreMax  float32 `json:"qk_score_max"`
	AttnCtx     float32 `json:"attn_ctx"`
	AttnOProj   float32 `json:"attn_o_proj"`
	FFNNormOut  float32 `json:"ffn_norm_out"`
	GateUpOut   float32 `json:"gate_up_out"`
	GateAct     float32 `json:"gate_act"`
	FFAct       float32 `json:"ff_act"`
	DownProj    float32 `json:"down_proj"`
}

// ModelCalib holds calibrated activation statistics for every layer of a GGUF model.
type ModelCalib struct {
	Schema string       `json:"schema"`
	Layers []LayerCalib `json:"layers"`
}

func calibCachePath(cacheDir string, gf *gguf.File) string {
	if cacheDir == "" || gf.Path == "" {
		return ""
	}
	absPath, _ := filepath.Abs(gf.Path)
	sum := sha256.Sum256([]byte(fmt.Sprintf("%s|%s|%d|%d", calibSchemaVersion, absPath, gf.FileSize, gf.ModTimeUnix)))
	return filepath.Join(cacheDir, "npu_cal_"+hex.EncodeToString(sum[:10])+".json")
}

func maxAbsF32(s []float32) float32 {
	var m float32
	for _, v := range s {
		if v < 0 {
			v = -v
		}
		if v > m {
			m = v
		}
	}
	return m
}

func updateMaxF32(dst *float32, v float32) {
	if v > *dst {
		*dst = v
	}
}

func clampMinF32(v, lo float32) float32 {
	if v < lo {
		return lo
	}
	return v
}

// loadOrCalibrateModel loads cached per-layer activation dynamic ranges or computes
// them in ~150-300 ms using a single 32-token SIMD CPU pass over representative text.
func loadOrCalibrateModel(gf *gguf.File, spec gguf.ArchSpec, cacheDir string) (*ModelCalib, error) {
	cPath := calibCachePath(cacheDir, gf)
	if cPath != "" {
		if b, err := os.ReadFile(cPath); err == nil {
			var cal ModelCalib
			if json.Unmarshal(b, &cal) == nil && cal.Schema == calibSchemaVersion && len(cal.Layers) == spec.NLayers {
				return &cal, nil
			}
		}
	}

	// Build 48 representative ChatML + English + math + code calibration tokens so special
	// tokens (<|im_start|>, newlines, symbols) are calibrated alongside prose.
	var tokens []int
	if tok, err := tokenizer.FromGGUF(gf); err == nil {
		const calText = "<|im_start|>system\nYou are a helpful, concise AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Also explain 3.14 * 2 and `func main()` in Go.<|im_end|>\n<|im_start|>assistant\nThe capital of France is Paris."
		tokens = tok.Encode(calText, false)
	}
	if len(tokens) == 0 {
		tokens = make([]int, 32)
		for i := range tokens {
			tokens[i] = (i*7 + 1) % maxIntVal(spec.VocabSize, 16)
		}
	}
	if len(tokens) > 48 {
		tokens = tokens[:48]
	}

	cal, err := calibrateCPU(gf, spec, tokens)
	if err != nil {
		return nil, err
	}
	if cPath != "" {
		_ = os.MkdirAll(filepath.Dir(cPath), 0o755)
		if b, err := json.Marshal(cal); err == nil {
			_ = os.WriteFile(cPath, b, 0o644)
		}
	}
	return cal, nil
}

func maxIntVal(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func calibrateCPU(gf *gguf.File, spec gguf.ArchSpec, tokens []int) (*ModelCalib, error) {
	cal := &ModelCalib{
		Schema: calibSchemaVersion,
		Layers: make([]LayerCalib, spec.NLayers),
	}
	D := spec.Dim
	nH := spec.NHeads
	nKV := spec.NKVHeads
	hD := spec.HeadDim
	ff := spec.HiddenDim
	qDim := nH * hD
	kvDim := nKV * hD
	B := len(tokens)

	embTI, ok := gf.Tensors["token_embd.weight"]
	if !ok {
		return nil, fmt.Errorf("npu/runtime: missing token_embd.weight for calibration")
	}
	embRB := embTI.Type.RowBytes(D)

	H := make([][]float32, B)
	for t := 0; t < B; t++ {
		H[t] = make([]float32, D)
		tid := tokens[t]
		if tid < 0 || tid >= spec.VocabSize {
			tid = 0
		}
		kernel.DequantizeRow(embTI.Type, embTI.Data[tid*embRB:(tid+1)*embRB], H[t])
		if spec.EmbedScale != 0 && spec.EmbedScale != 1.0 {
			for i := 0; i < D; i++ {
				H[t][i] *= spec.EmbedScale
			}
		}
	}

	maxK := maxIntVal(maxIntVal(D, ff), qDim)
	xQ := make([]byte, (maxK/kernel.Q8_0BlockElems+4)*kernel.Q8_0BlockBytes)
	rowTmp := make([]float32, maxK)

	matVec := func(ts gguf.TensorSlice, bias *gguf.TensorSlice, x, out []float32) {
		k := kernel.DefaultKernelFor(ts.Type, ts.Cols)
		if k.Fn != nil {
			switch k.InputMode {
			case kernel.InputQ8_0:
				kernel.QuantizeQ8_0(x[:ts.Cols], xQ)
			case kernel.InputQ8_K:
				kernel.QuantizeQ8_K(x[:ts.Cols], xQ)
			}
			nr := maxIntVal(k.NR, 1)
			r := 0
			for r+nr <= ts.Rows {
				k.Fn(ts.Data[r*ts.RowBytes:], ts.RowBytes, x[:ts.Cols], xQ, ts.Cols, out[r:r+nr], nr)
				r += nr
			}
			if r < ts.Rows {
				k.Fn(ts.Data[r*ts.RowBytes:], ts.RowBytes, x[:ts.Cols], xQ, ts.Cols, out[r:ts.Rows], ts.Rows-r)
			}
		} else {
			for r := 0; r < ts.Rows; r++ {
				kernel.DequantizeRow(ts.Type, ts.Data[r*ts.RowBytes:(r+1)*ts.RowBytes], rowTmp[:ts.Cols])
				var sum float32
				for c := 0; c < ts.Cols; c++ {
					sum += rowTmp[c] * x[c]
				}
				out[r] = sum
			}
		}
		if bias != nil {
			bF32 := rowTmp[:bias.Rows]
			kernel.DequantizeRow(bias.Type, bias.Data, bF32)
			for i := 0; i < ts.Rows && i < len(bF32); i++ {
				out[i] += bF32[i]
			}
		}
	}

	rmsNorm := func(x, w, out []float32) {
		var ss float64
		for _, v := range x {
			ss += float64(v) * float64(v)
		}
		inv := float32(1.0 / math.Sqrt(ss/float64(len(x))+float64(spec.RMSNormEps)))
		for i, v := range x {
			out[i] = v * inv * w[i]
		}
	}

	applyRope := func(vec []float32, nHeads, pos int) {
		half := hD / 2
		for h := 0; h < nHeads; h++ {
			base := h * hD
			for i := 0; i < half; i++ {
				freq := 1.0 / math.Pow(float64(spec.RopeFreqBase), float64(2*i)/float64(spec.RotDim))
				if len(spec.RopeFreqFactors) > i && spec.RopeFreqFactors[i] != 0 {
					freq /= float64(spec.RopeFreqFactors[i])
				}
				ang := float64(pos) * freq
				cs, sn := float32(math.Cos(ang)), float32(math.Sin(ang))
				if spec.RopeNeoX {
					x0, x1 := vec[base+i], vec[base+half+i]
					vec[base+i] = x0*cs - x1*sn
					vec[base+half+i] = x1*cs + x0*sn
				} else {
					x0, x1 := vec[base+2*i], vec[base+2*i+1]
					vec[base+2*i] = x0*cs - x1*sn
					vec[base+2*i+1] = x1*cs + x0*sn
				}
			}
		}
	}

	attnScale := spec.AttnScale
	if attnScale <= 0 {
		attnScale = float32(1.0 / math.Sqrt(float64(hD)))
	}
	gqa := nH / nKV

	xn := make([]float32, D)
	qs := make([][]float32, B)
	ks := make([][]float32, B)
	vs := make([][]float32, B)
	for t := 0; t < B; t++ {
		qs[t] = make([]float32, qDim)
		ks[t] = make([]float32, kvDim)
		vs[t] = make([]float32, kvDim)
	}
	ctxVec := make([]float32, qDim)
	oProj := make([]float32, D)
	gate := make([]float32, ff)
	up := make([]float32, ff)
	ffAct := make([]float32, ff)
	down := make([]float32, D)
	scores := make([]float32, B)

	for l := 0; l < spec.NLayers; l++ {
		pfx := fmt.Sprintf("blk.%d.", l)
		ls := &cal.Layers[l]

		anW, err := dequantTensor1D(gf.Tensors[pfx+"attn_norm.weight"], D)
		if err != nil {
			return nil, err
		}
		fnW, err := dequantTensor1D(gf.Tensors[pfx+"ffn_norm.weight"], D)
		if err != nil {
			return nil, err
		}
		wQ, wK, wV, bQ, bK, bV, err := gguf.ResolveQKV(gf, l, qDim, kvDim)
		if err != nil {
			return nil, err
		}
		var qnW, knW []float32
		hasQKNorm := false
		if ti, ok := gf.Tensors[pfx+"attn_q_norm.weight"]; ok {
			qnW, _ = dequantTensor1D(ti, hD)
			hasQKNorm = true
		}
		if ti, ok := gf.Tensors[pfx+"attn_k_norm.weight"]; ok {
			knW, _ = dequantTensor1D(ti, hD)
		}

		woTI, ok := gf.Tensors[pfx+"attn_output.weight"]
		if !ok {
			return nil, fmt.Errorf("npu/runtime: missing %sattn_output.weight", pfx)
		}
		wO := gguf.TensorSlice{Rows: woTI.Rows(), Cols: woTI.Cols(), RowBytes: woTI.Type.RowBytes(woTI.Cols()), Type: woTI.Type, Data: woTI.Data}
		wGate, wUp, err := gguf.ResolveFFNGateUp(gf, l, ff)
		if err != nil {
			return nil, err
		}
		wdTI, ok := gf.Tensors[pfx+"ffn_down.weight"]
		if !ok {
			return nil, fmt.Errorf("npu/runtime: missing %sffn_down.weight", pfx)
		}
		wDown := gguf.TensorSlice{Rows: wdTI.Rows(), Cols: wdTI.Cols(), RowBytes: wdTI.Type.RowBytes(wdTI.Cols()), Type: wdTI.Type, Data: wdTI.Data}

		var postAttnW, postFFNW []float32
		if ti, ok := gf.Tensors[pfx+"post_attention_norm.weight"]; ok {
			postAttnW, _ = dequantTensor1D(ti, D)
		}
		if ti := gguf.ResolvePostFFNNorm(gf, l); ti != nil {
			postFFNW, _ = dequantTensor1D(ti, D)
		}

		for t := 0; t < B; t++ {
			rmsNorm(H[t], anW, xn)
			updateMaxF32(&ls.AttnNormOut, maxAbsF32(xn))
			matVec(wQ, bQ, xn, qs[t])
			matVec(wK, bK, xn, ks[t])
			matVec(wV, bV, xn, vs[t])

			// Record QKV output range matching our folded-attnScale graph:
			//   - When !hasQKNorm: attnScale is folded into W_q directly.
			//   - When hasQKNorm: W_q is unscaled and attnScale is folded into attn_q_norm.weight!
			if !hasQKNorm {
				updateMaxF32(&ls.QKVOut, maxAbsF32(qs[t])*attnScale)
			} else {
				updateMaxF32(&ls.QKVOut, maxAbsF32(qs[t]))
			}
			updateMaxF32(&ls.QKVOut, maxAbsF32(ks[t]))
			updateMaxF32(&ls.QKVOut, maxAbsF32(vs[t]))
			updateMaxF32(&ls.VOut, maxAbsF32(vs[t]))

			if len(qnW) == hD {
				for h := 0; h < nH; h++ {
					seg := qs[t][h*hD : (h+1)*hD]
					rmsNorm(seg, qnW, seg)
				}
				updateMaxF32(&ls.QNormOut, maxAbsF32(qs[t])*attnScale)
			}
			if len(knW) == hD {
				for h := 0; h < nKV; h++ {
					seg := ks[t][h*hD : (h+1)*hD]
					rmsNorm(seg, knW, seg)
				}
				updateMaxF32(&ls.KNormOut, maxAbsF32(ks[t]))
			}

			applyRope(qs[t], nH, t)
			applyRope(ks[t], nKV, t)
			updateMaxF32(&ls.QRot, maxAbsF32(qs[t])*attnScale)
			updateMaxF32(&ls.KRot, maxAbsF32(ks[t]))
		}

		for t := 0; t < B; t++ {
			for h := 0; h < nH; h++ {
				kvh := h / gqa
				qH := qs[t][h*hD : (h+1)*hD]
				maxS := float32(-1e30)
				for s := 0; s <= t; s++ {
					kH := ks[s][kvh*hD : (kvh+1)*hD]
					var dot float32
					for i := 0; i < hD; i++ {
						dot += qH[i] * kH[i]
					}
					sc := dot * attnScale
					if sc < 0 {
						updateMaxF32(&ls.QKScoreMax, -sc)
					} else {
						updateMaxF32(&ls.QKScoreMax, sc)
					}
					scores[s] = sc
					if sc > maxS {
						maxS = sc
					}
				}
				var sumE float32
				for s := 0; s <= t; s++ {
					e := float32(math.Exp(float64(scores[s] - maxS)))
					scores[s] = e
					sumE += e
				}
				invSum := 1.0 / sumE
				outH := ctxVec[h*hD : (h+1)*hD]
				for i := 0; i < hD; i++ {
					outH[i] = 0
				}
				for s := 0; s <= t; s++ {
					p := scores[s] * invSum
					vH := vs[s][kvh*hD : (kvh+1)*hD]
					for i := 0; i < hD; i++ {
						outH[i] += p * vH[i]
					}
				}
			}
			updateMaxF32(&ls.AttnCtx, maxAbsF32(ctxVec))
			matVec(wO, nil, ctxVec, oProj)
			updateMaxF32(&ls.AttnOProj, maxAbsF32(oProj))
			if len(postAttnW) == D {
				rmsNorm(oProj, postAttnW, oProj)
			}
			for i := 0; i < D; i++ {
				H[t][i] += oProj[i]
			}

			rmsNorm(H[t], fnW, xn)
			updateMaxF32(&ls.FFNNormOut, maxAbsF32(xn))
			matVec(wGate, nil, xn, gate)
			matVec(wUp, nil, xn, up)
			updateMaxF32(&ls.GateUpOut, maxAbsF32(gate))
			updateMaxF32(&ls.GateUpOut, maxAbsF32(up))
			for i := 0; i < ff; i++ {
				gVal := gate[i]
				var ga float32
				if spec.UseGeGLU {
					x64 := float64(gVal)
					ga = float32(0.5 * x64 * (1.0 + math.Tanh(0.7978845608*(x64+0.044715*x64*x64*x64))))
				} else {
					ga = gVal * float32(1.0/(1.0+math.Exp(-float64(gVal))))
				}
				if ga < 0 {
					updateMaxF32(&ls.GateAct, -ga)
				} else {
					updateMaxF32(&ls.GateAct, ga)
				}
				ffAct[i] = ga * up[i]
			}
			updateMaxF32(&ls.FFAct, maxAbsF32(ffAct))
			matVec(wDown, nil, ffAct, down)
			updateMaxF32(&ls.DownProj, maxAbsF32(down))
			if len(postFFNW) == D {
				rmsNorm(down, postFFNW, down)
			}
			for i := 0; i < D; i++ {
				H[t][i] += down[i]
			}
		}

		// Clamp safe floors so zero-activation corners never produce degenerate quantization scales
		ls.AttnNormOut = clampMinF32(ls.AttnNormOut, 1.0)
		ls.QKVOut = clampMinF32(ls.QKVOut, 1.0)
		ls.QNormOut = clampMinF32(ls.QNormOut, 1.0)
		ls.KNormOut = clampMinF32(ls.KNormOut, 1.0)
		ls.QRot = clampMinF32(ls.QRot, 1.0)
		ls.KRot = clampMinF32(ls.KRot, 1.0)
		ls.VOut = clampMinF32(ls.VOut, 1.0)
		ls.QKScoreMax = clampMinF32(ls.QKScoreMax, 16.0)
		ls.AttnCtx = clampMinF32(ls.AttnCtx, 1.0)
		ls.AttnOProj = clampMinF32(ls.AttnOProj, 1.0)
		ls.FFNNormOut = clampMinF32(ls.FFNNormOut, 1.0)
		ls.GateUpOut = clampMinF32(ls.GateUpOut, 1.0)
		ls.GateAct = clampMinF32(ls.GateAct, 1.0)
		ls.FFAct = clampMinF32(ls.FFAct, 1.0)
		ls.DownProj = clampMinF32(ls.DownProj, 1.0)
	}

	return cal, nil
}
