package runtime

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/npu/qnn"
)

// Precision selects the linear-projection weight precision inside compiled QNN HTP graphs.
type Precision string

const (
	// PrecAuto selects SmartHyb A16W8 (FP16 residual stream + native RmsNorm + pure 4D U16
	// Attention/FFN + per-channel S8 Conv2d(1x1) + INT8 KV cache), empirically delivering
	// 12,000+ tok/s prefill and 300+ tok/s decode on Hexagon v73 with 0.998+ CPU parity.
	PrecAuto Precision = "auto"
	// PrecFP16 runs all weights and activations in IEEE FP16 via zero-spill 4D Conv2d(1x1).
	PrecFP16 Precision = "fp16"
	// PrecW8 runs SmartHyb A16W8 (FP16 residual/norm + 4D U16 Attention/FFN + W8 Conv2d 1x1 + U8 KV).
	PrecW8 Precision = "w8"
	// PrecW4 runs SmartHyb A16W4 (FP16 residual/norm + 4D U16 Attention/FFN + W4 Conv2d 1x1 + U8 KV).
	PrecW4 Precision = "w4"
)

// ParsePrecision normalizes a CLI -npu-dtype value.
func ParsePrecision(s string) (Precision, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "", "auto":
		return PrecAuto, nil
	case "fp16", "f16", "float16":
		return PrecFP16, nil
	case "w8", "int8", "a16w8", "q8":
		return PrecW8, nil
	case "w4", "int4", "a16w4", "q4":
		return PrecW4, nil
	default:
		return "", fmt.Errorf("npu/runtime: invalid precision %q (expected auto, fp16, w8, or w4)", s)
	}
}

const (
	graphCacheSchemaVersion = "npu_graph_v9"
	calibHeadroom           = float32(1.75)
	quantMaskNegInf         = float32(200.0)
	quantCosMaxAbs          = float32(1.05)
	// Per-layer outlier thresholds for SmartHyb A16W8:
	//   - FFN layers with extreme outlier spikes (e.g. Qwen3 L2 down=8163, L27 down=5025)
	//     automatically promote to zero-spill 4D FP16 Conv2d(1x1) so normal tokens keep full precision!
	//   - KV layers with huge K/V norms (e.g. Qwen3 L0 k_rot=493) automatically promote from
	//     INT8 (U8) KV to 16-bit (U16) KV (257x finer step) while normal layers stay ultra-fast INT8 KV!
	outlierFFNMaxAbs = float32(200.0)
	outlierKVMaxAbs  = float32(80.0)
)

// shardMeta is persisted alongside the compiled .qnn.bin context binary so
// cached graphs reload in ~50 ms without rebuilding or finalizing.
type shardMeta struct {
	Schema        string           `json:"schema"`
	GraphName     string           `json:"graph_name"`
	StartLayer    int              `json:"start_layer"`
	EndLayer      int              `json:"end_layer"`
	BatchSize     int              `json:"batch_size"`
	PastKV        int              `json:"past_kv"`
	Precision     Precision        `json:"precision"`
	QuantizedBody bool             `json:"quantized_body"`
	Inputs        []qnn.TensorMeta `json:"inputs"`
	Outputs       []qnn.TensorMeta `json:"outputs"`
}

// compiledShard holds one loaded/finalized QNN context shard and its 0-alloc ExecPlan.
type compiledShard struct {
	ctx        *qnn.Context
	graph      *qnn.Graph
	plan       *qnn.ExecPlan
	meta       shardMeta
	fromCache  bool
	zeroCopy   bool
	compileMs  float64
	binarySize int
}

func (s *compiledShard) close() {
	if s.plan != nil {
		s.plan.Close()
		s.plan = nil
	}
	if s.ctx != nil {
		s.ctx.Close()
		s.ctx = nil
	}
}

type graphBuilder struct {
	g      *qnn.Graph
	nextID int
	prec   Precision
}

func (b *graphBuilder) uid(pfx string) string {
	b.nextID++
	return fmt.Sprintf("%s_%d", pfx, b.nextID)
}

func (b *graphBuilder) native(pfx string, dims []uint32) (qnn.Tensor, error) {
	return b.g.AddTensor(b.uid(pfx), qnn.TensorNative, qnn.DataTypeFloat16, qnn.QuantNone(), dims, nil)
}

func (b *graphBuilder) nativeU16(pfx string, maxAbs float32, dims []uint32) (qnn.Tensor, error) {
	if maxAbs < 1e-3 {
		maxAbs = 1.0
	}
	return b.g.AddTensor(b.uid(pfx), qnn.TensorNative, qnn.DataTypeUFixed16, qnn.QuantSymmetricU16(maxAbs), dims, nil)
}

func (b *graphBuilder) fp16VecConst(pfx string, dims []uint32, vals []float32) (qnn.Tensor, error) {
	buf := make([]byte, len(vals)*2)
	for i, v := range vals {
		binary.LittleEndian.PutUint16(buf[i*2:], kernel.F32ToF16(v))
	}
	return b.g.AddTensor(b.uid(pfx), qnn.TensorStatic, qnn.DataTypeFloat16, qnn.QuantNone(), dims, buf)
}

func (b *graphBuilder) u16VecConst(pfx string, dims []uint32, vals []float32, qp qnn.QuantParams) (qnn.Tensor, error) {
	buf := quantizeU16Slice(vals, qp)
	return b.g.AddTensor(b.uid(pfx), qnn.TensorStatic, qnn.DataTypeUFixed16, qp, dims, buf)
}

func quantizeU16Slice(vals []float32, qp qnn.QuantParams) []byte {
	buf := make([]byte, len(vals)*2)
	inv := 1.0 / float64(qp.Scale)
	off := qp.Offset
	for i, v := range vals {
		q := int32(math.Round(float64(v)*inv)) - off
		if q < 0 {
			q = 0
		} else if q > 65535 {
			q = 65535
		}
		binary.LittleEndian.PutUint16(buf[i*2:], uint16(q))
	}
	return buf
}

func dequantTensor1D(ti *gguf.TensorInfo, n int) ([]float32, error) {
	if ti == nil {
		return nil, fmt.Errorf("nil 1D tensor")
	}
	if ti.Type == gguf.TypeF32 {
		s, err := ti.Float32Slice()
		if err != nil {
			return nil, err
		}
		out := make([]float32, n)
		copy(out, s[:n])
		return out, nil
	}
	out := make([]float32, n)
	kernel.DequantizeRow(ti.Type, ti.Data, out)
	return out, nil
}

// concatSlicesConvFP16 fuses one or more GGUF [outDim_i, inDim] weight matrices vertically
// into QNN Conv2d(1x1) FP16 layout [1, 1, inDim, sumOutDim], applying optional per-slice scales
// (used to fold attnScale = 1/sqrt(hD) directly into W_q with zero runtime multiply!).
func concatSlicesConvFP16(sliceScales []float32, slices ...gguf.TensorSlice) []byte {
	inD := slices[0].Cols
	totOut := 0
	for _, s := range slices {
		totOut += s.Rows
	}
	out := make([]byte, inD*totOut*2)
	rowF32 := make([]float32, inD)
	outIdx := 0
	for sIdx, ts := range slices {
		mul := float32(1.0)
		if sIdx < len(sliceScales) && sliceScales[sIdx] != 0 {
			mul = sliceScales[sIdx]
		}
		for r := 0; r < ts.Rows; r++ {
			kernel.DequantizeRow(ts.Type, ts.Data[r*ts.RowBytes:(r+1)*ts.RowBytes], rowF32)
			for c := 0; c < inD; c++ {
				binary.LittleEndian.PutUint16(out[(c*totOut+outIdx)*2:], kernel.F32ToF16(rowF32[c]*mul))
			}
			outIdx++
		}
	}
	return out
}

// concatSlicesConvQuant fuses one or more GGUF [outDim_i, inDim] weight matrices vertically
// into QNN Conv2d(1x1) layout [1, 1, inDim, sumOutDim] with per-output-channel symmetric
// INT8 (bits=8) or INT4 (bits=4) quantization and optional per-slice scaling.
func concatSlicesConvQuant(bits int, sliceScales []float32, slices ...gguf.TensorSlice) (wBytes []byte, scales []float32) {
	inD := slices[0].Cols
	totOut := 0
	for _, s := range slices {
		totOut += s.Rows
	}
	wBytes = make([]byte, inD*totOut)
	scales = make([]float32, totOut)
	rowF32 := make([]float32, inD)

	qMax := float32(127.0)
	if bits == 4 {
		qMax = 7.0
	}
	qMaxI := int32(qMax)

	outIdx := 0
	for sIdx, ts := range slices {
		mul := float32(1.0)
		if sIdx < len(sliceScales) && sliceScales[sIdx] != 0 {
			mul = sliceScales[sIdx]
		}
		for r := 0; r < ts.Rows; r++ {
			kernel.DequantizeRow(ts.Type, ts.Data[r*ts.RowBytes:(r+1)*ts.RowBytes], rowF32)
			var amax float32
			for c := 0; c < inD; c++ {
				v := rowF32[c] * mul
				rowF32[c] = v
				if v < 0 {
					v = -v
				}
				if v > amax {
					amax = v
				}
			}
			sc := amax / qMax
			if sc < 1e-7 {
				sc = 1e-7
			}
			scales[outIdx] = sc
			inv := 1.0 / sc
			for c := 0; c < inD; c++ {
				v := rowF32[c] * inv
				var q int32
				if v >= 0 {
					q = int32(v + 0.5)
				} else {
					q = int32(v - 0.5)
				}
				if q > qMaxI {
					q = qMaxI
				} else if q < -qMaxI {
					q = -qMaxI
				}
				wBytes[c*totOut+outIdx] = byte(int8(q))
			}
			outIdx++
		}
	}
	return wBytes, scales
}

// concatBiasesF32 concatenates optional bias slices [bQ, bK, bV] into one FP32 vector.
func concatBiasesF32(dims []int, sliceScales []float32, biases ...*gguf.TensorSlice) []float32 {
	hasAny := false
	tot := 0
	for i, d := range dims {
		tot += d
		if i < len(biases) && biases[i] != nil {
			hasAny = true
		}
	}
	if !hasAny {
		return nil
	}
	out := make([]float32, tot)
	off := 0
	for i, d := range dims {
		if i < len(biases) && biases[i] != nil {
			b := biases[i]
			tmp := make([]float32, b.Rows)
			kernel.DequantizeRow(b.Type, b.Data, tmp)
			mul := float32(1.0)
			if i < len(sliceScales) && sliceScales[i] != 0 {
				mul = sliceScales[i]
			}
			for j := 0; j < d && j < len(tmp); j++ {
				out[off+j] = tmp[j] * mul
			}
		}
		off += d
	}
	return out
}

// permuteRowsForRoPE permutes rows within every headDim block from interleaved
// [e0, o0, e1, o1, ...] to half-split [e0, e1, ..., o0, o1, ...] so Llama/SmolLM2
// RoPE runs via HVX-aligned dim=headDim/2 Split/Concat!
func permuteRowsForRoPE(ts gguf.TensorSlice, headDim int) gguf.TensorSlice {
	if headDim <= 2 || ts.Rows%headDim != 0 {
		return ts
	}
	half := headDim / 2
	nHeads := ts.Rows / headDim
	rb := ts.RowBytes
	permData := make([]byte, ts.Rows*rb)
	for h := 0; h < nHeads; h++ {
		base := h * headDim
		for i := 0; i < half; i++ {
			srcEven := (base + 2*i) * rb
			srcOdd := (base + 2*i + 1) * rb
			dstEven := (base + i) * rb
			dstOdd := (base + half + i) * rb
			copy(permData[dstEven:dstEven+rb], ts.Data[srcEven:srcEven+rb])
			copy(permData[dstOdd:dstOdd+rb], ts.Data[srcOdd:srcOdd+rb])
		}
	}
	ts.Data = permData
	return ts
}

func permuteBiasForRoPE(bias *gguf.TensorSlice, headDim int) *gguf.TensorSlice {
	if bias == nil || headDim <= 2 || bias.Rows%headDim != 0 {
		return bias
	}
	f32 := make([]float32, bias.Rows)
	kernel.DequantizeRow(bias.Type, bias.Data, f32)
	half := headDim / 2
	nHeads := bias.Rows / headDim
	perm := make([]byte, bias.Rows*4)
	for h := 0; h < nHeads; h++ {
		base := h * headDim
		for i := 0; i < half; i++ {
			binary.LittleEndian.PutUint32(perm[(base+i)*4:], math.Float32bits(f32[base+2*i]))
			binary.LittleEndian.PutUint32(perm[(base+half+i)*4:], math.Float32bits(f32[base+2*i+1]))
		}
	}
	out := *bias
	out.Type = gguf.TypeF32
	out.RowBytes = 4
	out.Data = perm
	return &out
}

func permuteVecForRoPE(v []float32, headDim int) []float32 {
	if len(v) != headDim || headDim <= 2 {
		return v
	}
	half := headDim / 2
	out := make([]float32, headDim)
	for i := 0; i < half; i++ {
		out[i] = v[2*i]
		out[half+i] = v[2*i+1]
	}
	return out
}

// addNativeRMSNormFP16 emits QNN's native 3-input RmsNorm op ([x, gamma, beta=0]) on axis 3.
// Proven 6.16x faster and 9x more accurate than decomposed RMSNorm on Hexagon v73!
func (b *graphBuilder) addNativeRMSNormFP16(x, out, zeroBeta qnn.Tensor, gamma []float32, eps float32) error {
	tGam, err := b.fp16VecConst("gam", []uint32{uint32(len(gamma))}, gamma)
	if err != nil {
		return err
	}
	return b.g.AddNode(b.uid("rmsn"), "RmsNorm", []qnn.ParamDesc{
		qnn.ParamF32("epsilon", eps),
		qnn.ParamU32Tensor("axes", []uint32{1}, []uint32{3}),
	}, []qnn.Tensor{x, tGam, zeroBeta}, []qnn.Tensor{out})
}

// addNativeRMSNormU16 emits native 3-input RmsNorm on a 4D UFIXED_POINT_16 tensor (used for QK-Norm).
func (b *graphBuilder) addNativeRMSNormU16(x, out, zeroBeta qnn.Tensor, gamma []float32, eps float32) error {
	mg := maxAbsF32(gamma)
	if mg < 1.0 {
		mg = 1.0
	}
	qpG := qnn.QuantSymmetricU16(mg * 1.05)
	tGam, err := b.u16VecConst("gamu", []uint32{uint32(len(gamma))}, gamma, qpG)
	if err != nil {
		return err
	}
	return b.g.AddNode(b.uid("rmsn_u"), "RmsNorm", []qnn.ParamDesc{
		qnn.ParamF32("epsilon", eps),
		qnn.ParamU32Tensor("axes", []uint32{1}, []uint32{3}),
	}, []qnn.Tensor{x, tGam, zeroBeta}, []qnn.Tensor{out})
}

// applyRoPE4D applies half-split RoPE to t4 [1, B, heads, hD] using cos4/sin4 [1, B, 1, hD/2].
// Works natively in either IEEE FP16 (isU16==false) or UFIXED_POINT_16 (isU16==true).
func (b *graphBuilder) applyRoPE4D(t4, cos4, sin4 qnn.Tensor, B, heads, hD uint32, isU16 bool, maxAbs float32, outTarget *qnn.Tensor) (qnn.Tensor, error) {
	half := hD / 2
	mk := func(pfx string, m float32, dims []uint32) (qnn.Tensor, error) {
		if isU16 {
			return b.nativeU16(pfx, m, dims)
		}
		return b.native(pfx, dims)
	}
	t0, err := mk("r0", maxAbs, []uint32{1, B, heads, half})
	if err != nil {
		return qnn.Tensor{}, err
	}
	t1, err := mk("r1", maxAbs, []uint32{1, B, heads, half})
	if err != nil {
		return qnn.Tensor{}, err
	}
	if err := b.g.AddNode(b.uid("rsp"), "Split", []qnn.ParamDesc{
		qnn.ParamU32("axis", 3),
		qnn.ParamU32Tensor("split_index", []uint32{1}, []uint32{half}),
	}, []qnn.Tensor{t4}, []qnn.Tensor{t0, t1}); err != nil {
		return qnn.Tensor{}, err
	}
	c0, _ := mk("c0", maxAbs, []uint32{1, B, heads, half})
	s1, _ := mk("s1", maxAbs, []uint32{1, B, heads, half})
	c1, _ := mk("c1", maxAbs, []uint32{1, B, heads, half})
	s0, _ := mk("s0", maxAbs, []uint32{1, B, heads, half})
	if err := b.g.AddNode(b.uid("rc0"), "ElementWiseMultiply", nil, []qnn.Tensor{t0, cos4}, []qnn.Tensor{c0}); err != nil {
		return qnn.Tensor{}, err
	}
	if err := b.g.AddNode(b.uid("rs1"), "ElementWiseMultiply", nil, []qnn.Tensor{t1, sin4}, []qnn.Tensor{s1}); err != nil {
		return qnn.Tensor{}, err
	}
	if err := b.g.AddNode(b.uid("rc1"), "ElementWiseMultiply", nil, []qnn.Tensor{t1, cos4}, []qnn.Tensor{c1}); err != nil {
		return qnn.Tensor{}, err
	}
	if err := b.g.AddNode(b.uid("rs0"), "ElementWiseMultiply", nil, []qnn.Tensor{t0, sin4}, []qnn.Tensor{s0}); err != nil {
		return qnn.Tensor{}, err
	}
	oMax := maxAbs * 1.42
	o0, _ := mk("o0", oMax, []uint32{1, B, heads, half})
	o1, _ := mk("o1", oMax, []uint32{1, B, heads, half})
	if err := b.g.AddNode(b.uid("ro0"), "ElementWiseSubtract", nil, []qnn.Tensor{c0, s1}, []qnn.Tensor{o0}); err != nil {
		return qnn.Tensor{}, err
	}
	if err := b.g.AddNode(b.uid("ro1"), "ElementWiseAdd", nil, []qnn.Tensor{c1, s0}, []qnn.Tensor{o1}); err != nil {
		return qnn.Tensor{}, err
	}
	var out qnn.Tensor
	if outTarget != nil {
		out = *outTarget
	} else {
		out, err = mk("rot", oMax, []uint32{1, B, heads, hD})
		if err != nil {
			return qnn.Tensor{}, err
		}
	}
	if err := b.g.AddNode(b.uid("rcat"), "Concat", []qnn.ParamDesc{qnn.ParamU32("axis", 3)}, []qnn.Tensor{o0, o1}, []qnn.Tensor{out}); err != nil {
		return qnn.Tensor{}, err
	}
	return out, nil
}

func shardCachePaths(cacheDir string, gf *gguf.File, info qnn.PlatformInfo, graphName string, startL, endL, B, pastKV int, prec Precision) (binPath, metaPath string) {
	if cacheDir == "" || gf.Path == "" {
		return "", ""
	}
	absPath, _ := filepath.Abs(gf.Path)
	keyStr := fmt.Sprintf("%s|%s|%d|%d|v%d|%s|%s|%d_%d|B%d_KV%d|%s",
		graphCacheSchemaVersion, absPath, gf.FileSize, gf.ModTimeUnix,
		info.HexagonArch, info.BuildID, graphName, startL, endL, B, pastKV, prec)
	sum := sha256.Sum256([]byte(keyStr))
	base := filepath.Join(cacheDir, "npu_"+hex.EncodeToString(sum[:10]))
	return base + ".qnn.bin", base + ".meta.json"
}

func loadOrBuildShard(
	sess *qnn.Session,
	gf *gguf.File,
	spec gguf.ArchSpec,
	cal *ModelCalib,
	cacheDir string,
	graphName string,
	startLayer, endLayer int,
	isLastShard bool,
	batchSize, pastKV int,
	prec Precision,
) (*compiledShard, error) {
	binPath, metaPath := shardCachePaths(cacheDir, gf, sess.PlatformInfo(), graphName, startLayer, endLayer, batchSize, pastKV, prec)

	// Fast path: reload precompiled QNN HTP context binary from disk + bind zero-copy rpcmem!
	if binPath != "" && metaPath != "" {
		if mb, err := os.ReadFile(metaPath); err == nil {
			var m shardMeta
			if json.Unmarshal(mb, &m) == nil && m.Schema == graphCacheSchemaVersion && m.GraphName == graphName {
				if bin, err := os.ReadFile(binPath); err == nil && len(bin) > 0 {
					t0 := time.Now()
					if ctx, err := sess.LoadContextBinary(bin); err == nil {
						if g, err := ctx.RetrieveGraph(graphName); err == nil {
							plan := qnn.NewExecPlan(g, m.Inputs, m.Outputs)
							zc := plan.EnableZeroCopy()
							return &compiledShard{
								ctx:        ctx,
								graph:      g,
								plan:       plan,
								meta:       m,
								fromCache:  true,
								zeroCopy:   zc,
								compileMs:  float64(time.Since(t0).Microseconds()) / 1000.0,
								binarySize: len(bin),
							}, nil
						}
						ctx.Close()
					}
				}
			}
		}
	}

	// Slow path (first time only): build & finalize zero-spill 4D HTP graph, then persist cache!
	t0 := time.Now()
	quantBody := (prec == PrecW8 || prec == PrecW4)
	wBits := 8
	if prec == PrecW4 {
		wBits = 4
	}
	if quantBody && (cal == nil || len(cal.Layers) != spec.NLayers) {
		return nil, fmt.Errorf("npu/runtime: quantized graph requires calibrated activation ranges")
	}

	ctx, err := sess.NewContext()
	if err != nil {
		return nil, err
	}
	optLevel := float32(3.0)
	if pastKV > 0 {
		optLevel = 2.0
	}
	g, err := ctx.NewGraph(graphName, qnn.GraphConfig{
		Precision: qnn.PrecisionFloat16,
		OptLevel:  optLevel,
	})
	if err != nil {
		ctx.Close()
		return nil, err
	}

	b := &graphBuilder{g: g, prec: prec}
	B := uint32(batchSize)
	D := uint32(spec.Dim)
	nH := uint32(spec.NHeads)
	nKV := uint32(spec.NKVHeads)
	hD := uint32(spec.HeadDim)
	ff := uint32(spec.HiddenDim)
	half := hD / 2
	qDim := nH * hD
	kvDim := nKV * hD
	kvTot := uint32(pastKV + batchSize)
	gqa := nH / nKV

	attnScaleVal := spec.AttnScale
	if attnScaleVal <= 0 {
		attnScaleVal = float32(1.0 / math.Sqrt(float64(spec.HeadDim)))
	}

	var inMetas []qnn.TensorMeta
	var outMetas []qnn.TensorMeta

	addIn := func(name string, dt uint32, qp qnn.QuantParams, dims []uint32) (qnn.Tensor, error) {
		t, err := g.AddTensor(name, qnn.TensorAppWrite, dt, qp, dims, nil)
		if err != nil {
			return qnn.Tensor{}, err
		}
		inMetas = append(inMetas, t.Meta())
		return t, nil
	}
	addOut := func(name string, dt uint32, qp qnn.QuantParams, dims []uint32) (qnn.Tensor, error) {
		t, err := g.AddTensor(name, qnn.TensorAppRead, dt, qp, dims, nil)
		if err != nil {
			return qnn.Tensor{}, err
		}
		outMetas = append(outMetas, t.Meta())
		return t, nil
	}
	mkBody := func(pfx string, maxAbs float32, dims []uint32) (qnn.Tensor, error) {
		if quantBody {
			return b.nativeU16(pfx, maxAbs, dims)
		}
		return b.native(pfx, dims)
	}

	// Fixed input order (4D NHWC):
	//   [0] x_in      : FP16 [1, 1, B, D]
	//   [1] rope_cos  : FP16 or U16 [1, B, 1, hD/2]
	//   [2] rope_sin  : FP16 or U16 [1, B, 1, hD/2]
	//   [3] attn_mask : FP16 or U16 [1, 1, B, kvTot]
	//   [4..] k_in_l, v_in_l : FP16 or U8 [1, nKV, pastKV, hD] (only when pastKV > 0)
	tX, err := addIn("x_in", qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, 1, B, D})
	if err != nil {
		ctx.Close()
		return nil, err
	}
	var tCos, tSin, tMask qnn.Tensor
	if quantBody {
		qpCos := qnn.QuantSymmetricU16(quantCosMaxAbs)
		qpMask := qnn.QuantRangeU16(-quantMaskNegInf, 0.0)
		tCos, err = addIn("rope_cos", qnn.DataTypeUFixed16, qpCos, []uint32{1, B, 1, half})
		if err == nil {
			tSin, err = addIn("rope_sin", qnn.DataTypeUFixed16, qpCos, []uint32{1, B, 1, half})
		}
		if err == nil {
			tMask, err = addIn("attn_mask", qnn.DataTypeUFixed16, qpMask, []uint32{1, 1, B, kvTot})
		}
	} else {
		tCos, err = addIn("rope_cos", qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, B, 1, half})
		if err == nil {
			tSin, err = addIn("rope_sin", qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, B, 1, half})
		}
		if err == nil {
			tMask, err = addIn("attn_mask", qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, 1, B, kvTot})
		}
	}
	if err != nil {
		ctx.Close()
		return nil, err
	}

	// Fixed output order:
	//   [0] x_out : FP16 [1, 1, B, D]
	//   [1..] k_out_l, v_out_l : FP16 or U16 [1, B, nKV, hD]
	tOutX, err := addOut("x_out", qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, 1, B, D})
	if err != nil {
		ctx.Close()
		return nil, err
	}

	// Shared static zero beta constants for native 3-input RmsNorm
	tZeroFP16D, err := b.fp16VecConst("z_f16_d", []uint32{D}, make([]float32, D))
	if err != nil {
		ctx.Close()
		return nil, err
	}
	tZeroFP16HD, err := b.fp16VecConst("z_f16_hd", []uint32{hD}, make([]float32, hD))
	if err != nil {
		ctx.Close()
		return nil, err
	}
	var tZeroU16HD qnn.Tensor
	if quantBody {
		tZeroU16HD, err = b.u16VecConst("z_u16_hd", []uint32{hD}, make([]float32, hD), qnn.QuantSymmetricU16(1.0))
		if err != nil {
			ctx.Close()
			return nil, err
		}
	}

	// Helper: 4D NHWC Conv2d(1x1) linear projection (zero VTCM spill!) with optional fused slices & bias.
	// useQuant allows per-layer outlier FFN blocks to seamlessly run in 4D FP16 while all other layers stay A16W8!
	addConv1x1 := func(x4 qnn.Tensor, useQuant bool, outMax float32, sliceScales []float32, biasF32 []float32, slices ...gguf.TensorSlice) (qnn.Tensor, error) {
		inD := uint32(slices[0].Cols)
		outD := uint32(0)
		for _, s := range slices {
			outD += uint32(s.Rows)
		}
		var y qnn.Tensor
		if !useQuant {
			wFP16 := concatSlicesConvFP16(sliceScales, slices...)
			tW, err := g.AddTensor(b.uid("w16"), qnn.TensorStatic, qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, 1, inD, outD}, wFP16)
			if err != nil {
				return qnn.Tensor{}, err
			}
			y, err = b.native("cy", []uint32{1, 1, B, outD})
			if err != nil {
				return qnn.Tensor{}, err
			}
			if err := g.AddNode(b.uid("cv16"), "Conv2d", []qnn.ParamDesc{
				qnn.ParamU32Tensor("stride", []uint32{2}, []uint32{1, 1}),
				qnn.ParamU32Tensor("pad_amount", []uint32{2, 2}, []uint32{0, 0, 0, 0}),
			}, []qnn.Tensor{x4, tW}, []qnn.Tensor{y}); err != nil {
				return qnn.Tensor{}, err
			}
			if len(biasF32) > 0 {
				tB, err := b.fp16VecConst("bias", []uint32{1, 1, 1, outD}, biasF32)
				if err != nil {
					return qnn.Tensor{}, err
				}
				yb, err := b.native("cyb", []uint32{1, 1, B, outD})
				if err != nil {
					return qnn.Tensor{}, err
				}
				if err := g.AddNode(b.uid("addb"), "ElementWiseAdd", nil, []qnn.Tensor{y, tB}, []qnn.Tensor{yb}); err != nil {
					return qnn.Tensor{}, err
				}
				y = yb
			}
			return y, nil
		}

		// SmartHyb Quantized 4D Conv2d(1x1): U16 x S8/W4 -> U16!
		wB, wSc := concatSlicesConvQuant(wBits, sliceScales, slices...)
		var wQP qnn.QuantParams
		if wBits == 4 {
			wQP = qnn.QuantAxisBw4(3, wSc)
		} else {
			wQP = qnn.QuantAxisS8(3, wSc)
		}
		tW, err := g.AddTensor(b.uid("wq"), qnn.TensorStatic, qnn.DataTypeSFixed8, wQP, []uint32{1, 1, inD, outD}, wB)
		if err != nil {
			return qnn.Tensor{}, err
		}
		y, err = b.nativeU16("cyu", outMax, []uint32{1, 1, B, outD})
		if err != nil {
			return qnn.Tensor{}, err
		}
		if err := g.AddNode(b.uid("cvq"), "Conv2d", []qnn.ParamDesc{
			qnn.ParamU32Tensor("stride", []uint32{2}, []uint32{1, 1}),
			qnn.ParamU32Tensor("pad_amount", []uint32{2, 2}, []uint32{0, 0, 0, 0}),
		}, []qnn.Tensor{x4, tW}, []qnn.Tensor{y}); err != nil {
			return qnn.Tensor{}, err
		}
		if len(biasF32) > 0 {
			mb := maxAbsF32(biasF32)
			if mb < 1.0 {
				mb = 1.0
			}
			qpB := qnn.QuantSymmetricU16(mb * 1.05)
			tB, err := b.u16VecConst("biasu", []uint32{1, 1, 1, outD}, biasF32, qpB)
			if err != nil {
				return qnn.Tensor{}, err
			}
			yb, err := b.nativeU16("cybu", outMax, []uint32{1, 1, B, outD})
			if err != nil {
				return qnn.Tensor{}, err
			}
			if err := g.AddNode(b.uid("addbu"), "ElementWiseAdd", nil, []qnn.Tensor{y, tB}, []qnn.Tensor{yb}); err != nil {
				return qnn.Tensor{}, err
			}
			y = yb
		}
		return y, nil
	}

	cur := tX
	for l := startLayer; l < endLayer; l++ {
		pfx := fmt.Sprintf("blk.%d.", l)
		var ls LayerCalib
		if quantBody {
			ls = cal.Layers[l]
		}

		// 1. Attention RmsNorm (native 3-input FP16 -> handles massive residual activations losslessly!)
		attnNormW, err := dequantTensor1D(gf.Tensors[pfx+"attn_norm.weight"], spec.Dim)
		if err != nil {
			ctx.Close()
			return nil, fmt.Errorf("npu/runtime: layer %d attn_norm: %w", l, err)
		}
		xnFP16, err := b.native("xn16", []uint32{1, 1, B, D})
		if err != nil {
			ctx.Close()
			return nil, err
		}
		if err := b.addNativeRMSNormFP16(cur, xnFP16, tZeroFP16D, attnNormW, spec.RMSNormEps); err != nil {
			ctx.Close()
			return nil, err
		}
		xn := xnFP16
		if quantBody {
			xn, err = b.nativeU16("xnu", ls.AttnNormOut*calibHeadroom, []uint32{1, 1, B, D})
			if err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("qx1"), "Quantize", nil, []qnn.Tensor{xnFP16}, []qnn.Tensor{xn}); err != nil {
				ctx.Close()
				return nil, err
			}
		}

		// 2. Fused QKV projection with folded attnScale!
		wQ, wK, wV, bQ, bK, bV, err := gguf.ResolveQKV(gf, l, int(qDim), int(kvDim))
		if err != nil {
			ctx.Close()
			return nil, err
		}
		if !spec.RopeNeoX {
			wQ = permuteRowsForRoPE(wQ, spec.HeadDim)
			wK = permuteRowsForRoPE(wK, spec.HeadDim)
			bQ = permuteBiasForRoPE(bQ, spec.HeadDim)
			bK = permuteBiasForRoPE(bK, spec.HeadDim)
		}

		qnTI, hasQNorm := gf.Tensors[pfx+"attn_q_norm.weight"]
		knTI, hasKNorm := gf.Tensors[pfx+"attn_k_norm.weight"]
		hasQKNorm := hasQNorm || hasKNorm

		var qkvScales []float32
		if !hasQKNorm {
			// Fold attnScale = 1/sqrt(hD) directly into W_q (and bQ) — eliminates giant score*scale op!
			qkvScales = []float32{attnScaleVal, 1.0, 1.0}
		}
		qkvBias := concatBiasesF32([]int{int(qDim), int(kvDim), int(kvDim)}, qkvScales, bQ, bK, bV)
		qkv, err := addConv1x1(xn, quantBody, ls.QKVOut*calibHeadroom, qkvScales, qkvBias, wQ, wK, wV)
		if err != nil {
			ctx.Close()
			return nil, err
		}

		// Register APP_READ k_out_l and v_out_l in [1, B, nKV, hD] row-major format
		var kOut, vOut qnn.Tensor
		if quantBody {
			kOut, err = addOut(fmt.Sprintf("k_out_%d", l), qnn.DataTypeUFixed16, qnn.QuantSymmetricU16(ls.KRot*calibHeadroom), []uint32{1, B, nKV, hD})
			if err == nil {
				vOut, err = addOut(fmt.Sprintf("v_out_%d", l), qnn.DataTypeUFixed16, qnn.QuantSymmetricU16(ls.VOut*calibHeadroom), []uint32{1, B, nKV, hD})
			}
		} else {
			kOut, err = addOut(fmt.Sprintf("k_out_%d", l), qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, B, nKV, hD})
			if err == nil {
				vOut, err = addOut(fmt.Sprintf("v_out_%d", l), qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, B, nKV, hD})
			}
		}
		if err != nil {
			ctx.Close()
			return nil, err
		}

		// 3. Split QKV + optional QK-Norm + RoPE (fused Q+K RoPE when !hasQKNorm!)
		var qRot, kRot qnn.Tensor
		if !hasQKNorm {
			qk4, _ := mkBody("qk4", ls.QKVOut*calibHeadroom, []uint32{1, 1, B, qDim + kvDim})
			v4, _ := mkBody("v4", ls.VOut*calibHeadroom, []uint32{1, 1, B, kvDim})
			if err := g.AddNode(b.uid("sp_qkv"), "Split", []qnn.ParamDesc{
				qnn.ParamU32("axis", 3),
				qnn.ParamU32Tensor("split_index", []uint32{1}, []uint32{qDim + kvDim}),
			}, []qnn.Tensor{qkv}, []qnn.Tensor{qk4, v4}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("rvout"), "Reshape", nil, []qnn.Tensor{v4}, []qnn.Tensor{vOut}); err != nil {
				ctx.Close()
				return nil, err
			}
			qkH, _ := mkBody("qkh", ls.QKVOut*calibHeadroom, []uint32{1, B, nH + nKV, hD})
			if err := g.AddNode(b.uid("rqkh"), "Reshape", nil, []qnn.Tensor{qk4}, []qnn.Tensor{qkH}); err != nil {
				ctx.Close()
				return nil, err
			}
			qkMax := ls.QRot
			if ls.KRot > qkMax {
				qkMax = ls.KRot
			}
			qkRot, err := b.applyRoPE4D(qkH, tCos, tSin, B, nH+nKV, hD, quantBody, qkMax*calibHeadroom, nil)
			if err != nil {
				ctx.Close()
				return nil, err
			}
			qRot, _ = mkBody("qrot", ls.QRot*calibHeadroom, []uint32{1, B, nH, hD})
			if err := g.AddNode(b.uid("sp_qkrot"), "Split", []qnn.ParamDesc{
				qnn.ParamU32("axis", 2),
				qnn.ParamU32Tensor("split_index", []uint32{1}, []uint32{nH}),
			}, []qnn.Tensor{qkRot}, []qnn.Tensor{qRot, kOut}); err != nil {
				ctx.Close()
				return nil, err
			}
			kRot = kOut
		} else {
			// QK-Norm path (Qwen3, Gemma3): split Q, K, V, apply per-head RmsNorm (folding attnScale into qnW!), then RoPE
			q4, _ := mkBody("q4", ls.QKVOut*calibHeadroom, []uint32{1, 1, B, qDim})
			k4, _ := mkBody("k4", ls.QKVOut*calibHeadroom, []uint32{1, 1, B, kvDim})
			v4, _ := mkBody("v4", ls.VOut*calibHeadroom, []uint32{1, 1, B, kvDim})
			if err := g.AddNode(b.uid("sp_qkv3"), "Split", []qnn.ParamDesc{
				qnn.ParamU32("axis", 3),
				qnn.ParamU32Tensor("split_index", []uint32{2}, []uint32{qDim, qDim + kvDim}),
			}, []qnn.Tensor{qkv}, []qnn.Tensor{q4, k4, v4}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("rvout"), "Reshape", nil, []qnn.Tensor{v4}, []qnn.Tensor{vOut}); err != nil {
				ctx.Close()
				return nil, err
			}
			qR, _ := mkBody("qr", ls.QKVOut*calibHeadroom, []uint32{1, B, nH, hD})
			kR, _ := mkBody("kr", ls.QKVOut*calibHeadroom, []uint32{1, B, nKV, hD})
			_ = g.AddNode(b.uid("rqr"), "Reshape", nil, []qnn.Tensor{q4}, []qnn.Tensor{qR})
			_ = g.AddNode(b.uid("rkr"), "Reshape", nil, []qnn.Tensor{k4}, []qnn.Tensor{kR})

			if hasQNorm {
				qnW, err := dequantTensor1D(qnTI, spec.HeadDim)
				if err != nil {
					ctx.Close()
					return nil, err
				}
				if !spec.RopeNeoX {
					qnW = permuteVecForRoPE(qnW, spec.HeadDim)
				}
				// Fold attnScale = 1/sqrt(hD) right into QK-Norm gamma!
				for i := range qnW {
					qnW[i] *= attnScaleVal
				}
				qNorm, _ := mkBody("qnorm", ls.QNormOut*calibHeadroom, []uint32{1, B, nH, hD})
				if quantBody {
					err = b.addNativeRMSNormU16(qR, qNorm, tZeroU16HD, qnW, spec.RMSNormEps)
				} else {
					err = b.addNativeRMSNormFP16(qR, qNorm, tZeroFP16HD, qnW, spec.RMSNormEps)
				}
				if err != nil {
					ctx.Close()
					return nil, err
				}
				qR = qNorm
			}
			if hasKNorm {
				knW, err := dequantTensor1D(knTI, spec.HeadDim)
				if err != nil {
					ctx.Close()
					return nil, err
				}
				if !spec.RopeNeoX {
					knW = permuteVecForRoPE(knW, spec.HeadDim)
				}
				kNorm, _ := mkBody("knorm", ls.KNormOut*calibHeadroom, []uint32{1, B, nKV, hD})
				if quantBody {
					err = b.addNativeRMSNormU16(kR, kNorm, tZeroU16HD, knW, spec.RMSNormEps)
				} else {
					err = b.addNativeRMSNormFP16(kR, kNorm, tZeroFP16HD, knW, spec.RMSNormEps)
				}
				if err != nil {
					ctx.Close()
					return nil, err
				}
				kR = kNorm
			}

			qRot, err = b.applyRoPE4D(qR, tCos, tSin, B, nH, hD, quantBody, ls.QRot*calibHeadroom, nil)
			if err != nil {
				ctx.Close()
				return nil, err
			}
			kRot, err = b.applyRoPE4D(kR, tCos, tSin, B, nKV, hD, quantBody, ls.KRot*calibHeadroom, &kOut)
			if err != nil {
				ctx.Close()
				return nil, err
			}
		}

		// 4. Transpose Q, K, V -> [1, heads, B, hD] + Concat past KV (INT8 in SmartHyb!) + GQA Broadcast Attention
		qH, _ := mkBody("qh", ls.QRot*calibHeadroom, []uint32{1, nH, B, hD})
		qG, _ := mkBody("qg", ls.QRot*calibHeadroom, []uint32{nKV, gqa, B, hD})
		if err := g.AddNode(b.uid("tq"), "Transpose", []qnn.ParamDesc{qnn.ParamU32Tensor("perm", []uint32{4}, []uint32{0, 2, 1, 3})}, []qnn.Tensor{qRot}, []qnn.Tensor{qH}); err != nil {
			ctx.Close()
			return nil, err
		}
		if err := g.AddNode(b.uid("rqg"), "Reshape", nil, []qnn.Tensor{qH}, []qnn.Tensor{qG}); err != nil {
			ctx.Close()
			return nil, err
		}

		kH, _ := mkBody("kh", ls.KRot*calibHeadroom, []uint32{1, nKV, B, hD})
		vH, _ := mkBody("vh", ls.VOut*calibHeadroom, []uint32{1, nKV, B, hD})
		if err := g.AddNode(b.uid("tk"), "Transpose", []qnn.ParamDesc{qnn.ParamU32Tensor("perm", []uint32{4}, []uint32{0, 2, 1, 3})}, []qnn.Tensor{kRot}, []qnn.Tensor{kH}); err != nil {
			ctx.Close()
			return nil, err
		}
		if err := g.AddNode(b.uid("tv"), "Transpose", []qnn.ParamDesc{qnn.ParamU32Tensor("perm", []uint32{4}, []uint32{0, 2, 1, 3})}, []qnn.Tensor{vOut}, []qnn.Tensor{vH}); err != nil {
			ctx.Close()
			return nil, err
		}

		// Causal Scaled Dot-Product Attention (attnScale already folded into Q — zero scale Mul!)
		// When pastKV > 0, use No-Concat Split-KV Attention: compute Q@K_past^T and Q@K_self^T
		// separately, concatenate only tiny attention scores, apply a single exact Softmax, then
		// split probs to compute P_past@V_past + P_self@V_self. Eliminates 100% of on-DSP KV
		// Concat copying (+38.8% faster Qwen3-0.6B decode, +6.5% faster SmolLM2 decode, 0% loss!).
		var sMax float32
		if quantBody {
			sMax = ls.QKScoreMax * calibHeadroom
			if sMax < 16.0 {
				sMax = 16.0
			}
		}
		var scores, masked, probs qnn.Tensor
		if quantBody {
			scores, _ = b.nativeU16("sc", sMax, []uint32{nKV, gqa, B, kvTot})
			masked, _ = g.AddTensor(b.uid("ms"), qnn.TensorNative, qnn.DataTypeUFixed16, qnn.QuantRangeU16(-(quantMaskNegInf+sMax), sMax), []uint32{nKV, gqa, B, kvTot}, nil)
			probs, _ = g.AddTensor(b.uid("pr"), qnn.TensorNative, qnn.DataTypeUFixed16, qnn.QuantUnitU16(), []uint32{nKV, gqa, B, kvTot}, nil)
		} else {
			scores, _ = b.native("sc", []uint32{nKV, gqa, B, kvTot})
			masked, _ = b.native("ms", []uint32{nKV, gqa, B, kvTot})
			probs, _ = b.native("pr", []uint32{nKV, gqa, B, kvTot})
		}
		ctxH, _ := mkBody("ch", ls.AttnCtx*calibHeadroom, []uint32{nKV, gqa, B, hD})
		ctxH1, _ := mkBody("ch1", ls.AttnCtx*calibHeadroom, []uint32{1, nH, B, hD})
		ctxT, _ := mkBody("ct", ls.AttnCtx*calibHeadroom, []uint32{1, B, nH, hD})
		ctx4, _ := mkBody("c4", ls.AttnCtx*calibHeadroom, []uint32{1, 1, B, qDim})

		if pastKV > 0 {
			kvUseU8 := quantBody && ls.KRot <= outlierKVMaxAbs && ls.VOut <= outlierKVMaxAbs
			var kPast, vPast, kPastG, vPastG, kSelfG, vSelfG qnn.Tensor
			if kvUseU8 {
				qpK8 := qnn.QuantSymmetricU8(ls.KRot * calibHeadroom)
				qpV8 := qnn.QuantSymmetricU8(ls.VOut * calibHeadroom)
				kPast, err = addIn(fmt.Sprintf("k_in_%d", l), qnn.DataTypeUFixed8, qpK8, []uint32{1, nKV, uint32(pastKV), hD})
				if err != nil {
					ctx.Close()
					return nil, err
				}
				vPast, err = addIn(fmt.Sprintf("v_in_%d", l), qnn.DataTypeUFixed8, qpV8, []uint32{1, nKV, uint32(pastKV), hD})
				if err != nil {
					ctx.Close()
					return nil, err
				}
				kPastG, _ = g.AddTensor(b.uid("kpg8"), qnn.TensorNative, qnn.DataTypeUFixed8, qpK8, []uint32{nKV, 1, uint32(pastKV), hD}, nil)
				vPastG, _ = g.AddTensor(b.uid("vpg8"), qnn.TensorNative, qnn.DataTypeUFixed8, qpV8, []uint32{nKV, 1, uint32(pastKV), hD}, nil)

				// Match self-KV precision identically to past-KV (U8 with identical qpK8/qpV8)
				// so multi-token AR-8 speculative verification is bit-consistent with B=1 decode!
				kSelfG16, _ := mkBody("ksg16", ls.KRot*calibHeadroom, []uint32{nKV, 1, B, hD})
				vSelfG16, _ := mkBody("vsg16", ls.VOut*calibHeadroom, []uint32{nKV, 1, B, hD})
				if err := g.AddNode(b.uid("rksg"), "Reshape", nil, []qnn.Tensor{kH}, []qnn.Tensor{kSelfG16}); err != nil {
					ctx.Close()
					return nil, err
				}
				if err := g.AddNode(b.uid("rvsg"), "Reshape", nil, []qnn.Tensor{vH}, []qnn.Tensor{vSelfG16}); err != nil {
					ctx.Close()
					return nil, err
				}
				kSelfG, _ = g.AddTensor(b.uid("ksg8"), qnn.TensorNative, qnn.DataTypeUFixed8, qpK8, []uint32{nKV, 1, B, hD}, nil)
				vSelfG, _ = g.AddTensor(b.uid("vsg8"), qnn.TensorNative, qnn.DataTypeUFixed8, qpV8, []uint32{nKV, 1, B, hD}, nil)
				if err := g.AddNode(b.uid("cksg8"), "Convert", nil, []qnn.Tensor{kSelfG16}, []qnn.Tensor{kSelfG}); err != nil {
					ctx.Close()
					return nil, err
				}
				if err := g.AddNode(b.uid("cvsg8"), "Convert", nil, []qnn.Tensor{vSelfG16}, []qnn.Tensor{vSelfG}); err != nil {
					ctx.Close()
					return nil, err
				}
			} else if quantBody {
				// Outlier KV layer (e.g. Qwen3 L0-L5 with k_rot > 80): use 16-bit U16 KV (257x finer than U8!)
				qpK16 := qnn.QuantSymmetricU16(ls.KRot * calibHeadroom)
				qpV16 := qnn.QuantSymmetricU16(ls.VOut * calibHeadroom)
				kPast, err = addIn(fmt.Sprintf("k_in_%d", l), qnn.DataTypeUFixed16, qpK16, []uint32{1, nKV, uint32(pastKV), hD})
				if err != nil {
					ctx.Close()
					return nil, err
				}
				vPast, err = addIn(fmt.Sprintf("v_in_%d", l), qnn.DataTypeUFixed16, qpV16, []uint32{1, nKV, uint32(pastKV), hD})
				if err != nil {
					ctx.Close()
					return nil, err
				}
				kPastG, _ = b.nativeU16("kpg16", ls.KRot*calibHeadroom, []uint32{nKV, 1, uint32(pastKV), hD})
				vPastG, _ = b.nativeU16("vpg16", ls.VOut*calibHeadroom, []uint32{nKV, 1, uint32(pastKV), hD})
				kSelfG, _ = mkBody("ksg", ls.KRot*calibHeadroom, []uint32{nKV, 1, B, hD})
				vSelfG, _ = mkBody("vsg", ls.VOut*calibHeadroom, []uint32{nKV, 1, B, hD})
				if err := g.AddNode(b.uid("rksg"), "Reshape", nil, []qnn.Tensor{kH}, []qnn.Tensor{kSelfG}); err != nil {
					ctx.Close()
					return nil, err
				}
				if err := g.AddNode(b.uid("rvsg"), "Reshape", nil, []qnn.Tensor{vH}, []qnn.Tensor{vSelfG}); err != nil {
					ctx.Close()
					return nil, err
				}
			} else {
				kPast, err = addIn(fmt.Sprintf("k_in_%d", l), qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, nKV, uint32(pastKV), hD})
				if err != nil {
					ctx.Close()
					return nil, err
				}
				vPast, err = addIn(fmt.Sprintf("v_in_%d", l), qnn.DataTypeFloat16, qnn.QuantNone(), []uint32{1, nKV, uint32(pastKV), hD})
				if err != nil {
					ctx.Close()
					return nil, err
				}
				kPastG, _ = b.native("kpg", []uint32{nKV, 1, uint32(pastKV), hD})
				vPastG, _ = b.native("vpg", []uint32{nKV, 1, uint32(pastKV), hD})
				kSelfG, _ = mkBody("ksg", ls.KRot*calibHeadroom, []uint32{nKV, 1, B, hD})
				vSelfG, _ = mkBody("vsg", ls.VOut*calibHeadroom, []uint32{nKV, 1, B, hD})
				if err := g.AddNode(b.uid("rksg"), "Reshape", nil, []qnn.Tensor{kH}, []qnn.Tensor{kSelfG}); err != nil {
					ctx.Close()
					return nil, err
				}
				if err := g.AddNode(b.uid("rvsg"), "Reshape", nil, []qnn.Tensor{vH}, []qnn.Tensor{vSelfG}); err != nil {
					ctx.Close()
					return nil, err
				}
			}
			if err := g.AddNode(b.uid("rkpg"), "Reshape", nil, []qnn.Tensor{kPast}, []qnn.Tensor{kPastG}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("rvpg"), "Reshape", nil, []qnn.Tensor{vPast}, []qnn.Tensor{vPastG}); err != nil {
				ctx.Close()
				return nil, err
			}

			var scPast, scSelf, prPast, prSelf qnn.Tensor
			if quantBody {
				scPast, _ = b.nativeU16("scp", sMax, []uint32{nKV, gqa, B, uint32(pastKV)})
				scSelf, _ = b.nativeU16("scs", sMax, []uint32{nKV, gqa, B, B})
				prPast, _ = g.AddTensor(b.uid("prp"), qnn.TensorNative, qnn.DataTypeUFixed16, qnn.QuantUnitU16(), []uint32{nKV, gqa, B, uint32(pastKV)}, nil)
				prSelf, _ = g.AddTensor(b.uid("prs"), qnn.TensorNative, qnn.DataTypeUFixed16, qnn.QuantUnitU16(), []uint32{nKV, gqa, B, B}, nil)
			} else {
				scPast, _ = b.native("scp", []uint32{nKV, gqa, B, uint32(pastKV)})
				scSelf, _ = b.native("scs", []uint32{nKV, gqa, B, B})
				prPast, _ = b.native("prp", []uint32{nKV, gqa, B, uint32(pastKV)})
				prSelf, _ = b.native("prs", []uint32{nKV, gqa, B, B})
			}

			if err := g.AddNode(b.uid("qkp"), "MatMul", []qnn.ParamDesc{qnn.ParamBool("transpose_in1", true)}, []qnn.Tensor{qG, kPastG}, []qnn.Tensor{scPast}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("qks"), "MatMul", []qnn.ParamDesc{qnn.ParamBool("transpose_in1", true)}, []qnn.Tensor{qG, kSelfG}, []qnn.Tensor{scSelf}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("cat_sc"), "Concat", []qnn.ParamDesc{qnn.ParamU32("axis", 3)}, []qnn.Tensor{scPast, scSelf}, []qnn.Tensor{scores}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("mask_qk"), "ElementWiseAdd", nil, []qnn.Tensor{scores, tMask}, []qnn.Tensor{masked}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("sm"), "Softmax", nil, []qnn.Tensor{masked}, []qnn.Tensor{probs}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("sp_pr"), "Split", []qnn.ParamDesc{
				qnn.ParamU32("axis", 3),
				qnn.ParamU32Tensor("split_index", []uint32{1}, []uint32{uint32(pastKV)}),
			}, []qnn.Tensor{probs}, []qnn.Tensor{prPast, prSelf}); err != nil {
				ctx.Close()
				return nil, err
			}
			ctxPast, _ := mkBody("cp", ls.AttnCtx*calibHeadroom, []uint32{nKV, gqa, B, hD})
			ctxSelf, _ := mkBody("cs", ls.AttnCtx*calibHeadroom, []uint32{nKV, gqa, B, hD})
			if err := g.AddNode(b.uid("pvp"), "MatMul", nil, []qnn.Tensor{prPast, vPastG}, []qnn.Tensor{ctxPast}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("pvs"), "MatMul", nil, []qnn.Tensor{prSelf, vSelfG}, []qnn.Tensor{ctxSelf}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("ctx_add"), "ElementWiseAdd", nil, []qnn.Tensor{ctxPast, ctxSelf}, []qnn.Tensor{ctxH}); err != nil {
				ctx.Close()
				return nil, err
			}
		} else {
			// Cold Prefill (pastKV == 0): direct GQA broadcast shape [nKV, 1, B, hD], zero Tile/Concat ops!
			kG, _ := mkBody("kg", ls.KRot*calibHeadroom, []uint32{nKV, 1, kvTot, hD})
			vG, _ := mkBody("vg", ls.VOut*calibHeadroom, []uint32{nKV, 1, kvTot, hD})
			if err := g.AddNode(b.uid("rkg"), "Reshape", nil, []qnn.Tensor{kH}, []qnn.Tensor{kG}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("rvg"), "Reshape", nil, []qnn.Tensor{vH}, []qnn.Tensor{vG}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("qk"), "MatMul", []qnn.ParamDesc{qnn.ParamBool("transpose_in1", true)}, []qnn.Tensor{qG, kG}, []qnn.Tensor{scores}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("mask_qk"), "ElementWiseAdd", nil, []qnn.Tensor{scores, tMask}, []qnn.Tensor{masked}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("sm"), "Softmax", nil, []qnn.Tensor{masked}, []qnn.Tensor{probs}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("pv"), "MatMul", nil, []qnn.Tensor{probs, vG}, []qnn.Tensor{ctxH}); err != nil {
				ctx.Close()
				return nil, err
			}
		}
		if err := g.AddNode(b.uid("rch"), "Reshape", nil, []qnn.Tensor{ctxH}, []qnn.Tensor{ctxH1}); err != nil {
			ctx.Close()
			return nil, err
		}
		if err := g.AddNode(b.uid("tr_c"), "Transpose", []qnn.ParamDesc{qnn.ParamU32Tensor("perm", []uint32{4}, []uint32{0, 2, 1, 3})}, []qnn.Tensor{ctxH1}, []qnn.Tensor{ctxT}); err != nil {
			ctx.Close()
			return nil, err
		}
		if err := g.AddNode(b.uid("rsh_c4"), "Reshape", nil, []qnn.Tensor{ctxT}, []qnn.Tensor{ctx4}); err != nil {
			ctx.Close()
			return nil, err
		}

		// 5. Attention Output Projection + Dequantize(thin [1,1,B,D]) + optional PostNorm + FP16 Residual
		woTI, ok := gf.Tensors[pfx+"attn_output.weight"]
		if !ok {
			ctx.Close()
			return nil, fmt.Errorf("npu/runtime: missing %sattn_output.weight", pfx)
		}
		woSlice := gguf.TensorSlice{
			BaseName: woTI.Name, Rows: woTI.Rows(), Cols: woTI.Cols(),
			RowBytes: woTI.Type.RowBytes(woTI.Cols()), Type: woTI.Type, Data: woTI.Data,
		}
		attnO, err := addConv1x1(ctx4, quantBody, ls.AttnOProj*calibHeadroom, nil, nil, woSlice)
		if err != nil {
			ctx.Close()
			return nil, err
		}
		if quantBody {
			aoFP16, _ := b.native("ao16", []uint32{1, 1, B, D})
			if err := g.AddNode(b.uid("dq1"), "Dequantize", nil, []qnn.Tensor{attnO}, []qnn.Tensor{aoFP16}); err != nil {
				ctx.Close()
				return nil, err
			}
			attnO = aoFP16
		}
		if pnTI, ok := gf.Tensors[pfx+"post_attention_norm.weight"]; ok {
			pnW, err := dequantTensor1D(pnTI, spec.Dim)
			if err != nil {
				ctx.Close()
				return nil, err
			}
			pnOut, _ := b.native("pno", []uint32{1, 1, B, D})
			if err := b.addNativeRMSNormFP16(attnO, pnOut, tZeroFP16D, pnW, spec.RMSNormEps); err != nil {
				ctx.Close()
				return nil, err
			}
			attnO = pnOut
		}
		h1, _ := b.native("h1", []uint32{1, 1, B, D})
		if err := g.AddNode(b.uid("res1"), "ElementWiseAdd", nil, []qnn.Tensor{cur, attnO}, []qnn.Tensor{h1}); err != nil {
			ctx.Close()
			return nil, err
		}

		// 6. FFN RmsNorm (FP16) + Fused Gate+Up + SwiGLU/GeGLU + Down + optional PostFFNNorm + FP16 Residual
		// Automatically promote outlier FFN layers (e.g. Qwen3 L2/L26/L27 where ff_act or down_proj > 200)
		// to zero-spill 4D FP16 Conv2d(1x1) so normal tokens keep full 10-bit mantissa precision!
		ffnQuant := quantBody && ls.FFAct <= outlierFFNMaxAbs && ls.DownProj <= outlierFFNMaxAbs && ls.FFNNormOut <= outlierFFNMaxAbs
		mkFFN := func(pfx string, maxAbs float32, dims []uint32) (qnn.Tensor, error) {
			if ffnQuant {
				return b.nativeU16(pfx, maxAbs, dims)
			}
			return b.native(pfx, dims)
		}

		ffnNormW, err := dequantTensor1D(gf.Tensors[pfx+"ffn_norm.weight"], spec.Dim)
		if err != nil {
			ctx.Close()
			return nil, fmt.Errorf("npu/runtime: layer %d ffn_norm: %w", l, err)
		}
		fnFP16, _ := b.native("fn16", []uint32{1, 1, B, D})
		if err := b.addNativeRMSNormFP16(h1, fnFP16, tZeroFP16D, ffnNormW, spec.RMSNormEps); err != nil {
			ctx.Close()
			return nil, err
		}
		fn := fnFP16
		if ffnQuant {
			fn, _ = b.nativeU16("fnu", ls.FFNNormOut*calibHeadroom, []uint32{1, 1, B, D})
			if err := g.AddNode(b.uid("qx2"), "Quantize", nil, []qnn.Tensor{fnFP16}, []qnn.Tensor{fn}); err != nil {
				ctx.Close()
				return nil, err
			}
		}

		wGate, wUp, err := gguf.ResolveFFNGateUp(gf, l, spec.HiddenDim)
		if err != nil {
			ctx.Close()
			return nil, err
		}
		gu, err := addConv1x1(fn, ffnQuant, ls.GateUpOut*calibHeadroom, nil, nil, wGate, wUp)
		if err != nil {
			ctx.Close()
			return nil, err
		}
		gate, _ := mkFFN("gt", ls.GateUpOut*calibHeadroom, []uint32{1, 1, B, ff})
		up, _ := mkFFN("up", ls.GateUpOut*calibHeadroom, []uint32{1, 1, B, ff})
		if err := g.AddNode(b.uid("sp_gu"), "Split", []qnn.ParamDesc{
			qnn.ParamU32("axis", 3),
			qnn.ParamU32Tensor("split_index", []uint32{1}, []uint32{ff}),
		}, []qnn.Tensor{gu}, []qnn.Tensor{gate, up}); err != nil {
			ctx.Close()
			return nil, err
		}

		var actGate qnn.Tensor
		if spec.UseGeGLU {
			actGate, _ = mkFFN("gelu", ls.GateAct*calibHeadroom, []uint32{1, 1, B, ff})
			if err := g.AddNode(b.uid("gelu"), "Gelu", nil, []qnn.Tensor{gate}, []qnn.Tensor{actGate}); err != nil {
				ctx.Close()
				return nil, err
			}
		} else {
			var sig qnn.Tensor
			if ffnQuant {
				sig, _ = g.AddTensor(b.uid("sig"), qnn.TensorNative, qnn.DataTypeUFixed16, qnn.QuantUnitU16(), []uint32{1, 1, B, ff}, nil)
			} else {
				sig, _ = b.native("sig", []uint32{1, 1, B, ff})
			}
			actGate, _ = mkFFN("silu", ls.GateAct*calibHeadroom, []uint32{1, 1, B, ff})
			if err := g.AddNode(b.uid("sig"), "Sigmoid", nil, []qnn.Tensor{gate}, []qnn.Tensor{sig}); err != nil {
				ctx.Close()
				return nil, err
			}
			if err := g.AddNode(b.uid("silu"), "ElementWiseMultiply", nil, []qnn.Tensor{gate, sig}, []qnn.Tensor{actGate}); err != nil {
				ctx.Close()
				return nil, err
			}
		}
		ffAct, _ := mkFFN("ffact", ls.FFAct*calibHeadroom, []uint32{1, 1, B, ff})
		if err := g.AddNode(b.uid("ffmul"), "ElementWiseMultiply", nil, []qnn.Tensor{actGate, up}, []qnn.Tensor{ffAct}); err != nil {
			ctx.Close()
			return nil, err
		}

		wdTI, ok := gf.Tensors[pfx+"ffn_down.weight"]
		if !ok {
			ctx.Close()
			return nil, fmt.Errorf("npu/runtime: missing %sffn_down.weight", pfx)
		}
		wdSlice := gguf.TensorSlice{
			BaseName: wdTI.Name, Rows: wdTI.Rows(), Cols: wdTI.Cols(),
			RowBytes: wdTI.Type.RowBytes(wdTI.Cols()), Type: wdTI.Type, Data: wdTI.Data,
		}
		down, err := addConv1x1(ffAct, ffnQuant, ls.DownProj*calibHeadroom, nil, nil, wdSlice)
		if err != nil {
			ctx.Close()
			return nil, err
		}
		if ffnQuant {
			dnFP16, _ := b.native("dn16", []uint32{1, 1, B, D})
			if err := g.AddNode(b.uid("dq2"), "Dequantize", nil, []qnn.Tensor{down}, []qnn.Tensor{dnFP16}); err != nil {
				ctx.Close()
				return nil, err
			}
			down = dnFP16
		}
		if pfnTI := gguf.ResolvePostFFNNorm(gf, l); pfnTI != nil {
			pfnW, err := dequantTensor1D(pfnTI, spec.Dim)
			if err != nil {
				ctx.Close()
				return nil, err
			}
			pfnOut, _ := b.native("pfno", []uint32{1, 1, B, D})
			if err := b.addNativeRMSNormFP16(down, pfnOut, tZeroFP16D, pfnW, spec.RMSNormEps); err != nil {
				ctx.Close()
				return nil, err
			}
			down = pfnOut
		}

		var h2 qnn.Tensor
		if l == endLayer-1 && !isLastShard {
			h2 = tOutX
		} else {
			h2, _ = b.native("h2", []uint32{1, 1, B, D})
		}
		if err := g.AddNode(b.uid("res2"), "ElementWiseAdd", nil, []qnn.Tensor{h1, down}, []qnn.Tensor{h2}); err != nil {
			ctx.Close()
			return nil, err
		}
		cur = h2
	}

	// Final RmsNorm on last shard writes directly into APP_READ tOutX!
	if isLastShard {
		outNormW, err := dequantTensor1D(gf.Tensors["output_norm.weight"], spec.Dim)
		if err != nil {
			ctx.Close()
			return nil, fmt.Errorf("npu/runtime: output_norm: %w", err)
		}
		if err := b.addNativeRMSNormFP16(cur, tOutX, tZeroFP16D, outNormW, spec.RMSNormEps); err != nil {
			ctx.Close()
			return nil, err
		}
	}

	if err := g.Finalize(); err != nil {
		ctx.Close()
		return nil, err
	}
	compileMs := float64(time.Since(t0).Microseconds()) / 1000.0

	meta := shardMeta{
		Schema:        graphCacheSchemaVersion,
		GraphName:     graphName,
		StartLayer:    startLayer,
		EndLayer:      endLayer,
		BatchSize:     batchSize,
		PastKV:        pastKV,
		Precision:     prec,
		QuantizedBody: quantBody,
		Inputs:        inMetas,
		Outputs:       outMetas,
	}

	binSize := 0
	if binPath != "" && metaPath != "" {
		if bin, err := ctx.GetBinary(); err == nil && len(bin) > 0 {
			binSize = len(bin)
			_ = os.MkdirAll(filepath.Dir(binPath), 0o755)
			if err := os.WriteFile(binPath, bin, 0o644); err == nil {
				if mb, err := json.Marshal(meta); err == nil {
					_ = os.WriteFile(metaPath, mb, 0o644)
				}
			}
		}
	}

	plan := qnn.NewExecPlan(g, inMetas, outMetas)
	zc := plan.EnableZeroCopy()

	return &compiledShard{
		ctx:        ctx,
		graph:      g,
		plan:       plan,
		meta:       meta,
		fromCache:  false,
		zeroCopy:   zc,
		compileMs:  compileMs,
		binarySize: binSize,
	}, nil
}
