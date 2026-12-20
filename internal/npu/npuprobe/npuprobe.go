// Package npuprobe empirically discovers the hardware shape, memory bandwidth,
// compute roofline, FastRPC dispatch floor, and optimal HMX operator form
// (MatMul vs Conv2d 1x1, FP16 vs A16W8 vs A8W8 vs A8W4) of the active Qualcomm
// Hexagon NPU via live QNN HTP microbenchmarks.
package npuprobe

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
	"time"

	"github.com/cdlus/infer/internal/npu/qnn"
)

// NPUProfile captures the empirically discovered hardware shape of the Qualcomm Hexagon NPU.
type NPUProfile struct {
	Platform   qnn.PlatformInfo `json:"platform"`
	PowerMode  qnn.PowerMode    `json:"power_mode"`

	// Empirical latency & memory bandwidth shape
	FastRPCFloorUs float64 `json:"fastrpc_floor_us"`
	DecodeFP16GBs  float64 `json:"decode_fp16_gbs"`
	DecodeW8GBs    float64 `json:"decode_w8_gbs"`
	DecodeW4GBs    float64 `json:"decode_w4_gbs"`
	DecodeFP16Ms   float64 `json:"decode_fp16_ms"`
	DecodeW8Ms     float64 `json:"decode_w8_ms"`
	DecodeW4Ms     float64 `json:"decode_w4_ms"`

	// Empirical compute roofline (dense pseudorandom weights, 8-layer fused chains)
	PeakFP16TOPS        float64 `json:"peak_fp16_tops"`
	PeakA16W8MatMulTOPS float64 `json:"peak_a16w8_matmul_tops"`
	PeakA16W8ConvTOPS   float64 `json:"peak_a16w8_conv_tops"`
	PeakA8W8ConvTOPS    float64 `json:"peak_a8w8_conv_tops"`
	PeakA8W4ConvTOPS    float64 `json:"peak_a8w4_conv_tops"`
	PrefillFP16GBs      float64 `json:"prefill_fp16_gbs"`
	RooflineRidgeFLOPB  float64 `json:"roofline_ridge_flop_per_byte"`

	// Empirical co-design decisions derived directly from the measurements above
	UseConv1x1ForQuant   bool   `json:"use_conv1x1_for_quant"`
	BestPrefillPrecision string `json:"best_prefill_precision"` // "fp16" or "w8"
	BestDecodePrecision  string `json:"best_decode_precision"`  // "w8" or "fp16"
	ProbeTimeMs          int64  `json:"probe_time_ms"`
}

// Summary formats a concise diagnostic summary matching hwprobe and gpuprobe style.
func (p *NPUProfile) Summary() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "NPU Hardware Profile (Empirical Qualcomm QNN HTP Live Probe):\n")
	fmt.Fprintf(&sb, "  Device        : %s (%s, Build=%s, Power=%s)\n",
		p.Platform.ArchString(), p.Platform.ProviderName, p.Platform.BuildID, p.PowerMode)
	fmt.Fprintf(&sb, "  On-Chip HTP   : VTCM=%d MiB, Cores=%d, SignedPD=%v, DLBC=%v, FastRPC Floor=%.0f us\n",
		p.Platform.VTCMSizeMB, p.Platform.NumCores, p.Platform.SignedPD, p.Platform.DLBC, p.FastRPCFloorUs)
	fmt.Fprintf(&sb, "  Decode BW M=1 : FP16=%.1f GB/s (%.2f ms) | A16W8=%.1f GB/s (%.2f ms) | A16W4=%.1f GB/s (%.2f ms)\n",
		p.DecodeFP16GBs, p.DecodeFP16Ms, p.DecodeW8GBs, p.DecodeW8Ms, p.DecodeW4GBs, p.DecodeW4Ms)
	fmt.Fprintf(&sb, "  Compute M=128 : FP16=%.2f TFLOPS | A16W8 MatMul=%.2f vs Conv1x1=%.2f TOPS | A8W8=%.2f TOPS | A8W4=%.2f TOPS\n",
		p.PeakFP16TOPS, p.PeakA16W8MatMulTOPS, p.PeakA16W8ConvTOPS, p.PeakA8W8ConvTOPS, p.PeakA8W4ConvTOPS)
	convGain := 1.0
	if p.PeakA16W8MatMulTOPS > 0 {
		convGain = p.PeakA16W8ConvTOPS / p.PeakA16W8MatMulTOPS
	}
	fmt.Fprintf(&sb, "  Co-Design Pick: QuantLinear=Conv1x1(%v, %.2fx vs MatMul) | Prefill=%s | Decode=%s | Ridge=%.1f FLOP/B\n",
		p.UseConv1x1ForQuant, convGain, strings.ToUpper(p.BestPrefillPrecision), strings.ToUpper(p.BestDecodePrecision), p.RooflineRidgeFLOPB)
	return sb.String()
}

// SaveJSON writes the NPUProfile to disk for instant cached startup.
func (p *NPUProfile) SaveJSON(path string) error {
	b, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// LoadJSON reads a previously cached NPUProfile from disk.
func LoadJSON(path string) (*NPUProfile, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var p NPUProfile
	if err := json.Unmarshal(b, &p); err != nil {
		return nil, err
	}
	if p.Platform.VTCMSizeMB == 0 || p.PeakFP16TOPS <= 0 {
		return nil, fmt.Errorf("npuprobe: invalid cached profile")
	}
	return &p, nil
}

// Options tunes probe thoroughness.
type Options struct {
	Quick bool // Fewer iterations & smaller chain for sub-second probing
}

// Probe runs live QNN HTP microbenchmarks on the active Hexagon NPU session to
// empirically characterize its memory bandwidth, compute roofline, and best op lowering.
func Probe(sess *qnn.Session, opts Options) (*NPUProfile, error) {
	tStart := time.Now()
	p := &NPUProfile{
		Platform:             sess.PlatformInfo(),
		PowerMode:            sess.PowerMode(),
		UseConv1x1ForQuant:   true,
		BestPrefillPrecision: "fp16",
		BestDecodePrecision:  "w8",
	}

	iters := 12
	layers := 8
	if opts.Quick {
		iters = 6
		layers = 4
	}

	// 1. FastRPC IPC dispatch floor (tiny 16x16 FP16 MatMul)
	if ms, _, _, err := benchDenseChain(sess, 16, 16, 16, "fp16", false, 1, iters); err == nil {
		p.FastRPCFloorUs = ms * 1000.0
	}

	// 2. M=1 streaming decode weight bandwidth (1024x3072 dense chain)
	if ms, _, gbs, err := benchDenseChain(sess, 1, 1024, 3072, "fp16", false, layers, iters); err == nil {
		p.DecodeFP16Ms = ms
		p.DecodeFP16GBs = gbs
	}
	if ms, _, gbs, err := benchDenseChain(sess, 1, 1024, 3072, "a16w8", true, layers, iters); err == nil {
		p.DecodeW8Ms = ms
		p.DecodeW8GBs = gbs
	}
	if ms, _, gbs, err := benchDenseChain(sess, 1, 1024, 3072, "a16w4", true, layers, iters); err == nil {
		p.DecodeW4Ms = ms
		p.DecodeW4GBs = gbs
	}

	// 3. M=128 prefill compute roofline (FP16 vs A16W8 MatMul vs A16W8 Conv1x1 vs A8W8 vs A8W4)
	if _, tops, gbs, err := benchDenseChain(sess, 128, 1024, 3072, "fp16", false, layers, iters); err == nil {
		p.PeakFP16TOPS = tops
		p.PrefillFP16GBs = gbs
	}
	if _, tops, _, err := benchDenseChain(sess, 128, 1024, 3072, "a16w8", false, layers, iters); err == nil {
		p.PeakA16W8MatMulTOPS = tops
	}
	if _, tops, _, err := benchDenseChain(sess, 128, 1024, 3072, "a16w8", true, layers, iters); err == nil {
		p.PeakA16W8ConvTOPS = tops
	}
	if !opts.Quick {
		if _, tops, _, err := benchDenseChain(sess, 128, 1024, 3072, "a8w8", true, layers, iters); err == nil {
			p.PeakA8W8ConvTOPS = tops
		}
		if _, tops, _, err := benchDenseChain(sess, 128, 1024, 3072, "a8w4", true, layers, iters); err == nil {
			p.PeakA8W4ConvTOPS = tops
		}
	}

	// 4. Derive co-design rules empirically
	p.UseConv1x1ForQuant = p.PeakA16W8ConvTOPS >= p.PeakA16W8MatMulTOPS*1.10
	bwPeak := p.PrefillFP16GBs
	if p.DecodeFP16GBs > bwPeak {
		bwPeak = p.DecodeFP16GBs
	}
	if bwPeak > 0 && p.PeakFP16TOPS > 0 {
		p.RooflineRidgeFLOPB = (p.PeakFP16TOPS * 1000.0) / bwPeak
	}
	if p.DecodeW8Ms > 0 && p.DecodeFP16Ms > 0 && p.DecodeW8Ms < p.DecodeFP16Ms*0.95 {
		p.BestDecodePrecision = "w8"
	} else {
		p.BestDecodePrecision = "fp16"
	}
	// SmartHyb A16W8 4D Conv2d(1x1) delivers ~1.5x faster zero-spill prefill than FP16 whenever
	// A16W8 Conv1x1 is hardware-accelerated on Hexagon HTP (either exceeding FP16 TOPS directly
	// or winning both Conv1x1-vs-MatMul and decode weight bandwidth).
	if p.PeakA16W8ConvTOPS > p.PeakFP16TOPS || (p.UseConv1x1ForQuant && p.BestDecodePrecision == "w8") {
		p.BestPrefillPrecision = "w8"
	} else {
		p.BestPrefillPrecision = "fp16"
	}
	p.ProbeTimeMs = time.Since(tStart).Milliseconds()
	return p, nil
}

func f32ToF16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func fillRandomFP16(buf []byte, seed uint32) {
	s := seed
	for i := 0; i+1 < len(buf); i += 2 {
		s = s*1664525 + 1013904223
		f := (float32(int32(s>>16)-32768) / 32768.0) * 0.05
		binary.LittleEndian.PutUint16(buf[i:], f32ToF16(f))
	}
}

func fillRandomI8(buf []byte, seed uint32, mask int8) {
	s := seed
	for i := range buf {
		s = s*1664525 + 1013904223
		v := int8((s>>24)&0xFF) & mask
		if v == 0 {
			v = 1
		}
		buf[i] = byte(v)
	}
}

func benchDenseChain(sess *qnn.Session, M, K, N uint32, mode string, useConv1x1 bool, layers, iters int) (avgMs, tops, effGBs float64, err error) {
	ctx, err := sess.NewContext()
	if err != nil {
		return 0, 0, 0, err
	}
	defer ctx.Close()

	prec := qnn.PrecisionFloat32
	if mode == "fp16" {
		prec = qnn.PrecisionFloat16
	}
	g, err := ctx.NewGraph("probe", qnn.GraphConfig{
		Precision: prec,
		OptLevel:  2.0,
	})
	if err != nil {
		return 0, 0, 0, err
	}

	var actDT, wDT uint32
	var actQP qnn.QuantParams
	switch mode {
	case "fp16":
		actDT, wDT, actQP = qnn.DataTypeFloat16, qnn.DataTypeFloat16, qnn.QuantNone()
	case "a16w8", "a16w4":
		actDT, wDT, actQP = qnn.DataTypeUFixed16, qnn.DataTypeSFixed8, qnn.QuantSymmetricU16(32.0)
	case "a8w8", "a8w4":
		actDT, wDT, actQP = qnn.DataTypeUFixed8, qnn.DataTypeSFixed8, qnn.QuantSymmetricU8(4.0)
	default:
		return 0, 0, 0, fmt.Errorf("unknown probe mode %q", mode)
	}

	inDims := []uint32{M, K}
	if useConv1x1 {
		inDims = []uint32{1, 1, M, K}
	}
	tIn, err := g.AddTensor("in", qnn.TensorAppWrite, actDT, actQP, inDims, nil)
	if err != nil {
		return 0, 0, 0, err
	}

	curT := tIn
	curK := K
	var tOut qnn.Tensor
	var totalFlops, totalWBytes float64

	for l := 0; l < layers; l++ {
		nextN := N
		if curK == N {
			nextN = K
		}
		var dW, dY []uint32
		var axis int32
		if useConv1x1 {
			dW = []uint32{1, 1, curK, nextN}
			dY = []uint32{1, 1, M, nextN}
			axis = 3
		} else {
			dW = []uint32{curK, nextN}
			dY = []uint32{M, nextN}
			axis = 1
		}

		var wBuf []byte
		var wQP qnn.QuantParams
		switch mode {
		case "fp16":
			wBuf = make([]byte, curK*nextN*2)
			fillRandomFP16(wBuf, uint32(777+l*997))
			wQP = qnn.QuantNone()
			totalWBytes += float64(len(wBuf))
		case "a16w8", "a8w8":
			wBuf = make([]byte, curK*nextN)
			fillRandomI8(wBuf, uint32(777+l*997), 0x7F)
			sc := make([]float32, nextN)
			for i := range sc {
				sc[i] = 1.0 / 127.0
			}
			wQP = qnn.QuantAxisS8(axis, sc)
			totalWBytes += float64(len(wBuf))
		case "a16w4", "a8w4":
			wBuf = make([]byte, curK*nextN)
			fillRandomI8(wBuf, uint32(777+l*997), 0x07)
			sc := make([]float32, nextN)
			for i := range sc {
				sc[i] = 1.0 / 7.0
			}
			wQP = qnn.QuantAxisBw4(axis, sc)
			totalWBytes += float64(curK*nextN) * 0.5
		}

		tW, err := g.AddTensor(fmt.Sprintf("w_%d", l), qnn.TensorStatic, wDT, wQP, dW, wBuf)
		if err != nil {
			return 0, 0, 0, err
		}
		yType := qnn.TensorNative
		if l == layers-1 {
			yType = qnn.TensorAppRead
		}
		tY, err := g.AddTensor(fmt.Sprintf("y_%d", l), yType, actDT, actQP, dY, nil)
		if err != nil {
			return 0, 0, 0, err
		}
		if useConv1x1 {
			err = g.AddNode(fmt.Sprintf("c_%d", l), "Conv2d", []qnn.ParamDesc{
				qnn.ParamU32Tensor("stride", []uint32{2}, []uint32{1, 1}),
				qnn.ParamU32Tensor("pad_amount", []uint32{2, 2}, []uint32{0, 0, 0, 0}),
			}, []qnn.Tensor{curT, tW}, []qnn.Tensor{tY})
		} else {
			err = g.AddNode(fmt.Sprintf("m_%d", l), "MatMul", nil, []qnn.Tensor{curT, tW}, []qnn.Tensor{tY})
		}
		if err != nil {
			return 0, 0, 0, err
		}
		totalFlops += 2.0 * float64(M) * float64(curK) * float64(nextN)
		curT = tY
		curK = nextN
		tOut = tY
	}

	if err := g.Finalize(); err != nil {
		return 0, 0, 0, err
	}

	plan := qnn.NewExecPlan(g, []qnn.TensorMeta{tIn.Meta()}, []qnn.TensorMeta{tOut.Meta()})
	if mode == "fp16" {
		fillRandomFP16(plan.InputBuf(0), 12345)
	} else {
		buf := plan.InputBuf(0)
		for i := range buf {
			buf[i] = byte((i*37 + 11) & 0xFF)
		}
	}

	// Warmup clocks cleanly so DCVS ramps before timing
	for i := 0; i < 4; i++ {
		if err := plan.Run(); err != nil {
			return 0, 0, 0, err
		}
	}
	// Timed
	t0 := time.Now()
	for i := 0; i < iters; i++ {
		if err := plan.Run(); err != nil {
			return 0, 0, 0, err
		}
	}
	avgSec := time.Since(t0).Seconds() / float64(iters)
	return avgSec * 1000.0, (totalFlops / avgSec) / 1e12, (totalWBytes / avgSec) / 1e9, nil
}
