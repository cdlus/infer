// Package qnn implements a 100% pure-Go (CGO_ENABLED=0) driver for the Qualcomm
// AI Engine Direct (QNN) HTP backend, targeting Qualcomm Hexagon NPUs (e.g.,
// Snapdragon X Elite Hexagon v73, 45 TOPS, 8 MiB VTCM).
//
// On Windows, QnnHtp.dll is loaded dynamically via syscall.NewLazyDLL with zero
// CGO and zero external dependencies. On non-Windows platforms, clean stubs
// allow cross-compilation and graceful fallback.
package qnn

import "fmt"

// PowerMode controls Hexagon HTP DCVS voltage corners and FastRPC polling.
type PowerMode string

const (
	// PowerBurst locks HTP to TURBO/MAX voltage corners with 9999us RPC polling
	// for minimum latency and maximum throughput.
	PowerBurst PowerMode = "burst"
	// PowerBalanced uses adaptive DCVS around NOMINAL voltage corner.
	PowerBalanced PowerMode = "balanced"
	// PowerSaver targets SVS/SVS2 low-voltage corners with zero RPC spin-polling
	// for maximum performance-per-watt battery efficiency.
	PowerSaver PowerMode = "saver"
)

// ParsePowerMode normalizes a CLI power mode string.
func ParsePowerMode(s string) (PowerMode, error) {
	switch s {
	case "", "burst", "turbo", "performance", "perf":
		return PowerBurst, nil
	case "balanced", "nom", "nominal", "default":
		return PowerBalanced, nil
	case "saver", "power_saver", "powersaver", "low", "eco", "svs":
		return PowerSaver, nil
	default:
		return "", fmt.Errorf("qnn: invalid power mode %q (expected burst, balanced, or saver)", s)
	}
}

// QNN core data types (Qnn_DataType_t from QnnTypes.h).
const (
	DataTypeInt8     uint32 = 0x0008
	DataTypeInt16    uint32 = 0x0016
	DataTypeInt32    uint32 = 0x0032
	DataTypeUint8    uint32 = 0x0108
	DataTypeUint16   uint32 = 0x0116
	DataTypeUint32   uint32 = 0x0132
	DataTypeFloat16  uint32 = 0x0216
	DataTypeBFloat16 uint32 = 0x0226
	DataTypeFloat32  uint32 = 0x0232
	DataTypeSFixed4  uint32 = 0x0304
	DataTypeSFixed8  uint32 = 0x0308
	DataTypeSFixed16 uint32 = 0x0316
	DataTypeUFixed8  uint32 = 0x0408
	DataTypeUFixed16 uint32 = 0x0416
	DataTypeBool8    uint32 = 0x0508
)

// QNN tensor types (Qnn_TensorType_t).
const (
	TensorAppWrite  uint32 = 0
	TensorAppRead   uint32 = 1
	TensorAppRW     uint32 = 2
	TensorNative    uint32 = 3
	TensorStatic    uint32 = 4
	TensorNull      uint32 = 5
	TensorUndefined uint32 = 0x7FFFFFFF
)

// QNN quantization definitions & encodings.
const (
	DefImplGenerated uint32 = 0
	DefDefined       uint32 = 1
	DefUndefined     uint32 = 0x7FFFFFFF

	QuantScaleOffset       uint32 = 0
	QuantAxisScaleOffset   uint32 = 1
	QuantBwScaleOffset     uint32 = 2
	QuantBwAxisScaleOffset uint32 = 3
	QuantUndefined         uint32 = 0x7FFFFFFF
)

// QNN HTP graph precision modes.
const (
	PrecisionFloat32 uint32 = 0
	PrecisionFloat16 uint32 = 1
)

// ElementSize returns the byte width of a QNN tensor element type.
func ElementSize(dt uint32) uint32 {
	switch dt {
	case DataTypeInt8, DataTypeUint8, DataTypeSFixed8, DataTypeUFixed8, DataTypeBool8:
		return 1
	case DataTypeInt16, DataTypeUint16, DataTypeFloat16, DataTypeBFloat16, DataTypeSFixed16, DataTypeUFixed16:
		return 2
	case DataTypeInt32, DataTypeUint32, DataTypeFloat32:
		return 4
	default:
		return 1
	}
}

// PlatformInfo describes the discovered Qualcomm Hexagon NPU hardware.
type PlatformInfo struct {
	ProviderName string `json:"provider_name"`
	BuildID      string `json:"build_id"`
	DLLPath      string `json:"dll_path"`
	CoreAPI      string `json:"core_api"`
	BackendAPI   string `json:"backend_api"`
	VTCMSizeMB   uint64 `json:"vtcm_size_mb"`
	SoCModel     uint32 `json:"soc_model"`
	SignedPD     bool   `json:"signed_pd"`
	DLBC         bool   `json:"dlbc"`
	HexagonArch  uint32 `json:"hexagon_arch"` // e.g., 73 for Hexagon v73
	NumCores     uint32 `json:"num_cores"`
}

// ArchString returns e.g. "Hexagon v73".
func (p PlatformInfo) ArchString() string {
	if p.HexagonArch > 0 {
		return fmt.Sprintf("Hexagon v%d", p.HexagonArch)
	}
	return "Hexagon HTP"
}

// ScaleOffset matches Qnn_ScaleOffset_t: float_val = (q + Offset) * Scale.
type ScaleOffset struct {
	Scale  float32
	Offset int32
}

// QuantParams describes tensor quantization metadata for QNN tensor creation.
type QuantParams struct {
	Encoding    uint32        // QuantUndefined, QuantScaleOffset, QuantAxisScaleOffset, QuantBwAxisScaleOffset
	Scale       float32       // For QuantScaleOffset
	Offset      int32         // For QuantScaleOffset
	Axis        int32         // For per-axis encodings
	Bitwidth    uint32        // For QuantBwAxisScaleOffset (e.g., 4)
	AxisScales  []ScaleOffset // For QuantAxisScaleOffset
	BwScales    []float32     // For QuantBwAxisScaleOffset
	BwOffsets   []int32       // Optional for QuantBwAxisScaleOffset (nil = symmetric 0)
}

// QuantNone returns undefined quantization (for FP16/FP32/UINT32 tensors).
func QuantNone() QuantParams { return QuantParams{Encoding: QuantUndefined} }

// QuantSymmetricU16 creates a symmetric UFIXED_POINT_16 quantization covering [-maxAbs, +maxAbs].
func QuantSymmetricU16(maxAbs float32) QuantParams {
	if maxAbs <= 0 {
		maxAbs = 1.0
	}
	return QuantParams{
		Encoding: QuantScaleOffset,
		Scale:    (2.0 * maxAbs) / 65535.0,
		Offset:   -32768,
	}
}

// QuantSymmetricU8 creates a symmetric UFIXED_POINT_8 quantization covering [-maxAbs, +maxAbs].
func QuantSymmetricU8(maxAbs float32) QuantParams {
	if maxAbs <= 0 {
		maxAbs = 1.0
	}
	return QuantParams{
		Encoding: QuantScaleOffset,
		Scale:    (2.0 * maxAbs) / 255.0,
		Offset:   -128,
	}
}

// QuantRangeU16 creates an asymmetric UFIXED_POINT_16 quantization covering [minVal, maxVal].
// Guarantees exact representation of 0.0 when minVal <= 0 <= maxVal by snapping offset to integer.
func QuantRangeU16(minVal, maxVal float32) QuantParams {
	if maxVal <= minVal {
		maxVal = minVal + 1.0
	}
	scale := (maxVal - minVal) / 65535.0
	offset := int32(0)
	if minVal < 0 && maxVal > 0 {
		// Choose integer offset so that q_zero = -offset maps exactly to 0.0
		qZero := int32((-minVal / scale) + 0.5)
		if qZero < 0 {
			qZero = 0
		} else if qZero > 65535 {
			qZero = 65535
		}
		offset = -qZero
	} else if maxVal <= 0 {
		// Range [-abs, 0]: q=65535 maps to 0.0 exactly
		scale = -minVal / 65535.0
		if scale < 1e-9 {
			scale = 1e-9
		}
		offset = -65535
	} else {
		// Range [0, maxVal]: q=0 maps to 0.0 exactly
		scale = maxVal / 65535.0
		if scale < 1e-9 {
			scale = 1e-9
		}
		offset = 0
	}
	return QuantParams{
		Encoding: QuantScaleOffset,
		Scale:    scale,
		Offset:   offset,
	}
}

// QuantUnitU16 creates a [0, 1] UFIXED_POINT_16 quantization (exact for Softmax/Sigmoid outputs).
func QuantUnitU16() QuantParams {
	return QuantParams{
		Encoding: QuantScaleOffset,
		Scale:    1.0 / 65535.0,
		Offset:   0,
	}
}

// QuantAxisS8 creates per-axis symmetric SFIXED_POINT_8 quantization.
func QuantAxisS8(axis int32, scales []float32) QuantParams {
	so := make([]ScaleOffset, len(scales))
	for i, s := range scales {
		if s <= 0 {
			s = 1e-7
		}
		so[i] = ScaleOffset{Scale: s, Offset: 0}
	}
	return QuantParams{
		Encoding:   QuantAxisScaleOffset,
		Axis:       axis,
		AxisScales: so,
	}
}

// QuantAxisBw4 creates per-axis symmetric 4-bit quantization stored in SFIXED_POINT_8 container.
func QuantAxisBw4(axis int32, scales []float32) QuantParams {
	sc := make([]float32, len(scales))
	for i, s := range scales {
		if s <= 0 {
			s = 1e-7
		}
		sc[i] = s
	}
	return QuantParams{
		Encoding: QuantBwAxisScaleOffset,
		Axis:     axis,
		Bitwidth: 4,
		BwScales: sc,
	}
}

// GraphConfig configures HTP compilation of a QNN graph.
type GraphConfig struct {
	Precision         uint32  // PrecisionFloat16 or PrecisionFloat32
	VTCMSizeMB        uint32  // 0 = max available (e.g., 8 MiB on v73)
	OptLevel          float32 // 1.0 (fast compile), 2.0 (balanced), 3.0 (max runtime speed)
	EnableDLBC        bool    // Enable Deep Learning Bandwidth Compression (opt=4)
	NumHVXThreads     uint32  // Optional HVX thread count (cfg=6; 0 = backend default)
	WeightsPacking    bool    // Enable HTP weights packing optimization (cfg=12)
	AssumeSameQuant   bool    // Assume identical quant params across compatible ops (cfg=13)
	ShareIOBuffer     bool    // Allow sharing internal I/O buffers (cfg=14)
	AdvancedActFusion bool    // Enable advanced activation fusion e.g. SiLU/SwiGLU (cfg=15)
}

// TensorMeta stores the serializable metadata required to re-bind I/O tensors
// after reloading a cached QNN context binary without rebuilding the graph.
type TensorMeta struct {
	ID       uint32   `json:"id"`
	Name     string   `json:"name"`
	Type     uint32   `json:"type"`
	DataType uint32   `json:"data_type"`
	Dims     []uint32 `json:"dims"`
	Scale    float32  `json:"scale,omitempty"`
	Offset   int32    `json:"offset,omitempty"`
	QuantEnc uint32   `json:"quant_enc"`
}

// ByteSize returns the dense raw buffer size in bytes for this tensor.
func (m TensorMeta) ByteSize() uint32 {
	n := uint32(1)
	for _, d := range m.Dims {
		n *= d
	}
	return n * ElementSize(m.DataType)
}

// ParamDesc describes a single scalar or static-tensor QNN op parameter.
type ParamDesc struct {
	Name       string
	IsTensor   bool
	ScalarType uint32
	BoolVal    bool
	U32Val     uint32
	F32Val     float32
	TensorDims []uint32
	TensorU32  []uint32
}

// ParamBool creates a QNN BOOL_8 scalar parameter.
func ParamBool(name string, v bool) ParamDesc {
	return ParamDesc{Name: name, ScalarType: DataTypeBool8, BoolVal: v}
}

// ParamU32 creates a QNN UINT_32 scalar parameter.
func ParamU32(name string, v uint32) ParamDesc {
	return ParamDesc{Name: name, ScalarType: DataTypeUint32, U32Val: v}
}

// ParamF32 creates a QNN FLOAT_32 scalar parameter.
func ParamF32(name string, v float32) ParamDesc {
	return ParamDesc{Name: name, ScalarType: DataTypeFloat32, F32Val: v}
}

// ParamU32Tensor creates a QNN STATIC UINT_32 tensor parameter (registered automatically).
func ParamU32Tensor(name string, dims []uint32, vals []uint32) ParamDesc {
	return ParamDesc{Name: name, IsTensor: true, TensorDims: dims, TensorU32: vals}
}

// Error wraps a QNN API error code with context.
type Error struct {
	Op   string
	Code uint16
}

func (e *Error) Error() string {
	return fmt.Sprintf("qnn: %s failed (code=%d)", e.Op, e.Code)
}
