package kernel

import (
	"github.com/cdlus/infer/internal/gguf"
)

// Quantization block byte/element sizes matching GGML / GGUF spec.
const (
	Q8_0BlockElems = 32
	Q8_0BlockBytes = 34 // 2B fp16 d + 32B int8 qs

	Q4_0BlockElems = 32
	Q4_0BlockBytes = 18 // 2B fp16 d + 16B packed nibbles

	Q5_0BlockElems = 32
	Q5_0BlockBytes = 22 // 2B fp16 d + 4B uint32 qh + 16B packed nibbles

	Q4_KBlockElems = 256
	Q4_KBlockBytes = 144 // 2B d + 2B dmin + 12B scales + 128B qs

	Q5_KBlockElems = 256
	Q5_KBlockBytes = 176 // 2B d + 2B dmin + 12B scales + 32B qh + 128B qs

	Q6_KBlockElems = 256
	Q6_KBlockBytes = 210 // 128B ql + 64B qh + 16B scales + 2B fp16 d

	Q8_KBlockElems = 256
	Q8_KBlockBytes = 292 // 4B f32 d + 256B int8 qs + 32B int16[16] bsums

	// SMMLA4BlockBytes is the packed activation stride per 32-element block for 4 tokens in ARMv8.6 I8MM SMMLA:
	// 16B [f32 d0..d3] + 16B [f32 sumX0..3] + 64B X01[4x16B] + 64B X23[4x16B] = 160 bytes.
	SMMLA4BlockBytes = 160
)

// Backend identifies the low-level execution mechanism backing a micro-kernel.
type Backend uint8

const (
	BackendScalar    Backend = iota
	BackendGoSIMD            // Go 1.27 GOEXPERIMENT=simd (simd / simd/archsimd)
	BackendARM64NEON         // Hand-tuned Go ARM64 NEON assembly (VFMLA, FCVTL, PRFM)
	BackendARM64SDOT         // Hand-tuned Go ARM64 ARMv8.2 DotProd assembly (SDOT + FCVT + PRFM)
	BackendAMD64AVX2         // Hand-tuned Go AMD64 AVX2 + FMA + F16C assembly
	BackendAMD64AVX512       // Hand-tuned Go AMD64 AVX-512 + VNNI assembly
)

func (b Backend) String() string {
	switch b {
	case BackendScalar:
		return "scalar"
	case BackendGoSIMD:
		return "go1.27-simd"
	case BackendARM64NEON:
		return "arm64-neon-asm"
	case BackendARM64SDOT:
		return "arm64-sdot-asm"
	case BackendAMD64AVX2:
		return "amd64-avx2-asm"
	case BackendAMD64AVX512:
		return "amd64-avx512-asm"
	default:
		return "unknown"
	}
}

// Features describes runtime-detected CPU ISA capabilities.
type Features struct {
	Arch         string
	HasNEON      bool
	HasARM64DP   bool // ARMv8.2 SDOT / UDOT
	HasARM64I8MM bool // ARMv8.6 SMMLA / USMMLA / USDOT (2x2x8 = 32 MACs/instr!)
	HasARM64BF16 bool // ARMv8.6 BFDOT / BFMMLA (2x2x4 = 16 BF16 MACs = 32 FLOPs/instr!)
	HasARM64FP16 bool // ARMv8.2 FEAT_FP16 (native 8-wide FP16 NEON arithmetic)
	HasARM64FHM  bool // ARMv8.2 FEAT_FHM (FMLAL / FMLAL2 FP16xFP16 -> FP32 widening FMA)
	HasARM64FCMA bool // ARMv8.3 FEAT_FCMA (FCMLA / FCADD complex float FMA for RoPE)
	HasAVX2        bool
	HasFMA         bool
	HasF16C        bool
	HasAVX512      bool
	HasAVX512VNNI  bool
	HasAVX512BF16  bool
	HasGo127SIMD   bool
}

// ActiveFeatures holds the detected CPU features for the current process.
var ActiveFeatures Features

// InputQuantMode specifies what representation of the input activation vector x a MatVec micro-kernel consumes.
type InputQuantMode uint8

const (
	InputF32 InputQuantMode = iota
	InputQ8_0
	InputQ8_K
)

func (m InputQuantMode) String() string {
	switch m {
	case InputF32:
		return "F32"
	case InputQ8_0:
		return "Q8_0"
	case InputQ8_K:
		return "Q8_K"
	default:
		return "unknown"
	}
}

// MatVecTileFunc computes `nr` consecutive output rows starting at `wRow0` (with row stride `wRowBytes`)
// multiplied against input vector `xF32` (or its pre-quantized `xQuant` buffer), writing results to `out[0:nr]`.
// Passing plain function pointers avoids heap allocation and interface indirection.
type MatVecTileFunc func(wRow0 []byte, wRowBytes int, xF32 []float32, xQuant []byte, k int, out []float32, nr int)

// MicroKernelDescriptor describes a single composable MatVec micro-kernel primitive.
// The Hardware Shape Prober and Model Shape Analyzer benchmark candidate MicroKernelDescriptors
// across different shapes (NR, QuantType, Backend) to select the optimal recipe per operator.
type MicroKernelDescriptor struct {
	Name       string
	WeightType gguf.GGMLType
	InputMode  InputQuantMode
	Backend    Backend
	NR         int // Native output-row tile height (e.g. 1, 2, 4, 8)
	KAlign     int // Required K alignment (e.g. 4, 32, 256)
	Fn         MatVecTileFunc
}

var registry []MicroKernelDescriptor

// RegisterMicroKernel adds a candidate micro-kernel to the global catalog.
func RegisterMicroKernel(d MicroKernelDescriptor) {
	registry = append(registry, d)
}

// CandidatesFor returns all registered micro-kernels matching weightType (and optionally filtering by K alignment).
// Writes into dst to remain zero-alloc if caller supplies a stack/arena buffer.
func CandidatesFor(weightType gguf.GGMLType, k int, dst []MicroKernelDescriptor) []MicroKernelDescriptor {
	out := dst[:0]
	for i := range registry {
		d := registry[i]
		if d.WeightType != weightType {
			continue
		}
		if d.KAlign > 1 && k%d.KAlign != 0 {
			continue
		}
		out = append(out, d)
	}
	return out
}

// AllMicroKernels returns a copy of all registered micro-kernel descriptors (init-time only).
func AllMicroKernels() []MicroKernelDescriptor {
	out := make([]MicroKernelDescriptor, len(registry))
	copy(out, registry)
	return out
}

// DefaultKernelFor picks a fast sensible default micro-kernel when auto-tuning is bypassed.
func DefaultKernelFor(weightType gguf.GGMLType, k int) MicroKernelDescriptor {
	bestScore := -1
	var best MicroKernelDescriptor
	for i := range registry {
		d := registry[i]
		if d.WeightType != weightType {
			continue
		}
		if d.KAlign > 1 && k%d.KAlign != 0 {
			continue
		}
		score := int(d.Backend)*100 + d.NR*10
		if d.InputMode != InputF32 {
			score += 50 // Prefer integer dot product when available
		}
		if score > bestScore {
			bestScore = score
			best = d
		}
	}
	return best
}

// InputModeForWeight returns the fastest supported quantized activation format for a weight type.
func InputModeForWeight(t gguf.GGMLType) InputQuantMode {
	switch t {
	case gguf.TypeQ8_0, gguf.TypeQ4_0, gguf.TypeQ5_0, gguf.TypeQ5_1, gguf.TypeIQ4_NL, gguf.TypeIQ4_XS,
		gguf.TypeQ8_0_I4, gguf.TypeQ8_0_I8, gguf.TypeQ4_0_I4, gguf.TypeQ5_0_I4, gguf.TypeIQ4_NL_I4, gguf.TypeIQ4_XS_I4:
		return InputQ8_0
	case gguf.TypeQ4_K, gguf.TypeQ5_K, gguf.TypeQ6_K,
		gguf.TypeQ4_K_I4, gguf.TypeQ6_K_I4:
		return InputQ8_K
	default:
		return InputF32
	}
}
