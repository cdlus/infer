//go:build arm64

package kernel

import (
	"unsafe"

	"github.com/cdlus/infer/internal/gguf"
)

func init() {
	hasNEON, hasDP, hasI8MM, hasBF16, hasFP16, hasFHM, hasFCMA := detectARM64Features()
	ActiveFeatures.Arch = "arm64"
	ActiveFeatures.HasNEON = hasNEON
	ActiveFeatures.HasARM64DP = hasDP
	ActiveFeatures.HasARM64I8MM = hasI8MM
	ActiveFeatures.HasARM64BF16 = hasBF16
	ActiveFeatures.HasARM64FP16 = hasFP16
	ActiveFeatures.HasARM64FHM = hasFHM
	ActiveFeatures.HasARM64FCMA = hasFCMA

	if hasNEON {
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "f32_neon_nr1", WeightType: gguf.TypeF32, InputMode: InputF32, Backend: BackendARM64NEON, NR: 1, KAlign: 4,
			Fn: matVecF32NeonNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "f32_neon_nr4", WeightType: gguf.TypeF32, InputMode: InputF32, Backend: BackendARM64NEON, NR: 4, KAlign: 4,
			Fn: matVecF32NeonNR4Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "f16_neon_nr1", WeightType: gguf.TypeF16, InputMode: InputF32, Backend: BackendARM64NEON, NR: 1, KAlign: 8,
			Fn: matVecF16NeonNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "f16_neon_nr4", WeightType: gguf.TypeF16, InputMode: InputF32, Backend: BackendARM64NEON, NR: 4, KAlign: 8,
			Fn: matVecF16NeonNR4Tile,
		})
		if hasFHM {
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "f16_fhm_nr4", WeightType: gguf.TypeF16, InputMode: InputF32, Backend: BackendARM64NEON, NR: 4, KAlign: 8,
				Fn: matVecF16FHMNR4Tile,
			})
		}
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "bf16_neon_nr1", WeightType: gguf.TypeBF16, InputMode: InputF32, Backend: BackendARM64NEON, NR: 1, KAlign: 8,
			Fn: matVecBF16NeonNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "bf16_neon_nr4", WeightType: gguf.TypeBF16, InputMode: InputF32, Backend: BackendARM64NEON, NR: 4, KAlign: 8,
			Fn: matVecBF16NeonNR4Tile,
		})
	}

	if hasBF16 {
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "bf16_bfdot_nr1", WeightType: gguf.TypeBF16, InputMode: InputF32, Backend: BackendARM64NEON, NR: 1, KAlign: 8,
			Fn: matVecBF16BFDOTNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "bf16_bfdot_nr4", WeightType: gguf.TypeBF16, InputMode: InputF32, Backend: BackendARM64NEON, NR: 4, KAlign: 8,
			Fn: matVecBF16BFDOTNR4Tile,
		})
	}

	if hasDP {
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q8_0_sdot_nr1", WeightType: gguf.TypeQ8_0, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 1, KAlign: 32,
			Fn: matVecQ8_0SDOTNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q8_0_sdot_nr2", WeightType: gguf.TypeQ8_0, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 2, KAlign: 32,
			Fn: matVecQ8_0SDOTNR2Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q8_0_sdot_nr4", WeightType: gguf.TypeQ8_0, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 32,
			Fn: matVecQ8_0SDOTNR4Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q8_0_sdot_nr8", WeightType: gguf.TypeQ8_0, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 8, KAlign: 32,
			Fn: matVecQ8_0SDOTNR8Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q4_0_sdot_nr1", WeightType: gguf.TypeQ4_0, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 1, KAlign: 32,
			Fn: matVecQ4_0SDOTNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q4_0_sdot_nr4", WeightType: gguf.TypeQ4_0, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 32,
			Fn: matVecQ4_0SDOTNR4Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q5_0_sdot_nr1", WeightType: gguf.TypeQ5_0, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 1, KAlign: 32,
			Fn: matVecQ5_0SDOTNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q5_0_sdot_nr4", WeightType: gguf.TypeQ5_0, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 32,
			Fn: matVecQ5_0SDOTNR4Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q4_k_sdot_nr1", WeightType: gguf.TypeQ4_K, InputMode: InputQ8_K, Backend: BackendARM64SDOT, NR: 1, KAlign: 256,
			Fn: matVecQ4_KSDOTNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q4_k_sdot_nr4", WeightType: gguf.TypeQ4_K, InputMode: InputQ8_K, Backend: BackendARM64SDOT, NR: 4, KAlign: 256,
			Fn: matVecQ4_KSDOTNR4Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q6_k_sdot_nr1", WeightType: gguf.TypeQ6_K, InputMode: InputQ8_K, Backend: BackendARM64SDOT, NR: 1, KAlign: 256,
			Fn: matVecQ6_KSDOTNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q6_k_sdot_nr4", WeightType: gguf.TypeQ6_K, InputMode: InputQ8_K, Backend: BackendARM64SDOT, NR: 4, KAlign: 256,
			Fn: matVecQ6_KSDOTNR4Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "iq4_nl_sdot_nr1", WeightType: gguf.TypeIQ4_NL, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 1, KAlign: 32,
			Fn: matVecIQ4_NLSDOTNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "iq4_nl_sdot_nr4", WeightType: gguf.TypeIQ4_NL, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 32,
			Fn: matVecIQ4_NLSDOTNR4Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "iq4_xs_sdot_nr1", WeightType: gguf.TypeIQ4_XS, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 1, KAlign: 256,
			Fn: matVecIQ4_XSSDOTNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "iq4_xs_sdot_nr4", WeightType: gguf.TypeIQ4_XS, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 256,
			Fn: matVecIQ4_XSSDOTNR4Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q5_1_sdot_nr1", WeightType: gguf.TypeQ5_1, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 1, KAlign: 32,
			Fn: matVecQ5_1SDOTNR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q5_1_sdot_nr4", WeightType: gguf.TypeQ5_1, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 32,
			Fn: matVecQ5_1SDOTNR4Tile,
		})
		// KleidiAI-style single-stream sequential NR=4 interleaved (I4) micro-kernels
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q8_0_i4_sdot_nr4", WeightType: gguf.TypeQ8_0_I4, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 32,
			Fn: matVecQ8_0_I4SDOTTile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q8_0_i8_sdot_nr8", WeightType: gguf.TypeQ8_0_I8, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 8, KAlign: 32,
			Fn: matVecQ8_0_I8SDOTTile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "iq4_nl_i4_sdot_nr4", WeightType: gguf.TypeIQ4_NL_I4, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 32,
			Fn: matVecIQ4_NL_I4SDOTTile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "iq4_xs_i4_sdot_nr4", WeightType: gguf.TypeIQ4_XS_I4, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 256,
			Fn: matVecIQ4_XS_I4SDOTTile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q4_k_i4_sdot_nr4", WeightType: gguf.TypeQ4_K_I4, InputMode: InputQ8_K, Backend: BackendARM64SDOT, NR: 4, KAlign: 256,
			Fn: matVecQ4_K_I4SDOTTile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q6_k_i4_sdot_nr4", WeightType: gguf.TypeQ6_K_I4, InputMode: InputQ8_K, Backend: BackendARM64SDOT, NR: 4, KAlign: 256,
			Fn: matVecQ6_K_I4SDOTTile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q4_0_i4_sdot_nr4", WeightType: gguf.TypeQ4_0_I4, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 32,
			Fn: matVecQ4_0_I4SDOTTile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "q5_0_i4_sdot_nr4", WeightType: gguf.TypeQ5_0_I4, InputMode: InputQ8_0, Backend: BackendARM64SDOT, NR: 4, KAlign: 32,
			Fn: matVecQ5_0_I4SDOTTile,
		})
	}
}

// =========================================================================
// Go Assembly Declarations (implemented in asm_arm64.s)
// =========================================================================

//go:noescape
func dotF32Fast(a, b *float32, n int) float32

//go:noescape
func dequantU16ToF16Asm(dst, src *byte, scale float32, n int)

//go:noescape
func dequantU16InterleaveToF16Asm(dst, srcEven, srcOdd *byte, scale float32, halfLen int)

func dequantU16ToF16Fast(dst, src []byte, scale float32) {
	n := len(src) / 2
	vecN := n &^ 7
	if vecN > 0 && ActiveFeatures.HasNEON {
		dequantU16ToF16Asm(&dst[0], &src[0], scale, vecN)
	} else {
		vecN = 0
	}
	for i := vecN; i < n; i++ {
		q := int32(uint32(src[i*2])|(uint32(src[i*2+1])<<8)) - 32768
		h := F32ToF16(float32(q) * scale)
		dst[i*2] = byte(h)
		dst[i*2+1] = byte(h >> 8)
	}
}

func dequantU16InterleaveToF16Fast(dst, srcEven, srcOdd []byte, scale float32, halfLen int) {
	vecN := halfLen &^ 7
	if vecN > 0 && ActiveFeatures.HasNEON {
		dequantU16InterleaveToF16Asm(&dst[0], &srcEven[0], &srcOdd[0], scale, vecN)
	} else {
		vecN = 0
	}
	for i := vecN; i < halfLen; i++ {
		qe := int32(uint32(srcEven[i*2])|(uint32(srcEven[i*2+1])<<8)) - 32768
		qo := int32(uint32(srcOdd[i*2])|(uint32(srcOdd[i*2+1])<<8)) - 32768
		he := F32ToF16(float32(qe) * scale)
		ho := F32ToF16(float32(qo) * scale)
		dst[i*4] = byte(he)
		dst[i*4+1] = byte(he >> 8)
		dst[i*4+2] = byte(ho)
		dst[i*4+3] = byte(ho >> 8)
	}
}

//go:noescape
func sumSqF32Fast(x *float32, n int) float32

//go:noescape
func axpyF32Fast(y, x *float32, a float32, n int)

//go:noescape
func addF32Fast(dst, a, b *float32, n int)

//go:noescape
func mulScaleF32Fast(dst, x, w *float32, scale float32, n int)

//go:noescape
func matVecF32NR4Asm(wBase *float32, wStride uintptr, x *float32, out *float32, k int)

//go:noescape
func matVecF16NR4Asm(wBase *byte, wStride uintptr, x *float32, out *float32, k int)

//go:noescape
func dotF16Asm(w *byte, x *float32, k int) float32

//go:noescape
func dotQ8_0SDOTAsm(w *byte, x *byte, nBlocks int) float32

//go:noescape
func matVecQ8_0NR2SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func matVecQ8_0NR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func matVecQ8_0NR8SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func dotQ4_0SDOTAsm(w *byte, x *byte, nBlocks int) float32

//go:noescape
func matVecQ4_0NR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func dotQ5_0SDOTAsm(w *byte, x *byte, nBlocks int) float32

//go:noescape
func matVecQ5_0NR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func dotQ4_KSDOTAsm(w *byte, x *byte, nBlocks int) float32

//go:noescape
func matVecQ4_KNR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func dotQ6_KSDOTAsm(w *byte, x *byte, nBlocks int) float32

//go:noescape
func matVecQ6_KNR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func dotIQ4_NLSDOTAsm(w *byte, x *byte, nBlocks int) float32

//go:noescape
func matVecIQ4_NLNR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func dotIQ4_XSSDOTAsm(w *byte, x *byte, nBlocks int) float32

//go:noescape
func matVecIQ4_XSNR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func dotQ5_1SDOTAsm(w *byte, x *byte, nBlocks int) float32

//go:noescape
func matVecQ5_1NR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)

//go:noescape
func gemmTileF32_4x4Fast(a *float32, aStride uintptr, b *float32, bStride uintptr, c *float32, cStride uintptr, k int)

//go:noescape
func quantizeQ8_0Fast(src *float32, dst *byte, nBlocks int)

//go:noescape
func quantizeQ8_KFast(src *float32, dst *byte, nBlocks int)

//go:noescape
func dotF32Q8KVFast(q *float32, kb *byte, nBlocks int) float32

//go:noescape
func axpyQ8KVFast(out *float32, vb *byte, weight float32, nBlocks int)

//go:noescape
func axpyF16Fast(out *float32, vh *byte, weight float32, n int)

//go:noescape
func gemmQ8_0_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int)

//go:noescape
func gemmQ4_0_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int)

//go:noescape
func gemmQ5_0_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int)

//go:noescape
func gemmQ5_1_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int)

//go:noescape
func gemmIQ4_NL_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int)

//go:noescape
func gemmIQ4_XS_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int)

//go:noescape
func gemmQ4_K_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int)

//go:noescape
func gemmQ6_K_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int)

//go:noescape
func gemmQ8_0_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ4_0_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ5_0_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ5_1_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmIQ4_NL_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmIQ4_XS_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ4_K_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ6_K_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func matVecQ8_0_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)

//go:noescape
func matVecQ8_0_I4SDOTNR8Asm(w0, w1, x *byte, out *float32, nBlocks int)

//go:noescape
func matVecQ4_0_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)

//go:noescape
func matVecQ5_0_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)

//go:noescape
func matVecIQ4_NL_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)

//go:noescape
func matVecIQ4_XS_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)

//go:noescape
func matVecQ4_K_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)

//go:noescape
func matVecQ6_K_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)

//go:noescape
func gemmQ8_0_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmIQ4_NL_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmIQ4_XS_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ4_K_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ6_K_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ4_0_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ5_0_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)

//go:noescape
func gemmQ8_0_I8_4x4_SMMLAAsm(wGroup8 *byte, xPacked *byte, out16 *float32, nBlocks, half int)

//go:noescape
func gemmQ8_0_I8_8x4_SMMLAAsm(wGroup8 *byte, xPacked *byte, out32 *float32, nBlocks int)

//go:noescape
func gemmPanelSym32_4x8_SMMLAAsm(wPanel, xA, xB *byte, out32 *float32, nBlocks int)

//go:noescape
func gemmPanelMin32_4x8_SMMLAAsm(wPanel, xA, xB *byte, out32 *float32, nBlocks int)

//go:noescape
func gemmPanelSym16_4x8_SMMLAAsm(wPanel, xA, xB *byte, out32 *float32, nBlocks int)

//go:noescape
func unpackQ8_0_I4ToPanelAsm(w, panel *byte, nBlocks int)

//go:noescape
func unpackQ8_0_I8ToPanelAsm(wGroup8, panel *byte, nBlocks, half int)

//go:noescape
func unpackQ8_0_I8_8ToPanelsAsm(wGroup8, panel0, panel1 *byte, nBlocks int)

//go:noescape
func unpackIQ4_NL_I4ToPanelAsm(w, panel *byte, nBlocks int)

//go:noescape
func unpackIQ4_XS_I4ToPanelAsm(w, panel *byte, nBlocks int)

//go:noescape
func unpackQ4_K_I4ToPanelAsm(w, panel *byte, nBlocks int)

//go:noescape
func unpackQ6_K_I4ToPanelAsm(w, panel *byte, nBlocks int)

//go:noescape
func unpackQ4_0_I4ToPanelAsm(w, panel *byte, nBlocks int)

//go:noescape
func unpackQ5_0_I4ToPanelAsm(w, panel *byte, nBlocks int)

//go:noescape
func unpackQ4_0ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)

//go:noescape
func unpackQ5_0ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)

//go:noescape
func unpackQ5_1ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)

//go:noescape
func quantizePackSMMLA4Asm(x0, x1, x2, x3 *float32, dst *byte, nBlocks int)

//go:noescape
func f32ToF16SliceAsm(src *float32, dst *uint16, n int)

//go:noescape
func quantizeQ8KVFastAsm(src *float32, dst *byte, nBlocks int)

//go:noescape
func scoresF16_4QAsm(args *Attn4QArgs)

//go:noescape
func weightedSumF16_4QAsm(args *Attn4QArgs)

//go:noescape
func scoresQ8KV_4QAsm(args *Attn4QArgs)

//go:noescape
func weightedSumQ8KV_4QAsm(args *Attn4QArgs)

//go:noescape
func gemmPanelSym32_4xB_SMMLAAsm(args *Panel4xBArgs)

//go:noescape
func gemmPanelMin32_4xB_SMMLAAsm(args *Panel4xBArgs)

//go:noescape
func gemmPanelSym16_4xB_SMMLAAsm(args *Panel4xBArgs)

//go:noescape
func packF32QuadTransposedAsm(x0, x1, x2, x3 *float32, dst *float32, nBlocks int)

//go:noescape
func unpackF16ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)

//go:noescape
func gemmPanelF16_4xB_NEONAsm(args *Panel4xBArgs)

//go:noescape
func dotBF16NeonAsm(w *byte, x *float32, n int) float32

//go:noescape
func matVecBF16NR4NeonAsm(wBase *byte, wStride uintptr, x *float32, out *float32, n int)

//go:noescape
func dotBF16BFDOTAsm(w *byte, x *float32, n int) float32

//go:noescape
func matVecBF16NR4BFDOTAsm(wBase *byte, wStride uintptr, x *float32, out *float32, n int)

//go:noescape
func packBF16QuadAsm(x0, x1, x2, x3 *float32, dst *byte, nBlocks int)

//go:noescape
func unpackBF16ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)

//go:noescape
func gemmPanelBF16_4xB_BFMMLAAsm(args *Panel4xBArgs)

//go:noescape
func gemmPanelBF16_8xB_BFMMLAAsm(args *PanelBF16_8xBArgs)

//go:noescape
func softmaxF32Asm(x *float32, n int)

//go:noescape
func swigluStrided4Asm(dst *float32, dstStrideBytes uintptr, gBuf, uBuf *float32, nToks int)

// =========================================================================
// Tile Wrapper Functions (0 allocations, pure value/slice calls)
// =========================================================================

func matVecF32NeonNR1Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	for r := 0; r < nr; r++ {
		wp := (*float32)(unsafe.Pointer(&wRow0[r*wRowBytes]))
		out[r] = dotF32Fast(wp, xp, k)
	}
}

func matVecF32NeonNR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		wp := (*float32)(unsafe.Pointer(&wRow0[r*wRowBytes]))
		matVecF32NR4Asm(wp, uintptr(wRowBytes), xp, &out[r], k)
	}
	for ; r < nr; r++ {
		wp := (*float32)(unsafe.Pointer(&wRow0[r*wRowBytes]))
		out[r] = dotF32Fast(wp, xp, k)
	}
}

func matVecF16NeonNR1Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	for r := 0; r < nr; r++ {
		out[r] = dotF16Asm(&wRow0[r*wRowBytes], xp, k)
	}
}

func matVecF16NeonNR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecF16NR4Asm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], k)
	}
	for ; r < nr; r++ {
		out[r] = dotF16Asm(&wRow0[r*wRowBytes], xp, k)
	}
}

func matVecQ8_0SDOTNR1Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q8_0BlockElems
	xp := &xQuant[0]
	for r := 0; r < nr; r++ {
		out[r] = dotQ8_0SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ8_0SDOTNR2Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q8_0BlockElems
	xp := &xQuant[0]
	r := 0
	for ; r+2 <= nr; r += 2 {
		matVecQ8_0NR2SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotQ8_0SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ8_0SDOTNR4Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q8_0BlockElems
	xp := &xQuant[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecQ8_0NR4SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r+2 <= nr; r += 2 {
		matVecQ8_0NR2SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotQ8_0SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ8_0SDOTNR8Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q8_0BlockElems
	xp := &xQuant[0]
	r := 0
	for ; r+8 <= nr; r += 8 {
		matVecQ8_0NR8SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r+4 <= nr; r += 4 {
		matVecQ8_0NR4SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r+2 <= nr; r += 2 {
		matVecQ8_0NR2SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotQ8_0SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ4_0SDOTNR1Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q4_0BlockElems
	xp := &xQuant[0]
	for r := 0; r < nr; r++ {
		out[r] = dotQ4_0SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ4_0SDOTNR4Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q4_0BlockElems
	xp := &xQuant[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecQ4_0NR4SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotQ4_0SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ5_0SDOTNR1Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q5_0BlockElems
	xp := &xQuant[0]
	for r := 0; r < nr; r++ {
		out[r] = dotQ5_0SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ5_0SDOTNR4Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q5_0BlockElems
	xp := &xQuant[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecQ5_0NR4SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotQ5_0SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ4_KSDOTNR1Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q4_KBlockElems
	xp := &xQuant[0]
	for r := 0; r < nr; r++ {
		out[r] = dotQ4_KSDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ4_KSDOTNR4Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q4_KBlockElems
	xp := &xQuant[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecQ4_KNR4SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotQ4_KSDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ6_KSDOTNR1Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q6_KBlockElems
	xp := &xQuant[0]
	for r := 0; r < nr; r++ {
		out[r] = dotQ6_KSDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ6_KSDOTNR4Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q6_KBlockElems
	xp := &xQuant[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecQ6_KNR4SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotQ6_KSDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecIQ4_NLSDOTNR1Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	xp := &xQuant[0]
	for r := 0; r < nr; r++ {
		out[r] = dotIQ4_NLSDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecIQ4_NLSDOTNR4Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	xp := &xQuant[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecIQ4_NLNR4SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotIQ4_NLSDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecIQ4_XSSDOTNR1Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 256
	xp := &xQuant[0]
	for r := 0; r < nr; r++ {
		out[r] = dotIQ4_XSSDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecIQ4_XSSDOTNR4Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 256
	xp := &xQuant[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecIQ4_XSNR4SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotIQ4_XSSDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ5_1SDOTNR1Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	xp := &xQuant[0]
	for r := 0; r < nr; r++ {
		out[r] = dotQ5_1SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ5_1SDOTNR4Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	xp := &xQuant[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecQ5_1NR4SDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], nb)
	}
	for ; r < nr; r++ {
		out[r] = dotQ5_1SDOTAsm(&wRow0[r*wRowBytes], xp, nb)
	}
}

func matVecQ8_0_I4SDOTTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecQ8_0_I4SDOTAsm(&wRow0[r*wRowBytes], xp, &out[r], nb)
	}
}

func matVecQ8_0_I8SDOTTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	xp := &xQuant[0]
	for r := 0; r+8 <= nr; r += 8 {
		matVecQ8_0_I8SDOTAsm(&wRow0[r*wRowBytes], xp, &out[r], nb)
	}
}

func matVecQ4_0_I4SDOTTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecQ4_0_I4SDOTAsm(&wRow0[r*wRowBytes], xp, &out[r], nb)
	}
}

func matVecQ5_0_I4SDOTTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecQ5_0_I4SDOTAsm(&wRow0[r*wRowBytes], xp, &out[r], nb)
	}
}

func matVecIQ4_NL_I4SDOTTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecIQ4_NL_I4SDOTAsm(&wRow0[r*wRowBytes], xp, &out[r], nb)
	}
}

func matVecIQ4_XS_I4SDOTTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 256
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecIQ4_XS_I4SDOTAsm(&wRow0[r*wRowBytes], xp, &out[r], nb)
	}
}

func matVecQ4_K_I4SDOTTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 256
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecQ4_K_I4SDOTAsm(&wRow0[r*wRowBytes], xp, &out[r], nb)
	}
}

func matVecQ6_K_I4SDOTTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 256
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecQ6_K_I4SDOTAsm(&wRow0[r*wRowBytes], xp, &out[r], nb)
	}
}

func matVecBF16NeonNR1Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	for r := 0; r < nr; r++ {
		out[r] = dotBF16NeonAsm(&wRow0[r*wRowBytes], xp, k)
	}
}

func matVecBF16NeonNR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecBF16NR4NeonAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], k)
	}
	for ; r < nr; r++ {
		out[r] = dotBF16NeonAsm(&wRow0[r*wRowBytes], xp, k)
	}
}

func matVecBF16BFDOTNR1Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	for r := 0; r < nr; r++ {
		out[r] = dotBF16BFDOTAsm(&wRow0[r*wRowBytes], xp, k)
	}
}

func matVecBF16BFDOTNR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecBF16NR4BFDOTAsm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], k)
	}
	for ; r < nr; r++ {
		out[r] = dotBF16BFDOTAsm(&wRow0[r*wRowBytes], xp, k)
	}
}
