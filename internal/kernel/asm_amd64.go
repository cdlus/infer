//go:build amd64

package kernel

import (
	"unsafe"

	"github.com/cdlus/infer/internal/gguf"
)

func init() {
	flags := cpuidAMD64()
	hasAVX2 := (flags & 1) != 0
	hasFMA := (flags & 2) != 0
	hasF16C := (flags & 4) != 0
	hasAVX512 := (flags & 8) != 0
	hasVNNI := (flags & 16) != 0
	hasBF16 := (flags & 32) != 0

	ActiveFeatures.Arch = "amd64"
	ActiveFeatures.HasAVX2 = hasAVX2
	ActiveFeatures.HasFMA = hasFMA
	ActiveFeatures.HasF16C = hasF16C
	ActiveFeatures.HasAVX512 = hasAVX512
	ActiveFeatures.HasAVX512VNNI = hasVNNI
	ActiveFeatures.HasAVX512BF16 = hasBF16

	if hasAVX2 && hasFMA {
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "f32_avx2_nr1", WeightType: gguf.TypeF32, InputMode: InputF32, Backend: BackendAMD64AVX2, NR: 1, KAlign: 8,
			Fn: matVecF32AVX2NR1Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "f32_avx2_nr4", WeightType: gguf.TypeF32, InputMode: InputF32, Backend: BackendAMD64AVX2, NR: 4, KAlign: 8,
			Fn: matVecF32AVX2NR4Tile,
		})
		RegisterMicroKernel(MicroKernelDescriptor{
			Name: "bf16_avx2_nr4", WeightType: gguf.TypeBF16, InputMode: InputF32, Backend: BackendAMD64AVX2, NR: 4, KAlign: 8,
			Fn: matVecBF16AVX2NR4Tile,
		})
		if hasAVX512 {
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "bf16_avx512_nr4", WeightType: gguf.TypeBF16, InputMode: InputF32, Backend: BackendAMD64AVX512, NR: 4, KAlign: 16,
				Fn: matVecBF16AVX512NR4Tile,
			})
		}
		if hasF16C {
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "f16_avx2_nr4", WeightType: gguf.TypeF16, InputMode: InputF32, Backend: BackendAMD64AVX2, NR: 4, KAlign: 8,
				Fn: matVecF16AVX2NR4Tile,
			})
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "q8_0_avx2_nr1", WeightType: gguf.TypeQ8_0, InputMode: InputQ8_0, Backend: BackendAMD64AVX2, NR: 1, KAlign: 32,
				Fn: matVecQ8_0AVX2NR1Tile,
			})
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "q8_0_i8_avx2_nr8", WeightType: gguf.TypeQ8_0_I8, InputMode: InputQ8_0, Backend: BackendAMD64AVX2, NR: 8, KAlign: 32,
				Fn: matVecQ8_0_I8AVX2Tile,
			})
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "q8_0_i4_avx2_nr4", WeightType: gguf.TypeQ8_0_I4, InputMode: InputQ8_0, Backend: BackendAMD64AVX2, NR: 4, KAlign: 32,
				Fn: matVecQ8_0_I4AVX2Tile,
			})
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "q4_0_i4_avx2_nr4", WeightType: gguf.TypeQ4_0_I4, InputMode: InputQ8_0, Backend: BackendAMD64AVX2, NR: 4, KAlign: 32,
				Fn: matVecQ4_0_I4AVX2Tile,
			})
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "iq4_nl_i4_avx2_nr4", WeightType: gguf.TypeIQ4_NL_I4, InputMode: InputQ8_0, Backend: BackendAMD64AVX2, NR: 4, KAlign: 32,
				Fn: matVecIQ4_NL_I4AVX2Tile,
			})
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "iq4_xs_i4_avx2_nr4", WeightType: gguf.TypeIQ4_XS_I4, InputMode: InputQ8_0, Backend: BackendAMD64AVX2, NR: 4, KAlign: 256,
				Fn: matVecIQ4_XS_I4AVX2Tile,
			})
			RegisterMicroKernel(MicroKernelDescriptor{
				Name: "q4_k_i4_avx2_nr4", WeightType: gguf.TypeQ4_K_I4, InputMode: InputQ8_K, Backend: BackendAMD64AVX2, NR: 4, KAlign: 256,
				Fn: matVecQ4_K_I4AVX2Tile,
			})
		}
	}
}

//go:noescape
func cpuidAMD64() uint32

//go:noescape
func dotF32Fast(a, b *float32, n int) float32

//go:noescape
func sumSqF32Fast(x *float32, n int) float32

//go:noescape
func axpyF32Fast(y, x *float32, a float32, n int)

//go:noescape
func addF32Fast(dst, a, b *float32, n int)

//go:noescape
func mulScaleF32Fast(dst, x, w *float32, scale float32, n int)

//go:noescape
func matVecF32NR4AVX2Asm(wBase *float32, wStride uintptr, x *float32, out *float32, k int)

//go:noescape
func dotQ8_0AVX2Asm(w, x *byte, nBlocks int) float32

//go:noescape
func matVecQ8_0_I8AVX2Asm(wGroup8, x *byte, out8 *float32, nBlocks int)

//go:noescape
func matVecQ8_0_I4AVX2Asm(wGroup4, x *byte, out4 *float32, nBlocks int)

//go:noescape
func matVecQ4_0_I4AVX2Asm(wGroup4, x *byte, out4 *float32, nBlocks int)

//go:noescape
func matVecIQ4_NL_I4AVX2Asm(wGroup4, x, lut16 *byte, out4 *float32, nBlocks int)

//go:noescape
func matVecIQ4_XS_I4AVX2Asm(wGroup4, x, lut16 *byte, out4 *float32, nSuperBlocks int)

//go:noescape
func matVecQ4_K_I4AVX2Asm(wGroup4, xQ8K *byte, out4 *float32, nSuperBlocks int)

//go:noescape
func matVecBF16NR4AVX2Asm(wBase *byte, wStride uintptr, x *float32, out4 *float32, k int)

//go:noescape
func matVecBF16NR4AVX512Asm(wBase *byte, wStride uintptr, x *float32, out4 *float32, k int)

//go:noescape
func matVecF16NR4AVX2Asm(wBase *byte, wStride uintptr, x *float32, out4 *float32, k int)

//go:noescape
func dotF32Q8KVAVX2Asm(q *float32, kb *byte, nBlocks int) float32

//go:noescape
func axpyQ8KVAVX2Asm(out *float32, vb *byte, weight float32, nBlocks int)

//go:noescape
func updateMinMaxF32AVX2Asm(dstMin, dstMax, src *float32, n int)

//go:noescape
func questPageScoresF32AVX2Asm(q, kMinBase, kMaxBase *float32, pageStrideBytes uintptr, headDim, nPages int, scale float32, dst *float32)

func gemmTileF32_4x4Fast(a *float32, aStride uintptr, b *float32, bStride uintptr, c *float32, cStride uintptr, k int) {
	// Fallback handled in vec.go when HasNEON is false
}

func quantizeQ8_0Fast(src *float32, dst *byte, nBlocks int) {
	QuantizeQ8_0Scalar(unsafe.Slice(src, nBlocks*32), unsafe.Slice(dst, nBlocks*Q8_0BlockBytes))
}

func quantizeQ8_KFast(src *float32, dst *byte, nBlocks int) {
	QuantizeQ8_KScalar(unsafe.Slice(src, nBlocks*256), unsafe.Slice(dst, nBlocks*Q8_KBlockBytes))
}

func dotF16Asm(w *byte, x *float32, k int) float32 { return 0 }
func dotF32Q8KVFast(q *float32, kb *byte, nBlocks int) float32 {
	if ActiveFeatures.HasAVX2 && ActiveFeatures.HasFMA {
		return dotF32Q8KVAVX2Asm(q, kb, nBlocks)
	}
	return 0
}
func axpyQ8KVFast(out *float32, vb *byte, weight float32, nBlk int) {
	if ActiveFeatures.HasAVX2 && ActiveFeatures.HasFMA {
		axpyQ8KVAVX2Asm(out, vb, weight, nBlk)
	}
}
func axpyF16Fast(out *float32, vh *byte, weight float32, n int) {}
func gemmQ8_0_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int) {
}
func gemmQ4_0_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int) {
}
func gemmQ5_0_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int) {
}
func gemmQ5_1_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int) {
}
func gemmIQ4_NL_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int) {
}
func gemmIQ4_XS_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int) {
}
func gemmQ4_K_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int) {
}
func gemmQ6_K_2x4_SMMLAAsm(w0, w1, xPacked *byte, out0, out1 *float32, nBlocks int) {
}
func gemmQ8_0_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int) {
}
func gemmQ4_0_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int) {
}
func gemmQ5_0_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int) {
}
func gemmQ5_1_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int) {
}
func gemmIQ4_NL_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int) {
}
func gemmIQ4_XS_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int) {
}
func gemmQ4_K_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int) {
}
func gemmQ6_K_4x4_SMMLAAsm(wBase *byte, wStride uintptr, xPacked *byte, out16 *float32, nBlocks int) {
}
func gemmQ8_0_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)   {}
func gemmIQ4_NL_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int) {}
func gemmIQ4_XS_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int) {}
func gemmQ4_K_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)   {}
func gemmQ6_K_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)   {}
func gemmQ4_0_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)   {}
func gemmQ5_0_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)            {}
func gemmQ8_0_I8_4x4_SMMLAAsm(wGroup8 *byte, xPacked *byte, out16 *float32, nBlocks, half int) {}
func gemmQ8_0_I8_8x4_SMMLAAsm(wGroup8 *byte, xPacked *byte, out32 *float32, nBlocks int)       {}
func gemmPanelSym32_4x8_SMMLAAsm(wPanel, xA, xB *byte, out32 *float32, nBlocks int) {}
func gemmPanelMin32_4x8_SMMLAAsm(wPanel, xA, xB *byte, out32 *float32, nBlocks int) {}
func gemmPanelSym16_4x8_SMMLAAsm(wPanel, xA, xB *byte, out32 *float32, nBlocks int) {}
func unpackQ8_0_I4ToPanelAsm(w, panel *byte, nBlocks int)            {}
func unpackQ8_0_I8ToPanelAsm(wGroup8, panel *byte, nBlocks, half int)      {}
func unpackQ8_0_I8_8ToPanelsAsm(wGroup8, panel0, panel1 *byte, nBlocks int) {}
func unpackIQ4_NL_I4ToPanelAsm(w, panel *byte, nBlocks int)                         {}
func unpackIQ4_XS_I4ToPanelAsm(w, panel *byte, nBlocks int)                         {}
func unpackQ4_K_I4ToPanelAsm(w, panel *byte, nBlocks int)                           {}
func unpackQ6_K_I4ToPanelAsm(w, panel *byte, nBlocks int)                           {}
func unpackQ4_0_I4ToPanelAsm(w, panel *byte, nBlocks int)                           {}
func unpackQ5_0_I4ToPanelAsm(w, panel *byte, nBlocks int)                           {}
func unpackQ4_0ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)   {}
func unpackQ5_0ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)   {}
func unpackQ5_1ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)   {}
func quantizePackSMMLA4Asm(x0, x1, x2, x3 *float32, dst *byte, nBlocks int)         {}
func f32ToF16SliceAsm(src *float32, dst *uint16, n int)                             {}
func quantizeQ8KVFastAsm(src *float32, dst *byte, nBlocks int)                      {}
func scoresF16_4QAsm(args *Attn4QArgs)                                              {}
func weightedSumF16_4QAsm(args *Attn4QArgs)                                         {}
func scoresQ8KV_4QAsm(args *Attn4QArgs)                                             {}
func weightedSumQ8KV_4QAsm(args *Attn4QArgs)                                        {}
func gemmPanelSym32_4xB_SMMLAAsm(args *Panel4xBArgs)                                {}
func gemmPanelMin32_4xB_SMMLAAsm(args *Panel4xBArgs)                                {}
func gemmPanelSym16_4xB_SMMLAAsm(args *Panel4xBArgs)                                {}
func packF32QuadTransposedAsm(x0, x1, x2, x3 *float32, dst *float32, nBlocks int)   {}
func unpackF16ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)    {}
func gemmPanelF16_4xB_NEONAsm(args *Panel4xBArgs)                                   {}
func packBF16QuadAsm(x0, x1, x2, x3 *float32, dst *byte, nBlocks int)                {}
func unpackBF16ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)    {}
func gemmPanelBF16_4xB_BFMMLAAsm(args *Panel4xBArgs)                                 {}
func gemmPanelBF16_8xB_BFMMLAAsm(args *PanelBF16_8xBArgs)                            {}
func softmaxF32Asm(x *float32, n int)                                               {}
func swigluStrided4Asm(dst *float32, dstStrideBytes uintptr, gBuf, uBuf *float32, nToks int) {}

func matVecF32AVX2NR1Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	for r := 0; r < nr; r++ {
		wp := (*float32)(unsafe.Pointer(&wRow0[r*wRowBytes]))
		out[r] = dotF32Fast(wp, xp, k)
	}
}

func matVecF32AVX2NR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		wp := (*float32)(unsafe.Pointer(&wRow0[r*wRowBytes]))
		matVecF32NR4AVX2Asm(wp, uintptr(wRowBytes), xp, &out[r], k)
	}
	for ; r < nr; r++ {
		wp := (*float32)(unsafe.Pointer(&wRow0[r*wRowBytes]))
		out[r] = dotF32Fast(wp, xp, k)
	}
}

var iq4nlLUTBytesAMD64 = [16]byte{
	0x81, 0x98, 0xad, 0xbf, // -127, -104, -83, -65
	0xcf, 0xdd, 0xea, 0xf6, // -49, -35, -22, -10
	1, 13, 25, 38, 53, 69, 89, 113,
}

func matVecQ8_0AVX2NR1Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nBlocks := k / 32
	xp := &xQuant[0]
	for r := 0; r < nr; r++ {
		out[r] = dotQ8_0AVX2Asm(&wRow0[r*wRowBytes], xp, nBlocks)
	}
}

func matVecQ8_0_I8AVX2Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nBlocks := k / 32
	xp := &xQuant[0]
	for r := 0; r+8 <= nr; r += 8 {
		matVecQ8_0_I8AVX2Asm(&wRow0[r*wRowBytes], xp, &out[r], nBlocks)
	}
}

func matVecQ8_0_I4AVX2Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nBlocks := k / 32
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecQ8_0_I4AVX2Asm(&wRow0[r*wRowBytes], xp, &out[r], nBlocks)
	}
}

func matVecQ4_0_I4AVX2Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nBlocks := k / 32
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecQ4_0_I4AVX2Asm(&wRow0[r*wRowBytes], xp, &out[r], nBlocks)
	}
}

func matVecIQ4_NL_I4AVX2Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nBlocks := k / 32
	xp := &xQuant[0]
	lut := &iq4nlLUTBytesAMD64[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecIQ4_NL_I4AVX2Asm(&wRow0[r*wRowBytes], xp, lut, &out[r], nBlocks)
	}
}

func matVecIQ4_XS_I4AVX2Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nSB := k / 256
	xp := &xQuant[0]
	lut := &iq4nlLUTBytesAMD64[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecIQ4_XS_I4AVX2Asm(&wRow0[r*wRowBytes], xp, lut, &out[r], nSB)
	}
}

func matVecQ4_K_I4AVX2Tile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nSB := k / 256
	xp := &xQuant[0]
	for r := 0; r+4 <= nr; r += 4 {
		matVecQ4_K_I4AVX2Asm(&wRow0[r*wRowBytes], xp, &out[r], nSB)
	}
}

func matVecBF16AVX2NR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecBF16NR4AVX2Asm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], k)
	}
	if r < nr {
		matVecBF16ScalarTile(wRow0[r*wRowBytes:], wRowBytes, xF32, nil, k, out[r:], nr-r)
	}
}

func matVecBF16AVX512NR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecBF16NR4AVX512Asm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], k)
	}
	if r < nr {
		matVecBF16ScalarTile(wRow0[r*wRowBytes:], wRowBytes, xF32, nil, k, out[r:], nr-r)
	}
}

func matVecF16AVX2NR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	xp := &xF32[0]
	r := 0
	for ; r+4 <= nr; r += 4 {
		matVecF16NR4AVX2Asm(&wRow0[r*wRowBytes], uintptr(wRowBytes), xp, &out[r], k)
	}
	if r < nr {
		matVecF16ScalarTile(wRow0[r*wRowBytes:], wRowBytes, xF32, nil, k, out[r:], nr-r)
	}
}
