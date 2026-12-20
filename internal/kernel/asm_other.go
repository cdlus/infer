//go:build !arm64 && !amd64

package kernel

import (
	"runtime"
	"unsafe"
)

func init() {
	ActiveFeatures.Arch = runtime.GOARCH
}

func dotF32Fast(a, b *float32, n int) float32 {
	return DotF32Scalar(unsafe.Slice(a, n), unsafe.Slice(b, n))
}
func sumSqF32Fast(x *float32, n int) float32 {
	s := unsafe.Slice(x, n)
	var sum float32
	for _, v := range s {
		sum += v * v
	}
	return sum
}
func axpyF32Fast(y, x *float32, a float32, n int) {
	ys := unsafe.Slice(y, n)
	xs := unsafe.Slice(x, n)
	for i := range ys {
		ys[i] += a * xs[i]
	}
}
func addF32Fast(dst, a, b *float32, n int) {
	ds, as, bs := unsafe.Slice(dst, n), unsafe.Slice(a, n), unsafe.Slice(b, n)
	for i := range ds {
		ds[i] = as[i] + bs[i]
	}
}
func mulScaleF32Fast(dst, x, w *float32, scale float32, n int) {
	ds, xs, ws := unsafe.Slice(dst, n), unsafe.Slice(x, n), unsafe.Slice(w, n)
	for i := range ds {
		ds[i] = xs[i] * scale * ws[i]
	}
}
func gemmTileF32_4x4Fast(*float32, uintptr, *float32, uintptr, *float32, uintptr, int) {}
func quantizeQ8_0Fast(src *float32, dst *byte, nBlocks int) {
	QuantizeQ8_0Scalar(unsafe.Slice(src, nBlocks*32), unsafe.Slice(dst, nBlocks*Q8_0BlockBytes))
}
func quantizeQ8_KFast(src *float32, dst *byte, nBlocks int) {
	QuantizeQ8_KScalar(unsafe.Slice(src, nBlocks*256), unsafe.Slice(dst, nBlocks*Q8_KBlockBytes))
}
func dotF16Asm(w *byte, x *float32, k int) float32                   { return 0 }
func dotF32Q8KVFast(q *float32, kb *byte, nBlocks int) float32      { return 0 }
func axpyQ8KVFast(out *float32, vb *byte, weight float32, nBlk int) {}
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
func softmaxF32Asm(x *float32, n int)                                               {}
func swigluStrided4Asm(dst *float32, dstStrideBytes uintptr, gBuf, uBuf *float32, nToks int) {}
func packF32QuadTransposedAsm(x0, x1, x2, x3 *float32, dst *float32, nBlocks int)            {}
func unpackF16ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)             {}
func gemmPanelF16_4xB_NEONAsm(args *Panel4xBArgs)                                            {}
func packBF16QuadAsm(x0, x1, x2, x3 *float32, dst *byte, nBlocks int)                        {}
func unpackBF16ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)            {}
func gemmPanelBF16_4xB_BFMMLAAsm(args *Panel4xBArgs)                                         {}
func gemmPanelBF16_8xB_BFMMLAAsm(args *PanelBF16_8xBArgs)                                    {}
