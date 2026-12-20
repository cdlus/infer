//go:build arm64

package kernel

//go:noescape
func swigluF32NeonAsm(dst, gate, up *float32, n int)

//go:noescape
func geluGLUF32NeonAsm(dst, gate, up *float32, n int)

//go:noescape
func ropeInterleavedFCMAAsm(vec, cosRow, sinRow *float32, nHeads, headDim, rotHalf int)

//go:noescape
func ropeNeoXNeonAsm(vec, cosRow, sinRow *float32, nHeads, headDim, rotHalf int)

//go:noescape
func packQ8_0ForSMMLA4Asm(x0, x1, x2, x3, dst *byte, nBlocks int)

//go:noescape
func unpackQ8_0ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)

//go:noescape
func matVecF16FHMNR4Asm(wBase *byte, wStride uintptr, xF16 *uint16, out *float32, k int)

//go:noescape
func rmsNormQuantQ8_0Asm(dstQ8 *byte, x, w *float32, n int, eps float32)

//go:noescape
func argMaxF32Asm(x *float32, n int) int

//go:noescape
func matVecQ8_0_I8SDOTAsm(w, x *byte, out *float32, nBlocks int)

func argMaxF32Fast(x []float32) (int, bool) {
	if !ActiveFeatures.HasNEON || len(x) < 16 {
		return 0, false
	}
	return argMaxF32Asm(&x[0], len(x)), true
}

func rmsNormQuantQ8_0Fast(dstQ8 []byte, x, w []float32, eps float32) bool {
	n := len(x)
	if !ActiveFeatures.HasNEON || n <= 0 || n%32 != 0 {
		return false
	}
	rmsNormQuantQ8_0Asm(&dstQ8[0], &x[0], &w[0], n, eps)
	return true
}

func swigluF32Fast(dst, gate, up []float32) bool {
	n := len(gate)
	if !ActiveFeatures.HasNEON || n < 4 {
		return false
	}
	n4 := n &^ 3
	swigluF32NeonAsm(&dst[0], &gate[0], &up[0], n4)
	for i := n4; i < n; i++ {
		g := gate[i]
		dst[i] = (g / (1.0 + FastExpF32(-g))) * up[i]
	}
	return true
}

func geluGLUF32Fast(dst, gate, up []float32) bool {
	n := len(gate)
	if !ActiveFeatures.HasNEON || n < 4 {
		return false
	}
	n4 := n &^ 3
	geluGLUF32NeonAsm(&dst[0], &gate[0], &up[0], n4)
	for i := n4; i < n; i++ {
		dst[i] = GeLUTanhF32(gate[i]) * up[i]
	}
	return true
}

func ropeF32Fast(vec []float32, nHeads, headDim, rotDim int, cosRow, sinRow []float32, neoXStyle bool) bool {
	half := rotDim / 2
	if nHeads <= 0 || half <= 0 {
		return true
	}
	if neoXStyle {
		if !ActiveFeatures.HasNEON || half%4 != 0 {
			return false
		}
		ropeNeoXNeonAsm(&vec[0], &cosRow[0], &sinRow[0], nHeads, headDim, half)
		return true
	}
	if !ActiveFeatures.HasARM64FCMA || half%2 != 0 {
		return false
	}
	ropeInterleavedFCMAAsm(&vec[0], &cosRow[0], &sinRow[0], nHeads, headDim, half)
	return true
}

func packQ8_0ForSMMLA4Fast(x0, x1, x2, x3, dst []byte, nBlocks int) bool {
	if !ActiveFeatures.HasARM64DP || nBlocks <= 0 {
		return false
	}
	packQ8_0ForSMMLA4Asm(&x0[0], &x1[0], &x2[0], &x3[0], &dst[0], nBlocks)
	return true
}

func unpackQ8_0ToPanelFast(wBase []byte, wRowBytes int, panel []byte, nBlocks int) bool {
	if !ActiveFeatures.HasNEON || nBlocks <= 0 {
		return false
	}
	unpackQ8_0ToPanelAsm(&wBase[0], uintptr(wRowBytes), &panel[0], nBlocks)
	return true
}

func matVecF16FHMNR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	if k <= 8192 && k%8 == 0 && ActiveFeatures.HasARM64FHM {
		var xF16Buf [8192]uint16
		xF16 := xF16Buf[:k]
		F32ToF16Slice(xF32[:k], xF16)
		r := 0
		for ; r+4 <= nr; r += 4 {
			matVecF16FHMNR4Asm(&wRow0[r*wRowBytes], uintptr(wRowBytes), &xF16[0], &out[r], k)
		}
		for ; r < nr; r++ {
			out[r] = dotF16Asm(&wRow0[r*wRowBytes], &xF32[0], k)
		}
		return
	}
	matVecF16NeonNR4Tile(wRow0, wRowBytes, xF32, nil, k, out, nr)
}
