//go:build !arm64

package kernel

func swigluF32Fast(dst, gate, up []float32) bool { return false }

func geluGLUF32Fast(dst, gate, up []float32) bool { return false }

func ropeF32Fast(vec []float32, nHeads, headDim, rotDim int, cosRow, sinRow []float32, neoXStyle bool) bool {
	return false
}

func packQ8_0ForSMMLA4Fast(x0, x1, x2, x3, dst []byte, nBlocks int) bool { return false }

func unpackQ8_0ToPanelFast(wBase []byte, wRowBytes int, panel []byte, nBlocks int) bool {
	return false
}

func rmsNormQuantQ8_0Fast(dstQ8 []byte, x, w []float32, eps float32) bool { return false }

func argMaxF32Fast(x []float32) (int, bool) { return 0, false }
