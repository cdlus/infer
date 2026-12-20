//go:build !arm64

package kernel

func matVecTMAC2BitFast(packed []byte, scales []float32, lut []int8, sx float32, M, K int, out []float32) bool {
	return false
}

func matVecTMAC4BitFast(packed []byte, scales []float32, lut []int8, sx float32, M, K int, out []float32) bool {
	return false
}
