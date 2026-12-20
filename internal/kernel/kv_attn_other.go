//go:build !arm64 && !amd64

package kernel

func scoresQ8KVFast(qHead []float32, kBase []byte, kStride, headDim, count int, scale float32, dst []float32) bool {
	return false
}

func weightedSumQ8KVFast(probs []float32, vBase []byte, vStride, headDim, count int, outHead []float32) bool {
	return false
}

func scoresF16KVFast(qHead []float32, kBase []uint16, kStrideElems, headDim, count int, scale float32, dst []float32) bool {
	return false
}

func weightedSumF16KVFast(probs []float32, vBase []uint16, vStrideElems, headDim, count int, outHead []float32) bool {
	return false
}

func scoresTurbo4KVFast(qRot []float32, kBase []byte, kStride, headDim, count int, scale float32, dst []float32) bool {
	return false
}

func weightedSumTurbo4KVFast(probs []float32, vBase []byte, vStride, headDim, count int, outRot []float32) bool {
	return false
}

func scoresQ8KV_4QSDOTFast(q0, q1, q2, q3 []float32, kBase *byte, kStrideBytes uintptr, dst0, dst1, dst2, dst3 []float32, scale float32, headDim, count int) bool {
	return false
}

func scoresTurbo4_4QFast(q0, q1, q2, q3 []float32, kBase *byte, kStrideBytes uintptr, dst0, dst1, dst2, dst3 []float32, scale float32, headDim, count int) bool {
	return false
}

func weightedSumTurbo4_4QFast(vBase *byte, vStrideBytes uintptr, p0, p1, p2, p3, out0, out1, out2, out3 []float32, headDim, count int) bool {
	return false
}

func updateMinMaxF32Fast(dstMin, dstMax, src []float32) bool { return false }

func questPageScoresF32Fast(q []float32, kMinBase, kMaxBase []float32, pageStrideElems, headDim, nPages int, scale float32, dst []float32) bool {
	return false
}

func scoresQ8KVPreQuantFast(qQ8 []byte, kBase []byte, kStride, headDim, count int, scale float32, dst []float32) bool {
	return false
}

func scoresF16KVPreConvFast(qF16 []uint16, kBase []uint16, kStrideElems, headDim, count int, scale float32, dst []float32) bool {
	return false
}
