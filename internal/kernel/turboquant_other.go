//go:build !arm64

package kernel

func turbo4ForwardRotateFast(dst, src []float32) bool                { return false }
func turbo4InverseRotateFast(x []float32) bool                       { return false }
func quantizeTurbo4RowFast(src []float32, dst []byte) bool           { return false }
func dotF32Turbo4RotatedFast(qRot []float32, kb []byte) (float32, bool) { return 0, false }
func axpyTurbo4RotatedFast(outRot []float32, vb []byte, weight float32) bool { return false }
