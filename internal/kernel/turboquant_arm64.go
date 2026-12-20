//go:build arm64

package kernel

var (
	turbo4CentroidsF16 [16]uint16
	turbo4SignXor      [32]uint32
)

func init() {
	for i := 0; i < 16; i++ {
		turbo4CentroidsF16[i] = F32ToF16(Turbo4Centroids[i])
	}
	for i := 0; i < 32; i++ {
		if (Turbo4SignMask>>uint(i))&1 == 0 {
			turbo4SignXor[i] = 0x80000000
		}
	}
}

//go:noescape
func dotF32Turbo4Neon(qRot *float32, kb *byte, lutF16 *uint16, nBlk int) float32

//go:noescape
func axpyTurbo4Neon(outRot *float32, vb *byte, lutF16 *uint16, weight float32, nBlk int)

//go:noescape
func turbo4RotateNeon(dst, src *float32, signXor *uint32, invSqrt32 float32, nBlk int, inverse int)

//go:noescape
func quantizeTurbo4Neon(src *float32, dst *byte, signXor *uint32, thresh *float32, invSqrt32 float32, nBlk int)

func turbo4ForwardRotateFast(dst, src []float32) bool {
	nBlk := len(src) / 32
	if nBlk <= 0 {
		return true
	}
	turbo4RotateNeon(&dst[0], &src[0], &turbo4SignXor[0], Turbo4InvSqrt32, nBlk, 0)
	return true
}

func turbo4InverseRotateFast(x []float32) bool {
	nBlk := len(x) / 32
	if nBlk <= 0 {
		return true
	}
	turbo4RotateNeon(&x[0], &x[0], &turbo4SignXor[0], Turbo4InvSqrt32, nBlk, 1)
	return true
}

func quantizeTurbo4RowFast(src []float32, dst []byte) bool {
	nBlk := len(src) / 32
	if nBlk <= 0 {
		return true
	}
	quantizeTurbo4Neon(&src[0], &dst[0], &turbo4SignXor[0], &Turbo4Thresholds[0], Turbo4InvSqrt32, nBlk)
	return true
}

func dotF32Turbo4RotatedFast(qRot []float32, kb []byte) (float32, bool) {
	nBlk := len(qRot) / 32
	if nBlk <= 0 {
		return 0, true
	}
	return dotF32Turbo4Neon(&qRot[0], &kb[0], &turbo4CentroidsF16[0], nBlk), true
}

func axpyTurbo4RotatedFast(outRot []float32, vb []byte, weight float32) bool {
	nBlk := len(outRot) / 32
	if nBlk <= 0 {
		return true
	}
	axpyTurbo4Neon(&outRot[0], &vb[0], &turbo4CentroidsF16[0], weight, nBlk)
	return true
}
