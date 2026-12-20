//go:build arm64

package kernel

import "unsafe"

//go:noescape
func tmac2BitTile32Neon(packed *byte, lut *int8, scales *float32, out *float32, nGroups int, sx float32)

//go:noescape
func tmac4BitTile32Neon(packed *byte, lut *int8, scales *float32, out *float32, nGroups int, sx float32)

func matVecTMAC2BitFast(packed []byte, scales []float32, lut []int8, sx float32, M, K int, out []float32) bool {
	if M == 0 || K == 0 || M%32 != 0 || K%128 != 0 {
		return false
	}
	nTiles := M / 32
	nGroups := K / 4
	tileBytes := nGroups * 32
	for t := 0; t < nTiles; t++ {
		r0 := t * 32
		tmac2BitTile32Neon(
			(*byte)(unsafe.Pointer(&packed[t*tileBytes])),
			(*int8)(unsafe.Pointer(&lut[0])),
			(*float32)(unsafe.Pointer(&scales[r0])),
			(*float32)(unsafe.Pointer(&out[r0])),
			nGroups,
			sx,
		)
	}
	return true
}

func matVecTMAC4BitFast(packed []byte, scales []float32, lut []int8, sx float32, M, K int, out []float32) bool {
	if M == 0 || K == 0 || M%32 != 0 || K%128 != 0 {
		return false
	}
	nTiles := M / 32
	nGroups := K / 4
	tileBytes := nGroups * 64
	for t := 0; t < nTiles; t++ {
		r0 := t * 32
		tmac4BitTile32Neon(
			(*byte)(unsafe.Pointer(&packed[t*tileBytes])),
			(*int8)(unsafe.Pointer(&lut[0])),
			(*float32)(unsafe.Pointer(&scales[r0])),
			(*float32)(unsafe.Pointer(&out[r0])),
			nGroups,
			sx,
		)
	}
	return true
}
