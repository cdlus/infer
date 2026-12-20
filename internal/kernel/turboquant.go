package kernel

import (
	"encoding/binary"
	"math"
)

// =========================================================================
// TurboQuant (Google Research, ICLR 2026): Data-Oblivious Online 4-Bit
// Hadamard-Rotated + Lloyd-Max KV Cache Quantization
//
// Block Layout (20 bytes = 5 uint32 words per 32 elements = 0.625 B/elem):
//   [0..3]  : float32 sigma = sqrt(mean(x_rot^2)) (unit-variance normalizer)
//   [4..19] : 32 x 4-bit unsigned Lloyd-Max codebook indices (8 nibbles/u32)
//
// Because the signed Walsh-Hadamard transform R = (1/sqrt(32)) * WHT32 * diag(s)
// is strictly orthogonal (R^T * R = I):
//   - Extreme attention channel outliers are spread uniformly across all 32 dims
//     into a near-Gaussian N(0, sigma^2) distribution online with zero calibration.
//   - Attention computes Q_rot = R*Q ONCE per head, evaluates Q_rot . K_rot[t]
//     and O_rot = sum_t p_t * V_rot[t] directly in rotated space, and applies
//     O = R^T * O_rot ONCE at the end (ZERO per-token rotation overhead!).
//   - Identical 20-byte block layout on CPU and GPU (supports 0-alloc Hybrid KV handoff!).
// =========================================================================

// Turbo4BlockWords is the uint32 word count per 32 elements (1 f32 sigma + 4 packed 4-bit words).
const Turbo4BlockWords = 5

// Turbo4BlockBytes is the byte count per 32 elements (20 bytes = 0.625 B/elem, 6.4x smaller than F32!).
const Turbo4BlockBytes = Turbo4BlockWords * 4

// Turbo4SignMask is a balanced 16-ones / 16-zeros deterministic Rademacher sign pattern for FWHT32.
const Turbo4SignMask uint32 = 0x965A3CC5

// Turbo4InvSqrt32 is 1 / sqrt(32) = 0.1767766952966369.
const Turbo4InvSqrt32 float32 = 0.1767766952966369

// Turbo4Centroids are the exact 16-level (4-bit) Lloyd-Max optimal scalar quantization centroids
// for the standard normal distribution N(0, 1) (Max 1960 / TurboQuant ICLR 2026).
var Turbo4Centroids = [16]float32{
	-2.732596, -2.069016, -1.618049, -1.256235,
	-0.942343, -0.656757, -0.388055, -0.128395,
	0.128395, 0.388055, 0.656757, 0.942343,
	1.256235, 1.618049, 2.069016, 2.732596,
}

// Turbo4Thresholds are the exact 15 midpoint decision boundaries between adjacent Turbo4Centroids.
var Turbo4Thresholds = [15]float32{
	-2.400806, -1.843533, -1.437142, -1.099289,
	-0.799550, -0.522406, -0.258225, 0.000000,
	0.258225, 0.522406, 0.799550, 1.099289,
	1.437142, 1.843533, 2.400806,
}

// fwht32InPlace executes a 5-stage in-place Fast Walsh-Hadamard Transform on x[0:32].
//
//go:inline
func fwht32InPlace(x *[32]float32) {
	// Stage 1: stride 1
	for i := 0; i < 32; i += 2 {
		a, b := x[i], x[i+1]
		x[i] = a + b
		x[i+1] = a - b
	}
	// Stage 2: stride 2
	for i := 0; i < 32; i += 4 {
		a0, b0 := x[i], x[i+2]
		a1, b1 := x[i+1], x[i+3]
		x[i], x[i+2] = a0+b0, a0-b0
		x[i+1], x[i+3] = a1+b1, a1-b1
	}
	// Stage 3: stride 4
	for i := 0; i < 32; i += 8 {
		for j := 0; j < 4; j++ {
			a, b := x[i+j], x[i+j+4]
			x[i+j], x[i+j+4] = a+b, a-b
		}
	}
	// Stage 4: stride 8
	for i := 0; i < 32; i += 16 {
		for j := 0; j < 8; j++ {
			a, b := x[i+j], x[i+j+8]
			x[i+j], x[i+j+8] = a+b, a-b
		}
	}
	// Stage 5: stride 16
	for j := 0; j < 16; j++ {
		a, b := x[j], x[j+16]
		x[j], x[j+16] = a+b, a-b
	}
}

// Turbo4ForwardRotate applies the orthogonal signed Hadamard rotation R = (1/sqrt(32))*WHT32*diag(s)
// independently to each 32-element block of src, writing into dst (dst may alias src). 0 allocs.
func Turbo4ForwardRotate(dst, src []float32) {
	if turbo4ForwardRotateFast(dst, src) {
		return
	}
	nBlk := len(src) / 32
	for b := 0; b < nBlk; b++ {
		var tmp [32]float32
		s := src[b*32 : (b+1)*32]
		for i := 0; i < 32; i++ {
			if (Turbo4SignMask>>uint(i))&1 != 0 {
				tmp[i] = s[i]
			} else {
				tmp[i] = -s[i]
			}
		}
		fwht32InPlace(&tmp)
		d := dst[b*32 : (b+1)*32]
		for i := 0; i < 32; i++ {
			d[i] = tmp[i] * Turbo4InvSqrt32
		}
	}
}

// Turbo4InverseRotate applies R^T = diag(s)*(1/sqrt(32))*WHT32 to each 32-element block of x in-place.
// Strictly satisfies Turbo4InverseRotate(Turbo4ForwardRotate(x)) == x to FP32 precision. 0 allocs.
func Turbo4InverseRotate(x []float32) {
	if turbo4InverseRotateFast(x) {
		return
	}
	nBlk := len(x) / 32
	for b := 0; b < nBlk; b++ {
		var tmp [32]float32
		seg := x[b*32 : (b+1)*32]
		copy(tmp[:], seg)
		fwht32InPlace(&tmp)
		for i := 0; i < 32; i++ {
			v := tmp[i] * Turbo4InvSqrt32
			if (Turbo4SignMask>>uint(i))&1 != 0 {
				seg[i] = v
			} else {
				seg[i] = -v
			}
		}
	}
}

// turbo4QuantIndex maps a unit-variance rotated coordinate z to its exact nearest
// 4-bit Lloyd-Max centroid index in [0..15] via a 4-step branchless binary search.
//
//go:inline
func turbo4QuantIndex(z float32) uint32 {
	idx := uint32(0)
	if z >= Turbo4Thresholds[7] {
		idx = 8
	}
	if z >= Turbo4Thresholds[idx+3] {
		idx += 4
	}
	if z >= Turbo4Thresholds[idx+1] {
		idx += 2
	}
	if z >= Turbo4Thresholds[idx] {
		idx++
	}
	return idx
}

// QuantizeTurbo4Row rotates src by R (FWHT32) and quantizes every 32-element block into
// 20-byte TurboQuant 4-bit Lloyd-Max blocks [f32 sigma | 4 packed nibble u32s]. 0 allocs.
func QuantizeTurbo4Row(src []float32, dst []byte) {
	if quantizeTurbo4RowFast(src, dst) {
		return
	}
	nBlk := len(src) / 32
	for b := 0; b < nBlk; b++ {
		var tmp [32]float32
		s := src[b*32 : (b+1)*32]
		for i := 0; i < 32; i++ {
			if (Turbo4SignMask>>uint(i))&1 != 0 {
				tmp[i] = s[i]
			} else {
				tmp[i] = -s[i]
			}
		}
		fwht32InPlace(&tmp)

		var sumSq float32
		for i := 0; i < 32; i++ {
			v := tmp[i] * Turbo4InvSqrt32
			tmp[i] = v
			sumSq += v * v
		}
		sigma := float32(math.Sqrt(float64(sumSq) * (1.0 / 32.0)))
		var invSigma float32
		if sigma > 1e-12 {
			invSigma = 1.0 / sigma
		}

		out := dst[b*Turbo4BlockBytes : (b+1)*Turbo4BlockBytes]
		binary.LittleEndian.PutUint32(out[0:4], math.Float32bits(sigma))
		for g := 0; g < 4; g++ {
			base := g * 8
			var w uint32
			for c := 0; c < 8; c++ {
				q := turbo4QuantIndex(tmp[base+c] * invSigma)
				w |= q << uint(c*4)
			}
			binary.LittleEndian.PutUint32(out[4+g*4:8+g*4], w)
		}
	}
}

// DotF32Turbo4Rotated computes dot(qRot, dequant(kb)) directly in the Hadamard-rotated domain!
// Caller rotates Q ONCE via Turbo4ForwardRotate before looping over all KV positions (0 allocs).
func DotF32Turbo4Rotated(qRot []float32, kb []byte) float32 {
	if v, ok := dotF32Turbo4RotatedFast(qRot, kb); ok {
		return v
	}
	nBlk := len(qRot) / 32
	var total float32
	for b := 0; b < nBlk; b++ {
		blk := kb[b*Turbo4BlockBytes : (b+1)*Turbo4BlockBytes]
		sigma := math.Float32frombits(binary.LittleEndian.Uint32(blk[0:4]))
		qh := qRot[b*32 : (b+1)*32]
		var s0, s1, s2, s3 float32
		for g := 0; g < 4; g++ {
			w := binary.LittleEndian.Uint32(blk[4+g*4 : 8+g*4])
			off := g * 8
			s0 += qh[off+0] * Turbo4Centroids[w&0xF]
			s1 += qh[off+1] * Turbo4Centroids[(w>>4)&0xF]
			s2 += qh[off+2] * Turbo4Centroids[(w>>8)&0xF]
			s3 += qh[off+3] * Turbo4Centroids[(w>>12)&0xF]
			s0 += qh[off+4] * Turbo4Centroids[(w>>16)&0xF]
			s1 += qh[off+5] * Turbo4Centroids[(w>>20)&0xF]
			s2 += qh[off+6] * Turbo4Centroids[(w>>24)&0xF]
			s3 += qh[off+7] * Turbo4Centroids[(w>>28)&0xF]
		}
		total += sigma * ((s0 + s1) + (s2 + s3))
	}
	return total
}

// AxpyTurbo4Rotated accumulates outRot += weight * dequant(vb) directly in the rotated domain!
// Caller applies Turbo4InverseRotate(outRot) ONCE after summing over all KV positions (0 allocs).
func AxpyTurbo4Rotated(outRot []float32, vb []byte, weight float32) {
	if axpyTurbo4RotatedFast(outRot, vb, weight) {
		return
	}
	nBlk := len(outRot) / 32
	for b := 0; b < nBlk; b++ {
		blk := vb[b*Turbo4BlockBytes : (b+1)*Turbo4BlockBytes]
		ws := weight * math.Float32frombits(binary.LittleEndian.Uint32(blk[0:4]))
		oh := outRot[b*32 : (b+1)*32]
		for g := 0; g < 4; g++ {
			w := binary.LittleEndian.Uint32(blk[4+g*4 : 8+g*4])
			off := g * 8
			oh[off+0] += ws * Turbo4Centroids[w&0xF]
			oh[off+1] += ws * Turbo4Centroids[(w>>4)&0xF]
			oh[off+2] += ws * Turbo4Centroids[(w>>8)&0xF]
			oh[off+3] += ws * Turbo4Centroids[(w>>12)&0xF]
			oh[off+4] += ws * Turbo4Centroids[(w>>16)&0xF]
			oh[off+5] += ws * Turbo4Centroids[(w>>20)&0xF]
			oh[off+6] += ws * Turbo4Centroids[(w>>24)&0xF]
			oh[off+7] += ws * Turbo4Centroids[(w>>28)&0xF]
		}
	}
}
