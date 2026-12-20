package kernel

import "math"

// =========================================================================
// T-MAC (Microsoft Research, EuroSys 2025): Lookup-Table-Based Low-Bit
// Matrix-Vector Multiplication (2-Bit & 4-Bit Bit-Serial ARM64 NEON TBL)
//
// Core Idea:
//   Instead of dequantizing weights and multiplying w * x, precompute a tiny
//   16-entry signed int8 Lookup Table LUT[g][0..15] for every group of 4
//   activations (x[4g..4g+3]):
//     LUT[g][idx] = s(b0)*q0 + s(b1)*q1 + s(b2)*q2 + s(b3)*q3,  s(b) in {-1,+1}
//   where |q_i| <= 31 guarantees |LUT| <= 124 (zero int8 overflow, single-reg TBL!).
//
//   Each 2-bit symmetric weight w in {-3, -1, +1, +3} = 2*b1 + b0 (2 bit-planes)
//   and each 4-bit symmetric weight w in {-15,-13..+15} = 8*b3+4*b2+2*b1+b0 (4 bit-planes).
//   Packing 32 output rows into 16 bytes (lo nibbles = rows 0..15, hi nibbles = rows 16..31)
//   lets ARM64 NEON evaluate 32 rows x 4 cols = 128 MACs per bit-plane in just TWO
//   single-cycle TBL1_16B instructions with ZERO multiplications!
// =========================================================================

// TMACGroupSize is the number of activation columns per 16-byte LUT (2^4 = 16 entries).
const TMACGroupSize = 4

// TMACTileRows is the number of output rows packed per 16-byte SIMD vector tile.
const TMACTileRows = 32

// BuildTMACLUT quantizes x[0:K] to signed int8 in [-31..+31] and builds K/4
// 16-byte signed int8 lookup tables into dst (len >= (K/4)*16). Returns activation scale sx.
// Strictly 0 allocations!
func BuildTMACLUT(x []float32, dst []int8) float32 {
	k := len(x)
	var amax float32
	for i := 0; i < k; i++ {
		v := x[i]
		if v < 0 {
			v = -v
		}
		if v > amax {
			amax = v
		}
	}
	if amax < 1e-12 {
		for i := 0; i < (k/4)*16; i++ {
			dst[i] = 0
		}
		return 0
	}
	// Scale so max(|q_i|) == 31 -> max(|±q0±q1±q2±q3|) <= 124 <= 127 (fits in signed int8!).
	sx := amax / 31.0
	invSx := 31.0 / amax
	nGroups := k / 4
	for g := 0; g < nGroups; g++ {
		base := g * 4
		q0 := int8(math.Round(float64(x[base+0] * invSx)))
		q1 := int8(math.Round(float64(x[base+1] * invSx)))
		q2 := int8(math.Round(float64(x[base+2] * invSx)))
		q3 := int8(math.Round(float64(x[base+3] * invSx)))
		lut := dst[g*16 : g*16+16]
		for idx := 0; idx < 16; idx++ {
			var sum int8
			if idx&1 != 0 {
				sum += q0
			} else {
				sum -= q0
			}
			if idx&2 != 0 {
				sum += q1
			} else {
				sum -= q1
			}
			if idx&4 != 0 {
				sum += q2
			} else {
				sum -= q2
			}
			if idx&8 != 0 {
				sum += q3
			} else {
				sum -= q3
			}
			lut[idx] = sum
		}
	}
	return sx
}

// PackTMAC2Bit quantizes an [M, K] FP32 weight matrix into 2-bit bipolar T-MAC tiles
// (M % 32 == 0, K % 128 == 0): w_q in {-3, -1, +1, +3} = 2*b1 + b0.
// Memory layout per 32-row tile: [K/4 groups][2 bit-planes][16 packed bytes] = M*K/4 bytes (2.0 bpw!).
// Returns packed bit-planes and per-row FP32 scales [M].
func PackTMAC2Bit(w []float32, M, K int) (packed []byte, scales []float32) {
	nTiles := M / TMACTileRows
	nGroups := K / TMACGroupSize
	packed = make([]byte, nTiles*nGroups*2*16)
	scales = make([]float32, M)

	// Quantize each row to odd-symmetric 2-bit levels {-3, -1, +1, +3}
	qCode := make([]uint8, M*K) // code in 0..3 -> val = 2*code - 3 = 2*(b1) + (b0) in {-3,-1,+1,+3}
	for r := 0; r < M; r++ {
		row := w[r*K : (r+1)*K]
		var amax float32
		for k := 0; k < K; k++ {
			v := row[k]
			if v < 0 {
				v = -v
			}
			if v > amax {
				amax = v
			}
		}
		sc := amax / 3.0
		scales[r] = sc
		var inv float32
		if sc > 1e-12 {
			inv = 1.0 / sc
		}
		for k := 0; k < K; k++ {
			v := row[k] * inv
			// Map v to nearest in {-3, -1, +1, +3} -> code in {0, 1, 2, 3}
			var c uint8
			switch {
			case v < -2.0:
				c = 0 // -3 -> b1=0(-1), b0=0(-1)
			case v < 0.0:
				c = 1 // -1 -> b1=0(-1), b0=1(+1)
			case v < 2.0:
				c = 2 // +1 -> b1=1(+1), b0=0(-1)
			default:
				c = 3 // +3 -> b1=1(+1), b0=1(+1)
			}
			qCode[r*K+k] = c
		}
	}

	// Pack bit-planes into 32-row tiles: lo nibble = row r0+i (i=0..15), hi nibble = row r0+16+i
	for t := 0; t < nTiles; t++ {
		r0 := t * TMACTileRows
		tileBase := t * nGroups * 32
		for g := 0; g < nGroups; g++ {
			k0 := g * 4
			gBase := tileBase + g*32
			for p := uint(0); p < 2; p++ {
				pBase := gBase + int(p)*16
				for i := 0; i < 16; i++ {
					var lo, hi uint8
					for j := uint(0); j < 4; j++ {
						lo |= ((qCode[(r0+i)*K+k0+int(j)] >> p) & 1) << j
						hi |= ((qCode[(r0+16+i)*K+k0+int(j)] >> p) & 1) << j
					}
					packed[pBase+i] = lo | (hi << 4)
				}
			}
		}
	}
	return packed, scales
}

// PackTMAC4Bit quantizes an [M, K] FP32 weight matrix into 4-bit bipolar T-MAC tiles
// (M % 32 == 0, K % 128 == 0): w_q in {-15, -13, ..., +15} = 8*b3 + 4*b2 + 2*b1 + b0.
// Memory layout per 32-row tile: [K/4 groups][4 bit-planes][16 packed bytes] = M*K/2 bytes (4.0 bpw!).
func PackTMAC4Bit(w []float32, M, K int) (packed []byte, scales []float32) {
	nTiles := M / TMACTileRows
	nGroups := K / TMACGroupSize
	packed = make([]byte, nTiles*nGroups*4*16)
	scales = make([]float32, M)

	qCode := make([]uint8, M*K) // code in 0..15 -> val = 2*code - 15
	for r := 0; r < M; r++ {
		row := w[r*K : (r+1)*K]
		var amax float32
		for k := 0; k < K; k++ {
			v := row[k]
			if v < 0 {
				v = -v
			}
			if v > amax {
				amax = v
			}
		}
		sc := amax / 15.0
		scales[r] = sc
		var inv float32
		if sc > 1e-12 {
			inv = 1.0 / sc
		}
		for k := 0; k < K; k++ {
			c := int(math.Round(float64((row[k]*inv + 15.0) * 0.5)))
			if c < 0 {
				c = 0
			} else if c > 15 {
				c = 15
			}
			qCode[r*K+k] = uint8(c)
		}
	}

	for t := 0; t < nTiles; t++ {
		r0 := t * TMACTileRows
		tileBase := t * nGroups * 64
		for g := 0; g < nGroups; g++ {
			k0 := g * 4
			gBase := tileBase + g*64
			for p := uint(0); p < 4; p++ {
				pBase := gBase + int(p)*16
				for i := 0; i < 16; i++ {
					var lo, hi uint8
					for j := uint(0); j < 4; j++ {
						lo |= ((qCode[(r0+i)*K+k0+int(j)] >> p) & 1) << j
						hi |= ((qCode[(r0+16+i)*K+k0+int(j)] >> p) & 1) << j
					}
					packed[pBase+i] = lo | (hi << 4)
				}
			}
		}
	}
	return packed, scales
}

// MatVecTMAC2Bit computes out[0:M] = W_2bit * x using T-MAC lookup-table accumulation (0 allocs!).
// Uses ARM64 NEON single-cycle TBL1_16B when running on arm64, with exact pure-Go fallback.
func MatVecTMAC2Bit(packed []byte, scales []float32, lut []int8, sx float32, M, K int, out []float32) {
	if matVecTMAC2BitFast(packed, scales, lut, sx, M, K, out) {
		return
	}
	nTiles := M / TMACTileRows
	nGroups := K / TMACGroupSize
	for t := 0; t < nTiles; t++ {
		var acc0, acc1 [32]int32
		tileBase := t * nGroups * 32
		for g := 0; g < nGroups; g++ {
			l := lut[g*16 : g*16+16]
			p0 := packed[tileBase+g*32 : tileBase+g*32+16]
			p1 := packed[tileBase+g*32+16 : tileBase+g*32+32]
			for i := 0; i < 16; i++ {
				b0 := p0[i]
				b1 := p1[i]
				acc0[i] += int32(l[b0&0xF])
				acc0[16+i] += int32(l[b0>>4])
				acc1[i] += int32(l[b1&0xF])
				acc1[16+i] += int32(l[b1>>4])
			}
		}
		r0 := t * TMACTileRows
		for i := 0; i < 32; i++ {
			out[r0+i] = float32(acc0[i]+2*acc1[i]) * scales[r0+i] * sx
		}
	}
}

// MatVecTMAC4Bit computes out[0:M] = W_4bit * x using T-MAC lookup-table accumulation (0 allocs!).
func MatVecTMAC4Bit(packed []byte, scales []float32, lut []int8, sx float32, M, K int, out []float32) {
	if matVecTMAC4BitFast(packed, scales, lut, sx, M, K, out) {
		return
	}
	nTiles := M / TMACTileRows
	nGroups := K / TMACGroupSize
	for t := 0; t < nTiles; t++ {
		var acc0, acc1, acc2, acc3 [32]int32
		tileBase := t * nGroups * 64
		for g := 0; g < nGroups; g++ {
			l := lut[g*16 : g*16+16]
			gBase := tileBase + g*64
			for i := 0; i < 16; i++ {
				b0 := packed[gBase+i]
				b1 := packed[gBase+16+i]
				b2 := packed[gBase+32+i]
				b3 := packed[gBase+48+i]
				acc0[i] += int32(l[b0&0xF])
				acc0[16+i] += int32(l[b0>>4])
				acc1[i] += int32(l[b1&0xF])
				acc1[16+i] += int32(l[b1>>4])
				acc2[i] += int32(l[b2&0xF])
				acc2[16+i] += int32(l[b2>>4])
				acc3[i] += int32(l[b3&0xF])
				acc3[16+i] += int32(l[b3>>4])
			}
		}
		r0 := t * TMACTileRows
		for i := 0; i < 32; i++ {
			out[r0+i] = float32(acc0[i]+2*acc1[i]+4*acc2[i]+8*acc3[i]) * scales[r0+i] * sx
		}
	}
}
