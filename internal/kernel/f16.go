package kernel

import "math"

// f16ToF32LUT holds the exact IEEE 754 binary16 -> binary32 conversion for all 65,536 half values.
// Initialized once at package init; lookups are branchless and perform 0 allocations.
var f16ToF32LUT [65536]float32

func init() {
	for i := 0; i < 65536; i++ {
		f16ToF32LUT[i] = f16ToF32Exact(uint16(i))
	}
}

// F16ToF32 converts an IEEE 754 binary16 value to float32 via the precomputed table.
//
//go:inline
func F16ToF32(h uint16) float32 {
	return f16ToF32LUT[h]
}

func f16ToF32Exact(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1F
	frac := uint32(h) & 0x3FF

	switch exp {
	case 0:
		if frac == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal half -> normal float32
		e := uint32(127 - 14)
		for (frac & 0x400) == 0 {
			frac <<= 1
			e--
		}
		frac &= 0x3FF
		return math.Float32frombits(sign | (e << 23) | (frac << 13))
	case 31:
		if frac == 0 {
			return math.Float32frombits(sign | 0x7F800000)
		}
		return math.Float32frombits(sign | 0x7FC00000 | (frac << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (frac << 13))
	}
}

// F32ToF16 converts a float32 to IEEE 754 binary16 (round-to-nearest-even).
func F32ToF16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127
	frac := bits & 0x7FFFFF

	if exp == 128 { // Inf / NaN
		if frac != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	}
	if exp > 15 {
		return sign | 0x7C00 // overflow -> Inf
	}
	if exp < -24 {
		return sign // underflow -> 0
	}
	if exp < -14 {
		// Subnormal
		frac |= 0x800000
		shift := uint(-14 - exp + 13)
		round := uint32(1) << (shift - 1)
		return sign | uint16((frac+round)>>shift)
	}
	// Normal with round-to-nearest-even
	e := uint16(exp+15) << 10
	roundBit := uint32(0x1000)
	if (frac&0x1FFF) > roundBit || ((frac&0x1FFF) == roundBit && (frac&0x2000) != 0) {
		frac += 0x2000
		if frac&0x800000 != 0 {
			frac = 0
			e += 0x0400
			if e >= 0x7C00 {
				return sign | 0x7C00
			}
		}
	}
	return sign | e | uint16(frac>>13)
}

// DequantU16ToF16 converts symmetric UFIXED_POINT_16 bytes ((int32(q)-32768)*scale) into
// little-endian IEEE 754 binary16 bytes using hardware ARM64 NEON FCVTN when available (0 allocs).
func DequantU16ToF16(dst, src []byte, scale float32) {
	if len(src) < 2 || len(dst) < len(src) {
		return
	}
	dequantU16ToF16Fast(dst, src, scale)
}

// DequantU16InterleaveToF16 converts halfLen symmetric UFIXED_POINT_16 pairs from
// (srcEven, srcOdd) into interleaved IEEE 754 binary16 [e0, o0, e1, o1, ...] (0 allocs).
func DequantU16InterleaveToF16(dst, srcEven, srcOdd []byte, scale float32, halfLen int) {
	if halfLen <= 0 || len(srcEven) < halfLen*2 || len(srcOdd) < halfLen*2 || len(dst) < halfLen*4 {
		return
	}
	dequantU16InterleaveToF16Fast(dst, srcEven, srcOdd, scale, halfLen)
}
