package kernel

import (
	"encoding/binary"
	"math"
	"unsafe"

	"github.com/cdlus/infer/internal/gguf"
)

func init() {
	// Register scalar baseline micro-kernels for every supported GGML quantization type
	// across multiple NR tile heights so the prober can always benchmark & fall back cleanly.
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "f32_scalar_nr1", WeightType: gguf.TypeF32, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 1,
		Fn: matVecF32ScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "f32_scalar_nr4", WeightType: gguf.TypeF32, InputMode: InputF32, Backend: BackendScalar, NR: 4, KAlign: 1,
		Fn: matVecF32ScalarNR4Tile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "f16_scalar_nr1", WeightType: gguf.TypeF16, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 1,
		Fn: matVecF16ScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q8_0_f32_scalar_nr1", WeightType: gguf.TypeQ8_0, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 32,
		Fn: matVecQ8_0F32ScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q8_0_q8_scalar_nr1", WeightType: gguf.TypeQ8_0, InputMode: InputQ8_0, Backend: BackendScalar, NR: 1, KAlign: 32,
		Fn: matVecQ8_0Q8_0ScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q4_0_q8_scalar_nr1", WeightType: gguf.TypeQ4_0, InputMode: InputQ8_0, Backend: BackendScalar, NR: 1, KAlign: 32,
		Fn: matVecQ4_0Q8_0ScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q5_0_q8_scalar_nr1", WeightType: gguf.TypeQ5_0, InputMode: InputQ8_0, Backend: BackendScalar, NR: 1, KAlign: 32,
		Fn: matVecQ5_0Q8_0ScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q4_k_q8k_scalar_nr1", WeightType: gguf.TypeQ4_K, InputMode: InputQ8_K, Backend: BackendScalar, NR: 1, KAlign: 256,
		Fn: matVecQ4_KQ8_KScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q5_k_q8k_scalar_nr1", WeightType: gguf.TypeQ5_K, InputMode: InputQ8_K, Backend: BackendScalar, NR: 1, KAlign: 256,
		Fn: matVecQ5_KQ8_KScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q6_k_q8k_scalar_nr1", WeightType: gguf.TypeQ6_K, InputMode: InputQ8_K, Backend: BackendScalar, NR: 1, KAlign: 256,
		Fn: matVecQ6_KQ8_KScalarTile,
	})
}

// QuantizeQ8_0 quantizes src[0:k] (k multiple of 32) into GGML Q8_0 blocks inside dst (size (k/32)*34 bytes).
// Performs 0 heap allocations.
func QuantizeQ8_0(src []float32, dst []byte) {
	nBlocks := len(src) / Q8_0BlockElems
	if nBlocks == 0 {
		return
	}
	if ActiveFeatures.HasNEON {
		quantizeQ8_0Fast(&src[0], &dst[0], nBlocks)
		return
	}
	QuantizeQ8_0Scalar(src, dst)
}

// RMSNormQuantQ8_0 fuses RMSNorm(x, w, eps) directly into Q8_0 quantization in dstQ8 without
// writing or re-reading an intermediate float32 buffer (0 allocs).
// Falls back to tmpBuf + RMSNormF32 + QuantizeQ8_0 on non-NEON or non-32-aligned lengths.
func RMSNormQuantQ8_0(dstQ8 []byte, tmpBuf, x, w []float32, eps float32) {
	if rmsNormQuantQ8_0Fast(dstQ8, x, w, eps) {
		return
	}
	RMSNormF32(tmpBuf, x, w, eps)
	QuantizeQ8_0(tmpBuf, dstQ8)
}

// QuantizeQ8_0Scalar is the portable zero-alloc Q8_0 activation quantizer.
func QuantizeQ8_0Scalar(src []float32, dst []byte) {
	nBlocks := len(src) / Q8_0BlockElems
	for b := 0; b < nBlocks; b++ {
		s := src[b*32 : b*32+32]
		var amax float32
		for i := 0; i < 32; i++ {
			v := s[i]
			if v < 0 {
				v = -v
			}
			if v > amax {
				amax = v
			}
		}
		d := amax / 127.0
		var id float32
		if d != 0 {
			id = 1.0 / d
		}
		off := b * Q8_0BlockBytes
		binary.LittleEndian.PutUint16(dst[off:off+2], F32ToF16(d))
		qs := dst[off+2 : off+34]
		for i := 0; i < 32; i++ {
			v := s[i] * id
			var q int32
			if v >= 0 {
				q = int32(v + 0.5)
			} else {
				q = int32(v - 0.5)
			}
			if q > 127 {
				q = 127
			} else if q < -127 {
				q = -127
			}
			qs[i] = byte(int8(q))
		}
	}
}

// QuantizeQ8_K quantizes src[0:k] (k multiple of 256) into GGML Q8_K super-blocks inside dst (size (k/256)*292 bytes).
// Uses ARM64 NEON assembly when available, otherwise falls back to QuantizeQ8_KScalar.
// Performs 0 heap allocations.
func QuantizeQ8_K(src []float32, dst []byte) {
	nBlocks := len(src) / Q8_KBlockElems
	if nBlocks <= 0 {
		return
	}
	if ActiveFeatures.HasNEON {
		quantizeQ8_KFast(&src[0], &dst[0], nBlocks)
		return
	}
	QuantizeQ8_KScalar(src, dst)
}

// QuantizeQ8_KScalar is the portable reference implementation matching llama.cpp quantize_row_q8_K_ref.
func QuantizeQ8_KScalar(src []float32, dst []byte) {
	nBlocks := len(src) / Q8_KBlockElems
	for b := 0; b < nBlocks; b++ {
		s := src[b*256 : b*256+256]
		var maxVal float32
		var amax float32
		for i := 0; i < 256; i++ {
			v := s[i]
			av := v
			if av < 0 {
				av = -av
			}
			if av > amax {
				amax = av
				maxVal = v
			}
		}
		off := b * Q8_KBlockBytes
		if amax == 0 {
			clear(dst[off : off+Q8_KBlockBytes])
			continue
		}
		iscale := -127.0 / maxVal
		d := 1.0 / iscale
		binary.LittleEndian.PutUint32(dst[off:off+4], math.Float32bits(d))
		qs := dst[off+4 : off+260]
		bsumsOff := off + 260

		for j := 0; j < 16; j++ {
			var bsum int16
			base := j * 16
			for i := 0; i < 16; i++ {
				v := s[base+i] * iscale
				var q int32
				if v >= 0 {
					q = int32(v + 0.5)
				} else {
					q = int32(v - 0.5)
				}
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				qs[base+i] = byte(int8(q))
				bsum += int16(q)
			}
			binary.LittleEndian.PutUint16(dst[bsumsOff+j*2:bsumsOff+j*2+2], uint16(bsum))
		}
	}
}

// DequantizeRow decodes a single row of any supported GGUF weight format into dst[0:k].
// Used for zero-alloc token embedding lookup and reference validation.
func DequantizeRow(t gguf.GGMLType, rowBytes []byte, dst []float32) {
	k := len(dst)
	switch t {
	case gguf.TypeF32:
		src := unsafe.Slice((*float32)(unsafe.Pointer(&rowBytes[0])), k)
		copy(dst, src)
	case gguf.TypeF16:
		for i := 0; i < k; i++ {
			dst[i] = F16ToF32(binary.LittleEndian.Uint16(rowBytes[i*2 : i*2+2]))
		}
	case gguf.TypeBF16:
		for i := 0; i < k; i++ {
			u := uint32(binary.LittleEndian.Uint16(rowBytes[i*2:i*2+2])) << 16
			dst[i] = math.Float32frombits(u)
		}
	case gguf.TypeQ8_0:
		nb := k / 32
		for b := 0; b < nb; b++ {
			off := b * Q8_0BlockBytes
			d := F16ToF32(binary.LittleEndian.Uint16(rowBytes[off : off+2]))
			qs := rowBytes[off+2 : off+34]
			base := b * 32
			for i := 0; i < 32; i++ {
				dst[base+i] = d * float32(int8(qs[i]))
			}
		}
	case gguf.TypeQ4_0:
		nb := k / 32
		for b := 0; b < nb; b++ {
			off := b * Q4_0BlockBytes
			d := F16ToF32(binary.LittleEndian.Uint16(rowBytes[off : off+2]))
			qs := rowBytes[off+2 : off+18]
			base := b * 32
			for i := 0; i < 16; i++ {
				v := qs[i]
				dst[base+i] = d * float32(int8(v&0x0F)-8)
				dst[base+16+i] = d * float32(int8(v>>4)-8)
			}
		}
	case gguf.TypeQ5_0:
		nb := k / 32
		for b := 0; b < nb; b++ {
			off := b * Q5_0BlockBytes
			d := F16ToF32(binary.LittleEndian.Uint16(rowBytes[off : off+2]))
			qh := binary.LittleEndian.Uint32(rowBytes[off+2 : off+6])
			qs := rowBytes[off+6 : off+22]
			base := b * 32
			for i := 0; i < 16; i++ {
				v := qs[i]
				xh0 := uint8(((qh >> uint(i)) & 1) << 4)
				xh1 := uint8((qh >> uint(i+12)) & 0x10)
				dst[base+i] = d * float32(int8((v&0x0F)|xh0)-16)
				dst[base+16+i] = d * float32(int8((v>>4)|xh1)-16)
			}
		}
	case gguf.TypeQ4_1:
		dequantizeQ4_1(rowBytes, dst)
	case gguf.TypeQ5_1:
		dequantizeQ5_1(rowBytes, dst)
	case gguf.TypeQ2_K:
		dequantizeQ2_K(rowBytes, dst)
	case gguf.TypeQ3_K:
		dequantizeQ3_K(rowBytes, dst)
	case gguf.TypeQ4_K:
		dequantizeQ4_K(rowBytes, dst)
	case gguf.TypeQ5_K:
		dequantizeQ5_K(rowBytes, dst)
	case gguf.TypeQ6_K:
		dequantizeQ6_K(rowBytes, dst)
	case gguf.TypeIQ4_NL:
		dequantizeIQ4_NL(rowBytes, dst)
	case gguf.TypeIQ4_XS:
		dequantizeIQ4_XS(rowBytes, dst)
	default:
		panic("unsupported ggml type for DequantizeRow: " + t.String())
	}
}

// unpackScaleMinK4 extracts the 6-bit scale and min for sub-block j in [0..7] from Q4_K/Q5_K scales[12].
//
//go:inline
func unpackScaleMinK4(j int, scales []byte) (sc, m uint8) {
	if j < 4 {
		sc = scales[j] & 63
		m = scales[j+4] & 63
	} else {
		sc = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
		m = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
	}
	return sc, m
}

func dequantizeQ4_K(rowBytes []byte, dst []float32) {
	nb := len(dst) / Q4_KBlockElems
	for b := 0; b < nb; b++ {
		blk := rowBytes[b*Q4_KBlockBytes : (b+1)*Q4_KBlockBytes]
		d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		dmin := F16ToF32(binary.LittleEndian.Uint16(blk[2:4]))
		scales := blk[4:16]
		qs := blk[16:144]

		outBase := b * 256
		is := 0
		for chunk := 0; chunk < 4; chunk++ {
			sc1, m1 := unpackScaleMinK4(is, scales)
			sc2, m2 := unpackScaleMinK4(is+1, scales)
			d1 := d * float32(sc1)
			min1 := dmin * float32(m1)
			d2 := d * float32(sc2)
			min2 := dmin * float32(m2)
			q := qs[chunk*32 : chunk*32+32]
			o := outBase + chunk*64
			for l := 0; l < 32; l++ {
				v := q[l]
				dst[o+l] = d1*float32(v&0x0F) - min1
				dst[o+32+l] = d2*float32(v>>4) - min2
			}
			is += 2
		}
	}
}

func dequantizeQ5_K(rowBytes []byte, dst []float32) {
	nb := len(dst) / Q5_KBlockElems
	for b := 0; b < nb; b++ {
		blk := rowBytes[b*Q5_KBlockBytes : (b+1)*Q5_KBlockBytes]
		d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		dmin := F16ToF32(binary.LittleEndian.Uint16(blk[2:4]))
		scales := blk[4:16]
		qh := blk[16:48]
		qs := blk[48:176]

		outBase := b * 256
		is := 0
		var u1 uint8 = 1
		var u2 uint8 = 2
		for chunk := 0; chunk < 4; chunk++ {
			sc1, m1 := unpackScaleMinK4(is, scales)
			sc2, m2 := unpackScaleMinK4(is+1, scales)
			d1 := d * float32(sc1)
			min1 := dmin * float32(m1)
			d2 := d * float32(sc2)
			min2 := dmin * float32(m2)
			q := qs[chunk*32 : chunk*32+32]
			o := outBase + chunk*64
			for l := 0; l < 32; l++ {
				v := q[l]
				h := qh[l]
				hi1 := uint8(0)
				if h&u1 != 0 {
					hi1 = 16
				}
				hi2 := uint8(0)
				if h&u2 != 0 {
					hi2 = 16
				}
				dst[o+l] = d1*float32((v&0x0F)|hi1) - min1
				dst[o+32+l] = d2*float32((v>>4)|hi2) - min2
			}
			is += 2
			u1 <<= 2
			u2 <<= 2
		}
	}
}

func dequantizeQ6_K(rowBytes []byte, dst []float32) {
	nb := len(dst) / Q6_KBlockElems
	for b := 0; b < nb; b++ {
		blk := rowBytes[b*Q6_KBlockBytes : (b+1)*Q6_KBlockBytes]
		qlAll := blk[0:128]
		qhAll := blk[128:192]
		scAll := blk[192:208]
		d := F16ToF32(binary.LittleEndian.Uint16(blk[208:210]))

		outBase := b * 256
		for half := 0; half < 2; half++ {
			ql := qlAll[half*64 : half*64+64]
			qh := qhAll[half*32 : half*32+32]
			sc := scAll[half*8 : half*8+8]
			o := outBase + half*128
			for l := 0; l < 32; l++ {
				is := l / 16
				h := qh[l]
				q1 := int8((ql[l]&0x0F)|(((h>>0)&3)<<4)) - 32
				q2 := int8((ql[l+32]&0x0F)|(((h>>2)&3)<<4)) - 32
				q3 := int8((ql[l]>>4)|(((h>>4)&3)<<4)) - 32
				q4 := int8((ql[l+32]>>4)|(((h>>6)&3)<<4)) - 32
				dst[o+l+0] = d * float32(int8(sc[is+0])) * float32(q1)
				dst[o+l+32] = d * float32(int8(sc[is+2])) * float32(q2)
				dst[o+l+64] = d * float32(int8(sc[is+4])) * float32(q3)
				dst[o+l+96] = d * float32(int8(sc[is+6])) * float32(q4)
			}
		}
	}
}

// =========================================================================
// Scalar Reference Micro-Kernels (Portable, Exact, Zero-Alloc)
// =========================================================================

func matVecF32ScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	for r := 0; r < nr; r++ {
		w := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[r*wRowBytes])), k)
		var s0, s1, s2, s3 float32
		i := 0
		for ; i+3 < k; i += 4 {
			s0 += w[i] * xF32[i]
			s1 += w[i+1] * xF32[i+1]
			s2 += w[i+2] * xF32[i+2]
			s3 += w[i+3] * xF32[i+3]
		}
		sum := (s0 + s1) + (s2 + s3)
		for ; i < k; i++ {
			sum += w[i] * xF32[i]
		}
		out[r] = sum
	}
}

func matVecF32ScalarNR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	if nr < 4 {
		matVecF32ScalarTile(wRow0, wRowBytes, xF32, nil, k, out, nr)
		return
	}
	w0 := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[0])), k)
	w1 := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[wRowBytes])), k)
	w2 := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[2*wRowBytes])), k)
	w3 := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[3*wRowBytes])), k)
	var s0, s1, s2, s3 float32
	for i := 0; i < k; i++ {
		xv := xF32[i]
		s0 += w0[i] * xv
		s1 += w1[i] * xv
		s2 += w2[i] * xv
		s3 += w3[i] * xv
	}
	out[0] = s0
	out[1] = s1
	out[2] = s2
	out[3] = s3
}

func matVecF16ScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes : r*wRowBytes+k*2]
		var sum float32
		for i := 0; i < k; i++ {
			h := binary.LittleEndian.Uint16(row[i*2 : i*2+2])
			sum += F16ToF32(h) * xF32[i]
		}
		out[r] = sum
	}
}

func matVecQ8_0F32ScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	nb := k / 32
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			off := b * Q8_0BlockBytes
			d := F16ToF32(binary.LittleEndian.Uint16(row[off : off+2]))
			qs := row[off+2 : off+34]
			x := xF32[b*32 : b*32+32]
			var s float32
			for i := 0; i < 32; i++ {
				s += float32(int8(qs[i])) * x[i]
			}
			total += d * s
		}
		out[r] = total
	}
}

func matVecQ8_0Q8_0ScalarTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			off := b * Q8_0BlockBytes
			dw := F16ToF32(binary.LittleEndian.Uint16(row[off : off+2]))
			dx := F16ToF32(binary.LittleEndian.Uint16(xQuant[off : off+2]))
			qw := row[off+2 : off+34]
			qx := xQuant[off+2 : off+34]
			var isum int32
			for i := 0; i < 32; i++ {
				isum += int32(int8(qw[i])) * int32(int8(qx[i]))
			}
			total += dw * dx * float32(isum)
		}
		out[r] = total
	}
}

func matVecQ4_0Q8_0ScalarTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			wo := b * Q4_0BlockBytes
			xo := b * Q8_0BlockBytes
			dw := F16ToF32(binary.LittleEndian.Uint16(row[wo : wo+2]))
			dx := F16ToF32(binary.LittleEndian.Uint16(xQuant[xo : xo+2]))
			qw := row[wo+2 : wo+18]
			qx := xQuant[xo+2 : xo+34]
			var isum int32
			for i := 0; i < 16; i++ {
				v := qw[i]
				q0 := int32(v&0x0F) - 8
				q1 := int32(v>>4) - 8
				isum += q0*int32(int8(qx[i])) + q1*int32(int8(qx[i+16]))
			}
			total += dw * dx * float32(isum)
		}
		out[r] = total
	}
}

func matVecQ5_0Q8_0ScalarTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / 32
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			wo := b * Q5_0BlockBytes
			xo := b * Q8_0BlockBytes
			dw := F16ToF32(binary.LittleEndian.Uint16(row[wo : wo+2]))
			qh := binary.LittleEndian.Uint32(row[wo+2 : wo+6])
			dx := F16ToF32(binary.LittleEndian.Uint16(xQuant[xo : xo+2]))
			qw := row[wo+6 : wo+22]
			qx := xQuant[xo+2 : xo+34]
			var isum int32
			for i := 0; i < 16; i++ {
				v := qw[i]
				xh0 := int32(((qh >> uint(i)) & 1) << 4)
				xh1 := int32((qh >> uint(i+12)) & 0x10)
				q0 := (int32(v&0x0F) | xh0) - 16
				q1 := (int32(v>>4) | xh1) - 16
				isum += q0*int32(int8(qx[i])) + q1*int32(int8(qx[i+16]))
			}
			total += dw * dx * float32(isum)
		}
		out[r] = total
	}
}

func matVecQ4_KQ8_KScalarTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q4_KBlockElems
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			wb := row[b*Q4_KBlockBytes : (b+1)*Q4_KBlockBytes]
			xb := xQuant[b*Q8_KBlockBytes : (b+1)*Q8_KBlockBytes]

			dw := F16ToF32(binary.LittleEndian.Uint16(wb[0:2]))
			dmin := F16ToF32(binary.LittleEndian.Uint16(wb[2:4]))
			scales := wb[4:16]
			qw := wb[16:144]

			dx := math.Float32frombits(binary.LittleEndian.Uint32(xb[0:4]))
			qx := xb[4:260]
			bsums := xb[260:292]

			var sumSc int32
			var sumMin int32
			for chunk := 0; chunk < 4; chunk++ {
				j0 := chunk * 2
				j1 := j0 + 1
				sc0, m0 := unpackScaleMinK4(j0, scales)
				sc1, m1 := unpackScaleMinK4(j1, scales)

				// Min contribution from precomputed bsums (2×16 elements = 32 elements)
				bs0 := int32(int16(binary.LittleEndian.Uint16(bsums[j0*4:j0*4+2]))) +
					int32(int16(binary.LittleEndian.Uint16(bsums[j0*4+2:j0*4+4])))
				bs1 := int32(int16(binary.LittleEndian.Uint16(bsums[j1*4:j1*4+2]))) +
					int32(int16(binary.LittleEndian.Uint16(bsums[j1*4+2:j1*4+4])))
				sumMin += int32(m0)*bs0 + int32(m1)*bs1

				q := qw[chunk*32 : chunk*32+32]
				x0 := qx[chunk*64 : chunk*64+32]
				x1 := qx[chunk*64+32 : chunk*64+64]
				var s0, s1 int32
				for l := 0; l < 32; l++ {
					v := q[l]
					s0 += int32(v&0x0F) * int32(int8(x0[l]))
					s1 += int32(v>>4) * int32(int8(x1[l]))
				}
				sumSc += int32(sc0)*s0 + int32(sc1)*s1
			}
			total += dx * (dw*float32(sumSc) - dmin*float32(sumMin))
		}
		out[r] = total
	}
}

func matVecQ5_KQ8_KScalarTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q5_KBlockElems
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			wb := row[b*Q5_KBlockBytes : (b+1)*Q5_KBlockBytes]
			xb := xQuant[b*Q8_KBlockBytes : (b+1)*Q8_KBlockBytes]

			dw := F16ToF32(binary.LittleEndian.Uint16(wb[0:2]))
			dmin := F16ToF32(binary.LittleEndian.Uint16(wb[2:4]))
			scales := wb[4:16]
			qh := wb[16:48]
			qw := wb[48:176]

			dx := math.Float32frombits(binary.LittleEndian.Uint32(xb[0:4]))
			qx := xb[4:260]
			bsums := xb[260:292]

			var sumSc int32
			var sumMin int32
			var u1 uint8 = 1
			var u2 uint8 = 2
			for chunk := 0; chunk < 4; chunk++ {
				j0 := chunk * 2
				j1 := j0 + 1
				sc0, m0 := unpackScaleMinK4(j0, scales)
				sc1, m1 := unpackScaleMinK4(j1, scales)

				bs0 := int32(int16(binary.LittleEndian.Uint16(bsums[j0*4:j0*4+2]))) +
					int32(int16(binary.LittleEndian.Uint16(bsums[j0*4+2:j0*4+4])))
				bs1 := int32(int16(binary.LittleEndian.Uint16(bsums[j1*4:j1*4+2]))) +
					int32(int16(binary.LittleEndian.Uint16(bsums[j1*4+2:j1*4+4])))
				sumMin += int32(m0)*bs0 + int32(m1)*bs1

				q := qw[chunk*32 : chunk*32+32]
				x0 := qx[chunk*64 : chunk*64+32]
				x1 := qx[chunk*64+32 : chunk*64+64]
				var s0, s1 int32
				for l := 0; l < 32; l++ {
					v := q[l]
					h := qh[l]
					hi0 := int32(0)
					if h&u1 != 0 {
						hi0 = 16
					}
					hi1 := int32(0)
					if h&u2 != 0 {
						hi1 = 16
					}
					s0 += (int32(v&0x0F) | hi0) * int32(int8(x0[l]))
					s1 += (int32(v>>4) | hi1) * int32(int8(x1[l]))
				}
				sumSc += int32(sc0)*s0 + int32(sc1)*s1
				u1 <<= 2
				u2 <<= 2
			}
			total += dx * (dw*float32(sumSc) - dmin*float32(sumMin))
		}
		out[r] = total
	}
}

func matVecQ6_KQ8_KScalarTile(wRow0 []byte, wRowBytes int, _ []float32, xQuant []byte, k int, out []float32, nr int) {
	nb := k / Q6_KBlockElems
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			wb := row[b*Q6_KBlockBytes : (b+1)*Q6_KBlockBytes]
			xb := xQuant[b*Q8_KBlockBytes : (b+1)*Q8_KBlockBytes]

			qlAll := wb[0:128]
			qhAll := wb[128:192]
			scAll := wb[192:208]
			dw := F16ToF32(binary.LittleEndian.Uint16(wb[208:210]))

			dx := math.Float32frombits(binary.LittleEndian.Uint32(xb[0:4]))
			qxAll := xb[4:260]

			var blockSum int32
			for half := 0; half < 2; half++ {
				ql := qlAll[half*64 : half*64+64]
				qh := qhAll[half*32 : half*32+32]
				sc := scAll[half*8 : half*8+8]
				qx := qxAll[half*128 : half*128+128]

				for l := 0; l < 16; l++ {
					// Sub-block 0..15 (is=0)
					h0 := qh[l]
					q0 := int32((ql[l]&0x0F)|(((h0>>0)&3)<<4)) - 32
					q2 := int32((ql[l+32]&0x0F)|(((h0>>2)&3)<<4)) - 32
					q4 := int32((ql[l]>>4)|(((h0>>4)&3)<<4)) - 32
					q6 := int32((ql[l+32]>>4)|(((h0>>6)&3)<<4)) - 32
					blockSum += int32(int8(sc[0])) * q0 * int32(int8(qx[l]))
					blockSum += int32(int8(sc[2])) * q2 * int32(int8(qx[l+32]))
					blockSum += int32(int8(sc[4])) * q4 * int32(int8(qx[l+64]))
					blockSum += int32(int8(sc[6])) * q6 * int32(int8(qx[l+96]))

					// Sub-block 16..31 (is=1)
					l1 := l + 16
					h1 := qh[l1]
					q1 := int32((ql[l1]&0x0F)|(((h1>>0)&3)<<4)) - 32
					q3 := int32((ql[l1+32]&0x0F)|(((h1>>2)&3)<<4)) - 32
					q5 := int32((ql[l1]>>4)|(((h1>>4)&3)<<4)) - 32
					q7 := int32((ql[l1+32]>>4)|(((h1>>6)&3)<<4)) - 32
					blockSum += int32(int8(sc[1])) * q1 * int32(int8(qx[l1]))
					blockSum += int32(int8(sc[3])) * q3 * int32(int8(qx[l1+32]))
					blockSum += int32(int8(sc[5])) * q5 * int32(int8(qx[l1+64]))
					blockSum += int32(int8(sc[7])) * q7 * int32(int8(qx[l1+96]))
				}
			}
			total += dw * dx * float32(blockSum)
		}
		out[r] = total
	}
}
