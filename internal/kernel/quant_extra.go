package kernel

import (
	"encoding/binary"
	"math"

	"github.com/cdlus/infer/internal/gguf"
)

// KValuesIQ4NL is the official llama.cpp 16-entry non-linear quantization codebook for IQ4_NL / IQ4_XS.
var KValuesIQ4NL = [16]int8{
	-127, -104, -83, -65, -49, -35, -22, -10,
	1, 13, 25, 38, 53, 69, 89, 113,
}

func init() {
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "bf16_scalar_nr1", WeightType: gguf.TypeBF16, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 1,
		Fn: matVecBF16ScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q4_1_f32_scalar_nr1", WeightType: gguf.TypeQ4_1, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 32,
		Fn: matVecQ4_1ScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q5_1_f32_scalar_nr1", WeightType: gguf.TypeQ5_1, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 32,
		Fn: matVecQ5_1ScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q2_k_f32_scalar_nr1", WeightType: gguf.TypeQ2_K, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 256,
		Fn: matVecQ2_KScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "q3_k_f32_scalar_nr1", WeightType: gguf.TypeQ3_K, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 256,
		Fn: matVecQ3_KScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "iq4_nl_f32_scalar_nr1", WeightType: gguf.TypeIQ4_NL, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 32,
		Fn: matVecIQ4_NLScalarTile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "iq4_xs_f32_scalar_nr1", WeightType: gguf.TypeIQ4_XS, InputMode: InputF32, Backend: BackendScalar, NR: 1, KAlign: 256,
		Fn: matVecIQ4_XSScalarTile,
	})
}

func dequantizeQ4_1(rowBytes []byte, dst []float32) {
	nb := len(dst) / 32
	for b := 0; b < nb; b++ {
		blk := rowBytes[b*20 : (b+1)*20]
		d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		m := F16ToF32(binary.LittleEndian.Uint16(blk[2:4]))
		qs := blk[4:20]
		base := b * 32
		for j := 0; j < 16; j++ {
			v := qs[j]
			dst[base+j] = d*float32(v&0x0F) + m
			dst[base+16+j] = d*float32(v>>4) + m
		}
	}
}

func dequantizeQ5_1(rowBytes []byte, dst []float32) {
	nb := len(dst) / 32
	for b := 0; b < nb; b++ {
		blk := rowBytes[b*24 : (b+1)*24]
		d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		m := F16ToF32(binary.LittleEndian.Uint16(blk[2:4]))
		qh := binary.LittleEndian.Uint32(blk[4:8])
		qs := blk[8:24]
		base := b * 32
		for j := 0; j < 16; j++ {
			v := qs[j]
			x0 := uint32(v&0x0F) | (((qh >> uint(j)) & 1) << 4)
			x1 := uint32(v>>4) | (((qh >> uint(j+16)) & 1) << 4)
			dst[base+j] = d*float32(x0) + m
			dst[base+16+j] = d*float32(x1) + m
		}
	}
}

func dequantizeQ2_K(rowBytes []byte, dst []float32) {
	nb := len(dst) / 256
	for b := 0; b < nb; b++ {
		blk := rowBytes[b*84 : (b+1)*84]
		scales := blk[0:16]
		qs := blk[16:80]
		d := F16ToF32(binary.LittleEndian.Uint16(blk[80:82]))
		dmin := F16ToF32(binary.LittleEndian.Uint16(blk[82:84]))

		outIdx := b * 256
		is := 0
		for half := 0; half < 2; half++ {
			q := qs[half*32 : half*32+32]
			for shift := uint(0); shift < 8; shift += 2 {
				sc0 := scales[is]
				is++
				dl := d * float32(sc0&0x0F)
				ml := dmin * float32(sc0>>4)
				for l := 0; l < 16; l++ {
					dst[outIdx] = dl*float32((q[l]>>shift)&3) - ml
					outIdx++
				}
				sc1 := scales[is]
				is++
				dl = d * float32(sc1&0x0F)
				ml = dmin * float32(sc1>>4)
				for l := 16; l < 32; l++ {
					dst[outIdx] = dl*float32((q[l]>>shift)&3) - ml
					outIdx++
				}
			}
		}
	}
}

func unpackQ3KScales(scales []byte) [16]int8 {
	const kmask1 uint32 = 0x03030303
	const kmask2 uint32 = 0x0f0f0f0f
	a0 := binary.LittleEndian.Uint32(scales[0:4])
	a1 := binary.LittleEndian.Uint32(scales[4:8])
	tmp := binary.LittleEndian.Uint32(scales[8:12])

	var aux [4]uint32
	aux[0] = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4)
	aux[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
	aux[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
	aux[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)

	var out [16]int8
	for w := 0; w < 4; w++ {
		v := aux[w]
		out[w*4+0] = int8(int32(v&0xFF) - 32)
		out[w*4+1] = int8(int32((v>>8)&0xFF) - 32)
		out[w*4+2] = int8(int32((v>>16)&0xFF) - 32)
		out[w*4+3] = int8(int32((v>>24)&0xFF) - 32)
	}
	return out
}

func dequantizeQ3_K(rowBytes []byte, dst []float32) {
	nb := len(dst) / 256
	for b := 0; b < nb; b++ {
		blk := rowBytes[b*110 : (b+1)*110]
		hmask := blk[0:32]
		qs := blk[32:96]
		sc := unpackQ3KScales(blk[96:108])
		dAll := F16ToF32(binary.LittleEndian.Uint16(blk[108:110]))

		outIdx := b * 256
		is := 0
		var m uint8 = 1
		for half := 0; half < 2; half++ {
			q := qs[half*32 : half*32+32]
			for shift := uint(0); shift < 8; shift += 2 {
				dl := dAll * float32(sc[is])
				is++
				for l := 0; l < 16; l++ {
					qv := int32((q[l] >> shift) & 3)
					if hmask[l]&m == 0 {
						qv -= 4
					}
					dst[outIdx] = dl * float32(qv)
					outIdx++
				}
				dl = dAll * float32(sc[is])
				is++
				for l := 16; l < 32; l++ {
					qv := int32((q[l] >> shift) & 3)
					if hmask[l]&m == 0 {
						qv -= 4
					}
					dst[outIdx] = dl * float32(qv)
					outIdx++
				}
				m <<= 1
			}
		}
	}
}

func dequantizeIQ4_NL(rowBytes []byte, dst []float32) {
	nb := len(dst) / 32
	for b := 0; b < nb; b++ {
		blk := rowBytes[b*18 : (b+1)*18]
		d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		qs := blk[2:18]
		base := b * 32
		for j := 0; j < 16; j++ {
			v := qs[j]
			dst[base+j] = d * float32(KValuesIQ4NL[v&0x0F])
			dst[base+16+j] = d * float32(KValuesIQ4NL[v>>4])
		}
	}
}

func dequantizeIQ4_XS(rowBytes []byte, dst []float32) {
	nb := len(dst) / 256
	for b := 0; b < nb; b++ {
		blk := rowBytes[b*136 : (b+1)*136]
		d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
		scalesH := binary.LittleEndian.Uint16(blk[2:4])
		scalesL := blk[4:8]
		qs := blk[8:136]
		base := b * 256
		for ib := 0; ib < 8; ib++ {
			ls := ((scalesL[ib/2] >> uint(4*(ib%2))) & 0x0F) | uint8(((scalesH>>uint(2*ib))&3)<<4)
			dl := d * float32(int(ls)-32)
			q := qs[ib*16 : (ib+1)*16]
			o := base + ib*32
			for j := 0; j < 16; j++ {
				v := q[j]
				dst[o+j] = dl * float32(KValuesIQ4NL[v&0x0F])
				dst[o+16+j] = dl * float32(KValuesIQ4NL[v>>4])
			}
		}
	}
}

// ---- Zero-Allocation Portable CPU Micro-Kernels for Extended Quantization Formats ----

func matVecBF16ScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var sum float32
		for i := 0; i < k; i++ {
			w := math.Float32frombits(uint32(binary.LittleEndian.Uint16(row[i*2:i*2+2])) << 16)
			sum += w * xF32[i]
		}
		out[r] = sum
	}
}

func matVecQ4_1ScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	nb := k / 32
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			blk := row[b*20:]
			d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			m := F16ToF32(binary.LittleEndian.Uint16(blk[2:4]))
			qs := blk[4:20]
			x := xF32[b*32:]
			var s, sumX float32
			for j := 0; j < 16; j++ {
				v := qs[j]
				x0, x1 := x[j], x[16+j]
				s += float32(v&0x0F)*x0 + float32(v>>4)*x1
				sumX += x0 + x1
			}
			total += d*s + m*sumX
		}
		out[r] = total
	}
}

func matVecQ5_1ScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	nb := k / 32
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			blk := row[b*24:]
			d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			m := F16ToF32(binary.LittleEndian.Uint16(blk[2:4]))
			qh := binary.LittleEndian.Uint32(blk[4:8])
			qs := blk[8:24]
			x := xF32[b*32:]
			var s, sumX float32
			for j := 0; j < 16; j++ {
				v := qs[j]
				x0, x1 := x[j], x[16+j]
				w0 := float32(uint32(v&0x0F) | (((qh >> uint(j)) & 1) << 4))
				w1 := float32(uint32(v>>4) | (((qh >> uint(j+16)) & 1) << 4))
				s += w0*x0 + w1*x1
				sumX += x0 + x1
			}
			total += d*s + m*sumX
		}
		out[r] = total
	}
}

func matVecQ2_KScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	nb := k / 256
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			blk := row[b*84:]
			scales := blk[0:16]
			qs := blk[16:80]
			d := F16ToF32(binary.LittleEndian.Uint16(blk[80:82]))
			dmin := F16ToF32(binary.LittleEndian.Uint16(blk[82:84]))
			xIdx := b * 256
			is := 0
			for half := 0; half < 2; half++ {
				q := qs[half*32:]
				for shift := uint(0); shift < 8; shift += 2 {
					sc0 := scales[is]
					is++
					var s0, sx0 float32
					for l := 0; l < 16; l++ {
						xv := xF32[xIdx]
						xIdx++
						s0 += float32((q[l]>>shift)&3) * xv
						sx0 += xv
					}
					total += d*float32(sc0&0x0F)*s0 - dmin*float32(sc0>>4)*sx0

					sc1 := scales[is]
					is++
					var s1, sx1 float32
					for l := 16; l < 32; l++ {
						xv := xF32[xIdx]
						xIdx++
						s1 += float32((q[l]>>shift)&3) * xv
						sx1 += xv
					}
					total += d*float32(sc1&0x0F)*s1 - dmin*float32(sc1>>4)*sx1
				}
			}
		}
		out[r] = total
	}
}

func matVecQ3_KScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	nb := k / 256
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			blk := row[b*110:]
			hmask := blk[0:32]
			qs := blk[32:96]
			sc := unpackQ3KScales(blk[96:108])
			dAll := F16ToF32(binary.LittleEndian.Uint16(blk[108:110]))
			xIdx := b * 256
			is := 0
			var m uint8 = 1
			for half := 0; half < 2; half++ {
				q := qs[half*32:]
				for shift := uint(0); shift < 8; shift += 2 {
					var s0 float32
					for l := 0; l < 16; l++ {
						qv := int32((q[l] >> shift) & 3)
						if hmask[l]&m == 0 {
							qv -= 4
						}
						s0 += float32(qv) * xF32[xIdx]
						xIdx++
					}
					total += dAll * float32(sc[is]) * s0
					is++
					var s1 float32
					for l := 16; l < 32; l++ {
						qv := int32((q[l] >> shift) & 3)
						if hmask[l]&m == 0 {
							qv -= 4
						}
						s1 += float32(qv) * xF32[xIdx]
						xIdx++
					}
					total += dAll * float32(sc[is]) * s1
					is++
					m <<= 1
				}
			}
		}
		out[r] = total
	}
}

func matVecIQ4_NLScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	nb := k / 32
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			blk := row[b*18:]
			d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			qs := blk[2:18]
			x := xF32[b*32:]
			var s float32
			for j := 0; j < 16; j++ {
				v := qs[j]
				s += float32(KValuesIQ4NL[v&0x0F])*x[j] + float32(KValuesIQ4NL[v>>4])*x[16+j]
			}
			total += d * s
		}
		out[r] = total
	}
}

func matVecIQ4_XSScalarTile(wRow0 []byte, wRowBytes int, xF32 []float32, _ []byte, k int, out []float32, nr int) {
	nb := k / 256
	for r := 0; r < nr; r++ {
		row := wRow0[r*wRowBytes:]
		var total float32
		for b := 0; b < nb; b++ {
			blk := row[b*136:]
			d := F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
			scalesH := binary.LittleEndian.Uint16(blk[2:4])
			scalesL := blk[4:8]
			qs := blk[8:136]
			base := b * 256
			for ib := 0; ib < 8; ib++ {
				ls := ((scalesL[ib/2] >> uint(4*(ib%2))) & 0x0F) | uint8(((scalesH>>uint(2*ib))&3)<<4)
				dl := d * float32(int(ls)-32)
				q := qs[ib*16 : (ib+1)*16]
				x := xF32[base+ib*32:]
				var s float32
				for j := 0; j < 16; j++ {
					v := q[j]
					s += float32(KValuesIQ4NL[v&0x0F])*x[j] + float32(KValuesIQ4NL[v>>4])*x[16+j]
				}
				total += dl * s
			}
		}
		out[r] = total
	}
}
