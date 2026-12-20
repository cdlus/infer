package gguf

import (
	"encoding/binary"
	"math"
	"runtime"
	"sync"
)

// kValuesIQ4NL is the exact 16-entry signed int8 codebook used by IQ4_NL and IQ4_XS.
var kValuesIQ4NL = [16]int8{-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}

func fp16BitsToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		exp++
		mant &= ^uint32(0x400)
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	case 31:
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 112) << 23) | (mant << 13))
	}
}

func f32ToFP16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x800000) >> uint(14-exp)
		return sign | uint16((m+1)>>1)
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	// Round to nearest even
	rounded := mant + 0x1000
	if rounded >= 0x800000 {
		rounded = 0
		exp++
		if exp >= 31 {
			return sign | 0x7C00
		}
	}
	return sign | uint16(exp<<10) | uint16(rounded>>13)
}

// IsSOA16 reports whether t is a load-time repacked 16-byte-aligned Row-SOA16 weight layout.
func IsSOA16(t GGMLType) bool {
	switch t {
	case TypeQ4_0_SOA16, TypeQ5_0_SOA16, TypeQ8_0_SOA16,
		TypeQ6_K_SOA16, TypeIQ4_NL_SOA16, TypeIQ4_XS_SOA16:
		return true
	default:
		return false
	}
}

// CanRepackSOA16 returns the corresponding Row-SOA16 GPU layout for unaligned GGUF quant types.
// Already-16B-aligned formats (e.g. Q4_K = 144 B, Q5_K = 176 B) don't need repacking.
func CanRepackSOA16(t GGMLType) (GGMLType, bool) {
	switch t {
	case TypeQ4_0:
		return TypeQ4_0_SOA16, true
	case TypeQ5_0:
		return TypeQ5_0_SOA16, true
	case TypeQ8_0:
		return TypeQ8_0_SOA16, true
	case TypeQ6_K:
		return TypeQ6_K_SOA16, true
	case TypeIQ4_NL:
		return TypeIQ4_NL_SOA16, true
	case TypeIQ4_XS:
		return TypeIQ4_XS_SOA16, true
	default:
		return t, false
	}
}

// BaseGGMLType maps a virtual SOA16 type back to its underlying GGUF GGMLType.
func BaseGGMLType(t GGMLType) GGMLType {
	switch t {
	case TypeQ4_0_SOA16:
		return TypeQ4_0
	case TypeQ5_0_SOA16:
		return TypeQ5_0
	case TypeQ8_0_SOA16:
		return TypeQ8_0
	case TypeQ6_K_SOA16:
		return TypeQ6_K
	case TypeIQ4_NL_SOA16:
		return TypeIQ4_NL
	case TypeIQ4_XS_SOA16:
		return TypeIQ4_XS
	default:
		return t
	}
}

// RepackRowsSOA16 repacks `rows` contiguous GGUF rows of `cols` elements into a 16-byte-aligned
// Row-SOA16 layout where every quant payload begins on a 16-byte boundary for native 128-bit GPU
// uvec4 loads, with block scales/headers packed contiguously at the end of each row.
//
// Per-row byte layouts (all padded to a 16-byte multiple):
//   - Q8_0_SOA16   (nB=K/32) : [nB*32B qs][nB*2B fp16 d][pad16]
//   - Q6_K_SOA16   (nB=K/256): [nB*208B (ql|qh|scales)][nB*2B fp16 d][pad16]
//   - IQ4_XS_SOA16 (nB=K/256): [nB*128B qs][nB*8B (d|scales_h|scales_l)][pad16]
//   - IQ4_NL_SOA16 (nB=K/32) : [nB*16B qs][nB*2B fp16 d][pad16]
//   - Q4_0_SOA16   (nB=K/32) : [nB*16B qs][nB*2B fp16 d][pad16]
//   - Q5_0_SOA16   (nB=K/32) : [nB*16B qs][nB*4B qh][nB*2B fp16 d][pad16]
func RepackRowsSOA16(srcType GGMLType, src []byte, rows, cols int) (GGMLType, []byte, int) {
	dstType, ok := CanRepackSOA16(srcType)
	if !ok || rows <= 0 || cols <= 0 {
		return srcType, src, srcType.RowBytes(cols)
	}
	bs := srcType.BlockSize()
	if bs == 0 || cols%bs != 0 {
		return srcType, src, srcType.RowBytes(cols)
	}
	srcRB := srcType.RowBytes(cols)
	dstRB := dstType.RowBytes(cols)
	if len(src) < rows*srcRB {
		return srcType, src, srcRB
	}
	dst := make([]byte, rows*dstRB)
	repackRowsSOA16Kernel(srcType, src, dst, rows, cols, srcRB, dstRB, true)
	return dstType, dst, dstRB
}

func repackRowsSOA16Kernel(srcType GGMLType, src, dst []byte, rows, cols, srcRB, dstRB int, parallel bool) {
	nBlks := cols / srcType.BlockSize()

	repackRange := func(r0, r1 int) {
		switch srcType {
		case TypeQ8_0:
			dBase := nBlks * 32
			for r := r0; r < r1; r++ {
				sRow := src[r*srcRB : (r+1)*srcRB]
				dRow := dst[r*dstRB : (r+1)*dstRB]
				for b := 0; b < nBlks; b++ {
					sb := sRow[b*34:]
					copy(dRow[b*32:b*32+32], sb[2:34])
					dRow[dBase+b*2] = sb[0]
					dRow[dBase+b*2+1] = sb[1]
				}
			}

		case TypeQ6_K:
			dBase := nBlks * 208
			for r := r0; r < r1; r++ {
				sRow := src[r*srcRB : (r+1)*srcRB]
				dRow := dst[r*dstRB : (r+1)*dstRB]
				for b := 0; b < nBlks; b++ {
					sb := sRow[b*210:]
					copy(dRow[b*208:b*208+208], sb[0:208])
					dRow[dBase+b*2] = sb[208]
					dRow[dBase+b*2+1] = sb[209]
				}
			}

		case TypeIQ4_XS:
			hdrBase := nBlks * 128
			for r := r0; r < r1; r++ {
				sRow := src[r*srcRB : (r+1)*srcRB]
				dRow := dst[r*dstRB : (r+1)*dstRB]
				for b := 0; b < nBlks; b++ {
					sb := sRow[b*136:]
					copy(dRow[b*128:b*128+128], sb[8:136])
					copy(dRow[hdrBase+b*8:hdrBase+b*8+8], sb[0:8])
				}
			}

		case TypeQ4_0, TypeIQ4_NL:
			dBase := nBlks * 16
			for r := r0; r < r1; r++ {
				sRow := src[r*srcRB : (r+1)*srcRB]
				dRow := dst[r*dstRB : (r+1)*dstRB]
				for b := 0; b < nBlks; b++ {
					sb := sRow[b*18:]
					copy(dRow[b*16:b*16+16], sb[2:18])
					dRow[dBase+b*2] = sb[0]
					dRow[dBase+b*2+1] = sb[1]
				}
			}

		case TypeQ5_0:
			qhBase := nBlks * 16
			dBase := nBlks * 20
			for r := r0; r < r1; r++ {
				sRow := src[r*srcRB : (r+1)*srcRB]
				dRow := dst[r*dstRB : (r+1)*dstRB]
				for b := 0; b < nBlks; b++ {
					sb := sRow[b*22:]
					copy(dRow[b*16:b*16+16], sb[6:22])
					copy(dRow[qhBase+b*4:qhBase+b*4+4], sb[2:6])
					dRow[dBase+b*2] = sb[0]
					dRow[dBase+b*2+1] = sb[1]
				}
			}
		}
	}

	if !parallel || rows*srcRB < 1<<20 {
		repackRange(0, rows)
		return
	}
	workers := runtime.NumCPU()
	if workers > 12 {
		workers = 12
	}
	if workers > rows {
		workers = rows
	}
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		r0 := (w * rows) / workers
		r1 := ((w + 1) * rows) / workers
		go func(a, b int) {
			defer wg.Done()
			repackRange(a, b)
		}(r0, r1)
	}
	wg.Wait()
}

// RepackIQ4ToQ8SOA16 expands IQ4_NL or IQ4_XS rows into 16-byte-aligned Q8_0_SOA16 at load time.
// Because IQ4_NL/IQ4_XS store exact int8 codebook indices {-127..+113} with per-32-elem scales,
// expanding into Q8_0_SOA16 is mathematically lossless (bit-exact for IQ4_NL, fp16-scale exact for
// IQ4_XS) while eliminating 100% of GPU LUT-decode ALU and unlocking 128-bit uvec4 + CoalK8x4Q8!
func RepackIQ4ToQ8SOA16(srcType GGMLType, src []byte, rows, cols int) (GGMLType, []byte, int) {
	if (srcType != TypeIQ4_NL && srcType != TypeIQ4_XS) || rows <= 0 || cols <= 0 {
		return srcType, src, srcType.RowBytes(cols)
	}
	bs := srcType.BlockSize()
	if bs == 0 || cols%bs != 0 {
		return srcType, src, srcType.RowBytes(cols)
	}
	srcRB := srcType.RowBytes(cols)
	dstRB := TypeQ8_0_SOA16.RowBytes(cols)
	if len(src) < rows*srcRB {
		return srcType, src, srcRB
	}
	dst := make([]byte, rows*dstRB)
	repackIQ4ToQ8SOA16Kernel(srcType, src, dst, rows, cols, srcRB, dstRB, true)
	return TypeQ8_0_SOA16, dst, dstRB
}

func repackIQ4ToQ8SOA16Kernel(srcType GGMLType, src, dst []byte, rows, cols, srcRB, dstRB int, parallel bool) {
	nQ8Blks := cols / 32
	dBase := nQ8Blks * 32

	repackRange := func(r0, r1 int) {
		switch srcType {
		case TypeIQ4_NL:
			for r := r0; r < r1; r++ {
				sRow := src[r*srcRB : (r+1)*srcRB]
				dRow := dst[r*dstRB : (r+1)*dstRB]
				for b := 0; b < nQ8Blks; b++ {
					sb := sRow[b*18:]
					dRow[dBase+b*2] = sb[0]
					dRow[dBase+b*2+1] = sb[1]
					qsOut := dRow[b*32:]
					for j := 0; j < 16; j++ {
						bv := sb[2+j]
						qsOut[j] = byte(kValuesIQ4NL[bv&0x0F])
						qsOut[16+j] = byte(kValuesIQ4NL[bv>>4])
					}
				}
			}

		case TypeIQ4_XS:
			nSuper := cols / 256
			for r := r0; r < r1; r++ {
				sRow := src[r*srcRB : (r+1)*srcRB]
				dRow := dst[r*dstRB : (r+1)*dstRB]
				for sbIdx := 0; sbIdx < nSuper; sbIdx++ {
					sb := sRow[sbIdx*136:]
					dSuper := fp16BitsToF32(binary.LittleEndian.Uint16(sb[0:2]))
					scalesH := binary.LittleEndian.Uint16(sb[2:4])
					scalesL := binary.LittleEndian.Uint32(sb[4:8])
					for ib := 0; ib < 8; ib++ {
						lsLo := (scalesL >> uint(ib*4)) & 0x0F
						lsHi := uint32((scalesH>>uint(ib*2))&3) << 4
						ls := int32(lsLo|lsHi) - 32
						dl := dSuper * float32(ls)
						qBlk := sbIdx*8 + ib
						binary.LittleEndian.PutUint16(dRow[dBase+qBlk*2:], f32ToFP16Bits(dl))
						qsIn := sb[8+ib*16:]
						qsOut := dRow[qBlk*32:]
						for j := 0; j < 16; j++ {
							bv := qsIn[j]
							qsOut[j] = byte(kValuesIQ4NL[bv&0x0F])
							qsOut[16+j] = byte(kValuesIQ4NL[bv>>4])
						}
					}
				}
			}
		}
	}

	if !parallel || rows*srcRB < 1<<20 {
		repackRange(0, rows)
		return
	}
	workers := runtime.NumCPU()
	if workers > 12 {
		workers = 12
	}
	if workers > rows {
		workers = rows
	}
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		r0 := (w * rows) / workers
		r1 := ((w + 1) * rows) / workers
		go func(a, b int) {
			defer wg.Done()
			repackRange(a, b)
		}(r0, r1)
	}
	wg.Wait()
}

// StreamUploadGPUInto streams `rows` rows of `src` from `gf` directly into GPU-mapped `dst`,
// repacking into `dstType` (Row-SOA16 / IQ4->Q8_0_SOA16) or copying raw bytes in <=2 MiB chunks
// without faulting mmap pages into the CPU Working Set and without intermediate full-model heap buffers!
func StreamUploadGPUInto(gf *File, srcType GGMLType, src []byte, dstType GGMLType, dst []byte, rows, cols int, mode string, scratch []byte) {
	if rows <= 0 || cols <= 0 {
		return
	}
	srcRB := srcType.RowBytes(cols)
	dstRB := dstType.RowBytes(cols)
	totalSrc := rows * srcRB
	totalDst := rows * dstRB
	if len(src) < totalSrc || len(dst) < totalDst {
		return
	}
	if dstType == srcType || mode == "" {
		// Direct copy into GPU buffer bypassing mmap Working Set!
		if gf != nil && gf.ReadSliceBypassingMmap(src[:totalSrc], dst[:totalSrc]) {
			return
		}
		copy(dst[:totalSrc], src[:totalSrc])
		return
	}

	// Stream rows in <=2 MiB chunks via OS ReadAt and repack directly into dst!
	const targetChunk = 2 << 20
	rowsPerChunk := targetChunk / srcRB
	if rowsPerChunk < 1 {
		rowsPerChunk = 1
	}
	if rowsPerChunk > rows {
		rowsPerChunk = rows
	}
	needBuf := rowsPerChunk * srcRB
	buf := scratch
	if len(buf) < needBuf {
		buf = make([]byte, needBuf)
	}

	for r := 0; r < rows; {
		cnt := rowsPerChunk
		if r+cnt > rows {
			cnt = rows - r
		}
		sOff := r * srcRB
		sLen := cnt * srcRB
		dOff := r * dstRB
		dLen := cnt * dstRB
		inSlice := src[sOff : sOff+sLen]
		srcChunk := inSlice
		if gf != nil && gf.ReadSliceBypassingMmap(inSlice, buf[:sLen]) {
			srcChunk = buf[:sLen]
		}
		if mode == "iq4_to_q8" && (srcType == TypeIQ4_NL || srcType == TypeIQ4_XS) {
			repackIQ4ToQ8SOA16Kernel(srcType, srcChunk, dst[dOff:dOff+dLen], cnt, cols, srcRB, dstRB, false)
		} else {
			repackRowsSOA16Kernel(srcType, srcChunk, dst[dOff:dOff+dLen], cnt, cols, srcRB, dstRB, false)
		}
		r += cnt
	}
}
