package gguf

import (
	"encoding/binary"
	"runtime"
	"sync"
)

// IsCPUInterleaved4 reports whether t is a load-time KleidiAI-style NR=4 interleaved CPU layout.
func IsCPUInterleaved4(t GGMLType) bool {
	switch t {
	case TypeQ8_0_I4, TypeIQ4_NL_I4, TypeIQ4_XS_I4, TypeQ4_K_I4, TypeQ6_K_I4, TypeQ4_0_I4, TypeQ5_0_I4:
		return true
	default:
		return false
	}
}

// IsCPUInterleaved8 reports whether t is a single-stream NR=8 interleaved CPU layout.
func IsCPUInterleaved8(t GGMLType) bool {
	return t == TypeQ8_0_I8
}

// CanRepackCPU returns the best sequential interleaved CPU layout for (t, rows).
// Q8_0 matrices with rows%8 == 0 use single-stream NR=8 (TypeQ8_0_I8, 272B/blk),
// saturating LPDDR5X DRAM bandwidth (+25-33% vs dual-stream NR=4) and L2 cache alike.
func CanRepackCPU(t GGMLType, rows int) (GGMLType, bool) {
	if t == TypeQ8_0 && rows > 0 && rows%8 == 0 {
		return TypeQ8_0_I8, true
	}
	if rows > 0 && rows%4 == 0 {
		return CanRepackCPU4(t)
	}
	return t, false
}

// CanRepackCPU4 returns the corresponding NR=4 sequential interleaved CPU layout for t.
func CanRepackCPU4(t GGMLType) (GGMLType, bool) {
	switch t {
	case TypeQ8_0:
		return TypeQ8_0_I4, true
	case TypeQ4_0:
		return TypeQ4_0_I4, true
	case TypeQ5_0:
		return TypeQ5_0_I4, true
	case TypeIQ4_NL:
		return TypeIQ4_NL_I4, true
	case TypeIQ4_XS:
		return TypeIQ4_XS_I4, true
	case TypeQ4_K:
		return TypeQ4_K_I4, true
	case TypeQ6_K:
		return TypeQ6_K_I4, true
	default:
		return t, false
	}
}

// RepackMatrixCPU4 repacks a row-major quantized weight matrix (rows x cols) into a single-stream
// KleidiAI-style NR=4 interleaved buffer for sequential ARM64 SDOT & SMMLA 4x4 execution.
// Parallelized across CPU cores at load time; 0% accuracy loss (lossless bit reorganization).
func RepackMatrixCPU4(srcType GGMLType, src []byte, rows, cols int) (dstType GGMLType, dst []byte, dstRowBytes int, ok bool) {
	dt, can := CanRepackCPU4(srcType)
	if !can || rows <= 0 || rows%4 != 0 || cols <= 0 {
		return srcType, nil, 0, false
	}
	bs := srcType.BlockSize()
	if bs <= 0 || cols%bs != 0 {
		return srcType, nil, 0, false
	}
	srcRB := srcType.RowBytes(cols)
	dstRB := dt.RowBytes(cols)
	if len(src) < rows*srcRB {
		return srcType, nil, 0, false
	}
	out := make([]byte, rows*dstRB)
	if !RepackMatrixCPU4Into(nil, srcType, src, out, rows, cols, nil, true) {
		return srcType, nil, 0, false
	}
	return dt, out, dstRB, true
}

// RepackMatrixCPU4Into repacks (rows x cols) into caller-provided `dst` (size >= rows*dstRowBytes).
func RepackMatrixCPU4Into(gf *File, srcType GGMLType, src, dst []byte, rows, cols int, scratch []byte, parallel bool) bool {
	dt, can := CanRepackCPU4(srcType)
	if !can {
		return false
	}
	return RepackMatrixCPUTypeInto(gf, srcType, dt, src, dst, rows, cols, scratch, parallel)
}

// RepackMatrixCPUTypeInto repacks (rows x cols) from srcType into explicit dstType (I4 or I8).
// When `gf` is non-nil and `src` points inside `gf`'s file mapping, bytes are streamed in <=512 KiB
// chunks via OS ReadAt into `scratch` (or per-worker buffers) so unrepacked weight pages never
// fault into the process mmap Working Set.
func RepackMatrixCPUTypeInto(gf *File, srcType, dt GGMLType, src, dst []byte, rows, cols int, scratch []byte, parallel bool) bool {
	groupRows := 4
	if IsCPUInterleaved8(dt) {
		groupRows = 8
	}
	if rows <= 0 || rows%groupRows != 0 || cols <= 0 {
		return false
	}
	bs := srcType.BlockSize()
	if bs <= 0 || cols%bs != 0 {
		return false
	}
	srcRB := srcType.RowBytes(cols)
	dstRB := dt.RowBytes(cols)
	if len(src) < rows*srcRB || len(dst) < rows*dstRB {
		return false
	}
	nGroups := rows / groupRows
	nBlks := cols / bs

	repackChunk := func(inBuf, outBuf []byte, groups int) {
		switch dt {
		case TypeQ8_0_I8:
			repackQ8_0_I8(inBuf, outBuf, srcRB, dstRB, nBlks, 0, groups)
		case TypeQ8_0_I4:
			repackQ8_0_I4(inBuf, outBuf, srcRB, dstRB, nBlks, 0, groups)
		case TypeIQ4_NL_I4:
			repackIQ4_NL_I4(inBuf, outBuf, srcRB, dstRB, nBlks, 0, groups)
		case TypeIQ4_XS_I4:
			repackIQ4_XS_I4(inBuf, outBuf, srcRB, dstRB, nBlks, 0, groups)
		case TypeQ4_K_I4:
			repackQ4_K_I4(inBuf, outBuf, srcRB, dstRB, nBlks, 0, groups)
		case TypeQ6_K_I4:
			repackQ6_K_I4(inBuf, outBuf, srcRB, dstRB, nBlks, 0, groups)
		case TypeQ4_0_I4:
			repackQ4_0_I4(inBuf, outBuf, srcRB, dstRB, nBlks, 0, groups)
		case TypeQ5_0_I4:
			repackQ5_0_I4(inBuf, outBuf, srcRB, dstRB, nBlks, 0, groups)
		}
	}

	runRange := func(gStart, gEnd int, localScratch []byte) {
		if gf == nil || gf.mapped == nil {
			switch dt {
			case TypeQ8_0_I8:
				repackQ8_0_I8(src, dst, srcRB, dstRB, nBlks, gStart, gEnd)
			case TypeQ8_0_I4:
				repackQ8_0_I4(src, dst, srcRB, dstRB, nBlks, gStart, gEnd)
			case TypeIQ4_NL_I4:
				repackIQ4_NL_I4(src, dst, srcRB, dstRB, nBlks, gStart, gEnd)
			case TypeIQ4_XS_I4:
				repackIQ4_XS_I4(src, dst, srcRB, dstRB, nBlks, gStart, gEnd)
			case TypeQ4_K_I4:
				repackQ4_K_I4(src, dst, srcRB, dstRB, nBlks, gStart, gEnd)
			case TypeQ6_K_I4:
				repackQ6_K_I4(src, dst, srcRB, dstRB, nBlks, gStart, gEnd)
			case TypeQ4_0_I4:
				repackQ4_0_I4(src, dst, srcRB, dstRB, nBlks, gStart, gEnd)
			case TypeQ5_0_I4:
				repackQ5_0_I4(src, dst, srcRB, dstRB, nBlks, gStart, gEnd)
			}
			return
		}
		grpSrcBytes := groupRows * srcRB
		grpDstBytes := groupRows * dstRB
		const targetChunk = 512 << 10 // 512 KiB streaming chunk (keeps private commit tiny while saturating OS ReadAt!)
		maxGrps := targetChunk / grpSrcBytes
		if maxGrps < 1 {
			maxGrps = 1
		}
		needBuf := maxGrps * grpSrcBytes
		if gEnd-gStart < maxGrps {
			needBuf = (gEnd - gStart) * grpSrcBytes
		}
		buf := localScratch
		if len(buf) < needBuf {
			buf = make([]byte, needBuf)
		}
		for g := gStart; g < gEnd; {
			cnt := maxGrps
			if g+cnt > gEnd {
				cnt = gEnd - g
			}
			sOff := g * grpSrcBytes
			sLen := cnt * grpSrcBytes
			dOff := g * grpDstBytes
			dLen := cnt * grpDstBytes
			inSlice := src[sOff : sOff+sLen]
			if gf.ReadSliceBypassingMmap(inSlice, buf[:sLen]) {
				repackChunk(buf[:sLen], dst[dOff:dOff+dLen], cnt)
			} else {
				repackChunk(inSlice, dst[dOff:dOff+dLen], cnt)
			}
			g += cnt
		}
	}

	workers := 1
	if parallel {
		workers = runtime.GOMAXPROCS(0)
		if workers > 12 {
			workers = 12
		}
		if nGroups < 64 || rows*dstRB < (256<<10) {
			workers = 1
		}
	}

	if workers <= 1 {
		runRange(0, nGroups, scratch)
	} else {
		var wg sync.WaitGroup
		wg.Add(workers)
		for w := 0; w < workers; w++ {
			gs := (w * nGroups) / workers
			ge := ((w + 1) * nGroups) / workers
			go func(a, b int) {
				defer wg.Done()
				if a < b {
					runRange(a, b, nil)
				}
			}(gs, ge)
		}
		wg.Wait()
	}
	return true
}

// Q8_0_I8: 272 B / (8 rows x 32 elems) = [16B fp16 d0..7 | 128B qs0..3 | 128B qs4..7]
func repackQ8_0_I8(src, dst []byte, srcRB, dstRB, nBlks, gStart, gEnd int) {
	groupStride := 8 * dstRB
	for g := gStart; g < gEnd; g++ {
		r0 := g * 8
		gDst := g * groupStride
		for b := 0; b < nBlks; b++ {
			dOff := gDst + b*272
			for r := 0; r < 8; r++ {
				sOff := (r0+r)*srcRB + b*34
				dst[dOff+r*2] = src[sOff]
				dst[dOff+r*2+1] = src[sOff+1]
				copy(dst[dOff+16+r*32:dOff+16+(r+1)*32], src[sOff+2:sOff+34])
			}
		}
	}
}

// Q8_0_I4: 136 B / (4 rows x 32 elems) = [8B fp16 d0..3 | 32B qs0 | 32B qs1 | 32B qs2 | 32B qs3]
func repackQ8_0_I4(src, dst []byte, srcRB, dstRB, nBlks, gStart, gEnd int) {
	groupStride := 4 * dstRB
	for g := gStart; g < gEnd; g++ {
		r0 := g * 4
		gDst := g * groupStride
		for b := 0; b < nBlks; b++ {
			dOff := gDst + b*136
			for r := 0; r < 4; r++ {
				sOff := (r0+r)*srcRB + b*34
				dst[dOff+r*2] = src[sOff]
				dst[dOff+r*2+1] = src[sOff+1]
				copy(dst[dOff+8+r*32:dOff+8+(r+1)*32], src[sOff+2:sOff+34])
			}
		}
	}
}

// IQ4_NL_I4: 72 B / (4 rows x 32 elems) = [8B fp16 d0..3 | 16B qs0 | 16B qs1 | 16B qs2 | 16B qs3]
func repackIQ4_NL_I4(src, dst []byte, srcRB, dstRB, nBlks, gStart, gEnd int) {
	groupStride := 4 * dstRB
	for g := gStart; g < gEnd; g++ {
		r0 := g * 4
		gDst := g * groupStride
		for b := 0; b < nBlks; b++ {
			dOff := gDst + b*72
			for r := 0; r < 4; r++ {
				sOff := (r0+r)*srcRB + b*18
				dst[dOff+r*2] = src[sOff]
				dst[dOff+r*2+1] = src[sOff+1]
				copy(dst[dOff+8+r*16:dOff+8+(r+1)*16], src[sOff+2:sOff+18])
			}
		}
	}
}

// IQ4_XS_I4: 552 B / (4 rows x 256 elems) =
//   [8B fp16 d0..3] + 8 sub-blocks x ([4B signed int8 s0..3] + [64B qs0..3])
func repackIQ4_XS_I4(src, dst []byte, srcRB, dstRB, nBlks, gStart, gEnd int) {
	groupStride := 4 * dstRB
	for g := gStart; g < gEnd; g++ {
		r0 := g * 4
		gDst := g * groupStride
		for b := 0; b < nBlks; b++ {
			dOff := gDst + b*552
			var blks [4][]byte
			var scH [4]uint16
			for r := 0; r < 4; r++ {
				sOff := (r0+r)*srcRB + b*136
				blks[r] = src[sOff : sOff+136]
				dst[dOff+r*2] = blks[r][0]
				dst[dOff+r*2+1] = blks[r][1]
				scH[r] = binary.LittleEndian.Uint16(blks[r][2:4])
			}
			for ib := 0; ib < 8; ib++ {
				subOff := dOff + 8 + ib*68
				for r := 0; r < 4; r++ {
					scL := blks[r][4+ib/2]
					ls := ((scL >> uint(4*(ib%2))) & 0x0F) | uint8(((scH[r]>>uint(2*ib))&3)<<4)
					dst[subOff+r] = byte(int8(int(ls) - 32))
					copy(dst[subOff+4+r*16:subOff+4+(r+1)*16], blks[r][8+ib*16:8+(ib+1)*16])
				}
			}
		}
	}
}

// Q4_K_I4: 624 B / (4 rows x 256 elems, 16-byte aligned!) =
//   [8B fp16 dw0..3] | [8B fp16 dmin0..3] | [32B uint8 m0[0..7]..m3[0..7]] |
//   4 chunks x ([4B sc_even0..3] | [4B sc_odd0..3] | [4B m_even0..3] | [4B m_odd0..3] | [128B qs0..3])
func repackQ4_K_I4(src, dst []byte, srcRB, dstRB, nBlks, gStart, gEnd int) {
	groupStride := 4 * dstRB
	for g := gStart; g < gEnd; g++ {
		r0 := g * 4
		gDst := g * groupStride
		for b := 0; b < nBlks; b++ {
			dOff := gDst + b*624
			var blks [4][]byte
			var sc [4][8]byte
			var mv [4][8]byte
			for r := 0; r < 4; r++ {
				sOff := (r0+r)*srcRB + b*144
				blk := src[sOff : sOff+144]
				blks[r] = blk
				dst[dOff+r*2] = blk[0]
				dst[dOff+r*2+1] = blk[1]
				dst[dOff+8+r*2] = blk[2]
				dst[dOff+8+r*2+1] = blk[3]
				scales := blk[4:16]
				for j := 0; j < 4; j++ {
					sc[r][j] = scales[j] & 63
					mv[r][j] = scales[j+4] & 63
				}
				for j := 4; j < 8; j++ {
					sc[r][j] = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
					mv[r][j] = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
				}
				copy(dst[dOff+16+r*8:dOff+16+(r+1)*8], mv[r][:])
			}
			for c := 0; c < 4; c++ {
				cOff := dOff + 48 + c*144
				j0, j1 := c*2, c*2+1
				for r := 0; r < 4; r++ {
					dst[cOff+r] = sc[r][j0]
					dst[cOff+4+r] = sc[r][j1]
					dst[cOff+8+r] = mv[r][j0]
					dst[cOff+12+r] = mv[r][j1]
					copy(dst[cOff+16+r*32:cOff+16+(r+1)*32], blks[r][16+c*32:16+(c+1)*32])
				}
			}
		}
	}
}

// Q6_K_I4: 840 B / (4 rows x 256 elems, 0% RAM overhead!) =
//   [8B fp16 d0..3] +
//   2 halves x 2 passes x 4 rows x ([16B ql_lo] | [16B ql_hi] | [16B qh] | [4B sc[0,2,4,6]])
func repackQ6_K_I4(src, dst []byte, srcRB, dstRB, nBlks, gStart, gEnd int) {
	groupStride := 4 * dstRB
	for g := gStart; g < gEnd; g++ {
		r0 := g * 4
		gDst := g * groupStride
		for b := 0; b < nBlks; b++ {
			dOff := gDst + b*840
			var blks [4][]byte
			for r := 0; r < 4; r++ {
				sOff := (r0+r)*srcRB + b*210
				blk := src[sOff : sOff+210]
				blks[r] = blk
				dst[dOff+r*2] = blk[208]
				dst[dOff+r*2+1] = blk[209]
			}
			pOff := dOff + 8
			for half := 0; half < 2; half++ {
				for is := 0; is < 2; is++ {
					ql0 := half*64 + is*16
					ql1 := ql0 + 32
					qh0 := 128 + half*32 + is*16
					sc0 := 192 + half*8 + is
					for r := 0; r < 4; r++ {
						blk := blks[r]
						copy(dst[pOff:pOff+16], blk[ql0:ql0+16])
						copy(dst[pOff+16:pOff+32], blk[ql1:ql1+16])
						copy(dst[pOff+32:pOff+48], blk[qh0:qh0+16])
						dst[pOff+48] = blk[sc0+0]
						dst[pOff+49] = blk[sc0+2]
						dst[pOff+50] = blk[sc0+4]
						dst[pOff+51] = blk[sc0+6]
						pOff += 52
					}
				}
			}
		}
	}
}

// Q4_0_I4: 72 B / (4 rows x 32 elems, 0% RAM overhead!) =
//   [8B fp16 d0..3 | 16B qs0 | 16B qs1 | 16B qs2 | 16B qs3]
func repackQ4_0_I4(src, dst []byte, srcRB, dstRB, nBlks, gStart, gEnd int) {
	groupStride := 4 * dstRB
	for g := gStart; g < gEnd; g++ {
		r0 := g * 4
		gDst := g * groupStride
		for b := 0; b < nBlks; b++ {
			dOff := gDst + b*72
			for r := 0; r < 4; r++ {
				sOff := (r0+r)*srcRB + b*18
				dst[dOff+r*2] = src[sOff]
				dst[dOff+r*2+1] = src[sOff+1]
				copy(dst[dOff+8+r*16:dOff+8+(r+1)*16], src[sOff+2:sOff+18])
			}
		}
	}
}

// Q5_0_I4: 88 B / (4 rows x 32 elems, 0% RAM overhead!) =
//   [8B fp16 d0..3 | 16B qh0..3 | 16B qs0 | 16B qs1 | 16B qs2 | 16B qs3]
func repackQ5_0_I4(src, dst []byte, srcRB, dstRB, nBlks, gStart, gEnd int) {
	groupStride := 4 * dstRB
	for g := gStart; g < gEnd; g++ {
		r0 := g * 4
		gDst := g * groupStride
		for b := 0; b < nBlks; b++ {
			dOff := gDst + b*88
			for r := 0; r < 4; r++ {
				sOff := (r0+r)*srcRB + b*22
				dst[dOff+r*2] = src[sOff]
				dst[dOff+r*2+1] = src[sOff+1]
				copy(dst[dOff+8+r*4:dOff+8+(r+1)*4], src[sOff+2:sOff+6])
				copy(dst[dOff+24+r*16:dOff+24+(r+1)*16], src[sOff+6:sOff+22])
			}
		}
	}
}
