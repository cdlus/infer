package spirv

import (
	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
)

// =========================================================================
// 16-Byte-Aligned Row-SOA16 & Native 128-bit uvec4 GPU Kernel Primitives
//
// Eliminates all 2-byte unaligned loads, isOdd shifts, and OpSelect workarounds
// on Q8_0, Q6_K, IQ4_XS, IQ4_NL, Q5_0, Q4_0 (via load-time Row-SOA16 repacking)
// AND accelerates already-16B-aligned Q4_K with native 128-bit LoadBufUVec4!
// =========================================================================

// IsVec4Weight reports whether wt has guaranteed 16-byte-aligned rows & payloads
// suitable for native 128-bit LoadBufUVec4 storage-buffer reads.
func IsVec4Weight(wt gguf.GGMLType) bool {
	return gguf.IsSOA16(wt) || wt == gguf.TypeQ4_K
}

// allVec4Weights reports whether every weight type in a kernel supports uvec4 bufW.
func allVec4Weights(types ...gguf.GGMLType) bool {
	if len(types) == 0 {
		return false
	}
	for _, t := range types {
		if !IsVec4Weight(t) {
			return false
		}
	}
	return true
}

// loadU32FromUVec4 extracts a uint32 at 4-byte word index `wordIdx` from a uvec4[] storage buffer.
func loadU32FromUVec4(b *Builder, bufWVec4, wordIdx uint32) uint32 {
	vec := b.LoadBufUVec4(bufWVec4, b.ShrU32(wordIdx, b.ConstU32(2)))
	lane := b.AndU32(wordIdx, b.ConstU32(3))
	bit0 := b.INe(b.AndU32(lane, b.ConstU32(1)), b.ConstU32(0))
	bit1 := b.INe(b.AndU32(lane, b.ConstU32(2)), b.ConstU32(0))
	v01 := b.Select(b.TypeU32, bit0, b.ExtractU32(vec, 1), b.ExtractU32(vec, 0))
	v23 := b.Select(b.TypeU32, bit0, b.ExtractU32(vec, 3), b.ExtractU32(vec, 2))
	return b.Select(b.TypeU32, bit1, v23, v01)
}

// loadWU32 loads a uint32 word from bufW regardless of whether bufW is declared as uvec4[] or uint32[].
func loadWU32(b *Builder, bufW uint32, isVec4Buf bool, wordIdx uint32) uint32 {
	if isVec4Buf {
		return loadU32FromUVec4(b, bufW, wordIdx)
	}
	return b.LoadBufU32(bufW, wordIdx)
}

// loadWVec4 loads a 128-bit uvec4 at 16-byte index `vecIdx` from bufW (1 vector load when isVec4Buf).
func loadWVec4(b *Builder, bufW uint32, isVec4Buf bool, vecIdx uint32) uint32 {
	if isVec4Buf {
		return b.LoadBufUVec4(bufW, vecIdx)
	}
	wBase := b.ShlU32(vecIdx, b.ConstU32(2))
	w0 := b.LoadBufU32(bufW, wBase)
	w1 := b.LoadBufU32(bufW, b.IAddU32(wBase, b.ConstU32(1)))
	w2 := b.LoadBufU32(bufW, b.IAddU32(wBase, b.ConstU32(2)))
	w3 := b.LoadBufU32(bufW, b.IAddU32(wBase, b.ConstU32(3)))
	return b.ConstructUVec4(w0, w1, w2, w3)
}

// loadF16FromW loads an IEEE fp16 value at (baseWord*4 + halfIdx*2) bytes from bufW.
func loadF16FromW(b *Builder, bufW uint32, isVec4Buf bool, baseWord, halfIdx uint32) uint32 {
	w := loadWU32(b, bufW, isVec4Buf, b.IAddU32(baseWord, b.ShrU32(halfIdx, b.ConstU32(1))))
	v2 := b.UnpackHalf2x16(w)
	isHi := b.INe(b.AndU32(halfIdx, b.ConstU32(1)), b.ConstU32(0))
	return b.Select(b.TypeF32, isHi, b.ExtractF32(v2, 1), b.ExtractF32(v2, 0))
}

// unpackScaleMinK4FromWords unpacks (sc0, m0, sc1, m1) from already-loaded (u0, u1, u2) header words
// (zero extra memory loads when loaded via a single 128-bit uvec4 header read!).
func unpackScaleMinK4FromWords(b *Builder, u0, u1, u2, chunk uint32) (sc0, m0, sc1, m1 uint32) {
	sh16 := b.ShlU32(b.AndU32(chunk, b.ConstU32(1)), b.ConstU32(4))
	isHi := b.INe(b.AndU32(chunk, b.ConstU32(2)), b.ConstU32(0))

	u0s := b.ShrU32(u0, sh16)
	u1s := b.ShrU32(u1, sh16)
	u2s := b.ShrU32(u2, sh16)

	c63 := b.ConstU32(63)
	c0F := b.ConstU32(0x0F)
	c30 := b.ConstU32(0x30)

	sc0Lo := b.AndU32(u0s, c63)
	sc1Lo := b.AndU32(b.ShrU32(u0s, b.ConstU32(8)), c63)
	m0Lo := b.AndU32(u1s, c63)
	m1Lo := b.AndU32(b.ShrU32(u1s, b.ConstU32(8)), c63)

	sc0Hi := b.OrU32(b.AndU32(u2s, c0F), b.AndU32(b.ShrU32(u0s, b.ConstU32(2)), c30))
	sc1Hi := b.OrU32(b.AndU32(b.ShrU32(u2s, b.ConstU32(8)), c0F), b.AndU32(b.ShrU32(u0s, b.ConstU32(10)), c30))
	m0Hi := b.OrU32(b.AndU32(b.ShrU32(u2s, b.ConstU32(4)), c0F), b.AndU32(b.ShrU32(u1s, b.ConstU32(2)), c30))
	m1Hi := b.OrU32(b.AndU32(b.ShrU32(u2s, b.ConstU32(12)), c0F), b.AndU32(b.ShrU32(u1s, b.ConstU32(10)), c30))

	sc0 = b.Select(b.TypeU32, isHi, sc0Hi, sc0Lo)
	m0 = b.Select(b.TypeU32, isHi, m0Hi, m0Lo)
	sc1 = b.Select(b.TypeU32, isHi, sc1Hi, sc1Lo)
	m1 = b.Select(b.TypeU32, isHi, m1Hi, m1Lo)
	return sc0, m0, sc1, m1
}

// =========================================================================
// 1. Multi-Row x-Register-Reuse 128-bit uvec4 DP4A Producer (RN = 1..4)
//    Uses OpSDotAccSat + native 128-bit LoadBufUVec4 + zero isOdd branches!
// =========================================================================

func emitMultiRowDotSOA16(
	b *Builder, wt gguf.GGMLType,
	bufW uint32, isVec4Buf bool, bufActU32 uint32,
	wRowByteOffs []uint32, xWordOff, kVal, lane, stride uint32,
) []uint32 {
	nr := len(wRowByteOffs)
	accs := make([]uint32, nr)
	rowVec4s := make([]uint32, nr)
	rowWords := make([]uint32, nr)
	for r := 0; r < nr; r++ {
		accs[r] = b.LocalVarF32(b.ConstF32(0))
		rowVec4s[r] = b.ShrU32(wRowByteOffs[r], b.ConstU32(4))
		rowWords[r] = b.ShrU32(wRowByteOffs[r], b.ConstU32(2))
	}

	switch wt {
	case gguf.TypeQ8_0_SOA16:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		dRelWords := b.ShlU32(nBlocks, b.ConstU32(3)) // nBlocks * 8 u32 words
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			xBlkWord := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlkWord))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(g+2)))
			}
			blkVecOff := b.ShlU32(blk, b.ConstU32(1))
			for r := 0; r < nr; r++ {
				v0 := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4s[r], blkVecOff))
				v1 := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4s[r], b.IAddU32(blkVecOff, b.ConstU32(1))))
				dw := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWords[r], dRelWords), blk)
				isum := b.SDotAcc4x8(b.ExtractU32(v0, 0), qx[0], b.ConstI32(0))
				isum = b.SDotAcc4x8(b.ExtractU32(v0, 1), qx[1], isum)
				isum = b.SDotAcc4x8(b.ExtractU32(v0, 2), qx[2], isum)
				isum = b.SDotAcc4x8(b.ExtractU32(v0, 3), qx[3], isum)
				isum = b.SDotAcc4x8(b.ExtractU32(v1, 0), qx[4], isum)
				isum = b.SDotAcc4x8(b.ExtractU32(v1, 1), qx[5], isum)
				isum = b.SDotAcc4x8(b.ExtractU32(v1, 2), qx[6], isum)
				isum = b.SDotAcc4x8(b.ExtractU32(v1, 3), qx[7], isum)
				b.StoreVar(accs[r], b.Fma(b.FMul(dw, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[r])))
			}
		})

	case gguf.TypeQ4_K:
		totalChunks := b.ShrU32(kVal, b.ConstU32(6))
		cMask0F := b.ConstU32(0x0F0F0F0F)
		b.ForU32(lane, totalChunks, stride, func(chIdx uint32) {
			blk := b.ShrU32(chIdx, b.ConstU32(2))
			chunk := b.AndU32(chIdx, b.ConstU32(3))
			blkVecOff := b.IMulU32(blk, b.ConstU32(9))
			qsVecRel := b.IAddU32(b.ConstU32(1), b.ShlU32(chunk, b.ConstU32(1)))

			xBlk0 := b.IAddU32(xWordOff, b.IMulU32(b.ShlU32(chIdx, b.ConstU32(1)), b.ConstU32(Q8ActBlockWords)))
			xBlk1 := b.IAddU32(xBlk0, b.ConstU32(Q8ActBlockWords))
			dx0 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk0))
			sumQ0 := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk0, b.ConstU32(1)))))
			dx1 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk1))
			sumQ1 := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk1, b.ConstU32(1)))))
			var qx0, qx1 [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx0[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlk0, b.ConstU32(2+g)))
				qx1[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlk1, b.ConstU32(2+g)))
			}

			for r := 0; r < nr; r++ {
				bVec := b.IAddU32(rowVec4s[r], blkVecOff)
				hdr := loadWVec4(b, bufW, isVec4Buf, bVec)
				ddm := b.UnpackHalf2x16(b.ExtractU32(hdr, 0))
				d := b.ExtractF32(ddm, 0)
				dmin := b.ExtractF32(ddm, 1)
				sc0, m0, sc1, m1 := unpackScaleMinK4FromWords(b, b.ExtractU32(hdr, 1), b.ExtractU32(hdr, 2), b.ExtractU32(hdr, 3), chunk)
				d1 := b.FMul(d, b.UToF(sc0))
				min1 := b.FMul(dmin, b.UToF(m0))
				d2 := b.FMul(d, b.UToF(sc1))
				min2 := b.FMul(dmin, b.UToF(m1))

				qVecBase := b.IAddU32(bVec, qsVecRel)
				qv0 := loadWVec4(b, bufW, isVec4Buf, qVecBase)
				qv1 := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(qVecBase, b.ConstU32(1)))

				isum0 := b.ConstI32(0)
				isum1 := b.ConstI32(0)
				for g := uint32(0); g < 4; g++ {
					q4a := b.ExtractU32(qv0, g)
					isum0 = b.SDotAcc4x8(b.AndU32(q4a, cMask0F), qx0[g], isum0)
					isum1 = b.SDotAcc4x8(b.AndU32(b.ShrU32(q4a, b.ConstU32(4)), cMask0F), qx1[g], isum1)
					q4b := b.ExtractU32(qv1, g)
					isum0 = b.SDotAcc4x8(b.AndU32(q4b, cMask0F), qx0[4+g], isum0)
					isum1 = b.SDotAcc4x8(b.AndU32(b.ShrU32(q4b, b.ConstU32(4)), cMask0F), qx1[4+g], isum1)
				}
				cur := b.LoadVar(b.TypeF32, accs[r])
				cur = b.Fma(b.FMul(d1, dx0), b.SToF(isum0), cur)
				cur = b.FSub(cur, b.FMul(b.FMul(min1, dx0), sumQ0))
				cur = b.Fma(b.FMul(d2, dx1), b.SToF(isum1), cur)
				cur = b.FSub(cur, b.FMul(b.FMul(min2, dx1), sumQ1))
				b.StoreVar(accs[r], cur)
			}
		})

	case gguf.TypeQ6_K_SOA16:
		totalPasses := b.ShrU32(kVal, b.ConstU32(6))
		nBlocks := b.ShrU32(kVal, b.ConstU32(8))
		dRelWords := b.IMulU32(nBlocks, b.ConstU32(52)) // nBlocks * 208 / 4
		cMask0F := b.ConstU32(0x0F0F0F0F)
		cMask03 := b.ConstU32(0x03030303)
		c80 := b.ConstU32(0x80808080)
		c20 := b.ConstU32(0x20202020)
		b.ForU32(lane, totalPasses, stride, func(passIdx uint32) {
			blk := b.ShrU32(passIdx, b.ConstU32(2))
			half := b.AndU32(b.ShrU32(passIdx, b.ConstU32(1)), b.ConstU32(1))
			is := b.AndU32(passIdx, b.ConstU32(1))
			isHalf1 := b.INe(half, b.ConstU32(0))
			isShift := b.ShlU32(is, b.ConstU32(3))

			blkVecOff := b.IMulU32(blk, b.ConstU32(13))
			ql0Rel := b.IAddU32(b.ShlU32(half, b.ConstU32(2)), is)
			ql32Rel := b.IAddU32(ql0Rel, b.ConstU32(2))
			qhRel := b.IAddU32(b.ConstU32(8), b.IAddU32(b.ShlU32(half, b.ConstU32(1)), is))

			xBlkIdx0 := b.IAddU32(b.ShlU32(blk, b.ConstU32(3)), b.ShlU32(half, b.ConstU32(2)))
			xB0 := b.IAddU32(xWordOff, b.IMulU32(xBlkIdx0, b.ConstU32(Q8ActBlockWords)))
			xB1 := b.IAddU32(xB0, b.ConstU32(Q8ActBlockWords))
			xB2 := b.IAddU32(xB0, b.ConstU32(2*Q8ActBlockWords))
			xB3 := b.IAddU32(xB0, b.ConstU32(3*Q8ActBlockWords))
			dx0 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xB0))
			dx1 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xB1))
			dx2 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xB2))
			dx3 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xB3))
			qStart := b.IAddU32(b.ConstU32(2), b.ShlU32(is, b.ConstU32(2)))
			var qx0, qx1, qx2, qx3 [4]uint32
			for g := uint32(0); g < 4; g++ {
				qwOff := b.IAddU32(qStart, b.ConstU32(g))
				qx0[g] = b.LoadBufU32(bufActU32, b.IAddU32(xB0, qwOff))
				qx1[g] = b.LoadBufU32(bufActU32, b.IAddU32(xB1, qwOff))
				qx2[g] = b.LoadBufU32(bufActU32, b.IAddU32(xB2, qwOff))
				qx3[g] = b.LoadBufU32(bufActU32, b.IAddU32(xB3, qwOff))
			}

			for r := 0; r < nr; r++ {
				bVec := b.IAddU32(rowVec4s[r], blkVecOff)
				d := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWords[r], dRelWords), blk)
				scV := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(bVec, b.ConstU32(12)))
				scW0 := b.Select(b.TypeU32, isHalf1, b.ExtractU32(scV, 2), b.ExtractU32(scV, 0))
				scW1 := b.Select(b.TypeU32, isHalf1, b.ExtractU32(scV, 3), b.ExtractU32(scV, 1))
				scW0s := b.ShrU32(scW0, isShift)
				scW1s := b.ShrU32(scW1, isShift)
				sc0 := b.FMul(d, b.SToF(signExtLo8(b, scW0s)))
				sc2 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW0s, b.ConstU32(16)))))
				sc4 := b.FMul(d, b.SToF(signExtLo8(b, scW1s)))
				sc6 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW1s, b.ConstU32(16)))))

				ql0V := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(bVec, ql0Rel))
				ql32V := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(bVec, ql32Rel))
				qhV := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(bVec, qhRel))

				i0, i2, i4, i6 := b.ConstI32(0), b.ConstI32(0), b.ConstI32(0), b.ConstI32(0)
				for g := uint32(0); g < 4; g++ {
					ql0W := b.ExtractU32(ql0V, g)
					ql32W := b.ExtractU32(ql32V, g)
					qhW := b.ExtractU32(qhV, g)
					q1 := swarSub32(b, b.OrU32(b.AndU32(ql0W, cMask0F), b.ShlU32(b.AndU32(qhW, cMask03), b.ConstU32(4))), c80, c20)
					q2 := swarSub32(b, b.OrU32(b.AndU32(ql32W, cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(2)), cMask03), b.ConstU32(4))), c80, c20)
					q3 := swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql0W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(4)), cMask03), b.ConstU32(4))), c80, c20)
					q4 := swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql32W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(6)), cMask03), b.ConstU32(4))), c80, c20)
					i0 = b.SDotAcc4x8(q1, qx0[g], i0)
					i2 = b.SDotAcc4x8(q2, qx1[g], i2)
					i4 = b.SDotAcc4x8(q3, qx2[g], i4)
					i6 = b.SDotAcc4x8(q4, qx3[g], i6)
				}
				cur := b.LoadVar(b.TypeF32, accs[r])
				cur = b.Fma(b.FMul(sc0, dx0), b.SToF(i0), cur)
				cur = b.Fma(b.FMul(sc2, dx1), b.SToF(i2), cur)
				cur = b.Fma(b.FMul(sc4, dx2), b.SToF(i4), cur)
				cur = b.Fma(b.FMul(sc6, dx3), b.SToF(i6), cur)
				b.StoreVar(accs[r], cur)
			}
		})

	case gguf.TypeIQ4_XS_SOA16:
		totalSub := b.ShrU32(kVal, b.ConstU32(5)) // nBlocks * 8 = qs vec4 count
		lut := makeIQ4NLLut(b)
		b.ForU32(lane, totalSub, stride, func(subIdx uint32) {
			blk := b.ShrU32(subIdx, b.ConstU32(3))
			ib := b.AndU32(subIdx, b.ConstU32(7))
			ib4 := b.ShlU32(ib, b.ConstU32(2))
			ib2 := b.ShlU32(ib, b.ConstU32(1))
			hdrPairOff := b.IAddU32(totalSub, b.ShrU32(blk, b.ConstU32(1)))
			isBlkOdd := b.INe(b.AndU32(blk, b.ConstU32(1)), b.ConstU32(0))

			xBlk := b.IAddU32(xWordOff, b.IMulU32(subIdx, b.ConstU32(Q8ActBlockWords)))
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			}
			for r := 0; r < nr; r++ {
				hdrV := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4s[r], hdrPairOff))
				w0 := b.Select(b.TypeU32, isBlkOdd, b.ExtractU32(hdrV, 2), b.ExtractU32(hdrV, 0))
				scalesL := b.Select(b.TypeU32, isBlkOdd, b.ExtractU32(hdrV, 3), b.ExtractU32(hdrV, 1))
				d := b.UnpackHalfLo(w0)
				scalesH := b.ShrU32(w0, b.ConstU32(16))
				lsLo := b.AndU32(b.ShrU32(scalesL, ib4), b.ConstU32(0x0F))
				lsHi := b.ShlU32(b.AndU32(b.ShrU32(scalesH, ib2), b.ConstU32(3)), b.ConstU32(4))
				ls := b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))
				dl := b.FMul(d, b.SToF(ls))

				qv := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4s[r], subIdx))
				isum := b.ConstI32(0)
				for g := uint32(0); g < 4; g++ {
					q4 := b.ExtractU32(qv, g)
					qwLo, qwHi := lut.decodeWord(b, q4)
					isum = b.SDotAcc4x8(qwLo, qx[g], isum)
					isum = b.SDotAcc4x8(qwHi, qx[4+g], isum)
				}
				b.StoreVar(accs[r], b.Fma(b.FMul(dl, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[r])))
			}
		})

	case gguf.TypeIQ4_NL_SOA16:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		dRelWords := b.ShlU32(nBlocks, b.ConstU32(2)) // nBlocks * 4 u32 words
		lut := makeIQ4NLLut(b)
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			xBlk := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			}
			for r := 0; r < nr; r++ {
				qv := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4s[r], blk))
				dw := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWords[r], dRelWords), blk)
				isum := b.ConstI32(0)
				for g := uint32(0); g < 4; g++ {
					qwLo, qwHi := lut.decodeWord(b, b.ExtractU32(qv, g))
					isum = b.SDotAcc4x8(qwLo, qx[g], isum)
					isum = b.SDotAcc4x8(qwHi, qx[4+g], isum)
				}
				b.StoreVar(accs[r], b.Fma(b.FMul(dw, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[r])))
			}
		})

	case gguf.TypeQ4_0_SOA16:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		dRelWords := b.ShlU32(nBlocks, b.ConstU32(2))
		cMask0F := b.ConstU32(0x0F0F0F0F)
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			xBlk := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			sumQ := b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(1))))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			}
			for r := 0; r < nr; r++ {
				qv := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4s[r], blk))
				dw := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWords[r], dRelWords), blk)
				isum := b.ConstI32(0)
				for g := uint32(0); g < 4; g++ {
					q4 := b.ExtractU32(qv, g)
					isum = b.SDotAcc4x8(b.AndU32(q4, cMask0F), qx[g], isum)
					isum = b.SDotAcc4x8(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), qx[4+g], isum)
				}
				corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(8)))
				b.StoreVar(accs[r], b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, accs[r])))
			}
		})

	case gguf.TypeQ5_0_SOA16:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		qhRelWords := b.ShlU32(nBlocks, b.ConstU32(2)) // nBlocks * 4
		dRelWords := b.IMulU32(nBlocks, b.ConstU32(5)) // nBlocks * 5
		cMask0F := b.ConstU32(0x0F0F0F0F)
		cMask10 := b.ConstU32(0x10101010)
		cSwarMul := b.ConstU32(0x02040810)
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			xBlk := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			sumQ := b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(1))))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			}
			for r := 0; r < nr; r++ {
				qv := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4s[r], blk))
				qh := loadWU32(b, bufW, isVec4Buf, b.IAddU32(b.IAddU32(rowWords[r], qhRelWords), blk))
				dw := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWords[r], dRelWords), blk)
				isum := b.ConstI32(0)
				for g := uint32(0); g < 4; g++ {
					q4 := b.ExtractU32(qv, g)
					bitsLo := b.AndU32(b.ShrU32(qh, b.ConstU32(g*4)), b.ConstU32(0xF))
					hbLo := b.AndU32(b.IMulU32(bitsLo, cSwarMul), cMask10)
					qwLo := b.OrU32(b.AndU32(q4, cMask0F), hbLo)

					bitsHi := b.AndU32(b.ShrU32(qh, b.ConstU32(16+g*4)), b.ConstU32(0xF))
					hbHi := b.AndU32(b.IMulU32(bitsHi, cSwarMul), cMask10)
					qwHi := b.OrU32(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), hbHi)

					isum = b.SDotAcc4x8(qwLo, qx[g], isum)
					isum = b.SDotAcc4x8(qwHi, qx[4+g], isum)
				}
				corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(16)))
				b.StoreVar(accs[r], b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, accs[r])))
			}
		})
	}

	out := make([]uint32, nr)
	for r := 0; r < nr; r++ {
		out[r] = b.LoadVar(b.TypeF32, accs[r])
	}
	return out
}

// =========================================================================
// 2. Native 128-bit uvec4 Weight Loader for EmitMatMul2DSLMConfig!
//    Loads 16 bytes directly from bufW (uvec4[]) into sWq with 0 unaligned workarounds!
// =========================================================================

func emitLoadWSLM_SOA16(
	b *Builder, wt gguf.GGMLType,
	bufW, wRowByte, kVal, kb, wR, wHalf, wIsH0, wDstSlot uint32,
	sWq, sWd, sWm uint32,
	cMask0F, cMask10, cSwarMul, cMask03, c80, c20 uint32,
	iq4Lut iq4NLLut,
) bool {
	rowVec4 := b.ShrU32(wRowByte, b.ConstU32(4))
	rowWord := b.ShrU32(wRowByte, b.ConstU32(2))

	switch wt {
	case gguf.TypeQ8_0_SOA16:
		nBlks := b.ShrU32(kVal, b.ConstU32(5))
		dRelWords := b.ShlU32(nBlks, b.ConstU32(3))
		b.If(wIsH0, func() {
			b.StoreSharedF32(sWd, wR, loadF16FromW(b, bufW, true, b.IAddU32(rowWord, dRelWords), kb))
		})
		v := b.LoadBufUVec4(bufW, b.IAddU32(rowVec4, b.IAddU32(b.ShlU32(kb, b.ConstU32(1)), wHalf)))
		b.StoreSharedUVec4(sWq, wDstSlot, v)
		return true

	case gguf.TypeQ4_0_SOA16:
		nBlks := b.ShrU32(kVal, b.ConstU32(5))
		dRelWords := b.ShlU32(nBlks, b.ConstU32(2))
		b.If(wIsH0, func() {
			dw := loadF16FromW(b, bufW, true, b.IAddU32(rowWord, dRelWords), kb)
			b.StoreSharedF32(sWd, wR, dw)
			b.StoreSharedF32(sWm, wR, b.FMul(dw, b.ConstF32(-8.0)))
		})
		qv := b.LoadBufUVec4(bufW, b.IAddU32(rowVec4, kb))
		nibShift := b.ShlU32(wHalf, b.ConstU32(2))
		var vals [4]uint32
		for j := uint32(0); j < 4; j++ {
			vals[j] = b.AndU32(b.ShrU32(b.ExtractU32(qv, j), nibShift), cMask0F)
		}
		b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))
		return true

	case gguf.TypeQ5_0_SOA16:
		nBlks := b.ShrU32(kVal, b.ConstU32(5))
		qhRelWords := b.ShlU32(nBlks, b.ConstU32(2))
		dRelWords := b.IMulU32(nBlks, b.ConstU32(5))
		b.If(wIsH0, func() {
			dw := loadF16FromW(b, bufW, true, b.IAddU32(rowWord, dRelWords), kb)
			b.StoreSharedF32(sWd, wR, dw)
			b.StoreSharedF32(sWm, wR, b.FMul(dw, b.ConstF32(-16.0)))
		})
		qv := b.LoadBufUVec4(bufW, b.IAddU32(rowVec4, kb))
		qh := loadU32FromUVec4(b, bufW, b.IAddU32(b.IAddU32(rowWord, qhRelWords), kb))
		nibShift := b.ShlU32(wHalf, b.ConstU32(2))
		qhBase := b.ShlU32(wHalf, b.ConstU32(4))
		var vals [4]uint32
		for j := uint32(0); j < 4; j++ {
			q4 := b.ExtractU32(qv, j)
			bits := b.AndU32(b.ShrU32(qh, b.IAddU32(qhBase, b.ConstU32(j*4))), b.ConstU32(0xF))
			hb := b.AndU32(b.IMulU32(bits, cSwarMul), cMask10)
			vals[j] = b.OrU32(b.AndU32(b.ShrU32(q4, nibShift), cMask0F), hb)
		}
		b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))
		return true

	case gguf.TypeQ4_K:
		blk := b.ShrU32(kb, b.ConstU32(3))
		sub := b.AndU32(kb, b.ConstU32(7))
		chunk := b.ShrU32(sub, b.ConstU32(1))
		isHi := b.AndU32(sub, b.ConstU32(1))
		bVec := b.IAddU32(rowVec4, b.IMulU32(blk, b.ConstU32(9)))
		b.If(wIsH0, func() {
			hdr := b.LoadBufUVec4(bufW, bVec)
			ddm := b.UnpackHalf2x16(b.ExtractU32(hdr, 0))
			d := b.ExtractF32(ddm, 0)
			dmin := b.ExtractF32(ddm, 1)
			sc0, m0, sc1, m1 := unpackScaleMinK4FromWords(b, b.ExtractU32(hdr, 1), b.ExtractU32(hdr, 2), b.ExtractU32(hdr, 3), chunk)
			isHiB := b.INe(isHi, b.ConstU32(0))
			sc := b.Select(b.TypeU32, isHiB, sc1, sc0)
			mn := b.Select(b.TypeU32, isHiB, m1, m0)
			b.StoreSharedF32(sWd, wR, b.FMul(d, b.UToF(sc)))
			b.StoreSharedF32(sWm, wR, b.FNeg(b.FMul(dmin, b.UToF(mn))))
		})
		qv := b.LoadBufUVec4(bufW, b.IAddU32(bVec, b.IAddU32(b.ConstU32(1), b.IAddU32(b.ShlU32(chunk, b.ConstU32(1)), wHalf))))
		nibShift := b.ShlU32(isHi, b.ConstU32(2))
		var vals [4]uint32
		for j := uint32(0); j < 4; j++ {
			vals[j] = b.AndU32(b.ShrU32(b.ExtractU32(qv, j), nibShift), cMask0F)
		}
		b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))
		return true

	case gguf.TypeQ6_K_SOA16:
		nBlks := b.ShrU32(kVal, b.ConstU32(8))
		dRelWords := b.IMulU32(nBlks, b.ConstU32(52))
		blk := b.ShrU32(kb, b.ConstU32(3))
		sub := b.AndU32(kb, b.ConstU32(7))
		half := b.ShrU32(sub, b.ConstU32(2))
		quad := b.AndU32(sub, b.ConstU32(3))
		bVec := b.IAddU32(rowVec4, b.IMulU32(blk, b.ConstU32(13)))
		b.If(wIsH0, func() {
			d := loadF16FromW(b, bufW, true, b.IAddU32(rowWord, dRelWords), blk)
			scV := b.LoadBufUVec4(bufW, b.IAddU32(bVec, b.ConstU32(12)))
			scIdx := b.ShrU32(sub, b.ConstU32(1))
			sc01 := b.Select(b.TypeU32, b.INe(b.AndU32(scIdx, b.ConstU32(1)), b.ConstU32(0)), b.ExtractU32(scV, 1), b.ExtractU32(scV, 0))
			sc23 := b.Select(b.TypeU32, b.INe(b.AndU32(scIdx, b.ConstU32(1)), b.ConstU32(0)), b.ExtractU32(scV, 3), b.ExtractU32(scV, 2))
			scWord := b.Select(b.TypeU32, b.INe(b.AndU32(scIdx, b.ConstU32(2)), b.ConstU32(0)), sc23, sc01)
			scPair := b.ShrU32(scWord, b.ShlU32(b.AndU32(sub, b.ConstU32(1)), b.ConstU32(4)))
			b.StoreSharedF32(sWd, wR, b.FMul(d, b.SToF(signExtLo8(b, scPair))))
			b.StoreSharedF32(sWm, wR, b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scPair, b.ConstU32(8))))))
		})
		qlVec := b.IAddU32(bVec, b.IAddU32(b.ShlU32(half, b.ConstU32(2)), b.IAddU32(b.ShlU32(b.AndU32(quad, b.ConstU32(1)), b.ConstU32(1)), wHalf)))
		qhVec := b.IAddU32(bVec, b.IAddU32(b.ConstU32(8), b.IAddU32(b.ShlU32(half, b.ConstU32(1)), wHalf)))
		qlV := b.LoadBufUVec4(bufW, qlVec)
		qhV := b.LoadBufUVec4(bufW, qhVec)
		qlShift := b.ShlU32(b.AndU32(quad, b.ConstU32(2)), b.ConstU32(1))
		qhShift := b.ShlU32(quad, b.ConstU32(1))
		var vals [4]uint32
		for j := uint32(0); j < 4; j++ {
			qlN := b.AndU32(b.ShrU32(b.ExtractU32(qlV, j), qlShift), cMask0F)
			qhB := b.ShlU32(b.AndU32(b.ShrU32(b.ExtractU32(qhV, j), qhShift), cMask03), b.ConstU32(4))
			vals[j] = swarSub32(b, b.OrU32(qlN, qhB), c80, c20)
		}
		b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))
		return true

	case gguf.TypeIQ4_NL_SOA16:
		nBlks := b.ShrU32(kVal, b.ConstU32(5))
		dRelWords := b.ShlU32(nBlks, b.ConstU32(2))
		b.If(wIsH0, func() {
			b.StoreSharedF32(sWd, wR, loadF16FromW(b, bufW, true, b.IAddU32(rowWord, dRelWords), kb))
		})
		qv := b.LoadBufUVec4(bufW, b.IAddU32(rowVec4, kb))
		isHi := b.INe(wHalf, b.ConstU32(0))
		var vals [4]uint32
		for j := uint32(0); j < 4; j++ {
			q4 := b.ExtractU32(qv, j)
			vals[j] = b.Select(b.TypeU32, isHi, iq4Lut.pack4Nibbles(b, q4, true), iq4Lut.pack4Nibbles(b, q4, false))
		}
		b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))
		return true

	case gguf.TypeIQ4_XS_SOA16:
		totalSub := b.ShrU32(kVal, b.ConstU32(5))
		blk := b.ShrU32(kb, b.ConstU32(3))
		ib := b.AndU32(kb, b.ConstU32(7))
		b.If(wIsH0, func() {
			hdrPairOff := b.IAddU32(totalSub, b.ShrU32(blk, b.ConstU32(1)))
			isBlkOdd := b.INe(b.AndU32(blk, b.ConstU32(1)), b.ConstU32(0))
			hdrV := b.LoadBufUVec4(bufW, b.IAddU32(rowVec4, hdrPairOff))
			w0 := b.Select(b.TypeU32, isBlkOdd, b.ExtractU32(hdrV, 2), b.ExtractU32(hdrV, 0))
			scalesL := b.Select(b.TypeU32, isBlkOdd, b.ExtractU32(hdrV, 3), b.ExtractU32(hdrV, 1))
			d := b.UnpackHalfLo(w0)
			scalesH := b.ShrU32(w0, b.ConstU32(16))
			lsLo := b.AndU32(b.ShrU32(scalesL, b.ShlU32(ib, b.ConstU32(2))), b.ConstU32(0x0F))
			lsHi := b.ShlU32(b.AndU32(b.ShrU32(scalesH, b.ShlU32(ib, b.ConstU32(1))), b.ConstU32(3)), b.ConstU32(4))
			ls := b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))
			b.StoreSharedF32(sWd, wR, b.FMul(d, b.SToF(ls)))
		})
		qv := b.LoadBufUVec4(bufW, b.IAddU32(rowVec4, kb))
		isHi := b.INe(wHalf, b.ConstU32(0))
		var vals [4]uint32
		for j := uint32(0); j < 4; j++ {
			q4 := b.ExtractU32(qv, j)
			vals[j] = b.Select(b.TypeU32, isHi, iq4Lut.pack4Nibbles(b, q4, true), iq4Lut.pack4Nibbles(b, q4, false))
		}
		b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))
		return true
	}
	return false
}

// =========================================================================
// 3. Zero-SLM Coalesced-K 128-bit uvec4 Q8_0_SOA16 GEMM (OpUDotAccSat!)
//    Replaces 9 unaligned scalar loads + 16 shifts + 8 ORs + 9 selects per row
//    with 2 native 128-bit LoadBufUVec4 loads!
// =========================================================================

func EmitMatMulCoalK8x4Q8SOA16(epi compose.EpilogueFlags) []uint32 {
	const (
		tpr  = uint32(8)
		rpwg = uint32(8)
		tm   = uint32(8)
		tn   = uint32(4)
	)
	b := NewBuilder(tpr, rpwg, true)
	bufW := b.AddStorageBufferUVec4(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(12)

	wgID := b.WorkgroupID()
	wgN := b.ExtractU32(wgID, 0)
	wgM := b.ExtractU32(wgID, 1)
	lid := b.LocalInvocationID()
	lane := b.ExtractU32(lid, 0)
	rowInWG := b.ExtractU32(lid, 1)

	wByteOff := b.LoadPushU32(0)
	wRowBytes := b.LoadPushU32(1)
	nVal := b.LoadPushU32(2)
	kVal := b.LoadPushU32(3)
	bVal := b.LoadPushU32(4)
	xQ8Off := b.LoadPushU32(5)
	xQ8Stride := b.LoadPushU32(6)
	outOff := b.LoadPushU32(7)
	outStride := b.LoadPushU32(8)
	resOff := b.LoadPushU32(9)
	resStride := b.LoadPushU32(10)
	biasByteOff := b.LoadPushU32(11)

	baseRow := b.IAddU32(b.IMulU32(wgN, b.ConstU32(rpwg*tn)), b.IMulU32(rowInWG, b.ConstU32(tn)))
	baseTok := b.IMulU32(wgM, b.ConstU32(tm))
	lastRow := b.ISubU32(nVal, b.ConstU32(1))
	lastTok := b.ISubU32(bVal, b.ConstU32(1))

	var acc [tm][tn]uint32
	for i := uint32(0); i < tm; i++ {
		for j := uint32(0); j < tn; j++ {
			acc[i][j] = b.LocalVarF32(b.ConstF32(0))
		}
	}
	var wRowVec4s [tn]uint32
	var wRowWords [tn]uint32
	for j := uint32(0); j < tn; j++ {
		r := b.IAddU32(baseRow, b.ConstU32(j))
		safeR := b.Select(b.TypeU32, b.ULt(r, nVal), r, lastRow)
		rb := b.IAddU32(wByteOff, b.IMulU32(safeR, wRowBytes))
		wRowVec4s[j] = b.ShrU32(rb, b.ConstU32(4))
		wRowWords[j] = b.ShrU32(rb, b.ConstU32(2))
	}
	var xToks [tm]uint32
	for i := uint32(0); i < tm; i++ {
		m := b.IAddU32(baseTok, b.ConstU32(i))
		safeM := b.Select(b.TypeU32, b.ULt(m, bVal), m, lastTok)
		xToks[i] = b.IAddU32(xQ8Off, b.IMulU32(safeM, xQ8Stride))
	}

	c80 := b.ConstU32(0x80808080)
	cOnes := b.ConstU32(0x01010101)
	cNeg128 := b.ConstF32(-128.0)
	nBlks := b.ShrU32(kVal, b.ConstU32(5))
	dRelWords := b.ShlU32(nBlks, b.ConstU32(3))

	b.ForU32(lane, nBlks, b.ConstU32(tpr), func(kb uint32) {
		blkVecOff := b.ShlU32(kb, b.ConstU32(1))
		blkOffX := b.IMulU32(kb, b.ConstU32(Q8ActBlockWords))
		var qw [tn][8]uint32
		var dw, dm, wCorr [tn]uint32
		for j := uint32(0); j < tn; j++ {
			v0 := b.LoadBufUVec4(bufW, b.IAddU32(wRowVec4s[j], blkVecOff))
			v1 := b.LoadBufUVec4(bufW, b.IAddU32(wRowVec4s[j], b.IAddU32(blkVecOff, b.ConstU32(1))))
			dw[j] = loadF16FromW(b, bufW, true, b.IAddU32(wRowWords[j], dRelWords), kb)
			sumW := b.ConstU32(0)
			for g := uint32(0); g < 4; g++ {
				va := b.XorU32(b.ExtractU32(v0, g), c80)
				sumW = b.UDotAcc4x8(va, cOnes, sumW)
				qw[j][g] = va
			}
			for g := uint32(0); g < 4; g++ {
				vb := b.XorU32(b.ExtractU32(v1, g), c80)
				sumW = b.UDotAcc4x8(vb, cOnes, sumW)
				qw[j][4+g] = vb
			}
			dm[j] = b.FMul(dw[j], cNeg128)
			wCorr[j] = b.FMul(dm[j], b.UToF(sumW))
		}
		for i := uint32(0); i < tm; i++ {
			xb := b.IAddU32(xToks[i], blkOffX)
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xb))
			sx := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xb, b.ConstU32(1)))))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.XorU32(b.LoadBufU32(bufActU32, b.IAddU32(xb, b.ConstU32(2+g))), c80)
			}
			for j := uint32(0); j < tn; j++ {
				u := b.ConstU32(0)
				for g := 0; g < 8; g++ {
					u = b.UDotAcc4x8(qw[j][g], qx[g], u)
				}
				val := b.Fma(dm[j], sx, b.Fma(dw[j], b.UToF(u), wCorr[j]))
				b.StoreVar(acc[i][j], b.Fma(dx, val, b.LoadVar(b.TypeF32, acc[i][j])))
			}
		}
	})

	for i := uint32(0); i < tm; i++ {
		tokIdx := b.IAddU32(baseTok, b.ConstU32(i))
		tokOutBase := b.IAddU32(outOff, b.IMulU32(tokIdx, outStride))
		var tokResBase uint32
		if epi&(compose.EpiAddResidual|compose.EpiMulResidual) != 0 {
			tokResBase = b.IAddU32(resOff, b.IMulU32(tokIdx, resStride))
		}
		for j := uint32(0); j < tn; j++ {
			sum := b.LoadVar(b.TypeF32, acc[i][j])
			for mask := tpr >> 1; mask >= 1; mask >>= 1 {
				sum = b.FAdd(sum, b.SubgroupShuffleXor(sum, b.ConstU32(mask)))
			}
			rowIdx := b.IAddU32(baseRow, b.ConstU32(j))
			b.If(b.IEq(lane, b.ConstU32(0)), func() {
				b.If(b.LogicalAnd(b.ULt(tokIdx, bVal), b.ULt(rowIdx, nVal)), func() {
					emitGEMMEpilogueStoreVec4(b, bufW, true, bufActF32, sum, tokOutBase, tokResBase, rowIdx, biasByteOff, epi)
				})
			})
		}
	}
	return b.Build()
}

// emitGEMMEpilogueStoreVec4 matches emitGEMMEpilogueStore while supporting uvec4[] bufW.
func emitGEMMEpilogueStoreVec4(b *Builder, bufW uint32, isVec4Buf bool, bufActF32, val, tokOutBase, tokResBase, rowIdx, biasByteOff uint32, epi compose.EpilogueFlags) {
	if epi&compose.EpiAddBias != 0 {
		bWord := b.IAddU32(b.ShrU32(biasByteOff, b.ConstU32(2)), rowIdx)
		val = b.FAdd(val, b.Bitcast(b.TypeF32, loadWU32(b, bufW, isVec4Buf, bWord)))
	}
	if epi&compose.EpiSiLU != 0 {
		val = emitActivation(b, ActSiLU, val)
	}
	if epi&compose.EpiGeLU != 0 {
		val = emitActivation(b, ActGeLU, val)
	}
	if epi&compose.EpiAddResidual != 0 {
		val = b.FAdd(val, b.LoadBufF32(bufActF32, b.IAddU32(tokResBase, rowIdx)))
	}
	if epi&compose.EpiMulResidual != 0 {
		val = b.FMul(val, b.LoadBufF32(bufActF32, b.IAddU32(tokResBase, rowIdx)))
	}
	b.StoreBufF32(bufActF32, b.IAddU32(tokOutBase, rowIdx), val)
}

// =========================================================================
// 4. Tiled Multi-Token GPU GEMM Producer for SOA16 types (used by prefill / FFN)
// =========================================================================

func emitTiledDotSOA16(b *Builder, wt gguf.GGMLType, bufW uint32, isVec4Buf bool, bufActU32, wRowByteOff uint32, xTokOffs []uint32, kVal, lane, stride uint32, accs []uint32) bool {
	bm := len(xTokOffs)
	rowVec4 := b.ShrU32(wRowByteOff, b.ConstU32(4))
	rowWord := b.ShrU32(wRowByteOff, b.ConstU32(2))

	switch wt {
	case gguf.TypeQ8_0_SOA16:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		dRelWords := b.ShlU32(nBlocks, b.ConstU32(3))
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			blkVec := b.ShlU32(blk, b.ConstU32(1))
			v0 := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4, blkVec))
			v1 := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4, b.IAddU32(blkVec, b.ConstU32(1))))
			dw := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWord, dRelWords), blk)
			var qw [8]uint32
			for g := uint32(0); g < 4; g++ {
				qw[g] = b.ExtractU32(v0, g)
				qw[4+g] = b.ExtractU32(v1, g)
			}
			blkOffX := b.IMulU32(blk, b.ConstU32(Q8ActBlockWords))
			for m := 0; m < bm; m++ {
				xb := b.IAddU32(xTokOffs[m], blkOffX)
				dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xb))
				isum := b.ConstI32(0)
				for g := uint32(0); g < 8; g++ {
					qx := b.LoadBufU32(bufActU32, b.IAddU32(xb, b.ConstU32(2+g)))
					isum = b.SDotAcc4x8(qw[g], qx, isum)
				}
				b.StoreVar(accs[m], b.Fma(b.FMul(dw, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[m])))
			}
		})
		return true

	case gguf.TypeQ6_K_SOA16:
		totalPasses := b.ShrU32(kVal, b.ConstU32(6))
		nBlocks := b.ShrU32(kVal, b.ConstU32(8))
		dRelWords := b.IMulU32(nBlocks, b.ConstU32(52))
		cMask0F := b.ConstU32(0x0F0F0F0F)
		cMask03 := b.ConstU32(0x03030303)
		c80 := b.ConstU32(0x80808080)
		c20 := b.ConstU32(0x20202020)
		b.ForU32(lane, totalPasses, stride, func(passIdx uint32) {
			blk := b.ShrU32(passIdx, b.ConstU32(2))
			half := b.AndU32(b.ShrU32(passIdx, b.ConstU32(1)), b.ConstU32(1))
			is := b.AndU32(passIdx, b.ConstU32(1))
			isHalf1 := b.INe(half, b.ConstU32(0))
			isShift := b.ShlU32(is, b.ConstU32(3))
			bVec := b.IAddU32(rowVec4, b.IMulU32(blk, b.ConstU32(13)))

			d := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWord, dRelWords), blk)
			scV := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(bVec, b.ConstU32(12)))
			scW0 := b.Select(b.TypeU32, isHalf1, b.ExtractU32(scV, 2), b.ExtractU32(scV, 0))
			scW1 := b.Select(b.TypeU32, isHalf1, b.ExtractU32(scV, 3), b.ExtractU32(scV, 1))
			scW0s := b.ShrU32(scW0, isShift)
			scW1s := b.ShrU32(scW1, isShift)
			sc0 := b.FMul(d, b.SToF(signExtLo8(b, scW0s)))
			sc2 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW0s, b.ConstU32(16)))))
			sc4 := b.FMul(d, b.SToF(signExtLo8(b, scW1s)))
			sc6 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW1s, b.ConstU32(16)))))

			ql0Rel := b.IAddU32(b.ShlU32(half, b.ConstU32(2)), is)
			ql0V := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(bVec, ql0Rel))
			ql32V := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(bVec, b.IAddU32(ql0Rel, b.ConstU32(2))))
			qhV := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(bVec, b.IAddU32(b.ConstU32(8), b.IAddU32(b.ShlU32(half, b.ConstU32(1)), is))))

			var q1, q2, q3, q4 [4]uint32
			for g := uint32(0); g < 4; g++ {
				ql0W := b.ExtractU32(ql0V, g)
				ql32W := b.ExtractU32(ql32V, g)
				qhW := b.ExtractU32(qhV, g)
				q1[g] = swarSub32(b, b.OrU32(b.AndU32(ql0W, cMask0F), b.ShlU32(b.AndU32(qhW, cMask03), b.ConstU32(4))), c80, c20)
				q2[g] = swarSub32(b, b.OrU32(b.AndU32(ql32W, cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(2)), cMask03), b.ConstU32(4))), c80, c20)
				q3[g] = swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql0W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(4)), cMask03), b.ConstU32(4))), c80, c20)
				q4[g] = swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql32W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(6)), cMask03), b.ConstU32(4))), c80, c20)
			}
			xBlkIdx0 := b.IAddU32(b.ShlU32(blk, b.ConstU32(3)), b.ShlU32(half, b.ConstU32(2)))
			xOff0 := b.IMulU32(xBlkIdx0, b.ConstU32(Q8ActBlockWords))
			qStart := b.IAddU32(b.ConstU32(2), b.ShlU32(is, b.ConstU32(2)))
			for m := 0; m < bm; m++ {
				xB0 := b.IAddU32(xTokOffs[m], xOff0)
				xB1 := b.IAddU32(xB0, b.ConstU32(Q8ActBlockWords))
				xB2 := b.IAddU32(xB0, b.ConstU32(2*Q8ActBlockWords))
				xB3 := b.IAddU32(xB0, b.ConstU32(3*Q8ActBlockWords))
				dx0 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xB0))
				dx1 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xB1))
				dx2 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xB2))
				dx3 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xB3))
				i0, i2, i4, i6 := b.ConstI32(0), b.ConstI32(0), b.ConstI32(0), b.ConstI32(0)
				for g := uint32(0); g < 4; g++ {
					qwOff := b.IAddU32(qStart, b.ConstU32(g))
					i0 = b.SDotAcc4x8(q1[g], b.LoadBufU32(bufActU32, b.IAddU32(xB0, qwOff)), i0)
					i2 = b.SDotAcc4x8(q2[g], b.LoadBufU32(bufActU32, b.IAddU32(xB1, qwOff)), i2)
					i4 = b.SDotAcc4x8(q3[g], b.LoadBufU32(bufActU32, b.IAddU32(xB2, qwOff)), i4)
					i6 = b.SDotAcc4x8(q4[g], b.LoadBufU32(bufActU32, b.IAddU32(xB3, qwOff)), i6)
				}
				cur := b.LoadVar(b.TypeF32, accs[m])
				cur = b.Fma(b.FMul(sc0, dx0), b.SToF(i0), cur)
				cur = b.Fma(b.FMul(sc2, dx1), b.SToF(i2), cur)
				cur = b.Fma(b.FMul(sc4, dx2), b.SToF(i4), cur)
				cur = b.Fma(b.FMul(sc6, dx3), b.SToF(i6), cur)
				b.StoreVar(accs[m], cur)
			}
		})
		return true

	case gguf.TypeIQ4_XS_SOA16:
		totalSub := b.ShrU32(kVal, b.ConstU32(5))
		lut := makeIQ4NLLut(b)
		b.ForU32(lane, totalSub, stride, func(subIdx uint32) {
			blk := b.ShrU32(subIdx, b.ConstU32(3))
			ib := b.AndU32(subIdx, b.ConstU32(7))
			hdrPairOff := b.IAddU32(totalSub, b.ShrU32(blk, b.ConstU32(1)))
			isBlkOdd := b.INe(b.AndU32(blk, b.ConstU32(1)), b.ConstU32(0))
			hdrV := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4, hdrPairOff))
			w0 := b.Select(b.TypeU32, isBlkOdd, b.ExtractU32(hdrV, 2), b.ExtractU32(hdrV, 0))
			scalesL := b.Select(b.TypeU32, isBlkOdd, b.ExtractU32(hdrV, 3), b.ExtractU32(hdrV, 1))
			d := b.UnpackHalfLo(w0)
			scalesH := b.ShrU32(w0, b.ConstU32(16))
			lsLo := b.AndU32(b.ShrU32(scalesL, b.ShlU32(ib, b.ConstU32(2))), b.ConstU32(0x0F))
			lsHi := b.ShlU32(b.AndU32(b.ShrU32(scalesH, b.ShlU32(ib, b.ConstU32(1))), b.ConstU32(3)), b.ConstU32(4))
			ls := b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))
			dl := b.FMul(d, b.SToF(ls))

			qv := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4, subIdx))
			var qw [8]uint32
			for g := uint32(0); g < 4; g++ {
				qw[g], qw[4+g] = lut.decodeWord(b, b.ExtractU32(qv, g))
			}
			blkOffX := b.IMulU32(subIdx, b.ConstU32(Q8ActBlockWords))
			for m := 0; m < bm; m++ {
				xb := b.IAddU32(xTokOffs[m], blkOffX)
				dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xb))
				isum := b.ConstI32(0)
				for g := uint32(0); g < 8; g++ {
					isum = b.SDotAcc4x8(qw[g], b.LoadBufU32(bufActU32, b.IAddU32(xb, b.ConstU32(2+g))), isum)
				}
				b.StoreVar(accs[m], b.Fma(b.FMul(dl, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[m])))
			}
		})
		return true

	case gguf.TypeIQ4_NL_SOA16:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		dRelWords := b.ShlU32(nBlocks, b.ConstU32(2))
		lut := makeIQ4NLLut(b)
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			qv := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4, blk))
			dw := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWord, dRelWords), blk)
			var qw [8]uint32
			for g := uint32(0); g < 4; g++ {
				qw[g], qw[4+g] = lut.decodeWord(b, b.ExtractU32(qv, g))
			}
			blkOffX := b.IMulU32(blk, b.ConstU32(Q8ActBlockWords))
			for m := 0; m < bm; m++ {
				xb := b.IAddU32(xTokOffs[m], blkOffX)
				dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xb))
				isum := b.ConstI32(0)
				for g := uint32(0); g < 8; g++ {
					isum = b.SDotAcc4x8(qw[g], b.LoadBufU32(bufActU32, b.IAddU32(xb, b.ConstU32(2+g))), isum)
				}
				b.StoreVar(accs[m], b.Fma(b.FMul(dw, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[m])))
			}
		})
		return true

	case gguf.TypeQ4_0_SOA16:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		dRelWords := b.ShlU32(nBlocks, b.ConstU32(2))
		cMask0F := b.ConstU32(0x0F0F0F0F)
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			qv := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4, blk))
			dw := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWord, dRelWords), blk)
			var qw [8]uint32
			for g := uint32(0); g < 4; g++ {
				q4 := b.ExtractU32(qv, g)
				qw[g] = b.AndU32(q4, cMask0F)
				qw[4+g] = b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F)
			}
			blkOffX := b.IMulU32(blk, b.ConstU32(Q8ActBlockWords))
			for m := 0; m < bm; m++ {
				xb := b.IAddU32(xTokOffs[m], blkOffX)
				dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xb))
				sumQ := b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xb, b.ConstU32(1))))
				isum := b.ConstI32(0)
				for g := uint32(0); g < 8; g++ {
					isum = b.SDotAcc4x8(qw[g], b.LoadBufU32(bufActU32, b.IAddU32(xb, b.ConstU32(2+g))), isum)
				}
				corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(8)))
				b.StoreVar(accs[m], b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, accs[m])))
			}
		})
		return true

	case gguf.TypeQ5_0_SOA16:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		qhRelWords := b.ShlU32(nBlocks, b.ConstU32(2))
		dRelWords := b.IMulU32(nBlocks, b.ConstU32(5))
		cMask0F := b.ConstU32(0x0F0F0F0F)
		cMask10 := b.ConstU32(0x10101010)
		cSwarMul := b.ConstU32(0x02040810)
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			qv := loadWVec4(b, bufW, isVec4Buf, b.IAddU32(rowVec4, blk))
			qh := loadWU32(b, bufW, isVec4Buf, b.IAddU32(b.IAddU32(rowWord, qhRelWords), blk))
			dw := loadF16FromW(b, bufW, isVec4Buf, b.IAddU32(rowWord, dRelWords), blk)
			var qw [8]uint32
			for g := uint32(0); g < 4; g++ {
				q4 := b.ExtractU32(qv, g)
				bitsLo := b.AndU32(b.ShrU32(qh, b.ConstU32(g*4)), b.ConstU32(0xF))
				hbLo := b.AndU32(b.IMulU32(bitsLo, cSwarMul), cMask10)
				qw[g] = b.OrU32(b.AndU32(q4, cMask0F), hbLo)
				bitsHi := b.AndU32(b.ShrU32(qh, b.ConstU32(16+g*4)), b.ConstU32(0xF))
				hbHi := b.AndU32(b.IMulU32(bitsHi, cSwarMul), cMask10)
				qw[4+g] = b.OrU32(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), hbHi)
			}
			blkOffX := b.IMulU32(blk, b.ConstU32(Q8ActBlockWords))
			for m := 0; m < bm; m++ {
				xb := b.IAddU32(xTokOffs[m], blkOffX)
				dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xb))
				sumQ := b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xb, b.ConstU32(1))))
				isum := b.ConstI32(0)
				for g := uint32(0); g < 8; g++ {
					isum = b.SDotAcc4x8(qw[g], b.LoadBufU32(bufActU32, b.IAddU32(xb, b.ConstU32(2+g))), isum)
				}
				corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(16)))
				b.StoreVar(accs[m], b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, accs[m])))
			}
		})
		return true
	}
	return false
}

// =========================================================================
// 5. Single-Element Dequantization for SOA16 Tied Embedding Tables!
// =========================================================================

func emitDequantSingleElemSOA16(b *Builder, wt gguf.GGMLType, bufW, rowByte, idx, dim uint32) (uint32, bool) {
	rowWord := b.ShrU32(rowByte, b.ConstU32(2))
	switch wt {
	case gguf.TypeQ8_0_SOA16:
		nBlocks := b.ShrU32(dim, b.ConstU32(5))
		blk := b.ShrU32(idx, b.ConstU32(5))
		d := loadF16FromW(b, bufW, false, b.IAddU32(rowWord, b.ShlU32(nBlocks, b.ConstU32(3))), blk)
		qi := b.SToF(loadI8(b, bufW, b.IAddU32(rowByte, idx)))
		return b.FMul(d, qi), true

	case gguf.TypeQ6_K_SOA16:
		nBlocks := b.ShrU32(dim, b.ConstU32(8))
		blk := b.ShrU32(idx, b.ConstU32(8))
		rem := b.AndU32(idx, b.ConstU32(255))
		half := b.ShrU32(rem, b.ConstU32(7))
		inHalf := b.AndU32(rem, b.ConstU32(127))
		quad := b.ShrU32(inHalf, b.ConstU32(5))
		l := b.AndU32(inHalf, b.ConstU32(31))
		is := b.ShrU32(l, b.ConstU32(4))

		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(208)))
		d := loadF16FromW(b, bufW, false, b.IAddU32(rowWord, b.IMulU32(nBlocks, b.ConstU32(52))), blk)
		scIdx := b.IAddU32(b.ShlU32(half, b.ConstU32(3)), b.IAddU32(b.ShlU32(quad, b.ConstU32(1)), is))
		sc := b.SToF(loadI8(b, bufW, b.IAddU32(blkByte, b.IAddU32(b.ConstU32(192), scIdx))))
		qlOff := b.IAddU32(b.ShlU32(half, b.ConstU32(6)), b.IAddU32(b.ShlU32(b.AndU32(quad, b.ConstU32(1)), b.ConstU32(5)), l))
		qlByte := loadU8(b, bufW, b.IAddU32(blkByte, qlOff))
		qlNib := b.Select(b.TypeU32, b.UGt(quad, b.ConstU32(1)), b.ShrU32(qlByte, b.ConstU32(4)), b.AndU32(qlByte, b.ConstU32(0x0F)))
		qhOff := b.IAddU32(b.ConstU32(128), b.IAddU32(b.ShlU32(half, b.ConstU32(5)), l))
		qhByte := loadU8(b, bufW, b.IAddU32(blkByte, qhOff))
		qhBits := b.AndU32(b.ShrU32(qhByte, b.ShlU32(quad, b.ConstU32(1))), b.ConstU32(3))
		qVal := b.FSub(b.UToF(b.OrU32(qlNib, b.ShlU32(qhBits, b.ConstU32(4)))), b.ConstF32(32.0))
		return b.FMul(b.FMul(d, sc), qVal), true

	case gguf.TypeIQ4_XS_SOA16:
		totalSub := b.ShrU32(dim, b.ConstU32(5))
		blk := b.ShrU32(idx, b.ConstU32(8))
		rem := b.AndU32(idx, b.ConstU32(255))
		ib := b.ShrU32(rem, b.ConstU32(5))
		subRem := b.AndU32(rem, b.ConstU32(31))
		isHi := b.UGt(subRem, b.ConstU32(15))
		j := b.AndU32(subRem, b.ConstU32(15))
		hdrWord := b.IAddU32(b.IAddU32(rowWord, b.ShlU32(totalSub, b.ConstU32(2))), b.ShlU32(blk, b.ConstU32(1)))
		w0 := b.LoadBufU32(bufW, hdrWord)
		scalesL := b.LoadBufU32(bufW, b.IAddU32(hdrWord, b.ConstU32(1)))
		d := b.UnpackHalfLo(w0)
		scalesH := b.ShrU32(w0, b.ConstU32(16))
		lsLo := b.AndU32(b.ShrU32(scalesL, b.ShlU32(ib, b.ConstU32(2))), b.ConstU32(0x0F))
		lsHi := b.ShlU32(b.AndU32(b.ShrU32(scalesH, b.ShlU32(ib, b.ConstU32(1))), b.ConstU32(3)), b.ConstU32(4))
		dl := b.FMul(d, b.SToF(b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))))
		subIdx := b.ShrU32(idx, b.ConstU32(5))
		qsByte := loadU8(b, bufW, b.IAddU32(rowByte, b.IAddU32(b.ShlU32(subIdx, b.ConstU32(4)), j)))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		lut := makeIQ4NLLut(b)
		return b.FMul(dl, b.SToF(lut.lookupI32(b, nib))), true

	case gguf.TypeIQ4_NL_SOA16:
		nBlocks := b.ShrU32(dim, b.ConstU32(5))
		blk := b.ShrU32(idx, b.ConstU32(5))
		rem := b.AndU32(idx, b.ConstU32(31))
		isHi := b.UGt(rem, b.ConstU32(15))
		j := b.AndU32(rem, b.ConstU32(15))
		d := loadF16FromW(b, bufW, false, b.IAddU32(rowWord, b.ShlU32(nBlocks, b.ConstU32(2))), blk)
		qsByte := loadU8(b, bufW, b.IAddU32(rowByte, b.IAddU32(b.ShlU32(blk, b.ConstU32(4)), j)))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		lut := makeIQ4NLLut(b)
		return b.FMul(d, b.SToF(lut.lookupI32(b, nib))), true

	case gguf.TypeQ4_0_SOA16:
		nBlocks := b.ShrU32(dim, b.ConstU32(5))
		blk := b.ShrU32(idx, b.ConstU32(5))
		rem := b.AndU32(idx, b.ConstU32(31))
		isHi := b.UGt(rem, b.ConstU32(15))
		j := b.AndU32(rem, b.ConstU32(15))
		d := loadF16FromW(b, bufW, false, b.IAddU32(rowWord, b.ShlU32(nBlocks, b.ConstU32(2))), blk)
		qsByte := loadU8(b, bufW, b.IAddU32(rowByte, b.IAddU32(b.ShlU32(blk, b.ConstU32(4)), j)))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		return b.FMul(d, b.FSub(b.UToF(nib), b.ConstF32(8.0))), true

	case gguf.TypeQ5_0_SOA16:
		nBlocks := b.ShrU32(dim, b.ConstU32(5))
		blk := b.ShrU32(idx, b.ConstU32(5))
		rem := b.AndU32(idx, b.ConstU32(31))
		isHi := b.UGt(rem, b.ConstU32(15))
		j := b.AndU32(rem, b.ConstU32(15))
		qh := b.LoadBufU32(bufW, b.IAddU32(b.IAddU32(rowWord, b.ShlU32(nBlocks, b.ConstU32(2))), blk))
		d := loadF16FromW(b, bufW, false, b.IAddU32(rowWord, b.IMulU32(nBlocks, b.ConstU32(5))), blk)
		qsByte := loadU8(b, bufW, b.IAddU32(rowByte, b.IAddU32(b.ShlU32(blk, b.ConstU32(4)), j)))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		hb := b.ShlU32(b.AndU32(b.ShrU32(qh, rem), b.ConstU32(1)), b.ConstU32(4))
		return b.FMul(d, b.FSub(b.UToF(b.OrU32(nib, hb)), b.ConstF32(16.0))), true
	}
	return 0, false
}
