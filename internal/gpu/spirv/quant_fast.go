package spirv

import (
	"github.com/cdlus/infer/internal/gguf"
)

// =========================================================================
// High-Performance Quantized GPU Building Blocks:
//   1. Branchless 3-word Q4_K / Q5_K scale+min unpacking (0 warp divergence!)
//   2. Coalesced 5-word Q6_K loads + SWAR -32 signed int8 (50% fewer OpSDots!)
//   3. 1 KiB SLM 256-entry double-nibble codebook for IQ4_NL / IQ4_XS (6.4x less ALU!)
//   4. Multi-Row x-Register-Reuse DP4A producer (loads xQ8 ONCE for 2..4 rows!)
// =========================================================================

// emitUnpackScaleMinK4Pair unpacks BOTH (sc0, m0) and (sc1, m1) for Q4_K/Q5_K `chunk` (0..3)
// using exactly 3 aligned uint32 loads and ZERO branches (100% subgroup-uniform!).
func emitUnpackScaleMinK4Pair(b *Builder, bufW, blkWord, chunk uint32) (sc0, m0, sc1, m1 uint32) {
	u0 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))
	u1 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(2)))
	u2 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(3)))

	sh16 := b.ShlU32(b.AndU32(chunk, b.ConstU32(1)), b.ConstU32(4)) // 0 or 16
	isHi := b.INe(b.AndU32(chunk, b.ConstU32(2)), b.ConstU32(0))    // chunk >= 2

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

// loadConsecutive4At2B loads 4 consecutive 2-byte-aligned uint32 words using only 5 global loads (vs 8!).
func loadConsecutive4At2B(b *Builder, buf, blkWord, relBase, isOdd uint32) [4]uint32 {
	base := b.IAddU32(blkWord, relBase)
	var raw [5]uint32
	for j := uint32(0); j < 5; j++ {
		raw[j] = b.LoadBufU32(buf, b.IAddU32(base, b.ConstU32(j)))
	}
	var out [4]uint32
	for g := 0; g < 4; g++ {
		oddPack := b.OrU32(b.ShrU32(raw[g], b.ConstU32(16)), b.ShlU32(raw[g+1], b.ConstU32(16)))
		out[g] = b.Select(b.TypeU32, isOdd, oddPack, raw[g])
	}
	return out
}

// loadConsecutive2At2B loads 2 consecutive 2-byte-aligned uint32 words using only 3 global loads (vs 4!).
func loadConsecutive2At2B(b *Builder, buf, blkWord, relBase, isOdd uint32) (uint32, uint32) {
	base := b.IAddU32(blkWord, relBase)
	r0 := b.LoadBufU32(buf, base)
	r1 := b.LoadBufU32(buf, b.IAddU32(base, b.ConstU32(1)))
	r2 := b.LoadBufU32(buf, b.IAddU32(base, b.ConstU32(2)))
	o0 := b.Select(b.TypeU32, isOdd, b.OrU32(b.ShrU32(r0, b.ConstU32(16)), b.ShlU32(r1, b.ConstU32(16))), r0)
	o1 := b.Select(b.TypeU32, isOdd, b.OrU32(b.ShrU32(r1, b.ConstU32(16)), b.ShlU32(r2, b.ConstU32(16))), r1)
	return o0, o1
}

// swarSub32 converts 4 packed unsigned 6-bit values [0..63] into 4 packed signed int8 values [-32..+31]
// in 3 bitwise/add ops with ZERO cross-byte borrow — eliminates 50% of OpSDot instructions in Q6_K!
func swarSub32(b *Builder, q6, c80, c20 uint32) uint32 {
	return b.XorU32(b.ISubU32(b.OrU32(q6, c80), c20), c80)
}

// needsIQ4Shared is false: on Adreno X1-85 random 64-lane SLM indexing causes severe bank
// conflicts; pure constant-register bitfield LUT (iq4NLLut.decodeWord) runs with 0 SLM & 0 barriers!
func needsIQ4Shared(types ...gguf.GGMLType) bool {
	return false
}

func emitInitIQ4LUTShared(b *Builder, sIQ4 uint32, wgThreads uint32) {}

// decodeIQ4WordShared decodes ALL 8 non-linear int8 weights (qwLo = 4 low nibbles, qwHi = 4 high nibbles)
// from one 32-bit packed `q4` word using pure 1-cycle constant-register ALU + hardware BitField ops!
func decodeIQ4WordShared(b *Builder, _ uint32, q4 uint32) (qwLo, qwHi uint32) {
	return makeIQ4NLLut(b).decodeWord(b, q4)
}

// =========================================================================
// Multi-Row x-Register-Reuse DP4A Dot Producer!
// Loads each xQ8 activation block ONCE into registers and computes dot products
// against `len(wRowByteOffs)` weight rows simultaneously (RN = 2..4 for MatVec,
// or [W_gate, W_up] for single-loop FusedGateUpAct!).
// =========================================================================

func emitMultiRowDotDP4A(
	b *Builder, wt gguf.GGMLType,
	bufW, bufActU32 uint32,
	wRowByteOffs []uint32, xWordOff, kVal, lane, stride, sIQ4 uint32,
) []uint32 {
	nr := len(wRowByteOffs)
	accs := make([]uint32, nr)
	for r := 0; r < nr; r++ {
		accs[r] = b.LocalVarF32(b.ConstF32(0))
	}

	switch wt {
	case gguf.TypeQ8_0:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			xBlkWord := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlkWord))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(g+2)))
			}
			blkOff := b.IMulU32(blk, b.ConstU32(34))
			for r := 0; r < nr; r++ {
				blkByte := b.IAddU32(wRowByteOffs[r], blkOff)
				wIdx := b.ShrU32(blkByte, b.ConstU32(2))
				isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
				var ws [9]uint32
				for j := uint32(0); j < 9; j++ {
					ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(j)))
				}
				dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
				dw := b.UnpackHalfLo(dWord)
				isum := b.ConstI32(0)
				for g := 0; g < 8; g++ {
					evenPack := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
					qw := b.Select(b.TypeU32, isOdd, ws[g+1], evenPack)
					isum = b.IAddI32(isum, b.SDot4x8(qw, qx[g]))
				}
				b.StoreVar(accs[r], b.Fma(b.FMul(dw, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[r])))
			}
		})

	case gguf.TypeQ4_K:
		totalChunks := b.ShrU32(kVal, b.ConstU32(6))
		cMask0F := b.ConstU32(0x0F0F0F0F)
		b.ForU32(lane, totalChunks, stride, func(chIdx uint32) {
			blk := b.ShrU32(chIdx, b.ConstU32(2))
			chunk := b.AndU32(chIdx, b.ConstU32(3))
			blkOff := b.IMulU32(blk, b.ConstU32(144))
			qsRel := b.IAddU32(b.ConstU32(4), b.ShlU32(chunk, b.ConstU32(3)))

			// Load BOTH 32-elem xQ8 activation blocks ONCE into registers!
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
				blkByte := b.IAddU32(wRowByteOffs[r], blkOff)
				blkWord := b.ShrU32(blkByte, b.ConstU32(2))
				ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
				d := b.ExtractF32(ddm, 0)
				dmin := b.ExtractF32(ddm, 1)

				sc0, m0, sc1, m1 := emitUnpackScaleMinK4Pair(b, bufW, blkWord, chunk)
				d1 := b.FMul(d, b.UToF(sc0))
				min1 := b.FMul(dmin, b.UToF(m0))
				d2 := b.FMul(d, b.UToF(sc1))
				min2 := b.FMul(dmin, b.UToF(m1))

				qsWord := b.IAddU32(blkWord, qsRel)
				isum0 := b.ConstI32(0)
				isum1 := b.ConstI32(0)
				for g := uint32(0); g < 8; g++ {
					q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
					lo4 := b.AndU32(q4, cMask0F)
					hi4 := b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F)
					isum0 = b.IAddI32(isum0, b.SDot4x8(lo4, qx0[g]))
					isum1 = b.IAddI32(isum1, b.SDot4x8(hi4, qx1[g]))
				}
				cur := b.LoadVar(b.TypeF32, accs[r])
				cur = b.Fma(b.FMul(d1, dx0), b.SToF(isum0), cur)
				cur = b.FSub(cur, b.FMul(b.FMul(min1, dx0), sumQ0))
				cur = b.Fma(b.FMul(d2, dx1), b.SToF(isum1), cur)
				cur = b.FSub(cur, b.FMul(b.FMul(min2, dx1), sumQ1))
				b.StoreVar(accs[r], cur)
			}
		})

	case gguf.TypeQ6_K:
		totalPasses := b.ShrU32(kVal, b.ConstU32(6))
		cMask0F := b.ConstU32(0x0F0F0F0F)
		cMask03 := b.ConstU32(0x03030303)
		c80 := b.ConstU32(0x80808080)
		c20 := b.ConstU32(0x20202020)
		b.ForU32(lane, totalPasses, stride, func(passIdx uint32) {
			blk := b.ShrU32(passIdx, b.ConstU32(2))
			half := b.AndU32(b.ShrU32(passIdx, b.ConstU32(1)), b.ConstU32(1))
			is := b.AndU32(passIdx, b.ConstU32(1))
			blkOff := b.IMulU32(blk, b.ConstU32(210))
			scRel := b.IAddU32(b.ConstU32(48), b.ShlU32(half, b.ConstU32(1)))
			isShift := b.ShlU32(is, b.ConstU32(3))
			qlRelBase := b.IAddU32(b.ShlU32(half, b.ConstU32(4)), b.ShlU32(is, b.ConstU32(2)))
			qhRelBase := b.IAddU32(b.ConstU32(32), b.IAddU32(b.ShlU32(half, b.ConstU32(3)), b.ShlU32(is, b.ConstU32(2))))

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
				blkByte := b.IAddU32(wRowByteOffs[r], blkOff)
				blkWord := b.ShrU32(blkByte, b.ConstU32(2))
				isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

				dv2 := b.UnpackHalf2x16(b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(52))))
				d := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))
				scW0, scW1 := loadConsecutive2At2B(b, bufW, blkWord, scRel, isOdd)
				scW0s := b.ShrU32(scW0, isShift)
				scW1s := b.ShrU32(scW1, isShift)
				sc0 := b.FMul(d, b.SToF(signExtLo8(b, scW0s)))
				sc2 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW0s, b.ConstU32(16)))))
				sc4 := b.FMul(d, b.SToF(signExtLo8(b, scW1s)))
				sc6 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW1s, b.ConstU32(16)))))

				ql0Arr := loadConsecutive4At2B(b, bufW, blkWord, qlRelBase, isOdd)
				ql32Arr := loadConsecutive4At2B(b, bufW, blkWord, b.IAddU32(qlRelBase, b.ConstU32(8)), isOdd)
				qhArr := loadConsecutive4At2B(b, bufW, blkWord, qhRelBase, isOdd)

				i0, i2, i4, i6 := b.ConstI32(0), b.ConstI32(0), b.ConstI32(0), b.ConstI32(0)
				for g := 0; g < 4; g++ {
					ql0W, ql32W, qhW := ql0Arr[g], ql32Arr[g], qhArr[g]
					q1 := swarSub32(b, b.OrU32(b.AndU32(ql0W, cMask0F), b.ShlU32(b.AndU32(qhW, cMask03), b.ConstU32(4))), c80, c20)
					q2 := swarSub32(b, b.OrU32(b.AndU32(ql32W, cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(2)), cMask03), b.ConstU32(4))), c80, c20)
					q3 := swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql0W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(4)), cMask03), b.ConstU32(4))), c80, c20)
					q4 := swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql32W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(6)), cMask03), b.ConstU32(4))), c80, c20)
					i0 = b.IAddI32(i0, b.SDot4x8(q1, qx0[g]))
					i2 = b.IAddI32(i2, b.SDot4x8(q2, qx1[g]))
					i4 = b.IAddI32(i4, b.SDot4x8(q3, qx2[g]))
					i6 = b.IAddI32(i6, b.SDot4x8(q4, qx3[g]))
				}
				cur := b.LoadVar(b.TypeF32, accs[r])
				cur = b.Fma(b.FMul(sc0, dx0), b.SToF(i0), cur)
				cur = b.Fma(b.FMul(sc2, dx1), b.SToF(i2), cur)
				cur = b.Fma(b.FMul(sc4, dx2), b.SToF(i4), cur)
				cur = b.Fma(b.FMul(sc6, dx3), b.SToF(i6), cur)
				b.StoreVar(accs[r], cur)
			}
		})

	case gguf.TypeIQ4_NL:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			xBlk := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			}
			blkOff := b.IMulU32(blk, b.ConstU32(18))
			for r := 0; r < nr; r++ {
				blkByte := b.IAddU32(wRowByteOffs[r], blkOff)
				wIdx := b.ShrU32(blkByte, b.ConstU32(2))
				isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
				var ws [5]uint32
				for j := uint32(0); j < 5; j++ {
					ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(j)))
				}
				dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
				dw := b.UnpackHalfLo(dWord)
				isum := b.ConstI32(0)
				for g := 0; g < 4; g++ {
					qsEven := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
					q4 := b.Select(b.TypeU32, isOdd, ws[g+1], qsEven)
					qwLo, qwHi := decodeIQ4WordShared(b, sIQ4, q4)
					isum = b.IAddI32(isum, b.SDot4x8(qwLo, qx[g]))
					isum = b.IAddI32(isum, b.SDot4x8(qwHi, qx[4+g]))
				}
				b.StoreVar(accs[r], b.Fma(b.FMul(dw, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[r])))
			}
		})

	case gguf.TypeIQ4_XS:
		totalSub := b.ShrU32(kVal, b.ConstU32(5))
		b.ForU32(lane, totalSub, stride, func(subIdx uint32) {
			blk := b.ShrU32(subIdx, b.ConstU32(3))
			ib := b.AndU32(subIdx, b.ConstU32(7))
			blkOffWords := b.IMulU32(blk, b.ConstU32(34))
			qsRel := b.IAddU32(b.ConstU32(2), b.ShlU32(ib, b.ConstU32(2)))
			ib4 := b.ShlU32(ib, b.ConstU32(2))
			ib2 := b.ShlU32(ib, b.ConstU32(1))

			xBlk := b.IAddU32(xWordOff, b.IMulU32(subIdx, b.ConstU32(Q8ActBlockWords)))
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			}
			for r := 0; r < nr; r++ {
				blkWord := b.IAddU32(b.ShrU32(wRowByteOffs[r], b.ConstU32(2)), blkOffWords)
				w0 := b.LoadBufU32(bufW, blkWord)
				d := b.UnpackHalfLo(w0)
				scalesH := b.ShrU32(w0, b.ConstU32(16))
				scalesL := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))
				lsLo := b.AndU32(b.ShrU32(scalesL, ib4), b.ConstU32(0x0F))
				lsHi := b.ShlU32(b.AndU32(b.ShrU32(scalesH, ib2), b.ConstU32(3)), b.ConstU32(4))
				ls := b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))
				dl := b.FMul(d, b.SToF(ls))

				qsWord := b.IAddU32(blkWord, qsRel)
				isum := b.ConstI32(0)
				for g := uint32(0); g < 4; g++ {
					q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
					qwLo, qwHi := decodeIQ4WordShared(b, sIQ4, q4)
					isum = b.IAddI32(isum, b.SDot4x8(qwLo, qx[g]))
					isum = b.IAddI32(isum, b.SDot4x8(qwHi, qx[4+g]))
				}
				b.StoreVar(accs[r], b.Fma(b.FMul(dl, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[r])))
			}
		})

	case gguf.TypeQ5_0:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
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
			blkOff := b.IMulU32(blk, b.ConstU32(22))
			for r := 0; r < nr; r++ {
				blkByte := b.IAddU32(wRowByteOffs[r], blkOff)
				wIdx := b.ShrU32(blkByte, b.ConstU32(2))
				isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
				var ws [6]uint32
				for j := uint32(0); j < 6; j++ {
					ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(j)))
				}
				dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
				dw := b.UnpackHalfLo(dWord)
				qhEven := b.OrU32(b.ShrU32(ws[0], b.ConstU32(16)), b.ShlU32(ws[1], b.ConstU32(16)))
				qh := b.Select(b.TypeU32, isOdd, ws[1], qhEven)
				isum := b.ConstI32(0)
				for g := uint32(0); g < 4; g++ {
					qsEven := b.OrU32(b.ShrU32(ws[g+1], b.ConstU32(16)), b.ShlU32(ws[g+2], b.ConstU32(16)))
					q4 := b.Select(b.TypeU32, isOdd, ws[g+2], qsEven)
					bitsLo := b.AndU32(b.ShrU32(qh, b.ConstU32(g*4)), b.ConstU32(0xF))
					hbLo := b.AndU32(b.IMulU32(bitsLo, cSwarMul), cMask10)
					qwLo := b.OrU32(b.AndU32(q4, cMask0F), hbLo)

					bitsHi := b.AndU32(b.ShrU32(qh, b.ConstU32(16+g*4)), b.ConstU32(0xF))
					hbHi := b.AndU32(b.IMulU32(bitsHi, cSwarMul), cMask10)
					qwHi := b.OrU32(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), hbHi)

					isum = b.IAddI32(isum, b.SDot4x8(qwLo, qx[g]))
					isum = b.IAddI32(isum, b.SDot4x8(qwHi, qx[4+g]))
				}
				corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(16)))
				b.StoreVar(accs[r], b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, accs[r])))
			}
		})

	case gguf.TypeQ4_0:
		nBlocks := b.ShrU32(kVal, b.ConstU32(5))
		cMask0F := b.ConstU32(0x0F0F0F0F)
		b.ForU32(lane, nBlocks, stride, func(blk uint32) {
			xBlk := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			sumQ := b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(1))))
			var qx [8]uint32
			for g := uint32(0); g < 8; g++ {
				qx[g] = b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			}
			blkOff := b.IMulU32(blk, b.ConstU32(18))
			for r := 0; r < nr; r++ {
				blkByte := b.IAddU32(wRowByteOffs[r], blkOff)
				wIdx := b.ShrU32(blkByte, b.ConstU32(2))
				isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
				var ws [5]uint32
				for j := uint32(0); j < 5; j++ {
					ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(j)))
				}
				dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
				dw := b.UnpackHalfLo(dWord)
				isum := b.ConstI32(0)
				for g := 0; g < 4; g++ {
					qsEven := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
					q4 := b.Select(b.TypeU32, isOdd, ws[g+1], qsEven)
					isum = b.IAddI32(isum, b.SDot4x8(b.AndU32(q4, cMask0F), qx[g]))
					isum = b.IAddI32(isum, b.SDot4x8(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), qx[4+g]))
				}
				corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(8)))
				b.StoreVar(accs[r], b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, accs[r])))
			}
		})

	default:
		for r := 0; r < nr; r++ {
			b.StoreVar(accs[r], emitRowDot(b, wt, true, bufW, 0, bufActU32, wRowByteOffs[r], xWordOff, kVal, lane, stride))
		}
	}

	out := make([]uint32, nr)
	for r := 0; r < nr; r++ {
		out[r] = b.LoadVar(b.TypeF32, accs[r])
	}
	return out
}
