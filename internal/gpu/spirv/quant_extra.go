package spirv

import (
	"github.com/cdlus/infer/internal/gguf"
)

// iq4NLLut holds the 4 uint32 SPIR-V constants packing the 16-entry signed int8 KValuesIQ4NL codebook:
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.
type iq4NLLut struct {
	w0, w1, w2, w3 uint32
}

func makeIQ4NLLut(b *Builder) iq4NLLut {
	pack4 := func(a, c, d, e int8) uint32 {
		return uint32(uint8(a)) | (uint32(uint8(c)) << 8) | (uint32(uint8(d)) << 16) | (uint32(uint8(e)) << 24)
	}
	return iq4NLLut{
		w0: b.ConstU32(pack4(-127, -104, -83, -65)),
		w1: b.ConstU32(pack4(-49, -35, -22, -10)),
		w2: b.ConstU32(pack4(1, 13, 25, 38)),
		w3: b.ConstU32(pack4(53, 69, 89, 113)),
	}
}

// lookupI32 decodes 4-bit nibble `nib` (0..15) into signed int32 KValuesIQ4NL[nib] in 5 register ops (0 mem loads).
func (l iq4NLLut) lookupI32(b *Builder, nib uint32) uint32 {
	b2 := b.INe(b.AndU32(nib, b.ConstU32(4)), b.ConstU32(0))
	b3 := b.INe(b.AndU32(nib, b.ConstU32(8)), b.ConstU32(0))
	lo := b.Select(b.TypeU32, b2, l.w1, l.w0)
	hi := b.Select(b.TypeU32, b2, l.w3, l.w2)
	word := b.Select(b.TypeU32, b3, hi, lo)
	bitOff := b.ShlU32(b.AndU32(nib, b.ConstU32(3)), b.ConstU32(3))
	return b.SExtractI32(word, bitOff, b.ConstU32(8))
}

// lookupByte decodes 4-bit nibble `nib` (0..15) into its low 8 bits (unsigned byte in uint32) for DP4A byte packing.
// Uses pure constant-register bit-ops + hardware OpBitFieldUExtract (0 SLM, 0 bank conflicts!).
func (l iq4NLLut) lookupByte(b *Builder, nib uint32) uint32 {
	c4 := b.ConstU32(4)
	c8 := b.ConstU32(8)
	c12 := b.ConstU32(12)
	c3 := b.ConstU32(3)
	lo := b.Select(b.TypeU32, b.ULt(nib, c4), l.w0, l.w1)
	hi := b.Select(b.TypeU32, b.ULt(nib, c12), l.w2, l.w3)
	word := b.Select(b.TypeU32, b.ULt(nib, c8), lo, hi)
	bitOff := b.ShlU32(b.AndU32(nib, c3), c3)
	return b.UExtractU32(word, bitOff, c8)
}

// pack4Nibbles maps 4 nibbles packed in low/high halves of a uint32 word `q4` into 4 signed int8 bytes packed in a uint32.
func (l iq4NLLut) pack4Nibbles(b *Builder, q4 uint32, hiNib bool) uint32 {
	c4 := b.ConstU32(4)
	c8 := b.ConstU32(8)
	var res uint32
	for c := uint32(0); c < 4; c++ {
		shift := c * 8
		if hiNib {
			shift += 4
		}
		var nib uint32
		if shift == 0 {
			nib = b.AndU32(q4, b.ConstU32(0x0F))
		} else {
			nib = b.UExtractU32(q4, b.ConstU32(shift), c4)
		}
		bv := l.lookupByte(b, nib)
		if c == 0 {
			res = bv
		} else {
			res = b.BitFieldInsert(res, bv, b.ConstU32(c*8), c8)
		}
	}
	return res
}

// decodeWord decodes ALL 8 non-linear int8 weights (qwLo = 4 low nibbles, qwHi = 4 high nibbles)
// from one 32-bit packed `q4` word using pure 1-cycle register ALU (0 SLM, 0 barriers, 0 bank conflicts!).
func (l iq4NLLut) decodeWord(b *Builder, q4 uint32) (qwLo, qwHi uint32) {
	return l.pack4Nibbles(b, q4, false), l.pack4Nibbles(b, q4, true)
}

// =========================================================================
// BF16 Row-Dot Producer (2 bfloat16 weights per uint32 word -> 0 FP16 unpack!)
// =========================================================================

func emitRowDotBF16(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nPairs := b.ShrU32(kVal, b.ConstU32(1))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	cHiMask := b.ConstU32(0xFFFF0000)
	b.ForU32(lane, nPairs, stride, func(p uint32) {
		packed := b.LoadBufU32(bufW, b.IAddU32(wBaseWord, p))
		w0 := b.Bitcast(b.TypeF32, b.ShlU32(packed, b.ConstU32(16)))
		w1 := b.Bitcast(b.TypeF32, b.AndU32(packed, cHiMask))
		xi := b.IAddU32(xOff, b.ShlU32(p, b.ConstU32(1)))
		x0 := b.LoadBufF32(bufActF32, xi)
		x1 := b.LoadBufF32(bufActF32, b.IAddU32(xi, b.ConstU32(1)))
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(w0, x0, cur)
		cur = b.Fma(w1, x1, cur)
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

// =========================================================================
// Q4_1 Row-Dot Producers (20-byte blocks, 4-byte aligned: [fp16 d, fp16 m, qs[16]])
// =========================================================================

func emitRowDotQ4_1F32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkWord := b.IAddU32(wBaseWord, b.IMulU32(blk, b.ConstU32(5)))
		dm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(dm, 0)
		m := b.ExtractF32(dm, 1)

		xBase := b.IAddU32(xOff, b.ShlU32(blk, b.ConstU32(5)))
		s := b.ConstF32(0)
		sumX := b.ConstF32(0)
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1+g)))
			for c := uint32(0); c < 4; c++ {
				j := g*4 + c
				bv := b.UExtractU32(q4, b.ConstU32(c*8), b.ConstU32(8))
				w0 := b.UToF(b.AndU32(bv, b.ConstU32(0x0F)))
				w1 := b.UToF(b.ShrU32(bv, b.ConstU32(4)))
				x0 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(j)))
				x1 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(j+16)))
				s = b.Fma(w0, x0, s)
				s = b.Fma(w1, x1, s)
				sumX = b.FAdd(sumX, b.FAdd(x0, x1))
			}
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(d, s, cur)
		cur = b.Fma(m, sumX, cur)
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

func emitRowDotQ4_1DP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	cMask0F := b.ConstU32(0x0F0F0F0F)
	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkWord := b.IAddU32(wBaseWord, b.IMulU32(blk, b.ConstU32(5)))
		dm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		dw := b.ExtractF32(dm, 0)
		mw := b.ExtractF32(dm, 1)

		xBlk := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
		dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
		sumQ := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(1)))))

		isum := b.ConstI32(0)
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1+g)))
			qwLo := b.AndU32(q4, cMask0F)
			qwHi := b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F)
			qxLo := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			qxHi := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(6+g)))
			isum = b.IAddI32(isum, b.SDot4x8(qwLo, qxLo))
			isum = b.IAddI32(isum, b.SDot4x8(qwHi, qxHi))
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(b.FMul(dw, dx), b.SToF(isum), cur)
		cur = b.Fma(b.FMul(mw, dx), sumQ, cur)
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

// =========================================================================
// Q5_1 Row-Dot Producers (24-byte blocks, 4-byte aligned: [fp16 d, fp16 m, u32 qh, qs[16]])
// =========================================================================

func emitRowDotQ5_1F32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkWord := b.IAddU32(wBaseWord, b.IMulU32(blk, b.ConstU32(6)))
		dm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(dm, 0)
		m := b.ExtractF32(dm, 1)
		qh := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))

		xBase := b.IAddU32(xOff, b.ShlU32(blk, b.ConstU32(5)))
		s := b.ConstF32(0)
		sumX := b.ConstF32(0)
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(2+g)))
			for c := uint32(0); c < 4; c++ {
				j := g*4 + c
				bv := b.UExtractU32(q4, b.ConstU32(c*8), b.ConstU32(8))
				hb0 := b.ShlU32(b.AndU32(b.ShrU32(qh, b.ConstU32(j)), b.ConstU32(1)), b.ConstU32(4))
				hb1 := b.ShlU32(b.AndU32(b.ShrU32(qh, b.ConstU32(j+16)), b.ConstU32(1)), b.ConstU32(4))
				w0 := b.UToF(b.OrU32(b.AndU32(bv, b.ConstU32(0x0F)), hb0))
				w1 := b.UToF(b.OrU32(b.ShrU32(bv, b.ConstU32(4)), hb1))
				x0 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(j)))
				x1 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(j+16)))
				s = b.Fma(w0, x0, s)
				s = b.Fma(w1, x1, s)
				sumX = b.FAdd(sumX, b.FAdd(x0, x1))
			}
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(d, s, cur)
		cur = b.Fma(m, sumX, cur)
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

func emitRowDotQ5_1DP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	cMask0F := b.ConstU32(0x0F0F0F0F)
	cMask10 := b.ConstU32(0x10101010)
	cSwarMul := b.ConstU32(0x02040810)

	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkWord := b.IAddU32(wBaseWord, b.IMulU32(blk, b.ConstU32(6)))
		dm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		dw := b.ExtractF32(dm, 0)
		mw := b.ExtractF32(dm, 1)
		qh := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))

		xBlk := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
		dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
		sumQ := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(1)))))

		isum := b.ConstI32(0)
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(2+g)))
			bitsLo := b.AndU32(b.ShrU32(qh, b.ConstU32(g*4)), b.ConstU32(0xF))
			hbLo := b.AndU32(b.IMulU32(bitsLo, cSwarMul), cMask10)
			qwLo := b.OrU32(b.AndU32(q4, cMask0F), hbLo)

			bitsHi := b.AndU32(b.ShrU32(qh, b.ConstU32(16+g*4)), b.ConstU32(0xF))
			hbHi := b.AndU32(b.IMulU32(bitsHi, cSwarMul), cMask10)
			qwHi := b.OrU32(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), hbHi)

			qxLo := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			qxHi := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(6+g)))
			isum = b.IAddI32(isum, b.SDot4x8(qwLo, qxLo))
			isum = b.IAddI32(isum, b.SDot4x8(qwHi, qxHi))
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(b.FMul(dw, dx), b.SToF(isum), cur)
		cur = b.Fma(b.FMul(mw, dx), sumQ, cur)
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

// =========================================================================
// Q5_K Row-Dot Producers (176-byte blocks = 44 words, 4-byte aligned)
// Layout: word 0 = [fp16 d, fp16 dmin], words 1..3 = scales[12], words 4..11 = qh[32], words 12..43 = qs[128]
// =========================================================================

func emitRowDotQ5_KF32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalChunks := b.ShrU32(kVal, b.ConstU32(6)) // k / 64

	b.ForU32(lane, totalChunks, stride, func(chIdx uint32) {
		blk := b.ShrU32(chIdx, b.ConstU32(2))
		chunk := b.AndU32(chIdx, b.ConstU32(3))
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(176)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))

		ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(ddm, 0)
		dmin := b.ExtractF32(ddm, 1)

		j0 := b.ShlU32(chunk, b.ConstU32(1))
		j1 := b.IAddU32(j0, b.ConstU32(1))
		sc0, m0, sc1, m1 := emitUnpackScaleMinK4Pair(b, bufW, blkWord, chunk)

		d1 := b.FMul(d, b.UToF(sc0))
		min1 := b.FMul(dmin, b.UToF(m0))
		d2 := b.FMul(d, b.UToF(sc1))
		min2 := b.FMul(dmin, b.UToF(m1))

		bitLo := j0
		bitHi := j1
		qhWord := b.IAddU32(blkWord, b.ConstU32(4))
		qsWord := b.IAddU32(b.IAddU32(blkWord, b.ConstU32(12)), b.ShlU32(chunk, b.ConstU32(3)))
		xBase := b.IAddU32(xOff, b.ShlU32(chIdx, b.ConstU32(6)))

		s0 := b.ConstF32(0)
		s1 := b.ConstF32(0)
		sumX0 := b.ConstF32(0)
		sumX1 := b.ConstF32(0)
		for g := uint32(0); g < 8; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
			qh4 := b.LoadBufU32(bufW, b.IAddU32(qhWord, b.ConstU32(g)))
			for c := uint32(0); c < 4; c++ {
				l := g*4 + c
				bv := b.UExtractU32(q4, b.ConstU32(c*8), b.ConstU32(8))
				hv := b.UExtractU32(qh4, b.ConstU32(c*8), b.ConstU32(8))
				hb0 := b.ShlU32(b.AndU32(b.ShrU32(hv, bitLo), b.ConstU32(1)), b.ConstU32(4))
				hb1 := b.ShlU32(b.AndU32(b.ShrU32(hv, bitHi), b.ConstU32(1)), b.ConstU32(4))
				w0 := b.UToF(b.OrU32(b.AndU32(bv, b.ConstU32(0x0F)), hb0))
				w1 := b.UToF(b.OrU32(b.ShrU32(bv, b.ConstU32(4)), hb1))
				x0 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(l)))
				x1 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(l+32)))
				s0 = b.Fma(w0, x0, s0)
				sumX0 = b.FAdd(sumX0, x0)
				s1 = b.Fma(w1, x1, s1)
				sumX1 = b.FAdd(sumX1, x1)
			}
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(d1, s0, cur)
		cur = b.FSub(cur, b.FMul(min1, sumX0))
		cur = b.Fma(d2, s1, cur)
		cur = b.FSub(cur, b.FMul(min2, sumX1))
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

func emitRowDotQ5_KDP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalChunks := b.ShrU32(kVal, b.ConstU32(6))
	cMask0F := b.ConstU32(0x0F0F0F0F)
	cMask01 := b.ConstU32(0x01010101)

	b.ForU32(lane, totalChunks, stride, func(chIdx uint32) {
		blk := b.ShrU32(chIdx, b.ConstU32(2))
		chunk := b.AndU32(chIdx, b.ConstU32(3))
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(176)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))

		ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(ddm, 0)
		dmin := b.ExtractF32(ddm, 1)

		j0 := b.ShlU32(chunk, b.ConstU32(1))
		j1 := b.IAddU32(j0, b.ConstU32(1))
		sc0, m0, sc1, m1 := emitUnpackScaleMinK4Pair(b, bufW, blkWord, chunk)

		d1 := b.FMul(d, b.UToF(sc0))
		min1 := b.FMul(dmin, b.UToF(m0))
		d2 := b.FMul(d, b.UToF(sc1))
		min2 := b.FMul(dmin, b.UToF(m1))

		bitLo := j0
		bitHi := j1
		qhWord := b.IAddU32(blkWord, b.ConstU32(4))
		qsWord := b.IAddU32(b.IAddU32(blkWord, b.ConstU32(12)), b.ShlU32(chunk, b.ConstU32(3)))

		xBlk0 := b.IAddU32(xWordOff, b.IMulU32(b.ShlU32(chIdx, b.ConstU32(1)), b.ConstU32(Q8ActBlockWords)))
		xBlk1 := b.IAddU32(xBlk0, b.ConstU32(Q8ActBlockWords))
		dx0 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk0))
		sumQ0 := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk0, b.ConstU32(1)))))
		dx1 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk1))
		sumQ1 := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk1, b.ConstU32(1)))))

		isum0 := b.ConstI32(0)
		isum1 := b.ConstI32(0)
		for g := uint32(0); g < 8; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
			qh4 := b.LoadBufU32(bufW, b.IAddU32(qhWord, b.ConstU32(g)))
			hbLo4 := b.ShlU32(b.AndU32(b.ShrU32(qh4, bitLo), cMask01), b.ConstU32(4))
			hbHi4 := b.ShlU32(b.AndU32(b.ShrU32(qh4, bitHi), cMask01), b.ConstU32(4))
			wLo4 := b.OrU32(b.AndU32(q4, cMask0F), hbLo4)
			wHi4 := b.OrU32(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), hbHi4)
			qx0 := b.LoadBufU32(bufActU32, b.IAddU32(xBlk0, b.ConstU32(2+g)))
			qx1 := b.LoadBufU32(bufActU32, b.IAddU32(xBlk1, b.ConstU32(2+g)))
			isum0 = b.IAddI32(isum0, b.SDot4x8(wLo4, qx0))
			isum1 = b.IAddI32(isum1, b.SDot4x8(wHi4, qx1))
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(b.FMul(d1, dx0), b.SToF(isum0), cur)
		cur = b.FSub(cur, b.FMul(b.FMul(min1, dx0), sumQ0))
		cur = b.Fma(b.FMul(d2, dx1), b.SToF(isum1), cur)
		cur = b.FSub(cur, b.FMul(b.FMul(min2, dx1), sumQ1))
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

// =========================================================================
// Q2_K Row-Dot Producers (84-byte blocks = 21 words, 4-byte aligned)
// Layout: words 0..3 = scales[16], words 4..19 = qs[64], word 20 = [fp16 d, fp16 dmin]
// Parallelized at 32-element pass granularity (8 passes per 256-elem block = 1 Q8_0 act block/pass!)
// =========================================================================

func emitRowDotQ2_KF32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalPasses := b.ShrU32(kVal, b.ConstU32(5)) // k / 32
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))

	b.ForU32(lane, totalPasses, stride, func(passIdx uint32) {
		blk := b.ShrU32(passIdx, b.ConstU32(3))
		p := b.AndU32(passIdx, b.ConstU32(7))
		half := b.ShrU32(p, b.ConstU32(2))
		shift := b.ShlU32(b.AndU32(p, b.ConstU32(3)), b.ConstU32(1))

		blkWord := b.IAddU32(wBaseWord, b.IMulU32(blk, b.ConstU32(21)))
		ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(20))))
		d := b.ExtractF32(ddm, 0)
		dmin := b.ExtractF32(ddm, 1)

		scWord := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ShrU32(p, b.ConstU32(1))))
		scPair := b.ShrU32(scWord, b.ShlU32(b.AndU32(p, b.ConstU32(1)), b.ConstU32(4)))
		sc0 := b.AndU32(scPair, b.ConstU32(0xFF))
		sc1 := b.AndU32(b.ShrU32(scPair, b.ConstU32(8)), b.ConstU32(0xFF))

		dl0 := b.FMul(d, b.UToF(b.AndU32(sc0, b.ConstU32(0x0F))))
		ml0 := b.FMul(dmin, b.UToF(b.ShrU32(sc0, b.ConstU32(4))))
		dl1 := b.FMul(d, b.UToF(b.AndU32(sc1, b.ConstU32(0x0F))))
		ml1 := b.FMul(dmin, b.UToF(b.ShrU32(sc1, b.ConstU32(4))))

		qsWord := b.IAddU32(b.IAddU32(blkWord, b.ConstU32(4)), b.ShlU32(half, b.ConstU32(3)))
		xBase := b.IAddU32(xOff, b.ShlU32(passIdx, b.ConstU32(5)))

		s0 := b.ConstF32(0)
		sx0 := b.ConstF32(0)
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
			for c := uint32(0); c < 4; c++ {
				bv := b.UExtractU32(q4, b.ConstU32(c*8), b.ConstU32(8))
				qv := b.UToF(b.AndU32(b.ShrU32(bv, shift), b.ConstU32(3)))
				xv := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(g*4+c)))
				s0 = b.Fma(qv, xv, s0)
				sx0 = b.FAdd(sx0, xv)
			}
		}
		s1 := b.ConstF32(0)
		sx1 := b.ConstF32(0)
		for g := uint32(4); g < 8; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
			for c := uint32(0); c < 4; c++ {
				bv := b.UExtractU32(q4, b.ConstU32(c*8), b.ConstU32(8))
				qv := b.UToF(b.AndU32(b.ShrU32(bv, shift), b.ConstU32(3)))
				xv := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(g*4+c)))
				s1 = b.Fma(qv, xv, s1)
				sx1 = b.FAdd(sx1, xv)
			}
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(dl0, s0, cur)
		cur = b.FSub(cur, b.FMul(ml0, sx0))
		cur = b.Fma(dl1, s1, cur)
		cur = b.FSub(cur, b.FMul(ml1, sx1))
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

func emitRowDotQ2_KDP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalPasses := b.ShrU32(kVal, b.ConstU32(5))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	cMask03 := b.ConstU32(0x03030303)
	cOnes := b.ConstU32(0x01010101)

	b.ForU32(lane, totalPasses, stride, func(passIdx uint32) {
		blk := b.ShrU32(passIdx, b.ConstU32(3))
		p := b.AndU32(passIdx, b.ConstU32(7))
		half := b.ShrU32(p, b.ConstU32(2))
		shift := b.ShlU32(b.AndU32(p, b.ConstU32(3)), b.ConstU32(1))

		blkWord := b.IAddU32(wBaseWord, b.IMulU32(blk, b.ConstU32(21)))
		ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(20))))
		d := b.ExtractF32(ddm, 0)
		dmin := b.ExtractF32(ddm, 1)

		scWord := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ShrU32(p, b.ConstU32(1))))
		scPair := b.ShrU32(scWord, b.ShlU32(b.AndU32(p, b.ConstU32(1)), b.ConstU32(4)))
		sc0 := b.AndU32(scPair, b.ConstU32(0xFF))
		sc1 := b.AndU32(b.ShrU32(scPair, b.ConstU32(8)), b.ConstU32(0xFF))

		dl0 := b.FMul(d, b.UToF(b.AndU32(sc0, b.ConstU32(0x0F))))
		ml0 := b.FMul(dmin, b.UToF(b.ShrU32(sc0, b.ConstU32(4))))
		dl1 := b.FMul(d, b.UToF(b.AndU32(sc1, b.ConstU32(0x0F))))
		ml1 := b.FMul(dmin, b.UToF(b.ShrU32(sc1, b.ConstU32(4))))

		qsWord := b.IAddU32(b.IAddU32(blkWord, b.ConstU32(4)), b.ShlU32(half, b.ConstU32(3)))
		xBlk := b.IAddU32(xWordOff, b.IMulU32(passIdx, b.ConstU32(Q8ActBlockWords)))
		dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))

		isum0 := b.ConstI32(0)
		sumQ0 := b.ConstI32(0)
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
			q2 := b.AndU32(b.ShrU32(q4, shift), cMask03)
			qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			isum0 = b.IAddI32(isum0, b.SDot4x8(q2, qx))
			sumQ0 = b.IAddI32(sumQ0, b.SDot4x8(cOnes, qx))
		}
		isum1 := b.ConstI32(0)
		sumQ1 := b.ConstI32(0)
		for g := uint32(4); g < 8; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
			q2 := b.AndU32(b.ShrU32(q4, shift), cMask03)
			qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			isum1 = b.IAddI32(isum1, b.SDot4x8(q2, qx))
			sumQ1 = b.IAddI32(sumQ1, b.SDot4x8(cOnes, qx))
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(b.FMul(dl0, dx), b.SToF(isum0), cur)
		cur = b.FSub(cur, b.FMul(b.FMul(ml0, dx), b.SToF(sumQ0)))
		cur = b.Fma(b.FMul(dl1, dx), b.SToF(isum1), cur)
		cur = b.FSub(cur, b.FMul(b.FMul(ml1, dx), b.SToF(sumQ1)))
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

// =========================================================================
// Q3_K Row-Dot Producers (110-byte blocks -> 2-byte aligned, MUST use loadU32At2B!)
// Layout: words 0..7 = hmask[32], words 8..23 = qs[64], words 24..26 = scales[12], word 27 (lo/hi16) = fp16 dAll
// =========================================================================

// emitUnpackQ3KScalePair decodes signed scales (sc0, sc1) for 32-elem pass p in [0..7] branchlessly!
func emitUnpackQ3KScalePair(b *Builder, bufW, blkWord, isOdd, p uint32) (sc0F, sc1F uint32) {
	a0 := loadU32At2B(b, bufW, blkWord, b.ConstU32(24), isOdd)
	a1 := loadU32At2B(b, bufW, blkWord, b.ConstU32(25), isOdd)
	tmp := loadU32At2B(b, bufW, blkWord, b.ConstU32(26), isOdd)

	wIdx := b.ShrU32(p, b.ConstU32(1)) // 0..3
	isA1 := b.INe(b.AndU32(wIdx, b.ConstU32(1)), b.ConstU32(0))
	selA := b.Select(b.TypeU32, isA1, a1, a0)
	aShift := b.ShlU32(b.ShrU32(p, b.ConstU32(2)), b.ConstU32(2)) // half*4 = 0 or 4
	tmpShift := b.ShlU32(wIdx, b.ConstU32(1))                     // 0, 2, 4, 6

	auxW := b.OrU32(
		b.AndU32(b.ShrU32(selA, aShift), b.ConstU32(0x0F0F0F0F)),
		b.ShlU32(b.AndU32(b.ShrU32(tmp, tmpShift), b.ConstU32(0x03030303)), b.ConstU32(4)),
	)
	scPair := b.ShrU32(auxW, b.ShlU32(b.AndU32(p, b.ConstU32(1)), b.ConstU32(4)))
	s0 := b.ISubI32(b.Bitcast(b.TypeI32, b.AndU32(scPair, b.ConstU32(0xFF))), b.ConstI32(32))
	s1 := b.ISubI32(b.Bitcast(b.TypeI32, b.AndU32(b.ShrU32(scPair, b.ConstU32(8)), b.ConstU32(0xFF))), b.ConstI32(32))
	return b.SToF(s0), b.SToF(s1)
}

func emitRowDotQ3_KF32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalPasses := b.ShrU32(kVal, b.ConstU32(5))
	c4 := b.ConstF32(4.0)

	b.ForU32(lane, totalPasses, stride, func(passIdx uint32) {
		blk := b.ShrU32(passIdx, b.ConstU32(3))
		p := b.AndU32(passIdx, b.ConstU32(7))
		half := b.ShrU32(p, b.ConstU32(2))
		shift := b.ShlU32(b.AndU32(p, b.ConstU32(3)), b.ConstU32(1))
		mBit := p

		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(110)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

		dWord := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(27)))
		dv2 := b.UnpackHalf2x16(dWord)
		dAll := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))

		sc0F, sc1F := emitUnpackQ3KScalePair(b, bufW, blkWord, isOdd, p)
		dl0 := b.FMul(dAll, sc0F)
		dl1 := b.FMul(dAll, sc1F)

		qsRel := b.IAddU32(b.ConstU32(8), b.ShlU32(half, b.ConstU32(3)))
		xBase := b.IAddU32(xOff, b.ShlU32(passIdx, b.ConstU32(5)))

		s0 := b.ConstF32(0)
		for g := uint32(0); g < 4; g++ {
			qsW := loadU32At2B(b, bufW, blkWord, b.IAddU32(qsRel, b.ConstU32(g)), isOdd)
			hmW := loadU32At2B(b, bufW, blkWord, b.ConstU32(g), isOdd)
			for c := uint32(0); c < 4; c++ {
				bv := b.UExtractU32(qsW, b.ConstU32(c*8), b.ConstU32(8))
				hv := b.UExtractU32(hmW, b.ConstU32(c*8), b.ConstU32(8))
				qPos := b.OrU32(b.AndU32(b.ShrU32(bv, shift), b.ConstU32(3)), b.ShlU32(b.AndU32(b.ShrU32(hv, mBit), b.ConstU32(1)), b.ConstU32(2)))
				wf := b.FSub(b.UToF(qPos), c4)
				xv := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(g*4+c)))
				s0 = b.Fma(wf, xv, s0)
			}
		}
		s1 := b.ConstF32(0)
		for g := uint32(4); g < 8; g++ {
			qsW := loadU32At2B(b, bufW, blkWord, b.IAddU32(qsRel, b.ConstU32(g)), isOdd)
			hmW := loadU32At2B(b, bufW, blkWord, b.ConstU32(g), isOdd)
			for c := uint32(0); c < 4; c++ {
				bv := b.UExtractU32(qsW, b.ConstU32(c*8), b.ConstU32(8))
				hv := b.UExtractU32(hmW, b.ConstU32(c*8), b.ConstU32(8))
				qPos := b.OrU32(b.AndU32(b.ShrU32(bv, shift), b.ConstU32(3)), b.ShlU32(b.AndU32(b.ShrU32(hv, mBit), b.ConstU32(1)), b.ConstU32(2)))
				wf := b.FSub(b.UToF(qPos), c4)
				xv := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(g*4+c)))
				s1 = b.Fma(wf, xv, s1)
			}
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(dl0, s0, cur)
		cur = b.Fma(dl1, s1, cur)
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

func emitRowDotQ3_KDP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalPasses := b.ShrU32(kVal, b.ConstU32(5))
	cMask03 := b.ConstU32(0x03030303)
	cMask01 := b.ConstU32(0x01010101)
	cFour := b.ConstU32(0x04040404)

	b.ForU32(lane, totalPasses, stride, func(passIdx uint32) {
		blk := b.ShrU32(passIdx, b.ConstU32(3))
		p := b.AndU32(passIdx, b.ConstU32(7))
		half := b.ShrU32(p, b.ConstU32(2))
		shift := b.ShlU32(b.AndU32(p, b.ConstU32(3)), b.ConstU32(1))
		mBit := p

		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(110)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

		dWord := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(27)))
		dv2 := b.UnpackHalf2x16(dWord)
		dAll := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))

		sc0F, sc1F := emitUnpackQ3KScalePair(b, bufW, blkWord, isOdd, p)
		dl0 := b.FMul(dAll, sc0F)
		dl1 := b.FMul(dAll, sc1F)

		qsRel := b.IAddU32(b.ConstU32(8), b.ShlU32(half, b.ConstU32(3)))
		xBlk := b.IAddU32(xWordOff, b.IMulU32(passIdx, b.ConstU32(Q8ActBlockWords)))
		dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))

		isum0 := b.ConstI32(0)
		for g := uint32(0); g < 4; g++ {
			qsW := loadU32At2B(b, bufW, blkWord, b.IAddU32(qsRel, b.ConstU32(g)), isOdd)
			hmW := loadU32At2B(b, bufW, blkWord, b.ConstU32(g), isOdd)
			qPos := b.OrU32(b.AndU32(b.ShrU32(qsW, shift), cMask03), b.ShlU32(b.AndU32(b.ShrU32(hmW, mBit), cMask01), b.ConstU32(2)))
			qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			isum0 = b.IAddI32(isum0, b.ISubI32(b.SDot4x8(qPos, qx), b.SDot4x8(cFour, qx)))
		}
		isum1 := b.ConstI32(0)
		for g := uint32(4); g < 8; g++ {
			qsW := loadU32At2B(b, bufW, blkWord, b.IAddU32(qsRel, b.ConstU32(g)), isOdd)
			hmW := loadU32At2B(b, bufW, blkWord, b.ConstU32(g), isOdd)
			qPos := b.OrU32(b.AndU32(b.ShrU32(qsW, shift), cMask03), b.ShlU32(b.AndU32(b.ShrU32(hmW, mBit), cMask01), b.ConstU32(2)))
			qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			isum1 = b.IAddI32(isum1, b.ISubI32(b.SDot4x8(qPos, qx), b.SDot4x8(cFour, qx)))
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(b.FMul(dl0, dx), b.SToF(isum0), cur)
		cur = b.Fma(b.FMul(dl1, dx), b.SToF(isum1), cur)
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

// =========================================================================
// IQ4_NL Row-Dot Producers (18-byte blocks -> 2-byte aligned, KValuesIQ4NL LUT!)
// =========================================================================

func emitRowDotIQ4_NLF32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	lut := makeIQ4NLLut(b)

	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(18)))
		wIdx := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

		var ws [5]uint32
		for j := 0; j < 5; j++ {
			ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(uint32(j))))
		}
		dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
		d := b.UnpackHalfLo(dWord)

		xBase := b.IAddU32(xOff, b.ShlU32(blk, b.ConstU32(5)))
		sub := b.ConstF32(0)
		for g := 0; g < 4; g++ {
			qsEven := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
			q4 := b.Select(b.TypeU32, isOdd, ws[g+1], qsEven)
			for c := 0; c < 4; c++ {
				j := uint32(g*4 + c)
				bv := b.UExtractU32(q4, b.ConstU32(uint32(c*8)), b.ConstU32(8))
				w0 := b.SToF(lut.lookupI32(b, b.AndU32(bv, b.ConstU32(0x0F))))
				w1 := b.SToF(lut.lookupI32(b, b.ShrU32(bv, b.ConstU32(4))))
				x0 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(j)))
				x1 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(j+16)))
				sub = b.Fma(w0, x0, sub)
				sub = b.Fma(w1, x1, sub)
			}
		}
		b.StoreVar(acc, b.Fma(d, sub, b.LoadVar(b.TypeF32, acc)))
	})
	return b.LoadVar(b.TypeF32, acc)
}

func emitRowDotIQ4_NLDP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	lut := makeIQ4NLLut(b)

	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(18)))
		wIdx := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

		var ws [5]uint32
		for j := 0; j < 5; j++ {
			ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(uint32(j))))
		}
		dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
		dw := b.UnpackHalfLo(dWord)

		xBlk := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
		dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))

		isum := b.ConstI32(0)
		for g := 0; g < 4; g++ {
			qsEven := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
			q4 := b.Select(b.TypeU32, isOdd, ws[g+1], qsEven)
			qwLo := lut.pack4Nibbles(b, q4, false)
			qwHi := lut.pack4Nibbles(b, q4, true)
			qxLo := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(uint32(2+g))))
			qxHi := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(uint32(6+g))))
			isum = b.IAddI32(isum, b.SDot4x8(qwLo, qxLo))
			isum = b.IAddI32(isum, b.SDot4x8(qwHi, qxHi))
		}
		b.StoreVar(acc, b.Fma(b.FMul(dw, dx), b.SToF(isum), b.LoadVar(b.TypeF32, acc)))
	})
	return b.LoadVar(b.TypeF32, acc)
}

// =========================================================================
// IQ4_XS Row-Dot Producers (136-byte blocks = 34 words, 4-byte aligned!)
// Layout: word 0 = [fp16 d, u16 scalesH], word 1 = scalesL[4], words 2..33 = qs[128] (8 sub-blocks x 4 words)
// =========================================================================

func emitRowDotIQ4_XSF32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalSub := b.ShrU32(kVal, b.ConstU32(5)) // k / 32 (8 sub-blocks per 256-elem block)
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	lut := makeIQ4NLLut(b)

	b.ForU32(lane, totalSub, stride, func(subIdx uint32) {
		blk := b.ShrU32(subIdx, b.ConstU32(3))
		ib := b.AndU32(subIdx, b.ConstU32(7))
		blkWord := b.IAddU32(wBaseWord, b.IMulU32(blk, b.ConstU32(34)))

		w0 := b.LoadBufU32(bufW, blkWord)
		d := b.UnpackHalfLo(w0)
		scalesH := b.ShrU32(w0, b.ConstU32(16))
		scalesL := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))

		lsLo := b.AndU32(b.ShrU32(scalesL, b.ShlU32(ib, b.ConstU32(2))), b.ConstU32(0x0F))
		lsHi := b.ShlU32(b.AndU32(b.ShrU32(scalesH, b.ShlU32(ib, b.ConstU32(1))), b.ConstU32(3)), b.ConstU32(4))
		ls := b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))
		dl := b.FMul(d, b.SToF(ls))

		qsWord := b.IAddU32(b.IAddU32(blkWord, b.ConstU32(2)), b.ShlU32(ib, b.ConstU32(2)))
		xBase := b.IAddU32(xOff, b.ShlU32(subIdx, b.ConstU32(5)))

		sub := b.ConstF32(0)
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
			for c := uint32(0); c < 4; c++ {
				j := g*4 + c
				bv := b.UExtractU32(q4, b.ConstU32(c*8), b.ConstU32(8))
				w0v := b.SToF(lut.lookupI32(b, b.AndU32(bv, b.ConstU32(0x0F))))
				w1v := b.SToF(lut.lookupI32(b, b.ShrU32(bv, b.ConstU32(4))))
				x0 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(j)))
				x1 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(j+16)))
				sub = b.Fma(w0v, x0, sub)
				sub = b.Fma(w1v, x1, sub)
			}
		}
		b.StoreVar(acc, b.Fma(dl, sub, b.LoadVar(b.TypeF32, acc)))
	})
	return b.LoadVar(b.TypeF32, acc)
}

func emitRowDotIQ4_XSDP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalSub := b.ShrU32(kVal, b.ConstU32(5))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	lut := makeIQ4NLLut(b)

	b.ForU32(lane, totalSub, stride, func(subIdx uint32) {
		blk := b.ShrU32(subIdx, b.ConstU32(3))
		ib := b.AndU32(subIdx, b.ConstU32(7))
		blkWord := b.IAddU32(wBaseWord, b.IMulU32(blk, b.ConstU32(34)))

		w0 := b.LoadBufU32(bufW, blkWord)
		d := b.UnpackHalfLo(w0)
		scalesH := b.ShrU32(w0, b.ConstU32(16))
		scalesL := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))

		lsLo := b.AndU32(b.ShrU32(scalesL, b.ShlU32(ib, b.ConstU32(2))), b.ConstU32(0x0F))
		lsHi := b.ShlU32(b.AndU32(b.ShrU32(scalesH, b.ShlU32(ib, b.ConstU32(1))), b.ConstU32(3)), b.ConstU32(4))
		ls := b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))
		dl := b.FMul(d, b.SToF(ls))

		qsWord := b.IAddU32(b.IAddU32(blkWord, b.ConstU32(2)), b.ShlU32(ib, b.ConstU32(2)))
		xBlk := b.IAddU32(xWordOff, b.IMulU32(subIdx, b.ConstU32(Q8ActBlockWords)))
		dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))

		isum := b.ConstI32(0)
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
			qwLo := lut.pack4Nibbles(b, q4, false)
			qwHi := lut.pack4Nibbles(b, q4, true)
			qxLo := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(2+g)))
			qxHi := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(6+g)))
			isum = b.IAddI32(isum, b.SDot4x8(qwLo, qxLo))
			isum = b.IAddI32(isum, b.SDot4x8(qwHi, qxHi))
		}
		b.StoreVar(acc, b.Fma(b.FMul(dl, dx), b.SToF(isum), b.LoadVar(b.TypeF32, acc)))
	})
	return b.LoadVar(b.TypeF32, acc)
}

// =========================================================================
// Single-Element Dequantization for Extended GGUF Embedding Tables
// (Supports Q4_1, Q5_1, Q4_K, Q5_K, Q6_K, Q3_K, Q2_K, IQ4_NL, IQ4_XS embeddings!)
// =========================================================================

func emitDequantSingleElemExtra(b *Builder, wt gguf.GGMLType, bufW, rowByte, idx uint32) uint32 {
	switch wt {
	case gguf.TypeQ4_1:
		blk := b.ShrU32(idx, b.ConstU32(5))
		rem := b.AndU32(idx, b.ConstU32(31))
		blkWord := b.IAddU32(b.ShrU32(rowByte, b.ConstU32(2)), b.IMulU32(blk, b.ConstU32(5)))
		dm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(dm, 0)
		m := b.ExtractF32(dm, 1)
		isHi := b.UGt(rem, b.ConstU32(15))
		j := b.AndU32(rem, b.ConstU32(15))
		qsByte := loadU8(b, bufW, b.IAddU32(b.ShlU32(blkWord, b.ConstU32(2)), b.IAddU32(b.ConstU32(4), j)))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		return b.Fma(d, b.UToF(nib), m)

	case gguf.TypeQ5_1:
		blk := b.ShrU32(idx, b.ConstU32(5))
		rem := b.AndU32(idx, b.ConstU32(31))
		blkWord := b.IAddU32(b.ShrU32(rowByte, b.ConstU32(2)), b.IMulU32(blk, b.ConstU32(6)))
		dm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(dm, 0)
		m := b.ExtractF32(dm, 1)
		qh := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))
		isHi := b.UGt(rem, b.ConstU32(15))
		j := b.AndU32(rem, b.ConstU32(15))
		qsByte := loadU8(b, bufW, b.IAddU32(b.ShlU32(blkWord, b.ConstU32(2)), b.IAddU32(b.ConstU32(8), j)))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		hb := b.ShlU32(b.AndU32(b.ShrU32(qh, rem), b.ConstU32(1)), b.ConstU32(4))
		return b.Fma(d, b.UToF(b.OrU32(nib, hb)), m)

	case gguf.TypeQ4_K:
		blk := b.ShrU32(idx, b.ConstU32(8))
		rem := b.AndU32(idx, b.ConstU32(255))
		chunk := b.ShrU32(rem, b.ConstU32(6))
		subRem := b.AndU32(rem, b.ConstU32(63))
		isHi := b.UGt(subRem, b.ConstU32(31))
		l := b.AndU32(subRem, b.ConstU32(31))
		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(144)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(ddm, 0)
		dmin := b.ExtractF32(ddm, 1)
		jSc := b.IAddU32(b.ShlU32(chunk, b.ConstU32(1)), b.Select(b.TypeU32, isHi, b.ConstU32(1), b.ConstU32(0)))
		sc, mn := emitUnpackScaleMinK4(b, bufW, b.IAddU32(blkByte, b.ConstU32(4)), jSc)
		qsByte := loadU8(b, bufW, b.IAddU32(blkByte, b.IAddU32(b.ConstU32(16), b.IAddU32(b.ShlU32(chunk, b.ConstU32(5)), l))))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		return b.FSub(b.FMul(b.FMul(d, b.UToF(sc)), b.UToF(nib)), b.FMul(dmin, b.UToF(mn)))

	case gguf.TypeQ5_K:
		blk := b.ShrU32(idx, b.ConstU32(8))
		rem := b.AndU32(idx, b.ConstU32(255))
		chunk := b.ShrU32(rem, b.ConstU32(6))
		subRem := b.AndU32(rem, b.ConstU32(63))
		isHi := b.UGt(subRem, b.ConstU32(31))
		l := b.AndU32(subRem, b.ConstU32(31))
		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(176)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(ddm, 0)
		dmin := b.ExtractF32(ddm, 1)
		jSc := b.IAddU32(b.ShlU32(chunk, b.ConstU32(1)), b.Select(b.TypeU32, isHi, b.ConstU32(1), b.ConstU32(0)))
		sc, mn := emitUnpackScaleMinK4(b, bufW, b.IAddU32(blkByte, b.ConstU32(4)), jSc)
		qsByte := loadU8(b, bufW, b.IAddU32(blkByte, b.IAddU32(b.ConstU32(48), b.IAddU32(b.ShlU32(chunk, b.ConstU32(5)), l))))
		qhByte := loadU8(b, bufW, b.IAddU32(blkByte, b.IAddU32(b.ConstU32(16), l)))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		hb := b.ShlU32(b.AndU32(b.ShrU32(qhByte, jSc), b.ConstU32(1)), b.ConstU32(4))
		return b.FSub(b.FMul(b.FMul(d, b.UToF(sc)), b.UToF(b.OrU32(nib, hb))), b.FMul(dmin, b.UToF(mn)))

	case gguf.TypeQ6_K:
		blk := b.ShrU32(idx, b.ConstU32(8))
		rem := b.AndU32(idx, b.ConstU32(255))
		half := b.ShrU32(rem, b.ConstU32(7))
		inHalf := b.AndU32(rem, b.ConstU32(127))
		quad := b.ShrU32(inHalf, b.ConstU32(5)) // 0, 1, 2, 3
		l := b.AndU32(inHalf, b.ConstU32(31))
		is := b.ShrU32(l, b.ConstU32(4))

		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(210)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
		dv2 := b.UnpackHalf2x16(b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(52))))
		d := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))

		scIdx := b.IAddU32(b.ShlU32(half, b.ConstU32(3)), b.IAddU32(b.ShlU32(quad, b.ConstU32(1)), is))
		scByte := loadByteAt2B(b, bufW, blkWord, isOdd, b.IAddU32(b.ConstU32(192), scIdx))
		sc := b.SToF(signExtLo8(b, scByte))

		qlOff := b.IAddU32(b.ShlU32(half, b.ConstU32(6)), b.IAddU32(b.ShlU32(b.AndU32(quad, b.ConstU32(1)), b.ConstU32(5)), l))
		qlByte := loadByteAt2B(b, bufW, blkWord, isOdd, qlOff)
		qlNib := b.Select(b.TypeU32, b.UGt(quad, b.ConstU32(1)), b.ShrU32(qlByte, b.ConstU32(4)), b.AndU32(qlByte, b.ConstU32(0x0F)))
		qhOff := b.IAddU32(b.ConstU32(128), b.IAddU32(b.ShlU32(half, b.ConstU32(5)), l))
		qhByte := loadByteAt2B(b, bufW, blkWord, isOdd, qhOff)
		qhBits := b.AndU32(b.ShrU32(qhByte, b.ShlU32(quad, b.ConstU32(1))), b.ConstU32(3))
		qVal := b.FSub(b.UToF(b.OrU32(qlNib, b.ShlU32(qhBits, b.ConstU32(4)))), b.ConstF32(32.0))
		return b.FMul(b.FMul(d, sc), qVal)

	case gguf.TypeQ2_K:
		blk := b.ShrU32(idx, b.ConstU32(8))
		rem := b.AndU32(idx, b.ConstU32(255))
		p := b.ShrU32(rem, b.ConstU32(5))
		l := b.AndU32(rem, b.ConstU32(31))
		half := b.ShrU32(p, b.ConstU32(2))
		shift := b.ShlU32(b.AndU32(p, b.ConstU32(3)), b.ConstU32(1))
		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(84)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(20))))
		d := b.ExtractF32(ddm, 0)
		dmin := b.ExtractF32(ddm, 1)
		scIdx := b.IAddU32(b.ShlU32(p, b.ConstU32(1)), b.ShrU32(l, b.ConstU32(4)))
		scByte := loadU8(b, bufW, b.IAddU32(blkByte, scIdx))
		dl := b.FMul(d, b.UToF(b.AndU32(scByte, b.ConstU32(0x0F))))
		ml := b.FMul(dmin, b.UToF(b.ShrU32(scByte, b.ConstU32(4))))
		qsByte := loadU8(b, bufW, b.IAddU32(blkByte, b.IAddU32(b.ConstU32(16), b.IAddU32(b.ShlU32(half, b.ConstU32(5)), l))))
		qv := b.UToF(b.AndU32(b.ShrU32(qsByte, shift), b.ConstU32(3)))
		return b.FSub(b.FMul(dl, qv), ml)

	case gguf.TypeQ3_K:
		blk := b.ShrU32(idx, b.ConstU32(8))
		rem := b.AndU32(idx, b.ConstU32(255))
		p := b.ShrU32(rem, b.ConstU32(5))
		l := b.AndU32(rem, b.ConstU32(31))
		half := b.ShrU32(p, b.ConstU32(2))
		shift := b.ShlU32(b.AndU32(p, b.ConstU32(3)), b.ConstU32(1))
		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(110)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
		dv2 := b.UnpackHalf2x16(b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(27))))
		dAll := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))
		sc0F, sc1F := emitUnpackQ3KScalePair(b, bufW, blkWord, isOdd, p)
		sc := b.Select(b.TypeF32, b.UGt(l, b.ConstU32(15)), sc1F, sc0F)
		qsByte := loadByteAt2B(b, bufW, blkWord, isOdd, b.IAddU32(b.ConstU32(32), b.IAddU32(b.ShlU32(half, b.ConstU32(5)), l)))
		hmByte := loadByteAt2B(b, bufW, blkWord, isOdd, l)
		qPos := b.OrU32(b.AndU32(b.ShrU32(qsByte, shift), b.ConstU32(3)), b.ShlU32(b.AndU32(b.ShrU32(hmByte, p), b.ConstU32(1)), b.ConstU32(2)))
		return b.FMul(b.FMul(dAll, sc), b.FSub(b.UToF(qPos), b.ConstF32(4.0)))

	case gguf.TypeIQ4_NL:
		blk := b.ShrU32(idx, b.ConstU32(5))
		rem := b.AndU32(idx, b.ConstU32(31))
		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(18)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
		dv2 := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))
		isHi := b.UGt(rem, b.ConstU32(15))
		j := b.AndU32(rem, b.ConstU32(15))
		qsByte := loadByteAt2B(b, bufW, blkWord, isOdd, b.IAddU32(b.ConstU32(2), j))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		lut := makeIQ4NLLut(b)
		return b.FMul(d, b.SToF(lut.lookupI32(b, nib)))

	case gguf.TypeIQ4_XS:
		blk := b.ShrU32(idx, b.ConstU32(8))
		rem := b.AndU32(idx, b.ConstU32(255))
		ib := b.ShrU32(rem, b.ConstU32(5))
		subRem := b.AndU32(rem, b.ConstU32(31))
		isHi := b.UGt(subRem, b.ConstU32(15))
		j := b.AndU32(subRem, b.ConstU32(15))
		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(136)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		w0 := b.LoadBufU32(bufW, blkWord)
		d := b.UnpackHalfLo(w0)
		scalesH := b.ShrU32(w0, b.ConstU32(16))
		scalesL := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))
		lsLo := b.AndU32(b.ShrU32(scalesL, b.ShlU32(ib, b.ConstU32(2))), b.ConstU32(0x0F))
		lsHi := b.ShlU32(b.AndU32(b.ShrU32(scalesH, b.ShlU32(ib, b.ConstU32(1))), b.ConstU32(3)), b.ConstU32(4))
		dl := b.FMul(d, b.SToF(b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))))
		qsByte := loadU8(b, bufW, b.IAddU32(blkByte, b.IAddU32(b.ConstU32(8), b.IAddU32(b.ShlU32(ib, b.ConstU32(4)), j))))
		nib := b.Select(b.TypeU32, isHi, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		lut := makeIQ4NLLut(b)
		return b.FMul(dl, b.SToF(lut.lookupI32(b, nib)))

	default:
		return b.ConstF32(0)
	}
}
