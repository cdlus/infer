package spirv

import (
	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
)

// ActivationKind selects the FFN gated activation function (SwiGLU vs Gemma GeGLU).
type ActivationKind uint8

const (
	ActSiLU ActivationKind = iota // Llama / SmolLM2 / Mistral / Qwen / Phi / Mixtral
	ActGeLU                       // Gemma / Gemma 2 / Gemma 3 (tanh-approximated GeGLU)
)

// emitActivation applies SiLU or GeLU_tanh to scalar f32 SSA value x.
func emitActivation(b *Builder, act ActivationKind, x uint32) uint32 {
	if act == ActGeLU {
		return emitGeLUTanh(b, x)
	}
	return b.FDiv(x, b.FAdd(b.ConstF32(1.0), b.Exp(b.FNeg(x))))
}

// =========================================================================
// Tiled Multi-Token GPU GEMM Producer (BM tokens share ONE weight load!)
// Amortizes DRAM/LPDDR5X weight bandwidth by BMx (4x-8x) and eliminates Bx barriers during prefill!
// =========================================================================

// emitRowDotTiled computes BM partial dot products for ONE weight row `wRowByteOff` against
// BM consecutive token vectors starting at `tokBase` (clamped at `batchLen`) in ONE weight pass!
// Returns slice of BM float32 partial accumulator SSA IDs.
func emitRowDotTiled(b *Builder, wt gguf.GGMLType, useDP4A bool, isVec4Buf bool, bm int,
	bufW, bufActF32, bufActU32 uint32,
	wRowByteOff, xBaseOff, xTokStride, tokBase, batchLen, kVal, lane, stride, sIQ4 uint32) []uint32 {

	accs := make([]uint32, bm)
	for m := 0; m < bm; m++ {
		accs[m] = b.LocalVarF32(b.ConstF32(0))
	}

	// Precompute per-m token input base offsets & active flags (avoids redundant addr math inside K loop!)
	xTokOffs := make([]uint32, bm)
	active := make([]uint32, bm)
	for m := 0; m < bm; m++ {
		tm := b.IAddU32(tokBase, b.ConstU32(uint32(m)))
		act := b.ULt(tm, batchLen)
		active[m] = act
		// Clamp inactive token index to tokBase so loads stay safely in-bounds without branching!
		safeT := b.Select(b.TypeU32, act, tm, tokBase)
		xTokOffs[m] = b.IAddU32(xBaseOff, b.IMulU32(safeT, xTokStride))
	}

	if useDP4A {
		if gguf.IsSOA16(wt) && emitTiledDotSOA16(b, wt, bufW, isVec4Buf, bufActU32, wRowByteOff, xTokOffs, kVal, lane, stride, accs) {
			// handled by native 128-bit uvec4 SOA16 tiled producer
		} else {
			switch wt {
		case gguf.TypeQ8_0:
			emitTiledQ8_0DP4A(b, bufW, bufActU32, wRowByteOff, xTokOffs, kVal, lane, stride, accs)
		case gguf.TypeQ5_0:
			emitTiledQ5_0DP4A(b, bufW, bufActU32, wRowByteOff, xTokOffs, kVal, lane, stride, accs)
		case gguf.TypeQ5_1:
			emitTiledQ5_1DP4A(b, bufW, bufActU32, wRowByteOff, xTokOffs, kVal, lane, stride, accs)
		case gguf.TypeQ4_0:
			emitTiledQ4_0DP4A(b, bufW, bufActU32, wRowByteOff, xTokOffs, kVal, lane, stride, accs)
		case gguf.TypeQ4_K:
			emitTiledQ4_KDP4A(b, bufW, bufActU32, wRowByteOff, xTokOffs, kVal, lane, stride, accs)
		case gguf.TypeQ6_K:
			emitTiledQ6_KDP4A(b, bufW, bufActU32, wRowByteOff, xTokOffs, kVal, lane, stride, accs)
		case gguf.TypeIQ4_NL:
			emitTiledIQ4_NLDP4A(b, bufW, bufActU32, wRowByteOff, xTokOffs, kVal, lane, stride, sIQ4, accs)
		case gguf.TypeIQ4_XS:
			emitTiledIQ4_XSDP4A(b, bufW, bufActU32, wRowByteOff, xTokOffs, kVal, lane, stride, sIQ4, accs)
			default:
				// Fallback to generic per-token emitRowDot
				for m := 0; m < bm; m++ {
					b.If(active[m], func() {
						v := emitRowDot(b, wt, true, bufW, bufActF32, bufActU32, wRowByteOff, xTokOffs[m], kVal, lane, stride)
						b.StoreVar(accs[m], v)
					})
				}
			}
		}
	} else {
		switch wt {
		case gguf.TypeF32:
			wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
			b.ForU32(lane, kVal, stride, func(i uint32) {
				w := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wBaseWord, i)))
				for m := 0; m < bm; m++ {
					x := b.LoadBufF32(bufActF32, b.IAddU32(xTokOffs[m], i))
					b.StoreVar(accs[m], b.Fma(w, x, b.LoadVar(b.TypeF32, accs[m])))
				}
			})
		case gguf.TypeF16:
			nPairs := b.ShrU32(kVal, b.ConstU32(1))
			wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
			b.ForU32(lane, nPairs, stride, func(p uint32) {
				v2 := b.UnpackHalf2x16(b.LoadBufU32(bufW, b.IAddU32(wBaseWord, p)))
				w0 := b.ExtractF32(v2, 0)
				w1 := b.ExtractF32(v2, 1)
				p2 := b.ShlU32(p, b.ConstU32(1))
				for m := 0; m < bm; m++ {
					xi := b.IAddU32(xTokOffs[m], p2)
					x0 := b.LoadBufF32(bufActF32, xi)
					x1 := b.LoadBufF32(bufActF32, b.IAddU32(xi, b.ConstU32(1)))
					cur := b.LoadVar(b.TypeF32, accs[m])
					cur = b.Fma(w0, x0, cur)
					cur = b.Fma(w1, x1, cur)
					b.StoreVar(accs[m], cur)
				}
			})
		case gguf.TypeBF16:
			nPairs := b.ShrU32(kVal, b.ConstU32(1))
			wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
			cHiMask := b.ConstU32(0xFFFF0000)
			b.ForU32(lane, nPairs, stride, func(p uint32) {
				packed := b.LoadBufU32(bufW, b.IAddU32(wBaseWord, p))
				w0 := b.Bitcast(b.TypeF32, b.ShlU32(packed, b.ConstU32(16)))
				w1 := b.Bitcast(b.TypeF32, b.AndU32(packed, cHiMask))
				p2 := b.ShlU32(p, b.ConstU32(1))
				for m := 0; m < bm; m++ {
					xi := b.IAddU32(xTokOffs[m], p2)
					x0 := b.LoadBufF32(bufActF32, xi)
					x1 := b.LoadBufF32(bufActF32, b.IAddU32(xi, b.ConstU32(1)))
					cur := b.LoadVar(b.TypeF32, accs[m])
					cur = b.Fma(w0, x0, cur)
					cur = b.Fma(w1, x1, cur)
					b.StoreVar(accs[m], cur)
				}
			})
		default:
			// Universal fallback for any non-DP4A quant type
			for m := 0; m < bm; m++ {
				b.If(active[m], func() {
					v := emitRowDot(b, wt, false, bufW, bufActF32, bufActU32, wRowByteOff, xTokOffs[m], kVal, lane, stride)
					b.StoreVar(accs[m], v)
				})
			}
		}
	}

	out := make([]uint32, bm)
	for m := 0; m < bm; m++ {
		out[m] = b.LoadVar(b.TypeF32, accs[m])
	}
	return out
}

func emitTiledQ8_0DP4A(b *Builder, bufW, bufActU32, wRowByteOff uint32, xTokOffs []uint32, kVal, lane, stride uint32, accs []uint32) {
	bm := len(xTokOffs)
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		// Load & unpack 34-byte Q8_0 weight block ONCE into registers!
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(34)))
		wIdx := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
		var ws [9]uint32
		for j := 0; j < 9; j++ {
			ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(uint32(j))))
		}
		dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
		dw := b.UnpackHalfLo(dWord)
		var qw [8]uint32
		for g := 0; g < 8; g++ {
			evenPack := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
			qw[g] = b.Select(b.TypeU32, isOdd, ws[g+1], evenPack)
		}

		// Reuse qw[0..7] across ALL BM tokens!
		blkWordOff := b.IMulU32(blk, b.ConstU32(Q8ActBlockWords))
		for m := 0; m < bm; m++ {
			xBlk := b.IAddU32(xTokOffs[m], blkWordOff)
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			isum := b.ConstI32(0)
			for g := 0; g < 8; g++ {
				qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(uint32(g+2))))
				isum = b.IAddI32(isum, b.SDot4x8(qw[g], qx))
			}
			b.StoreVar(accs[m], b.Fma(b.FMul(dw, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[m])))
		}
	})
}

func emitTiledQ5_0DP4A(b *Builder, bufW, bufActU32, wRowByteOff uint32, xTokOffs []uint32, kVal, lane, stride uint32, accs []uint32) {
	bm := len(xTokOffs)
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	cMask0F := b.ConstU32(0x0F0F0F0F)
	cMask10 := b.ConstU32(0x10101010)
	cSwarMul := b.ConstU32(0x02040810)

	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(22)))
		wIdx := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
		var ws [6]uint32
		for j := 0; j < 6; j++ {
			ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(uint32(j))))
		}
		dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
		dw := b.UnpackHalfLo(dWord)
		qhEven := b.OrU32(b.ShrU32(ws[0], b.ConstU32(16)), b.ShlU32(ws[1], b.ConstU32(16)))
		qh := b.Select(b.TypeU32, isOdd, ws[1], qhEven)

		var qw [8]uint32
		for g := 0; g < 4; g++ {
			qsEven := b.OrU32(b.ShrU32(ws[g+1], b.ConstU32(16)), b.ShlU32(ws[g+2], b.ConstU32(16)))
			q4 := b.Select(b.TypeU32, isOdd, ws[g+2], qsEven)
			bitsLo := b.AndU32(b.ShrU32(qh, b.ConstU32(uint32(g*4))), b.ConstU32(0xF))
			hbLo := b.AndU32(b.IMulU32(bitsLo, cSwarMul), cMask10)
			qw[g] = b.OrU32(b.AndU32(q4, cMask0F), hbLo)

			bitsHi := b.AndU32(b.ShrU32(qh, b.ConstU32(uint32(16+g*4))), b.ConstU32(0xF))
			hbHi := b.AndU32(b.IMulU32(bitsHi, cSwarMul), cMask10)
			qw[4+g] = b.OrU32(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), hbHi)
		}

		blkWordOff := b.IMulU32(blk, b.ConstU32(Q8ActBlockWords))
		for m := 0; m < bm; m++ {
			xBlk := b.IAddU32(xTokOffs[m], blkWordOff)
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			sumQ := b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(1))))
			isum := b.ConstI32(0)
			for g := 0; g < 8; g++ {
				qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(uint32(2+g))))
				isum = b.IAddI32(isum, b.SDot4x8(qw[g], qx))
			}
			corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(16)))
			b.StoreVar(accs[m], b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, accs[m])))
		}
	})
}

func emitTiledQ4_0DP4A(b *Builder, bufW, bufActU32, wRowByteOff uint32, xTokOffs []uint32, kVal, lane, stride uint32, accs []uint32) {
	bm := len(xTokOffs)
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	cMask0F := b.ConstU32(0x0F0F0F0F)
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
		var qw [8]uint32
		for g := 0; g < 4; g++ {
			qsEven := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
			q4 := b.Select(b.TypeU32, isOdd, ws[g+1], qsEven)
			qw[g] = b.AndU32(q4, cMask0F)
			qw[4+g] = b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F)
		}
		blkWordOff := b.IMulU32(blk, b.ConstU32(Q8ActBlockWords))
		for m := 0; m < bm; m++ {
			xBlk := b.IAddU32(xTokOffs[m], blkWordOff)
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			sumQ := b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(1))))
			isum := b.ConstI32(0)
			for g := 0; g < 8; g++ {
				qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(uint32(2+g))))
				isum = b.IAddI32(isum, b.SDot4x8(qw[g], qx))
			}
			corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(8)))
			b.StoreVar(accs[m], b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, accs[m])))
		}
	})
}

func emitTiledQ4_KDP4A(b *Builder, bufW, bufActU32, wRowByteOff uint32, xTokOffs []uint32, kVal, lane, stride uint32, accs []uint32) {
	bm := len(xTokOffs)
	totalChunks := b.ShrU32(kVal, b.ConstU32(6))
	cMask0F := b.ConstU32(0x0F0F0F0F)
	b.ForU32(lane, totalChunks, stride, func(chIdx uint32) {
		blk := b.ShrU32(chIdx, b.ConstU32(2))
		chunk := b.AndU32(chIdx, b.ConstU32(3))
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(144)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))

		ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(ddm, 0)
		dmin := b.ExtractF32(ddm, 1)

		sc0, m0, sc1, m1 := emitUnpackScaleMinK4Pair(b, bufW, blkWord, chunk)
		d1 := b.FMul(d, b.UToF(sc0))
		min1 := b.FMul(dmin, b.UToF(m0))
		d2 := b.FMul(d, b.UToF(sc1))
		min2 := b.FMul(dmin, b.UToF(m1))

		qsWord := b.IAddU32(b.IAddU32(blkWord, b.ConstU32(4)), b.ShlU32(chunk, b.ConstU32(3)))
		var lo4, hi4 [8]uint32
		for g := 0; g < 8; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(uint32(g))))
			lo4[g] = b.AndU32(q4, cMask0F)
			hi4[g] = b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F)
		}

		blkWordOff := b.IMulU32(b.ShlU32(chIdx, b.ConstU32(1)), b.ConstU32(Q8ActBlockWords))
		for m := 0; m < bm; m++ {
			xBlk0 := b.IAddU32(xTokOffs[m], blkWordOff)
			xBlk1 := b.IAddU32(xBlk0, b.ConstU32(Q8ActBlockWords))
			dx0 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk0))
			sumQ0 := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk0, b.ConstU32(1)))))
			dx1 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk1))
			sumQ1 := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk1, b.ConstU32(1)))))
			isum0 := b.ConstI32(0)
			isum1 := b.ConstI32(0)
			for g := 0; g < 8; g++ {
				qx0 := b.LoadBufU32(bufActU32, b.IAddU32(xBlk0, b.ConstU32(uint32(2+g))))
				qx1 := b.LoadBufU32(bufActU32, b.IAddU32(xBlk1, b.ConstU32(uint32(2+g))))
				isum0 = b.IAddI32(isum0, b.SDot4x8(lo4[g], qx0))
				isum1 = b.IAddI32(isum1, b.SDot4x8(hi4[g], qx1))
			}
			cur := b.LoadVar(b.TypeF32, accs[m])
			cur = b.Fma(b.FMul(d1, dx0), b.SToF(isum0), cur)
			cur = b.FSub(cur, b.FMul(b.FMul(min1, dx0), sumQ0))
			cur = b.Fma(b.FMul(d2, dx1), b.SToF(isum1), cur)
			cur = b.FSub(cur, b.FMul(b.FMul(min2, dx1), sumQ1))
			b.StoreVar(accs[m], cur)
		}
	})
}

func emitTiledQ6_KDP4A(b *Builder, bufW, bufActU32, wRowByteOff uint32, xTokOffs []uint32, kVal, lane, stride uint32, accs []uint32) {
	bm := len(xTokOffs)
	totalPasses := b.ShrU32(kVal, b.ConstU32(6))
	cMask0F := b.ConstU32(0x0F0F0F0F)
	cMask03 := b.ConstU32(0x03030303)
	c80 := b.ConstU32(0x80808080)
	c20 := b.ConstU32(0x20202020)

	b.ForU32(lane, totalPasses, stride, func(passIdx uint32) {
		blk := b.ShrU32(passIdx, b.ConstU32(2))
		half := b.AndU32(b.ShrU32(passIdx, b.ConstU32(1)), b.ConstU32(1))
		is := b.AndU32(passIdx, b.ConstU32(1))

		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(210)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

		dWord := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(52)))
		dv2 := b.UnpackHalf2x16(dWord)
		d := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))

		scRel := b.IAddU32(b.ConstU32(48), b.ShlU32(half, b.ConstU32(1)))
		scW0, scW1 := loadConsecutive2At2B(b, bufW, blkWord, scRel, isOdd)
		isShift := b.ShlU32(is, b.ConstU32(3))
		scW0s := b.ShrU32(scW0, isShift)
		scW1s := b.ShrU32(scW1, isShift)

		sc0 := b.FMul(d, b.SToF(signExtLo8(b, scW0s)))
		sc2 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW0s, b.ConstU32(16)))))
		sc4 := b.FMul(d, b.SToF(signExtLo8(b, scW1s)))
		sc6 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW1s, b.ConstU32(16)))))

		qlRelBase := b.IAddU32(b.ShlU32(half, b.ConstU32(4)), b.ShlU32(is, b.ConstU32(2)))
		qhRelBase := b.IAddU32(b.ConstU32(32), b.IAddU32(b.ShlU32(half, b.ConstU32(3)), b.ShlU32(is, b.ConstU32(2))))
		ql0Arr := loadConsecutive4At2B(b, bufW, blkWord, qlRelBase, isOdd)
		ql32Arr := loadConsecutive4At2B(b, bufW, blkWord, b.IAddU32(qlRelBase, b.ConstU32(8)), isOdd)
		qhArr := loadConsecutive4At2B(b, bufW, blkWord, qhRelBase, isOdd)

		var q1Arr, q2Arr, q3Arr, q4Arr [4]uint32
		for g := 0; g < 4; g++ {
			ql0W, ql32W, qhW := ql0Arr[g], ql32Arr[g], qhArr[g]
			q1Arr[g] = swarSub32(b, b.OrU32(b.AndU32(ql0W, cMask0F), b.ShlU32(b.AndU32(qhW, cMask03), b.ConstU32(4))), c80, c20)
			q2Arr[g] = swarSub32(b, b.OrU32(b.AndU32(ql32W, cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(2)), cMask03), b.ConstU32(4))), c80, c20)
			q3Arr[g] = swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql0W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(4)), cMask03), b.ConstU32(4))), c80, c20)
			q4Arr[g] = swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql32W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(6)), cMask03), b.ConstU32(4))), c80, c20)
		}

		xBlkIdx0 := b.IAddU32(b.ShlU32(blk, b.ConstU32(3)), b.ShlU32(half, b.ConstU32(2)))
		blkWordBase := b.IMulU32(xBlkIdx0, b.ConstU32(Q8ActBlockWords))
		qStart := b.IAddU32(b.ConstU32(2), b.ShlU32(is, b.ConstU32(2)))

		for m := 0; m < bm; m++ {
			xB0 := b.IAddU32(xTokOffs[m], blkWordBase)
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
				qx0 := b.LoadBufU32(bufActU32, b.IAddU32(xB0, qwOff))
				qx1 := b.LoadBufU32(bufActU32, b.IAddU32(xB1, qwOff))
				qx2 := b.LoadBufU32(bufActU32, b.IAddU32(xB2, qwOff))
				qx3 := b.LoadBufU32(bufActU32, b.IAddU32(xB3, qwOff))
				i0 = b.IAddI32(i0, b.SDot4x8(q1Arr[g], qx0))
				i2 = b.IAddI32(i2, b.SDot4x8(q2Arr[g], qx1))
				i4 = b.IAddI32(i4, b.SDot4x8(q3Arr[g], qx2))
				i6 = b.IAddI32(i6, b.SDot4x8(q4Arr[g], qx3))
			}
			cur := b.LoadVar(b.TypeF32, accs[m])
			cur = b.Fma(b.FMul(sc0, dx0), b.SToF(i0), cur)
			cur = b.Fma(b.FMul(sc2, dx1), b.SToF(i2), cur)
			cur = b.Fma(b.FMul(sc4, dx2), b.SToF(i4), cur)
			cur = b.Fma(b.FMul(sc6, dx3), b.SToF(i6), cur)
			b.StoreVar(accs[m], cur)
		}
	})
}

func emitTiledQ5_1DP4A(b *Builder, bufW, bufActU32, wRowByteOff uint32, xTokOffs []uint32, kVal, lane, stride uint32, accs []uint32) {
	bm := len(xTokOffs)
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

		var qw [8]uint32
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(2+g)))
			bitsLo := b.AndU32(b.ShrU32(qh, b.ConstU32(g*4)), b.ConstU32(0xF))
			hbLo := b.AndU32(b.IMulU32(bitsLo, cSwarMul), cMask10)
			qw[g] = b.OrU32(b.AndU32(q4, cMask0F), hbLo)

			bitsHi := b.AndU32(b.ShrU32(qh, b.ConstU32(16+g*4)), b.ConstU32(0xF))
			hbHi := b.AndU32(b.IMulU32(bitsHi, cSwarMul), cMask10)
			qw[4+g] = b.OrU32(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), hbHi)
		}

		blkWordOff := b.IMulU32(blk, b.ConstU32(Q8ActBlockWords))
		for m := 0; m < bm; m++ {
			xBlk := b.IAddU32(xTokOffs[m], blkWordOff)
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			sumQ := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(1)))))
			isum := b.ConstI32(0)
			for g := 0; g < 8; g++ {
				qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(uint32(2+g))))
				isum = b.IAddI32(isum, b.SDot4x8(qw[g], qx))
			}
			cur := b.LoadVar(b.TypeF32, accs[m])
			cur = b.Fma(b.FMul(dw, dx), b.SToF(isum), cur)
			cur = b.Fma(b.FMul(mw, dx), sumQ, cur)
			b.StoreVar(accs[m], cur)
		}
	})
}

func emitTiledIQ4_NLDP4A(b *Builder, bufW, bufActU32, wRowByteOff uint32, xTokOffs []uint32, kVal, lane, stride, sIQ4 uint32, accs []uint32) {
	bm := len(xTokOffs)
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(18)))
		wIdx := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
		var ws [5]uint32
		for j := uint32(0); j < 5; j++ {
			ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(j)))
		}
		dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
		dw := b.UnpackHalfLo(dWord)
		var qw [8]uint32
		for g := 0; g < 4; g++ {
			qsEven := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
			q4 := b.Select(b.TypeU32, isOdd, ws[g+1], qsEven)
			qw[g], qw[4+g] = decodeIQ4WordShared(b, sIQ4, q4)
		}
		blkWordOff := b.IMulU32(blk, b.ConstU32(Q8ActBlockWords))
		for m := 0; m < bm; m++ {
			xBlk := b.IAddU32(xTokOffs[m], blkWordOff)
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			isum := b.ConstI32(0)
			for g := 0; g < 8; g++ {
				qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(uint32(2+g))))
				isum = b.IAddI32(isum, b.SDot4x8(qw[g], qx))
			}
			b.StoreVar(accs[m], b.Fma(b.FMul(dw, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[m])))
		}
	})
}

func emitTiledIQ4_XSDP4A(b *Builder, bufW, bufActU32, wRowByteOff uint32, xTokOffs []uint32, kVal, lane, stride, sIQ4 uint32, accs []uint32) {
	bm := len(xTokOffs)
	totalSub := b.ShrU32(kVal, b.ConstU32(5))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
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
		dl := b.FMul(d, b.SToF(b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))))

		qsWord := b.IAddU32(b.IAddU32(blkWord, b.ConstU32(2)), b.ShlU32(ib, b.ConstU32(2)))
		var qw [8]uint32
		for g := uint32(0); g < 4; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(g)))
			qw[g], qw[4+g] = decodeIQ4WordShared(b, sIQ4, q4)
		}
		blkWordOff := b.IMulU32(subIdx, b.ConstU32(Q8ActBlockWords))
		for m := 0; m < bm; m++ {
			xBlk := b.IAddU32(xTokOffs[m], blkWordOff)
			dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk))
			isum := b.ConstI32(0)
			for g := 0; g < 8; g++ {
				qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlk, b.ConstU32(uint32(2+g))))
				isum = b.IAddI32(isum, b.SDot4x8(qw[g], qx))
			}
			b.StoreVar(accs[m], b.Fma(b.FMul(dl, dx), b.SToF(isum), b.LoadVar(b.TypeF32, accs[m])))
		}
	})
}

// =========================================================================
// Kernel G1: Tiled GPU GEMM (Y[B, N] = X[B, K] @ W[N, K]^T + Vertical Epilogue!)
// Push Constants (12 x uint32 = 48 bytes):
//   [0]  wByteOff, [1] wRowBytes, [2] N, [3] K,
//   [4]  xBaseOff (f32 or Q8 word base of batch X[B, ...]),
//   [5]  xTokStride (elements or words per token in X),
//   [6]  outBaseOff (f32 base of batch Y[B, N]),
//   [7]  outTokStride (f32 stride per token in Y, normally N),
//   [8]  resBaseOff (f32 base of residual [B, N] for EpiAddResidual),
//   [9]  biasByteOff (byte offset in bufW for EpiAddBias),
//   [10] batchLen (B),
//   [11] unused
// Dispatch: (ceil(N / RowsPerWG), ceil(B / BM), 1)
// =========================================================================

func EmitMatMulTiled(wt gguf.GGMLType, cfg WaveConfig, epi compose.EpilogueFlags, bm int) []uint32 {
	useDP4A := cfg.UseDP4A && SupportsDP4A(wt)
	useVec4 := useDP4A && gguf.IsSOA16(wt)
	b := NewBuilder(cfg.ThreadsPerRow, cfg.RowsPerWG, useDP4A)
	var bufW uint32
	if useVec4 {
		bufW = b.AddStorageBufferUVec4(0)
	} else {
		bufW = b.AddStorageBufferU32(0)
	}
	bufActF32 := b.AddStorageBufferF32(1)
	var bufActU32 uint32
	if useDP4A {
		bufActU32 = b.AddStorageBufferU32(2)
	}
	b.AddPushConstantsU32(12)

	var shared uint32
	if !cfg.UseSubgroupOps || cfg.ThreadsPerRow > cfg.SubgroupSize {
		shared = b.AddSharedF32(cfg.ThreadsPerRow * cfg.RowsPerWG)
	}
	var sIQ4 uint32
	if useDP4A && needsIQ4Shared(wt) {
		sIQ4 = b.AddSharedU32(256)
		emitInitIQ4LUTShared(b, sIQ4, cfg.ThreadsPerRow*cfg.RowsPerWG)
	}

	wgID := b.WorkgroupID()
	wgX := b.ExtractU32(wgID, 0)
	wgY := b.ExtractU32(wgID, 1)
	lid := b.LocalInvocationID()
	lane := b.ExtractU32(lid, 0)
	rowInWG := b.ExtractU32(lid, 1)
	row := b.IAddU32(b.IMulU32(wgX, b.ConstU32(cfg.RowsPerWG)), rowInWG)
	tokBase := b.IMulU32(wgY, b.ConstU32(uint32(bm)))

	wByteOff := b.LoadPushU32(0)
	wRowBytes := b.LoadPushU32(1)
	nVal := b.LoadPushU32(2)
	kVal := b.LoadPushU32(3)
	xBaseOff := b.LoadPushU32(4)
	xTokStride := b.LoadPushU32(5)
	outBaseOff := b.LoadPushU32(6)
	outTokStride := b.LoadPushU32(7)
	resBaseOff := b.LoadPushU32(8)
	biasByteOff := b.LoadPushU32(9)
	batchLen := b.LoadPushU32(10)

	partials := make([]uint32, bm)
	for m := 0; m < bm; m++ {
		partials[m] = b.LocalVarF32(b.ConstF32(0))
	}

	b.If(b.ULt(row, nVal), func() {
		wRow := b.IAddU32(wByteOff, b.IMulU32(row, wRowBytes))
		vals := emitRowDotTiled(b, wt, useDP4A, useVec4, bm, bufW, bufActF32, bufActU32,
			wRow, xBaseOff, xTokStride, tokBase, batchLen, kVal, lane, b.ConstU32(cfg.ThreadsPerRow), sIQ4)
		for m := 0; m < bm; m++ {
			b.StoreVar(partials[m], vals[m])
		}
	})

	sums := make([]uint32, bm)
	for m := 0; m < bm; m++ {
		sums[m] = emitRowReduce(b, b.LoadVar(b.TypeF32, partials[m]), lane, rowInWG, cfg, shared)
	}

	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		b.If(b.ULt(row, nVal), func() {
			var biasVal uint32
			if epi&compose.EpiAddBias != 0 {
				bWord := b.IAddU32(b.ShrU32(biasByteOff, b.ConstU32(2)), row)
				biasVal = b.Bitcast(b.TypeF32, loadWU32(b, bufW, useVec4, bWord))
			}
			for m := 0; m < bm; m++ {
				tm := b.IAddU32(tokBase, b.ConstU32(uint32(m)))
				b.If(b.ULt(tm, batchLen), func() {
					val := sums[m]
					if epi&compose.EpiAddBias != 0 {
						val = b.FAdd(val, biasVal)
					}
					if epi&compose.EpiSiLU != 0 {
						val = emitActivation(b, ActSiLU, val)
					}
					tokOff := b.IMulU32(tm, outTokStride)
					if epi&compose.EpiAddResidual != 0 {
						res := b.LoadBufF32(bufActF32, b.IAddU32(b.IAddU32(resBaseOff, tokOff), row))
						val = b.FAdd(val, res)
					}
					b.StoreBufF32(bufActF32, b.IAddU32(b.IAddU32(outBaseOff, tokOff), row), val)
				})
			}
		})
	})

	return b.Build()
}

// =========================================================================
// Kernel G2: Tiled GPU Fused Gate + Up + Activation (SwiGLU OR Gemma GeGLU!) for Batched Prefill!
// Loads W_gate[row] and W_up[row] ONCE across BM tokens!
// Push Constants (12 x uint32 = 48 bytes):
//   [0] wGateByteOff, [1] wUpByteOff, [2] gRB, [3] uRB,
//   [4] N (hiddenDim), [5] K (dim),
//   [6] xBaseOff, [7] xTokStride,
//   [8] outBaseOff, [9] outTokStride,
//   [10] batchLen, [11] unused
// Dispatch: (ceil(N / RowsPerWG), ceil(B / BM), 1)
// =========================================================================

func EmitFusedGateUpActTiled(gateType, upType gguf.GGMLType, act ActivationKind, cfg WaveConfig, bm int) []uint32 {
	useDP4A := cfg.UseDP4A && SupportsDP4A(gateType) && SupportsDP4A(upType)
	useVec4 := useDP4A && gguf.IsSOA16(gateType) && gguf.IsSOA16(upType)
	b := NewBuilder(cfg.ThreadsPerRow, cfg.RowsPerWG, useDP4A)
	var bufW uint32
	if useVec4 {
		bufW = b.AddStorageBufferUVec4(0)
	} else {
		bufW = b.AddStorageBufferU32(0)
	}
	bufActF32 := b.AddStorageBufferF32(1)
	var bufActU32 uint32
	if useDP4A {
		bufActU32 = b.AddStorageBufferU32(2)
	}
	b.AddPushConstantsU32(12)

	var shared uint32
	if !cfg.UseSubgroupOps || cfg.ThreadsPerRow > cfg.SubgroupSize {
		shared = b.AddSharedF32(cfg.ThreadsPerRow * cfg.RowsPerWG)
	}
	var sIQ4 uint32
	if useDP4A && needsIQ4Shared(gateType, upType) {
		sIQ4 = b.AddSharedU32(256)
		emitInitIQ4LUTShared(b, sIQ4, cfg.ThreadsPerRow*cfg.RowsPerWG)
	}

	wgID := b.WorkgroupID()
	wgX := b.ExtractU32(wgID, 0)
	wgY := b.ExtractU32(wgID, 1)
	lid := b.LocalInvocationID()
	lane := b.ExtractU32(lid, 0)
	rowInWG := b.ExtractU32(lid, 1)
	row := b.IAddU32(b.IMulU32(wgX, b.ConstU32(cfg.RowsPerWG)), rowInWG)
	tokBase := b.IMulU32(wgY, b.ConstU32(uint32(bm)))

	wGateOff := b.LoadPushU32(0)
	wUpOff := b.LoadPushU32(1)
	gRB := b.LoadPushU32(2)
	uRB := b.LoadPushU32(3)
	nVal := b.LoadPushU32(4)
	kVal := b.LoadPushU32(5)
	xBaseOff := b.LoadPushU32(6)
	xTokStride := b.LoadPushU32(7)
	outBaseOff := b.LoadPushU32(8)
	outTokStride := b.LoadPushU32(9)
	batchLen := b.LoadPushU32(10)

	gParts := make([]uint32, bm)
	uParts := make([]uint32, bm)
	for m := 0; m < bm; m++ {
		gParts[m] = b.LocalVarF32(b.ConstF32(0))
		uParts[m] = b.LocalVarF32(b.ConstF32(0))
	}

	b.If(b.ULt(row, nVal), func() {
		gRow := b.IAddU32(wGateOff, b.IMulU32(row, gRB))
		uRow := b.IAddU32(wUpOff, b.IMulU32(row, uRB))
		gv := emitRowDotTiled(b, gateType, useDP4A, useVec4, bm, bufW, bufActF32, bufActU32,
			gRow, xBaseOff, xTokStride, tokBase, batchLen, kVal, lane, b.ConstU32(cfg.ThreadsPerRow), sIQ4)
		uv := emitRowDotTiled(b, upType, useDP4A, useVec4, bm, bufW, bufActF32, bufActU32,
			uRow, xBaseOff, xTokStride, tokBase, batchLen, kVal, lane, b.ConstU32(cfg.ThreadsPerRow), sIQ4)
		for m := 0; m < bm; m++ {
			b.StoreVar(gParts[m], gv[m])
			b.StoreVar(uParts[m], uv[m])
		}
	})

	gSums := make([]uint32, bm)
	uSums := make([]uint32, bm)
	for m := 0; m < bm; m++ {
		gSums[m] = emitRowReduce(b, b.LoadVar(b.TypeF32, gParts[m]), lane, rowInWG, cfg, shared)
		uSums[m] = emitRowReduce(b, b.LoadVar(b.TypeF32, uParts[m]), lane, rowInWG, cfg, shared)
	}

	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		b.If(b.ULt(row, nVal), func() {
			for m := 0; m < bm; m++ {
				tm := b.IAddU32(tokBase, b.ConstU32(uint32(m)))
				b.If(b.ULt(tm, batchLen), func() {
					a := emitActivation(b, act, gSums[m])
					dst := b.IAddU32(b.IAddU32(outBaseOff, b.IMulU32(tm, outTokStride)), row)
					b.StoreBufF32(bufActF32, dst, b.FMul(a, uSums[m]))
				})
			}
		})
	})

	return b.Build()
}

// =========================================================================
// Kernel G3: Batched Token Embedding Lookup (+ Optional Gemma sqrt(dim) Embedding Scaling!)
// Supports row-sharded embedding tables across <= MaxStorageBufferRange SSBO windows via [tokStart, tokEnd)!
// Push Constants (8 x uint32 = 32 bytes):
//   [0] embByteOff, [1] embRowBytes, [2] outBaseOff, [3] dim,
//   [4] tokIDsWordOff (bufActU32[tokIDsWordOff + batchIdx]),
//   [5] scaleBits (float32bits(1.0) or float32bits(sqrt(dim)) for Gemma!),
//   [6] tokStart, [7] tokEnd
// Dispatch: (ceil(dim / 64), batchSize, 1)
// =========================================================================

func EmitEmbedLookupBatched(wt gguf.GGMLType) []uint32 {
	b := NewBuilder(64, 1, false)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(8)

	wgID := b.WorkgroupID()
	idx := b.IAddU32(b.IMulU32(b.ExtractU32(wgID, 0), b.ConstU32(64)), b.ExtractU32(b.LocalInvocationID(), 0))
	batchIdx := b.ExtractU32(wgID, 1)

	embOff := b.LoadPushU32(0)
	rowBytes := b.LoadPushU32(1)
	outBaseOff := b.LoadPushU32(2)
	dim := b.LoadPushU32(3)
	tokIDsOff := b.LoadPushU32(4)
	embScale := b.LoadPushF32(5)
	tokStart := b.LoadPushU32(6)
	tokEnd := b.LoadPushU32(7)

	b.If(b.ULt(idx, dim), func() {
		tokID := b.LoadBufU32(bufActU32, b.IAddU32(tokIDsOff, batchIdx))
		b.If(b.ULe(tokStart, tokID), func() {
			b.If(b.ULt(tokID, tokEnd), func() {
				localTok := b.ISubU32(tokID, tokStart)
				rowByte := b.IAddU32(embOff, b.IMulU32(localTok, rowBytes))
				val := emitDequantSingleElem(b, wt, bufW, rowByte, idx, dim)
				val = b.FMul(val, embScale)
				dst := b.IAddU32(b.IAddU32(outBaseOff, b.IMulU32(batchIdx, dim)), idx)
				b.StoreBufF32(bufActF32, dst, val)
			})
		})
	})
	return b.Build()
}

// =========================================================================
// Kernel G4: Batched Multi-Wave RMSNorm + Q8_0 Quantization (All B tokens in ONE dispatch!)
// Push Constants (8 x uint32):
//   [0] wByteOff, [1] xBaseOff, [2] outF32BaseOff (0xFFFFFFFF skips f32 write),
//   [3] outQ8BaseOff (0xFFFFFFFF skips Q8 write), [4] dim, [5] epsBits,
//   [6] q8TokWordStride ((dim/32) * Q8ActBlockWords), [7] unused
// Dispatch: (batchSize, 1, 1)
// =========================================================================

func EmitRMSNormQuantBatched(subgroupSize uint32) []uint32 {
	wgSize := uint32(256)
	if subgroupSize < 32 {
		wgSize = 64
	}
	nWaves := wgSize / subgroupSize
	if nWaves < 1 {
		nWaves = 1
	}
	blocksPerIter := wgSize / 32
	b := NewBuilder(wgSize, 1, true)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(8)

	sWave := b.AddSharedF32(nWaves)

	batchIdx := b.ExtractU32(b.WorkgroupID(), 0)
	lane := b.ExtractU32(b.LocalInvocationID(), 0)
	blockInWG := b.ShrU32(lane, b.ConstU32(5))
	subLane := b.AndU32(lane, b.ConstU32(31))
	waveID := b.UDiv(lane, b.ConstU32(subgroupSize))
	laneInWave := b.UMod(lane, b.ConstU32(subgroupSize))

	wByteOff := b.LoadPushU32(0)
	xBaseOff := b.LoadPushU32(1)
	outF32BaseOff := b.LoadPushU32(2)
	outQ8BaseOff := b.LoadPushU32(3)
	dim := b.LoadPushU32(4)
	eps := b.LoadPushF32(5)
	q8TokStride := b.LoadPushU32(6)

	xOff := b.IAddU32(xBaseOff, b.IMulU32(batchIdx, dim))
	outF32Off := b.IAddU32(outF32BaseOff, b.IMulU32(batchIdx, dim))
	outQ8Off := b.IAddU32(outQ8BaseOff, b.IMulU32(batchIdx, q8TokStride))
	writeF32 := b.INe(outF32BaseOff, b.ConstU32(0xFFFFFFFF))
	writeQ8 := b.INe(outQ8BaseOff, b.ConstU32(0xFFFFFFFF))

	ss := b.LocalVarF32(b.ConstF32(0))
	b.ForU32(lane, dim, b.ConstU32(wgSize), func(i uint32) {
		v := b.LoadBufF32(bufActF32, b.IAddU32(xOff, i))
		b.StoreVar(ss, b.Fma(v, v, b.LoadVar(b.TypeF32, ss)))
	})
	wSum := b.SubgroupFAdd(b.LoadVar(b.TypeF32, ss))
	b.If(b.IEq(laneInWave, b.ConstU32(0)), func() {
		b.StoreSharedF32(sWave, waveID, wSum)
	})
	b.BarrierWorkgroup()

	totalSS := b.ConstF32(0)
	for w := uint32(0); w < nWaves; w++ {
		totalSS = b.FAdd(totalSS, b.LoadSharedF32(sWave, b.ConstU32(w)))
	}
	invRMS := b.InvSqrt(b.FAdd(b.FDiv(totalSS, b.UToF(dim)), eps))
	wWordBase := b.ShrU32(wByteOff, b.ConstU32(2))
	nBlocks := b.ShrU32(dim, b.ConstU32(5))

	loopEnd := b.AndU32(b.IAddU32(nBlocks, b.ConstU32(blocksPerIter-1)), b.ConstU32(^(blocksPerIter - 1)))
	b.ForU32(blockInWG, loopEnd, b.ConstU32(blocksPerIter), func(blk uint32) {
		inBounds := b.ULt(blk, nBlocks)
		nvVar := b.LocalVarF32(b.ConstF32(0))
		b.If(inBounds, func() {
			i := b.IAddU32(b.ShlU32(blk, b.ConstU32(5)), subLane)
			xv := b.LoadBufF32(bufActF32, b.IAddU32(xOff, i))
			wv := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wWordBase, i)))
			nv := b.FMul(b.FMul(xv, invRMS), wv)
			b.If(writeF32, func() {
				b.StoreBufF32(bufActF32, b.IAddU32(outF32Off, i), nv)
			})
			b.StoreVar(nvVar, nv)
		})
		nv := b.LoadVar(b.TypeF32, nvVar)
		amax := b.FAbs(nv)
		for mask := uint32(16); mask >= 1; mask >>= 1 {
			amax = b.FMax(amax, b.SubgroupShuffleXor(amax, b.ConstU32(mask)))
		}
		d := b.FMul(amax, b.ConstF32(1.0/127.0))
		invD := b.Select(b.TypeF32, b.FGt(amax, b.ConstF32(0.0)), b.FDiv(b.ConstF32(127.0), amax), b.ConstF32(0.0))
		scaled := b.FMul(nv, invD)
		adj := b.Select(b.TypeF32, b.FGt(scaled, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
		clamped := b.FMax(b.ConstF32(-127.0), b.FMin(b.ConstF32(127.0), b.FAdd(scaled, adj)))
		qi := b.FToS(clamped)
		sumQ := qi
		for mask := uint32(16); mask >= 1; mask >>= 1 {
			sumQ = b.IAddI32(sumQ, b.SubgroupShuffleXorI32(sumQ, b.ConstU32(mask)))
		}
		qByte := b.AndU32(b.Bitcast(b.TypeU32, qi), b.ConstU32(0xFF))
		b1 := b.SubgroupShuffleXorU32(qByte, b.ConstU32(1))
		p2 := b.OrU32(qByte, b.ShlU32(b1, b.ConstU32(8)))
		hi2 := b.SubgroupShuffleXorU32(p2, b.ConstU32(2))
		p4 := b.OrU32(p2, b.ShlU32(hi2, b.ConstU32(16)))

		b.If(inBounds, func() {
			b.If(writeQ8, func() {
				outBlk := b.IAddU32(outQ8Off, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
				b.If(b.IEq(subLane, b.ConstU32(0)), func() {
					b.StoreBufU32(bufActU32, outBlk, b.Bitcast(b.TypeU32, d))
					b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.ConstU32(1)), b.Bitcast(b.TypeU32, sumQ))
				})
				b.If(b.IEq(b.AndU32(subLane, b.ConstU32(3)), b.ConstU32(0)), func() {
					g := b.ShrU32(subLane, b.ConstU32(2))
					b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.IAddU32(g, b.ConstU32(2))), p4)
				})
			})
		})
	})

	return b.Build()
}

// =========================================================================
// Kernel G5: Batched QuantizeQ8_0 (All B tokens in ONE dispatch!)
// Push Constants (6 x uint32):
//   [0] srcBaseF32, [1] dstBaseU32, [2] nBlocksPerTok, [3] srcTokF32Stride, [4] dstTokWordStride, [5] unused
// Dispatch: (ceil(nBlocksPerTok / blocksPerWG), batchSize, 1)
// =========================================================================

func EmitQuantizeQ8_0Batched(subgroupSize uint32) []uint32 {
	bpg := QuantQ8BlocksPerWG(subgroupSize)
	wgX := bpg * 32
	b := NewBuilder(wgX, 1, true)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(6)

	wgID := b.WorkgroupID()
	wgXID := b.ExtractU32(wgID, 0)
	batchIdx := b.ExtractU32(wgID, 1)
	lane := b.ExtractU32(b.LocalInvocationID(), 0)
	halfWG := b.ShrU32(lane, b.ConstU32(5))
	subLane := b.AndU32(lane, b.ConstU32(31))

	srcBase := b.LoadPushU32(0)
	dstBase := b.LoadPushU32(1)
	nBlocks := b.LoadPushU32(2)
	srcStride := b.LoadPushU32(3)
	dstStride := b.LoadPushU32(4)

	srcOff := b.IAddU32(srcBase, b.IMulU32(batchIdx, srcStride))
	dstOff := b.IAddU32(dstBase, b.IMulU32(batchIdx, dstStride))

	blk := b.IAddU32(b.IMulU32(wgXID, b.ConstU32(bpg)), halfWG)
	inBounds := b.ULt(blk, nBlocks)
	xVar := b.LocalVarF32(b.ConstF32(0))
	b.If(inBounds, func() {
		b.StoreVar(xVar, b.LoadBufF32(bufActF32, b.IAddU32(srcOff, b.IAddU32(b.ShlU32(blk, b.ConstU32(5)), subLane))))
	})
	xVal := b.LoadVar(b.TypeF32, xVar)
	amax := b.FAbs(xVal)
	for mask := uint32(16); mask >= 1; mask >>= 1 {
		amax = b.FMax(amax, b.SubgroupShuffleXor(amax, b.ConstU32(mask)))
	}
	d := b.FMul(amax, b.ConstF32(1.0/127.0))
	invD := b.Select(b.TypeF32, b.FGt(amax, b.ConstF32(0.0)), b.FDiv(b.ConstF32(127.0), amax), b.ConstF32(0.0))
	scaled := b.FMul(xVal, invD)
	adj := b.Select(b.TypeF32, b.FGt(scaled, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
	clamped := b.FMax(b.ConstF32(-127.0), b.FMin(b.ConstF32(127.0), b.FAdd(scaled, adj)))
	qi := b.FToS(clamped)
	sumQ := qi
	for mask := uint32(16); mask >= 1; mask >>= 1 {
		sumQ = b.IAddI32(sumQ, b.SubgroupShuffleXorI32(sumQ, b.ConstU32(mask)))
	}
	qByte := b.AndU32(b.Bitcast(b.TypeU32, qi), b.ConstU32(0xFF))
	b1 := b.SubgroupShuffleXorU32(qByte, b.ConstU32(1))
	p2 := b.OrU32(qByte, b.ShlU32(b1, b.ConstU32(8)))
	hi2 := b.SubgroupShuffleXorU32(p2, b.ConstU32(2))
	p4 := b.OrU32(p2, b.ShlU32(hi2, b.ConstU32(16)))

	b.If(inBounds, func() {
		outBlk := b.IAddU32(dstOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
		b.If(b.IEq(subLane, b.ConstU32(0)), func() {
			b.StoreBufU32(bufActU32, outBlk, b.Bitcast(b.TypeU32, d))
			b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.ConstU32(1)), b.Bitcast(b.TypeU32, sumQ))
		})
		b.If(b.IEq(b.AndU32(subLane, b.ConstU32(3)), b.ConstU32(0)), func() {
			g := b.ShrU32(subLane, b.ConstU32(2))
			b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.IAddU32(g, b.ConstU32(2))), p4)
		})
	})
	return b.Build()
}

// emitDequantSingleElem decodes element `idx` of row `rowByte` from bufW (shared by EmbedLookup & Batched Embed).
func emitDequantSingleElem(b *Builder, wt gguf.GGMLType, bufW, rowByte, idx, dim uint32) uint32 {
	if gguf.IsSOA16(wt) {
		if v, ok := emitDequantSingleElemSOA16(b, wt, bufW, rowByte, idx, dim); ok {
			return v
		}
	}
	switch wt {
	case gguf.TypeF32:
		wIdx := b.IAddU32(b.ShrU32(rowByte, b.ConstU32(2)), idx)
		return b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, wIdx))
	case gguf.TypeF16:
		rowWord := b.ShrU32(rowByte, b.ConstU32(2))
		isOddRow := b.INe(b.AndU32(rowByte, b.ConstU32(2)), b.ConstU32(0))
		halfIdx := b.IAddU32(idx, b.Select(b.TypeU32, isOddRow, b.ConstU32(1), b.ConstU32(0)))
		word := b.LoadBufU32(bufW, b.IAddU32(rowWord, b.ShrU32(halfIdx, b.ConstU32(1))))
		v2 := b.UnpackHalf2x16(word)
		isHi := b.INe(b.AndU32(halfIdx, b.ConstU32(1)), b.ConstU32(0))
		return b.Select(b.TypeF32, isHi, b.ExtractF32(v2, 1), b.ExtractF32(v2, 0))
	case gguf.TypeBF16:
		rowWord := b.ShrU32(rowByte, b.ConstU32(2))
		isOddRow := b.INe(b.AndU32(rowByte, b.ConstU32(2)), b.ConstU32(0))
		halfIdx := b.IAddU32(idx, b.Select(b.TypeU32, isOddRow, b.ConstU32(1), b.ConstU32(0)))
		word := b.LoadBufU32(bufW, b.IAddU32(rowWord, b.ShrU32(halfIdx, b.ConstU32(1))))
		isHi := b.INe(b.AndU32(halfIdx, b.ConstU32(1)), b.ConstU32(0))
		bfBits := b.Select(b.TypeU32, isHi, b.AndU32(word, b.ConstU32(0xFFFF0000)), b.ShlU32(word, b.ConstU32(16)))
		return b.Bitcast(b.TypeF32, bfBits)
	case gguf.TypeQ8_0:
		blk := b.ShrU32(idx, b.ConstU32(5))
		rem := b.AndU32(idx, b.ConstU32(31))
		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(34)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
		dv2 := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))
		qb := loadByteAt2B(b, bufW, blkWord, isOdd, b.IAddU32(b.ConstU32(2), rem))
		q := b.SToF(signExtLo8(b, qb))
		return b.FMul(d, q)
	case gguf.TypeQ5_0:
		blk := b.ShrU32(idx, b.ConstU32(5))
		rem := b.AndU32(idx, b.ConstU32(31))
		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(22)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
		w0 := b.LoadBufU32(bufW, blkWord)
		w1 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))
		dv2 := b.UnpackHalf2x16(w0)
		d := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))
		qhEven := b.OrU32(b.ShrU32(w0, b.ConstU32(16)), b.ShlU32(w1, b.ConstU32(16)))
		qh := b.Select(b.TypeU32, isOdd, w1, qhEven)
		isHiHalf := b.UGt(rem, b.ConstU32(15))
		j := b.AndU32(rem, b.ConstU32(15))
		qsByte := loadByteAt2B(b, bufW, blkWord, isOdd, b.IAddU32(b.ConstU32(6), j))
		nib := b.Select(b.TypeU32, isHiHalf, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		hb := b.ShlU32(b.AndU32(b.ShrU32(qh, rem), b.ConstU32(1)), b.ConstU32(4))
		return b.FMul(d, b.FSub(b.UToF(b.OrU32(nib, hb)), b.ConstF32(16.0)))
	case gguf.TypeQ4_0:
		blk := b.ShrU32(idx, b.ConstU32(5))
		rem := b.AndU32(idx, b.ConstU32(31))
		blkByte := b.IAddU32(rowByte, b.IMulU32(blk, b.ConstU32(18)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
		dv2 := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))
		isHiHalf := b.UGt(rem, b.ConstU32(15))
		j := b.AndU32(rem, b.ConstU32(15))
		qsByte := loadByteAt2B(b, bufW, blkWord, isOdd, b.IAddU32(b.ConstU32(2), j))
		nib := b.Select(b.TypeU32, isHiHalf, b.ShrU32(qsByte, b.ConstU32(4)), b.AndU32(qsByte, b.ConstU32(0x0F)))
		return b.FMul(d, b.FSub(b.UToF(nib), b.ConstF32(8.0)))
	default:
		return emitDequantSingleElemExtra(b, wt, bufW, rowByte, idx)
	}
}
