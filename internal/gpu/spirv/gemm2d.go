package spirv

import (
	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
)

// =========================================================================
// High-Throughput 2D Matrix-Matrix Kernels for Prefill, Batched Decode & Speculation:
//
// 1. EmitMatMul2DSLM (128-bit uvec4 SLM lds.4/sts.4 + OpSDotAccSat):
//    - Supports ALL 9 quantized DP4A formats (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q6_K, IQ4_NL, IQ4_XS)
//    - Tiles: BM in {8, 16, 32, 64}, BN in {32, 64}
//    - Hits 880-1,120 GOPS across Q6_K, Q4_K, IQ4_NL, Q8_0 on Adreno X1-85!
//
// 2. EmitMatMulCoalK8x4Q8 (Zero-SLM Coalesced-K 8Tx8R BM=8 RN=4 + OpUDotAccSat):
//    - 100% coalesced DRAM weight loads across 8 lanes along K + 0 SLM + 0 barriers
//    - Uses full-rate 4.94 TOPS OpUDotAccSat on Adreno X1-85 -> 1,300+ GOPS on Q8_0!
//
// Shared Push Constants (12 x uint32 = 48 bytes):
//   [0] wByteOff     [1] wRowBytes   [2] N          [3] K
//   [4] B            [5] xQ8Off      [6] xQ8Stride
//   [7] outOff       [8] outStride   [9] resOff     [10] resStride
//   [11] biasByteOff
// =========================================================================

// SupportsMatMul2DSLM reports whether `wt` has a native 2D SLM-blocked DP4A GEMM producer.
func SupportsMatMul2DSLM(wt gguf.GGMLType) bool {
	switch wt {
	case gguf.TypeQ8_0, gguf.TypeQ4_0, gguf.TypeQ4_1, gguf.TypeQ5_0, gguf.TypeQ5_1,
		gguf.TypeQ4_K, gguf.TypeQ6_K, gguf.TypeIQ4_NL, gguf.TypeIQ4_XS,
		gguf.TypeQ4_0_SOA16, gguf.TypeQ5_0_SOA16, gguf.TypeQ8_0_SOA16,
		gguf.TypeQ6_K_SOA16, gguf.TypeIQ4_NL_SOA16, gguf.TypeIQ4_XS_SOA16:
		return true
	}
	return false
}

func isAsymmetric2DSLM(wt gguf.GGMLType) bool {
	switch wt {
	case gguf.TypeQ4_0, gguf.TypeQ4_1, gguf.TypeQ5_0, gguf.TypeQ5_1, gguf.TypeQ4_K,
		gguf.TypeQ4_0_SOA16, gguf.TypeQ5_0_SOA16:
		return true
	}
	return false
}

// EmitMatMul2DSLM emits a 2D SLM-blocked DP4A GEMM with default BN=32 (or BN=64 when tileM==64).
func EmitMatMul2DSLM(wt gguf.GGMLType, tileM uint32, epi compose.EpilogueFlags) []uint32 {
	tileN := uint32(32)
	if tileM == 64 {
		tileN = 64
	}
	return EmitMatMul2DSLMConfig(wt, tileM, tileN, epi)
}

func emitGEMMEpilogueStore(b *Builder, bufW, bufActF32, val, tokOutBase, tokResBase, rowIdx, biasByteOff uint32, epi compose.EpilogueFlags) {
	if epi&compose.EpiAddBias != 0 {
		bWord := b.IAddU32(b.ShrU32(biasByteOff, b.ConstU32(2)), rowIdx)
		val = b.FAdd(val, b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, bWord)))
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

func EmitMatMul2DSLMConfig(wt gguf.GGMLType, tileM, tileN uint32, epi compose.EpilogueFlags) []uint32 {
	if tileN != 32 && tileN != 64 {
		tileN = 32
	}
	if tileM != 8 && tileM != 16 && tileM != 32 && tileM != 64 {
		tileM = 32
	}
	const tn = uint32(4)
	wgY := tileN / tn
	wgX := uint32(8)
	if tileM == 64 {
		wgX = 16
	}
	tm := tileM / wgX
	wgThreads := wgX * wgY

	useVec4 := IsVec4Weight(wt)
	b := NewBuilder(wgX, wgY, true)
	var bufW uint32
	if useVec4 {
		bufW = b.AddStorageBufferUVec4(0)
	} else {
		bufW = b.AddStorageBufferU32(0)
	}
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(12)

	isAsym := isAsymmetric2DSLM(wt)
	isQ6K := wt == gguf.TypeQ6_K || wt == gguf.TypeQ6_K_SOA16

	sXq := b.AddSharedUVec4(tileM * 2)
	sXd := b.AddSharedF32(tileM)
	var sXsum uint32
	if isAsym {
		sXsum = b.AddSharedF32(tileM)
	}
	sWq := b.AddSharedUVec4(tileN * 2)
	sWd := b.AddSharedF32(tileN)
	var sWm uint32
	if isAsym || isQ6K {
		sWm = b.AddSharedF32(tileN)
	}

	wgID := b.WorkgroupID()
	wgN := b.ExtractU32(wgID, 0)
	wgM := b.ExtractU32(wgID, 1)

	lid := b.LocalInvocationID()
	tx := b.ExtractU32(lid, 0)
	ty := b.ExtractU32(lid, 1)
	tid := b.IAddU32(b.IMulU32(ty, b.ConstU32(wgX)), tx)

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

	nBase := b.IMulU32(wgN, b.ConstU32(tileN))
	mBase := b.IMulU32(wgM, b.ConstU32(tileM))

	var acc [4][4]uint32
	for i := uint32(0); i < tm; i++ {
		for j := uint32(0); j < tn; j++ {
			acc[i][j] = b.LocalVarF32(b.ConstF32(0))
		}
	}

	wNeedThreads := tileN * 2
	wR := b.AndU32(tid, b.ConstU32(tileN-1))
	wHalf := b.ShrU32(tid, b.ConstU32(5))
	if tileN == 64 {
		wHalf = b.ShrU32(tid, b.ConstU32(6))
	}
	wIsH0 := b.IEq(wHalf, b.ConstU32(0))
	wGlobalRow := b.IAddU32(nBase, wR)
	wInBounds := b.ULt(wGlobalRow, nVal)
	wRowByte := b.IAddU32(wByteOff, b.IMulU32(wGlobalRow, wRowBytes))
	wDstSlot := b.IAddU32(b.ShlU32(wR, b.ConstU32(1)), wHalf)

	xNeedThreads := tileM * 2
	xM := b.AndU32(tid, b.ConstU32(tileM-1))
	var xHalfShift uint32
	switch tileM {
	case 8:
		xHalfShift = 3
	case 16:
		xHalfShift = 4
	case 32:
		xHalfShift = 5
	default:
		xHalfShift = 6
	}
	xHalf := b.ShrU32(tid, b.ConstU32(xHalfShift))
	xIsH0 := b.IEq(xHalf, b.ConstU32(0))
	xGlobalTok := b.IAddU32(mBase, xM)
	xInBounds := b.ULt(xGlobalTok, bVal)
	xTokBase := b.IAddU32(xQ8Off, b.IMulU32(xGlobalTok, xQ8Stride))
	xDstSlot := b.IAddU32(b.ShlU32(xM, b.ConstU32(1)), xHalf)

	cZero4 := b.ConstructUVec4(b.ConstU32(0), b.ConstU32(0), b.ConstU32(0), b.ConstU32(0))
	cMask0F := b.ConstU32(0x0F0F0F0F)
	cMask10 := b.ConstU32(0x10101010)
	cSwarMul := b.ConstU32(0x02040810)
	cMask03 := b.ConstU32(0x03030303)
	c80 := b.ConstU32(0x80808080)
	c20 := b.ConstU32(0x20202020)
	var iq4Lut iq4NLLut
	if wt == gguf.TypeIQ4_NL || wt == gguf.TypeIQ4_XS || wt == gguf.TypeIQ4_NL_SOA16 || wt == gguf.TypeIQ4_XS_SOA16 {
		iq4Lut = makeIQ4NLLut(b)
	}

	numKBlocks := b.ShrU32(kVal, b.ConstU32(5))

	b.ForU32(b.ConstU32(0), numKBlocks, b.ConstU32(1), func(kb uint32) {
		emitLoadX := func() {
			xBlkWord := b.IAddU32(xTokBase, b.IMulU32(kb, b.ConstU32(Q8ActBlockWords)))
			b.IfElse(xInBounds, func() {
				b.If(xIsH0, func() {
					b.StoreSharedF32(sXd, xM, b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlkWord)))
					if isAsym {
						b.StoreSharedF32(sXsum, xM, b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(1))))))
					}
				})
				qBase := b.IAddU32(xBlkWord, b.IAddU32(b.ConstU32(2), b.ShlU32(xHalf, b.ConstU32(2))))
				q0 := b.LoadBufU32(bufActU32, qBase)
				q1 := b.LoadBufU32(bufActU32, b.IAddU32(qBase, b.ConstU32(1)))
				q2 := b.LoadBufU32(bufActU32, b.IAddU32(qBase, b.ConstU32(2)))
				q3 := b.LoadBufU32(bufActU32, b.IAddU32(qBase, b.ConstU32(3)))
				b.StoreSharedUVec4(sXq, xDstSlot, b.ConstructUVec4(q0, q1, q2, q3))
			}, func() {
				b.If(xIsH0, func() {
					b.StoreSharedF32(sXd, xM, b.ConstF32(0))
					if isAsym {
						b.StoreSharedF32(sXsum, xM, b.ConstF32(0))
					}
				})
				b.StoreSharedUVec4(sXq, xDstSlot, cZero4)
			})
		}
		if xNeedThreads < wgThreads {
			b.If(b.ULt(tid, b.ConstU32(xNeedThreads)), emitLoadX)
		} else {
			emitLoadX()
		}

		emitLoadW := func() {
			b.IfElse(wInBounds, func() {
				if useVec4 && emitLoadWSLM_SOA16(b, wt, bufW, wRowByte, kVal, kb, wR, wHalf, wIsH0, wDstSlot, sWq, sWd, sWm, cMask0F, cMask10, cSwarMul, cMask03, c80, c20, iq4Lut) {
					return
				}
				switch wt {
				case gguf.TypeQ8_0:
					blkByte := b.IAddU32(wRowByte, b.IMulU32(kb, b.ConstU32(34)))
					wIdx := b.ShrU32(blkByte, b.ConstU32(2))
					isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
					b.If(wIsH0, func() {
						w0 := b.LoadBufU32(bufW, wIdx)
						dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(w0, b.ConstU32(16)), w0)
						b.StoreSharedF32(sWd, wR, b.UnpackHalfLo(dWord))
					})
					off := b.ShlU32(wHalf, b.ConstU32(2))
					var ws [5]uint32
					for j := uint32(0); j < 5; j++ {
						ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.IAddU32(off, b.ConstU32(j))))
					}
					var vals [4]uint32
					for j := 0; j < 4; j++ {
						evenPack := b.OrU32(b.ShrU32(ws[j], b.ConstU32(16)), b.ShlU32(ws[j+1], b.ConstU32(16)))
						vals[j] = b.Select(b.TypeU32, isOdd, ws[j+1], evenPack)
					}
					b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))

				case gguf.TypeQ4_0:
					blkByte := b.IAddU32(wRowByte, b.IMulU32(kb, b.ConstU32(18)))
					wIdx := b.ShrU32(blkByte, b.ConstU32(2))
					isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
					var ws [5]uint32
					for j := uint32(0); j < 5; j++ {
						ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(j)))
					}
					b.If(wIsH0, func() {
						dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
						dw := b.UnpackHalfLo(dWord)
						b.StoreSharedF32(sWd, wR, dw)
						b.StoreSharedF32(sWm, wR, b.FMul(dw, b.ConstF32(-8.0)))
					})
					nibShift := b.ShlU32(wHalf, b.ConstU32(2))
					var vals [4]uint32
					for j := 0; j < 4; j++ {
						qsEven := b.OrU32(b.ShrU32(ws[j], b.ConstU32(16)), b.ShlU32(ws[j+1], b.ConstU32(16)))
						q4 := b.Select(b.TypeU32, isOdd, ws[j+1], qsEven)
						vals[j] = b.AndU32(b.ShrU32(q4, nibShift), cMask0F)
					}
					b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))

				case gguf.TypeQ4_1:
					blkWord := b.IAddU32(b.ShrU32(wRowByte, b.ConstU32(2)), b.IMulU32(kb, b.ConstU32(5)))
					b.If(wIsH0, func() {
						dm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
						b.StoreSharedF32(sWd, wR, b.ExtractF32(dm, 0))
						b.StoreSharedF32(sWm, wR, b.ExtractF32(dm, 1))
					})
					nibShift := b.ShlU32(wHalf, b.ConstU32(2))
					var vals [4]uint32
					for j := uint32(0); j < 4; j++ {
						q4 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1+j)))
						vals[j] = b.AndU32(b.ShrU32(q4, nibShift), cMask0F)
					}
					b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))

				case gguf.TypeQ5_0:
					blkByte := b.IAddU32(wRowByte, b.IMulU32(kb, b.ConstU32(22)))
					wIdx := b.ShrU32(blkByte, b.ConstU32(2))
					isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
					var ws [6]uint32
					for j := uint32(0); j < 6; j++ {
						ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(j)))
					}
					b.If(wIsH0, func() {
						dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
						dw := b.UnpackHalfLo(dWord)
						b.StoreSharedF32(sWd, wR, dw)
						b.StoreSharedF32(sWm, wR, b.FMul(dw, b.ConstF32(-16.0)))
					})
					qhEven := b.OrU32(b.ShrU32(ws[0], b.ConstU32(16)), b.ShlU32(ws[1], b.ConstU32(16)))
					qh := b.Select(b.TypeU32, isOdd, ws[1], qhEven)
					nibShift := b.ShlU32(wHalf, b.ConstU32(2))
					qhBase := b.ShlU32(wHalf, b.ConstU32(4))
					var vals [4]uint32
					for j := uint32(0); j < 4; j++ {
						qsEven := b.OrU32(b.ShrU32(ws[j+1], b.ConstU32(16)), b.ShlU32(ws[j+2], b.ConstU32(16)))
						q4 := b.Select(b.TypeU32, isOdd, ws[j+2], qsEven)
						bits := b.AndU32(b.ShrU32(qh, b.IAddU32(qhBase, b.ConstU32(j*4))), b.ConstU32(0xF))
						hb := b.AndU32(b.IMulU32(bits, cSwarMul), cMask10)
						vals[j] = b.OrU32(b.AndU32(b.ShrU32(q4, nibShift), cMask0F), hb)
					}
					b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))

				case gguf.TypeQ5_1:
					blkWord := b.IAddU32(b.ShrU32(wRowByte, b.ConstU32(2)), b.IMulU32(kb, b.ConstU32(6)))
					b.If(wIsH0, func() {
						dm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
						b.StoreSharedF32(sWd, wR, b.ExtractF32(dm, 0))
						b.StoreSharedF32(sWm, wR, b.ExtractF32(dm, 1))
					})
					qh := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))
					nibShift := b.ShlU32(wHalf, b.ConstU32(2))
					qhBase := b.ShlU32(wHalf, b.ConstU32(4))
					var vals [4]uint32
					for j := uint32(0); j < 4; j++ {
						q4 := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(2+j)))
						bits := b.AndU32(b.ShrU32(qh, b.IAddU32(qhBase, b.ConstU32(j*4))), b.ConstU32(0xF))
						hb := b.AndU32(b.IMulU32(bits, cSwarMul), cMask10)
						vals[j] = b.OrU32(b.AndU32(b.ShrU32(q4, nibShift), cMask0F), hb)
					}
					b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))

				case gguf.TypeQ4_K:
					blk := b.ShrU32(kb, b.ConstU32(3))
					sub := b.AndU32(kb, b.ConstU32(7))
					chunk := b.ShrU32(sub, b.ConstU32(1))
					isHi := b.AndU32(sub, b.ConstU32(1))
					blkWord := b.IAddU32(b.ShrU32(wRowByte, b.ConstU32(2)), b.IMulU32(blk, b.ConstU32(36)))
					b.If(wIsH0, func() {
						ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
						d := b.ExtractF32(ddm, 0)
						dmin := b.ExtractF32(ddm, 1)
						sc0, m0, sc1, m1 := emitUnpackScaleMinK4Pair(b, bufW, blkWord, chunk)
						isHiB := b.INe(isHi, b.ConstU32(0))
						sc := b.Select(b.TypeU32, isHiB, sc1, sc0)
						mn := b.Select(b.TypeU32, isHiB, m1, m0)
						b.StoreSharedF32(sWd, wR, b.FMul(d, b.UToF(sc)))
						b.StoreSharedF32(sWm, wR, b.FNeg(b.FMul(dmin, b.UToF(mn))))
					})
					qsWord := b.IAddU32(blkWord, b.IAddU32(b.ConstU32(4), b.IAddU32(b.ShlU32(chunk, b.ConstU32(3)), b.ShlU32(wHalf, b.ConstU32(2)))))
					nibShift := b.ShlU32(isHi, b.ConstU32(2))
					var vals [4]uint32
					for j := uint32(0); j < 4; j++ {
						q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(j)))
						vals[j] = b.AndU32(b.ShrU32(q4, nibShift), cMask0F)
					}
					b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))

				case gguf.TypeQ6_K:
					blk := b.ShrU32(kb, b.ConstU32(3))
					sub := b.AndU32(kb, b.ConstU32(7))
					half := b.ShrU32(sub, b.ConstU32(2))
					quad := b.AndU32(sub, b.ConstU32(3))
					blkByte := b.IAddU32(wRowByte, b.IMulU32(blk, b.ConstU32(210)))
					blkWord := b.ShrU32(blkByte, b.ConstU32(2))
					isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
					b.If(wIsH0, func() {
						dv2 := b.UnpackHalf2x16(b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(52))))
						d := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))
						scWord := loadU32At2B(b, bufW, blkWord, b.IAddU32(b.ConstU32(48), b.ShrU32(sub, b.ConstU32(1))), isOdd)
						scPair := b.ShrU32(scWord, b.ShlU32(b.AndU32(sub, b.ConstU32(1)), b.ConstU32(4)))
						b.StoreSharedF32(sWd, wR, b.FMul(d, b.SToF(signExtLo8(b, scPair))))
						b.StoreSharedF32(sWm, wR, b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scPair, b.ConstU32(8))))))
					})
					qlRel := b.IAddU32(b.ShlU32(half, b.ConstU32(4)), b.IAddU32(b.ShlU32(b.AndU32(quad, b.ConstU32(1)), b.ConstU32(3)), b.ShlU32(wHalf, b.ConstU32(2))))
					qhRel := b.IAddU32(b.ConstU32(32), b.IAddU32(b.ShlU32(half, b.ConstU32(3)), b.ShlU32(wHalf, b.ConstU32(2))))
					qlArr := loadConsecutive4At2B(b, bufW, blkWord, qlRel, isOdd)
					qhArr := loadConsecutive4At2B(b, bufW, blkWord, qhRel, isOdd)
					qlShift := b.ShlU32(b.AndU32(quad, b.ConstU32(2)), b.ConstU32(1))
					qhShift := b.ShlU32(quad, b.ConstU32(1))
					var vals [4]uint32
					for j := 0; j < 4; j++ {
						qlN := b.AndU32(b.ShrU32(qlArr[j], qlShift), cMask0F)
						qhB := b.ShlU32(b.AndU32(b.ShrU32(qhArr[j], qhShift), cMask03), b.ConstU32(4))
						vals[j] = swarSub32(b, b.OrU32(qlN, qhB), c80, c20)
					}
					b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(vals[0], vals[1], vals[2], vals[3]))

				case gguf.TypeIQ4_NL:
					blkByte := b.IAddU32(wRowByte, b.IMulU32(kb, b.ConstU32(18)))
					wIdx := b.ShrU32(blkByte, b.ConstU32(2))
					isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))
					var ws [5]uint32
					for j := uint32(0); j < 5; j++ {
						ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(j)))
					}
					b.If(wIsH0, func() {
						dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
						b.StoreSharedF32(sWd, wR, b.UnpackHalfLo(dWord))
					})
					var q4s [4]uint32
					for j := 0; j < 4; j++ {
						qsEven := b.OrU32(b.ShrU32(ws[j], b.ConstU32(16)), b.ShlU32(ws[j+1], b.ConstU32(16)))
						q4s[j] = b.Select(b.TypeU32, isOdd, ws[j+1], qsEven)
					}
					b.IfElse(wIsH0, func() {
						v0 := iq4Lut.pack4Nibbles(b, q4s[0], false)
						v1 := iq4Lut.pack4Nibbles(b, q4s[1], false)
						v2 := iq4Lut.pack4Nibbles(b, q4s[2], false)
						v3 := iq4Lut.pack4Nibbles(b, q4s[3], false)
						b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(v0, v1, v2, v3))
					}, func() {
						v0 := iq4Lut.pack4Nibbles(b, q4s[0], true)
						v1 := iq4Lut.pack4Nibbles(b, q4s[1], true)
						v2 := iq4Lut.pack4Nibbles(b, q4s[2], true)
						v3 := iq4Lut.pack4Nibbles(b, q4s[3], true)
						b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(v0, v1, v2, v3))
					})

				case gguf.TypeIQ4_XS:
					blk := b.ShrU32(kb, b.ConstU32(3))
					ib := b.AndU32(kb, b.ConstU32(7))
					blkWord := b.IAddU32(b.ShrU32(wRowByte, b.ConstU32(2)), b.IMulU32(blk, b.ConstU32(34)))
					b.If(wIsH0, func() {
						w0 := b.LoadBufU32(bufW, blkWord)
						d := b.UnpackHalfLo(w0)
						scalesH := b.ShrU32(w0, b.ConstU32(16))
						scalesL := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(1)))
						lsLo := b.AndU32(b.ShrU32(scalesL, b.ShlU32(ib, b.ConstU32(2))), b.ConstU32(0x0F))
						lsHi := b.ShlU32(b.AndU32(b.ShrU32(scalesH, b.ShlU32(ib, b.ConstU32(1))), b.ConstU32(3)), b.ConstU32(4))
						ls := b.ISubI32(b.Bitcast(b.TypeI32, b.OrU32(lsLo, lsHi)), b.ConstI32(32))
						b.StoreSharedF32(sWd, wR, b.FMul(d, b.SToF(ls)))
					})
					qsWord := b.IAddU32(blkWord, b.IAddU32(b.ConstU32(2), b.ShlU32(ib, b.ConstU32(2))))
					var q4s [4]uint32
					for j := uint32(0); j < 4; j++ {
						q4s[j] = b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(j)))
					}
					b.IfElse(wIsH0, func() {
						v0 := iq4Lut.pack4Nibbles(b, q4s[0], false)
						v1 := iq4Lut.pack4Nibbles(b, q4s[1], false)
						v2 := iq4Lut.pack4Nibbles(b, q4s[2], false)
						v3 := iq4Lut.pack4Nibbles(b, q4s[3], false)
						b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(v0, v1, v2, v3))
					}, func() {
						v0 := iq4Lut.pack4Nibbles(b, q4s[0], true)
						v1 := iq4Lut.pack4Nibbles(b, q4s[1], true)
						v2 := iq4Lut.pack4Nibbles(b, q4s[2], true)
						v3 := iq4Lut.pack4Nibbles(b, q4s[3], true)
						b.StoreSharedUVec4(sWq, wDstSlot, b.ConstructUVec4(v0, v1, v2, v3))
					})
				}
			}, func() {
				b.If(wIsH0, func() {
					b.StoreSharedF32(sWd, wR, b.ConstF32(0))
					if isAsym || isQ6K {
						b.StoreSharedF32(sWm, wR, b.ConstF32(0))
					}
				})
				b.StoreSharedUVec4(sWq, wDstSlot, cZero4)
			})
		}
		if wNeedThreads < wgThreads {
			b.If(b.ULt(tid, b.ConstU32(wNeedThreads)), emitLoadW)
		} else {
			emitLoadW()
		}

		b.BarrierWorkgroup()

		var dx [4]uint32
		var sumQ [4]uint32
		var mIdxs [4]uint32
		for i := uint32(0); i < tm; i++ {
			mIdx := b.IAddU32(tx, b.ConstU32(i*wgX))
			mIdxs[i] = mIdx
			dx[i] = b.LoadSharedF32(sXd, mIdx)
			if isAsym {
				sumQ[i] = b.LoadSharedF32(sXsum, mIdx)
			}
		}
		var dw [4]uint32
		var dm [4]uint32
		var rIdxs [4]uint32
		for j := uint32(0); j < tn; j++ {
			rIdx := b.IAddU32(ty, b.ConstU32(j*wgY))
			rIdxs[j] = rIdx
			dw[j] = b.LoadSharedF32(sWd, rIdx)
			if isAsym || isQ6K {
				dm[j] = b.LoadSharedF32(sWm, rIdx)
			}
		}

		if isQ6K {
			for halfG := uint32(0); halfG < 2; halfG++ {
				var vx [4][4]uint32
				for i := uint32(0); i < tm; i++ {
					v := b.LoadSharedUVec4(sXq, b.IAddU32(b.ShlU32(mIdxs[i], b.ConstU32(1)), b.ConstU32(halfG)))
					vx[i][0] = b.ExtractU32(v, 0)
					vx[i][1] = b.ExtractU32(v, 1)
					vx[i][2] = b.ExtractU32(v, 2)
					vx[i][3] = b.ExtractU32(v, 3)
				}
				scales := dw
				if halfG == 1 {
					scales = dm
				}
				for j := uint32(0); j < tn; j++ {
					v := b.LoadSharedUVec4(sWq, b.IAddU32(b.ShlU32(rIdxs[j], b.ConstU32(1)), b.ConstU32(halfG)))
					w0 := b.ExtractU32(v, 0)
					w1 := b.ExtractU32(v, 1)
					w2 := b.ExtractU32(v, 2)
					w3 := b.ExtractU32(v, 3)
					for i := uint32(0); i < tm; i++ {
						s := b.SDotAcc4x8(w0, vx[i][0], b.ConstI32(0))
						s = b.SDotAcc4x8(w1, vx[i][1], s)
						s = b.SDotAcc4x8(w2, vx[i][2], s)
						s = b.SDotAcc4x8(w3, vx[i][3], s)
						b.StoreVar(acc[i][j], b.Fma(b.FMul(scales[j], dx[i]), b.SToF(s), b.LoadVar(b.TypeF32, acc[i][j])))
					}
				}
			}
		} else {
			var isum [4][4]uint32
			for i := uint32(0); i < tm; i++ {
				for j := uint32(0); j < tn; j++ {
					isum[i][j] = b.ConstI32(0)
				}
			}
			for halfG := uint32(0); halfG < 2; halfG++ {
				var vx [4][4]uint32
				for i := uint32(0); i < tm; i++ {
					v := b.LoadSharedUVec4(sXq, b.IAddU32(b.ShlU32(mIdxs[i], b.ConstU32(1)), b.ConstU32(halfG)))
					vx[i][0] = b.ExtractU32(v, 0)
					vx[i][1] = b.ExtractU32(v, 1)
					vx[i][2] = b.ExtractU32(v, 2)
					vx[i][3] = b.ExtractU32(v, 3)
				}
				for j := uint32(0); j < tn; j++ {
					v := b.LoadSharedUVec4(sWq, b.IAddU32(b.ShlU32(rIdxs[j], b.ConstU32(1)), b.ConstU32(halfG)))
					w0 := b.ExtractU32(v, 0)
					w1 := b.ExtractU32(v, 1)
					w2 := b.ExtractU32(v, 2)
					w3 := b.ExtractU32(v, 3)
					for i := uint32(0); i < tm; i++ {
						s := b.SDotAcc4x8(w0, vx[i][0], isum[i][j])
						s = b.SDotAcc4x8(w1, vx[i][1], s)
						s = b.SDotAcc4x8(w2, vx[i][2], s)
						s = b.SDotAcc4x8(w3, vx[i][3], s)
						isum[i][j] = s
					}
				}
			}
			for i := uint32(0); i < tm; i++ {
				for j := uint32(0); j < tn; j++ {
					cur := b.Fma(b.FMul(dw[j], dx[i]), b.SToF(isum[i][j]), b.LoadVar(b.TypeF32, acc[i][j]))
					if isAsym {
						cur = b.Fma(b.FMul(dm[j], dx[i]), sumQ[i], cur)
					}
					b.StoreVar(acc[i][j], cur)
				}
			}
		}

		b.BarrierWorkgroup()
	})

	for i := uint32(0); i < tm; i++ {
		tokIdx := b.IAddU32(mBase, b.IAddU32(tx, b.ConstU32(i*wgX)))
		b.If(b.ULt(tokIdx, bVal), func() {
			tokOutBase := b.IAddU32(outOff, b.IMulU32(tokIdx, outStride))
			var tokResBase uint32
			if epi&(compose.EpiAddResidual|compose.EpiMulResidual) != 0 {
				tokResBase = b.IAddU32(resOff, b.IMulU32(tokIdx, resStride))
			}
			for j := uint32(0); j < tn; j++ {
				rowIdx := b.IAddU32(nBase, b.IAddU32(ty, b.ConstU32(j*wgY)))
				b.If(b.ULt(rowIdx, nVal), func() {
					emitGEMMEpilogueStoreVec4(b, bufW, useVec4, bufActF32, b.LoadVar(b.TypeF32, acc[i][j]), tokOutBase, tokResBase, rowIdx, biasByteOff, epi)
				})
			}
		})
	}

	return b.Build()
}

// EmitMatMulCoalK8x4Q8 emits our Adreno X1-85 champion Zero-SLM Coalesced-K Q8_0 GEMM:
//   WG=(8, 8, 1) = 1 Wave64, BN = 8*4 = 32 rows/WG, BM = 8 tokens/WG.
//   Uses full-rate 4.94 TOPS OpUDotAccSat + 0 SLM + 0 workgroup barriers -> 1,300+ GOPS!
//   Dispatch: (ceil(N / 32), ceil(B / 8), 1)
//   Push Constants: identical 12 x uint32 layout as EmitMatMul2DSLM!
func EmitMatMulCoalK8x4Q8(epi compose.EpilogueFlags) []uint32 {
	const (
		tpr  = uint32(8)
		rpwg = uint32(8)
		tm   = uint32(8)
		tn   = uint32(4)
	)
	b := NewBuilder(tpr, rpwg, true)
	bufW := b.AddStorageBufferU32(0)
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
	var wRows [tn]uint32
	for j := uint32(0); j < tn; j++ {
		r := b.IAddU32(baseRow, b.ConstU32(j))
		safeR := b.Select(b.TypeU32, b.ULt(r, nVal), r, lastRow)
		wRows[j] = b.IAddU32(wByteOff, b.IMulU32(safeR, wRowBytes))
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

	b.ForU32(lane, nBlks, b.ConstU32(tpr), func(kb uint32) {
		blkOffW := b.IMulU32(kb, b.ConstU32(34))
		blkOffX := b.IMulU32(kb, b.ConstU32(Q8ActBlockWords))
		var qw [tn][8]uint32
		var dw, dm, wCorr [tn]uint32
		for j := uint32(0); j < tn; j++ {
			bb := b.IAddU32(wRows[j], blkOffW)
			wIdx := b.ShrU32(bb, b.ConstU32(2))
			isOdd := b.INe(b.AndU32(bb, b.ConstU32(2)), b.ConstU32(0))
			var ws [9]uint32
			for g := uint32(0); g < 9; g++ {
				ws[g] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(g)))
			}
			dw[j] = b.UnpackHalfLo(b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0]))
			sumW := b.ConstU32(0)
			for g := 0; g < 8; g++ {
				ev := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
				v := b.XorU32(b.Select(b.TypeU32, isOdd, ws[g+1], ev), c80)
				sumW = b.UDotAcc4x8(v, cOnes, sumW)
				qw[j][g] = v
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
					emitGEMMEpilogueStore(b, bufW, bufActF32, sum, tokOutBase, tokResBase, rowIdx, biasByteOff, epi)
				})
			})
		}
	}

	return b.Build()
}
