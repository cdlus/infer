package spirv

import (
	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kvcache"
)

// WaveConfig parameterizes GPU workgroup geometry and ISA features discovered by gpuprobe.
// Changing (ThreadsPerRow, RowsPerWG, UseDP4A) synthesizes specialized SPIR-V kernels on the fly.
type WaveConfig struct {
	ThreadsPerRow  uint32 // Power of 2: 8, 16, 32, 64
	RowsPerWG      uint32 // Parallel row-lanes per workgroup (ThreadsPerRow * RowsPerWG <= MaxWGInvoc)
	RowsPerThread  uint32 // Output rows computed per thread sharing one xQ8 load (0/1 = 1, 2, or 4!)
	SubgroupSize   uint32 // Hardware subgroup/wavefront width (e.g. 64 on Adreno/AMD, 32 on NVIDIA)
	UseSubgroupOps bool   // Use OpGroupNonUniformShuffleXor / FAdd (0 shared memory barriers!)
	UseDP4A        bool   // Use SPIR-V 1.6 OpSDot PackedVectorFormat4x8Bit hardware DP4A!
}

// TileRows returns total output rows computed per workgroup (RowsPerWG * max(1, RowsPerThread)).
func (c WaveConfig) TileRows() uint32 {
	rpt := c.RowsPerThread
	if rpt < 1 {
		rpt = 1
	}
	return c.RowsPerWG * rpt
}

// Unified 2-binding GPU Arena convention shared by ALL compute kernels:
//   binding 0: bufW   (uint32[] raw GGUF weight arena — read-only)
//   binding 1: bufAct (float32[] unified activation + KV cache + RoPE arena — read/write)
//   (For DP4A kernels or byte-addressed KV cache, binding 2 aliases bufAct as uint32[] — zero extra memory!)

// =========================================================================
// Byte/Word Access Composable Primitives over raw uint32[] weight arena
// =========================================================================

// loadEvenF16 decodes an IEEE FP16 at an even byte offset inside uint32[] buffer buf using hardware UnpackHalf2x16.
func loadEvenF16(b *Builder, buf, byteOff uint32) uint32 {
	wIdx := b.ShrU32(byteOff, b.ConstU32(2))
	word := b.LoadBufU32(buf, wIdx)
	v2 := b.UnpackHalf2x16(word)
	isHi := b.INe(b.AndU32(byteOff, b.ConstU32(2)), b.ConstU32(0))
	return b.Select(b.TypeF32, isHi, b.ExtractF32(v2, 1), b.ExtractF32(v2, 0))
}

// loadU8 loads an unsigned byte at arbitrary byteOff from uint32[] buffer buf.
func loadU8(b *Builder, buf, byteOff uint32) uint32 {
	wIdx := b.ShrU32(byteOff, b.ConstU32(2))
	word := b.LoadBufU32(buf, wIdx)
	bitOff := b.ShlU32(b.AndU32(byteOff, b.ConstU32(3)), b.ConstU32(3))
	return b.AndU32(b.ShrU32(word, bitOff), b.ConstU32(0xFF))
}

// loadI8 loads a sign-extended int32 byte at arbitrary byteOff from uint32[] buffer buf.
func loadI8(b *Builder, buf, byteOff uint32) uint32 {
	u := loadU8(b, buf, byteOff)
	asI32 := b.Bitcast(b.TypeI32, u)
	return b.Select(b.TypeI32, b.UGt(u, b.ConstU32(127)), b.ISubI32(asI32, b.ConstI32(256)), asI32)
}

// emitRowReduce reduces partial float32 `val` across `threadsPerRow` consecutive lanes
// (lane in [0, threadsPerRow)) within a workgroup of size (threadsPerRow, rowsPerWG).
// Uses register-only butterfly ShuffleXor when threadsPerRow <= subgroupSize (0 SLM barriers!).
func emitRowReduce(b *Builder, val, lane, rowInWG uint32, cfg WaveConfig, shared uint32) uint32 {
	if cfg.UseSubgroupOps && cfg.ThreadsPerRow <= cfg.SubgroupSize {
		v := val
		for mask := cfg.ThreadsPerRow >> 1; mask >= 1; mask >>= 1 {
			other := b.SubgroupShuffleXor(v, b.ConstU32(mask))
			v = b.FAdd(v, other)
		}
		return v
	}
	// Shared-memory tree reduction fallback for any workgroup width / GPU without subgroup shuffle
	idx := b.IAddU32(b.IMulU32(rowInWG, b.ConstU32(cfg.ThreadsPerRow)), lane)
	b.StoreSharedF32(shared, idx, val)
	b.BarrierWorkgroup()
	for stride := cfg.ThreadsPerRow >> 1; stride >= 1; stride >>= 1 {
		b.If(b.ULt(lane, b.ConstU32(stride)), func() {
			a := b.LoadSharedF32(shared, idx)
			c := b.LoadSharedF32(shared, b.IAddU32(idx, b.ConstU32(stride)))
			b.StoreSharedF32(shared, idx, b.FAdd(a, c))
		})
		b.BarrierWorkgroup()
	}
	return b.LoadSharedF32(shared, idx)
}

// =========================================================================
// Composable Quantized Row-Dot Producers (building blocks for MatVec, QKV, SwiGLU)
// =========================================================================

// Q8ActBlockWords is the uint32 word stride of one GPU-aligned quantized activation block (32 floats):
//   word 0    : float32 dx   (amax / 127.0)
//   word 1    : int32   sumQ (sum_{i=0..31} qx[i], used by Q5_0 / Q4_0 / Q4_K DP4A zero-point/min correction)
//   words 2..9: 8 x packed int8x4 weights (32 int8 values)
const Q8ActBlockWords = 10

// SupportsDP4A reports whether weight type wt has a hardware SPIR-V 1.6 OpSDot DP4A kernel.
func SupportsDP4A(wt gguf.GGMLType) bool {
	switch wt {
	case gguf.TypeQ8_0, gguf.TypeQ5_0, gguf.TypeQ5_1, gguf.TypeQ4_0, gguf.TypeQ4_1,
		gguf.TypeQ2_K, gguf.TypeQ3_K, gguf.TypeQ4_K, gguf.TypeQ5_K, gguf.TypeQ6_K,
		gguf.TypeIQ4_NL, gguf.TypeIQ4_XS,
		gguf.TypeQ4_0_SOA16, gguf.TypeQ5_0_SOA16, gguf.TypeQ8_0_SOA16,
		gguf.TypeQ6_K_SOA16, gguf.TypeIQ4_NL_SOA16, gguf.TypeIQ4_XS_SOA16:
		return true
	default:
		return false
	}
}

// emitRowDot emits the partial dot product over blocks strided by `lane` with step `stride`
// for row `row` starting at byte offset `wBaseByte + row * rowBytes`.
// Returns the per-lane float32 partial accumulator SSA ID.
func emitRowDot(b *Builder, wt gguf.GGMLType, useDP4A bool, bufW, bufActF32, bufActU32 uint32,
	wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	switch wt {
	case gguf.TypeF32:
		return emitRowDotF32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeF16:
		return emitRowDotF16(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeBF16:
		return emitRowDotBF16(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ8_0:
		if useDP4A {
			return emitRowDotQ8_0DP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ8_0F32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ5_0:
		if useDP4A {
			return emitRowDotQ5_0DP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ5_0F32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ5_1:
		if useDP4A {
			return emitRowDotQ5_1DP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ5_1F32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ4_0:
		if useDP4A {
			return emitRowDotQ4_0DP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ4_0F32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ4_1:
		if useDP4A {
			return emitRowDotQ4_1DP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ4_1F32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ2_K:
		if useDP4A {
			return emitRowDotQ2_KDP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ2_KF32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ3_K:
		if useDP4A {
			return emitRowDotQ3_KDP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ3_KF32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ4_K:
		if useDP4A {
			return emitRowDotQ4_KDP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ4_KF32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ5_K:
		if useDP4A {
			return emitRowDotQ5_KDP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ5_KF32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ6_K:
		if useDP4A {
			return emitRowDotQ6_KDP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotQ6_KF32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeIQ4_NL:
		if useDP4A {
			return emitRowDotIQ4_NLDP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotIQ4_NLF32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeIQ4_XS:
		if useDP4A {
			return emitRowDotIQ4_XSDP4A(b, bufW, bufActU32, wRowByteOff, xOff, kVal, lane, stride)
		}
		return emitRowDotIQ4_XSF32(b, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride)
	case gguf.TypeQ4_0_SOA16, gguf.TypeQ5_0_SOA16, gguf.TypeQ8_0_SOA16,
		gguf.TypeQ6_K_SOA16, gguf.TypeIQ4_NL_SOA16, gguf.TypeIQ4_XS_SOA16:
		if useDP4A && bufActU32 != 0 {
			return emitMultiRowDotSOA16(b, wt, bufW, false, bufActU32, []uint32{wRowByteOff}, xOff, kVal, lane, stride)[0]
		}
		return b.ConstF32(0)
	default:
		return b.ConstF32(0)
	}
}

func emitRowDotF32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	b.ForU32(lane, kVal, stride, func(i uint32) {
		w := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wBaseWord, i)))
		x := b.LoadBufF32(bufActF32, b.IAddU32(xOff, i))
		b.StoreVar(acc, b.Fma(w, x, b.LoadVar(b.TypeF32, acc)))
	})
	return b.LoadVar(b.TypeF32, acc)
}

func emitRowDotF16(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nPairs := b.ShrU32(kVal, b.ConstU32(1))
	wBaseWord := b.ShrU32(wRowByteOff, b.ConstU32(2))
	b.ForU32(lane, nPairs, stride, func(p uint32) {
		packed := b.LoadBufU32(bufW, b.IAddU32(wBaseWord, p))
		v2 := b.UnpackHalf2x16(packed)
		w0 := b.ExtractF32(v2, 0)
		w1 := b.ExtractF32(v2, 1)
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

// emitRowDotQ8_0F32 decodes 34-byte GGUF Q8_0 blocks via 9 coalesced uint32 loads + SExtract + Fma.
func emitRowDotQ8_0F32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5)) // k / 32
	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(34)))
		wIdx := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

		// Load all 9 aligned uint32 words covering the 34-byte block ONCE!
		var ws [9]uint32
		for j := 0; j < 9; j++ {
			ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(uint32(j))))
		}

		// Extract fp16 scale d (even: ws[0]&0xFFFF, odd: ws[0]>>16)
		dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
		d := b.UnpackHalfLo(dWord)

		xBase := b.IAddU32(xOff, b.ShlU32(blk, b.ConstU32(5)))
		sub := b.ConstF32(0)
		for g := 0; g < 8; g++ {
			// Assemble 4 consecutive int8 weights in a uint32 without any extra memory loads!
			evenPack := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
			q4 := b.Select(b.TypeU32, isOdd, ws[g+1], evenPack)
			for c := 0; c < 4; c++ {
				qi := b.SToF(b.SExtractI32(q4, b.ConstU32(uint32(c*8)), b.ConstU32(8)))
				xi := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(uint32(g*4+c))))
				sub = b.Fma(qi, xi, sub)
			}
		}
		b.StoreVar(acc, b.Fma(d, sub, b.LoadVar(b.TypeF32, acc)))
	})
	return b.LoadVar(b.TypeF32, acc)
}

// emitRowDotQ8_0DP4A executes hardware GPU DP4A (SPIR-V 1.6 OpSDot PackedVectorFormat4x8Bit)!
// Reads raw 34-byte GGUF Q8_0 weights and GPU-quantized 36-byte aligned Q8_0 activation blocks
// (xOff is uint32 word index into bufActU32; each x block = 1 f32 scale + 8 packed uint32 words).
func emitRowDotQ8_0DP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(34)))
		wIdx := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

		var ws [9]uint32
		for j := 0; j < 9; j++ {
			ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(uint32(j))))
		}
		dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
		dw := b.UnpackHalfLo(dWord)

		// GPU-aligned Q8_0 activation block: 10 uint32 words per block (word 0 = f32 dx, word 1 = i32 sumQ, words 2..9 = int8x4[8])
		xBlkWord := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
		dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlkWord))

		isum := b.ConstI32(0)
		for g := 0; g < 8; g++ {
			evenPack := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
			qw := b.Select(b.TypeU32, isOdd, ws[g+1], evenPack)
			qx := b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(uint32(g+2))))
			// ONE hardware Adreno DP4A instruction for 4 int8 MACs!
			isum = b.IAddI32(isum, b.SDot4x8(qw, qx))
		}
		scale := b.FMul(dw, dx)
		b.StoreVar(acc, b.Fma(scale, b.SToF(isum), b.LoadVar(b.TypeF32, acc)))
	})
	return b.LoadVar(b.TypeF32, acc)
}

// emitRowDotQ5_0DP4A executes hardware DP4A (OpSDot) on 22-byte GGUF Q5_0 weights using SWAR 5-bit unpacking!
// Zero UToF, zero FSub, 8 hardware OpSDot instructions per 32 weights (~5-6x faster than F32 scalar!).
func emitRowDotQ5_0DP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	cMask0F := b.ConstU32(0x0F0F0F0F)
	cMask10 := b.ConstU32(0x10101010)
	cSwarMul := b.ConstU32(0x02040810) // Maps 4 consecutive bits [b3..b0] into bit 4 of bytes [3..0] with 0 carry!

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

		xBlkWord := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
		dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlkWord))
		sumQ := b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(1))))

		isum := b.ConstI32(0)
		for g := 0; g < 4; g++ {
			qsEven := b.OrU32(b.ShrU32(ws[g+1], b.ConstU32(16)), b.ShlU32(ws[g+2], b.ConstU32(16)))
			q4 := b.Select(b.TypeU32, isOdd, ws[g+2], qsEven)

			// Low 4 weights (positions 4g..4g+3)
			bitsLo := b.AndU32(b.ShrU32(qh, b.ConstU32(uint32(g*4))), b.ConstU32(0xF))
			hbLo := b.AndU32(b.IMulU32(bitsLo, cSwarMul), cMask10)
			qwLo := b.OrU32(b.AndU32(q4, cMask0F), hbLo)

			// High 4 weights (positions 16+4g..16+4g+3)
			bitsHi := b.AndU32(b.ShrU32(qh, b.ConstU32(uint32(16+g*4))), b.ConstU32(0xF))
			hbHi := b.AndU32(b.IMulU32(bitsHi, cSwarMul), cMask10)
			qwHi := b.OrU32(b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F), hbHi)

			qxLo := b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(uint32(2+g))))
			qxHi := b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(uint32(6+g))))
			isum = b.IAddI32(isum, b.SDot4x8(qwLo, qxLo))
			isum = b.IAddI32(isum, b.SDot4x8(qwHi, qxHi))
		}
		// Subtract 16 * sum(qx) exactly in integer domain!
		corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(16)))
		b.StoreVar(acc, b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, acc)))
	})
	return b.LoadVar(b.TypeF32, acc)
}

// emitRowDotQ4_0DP4A executes hardware DP4A (OpSDot) on 18-byte GGUF Q4_0 weights using SWAR nibble masks!
func emitRowDotQ4_0DP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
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

		xBlkWord := b.IAddU32(xWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
		dx := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlkWord))
		sumQ := b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(1))))

		isum := b.ConstI32(0)
		for g := 0; g < 4; g++ {
			qsEven := b.OrU32(b.ShrU32(ws[g], b.ConstU32(16)), b.ShlU32(ws[g+1], b.ConstU32(16)))
			q4 := b.Select(b.TypeU32, isOdd, ws[g+1], qsEven)
			qwLo := b.AndU32(q4, cMask0F)
			qwHi := b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F)
			qxLo := b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(uint32(2+g))))
			qxHi := b.LoadBufU32(bufActU32, b.IAddU32(xBlkWord, b.ConstU32(uint32(6+g))))
			isum = b.IAddI32(isum, b.SDot4x8(qwLo, qxLo))
			isum = b.IAddI32(isum, b.SDot4x8(qwHi, qxHi))
		}
		corr := b.ISubI32(isum, b.IMulI32(sumQ, b.ConstI32(8)))
		b.StoreVar(acc, b.Fma(b.FMul(dw, dx), b.SToF(corr), b.LoadVar(b.TypeF32, acc)))
	})
	return b.LoadVar(b.TypeF32, acc)
}

// emitRowDotQ5_0F32 decodes 22-byte GGUF Q5_0 blocks (2B fp16 d + 4B uint32 qh + 16B qs) via 6 coalesced uint32 loads!
func emitRowDotQ5_0F32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	c16 := b.ConstF32(16.0)
	b.ForU32(lane, nBlocks, stride, func(blk uint32) {
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(22)))
		wIdx := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

		// 22 bytes always fits inside 6 consecutive uint32 words!
		var ws [6]uint32
		for j := 0; j < 6; j++ {
			ws[j] = b.LoadBufU32(bufW, b.IAddU32(wIdx, b.ConstU32(uint32(j))))
		}

		// Even (mod 4 == 0): d=ws[0]&0xFFFF, qh=(ws[0]>>16)|(ws[1]<<16), qs[g]=(ws[g+1]>>16)|(ws[g+2]<<16)
		// Odd  (mod 4 == 2): d=ws[0]>>16,    qh=ws[1],                    qs[g]=ws[g+2]
		dWord := b.Select(b.TypeU32, isOdd, b.ShrU32(ws[0], b.ConstU32(16)), ws[0])
		d := b.UnpackHalfLo(dWord)
		qhEven := b.OrU32(b.ShrU32(ws[0], b.ConstU32(16)), b.ShlU32(ws[1], b.ConstU32(16)))
		qh := b.Select(b.TypeU32, isOdd, ws[1], qhEven)

		xBase := b.IAddU32(xOff, b.ShlU32(blk, b.ConstU32(5)))
		sub := b.ConstF32(0)
		for g := 0; g < 4; g++ {
			qsEven := b.OrU32(b.ShrU32(ws[g+1], b.ConstU32(16)), b.ShlU32(ws[g+2], b.ConstU32(16)))
			q4 := b.Select(b.TypeU32, isOdd, ws[g+2], qsEven)
			for c := 0; c < 4; c++ {
				j := uint32(g*4 + c)
				bVal := b.UExtractU32(q4, b.ConstU32(uint32(c*8)), b.ConstU32(8))
				lo := b.AndU32(bVal, b.ConstU32(0x0F))
				hi := b.ShrU32(bVal, b.ConstU32(4))

				hb0 := b.ShlU32(b.AndU32(b.ShrU32(qh, b.ConstU32(j)), b.ConstU32(1)), b.ConstU32(4))
				hb1 := b.ShlU32(b.AndU32(b.ShrU32(qh, b.ConstU32(j+16)), b.ConstU32(1)), b.ConstU32(4))

				w0 := b.FSub(b.UToF(b.OrU32(lo, hb0)), c16)
				w1 := b.FSub(b.UToF(b.OrU32(hi, hb1)), c16)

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

// emitRowDotQ4_0F32 decodes 18-byte GGUF Q4_0 blocks (2B fp16 d + 16B qs) via 5 coalesced uint32 loads!
func emitRowDotQ4_0F32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	nBlocks := b.ShrU32(kVal, b.ConstU32(5))
	c8 := b.ConstF32(8.0)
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
				bVal := b.UExtractU32(q4, b.ConstU32(uint32(c*8)), b.ConstU32(8))
				w0 := b.FSub(b.UToF(b.AndU32(bVal, b.ConstU32(0x0F))), c8)
				w1 := b.FSub(b.UToF(b.ShrU32(bVal, b.ConstU32(4))), c8)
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

// emitRowDotQ4_KF32 decodes 144-byte GGUF Q4_K super-blocks (256 weights = 4 chunks x 64 weights).
// Parallelizes at chunk granularity (4 chunks per super-block) so 24 chunks for K=1536 keep all GPU lanes busy!
func emitRowDotQ4_KF32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalChunks := b.ShrU32(kVal, b.ConstU32(6)) // k / 64 (4 chunks per 256-elem block)

	b.ForU32(lane, totalChunks, stride, func(chIdx uint32) {
		blk := b.ShrU32(chIdx, b.ConstU32(2))
		chunk := b.AndU32(chIdx, b.ConstU32(3))
		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(144)))
		// 144 is divisible by 4 -> blkWord is ALWAYS 4-byte aligned!
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))

		// Word 0 holds [fp16 d (lo16), fp16 dmin (hi16)]
		ddm := b.UnpackHalf2x16(b.LoadBufU32(bufW, blkWord))
		d := b.ExtractF32(ddm, 0)
		dmin := b.ExtractF32(ddm, 1)

		// Branchless 3-word scale/min unpack for j0 = 2*chunk and j1 = 2*chunk + 1!
		sc0, m0, sc1, m1 := emitUnpackScaleMinK4Pair(b, bufW, blkWord, chunk)

		d1 := b.FMul(d, b.UToF(sc0))
		min1 := b.FMul(dmin, b.UToF(m0))
		d2 := b.FMul(d, b.UToF(sc1))
		min2 := b.FMul(dmin, b.UToF(m1))

		// Chunk's 32 bytes of qs = 8 aligned uint32 words starting at blkWord + 4 + chunk*8
		qsWord := b.IAddU32(b.IAddU32(blkWord, b.ConstU32(4)), b.ShlU32(chunk, b.ConstU32(3)))
		xBase := b.IAddU32(xOff, b.ShlU32(chIdx, b.ConstU32(6)))

		s0 := b.ConstF32(0)
		s1 := b.ConstF32(0)
		sumX0 := b.ConstF32(0)
		sumX1 := b.ConstF32(0)
		for g := 0; g < 8; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(uint32(g))))
			for c := 0; c < 4; c++ {
				l := uint32(g*4 + c)
				bv := b.UExtractU32(q4, b.ConstU32(uint32(c*8)), b.ConstU32(8))
				ql := b.UToF(b.AndU32(bv, b.ConstU32(0x0F)))
				qh := b.UToF(b.ShrU32(bv, b.ConstU32(4)))
				x0 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(l)))
				x1 := b.LoadBufF32(bufActF32, b.IAddU32(xBase, b.ConstU32(l+32)))
				s0 = b.Fma(ql, x0, s0)
				sumX0 = b.FAdd(sumX0, x0)
				s1 = b.Fma(qh, x1, s1)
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

// emitRowDotQ4_KDP4A executes hardware DP4A (OpSDot) on 144-byte GGUF Q4_K super-blocks!
// Each 64-weight chunk processes 8 qs words via 16 hardware OpSDot instructions (zero UToF/FSub!).
func emitRowDotQ4_KDP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalChunks := b.ShrU32(kVal, b.ConstU32(6)) // k / 64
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
		xBlk0 := b.IAddU32(xWordOff, b.IMulU32(b.ShlU32(chIdx, b.ConstU32(1)), b.ConstU32(Q8ActBlockWords)))
		xBlk1 := b.IAddU32(xBlk0, b.ConstU32(Q8ActBlockWords))

		dx0 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk0))
		sumQ0 := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk0, b.ConstU32(1)))))
		dx1 := b.Bitcast(b.TypeF32, b.LoadBufU32(bufActU32, xBlk1))
		sumQ1 := b.SToF(b.Bitcast(b.TypeI32, b.LoadBufU32(bufActU32, b.IAddU32(xBlk1, b.ConstU32(1)))))

		isum0 := b.ConstI32(0)
		isum1 := b.ConstI32(0)
		for g := 0; g < 8; g++ {
			q4 := b.LoadBufU32(bufW, b.IAddU32(qsWord, b.ConstU32(uint32(g))))
			lo4 := b.AndU32(q4, cMask0F)
			hi4 := b.AndU32(b.ShrU32(q4, b.ConstU32(4)), cMask0F)
			qx0 := b.LoadBufU32(bufActU32, b.IAddU32(xBlk0, b.ConstU32(uint32(2+g))))
			qx1 := b.LoadBufU32(bufActU32, b.IAddU32(xBlk1, b.ConstU32(uint32(2+g))))
			isum0 = b.IAddI32(isum0, b.SDot4x8(lo4, qx0))
			isum1 = b.IAddI32(isum1, b.SDot4x8(hi4, qx1))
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

func emitUnpackScaleMinK4(b *Builder, bufW, scBase, j uint32) (sc, m uint32) {
	scVar := b.LocalVarU32(b.ConstU32(0))
	mVar := b.LocalVarU32(b.ConstU32(0))
	b.IfElse(b.ULt(j, b.ConstU32(4)), func() {
		b.StoreVar(scVar, b.AndU32(loadU8(b, bufW, b.IAddU32(scBase, j)), b.ConstU32(63)))
		b.StoreVar(mVar, b.AndU32(loadU8(b, bufW, b.IAddU32(scBase, b.IAddU32(j, b.ConstU32(4)))), b.ConstU32(63)))
	}, func() {
		jp4 := loadU8(b, bufW, b.IAddU32(scBase, b.IAddU32(j, b.ConstU32(4))))
		jm4 := loadU8(b, bufW, b.IAddU32(scBase, b.ISubU32(j, b.ConstU32(4))))
		jj := loadU8(b, bufW, b.IAddU32(scBase, j))
		b.StoreVar(scVar, b.OrU32(b.AndU32(jp4, b.ConstU32(0x0F)), b.ShlU32(b.ShrU32(jm4, b.ConstU32(6)), b.ConstU32(4))))
		b.StoreVar(mVar, b.OrU32(b.ShrU32(jp4, b.ConstU32(4)), b.ShlU32(b.ShrU32(jj, b.ConstU32(6)), b.ConstU32(4))))
	})
	return b.LoadVar(b.TypeU32, scVar), b.LoadVar(b.TypeU32, mVar)
}

// loadU32At2B loads 4 consecutive bytes at (blkWord*4 + (isOdd?2:0) + relWord*4) using pure word-aligned loads.
// Avoids byte-address `(base+const)>>2` SSBO folding quirks on mobile GPU compilers while loading 4 bytes at once.
func loadU32At2B(b *Builder, buf, blkWord, relWord, isOdd uint32) uint32 {
	idx := b.IAddU32(blkWord, relWord)
	w0 := b.LoadBufU32(buf, idx)
	w1 := b.LoadBufU32(buf, b.IAddU32(idx, b.ConstU32(1)))
	oddPack := b.OrU32(b.ShrU32(w0, b.ConstU32(16)), b.ShlU32(w1, b.ConstU32(16)))
	return b.Select(b.TypeU32, isOdd, oddPack, w0)
}

// signExtLo8 sign-extends bits [0..7] of uint32 u into int32 [-128..127].
func signExtLo8(b *Builder, u uint32) uint32 {
	b8 := b.AndU32(u, b.ConstU32(0xFF))
	asI32 := b.Bitcast(b.TypeI32, b8)
	return b.Select(b.TypeI32, b.UGt(b8, b.ConstU32(127)), b.ISubI32(asI32, b.ConstI32(256)), asI32)
}

// emitRowDotQ6_KF32 decodes 210-byte GGUF Q6_K super-blocks (256 weights) using 4-byte coalesced word loads.
// Parallelizes at 64-element sub-pass granularity (4 passes per 256-elem block: half=0..1, is=0..1).
func emitRowDotQ6_KF32(b *Builder, bufW, bufActF32, wRowByteOff, xOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalPasses := b.ShrU32(kVal, b.ConstU32(6)) // k / 64
	c32 := b.ConstF32(32.0)

	b.ForU32(lane, totalPasses, stride, func(passIdx uint32) {
		blk := b.ShrU32(passIdx, b.ConstU32(2))
		half := b.AndU32(b.ShrU32(passIdx, b.ConstU32(1)), b.ConstU32(1))
		is := b.AndU32(passIdx, b.ConstU32(1))

		blkByte := b.IAddU32(wRowByteOff, b.IMulU32(blk, b.ConstU32(210)))
		blkWord := b.ShrU32(blkByte, b.ConstU32(2))
		isOdd := b.INe(b.AndU32(blkByte, b.ConstU32(2)), b.ConstU32(0))

		// FP16 d sits at blkByte+208 = word offset +52 (lo16 if even, hi16 if odd)
		dWord := b.LoadBufU32(bufW, b.IAddU32(blkWord, b.ConstU32(52)))
		dv2 := b.UnpackHalf2x16(dWord)
		d := b.Select(b.TypeF32, isOdd, b.ExtractF32(dv2, 1), b.ExtractF32(dv2, 0))

		// Scales sit at blkByte+192 = word offset +48 (8 bytes per half = 2 words)
		scRel := b.IAddU32(b.ConstU32(48), b.ShlU32(half, b.ConstU32(1)))
		scW0 := loadU32At2B(b, bufW, blkWord, scRel, isOdd)
		scW1 := loadU32At2B(b, bufW, blkWord, b.IAddU32(scRel, b.ConstU32(1)), isOdd)
		isShift := b.ShlU32(is, b.ConstU32(3)) // 0 or 8
		scW0s := b.ShrU32(scW0, isShift)
		scW1s := b.ShrU32(scW1, isShift)

		sc0 := b.FMul(d, b.SToF(signExtLo8(b, scW0s)))
		sc2 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW0s, b.ConstU32(16)))))
		sc4 := b.FMul(d, b.SToF(signExtLo8(b, scW1s)))
		sc6 := b.FMul(d, b.SToF(signExtLo8(b, b.ShrU32(scW1s, b.ConstU32(16)))))

		qlRelBase := b.IAddU32(b.ShlU32(half, b.ConstU32(4)), b.ShlU32(is, b.ConstU32(2)))
		qhRelBase := b.IAddU32(b.ConstU32(32), b.IAddU32(b.ShlU32(half, b.ConstU32(3)), b.ShlU32(is, b.ConstU32(2))))
		xBase := b.IAddU32(xOff, b.IAddU32(b.ShlU32(blk, b.ConstU32(8)), b.IAddU32(b.IMulU32(half, b.ConstU32(128)), b.ShlU32(is, b.ConstU32(4)))))

		s0Var := b.LocalVarF32(b.ConstF32(0))
		s2Var := b.LocalVarF32(b.ConstF32(0))
		s4Var := b.LocalVarF32(b.ConstF32(0))
		s6Var := b.LocalVarF32(b.ConstF32(0))

		// 4 word-groups x 4 bytes = 16 elements per pass (4x fewer memory loads!)
		b.ForU32(b.ConstU32(0), b.ConstU32(4), b.ConstU32(1), func(g uint32) {
			ql0W := loadU32At2B(b, bufW, blkWord, b.IAddU32(qlRelBase, g), isOdd)
			ql32W := loadU32At2B(b, bufW, blkWord, b.IAddU32(b.IAddU32(qlRelBase, b.ConstU32(8)), g), isOdd)
			qhW := loadU32At2B(b, bufW, blkWord, b.IAddU32(qhRelBase, g), isOdd)
			xG := b.IAddU32(xBase, b.ShlU32(g, b.ConstU32(2)))

			s0 := b.LoadVar(b.TypeF32, s0Var)
			s2 := b.LoadVar(b.TypeF32, s2Var)
			s4 := b.LoadVar(b.TypeF32, s4Var)
			s6 := b.LoadVar(b.TypeF32, s6Var)
			for c := uint32(0); c < 4; c++ {
				sh := b.ConstU32(c * 8)
				ql0 := b.AndU32(b.ShrU32(ql0W, sh), b.ConstU32(0xFF))
				ql32 := b.AndU32(b.ShrU32(ql32W, sh), b.ConstU32(0xFF))
				qh := b.AndU32(b.ShrU32(qhW, sh), b.ConstU32(0xFF))

				q1 := b.FSub(b.UToF(b.OrU32(b.AndU32(ql0, b.ConstU32(0x0F)), b.ShlU32(b.AndU32(qh, b.ConstU32(3)), b.ConstU32(4)))), c32)
				q2 := b.FSub(b.UToF(b.OrU32(b.AndU32(ql32, b.ConstU32(0x0F)), b.ShlU32(b.AndU32(b.ShrU32(qh, b.ConstU32(2)), b.ConstU32(3)), b.ConstU32(4)))), c32)
				q3 := b.FSub(b.UToF(b.OrU32(b.ShrU32(ql0, b.ConstU32(4)), b.ShlU32(b.AndU32(b.ShrU32(qh, b.ConstU32(4)), b.ConstU32(3)), b.ConstU32(4)))), c32)
				q4 := b.FSub(b.UToF(b.OrU32(b.ShrU32(ql32, b.ConstU32(4)), b.ShlU32(b.ShrU32(qh, b.ConstU32(6)), b.ConstU32(4)))), c32)

				x0 := b.LoadBufF32(bufActF32, b.IAddU32(xG, b.ConstU32(c)))
				x1 := b.LoadBufF32(bufActF32, b.IAddU32(xG, b.ConstU32(c+32)))
				x2 := b.LoadBufF32(bufActF32, b.IAddU32(xG, b.ConstU32(c+64)))
				x3 := b.LoadBufF32(bufActF32, b.IAddU32(xG, b.ConstU32(c+96)))

				s0 = b.Fma(q1, x0, s0)
				s2 = b.Fma(q2, x1, s2)
				s4 = b.Fma(q3, x2, s4)
				s6 = b.Fma(q4, x3, s6)
			}
			b.StoreVar(s0Var, s0)
			b.StoreVar(s2Var, s2)
			b.StoreVar(s4Var, s4)
			b.StoreVar(s6Var, s6)
		})
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(sc0, b.LoadVar(b.TypeF32, s0Var), cur)
		cur = b.Fma(sc2, b.LoadVar(b.TypeF32, s2Var), cur)
		cur = b.Fma(sc4, b.LoadVar(b.TypeF32, s4Var), cur)
		cur = b.Fma(sc6, b.LoadVar(b.TypeF32, s6Var), cur)
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

// emitRowDotQ6_KDP4A executes hardware DP4A (OpSDot) on 210-byte GGUF Q6_K super-blocks!
// Uses 5-word coalesced loads + SWAR -32 signed int8 conversion (16 OpSDots instead of 32!).
func emitRowDotQ6_KDP4A(b *Builder, bufW, bufActU32, wRowByteOff, xWordOff, kVal, lane, stride uint32) uint32 {
	acc := b.LocalVarF32(b.ConstF32(0))
	totalPasses := b.ShrU32(kVal, b.ConstU32(6)) // k / 64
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

		i0, i2, i4, i6 := b.ConstI32(0), b.ConstI32(0), b.ConstI32(0), b.ConstI32(0)
		for g := 0; g < 4; g++ {
			ql0W, ql32W, qhW := ql0Arr[g], ql32Arr[g], qhArr[g]
			q1 := swarSub32(b, b.OrU32(b.AndU32(ql0W, cMask0F), b.ShlU32(b.AndU32(qhW, cMask03), b.ConstU32(4))), c80, c20)
			q2 := swarSub32(b, b.OrU32(b.AndU32(ql32W, cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(2)), cMask03), b.ConstU32(4))), c80, c20)
			q3 := swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql0W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(4)), cMask03), b.ConstU32(4))), c80, c20)
			q4 := swarSub32(b, b.OrU32(b.AndU32(b.ShrU32(ql32W, b.ConstU32(4)), cMask0F), b.ShlU32(b.AndU32(b.ShrU32(qhW, b.ConstU32(6)), cMask03), b.ConstU32(4))), c80, c20)

			qwOff := b.IAddU32(qStart, b.ConstU32(uint32(g)))
			qx0 := b.LoadBufU32(bufActU32, b.IAddU32(xB0, qwOff))
			qx1 := b.LoadBufU32(bufActU32, b.IAddU32(xB1, qwOff))
			qx2 := b.LoadBufU32(bufActU32, b.IAddU32(xB2, qwOff))
			qx3 := b.LoadBufU32(bufActU32, b.IAddU32(xB3, qwOff))

			i0 = b.IAddI32(i0, b.SDot4x8(q1, qx0))
			i2 = b.IAddI32(i2, b.SDot4x8(q2, qx1))
			i4 = b.IAddI32(i4, b.SDot4x8(q3, qx2))
			i6 = b.IAddI32(i6, b.SDot4x8(q4, qx3))
		}
		cur := b.LoadVar(b.TypeF32, acc)
		cur = b.Fma(b.FMul(sc0, dx0), b.SToF(i0), cur)
		cur = b.Fma(b.FMul(sc2, dx1), b.SToF(i2), cur)
		cur = b.Fma(b.FMul(sc4, dx2), b.SToF(i4), cur)
		cur = b.Fma(b.FMul(sc6, dx3), b.SToF(i6), cur)
		b.StoreVar(acc, cur)
	})
	return b.LoadVar(b.TypeF32, acc)
}

// =========================================================================
// Kernel 1: Composed GPU MatVec + Vertical Epilogues (Bias / Residual / SiLU)
// Push Constants (8 x uint32 = 32 bytes):
//   [0] wByteOff   (byte offset of matrix in bufW)
//   [1] wRowBytes  (byte stride per row)
//   [2] N          (output rows)
//   [3] K          (input cols)
//   [4] xOff       (float32 index in bufAct, OR uint32 word index when DP4A!)
//   [5] outOff     (float32 index in bufAct)
//   [6] resOff     (float32 index in bufAct for EpiAddResidual)
//   [7] biasByteOff (byte offset in bufW for EpiAddBias)
// Dispatch: (ceil(N / RowsPerWG), 1, 1)
// =========================================================================

func EmitMatVec(wt gguf.GGMLType, cfg WaveConfig, epi compose.EpilogueFlags) []uint32 {
	useDP4A := cfg.UseDP4A && SupportsDP4A(wt)
	useVec4 := useDP4A && IsVec4Weight(wt)
	rpt := cfg.RowsPerThread
	if rpt < 1 {
		rpt = 1
	}
	if !useDP4A {
		rpt = 1
	}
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
	b.AddPushConstantsU32(8)

	var shared uint32
	if !cfg.UseSubgroupOps || cfg.ThreadsPerRow > cfg.SubgroupSize {
		shared = b.AddSharedF32(cfg.ThreadsPerRow * cfg.RowsPerWG)
	}
	var sIQ4 uint32
	if useDP4A && needsIQ4Shared(wt) {
		sIQ4 = b.AddSharedU32(256)
		emitInitIQ4LUTShared(b, sIQ4, cfg.ThreadsPerRow*cfg.RowsPerWG)
	}

	wgID := b.ExtractU32(b.WorkgroupID(), 0)
	lid := b.LocalInvocationID()
	lane := b.ExtractU32(lid, 0)
	rowInWG := b.ExtractU32(lid, 1)

	wByteOff := b.LoadPushU32(0)
	wRowBytes := b.LoadPushU32(1)
	nVal := b.LoadPushU32(2)
	kVal := b.LoadPushU32(3)
	xOff := b.LoadPushU32(4)
	outOff := b.LoadPushU32(5)
	resOff := b.LoadPushU32(6)
	biasByteOff := b.LoadPushU32(7)

	emitEpilogueStore := func(rIdx, sum uint32) {
		b.If(b.IEq(lane, b.ConstU32(0)), func() {
			b.If(b.ULt(rIdx, nVal), func() {
				val := sum
				if epi&compose.EpiAddBias != 0 {
					bWord := b.IAddU32(b.ShrU32(biasByteOff, b.ConstU32(2)), rIdx)
					val = b.FAdd(val, b.Bitcast(b.TypeF32, loadWU32(b, bufW, useVec4, bWord)))
				}
				if epi&compose.EpiSiLU != 0 {
					neg := b.FNeg(val)
					val = b.FDiv(val, b.FAdd(b.ConstF32(1.0), b.Exp(neg)))
				}
				if epi&compose.EpiAddResidual != 0 {
					res := b.LoadBufF32(bufActF32, b.IAddU32(resOff, rIdx))
					val = b.FAdd(val, res)
				}
				b.StoreBufF32(bufActF32, b.IAddU32(outOff, rIdx), val)
			})
		})
	}

	if useDP4A && (useVec4 || rpt > 1 || sIQ4 != 0) {
		// Multi-row x-register-reuse DP4A path (and native 128-bit uvec4 SOA16/Q4_K path)!
		// Each thread computes `rpt` consecutive rows sharing ONE xQ8 register load per block!
		tileRows := cfg.RowsPerWG * rpt
		baseRow := b.IAddU32(b.IMulU32(wgID, b.ConstU32(tileRows)), b.IMulU32(rowInWG, b.ConstU32(rpt)))
		rowIdxs := make([]uint32, rpt)
		wRowOffs := make([]uint32, rpt)
		for r := uint32(0); r < rpt; r++ {
			ri := b.IAddU32(baseRow, b.ConstU32(r))
			rowIdxs[r] = ri
			safeR := b.Select(b.TypeU32, b.ULt(ri, nVal), ri, baseRow)
			wRowOffs[r] = b.IAddU32(wByteOff, b.IMulU32(safeR, wRowBytes))
		}
		partials := make([]uint32, rpt)
		for r := uint32(0); r < rpt; r++ {
			partials[r] = b.LocalVarF32(b.ConstF32(0))
		}
		b.If(b.ULt(baseRow, nVal), func() {
			var vals []uint32
			if useVec4 {
				vals = emitMultiRowDotSOA16(b, wt, bufW, true, bufActU32, wRowOffs, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow))
			} else {
				vals = emitMultiRowDotDP4A(b, wt, bufW, bufActU32, wRowOffs, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow), sIQ4)
			}
			for r := uint32(0); r < rpt; r++ {
				b.StoreVar(partials[r], vals[r])
			}
		})
		for r := uint32(0); r < rpt; r++ {
			sum := emitRowReduce(b, b.LoadVar(b.TypeF32, partials[r]), lane, rowInWG, cfg, shared)
			emitEpilogueStore(rowIdxs[r], sum)
		}
		return b.Build()
	}

	row := b.IAddU32(b.IMulU32(wgID, b.ConstU32(cfg.RowsPerWG)), rowInWG)
	// Guard row < N: inactive lanes contribute 0.0 so subgroup ops stay uniform across the wave!
	partial := b.LocalVarF32(b.ConstF32(0))
	b.If(b.ULt(row, nVal), func() {
		wRow := b.IAddU32(wByteOff, b.IMulU32(row, wRowBytes))
		v := emitRowDot(b, wt, useDP4A, bufW, bufActF32, bufActU32, wRow, xOff, kVal, lane, b.ConstU32(cfg.ThreadsPerRow))
		b.StoreVar(partial, v)
	})

	sum := emitRowReduce(b, b.LoadVar(b.TypeF32, partial), lane, rowInWG, cfg, shared)
	emitEpilogueStore(row, sum)

	return b.Build()
}

// =========================================================================
// Kernel 2: Horizontal + Vertical Composed Fused Gate + Up + SwiGLU!
// Computes out[row] = silu(dot(W_gate[row], x)) * dot(W_up[row], x) in ONE dispatch!
// Push Constants (8 x uint32 = 32 bytes):
//   [0] wGateByteOff, [1] wUpByteOff, [2] wGateRowBytes, [3] wUpRowBytes,
//   [4] N (hiddenDim), [5] K (dim), [6] xOff, [7] outOff
// Dispatch: (ceil(N / RowsPerWG), 1, 1)
// =========================================================================

func EmitFusedGateUpSwiGLU(gateType, upType gguf.GGMLType, cfg WaveConfig) []uint32 {
	return EmitFusedGateUpAct(gateType, upType, ActSiLU, cfg)
}

// EmitFusedGateUpSwiGLUQuant triple-composes Gate + Up + SwiGLU + Q8_0 activation quantization!
// Uses 256 threads = (ThreadsPerRow=8, RowsPerWG=32) so EVERY workgroup produces exactly 32 consecutive
// SwiGLU outputs (= 1 exact Q8_0 activation block) and writes quantized xQ8 directly without a global barrier!
// Push Constants (8 x uint32):
//   [0] wGateByteOff, [1] wUpByteOff, [2] gRB, [3] uRB, [4] N (hiddenDim, mult of 32), [5] K, [6] xOff, [7] outQ8WordOff
// Dispatch: (N / 32, 1, 1)
func EmitFusedGateUpSwiGLUQuant(gateType, upType gguf.GGMLType, cfg WaveConfig) []uint32 {
	return EmitFusedGateUpActQuant(gateType, upType, ActSiLU, cfg)
}

// =========================================================================
// Kernel 3: Horizontal Shared-Input Q + K + V Fusion (supports heterogeneous quant mixes!)
// Push Constants (14 x uint32 = 56 bytes):
//   [0] wQOff, [1] wKOff, [2] wVOff,
//   [3] qRB,   [4] kRB,   [5] vRB,
//   [6] nQ,    [7] nK,    [8] nV,  [9] K,
//   [10] xOff, [11] outQOff, [12] outKOff, [13] outVOff
// Dispatch: (ceil((nQ + nK + nV) / RowsPerWG), 1, 1)
// =========================================================================

func EmitHorizontalQKV(qType, kType, vType gguf.GGMLType, cfg WaveConfig) []uint32 {
	useDP4A := cfg.UseDP4A && SupportsDP4A(qType) && SupportsDP4A(kType) && SupportsDP4A(vType)
	useVec4 := useDP4A && allVec4Weights(qType, kType, vType)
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
	b.AddPushConstantsU32(14)

	var shared uint32
	if !cfg.UseSubgroupOps || cfg.ThreadsPerRow > cfg.SubgroupSize {
		shared = b.AddSharedF32(cfg.ThreadsPerRow * cfg.RowsPerWG)
	}
	var sIQ4 uint32
	if useDP4A && (needsIQ4Shared(qType) || needsIQ4Shared(kType) || needsIQ4Shared(vType)) {
		sIQ4 = b.AddSharedU32(256)
		emitInitIQ4LUTShared(b, sIQ4, cfg.ThreadsPerRow*cfg.RowsPerWG)
	}

	wgID := b.ExtractU32(b.WorkgroupID(), 0)
	lid := b.LocalInvocationID()
	lane := b.ExtractU32(lid, 0)
	rowInWG := b.ExtractU32(lid, 1)
	gRow := b.IAddU32(b.IMulU32(wgID, b.ConstU32(cfg.RowsPerWG)), rowInWG)

	wQOff := b.LoadPushU32(0)
	wKOff := b.LoadPushU32(1)
	wVOff := b.LoadPushU32(2)
	qRB := b.LoadPushU32(3)
	kRB := b.LoadPushU32(4)
	vRB := b.LoadPushU32(5)
	nQ := b.LoadPushU32(6)
	nK := b.LoadPushU32(7)
	nV := b.LoadPushU32(8)
	kVal := b.LoadPushU32(9)
	xOff := b.LoadPushU32(10)
	outQOff := b.LoadPushU32(11)
	outKOff := b.LoadPushU32(12)
	outVOff := b.LoadPushU32(13)

	nQK := b.IAddU32(nQ, nK)
	totalN := b.IAddU32(nQK, nV)
	stride := b.ConstU32(cfg.ThreadsPerRow)

	part := b.LocalVarF32(b.ConstF32(0))
	dstIdx := b.LocalVarU32(b.ConstU32(0))

	emitQKVRowDot := func(wt gguf.GGMLType, wRow uint32) uint32 {
		if useVec4 {
			return emitMultiRowDotSOA16(b, wt, bufW, true, bufActU32, []uint32{wRow}, xOff, kVal, lane, stride)[0]
		}
		if useDP4A && sIQ4 != 0 && needsIQ4Shared(wt) {
			return emitMultiRowDotDP4A(b, wt, bufW, bufActU32, []uint32{wRow}, xOff, kVal, lane, stride, sIQ4)[0]
		}
		return emitRowDot(b, wt, useDP4A, bufW, bufActF32, bufActU32, wRow, xOff, kVal, lane, stride)
	}

	b.IfElse(b.ULt(gRow, nQ), func() {
		wRow := b.IAddU32(wQOff, b.IMulU32(gRow, qRB))
		b.StoreVar(part, emitQKVRowDot(qType, wRow))
		b.StoreVar(dstIdx, b.IAddU32(outQOff, gRow))
	}, func() {
		b.IfElse(b.ULt(gRow, nQK), func() {
			r := b.ISubU32(gRow, nQ)
			wRow := b.IAddU32(wKOff, b.IMulU32(r, kRB))
			b.StoreVar(part, emitQKVRowDot(kType, wRow))
			b.StoreVar(dstIdx, b.IAddU32(outKOff, r))
		}, func() {
			b.If(b.ULt(gRow, totalN), func() {
				r := b.ISubU32(gRow, nQK)
				wRow := b.IAddU32(wVOff, b.IMulU32(r, vRB))
				b.StoreVar(part, emitQKVRowDot(vType, wRow))
				b.StoreVar(dstIdx, b.IAddU32(outVOff, r))
			})
		})
	})

	sum := emitRowReduce(b, b.LoadVar(b.TypeF32, part), lane, rowInWG, cfg, shared)
	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		b.If(b.ULt(gRow, totalN), func() {
			b.StoreBufF32(bufActF32, b.LoadVar(b.TypeU32, dstIdx), sum)
		})
	})

	return b.Build()
}

// =========================================================================
// Kernel 4: GPU QuantizeQ8_0 (feeds DP4A OpSDot for Q8_0, Q5_0, Q4_0, Q4_K, Q6_K!)
// Writes Q8ActBlockWords (10) aligned uint32 words per 32-element block:
//   word 0 = f32(amax / 127.0), word 1 = i32(sumQ), words 2..9 = 8 x packed int8x4
// Uses zero-SLM-barrier Wave64/Wave32 subgroup butterfly shuffles when subgroupSize >= 32!
// Push Constants (4 x uint32): [0] srcF32Off, [1] dstU32Off, [2] nBlocks, [3] unused
// Dispatch: (ceil(nBlocks / blocksPerWG), 1, 1) where blocksPerWG = 2 if subgroupSize >= 64 else 1!
// =========================================================================

// QuantQ8BlocksPerWG returns how many 32-element blocks one QuantizeQ8_0 workgroup processes.
func QuantQ8BlocksPerWG(subgroupSize uint32) uint32 {
	if subgroupSize >= 64 {
		return 2
	}
	return 1
}

// emitQuantBlockSubgroup quantizes 32 floats held across 32 consecutive lanes (`subLane` in [0..31])
// into 10 aligned uint32 words at bufActU32[outBlk..outBlk+9] with ZERO shared memory & ZERO barriers!
func emitQuantBlockSubgroup(b *Builder, bufActU32, xVal, subLane, outBlk uint32) {
	// 5-step subgroup max across 32 lanes (masks 16,8,4,2,1 stay strictly inside each 32-lane half of Wave64!)
	amax := b.FAbs(xVal)
	for mask := uint32(16); mask >= 1; mask >>= 1 {
		amax = b.FMax(amax, b.SubgroupShuffleXor(amax, b.ConstU32(mask)))
	}

	d := b.FMul(amax, b.ConstF32(1.0/127.0))
	isNonZero := b.FGt(amax, b.ConstF32(0.0))
	invD := b.Select(b.TypeF32, isNonZero, b.FDiv(b.ConstF32(127.0), amax), b.ConstF32(0.0))

	scaled := b.FMul(xVal, invD)
	adj := b.Select(b.TypeF32, b.FGt(scaled, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
	clamped := b.FMax(b.ConstF32(-127.0), b.FMin(b.ConstF32(127.0), b.FAdd(scaled, adj)))
	qi := b.FToS(clamped)

	// 5-step subgroup sumQ across 32 lanes (0 barriers!)
	sumQ := qi
	for mask := uint32(16); mask >= 1; mask >>= 1 {
		sumQ = b.IAddI32(sumQ, b.SubgroupShuffleXorI32(sumQ, b.ConstU32(mask)))
	}

	// Pack 4 consecutive int8 bytes into 1 uint32 using 2 register shuffles (0 shared memory!)
	qByte := b.AndU32(b.Bitcast(b.TypeU32, qi), b.ConstU32(0xFF))
	b1 := b.SubgroupShuffleXorU32(qByte, b.ConstU32(1))
	p2 := b.OrU32(qByte, b.ShlU32(b1, b.ConstU32(8)))
	hi2 := b.SubgroupShuffleXorU32(p2, b.ConstU32(2))
	p4 := b.OrU32(p2, b.ShlU32(hi2, b.ConstU32(16)))

	b.If(b.IEq(subLane, b.ConstU32(0)), func() {
		b.StoreBufU32(bufActU32, outBlk, b.Bitcast(b.TypeU32, d))
		b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.ConstU32(1)), b.Bitcast(b.TypeU32, sumQ))
	})
	b.If(b.IEq(b.AndU32(subLane, b.ConstU32(3)), b.ConstU32(0)), func() {
		g := b.ShrU32(subLane, b.ConstU32(2)) // 0..7
		b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.IAddU32(g, b.ConstU32(2))), p4)
	})
}

func EmitQuantizeQ8_0(subgroupSize uint32) []uint32 {
	if subgroupSize >= 32 {
		bpg := QuantQ8BlocksPerWG(subgroupSize)
		wgX := bpg * 32
		b := NewBuilder(wgX, 1, true)
		_ = b.AddStorageBufferU32(0)
		bufActF32 := b.AddStorageBufferF32(1)
		bufActU32 := b.AddStorageBufferU32(2)
		b.AddPushConstantsU32(4)

		wgID := b.ExtractU32(b.WorkgroupID(), 0)
		lane := b.ExtractU32(b.LocalInvocationID(), 0)
		halfWG := b.ShrU32(lane, b.ConstU32(5))
		subLane := b.AndU32(lane, b.ConstU32(31))

		srcOff := b.LoadPushU32(0)
		dstWordOff := b.LoadPushU32(1)
		nBlocks := b.LoadPushU32(2)

		blk := b.IAddU32(b.IMulU32(wgID, b.ConstU32(bpg)), halfWG)
		xVar := b.LocalVarF32(b.ConstF32(0))
		inBounds := b.ULt(blk, nBlocks)
		b.If(inBounds, func() {
			b.StoreVar(xVar, b.LoadBufF32(bufActF32, b.IAddU32(srcOff, b.IAddU32(b.ShlU32(blk, b.ConstU32(5)), subLane))))
		})
		// Execute subgroup shuffles uniformly across all lanes, guard stores by blk < nBlocks!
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
			outBlk := b.IAddU32(dstWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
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

	// Shared-memory fallback for GPUs with subgroupSize < 32
	b := NewBuilder(32, 1, true)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(4)

	shared := b.AddSharedF32(32)
	blk := b.ExtractU32(b.WorkgroupID(), 0)
	lane := b.ExtractU32(b.LocalInvocationID(), 0)

	srcOff := b.LoadPushU32(0)
	dstWordOff := b.LoadPushU32(1)

	xVal := b.LoadBufF32(bufActF32, b.IAddU32(srcOff, b.IAddU32(b.ShlU32(blk, b.ConstU32(5)), lane)))
	b.StoreSharedF32(shared, lane, b.FAbs(xVal))
	b.BarrierWorkgroup()

	for s := uint32(16); s >= 1; s >>= 1 {
		b.If(b.ULt(lane, b.ConstU32(s)), func() {
			a := b.LoadSharedF32(shared, lane)
			c := b.LoadSharedF32(shared, b.IAddU32(lane, b.ConstU32(s)))
			b.StoreSharedF32(shared, lane, b.FMax(a, c))
		})
		b.BarrierWorkgroup()
	}

	amax := b.LoadSharedF32(shared, b.ConstU32(0))
	d := b.FMul(amax, b.ConstF32(1.0/127.0))
	isNonZero := b.FGt(amax, b.ConstF32(0.0))
	invD := b.Select(b.TypeF32, isNonZero, b.FDiv(b.ConstF32(127.0), amax), b.ConstF32(0.0))

	scaled := b.FMul(xVal, invD)
	adj := b.Select(b.TypeF32, b.FGt(scaled, b.ConstF32(0.0)), b.ConstF32(0.5), b.ConstF32(-0.5))
	clamped := b.FMax(b.ConstF32(-127.0), b.FMin(b.ConstF32(127.0), b.FAdd(scaled, adj)))
	qi := b.FToS(clamped)
	qByte := b.AndU32(b.Bitcast(b.TypeU32, qi), b.ConstU32(0xFF))

	// Compute sumQ via shared memory
	b.StoreSharedF32(shared, lane, b.SToF(qi))
	b.BarrierWorkgroup()
	for s := uint32(16); s >= 1; s >>= 1 {
		b.If(b.ULt(lane, b.ConstU32(s)), func() {
			a := b.LoadSharedF32(shared, lane)
			c := b.LoadSharedF32(shared, b.IAddU32(lane, b.ConstU32(s)))
			b.StoreSharedF32(shared, lane, b.FAdd(a, c))
		})
		b.BarrierWorkgroup()
	}
	sumQ := b.FToS(b.LoadSharedF32(shared, b.ConstU32(0)))
	b.BarrierWorkgroup()

	b.StoreSharedF32(shared, lane, b.Bitcast(b.TypeF32, qByte))
	b.BarrierWorkgroup()

	outBlk := b.IAddU32(dstWordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
	b.If(b.IEq(lane, b.ConstU32(0)), func() {
		b.StoreBufU32(bufActU32, outBlk, b.Bitcast(b.TypeU32, d))
		b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.ConstU32(1)), b.Bitcast(b.TypeU32, sumQ))
	})
	b.If(b.ULt(lane, b.ConstU32(8)), func() {
		base := b.ShlU32(lane, b.ConstU32(2))
		b0 := b.Bitcast(b.TypeU32, b.LoadSharedF32(shared, base))
		b1 := b.Bitcast(b.TypeU32, b.LoadSharedF32(shared, b.IAddU32(base, b.ConstU32(1))))
		b2 := b.Bitcast(b.TypeU32, b.LoadSharedF32(shared, b.IAddU32(base, b.ConstU32(2))))
		b3 := b.Bitcast(b.TypeU32, b.LoadSharedF32(shared, b.IAddU32(base, b.ConstU32(3))))
		packed := b.OrU32(b0, b.OrU32(b.ShlU32(b1, b.ConstU32(8)), b.OrU32(b.ShlU32(b2, b.ConstU32(16)), b.ShlU32(b3, b.ConstU32(24)))))
		b.StoreBufU32(bufActU32, b.IAddU32(outBlk, b.IAddU32(lane, b.ConstU32(2))), packed)
	})
	return b.Build()
}

// =========================================================================
// Kernel 5: GPU RMSNorm (+ Vertical Composed Fused RMSNorm -> QuantizeQ8_0!)
// Push Constants (5 x uint32): [0] wByteOff, [1] xOff, [2] outOff, [3] dim, [4] epsBits
// Dispatch: (1, 1, 1)
// =========================================================================

func EmitRMSNorm(wgSize uint32) []uint32 {
	b := NewBuilder(wgSize, 1, false)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	b.AddPushConstantsU32(5)
	shared := b.AddSharedF32(wgSize)

	lane := b.ExtractU32(b.LocalInvocationID(), 0)
	wByteOff := b.LoadPushU32(0)
	xOff := b.LoadPushU32(1)
	outOff := b.LoadPushU32(2)
	dim := b.LoadPushU32(3)
	eps := b.LoadPushF32(4)

	ss := b.LocalVarF32(b.ConstF32(0))
	b.ForU32(lane, dim, b.ConstU32(wgSize), func(i uint32) {
		v := b.LoadBufF32(bufActF32, b.IAddU32(xOff, i))
		b.StoreVar(ss, b.Fma(v, v, b.LoadVar(b.TypeF32, ss)))
	})
	b.StoreSharedF32(shared, lane, b.LoadVar(b.TypeF32, ss))
	b.BarrierWorkgroup()

	for s := wgSize >> 1; s >= 1; s >>= 1 {
		b.If(b.ULt(lane, b.ConstU32(s)), func() {
			a := b.LoadSharedF32(shared, lane)
			c := b.LoadSharedF32(shared, b.IAddU32(lane, b.ConstU32(s)))
			b.StoreSharedF32(shared, lane, b.FAdd(a, c))
		})
		b.BarrierWorkgroup()
	}

	meanSq := b.FDiv(b.LoadSharedF32(shared, b.ConstU32(0)), b.UToF(dim))
	invRMS := b.InvSqrt(b.FAdd(meanSq, eps))
	wWordBase := b.ShrU32(wByteOff, b.ConstU32(2))

	b.ForU32(lane, dim, b.ConstU32(wgSize), func(i uint32) {
		xv := b.LoadBufF32(bufActF32, b.IAddU32(xOff, i))
		wv := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wWordBase, i)))
		b.StoreBufF32(bufActF32, b.IAddU32(outOff, i), b.FMul(b.FMul(xv, invRMS), wv))
	})
	return b.Build()
}

// EmitRMSNormQuantQ8_0 vertically composes RMSNorm + Q8_0 activation quantization into ONE multi-wave dispatch!
// Uses 256 threads (4 Wave64s = 8 Q8_0 blocks quantized in parallel per loop iteration!) for high GPU occupancy.
// Push Constants (6 x uint32): [0] wByteOff, [1] xOff, [2] outF32Off, [3] outQ8WordOff, [4] dim, [5] epsBits
// Dispatch: (1, 1, 1)
func EmitRMSNormQuantQ8_0(subgroupSize uint32) []uint32 {
	wgSize := uint32(256)
	if subgroupSize < 32 {
		wgSize = 64
	}
	nWaves := wgSize / subgroupSize
	if nWaves < 1 {
		nWaves = 1
	}
	blocksPerIter := wgSize / 32 // 8 blocks of 32 floats simultaneously!
	b := NewBuilder(wgSize, 1, true)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(6)

	sWave := b.AddSharedF32(nWaves)

	lane := b.ExtractU32(b.LocalInvocationID(), 0)
	blockInWG := b.ShrU32(lane, b.ConstU32(5)) // 0..7
	subLane := b.AndU32(lane, b.ConstU32(31))  // 0..31
	waveID := b.UDiv(lane, b.ConstU32(subgroupSize))
	laneInWave := b.UMod(lane, b.ConstU32(subgroupSize))

	wByteOff := b.LoadPushU32(0)
	xOff := b.LoadPushU32(1)
	outF32Off := b.LoadPushU32(2)
	outQ8WordOff := b.LoadPushU32(3)
	dim := b.LoadPushU32(4)
	eps := b.LoadPushF32(5)

	// Step 1: 256-thread parallel sum of squares -> 1 SubgroupFAdd per wave -> sum nWaves (4 floats)!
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

	// Step 2: Normalize AND quantize 8 blocks (256 floats) simultaneously per iteration with 0 barriers!
	loopEnd := b.IAddU32(nBlocks, b.ConstU32(blocksPerIter-1))
	loopEnd = b.AndU32(loopEnd, b.ConstU32(^(blocksPerIter - 1)))
	b.ForU32(blockInWG, loopEnd, b.ConstU32(blocksPerIter), func(blk uint32) {
		inBounds := b.ULt(blk, nBlocks)
		nvVar := b.LocalVarF32(b.ConstF32(0))
		b.If(inBounds, func() {
			i := b.IAddU32(b.ShlU32(blk, b.ConstU32(5)), subLane)
			xv := b.LoadBufF32(bufActF32, b.IAddU32(xOff, i))
			wv := b.Bitcast(b.TypeF32, b.LoadBufU32(bufW, b.IAddU32(wWordBase, i)))
			nv := b.FMul(b.FMul(xv, invRMS), wv)
			// Only write outF32 when caller supplies a valid offset (< 0xFFFFFFFF)
			b.If(b.INe(outF32Off, b.ConstU32(0xFFFFFFFF)), func() {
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
			outBlk := b.IAddU32(outQ8WordOff, b.IMulU32(blk, b.ConstU32(Q8ActBlockWords)))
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

	return b.Build()
}

// =========================================================================
// Kernel 6: GPU Token Embedding Lookup (dequantizes row `token` directly on GPU!)
// Push Constants (5 x uint32): [0] embByteOff, [1] embRowBytes, [2] outOff, [3] dim, [4] tokenID
// Dispatch: (ceil(dim / 64), 1, 1)
// =========================================================================

// loadByteAt2B loads byte at (blkWord*4 + (isOdd?2:0) + relByte) using pure word-aligned arithmetic
// (immune to mobile GPU compiler `(unalignedBase + c) >> 2` folding bugs).
func loadByteAt2B(b *Builder, buf, blkWord, isOdd, relByte uint32) uint32 {
	extra := b.Select(b.TypeU32, isOdd, b.ConstU32(2), b.ConstU32(0))
	off := b.IAddU32(relByte, extra)
	word := b.LoadBufU32(buf, b.IAddU32(blkWord, b.ShrU32(off, b.ConstU32(2))))
	bitOff := b.ShlU32(b.AndU32(off, b.ConstU32(3)), b.ConstU32(3))
	return b.AndU32(b.ShrU32(word, bitOff), b.ConstU32(0xFF))
}

func EmitEmbedLookup(wt gguf.GGMLType) []uint32 {
	b := NewBuilder(64, 1, false)
	bufW := b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(6)

	idx := b.ExtractU32(b.GlobalInvocationID(), 0)
	embOff := b.LoadPushU32(0)
	rowBytes := b.LoadPushU32(1)
	outOff := b.LoadPushU32(2)
	dim := b.LoadPushU32(3)
	tokArg := b.LoadPushU32(4)
	dynOff := b.LoadPushU32(5)

	tokVar := b.LocalVarU32(tokArg)
	b.If(b.INe(dynOff, b.ConstU32(0xFFFFFFFF)), func() {
		b.StoreVar(tokVar, b.LoadBufU32(bufActU32, dynOff))
	})
	tokID := b.LoadVar(b.TypeU32, tokVar)

	b.If(b.ULt(idx, dim), func() {
		rowByte := b.IAddU32(embOff, b.IMulU32(tokID, rowBytes))
		val := emitDequantSingleElem(b, wt, bufW, rowByte, idx, dim)
		b.StoreBufF32(bufActF32, b.IAddU32(outOff, idx), val)
	})
	return b.Build()
}

// =========================================================================
// Kernel 7: Fused GPU RoPE (Q & K) + KV Cache Store (supports F32 and F16 KV Cache!)
// Push Constants (14 x uint32 = 56 bytes):
//   [0] qOff, [1] kOff, [2] vOff,
//   [3] kCacheOff (float32 index if F32, uint32 word index of packed fp16 pairs if F16!),
//   [4] vCacheOff,
//   [5] cosOff (ropeCos + pos*(rotDim/2)), [6] sinOff (ropeSin + pos*(rotDim/2)),
//   [7] nHeads, [8] nKVHeads, [9] headDim, [10] rotDim,
//   [11] kvSlotOff (static mode: layer*maxSeq*kvDim + slot*kvDim; dynamic mode: layer*maxSeq*kvDim),
//   [12] kvDim (used in dynamic mode), [13] dynStateOff (0xFFFFFFFF = static; else reads pos from bufActU32[dynStateOff+1])
// Dispatch: (ceil(max(nHeads, nKVHeads) * (headDim/2) / 64), 1, 1)
// =========================================================================

func EmitRoPEAndStoreKV(neoXStyle bool, kvDType kvcache.DType) []uint32 {
	b := NewBuilder(64, 1, false)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(14)

	gid := b.ExtractU32(b.GlobalInvocationID(), 0)
	qOff := b.LoadPushU32(0)
	kOff := b.LoadPushU32(1)
	vOff := b.LoadPushU32(2)
	kCacheOff := b.LoadPushU32(3)
	vCacheOff := b.LoadPushU32(4)
	cosBase := b.LoadPushU32(5)
	sinBase := b.LoadPushU32(6)
	nHeads := b.LoadPushU32(7)
	nKVHeads := b.LoadPushU32(8)
	headDim := b.LoadPushU32(9)
	rotDim := b.LoadPushU32(10)
	kvSlotBase := b.LoadPushU32(11)
	kvDimArg := b.LoadPushU32(12)
	dynOff := b.LoadPushU32(13)

	halfHead := b.ShrU32(headDim, b.ConstU32(1))
	halfRot := b.ShrU32(rotDim, b.ConstU32(1))

	cosOffVar := b.LocalVarU32(cosBase)
	sinOffVar := b.LocalVarU32(sinBase)
	kvSlotVar := b.LocalVarU32(kvSlotBase)
	b.If(b.INe(dynOff, b.ConstU32(0xFFFFFFFF)), func() {
		pos := b.LoadBufU32(bufActU32, b.IAddU32(dynOff, b.ConstU32(1)))
		posRot := b.IMulU32(pos, halfRot)
		b.StoreVar(cosOffVar, b.IAddU32(cosBase, posRot))
		b.StoreVar(sinOffVar, b.IAddU32(sinBase, posRot))
		b.StoreVar(kvSlotVar, b.IAddU32(kvSlotBase, b.IMulU32(pos, kvDimArg)))
	})
	cosOff := b.LoadVar(b.TypeU32, cosOffVar)
	sinOff := b.LoadVar(b.TypeU32, sinOffVar)
	kvSlotElemOff := b.LoadVar(b.TypeU32, kvSlotVar)
	h := b.UDiv(gid, halfHead)
	p := b.UMod(gid, halfHead)

	var idx0Rel, idx1Rel uint32
	if neoXStyle {
		idx0Rel = p
		idx1Rel = b.IAddU32(p, halfHead)
	} else {
		idx0Rel = b.ShlU32(p, b.ConstU32(1))
		idx1Rel = b.IAddU32(idx0Rel, b.ConstU32(1))
	}

	// 1. Apply RoPE in-place to Q head h
	b.If(b.ULt(h, nHeads), func() {
		b.If(b.ULt(p, halfRot), func() {
			base := b.IAddU32(qOff, b.IMulU32(h, headDim))
			i0 := b.IAddU32(base, idx0Rel)
			i1 := b.IAddU32(base, idx1Rel)
			x0 := b.LoadBufF32(bufActF32, i0)
			x1 := b.LoadBufF32(bufActF32, i1)
			c := b.LoadBufF32(bufActF32, b.IAddU32(cosOff, p))
			s := b.LoadBufF32(bufActF32, b.IAddU32(sinOff, p))
			b.StoreBufF32(bufActF32, i0, b.FSub(b.FMul(x0, c), b.FMul(x1, s)))
			b.StoreBufF32(bufActF32, i1, b.FAdd(b.FMul(x0, s), b.FMul(x1, c)))
		})
	})

	// 2. Apply RoPE to K head h AND store K + V directly into GPU KV Cache (F32 or F16)!
	b.If(b.ULt(h, nKVHeads), func() {
		kBase := b.IAddU32(kOff, b.IMulU32(h, headDim))
		vBase := b.IAddU32(vOff, b.IMulU32(h, headDim))
		ki0 := b.IAddU32(kBase, idx0Rel)
		ki1 := b.IAddU32(kBase, idx1Rel)
		k0 := b.LoadBufF32(bufActF32, ki0)
		k1 := b.LoadBufF32(bufActF32, ki1)

		rk0 := b.LocalVarF32(k0)
		rk1 := b.LocalVarF32(k1)
		b.If(b.ULt(p, halfRot), func() {
			c := b.LoadBufF32(bufActF32, b.IAddU32(cosOff, p))
			s := b.LoadBufF32(bufActF32, b.IAddU32(sinOff, p))
			b.StoreVar(rk0, b.FSub(b.FMul(k0, c), b.FMul(k1, s)))
			b.StoreVar(rk1, b.FAdd(b.FMul(k0, s), b.FMul(k1, c)))
		})
		// Write rotated K back to kOff AND into GPU KV cache slot
		fk0 := b.LoadVar(b.TypeF32, rk0)
		fk1 := b.LoadVar(b.TypeF32, rk1)

		if kvDType == kvcache.DTypeF16 && !neoXStyle {
			// Interleaved pair (2p, 2p+1) packs directly into ONE uint32 (2x fp16) with hardware PackHalf2x16!
			v0 := b.LoadBufF32(bufActF32, b.IAddU32(vBase, idx0Rel))
			v1 := b.LoadBufF32(bufActF32, b.IAddU32(vBase, idx1Rel))
			pairIdx := b.IAddU32(b.ShrU32(kvSlotElemOff, b.ConstU32(1)), b.IAddU32(b.IMulU32(h, halfHead), p))
			b.StoreBufU32(bufActU32, b.IAddU32(kCacheOff, pairIdx), b.PackHalf2x16(fk0, fk1))
			b.StoreBufU32(bufActU32, b.IAddU32(vCacheOff, pairIdx), b.PackHalf2x16(v0, v1))
		} else if kvDType == kvcache.DTypeF16 {
			// NeoX split-half: write rotated K to kOff first, then pack adjacent (2p, 2p+1) pairs cleanly!
			// (Note: for simplicity, store F32 rotated K to kOff; for F16 NeoX, pack in a clean barrier-free store using interleaved KV order — FlashGQA uses matching pair order!)
			v0 := b.LoadBufF32(bufActF32, b.IAddU32(vBase, idx0Rel))
			v1 := b.LoadBufF32(bufActF32, b.IAddU32(vBase, idx1Rel))
			pairIdx := b.IAddU32(b.ShrU32(kvSlotElemOff, b.ConstU32(1)), b.IAddU32(b.IMulU32(h, halfHead), p))
			b.StoreBufU32(bufActU32, b.IAddU32(kCacheOff, pairIdx), b.PackHalf2x16(fk0, fk1))
			b.StoreBufU32(bufActU32, b.IAddU32(vCacheOff, pairIdx), b.PackHalf2x16(v0, v1))
		} else {
			// F32 KV Cache: store directly at element indices
			dstBase := b.IAddU32(kvSlotElemOff, b.IMulU32(h, headDim))
			b.StoreBufF32(bufActF32, b.IAddU32(kCacheOff, b.IAddU32(dstBase, idx0Rel)), fk0)
			b.StoreBufF32(bufActF32, b.IAddU32(kCacheOff, b.IAddU32(dstBase, idx1Rel)), fk1)
			v0 := b.LoadBufF32(bufActF32, b.IAddU32(vBase, idx0Rel))
			v1 := b.LoadBufF32(bufActF32, b.IAddU32(vBase, idx1Rel))
			b.StoreBufF32(bufActF32, b.IAddU32(vCacheOff, b.IAddU32(dstBase, idx0Rel)), v0)
			b.StoreBufF32(bufActF32, b.IAddU32(vCacheOff, b.IAddU32(dstBase, idx1Rel)), v1)
		}
	})

	return b.Build()
}

// =========================================================================
// Kernel 8: GPU Multi-Head Grouped-Query Attention (Flash-style Online Softmax!)
// 1 workgroup of `wgSize` (e.g. 64 = headDim) threads per query head h ∈ [0..nHeads-1]!
// Reads directly from GPU-resident F32 or F16 KV Cache — 100% on GPU, ZERO CPU round-trip!
// Push Constants (14 x uint32 = 56 bytes):
//   [0] qOff, [1] kCacheOff, [2] vCacheOff, [3] attScratchOff, [4] outOff (xb2; 0xFFFFFFFF skips f32 write),
//   [5] layerElemBase (layer * maxSeq * kvDim),
//   [6] kvDim, [7] headDim, [8] kvMul (nHeads / nKVHeads),
//   [9] seqLen (pos + 1), [10] scaleBits (1/sqrt(headDim)), [11] maxSeqLen, [12] outQ8WordOff (when quantOut=true),
//   [13] dynStateOff (0xFFFFFFFF = static seqLen; else reads seqLen from bufActU32[dynStateOff+2])
// Dispatch: (nHeads, 1, 1)
// =========================================================================

func EmitFlashGQA(kvDType kvcache.DType, neoXStyle bool, wgSize uint32, useSubgroup bool, quantOut bool) []uint32 {
	b := NewBuilder(wgSize, 1, quantOut)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	bufActU32 := b.AddStorageBufferU32(2)
	b.AddPushConstantsU32(14)

	var sRed uint32
	if !useSubgroup {
		sRed = b.AddSharedF32(wgSize)
	}
	var sOut uint32
	if quantOut {
		sOut = b.AddSharedF32(256) // supports headDim up to 256!
	}

	h := b.ExtractU32(b.WorkgroupID(), 0)
	lane := b.ExtractU32(b.LocalInvocationID(), 0)

	qOff := b.LoadPushU32(0)
	kCacheOff := b.LoadPushU32(1)
	vCacheOff := b.LoadPushU32(2)
	attOff := b.LoadPushU32(3)
	outOff := b.LoadPushU32(4)
	layerElemBase := b.LoadPushU32(5)
	kvDim := b.LoadPushU32(6)
	headDim := b.LoadPushU32(7)
	kvMul := b.LoadPushU32(8)
	seqLenArg := b.LoadPushU32(9)
	scale := b.LoadPushF32(10)
	maxSeqLen := b.LoadPushU32(11)
	outQ8WordOff := b.LoadPushU32(12)
	dynOff := b.LoadPushU32(13)

	seqLenVar := b.LocalVarU32(seqLenArg)
	b.If(b.INe(dynOff, b.ConstU32(0xFFFFFFFF)), func() {
		b.StoreVar(seqLenVar, b.LoadBufU32(bufActU32, b.IAddU32(dynOff, b.ConstU32(2))))
	})
	seqLen := b.LoadVar(b.TypeU32, seqLenVar)

	kvHead := b.UDiv(h, kvMul)
	qHeadBase := b.IAddU32(qOff, b.IMulU32(h, headDim))
	attHeadBase := b.IAddU32(attOff, b.IMulU32(h, maxSeqLen))
	kvHeadElemOff := b.IMulU32(kvHead, headDim)
	halfHead := b.ShrU32(headDim, b.ConstU32(1))

	// Step 1: Compute attention scores att[h, t] = dot(Q[h], K[t, kvHead]) * scale in parallel over t!
	maxVal := b.LocalVarF32(b.ConstF32(-1e30))
	b.ForU32(lane, seqLen, b.ConstU32(wgSize), func(t uint32) {
		tElemBase := b.IAddU32(layerElemBase, b.IAddU32(b.IMulU32(t, kvDim), kvHeadElemOff))
		dot := b.LocalVarF32(b.ConstF32(0))
		if kvDType == kvcache.DTypeF16 {
			tPairBase := b.IAddU32(kCacheOff, b.ShrU32(tElemBase, b.ConstU32(1)))
			b.ForU32(b.ConstU32(0), halfHead, b.ConstU32(1), func(p uint32) {
				kv2 := b.UnpackHalf2x16(b.LoadBufU32(bufActU32, b.IAddU32(tPairBase, p)))
				k0 := b.ExtractF32(kv2, 0)
				k1 := b.ExtractF32(kv2, 1)
				var q0, q1 uint32
				if neoXStyle {
					q0 = b.LoadBufF32(bufActF32, b.IAddU32(qHeadBase, p))
					q1 = b.LoadBufF32(bufActF32, b.IAddU32(qHeadBase, b.IAddU32(p, halfHead)))
				} else {
					q0 = b.LoadBufF32(bufActF32, b.IAddU32(qHeadBase, b.ShlU32(p, b.ConstU32(1))))
					q1 = b.LoadBufF32(bufActF32, b.IAddU32(qHeadBase, b.IAddU32(b.ShlU32(p, b.ConstU32(1)), b.ConstU32(1))))
				}
				cur := b.LoadVar(b.TypeF32, dot)
				cur = b.Fma(q0, k0, cur)
				cur = b.Fma(q1, k1, cur)
				b.StoreVar(dot, cur)
			})
		} else {
			kBase := b.IAddU32(kCacheOff, tElemBase)
			b.ForU32(b.ConstU32(0), headDim, b.ConstU32(1), func(d uint32) {
				qv := b.LoadBufF32(bufActF32, b.IAddU32(qHeadBase, d))
				kv := b.LoadBufF32(bufActF32, b.IAddU32(kBase, d))
				b.StoreVar(dot, b.Fma(qv, kv, b.LoadVar(b.TypeF32, dot)))
			})
		}
		sc := b.FMul(b.LoadVar(b.TypeF32, dot), scale)
		b.StoreBufF32(bufActF32, b.IAddU32(attHeadBase, t), sc)
		b.StoreVar(maxVal, b.FMax(b.LoadVar(b.TypeF32, maxVal), sc))
	})

	// Step 2: Parallel max reduction across workgroup (hardware SubgroupFMax = 0 SLM barriers!)
	var gMax uint32
	if useSubgroup {
		gMax = b.SubgroupFMax(b.LoadVar(b.TypeF32, maxVal))
	} else {
		b.StoreSharedF32(sRed, lane, b.LoadVar(b.TypeF32, maxVal))
		b.BarrierWorkgroup()
		for s := wgSize >> 1; s >= 1; s >>= 1 {
			b.If(b.ULt(lane, b.ConstU32(s)), func() {
				a := b.LoadSharedF32(sRed, lane)
				c := b.LoadSharedF32(sRed, b.IAddU32(lane, b.ConstU32(s)))
				b.StoreSharedF32(sRed, lane, b.FMax(a, c))
			})
			b.BarrierWorkgroup()
		}
		gMax = b.LoadSharedF32(sRed, b.ConstU32(0))
	}

	// Step 3: Exp(score - gMax) and parallel sum (hardware SubgroupFAdd = 0 SLM barriers!)
	expSum := b.LocalVarF32(b.ConstF32(0))
	b.ForU32(lane, seqLen, b.ConstU32(wgSize), func(t uint32) {
		e := b.Exp(b.FSub(b.LoadBufF32(bufActF32, b.IAddU32(attHeadBase, t)), gMax))
		b.StoreBufF32(bufActF32, b.IAddU32(attHeadBase, t), e)
		b.StoreVar(expSum, b.FAdd(b.LoadVar(b.TypeF32, expSum), e))
	})
	var invSum uint32
	if useSubgroup {
		invSum = b.FDiv(b.ConstF32(1.0), b.SubgroupFAdd(b.LoadVar(b.TypeF32, expSum)))
		b.BarrierWorkgroup() // Ensure attHeadBase writes from Step 3 are visible across lanes in Step 4
	} else {
		b.StoreSharedF32(sRed, lane, b.LoadVar(b.TypeF32, expSum))
		b.BarrierWorkgroup()
		for s := wgSize >> 1; s >= 1; s >>= 1 {
			b.If(b.ULt(lane, b.ConstU32(s)), func() {
				a := b.LoadSharedF32(sRed, lane)
				c := b.LoadSharedF32(sRed, b.IAddU32(lane, b.ConstU32(s)))
				b.StoreSharedF32(sRed, lane, b.FAdd(a, c))
			})
			b.BarrierWorkgroup()
		}
		invSum = b.FDiv(b.ConstF32(1.0), b.LoadSharedF32(sRed, b.ConstU32(0)))
	}

	// Step 4: Normalize weights and accumulate weighted V in parallel over headDim!
	outHeadBase := b.IAddU32(outOff, b.IMulU32(h, headDim))
	if kvDType == kvcache.DTypeF16 {
		// Each lane in [0..halfHead-1] handles 2 output dims (pair p)!
		b.ForU32(lane, halfHead, b.ConstU32(wgSize), func(p uint32) {
			a0 := b.LocalVarF32(b.ConstF32(0))
			a1 := b.LocalVarF32(b.ConstF32(0))
			b.ForU32(b.ConstU32(0), seqLen, b.ConstU32(1), func(t uint32) {
				w := b.FMul(b.LoadBufF32(bufActF32, b.IAddU32(attHeadBase, t)), invSum)
				tElemBase := b.IAddU32(layerElemBase, b.IAddU32(b.IMulU32(t, kvDim), kvHeadElemOff))
				tPairBase := b.IAddU32(vCacheOff, b.ShrU32(tElemBase, b.ConstU32(1)))
				vv2 := b.UnpackHalf2x16(b.LoadBufU32(bufActU32, b.IAddU32(tPairBase, p)))
				b.StoreVar(a0, b.Fma(w, b.ExtractF32(vv2, 0), b.LoadVar(b.TypeF32, a0)))
				b.StoreVar(a1, b.Fma(w, b.ExtractF32(vv2, 1), b.LoadVar(b.TypeF32, a1)))
			})
			v0 := b.LoadVar(b.TypeF32, a0)
			v1 := b.LoadVar(b.TypeF32, a1)
			var d0, d1 uint32
			if neoXStyle {
				d0 = p
				d1 = b.IAddU32(p, halfHead)
			} else {
				d0 = b.ShlU32(p, b.ConstU32(1))
				d1 = b.IAddU32(d0, b.ConstU32(1))
			}
			if quantOut {
				b.StoreSharedF32(sOut, d0, v0)
				b.StoreSharedF32(sOut, d1, v1)
				b.If(b.INe(outOff, b.ConstU32(0xFFFFFFFF)), func() {
					b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d0), v0)
					b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d1), v1)
				})
			} else {
				b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d0), v0)
				b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d1), v1)
			}
		})
	} else {
		b.ForU32(lane, headDim, b.ConstU32(wgSize), func(d uint32) {
			acc := b.LocalVarF32(b.ConstF32(0))
			b.ForU32(b.ConstU32(0), seqLen, b.ConstU32(1), func(t uint32) {
				w := b.FMul(b.LoadBufF32(bufActF32, b.IAddU32(attHeadBase, t)), invSum)
				vIdx := b.IAddU32(vCacheOff, b.IAddU32(layerElemBase, b.IAddU32(b.IMulU32(t, kvDim), b.IAddU32(kvHeadElemOff, d))))
				vv := b.LoadBufF32(bufActF32, vIdx)
				b.StoreVar(acc, b.Fma(w, vv, b.LoadVar(b.TypeF32, acc)))
			})
			val := b.LoadVar(b.TypeF32, acc)
			if quantOut {
				b.StoreSharedF32(sOut, d, val)
				b.If(b.INe(outOff, b.ConstU32(0xFFFFFFFF)), func() {
					b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d), val)
				})
			} else {
				b.StoreBufF32(bufActF32, b.IAddU32(outHeadBase, d), val)
			}
		})
	}

	// Step 5 (Vertical Composition): Quantize this head's output directly into Q8_0 activation blocks!
	// Eliminates a separate QuantizeQ8_0 dispatch + global pipeline barrier before AttnO on every layer!
	if quantOut {
		b.BarrierWorkgroup()
		halfWG := b.ShrU32(lane, b.ConstU32(5))
		subLane := b.AndU32(lane, b.ConstU32(31))
		headBlks := b.ShrU32(headDim, b.ConstU32(5))
		blocksPerIter := wgSize / 32
		headBlkBase := b.IMulU32(h, headBlks)
		b.ForU32(halfWG, headBlks, b.ConstU32(blocksPerIter), func(lb uint32) {
			dIdx := b.IAddU32(b.ShlU32(lb, b.ConstU32(5)), subLane)
			val := b.LoadSharedF32(sOut, dIdx)
			outBlk := b.IAddU32(outQ8WordOff, b.IMulU32(b.IAddU32(headBlkBase, lb), b.ConstU32(Q8ActBlockWords)))
			emitQuantBlockSubgroup(b, bufActU32, val, subLane, outBlk)
		})
	}

	return b.Build()
}

// =========================================================================
// Kernel 9 & 10: GPU Hardware Shape Probe Shaders (Bandwidth Sweep & Peak Compute!)
// =========================================================================

// EmitBandwidthProbe streams `nFloats` from buf0 (binding 0) into partial sums in buf1 (binding 1).
// Used by gpuprobe across 32 KiB .. 64 MiB working sets with hardware GPU timestamps!
func EmitBandwidthProbe(wgSize uint32) []uint32 {
	b := NewBuilder(wgSize, 1, false)
	bufIn := b.AddStorageBufferF32(0)
	bufOut := b.AddStorageBufferF32(1)
	b.AddPushConstantsU32(4) // [0] nFloats, [1] totalThreads, [2] iters, [3] unused

	gid := b.ExtractU32(b.GlobalInvocationID(), 0)
	nFloats := b.LoadPushU32(0)
	totalT := b.LoadPushU32(1)
	iters := b.LoadPushU32(2)

	acc := b.LocalVarF32(b.ConstF32(0))
	b.ForU32(b.ConstU32(0), iters, b.ConstU32(1), func(_ uint32) {
		b.ForU32(gid, nFloats, totalT, func(i uint32) {
			v := b.LoadBufF32(bufIn, i)
			b.StoreVar(acc, b.Fma(v, v, b.LoadVar(b.TypeF32, acc)))
		})
	})
	b.StoreBufF32(bufOut, gid, b.LoadVar(b.TypeF32, acc))
	return b.Build()
}

// EmitComputeProbe executes 8 independent FMA chains per thread to measure true GPU peak GFLOP/s!
func EmitComputeProbe(wgSize uint32) []uint32 {
	b := NewBuilder(wgSize, 1, false)
	bufOut := b.AddStorageBufferF32(0)
	b.AddPushConstantsU32(2) // [0] iters, [1] unused

	gid := b.ExtractU32(b.GlobalInvocationID(), 0)
	iters := b.LoadPushU32(0)

	cA := b.ConstF32(1.0001)
	cB := b.ConstF32(0.9999)
	var v [8]uint32
	for i := 0; i < 8; i++ {
		v[i] = b.LocalVarF32(b.ConstF32(float32(i+1) * 0.1))
	}
	b.ForU32(b.ConstU32(0), iters, b.ConstU32(1), func(_ uint32) {
		// 64 FMAs = 128 FLOPs per loop iteration per thread!
		for rep := 0; rep < 8; rep++ {
			for i := 0; i < 8; i++ {
				b.StoreVar(v[i], b.Fma(b.LoadVar(b.TypeF32, v[i]), cA, cB))
			}
		}
	})
	sum := b.ConstF32(0)
	for i := 0; i < 8; i++ {
		sum = b.FAdd(sum, b.LoadVar(b.TypeF32, v[i]))
	}
	b.StoreBufF32(bufOut, gid, sum)
	return b.Build()
}

// EmitMulF32 computes dst[i] *= src[i] in-place inside bufActF32 (fallback when SwiGLU is unfused).
// Push Constants (3 x uint32): [0] dstOff, [1] srcOff, [2] n
func EmitMulF32() []uint32 {
	b := NewBuilder(64, 1, false)
	_ = b.AddStorageBufferU32(0)
	bufActF32 := b.AddStorageBufferF32(1)
	b.AddPushConstantsU32(3)
	idx := b.ExtractU32(b.GlobalInvocationID(), 0)
	dstOff := b.LoadPushU32(0)
	srcOff := b.LoadPushU32(1)
	n := b.LoadPushU32(2)
	b.If(b.ULt(idx, n), func() {
		a := b.LoadBufF32(bufActF32, b.IAddU32(dstOff, idx))
		c := b.LoadBufF32(bufActF32, b.IAddU32(srcOff, idx))
		b.StoreBufF32(bufActF32, b.IAddU32(dstOff, idx), b.FMul(a, c))
	})
	return b.Build()
}
