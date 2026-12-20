package kernel

import (
	"encoding/binary"
	"math"
	"unsafe"

	"github.com/cdlus/infer/internal/gguf"
)

// CanSMMLA4 reports whether this CPU supports ARMv8.6 I8MM (SMMLA) and weight type `wt`
// has a native 2-row x 4-token SMMLA GEMM micro-kernel.
func CanSMMLA4(wt gguf.GGMLType) bool {
	if !ActiveFeatures.HasARM64I8MM {
		return false
	}
	switch wt {
	case gguf.TypeQ8_0, gguf.TypeQ4_0, gguf.TypeQ5_0, gguf.TypeQ5_1, gguf.TypeIQ4_NL, gguf.TypeIQ4_XS, gguf.TypeQ4_K, gguf.TypeQ6_K,
		gguf.TypeQ8_0_I4, gguf.TypeQ8_0_I8, gguf.TypeIQ4_NL_I4, gguf.TypeIQ4_XS_I4, gguf.TypeQ4_K_I4, gguf.TypeQ6_K_I4, gguf.TypeQ4_0_I4, gguf.TypeQ5_0_I4:
		return true
	default:
		return false
	}
}

// CanSMMLA4Shape checks both weight type support and K alignment (256 for super-blocks, 32 for 32-elem blocks).
func CanSMMLA4Shape(wt gguf.GGMLType, k int) bool {
	if !CanSMMLA4(wt) {
		return false
	}
	switch wt {
	case gguf.TypeIQ4_XS, gguf.TypeQ4_K, gguf.TypeQ6_K,
		gguf.TypeIQ4_XS_I4, gguf.TypeQ4_K_I4, gguf.TypeQ6_K_I4:
		return k%256 == 0
	default:
		return k%32 == 0
	}
}

// PackQ8_0ForSMMLA4 packs 4 quantized Q8_0 activation vectors (each nBlocks*34 bytes) into the
// interleaved 160-byte/block layout consumed by ARMv8.6 I8MM SMMLA 2x4 GEMM kernels:
//   [0..15]:  f32 d[0..3]
//   [16..31]: f32 sumX[0..3] = d[t] * sum(qx[t][0..31])  (used by Q5_1 and Q4_K min/bias terms!)
//   [32..95]: X01 (4x16B interleaved chunks of tokens 0 & 1)
//   [96..159]: X23 (4x16B interleaved chunks of tokens 2 & 3)
// Strictly 0 heap allocations!
func PackQ8_0ForSMMLA4(x0, x1, x2, x3 []byte, dst []byte, nBlocks int) {
	if packQ8_0ForSMMLA4Fast(x0, x1, x2, x3, dst, nBlocks) {
		return
	}
	for b := 0; b < nBlocks; b++ {
		off := b * Q8_0BlockBytes
		dOff := b * SMMLA4BlockBytes

		// Pre-convert all 4 FP16 block scales to FP32 ONCE (eliminates per-row FCVTL in GEMM!)
		d0 := F16ToF32(binary.LittleEndian.Uint16(x0[off : off+2]))
		d1 := F16ToF32(binary.LittleEndian.Uint16(x1[off : off+2]))
		d2 := F16ToF32(binary.LittleEndian.Uint16(x2[off : off+2]))
		d3 := F16ToF32(binary.LittleEndian.Uint16(x3[off : off+2]))
		binary.LittleEndian.PutUint32(dst[dOff+0:dOff+4], math.Float32bits(d0))
		binary.LittleEndian.PutUint32(dst[dOff+4:dOff+8], math.Float32bits(d1))
		binary.LittleEndian.PutUint32(dst[dOff+8:dOff+12], math.Float32bits(d2))
		binary.LittleEndian.PutUint32(dst[dOff+12:dOff+16], math.Float32bits(d3))

		q0 := x0[off+2 : off+34]
		q1 := x1[off+2 : off+34]
		q2 := x2[off+2 : off+34]
		q3 := x3[off+2 : off+34]

		var s0, s1, s2, s3 int32
		for i := 0; i < 32; i++ {
			s0 += int32(int8(q0[i]))
			s1 += int32(int8(q1[i]))
			s2 += int32(int8(q2[i]))
			s3 += int32(int8(q3[i]))
		}
		binary.LittleEndian.PutUint32(dst[dOff+16:dOff+20], math.Float32bits(d0*float32(s0)))
		binary.LittleEndian.PutUint32(dst[dOff+20:dOff+24], math.Float32bits(d1*float32(s1)))
		binary.LittleEndian.PutUint32(dst[dOff+24:dOff+28], math.Float32bits(d2*float32(s2)))
		binary.LittleEndian.PutUint32(dst[dOff+28:dOff+32], math.Float32bits(d3*float32(s3)))

		// X01: 4 chunks of [t0[8c..8c+7], t1[8c..8c+7]]
		base01 := dOff + 32
		// X23: 4 chunks of [t2[8c..8c+7], t3[8c..8c+7]]
		base23 := dOff + 96
		for c := 0; c < 4; c++ {
			s := c * 8
			copy(dst[base01+c*16:base01+c*16+8], q0[s:s+8])
			copy(dst[base01+c*16+8:base01+c*16+16], q1[s:s+8])
			copy(dst[base23+c*16:base23+c*16+8], q2[s:s+8])
			copy(dst[base23+c*16+8:base23+c*16+16], q3[s:s+8])
		}
	}
}

// Gemm2x4SMMLA computes 2 consecutive weight rows (w0, w1) against 4 packed Q8_0 tokens (xPacked)
// using ARMv8.6 I8MM hardware SMMLA instructions, writing 4 floats into out0[0:4] and out1[0:4].
// Strictly 0 heap allocations!
func Gemm2x4SMMLA(wt gguf.GGMLType, w0, w1, xPacked []byte, out0, out1 []float32, nBlocks int) {
	switch wt {
	case gguf.TypeQ8_0:
		gemmQ8_0_2x4_SMMLAAsm(&w0[0], &w1[0], &xPacked[0], &out0[0], &out1[0], nBlocks)
	case gguf.TypeQ4_0:
		gemmQ4_0_2x4_SMMLAAsm(&w0[0], &w1[0], &xPacked[0], &out0[0], &out1[0], nBlocks)
	case gguf.TypeQ5_0:
		gemmQ5_0_2x4_SMMLAAsm(&w0[0], &w1[0], &xPacked[0], &out0[0], &out1[0], nBlocks)
	case gguf.TypeQ5_1:
		gemmQ5_1_2x4_SMMLAAsm(&w0[0], &w1[0], &xPacked[0], &out0[0], &out1[0], nBlocks)
	case gguf.TypeIQ4_NL:
		gemmIQ4_NL_2x4_SMMLAAsm(&w0[0], &w1[0], &xPacked[0], &out0[0], &out1[0], nBlocks)
	case gguf.TypeIQ4_XS:
		gemmIQ4_XS_2x4_SMMLAAsm(&w0[0], &w1[0], &xPacked[0], &out0[0], &out1[0], nBlocks)
	case gguf.TypeQ4_K:
		gemmQ4_K_2x4_SMMLAAsm(&w0[0], &w1[0], &xPacked[0], &out0[0], &out1[0], nBlocks)
	case gguf.TypeQ6_K:
		gemmQ6_K_2x4_SMMLAAsm(&w0[0], &w1[0], &xPacked[0], &out0[0], &out1[0], nBlocks)
	}
}

// Gemm4x4SMMLA computes 4 consecutive weight rows starting at wBase (stride wRowBytes) against
// 4 packed Q8_0 tokens (xPacked) using ARMv8.6 I8MM hardware SMMLA instructions, writing 16 floats
// into out16[0:16] ([row0 t0..3 | row1 t0..3 | row2 t0..3 | row3 t0..3]).
// Cuts xPacked L1 activation loads in HALF vs 2x4 SMMLA! Strictly 0 heap allocations!
func Gemm4x4SMMLA(wt gguf.GGMLType, wBase []byte, wRowBytes int, xPacked []byte, out16 []float32, nBlocks int) {
	switch wt {
	case gguf.TypeQ8_0:
		gemmQ8_0_4x4_SMMLAAsm(&wBase[0], uintptr(wRowBytes), &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ4_0:
		gemmQ4_0_4x4_SMMLAAsm(&wBase[0], uintptr(wRowBytes), &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ5_0:
		gemmQ5_0_4x4_SMMLAAsm(&wBase[0], uintptr(wRowBytes), &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ5_1:
		gemmQ5_1_4x4_SMMLAAsm(&wBase[0], uintptr(wRowBytes), &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeIQ4_NL:
		gemmIQ4_NL_4x4_SMMLAAsm(&wBase[0], uintptr(wRowBytes), &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeIQ4_XS:
		gemmIQ4_XS_4x4_SMMLAAsm(&wBase[0], uintptr(wRowBytes), &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ4_K:
		gemmQ4_K_4x4_SMMLAAsm(&wBase[0], uintptr(wRowBytes), &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ6_K:
		gemmQ6_K_4x4_SMMLAAsm(&wBase[0], uintptr(wRowBytes), &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ8_0_I4:
		gemmQ8_0_I4_4x4_SMMLAAsm(&wBase[0], &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeIQ4_NL_I4:
		gemmIQ4_NL_I4_4x4_SMMLAAsm(&wBase[0], &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeIQ4_XS_I4:
		gemmIQ4_XS_I4_4x4_SMMLAAsm(&wBase[0], &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ4_K_I4:
		gemmQ4_K_I4_4x4_SMMLAAsm(&wBase[0], &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ6_K_I4:
		gemmQ6_K_I4_4x4_SMMLAAsm(&wBase[0], &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ4_0_I4:
		gemmQ4_0_I4_4x4_SMMLAAsm(&wBase[0], &xPacked[0], &out16[0], nBlocks)
	case gguf.TypeQ5_0_I4:
		gemmQ5_0_I4_4x4_SMMLAAsm(&wBase[0], &xPacked[0], &out16[0], nBlocks)
	}
}

// Gemm4x4SMMLAAt computes 4 consecutive weight rows starting at rowStart (handles both NR=4 and NR=8 I8 layouts!).
func Gemm4x4SMMLAAt(wt gguf.GGMLType, wData []byte, rowStart, wRowBytes int, xPacked []byte, out16 []float32, nBlocks int) {
	if wt == gguf.TypeQ8_0_I8 {
		g8Base := (rowStart &^ 7) * wRowBytes
		half := (rowStart >> 2) & 1
		gemmQ8_0_I8_4x4_SMMLAAsm(&wData[g8Base], &xPacked[0], &out16[0], nBlocks, half)
		return
	}
	Gemm4x4SMMLA(wt, wData[rowStart*wRowBytes:], wRowBytes, xPacked, out16, nBlocks)
}

// GemmQ8_0_I8_8x4SMMLA computes 8 consecutive Q8_0_I8 rows (rowStart must be a multiple of 8)
// against 4 packed tokens in ONE sequential 272B/block DRAM pass (out32[row*4+tok], 0 allocs!).
func GemmQ8_0_I8_8x4SMMLA(wData []byte, rowStart, wRowBytes int, xPacked []byte, out32 []float32, nBlocks int) {
	g8Base := rowStart * wRowBytes
	gemmQ8_0_I8_8x4_SMMLAAsm(&wData[g8Base], &xPacked[0], &out32[0], nBlocks)
}

// Unpack8RowsQ8_0_I8ToPanels unpacks all 8 consecutive Q8_0_I8 rows (rowStart multiple of 8) into
// panel0 (rows 0..3) and panel1 (rows 4..7) in ONE sequential 272B/block DRAM pass (0 allocs!).
func Unpack8RowsQ8_0_I8ToPanels(wData []byte, rowStart, wRowBytes int, panel0, panel1 []byte, nBlocks int) PanelKind {
	if nBlocks <= 0 {
		return PanelNone
	}
	if ActiveFeatures.HasNEON {
		unpackQ8_0_I8_8ToPanelsAsm(&wData[rowStart*wRowBytes], &panel0[0], &panel1[0], nBlocks)
		return PanelSym32
	}
	Unpack4RowsToPanelAt(gguf.TypeQ8_0_I8, wData, rowStart, wRowBytes, panel0, nBlocks)
	return Unpack4RowsToPanelAt(gguf.TypeQ8_0_I8, wData, rowStart+4, wRowBytes, panel1, nBlocks)
}

// =========================================================================
// Tiled Multi-Token Prefill: Universal 4x8 SMMLA Panel API + NEON Helpers
// =========================================================================

// PanelKind selects the unpacked L1 weight-panel layout and matching 4x8 SMMLA kernel.
type PanelKind uint8

const (
	PanelNone  PanelKind = iota
	PanelSym32           // 144B/32-elem blk: [16B dw0..3 | 64B W01 | 64B W23]
	PanelMin32           // 160B/32-elem blk: [16B dw0..3 | 16B dm0..3 | 64B W01 | 64B W23]
	PanelSym16           // 160B/32-elem blk: [16B dwLo0..3 | 16B dwHi0..3 | 64B W01 | 64B W23]
	PanelF16             // 256B/32-elem blk: 4 groups of [r0(8 F16), r1(8 F16), r2(8 F16), r3(8 F16)]
	PanelBF16            // 256B/32-elem blk: 8 chunks of [W01(4 BF16 x 2 rows), W23(4 BF16 x 2 rows)] for BFMMLA!
)

// PanelMaxBlockBytes is the maximum byte footprint per 32-element block across all PanelKinds.
const PanelMaxBlockBytes = 256

// F32QuadBlockBytes is the byte footprint per 32-element block of 4 transposed float32 tokens (32*4*4B).
const F32QuadBlockBytes = 512

// BF16QuadBlockBytes is the byte footprint per 32-element block of 4 interleaved BF16 tokens for BFMMLA (32*4*2B).
const BF16QuadBlockBytes = 256

// WeightPanelKind reports which L1 weight panel flavor wt unpacks into.
func WeightPanelKind(wt gguf.GGMLType) PanelKind {
	switch wt {
	case gguf.TypeQ8_0, gguf.TypeQ8_0_I4, gguf.TypeQ8_0_I8, gguf.TypeQ4_0, gguf.TypeQ4_0_I4, gguf.TypeQ5_0, gguf.TypeQ5_0_I4,
		gguf.TypeIQ4_NL, gguf.TypeIQ4_NL_I4, gguf.TypeIQ4_XS, gguf.TypeIQ4_XS_I4:
		return PanelSym32
	case gguf.TypeQ4_K, gguf.TypeQ4_K_I4, gguf.TypeQ5_1:
		return PanelMin32
	case gguf.TypeQ6_K, gguf.TypeQ6_K_I4:
		return PanelSym16
	case gguf.TypeF16:
		return PanelF16
	case gguf.TypeBF16:
		return PanelBF16
	default:
		return PanelNone
	}
}

// Unpack4RowsToPanelAt unpacks 4 consecutive weight rows starting at rowStart (multiple of 4)
// from matrix wData, transparently supporting both row-major/I4 and single-stream I8 layouts (0 allocs).
func Unpack4RowsToPanelAt(wt gguf.GGMLType, wData []byte, rowStart, wRowBytes int, panel []byte, nBlocks int) PanelKind {
	if nBlocks <= 0 {
		return PanelNone
	}
	if wt == gguf.TypeQ8_0_I8 {
		g8Base := (rowStart &^ 7) * wRowBytes
		half := (rowStart >> 2) & 1
		if ActiveFeatures.HasNEON {
			unpackQ8_0_I8ToPanelAsm(&wData[g8Base], &panel[0], nBlocks, half)
			return PanelSym32
		}
		// Portable Go fallback for Q8_0_I8
		scaleOff := half * 8
		qsOff := 16 + half*128
		src := wData[g8Base:]
		for b := 0; b < nBlocks; b++ {
			bOff := b * 272
			pOff := b * 144
			for r := 0; r < 4; r++ {
				d := F16ToF32(binary.LittleEndian.Uint16(src[bOff+scaleOff+r*2 : bOff+scaleOff+r*2+2]))
				binary.LittleEndian.PutUint32(panel[pOff+r*4:pOff+(r+1)*4], math.Float32bits(d))
			}
			q0 := src[bOff+qsOff : bOff+qsOff+32]
			q1 := src[bOff+qsOff+32 : bOff+qsOff+64]
			q2 := src[bOff+qsOff+64 : bOff+qsOff+96]
			q3 := src[bOff+qsOff+96 : bOff+qsOff+128]
			for c := 0; c < 4; c++ {
				s := c * 8
				copy(panel[pOff+16+c*16:pOff+16+c*16+8], q0[s:s+8])
				copy(panel[pOff+16+c*16+8:pOff+16+c*16+16], q1[s:s+8])
				copy(panel[pOff+80+c*16:pOff+80+c*16+8], q2[s:s+8])
				copy(panel[pOff+80+c*16+8:pOff+80+c*16+16], q3[s:s+8])
			}
		}
		return PanelSym32
	}
	return Unpack4RowsToPanel(wt, wData[rowStart*wRowBytes:], wRowBytes, panel, nBlocks)
}

// Unpack4RowsToPanel unpacks 4 consecutive weight rows (starting at wBase, stride wRowBytes)
// ONCE into L1-resident SMMLA 2x8 panel layout inside panel (len >= nBlocks*PanelMaxBlockBytes).
// Amortizes nibble/codebook/scale unpacking across B=64..128 prompt tokens! Strictly 0 allocs!
func Unpack4RowsToPanel(wt gguf.GGMLType, wBase []byte, wRowBytes int, panel []byte, nBlocks int) PanelKind {
	if nBlocks <= 0 {
		return PanelNone
	}
	if ActiveFeatures.HasNEON {
		switch wt {
		case gguf.TypeQ8_0:
			if unpackQ8_0ToPanelFast(wBase, wRowBytes, panel, nBlocks) {
				return PanelSym32
			}
		case gguf.TypeQ8_0_I4:
			unpackQ8_0_I4ToPanelAsm(&wBase[0], &panel[0], nBlocks)
			return PanelSym32
		case gguf.TypeIQ4_NL_I4:
			unpackIQ4_NL_I4ToPanelAsm(&wBase[0], &panel[0], nBlocks)
			return PanelSym32
		case gguf.TypeIQ4_XS_I4:
			unpackIQ4_XS_I4ToPanelAsm(&wBase[0], &panel[0], nBlocks)
			return PanelSym32
		case gguf.TypeQ4_K_I4:
			unpackQ4_K_I4ToPanelAsm(&wBase[0], &panel[0], nBlocks)
			return PanelMin32
		case gguf.TypeQ6_K_I4:
			unpackQ6_K_I4ToPanelAsm(&wBase[0], &panel[0], nBlocks)
			return PanelSym16
		case gguf.TypeQ4_0_I4:
			unpackQ4_0_I4ToPanelAsm(&wBase[0], &panel[0], nBlocks)
			return PanelSym32
		case gguf.TypeQ5_0_I4:
			unpackQ5_0_I4ToPanelAsm(&wBase[0], &panel[0], nBlocks)
			return PanelSym32
		case gguf.TypeQ4_0:
			unpackQ4_0ToPanelAsm(&wBase[0], uintptr(wRowBytes), &panel[0], nBlocks)
			return PanelSym32
		case gguf.TypeQ5_0:
			unpackQ5_0ToPanelAsm(&wBase[0], uintptr(wRowBytes), &panel[0], nBlocks)
			return PanelSym32
		case gguf.TypeQ5_1:
			unpackQ5_1ToPanelAsm(&wBase[0], uintptr(wRowBytes), &panel[0], nBlocks)
			return PanelMin32
		case gguf.TypeF16:
			unpackF16ToPanelAsm(&wBase[0], uintptr(wRowBytes), &panel[0], nBlocks)
			return PanelF16
		case gguf.TypeBF16:
			unpackBF16ToPanelAsm(&wBase[0], uintptr(wRowBytes), &panel[0], nBlocks)
			return PanelBF16
		}
	}
	return unpack4RowsToPanelGo(wt, wBase, wRowBytes, panel, nBlocks)
}

// F32ToBF16 converts a float32 to IEEE BFloat16 using round-to-nearest-even (matches ARMv8.6 BFCVTN).
func F32ToBF16(f float32) uint16 {
	bits := math.Float32bits(f)
	if (bits & 0x7fffffff) > 0x7f800000 {
		return uint16((bits >> 16) | 0x0040)
	}
	round := uint32(0x7fff) + ((bits >> 16) & 1)
	return uint16((bits + round) >> 16)
}

// BF16ToF32 widens a BFloat16 value to exact float32.
func BF16ToF32(h uint16) float32 {
	return math.Float32frombits(uint32(h) << 16)
}

// PackBF16Quad converts 4 float32 token activations into 2x4 interleaved BF16 quad layout
// (256B per 32-elem block) consumed by hardware ARMv8.6 BFMMLA! Strictly 0 heap allocations!
func PackBF16Quad(x0, x1, x2, x3 []float32, dst []byte, nBlocks int) {
	if nBlocks <= 0 {
		return
	}
	if ActiveFeatures.HasARM64BF16 {
		packBF16QuadAsm(&x0[0], &x1[0], &x2[0], &x3[0], &dst[0], nBlocks)
		return
	}
	xs := [4][]float32{x0, x1, x2, x3}
	nC4 := nBlocks * 8
	for c := 0; c < nC4; c++ {
		dOff := c * 32
		kBase := c * 4
		for j := 0; j < 4; j++ {
			binary.LittleEndian.PutUint16(dst[dOff+0+j*2:dOff+2+j*2], F32ToBF16(xs[0][kBase+j]))
			binary.LittleEndian.PutUint16(dst[dOff+8+j*2:dOff+10+j*2], F32ToBF16(xs[1][kBase+j]))
			binary.LittleEndian.PutUint16(dst[dOff+16+j*2:dOff+18+j*2], F32ToBF16(xs[2][kBase+j]))
			binary.LittleEndian.PutUint16(dst[dOff+24+j*2:dOff+26+j*2], F32ToBF16(xs[3][kBase+j]))
		}
	}
}

// PackF32QuadTransposed packs 4 float32 token activations [x0..x3] into transposed 4-wide columns
// [k0: t0..3 | k1: t0..3 | ...] inside dst (len >= nBlocks*128 floats = nBlocks*F32QuadBlockBytes bytes).
// Strictly 0 heap allocations!
func PackF32QuadTransposed(x0, x1, x2, x3 []float32, dst []float32, nBlocks int) {
	if nBlocks <= 0 {
		return
	}
	if ActiveFeatures.HasNEON {
		packF32QuadTransposedAsm(&x0[0], &x1[0], &x2[0], &x3[0], &dst[0], nBlocks)
		return
	}
	kLen := nBlocks * 32
	for k := 0; k < kLen; k++ {
		base := k * 4
		dst[base+0] = x0[k]
		dst[base+1] = x1[k]
		dst[base+2] = x2[k]
		dst[base+3] = x3[k]
	}
}

// GemmPanel4x8SMMLA multiplies a pre-unpacked 4-row weight panel against two 4-token packed
// activation quads (xA = tokens 0..3, xB = tokens 4..7), writing 32 floats into out32[0:32].
// Strictly 0 heap allocations!
func GemmPanel4x8SMMLA(kind PanelKind, wPanel, xA, xB []byte, out32 []float32, nBlocks int) {
	switch kind {
	case PanelSym32:
		gemmPanelSym32_4x8_SMMLAAsm(&wPanel[0], &xA[0], &xB[0], &out32[0], nBlocks)
	case PanelMin32:
		gemmPanelMin32_4x8_SMMLAAsm(&wPanel[0], &xA[0], &xB[0], &out32[0], nBlocks)
	case PanelSym16:
		gemmPanelSym16_4x8_SMMLAAsm(&wPanel[0], &xA[0], &xB[0], &out32[0], nBlocks)
	}
}

// QuantizeAndPackSMMLA4 quantizes 4 float32 activation vectors directly into the unified
// 160B/block SMMLA4 layout in a single NEON pass (0 intermediate Q8_0 buffer, 0 allocs!).
func QuantizeAndPackSMMLA4(x0, x1, x2, x3 []float32, dst []byte, nBlocks int) {
	if nBlocks <= 0 {
		return
	}
	if ActiveFeatures.HasNEON {
		quantizePackSMMLA4Asm(&x0[0], &x1[0], &x2[0], &x3[0], &dst[0], nBlocks)
		return
	}
	xs := [4][]float32{x0, x1, x2, x3}
	var qs [4][32]byte
	for b := 0; b < nBlocks; b++ {
		dOff := b * SMMLA4BlockBytes
		for t := 0; t < 4; t++ {
			s := xs[t][b*32 : (b+1)*32]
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
			if amax > 0 {
				id = 127.0 / amax
			}
			var sumQ int32
			for i := 0; i < 32; i++ {
				q := int32(math.RoundToEven(float64(s[i] * id)))
				if q > 127 {
					q = 127
				} else if q < -127 {
					q = -127
				}
				qs[t][i] = byte(int8(q))
				sumQ += q
			}
			binary.LittleEndian.PutUint32(dst[dOff+t*4:dOff+(t+1)*4], math.Float32bits(d))
			binary.LittleEndian.PutUint32(dst[dOff+16+t*4:dOff+16+(t+1)*4], math.Float32bits(d*float32(sumQ)))
		}
		for c := 0; c < 4; c++ {
			s := c * 8
			copy(dst[dOff+32+c*16:dOff+32+c*16+8], qs[0][s:s+8])
			copy(dst[dOff+32+c*16+8:dOff+32+c*16+16], qs[1][s:s+8])
			copy(dst[dOff+96+c*16:dOff+96+c*16+8], qs[2][s:s+8])
			copy(dst[dOff+96+c*16+8:dOff+96+c*16+16], qs[3][s:s+8])
		}
	}
}

// F32ToF16Slice converts src float32 slice to IEEE-754 FP16 in dst using ARM64 NEON FCVTN (0 allocs).
func F32ToF16Slice(src []float32, dst []uint16) {
	n := len(src)
	if n == 0 {
		return
	}
	i := 0
	if ActiveFeatures.HasNEON && n >= 4 {
		n4 := n &^ 3
		f32ToF16SliceAsm(&src[0], &dst[0], n4)
		i = n4
	}
	for ; i < n; i++ {
		dst[i] = F32ToF16(src[i])
	}
}

// QuantizeQ8KVRow quantizes src into 36B/block Q8_0 KV cache blocks (4B f32 d + 32B int8 q) using NEON (0 allocs).
func QuantizeQ8KVRow(src []float32, dst []byte) {
	nBlocks := len(src) / 32
	if nBlocks <= 0 {
		return
	}
	if ActiveFeatures.HasNEON {
		quantizeQ8KVFastAsm(&src[0], &dst[0], nBlocks)
		return
	}
	for b := 0; b < nBlocks; b++ {
		s := src[b*32 : (b+1)*32]
		out := dst[b*36 : (b+1)*36]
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
		var invD float32
		if amax > 0 {
			invD = 127.0 / amax
		}
		binary.LittleEndian.PutUint32(out[0:4], math.Float32bits(d))
		for i := 0; i < 32; i++ {
			q := int32(math.RoundToEven(float64(s[i] * invD)))
			if q > 127 {
				q = 127
			} else if q < -127 {
				q = -127
			}
			out[4+i] = byte(int8(q))
		}
	}
}

// Attn4QArgs passes parameters to NEON batched 4-query attention kernels without escaping to heap.
type Attn4QArgs struct {
	Q0, Q1, Q2, Q3 *float32 // 0, 8, 16, 24
	KVBase         *byte    // 32
	KVStride       uintptr  // 40
	S0, S1, S2, S3 *float32 // 48, 56, 64, 72
	HeadDim        int      // 80
	Count          int      // 88
	Scale          float32  // 96
}

// ScoresF16_4Q computes scaled dot products for 4 query heads against count FP16 keys in one NEON pass (0 allocs).
func ScoresF16_4Q(q0, q1, q2, q3 []float32, kBase *uint16, kStrideBytes uintptr, dst0, dst1, dst2, dst3 []float32, scale float32, headDim, count int) {
	if count <= 0 {
		return
	}
	args := Attn4QArgs{
		Q0: &q0[0], Q1: &q1[0], Q2: &q2[0], Q3: &q3[0],
		KVBase:   (*byte)(unsafe.Pointer(kBase)),
		KVStride: kStrideBytes,
		S0:       &dst0[0], S1: &dst1[0], S2: &dst2[0], S3: &dst3[0],
		HeadDim: headDim, Count: count, Scale: scale,
	}
	scoresF16_4QAsm(&args)
}

// WeightedSumF16_4Q accumulates weighted FP16 V vectors into 4 output heads in one NEON pass (0 allocs).
func WeightedSumF16_4Q(vBase *uint16, vStrideBytes uintptr, p0, p1, p2, p3, out0, out1, out2, out3 []float32, headDim, count int) {
	if count <= 0 {
		return
	}
	args := Attn4QArgs{
		Q0: &out0[0], Q1: &out1[0], Q2: &out2[0], Q3: &out3[0],
		KVBase:   (*byte)(unsafe.Pointer(vBase)),
		KVStride: vStrideBytes,
		S0:       &p0[0], S1: &p1[0], S2: &p2[0], S3: &p3[0],
		HeadDim: headDim, Count: count,
	}
	weightedSumF16_4QAsm(&args)
}

// ScoresQ8KV_4Q computes scaled dot products for 4 query heads against count Q8_0 KV keys in one NEON pass (0 allocs).
// For long contexts (count >= 64) on ARM64 FEAT_DotProd, uses hardware SDOT (~3.5x faster than FP32 dequant).
func ScoresQ8KV_4Q(q0, q1, q2, q3 []float32, kBase *byte, kStrideBytes uintptr, dst0, dst1, dst2, dst3 []float32, scale float32, headDim, count int) {
	if count <= 0 {
		return
	}
	if scoresQ8KV_4QSDOTFast(q0, q1, q2, q3, kBase, kStrideBytes, dst0, dst1, dst2, dst3, scale, headDim, count) {
		return
	}
	if !ActiveFeatures.HasNEON {
		headB := (headDim / 32) * 36
		stride := int(kStrideBytes)
		kSlice := unsafe.Slice(kBase, count*stride+headB)
		qs := [4][]float32{q0[:headDim], q1[:headDim], q2[:headDim], q3[:headDim]}
		dsts := [4][]float32{dst0, dst1, dst2, dst3}
		for pos := 0; pos < count; pos++ {
			kb := kSlice[pos*stride : pos*stride+headB]
			for q := 0; q < 4; q++ {
				dsts[q][pos] = DotF32Q8KV(qs[q], kb) * scale
			}
		}
		return
	}
	args := Attn4QArgs{
		Q0: &q0[0], Q1: &q1[0], Q2: &q2[0], Q3: &q3[0],
		KVBase:   kBase,
		KVStride: kStrideBytes,
		S0:       &dst0[0], S1: &dst1[0], S2: &dst2[0], S3: &dst3[0],
		HeadDim: headDim, Count: count, Scale: scale,
	}
	scoresQ8KV_4QAsm(&args)
}

// WeightedSumQ8KV_4Q accumulates weighted Q8_0 KV V vectors into 4 output heads in one NEON pass (0 allocs).
func WeightedSumQ8KV_4Q(vBase *byte, vStrideBytes uintptr, p0, p1, p2, p3, out0, out1, out2, out3 []float32, headDim, count int) {
	if count <= 0 {
		return
	}
	if !ActiveFeatures.HasNEON {
		headB := (headDim / 32) * 36
		stride := int(vStrideBytes)
		vSlice := unsafe.Slice(vBase, count*stride+headB)
		ps := [4][]float32{p0, p1, p2, p3}
		outs := [4][]float32{out0[:headDim], out1[:headDim], out2[:headDim], out3[:headDim]}
		for pos := 0; pos < count; pos++ {
			vb := vSlice[pos*stride : pos*stride+headB]
			for q := 0; q < 4; q++ {
				if a := ps[q][pos]; a != 0 {
					AxpyQ8KV(outs[q], vb, a)
				}
			}
		}
		return
	}
	args := Attn4QArgs{
		Q0: &out0[0], Q1: &out1[0], Q2: &out2[0], Q3: &out3[0],
		KVBase:   vBase,
		KVStride: vStrideBytes,
		S0:       &p0[0], S1: &p1[0], S2: &p2[0], S3: &p3[0],
		HeadDim: headDim, Count: count,
	}
	weightedSumQ8KV_4QAsm(&args)
}

func packPanelInterleave4(dst []byte, q *[4][32]byte) {
	for c := 0; c < 4; c++ {
		s := c * 8
		copy(dst[c*16:c*16+8], q[0][s:s+8])
		copy(dst[c*16+8:c*16+16], q[1][s:s+8])
		copy(dst[64+c*16:64+c*16+8], q[2][s:s+8])
		copy(dst[64+c*16+8:64+c*16+16], q[3][s:s+8])
	}
}

// unpack4RowsToPanelGo handles row-major (non-I4) quantized weights cleanly (e.g. -no-repack or tests).
func unpack4RowsToPanelGo(wt gguf.GGMLType, wBase []byte, rb int, panel []byte, nBlocks int) PanelKind {
	var q [4][32]byte
	switch wt {
	case gguf.TypeQ8_0:
		for b := 0; b < nBlocks; b++ {
			pOff := b * 144
			for r := 0; r < 4; r++ {
				sOff := r*rb + b*34
				d := F16ToF32(binary.LittleEndian.Uint16(wBase[sOff : sOff+2]))
				binary.LittleEndian.PutUint32(panel[pOff+r*4:pOff+(r+1)*4], math.Float32bits(d))
				copy(q[r][:], wBase[sOff+2:sOff+34])
			}
			packPanelInterleave4(panel[pOff+16:], &q)
		}
		return PanelSym32

	case gguf.TypeIQ4_NL:
		for b := 0; b < nBlocks; b++ {
			pOff := b * 144
			for r := 0; r < 4; r++ {
				sOff := r*rb + b*18
				d := F16ToF32(binary.LittleEndian.Uint16(wBase[sOff : sOff+2]))
				binary.LittleEndian.PutUint32(panel[pOff+r*4:pOff+(r+1)*4], math.Float32bits(d))
				for i := 0; i < 16; i++ {
					v := wBase[sOff+2+i]
					q[r][i] = byte(KValuesIQ4NL[v&0x0F])
					q[r][16+i] = byte(KValuesIQ4NL[v>>4])
				}
			}
			packPanelInterleave4(panel[pOff+16:], &q)
		}
		return PanelSym32

	case gguf.TypeIQ4_XS:
		nSB := nBlocks / 8
		for sb := 0; sb < nSB; sb++ {
			var dSuper [4]float32
			var scH [4]uint16
			for r := 0; r < 4; r++ {
				sOff := r*rb + sb*136
				dSuper[r] = F16ToF32(binary.LittleEndian.Uint16(wBase[sOff : sOff+2]))
				scH[r] = binary.LittleEndian.Uint16(wBase[sOff+2 : sOff+4])
			}
			for ib := 0; ib < 8; ib++ {
				pOff := (sb*8 + ib) * 144
				for r := 0; r < 4; r++ {
					sOff := r*rb + sb*136
					scL := wBase[sOff+4+ib/2]
					ls := ((scL >> uint(4*(ib%2))) & 0x0F) | uint8(((scH[r]>>uint(2*ib))&3)<<4)
					sc := dSuper[r] * float32(int(ls)-32)
					binary.LittleEndian.PutUint32(panel[pOff+r*4:pOff+(r+1)*4], math.Float32bits(sc))
					qs := wBase[sOff+8+ib*16 : sOff+8+(ib+1)*16]
					for i := 0; i < 16; i++ {
						v := qs[i]
						q[r][i] = byte(KValuesIQ4NL[v&0x0F])
						q[r][16+i] = byte(KValuesIQ4NL[v>>4])
					}
				}
				packPanelInterleave4(panel[pOff+16:], &q)
			}
		}
		return PanelSym32

	case gguf.TypeQ4_K:
		nSB := nBlocks / 8
		for sb := 0; sb < nSB; sb++ {
			var dw, dmin [4]float32
			var sc, mv [4][8]byte
			for r := 0; r < 4; r++ {
				sOff := r*rb + sb*144
				blk := wBase[sOff : sOff+144]
				dw[r] = F16ToF32(binary.LittleEndian.Uint16(blk[0:2]))
				dmin[r] = F16ToF32(binary.LittleEndian.Uint16(blk[2:4]))
				scales := blk[4:16]
				for j := 0; j < 4; j++ {
					sc[r][j] = scales[j] & 63
					mv[r][j] = scales[j+4] & 63
				}
				for j := 4; j < 8; j++ {
					sc[r][j] = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
					mv[r][j] = (scales[j+4] >> 4) | ((scales[j] >> 6) << 4)
				}
			}
			for c := 0; c < 4; c++ {
				for sub := 0; sub < 2; sub++ {
					ib := c*2 + sub
					pOff := (sb*8 + ib) * 160
					for r := 0; r < 4; r++ {
						binary.LittleEndian.PutUint32(panel[pOff+r*4:pOff+(r+1)*4], math.Float32bits(dw[r]*float32(sc[r][ib])))
						binary.LittleEndian.PutUint32(panel[pOff+16+r*4:pOff+16+(r+1)*4], math.Float32bits(-dmin[r]*float32(mv[r][ib])))
						qs := wBase[r*rb+sb*144+16+c*32 : r*rb+sb*144+16+(c+1)*32]
						if sub == 0 {
							for i := 0; i < 32; i++ {
								q[r][i] = qs[i] & 0x0F
							}
						} else {
							for i := 0; i < 32; i++ {
								q[r][i] = qs[i] >> 4
							}
						}
					}
					packPanelInterleave4(panel[pOff+32:], &q)
				}
			}
		}
		return PanelMin32

	case gguf.TypeQ6_K:
		nSB := nBlocks / 8
		for sb := 0; sb < nSB; sb++ {
			var dw [4]float32
			for r := 0; r < 4; r++ {
				sOff := r*rb + sb*210
				dw[r] = F16ToF32(binary.LittleEndian.Uint16(wBase[sOff+208 : sOff+210]))
			}
			for half := 0; half < 2; half++ {
				for qIdx := 0; qIdx < 4; qIdx++ {
					pOff := (sb*8 + half*4 + qIdx) * 160
					for r := 0; r < 4; r++ {
						blk := wBase[r*rb+sb*210 : r*rb+(sb+1)*210]
						scLo := int8(blk[192+half*8+qIdx*2])
						scHi := int8(blk[192+half*8+qIdx*2+1])
						binary.LittleEndian.PutUint32(panel[pOff+r*4:pOff+(r+1)*4], math.Float32bits(dw[r]*float32(scLo)))
						binary.LittleEndian.PutUint32(panel[pOff+16+r*4:pOff+16+(r+1)*4], math.Float32bits(dw[r]*float32(scHi)))
						qlBase := half * 64
						qhBase := 128 + half*32
						for l := 0; l < 32; l++ {
							var qlByte, qhShift byte
							switch qIdx {
							case 0:
								qlByte = blk[qlBase+l] & 0x0F
								qhShift = 0
							case 1:
								qlByte = blk[qlBase+32+l] & 0x0F
								qhShift = 2
							case 2:
								qlByte = blk[qlBase+l] >> 4
								qhShift = 4
							case 3:
								qlByte = blk[qlBase+32+l] >> 4
								qhShift = 6
							}
							qhBits := (blk[qhBase+l] >> qhShift) & 3
							q[r][l] = byte(int8(qlByte|(qhBits<<4)) - 32)
						}
					}
					packPanelInterleave4(panel[pOff+32:], &q)
				}
			}
		}
		return PanelSym16

	case gguf.TypeF16:
		nG8 := nBlocks * 4
		for g := 0; g < nG8; g++ {
			pOff := g * 64
			for r := 0; r < 4; r++ {
				sOff := r*rb + g*16
				copy(panel[pOff+r*16:pOff+(r+1)*16], wBase[sOff:sOff+16])
			}
		}
		return PanelF16

	case gguf.TypeBF16:
		nC4 := nBlocks * 8
		for c := 0; c < nC4; c++ {
			pOff := c * 32
			copy(panel[pOff+0:pOff+8], wBase[0*rb+c*8:0*rb+c*8+8])
			copy(panel[pOff+8:pOff+16], wBase[1*rb+c*8:1*rb+c*8+8])
			copy(panel[pOff+16:pOff+24], wBase[2*rb+c*8:2*rb+c*8+8])
			copy(panel[pOff+24:pOff+32], wBase[3*rb+c*8:3*rb+c*8+8])
		}
		return PanelBF16
	}
	return PanelNone
}

// Panel4xBArgs passes parameters to the fused multi-quad 4xB SMMLA assembly kernels (0 allocs).
// Field offsets are fixed and matched directly by asm_arm64.s.
type Panel4xBArgs struct {
	WPanel         *byte    // 0
	XSMMLA         *byte    // 8
	Dst            *float32 // 16
	Bias           *float32 // 24 (nil if none)
	Res            *float32 // 32 (nil if none)
	QStride        uintptr  // 40 (bytes per 4-token quad = nBlocks * SMMLA4BlockBytes)
	DstStrideBytes uintptr  // 48 (stride in bytes between consecutive token rows in Dst)
	ResStrideBytes uintptr  // 56 (stride in bytes between consecutive token rows in Res)
	NBlocks        int      // 64
	NQuads         int      // 72 (number of 4-token quads >= 1)
}

// GemmPanel4xBSMMLA computes 4 unpacked weight rows against nQuads*4 packed tokens in one
// assembly call, performing 4x4 NEON transpose + optional bias/residual add + direct strided stores!
// Strictly 0 heap allocations!
func GemmPanel4xBSMMLA(
	kind PanelKind,
	wPanel, xSMMLA []byte,
	nBlocks, nQuads int,
	dst []float32, dstStride int,
	bias []float32,
	res []float32, resStride int,
) {
	if nQuads <= 0 || nBlocks <= 0 {
		return
	}
	var biasPtr, resPtr *float32
	if len(bias) >= 4 {
		biasPtr = &bias[0]
	}
	if len(res) >= 4 {
		resPtr = &res[0]
	}
	args := Panel4xBArgs{
		WPanel:         &wPanel[0],
		XSMMLA:         &xSMMLA[0],
		Dst:            &dst[0],
		Bias:           biasPtr,
		Res:            resPtr,
		QStride:        uintptr(nBlocks * SMMLA4BlockBytes),
		DstStrideBytes: uintptr(dstStride * 4),
		ResStrideBytes: uintptr(resStride * 4),
		NBlocks:        nBlocks,
		NQuads:         nQuads,
	}
	switch kind {
	case PanelSym32:
		gemmPanelSym32_4xB_SMMLAAsm(&args)
	case PanelMin32:
		gemmPanelMin32_4xB_SMMLAAsm(&args)
	case PanelSym16:
		gemmPanelSym16_4xB_SMMLAAsm(&args)
	}
}

// GemmPanelF16_4xB computes 4 unpacked F16 weight rows against nQuads*4 transposed FP32 tokens
// using 4x8 NEON FCVTL+FMLA_ELEM_S with exact FP32 accumulation + fused bias/residual + direct store!
// Strictly 0 heap allocations!
func GemmPanelF16_4xB(
	wPanel []byte,
	xF32Quad []float32,
	nBlocks, nQuads int,
	dst []float32, dstStride int,
	bias []float32,
	res []float32, resStride int,
) {
	if nQuads <= 0 || nBlocks <= 0 {
		return
	}
	if ActiveFeatures.HasNEON {
		var biasPtr, resPtr *float32
		if len(bias) >= 4 {
			biasPtr = &bias[0]
		}
		if len(res) >= 4 {
			resPtr = &res[0]
		}
		args := Panel4xBArgs{
			WPanel:         &wPanel[0],
			XSMMLA:         (*byte)(unsafe.Pointer(&xF32Quad[0])),
			Dst:            &dst[0],
			Bias:           biasPtr,
			Res:            resPtr,
			QStride:        uintptr(nBlocks * F32QuadBlockBytes),
			DstStrideBytes: uintptr(dstStride * 4),
			ResStrideBytes: uintptr(resStride * 4),
			NBlocks:        nBlocks,
			NQuads:         nQuads,
		}
		gemmPanelF16_4xB_NEONAsm(&args)
		return
	}
	// Portable Go fallback (exact FP32 accumulation)
	kLen := nBlocks * 32
	qFloats := nBlocks * 128
	hasBias := len(bias) >= 4
	hasRes := len(res) >= 4
	for q := 0; q < nQuads; q++ {
		xq := xF32Quad[q*qFloats:]
		var acc [4][4]float32
		for g := 0; g < kLen/8; g++ {
			pOff := g * 64
			for r := 0; r < 4; r++ {
				for j := 0; j < 8; j++ {
					k := g*8 + j
					wVal := F16ToF32(binary.LittleEndian.Uint16(wPanel[pOff+r*16+j*2 : pOff+r*16+j*2+2]))
					xb := xq[k*4:]
					acc[r][0] += wVal * xb[0]
					acc[r][1] += wVal * xb[1]
					acc[r][2] += wVal * xb[2]
					acc[r][3] += wVal * xb[3]
				}
			}
		}
		for tok := 0; tok < 4; tok++ {
			dRow := dst[(q*4+tok)*dstStride:]
			for r := 0; r < 4; r++ {
				v := acc[r][tok]
				if hasBias {
					v += bias[r]
				}
				if hasRes {
					v += res[(q*4+tok)*resStride+r]
				}
				dRow[r] = v
			}
		}
	}
}

// GemmPanelBF16_4xB computes 4 unpacked BF16 weight rows against nQuads*4 packed BF16 tokens
// using hardware ARMv8.6 BFMMLA (16 BF16 MACs = 32 FLOPs/instr!) + fused bias/residual + direct store!
// Strictly 0 heap allocations!
func GemmPanelBF16_4xB(
	wPanel []byte,
	xBF16Quad []byte,
	nBlocks, nQuads int,
	dst []float32, dstStride int,
	bias []float32,
	res []float32, resStride int,
) {
	if nQuads <= 0 || nBlocks <= 0 {
		return
	}
	if ActiveFeatures.HasARM64BF16 {
		var biasPtr, resPtr *float32
		if len(bias) >= 4 {
			biasPtr = &bias[0]
		}
		if len(res) >= 4 {
			resPtr = &res[0]
		}
		args := Panel4xBArgs{
			WPanel:         &wPanel[0],
			XSMMLA:         &xBF16Quad[0],
			Dst:            &dst[0],
			Bias:           biasPtr,
			Res:            resPtr,
			QStride:        uintptr(nBlocks * BF16QuadBlockBytes),
			DstStrideBytes: uintptr(dstStride * 4),
			ResStrideBytes: uintptr(resStride * 4),
			NBlocks:        nBlocks,
			NQuads:         nQuads,
		}
		gemmPanelBF16_4xB_BFMMLAAsm(&args)
		return
	}
	// Portable Go fallback (exact FP32 accumulation over BF16 operands)
	nC4 := nBlocks * 8
	qBytes := nBlocks * BF16QuadBlockBytes
	hasBias := len(bias) >= 4
	hasRes := len(res) >= 4
	for q := 0; q < nQuads; q++ {
		xq := xBF16Quad[q*qBytes:]
		var acc [4][4]float32
		for c := 0; c < nC4; c++ {
			off := c * 32
			for r := 0; r < 4; r++ {
				for tok := 0; tok < 4; tok++ {
					for j := 0; j < 4; j++ {
						wv := BF16ToF32(binary.LittleEndian.Uint16(wPanel[off+r*8+j*2 : off+r*8+j*2+2]))
						xv := BF16ToF32(binary.LittleEndian.Uint16(xq[off+tok*8+j*2 : off+tok*8+j*2+2]))
						acc[r][tok] += wv * xv
					}
				}
			}
		}
		for tok := 0; tok < 4; tok++ {
			dRow := dst[(q*4+tok)*dstStride:]
			for r := 0; r < 4; r++ {
				v := acc[r][tok]
				if hasBias {
					v += bias[r]
				}
				if hasRes {
					v += res[(q*4+tok)*resStride+r]
				}
				dRow[r] = v
			}
		}
	}
}

// PanelBF16_8xBArgs carries arguments for the double-buffered 8x8 ARMv8.6 BFMMLA GEMM kernel.
type PanelBF16_8xBArgs struct {
	WPanel0        *byte    // 0
	WPanel1        *byte    // 8
	XBF16          *byte    // 16
	Dst0           *float32 // 24
	Dst1           *float32 // 32
	Bias0          *float32 // 40
	Bias1          *float32 // 48
	Res0           *float32 // 56
	Res1           *float32 // 64
	QStride        uintptr  // 72
	DstStrideBytes uintptr  // 80
	ResStrideBytes uintptr  // 88
	NBlocks        int      // 96
	NQuads         int      // 104
}

// GemmPanelBF16_8xB computes 2 unpacked BF16 panels (8 weight rows) against nQuads*4 packed BF16
// tokens simultaneously using 16-accumulator double-buffered ARMv8.6 BFMMLA (32 BFMMLA = 1024 FLOPs
// per 8-K loop iter, 2x fewer activation loads than 4xB!). Strictly 0 heap allocations!
func GemmPanelBF16_8xB(
	wPanel0, wPanel1 []byte,
	xBF16Quad []byte,
	nBlocks, nQuads int,
	dst0, dst1 []float32, dstStride int,
	bias0, bias1 []float32,
	res0, res1 []float32, resStride int,
) {
	if nQuads <= 0 || nBlocks <= 0 {
		return
	}
	if ActiveFeatures.HasARM64BF16 {
		var b0Ptr, b1Ptr, r0Ptr, r1Ptr *float32
		if len(bias0) >= 4 {
			b0Ptr = &bias0[0]
		}
		if len(bias1) >= 4 {
			b1Ptr = &bias1[0]
		}
		if len(res0) >= 4 {
			r0Ptr = &res0[0]
		}
		if len(res1) >= 4 {
			r1Ptr = &res1[0]
		}
		args := PanelBF16_8xBArgs{
			WPanel0:        &wPanel0[0],
			WPanel1:        &wPanel1[0],
			XBF16:          &xBF16Quad[0],
			Dst0:           &dst0[0],
			Dst1:           &dst1[0],
			Bias0:          b0Ptr,
			Bias1:          b1Ptr,
			Res0:           r0Ptr,
			Res1:           r1Ptr,
			QStride:        uintptr(nBlocks * BF16QuadBlockBytes),
			DstStrideBytes: uintptr(dstStride * 4),
			ResStrideBytes: uintptr(resStride * 4),
			NBlocks:        nBlocks,
			NQuads:         nQuads,
		}
		gemmPanelBF16_8xB_BFMMLAAsm(&args)
		return
	}
	GemmPanelBF16_4xB(wPanel0, xBF16Quad, nBlocks, nQuads, dst0, dstStride, bias0, res0, resStride)
	GemmPanelBF16_4xB(wPanel1, xBF16Quad, nBlocks, nQuads, dst1, dstStride, bias1, res1, resStride)
}

// SwiGLUStrided4 computes dst[t*dstStride + 0..3] = (g[t,0..3] / (1 + exp(-g[t,0..3]))) * u[t,0..3]
// for t in [0, nToks) using 4-wide NEON vectorized exp+div (0 allocs).
func SwiGLUStrided4(dst []float32, dstStride int, gBuf, uBuf []float32, nToks int) {
	if nToks <= 0 {
		return
	}
	if ActiveFeatures.HasNEON {
		swigluStrided4Asm(&dst[0], uintptr(dstStride*4), &gBuf[0], &uBuf[0], nToks)
		return
	}
	for t := 0; t < nToks; t++ {
		base := t * 4
		d := dst[t*dstStride:]
		for j := 0; j < 4; j++ {
			g := gBuf[base+j]
			d[j] = (g / (1.0 + FastExpF32(-g))) * uBuf[base+j]
		}
	}
}
