//go:build arm64

#include "asm_arm64_macros.h"

#define ZIP1_4S(vd, vn, vm)  WORD $(0x4E803800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP2_4S(vd, vn, vm)  WORD $(0x4E807800 | ((vm)<<16) | ((vn)<<5) | (vd))

// =========================================================================
// ARM64 Extended ISA Kernels:
//   1. ropeInterleavedFCMAAsm — ARMv8.3 FEAT_FCMA complex RoPE (FCMLA #0 + #90)
//   2. ropeNeoXNeonAsm        — 4-wide NEON NeoX split-half RoPE (Qwen/Llama/Gemma)
//   3. packQ8_0ForSMMLA4Asm   — 100% NEON + SDOT Q8_0 -> SMMLA4 activation packer
//   4. unpackQ8_0ToPanelAsm   — 100% NEON Q8_0 -> PanelSym32 weight unpacker
//   5. matVecF16FHMNR4Asm     — ARMv8.2 FEAT_FHM FMLAL/FMLAL2 4-row FP16 MatVec
//
// NOTE: Never use R18 (Windows/ARM64 TEB)!
// =========================================================================

// func ropeInterleavedFCMAAsm(vec, cosRow, sinRow *float32, nHeads, headDim, rotHalf int)
// Applies interleaved RoPE pairs (2i, 2i+1) using hardware FEAT_FCMA FCMLA #0 + FCMLA #90!
// Processes 2 complex pairs (4 floats) per iteration with ZERO de-interleaving!
TEXT ·ropeInterleavedFCMAAsm(SB), NOSPLIT, $0-48
	MOVD vec+0(FP), R0
	MOVD cosRow+8(FP), R1
	MOVD sinRow+16(FP), R2
	MOVD nHeads+24(FP), R3
	MOVD headDim+32(FP), R4
	MOVD rotHalf+40(FP), R5

	CBZ R3, fcma_done
	CBZ R5, fcma_done
	LSL $2, R4, R4 // headStrideBytes = headDim * 4

fcma_head:
	MOVD R0, R8  // hv
	MOVD R1, R9  // cos
	MOVD R2, R10 // sin
	MOVD R5, R11 // remaining pairs

fcma_pair4:
	CMP $4, R11
	BLT fcma_pair2
	// 4 complex pairs = 8 floats (2 x V.4S) in parallel!
	VLD1   (R8), [V0.S4, V1.S4]
	VLD1.P 16(R9), [V2.S4]      // c0, c1, c2, c3
	VLD1.P 16(R10), [V3.S4]     // s0, s1, s2, s3
	ZIP1_4S(4, 2, 3)            // [c0, s0, c1, s1]
	ZIP2_4S(5, 2, 3)            // [c2, s2, c3, s3]
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	FCMLA_4S_0(6, 0, 4)
	FCMLA_4S_0(7, 1, 5)
	FCMLA_4S_90(6, 0, 4)
	FCMLA_4S_90(7, 1, 5)
	VST1.P [V6.S4, V7.S4], 32(R8)
	SUB    $4, R11, R11
	B      fcma_pair4

fcma_pair2:
	CMP $2, R11
	BLT fcma_next_head
	VLD1    (R8), [V0.S4]
	FMOVD.P 8(R9), F2           // [c0, c1]
	FMOVD.P 8(R10), F3          // [s0, s1]
	ZIP1_4S(4, 2, 3)            // [c0, s0, c1, s1]
	VEOR V6.B16, V6.B16, V6.B16
	FCMLA_4S_0(6, 0, 4)
	FCMLA_4S_90(6, 0, 4)
	VST1.P [V6.S4], 16(R8)
	SUB    $2, R11, R11
	B      fcma_pair2

fcma_next_head:
	ADD  R4, R0, R0
	SUBS $1, R3, R3
	BNE  fcma_head

fcma_done:
	RET

// func ropeNeoXNeonAsm(vec, cosRow, sinRow *float32, nHeads, headDim, rotHalf int)
// Applies NeoX split-half RoPE pairs (i, i+rotHalf) in 4-wide NEON (8 floats/iter)!
TEXT ·ropeNeoXNeonAsm(SB), NOSPLIT, $0-48
	MOVD vec+0(FP), R0
	MOVD cosRow+8(FP), R1
	MOVD sinRow+16(FP), R2
	MOVD nHeads+24(FP), R3
	MOVD headDim+32(FP), R4
	MOVD rotHalf+40(FP), R5

	CBZ R3, neox_done
	CBZ R5, neox_done
	LSL $2, R4, R4 // headStrideBytes = headDim * 4
	LSL $2, R5, R6 // halfBytes = rotHalf * 4

neox_head:
	MOVD R0, R8      // lo = hv[0..]
	ADD  R6, R0, R12 // hi = hv[half..]
	MOVD R1, R9      // cos
	MOVD R2, R10     // sin
	MOVD R5, R11     // remaining half elements

neox_loop4:
	CMP  $4, R11
	BLT  neox_next_head
	VLD1   (R8), [V0.S4]        // x0
	VLD1   (R12), [V1.S4]       // x1
	VLD1.P 16(R9), [V2.S4]      // c
	VLD1.P 16(R10), [V3.S4]     // s

	// out0 = x0*c - x1*s; out1 = x0*s + x1*c
	VFMUL V2.S4, V0.S4, V4.S4   // x0*c
	FMLS_4S(4, 1, 3)            // x0*c - x1*s
	VFMUL V3.S4, V0.S4, V5.S4   // x0*s
	VFMLA V2.S4, V1.S4, V5.S4   // x0*s + x1*c

	VST1.P [V4.S4], 16(R8)
	VST1.P [V5.S4], 16(R12)
	SUB    $4, R11, R11
	B      neox_loop4

neox_next_head:
	ADD  R4, R0, R0
	SUBS $1, R3, R3
	BNE  neox_head

neox_done:
	RET

// =========================================================================
// func packQ8_0ForSMMLA4Asm(x0, x1, x2, x3, dst *byte, nBlocks int)
// 100% NEON + SDOT packer for 4 Q8_0 activation vectors -> 160B/block SMMLA4 layout:
//   [0..15]   f32 d[0..3]
//   [16..31]  f32 sumX[0..3] = d[t] * sum(q[t][0..31])  (computed via SDOT against all-1s!)
//   [32..95]  X01 (4 x 16B interleaved 8B chunks of t0, t1 via ZIP1_2D/ZIP2_2D)
//   [96..159] X23 (4 x 16B interleaved 8B chunks of t2, t3 via ZIP1_2D/ZIP2_2D)
// =========================================================================
TEXT ·packQ8_0ForSMMLA4Asm(SB), NOSPLIT, $0-48
	MOVD x0+0(FP), R0
	MOVD x1+8(FP), R1
	MOVD x2+16(FP), R2
	MOVD x3+24(FP), R3
	MOVD dst+32(FP), R4
	MOVD nBlocks+40(FP), R5

	CBZ   R5, pq8_done
	VMOVI $1, V30.B16 // all-1s for SDOT int8 horizontal sum!

pq8_loop:
	// Load 4 FP16 scales -> convert to 4 FP32 in V20.S4 and store dst[0..15]
	VLD1.P 2(R0), V20.H[0]
	VLD1.P 2(R1), V20.H[1]
	VLD1.P 2(R2), V20.H[2]
	VLD1.P 2(R3), V20.H[3]
	FCVTL_4S(20, 20)
	VST1.P [V20.S4], 16(R4)

	// Load all 4 x 32B int8 vectors
	VLD1.P 32(R0), [V0.B16, V1.B16]
	VLD1.P 32(R1), [V2.B16, V3.B16]
	VLD1.P 32(R2), [V4.B16, V5.B16]
	VLD1.P 32(R3), [V6.B16, V7.B16]

	// Compute sum(q0..3) using 8 SDOTs against all-1s -> 4 int32 lanes -> f32 * d -> store dst[16..31]
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	SDOT(16, 0, 30); SDOT(16, 1, 30)
	SDOT(17, 2, 30); SDOT(17, 3, 30)
	SDOT(18, 4, 30); SDOT(18, 5, 30)
	SDOT(19, 6, 30); SDOT(19, 7, 30)
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	VFMUL V20.S4, V16.S4, V16.S4
	VST1.P [V16.S4], 16(R4)

	// Interleave X01 (8B chunks of t0, t1) -> store 64B dst[32..95]
	ZIP1_2D(8, 0, 2)
	ZIP2_2D(9, 0, 2)
	ZIP1_2D(10, 1, 3)
	ZIP2_2D(11, 1, 3)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R4)

	// Interleave X23 (8B chunks of t2, t3) -> store 64B dst[96..159]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R4)

	SUBS $1, R5, R5
	BNE  pq8_loop

pq8_done:
	RET

// =========================================================================
// func unpackQ8_0ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)
// 100% NEON Q8_0 (4 strided rows, 34B/blk) -> PanelSym32 (144B/blk) unpacker!
// =========================================================================
TEXT ·unpackQ8_0ToPanelAsm(SB), NOSPLIT, $0-32
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD panel+16(FP), R2
	MOVD nBlocks+24(FP), R3

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

uq8_loop:
	CBZ  R3, uq8_done
	PRFM 272(R0), PLDL1KEEP
	PRFM 272(R5), PLDL1KEEP
	PRFM 272(R6), PLDL1KEEP
	PRFM 272(R7), PLDL1KEEP

	VLD1.P 2(R0), V20.H[0]
	VLD1.P 2(R5), V20.H[1]
	VLD1.P 2(R6), V20.H[2]
	VLD1.P 2(R7), V20.H[3]
	FCVTL_4S(20, 20)
	VST1.P [V20.S4], 16(R2)

	// Pair (row 0, row 1)
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VLD1.P 32(R5), [V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	// Pair (row 2, row 3)
	VLD1.P 32(R6), [V4.B16, V5.B16]
	VLD1.P 32(R7), [V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	SUBS $1, R3, R3
	BNE  uq8_loop

uq8_done:
	RET

// =========================================================================
// func matVecF16FHMNR4Asm(wBase *byte, wStride uintptr, xF16 *uint16, out *float32, k int)
// 4-row shared-x FP16 MatVec using ARMv8.2 FEAT_FHM (FMLAL / FMLAL2 -> FP32)!
// Eliminates all 8 FCVTL/FCVTL2 widenings per 8 elements AND halves X load bandwidth!
// =========================================================================
TEXT ·matVecF16FHMNR4Asm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD xF16+16(FP), R2
	MOVD out+24(FP), R3
	MOVD k+32(FP), R4

	ADD R1, R0, R5
	ADD R1, R5, R6
	ADD R1, R6, R7

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16

f16fhm_16:
	CMP  $16, R4
	BLT  f16fhm_8
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R5), PLDL1KEEP
	PRFM 256(R6), PLDL1KEEP
	PRFM 256(R7), PLDL1KEEP

	VLD1.P 32(R2), [V16.H8, V17.H8]
	VLD1.P 32(R0), [V20.H8, V21.H8]
	VLD1.P 32(R5), [V22.H8, V23.H8]
	VLD1.P 32(R6), [V24.H8, V25.H8]
	VLD1.P 32(R7), [V26.H8, V27.H8]

	FMLAL_4S(0, 20, 16); FMLAL2_4S(4, 20, 16)
	FMLAL_4S(1, 22, 16); FMLAL2_4S(5, 22, 16)
	FMLAL_4S(2, 24, 16); FMLAL2_4S(6, 24, 16)
	FMLAL_4S(3, 26, 16); FMLAL2_4S(7, 26, 16)

	FMLAL_4S(0, 21, 17); FMLAL2_4S(4, 21, 17)
	FMLAL_4S(1, 23, 17); FMLAL2_4S(5, 23, 17)
	FMLAL_4S(2, 25, 17); FMLAL2_4S(6, 25, 17)
	FMLAL_4S(3, 27, 17); FMLAL2_4S(7, 27, 17)

	SUB  $16, R4, R4
	B    f16fhm_16

f16fhm_8:
	CMP  $8, R4
	BLT  f16fhm_red
	VLD1.P 16(R2), [V16.H8]
	VLD1.P 16(R0), [V20.H8]
	VLD1.P 16(R5), [V22.H8]
	VLD1.P 16(R6), [V24.H8]
	VLD1.P 16(R7), [V26.H8]

	FMLAL_4S(0, 20, 16); FMLAL2_4S(4, 20, 16)
	FMLAL_4S(1, 22, 16); FMLAL2_4S(5, 22, 16)
	FMLAL_4S(2, 24, 16); FMLAL2_4S(6, 24, 16)
	FMLAL_4S(3, 26, 16); FMLAL2_4S(7, 26, 16)

	SUB  $8, R4, R4
	B    f16fhm_8

f16fhm_red:
	VFADD  V4.S4, V0.S4, V0.S4
	VFADD  V5.S4, V1.S4, V1.S4
	VFADD  V6.S4, V2.S4, V2.S4
	VFADD  V7.S4, V3.S4, V3.S4
	VFADDP V1.S4, V0.S4, V0.S4
	VFADDP V3.S4, V2.S4, V2.S4
	VFADDP V2.S4, V0.S4, V0.S4
	VST1   [V0.S4], (R3)
	RET

// =========================================================================
// func rmsNormQuantQ8_0Asm(dstQ8 *byte, x, w *float32, n int, eps float32)
// Single-pass fused RMSNorm + Q8_0 quantization (n multiple of 32):
//   - Pass 1: 4-way NEON sumSq(x) -> invRMS = 1 / sqrt(sumSq/n + eps)
//   - Pass 2: normalizes 32 floats in V0..V7, computes amax + Q8_0 directly in registers!
// Eliminates intermediate float32 xb store + re-read completely!
// =========================================================================
TEXT ·rmsNormQuantQ8_0Asm(SB), NOSPLIT, $0-36
	MOVD  dstQ8+0(FP), R0
	MOVD  x+8(FP), R1
	MOVD  w+16(FP), R2
	MOVD  n+24(FP), R3
	FMOVS eps+32(FP), F26

	LSR  $5, R3, R4 // nBlocks = n / 32
	CBZ  R4, rnq_done

	// Pass 1: 4-way NEON sumSq over x[0..n)
	MOVD R1, R5
	MOVD R4, R6
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

rnq_sq_loop:
	VLD1.P 64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFMLA  V4.S4, V4.S4, V0.S4
	VFMLA  V5.S4, V5.S4, V1.S4
	VFMLA  V6.S4, V6.S4, V2.S4
	VFMLA  V7.S4, V7.S4, V3.S4
	VLD1.P 64(R5), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFMLA  V4.S4, V4.S4, V0.S4
	VFMLA  V5.S4, V5.S4, V1.S4
	VFMLA  V6.S4, V6.S4, V2.S4
	VFMLA  V7.S4, V7.S4, V3.S4
	SUBS   $1, R6, R6
	BNE    rnq_sq_loop

	VFADD  V1.S4, V0.S4, V0.S4
	VFADD  V3.S4, V2.S4, V2.S4
	VFADD  V2.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S2, V0.S2, V0.S2 // F0 = sumSq

	// invRMS = float32(1.0 / math.Sqrt(float64(sumSq)/float64(n) + float64(eps)))
	// Computed in FP64 so output is 100% bit-exact with RMSNormF32 + QuantizeQ8_0!
	// Note Go ARM64 assembler naming: FCVTSD = S->D (single to double), FCVTDS = D->S (double to single).
	FCVTSD  F0, F0             // D0 = float64(sumSq)
	SCVTFD  R3, F1             // D1 = float64(n)
	FDIVD   F1, F0, F0         // D0 = sumSq / n
	FCVTSD  F26, F2            // D2 = float64(eps)
	FADDD   F2, F0, F0         // D0 = meanSq + eps
	FSQRTD  F0, F0             // D0 = sqrt(meanSq + eps)
	FMOVD   $1.0, F27          // D27 = 1.0
	FDIVD   F0, F27, F27       // D27 = 1.0 / sqrt(...)
	FCVTDS  F27, F27           // S27 = float32(invRMS)
	VDUP    V27.S[0], V27.S4

	// Preload Q8_0 constants: F28=1/127, F29=127, F30=0
	MOVW  $0x3C010204, R10
	FMOVS R10, F28
	MOVW  $0x42FE0000, R10
	FMOVS R10, F29
	FMOVS $0.0, F30

	// Pass 2: fuse RMSNorm(x, w, invRMS) + Q8_0 quantize per 32-float block in registers!
rnq_blk_loop:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R2), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMUL  V27.S4, V0.S4, V0.S4
	VFMUL  V27.S4, V1.S4, V1.S4
	VFMUL  V27.S4, V2.S4, V2.S4
	VFMUL  V27.S4, V3.S4, V3.S4
	VFMUL  V8.S4, V0.S4, V0.S4
	VFMUL  V9.S4, V1.S4, V1.S4
	VFMUL  V10.S4, V2.S4, V2.S4
	VFMUL  V11.S4, V3.S4, V3.S4

	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R2), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMUL  V27.S4, V4.S4, V4.S4
	VFMUL  V27.S4, V5.S4, V5.S4
	VFMUL  V27.S4, V6.S4, V6.S4
	VFMUL  V27.S4, V7.S4, V7.S4
	VFMUL  V8.S4, V4.S4, V4.S4
	VFMUL  V9.S4, V5.S4, V5.S4
	VFMUL  V10.S4, V6.S4, V6.S4
	VFMUL  V11.S4, V7.S4, V7.S4

	// amax = max(|V0..V7|)
	VFABS V0.S4, V16.S4
	VFABS V1.S4, V17.S4
	VFABS V2.S4, V18.S4
	VFABS V3.S4, V19.S4
	VFABS V4.S4, V20.S4
	VFABS V5.S4, V21.S4
	VFABS V6.S4, V22.S4
	VFABS V7.S4, V23.S4

	VFMAXNM V17.S4, V16.S4, V16.S4
	VFMAXNM V19.S4, V18.S4, V18.S4
	VFMAXNM V21.S4, V20.S4, V20.S4
	VFMAXNM V23.S4, V22.S4, V22.S4
	VFMAXNM V18.S4, V16.S4, V16.S4
	VFMAXNM V22.S4, V20.S4, V20.S4
	VFMAXNM V20.S4, V16.S4, V16.S4
	VFMAXNMV V16.S4, V16

	FMULS F28, F16, F17
	FCMPS F30, F16
	BEQ   rnq_zero_scale
	FDIVS F16, F29, F18
	B     rnq_have_scale
rnq_zero_scale:
	FMOVS F30, F18
rnq_have_scale:
	// Convert F17 (fp32 d) -> H17 (fp16 d) and store 2B scale
	WORD   $(0x1E23C000 | (17<<5) | 17)
	VST1.P V17.H[0], 2(R0)

	VDUP  V18.S[0], V18.S4
	VFMUL V18.S4, V0.S4, V0.S4
	VFMUL V18.S4, V1.S4, V1.S4
	VFMUL V18.S4, V2.S4, V2.S4
	VFMUL V18.S4, V3.S4, V3.S4
	VFMUL V18.S4, V4.S4, V4.S4
	VFMUL V18.S4, V5.S4, V5.S4
	VFMUL V18.S4, V6.S4, V6.S4
	VFMUL V18.S4, V7.S4, V7.S4

	FCVTNS_4S(0, 0); FCVTNS_4S(1, 1); FCVTNS_4S(2, 2); FCVTNS_4S(3, 3)
	FCVTNS_4S(4, 4); FCVTNS_4S(5, 5); FCVTNS_4S(6, 6); FCVTNS_4S(7, 7)

	SQXTN_4H(0, 0); SQXTN2_8H(0, 1)
	SQXTN_4H(2, 2); SQXTN2_8H(2, 3)
	SQXTN_4H(4, 4); SQXTN2_8H(4, 5)
	SQXTN_4H(6, 6); SQXTN2_8H(6, 7)

	SQXTN_8B(0, 0); SQXTN2_16B(0, 2)
	SQXTN_8B(1, 4); SQXTN2_16B(1, 6)

	VST1.P [V0.B16, V1.B16], 32(R0)

	SUBS $1, R4, R4
	BNE  rnq_blk_loop

rnq_done:
	RET

// =========================================================================
// func argMaxF32Asm(x *float32, n int) int
// Branch-predicted 16-wide NEON ArgMax over x[0..n) (n >= 1):
//   - Scans 16 floats (64B) per iteration using VFMAXNM + VFMAXNMV
//   - Only enters scalar 16-elem update when blockMax > bestVal (~ln(n) times!)
//   - Preserves exact lowest-index tie-breaking and NaN safety.
// =========================================================================
TEXT ·argMaxF32Asm(SB), NOSPLIT, $0-24
	MOVD x+0(FP), R0
	MOVD n+8(FP), R1

	FMOVS (R0), F0 // bestVal = x[0]
	MOVD  $0, R2   // bestIdx = 0
	MOVD  $0, R3   // curIdx = 0

	// 16-wide NEON scan (64B/iter, prefetch 256B ahead)
amx_loop16:
	SUB  R3, R1, R4
	CMP  $16, R4
	BLT  amx_tail
	PRFM 256(R0), PLDL1KEEP
	VLD1 (R0), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFMAXNM  V5.S4, V4.S4, V8.S4
	VFMAXNM  V7.S4, V6.S4, V9.S4
	VFMAXNM  V9.S4, V8.S4, V8.S4
	VFMAXNMV V8.S4, V8 // F8 = max of 16 floats
	FCMPS    F0, F8    // compare F8 vs bestVal (F0)
	BGT      amx_update16
amx_next16:
	ADD  $64, R0, R0
	ADD  $16, R3, R3
	B    amx_loop16

amx_update16:
	// Rare path (~ln(n) times): scan the 16 floats at R0 for exact first max index
	MOVD R0, R5
	MOVD R3, R6
	MOVD $16, R7
amx_u16_loop:
	FMOVS.P 4(R5), F9
	FCMPS   F0, F9
	BLE     amx_u16_skip
	FMOVS   F9, F0
	MOVD    R6, R2
amx_u16_skip:
	ADD  $1, R6, R6
	SUBS $1, R7, R7
	BNE  amx_u16_loop
	B    amx_next16

amx_tail:
	CMP  R1, R3
	BGE  amx_done
	FMOVS.P 4(R0), F9
	FCMPS   F0, F9
	BLE     amx_tail_skip
	FMOVS   F9, F0
	MOVD    R3, R2
amx_tail_skip:
	ADD  $1, R3, R3
	B    amx_tail

amx_done:
	MOVD R2, ret+16(FP)
	RET

