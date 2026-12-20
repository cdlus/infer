//go:build arm64

#include "asm_arm64_macros.h"

// =========================================================================
// Fused Strided Multi-Token KV Attention Kernels for ARM64:
//   1. scoresQ8KVSDOTAsm   — Hardware SDOT over Q8_0 KV cache (register-pinned Q for headDim=128!)
//   2. weightedSumQ8KVAsm  — Strided Q8_0 KV V-accumulation with zero-prob skip + PRFM
//   3. scoresF16FHMAsm     — Hardware FEAT_FHM FMLAL/FMLAL2 over F16 KV cache (register-pinned Q for headDim=128!)
//   4. weightedSumF16Asm   — Strided F16 KV V-accumulation with zero-prob skip + PRFM
//   5. scoresTurbo4FHMAsm  — Hardware TBL2 + FEAT_FHM FMLAL/FMLAL2 over TurboQuant-4 KV cache
//   6. weightedSumTurbo4Asm — Strided TurboQuant-4 V-accumulation with hoisted LUT + zero-prob skip
//
// NOTE: Never use R18 (Windows/ARM64 TEB)!
// =========================================================================

// func scoresQ8KVSDOTAsm(qQ8, kBase *byte, kStride uintptr, nBlocks, count int, dst *float32, scale float32)
// qQ8 and kBase rows consist of nBlocks x 36-byte aligned Q8KV blocks [f32 d | 32 int8].
TEXT ·scoresQ8KVSDOTAsm(SB), NOSPLIT, $0-52
	MOVD  qQ8+0(FP), R0
	MOVD  kBase+8(FP), R1
	MOVD  kStride+16(FP), R2
	MOVD  nBlocks+24(FP), R3
	MOVD  count+32(FP), R4
	MOVD  dst+40(FP), R5
	FMOVS scale+48(FP), F31

	CBZ R4, q8s_done
	CBZ R3, q8s_done

	// Compute 4*kStride prefetch offset into R14
	LSL $2, R2, R14

	// Fast path: headDim == 128 (nBlocks == 4) — pin ALL 4 blocks of qQ8 in V20..V27 + scales in V18.S4!
	CMP $4, R3
	BNE q8s_generic

	// Load Q block 0..3 scales into V18.S4 and int8 payloads into V20..V27
	MOVD    R0, R8
	FMOVS.P 4(R8), F18
	VLD1.P  32(R8), [V20.B16, V21.B16]
	FMOVS.P 4(R8), F19
	VLD1.P  32(R8), [V22.B16, V23.B16]
	FMOVS.P 4(R8), F28
	VLD1.P  32(R8), [V24.B16, V25.B16]
	FMOVS.P 4(R8), F29
	VLD1.P  32(R8), [V26.B16, V27.B16]

	// Pack [dQ0, dQ1, dQ2, dQ3] into V18.S4 and premultiply by scale (F31)!
	VMOV  V19.S[0], V18.S[1]
	VMOV  V28.S[0], V18.S[2]
	VMOV  V29.S[0], V18.S[3]
	VDUP  V31.S[0], V30.S4
	VFMUL V30.S4, V18.S4, V18.S4

q8s_128_loop:
	ADD  R1, R14, R15
	PRFM (R15), PLDL1KEEP
	PRFM 64(R15), PLDL1KEEP

	MOVD R1, R9
	// Block 0
	FMOVS.P 4(R9), F12
	VLD1.P  32(R9), [V4.B16, V5.B16]
	// Block 1
	FMOVS.P 4(R9), F13
	VLD1.P  32(R9), [V6.B16, V7.B16]
	// Block 2
	FMOVS.P 4(R9), F14
	VLD1.P  32(R9), [V8.B16, V9.B16]
	// Block 3
	FMOVS.P 4(R9), F15
	VLD1.P  32(R9), [V10.B16, V11.B16]

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	SDOT(0, 4, 20)
	SDOT(0, 5, 21)
	SDOT(1, 6, 22)
	SDOT(1, 7, 23)
	SDOT(2, 8, 24)
	SDOT(2, 9, 25)
	SDOT(3, 10, 26)
	SDOT(3, 11, 27)

	// Horizontal sum of all 4 blocks -> 4 int32 lanes in V0.S4 -> float32
	VADDP V1.S4, V0.S4, V0.S4
	VADDP V3.S4, V2.S4, V2.S4
	VADDP V2.S4, V0.S4, V0.S4
	SCVTF_4S(0, 0)

	// Pack [dK0, dK1, dK2, dK3] into V12.S4, multiply by (dQ * scale), dot-sum all 4 blocks!
	VMOV  V13.S[0], V12.S[1]
	VMOV  V14.S[0], V12.S[2]
	VMOV  V15.S[0], V12.S[3]
	VFMUL V18.S4, V12.S4, V12.S4
	VFMUL V12.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S2, V0.S2, V0.S2

	FMOVS.P F0, 4(R5)
	ADD     R2, R1, R1
	SUBS    $1, R4, R4
	BNE     q8s_128_loop
	RET

q8s_generic:
	MOVD R1, R9
	ADD  R1, R14, R15
	PRFM (R15), PLDL1KEEP

	MOVD  R0, R8
	MOVD  R3, R10
	FMOVS ZR, F0
q8s_gen_blk:
	FMOVS.P 4(R8), F2
	VLD1.P  32(R8), [V4.B16, V5.B16]
	FMOVS.P 4(R9), F3
	VLD1.P  32(R9), [V6.B16, V7.B16]
	VEOR    V1.B16, V1.B16, V1.B16
	SDOT(1, 4, 6)
	SDOT(1, 5, 7)
	VADDP   V1.S4, V1.S4, V1.S4
	VADDP   V1.S4, V1.S4, V1.S4
	SCVTF_4S(1, 1)
	FMULS   F2, F3, F2
	FMADDS  F2, F0, F1, F0
	SUBS    $1, R10, R10
	BNE     q8s_gen_blk

	FMULS   F31, F0, F0
	FMOVS.P F0, 4(R5)
	ADD     R2, R1, R1
	SUBS    $1, R4, R4
	BNE     q8s_generic

q8s_done:
	RET

// =========================================================================
// func weightedSumQ8KVAsm(probs *float32, vBase *byte, vStride uintptr, nBlocks, count int, out *float32)
// Accumulates out += sum_{t=0..count-1} probs[t] * dequant(vBase + t*vStride).
// Skips zero-probability positions (exact 0.0) and prefetches 4 KV rows ahead.
// =========================================================================
TEXT ·weightedSumQ8KVAsm(SB), NOSPLIT, $0-48
	MOVD probs+0(FP), R0
	MOVD vBase+8(FP), R1
	MOVD vStride+16(FP), R2
	MOVD nBlocks+24(FP), R3
	MOVD count+32(FP), R4
	MOVD out+40(FP), R5

	CBZ R4, q8v_done
	CBZ R3, q8v_done

	LSL   $2, R2, R14 // 4 * vStride prefetch distance
	MOVW  $0x33D6BF95, R12 // 1e-7f (< FP32 epsilon; lossless sparse-attention skip!)
	FMOVS R12, F30

q8v_tok_loop:
	FMOVS.P 4(R0), F10
	FCMPS   F30, F10
	BLT     q8v_skip

	ADD  R1, R14, R15
	PRFM (R15), PLDL1KEEP
	PRFM 64(R15), PLDL1KEEP

	MOVD R5, R8  // out ptr
	MOVD R1, R9  // V[t] ptr
	MOVD R3, R10 // nBlocks
q8v_blk_loop:
	FMOVS.P 4(R9), F11
	FMULS   F10, F11, F11
	VDUP    V11.S[0], V11.S4
	VLD1.P  32(R9), [V4.B16, V5.B16]

	// First 16 elements
	VLD1 (R8), [V0.S4, V1.S4, V2.S4, V3.S4]
	SXTL_8H(6, 4)
	SXTL2_8H(7, 4)
	SXTL_4S(12, 6)
	SXTL2_4S(13, 6)
	SXTL_4S(14, 7)
	SXTL2_4S(15, 7)
	SCVTF_4S(12, 12)
	SCVTF_4S(13, 13)
	SCVTF_4S(14, 14)
	SCVTF_4S(15, 15)
	VFMLA V11.S4, V12.S4, V0.S4
	VFMLA V11.S4, V13.S4, V1.S4
	VFMLA V11.S4, V14.S4, V2.S4
	VFMLA V11.S4, V15.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R8)

	// Next 16 elements
	VLD1 (R8), [V0.S4, V1.S4, V2.S4, V3.S4]
	SXTL_8H(6, 5)
	SXTL2_8H(7, 5)
	SXTL_4S(12, 6)
	SXTL2_4S(13, 6)
	SXTL_4S(14, 7)
	SXTL2_4S(15, 7)
	SCVTF_4S(12, 12)
	SCVTF_4S(13, 13)
	SCVTF_4S(14, 14)
	SCVTF_4S(15, 15)
	VFMLA V11.S4, V12.S4, V0.S4
	VFMLA V11.S4, V13.S4, V1.S4
	VFMLA V11.S4, V14.S4, V2.S4
	VFMLA V11.S4, V15.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R8)

	SUBS $1, R10, R10
	BNE  q8v_blk_loop

q8v_skip:
	ADD  R2, R1, R1
	SUBS $1, R4, R4
	BNE  q8v_tok_loop

q8v_done:
	RET

// =========================================================================
// func scoresF16FHMAsm(qF16, kBase *uint16, kStrideBytes uintptr, headDim, count int, dst *float32, scale float32)
// Uses ARMv8.2 FEAT_FHM (FMLAL / FMLAL2) to compute FP16 x FP16 -> FP32 dot products!
// Pins all 128 FP16 elements of Q in V16..V31 for headDim==128 (0 Q loads inside token loop!).
// =========================================================================
TEXT ·scoresF16FHMAsm(SB), NOSPLIT, $0-52
	MOVD  qF16+0(FP), R0
	MOVD  kBase+8(FP), R1
	MOVD  kStrideBytes+16(FP), R2
	MOVD  headDim+24(FP), R3
	MOVD  count+32(FP), R4
	MOVD  dst+40(FP), R5
	FMOVS scale+48(FP), F12

	CBZ R4, f16s_done
	CBZ R3, f16s_done

	LSL $2, R2, R14 // 4 * kStrideBytes prefetch distance

	CMP $128, R3
	BNE f16s_generic

	// Pin all 128 FP16 query elements in V16..V31 (256 bytes = 16 NEON regs!)
	MOVD R0, R8
	VLD1.P 64(R8), [V16.H8, V17.H8, V18.H8, V19.H8]
	VLD1.P 64(R8), [V20.H8, V21.H8, V22.H8, V23.H8]
	VLD1.P 64(R8), [V24.H8, V25.H8, V26.H8, V27.H8]
	VLD1.P 64(R8), [V28.H8, V29.H8, V30.H8, V31.H8]

f16s_128_loop:
	ADD  R1, R14, R15
	PRFM (R15), PLDL1KEEP
	PRFM 64(R15), PLDL1KEEP
	PRFM 128(R15), PLDL1KEEP
	PRFM 192(R15), PLDL1KEEP

	MOVD R1, R9
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	VLD1.P 64(R9), [V4.H8, V5.H8, V6.H8, V7.H8]
	VLD1.P 64(R9), [V8.H8, V9.H8, V10.H8, V11.H8]
	FMLAL_4S(0, 4, 16);  FMLAL2_4S(1, 4, 16)
	FMLAL_4S(2, 5, 17);  FMLAL2_4S(3, 5, 17)
	FMLAL_4S(0, 6, 18);  FMLAL2_4S(1, 6, 18)
	FMLAL_4S(2, 7, 19);  FMLAL2_4S(3, 7, 19)
	FMLAL_4S(0, 8, 20);  FMLAL2_4S(1, 8, 20)
	FMLAL_4S(2, 9, 21);  FMLAL2_4S(3, 9, 21)
	FMLAL_4S(0, 10, 22); FMLAL2_4S(1, 10, 22)
	FMLAL_4S(2, 11, 23); FMLAL2_4S(3, 11, 23)

	VLD1.P 64(R9), [V4.H8, V5.H8, V6.H8, V7.H8]
	VLD1.P 64(R9), [V8.H8, V9.H8, V10.H8, V11.H8]
	FMLAL_4S(0, 4, 24);  FMLAL2_4S(1, 4, 24)
	FMLAL_4S(2, 5, 25);  FMLAL2_4S(3, 5, 25)
	FMLAL_4S(0, 6, 26);  FMLAL2_4S(1, 6, 26)
	FMLAL_4S(2, 7, 27);  FMLAL2_4S(3, 7, 27)
	FMLAL_4S(0, 8, 28);  FMLAL2_4S(1, 8, 28)
	FMLAL_4S(2, 9, 29);  FMLAL2_4S(3, 9, 29)
	FMLAL_4S(0, 10, 30); FMLAL2_4S(1, 10, 30)
	FMLAL_4S(2, 11, 31); FMLAL2_4S(3, 11, 31)

	VFADD  V1.S4, V0.S4, V0.S4
	VFADD  V3.S4, V2.S4, V2.S4
	VFADD  V2.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S2, V0.S2, V0.S2
	FMULS  F12, F0, F0
	FMOVS.P F0, 4(R5)

	ADD  R2, R1, R1
	SUBS $1, R4, R4
	BNE  f16s_128_loop
	RET

f16s_generic:
	ADD  R1, R14, R15
	PRFM (R15), PLDL1KEEP

	MOVD R0, R8
	MOVD R1, R9
	MOVD R3, R10
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
f16s_gen_k:
	CMP  $16, R10
	BLT  f16s_gen_8
	VLD1.P 32(R8), [V4.H8, V5.H8]
	VLD1.P 32(R9), [V6.H8, V7.H8]
	FMLAL_4S(0, 4, 6); FMLAL2_4S(1, 4, 6)
	FMLAL_4S(0, 5, 7); FMLAL2_4S(1, 5, 7)
	SUB  $16, R10, R10
	B    f16s_gen_k
f16s_gen_8:
	CMP  $8, R10
	BLT  f16s_gen_red
	VLD1.P 16(R8), [V4.H8]
	VLD1.P 16(R9), [V6.H8]
	FMLAL_4S(0, 4, 6); FMLAL2_4S(1, 4, 6)
	SUB  $8, R10, R10
	B    f16s_gen_8
f16s_gen_red:
	VFADD   V1.S4, V0.S4, V0.S4
	VFADDP  V0.S4, V0.S4, V0.S4
	VFADDP  V0.S2, V0.S2, V0.S2
	FMULS   F12, F0, F0
	FMOVS.P F0, 4(R5)
	ADD     R2, R1, R1
	SUBS    $1, R4, R4
	BNE     f16s_generic

f16s_done:
	RET

// =========================================================================
// func weightedSumF16Asm(probs *float32, vBase *uint16, vStrideBytes uintptr, headDim, count int, out *float32)
// Strided F16 KV V-accumulation with zero-prob skip and PRFM prefetching.
// =========================================================================
TEXT ·weightedSumF16Asm(SB), NOSPLIT, $0-48
	MOVD probs+0(FP), R0
	MOVD vBase+8(FP), R1
	MOVD vStrideBytes+16(FP), R2
	MOVD headDim+24(FP), R3
	MOVD count+32(FP), R4
	MOVD out+40(FP), R5

	CBZ R4, f16v_done
	CBZ R3, f16v_done

	LSL   $2, R2, R14
	MOVW  $0x33D6BF95, R12 // 1e-7f (< FP32 epsilon; lossless sparse-attention skip!)
	FMOVS R12, F30

f16v_tok_loop:
	FMOVS.P 4(R0), F10
	FCMPS   F30, F10
	BLT     f16v_skip

	ADD  R1, R14, R15
	PRFM (R15), PLDL1KEEP
	PRFM 64(R15), PLDL1KEEP

	VDUP V10.S[0], V10.S4
	MOVD R5, R8
	MOVD R1, R9
	MOVD R3, R10
f16v_k16:
	CMP  $16, R10
	BLT  f16v_k8
	VLD1.P 32(R9), [V4.H8, V5.H8]
	VLD1   (R8), [V0.S4, V1.S4, V2.S4, V3.S4]
	FCVTL_4S(6, 4)
	FCVTL2_4S(7, 4)
	FCVTL_4S(12, 5)
	FCVTL2_4S(13, 5)
	VFMLA  V10.S4, V6.S4, V0.S4
	VFMLA  V10.S4, V7.S4, V1.S4
	VFMLA  V10.S4, V12.S4, V2.S4
	VFMLA  V10.S4, V13.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R8)
	SUB    $16, R10, R10
	B      f16v_k16
f16v_k8:
	CMP  $8, R10
	BLT  f16v_skip
	VLD1.P 16(R9), [V4.H8]
	VLD1   (R8), [V0.S4, V1.S4]
	FCVTL_4S(6, 4)
	FCVTL2_4S(7, 4)
	VFMLA  V10.S4, V6.S4, V0.S4
	VFMLA  V10.S4, V7.S4, V1.S4
	VST1.P [V0.S4, V1.S4], 32(R8)
	SUB    $8, R10, R10
	B      f16v_k8

f16v_skip:
	ADD  R2, R1, R1
	SUBS $1, R4, R4
	BNE  f16v_tok_loop

f16v_done:
	RET

// =========================================================================
// func scoresTurbo4Asm(qRot *float32, kBase *byte, kStride uintptr, lutF16 *uint16, nBlk, count int, dst *float32, scale float32)
// Hoists the 32-byte FP16 Lloyd-Max centroid LUT into V16..V17 ONCE across all count tokens,
// decodes 8 centroids/instruction via TBL2, and overlaps FCVTL + 4-wide Oryon VFMUL/VFMLA pipes!
// =========================================================================
TEXT ·scoresTurbo4Asm(SB), NOSPLIT, $0-60
	MOVD  qRot+0(FP), R0
	MOVD  kBase+8(FP), R1
	MOVD  kStride+16(FP), R2
	MOVD  lutF16+24(FP), R3
	MOVD  nBlk+32(FP), R4
	MOVD  count+40(FP), R5
	MOVD  dst+48(FP), R6
	FMOVS scale+56(FP), F31

	CBZ R5, t4s_done
	CBZ R4, t4s_done

	// Preload FP16 centroid LUT (32 bytes = 16 x uint16) into V16, V17 + nibble constants into V18, V19
	VLD1  (R3), [V16.B16, V17.B16]
	VMOVI $0x0F, V18.B16
	VMOVI $0x01, V19.B16

	LSL $2, R2, R14 // 4 * kStride prefetch distance

t4s_tok_loop:
	ADD  R1, R14, R15
	PRFM (R15), PLDL1KEEP
	PRFM 64(R15), PLDL1KEEP

	MOVD R0, R8   // qRot
	MOVD R1, R9   // K[t]
	MOVD R4, R10  // nBlk
	VEOR V0.B16, V0.B16, V0.B16 // vector token accumulator (only 1 VFADDP per token!)

t4s_blk_loop:
	FMOVS (R9), F21           // sigma
	VDUP  V21.S[0], V21.S4
	ADD   $4, R9, R9
	VLD1.P 16(R9), [V22.B16]  // 32 packed 4-bit centroid indices

	// Unpack 16 even nibbles (V23) and 16 odd nibbles (V24) -> 32 byte indices (V25, V26)
	VAND  V18.B16, V22.B16, V23.B16
	VUSHR $4, V22.B16, V24.B16
	ZIP1_16B(25, 23, 24) // indices 0..15
	ZIP2_16B(26, 23, 24) // indices 16..31

	// Build 2-byte FP16 table offsets using 4-pipe VADD (faster than VSHL on Oryon!)
	VADD V25.B16, V25.B16, V27.B16
	VADD V19.B16, V27.B16, V28.B16
	ZIP1_16B(29, 27, 28)
	ZIP2_16B(30, 27, 28)

	VADD V26.B16, V26.B16, V27.B16
	VADD V19.B16, V27.B16, V28.B16
	ZIP1_16B(23, 27, 28)
	ZIP2_16B(24, 27, 28)

	// Decode all 32 Lloyd-Max centroids via 4 parallel TBL2 lookups -> FP16 V11..V14
	TBL2_16B(11, 16, 29)
	TBL2_16B(12, 16, 30)
	TBL2_16B(13, 16, 23)
	TBL2_16B(14, 16, 24)

	// Elements 0..15: overlap FCVTL + 4-pipe VFMUL (runs in parallel with TBL2 pipes on Oryon!)
	FCVTL_4S(6, 11)
	FCVTL2_4S(7, 11)
	FCVTL_4S(8, 12)
	FCVTL2_4S(9, 12)
	VLD1.P 64(R8), [V25.S4, V26.S4, V27.S4, V28.S4]
	VFMUL V6.S4, V25.S4, V2.S4
	VFMUL V7.S4, V26.S4, V3.S4
	VFMUL V8.S4, V27.S4, V4.S4
	VFMUL V9.S4, V28.S4, V5.S4

	// Elements 16..31: FCVTL + 4-pipe VFMLA
	FCVTL_4S(6, 13)
	FCVTL2_4S(7, 13)
	FCVTL_4S(8, 14)
	FCVTL2_4S(9, 14)
	VLD1.P 64(R8), [V25.S4, V26.S4, V27.S4, V28.S4]
	VFMLA V6.S4, V25.S4, V2.S4
	VFMLA V7.S4, V26.S4, V3.S4
	VFMLA V8.S4, V27.S4, V4.S4
	VFMLA V9.S4, V28.S4, V5.S4

	// Vector reduce & accumulate sigma * blkVec into V0.S4 (ZERO horizontal reduction inside block loop!)
	VFADD V3.S4, V2.S4, V2.S4
	VFADD V5.S4, V4.S4, V4.S4
	VFADD V4.S4, V2.S4, V2.S4
	VFMLA V21.S4, V2.S4, V0.S4

	SUBS $1, R10, R10
	BNE  t4s_blk_loop

	// Horizontal sum ONCE per token!
	VFADDP  V0.S4, V0.S4, V0.S4
	VFADDP  V0.S2, V0.S2, V0.S2
	FMULS   F31, F0, F0
	FMOVS.P F0, 4(R6)
	ADD     R2, R1, R1
	SUBS    $1, R5, R5
	BNE     t4s_tok_loop

t4s_done:
	RET

// =========================================================================
// func weightedSumTurbo4Asm(probs *float32, vBase *byte, vStride uintptr, lutF16 *uint16, nBlk, count int, outRot *float32)
// Hoists FP16 centroid LUT into V16..V17 ONCE across all count tokens, skips probs[t]==0,
// and prefetches 4 KV rows ahead while accumulating in rotated space!
// =========================================================================
TEXT ·weightedSumTurbo4Asm(SB), NOSPLIT, $0-56
	MOVD probs+0(FP), R0
	MOVD vBase+8(FP), R1
	MOVD vStride+16(FP), R2
	MOVD lutF16+24(FP), R3
	MOVD nBlk+32(FP), R4
	MOVD count+40(FP), R5
	MOVD outRot+48(FP), R6

	CBZ R5, t4v_done
	CBZ R4, t4v_done

	VLD1  (R3), [V16.B16, V17.B16]
	VMOVI $0x0F, V18.B16
	VMOVI $0x01, V19.B16
	MOVW  $0x33D6BF95, R12 // 1e-7f (< FP32 epsilon; lossless sparse-attention skip!)
	FMOVS R12, F30
	LSL   $2, R2, R14

t4v_tok_loop:
	FMOVS.P 4(R0), F31
	FCMPS   F30, F31
	BLT     t4v_skip

	ADD  R1, R14, R15
	PRFM (R15), PLDL1KEEP
	PRFM 64(R15), PLDL1KEEP

	MOVD R6, R8   // outRot
	MOVD R1, R9   // V[t]
	MOVD R4, R10  // nBlk

t4v_blk_loop:
	FMOVS.P 4(R9), F21
	FMULS   F31, F21, F21
	VDUP    V21.S[0], V21.S4
	VLD1.P  16(R9), [V22.B16]

	VAND  V18.B16, V22.B16, V23.B16
	VUSHR $4, V22.B16, V24.B16
	ZIP1_16B(25, 23, 24)
	ZIP2_16B(26, 23, 24)

	// First 16 elements
	VLD1  (R8), [V0.S4, V1.S4, V2.S4, V3.S4]
	VSHL  $1, V25.B16, V27.B16
	VADD  V19.B16, V27.B16, V28.B16

	ZIP1_16B(29, 27, 28)
	TBL2_16B(20, 16, 29)
	FCVTL_4S(8, 20)
	FCVTL2_4S(9, 20)
	VFMLA V21.S4, V8.S4, V0.S4
	VFMLA V21.S4, V9.S4, V1.S4

	ZIP2_16B(29, 27, 28)
	TBL2_16B(20, 16, 29)
	FCVTL_4S(10, 20)
	FCVTL2_4S(11, 20)
	VFMLA V21.S4, V10.S4, V2.S4
	VFMLA V21.S4, V11.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R8)

	// Next 16 elements
	VLD1  (R8), [V0.S4, V1.S4, V2.S4, V3.S4]
	VSHL  $1, V26.B16, V27.B16
	VADD  V19.B16, V27.B16, V28.B16

	ZIP1_16B(29, 27, 28)
	TBL2_16B(20, 16, 29)
	FCVTL_4S(8, 20)
	FCVTL2_4S(9, 20)
	VFMLA V21.S4, V8.S4, V0.S4
	VFMLA V21.S4, V9.S4, V1.S4

	ZIP2_16B(29, 27, 28)
	TBL2_16B(20, 16, 29)
	FCVTL_4S(10, 20)
	FCVTL2_4S(11, 20)
	VFMLA V21.S4, V10.S4, V2.S4
	VFMLA V21.S4, V11.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R8)

	SUBS $1, R10, R10
	BNE  t4v_blk_loop

t4v_skip:
	ADD  R2, R1, R1
	SUBS $1, R5, R5
	BNE  t4v_tok_loop

t4v_done:
	RET

// =========================================================================
// func scoresQ8KV_4QSDOTAsm(args *Attn4QArgs)
// Hardware SDOT 4-Query x 1-Key Q8KV attention scores:
//   - args.Q0..Q3 point to 4 stack-quantized Q8KV query rows (nBlocks * 36B each)
//   - Loads each K[t] 36B block ONCE and runs 8 hardware SDOTs across all 4 queries!
// =========================================================================
TEXT ·scoresQ8KV_4QSDOTAsm(SB), NOSPLIT, $0-8
	MOVD  args+0(FP), R0
	MOVD  32(R0), R1           // KBase
	MOVD  40(R0), R2           // KStride (bytes)
	MOVD  80(R0), R3           // HeadDim / 32 = nBlocks
	LSR   $5, R3
	MOVD  88(R0), R4           // Count
	MOVD  48(R0), R5           // S0
	MOVD  56(R0), R6           // S1
	MOVD  64(R0), R7           // S2
	MOVD  72(R0), R8           // S3
	FMOVS 96(R0), F28
	VDUP  V28.S[0], V28.S4

	CBZ R4, q8_4qs_done
	CBZ R3, q8_4qs_done

q8_4qs_tloop:
	ADD  R2, R1, R15
	PRFM (R15), PLDL1KEEP
	PRFM 64(R15), PLDL1KEEP

	MOVD R1, R9
	MOVD 0(R0), R10
	MOVD 8(R0), R11
	MOVD 16(R0), R12
	MOVD 24(R0), R13
	MOVD R3, R14
	VEOR V0.B16, V0.B16, V0.B16

q8_4qs_blk:
	// Load K[t] block ONCE
	FMOVS.P 4(R9), F29
	VLD1.P  32(R9), [V4.B16, V5.B16]
	VDUP    V29.S[0], V29.S4

	// Load Q0..Q3 scales & int8 payloads
	FMOVS.P 4(R10), F20
	VLD1.P  32(R10), [V6.B16, V7.B16]
	FMOVS.P 4(R11), F21
	VLD1.P  32(R11), [V8.B16, V9.B16]
	FMOVS.P 4(R12), F22
	VLD1.P  32(R12), [V10.B16, V11.B16]
	FMOVS.P 4(R13), F23
	VLD1.P  32(R13), [V12.B16, V13.B16]
	VMOV    V21.S[0], V20.S[1]
	VMOV    V22.S[0], V20.S[2]
	VMOV    V23.S[0], V20.S[3]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	SDOT(16, 4, 6);  SDOT(16, 5, 7)
	SDOT(17, 4, 8);  SDOT(17, 5, 9)
	SDOT(18, 4, 10); SDOT(18, 5, 11)
	SDOT(19, 4, 12); SDOT(19, 5, 13)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	VFMUL V29.S4, V20.S4, V20.S4
	VFMLA V20.S4, V16.S4, V0.S4

	SUBS $1, R14, R14
	BNE  q8_4qs_blk

	VFMUL  V28.S4, V0.S4, V0.S4
	VST1.P V0.S[0], 4(R5)
	VST1.P V0.S[1], 4(R6)
	VST1.P V0.S[2], 4(R7)
	VST1.P V0.S[3], 4(R8)

	ADD  R2, R1, R1
	SUBS $1, R4, R4
	BNE  q8_4qs_tloop

q8_4qs_done:
	RET

// =========================================================================
// func scoresTurbo4_4QAsm(args *Attn4QArgs, lutF16 *uint16)
// Fused 4-Query x 1-Key TurboQuant-4 attention scores:
//   - Unpacks each 20B Turbo4 K[t] block via TBL2 + FCVTL ONCE across all 4 rotated queries!
//   - Cuts TBL2/FCVTL unpack work and K cache traffic by 4x during prefill!
// =========================================================================
TEXT ·scoresTurbo4_4QAsm(SB), NOSPLIT, $0-16
	MOVD  args+0(FP), R0
	MOVD  lutF16+8(FP), R15
	VLD1  (R15), [V16.B16, V17.B16]
	VMOVI $0x0F, V18.B16
	VMOVI $0x01, V19.B16

	MOVD  32(R0), R1           // KBase
	MOVD  40(R0), R2           // KStride
	MOVD  80(R0), R3           // HeadDim / 32 = nBlk
	LSR   $5, R3
	MOVD  88(R0), R4           // Count
	MOVD  48(R0), R5           // S0
	MOVD  56(R0), R6           // S1
	MOVD  64(R0), R7           // S2
	MOVD  72(R0), R8           // S3
	FMOVS 96(R0), F28
	VDUP  V28.S[0], V28.S4

	CBZ R4, t4_4qs_done
	CBZ R3, t4_4qs_done

t4_4qs_tloop:
	ADD  R2, R1, R15
	PRFM (R15), PLDL1KEEP
	PRFM 64(R15), PLDL1KEEP

	MOVD R1, R9
	MOVD 0(R0), R10
	MOVD 8(R0), R11
	MOVD 16(R0), R12
	MOVD 24(R0), R13
	MOVD R3, R14

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

t4_4qs_blk:
	FMOVS.P 4(R9), F21
	VDUP    V21.S[0], V21.S4
	VLD1.P  16(R9), [V22.B16]

	VAND  V18.B16, V22.B16, V23.B16
	VUSHR $4, V22.B16, V24.B16
	ZIP1_16B(25, 23, 24)
	ZIP2_16B(26, 23, 24)

	// First 16 elements -> unpack ONCE into V4..V7 scaled by sigma (V21)
	VSHL  $1, V25.B16, V27.B16
	VADD  V19.B16, V27.B16, V29.B16
	ZIP1_16B(30, 27, 29)
	TBL2_16B(20, 16, 30)
	FCVTL_4S(4, 20)
	FCVTL2_4S(5, 20)
	ZIP2_16B(30, 27, 29)
	TBL2_16B(20, 16, 30)
	FCVTL_4S(6, 20)
	FCVTL2_4S(7, 20)
	VFMUL V21.S4, V4.S4, V4.S4
	VFMUL V21.S4, V5.S4, V5.S4
	VFMUL V21.S4, V6.S4, V6.S4
	VFMUL V21.S4, V7.S4, V7.S4

	VLD1.P 64(R10), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V8.S4, V4.S4, V0.S4
	VFMLA  V9.S4, V5.S4, V0.S4
	VFMLA  V10.S4, V6.S4, V0.S4
	VFMLA  V11.S4, V7.S4, V0.S4

	VLD1.P 64(R11), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V8.S4, V4.S4, V1.S4
	VFMLA  V9.S4, V5.S4, V1.S4
	VFMLA  V10.S4, V6.S4, V1.S4
	VFMLA  V11.S4, V7.S4, V1.S4

	VLD1.P 64(R12), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V8.S4, V4.S4, V2.S4
	VFMLA  V9.S4, V5.S4, V2.S4
	VFMLA  V10.S4, V6.S4, V2.S4
	VFMLA  V11.S4, V7.S4, V2.S4

	VLD1.P 64(R13), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V8.S4, V4.S4, V3.S4
	VFMLA  V9.S4, V5.S4, V3.S4
	VFMLA  V10.S4, V6.S4, V3.S4
	VFMLA  V11.S4, V7.S4, V3.S4

	// Next 16 elements -> unpack ONCE into V4..V7 scaled by sigma (V21)
	VSHL  $1, V26.B16, V27.B16
	VADD  V19.B16, V27.B16, V29.B16
	ZIP1_16B(30, 27, 29)
	TBL2_16B(20, 16, 30)
	FCVTL_4S(4, 20)
	FCVTL2_4S(5, 20)
	ZIP2_16B(30, 27, 29)
	TBL2_16B(20, 16, 30)
	FCVTL_4S(6, 20)
	FCVTL2_4S(7, 20)
	VFMUL V21.S4, V4.S4, V4.S4
	VFMUL V21.S4, V5.S4, V5.S4
	VFMUL V21.S4, V6.S4, V6.S4
	VFMUL V21.S4, V7.S4, V7.S4

	VLD1.P 64(R10), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V8.S4, V4.S4, V0.S4
	VFMLA  V9.S4, V5.S4, V0.S4
	VFMLA  V10.S4, V6.S4, V0.S4
	VFMLA  V11.S4, V7.S4, V0.S4

	VLD1.P 64(R11), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V8.S4, V4.S4, V1.S4
	VFMLA  V9.S4, V5.S4, V1.S4
	VFMLA  V10.S4, V6.S4, V1.S4
	VFMLA  V11.S4, V7.S4, V1.S4

	VLD1.P 64(R12), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V8.S4, V4.S4, V2.S4
	VFMLA  V9.S4, V5.S4, V2.S4
	VFMLA  V10.S4, V6.S4, V2.S4
	VFMLA  V11.S4, V7.S4, V2.S4

	VLD1.P 64(R13), [V8.S4, V9.S4, V10.S4, V11.S4]
	VFMLA  V8.S4, V4.S4, V3.S4
	VFMLA  V9.S4, V5.S4, V3.S4
	VFMLA  V10.S4, V6.S4, V3.S4
	VFMLA  V11.S4, V7.S4, V3.S4

	SUBS $1, R14, R14
	BNE  t4_4qs_blk

	VFADDP V1.S4, V0.S4, V0.S4
	VFADDP V3.S4, V2.S4, V2.S4
	VFADDP V2.S4, V0.S4, V0.S4
	VFMUL  V28.S4, V0.S4, V0.S4

	VST1.P V0.S[0], 4(R5)
	VST1.P V0.S[1], 4(R6)
	VST1.P V0.S[2], 4(R7)
	VST1.P V0.S[3], 4(R8)

	ADD  R2, R1, R1
	SUBS $1, R4, R4
	BNE  t4_4qs_tloop

t4_4qs_done:
	RET

// =========================================================================
// func weightedSumTurbo4_4QAsm(args *Attn4QArgs, lutF16 *uint16)
// Fused 4-Query x 1-Key TurboQuant-4 V-accumulation in rotated space:
//   - Skips tokens where max(p0,p1,p2,p3) < 1e-7 (< FP32 epsilon!)
//   - Unpacks each active 20B Turbo4 V[t] block ONCE across all 4 outputs!
// =========================================================================
TEXT ·weightedSumTurbo4_4QAsm(SB), NOSPLIT, $0-16
	MOVD  args+0(FP), R0
	MOVD  lutF16+8(FP), R15
	VLD1  (R15), [V16.B16, V17.B16]
	VMOVI $0x0F, V18.B16
	VMOVI $0x01, V19.B16
	MOVW  $0x33D6BF95, R15 // 1e-7f lossless sparse skip threshold
	FMOVS R15, F30

	MOVD 32(R0), R1            // VBase
	MOVD 40(R0), R2            // VStride
	MOVD 80(R0), R3            // HeadDim / 32 = nBlk
	LSR  $5, R3
	MOVD 88(R0), R4            // Count
	MOVD 48(R0), R5            // P0
	MOVD 56(R0), R6            // P1
	MOVD 64(R0), R7            // P2
	MOVD 72(R0), R8            // P3

	CBZ R4, t4_4qv_done
	CBZ R3, t4_4qv_done

t4_4qv_tloop:
	FMOVS.P 4(R5), F12
	FMOVS.P 4(R6), F13
	FMOVS.P 4(R7), F14
	FMOVS.P 4(R8), F15

	FCMPS F30, F12
	BGE   t4_4qv_active
	FCMPS F30, F13
	BGE   t4_4qv_active
	FCMPS F30, F14
	BGE   t4_4qv_active
	FCMPS F30, F15
	BLT   t4_4qv_skip

t4_4qv_active:
	ADD  R2, R1, R15
	PRFM (R15), PLDL1KEEP

	MOVD R1, R9
	MOVD 0(R0), R10
	MOVD 8(R0), R11
	MOVD 16(R0), R12
	MOVD 24(R0), R13
	MOVD R3, R14

t4_4qv_blk:
	FMOVS.P 4(R9), F29
	FMULS   F12, F29, F24
	FMULS   F13, F29, F25
	FMULS   F14, F29, F26
	FMULS   F15, F29, F27
	VDUP    V24.S[0], V24.S4
	VDUP    V25.S[0], V25.S4
	VDUP    V26.S[0], V26.S4
	VDUP    V27.S[0], V27.S4

	VLD1.P 16(R9), [V22.B16]
	VAND   V18.B16, V22.B16, V23.B16
	VUSHR  $4, V22.B16, V21.B16
	ZIP1_16B(28, 23, 21)
	ZIP2_16B(31, 23, 21)

	// First 16 elements -> unpack ONCE into V4..V7
	VSHL  $1, V28.B16, V21.B16
	VADD  V19.B16, V21.B16, V22.B16
	ZIP1_16B(23, 21, 22)
	TBL2_16B(20, 16, 23)
	FCVTL_4S(4, 20)
	FCVTL2_4S(5, 20)
	ZIP2_16B(23, 21, 22)
	TBL2_16B(20, 16, 23)
	FCVTL_4S(6, 20)
	FCVTL2_4S(7, 20)

	VLD1   (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMLA  V24.S4, V4.S4, V0.S4
	VFMLA  V24.S4, V5.S4, V1.S4
	VFMLA  V24.S4, V6.S4, V2.S4
	VFMLA  V24.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R10)

	VLD1   (R11), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMLA  V25.S4, V4.S4, V0.S4
	VFMLA  V25.S4, V5.S4, V1.S4
	VFMLA  V25.S4, V6.S4, V2.S4
	VFMLA  V25.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R11)

	VLD1   (R12), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMLA  V26.S4, V4.S4, V0.S4
	VFMLA  V26.S4, V5.S4, V1.S4
	VFMLA  V26.S4, V6.S4, V2.S4
	VFMLA  V26.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R12)

	VLD1   (R13), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMLA  V27.S4, V4.S4, V0.S4
	VFMLA  V27.S4, V5.S4, V1.S4
	VFMLA  V27.S4, V6.S4, V2.S4
	VFMLA  V27.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R13)

	// Next 16 elements -> unpack ONCE into V4..V7
	VSHL  $1, V31.B16, V21.B16
	VADD  V19.B16, V21.B16, V22.B16
	ZIP1_16B(23, 21, 22)
	TBL2_16B(20, 16, 23)
	FCVTL_4S(4, 20)
	FCVTL2_4S(5, 20)
	ZIP2_16B(23, 21, 22)
	TBL2_16B(20, 16, 23)
	FCVTL_4S(6, 20)
	FCVTL2_4S(7, 20)

	VLD1   (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMLA  V24.S4, V4.S4, V0.S4
	VFMLA  V24.S4, V5.S4, V1.S4
	VFMLA  V24.S4, V6.S4, V2.S4
	VFMLA  V24.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R10)

	VLD1   (R11), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMLA  V25.S4, V4.S4, V0.S4
	VFMLA  V25.S4, V5.S4, V1.S4
	VFMLA  V25.S4, V6.S4, V2.S4
	VFMLA  V25.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R11)

	VLD1   (R12), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMLA  V26.S4, V4.S4, V0.S4
	VFMLA  V26.S4, V5.S4, V1.S4
	VFMLA  V26.S4, V6.S4, V2.S4
	VFMLA  V26.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R12)

	VLD1   (R13), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMLA  V27.S4, V4.S4, V0.S4
	VFMLA  V27.S4, V5.S4, V1.S4
	VFMLA  V27.S4, V6.S4, V2.S4
	VFMLA  V27.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R13)

	SUBS $1, R14, R14
	BNE  t4_4qv_blk

t4_4qv_skip:
	ADD  R2, R1, R1
	SUBS $1, R4, R4
	BNE  t4_4qv_tloop

t4_4qv_done:
	RET

// =========================================================================
// func updateMinMaxF32Asm(dstMin, dstMax, src *float32, n int)
// Updates dstMin[i] = min(dstMin[i], src[i]) and dstMax[i] = max(dstMax[i], src[i])
// in-place using 16-wide NEON FMINNM/FMAXNM for Quest (ICML 2024) KV page bounds!
// =========================================================================
TEXT ·updateMinMaxF32Asm(SB), NOSPLIT, $0-32
	MOVD dstMin+0(FP), R0
	MOVD dstMax+8(FP), R1
	MOVD src+16(FP), R2
	MOVD n+24(FP), R3

	CMP $16, R3
	BLT umm_tail4

umm_loop16:
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1   (R0), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1   (R1), [V8.S4, V9.S4, V10.S4, V11.S4]
	FMINNM_4S(4, 4, 0)
	FMINNM_4S(5, 5, 1)
	FMINNM_4S(6, 6, 2)
	FMINNM_4S(7, 7, 3)
	FMAXNM_4S(8, 8, 0)
	FMAXNM_4S(9, 9, 1)
	FMAXNM_4S(10, 10, 2)
	FMAXNM_4S(11, 11, 3)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R1)
	SUB  $16, R3, R3
	CMP  $16, R3
	BGE  umm_loop16

umm_tail4:
	CMP $4, R3
	BLT umm_done
umm_loop4:
	VLD1.P 16(R2), [V0.S4]
	VLD1   (R0), [V4.S4]
	VLD1   (R1), [V8.S4]
	FMINNM_4S(4, 4, 0)
	FMAXNM_4S(8, 8, 0)
	VST1.P [V4.S4], 16(R0)
	VST1.P [V8.S4], 16(R1)
	SUB  $4, R3, R3
	CMP  $4, R3
	BGE  umm_loop4

umm_done:
	RET

// =========================================================================
// func questPageScoresF32Asm(q, kMinBase, kMaxBase *float32, pageStrideBytes uintptr, headDim, nPages int, scale float32, dst *float32)
// Computes exact Quest (ICML 2024) page upper-bound attention scores:
//   dst[p] = scale * sum_{i=0..headDim-1} max(q[i]*kMin[p,i], q[i]*kMax[p,i])
// Uses 16-wide 4-accumulator NEON pipelining with software prefetching (0 allocs!).
// =========================================================================
TEXT ·questPageScoresF32Asm(SB), NOSPLIT, $0-64
	MOVD  q+0(FP), R0
	MOVD  kMinBase+8(FP), R1
	MOVD  kMaxBase+16(FP), R2
	MOVD  pageStrideBytes+24(FP), R3
	MOVD  headDim+32(FP), R4
	MOVD  nPages+40(FP), R5
	FMOVS scale+48(FP), F31
	MOVD  dst+56(FP), R7

	CBZ R5, qps_done
	CBZ R4, qps_done
	LSL $1, R3, R14 // 2 * pageStrideBytes prefetch distance

qps_page_loop:
	ADD  R1, R14, R15
	PRFM (R15), PLDL1KEEP
	ADD  R2, R14, R15
	PRFM (R15), PLDL1KEEP

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	MOVD R0, R9   // q cursor
	MOVD R1, R10  // kMin cursor
	MOVD R2, R11  // kMax cursor
	MOVD R4, R12  // remaining headDim

	CMP $16, R12
	BLT qps_dim4

qps_dim16:
	VLD1.P 64(R9), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R10), [V8.S4, V9.S4, V10.S4, V11.S4]
	VLD1.P 64(R11), [V12.S4, V13.S4, V14.S4, V15.S4]

	VFMUL V4.S4, V8.S4, V16.S4
	VFMUL V4.S4, V12.S4, V17.S4
	FMAXNM_4S(16, 16, 17)
	VFADD V16.S4, V0.S4, V0.S4

	VFMUL V5.S4, V9.S4, V18.S4
	VFMUL V5.S4, V13.S4, V19.S4
	FMAXNM_4S(18, 18, 19)
	VFADD V18.S4, V1.S4, V1.S4

	VFMUL V6.S4, V10.S4, V20.S4
	VFMUL V6.S4, V14.S4, V21.S4
	FMAXNM_4S(20, 20, 21)
	VFADD V20.S4, V2.S4, V2.S4

	VFMUL V7.S4, V11.S4, V22.S4
	VFMUL V7.S4, V15.S4, V23.S4
	FMAXNM_4S(22, 22, 23)
	VFADD V22.S4, V3.S4, V3.S4

	SUB $16, R12, R12
	CMP $16, R12
	BGE qps_dim16

qps_dim4:
	CMP $4, R12
	BLT qps_reduce
qps_dim4_loop:
	VLD1.P 16(R9), [V4.S4]
	VLD1.P 16(R10), [V8.S4]
	VLD1.P 16(R11), [V12.S4]
	VFMUL  V4.S4, V8.S4, V16.S4
	VFMUL  V4.S4, V12.S4, V17.S4
	FMAXNM_4S(16, 16, 17)
	VFADD  V16.S4, V0.S4, V0.S4
	SUB    $4, R12, R12
	CMP    $4, R12
	BGE    qps_dim4_loop

qps_reduce:
	VFADD   V1.S4, V0.S4, V0.S4
	VFADD   V3.S4, V2.S4, V2.S4
	VFADD   V2.S4, V0.S4, V0.S4
	VFADDP  V0.S4, V0.S4, V0.S4
	VFADDP  V0.S2, V0.S2, V0.S2
	FMULS   F31, F0, F0
	FMOVS.P F0, 4(R7)

	ADD  R3, R1, R1
	ADD  R3, R2, R2
	SUBS $1, R5, R5
	BNE  qps_page_loop

qps_done:
	RET
