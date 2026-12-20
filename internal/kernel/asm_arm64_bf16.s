//go:build arm64

#include "asm_arm64_macros.h"

// =========================================================================
// ARM64 BF16 Decode Kernels: Universal NEON (SHLL #16 + VFMLA) & ARMv8.6 BFDOT!
// =========================================================================

// func dotBF16NeonAsm(w *byte, x *float32, n int) float32
TEXT ·dotBF16NeonAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD n+16(FP), R2

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

loop16:
	CMP  $16, R2
	BLT  combine16
	PRFM 256(R0), PLDL1KEEP
	VLD1.P 32(R0), [V4.H8, V5.H8]
	VLD1.P 64(R1), [V16.S4, V17.S4, V18.S4, V19.S4]
	SHLL_4S_16(6, 4)
	SHLL2_4S_16(7, 4)
	SHLL_4S_16(8, 5)
	SHLL2_4S_16(9, 5)
	VFMLA V16.S4, V6.S4, V0.S4
	VFMLA V17.S4, V7.S4, V1.S4
	VFMLA V18.S4, V8.S4, V2.S4
	VFMLA V19.S4, V9.S4, V3.S4
	SUB  $16, R2
	B    loop16

combine16:
	VFADD V1.S4, V0.S4, V0.S4
	VFADD V3.S4, V2.S4, V2.S4
	VFADD V2.S4, V0.S4, V0.S4

loop8:
	CMP  $8, R2
	BLT  reduce
	VLD1.P 16(R0), [V4.H8]
	VLD1.P 32(R1), [V16.S4, V17.S4]
	SHLL_4S_16(6, 4)
	SHLL2_4S_16(7, 4)
	VFMLA V16.S4, V6.S4, V0.S4
	VFMLA V17.S4, V7.S4, V0.S4
	SUB  $8, R2
	B    loop8

reduce:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4

tail1:
	CBZ  R2, done
	MOVHU.P 2(R0), R4
	LSL  $16, R4, R4
	FMOVS R4, F4
	FMOVS.P 4(R1), F5
	FMADDS F4, F0, F5, F0
	SUB  $1, R2
	B    tail1

done:
	FMOVS F0, ret+24(FP)
	RET

// func matVecBF16NR4NeonAsm(wBase *byte, wStride uintptr, x *float32, out *float32, n int)
TEXT ·matVecBF16NR4NeonAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R6
	MOVD x+16(FP), R4
	MOVD out+24(FP), R5
	MOVD n+32(FP), R7

	ADD  R6, R0, R1
	ADD  R6, R1, R2
	ADD  R6, R2, R3

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

loop8:
	CMP  $8, R7
	BLT  reduce
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R1), PLDL1KEEP
	PRFM 256(R2), PLDL1KEEP
	PRFM 256(R3), PLDL1KEEP
	VLD1.P 32(R4), [V16.S4, V17.S4]

	VLD1.P 16(R0), [V20.H8]
	SHLL_4S_16(24, 20)
	SHLL2_4S_16(25, 20)
	VFMLA V16.S4, V24.S4, V0.S4
	VFMLA V17.S4, V25.S4, V0.S4

	VLD1.P 16(R1), [V21.H8]
	SHLL_4S_16(24, 21)
	SHLL2_4S_16(25, 21)
	VFMLA V16.S4, V24.S4, V1.S4
	VFMLA V17.S4, V25.S4, V1.S4

	VLD1.P 16(R2), [V22.H8]
	SHLL_4S_16(24, 22)
	SHLL2_4S_16(25, 22)
	VFMLA V16.S4, V24.S4, V2.S4
	VFMLA V17.S4, V25.S4, V2.S4

	VLD1.P 16(R3), [V23.H8]
	SHLL_4S_16(24, 23)
	SHLL2_4S_16(25, 23)
	VFMLA V16.S4, V24.S4, V3.S4
	VFMLA V17.S4, V25.S4, V3.S4

	SUB  $8, R7
	B    loop8

reduce:
	VFADDP V1.S4, V0.S4, V0.S4
	VFADDP V3.S4, V2.S4, V2.S4
	VFADDP V2.S4, V0.S4, V0.S4
	VST1 [V0.S4], (R5)
	RET

// func dotBF16BFDOTAsm(w *byte, x *float32, n int) float32
TEXT ·dotBF16BFDOTAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD n+16(FP), R2

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16

loop16:
	CMP  $16, R2
	BLT  combine16
	PRFM 256(R0), PLDL1KEEP
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VLD1.P 64(R1), [V16.S4, V17.S4, V18.S4, V19.S4]
	BFCVTN(20, 16)
	BFCVTN2(20, 17)
	BFCVTN(21, 18)
	BFCVTN2(21, 19)
	BFDOT(0, 4, 20)
	BFDOT(1, 5, 21)
	SUB  $16, R2
	B    loop16

combine16:
	VFADD V1.S4, V0.S4, V0.S4

loop8:
	CMP  $8, R2
	BLT  reduce
	VLD1.P 16(R0), [V4.B16]
	VLD1.P 32(R1), [V16.S4, V17.S4]
	BFCVTN(20, 16)
	BFCVTN2(20, 17)
	BFDOT(0, 4, 20)
	SUB  $8, R2
	B    loop8

reduce:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4

tail1:
	CBZ  R2, done
	MOVHU.P 2(R0), R4
	LSL  $16, R4, R4
	FMOVS R4, F4
	FMOVS.P 4(R1), F5
	FMADDS F4, F0, F5, F0
	SUB  $1, R2
	B    tail1

done:
	FMOVS F0, ret+24(FP)
	RET

// func matVecBF16NR4BFDOTAsm(wBase *byte, wStride uintptr, x *float32, out *float32, n int)
// ARMv8.6 BFDOT 4-row MatVec: converts 16 x floats ONCE via BFCVTN/BFCVTN2 -> 8 BFDOTs (128 FLOPs)!
TEXT ·matVecBF16NR4BFDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R6
	MOVD x+16(FP), R4
	MOVD out+24(FP), R5
	MOVD n+32(FP), R7

	ADD  R6, R0, R1
	ADD  R6, R1, R2
	ADD  R6, R2, R3

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

loop16:
	CMP  $16, R7
	BLT  tail8
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R1), PLDL1KEEP
	PRFM 256(R2), PLDL1KEEP
	PRFM 256(R3), PLDL1KEEP
	VLD1.P 64(R4), [V16.S4, V17.S4, V18.S4, V19.S4]
	BFCVTN(20, 16)
	BFCVTN2(20, 17)
	BFCVTN(21, 18)
	BFCVTN2(21, 19)

	VLD1.P 32(R0), [V24.B16, V25.B16]
	BFDOT(0, 24, 20)
	BFDOT(0, 25, 21)

	VLD1.P 32(R1), [V26.B16, V27.B16]
	BFDOT(1, 26, 20)
	BFDOT(1, 27, 21)

	VLD1.P 32(R2), [V24.B16, V25.B16]
	BFDOT(2, 24, 20)
	BFDOT(2, 25, 21)

	VLD1.P 32(R3), [V26.B16, V27.B16]
	BFDOT(3, 26, 20)
	BFDOT(3, 27, 21)

	SUB  $16, R7
	B    loop16

tail8:
	CMP  $8, R7
	BLT  reduce
	VLD1.P 32(R4), [V16.S4, V17.S4]
	BFCVTN(20, 16)
	BFCVTN2(20, 17)
	VLD1.P 16(R0), [V24.B16]
	VLD1.P 16(R1), [V25.B16]
	VLD1.P 16(R2), [V26.B16]
	VLD1.P 16(R3), [V27.B16]
	BFDOT(0, 24, 20)
	BFDOT(1, 25, 20)
	BFDOT(2, 26, 20)
	BFDOT(3, 27, 20)

reduce:
	VFADDP V1.S4, V0.S4, V0.S4
	VFADDP V3.S4, V2.S4, V2.S4
	VFADDP V2.S4, V0.S4, V0.S4
	VST1 [V0.S4], (R5)
	RET

// =========================================================================
// ARMv8.6 BFMMLA 4x8 BF16 Panel GEMM (32 FLOPs/instr, 512 FLOPs/iter!)
// =========================================================================

// func packBF16QuadAsm(x0, x1, x2, x3 *float32, dst *byte, nBlocks int)
// Converts 4 float32 activation vectors via hardware BFCVTN/BFCVTN2 into interleaved 2x4 BFMMLA
// quad layout (256B per 32-elem block: 4 groups of [X01_c0, X23_c0, X01_c1, X23_c1]).
TEXT ·packBF16QuadAsm(SB), NOSPLIT, $0-48
	MOVD x0+0(FP), R0
	MOVD x1+8(FP), R1
	MOVD x2+16(FP), R2
	MOVD x3+24(FP), R3
	MOVD dst+32(FP), R4
	MOVD nBlocks+40(FP), R5
	CBZ  R5, done
	LSL  $2, R5, R5 // 4 groups of 8 floats per 32-elem block

loop:
	VLD1.P 32(R0), [V16.S4, V17.S4]
	BFCVTN(0, 16)
	BFCVTN2(0, 17)
	VLD1.P 32(R1), [V18.S4, V19.S4]
	BFCVTN(1, 18)
	BFCVTN2(1, 19)
	VLD1.P 32(R2), [V20.S4, V21.S4]
	BFCVTN(2, 20)
	BFCVTN2(2, 21)
	VLD1.P 32(R3), [V22.S4, V23.S4]
	BFCVTN(3, 22)
	BFCVTN2(3, 23)

	ZIP1_2D(4, 0, 1) // X01_c0 = [t0[0..3], t1[0..3]]
	ZIP1_2D(5, 2, 3) // X23_c0 = [t2[0..3], t3[0..3]]
	ZIP2_2D(6, 0, 1) // X01_c1 = [t0[4..7], t1[4..7]]
	ZIP2_2D(7, 2, 3) // X23_c1 = [t2[4..7], t3[4..7]]
	VST1.P [V4.B16, V5.B16, V6.B16, V7.B16], 64(R4)
	SUB  $1, R5
	CBNZ R5, loop

done:
	RET

// func unpackBF16ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)
// Interleaves 4 consecutive BF16 weight rows into 2x4 BFMMLA panel layout (256B per 32-elem block).
TEXT ·unpackBF16ToPanelAsm(SB), NOSPLIT, $0-32
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R6
	MOVD panel+16(FP), R4
	MOVD nBlocks+24(FP), R5
	CBZ  R5, done
	ADD  R6, R0, R1
	ADD  R6, R1, R2
	ADD  R6, R2, R3
	LSL  $2, R5, R5 // 4 groups of 8 BF16s (16B) per 32-elem block

loop:
	VLD1.P 16(R0), [V0.B16]
	VLD1.P 16(R1), [V1.B16]
	VLD1.P 16(R2), [V2.B16]
	VLD1.P 16(R3), [V3.B16]
	ZIP1_2D(4, 0, 1)
	ZIP1_2D(5, 2, 3)
	ZIP2_2D(6, 0, 1)
	ZIP2_2D(7, 2, 3)
	VST1.P [V4.B16, V5.B16, V6.B16, V7.B16], 64(R4)
	SUB  $1, R5
	CBNZ R5, loop

done:
	RET

// func gemmPanelBF16_4xB_BFMMLAAsm(args *Panel4xBArgs)
// Multi-quad 4x8 hardware ARMv8.6 BFMMLA GEMM: 16 BFMMLA (512 FLOPs) per 64B loop iteration,
// zero scale/dequant ops inside K-loop, direct 4x4 NEON transpose + Bias + Residual + strided store!
TEXT ·gemmPanelBF16_4xB_BFMMLAAsm(SB), NOSPLIT, $0-8
	PANEL4XB_PROLOGUE

qLoop:
	MOVD R11, R0
	MOVD R12, R1
	MOVD R12, R2
	CMP  $2, R9
	BLT  oneQuad
	ADD  R5, R12, R2
oneQuad:
	LSL  $2, R8, R4 // 4 iterations of 8 K-elems per 32-elem block
	PANEL4XB_ZERO_FP32

k8Loop:
	PRFM 256(R0), PLDL1KEEP
	LDP_Q_OFF(16, 17, 0, 0)
	LDP_Q_OFF(18, 19, 0, 2)
	LDP_Q_OFF(20, 21, 1, 0)
	LDP_Q_OFF(22, 23, 1, 2)
	LDP_Q_OFF(24, 25, 2, 0)
	LDP_Q_OFF(26, 27, 2, 2)

	// Chunk 0 (k0..k3): 8 BFMMLA = 256 FLOPs
	BFMMLA(0, 16, 20)
	BFMMLA(1, 16, 21)
	BFMMLA(2, 17, 20)
	BFMMLA(3, 17, 21)
	BFMMLA(4, 16, 24)
	BFMMLA(5, 16, 25)
	BFMMLA(6, 17, 24)
	BFMMLA(7, 17, 25)

	// Chunk 1 (k4..k7): 8 BFMMLA = 256 FLOPs
	BFMMLA(0, 18, 22)
	BFMMLA(1, 18, 23)
	BFMMLA(2, 19, 22)
	BFMMLA(3, 19, 23)
	BFMMLA(4, 18, 26)
	BFMMLA(5, 18, 27)
	BFMMLA(6, 19, 26)
	BFMMLA(7, 19, 27)

	ADD  $64, R0
	ADD  $64, R1
	ADD  $64, R2
	SUB  $1, R4
	CBNZ R4, k8Loop

	// Rearrange quad0 2x2 BFMMLA tiles V0..V3 -> row-major V12..V15, then transpose & store!
	ZIP1_2D(12, 0, 1)
	ZIP2_2D(13, 0, 1)
	ZIP1_2D(14, 2, 3)
	ZIP2_2D(15, 2, 3)
	TRANSPOSE_STORE_QUAD(12, 13, 14, 15, bfNoBA, bfNoRA)

	CMP  $2, R9
	BLT  done
	ZIP1_2D(12, 4, 5)
	ZIP2_2D(13, 4, 5)
	ZIP1_2D(14, 6, 7)
	ZIP2_2D(15, 6, 7)
	TRANSPOSE_STORE_QUAD(12, 13, 14, 15, bfNoBB, bfNoRB)

	ADD  R5, R12
	ADD  R5, R12
	SUB  $2, R9
	CBNZ R9, qLoop

done:
	RET

// =========================================================================
// Double-Buffered 8x8 ARMv8.6 BFMMLA Panel GEMM (32 BFMMLA = 1024 FLOPs/iter!)
// Computes 2 weight panels (8 rows) x 2 activation quads (8 tokens) simultaneously
// using 16 independent FP32 accumulators (V0..V15) and double-buffered loads (V16..V23 / V24..V31):
//   2x fewer activation loads & 2.0 BFMMLA per Q-load (vs 1.33 in 4x8)!
// PanelBF16_8xBArgs offsets:
//   0:WPanel0 8:WPanel1 16:XBF16 24:Dst0 32:Dst1 40:Bias0 48:Bias1 56:Res0 64:Res1
//   72:QStride 80:DstStrideBytes 88:ResStrideBytes 96:NBlocks 104:NQuads
// =========================================================================

#define BFMMLA_STORE_4X4(a0, a1, a2, a3, dstReg, resReg, biasOff, noBiasLbl, noResLbl) \
	ZIP1_2D(20, a0, a1); \
	ZIP2_2D(21, a0, a1); \
	ZIP1_2D(22, a2, a3); \
	ZIP2_2D(23, a2, a3); \
	TRN1_4S(24, 20, 21); \
	TRN2_4S(25, 20, 21); \
	TRN1_4S(26, 22, 23); \
	TRN2_4S(27, 22, 23); \
	ZIP1_2D(20, 24, 26); \
	ZIP1_2D(21, 25, 27); \
	ZIP2_2D(22, 24, 26); \
	ZIP2_2D(23, 25, 27); \
	MOVD biasOff(R10), R4; \
	CBZ  R4, noBiasLbl; \
	VLD1 (R4), [V31.S4]; \
	VFADD V31.S4, V20.S4, V20.S4; \
	VFADD V31.S4, V21.S4, V21.S4; \
	VFADD V31.S4, V22.S4, V22.S4; \
	VFADD V31.S4, V23.S4, V23.S4; \
noBiasLbl: \
	CBZ  resReg, noResLbl; \
	VLD1 (resReg), [V28.S4]; \
	ADD  R7, resReg; \
	VLD1 (resReg), [V29.S4]; \
	ADD  R7, resReg; \
	VLD1 (resReg), [V30.S4]; \
	ADD  R7, resReg; \
	VLD1 (resReg), [V31.S4]; \
	ADD  R7, resReg; \
	VFADD V28.S4, V20.S4, V20.S4; \
	VFADD V29.S4, V21.S4, V21.S4; \
	VFADD V30.S4, V22.S4, V22.S4; \
	VFADD V31.S4, V23.S4, V23.S4; \
noResLbl: \
	VST1 [V20.S4], (dstReg); \
	ADD  R6, dstReg; \
	VST1 [V21.S4], (dstReg); \
	ADD  R6, dstReg; \
	VST1 [V22.S4], (dstReg); \
	ADD  R6, dstReg; \
	VST1 [V23.S4], (dstReg); \
	ADD  R6, dstReg

TEXT ·gemmPanelBF16_8xB_BFMMLAAsm(SB), NOSPLIT, $0-8
	MOVD args+0(FP), R10
	MOVD 0(R10), R11
	MOVD 8(R10), R16
	MOVD 16(R10), R12
	MOVD 24(R10), R13
	MOVD 32(R10), R17
	MOVD 56(R10), R14
	MOVD 64(R10), R15
	MOVD 72(R10), R5
	MOVD 80(R10), R6
	MOVD 88(R10), R7
	MOVD 96(R10), R8
	MOVD 104(R10), R9
	CBZ  R9, done
	CBZ  R8, done

qLoop:
	MOVD R11, R0
	MOVD R16, R1
	MOVD R12, R2
	MOVD R12, R3
	CMP  $2, R9
	BLT  oneQuad
	ADD  R5, R12, R3
oneQuad:
	LSL  $2, R8, R4 // 4 iterations of 8 K-elems per 32-elem block
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

k8Loop:
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R1), PLDL1KEEP
	LDP_Q_OFF(16, 17, 0, 0)
	LDP_Q_OFF(18, 19, 1, 0)
	LDP_Q_OFF(20, 21, 2, 0)
	LDP_Q_OFF(22, 23, 3, 0)

	// Chunk 0 (k0..k3): 16 BFMMLA = 512 FLOPs, interleaved with Chunk 1 loads into V24..V31!
	BFMMLA(0, 16, 20)
	BFMMLA(1, 16, 21)
	BFMMLA(2, 17, 20)
	BFMMLA(3, 17, 21)
	BFMMLA(4, 16, 22)
	BFMMLA(5, 16, 23)
	BFMMLA(6, 17, 22)
	BFMMLA(7, 17, 23)
	LDP_Q_OFF(24, 25, 0, 2)
	LDP_Q_OFF(26, 27, 1, 2)
	BFMMLA(8, 18, 20)
	BFMMLA(9, 18, 21)
	BFMMLA(10, 19, 20)
	BFMMLA(11, 19, 21)
	BFMMLA(12, 18, 22)
	BFMMLA(13, 18, 23)
	BFMMLA(14, 19, 22)
	BFMMLA(15, 19, 23)
	LDP_Q_OFF(28, 29, 2, 2)
	LDP_Q_OFF(30, 31, 3, 2)

	// Chunk 1 (k4..k7): 16 BFMMLA = 512 FLOPs
	BFMMLA(0, 24, 28)
	BFMMLA(1, 24, 29)
	BFMMLA(2, 25, 28)
	BFMMLA(3, 25, 29)
	BFMMLA(4, 24, 30)
	BFMMLA(5, 24, 31)
	BFMMLA(6, 25, 30)
	BFMMLA(7, 25, 31)
	BFMMLA(8, 26, 28)
	BFMMLA(9, 26, 29)
	BFMMLA(10, 27, 28)
	BFMMLA(11, 27, 29)
	BFMMLA(12, 26, 30)
	BFMMLA(13, 26, 31)
	BFMMLA(14, 27, 30)
	BFMMLA(15, 27, 31)

	ADD  $64, R0
	ADD  $64, R1
	ADD  $64, R2
	ADD  $64, R3
	SUB  $1, R4
	CBNZ R4, k8Loop

	// Store Panel0 Quad0 + Panel1 Quad0
	BFMMLA_STORE_4X4(0, 1, 2, 3, R13, R14, 40, bf8NoB0A, bf8NoR0A)
	BFMMLA_STORE_4X4(8, 9, 10, 11, R17, R15, 48, bf8NoB1A, bf8NoR1A)

	CMP  $2, R9
	BLT  done
	// Store Panel0 Quad1 + Panel1 Quad1
	BFMMLA_STORE_4X4(4, 5, 6, 7, R13, R14, 40, bf8NoB0B, bf8NoR0B)
	BFMMLA_STORE_4X4(12, 13, 14, 15, R17, R15, 48, bf8NoB1B, bf8NoR1B)

	ADD  R5, R12
	ADD  R5, R12
	SUB  $2, R9
	CBNZ R9, qLoop

done:
	RET
