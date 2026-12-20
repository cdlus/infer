//go:build arm64

#include "asm_arm64_macros.h"

// =========================================================================
// Tiled Multi-Token Prefill: Universal 4x8 SMMLA Panel GEMM + Unpackers!
// Unpacks 4 weight rows ONCE into L1-resident SMMLA 2x8 panel layout, then
// executes pure SMMLA 4 rows x 8 tokens = 32 outputs per call (2,048 OPs/blk)
// across all B=64/128 prompt tokens with ZERO weight re-unpacking!
// NOTE: Never uses R18 (Windows/ARM64 TEB).
// =========================================================================


// 8-Accumulator SMMLA 2-Chunk Core (16 SMMLAs across 8 independent accumulators V8..V15!).
// Fully saturates Qualcomm Oryon's 2-wide SMMLA issue rate (4-cycle latency x 2 pipes = 8 accs!).
// Operands: V16,17=W01[0,1] | V18,19=W23[0,1] | V20,21=XA01[0,1] | V22,23=XA23[0,1] | V24,25=XB01[0,1] | V26,27=XB23[0,1]
#define PANEL8_SMMLA_2CHUNKS \
	SMMLA(8,  16, 20); \
	SMMLA(9,  16, 22); \
	SMMLA(10, 18, 20); \
	SMMLA(11, 18, 22); \
	SMMLA(12, 16, 24); \
	SMMLA(13, 16, 26); \
	SMMLA(14, 18, 24); \
	SMMLA(15, 18, 26); \
	SMMLA(8,  17, 21); \
	SMMLA(9,  17, 23); \
	SMMLA(10, 19, 21); \
	SMMLA(11, 19, 23); \
	SMMLA(12, 17, 25); \
	SMMLA(13, 17, 27); \
	SMMLA(14, 19, 25); \
	SMMLA(15, 19, 27)

// Epilogue: convert 8 int32 SMMLA accumulators V8..V15 -> FP32, scale by dw(V28)*dXA(V29)/dXB(V30)
// using native ARM64 FMUL_ELEM_S (249-251 GOP/s 1T on Oryon!). Preserves V31 (bias).
#define PANEL8_EPILOGUE(dwImm16) \
	SCVTF_4S(8, 8); \
	SCVTF_4S(9, 9); \
	SCVTF_4S(10, 10); \
	SCVTF_4S(11, 11); \
	SCVTF_4S(12, 12); \
	SCVTF_4S(13, 13); \
	SCVTF_4S(14, 14); \
	SCVTF_4S(15, 15); \
	LDR_Q_OFF(28, 0, dwImm16); \
	LDR_Q_OFF(29, 1, 0); \
	LDR_Q_OFF(30, 2, 0); \
	ZIP1_2D(20, 8, 9); \
	ZIP2_2D(21, 8, 9); \
	ZIP1_2D(22, 10, 11); \
	ZIP2_2D(23, 10, 11); \
	FMUL_ELEM_S(24, 29, 28, 0); \
	FMUL_ELEM_S(25, 29, 28, 1); \
	FMUL_ELEM_S(26, 29, 28, 2); \
	FMUL_ELEM_S(27, 29, 28, 3); \
	VFMLA V24.S4, V20.S4, V0.S4; \
	VFMLA V25.S4, V21.S4, V1.S4; \
	VFMLA V26.S4, V22.S4, V2.S4; \
	VFMLA V27.S4, V23.S4, V3.S4; \
	ZIP1_2D(20, 12, 13); \
	ZIP2_2D(21, 12, 13); \
	ZIP1_2D(22, 14, 15); \
	ZIP2_2D(23, 14, 15); \
	FMUL_ELEM_S(24, 30, 28, 0); \
	FMUL_ELEM_S(25, 30, 28, 1); \
	FMUL_ELEM_S(26, 30, 28, 2); \
	FMUL_ELEM_S(27, 30, 28, 3); \
	VFMLA V24.S4, V20.S4, V4.S4; \
	VFMLA V25.S4, V21.S4, V5.S4; \
	VFMLA V26.S4, V22.S4, V6.S4; \
	VFMLA V27.S4, V23.S4, V7.S4

#define ZERO_8_ACCS \
	VEOR V8.B16, V8.B16, V8.B16; \
	VEOR V9.B16, V9.B16, V9.B16; \
	VEOR V10.B16, V10.B16, V10.B16; \
	VEOR V11.B16, V11.B16, V11.B16; \
	VEOR V12.B16, V12.B16, V12.B16; \
	VEOR V13.B16, V13.B16, V13.B16; \
	VEOR V14.B16, V14.B16, V14.B16; \
	VEOR V15.B16, V15.B16, V15.B16

// func gemmPanelSym32_4x8_SMMLAAsm(wPanel, xA, xB *byte, out32 *float32, nBlocks int)
// wPanel: 144B/blk = [16B dw0..3 | 64B W01 | 64B W23]
// xA, xB: 160B/blk = [16B dX | 16B sumX | 64B X01 | 64B X23]
// out32:  [r0..3 x t0..3 | r0..3 x t4..7] (32 floats)
TEXT ·gemmPanelSym32_4x8_SMMLAAsm(SB), NOSPLIT, $0-40
	MOVD wPanel+0(FP), R0
	MOVD xA+8(FP), R1
	MOVD xB+16(FP), R2
	MOVD out32+24(FP), R3
	MOVD nBlocks+32(FP), R4

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	CBZ  R4, done

loop:
	ZERO_8_ACCS
	// Chunks 0 & 1
	LDP_Q_OFF(16, 17, 0, 1)
	LDP_Q_OFF(18, 19, 0, 5)
	LDP_Q_OFF(20, 21, 1, 2)
	LDP_Q_OFF(22, 23, 1, 6)
	LDP_Q_OFF(24, 25, 2, 2)
	LDP_Q_OFF(26, 27, 2, 6)
	PANEL8_SMMLA_2CHUNKS

	// Chunks 2 & 3
	LDP_Q_OFF(16, 17, 0, 3)
	LDP_Q_OFF(18, 19, 0, 7)
	LDP_Q_OFF(20, 21, 1, 4)
	LDP_Q_OFF(22, 23, 1, 8)
	LDP_Q_OFF(24, 25, 2, 4)
	LDP_Q_OFF(26, 27, 2, 8)
	PANEL8_SMMLA_2CHUNKS

	PANEL8_EPILOGUE(0)

	ADD  $144, R0
	ADD  $160, R1
	ADD  $160, R2
	SUB  $1, R4
	CBNZ R4, loop

done:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)
	VST1   [V4.S4, V5.S4, V6.S4, V7.S4], (R3)
	RET

// func gemmPanelMin32_4x8_SMMLAAsm(wPanel, xA, xB *byte, out32 *float32, nBlocks int)
// wPanel: 160B/blk = [16B dw0..3 | 16B dm0..3 (signed additive) | 64B W01 | 64B W23]
// xA, xB: 160B/blk = [16B dX | 16B sumX | 64B X01 | 64B X23]
TEXT ·gemmPanelMin32_4x8_SMMLAAsm(SB), NOSPLIT, $0-40
	MOVD wPanel+0(FP), R0
	MOVD xA+8(FP), R1
	MOVD xB+16(FP), R2
	MOVD out32+24(FP), R3
	MOVD nBlocks+32(FP), R4

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	CBZ  R4, done

loop:
	// Fold dm * sumX into V0..V7 using native FMLA_ELEM_S (0 VDUPs!)
	LDR_Q_OFF(30, 0, 1)        // dm[0..3]
	LDR_Q_OFF(24, 1, 1)        // sumXA[0..3]
	LDR_Q_OFF(25, 2, 1)        // sumXB[0..3]
	FMLA_ELEM_S(0, 24, 30, 0)
	FMLA_ELEM_S(1, 24, 30, 1)
	FMLA_ELEM_S(2, 24, 30, 2)
	FMLA_ELEM_S(3, 24, 30, 3)
	FMLA_ELEM_S(4, 25, 30, 0)
	FMLA_ELEM_S(5, 25, 30, 1)
	FMLA_ELEM_S(6, 25, 30, 2)
	FMLA_ELEM_S(7, 25, 30, 3)

	ZERO_8_ACCS
	// Chunks 0 & 1
	LDP_Q_OFF(16, 17, 0, 2)
	LDP_Q_OFF(18, 19, 0, 6)
	LDP_Q_OFF(20, 21, 1, 2)
	LDP_Q_OFF(22, 23, 1, 6)
	LDP_Q_OFF(24, 25, 2, 2)
	LDP_Q_OFF(26, 27, 2, 6)
	PANEL8_SMMLA_2CHUNKS

	// Chunks 2 & 3
	LDP_Q_OFF(16, 17, 0, 4)
	LDP_Q_OFF(18, 19, 0, 8)
	LDP_Q_OFF(20, 21, 1, 4)
	LDP_Q_OFF(22, 23, 1, 8)
	LDP_Q_OFF(24, 25, 2, 4)
	LDP_Q_OFF(26, 27, 2, 8)
	PANEL8_SMMLA_2CHUNKS

	PANEL8_EPILOGUE(0)

	ADD  $160, R0
	ADD  $160, R1
	ADD  $160, R2
	SUB  $1, R4
	CBNZ R4, loop

done:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)
	VST1   [V4.S4, V5.S4, V6.S4, V7.S4], (R3)
	RET

// func gemmPanelSym16_4x8_SMMLAAsm(wPanel, xA, xB *byte, out32 *float32, nBlocks int)
// wPanel: 160B/blk = [16B dwLo0..3 | 16B dwHi0..3 | 64B W01 | 64B W23] (for Q6_K / Q6_K_I4)
TEXT ·gemmPanelSym16_4x8_SMMLAAsm(SB), NOSPLIT, $0-40
	MOVD wPanel+0(FP), R0
	MOVD xA+8(FP), R1
	MOVD xB+16(FP), R2
	MOVD out32+24(FP), R3
	MOVD nBlocks+32(FP), R4

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	CBZ  R4, done

loop:
	// First 16 elements (chunks 0 & 1, scaled by dwLo at +0)
	ZERO_8_ACCS
	LDP_Q_OFF(16, 17, 0, 2)
	LDP_Q_OFF(18, 19, 0, 6)
	LDP_Q_OFF(20, 21, 1, 2)
	LDP_Q_OFF(22, 23, 1, 6)
	LDP_Q_OFF(24, 25, 2, 2)
	LDP_Q_OFF(26, 27, 2, 6)
	PANEL8_SMMLA_2CHUNKS
	PANEL8_EPILOGUE(0)

	// Next 16 elements (chunks 2 & 3, scaled by dwHi at +16)
	ZERO_8_ACCS
	LDP_Q_OFF(16, 17, 0, 4)
	LDP_Q_OFF(18, 19, 0, 8)
	LDP_Q_OFF(20, 21, 1, 4)
	LDP_Q_OFF(22, 23, 1, 8)
	LDP_Q_OFF(24, 25, 2, 4)
	LDP_Q_OFF(26, 27, 2, 8)
	PANEL8_SMMLA_2CHUNKS
	PANEL8_EPILOGUE(1)

	ADD  $160, R0
	ADD  $160, R1
	ADD  $160, R2
	SUB  $1, R4
	CBNZ R4, loop

done:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R3)
	VST1   [V4.S4, V5.S4, V6.S4, V7.S4], (R3)
	RET

// =========================================================================
// NEON Weight-Panel Unpackers (1x per 4 rows, amortized over B=64..128 tokens!)
// =========================================================================

// func unpackQ8_0_I4ToPanelAsm(w *byte, panel *byte, nBlocks int)
TEXT ·unpackQ8_0_I4ToPanelAsm(SB), NOSPLIT, $0-24
	MOVD w+0(FP), R0
	MOVD panel+8(FP), R1
	MOVD nBlocks+16(FP), R2

loop:
	CBZ  R2, done
	PRFM 544(R0), PLDL1KEEP

	FMOVD.P 8(R0), F20
	FCVTL_4S(20, 20)
	VST1.P [V20.S4], 16(R1)

	VLD1.P 64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	VLD1.P 64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	SUB  $1, R2
	B    loop

done:
	RET

// func unpackIQ4_NL_I4ToPanelAsm(w *byte, panel *byte, nBlocks int)
TEXT ·unpackIQ4_NL_I4ToPanelAsm(SB), NOSPLIT, $0-24
	MOVD w+0(FP), R0
	MOVD panel+8(FP), R1
	MOVD nBlocks+16(FP), R2

	VMOVI $0x0F, V28.B16
	MOVD  $·kIQ4NLTable(SB), R10
	VLD1  (R10), [V31.B16]

loop:
	CBZ  R2, done
	PRFM 288(R0), PLDL1KEEP

	FMOVD.P 8(R0), F20
	FCVTL_4S(20, 20)
	VST1.P [V20.S4], 16(R1)

	VLD1.P 32(R0), [V16.B16, V17.B16]
	VAND  V28.B16, V16.B16, V4.B16
	VUSHR $4, V16.B16, V5.B16
	VTBL  V4.B16, [V31.B16], V4.B16
	VTBL  V5.B16, [V31.B16], V5.B16
	VAND  V28.B16, V17.B16, V6.B16
	VUSHR $4, V17.B16, V7.B16
	VTBL  V6.B16, [V31.B16], V6.B16
	VTBL  V7.B16, [V31.B16], V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	VLD1.P 32(R0), [V16.B16, V17.B16]
	VAND  V28.B16, V16.B16, V4.B16
	VUSHR $4, V16.B16, V5.B16
	VTBL  V4.B16, [V31.B16], V4.B16
	VTBL  V5.B16, [V31.B16], V5.B16
	VAND  V28.B16, V17.B16, V6.B16
	VUSHR $4, V17.B16, V7.B16
	VTBL  V6.B16, [V31.B16], V6.B16
	VTBL  V7.B16, [V31.B16], V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	SUB  $1, R2
	B    loop

done:
	RET

// func unpackIQ4_XS_I4ToPanelAsm(w *byte, panel *byte, nBlocks int)
TEXT ·unpackIQ4_XS_I4ToPanelAsm(SB), NOSPLIT, $0-24
	MOVD w+0(FP), R0
	MOVD panel+8(FP), R1
	MOVD nBlocks+16(FP), R2
	LSR  $3, R2

	VMOVI $0x0F, V28.B16
	MOVD  $·kIQ4NLTable(SB), R10
	VLD1  (R10), [V31.B16]

blkLoop:
	CBZ  R2, done
	PRFM 552(R0), PLDL1KEEP

	FMOVD.P 8(R0), F30
	FCVTL_4S(30, 30)
	MOVD $8, R3

subLoop:
	FMOVS.P 4(R0), F20
	SXTL_8H(20, 20)
	SXTL_4S(20, 20)
	SCVTF_4S(20, 20)
	VFMUL  V30.S4, V20.S4, V20.S4
	VST1.P [V20.S4], 16(R1)

	VLD1.P 32(R0), [V16.B16, V17.B16]
	VAND  V28.B16, V16.B16, V4.B16
	VUSHR $4, V16.B16, V5.B16
	VTBL  V4.B16, [V31.B16], V4.B16
	VTBL  V5.B16, [V31.B16], V5.B16
	VAND  V28.B16, V17.B16, V6.B16
	VUSHR $4, V17.B16, V7.B16
	VTBL  V6.B16, [V31.B16], V6.B16
	VTBL  V7.B16, [V31.B16], V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	VLD1.P 32(R0), [V16.B16, V17.B16]
	VAND  V28.B16, V16.B16, V4.B16
	VUSHR $4, V16.B16, V5.B16
	VTBL  V4.B16, [V31.B16], V4.B16
	VTBL  V5.B16, [V31.B16], V5.B16
	VAND  V28.B16, V17.B16, V6.B16
	VUSHR $4, V17.B16, V7.B16
	VTBL  V6.B16, [V31.B16], V6.B16
	VTBL  V7.B16, [V31.B16], V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	SUB  $1, R3
	CBNZ R3, subLoop

	SUB  $1, R2
	B    blkLoop

done:
	RET

// func unpackQ4_K_I4ToPanelAsm(w *byte, panel *byte, nBlocks int)
// Emits PanelMin32 (160B/32-elem blk) with negated dm = -dmin * m!
TEXT ·unpackQ4_K_I4ToPanelAsm(SB), NOSPLIT, $0-24
	MOVD w+0(FP), R0
	MOVD panel+8(FP), R1
	MOVD nBlocks+16(FP), R2
	LSR  $3, R2

	VMOVI $0x0F, V28.B16
	VEOR  V29.B16, V29.B16, V29.B16

blkLoop:
	CBZ  R2, done
	PRFM 624(R0), PLDL1KEEP

	FMOVD.P 8(R0), F30
	FMOVD.P 8(R0), F31
	ADD     $32, R0            // skip row-order m0..3[0..7]
	FCVTL_4S(30, 30)           // V30 = dw[0..3]
	FCVTL_4S(31, 31)
	VFSUB V31.S4, V29.S4, V31.S4 // V31 = -dmin[0..3]
	MOVD  $4, R3

chunkLoop:
	// ---- Sub-block A (low nibbles, 32 elems) ----
	FMOVS (R0), F20
	SXTL_8H(20, 20)
	SXTL_4S(20, 20)
	SCVTF_4S(20, 20)
	VFMUL  V30.S4, V20.S4, V20.S4
	VST1.P [V20.S4], 16(R1)

	FMOVS 8(R0), F16
	SXTL_8H(16, 16)
	SXTL_4S(16, 16)
	SCVTF_4S(16, 16)
	VFMUL  V31.S4, V16.S4, V16.S4
	VST1.P [V16.S4], 16(R1)

	ADD    $16, R0, R5
	VLD1.P 64(R5), [V4.B16, V5.B16, V6.B16, V7.B16]
	VAND V28.B16, V4.B16, V4.B16
	VAND V28.B16, V5.B16, V5.B16
	VAND V28.B16, V6.B16, V6.B16
	VAND V28.B16, V7.B16, V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	VLD1 (R5), [V4.B16, V5.B16, V6.B16, V7.B16]
	VAND V28.B16, V4.B16, V4.B16
	VAND V28.B16, V5.B16, V5.B16
	VAND V28.B16, V6.B16, V6.B16
	VAND V28.B16, V7.B16, V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	// ---- Sub-block B (high nibbles, 32 elems) ----
	FMOVS 4(R0), F20
	SXTL_8H(20, 20)
	SXTL_4S(20, 20)
	SCVTF_4S(20, 20)
	VFMUL  V30.S4, V20.S4, V20.S4
	VST1.P [V20.S4], 16(R1)

	FMOVS 12(R0), F16
	SXTL_8H(16, 16)
	SXTL_4S(16, 16)
	SCVTF_4S(16, 16)
	VFMUL  V31.S4, V16.S4, V16.S4
	VST1.P [V16.S4], 16(R1)

	ADD    $16, R0, R5
	VLD1.P 64(R5), [V4.B16, V5.B16, V6.B16, V7.B16]
	VUSHR $4, V4.B16, V4.B16
	VUSHR $4, V5.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	VLD1  (R5), [V4.B16, V5.B16, V6.B16, V7.B16]
	VUSHR $4, V4.B16, V4.B16
	VUSHR $4, V5.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	ADD  $144, R0
	SUB  $1, R3
	CBNZ R3, chunkLoop

	SUB  $1, R2
	B    blkLoop

done:
	RET

// Helper: store one quarter (16 elems) of unpacked Q6_K_I4 pair (wA, wB) + scales (V20.S[qIdx], V21.S[qIdx])
// into PanelSym16 quarter at R5 + qOff (scOff in R6, wOff in R7).
#define Q6K_PANEL_STORE_Q(wA, wB, qOff, qIdx) \
	ADD    $qOff, R5, R8; \
	ADD    R6, R8, R9; \
	VST1.P V20.S[qIdx], 4(R9); \
	VST1   V21.S[qIdx], (R9); \
	ZIP1_2D(24, wA, wB); \
	ZIP2_2D(25, wA, wB); \
	ADD    R7, R8, R9; \
	VST1   [V24.B16, V25.B16], (R9)

// func unpackQ6_K_I4ToPanelAsm(w *byte, panel *byte, nBlocks int)
// Emits PanelSym16 (160B/32-elem blk: dwLo[4], dwHi[4], W01[64], W23[64]).
TEXT ·unpackQ6_K_I4ToPanelAsm(SB), NOSPLIT, $0-24
	MOVD w+0(FP), R0
	MOVD panel+8(FP), R1
	MOVD nBlocks+16(FP), R2
	LSR  $3, R2

	VMOVI $0x0F, V28.B16
	VMOVI $0x03, V29.B16
	VMOVI $32, V31.B16

blkLoop:
	CBZ  R2, done
	PRFM 840(R0), PLDL1KEEP

	FMOVD.P 8(R0), F30
	FCVTL_4S(30, 30)           // V30 = dw[0..3]
	MOVD $2, R3                // 2 halves

halfLoop:
	MOVD R1, R5                // panel base for this half (4 x 160B)
	MOVD $0, R11               // is=0 -> scBase=0, is=1 -> scBase=16
	MOVD $32, R12              // is=0 -> w01Base=32, is=1 -> w01Base=64
	MOVD $2, R10               // 2 passes (is=0, is=1)

passLoop:
	// Pair (row 0, row 1)
	Q6K_I4_UNPACK_ROW(V4, V5, V6, V7, V20, F20, 20, 0)
	Q6K_I4_UNPACK_ROW(V8, V9, V10, V11, V21, F21, 21, 1)
	MOVD R11, R6
	MOVD R12, R7
	Q6K_PANEL_STORE_Q(4, 8, 0, 0)
	Q6K_PANEL_STORE_Q(5, 9, 160, 1)
	Q6K_PANEL_STORE_Q(6, 10, 320, 2)
	Q6K_PANEL_STORE_Q(7, 11, 480, 3)

	// Pair (row 2, row 3)
	Q6K_I4_UNPACK_ROW(V4, V5, V6, V7, V20, F20, 20, 2)
	Q6K_I4_UNPACK_ROW(V8, V9, V10, V11, V21, F21, 21, 3)
	ADD  $8, R11, R6
	ADD  $64, R12, R7
	Q6K_PANEL_STORE_Q(4, 8, 0, 0)
	Q6K_PANEL_STORE_Q(5, 9, 160, 1)
	Q6K_PANEL_STORE_Q(6, 10, 320, 2)
	Q6K_PANEL_STORE_Q(7, 11, 480, 3)

	ADD  $16, R11
	ADD  $32, R12
	SUB  $1, R10
	CBNZ R10, passLoop

	ADD  $640, R1
	SUB  $1, R3
	CBNZ R3, halfLoop

	SUB  $1, R2
	B    blkLoop

done:
	RET

// func unpackQ4_0ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)
TEXT ·unpackQ4_0ToPanelAsm(SB), NOSPLIT, $0-32
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD panel+16(FP), R2
	MOVD nBlocks+24(FP), R3

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VMOVI $0x0F, V28.B16
	VMOVI $8, V29.B16

loop:
	CBZ  R3, done
	PRFM 144(R0), PLDL1KEEP
	PRFM 144(R5), PLDL1KEEP
	PRFM 144(R6), PLDL1KEEP
	PRFM 144(R7), PLDL1KEEP

	VLD1.P 2(R0), V20.H[0]
	VLD1.P 2(R5), V20.H[1]
	VLD1.P 2(R6), V20.H[2]
	VLD1.P 2(R7), V20.H[3]
	FCVTL_4S(20, 20)
	VST1.P [V20.S4], 16(R2)

	VLD1.P 16(R0), [V16.B16]
	VLD1.P 16(R5), [V17.B16]
	VAND  V28.B16, V16.B16, V4.B16
	VUSHR $4, V16.B16, V5.B16
	VSUB  V29.B16, V4.B16, V4.B16
	VSUB  V29.B16, V5.B16, V5.B16
	VAND  V28.B16, V17.B16, V6.B16
	VUSHR $4, V17.B16, V7.B16
	VSUB  V29.B16, V6.B16, V6.B16
	VSUB  V29.B16, V7.B16, V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	VLD1.P 16(R6), [V16.B16]
	VLD1.P 16(R7), [V17.B16]
	VAND  V28.B16, V16.B16, V4.B16
	VUSHR $4, V16.B16, V5.B16
	VSUB  V29.B16, V4.B16, V4.B16
	VSUB  V29.B16, V5.B16, V5.B16
	VAND  V28.B16, V17.B16, V6.B16
	VUSHR $4, V17.B16, V7.B16
	VSUB  V29.B16, V6.B16, V6.B16
	VSUB  V29.B16, V7.B16, V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	SUB  $1, R3
	B    loop

done:
	RET

// func unpackQ5_0ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)
TEXT ·unpackQ5_0ToPanelAsm(SB), NOSPLIT, $0-32
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD panel+16(FP), R2
	MOVD nBlocks+24(FP), R3

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VMOVI $0x0F, V31.B16
	VMOVI $0x10, V16.B16
	MOVD  $·q5TblLo(SB), R10
	VLD1  (R10), [V28.B16]
	MOVD  $·q5TblHi(SB), R10
	VLD1  (R10), [V29.B16]
	MOVD  $·q5BitMask(SB), R10
	VLD1  (R10), [V30.B16]

loop:
	CBZ  R3, done
	PRFM 176(R0), PLDL1KEEP
	PRFM 176(R5), PLDL1KEEP
	PRFM 176(R6), PLDL1KEEP
	PRFM 176(R7), PLDL1KEEP

	VLD1.P 2(R0), V20.H[0]
	VLD1.P 2(R5), V20.H[1]
	VLD1.P 2(R6), V20.H[2]
	VLD1.P 2(R7), V20.H[3]
	FCVTL_4S(20, 20)
	VST1.P [V20.S4], 16(R2)

	// Pair (row 0, row 1)
	FMOVS.P 4(R0), F17
	VLD1.P  16(R0), [V18.B16]
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V18.B16, V4.B16
	VORR   V10.B16, V4.B16, V4.B16
	VSUB   V16.B16, V4.B16, V4.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V18.B16, V5.B16
	VORR   V11.B16, V5.B16, V5.B16
	VSUB   V16.B16, V5.B16, V5.B16

	FMOVS.P 4(R5), F17
	VLD1.P  16(R5), [V18.B16]
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V18.B16, V6.B16
	VORR   V10.B16, V6.B16, V6.B16
	VSUB   V16.B16, V6.B16, V6.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V18.B16, V7.B16
	VORR   V11.B16, V7.B16, V7.B16
	VSUB   V16.B16, V7.B16, V7.B16

	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	// Pair (row 2, row 3)
	FMOVS.P 4(R6), F17
	VLD1.P  16(R6), [V18.B16]
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V18.B16, V4.B16
	VORR   V10.B16, V4.B16, V4.B16
	VSUB   V16.B16, V4.B16, V4.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V18.B16, V5.B16
	VORR   V11.B16, V5.B16, V5.B16
	VSUB   V16.B16, V5.B16, V5.B16

	FMOVS.P 4(R7), F17
	VLD1.P  16(R7), [V18.B16]
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V18.B16, V6.B16
	VORR   V10.B16, V6.B16, V6.B16
	VSUB   V16.B16, V6.B16, V6.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V18.B16, V7.B16
	VORR   V11.B16, V7.B16, V7.B16
	VSUB   V16.B16, V7.B16, V7.B16

	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	SUB  $1, R3
	B    loop

done:
	RET

// func unpackQ5_1ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)
// Emits PanelMin32 (160B/blk) with positive dm = +m!
TEXT ·unpackQ5_1ToPanelAsm(SB), NOSPLIT, $0-32
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD panel+16(FP), R2
	MOVD nBlocks+24(FP), R3

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VMOVI $0x0F, V31.B16
	VMOVI $0x10, V16.B16
	MOVD  $·q5TblLo(SB), R10
	VLD1  (R10), [V28.B16]
	MOVD  $·q5TblHi(SB), R10
	VLD1  (R10), [V29.B16]
	MOVD  $·q5BitMask(SB), R10
	VLD1  (R10), [V30.B16]

loop:
	CBZ  R3, done
	PRFM 192(R0), PLDL1KEEP
	PRFM 192(R5), PLDL1KEEP
	PRFM 192(R6), PLDL1KEEP
	PRFM 192(R7), PLDL1KEEP

	VLD1.P 2(R0), V20.H[0]
	VLD1.P 2(R0), V21.H[0]
	VLD1.P 2(R5), V20.H[1]
	VLD1.P 2(R5), V21.H[1]
	VLD1.P 2(R6), V20.H[2]
	VLD1.P 2(R6), V21.H[2]
	VLD1.P 2(R7), V20.H[3]
	VLD1.P 2(R7), V21.H[3]
	FCVTL_4S(20, 20)
	FCVTL_4S(21, 21)
	VST1.P [V20.S4, V21.S4], 32(R2)

	// Pair (row 0, row 1)
	FMOVS.P 4(R0), F17
	VLD1.P  16(R0), [V18.B16]
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V18.B16, V4.B16
	VORR   V10.B16, V4.B16, V4.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V18.B16, V5.B16
	VORR   V11.B16, V5.B16, V5.B16

	FMOVS.P 4(R5), F17
	VLD1.P  16(R5), [V18.B16]
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V18.B16, V6.B16
	VORR   V10.B16, V6.B16, V6.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V18.B16, V7.B16
	VORR   V11.B16, V7.B16, V7.B16

	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	// Pair (row 2, row 3)
	FMOVS.P 4(R6), F17
	VLD1.P  16(R6), [V18.B16]
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V18.B16, V4.B16
	VORR   V10.B16, V4.B16, V4.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V18.B16, V5.B16
	VORR   V11.B16, V5.B16, V5.B16

	FMOVS.P 4(R7), F17
	VLD1.P  16(R7), [V18.B16]
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V18.B16, V6.B16
	VORR   V10.B16, V6.B16, V6.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V18.B16, V7.B16
	VORR   V11.B16, V7.B16, V7.B16

	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	SUB  $1, R3
	B    loop

done:
	RET

// Helper: quantize 32 float32s from srcReg into two 16B int8 regs (qLo, qHi),
// storing f32 d at dOff(R4) and f32 sumX = d * sum(q) at sumOff(R4).
// Uses F28=1/127, F29=127.0, F30=0.0. Clobbers V0..V13.
#define QUANT32_SMMLA_TOK(srcReg, qLo, qHi, dOff, sumOff, zLbl, hLbl) \
	VLD1.P 64(srcReg), [V0.S4, V1.S4, V2.S4, V3.S4]; \
	VLD1.P 64(srcReg), [V4.S4, V5.S4, V6.S4, V7.S4]; \
	VFABS  V0.S4, V8.S4; \
	VFABS  V1.S4, V9.S4; \
	VFABS  V2.S4, V10.S4; \
	VFABS  V3.S4, V11.S4; \
	VFMAXNM V9.S4, V8.S4, V8.S4; \
	VFMAXNM V11.S4, V10.S4, V10.S4; \
	VFMAXNM V10.S4, V8.S4, V8.S4; \
	VFABS  V4.S4, V9.S4; \
	VFABS  V5.S4, V10.S4; \
	VFABS  V6.S4, V11.S4; \
	VFABS  V7.S4, V12.S4; \
	VFMAXNM V10.S4, V9.S4, V9.S4; \
	VFMAXNM V12.S4, V11.S4, V11.S4; \
	VFMAXNM V11.S4, V9.S4, V9.S4; \
	VFMAXNM V9.S4, V8.S4, V8.S4; \
	VFMAXNMV V8.S4, V8; \
	FMULS F28, F8, F9; \
	FCMPS F30, F8; \
	BEQ   zLbl; \
	FDIVS F8, F29, F10; \
	B     hLbl; \
zLbl: \
	FMOVS F30, F10; \
hLbl: \
	WORD $(0x1E23C000 | (9<<5) | 9); \
	WORD $(0x1EE24000 | (9<<5) | 9); \
	FMOVS F9, dOff(R4); \
	VDUP  V10.S[0], V10.S4; \
	VFMUL V10.S4, V0.S4, V0.S4; \
	VFMUL V10.S4, V1.S4, V1.S4; \
	VFMUL V10.S4, V2.S4, V2.S4; \
	VFMUL V10.S4, V3.S4, V3.S4; \
	VFMUL V10.S4, V4.S4, V4.S4; \
	VFMUL V10.S4, V5.S4, V5.S4; \
	VFMUL V10.S4, V6.S4, V6.S4; \
	VFMUL V10.S4, V7.S4, V7.S4; \
	FCVTNS_4S(0, 0); \
	FCVTNS_4S(1, 1); \
	FCVTNS_4S(2, 2); \
	FCVTNS_4S(3, 3); \
	FCVTNS_4S(4, 4); \
	FCVTNS_4S(5, 5); \
	FCVTNS_4S(6, 6); \
	FCVTNS_4S(7, 7); \
	VADD  V1.S4, V0.S4, V8.S4; \
	VADD  V3.S4, V2.S4, V11.S4; \
	VADD  V5.S4, V4.S4, V12.S4; \
	VADD  V7.S4, V6.S4, V13.S4; \
	VADD  V11.S4, V8.S4, V8.S4; \
	VADD  V13.S4, V12.S4, V12.S4; \
	VADD  V12.S4, V8.S4, V8.S4; \
	VADDV V8.S4, V8; \
	SCVTF_4S(8, 8); \
	FMULS F9, F8, F8; \
	FMOVS F8, sumOff(R4); \
	SQXTN_4H(0, 0); \
	SQXTN2_8H(0, 1); \
	SQXTN_4H(2, 2); \
	SQXTN2_8H(2, 3); \
	SQXTN_8B(qLo, 0); \
	SQXTN2_16B(qLo, 2); \
	SQXTN_4H(4, 4); \
	SQXTN2_8H(4, 5); \
	SQXTN_4H(6, 6); \
	SQXTN2_8H(6, 7); \
	SQXTN_8B(qHi, 4); \
	SQXTN2_16B(qHi, 6)

// func quantizePackSMMLA4Asm(x0, x1, x2, x3 *float32, dst *byte, nBlocks int)
// Single-pass NEON F32 -> SMMLA4 160B/block packer (0 intermediate Q8_0 buffer!).
TEXT ·quantizePackSMMLA4Asm(SB), NOSPLIT, $0-48
	MOVD x0+0(FP), R0
	MOVD x1+8(FP), R1
	MOVD x2+16(FP), R2
	MOVD x3+24(FP), R3
	MOVD dst+32(FP), R4
	MOVD nBlocks+40(FP), R5

	MOVW  $0x3C010204, R10     // float32(1.0 / 127.0)
	FMOVS R10, F28
	MOVW  $0x42FE0000, R10     // float32(127.0)
	FMOVS R10, F29
	FMOVS $0.0, F30

loop:
	CBZ  R5, done
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R1), PLDL1KEEP
	PRFM 256(R2), PLDL1KEEP
	PRFM 256(R3), PLDL1KEEP

	QUANT32_SMMLA_TOK(R0, 16, 17, 0, 16, z0, h0)
	QUANT32_SMMLA_TOK(R1, 18, 19, 4, 20, z1, h1)
	ZIP1_2D(20, 16, 18)
	ZIP2_2D(21, 16, 18)
	ZIP1_2D(22, 17, 19)
	ZIP2_2D(23, 17, 19)
	ADD  $32, R4, R6
	VST1 [V20.B16, V21.B16, V22.B16, V23.B16], (R6)

	QUANT32_SMMLA_TOK(R2, 16, 17, 8, 24, z2, h2)
	QUANT32_SMMLA_TOK(R3, 18, 19, 12, 28, z3, h3)
	ZIP1_2D(20, 16, 18)
	ZIP2_2D(21, 16, 18)
	ZIP1_2D(22, 17, 19)
	ZIP2_2D(23, 17, 19)
	ADD  $96, R4, R6
	VST1 [V20.B16, V21.B16, V22.B16, V23.B16], (R6)

	ADD  $160, R4
	SUB  $1, R5
	B    loop

done:
	RET

// =========================================================================
// Fused Multi-Quad 4xB SMMLA Panel GEMMs with 4x4 NEON Transpose + Direct Strided Store!
// Eliminates 32x Go->Asm call overhead and 100% of Go scalar transpose/scatter loops!
// Panel4xBArgs offsets:
//   0:WPanel 8:XSMMLA 16:Dst 24:Bias 32:Res 40:QStride 48:DstStrideBytes 56:ResStrideBytes 64:NBlocks 72:NQuads
// =========================================================================


// func gemmPanelSym32_4xB_SMMLAAsm(args *Panel4xBArgs)
TEXT ·gemmPanelSym32_4xB_SMMLAAsm(SB), NOSPLIT, $0-8
	PANEL4XB_PROLOGUE

qLoop:
	MOVD R11, R0
	MOVD R12, R1
	MOVD R12, R2
	CMP  $2, R9
	BLT  oneQuad
	ADD  R5, R12, R2
oneQuad:
	MOVD R8, R4
	PANEL4XB_ZERO_FP32

kLoop:
	ZERO_8_ACCS
	LDP_Q_OFF(16, 17, 0, 1)
	LDP_Q_OFF(18, 19, 0, 5)
	LDP_Q_OFF(20, 21, 1, 2)
	LDP_Q_OFF(22, 23, 1, 6)
	LDP_Q_OFF(24, 25, 2, 2)
	LDP_Q_OFF(26, 27, 2, 6)
	PANEL8_SMMLA_2CHUNKS

	LDP_Q_OFF(16, 17, 0, 3)
	LDP_Q_OFF(18, 19, 0, 7)
	LDP_Q_OFF(20, 21, 1, 4)
	LDP_Q_OFF(22, 23, 1, 8)
	LDP_Q_OFF(24, 25, 2, 4)
	LDP_Q_OFF(26, 27, 2, 8)
	PANEL8_SMMLA_2CHUNKS

	PANEL8_EPILOGUE(0)

	ADD  $144, R0
	ADD  $160, R1
	ADD  $160, R2
	SUB  $1, R4
	CBNZ R4, kLoop

	TRANSPOSE_STORE_QUAD(0, 1, 2, 3, symNoBA, symNoRA)
	CMP  $2, R9
	BLT  done
	TRANSPOSE_STORE_QUAD(4, 5, 6, 7, symNoBB, symNoRB)
	ADD  R5, R12
	ADD  R5, R12
	SUB  $2, R9
	CBNZ R9, qLoop

done:
	RET

// func gemmPanelMin32_4xB_SMMLAAsm(args *Panel4xBArgs)
TEXT ·gemmPanelMin32_4xB_SMMLAAsm(SB), NOSPLIT, $0-8
	PANEL4XB_PROLOGUE

qLoop:
	MOVD R11, R0
	MOVD R12, R1
	MOVD R12, R2
	CMP  $2, R9
	BLT  oneQuad
	ADD  R5, R12, R2
oneQuad:
	MOVD R8, R4
	PANEL4XB_ZERO_FP32

kLoop:
	LDR_Q_OFF(30, 0, 1)
	LDR_Q_OFF(24, 1, 1)
	LDR_Q_OFF(25, 2, 1)
	FMLA_ELEM_S(0, 24, 30, 0)
	FMLA_ELEM_S(1, 24, 30, 1)
	FMLA_ELEM_S(2, 24, 30, 2)
	FMLA_ELEM_S(3, 24, 30, 3)
	FMLA_ELEM_S(4, 25, 30, 0)
	FMLA_ELEM_S(5, 25, 30, 1)
	FMLA_ELEM_S(6, 25, 30, 2)
	FMLA_ELEM_S(7, 25, 30, 3)

	ZERO_8_ACCS
	LDP_Q_OFF(16, 17, 0, 2)
	LDP_Q_OFF(18, 19, 0, 6)
	LDP_Q_OFF(20, 21, 1, 2)
	LDP_Q_OFF(22, 23, 1, 6)
	LDP_Q_OFF(24, 25, 2, 2)
	LDP_Q_OFF(26, 27, 2, 6)
	PANEL8_SMMLA_2CHUNKS

	LDP_Q_OFF(16, 17, 0, 4)
	LDP_Q_OFF(18, 19, 0, 8)
	LDP_Q_OFF(20, 21, 1, 4)
	LDP_Q_OFF(22, 23, 1, 8)
	LDP_Q_OFF(24, 25, 2, 4)
	LDP_Q_OFF(26, 27, 2, 8)
	PANEL8_SMMLA_2CHUNKS

	PANEL8_EPILOGUE(0)

	ADD  $160, R0
	ADD  $160, R1
	ADD  $160, R2
	SUB  $1, R4
	CBNZ R4, kLoop

	TRANSPOSE_STORE_QUAD(0, 1, 2, 3, minNoBA, minNoRA)
	CMP  $2, R9
	BLT  done
	TRANSPOSE_STORE_QUAD(4, 5, 6, 7, minNoBB, minNoRB)
	ADD  R5, R12
	ADD  R5, R12
	SUB  $2, R9
	CBNZ R9, qLoop

done:
	RET

// func gemmPanelSym16_4xB_SMMLAAsm(args *Panel4xBArgs)
TEXT ·gemmPanelSym16_4xB_SMMLAAsm(SB), NOSPLIT, $0-8
	PANEL4XB_PROLOGUE

qLoop:
	MOVD R11, R0
	MOVD R12, R1
	MOVD R12, R2
	CMP  $2, R9
	BLT  oneQuad
	ADD  R5, R12, R2
oneQuad:
	MOVD R8, R4
	PANEL4XB_ZERO_FP32

kLoop:
	ZERO_8_ACCS
	LDP_Q_OFF(16, 17, 0, 2)
	LDP_Q_OFF(18, 19, 0, 6)
	LDP_Q_OFF(20, 21, 1, 2)
	LDP_Q_OFF(22, 23, 1, 6)
	LDP_Q_OFF(24, 25, 2, 2)
	LDP_Q_OFF(26, 27, 2, 6)
	PANEL8_SMMLA_2CHUNKS
	PANEL8_EPILOGUE(0)

	ZERO_8_ACCS
	LDP_Q_OFF(16, 17, 0, 4)
	LDP_Q_OFF(18, 19, 0, 8)
	LDP_Q_OFF(20, 21, 1, 4)
	LDP_Q_OFF(22, 23, 1, 8)
	LDP_Q_OFF(24, 25, 2, 4)
	LDP_Q_OFF(26, 27, 2, 8)
	PANEL8_SMMLA_2CHUNKS
	PANEL8_EPILOGUE(1)

	ADD  $160, R0
	ADD  $160, R1
	ADD  $160, R2
	SUB  $1, R4
	CBNZ R4, kLoop

	TRANSPOSE_STORE_QUAD(0, 1, 2, 3, s16NoBA, s16NoRA)
	CMP  $2, R9
	BLT  done
	TRANSPOSE_STORE_QUAD(4, 5, 6, 7, s16NoBB, s16NoRB)
	ADD  R5, R12
	ADD  R5, R12
	SUB  $2, R9
	CBNZ R9, qLoop

done:
	RET

// =========================================================================
// func packF32QuadTransposedAsm(x0, x1, x2, x3 *float32, dst *float32, nBlocks int)
// Packs 4 float32 activation rows [t0..t3] into contiguous transposed 4-float columns
// [k0: t0..3 | k1: t0..3 | ...] (512B per 32-elem block) using NEON 4x4 transpose!
// =========================================================================
TEXT ·packF32QuadTransposedAsm(SB), NOSPLIT, $0-48
	MOVD x0+0(FP), R0
	MOVD x1+8(FP), R1
	MOVD x2+16(FP), R2
	MOVD x3+24(FP), R3
	MOVD dst+32(FP), R4
	MOVD nBlocks+40(FP), R5
	CBZ  R5, done
	LSL  $3, R5, R5 // 8 groups of 4 floats per 32-elem block

loop:
	VLD1.P 16(R0), [V0.S4]
	VLD1.P 16(R1), [V1.S4]
	VLD1.P 16(R2), [V2.S4]
	VLD1.P 16(R3), [V3.S4]
	TRN1_4S(8, 0, 1)
	TRN2_4S(9, 0, 1)
	TRN1_4S(10, 2, 3)
	TRN2_4S(11, 2, 3)
	ZIP1_2D(16, 8, 10)
	ZIP1_2D(17, 9, 11)
	ZIP2_2D(18, 8, 10)
	ZIP2_2D(19, 9, 11)
	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R4)
	SUB  $1, R5
	CBNZ R5, loop

done:
	RET

// =========================================================================
// func unpackF16ToPanelAsm(wBase *byte, wStride uintptr, panel *byte, nBlocks int)
// Interleaves 4 consecutive F16 weight rows in 8-elem (16B) chunks into 64B cache-line blocks
// (256B per 32-elem block) for L1-resident gemmPanelF16_4xB_NEONAsm!
// =========================================================================
TEXT ·unpackF16ToPanelAsm(SB), NOSPLIT, $0-32
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R6
	MOVD panel+16(FP), R4
	MOVD nBlocks+24(FP), R5
	CBZ  R5, done
	ADD  R6, R0, R1
	ADD  R6, R1, R2
	ADD  R6, R2, R3
	LSL  $2, R5, R5 // 4 groups of 8 F16 elems (16B) per 32-elem block

loop:
	VLD1.P 16(R0), [V0.B16]
	VLD1.P 16(R1), [V1.B16]
	VLD1.P 16(R2), [V2.B16]
	VLD1.P 16(R3), [V3.B16]
	VST1.P [V0.B16, V1.B16, V2.B16, V3.B16], 64(R4)
	SUB  $1, R5
	CBNZ R5, loop

done:
	RET

// =========================================================================
// func gemmPanelF16_4xB_NEONAsm(args *Panel4xBArgs)
// Multi-quad 4x8 NEON FP16->FP32 GEMM with exact FP32 accumulation, 4x4 NEON transpose,
// fused Bias + Residual add, and direct strided stores! (8x weight & FCVTL reuse!)
// =========================================================================
#define F16_PANEL8_4K \
	VLD1.P 64(R1), [V24.S4, V25.S4, V26.S4, V27.S4]; \
	VLD1.P 32(R2), [V28.S4, V29.S4]; \
	FMLA_ELEM_S(0, 24, 20, 0); \
	FMLA_ELEM_S(1, 24, 21, 0); \
	FMLA_ELEM_S(2, 24, 22, 0); \
	FMLA_ELEM_S(3, 24, 23, 0); \
	FMLA_ELEM_S(4, 28, 20, 0); \
	FMLA_ELEM_S(5, 28, 21, 0); \
	FMLA_ELEM_S(6, 28, 22, 0); \
	FMLA_ELEM_S(7, 28, 23, 0); \
	FMLA_ELEM_S(0, 25, 20, 1); \
	FMLA_ELEM_S(1, 25, 21, 1); \
	FMLA_ELEM_S(2, 25, 22, 1); \
	FMLA_ELEM_S(3, 25, 23, 1); \
	FMLA_ELEM_S(4, 29, 20, 1); \
	FMLA_ELEM_S(5, 29, 21, 1); \
	FMLA_ELEM_S(6, 29, 22, 1); \
	FMLA_ELEM_S(7, 29, 23, 1); \
	VLD1.P 32(R2), [V28.S4, V29.S4]; \
	FMLA_ELEM_S(0, 26, 20, 2); \
	FMLA_ELEM_S(1, 26, 21, 2); \
	FMLA_ELEM_S(2, 26, 22, 2); \
	FMLA_ELEM_S(3, 26, 23, 2); \
	FMLA_ELEM_S(4, 28, 20, 2); \
	FMLA_ELEM_S(5, 28, 21, 2); \
	FMLA_ELEM_S(6, 28, 22, 2); \
	FMLA_ELEM_S(7, 28, 23, 2); \
	FMLA_ELEM_S(0, 27, 20, 3); \
	FMLA_ELEM_S(1, 27, 21, 3); \
	FMLA_ELEM_S(2, 27, 22, 3); \
	FMLA_ELEM_S(3, 27, 23, 3); \
	FMLA_ELEM_S(4, 29, 20, 3); \
	FMLA_ELEM_S(5, 29, 21, 3); \
	FMLA_ELEM_S(6, 29, 22, 3); \
	FMLA_ELEM_S(7, 29, 23, 3)

TEXT ·gemmPanelF16_4xB_NEONAsm(SB), NOSPLIT, $0-8
	PANEL4XB_PROLOGUE

qLoop:
	MOVD R11, R0
	MOVD R12, R1
	MOVD R12, R2
	CMP  $2, R9
	BLT  oneQuad
	ADD  R5, R12, R2
oneQuad:
	LSL  $2, R8, R4 // 4 groups of 8 K-elems per 32-elem block
	PANEL4XB_ZERO_FP32

k8Loop:
	PRFM 256(R0), PLDL1KEEP
	VLD1.P 64(R0), [V16.B16, V17.B16, V18.B16, V19.B16]
	FCVTL_4S(20, 16)
	FCVTL_4S(21, 17)
	FCVTL_4S(22, 18)
	FCVTL_4S(23, 19)
	F16_PANEL8_4K

	FCVTL2_4S(20, 16)
	FCVTL2_4S(21, 17)
	FCVTL2_4S(22, 18)
	FCVTL2_4S(23, 19)
	F16_PANEL8_4K

	SUB  $1, R4
	CBNZ R4, k8Loop

	TRANSPOSE_STORE_QUAD(0, 1, 2, 3, f16NoBA, f16NoRA)
	CMP  $2, R9
	BLT  done
	TRANSPOSE_STORE_QUAD(4, 5, 6, 7, f16NoBB, f16NoRB)
	ADD  R5, R12
	ADD  R5, R12
	SUB  $2, R9
	CBNZ R9, qLoop

done:
	RET
