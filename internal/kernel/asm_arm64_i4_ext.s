//go:build arm64

#include "asm_arm64_macros.h"

// Runs 8x SMMLA on unpacked row pair (V4,V5) & (V6,V7) against already-loaded
// X01 (V12..V15), X23 (V24..V27), dX (V23), scales (V21, V22) -> accumulates into outA, outB!
#define SMMLA_4X4_PAIR(outA, outB) \
	ZIP1_2D(8, 4, 6); \
	ZIP2_2D(9, 4, 6); \
	ZIP1_2D(10, 5, 7); \
	ZIP2_2D(11, 5, 7); \
	VEOR V16.B16, V16.B16, V16.B16; \
	VEOR V17.B16, V17.B16, V17.B16; \
	SMMLA(16, 8, 12); \
	SMMLA(17, 8, 24); \
	SMMLA(16, 9, 13); \
	SMMLA(17, 9, 25); \
	SMMLA(16, 10, 14); \
	SMMLA(17, 10, 26); \
	SMMLA(16, 11, 15); \
	SMMLA(17, 11, 27); \
	SCVTF_4S(16, 16); \
	SCVTF_4S(17, 17); \
	ZIP1_2D(18, 16, 17); \
	ZIP2_2D(19, 16, 17); \
	VFMUL V23.S4, V21.S4, V21.S4; \
	VFMUL V23.S4, V22.S4, V22.S4; \
	VFMLA V21.S4, V18.S4, outA.S4; \
	VFMLA V22.S4, V19.S4, outB.S4

// =========================================================================
// func matVecQ8_0_I4SDOTNR8Asm(w0, w1, x *byte, out *float32, nBlocks int)
// 8-row dual-stream KleidiAI Q8_0_I4 SDOT micro-kernel:
//   - w0 points to rows [r..r+3] (136B/block), w1 points to rows [r+4..r+7] (136B/block)
//   - Loads shared Q8_0 activation X ONCE across all 8 rows (halves X loads & FCVTL/VDUP!)
//   - Keeps 8 independent SDOT accumulators saturating Oryon's 2-wide SDOT pipes!
// =========================================================================
TEXT ·matVecQ8_0_I4SDOTNR8Asm(SB), NOSPLIT, $0-40
	MOVD w0+0(FP), R0
	MOVD w1+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16

q8i8_loop:
	CBZ  R4, q8i8_done
	PRFM 544(R0), PLDL1KEEP
	PRFM 544(R1), PLDL1KEEP

	// Load shared activation block X ONCE for all 8 rows!
	VLD1.P 2(R2), V20.H[0]
	VLD1.P 32(R2), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	// Group 0 (rows 0..3): 8B d0..3 + 128B qs0..3
	FMOVD.P 8(R0), F21
	VLD1.P  64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]
	VLD1.P  64(R0), [V8.B16, V9.B16, V10.B16, V11.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	SDOT(16, 4, 24)
	SDOT(16, 5, 25)
	SDOT(17, 6, 24)
	SDOT(17, 7, 25)
	SDOT(18, 8, 24)
	SDOT(18, 9, 25)
	SDOT(19, 10, 24)
	SDOT(19, 11, 25)

	// Group 1 (rows 4..7): 8B d4..7 + 128B qs4..7
	FMOVD.P 8(R1), F22
	VLD1.P  64(R1), [V4.B16, V5.B16, V6.B16, V7.B16]
	VLD1.P  64(R1), [V8.B16, V9.B16, V10.B16, V11.B16]

	VEOR V26.B16, V26.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16

	SDOT(26, 4, 24)
	SDOT(26, 5, 25)
	SDOT(27, 6, 24)
	SDOT(27, 7, 25)
	SDOT(28, 8, 24)
	SDOT(28, 9, 25)
	SDOT(29, 10, 24)
	SDOT(29, 11, 25)

	// Reduce Group 0
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	// Reduce Group 1
	VADDP V27.S4, V26.S4, V26.S4
	VADDP V29.S4, V28.S4, V28.S4
	VADDP V28.S4, V26.S4, V26.S4
	SCVTF_4S(26, 26)
	FCVTL_4S(22, 22)
	VFMUL V20.S4, V22.S4, V22.S4
	VFMLA V22.S4, V26.S4, V1.S4

	SUBS $1, R4, R4
	BNE  q8i8_loop

q8i8_done:
	VST1 [V0.S4, V1.S4], (R3)
	RET

// =========================================================================
// func matVecQ8_0_I8SDOTAsm(w, x *byte, out *float32, nBlocks int)
// True single-stream 8-row Q8_0_I8 SDOT micro-kernel (272B/block = 16B fp16 d0..7 + 256B qs0..7):
//   - 1 sequential DRAM stream (halves hardware prefetcher streams & DRAM bank switches!)
//   - 1 VLD1 loads all 8 FP16 scales -> FCVTL + FCVTL2
//   - Loads shared Q8_0 activation X ONCE across all 8 rows
// =========================================================================
TEXT ·matVecQ8_0_I8SDOTAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD out+16(FP), R2
	MOVD nBlocks+24(FP), R3

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16

q8s1_loop:
	CBZ  R3, q8s1_done
	PRFM 1088(R0), PLDL1KEEP
	PRFM 1152(R0), PLDL1KEEP
	PRFM 1216(R0), PLDL1KEEP
	PRFM 1280(R0), PLDL1KEEP

	// Load shared activation block X ONCE for all 8 rows
	VLD1.P 2(R1), V20.H[0]
	VLD1.P 32(R1), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	// Load all 8 FP16 scales in ONE 16B load!
	VLD1.P 16(R0), [V21.H8]
	FCVTL_4S(22, 21)
	FCVTL2_4S(23, 21)

	// Group 0 (rows 0..3): 128B sequential qs
	VLD1.P 64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]
	VLD1.P 64(R0), [V8.B16, V9.B16, V10.B16, V11.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	SDOT(16, 4, 24)
	SDOT(16, 5, 25)
	SDOT(17, 6, 24)
	SDOT(17, 7, 25)
	SDOT(18, 8, 24)
	SDOT(18, 9, 25)
	SDOT(19, 10, 24)
	SDOT(19, 11, 25)

	// Group 1 (rows 4..7): 128B sequential qs
	VLD1.P 64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]
	VLD1.P 64(R0), [V8.B16, V9.B16, V10.B16, V11.B16]

	VEOR V26.B16, V26.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16

	SDOT(26, 4, 24)
	SDOT(26, 5, 25)
	SDOT(27, 6, 24)
	SDOT(27, 7, 25)
	SDOT(28, 8, 24)
	SDOT(28, 9, 25)
	SDOT(29, 10, 24)
	SDOT(29, 11, 25)

	// Reduce Group 0
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	VFMUL V20.S4, V22.S4, V22.S4
	VFMLA V22.S4, V16.S4, V0.S4

	// Reduce Group 1
	VADDP V27.S4, V26.S4, V26.S4
	VADDP V29.S4, V28.S4, V28.S4
	VADDP V28.S4, V26.S4, V26.S4
	SCVTF_4S(26, 26)
	VFMUL V20.S4, V23.S4, V23.S4
	VFMLA V23.S4, V26.S4, V1.S4

	SUBS $1, R3, R3
	BNE  q8s1_loop

q8s1_done:
	VST1 [V0.S4, V1.S4], (R2)
	RET

// =========================================================================
// func unpackQ8_0_I8ToPanelAsm(wGroup8, panel *byte, nBlocks, half int)
// Unpacks either rows 0..3 (half==0) or rows 4..7 (half==1) of a Q8_0_I8 8-row group
// (272B/block: [8B d0..3 | 8B d4..7 | 128B qs0..3 | 128B qs4..7]) into PanelSym32 (144B/blk).
// =========================================================================
TEXT ·unpackQ8_0_I8ToPanelAsm(SB), NOSPLIT, $0-32
	MOVD wGroup8+0(FP), R0
	MOVD panel+8(FP), R1
	MOVD nBlocks+16(FP), R2
	MOVD half+24(FP), R3

	CBZ R2, uq8i8_done
	CBZ R3, uq8i8_lo_loop

uq8i8_hi_loop:
	PRFM 544(R0), PLDL1KEEP
	FMOVD 8(R0), F20
	FCVTL_4S(20, 20)
	VST1.P [V20.S4], 16(R1)

	ADD $144, R0, R4
	VLD1.P 64(R4), [V4.B16, V5.B16, V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	VLD1 (R4), [V4.B16, V5.B16, V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	ADD  $272, R0, R0
	SUBS $1, R2, R2
	BNE  uq8i8_hi_loop
	RET

uq8i8_lo_loop:
	PRFM 544(R0), PLDL1KEEP
	FMOVD (R0), F20
	FCVTL_4S(20, 20)
	VST1.P [V20.S4], 16(R1)

	ADD $16, R0, R4
	VLD1.P 64(R4), [V4.B16, V5.B16, V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	VLD1 (R4), [V4.B16, V5.B16, V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	ADD  $272, R0, R0
	SUBS $1, R2, R2
	BNE  uq8i8_lo_loop

uq8i8_done:
	RET

// =========================================================================
// func unpackQ8_0_I8_8ToPanelsAsm(wGroup8, panel0, panel1 *byte, nBlocks int)
// Single-stream sequential unpack of ALL 8 rows of a Q8_0_I8 group (272B/block)
// into two PanelSym32 buffers (panel0 = rows 0..3, panel1 = rows 4..7) in ONE DRAM pass!
// =========================================================================
TEXT ·unpackQ8_0_I8_8ToPanelsAsm(SB), NOSPLIT, $0-32
	MOVD wGroup8+0(FP), R0
	MOVD panel0+8(FP), R1
	MOVD panel1+16(FP), R2
	MOVD nBlocks+24(FP), R3

uq8i8_8p_loop:
	CBZ  R3, uq8i8_8p_done
	PRFM 1088(R0), PLDL1KEEP
	PRFM 1152(R0), PLDL1KEEP
	PRFM 1216(R0), PLDL1KEEP
	PRFM 1280(R0), PLDL1KEEP

	// Load all 8 FP16 scales in ONE 16B sequential load!
	VLD1.P 16(R0), [V20.H8]
	FCVTL2_4S(21, 20)
	FCVTL_4S(20, 20)
	VST1.P [V20.S4], 16(R1)
	VST1.P [V21.S4], 16(R2)

	// Rows 0..3 (128B sequential -> panel0)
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

	// Rows 4..7 (128B sequential -> panel1)
	VLD1.P 64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	VLD1.P 64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R2)

	SUBS $1, R3, R3
	BNE  uq8i8_8p_loop

uq8i8_8p_done:
	RET

// Runs 8x SMMLA on a sequential 64B pair of Q8_0_I8 rows against X01(V12..V15), X23(V24..V27), dX(V23)
// into accumulators outA, outB (V0..V7). Uses all 32 NEON regs with zero spills!
#define SMMLA_I8_8X4_PAIR(scaleVec, laneA, laneB, outA, outB) \
	VLD1.P 64(R0), [V8.B16, V9.B16, V10.B16, V11.B16]; \
	ZIP1_2D(16, 8, 10); \
	ZIP2_2D(17, 8, 10); \
	ZIP1_2D(18, 9, 11); \
	ZIP2_2D(19, 9, 11); \
	VEOR V28.B16, V28.B16, V28.B16; \
	VEOR V29.B16, V29.B16, V29.B16; \
	SMMLA(28, 16, 12); \
	SMMLA(29, 16, 24); \
	SMMLA(28, 17, 13); \
	SMMLA(29, 17, 25); \
	SMMLA(28, 18, 14); \
	SMMLA(29, 18, 26); \
	SMMLA(28, 19, 15); \
	SMMLA(29, 19, 27); \
	SCVTF_4S(28, 28); \
	SCVTF_4S(29, 29); \
	ZIP1_2D(30, 28, 29); \
	ZIP2_2D(31, 28, 29); \
	VDUP scaleVec.S[laneA], V22.S4; \
	VFMUL V23.S4, V22.S4, V22.S4; \
	VFMLA V22.S4, V30.S4, outA.S4; \
	VDUP scaleVec.S[laneB], V22.S4; \
	VFMUL V23.S4, V22.S4, V22.S4; \
	VFMLA V22.S4, V31.S4, outB.S4

// =========================================================================
// func gemmQ8_0_I8_8x4_SMMLAAsm(wGroup8, xPacked *byte, out32 *float32, nBlocks int)
// Single-stream 8-row x 4-token ARMv8.6 I8MM SMMLA GEMM directly over Q8_0_I8!
//   - Streams 272B/block 100% sequentially (saturates LPDDR5X at 114 GB/s, ZERO unpacking!)
//   - Amortizes xPacked loads across all 8 rows (2x fewer X loads, 0 double weight reads!)
// =========================================================================
TEXT ·gemmQ8_0_I8_8x4_SMMLAAsm(SB), NOSPLIT, $0-32
	MOVD wGroup8+0(FP), R0
	MOVD xPacked+8(FP), R1
	MOVD out32+16(FP), R2
	MOVD nBlocks+24(FP), R3

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16

gq8i8_8x4_loop:
	CBZ  R3, gq8i8_8x4_done
	PRFM 1088(R0), PLDL1KEEP
	PRFM 1152(R0), PLDL1KEEP
	PRFM 1216(R0), PLDL1KEEP
	PRFM 1280(R0), PLDL1KEEP

	// Load shared 4-token activation block ONCE for all 8 rows!
	VLD1.P 32(R1), [V23.S4, V24.S4]
	VLD1.P 64(R1), [V12.B16, V13.B16, V14.B16, V15.B16]
	VLD1.P 64(R1), [V24.B16, V25.B16, V26.B16, V27.B16]

	// Load all 8 FP16 scales in ONE 16B sequential load (read hi BEFORE lo!)
	VLD1.P 16(R0), [V20.H8]
	FCVTL2_4S(21, 20)
	FCVTL_4S(20, 20)

	SMMLA_I8_8X4_PAIR(V20, 0, 1, V0, V1)
	SMMLA_I8_8X4_PAIR(V20, 2, 3, V2, V3)
	SMMLA_I8_8X4_PAIR(V21, 0, 1, V4, V5)
	SMMLA_I8_8X4_PAIR(V21, 2, 3, V6, V7)

	SUBS $1, R3, R3
	BNE  gq8i8_8x4_loop

gq8i8_8x4_done:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R2)
	VST1   [V4.S4, V5.S4, V6.S4, V7.S4], (R2)
	RET

// =========================================================================
// func gemmQ8_0_I8_4x4_SMMLAAsm(wGroup8, xPacked *byte, out16 *float32, nBlocks, half int)
// 4x4 SMMLA GEMM over either half (0 = rows 0..3, 1 = rows 4..7) of a Q8_0_I8 8-row group.
// =========================================================================
TEXT ·gemmQ8_0_I8_4x4_SMMLAAsm(SB), NOSPLIT, $0-40
	MOVD wGroup8+0(FP), R0
	MOVD xPacked+8(FP), R1
	MOVD out16+16(FP), R2
	MOVD nBlocks+24(FP), R3
	MOVD half+32(FP), R4

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

	MOVD $0, R5   // scale offset (0 or 8)
	MOVD $16, R6  // qs offset (16 or 144)
	CBZ  R4, gq8i8_loop
	MOVD $8, R5
	MOVD $144, R6

gq8i8_loop:
	CBZ  R3, gq8i8_done
	PRFM 544(R0), PLDL1KEEP

	VLD1.P 32(R1), [V23.S4, V24.S4]
	VLD1.P 64(R1), [V12.B16, V13.B16, V14.B16, V15.B16]
	VLD1.P 64(R1), [V24.B16, V25.B16, V26.B16, V27.B16]

	ADD   R5, R0, R7
	FMOVD (R7), F20
	FCVTL_4S(20, 20)

	ADD R6, R0, R7
	// Pair (row 0, row 1)
	VDUP V20.S[0], V21.S4
	VDUP V20.S[1], V22.S4
	VLD1.P 64(R7), [V4.B16, V5.B16, V6.B16, V7.B16]
	SMMLA_4X4_PAIR(V0, V1)

	// Pair (row 2, row 3)
	VDUP V20.S[2], V21.S4
	VDUP V20.S[3], V22.S4
	VLD1 (R7), [V4.B16, V5.B16, V6.B16, V7.B16]
	SMMLA_4X4_PAIR(V2, V3)

	ADD  $272, R0, R0
	SUBS $1, R3, R3
	BNE  gq8i8_loop

gq8i8_done:
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R2)
	RET

// =========================================================================
// func matVecQ4_0_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)
// Single-stream sequential Q4_0_I4 (72B/4 rows: 8B d0..3 + 64B qs0..3) SDOT kernel!
// =========================================================================
TEXT ·matVecQ4_0_I4SDOTAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD out+16(FP), R2
	MOVD nBlocks+24(FP), R3

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V26.B16
	VMOVI $8, V27.B16

q4i4_loop:
	CBZ  R3, q4i4_done
	PRFM 288(R0), PLDL1KEEP

	VLD1.P 2(R1), V20.H[0]
	VLD1.P 32(R1), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	FMOVD.P 8(R0), F21
	VLD1.P  64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	VAND  V26.B16, V4.B16, V8.B16
	VUSHR $4, V4.B16, V9.B16
	VSUB  V27.B16, V8.B16, V8.B16
	VSUB  V27.B16, V9.B16, V9.B16
	SDOT(16, 8, 24)
	SDOT(16, 9, 25)

	VAND  V26.B16, V5.B16, V10.B16
	VUSHR $4, V5.B16, V11.B16
	VSUB  V27.B16, V10.B16, V10.B16
	VSUB  V27.B16, V11.B16, V11.B16
	SDOT(17, 10, 24)
	SDOT(17, 11, 25)

	VAND  V26.B16, V6.B16, V12.B16
	VUSHR $4, V6.B16, V13.B16
	VSUB  V27.B16, V12.B16, V12.B16
	VSUB  V27.B16, V13.B16, V13.B16
	SDOT(18, 12, 24)
	SDOT(18, 13, 25)

	VAND  V26.B16, V7.B16, V14.B16
	VUSHR $4, V7.B16, V15.B16
	VSUB  V27.B16, V14.B16, V14.B16
	VSUB  V27.B16, V15.B16, V15.B16
	SDOT(19, 14, 24)
	SDOT(19, 15, 25)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)

	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	SUBS $1, R3, R3
	BNE  q4i4_loop

q4i4_done:
	VST1 [V0.S4], (R2)
	RET

// =========================================================================
// func matVecQ5_0_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)
// Single-stream sequential Q5_0_I4 (88B/4 rows: 8B d0..3 + 16B qh0..3 + 64B qs0..3) SDOT kernel!
// =========================================================================
TEXT ·matVecQ5_0_I4SDOTAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD out+16(FP), R2
	MOVD nBlocks+24(FP), R3

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V26.B16
	VMOVI $0x10, V27.B16
	MOVD  $·q5TblLo(SB), R10
	VLD1  (R10), [V28.B16]
	MOVD  $·q5TblHi(SB), R10
	VLD1  (R10), [V29.B16]
	MOVD  $·q5BitMask(SB), R10
	VLD1  (R10), [V30.B16]

q5i4_loop:
	CBZ  R3, q5i4_done
	PRFM 352(R0), PLDL1KEEP

	VLD1.P 2(R1), V20.H[0]
	VLD1.P 32(R1), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	FMOVD.P 8(R0), F21
	VLD1.P  16(R0), [V2.B16]
	VLD1.P  64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	// Row 0 (qh0 in V2.S[0])
	VDUP   V2.S[0], V3.S4
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V4.B16, V8.B16
	VORR   V14.B16, V8.B16, V8.B16
	VSUB   V27.B16, V8.B16, V8.B16
	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V4.B16, V9.B16
	VORR   V15.B16, V9.B16, V9.B16
	VSUB   V27.B16, V9.B16, V9.B16
	SDOT(16, 8, 24)
	SDOT(16, 9, 25)

	// Row 1 (qh1 in V2.S[1])
	VDUP   V2.S[1], V3.S4
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V5.B16, V10.B16
	VORR   V14.B16, V10.B16, V10.B16
	VSUB   V27.B16, V10.B16, V10.B16
	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V5.B16, V11.B16
	VORR   V15.B16, V11.B16, V11.B16
	VSUB   V27.B16, V11.B16, V11.B16
	SDOT(17, 10, 24)
	SDOT(17, 11, 25)

	// Row 2 (qh2 in V2.S[2])
	VDUP   V2.S[2], V3.S4
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V6.B16, V12.B16
	VORR   V14.B16, V12.B16, V12.B16
	VSUB   V27.B16, V12.B16, V12.B16
	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V6.B16, V13.B16
	VORR   V15.B16, V13.B16, V13.B16
	VSUB   V27.B16, V13.B16, V13.B16
	SDOT(18, 12, 24)
	SDOT(18, 13, 25)

	// Row 3 (qh3 in V2.S[3])
	VDUP   V2.S[3], V3.S4
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V7.B16, V8.B16
	VORR   V14.B16, V8.B16, V8.B16
	VSUB   V27.B16, V8.B16, V8.B16
	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V7.B16, V9.B16
	VORR   V15.B16, V9.B16, V9.B16
	VSUB   V27.B16, V9.B16, V9.B16
	SDOT(19, 8, 24)
	SDOT(19, 9, 25)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)

	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	SUBS $1, R3, R3
	BNE  q5i4_loop

q5i4_done:
	VST1 [V0.S4], (R2)
	RET

// =========================================================================
// func unpackQ4_0_I4ToPanelAsm(w, panel *byte, nBlocks int)
// Single-stream Q4_0_I4 (72B/blk) -> PanelSym32 (144B/blk) for 4xB SMMLA prefill!
// =========================================================================
TEXT ·unpackQ4_0_I4ToPanelAsm(SB), NOSPLIT, $0-24
	MOVD w+0(FP), R0
	MOVD panel+8(FP), R1
	MOVD nBlocks+16(FP), R2

	VMOVI $0x0F, V28.B16
	VMOVI $8, V29.B16

q4i4p_loop:
	CBZ  R2, q4i4p_done
	PRFM 288(R0), PLDL1KEEP

	FMOVD.P 8(R0), F20
	FCVTL_4S(20, 20)
	VST1.P  [V20.S4], 16(R1)

	VLD1.P 64(R0), [V16.B16, V17.B16, V18.B16, V19.B16]

	// Pair (row 0, row 1)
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
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	// Pair (row 2, row 3)
	VAND  V28.B16, V18.B16, V4.B16
	VUSHR $4, V18.B16, V5.B16
	VSUB  V29.B16, V4.B16, V4.B16
	VSUB  V29.B16, V5.B16, V5.B16
	VAND  V28.B16, V19.B16, V6.B16
	VUSHR $4, V19.B16, V7.B16
	VSUB  V29.B16, V6.B16, V6.B16
	VSUB  V29.B16, V7.B16, V7.B16
	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	SUBS $1, R2, R2
	BNE  q4i4p_loop

q4i4p_done:
	RET

// =========================================================================
// func unpackQ5_0_I4ToPanelAsm(w, panel *byte, nBlocks int)
// Single-stream Q5_0_I4 (88B/blk) -> PanelSym32 (144B/blk) for 4xB SMMLA prefill!
// =========================================================================
TEXT ·unpackQ5_0_I4ToPanelAsm(SB), NOSPLIT, $0-24
	MOVD w+0(FP), R0
	MOVD panel+8(FP), R1
	MOVD nBlocks+16(FP), R2

	VMOVI $0x0F, V31.B16
	VMOVI $0x10, V16.B16
	MOVD  $·q5TblLo(SB), R10
	VLD1  (R10), [V28.B16]
	MOVD  $·q5TblHi(SB), R10
	VLD1  (R10), [V29.B16]
	MOVD  $·q5BitMask(SB), R10
	VLD1  (R10), [V30.B16]

q5i4p_loop:
	CBZ  R2, q5i4p_done
	PRFM 352(R0), PLDL1KEEP

	FMOVD.P 8(R0), F20
	FCVTL_4S(20, 20)
	VST1.P  [V20.S4], 16(R1)

	VLD1.P 16(R0), [V21.B16] // qh0..3
	VLD1.P 64(R0), [V22.B16, V23.B16, V24.B16, V25.B16] // qs0..3

	// Row 0
	VDUP   V21.S[0], V17.S4
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V22.B16, V4.B16
	VORR   V10.B16, V4.B16, V4.B16
	VSUB   V16.B16, V4.B16, V4.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V22.B16, V5.B16
	VORR   V11.B16, V5.B16, V5.B16
	VSUB   V16.B16, V5.B16, V5.B16

	// Row 1
	VDUP   V21.S[1], V17.S4
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V23.B16, V6.B16
	VORR   V10.B16, V6.B16, V6.B16
	VSUB   V16.B16, V6.B16, V6.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V23.B16, V7.B16
	VORR   V11.B16, V7.B16, V7.B16
	VSUB   V16.B16, V7.B16, V7.B16

	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	// Row 2
	VDUP   V21.S[2], V17.S4
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V24.B16, V4.B16
	VORR   V10.B16, V4.B16, V4.B16
	VSUB   V16.B16, V4.B16, V4.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V24.B16, V5.B16
	VORR   V11.B16, V5.B16, V5.B16
	VSUB   V16.B16, V5.B16, V5.B16

	// Row 3
	VDUP   V21.S[3], V17.S4
	VTBL   V28.B16, [V17.B16], V10.B16
	VCMTST V30.B16, V10.B16, V10.B16
	VAND   V16.B16, V10.B16, V10.B16
	VAND   V31.B16, V25.B16, V6.B16
	VORR   V10.B16, V6.B16, V6.B16
	VSUB   V16.B16, V6.B16, V6.B16
	VTBL   V29.B16, [V17.B16], V11.B16
	VCMTST V30.B16, V11.B16, V11.B16
	VAND   V16.B16, V11.B16, V11.B16
	VUSHR  $4, V25.B16, V7.B16
	VORR   V11.B16, V7.B16, V7.B16
	VSUB   V16.B16, V7.B16, V7.B16

	ZIP1_2D(8, 4, 6)
	ZIP2_2D(9, 4, 6)
	ZIP1_2D(10, 5, 7)
	ZIP2_2D(11, 5, 7)
	VST1.P [V8.B16, V9.B16, V10.B16, V11.B16], 64(R1)

	SUBS $1, R2, R2
	BNE  q5i4p_loop

q5i4p_done:
	RET

// =========================================================================
// func gemmQ4_0_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)
// Single-stream Q4_0_I4 (72B/blk) 4x4 SMMLA batched prefill GEMM!
// =========================================================================
TEXT ·gemmQ4_0_I4_4x4_SMMLAAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD xPacked+8(FP), R2
	MOVD out16+16(FP), R3
	MOVD nBlocks+24(FP), R4

	VEOR  V0.B16, V0.B16, V0.B16
	VEOR  V1.B16, V1.B16, V1.B16
	VEOR  V2.B16, V2.B16, V2.B16
	VEOR  V3.B16, V3.B16, V3.B16
	VMOVI $0x0F, V28.B16
	VMOVI $8, V29.B16

q4i4s_loop:
	CBZ  R4, q4i4s_done
	PRFM 288(R0), PLDL1KEEP

	VLD1.P 16(R2), [V23.S4]
	ADD    $16, R2
	VLD1.P 64(R2), [V12.B16, V13.B16, V14.B16, V15.B16]
	VLD1.P 64(R2), [V24.B16, V25.B16, V26.B16, V27.B16]

	FMOVD.P 8(R0), F20
	FCVTL_4S(20, 20)

	// Pair (row 0, row 1)
	VLD1.P 32(R0), [V16.B16, V17.B16]
	VAND  V28.B16, V16.B16, V4.B16
	VUSHR $4, V16.B16, V5.B16
	VSUB  V29.B16, V4.B16, V4.B16
	VSUB  V29.B16, V5.B16, V5.B16
	VAND  V28.B16, V17.B16, V6.B16
	VUSHR $4, V17.B16, V7.B16
	VSUB  V29.B16, V6.B16, V6.B16
	VSUB  V29.B16, V7.B16, V7.B16
	VDUP  V20.S[0], V21.S4
	VDUP  V20.S[1], V22.S4
	SMMLA_4X4_PAIR(V0, V1)

	// Pair (row 2, row 3)
	VLD1.P 32(R0), [V16.B16, V17.B16]
	VAND  V28.B16, V16.B16, V4.B16
	VUSHR $4, V16.B16, V5.B16
	VSUB  V29.B16, V4.B16, V4.B16
	VSUB  V29.B16, V5.B16, V5.B16
	VAND  V28.B16, V17.B16, V6.B16
	VUSHR $4, V17.B16, V7.B16
	VSUB  V29.B16, V6.B16, V6.B16
	VSUB  V29.B16, V7.B16, V7.B16
	VDUP  V20.S[2], V21.S4
	VDUP  V20.S[3], V22.S4
	SMMLA_4X4_PAIR(V2, V3)

	SUBS $1, R4, R4
	BNE  q4i4s_loop

q4i4s_done:
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R3)
	RET

// =========================================================================
// func gemmQ5_0_I4_4x4_SMMLAAsm(w *byte, xPacked *byte, out16 *float32, nBlocks int)
// Single-stream Q5_0_I4 (88B/blk: 8B d0..3 + 16B qh0..3 + 64B qs0..3) 4x4 SMMLA GEMM!
// =========================================================================
TEXT ·gemmQ5_0_I4_4x4_SMMLAAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD xPacked+8(FP), R2
	MOVD out16+16(FP), R3
	MOVD nBlocks+24(FP), R4

	VEOR  V0.B16, V0.B16, V0.B16
	VEOR  V1.B16, V1.B16, V1.B16
	VEOR  V2.B16, V2.B16, V2.B16
	VEOR  V3.B16, V3.B16, V3.B16
	VMOVI $0x0F, V31.B16
	MOVD  $·q5TblLo(SB), R10
	VLD1  (R10), [V28.B16]
	MOVD  $·q5TblHi(SB), R10
	VLD1  (R10), [V29.B16]
	MOVD  $·q5BitMask(SB), R10
	VLD1  (R10), [V30.B16]

q5i4s_loop:
	CBZ  R4, q5i4s_done
	PRFM 352(R0), PLDL1KEEP

	VLD1.P 16(R2), [V23.S4]
	ADD    $16, R2
	VLD1.P 64(R2), [V12.B16, V13.B16, V14.B16, V15.B16]
	VLD1.P 64(R2), [V24.B16, V25.B16, V26.B16, V27.B16]

	FMOVD.P 8(R0), F20
	FCVTL_4S(20, 20)
	MOVD R0, R5
	ADD  $16, R0, R6
	ADD  $80, R0, R0

	// Pair (row 0, row 1)
	VMOVI   $0x10, V16.B16
	FMOVS.P 4(R5), F17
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

	FMOVS.P 4(R5), F17
	VLD1.P  16(R6), [V18.B16]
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

	VDUP V20.S[0], V21.S4
	VDUP V20.S[1], V22.S4
	SMMLA_4X4_PAIR(V0, V1)

	// Pair (row 2, row 3)
	VMOVI   $0x10, V16.B16
	FMOVS.P 4(R5), F17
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

	FMOVS.P 4(R5), F17
	VLD1.P  16(R6), [V18.B16]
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

	VDUP V20.S[2], V21.S4
	VDUP V20.S[3], V22.S4
	SMMLA_4X4_PAIR(V2, V3)

	SUBS $1, R4, R4
	BNE  q5i4s_loop

q5i4s_done:
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R3)
	RET
