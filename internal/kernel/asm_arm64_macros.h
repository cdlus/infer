// Shared AArch64 NEON / SDOT / SMMLA / BF16 instruction encoding macros for Go Plan9 asm.
// NOTE: On Windows/ARM64, R18 is reserved by the OS (TEB). NEVER use R18 in any routine!
#include "textflag.h"

// NOTE: On Windows/ARM64, R18 is reserved by the OS (TEB). NEVER use R18 in any routine!
// Raw AArch64 AdvSIMD instruction macros for Go assembler:
// SDOT Vd.4S, Vn.16B, Vm.16B  -> 0x4E809400 | (Vm<<16) | (Vn<<5) | Vd
// FCVTL  Vd.4S, Vn.4H         -> 0x0E217800 | (Vn<<5) | Vd
// FCVTL2 Vd.4S, Vn.8H         -> 0x4E217800 | (Vn<<5) | Vd
// SCVTF  Vd.4S, Vn.4S         -> 0x4E21D800 | (Vn<<5) | Vd
// FCVT   Sd, Hn               -> 0x1EE24000 | (Vn<<5) | Vd
#define SDOT(vd, vn, vm)   WORD $(0x4E809400 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FCVTL_4S(vd, vn)   WORD $(0x0E217800 | ((vn)<<5) | (vd))
#define FCVTL2_4S(vd, vn)  WORD $(0x4E217800 | ((vn)<<5) | (vd))
#define SCVTF_4S(vd, vn)   WORD $(0x4E21D800 | ((vn)<<5) | (vd))
#define SXTL_8H(vd, vn)    WORD $(0x0F08A400 | ((vn)<<5) | (vd))
#define SXTL2_8H(vd, vn)   WORD $(0x4F08A400 | ((vn)<<5) | (vd))
#define SXTL_4S(vd, vn)    WORD $(0x0F10A400 | ((vn)<<5) | (vd))
#define SXTL2_4S(vd, vn)   WORD $(0x4F10A400 | ((vn)<<5) | (vd))
#define SMMLA(vd, vn, vm)    WORD $(0x4E80A400 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP1_2D(vd, vn, vm)  WORD $(0x4EC03800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP2_2D(vd, vn, vm)  WORD $(0x4EC07800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define MLA_4S(vd, vn, vm)   WORD $(0x4EA09400 | ((vm)<<16) | ((vn)<<5) | (vd))
#define MUL_4S(vd, vn, vm)   WORD $(0x4EA09C00 | ((vm)<<16) | ((vn)<<5) | (vd))
#define SMULL_4S(vd, vn, vm) WORD $(0x0E60C000 | ((vm)<<16) | ((vn)<<5) | (vd))
#define SMLAL2_4S(vd, vn, vm) WORD $(0x4E608000 | ((vm)<<16) | ((vn)<<5) | (vd))
#define BFMMLA(vd, vn, vm)   WORD $(0x6E40EC00 | ((vm)<<16) | ((vn)<<5) | (vd))
#define BFDOT(vd, vn, vm)    WORD $(0x6E40FC00 | ((vm)<<16) | ((vn)<<5) | (vd))
#define BFCVTN(vd, vn)       WORD $(0x0EA16800 | ((vn)<<5) | (vd))
#define BFCVTN2(vd, vn)      WORD $(0x4EA16800 | ((vn)<<5) | (vd))
#define SHLL_4S_16(vd, vn)   WORD $(0x2E613800 | ((vn)<<5) | (vd))
#define SHLL2_4S_16(vd, vn)  WORD $(0x6E613800 | ((vn)<<5) | (vd))
#define ZIP1_8H(vd, vn, vm)  WORD $(0x4E403800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP2_8H(vd, vn, vm)  WORD $(0x4E407800 | ((vm)<<16) | ((vn)<<5) | (vd))

// ARMv8.2 FEAT_FHM (FP16 x FP16 -> FP32 widening FMA: fmlal=0x4E20EC00, fmlal2=0x6E20CC00)
#define FMLAL_4S(vd, vn, vm)   WORD $(0x4E20EC00 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FMLAL2_4S(vd, vn, vm)  WORD $(0x6E20CC00 | ((vm)<<16) | ((vn)<<5) | (vd))

// ARMv8.3 FEAT_FCMA (complex FP32 multiply-accumulate for interleaved RoPE)
#define FCMLA_4S_0(vd, vn, vm)  WORD $(0x6E80C400 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FCMLA_4S_90(vd, vn, vm) WORD $(0x6E80CC00 | ((vm)<<16) | ((vn)<<5) | (vd))

// ARMv8.6 FEAT_I8MM unsigned x signed dot & matrix multiply
#define USDOT(vd, vn, vm)      WORD $(0x4E809C00 | ((vm)<<16) | ((vn)<<5) | (vd))
#define USMMLA(vd, vn, vm)     WORD $(0x4E80AC00 | ((vm)<<16) | ((vn)<<5) | (vd))

// Generic byte-vector TBL2 / ZIP / UZP macros (vn first, vm second — avoids Plan9 reversed order!)
#define TBL2_16B(vd, vn, vm)   WORD $(0x4E002000 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP1_16B(vd, vn, vm)   WORD $(0x4E003800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP2_16B(vd, vn, vm)   WORD $(0x4E007800 | ((vm)<<16) | ((vn)<<5) | (vd))

// Fast 128-bit / 256-bit Q-register loads (immediate scaled by 16 bytes)
#define LDP_Q_OFF(vt1, vt2, rn, imm16) WORD $(0xAD400000 | ((imm16)<<15) | ((vt2)<<10) | ((rn)<<5) | (vt1))
#define LDR_Q_OFF(vt, rn, imm16)       WORD $(0x3DC00000 | ((imm16)<<10) | ((rn)<<5) | (vt))
#define TRN1_4S(vd, vn, vm)            WORD $(0x4E802800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define TRN2_4S(vd, vn, vm)            WORD $(0x4E806800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FMUL_ELEM_S(vd, vn, vm, idx)   WORD $(0x4F809000 | (((idx)&1)<<21) | (((vm)&31)<<16) | ((((idx)>>1)&1)<<11) | ((vn)<<5) | (vd))
#define FMLA_ELEM_S(vd, vn, vm, idx)   WORD $(0x4F801000 | (((idx)&1)<<21) | (((vm)&31)<<16) | ((((idx)>>1)&1)<<11) | ((vn)<<5) | (vd))
#define FMAXNM_4S(vd, vn, vm)          WORD $(0x4E20C400 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FMINNM_4S(vd, vn, vm)          WORD $(0x4EA0C400 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FMAXNMV_S(vd, vn)              WORD $(0x6E30C800 | ((vn)<<5) | (vd))
#define FDIV_4S(vd, vn, vm)            WORD $(0x6E20FC00 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FMLS_4S(vd, vn, vm)            WORD $(0x4EA0CC00 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FNEG_4S(vd, vn)                WORD $(0x6EA0F800 | ((vn)<<5) | (vd))

#define FCVTN_4H(vd, vn)   WORD $(0x0E216800 | ((vn)<<5) | (vd))
#define FCVTN2_8H(vd, vn)  WORD $(0x4E216800 | ((vn)<<5) | (vd))
#define FCVTNS_4S(vd, vn)  WORD $(0x4E21A800 | ((vn)<<5) | (vd))
#define SQXTN_4H(vd, vn)   WORD $(0x0E614800 | ((vn)<<5) | (vd))
#define SQXTN2_8H(vd, vn)  WORD $(0x4E614800 | ((vn)<<5) | (vd))
#define SQXTN_8B(vd, vn)   WORD $(0x0E214800 | ((vn)<<5) | (vd))
#define SQXTN2_16B(vd, vn) WORD $(0x4E214800 | ((vn)<<5) | (vd))

// Shared Panel 4xB GEMM prologue / zero / 4x4 transpose-store macros (used by SMMLA, F16, and BF16 panels).
#define TRANSPOSE_STORE_QUAD(r0, r1, r2, r3, noBiasLbl, noResLbl) \
	TRN1_4S(8, r0, r1); \
	TRN2_4S(9, r0, r1); \
	TRN1_4S(10, r2, r3); \
	TRN2_4S(11, r2, r3); \
	ZIP1_2D(16, 8, 10); \
	ZIP1_2D(17, 9, 11); \
	ZIP2_2D(18, 8, 10); \
	ZIP2_2D(19, 9, 11); \
	CBZ  R14, noBiasLbl; \
	VFADD V31.S4, V16.S4, V16.S4; \
	VFADD V31.S4, V17.S4, V17.S4; \
	VFADD V31.S4, V18.S4, V18.S4; \
	VFADD V31.S4, V19.S4, V19.S4; \
noBiasLbl: \
	CBZ  R15, noResLbl; \
	VLD1 (R15), [V20.S4]; \
	ADD  R7, R15; \
	VLD1 (R15), [V21.S4]; \
	ADD  R7, R15; \
	VLD1 (R15), [V22.S4]; \
	ADD  R7, R15; \
	VLD1 (R15), [V23.S4]; \
	ADD  R7, R15; \
	VFADD V20.S4, V16.S4, V16.S4; \
	VFADD V21.S4, V17.S4, V17.S4; \
	VFADD V22.S4, V18.S4, V18.S4; \
	VFADD V23.S4, V19.S4, V19.S4; \
noResLbl: \
	VST1 [V16.S4], (R13); \
	ADD  R6, R13; \
	VST1 [V17.S4], (R13); \
	ADD  R6, R13; \
	VST1 [V18.S4], (R13); \
	ADD  R6, R13; \
	VST1 [V19.S4], (R13); \
	ADD  R6, R13

#define PANEL4XB_PROLOGUE \
	MOVD args+0(FP), R10; \
	MOVD 0(R10), R11; \
	MOVD 8(R10), R12; \
	MOVD 16(R10), R13; \
	MOVD 24(R10), R14; \
	MOVD 32(R10), R15; \
	MOVD 40(R10), R5; \
	MOVD 48(R10), R6; \
	MOVD 56(R10), R7; \
	MOVD 64(R10), R8; \
	MOVD 72(R10), R9; \
	CBZ  R9, done; \
	CBZ  R8, done; \
	CBZ  R14, noBiasLoad; \
	VLD1 (R14), [V31.S4]; \
noBiasLoad:

#define PANEL4XB_ZERO_FP32 \
	VEOR V0.B16, V0.B16, V0.B16; \
	VEOR V1.B16, V1.B16, V1.B16; \
	VEOR V2.B16, V2.B16, V2.B16; \
	VEOR V3.B16, V3.B16, V3.B16; \
	VEOR V4.B16, V4.B16, V4.B16; \
	VEOR V5.B16, V5.B16, V5.B16; \
	VEOR V6.B16, V6.B16, V6.B16; \
	VEOR V7.B16, V7.B16, V7.B16

// Helper: unpack 1 sequential row (52B at R0) of Q6_K_I4 into 4x16B (w0..w3) + f32 scaled scReg = dw * sc[0,2,4,6]
#define Q6K_I4_UNPACK_ROW(w0, w1, w2, w3, scReg, scF, scNum, dwIdx) \
	VLD1.P  32(R0), [V12.B16, V13.B16]; \
	VLD1.P  16(R0), [V14.B16]; \
	FMOVS.P 4(R0), scF; \
	SXTL_8H(scNum, scNum); \
	SXTL_4S(scNum, scNum); \
	SCVTF_4S(scNum, scNum); \
	VDUP  V30.S[dwIdx], V15.S4; \
	VFMUL V15.S4, scReg.S4, scReg.S4; \
	VAND  V28.B16, V12.B16, w0.B16; \
	VAND  V29.B16, V14.B16, V15.B16; \
	VSHL  $4, V15.B16, V15.B16; \
	VORR  V15.B16, w0.B16, w0.B16; \
	VSUB  V31.B16, w0.B16, w0.B16; \
	VAND  V28.B16, V13.B16, w1.B16; \
	VUSHR $2, V14.B16, V15.B16; \
	VAND  V29.B16, V15.B16, V15.B16; \
	VSHL  $4, V15.B16, V15.B16; \
	VORR  V15.B16, w1.B16, w1.B16; \
	VSUB  V31.B16, w1.B16, w1.B16; \
	VUSHR $4, V12.B16, w2.B16; \
	VUSHR $4, V14.B16, V15.B16; \
	VAND  V29.B16, V15.B16, V15.B16; \
	VSHL  $4, V15.B16, V15.B16; \
	VORR  V15.B16, w2.B16, w2.B16; \
	VSUB  V31.B16, w2.B16, w2.B16; \
	VUSHR $4, V13.B16, w3.B16; \
	VUSHR $6, V14.B16, V15.B16; \
	VSHL  $4, V15.B16, V15.B16; \
	VORR  V15.B16, w3.B16, w3.B16; \
	VSUB  V31.B16, w3.B16, w3.B16


