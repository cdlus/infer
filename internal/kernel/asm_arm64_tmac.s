//go:build arm64

#include "textflag.h"

// NOTE: On Windows/ARM64, R18 is reserved by the OS (TEB). NEVER use R18 in any routine!
// Raw AArch64 AdvSIMD encodings for T-MAC (EuroSys 2025) single-cycle TBL1_16B kernels:
//   TBL  Vd.16B, {Vn.16B}, Vm.16B : 0x4E000000 | (Vm<<16) | (Vn<<5) | Vd
//   SADDW  Vd.8H, Vn.8H, Vm.8B   : 0x0E201000 | (Vm<<16) | (Vn<<5) | Vd
//   SADDW2 Vd.8H, Vn.8H, Vm.16B  : 0x4E201000 | (Vm<<16) | (Vn<<5) | Vd
//   SADDW  Vd.4S, Vn.4S, Vm.4H   : 0x0E601000 | (Vm<<16) | (Vn<<5) | Vd
//   SADDW2 Vd.4S, Vn.4S, Vm.8H   : 0x4E601000 | (Vm<<16) | (Vn<<5) | Vd
//   SHL  Vd.4S, Vn.4S, #imm      : 0x4F205400 | (imm<<16) | (Vn<<5) | Vd  (imm in 0..31 -> immh=0100, immb=imm)
//   SCVTF Vd.4S, Vn.4S           : 0x4E21D800 | (Vn<<5) | Vd
#define TBL1_16B(vd, vn, vm)    WORD $(0x4E000000 | ((vm)<<16) | ((vn)<<5) | (vd))
#define SADDW_8H(vd, vn, vm)    WORD $(0x0E201000 | ((vm)<<16) | ((vn)<<5) | (vd))
#define SADDW2_8H(vd, vn, vm)   WORD $(0x4E201000 | ((vm)<<16) | ((vn)<<5) | (vd))
#define SADDW_4S(vd, vn, vm)    WORD $(0x0E601000 | ((vm)<<16) | ((vn)<<5) | (vd))
#define SADDW2_4S(vd, vn, vm)   WORD $(0x4E601000 | ((vm)<<16) | ((vn)<<5) | (vd))
#define SCVTF_4S(vd, vn)        WORD $(0x4E21D800 | ((vn)<<5) | (vd))
#define USHR_16B_4(vd, vn)      WORD $(0x6F0C0400 | ((vn)<<5) | (vd))
#define ADD_4S(vd, vn, vm)      WORD $(0x4EA08400 | ((vm)<<16) | ((vn)<<5) | (vd))
#define SHL_4S_1(vd, vn)        WORD $(0x4F215400 | ((vn)<<5) | (vd))
#define SHL_4S_2(vd, vn)        WORD $(0x4F225400 | ((vn)<<5) | (vd))
#define SHL_4S_3(vd, vn)        WORD $(0x4F235400 | ((vn)<<5) | (vd))

// =========================================================================
// func tmac2BitTile32Neon(packed *byte, lut *int8, scales *float32, out *float32, nGroups int, sx float32)
// Evaluates 32 output rows x (nGroups*4) columns of 2-bit bipolar weights using
// ZERO multiplications in the inner loop: 2 x TBL1_16B per bit-plane = 128 MACs!
// Uses int16 inner accumulators flushed to int32 every 32 groups (max |sum| = 32*124 = 3968 << 32767!).
// =========================================================================
TEXT ·tmac2BitTile32Neon(SB), NOSPLIT, $0-44
	MOVD  packed+0(FP), R0
	MOVD  lut+8(FP), R1
	MOVD  scales+16(FP), R2
	MOVD  out+24(FP), R3
	MOVD  nGroups+32(FP), R4
	FMOVS sx+40(FP), F29
	VDUP  V29.S[0], V29.S4

	// V28 = 0x0F mask for low nibble extraction
	MOVD $0x0F, R5
	VDUP R5, V28.B16

	// 8 int32 accumulators for bit-plane 0 (V16..V23 -> 32 rows) and bit-plane 1 (V8..V15 -> 32 rows)?
	// Better: keep final combined int32 accumulators in V20..V27 (8 regs = 32 rows),
	// and flush 32-group chunks of int16 p0 (V8..V11) and p1 (V12..V15) into V20..V27 via 2*p1 + p0!
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16
	VEOR V24.B16, V24.B16, V24.B16
	VEOR V25.B16, V25.B16, V25.B16
	VEOR V26.B16, V26.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16

t2_outer:
	CBZ  R4, t2_epilogue
	MOVD $32, R5
	CMP  R4, R5
	CSEL LT, R4, R5, R5 // chunk = min(nGroups, 32)
	SUB  R5, R4, R4

	// Zero int16 chunk accumulators: p0 in V8..V11 (rows 0..31), p1 in V12..V15 (rows 0..31)
	VEOR V8.B16,  V8.B16,  V8.B16
	VEOR V9.B16,  V9.B16,  V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

t2_inner:
	// Load 16B activation LUT into V0, and 32B packed indices (p0 in V1, p1 in V2)
	VLD1.P 16(R1), [V0.B16]
	VLD1.P 32(R0), [V1.B16, V2.B16]

	// Bit-plane 0: lo nibbles (rows 0..15) in V3, hi nibbles (rows 16..31) in V4
	VAND       V28.B16, V1.B16, V3.B16
	USHR_16B_4(4, 1)
	TBL1_16B(5, 0, 3)   // V5 = 16 signed int8 sums for rows 0..15
	TBL1_16B(6, 0, 4)   // V6 = 16 signed int8 sums for rows 16..31
	SADDW_8H(8, 8, 5)
	SADDW2_8H(9, 9, 5)
	SADDW_8H(10, 10, 6)
	SADDW2_8H(11, 11, 6)

	// Bit-plane 1: lo nibbles (rows 0..15) in V3, hi nibbles (rows 16..31) in V4
	VAND       V28.B16, V2.B16, V3.B16
	USHR_16B_4(4, 2)
	TBL1_16B(5, 0, 3)
	TBL1_16B(6, 0, 4)
	SADDW_8H(12, 12, 5)
	SADDW2_8H(13, 13, 5)
	SADDW_8H(14, 14, 6)
	SADDW2_8H(15, 15, 6)

	SUBS $1, R5, R5
	BNE  t2_inner

	// Flush chunk: V20..V27 += p0 + 2*p1 (exact int32 accumulation!)
	// Rows 0..7 (V8, V12 -> V20, V21)
	SADDW_4S(20, 20, 8);   SADDW2_4S(21, 21, 8)
	SADDW_4S(20, 20, 12);  SADDW_4S(20, 20, 12)
	SADDW2_4S(21, 21, 12); SADDW2_4S(21, 21, 12)
	// Rows 8..15 (V9, V13 -> V22, V23)
	SADDW_4S(22, 22, 9);   SADDW2_4S(23, 23, 9)
	SADDW_4S(22, 22, 13);  SADDW_4S(22, 22, 13)
	SADDW2_4S(23, 23, 13); SADDW2_4S(23, 23, 13)
	// Rows 16..23 (V10, V14 -> V24, V25)
	SADDW_4S(24, 24, 10);  SADDW2_4S(25, 25, 10)
	SADDW_4S(24, 24, 14);  SADDW_4S(24, 24, 14)
	SADDW2_4S(25, 25, 14); SADDW2_4S(25, 25, 14)
	// Rows 24..31 (V11, V15 -> V26, V27)
	SADDW_4S(26, 26, 11);  SADDW2_4S(27, 27, 11)
	SADDW_4S(26, 26, 15);  SADDW_4S(26, 26, 15)
	SADDW2_4S(27, 27, 15); SADDW2_4S(27, 27, 15)

	B t2_outer

t2_epilogue:
	// Convert 32 int32s -> float32, scale by rowScale * sx, store 32 floats
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	SCVTF_4S(20, 20); SCVTF_4S(21, 21); SCVTF_4S(22, 22); SCVTF_4S(23, 23)
	VFMUL V0.S4, V20.S4, V20.S4; VFMUL V29.S4, V20.S4, V20.S4
	VFMUL V1.S4, V21.S4, V21.S4; VFMUL V29.S4, V21.S4, V21.S4
	VFMUL V2.S4, V22.S4, V22.S4; VFMUL V29.S4, V22.S4, V22.S4
	VFMUL V3.S4, V23.S4, V23.S4; VFMUL V29.S4, V23.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R3)

	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	SCVTF_4S(24, 24); SCVTF_4S(25, 25); SCVTF_4S(26, 26); SCVTF_4S(27, 27)
	VFMUL V0.S4, V24.S4, V24.S4; VFMUL V29.S4, V24.S4, V24.S4
	VFMUL V1.S4, V25.S4, V25.S4; VFMUL V29.S4, V25.S4, V25.S4
	VFMUL V2.S4, V26.S4, V26.S4; VFMUL V29.S4, V26.S4, V26.S4
	VFMUL V3.S4, V27.S4, V27.S4; VFMUL V29.S4, V27.S4, V27.S4
	VST1.P [V24.S4, V25.S4, V26.S4, V27.S4], 64(R3)
	RET

// =========================================================================
// func tmac4BitTile32Neon(packed *byte, lut *int8, scales *float32, out *float32, nGroups int, sx float32)
// Evaluates 32 output rows x (nGroups*4) columns of 4-bit bipolar weights using
// ZERO multiplications in the inner loop (8 x TBL1_16B per 4-col group across 4 bit-planes!).
// =========================================================================
TEXT ·tmac4BitTile32Neon(SB), NOSPLIT, $0-44
	MOVD  packed+0(FP), R0
	MOVD  lut+8(FP), R1
	MOVD  scales+16(FP), R2
	MOVD  out+24(FP), R3
	MOVD  nGroups+32(FP), R4
	FMOVS sx+40(FP), F29
	VDUP  V29.S[0], V29.S4

	MOVD $0x0F, R5
	VDUP R5, V28.B16

	// Combined int32 accumulators in V20..V27 (32 rows)
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16
	VEOR V24.B16, V24.B16, V24.B16
	VEOR V25.B16, V25.B16, V25.B16
	VEOR V26.B16, V26.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16

	// Process 4-bit planes: keep p0 (V8..V11) and p1 (V12..V15), p2 (V16..V19) — wait:
	// Even cleaner with zero spills: flush every 16 groups (max sum = 16*124 = 1984 << 32767)
	// by accumulating weighted p0 + 2*p1 + 4*p2 + 8*p3 directly into 4 int16 regs V8..V11!!
	// Wait: max |1*124 + 2*124 + 4*124 + 8*124| = 15*124 = 1860 per group!
	// So 16 groups * 1860 = 29,760 < 32,767 (FITS EXACTLY IN INT16 WITH ZERO OVERFLOW!!)!
t4_outer:
	CBZ  R4, t4_epilogue
	MOVD $16, R5
	CMP  R4, R5
	CSEL LT, R4, R5, R5
	SUB  R5, R4, R4

	VEOR V8.B16,  V8.B16,  V8.B16
	VEOR V9.B16,  V9.B16,  V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16

t4_inner:
	VLD1.P 16(R1), [V0.B16]
	VLD1.P 64(R0), [V1.B16, V2.B16, V3.B16, V4.B16]

	// Start with bit-plane 3 (weight 8): Horner's rule (((p3*2 + p2)*2 + p1)*2 + p0) in int16!
	// Compute p3 -> V12..V15 (zero-init via SADDW from V30=0? Use SSHLL/SADDW from zeroed V12..V15)
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

	// p3 (V4)
	VAND V28.B16, V4.B16, V5.B16; USHR_16B_4(6, 4)
	TBL1_16B(16, 0, 5); TBL1_16B(17, 0, 6)
	SADDW_8H(12, 12, 16); SADDW2_8H(13, 13, 16); SADDW_8H(14, 14, 17); SADDW2_8H(15, 15, 17)
	// *2
	VADD V12.H8, V12.H8, V12.H8; VADD V13.H8, V13.H8, V13.H8; VADD V14.H8, V14.H8, V14.H8; VADD V15.H8, V15.H8, V15.H8

	// + p2 (V3)
	VAND V28.B16, V3.B16, V5.B16; USHR_16B_4(6, 3)
	TBL1_16B(16, 0, 5); TBL1_16B(17, 0, 6)
	SADDW_8H(12, 12, 16); SADDW2_8H(13, 13, 16); SADDW_8H(14, 14, 17); SADDW2_8H(15, 15, 17)
	// *2
	VADD V12.H8, V12.H8, V12.H8; VADD V13.H8, V13.H8, V13.H8; VADD V14.H8, V14.H8, V14.H8; VADD V15.H8, V15.H8, V15.H8

	// + p1 (V2)
	VAND V28.B16, V2.B16, V5.B16; USHR_16B_4(6, 2)
	TBL1_16B(16, 0, 5); TBL1_16B(17, 0, 6)
	SADDW_8H(12, 12, 16); SADDW2_8H(13, 13, 16); SADDW_8H(14, 14, 17); SADDW2_8H(15, 15, 17)
	// *2
	VADD V12.H8, V12.H8, V12.H8; VADD V13.H8, V13.H8, V13.H8; VADD V14.H8, V14.H8, V14.H8; VADD V15.H8, V15.H8, V15.H8

	// + p0 (V1)
	VAND V28.B16, V1.B16, V5.B16; USHR_16B_4(6, 1)
	TBL1_16B(16, 0, 5); TBL1_16B(17, 0, 6)
	SADDW_8H(12, 12, 16); SADDW2_8H(13, 13, 16); SADDW_8H(14, 14, 17); SADDW2_8H(15, 15, 17)

	// Accumulate into 16-group int16 sum V8..V11
	VADD V12.H8, V8.H8,  V8.H8
	VADD V13.H8, V9.H8,  V9.H8
	VADD V14.H8, V10.H8, V10.H8
	VADD V15.H8, V11.H8, V11.H8

	SUBS $1, R5, R5
	BNE  t4_inner

	// Widen 16-group int16 chunk -> int32 V20..V27
	SADDW_4S(20, 20, 8);  SADDW2_4S(21, 21, 8)
	SADDW_4S(22, 22, 9);  SADDW2_4S(23, 23, 9)
	SADDW_4S(24, 24, 10); SADDW2_4S(25, 25, 10)
	SADDW_4S(26, 26, 11); SADDW2_4S(27, 27, 11)
	B t4_outer

t4_epilogue:
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	SCVTF_4S(20, 20); SCVTF_4S(21, 21); SCVTF_4S(22, 22); SCVTF_4S(23, 23)
	VFMUL V0.S4, V20.S4, V20.S4; VFMUL V29.S4, V20.S4, V20.S4
	VFMUL V1.S4, V21.S4, V21.S4; VFMUL V29.S4, V21.S4, V21.S4
	VFMUL V2.S4, V22.S4, V22.S4; VFMUL V29.S4, V22.S4, V22.S4
	VFMUL V3.S4, V23.S4, V23.S4; VFMUL V29.S4, V23.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R3)

	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	SCVTF_4S(24, 24); SCVTF_4S(25, 25); SCVTF_4S(26, 26); SCVTF_4S(27, 27)
	VFMUL V0.S4, V24.S4, V24.S4; VFMUL V29.S4, V24.S4, V24.S4
	VFMUL V1.S4, V25.S4, V25.S4; VFMUL V29.S4, V25.S4, V25.S4
	VFMUL V2.S4, V26.S4, V26.S4; VFMUL V29.S4, V26.S4, V26.S4
	VFMUL V3.S4, V27.S4, V27.S4; VFMUL V29.S4, V27.S4, V27.S4
	VST1.P [V24.S4, V25.S4, V26.S4, V27.S4], 64(R3)
	RET
