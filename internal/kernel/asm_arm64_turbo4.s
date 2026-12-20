//go:build arm64

#include "textflag.h"

// NOTE: On Windows/ARM64, R18 is reserved by the OS (TEB). NEVER use R18 in any routine!
// Raw AArch64 AdvSIMD instruction macros for Go assembler:
#define FCVTL_4S(vd, vn)       WORD $(0x0E217800 | ((vn)<<5) | (vd))
#define FCVTL2_4S(vd, vn)      WORD $(0x4E217800 | ((vn)<<5) | (vd))
#define TBL2_16B(vd, vn, vm)   WORD $(0x4E002000 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP1_2D(vd, vn, vm)    WORD $(0x4EC03800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define FCMGE_4S(vd, vn, vm)   WORD $(0x6E20E400 | ((vm)<<16) | ((vn)<<5) | (vd))
#define UZP1_4S(vd, vn, vm)    WORD $(0x4E801800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define UZP2_4S(vd, vn, vm)    WORD $(0x4E805800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP1_4S(vd, vn, vm)    WORD $(0x4E803800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP2_4S(vd, vn, vm)    WORD $(0x4E807800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define UZP1_8H(vd, vn, vm)    WORD $(0x4E401800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define UZP1_16B(vd, vn, vm)   WORD $(0x4E001800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define UZP2_16B(vd, vn, vm)   WORD $(0x4E005800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP1_16B(vd, vn, vm)   WORD $(0x4E003800 | ((vm)<<16) | ((vn)<<5) | (vd))
#define ZIP2_16B(vd, vn, vm)   WORD $(0x4E007800 | ((vm)<<16) | ((vn)<<5) | (vd))

// In-register 5-stage FWHT32 on V0.S4..V7.S4 (uses V8..V15 as temporaries).
// Preserves V16..V31.
#define FWHT32_REG() \
	/* Stage 5 (stride 16): V0..V3 +/- V4..V7 */ \
	VFADD V4.S4, V0.S4, V8.S4;  VFSUB V4.S4, V0.S4, V12.S4; \
	VFADD V5.S4, V1.S4, V9.S4;  VFSUB V5.S4, V1.S4, V13.S4; \
	VFADD V6.S4, V2.S4, V10.S4; VFSUB V6.S4, V2.S4, V14.S4; \
	VFADD V7.S4, V3.S4, V11.S4; VFSUB V7.S4, V3.S4, V15.S4; \
	/* Stage 4 (stride 8): (8,10), (9,11), (12,14), (13,15) -> V0..V7 */ \
	VFADD V10.S4, V8.S4, V0.S4;  VFSUB V10.S4, V8.S4, V2.S4; \
	VFADD V11.S4, V9.S4, V1.S4;  VFSUB V11.S4, V9.S4, V3.S4; \
	VFADD V14.S4, V12.S4, V4.S4; VFSUB V14.S4, V12.S4, V6.S4; \
	VFADD V15.S4, V13.S4, V5.S4; VFSUB V15.S4, V13.S4, V7.S4; \
	/* Stage 3 (stride 4): (0,1), (2,3), (4,5), (6,7) -> V8..V15 */ \
	VFADD V1.S4, V0.S4, V8.S4;  VFSUB V1.S4, V0.S4, V9.S4; \
	VFADD V3.S4, V2.S4, V10.S4; VFSUB V3.S4, V2.S4, V11.S4; \
	VFADD V5.S4, V4.S4, V12.S4; VFSUB V5.S4, V4.S4, V13.S4; \
	VFADD V7.S4, V6.S4, V14.S4; VFSUB V7.S4, V6.S4, V15.S4; \
	/* Stage 2 (stride 2): swap 64-bit halves of each V8..V15 -> V0..V7 */ \
	VEXT $8, V8.B16, V8.B16, V0.B16;   VFADD V0.S4, V8.S4, V1.S4;   VFSUB V0.S4, V8.S4, V2.S4;   ZIP1_2D(8, 1, 2); \
	VEXT $8, V9.B16, V9.B16, V0.B16;   VFADD V0.S4, V9.S4, V1.S4;   VFSUB V0.S4, V9.S4, V2.S4;   ZIP1_2D(9, 1, 2); \
	VEXT $8, V10.B16, V10.B16, V0.B16; VFADD V0.S4, V10.S4, V1.S4;  VFSUB V0.S4, V10.S4, V2.S4;  ZIP1_2D(10, 1, 2); \
	VEXT $8, V11.B16, V11.B16, V0.B16; VFADD V0.S4, V11.S4, V1.S4;  VFSUB V0.S4, V11.S4, V2.S4;  ZIP1_2D(11, 1, 2); \
	VEXT $8, V12.B16, V12.B16, V0.B16; VFADD V0.S4, V12.S4, V1.S4;  VFSUB V0.S4, V12.S4, V2.S4;  ZIP1_2D(12, 1, 2); \
	VEXT $8, V13.B16, V13.B16, V0.B16; VFADD V0.S4, V13.S4, V1.S4;  VFSUB V0.S4, V13.S4, V2.S4;  ZIP1_2D(13, 1, 2); \
	VEXT $8, V14.B16, V14.B16, V0.B16; VFADD V0.S4, V14.S4, V1.S4;  VFSUB V0.S4, V14.S4, V2.S4;  ZIP1_2D(14, 1, 2); \
	VEXT $8, V15.B16, V15.B16, V0.B16; VFADD V0.S4, V15.S4, V1.S4;  VFSUB V0.S4, V15.S4, V2.S4;  ZIP1_2D(15, 1, 2); \
	/* Stage 1 (stride 1): pairwise butterfly on (8,9), (10,11), (12,13), (14,15) -> V0..V7 */ \
	UZP1_4S(0, 8, 9);   UZP2_4S(1, 8, 9);   VFADD V1.S4, V0.S4, V2.S4; VFSUB V1.S4, V0.S4, V3.S4; ZIP1_4S(0, 2, 3); ZIP2_4S(1, 2, 3); \
	UZP1_4S(2, 10, 11); UZP2_4S(3, 10, 11); VFADD V3.S4, V2.S4, V4.S4; VFSUB V3.S4, V2.S4, V5.S4; ZIP1_4S(2, 4, 5); ZIP2_4S(3, 4, 5); \
	UZP1_4S(4, 12, 13); UZP2_4S(5, 12, 13); VFADD V5.S4, V4.S4, V6.S4; VFSUB V5.S4, V4.S4, V7.S4; ZIP1_4S(4, 6, 7); ZIP2_4S(5, 6, 7); \
	UZP1_4S(6, 14, 15); UZP2_4S(7, 14, 15); VFADD V7.S4, V6.S4, V8.S4; VFSUB V7.S4, V6.S4, V9.S4; ZIP1_4S(6, 8, 9); ZIP2_4S(7, 8, 9);

// =========================================================================
// func dotF32Turbo4Neon(qRot *float32, kb *byte, lutF16 *uint16, nBlk int) float32
// Evaluates dot(qRot, dequant(kb)) directly in Hadamard-rotated space using
// 2-register FP16 VTBL (8 centroids/inst) + FCVTL + 4-way VFMLA.
// =========================================================================
TEXT ·dotF32Turbo4Neon(SB), NOSPLIT, $0-36
	MOVD qRot+0(FP), R0
	MOVD kb+8(FP), R1
	MOVD lutF16+16(FP), R2
	MOVD nBlk+24(FP), R3

	VEOR V30.B16, V30.B16, V30.B16
	CBZ  R3, dot_t4_done

	// Load 16 FP16 centroids (32 bytes) into V16, V17
	VLD1 (R2), [V16.B16, V17.B16]
	MOVD $0x0F, R4
	VDUP R4, V28.B16
	MOVD $0x01, R4
	VDUP R4, V29.B16

dot_t4_loop:
	FMOVS (R1), F15
	VDUP  V15.S[0], V15.S4
	ADD   $4, R1, R1
	VLD1.P 16(R1), [V0.B16]

	// Unpack 32 4-bit nibbles -> V3 (idx 0..15), V4 (idx 16..31)
	VAND  V0.B16, V28.B16, V1.B16
	VUSHR $4, V0.B16, V2.B16
	ZIP1_16B(3, 1, 2)
	ZIP2_16B(4, 1, 2)

	// Build 2-byte FP16 table offsets [2*idx, 2*idx+1] for 4 x 8 centroids
	VADD  V3.B16, V3.B16, V5.B16
	VADD  V5.B16, V29.B16, V6.B16
	ZIP1_16B(7, 5, 6)
	ZIP2_16B(8, 5, 6)

	VADD  V4.B16, V4.B16, V5.B16
	VADD  V5.B16, V29.B16, V6.B16
	ZIP1_16B(9, 5, 6)
	ZIP2_16B(10, 5, 6)

	// Decode all 32 Lloyd-Max centroids via 4 TBL2 instructions
	TBL2_16B(11, 16, 7)
	TBL2_16B(12, 16, 8)
	TBL2_16B(13, 16, 9)
	TBL2_16B(14, 16, 10)

	// Elements 0..15
	FCVTL_4S(0, 11)
	FCVTL2_4S(1, 11)
	FCVTL_4S(2, 12)
	FCVTL2_4S(3, 12)
	VLD1.P 64(R0), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMUL V0.S4, V20.S4, V24.S4
	VFMUL V1.S4, V21.S4, V25.S4
	VFMUL V2.S4, V22.S4, V26.S4
	VFMUL V3.S4, V23.S4, V27.S4

	// Elements 16..31
	FCVTL_4S(0, 13)
	FCVTL2_4S(1, 13)
	FCVTL_4S(2, 14)
	FCVTL2_4S(3, 14)
	VLD1.P 64(R0), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V0.S4, V20.S4, V24.S4
	VFMLA V1.S4, V21.S4, V25.S4
	VFMLA V2.S4, V22.S4, V26.S4
	VFMLA V3.S4, V23.S4, V27.S4

	// Accumulate sigma * blockSum into V30.S4
	VFADD V24.S4, V25.S4, V24.S4
	VFADD V26.S4, V27.S4, V26.S4
	VFADD V24.S4, V26.S4, V24.S4
	VFMLA V15.S4, V24.S4, V30.S4

	SUBS $1, R3, R3
	BNE  dot_t4_loop

dot_t4_done:
	VFADDP V30.S4, V30.S4, V30.S4
	VFADDP V30.S2, V30.S2, V30.S2
	FMOVS  F30, ret+32(FP)
	RET

// =========================================================================
// func axpyTurbo4Neon(outRot *float32, vb *byte, lutF16 *uint16, weight float32, nBlk int)
// Accumulates outRot += weight * dequant(vb) directly in rotated space.
// =========================================================================
TEXT ·axpyTurbo4Neon(SB), NOSPLIT, $0-40
	MOVD  outRot+0(FP), R0
	MOVD  vb+8(FP), R1
	MOVD  lutF16+16(FP), R2
	FMOVS weight+24(FP), F19
	MOVD  nBlk+32(FP), R3

	CBZ R3, axpy_t4_done

	VLD1 (R2), [V16.B16, V17.B16]
	MOVD $0x0F, R4
	VDUP R4, V28.B16
	MOVD $0x01, R4
	VDUP R4, V29.B16

axpy_t4_loop:
	FMOVS (R1), F15
	FMULS F19, F15, F15 // ws = weight * sigma
	VDUP  V15.S[0], V15.S4
	ADD   $4, R1, R1
	VLD1.P 16(R1), [V0.B16]

	VAND  V0.B16, V28.B16, V1.B16
	VUSHR $4, V0.B16, V2.B16
	ZIP1_16B(3, 1, 2)
	ZIP2_16B(4, 1, 2)

	VADD  V3.B16, V3.B16, V5.B16
	VADD  V5.B16, V29.B16, V6.B16
	ZIP1_16B(7, 5, 6)
	ZIP2_16B(8, 5, 6)

	VADD  V4.B16, V4.B16, V5.B16
	VADD  V5.B16, V29.B16, V6.B16
	ZIP1_16B(9, 5, 6)
	ZIP2_16B(10, 5, 6)

	TBL2_16B(11, 16, 7)
	TBL2_16B(12, 16, 8)
	TBL2_16B(13, 16, 9)
	TBL2_16B(14, 16, 10)

	// Elements 0..15: outRot += ws * centroid
	FCVTL_4S(0, 11)
	FCVTL2_4S(1, 11)
	FCVTL_4S(2, 12)
	FCVTL2_4S(3, 12)
	VLD1   (R0), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA  V15.S4, V0.S4, V20.S4
	VFMLA  V15.S4, V1.S4, V21.S4
	VFMLA  V15.S4, V2.S4, V22.S4
	VFMLA  V15.S4, V3.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R0)

	// Elements 16..31
	FCVTL_4S(0, 13)
	FCVTL2_4S(1, 13)
	FCVTL_4S(2, 14)
	FCVTL2_4S(3, 14)
	VLD1   (R0), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA  V15.S4, V0.S4, V20.S4
	VFMLA  V15.S4, V1.S4, V21.S4
	VFMLA  V15.S4, V2.S4, V22.S4
	VFMLA  V15.S4, V3.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R0)

	SUBS $1, R3, R3
	BNE  axpy_t4_loop

axpy_t4_done:
	RET

// =========================================================================
// func turbo4RotateNeon(dst, src *float32, signXor *uint32, invSqrt32 float32, nBlk int, inverse int)
// Applies orthogonal signed FWHT32 completely in NEON registers V0..V7.
//   inverse == 0: dst = (1/sqrt(32)) * WHT32(diag(s) * src)
//   inverse != 0: dst = diag(s) * (1/sqrt(32)) * WHT32(src)
// =========================================================================
TEXT ·turbo4RotateNeon(SB), NOSPLIT, $0-48
	MOVD  dst+0(FP), R0
	MOVD  src+8(FP), R1
	MOVD  signXor+16(FP), R2
	FMOVS invSqrt32+24(FP), F24
	MOVD  nBlk+32(FP), R3
	MOVD  inverse+40(FP), R4

	CBZ R3, rot_t4_done

	VDUP V24.S[0], V24.S4
	// Load 32 sign-flip masks (0x00000000 for +1, 0x80000000 for -1) into V16..V23
	VLD1 (R2), [V16.S4, V17.S4, V18.S4, V19.S4]
	ADD  $64, R2, R5
	VLD1 (R5), [V20.S4, V21.S4, V22.S4, V23.S4]

rot_t4_loop:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]

	CBNZ R4, rot_t4_fwht
	// Forward: apply Rademacher sign flips BEFORE WHT32
	VEOR V16.B16, V0.B16, V0.B16
	VEOR V17.B16, V1.B16, V1.B16
	VEOR V18.B16, V2.B16, V2.B16
	VEOR V19.B16, V3.B16, V3.B16
	VEOR V20.B16, V4.B16, V4.B16
	VEOR V21.B16, V5.B16, V5.B16
	VEOR V22.B16, V6.B16, V6.B16
	VEOR V23.B16, V7.B16, V7.B16

rot_t4_fwht:
	FWHT32_REG()

	VFMUL V24.S4, V0.S4, V0.S4
	VFMUL V24.S4, V1.S4, V1.S4
	VFMUL V24.S4, V2.S4, V2.S4
	VFMUL V24.S4, V3.S4, V3.S4
	VFMUL V24.S4, V4.S4, V4.S4
	VFMUL V24.S4, V5.S4, V5.S4
	VFMUL V24.S4, V6.S4, V6.S4
	VFMUL V24.S4, V7.S4, V7.S4

	CBZ R4, rot_t4_store
	// Inverse: apply Rademacher sign flips AFTER WHT32
	VEOR V16.B16, V0.B16, V0.B16
	VEOR V17.B16, V1.B16, V1.B16
	VEOR V18.B16, V2.B16, V2.B16
	VEOR V19.B16, V3.B16, V3.B16
	VEOR V20.B16, V4.B16, V4.B16
	VEOR V21.B16, V5.B16, V5.B16
	VEOR V22.B16, V6.B16, V6.B16
	VEOR V23.B16, V7.B16, V7.B16

rot_t4_store:
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)

	SUBS $1, R3, R3
	BNE  rot_t4_loop

rot_t4_done:
	RET

// =========================================================================
// func quantizeTurbo4Neon(src *float32, dst *byte, signXor *uint32, thresh *float32, invSqrt32 float32, nBlk int)
// Fused in-register NEON FWHT32 + sigma RMS + branchless 15-threshold Lloyd-Max
// quantization + nibble packing into 20-byte TurboQuant-4 blocks!
// =========================================================================
TEXT ·quantizeTurbo4Neon(SB), NOSPLIT, $0-48
	MOVD  src+0(FP), R0
	MOVD  dst+8(FP), R1
	MOVD  signXor+16(FP), R2
	MOVD  thresh+24(FP), R3
	FMOVS invSqrt32+32(FP), F24
	MOVD  nBlk+40(FP), R4

	CBZ R4, q_t4_done

	VDUP V24.S[0], V24.S4
	// Preload 1/32 = 0.03125 into F25 and 1e-12 epsilon into F26, 1.0 into F27
	MOVW  $0x3D000000, R5 // 1.0/32.0 = 0.03125
	FMOVS R5, F25
	MOVW  $0x2B8CBCCC, R5 // 1e-12
	FMOVS R5, F26
	MOVW  $0x3F800000, R5 // 1.0
	FMOVS R5, F27

	// Load 32 sign-flip masks into V16..V23 (reloaded inside loop after quantization uses V16..V23)
q_t4_loop:
	VLD1 (R2), [V16.S4, V17.S4, V18.S4, V19.S4]
	ADD  $64, R2, R5
	VLD1 (R5), [V20.S4, V21.S4, V22.S4, V23.S4]

	VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]

	// Apply Rademacher signs
	VEOR V16.B16, V0.B16, V0.B16
	VEOR V17.B16, V1.B16, V1.B16
	VEOR V18.B16, V2.B16, V2.B16
	VEOR V19.B16, V3.B16, V3.B16
	VEOR V20.B16, V4.B16, V4.B16
	VEOR V21.B16, V5.B16, V5.B16
	VEOR V22.B16, V6.B16, V6.B16
	VEOR V23.B16, V7.B16, V7.B16

	FWHT32_REG()

	// Scale by 1/sqrt(32) & compute sumSq = sum(v^2) across all 32 lanes
	VFMUL V24.S4, V0.S4, V0.S4
	VFMUL V24.S4, V1.S4, V1.S4
	VFMUL V24.S4, V2.S4, V2.S4
	VFMUL V24.S4, V3.S4, V3.S4
	VFMUL V24.S4, V4.S4, V4.S4
	VFMUL V24.S4, V5.S4, V5.S4
	VFMUL V24.S4, V6.S4, V6.S4
	VFMUL V24.S4, V7.S4, V7.S4

	VFMUL V0.S4, V0.S4, V8.S4
	VFMUL V1.S4, V1.S4, V9.S4
	VFMUL V2.S4, V2.S4, V10.S4
	VFMUL V3.S4, V3.S4, V11.S4
	VFMLA V4.S4, V4.S4, V8.S4
	VFMLA V5.S4, V5.S4, V9.S4
	VFMLA V6.S4, V6.S4, V10.S4
	VFMLA V7.S4, V7.S4, V11.S4

	VFADD  V8.S4, V9.S4, V8.S4
	VFADD  V10.S4, V11.S4, V10.S4
	VFADD  V8.S4, V10.S4, V8.S4
	VFADDP V8.S4, V8.S4, V8.S4
	VFADDP V8.S2, V8.S2, V8.S2 // F8 = sumSq

	FMULS  F25, F8, F8         // mean(v^2) = sumSq / 32
	FSQRTS F8, F8              // sigma = sqrt(sumSq / 32)
	FMOVS  F8, (R1)            // store float32 sigma at dst[0..3]
	ADD    $4, R1, R1

	// invSigma = (sigma > 1e-12) ? 1.0/sigma : 0.0
	FCMPS  F26, F8
	BLE    q_t4_zero_inv
	FDIVS  F8, F27, F9         // F9 = 1.0 / sigma
	B      q_t4_norm
q_t4_zero_inv:
	FMOVS  ZR, F9

q_t4_norm:
	VDUP  V9.S[0], V9.S4
	VFMUL V9.S4, V0.S4, V0.S4
	VFMUL V9.S4, V1.S4, V1.S4
	VFMUL V9.S4, V2.S4, V2.S4
	VFMUL V9.S4, V3.S4, V3.S4
	VFMUL V9.S4, V4.S4, V4.S4
	VFMUL V9.S4, V5.S4, V5.S4
	VFMUL V9.S4, V6.S4, V6.S4
	VFMUL V9.S4, V7.S4, V7.S4

	// Branchless exact Lloyd-Max quantization: idx = sum_{k=0..14} (z >= thresh[k])
	// Accumulators V16..V23 hold uint32 indices [0..15] for V0..V7.
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16

	MOVD R3, R5
	MOVD $15, R6
q_t4_tloop:
	FMOVS (R5), F10
	ADD   $4, R5, R5
	VDUP  V10.S[0], V10.S4

	FCMGE_4S(11, 0, 10); VSUB V11.S4, V16.S4, V16.S4
	FCMGE_4S(12, 1, 10); VSUB V12.S4, V17.S4, V17.S4
	FCMGE_4S(13, 2, 10); VSUB V13.S4, V18.S4, V18.S4
	FCMGE_4S(14, 3, 10); VSUB V14.S4, V19.S4, V19.S4
	FCMGE_4S(11, 4, 10); VSUB V11.S4, V20.S4, V20.S4
	FCMGE_4S(12, 5, 10); VSUB V12.S4, V21.S4, V21.S4
	FCMGE_4S(13, 6, 10); VSUB V13.S4, V22.S4, V22.S4
	FCMGE_4S(14, 7, 10); VSUB V14.S4, V23.S4, V23.S4

	SUBS $1, R6, R6
	BNE  q_t4_tloop

	// Narrow 32 x uint32 (V16..V23) -> 32 x uint8 (V8, V9) -> pack nibble pairs -> 16 bytes!
	UZP1_8H(0, 16, 17) // 8 x u16 (idx 0..7)
	UZP1_8H(1, 18, 19) // 8 x u16 (idx 8..15)
	UZP1_8H(2, 20, 21) // 8 x u16 (idx 16..23)
	UZP1_8H(3, 22, 23) // 8 x u16 (idx 24..31)
	UZP1_16B(8, 0, 1)  // 16 x u8 (idx 0..15)
	UZP1_16B(9, 2, 3)  // 16 x u8 (idx 16..31)

	UZP1_16B(10, 8, 9) // 16 even indices: idx[0,2,4,...,30]
	UZP2_16B(11, 8, 9) // 16 odd  indices: idx[1,3,5,...,31]
	VSHL  $4, V11.B16, V11.B16
	VORR  V10.B16, V11.B16, V10.B16
	VST1.P [V10.B16], 16(R1)

	SUBS $1, R4, R4
	BNE  q_t4_loop

q_t4_done:
	RET
