//go:build arm64

#include "asm_arm64_macros.h"

// Package-internal RODATA tables shared across SDOT, SMMLA, and Panel ARM64 kernels.
// Read-only NEON constant tables for Q5_0 high-bit expansion via VTBL + VCMTST.
DATA ·q5TblLo+0(SB)/8, $0x0000000000000000
DATA ·q5TblLo+8(SB)/8, $0x0101010101010101
GLOBL ·q5TblLo(SB), RODATA, $16

DATA ·q5TblHi+0(SB)/8, $0x0202020202020202
DATA ·q5TblHi+8(SB)/8, $0x0303030303030303
GLOBL ·q5TblHi(SB), RODATA, $16

DATA ·q5BitMask+0(SB)/8, $0x8040201008040201
DATA ·q5BitMask+8(SB)/8, $0x8040201008040201
GLOBL ·q5BitMask(SB), RODATA, $16

// =========================================================================
// IQ4_NL / IQ4_XS 16-entry signed int8 non-linear quantization codebook
// Matches KValuesIQ4NL = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}
// Fits in ONE 128-bit NEON register for 1-cycle 16-way hardware VTBL lookup!
// =========================================================================
DATA ·kIQ4NLTable+0(SB)/8, $0xF6EADDCFBFAD9881
DATA ·kIQ4NLTable+8(SB)/8, $0x7159453526190D01
GLOBL ·kIQ4NLTable(SB), RODATA, $16

// =========================================================================
// func dotF32Fast(a, b *float32, n int) float32
// 4-way unrolled NEON VFMLA with hardware L1 prefetch.
// =========================================================================
TEXT ·dotF32Fast(SB), NOSPLIT, $0-28
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD n+16(FP), R2

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

loop16:
	CMP  $16, R2
	BLT  combine16
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R1), PLDL1KEEP
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]
	VLD1.P 64(R1), [V16.S4, V17.S4, V18.S4, V19.S4]
	VFMLA V16.S4, V4.S4, V0.S4
	VFMLA V17.S4, V5.S4, V1.S4
	VFMLA V18.S4, V6.S4, V2.S4
	VFMLA V19.S4, V7.S4, V3.S4
	SUB  $16, R2
	B    loop16

combine16:
	VFADD V1.S4, V0.S4, V0.S4
	VFADD V3.S4, V2.S4, V2.S4
	VFADD V2.S4, V0.S4, V0.S4

loop4:
	CMP  $4, R2
	BLT  reduce
	VLD1.P 16(R0), [V4.S4]
	VLD1.P 16(R1), [V16.S4]
	VFMLA V16.S4, V4.S4, V0.S4
	SUB  $4, R2
	B    loop4

reduce:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4

tail1:
	CBZ  R2, done
	FMOVS.P 4(R0), F4
	FMOVS.P 4(R1), F5
	FMADDS F4, F0, F5, F0
	SUB  $1, R2
	B    tail1

done:
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func sumSqF32Fast(x *float32, n int) float32
// =========================================================================
TEXT ·sumSqF32Fast(SB), NOSPLIT, $0-20
	MOVD x+0(FP), R0
	MOVD n+8(FP), R2

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

loop16:
	CMP  $16, R2
	BLT  combine16
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFMLA V4.S4, V4.S4, V0.S4
	VFMLA V5.S4, V5.S4, V1.S4
	VFMLA V6.S4, V6.S4, V2.S4
	VFMLA V7.S4, V7.S4, V3.S4
	SUB  $16, R2
	B    loop16

combine16:
	VFADD V1.S4, V0.S4, V0.S4
	VFADD V3.S4, V2.S4, V2.S4
	VFADD V2.S4, V0.S4, V0.S4

loop4:
	CMP  $4, R2
	BLT  reduce
	VLD1.P 16(R0), [V4.S4]
	VFMLA V4.S4, V4.S4, V0.S4
	SUB  $4, R2
	B    loop4

reduce:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4

tail1:
	CBZ  R2, done
	FMOVS.P 4(R0), F4
	FMADDS F4, F0, F4, F0
	SUB  $1, R2
	B    tail1

done:
	FMOVS F0, ret+16(FP)
	RET

// =========================================================================
// func axpyF32Fast(y, x *float32, a float32, n int)
// y[i] += a * x[i]
// =========================================================================
TEXT ·axpyF32Fast(SB), NOSPLIT, $0-32
	MOVD  y+0(FP), R0
	MOVD  x+8(FP), R1
	FMOVS a+16(FP), F10
	MOVD  n+24(FP), R2

	VDUP V10.S[0], V10.S4

loop16:
	CMP  $16, R2
	BLT  loop4
	VLD1  (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R1), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFMLA V10.S4, V4.S4, V0.S4
	VFMLA V10.S4, V5.S4, V1.S4
	VFMLA V10.S4, V6.S4, V2.S4
	VFMLA V10.S4, V7.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUB  $16, R2
	B    loop16

loop4:
	CMP  $4, R2
	BLT  tail1
	VLD1  (R0), [V0.S4]
	VLD1.P 16(R1), [V4.S4]
	VFMLA V10.S4, V4.S4, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUB  $4, R2
	B    loop4

tail1:
	CBZ  R2, done
	FMOVS (R0), F0
	FMOVS.P 4(R1), F4
	FMADDS F10, F0, F4, F0
	FMOVS.P F0, 4(R0)
	SUB  $1, R2
	B    tail1

done:
	RET

// =========================================================================
// func addF32Fast(dst, a, b *float32, n int)
// =========================================================================
TEXT ·addF32Fast(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD a+8(FP), R1
	MOVD b+16(FP), R2
	MOVD n+24(FP), R3

loop16:
	CMP  $16, R3
	BLT  loop4
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFADD V4.S4, V0.S4, V0.S4
	VFADD V5.S4, V1.S4, V1.S4
	VFADD V6.S4, V2.S4, V2.S4
	VFADD V7.S4, V3.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUB  $16, R3
	B    loop16

loop4:
	CMP  $4, R3
	BLT  tail1
	VLD1.P 16(R1), [V0.S4]
	VLD1.P 16(R2), [V4.S4]
	VFADD V4.S4, V0.S4, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUB  $4, R3
	B    loop4

tail1:
	CBZ  R3, done
	FMOVS.P 4(R1), F0
	FMOVS.P 4(R2), F4
	FADDS F4, F0, F0
	FMOVS.P F0, 4(R0)
	SUB  $1, R3
	B    tail1

done:
	RET

// =========================================================================
// func mulScaleF32Fast(dst, x, w *float32, scale float32, n int)
// dst[i] = x[i] * scale * w[i]
// =========================================================================
TEXT ·mulScaleF32Fast(SB), NOSPLIT, $0-40
	MOVD  dst+0(FP), R0
	MOVD  x+8(FP), R1
	MOVD  w+16(FP), R2
	FMOVS scale+24(FP), F10
	MOVD  n+32(FP), R3

	VDUP V10.S[0], V10.S4

loop16:
	CMP  $16, R3
	BLT  loop4
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFMUL V10.S4, V0.S4, V0.S4
	VFMUL V10.S4, V1.S4, V1.S4
	VFMUL V10.S4, V2.S4, V2.S4
	VFMUL V10.S4, V3.S4, V3.S4
	VFMUL V4.S4, V0.S4, V0.S4
	VFMUL V5.S4, V1.S4, V1.S4
	VFMUL V6.S4, V2.S4, V2.S4
	VFMUL V7.S4, V3.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	SUB  $16, R3
	B    loop16

loop4:
	CMP  $4, R3
	BLT  tail1
	VLD1.P 16(R1), [V0.S4]
	VLD1.P 16(R2), [V4.S4]
	VFMUL V10.S4, V0.S4, V0.S4
	VFMUL V4.S4, V0.S4, V0.S4
	VST1.P [V0.S4], 16(R0)
	SUB  $4, R3
	B    loop4

tail1:
	CBZ  R3, done
	FMOVS.P 4(R1), F0
	FMOVS.P 4(R2), F4
	FMULS F10, F0, F0
	FMULS F4, F0, F0
	FMOVS.P F0, 4(R0)
	SUB  $1, R3
	B    tail1

done:
	RET

// =========================================================================
// func matVecF32NR4Asm(wBase *float32, wStride uintptr, x *float32, out *float32, k int)
// Computes 4 output rows simultaneously sharing x in NEON registers.
// =========================================================================
TEXT ·matVecF32NR4Asm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD k+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16

loop8:
	CMP  $8, R4
	BLT  combine8
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R5), PLDL1KEEP
	PRFM 256(R6), PLDL1KEEP
	PRFM 256(R7), PLDL1KEEP
	VLD1.P 32(R2), [V16.S4, V17.S4]
	VLD1.P 32(R0), [V20.S4, V21.S4]
	VLD1.P 32(R5), [V22.S4, V23.S4]
	VLD1.P 32(R6), [V24.S4, V25.S4]
	VLD1.P 32(R7), [V26.S4, V27.S4]
	VFMLA V16.S4, V20.S4, V0.S4
	VFMLA V17.S4, V21.S4, V4.S4
	VFMLA V16.S4, V22.S4, V1.S4
	VFMLA V17.S4, V23.S4, V5.S4
	VFMLA V16.S4, V24.S4, V2.S4
	VFMLA V17.S4, V25.S4, V6.S4
	VFMLA V16.S4, V26.S4, V3.S4
	VFMLA V17.S4, V27.S4, V7.S4
	SUB  $8, R4
	B    loop8

combine8:
	VFADD V4.S4, V0.S4, V0.S4
	VFADD V5.S4, V1.S4, V1.S4
	VFADD V6.S4, V2.S4, V2.S4
	VFADD V7.S4, V3.S4, V3.S4

loop4:
	CMP  $4, R4
	BLT  reduce4
	VLD1.P 16(R2), [V16.S4]
	VLD1.P 16(R0), [V20.S4]
	VLD1.P 16(R5), [V22.S4]
	VLD1.P 16(R6), [V24.S4]
	VLD1.P 16(R7), [V26.S4]
	VFMLA V16.S4, V20.S4, V0.S4
	VFMLA V16.S4, V22.S4, V1.S4
	VFMLA V16.S4, V24.S4, V2.S4
	VFMLA V16.S4, V26.S4, V3.S4
	SUB  $4, R4
	B    loop4

reduce4:
	// Parallel horizontal sum of all 4 rows in 3 instructions!
	VFADDP V1.S4, V0.S4, V0.S4
	VFADDP V3.S4, V2.S4, V2.S4
	VFADDP V2.S4, V0.S4, V0.S4
	VST1  [V0.S4], (R3)
	RET

// =========================================================================
// func dotF16Asm(w *byte, x *float32, k int) float32
// Uses ARMv8.0 hardware FCVTL / FCVTL2 (8x FP16 -> 2x 4x FP32).
// =========================================================================
TEXT ·dotF16Asm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD k+16(FP), R2

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16

loop8:
	CMP  $8, R2
	BLT  reduce
	PRFM 128(R0), PLDL1KEEP
	VLD1.P 16(R0), [V4.B16]
	VLD1.P 32(R1), [V16.S4, V17.S4]
	FCVTL_4S(6, 4)
	FCVTL2_4S(7, 4)
	VFMLA V16.S4, V6.S4, V0.S4
	VFMLA V17.S4, V7.S4, V1.S4
	SUB  $8, R2
	B    loop8

reduce:
	VFADD V1.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func matVecF16NR4Asm(wBase *byte, wStride uintptr, x *float32, out *float32, k int)
// 4-row shared-x FP16 MatVec using FCVTL/FCVTL2 + VFMLA.
// =========================================================================
TEXT ·matVecF16NR4Asm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD k+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16

loop8:
	CMP  $8, R4
	BLT  reduce
	PRFM 128(R0), PLDL1KEEP
	PRFM 128(R5), PLDL1KEEP
	PRFM 128(R6), PLDL1KEEP
	PRFM 128(R7), PLDL1KEEP
	VLD1.P 32(R2), [V16.S4, V17.S4]

	VLD1.P 16(R0), [V20.B16]
	VLD1.P 16(R5), [V21.B16]
	VLD1.P 16(R6), [V22.B16]
	VLD1.P 16(R7), [V23.B16]

	FCVTL_4S(24, 20)
	FCVTL2_4S(25, 20)
	VFMLA V16.S4, V24.S4, V0.S4
	VFMLA V17.S4, V25.S4, V4.S4

	FCVTL_4S(26, 21)
	FCVTL2_4S(27, 21)
	VFMLA V16.S4, V26.S4, V1.S4
	VFMLA V17.S4, V27.S4, V5.S4

	FCVTL_4S(28, 22)
	FCVTL2_4S(29, 22)
	VFMLA V16.S4, V28.S4, V2.S4
	VFMLA V17.S4, V29.S4, V6.S4

	FCVTL_4S(30, 23)
	FCVTL2_4S(31, 23)
	VFMLA V16.S4, V30.S4, V3.S4
	VFMLA V17.S4, V31.S4, V7.S4

	SUB  $8, R4
	B    loop8

reduce:
	VFADD V4.S4, V0.S4, V0.S4
	VFADD V5.S4, V1.S4, V1.S4
	VFADD V6.S4, V2.S4, V2.S4
	VFADD V7.S4, V3.S4, V3.S4
	VFADDP V1.S4, V0.S4, V0.S4
	VFADDP V3.S4, V2.S4, V2.S4
	VFADDP V2.S4, V0.S4, V0.S4
	VST1  [V0.S4], (R3)
	RET

// =========================================================================
// func gemmTileF32_4x4Fast(a *float32, aStride uintptr, b *float32, bStride uintptr, c *float32, cStride uintptr, k int)
// 4x4 register-blocked GEMM tile: C[0:4,0:4] += A[0:4,0:K] * B[0:4,0:K]^T
// Keeps all 16 float32 C accumulators in V0..V3 across the K loop!
// =========================================================================
TEXT ·gemmTileF32_4x4Fast(SB), NOSPLIT, $0-56
	MOVD a+0(FP), R0
	MOVD aStride+8(FP), R1
	MOVD b+16(FP), R2
	MOVD bStride+24(FP), R3
	MOVD c+32(FP), R4
	MOVD cStride+40(FP), R5
	MOVD k+48(FP), R6

	// 4 row pointers for A: R0, R7, R8, R9
	ADD  R1, R0, R7
	ADD  R1, R7, R8
	ADD  R1, R8, R9

	// 4 row pointers for B: R2, R10, R11, R12
	ADD  R3, R2, R10
	ADD  R3, R10, R11
	ADD  R3, R11, R12

	// Load existing C[0:4, 0:4] into V0..V3
	ADD  R5, R4, R13
	ADD  R5, R13, R14
	ADD  R5, R14, R15
	VLD1 (R4), [V0.S4]
	VLD1 (R13), [V1.S4]
	VLD1 (R14), [V2.S4]
	VLD1 (R15), [V3.S4]

kLoop:
	CBZ  R6, kDone
	// Gather B[0..3, p] into V16.S4
	VLD1.P 4(R2), V16.S[0]
	VLD1.P 4(R10), V16.S[1]
	VLD1.P 4(R11), V16.S[2]
	VLD1.P 4(R12), V16.S[3]

	// Broadcast A[0..3, p] and FMA against V16.S4
	VLD1R.P 4(R0), [V20.S4]
	VLD1R.P 4(R7), [V21.S4]
	VLD1R.P 4(R8), [V22.S4]
	VLD1R.P 4(R9), [V23.S4]

	VFMLA V16.S4, V20.S4, V0.S4
	VFMLA V16.S4, V21.S4, V1.S4
	VFMLA V16.S4, V22.S4, V2.S4
	VFMLA V16.S4, V23.S4, V3.S4

	SUB  $1, R6
	B    kLoop

kDone:
	VST1 [V0.S4], (R4)
	VST1 [V1.S4], (R13)
	VST1 [V2.S4], (R14)
	VST1 [V3.S4], (R15)
	RET

// =========================================================================
// func quantizeQ8_0Fast(src *float32, dst *byte, nBlocks int)
// NEON-accelerated dynamic Q8_0 activation quantizer (32 floats -> 2B fp16 d + 32B int8).
// Uses FCVT (H <- S) via WORD $(0x1E234000 | (Rn<<5) | Rd) and VFCVTNS/SQXTN.
// =========================================================================
TEXT ·quantizeQ8_0Fast(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD nBlocks+16(FP), R2

	// Constant 1/127.0 in F28, 127.0 in F29
	MOVW $0x3C010204, R10      // float32(1.0 / 127.0) = 0.0078740157
	FMOVS R10, F28
	MOVW $0x42FE0000, R10      // float32(127.0)
	FMOVS R10, F29
	FMOVS $0.0, F30

blkLoop:
	CBZ  R2, done

	// Load all 32 floats into V0..V7
	VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]

	// Compute max(|x|) across all 32 floats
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
	VFMAXNMV V16.S4, V16        // F16 = amax

	// d = amax / 127.0; if amax == 0 -> id = 0 else id = 127.0 / amax
	FMULS F28, F16, F17         // F17 = d
	FCMPS F30, F16
	BEQ   zeroScale
	FDIVS F16, F29, F18         // F18 = id = 127.0 / amax
	B     haveScale
zeroScale:
	FMOVS F30, F18
haveScale:
	// Convert F17 (fp32 d) -> H17 (fp16 d): FCVT H17, S17 = 0x1E23C000 | (17<<5) | 17
	WORD $(0x1E23C000 | (17<<5) | 17)
	VST1.P V17.H[0], 2(R1)

	VDUP V18.S[0], V18.S4

	// Scale all 32 floats
	VFMUL V18.S4, V0.S4, V0.S4
	VFMUL V18.S4, V1.S4, V1.S4
	VFMUL V18.S4, V2.S4, V2.S4
	VFMUL V18.S4, V3.S4, V3.S4
	VFMUL V18.S4, V4.S4, V4.S4
	VFMUL V18.S4, V5.S4, V5.S4
	VFMUL V18.S4, V6.S4, V6.S4
	VFMUL V18.S4, V7.S4, V7.S4

	// Round to nearest int32 (FCVTNS Vd.4S, Vn.4S = 0x4E21A800 | (Vn<<5) | Vd)
	WORD $(0x4E21A800 | (0<<5) | 0)
	WORD $(0x4E21A800 | (1<<5) | 1)
	WORD $(0x4E21A800 | (2<<5) | 2)
	WORD $(0x4E21A800 | (3<<5) | 3)
	WORD $(0x4E21A800 | (4<<5) | 4)
	WORD $(0x4E21A800 | (5<<5) | 5)
	WORD $(0x4E21A800 | (6<<5) | 6)
	WORD $(0x4E21A800 | (7<<5) | 7)

	// Saturating narrow int32 -> int16 (SQXTN 0x0E614800 / SQXTN2 0x4E614800)
	WORD $(0x0E614800 | (0<<5) | 0)   // V0.4H = sqxtn(V0.4S)
	WORD $(0x4E614800 | (1<<5) | 0)   // V0.8H = sqxtn2(V1.4S)
	WORD $(0x0E614800 | (2<<5) | 2)
	WORD $(0x4E614800 | (3<<5) | 2)
	WORD $(0x0E614800 | (4<<5) | 4)
	WORD $(0x4E614800 | (5<<5) | 4)
	WORD $(0x0E614800 | (6<<5) | 6)
	WORD $(0x4E614800 | (7<<5) | 6)

	// Saturating narrow int16 -> int8 (SQXTN 0x0E214800 / SQXTN2 0x4E214800)
	WORD $(0x0E214800 | (0<<5) | 0)   // V0.8B = sqxtn(V0.8H)
	WORD $(0x4E214800 | (2<<5) | 0)   // V0.16B = sqxtn2(V2.8H)
	WORD $(0x0E214800 | (4<<5) | 1)   // V1.8B = sqxtn(V4.8H)
	WORD $(0x4E214800 | (6<<5) | 1)   // V1.16B = sqxtn2(V6.8H)

	VST1.P [V0.B16, V1.B16], 32(R1)

	SUB  $1, R2
	B    blkLoop

done:
	RET

// =========================================================================
// func dotF32Q8KVFast(q *float32, kb *byte, nBlocks int) float32
// NEON FP32 dot product against 36-byte aligned Q8_0 KV blocks [f32 d | 32 int8].
// =========================================================================
TEXT ·dotF32Q8KVFast(SB), NOSPLIT, $0-28
	MOVD q+0(FP), R0
	MOVD kb+8(FP), R1
	MOVD nBlocks+16(FP), R2

	VEOR V0.B16, V0.B16, V0.B16

loop:
	CBZ  R2, done
	FMOVS.P 4(R1), F10
	VDUP V10.S[0], V10.S4
	VLD1.P 32(R1), [V4.B16, V5.B16]

	// First 16 elements
	VLD1.P 64(R0), [V16.S4, V17.S4, V18.S4, V19.S4]
	SXTL_8H(6, 4)
	SXTL2_8H(7, 4)
	SXTL_4S(8, 6)
	SXTL2_4S(9, 6)
	SXTL_4S(11, 7)
	SXTL2_4S(12, 7)
	SCVTF_4S(8, 8)
	SCVTF_4S(9, 9)
	SCVTF_4S(11, 11)
	SCVTF_4S(12, 12)
	VFMUL V16.S4, V8.S4, V1.S4
	VFMUL V17.S4, V9.S4, V2.S4
	VFMLA V18.S4, V11.S4, V1.S4
	VFMLA V19.S4, V12.S4, V2.S4

	// Next 16 elements
	VLD1.P 64(R0), [V16.S4, V17.S4, V18.S4, V19.S4]
	SXTL_8H(6, 5)
	SXTL2_8H(7, 5)
	SXTL_4S(8, 6)
	SXTL2_4S(9, 6)
	SXTL_4S(11, 7)
	SXTL2_4S(12, 7)
	SCVTF_4S(8, 8)
	SCVTF_4S(9, 9)
	SCVTF_4S(11, 11)
	SCVTF_4S(12, 12)
	VFMLA V16.S4, V8.S4, V1.S4
	VFMLA V17.S4, V9.S4, V2.S4
	VFMLA V18.S4, V11.S4, V1.S4
	VFMLA V19.S4, V12.S4, V2.S4

	VFADD V2.S4, V1.S4, V1.S4
	VFMLA V10.S4, V1.S4, V0.S4

	SUB  $1, R2
	B    loop

done:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func axpyQ8KVFast(out *float32, vb *byte, weight float32, nBlocks int)
// NEON out[i] += (weight * d) * int8(vb[i]) for 36-byte Q8_0 KV blocks.
// =========================================================================
TEXT ·axpyQ8KVFast(SB), NOSPLIT, $0-32
	MOVD  out+0(FP), R0
	MOVD  vb+8(FP), R1
	FMOVS weight+16(FP), F10
	MOVD  nBlocks+24(FP), R2

loop:
	CBZ  R2, done
	FMOVS.P 4(R1), F11
	FMULS F10, F11, F11
	VDUP V11.S[0], V11.S4
	VLD1.P 32(R1), [V4.B16, V5.B16]

	// First 16 elements
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	SXTL_8H(6, 4)
	SXTL2_8H(7, 4)
	SXTL_4S(8, 6)
	SXTL2_4S(9, 6)
	SXTL_4S(12, 7)
	SXTL2_4S(13, 7)
	SCVTF_4S(8, 8)
	SCVTF_4S(9, 9)
	SCVTF_4S(12, 12)
	SCVTF_4S(13, 13)
	VFMLA V11.S4, V8.S4, V0.S4
	VFMLA V11.S4, V9.S4, V1.S4
	VFMLA V11.S4, V12.S4, V2.S4
	VFMLA V11.S4, V13.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)

	// Next 16 elements
	VLD1 (R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	SXTL_8H(6, 5)
	SXTL2_8H(7, 5)
	SXTL_4S(8, 6)
	SXTL2_4S(9, 6)
	SXTL_4S(12, 7)
	SXTL2_4S(13, 7)
	SCVTF_4S(8, 8)
	SCVTF_4S(9, 9)
	SCVTF_4S(12, 12)
	SCVTF_4S(13, 13)
	VFMLA V11.S4, V8.S4, V0.S4
	VFMLA V11.S4, V9.S4, V1.S4
	VFMLA V11.S4, V12.S4, V2.S4
	VFMLA V11.S4, V13.S4, V3.S4
	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)

	SUB  $1, R2
	B    loop

done:
	RET

// =========================================================================
// func axpyF16Fast(out *float32, vh *byte, weight float32, n int)
// NEON out[i] += weight * float32(fp16(vh[i])) using FCVTL/FCVTL2 + VFMLA.
// =========================================================================
TEXT ·axpyF16Fast(SB), NOSPLIT, $0-32
	MOVD  out+0(FP), R0
	MOVD  vh+8(FP), R1
	FMOVS weight+16(FP), F10
	MOVD  n+24(FP), R2

	VDUP V10.S[0], V10.S4

loop8:
	CMP  $8, R2
	BLT  done
	VLD1.P 16(R1), [V4.B16]
	VLD1 (R0), [V0.S4, V1.S4]
	FCVTL_4S(6, 4)
	FCVTL2_4S(7, 4)
	VFMLA V10.S4, V6.S4, V0.S4
	VFMLA V10.S4, V7.S4, V1.S4
	VST1.P [V0.S4, V1.S4], 32(R0)
	SUB  $8, R2
	B    loop8

done:
	RET

// =========================================================================
// func quantizeQ8_KFast(src *float32, dst *byte, nBlocks int)
// NEON-accelerated dynamic Q8_K activation quantizer (256 floats -> 4B f32 d + 256B int8 + 32B int16[16] bsums).
// =========================================================================
TEXT ·quantizeQ8_KFast(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD nBlocks+16(FP), R2

	MOVW  $0x3C010204, R10     // float32(1.0 / 127.0)
	FMOVS R10, F28
	MOVW  $0x42FE0000, R10     // float32(127.0)
	FMOVS R10, F29
	FMOVS $0.0, F30

blkLoop:
	CBZ  R2, done

	// Pass 1: find amax = max(|src[0..255]|) across 8 x 32 floats
	MOVD R0, R3
	MOVD $8, R4
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16

amaxLoop:
	VLD1.P 64(R3), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R3), [V4.S4, V5.S4, V6.S4, V7.S4]
	VFABS  V0.S4, V0.S4
	VFABS  V1.S4, V1.S4
	VFABS  V2.S4, V2.S4
	VFABS  V3.S4, V3.S4
	VFABS  V4.S4, V4.S4
	VFABS  V5.S4, V5.S4
	VFABS  V6.S4, V6.S4
	VFABS  V7.S4, V7.S4
	VFMAXNM V1.S4, V0.S4, V0.S4
	VFMAXNM V3.S4, V2.S4, V2.S4
	VFMAXNM V5.S4, V4.S4, V4.S4
	VFMAXNM V7.S4, V6.S4, V6.S4
	VFMAXNM V2.S4, V0.S4, V0.S4
	VFMAXNM V6.S4, V4.S4, V4.S4
	VFMAXNM V0.S4, V16.S4, V16.S4
	VFMAXNM V4.S4, V17.S4, V17.S4
	SUB  $1, R4
	CBNZ R4, amaxLoop

	VFMAXNM  V17.S4, V16.S4, V16.S4
	VFMAXNMV V16.S4, V16       // F16 = amax

	FMULS F28, F16, F17        // F17 = d = amax / 127.0
	FCMPS F30, F16
	BEQ   zeroScale
	FDIVS F16, F29, F18        // F18 = id = 127.0 / amax
	B     haveScale
zeroScale:
	FMOVS F30, F18
haveScale:
	VST1.P V17.S[0], 4(R1)     // store f32 d; R1 now points to qs[0..255]
	ADD    $256, R1, R5        // R5 points to bsums[0..31]
	VDUP   V18.S[0], V18.S4

	// Pass 2: quantize 16 groups of 16 floats + compute int16 bsums in NEON!
	MOVD $16, R4
qLoop:
	VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VFMUL  V18.S4, V0.S4, V0.S4
	VFMUL  V18.S4, V1.S4, V1.S4
	VFMUL  V18.S4, V2.S4, V2.S4
	VFMUL  V18.S4, V3.S4, V3.S4

	// FCVTNS Vd.4S, Vn.4S
	WORD $(0x4E21A800 | (0<<5) | 0)
	WORD $(0x4E21A800 | (1<<5) | 1)
	WORD $(0x4E21A800 | (2<<5) | 2)
	WORD $(0x4E21A800 | (3<<5) | 3)

	// Sum 16 int32s -> int16 bsum
	VADD  V1.S4, V0.S4, V8.S4
	VADD  V3.S4, V2.S4, V9.S4
	VADD  V9.S4, V8.S4, V8.S4
	VADDV V8.S4, V8
	VST1.P V8.H[0], 2(R5)

	// SQXTN + SQXTN2 (int32 -> int16 -> int8)
	WORD $(0x0E614800 | (0<<5) | 0)
	WORD $(0x4E614800 | (1<<5) | 0)
	WORD $(0x0E614800 | (2<<5) | 2)
	WORD $(0x4E614800 | (3<<5) | 2)
	WORD $(0x0E214800 | (0<<5) | 0)
	WORD $(0x4E214800 | (2<<5) | 0)
	VST1.P [V0.B16], 16(R1)

	SUB  $1, R4
	CBNZ R4, qLoop

	MOVD R5, R1
	SUB  $1, R2
	B    blkLoop

done:
	RET

// func f32ToF16SliceAsm(src *float32, dst *uint16, n int)
// NEON FCVTN/FCVTN2 bulk F32 -> IEEE-754 FP16 conversion (16 elems/iter).
TEXT ·f32ToF16SliceAsm(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD n+16(FP), R2

loop16:
	CMP  $16, R2
	BLT  loop4
	VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	FCVTN_4H(4, 0)
	FCVTN2_8H(4, 1)
	FCVTN_4H(5, 2)
	FCVTN2_8H(5, 3)
	VST1.P [V4.H8, V5.H8], 32(R1)
	SUB  $16, R2
	B    loop16

loop4:
	CMP  $4, R2
	BLT  done
	VLD1.P 16(R0), [V0.S4]
	FCVTN_4H(4, 0)
	FMOVD.P F4, 8(R1)
	SUB  $4, R2
	B    loop4

done:
	RET

// func quantizeQ8KVFastAsm(src *float32, dst *byte, nBlocks int)
// NEON 36B/block Q8_0 KV cache quantizer (4B f32 d + 32B int8 q).
TEXT ·quantizeQ8KVFastAsm(SB), NOSPLIT, $0-24
	MOVD src+0(FP), R0
	MOVD dst+8(FP), R1
	MOVD nBlocks+16(FP), R2

	MOVW  $0x3C010204, R10     // float32(1.0 / 127.0)
	FMOVS R10, F28
	MOVW  $0x42FE0000, R10     // float32(127.0)
	FMOVS R10, F29
	FMOVS $0.0, F30

loop:
	CBZ  R2, done
	VLD1.P 64(R0), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R0), [V4.S4, V5.S4, V6.S4, V7.S4]

	VFABS   V0.S4, V8.S4
	VFABS   V1.S4, V9.S4
	VFABS   V2.S4, V10.S4
	VFABS   V3.S4, V11.S4
	VFMAXNM V9.S4, V8.S4, V8.S4
	VFMAXNM V11.S4, V10.S4, V10.S4
	VFMAXNM V10.S4, V8.S4, V8.S4
	VFABS   V4.S4, V9.S4
	VFABS   V5.S4, V10.S4
	VFABS   V6.S4, V11.S4
	VFABS   V7.S4, V12.S4
	VFMAXNM V10.S4, V9.S4, V9.S4
	VFMAXNM V12.S4, V11.S4, V11.S4
	VFMAXNM V11.S4, V9.S4, V9.S4
	VFMAXNM V9.S4, V8.S4, V8.S4
	VFMAXNMV V8.S4, V8

	FMULS F28, F8, F9
	FCMPS F30, F8
	BEQ   zKV
	FDIVS F8, F29, F10
	B     hKV
zKV:
	FMOVS F30, F10
hKV:
	FMOVS.P F9, 4(R1)
	VDUP    V10.S[0], V10.S4
	VFMUL V10.S4, V0.S4, V0.S4
	VFMUL V10.S4, V1.S4, V1.S4
	VFMUL V10.S4, V2.S4, V2.S4
	VFMUL V10.S4, V3.S4, V3.S4
	VFMUL V10.S4, V4.S4, V4.S4
	VFMUL V10.S4, V5.S4, V5.S4
	VFMUL V10.S4, V6.S4, V6.S4
	VFMUL V10.S4, V7.S4, V7.S4
	FCVTNS_4S(0, 0)
	FCVTNS_4S(1, 1)
	FCVTNS_4S(2, 2)
	FCVTNS_4S(3, 3)
	FCVTNS_4S(4, 4)
	FCVTNS_4S(5, 5)
	FCVTNS_4S(6, 6)
	FCVTNS_4S(7, 7)
	SQXTN_4H(0, 0)
	SQXTN2_8H(0, 1)
	SQXTN_4H(2, 2)
	SQXTN2_8H(2, 3)
	SQXTN_8B(16, 0)
	SQXTN2_16B(16, 2)
	SQXTN_4H(4, 4)
	SQXTN2_8H(4, 5)
	SQXTN_4H(6, 6)
	SQXTN2_8H(6, 7)
	SQXTN_8B(17, 4)
	SQXTN2_16B(17, 6)
	VST1.P [V16.B16, V17.B16], 32(R1)

	SUB  $1, R2
	B    loop

done:
	RET

// =========================================================================
// Batched 4-Query Attention Kernels (F16 & Q8_0 KV Cache)
// Loads each K[t] / V[t] vector ONCE across 4 consecutive prompt queries!
// Attn4QArgs offsets:
//   0:Q0 8:Q1 16:Q2 24:Q3 32:KVBase 40:KVStride 48:S0 56:S1 64:S2 72:S3
//   80:HeadDim 88:Count 96:Scale
// =========================================================================

// func scoresF16_4QAsm(args *Attn4QArgs)
// 2-Key x 4-Query unrolled FP16 attention score kernel: loads each Q0..Q3 vector ONCE across
// 2 consecutive keys K[t] and K[t+1] (2x less L1 Q-load traffic, 16 independent VFMLA accs, bit-exact!).
TEXT ·scoresF16_4QAsm(SB), NOSPLIT, $0-8
	MOVD  args+0(FP), R0
	MOVD  32(R0), R1           // KVBase
	MOVD  40(R0), R2           // KVStride (bytes)
	MOVD  80(R0), R3           // HeadDim (multiple of 8)
	MOVD  88(R0), R4           // Count
	MOVD  48(R0), R5           // Dst0
	MOVD  56(R0), R6           // Dst1
	MOVD  64(R0), R7           // Dst2
	MOVD  72(R0), R8           // Dst3
	FMOVS 96(R0), F28
	VDUP  V28.S[0], V28.S4

tLoop2:
	CMP  $2, R4
	BLT  tLoop1

	MOVD R1, R9                // K[t]
	ADD  R2, R1, R15           // K[t+1]
	MOVD 0(R0), R10
	MOVD 8(R0), R11
	MOVD 16(R0), R12
	MOVD 24(R0), R13
	MOVD R3, R14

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

dLoop2:
	VLD1.P 16(R9), [V16.B16]
	FCVTL_4S(17, 16)
	FCVTL2_4S(18, 16)
	VLD1.P 16(R15), [V16.B16]
	FCVTL_4S(19, 16)
	FCVTL2_4S(20, 16)

	VLD1.P 32(R10), [V22.S4, V23.S4]
	VFMLA V22.S4, V17.S4, V0.S4
	VFMLA V23.S4, V18.S4, V4.S4
	VFMLA V22.S4, V19.S4, V8.S4
	VFMLA V23.S4, V20.S4, V12.S4

	VLD1.P 32(R11), [V24.S4, V25.S4]
	VFMLA V24.S4, V17.S4, V1.S4
	VFMLA V25.S4, V18.S4, V5.S4
	VFMLA V24.S4, V19.S4, V9.S4
	VFMLA V25.S4, V20.S4, V13.S4

	VLD1.P 32(R12), [V26.S4, V27.S4]
	VFMLA V26.S4, V17.S4, V2.S4
	VFMLA V27.S4, V18.S4, V6.S4
	VFMLA V26.S4, V19.S4, V10.S4
	VFMLA V27.S4, V20.S4, V14.S4

	VLD1.P 32(R13), [V29.S4, V30.S4]
	VFMLA V29.S4, V17.S4, V3.S4
	VFMLA V30.S4, V18.S4, V7.S4
	VFMLA V29.S4, V19.S4, V11.S4
	VFMLA V30.S4, V20.S4, V15.S4

	SUB  $8, R14
	CBNZ R14, dLoop2

	// Reduce & store K[t]
	VFADD  V4.S4, V0.S4, V0.S4
	VFADD  V5.S4, V1.S4, V1.S4
	VFADD  V6.S4, V2.S4, V2.S4
	VFADD  V7.S4, V3.S4, V3.S4
	VFADDP V1.S4, V0.S4, V0.S4
	VFADDP V3.S4, V2.S4, V2.S4
	VFADDP V2.S4, V0.S4, V0.S4
	VFMUL  V28.S4, V0.S4, V0.S4
	VST1.P V0.S[0], 4(R5)
	VST1.P V0.S[1], 4(R6)
	VST1.P V0.S[2], 4(R7)
	VST1.P V0.S[3], 4(R8)

	// Reduce & store K[t+1]
	VFADD  V12.S4, V8.S4, V8.S4
	VFADD  V13.S4, V9.S4, V9.S4
	VFADD  V14.S4, V10.S4, V10.S4
	VFADD  V15.S4, V11.S4, V11.S4
	VFADDP V9.S4, V8.S4, V8.S4
	VFADDP V11.S4, V10.S4, V10.S4
	VFADDP V10.S4, V8.S4, V8.S4
	VFMUL  V28.S4, V8.S4, V8.S4
	VST1.P V8.S[0], 4(R5)
	VST1.P V8.S[1], 4(R6)
	VST1.P V8.S[2], 4(R7)
	VST1.P V8.S[3], 4(R8)

	ADD  R2, R1
	ADD  R2, R1
	SUB  $2, R4
	B    tLoop2

tLoop1:
	CBZ  R4, done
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
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16

dLoop1:
	VLD1.P 16(R9), [V16.B16]
	FCVTL_4S(17, 16)
	FCVTL2_4S(18, 16)

	VLD1.P 32(R10), [V20.S4, V21.S4]
	VFMLA V20.S4, V17.S4, V0.S4
	VFMLA V21.S4, V18.S4, V4.S4

	VLD1.P 32(R11), [V22.S4, V23.S4]
	VFMLA V22.S4, V17.S4, V1.S4
	VFMLA V23.S4, V18.S4, V5.S4

	VLD1.P 32(R12), [V24.S4, V25.S4]
	VFMLA V24.S4, V17.S4, V2.S4
	VFMLA V25.S4, V18.S4, V6.S4

	VLD1.P 32(R13), [V26.S4, V27.S4]
	VFMLA V26.S4, V17.S4, V3.S4
	VFMLA V27.S4, V18.S4, V7.S4

	SUB  $8, R14
	CBNZ R14, dLoop1

	VFADD  V4.S4, V0.S4, V0.S4
	VFADD  V5.S4, V1.S4, V1.S4
	VFADD  V6.S4, V2.S4, V2.S4
	VFADD  V7.S4, V3.S4, V3.S4
	VFADDP V1.S4, V0.S4, V0.S4
	VFADDP V3.S4, V2.S4, V2.S4
	VFADDP V2.S4, V0.S4, V0.S4
	VFMUL  V28.S4, V0.S4, V0.S4

	VST1.P V0.S[0], 4(R5)
	VST1.P V0.S[1], 4(R6)
	VST1.P V0.S[2], 4(R7)
	VST1.P V0.S[3], 4(R8)

	ADD  R2, R1
	SUB  $1, R4
	B    tLoop1

done:
	RET

// func weightedSumF16_4QAsm(args *Attn4QArgs)
// Register-resident d-outer (8 dims/pass), 4x-unrolled FMLA_ELEM_S t-inner loop:
// holds O0..O3[d..d+7] in V0..V7 across all Count tokens, loads 4 probabilities at once per query
// with ZERO VDUPs and ZERO per-token O load/stores (bit-exact!).
#define WSUM_F16_STEP(lane) \
	VLD1 (R9), [V16.B16]; \
	ADD  R2, R9; \
	FCVTL_4S(17, 16); \
	FCVTL2_4S(18, 16); \
	FMLA_ELEM_S(0, 17, 10, lane); \
	FMLA_ELEM_S(1, 18, 10, lane); \
	FMLA_ELEM_S(2, 17, 11, lane); \
	FMLA_ELEM_S(3, 18, 11, lane); \
	FMLA_ELEM_S(4, 17, 12, lane); \
	FMLA_ELEM_S(5, 18, 12, lane); \
	FMLA_ELEM_S(6, 17, 13, lane); \
	FMLA_ELEM_S(7, 18, 13, lane)

TEXT ·weightedSumF16_4QAsm(SB), NOSPLIT, $0-8
	MOVD args+0(FP), R0
	MOVD 0(R0), R10            // O0
	MOVD 8(R0), R11            // O1
	MOVD 16(R0), R12           // O2
	MOVD 24(R0), R13           // O3
	MOVD 32(R0), R1            // VBase
	MOVD 40(R0), R2            // VStride (bytes)
	MOVD 80(R0), R3            // HeadDim (multiple of 8)
	MOVD 88(R0), R14           // Count
	CBZ  R14, done
	CBZ  R3, done

	MOVW  $0x33D6BF95, R15     // 1e-7f (< FP32 epsilon; lossless 4-token sparse skip!)
	FMOVS R15, F30
	LSL   $2, R2, R15          // 4 * VStride

dLoop:
	VLD1 (R10), [V0.S4, V1.S4]
	VLD1 (R11), [V2.S4, V3.S4]
	VLD1 (R12), [V4.S4, V5.S4]
	VLD1 (R13), [V6.S4, V7.S4]

	MOVD R1, R9                // vPtr = VBase + d*2
	MOVD R14, R4               // t remaining = Count
	MOVD 48(R0), R5            // P0
	MOVD 56(R0), R6            // P1
	MOVD 64(R0), R7            // P2
	MOVD 72(R0), R8            // P3

tLoop4:
	CMP  $4, R4
	BLT  tLoop1
	VLD1.P 16(R5), [V10.S4]
	VLD1.P 16(R6), [V11.S4]
	VLD1.P 16(R7), [V12.S4]
	VLD1.P 16(R8), [V13.S4]
	VFMAXNM  V11.S4, V10.S4, V14.S4
	VFMAXNM  V13.S4, V12.S4, V15.S4
	VFMAXNM  V15.S4, V14.S4, V14.S4
	VFMAXNMV V14.S4, V14
	FCMPS    F30, F14
	BLT      tSkip4
	WSUM_F16_STEP(0)
	WSUM_F16_STEP(1)
	WSUM_F16_STEP(2)
	WSUM_F16_STEP(3)
	SUB  $4, R4
	B    tLoop4
tSkip4:
	ADD  R15, R9
	SUB  $4, R4
	B    tLoop4

tLoop1:
	CBZ  R4, storeO
	VLD1 (R9), [V16.B16]
	ADD  R2, R9
	FCVTL_4S(17, 16)
	FCVTL2_4S(18, 16)
	FMOVS.P 4(R5), F10
	FMOVS.P 4(R6), F11
	FMOVS.P 4(R7), F12
	FMOVS.P 4(R8), F13
	FMLA_ELEM_S(0, 17, 10, 0)
	FMLA_ELEM_S(1, 18, 10, 0)
	FMLA_ELEM_S(2, 17, 11, 0)
	FMLA_ELEM_S(3, 18, 11, 0)
	FMLA_ELEM_S(4, 17, 12, 0)
	FMLA_ELEM_S(5, 18, 12, 0)
	FMLA_ELEM_S(6, 17, 13, 0)
	FMLA_ELEM_S(7, 18, 13, 0)
	SUB  $1, R4
	B    tLoop1

storeO:
	VST1.P [V0.S4, V1.S4], 32(R10)
	VST1.P [V2.S4, V3.S4], 32(R11)
	VST1.P [V4.S4, V5.S4], 32(R12)
	VST1.P [V6.S4, V7.S4], 32(R13)

	ADD  $16, R1
	SUB  $8, R3
	CBNZ R3, dLoop

done:
	RET

// func scoresQ8KV_4QAsm(args *Attn4QArgs)
// HeadDim must be a multiple of 32 (blocks of 36B: 4B f32 d + 32B int8 q).
TEXT ·scoresQ8KV_4QAsm(SB), NOSPLIT, $0-8
	MOVD  args+0(FP), R0
	MOVD  32(R0), R1           // KBase
	MOVD  40(R0), R2           // KStride (bytes)
	MOVD  80(R0), R3           // HeadDim / 32 (passed as HeadDim; shifted below)
	LSR   $5, R3
	MOVD  88(R0), R4           // Count
	MOVD  48(R0), R5           // Dst0
	MOVD  56(R0), R6           // Dst1
	MOVD  64(R0), R7           // Dst2
	MOVD  72(R0), R8           // Dst3
	FMOVS 96(R0), F28
	VDUP  V28.S[0], V28.S4

tLoop:
	CBZ  R4, done
	ADD  R2, R1, R15
	PRFM (R15), PLDL1KEEP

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

blkLoop:
	FMOVS.P 4(R9), F29
	VDUP    V29.S[0], V29.S4
	VLD1.P  32(R9), [V4.B16, V5.B16]

	// First 16 elements of Q8 block -> V16..V19 (unscaled f32, exact dotF32Q8KVFast order!)
	SXTL_8H(6, 4)
	SXTL2_8H(7, 4)
	SXTL_4S(16, 6)
	SXTL2_4S(17, 6)
	SXTL_4S(18, 7)
	SXTL2_4S(19, 7)
	SCVTF_4S(16, 16)
	SCVTF_4S(17, 17)
	SCVTF_4S(18, 18)
	SCVTF_4S(19, 19)

	VLD1.P 64(R10), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMUL V20.S4, V16.S4, V8.S4
	VFMUL V21.S4, V17.S4, V9.S4
	VFMLA V22.S4, V18.S4, V8.S4
	VFMLA V23.S4, V19.S4, V9.S4

	VLD1.P 64(R11), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMUL V20.S4, V16.S4, V10.S4
	VFMUL V21.S4, V17.S4, V11.S4
	VFMLA V22.S4, V18.S4, V10.S4
	VFMLA V23.S4, V19.S4, V11.S4

	VLD1.P 64(R12), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMUL V20.S4, V16.S4, V12.S4
	VFMUL V21.S4, V17.S4, V13.S4
	VFMLA V22.S4, V18.S4, V12.S4
	VFMLA V23.S4, V19.S4, V13.S4

	VLD1.P 64(R13), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMUL V20.S4, V16.S4, V14.S4
	VFMUL V21.S4, V17.S4, V15.S4
	VFMLA V22.S4, V18.S4, V14.S4
	VFMLA V23.S4, V19.S4, V15.S4

	// Next 16 elements of Q8 block
	SXTL_8H(6, 5)
	SXTL2_8H(7, 5)
	SXTL_4S(16, 6)
	SXTL2_4S(17, 6)
	SXTL_4S(18, 7)
	SXTL2_4S(19, 7)
	SCVTF_4S(16, 16)
	SCVTF_4S(17, 17)
	SCVTF_4S(18, 18)
	SCVTF_4S(19, 19)

	VLD1.P 64(R10), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V20.S4, V16.S4, V8.S4
	VFMLA V21.S4, V17.S4, V9.S4
	VFMLA V22.S4, V18.S4, V8.S4
	VFMLA V23.S4, V19.S4, V9.S4

	VLD1.P 64(R11), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V20.S4, V16.S4, V10.S4
	VFMLA V21.S4, V17.S4, V11.S4
	VFMLA V22.S4, V18.S4, V10.S4
	VFMLA V23.S4, V19.S4, V11.S4

	VLD1.P 64(R12), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V20.S4, V16.S4, V12.S4
	VFMLA V21.S4, V17.S4, V13.S4
	VFMLA V22.S4, V18.S4, V12.S4
	VFMLA V23.S4, V19.S4, V13.S4

	VLD1.P 64(R13), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V20.S4, V16.S4, V14.S4
	VFMLA V21.S4, V17.S4, V15.S4
	VFMLA V22.S4, V18.S4, V14.S4
	VFMLA V23.S4, V19.S4, V15.S4

	VFADD V9.S4, V8.S4, V8.S4
	VFADD V11.S4, V10.S4, V10.S4
	VFADD V13.S4, V12.S4, V12.S4
	VFADD V15.S4, V14.S4, V14.S4
	VFMLA V29.S4, V8.S4, V0.S4
	VFMLA V29.S4, V10.S4, V1.S4
	VFMLA V29.S4, V12.S4, V2.S4
	VFMLA V29.S4, V14.S4, V3.S4

	SUB  $1, R14
	CBNZ R14, blkLoop

	VFADDP V1.S4, V0.S4, V0.S4
	VFADDP V3.S4, V2.S4, V2.S4
	VFADDP V2.S4, V0.S4, V0.S4
	VFMUL  V28.S4, V0.S4, V0.S4

	VST1.P V0.S[0], 4(R5)
	VST1.P V0.S[1], 4(R6)
	VST1.P V0.S[2], 4(R7)
	VST1.P V0.S[3], 4(R8)

	ADD  R2, R1
	SUB  $1, R4
	B    tLoop

done:
	RET

// func weightedSumQ8KV_4QAsm(args *Attn4QArgs)
TEXT ·weightedSumQ8KV_4QAsm(SB), NOSPLIT, $0-8
	MOVD args+0(FP), R0
	MOVD 32(R0), R1            // VBase
	MOVD 40(R0), R2            // VStride (bytes)
	MOVD 80(R0), R3            // HeadDim / 32
	LSR  $5, R3
	MOVD 88(R0), R4            // Count
	MOVD 48(R0), R5            // P0
	MOVD 56(R0), R6            // P1
	MOVD 64(R0), R7            // P2
	MOVD 72(R0), R8            // P3
	MOVW $0x33D6BF95, R15      // 1e-7f (< FP32 epsilon; lossless sparse-attention skip!)
	FMOVS R15, F30

tLoop:
	CBZ  R4, done

	FMOVS.P 4(R5), F8
	FMOVS.P 4(R6), F9
	FMOVS.P 4(R7), F10
	FMOVS.P 4(R8), F11

	FCMPS F30, F8
	BGE   q8_4q_active
	FCMPS F30, F9
	BGE   q8_4q_active
	FCMPS F30, F10
	BGE   q8_4q_active
	FCMPS F30, F11
	BLT   q8_4q_skip

q8_4q_active:
	ADD  R2, R1, R15
	PRFM (R15), PLDL1KEEP

	MOVD R1, R9
	MOVD 0(R0), R10
	MOVD 8(R0), R11
	MOVD 16(R0), R12
	MOVD 24(R0), R13
	MOVD R3, R14

blkLoop:
	FMOVS.P 4(R9), F29
	FMULS   F8, F29, F24
	FMULS   F9, F29, F25
	FMULS   F10, F29, F26
	FMULS   F11, F29, F27
	VDUP V24.S[0], V24.S4
	VDUP V25.S[0], V25.S4
	VDUP V26.S[0], V26.S4
	VDUP V27.S[0], V27.S4

	VLD1.P 32(R9), [V4.B16, V5.B16]

	// First 16 elems -> V16..V19
	SXTL_8H(6, 4)
	SXTL2_8H(7, 4)
	SXTL_4S(16, 6)
	SXTL2_4S(17, 6)
	SXTL_4S(18, 7)
	SXTL2_4S(19, 7)
	SCVTF_4S(16, 16)
	SCVTF_4S(17, 17)
	SCVTF_4S(18, 18)
	SCVTF_4S(19, 19)

	VLD1 (R10), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V24.S4, V16.S4, V20.S4
	VFMLA V24.S4, V17.S4, V21.S4
	VFMLA V24.S4, V18.S4, V22.S4
	VFMLA V24.S4, V19.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R10)

	VLD1 (R11), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V25.S4, V16.S4, V20.S4
	VFMLA V25.S4, V17.S4, V21.S4
	VFMLA V25.S4, V18.S4, V22.S4
	VFMLA V25.S4, V19.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R11)

	VLD1 (R12), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V26.S4, V16.S4, V20.S4
	VFMLA V26.S4, V17.S4, V21.S4
	VFMLA V26.S4, V18.S4, V22.S4
	VFMLA V26.S4, V19.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R12)

	VLD1 (R13), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V27.S4, V16.S4, V20.S4
	VFMLA V27.S4, V17.S4, V21.S4
	VFMLA V27.S4, V18.S4, V22.S4
	VFMLA V27.S4, V19.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R13)

	// Next 16 elems -> V16..V19
	SXTL_8H(6, 5)
	SXTL2_8H(7, 5)
	SXTL_4S(16, 6)
	SXTL2_4S(17, 6)
	SXTL_4S(18, 7)
	SXTL2_4S(19, 7)
	SCVTF_4S(16, 16)
	SCVTF_4S(17, 17)
	SCVTF_4S(18, 18)
	SCVTF_4S(19, 19)

	VLD1 (R10), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V24.S4, V16.S4, V20.S4
	VFMLA V24.S4, V17.S4, V21.S4
	VFMLA V24.S4, V18.S4, V22.S4
	VFMLA V24.S4, V19.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R10)

	VLD1 (R11), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V25.S4, V16.S4, V20.S4
	VFMLA V25.S4, V17.S4, V21.S4
	VFMLA V25.S4, V18.S4, V22.S4
	VFMLA V25.S4, V19.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R11)

	VLD1 (R12), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V26.S4, V16.S4, V20.S4
	VFMLA V26.S4, V17.S4, V21.S4
	VFMLA V26.S4, V18.S4, V22.S4
	VFMLA V26.S4, V19.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R12)

	VLD1 (R13), [V20.S4, V21.S4, V22.S4, V23.S4]
	VFMLA V27.S4, V16.S4, V20.S4
	VFMLA V27.S4, V17.S4, V21.S4
	VFMLA V27.S4, V18.S4, V22.S4
	VFMLA V27.S4, V19.S4, V23.S4
	VST1.P [V20.S4, V21.S4, V22.S4, V23.S4], 64(R13)

	SUB  $1, R14
	CBNZ R14, blkLoop

q8_4q_skip:
	ADD  R2, R1
	SUB  $1, R4
	B    tLoop

done:
	RET

// =========================================================================
// 4-Wide NEON Softmax & Strided SwiGLU (Cody-Waite + Degree-5 Polynomial, ~1e-6)
// =========================================================================

DATA ·neonExpConsts<>+0(SB)/4, $0xC2AEAC50
DATA ·neonExpConsts<>+4(SB)/4, $0x42B0C0A5
DATA ·neonExpConsts<>+8(SB)/4, $0x3FB8AA3B
DATA ·neonExpConsts<>+12(SB)/4, $0x3F317200
DATA ·neonExpConsts<>+16(SB)/4, $0x35BFBE8E
DATA ·neonExpConsts<>+20(SB)/4, $0x3C088889
DATA ·neonExpConsts<>+24(SB)/4, $0x3D2AAAAB
DATA ·neonExpConsts<>+28(SB)/4, $0x3E2AAAAB
DATA ·neonExpConsts<>+32(SB)/4, $0x3F000000
DATA ·neonExpConsts<>+36(SB)/4, $0x3F800000
DATA ·neonExpConsts<>+40(SB)/4, $0x0000007F
GLOBL ·neonExpConsts<>(SB), RODATA, $48

// Compute 4-wide exp(vr) -> vr (reg index n, vector reg vr) using preloaded constants V21..V31.
// Clobbers V12..V16.
#define NEON_EXP4(n, vr) \
	FMAXNM_4S(n, n, 21); \
	FMINNM_4S(n, n, 22); \
	VFMUL V23.S4, vr.S4, V12.S4; \
	FCVTNS_4S(13, 12); \
	SCVTF_4S(14, 13); \
	FMLS_4S(n, 14, 24); \
	FMLS_4S(n, 14, 25); \
	VMOV  V27.B16, V15.B16; \
	VFMLA V26.S4, vr.S4, V15.S4; \
	VMOV  V28.B16, V16.B16; \
	VFMLA V15.S4, vr.S4, V16.S4; \
	VMOV  V29.B16, V15.B16; \
	VFMLA V16.S4, vr.S4, V15.S4; \
	VMOV  V30.B16, V16.B16; \
	VFMLA V15.S4, vr.S4, V16.S4; \
	VMOV  V30.B16, V15.B16; \
	VFMLA V16.S4, vr.S4, V15.S4; \
	VADD  V31.S4, V13.S4, V13.S4; \
	VSHL  $23, V13.S4, V13.S4; \
	VFMUL V13.S4, V15.S4, vr.S4

#define LOAD_NEON_EXP_CONSTS \
	MOVD  $·neonExpConsts<>(SB), R15; \
	FMOVS 0(R15), F21;  VDUP V21.S[0], V21.S4; \
	FMOVS 4(R15), F22;  VDUP V22.S[0], V22.S4; \
	FMOVS 8(R15), F23;  VDUP V23.S[0], V23.S4; \
	FMOVS 12(R15), F24; VDUP V24.S[0], V24.S4; \
	FMOVS 16(R15), F25; VDUP V25.S[0], V25.S4; \
	FMOVS 20(R15), F26; VDUP V26.S[0], V26.S4; \
	FMOVS 24(R15), F27; VDUP V27.S[0], V27.S4; \
	FMOVS 28(R15), F28; VDUP V28.S[0], V28.S4; \
	FMOVS 32(R15), F29; VDUP V29.S[0], V29.S4; \
	FMOVS 36(R15), F30; VDUP V30.S[0], V30.S4; \
	MOVW  40(R15), R14; VDUP R14, V31.S4

// func softmaxF32Asm(x *float32, n int)
TEXT ·softmaxF32Asm(SB), NOSPLIT, $0-16
	MOVD x+0(FP), R0
	MOVD n+8(FP), R1
	CMP  $4, R1
	BLT  done

	// Pass 1: find maxVal in 4-wide NEON
	MOVD R0, R2
	MOVD R1, R3
	VLD1.P 16(R2), [V0.S4]
	SUB  $4, R3
maxLoop4:
	CMP  $4, R3
	BLT  maxTail
	VLD1.P 16(R2), [V1.S4]
	FMAXNM_4S(0, 0, 1)
	SUB  $4, R3
	B    maxLoop4
maxTail:
	FMAXNMV_S(0, 0)
maxTail1:
	CBZ  R3, maxDone
	FMOVS.P 4(R2), F1
	FMAXNMS F1, F0, F0
	SUB  $1, R3
	B    maxTail1
maxDone:
	VDUP V0.S[0], V20.S4       // V20 = maxVal

	// Pass 2: x[i] = exp(x[i] - maxVal), sum += x[i]
	LOAD_NEON_EXP_CONSTS
	VEOR V0.B16, V0.B16, V0.B16 // V0 = sum4
	MOVD R0, R2
	MOVD R1, R3
expLoop4:
	CMP  $4, R3
	BLT  expTail
	VLD1 (R2), [V1.S4]
	VFSUB V20.S4, V1.S4, V1.S4
	NEON_EXP4(1, V1)
	VFADD V1.S4, V0.S4, V0.S4
	VST1.P [V1.S4], 16(R2)
	SUB  $4, R3
	B    expLoop4
expTail:
	VFADDP V0.S4, V0.S4, V0.S4
	VFADDP V0.S4, V0.S4, V0.S4 // F0 = sum
expTail1:
	CBZ  R3, expDone
	FMOVS (R2), F1
	VDUP  V1.S[0], V1.S4
	VFSUB V20.S4, V1.S4, V1.S4
	NEON_EXP4(1, V1)
	FADDS F1, F0, F0
	FMOVS.P F1, 4(R2)
	SUB  $1, R3
	B    expTail1
expDone:
	FMOVS $1.0, F2
	FDIVS F0, F2, F2           // F2 = 1.0 / sum
	VDUP  V2.S[0], V2.S4

	// Pass 3: x[i] *= invSum
	MOVD R0, R2
	MOVD R1, R3
normLoop4:
	CMP  $4, R3
	BLT  normTail1
	VLD1  (R2), [V1.S4]
	VFMUL V2.S4, V1.S4, V1.S4
	VST1.P [V1.S4], 16(R2)
	SUB  $4, R3
	B    normLoop4
normTail1:
	CBZ  R3, done
	FMOVS (R2), F1
	FMULS F2, F1, F1
	FMOVS.P F1, 4(R2)
	SUB  $1, R3
	B    normTail1

done:
	RET

// func swigluStrided4Asm(dst *float32, dstStrideBytes uintptr, gBuf, uBuf *float32, nToks int)
// Computes dst[t*stride + 0..3] = (g[t,0..3] / (1 + exp(-g[t,0..3]))) * u[t,0..3] in 4-wide NEON!
TEXT ·swigluStrided4Asm(SB), NOSPLIT, $0-40
	MOVD dst+0(FP), R0
	MOVD dstStrideBytes+8(FP), R1
	MOVD gBuf+16(FP), R2
	MOVD uBuf+24(FP), R3
	MOVD nToks+32(FP), R4
	CBZ  R4, done

	LOAD_NEON_EXP_CONSTS

loop:
	VLD1.P 16(R2), [V0.S4]     // g
	VLD1.P 16(R3), [V1.S4]     // u
	FNEG_4S(2, 0)              // -g
	NEON_EXP4(2, V2)           // exp(-g)
	VFADD  V30.S4, V2.S4, V2.S4 // 1 + exp(-g)
	VFMUL  V1.S4, V0.S4, V0.S4  // g * u
	FDIV_4S(0, 0, 2)            // (g * u) / (1 + exp(-g))
	VST1   [V0.S4], (R0)
	ADD    R1, R0
	SUB    $1, R4
	CBNZ   R4, loop

done:
	RET

// func swigluF32NeonAsm(dst, gate, up *float32, n int)
// 4-wide contiguous NEON SwiGLU: dst[i] = (gate[i] * up[i]) / (1 + exp(-gate[i])) for n multiple of 4.
TEXT ·swigluF32NeonAsm(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD gate+8(FP), R1
	MOVD up+16(FP), R2
	MOVD n+24(FP), R3
	LSR  $2, R3, R3
	CBZ  R3, swiglu_done

	LOAD_NEON_EXP_CONSTS

swiglu_loop:
	VLD1.P 16(R1), [V0.S4]      // g
	VLD1.P 16(R2), [V1.S4]      // u
	FNEG_4S(2, 0)               // -g
	NEON_EXP4(2, V2)            // exp(-g)
	VFADD  V30.S4, V2.S4, V2.S4 // 1 + exp(-g)
	VFMUL  V1.S4, V0.S4, V0.S4  // g * u
	FDIV_4S(0, 0, 2)            // (g * u) / (1 + exp(-g))
	VST1.P [V0.S4], 16(R0)
	SUBS   $1, R3, R3
	BNE    swiglu_loop

swiglu_done:
	RET

// func geluGLUF32NeonAsm(dst, gate, up *float32, n int)
// 4-wide NEON GeGLU (Gemma 2/3): dst[i] = gelu_tanh(gate[i]) * up[i]
// Uses the exact algebraic identity 0.5*(1 + tanh(z)) == 1 / (1 + exp(-2*z)):
//   z2 = -1.5957691216 * g * (1 + 0.044715 * g^2)
//   dst = (g * u) / (1 + exp(z2))
TEXT ·geluGLUF32NeonAsm(SB), NOSPLIT, $0-32
	MOVD dst+0(FP), R0
	MOVD gate+8(FP), R1
	MOVD up+16(FP), R2
	MOVD n+24(FP), R3
	LSR  $2, R3, R3
	CBZ  R3, gelu_done

	LOAD_NEON_EXP_CONSTS
	MOVW  $0xBFCC422A, R14      // -2 * sqrt(2/pi) = -1.59576912
	FMOVS R14, F17
	VDUP  V17.S[0], V17.S4
	MOVW  $0x3D372713, R14      // 0.044715
	FMOVS R14, F18
	VDUP  V18.S[0], V18.S4

gelu_loop:
	VLD1.P 16(R1), [V0.S4]      // g
	VLD1.P 16(R2), [V1.S4]      // u
	VFMUL  V0.S4, V0.S4, V3.S4  // g^2
	VMOV   V30.B16, V2.B16      // 1.0
	VFMLA  V18.S4, V3.S4, V2.S4 // 1.0 + 0.044715*g^2
	VFMUL  V0.S4, V2.S4, V2.S4  // g * (1 + 0.044715*g^2)
	VFMUL  V17.S4, V2.S4, V2.S4 // z2 = -2*sqrt(2/pi) * g * (1 + 0.044715*g^2)
	NEON_EXP4(2, V2)            // exp(z2)
	VFADD  V30.S4, V2.S4, V2.S4 // 1 + exp(z2)
	VFMUL  V1.S4, V0.S4, V0.S4  // g * u
	FDIV_4S(0, 0, 2)            // (g * u) / (1 + exp(z2))
	VST1.P [V0.S4], 16(R0)
	SUBS   $1, R3, R3
	BNE    gelu_loop

gelu_done:
	RET

// =========================================================================
// func dequantU16ToF16Asm(dst, src *byte, scale float32, n int)
// Converts n symmetric UFIXED_POINT_16 values ((int32(q)-32768)*scale) directly
// into IEEE 754 binary16 using ARM64 NEON hardware FCVTN/FCVTN2 (n multiple of 8).
// =========================================================================
TEXT ·dequantU16ToF16Asm(SB), NOSPLIT, $0-32
	MOVD  dst+0(FP), R0
	MOVD  src+8(FP), R1
	FMOVS scale+16(FP), F10
	MOVD  n+24(FP), R2

	VDUP  V10.S[0], V10.S4
	MOVD  $0x8000800080008000, R3
	FMOVD R3, F12
	VDUP  V12.D[0], V12.D2

dq16Loop16:
	CMP  $16, R2
	BLT  dq16Loop8
	PRFM 256(R1), PLDL1KEEP
	VLD1.P 32(R1), [V0.B16, V1.B16]
	VEOR V12.B16, V0.B16, V0.B16
	VEOR V12.B16, V1.B16, V1.B16
	SXTL_4S(2, 0)
	SXTL2_4S(3, 0)
	SXTL_4S(4, 1)
	SXTL2_4S(5, 1)
	SCVTF_4S(2, 2)
	SCVTF_4S(3, 3)
	SCVTF_4S(4, 4)
	SCVTF_4S(5, 5)
	VFMUL V10.S4, V2.S4, V2.S4
	VFMUL V10.S4, V3.S4, V3.S4
	VFMUL V10.S4, V4.S4, V4.S4
	VFMUL V10.S4, V5.S4, V5.S4
	FCVTN_4H(0, 2)
	FCVTN2_8H(0, 3)
	FCVTN_4H(1, 4)
	FCVTN2_8H(1, 5)
	VST1.P [V0.B16, V1.B16], 32(R0)
	SUB  $16, R2
	B    dq16Loop16

dq16Loop8:
	CMP  $8, R2
	BLT  dq16Done
	VLD1.P 16(R1), [V0.B16]
	VEOR V12.B16, V0.B16, V0.B16
	SXTL_4S(2, 0)
	SXTL2_4S(3, 0)
	SCVTF_4S(2, 2)
	SCVTF_4S(3, 3)
	VFMUL V10.S4, V2.S4, V2.S4
	VFMUL V10.S4, V3.S4, V3.S4
	FCVTN_4H(0, 2)
	FCVTN2_8H(0, 3)
	VST1.P [V0.B16], 16(R0)
	SUB  $8, R2
	B    dq16Loop8

dq16Done:
	RET

// =========================================================================
// func dequantU16InterleaveToF16Asm(dst, srcEven, srcOdd *byte, scale float32, halfLen int)
// Dequantizes halfLen symmetric U16 pairs (srcEven[i], srcOdd[i]) -> interleaved FP16
// [e0, o0, e1, o1, ...] using hardware FCVTN/FCVTN2 + ZIP1/ZIP2 (halfLen multiple of 8).
// =========================================================================
TEXT ·dequantU16InterleaveToF16Asm(SB), NOSPLIT, $0-40
	MOVD  dst+0(FP), R0
	MOVD  srcEven+8(FP), R1
	MOVD  srcOdd+16(FP), R2
	FMOVS scale+24(FP), F10
	MOVD  halfLen+32(FP), R4

	VDUP  V10.S[0], V10.S4
	MOVD  $0x8000800080008000, R3
	FMOVD R3, F12
	VDUP  V12.D[0], V12.D2

dqiLoop8:
	CMP  $8, R4
	BLT  dqiDone
	VLD1.P 16(R1), [V0.B16]
	VLD1.P 16(R2), [V1.B16]
	VEOR V12.B16, V0.B16, V0.B16
	VEOR V12.B16, V1.B16, V1.B16
	SXTL_4S(2, 0)
	SXTL2_4S(3, 0)
	SXTL_4S(4, 1)
	SXTL2_4S(5, 1)
	SCVTF_4S(2, 2)
	SCVTF_4S(3, 3)
	SCVTF_4S(4, 4)
	SCVTF_4S(5, 5)
	VFMUL V10.S4, V2.S4, V2.S4
	VFMUL V10.S4, V3.S4, V3.S4
	VFMUL V10.S4, V4.S4, V4.S4
	VFMUL V10.S4, V5.S4, V5.S4
	FCVTN_4H(0, 2)
	FCVTN2_8H(0, 3)
	FCVTN_4H(1, 4)
	FCVTN2_8H(1, 5)
	ZIP1_8H(6, 0, 1)
	ZIP2_8H(7, 0, 1)
	VST1.P [V6.B16, V7.B16], 32(R0)
	SUB  $8, R4
	B    dqiLoop8

dqiDone:
	RET
