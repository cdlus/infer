//go:build arm64

#include "asm_arm64_macros.h"

// =========================================================================
// func dotQ8_0SDOTAsm(w *byte, x *byte, nBlocks int) float32
// Single-row Q8_0 x Q8_0 using ARMv8.2 SDOT + direct VLD1 FP16 scale load.
// =========================================================================
TEXT ·dotQ8_0SDOTAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD nBlocks+16(FP), R2

	FMOVS $0.0, F0

loop:
	CBZ  R2, done
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R1), PLDL1KEEP
	VLD1.P 2(R0), V20.H[0]
	VLD1.P 2(R1), V20.H[1]
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VLD1.P 32(R1), [V6.B16, V7.B16]

	VEOR V16.B16, V16.B16, V16.B16
	SDOT(16, 4, 6)
	SDOT(16, 5, 7)

	FCVTL_4S(20, 20)           // V20.S[0] = dw, V20.S[1] = dx
	VADDV V16.S4, V16          // V16.S[0] = int32 sum
	SCVTF_4S(16, 16)           // F16 = float32(sum)
	VMOV  V20.S[1], V21.S[0]   // F21 = dx
	FMULS F21, F20, F20        // F20 = dw * dx
	FMADDS F20, F0, F16, F0    // F0 += (dw * dx) * sum

	SUB  $1, R2
	B    loop

done:
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func matVecQ8_0NR2SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 2-row shared-x Q8_0 x Q8_0 SDOT micro-kernel.
// =========================================================================
TEXT ·matVecQ8_0NR2SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	VEOR V0.B16, V0.B16, V0.B16

loop:
	CBZ  R4, done
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R5), PLDL1KEEP

	VLD1.P 2(R2), V20.H[0]
	VLD1.P 32(R2), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	VLD1.P 2(R0), V21.H[0]
	VLD1.P 2(R5), V21.H[1]
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VLD1.P 32(R5), [V6.B16, V7.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	SDOT(16, 4, 24)
	SDOT(16, 5, 25)
	SDOT(17, 6, 24)
	SDOT(17, 7, 25)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V16.S4, V16.S4, V16.S4   // V16.S[0]=sum0, V16.S[1]=sum1
	SCVTF_4S(16, 16)
	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	SUB  $1, R4
	B    loop

done:
	VST1 [V0.S2], (R3)
	RET

// =========================================================================
// func matVecQ8_0NR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 4-row shared-x Q8_0 x Q8_0 SDOT micro-kernel:
//   - Loads x (32B + fp16 scale) ONCE for 4 rows
//   - 8 SDOTs across 4 independent accumulators (saturates 4-wide NEON pipes)
//   - 3 VADDP + 1 SCVTF + 1 FCVTL + 1 VFMUL + 1 VFMLA updates ALL 4 rows in SIMD!
// =========================================================================
TEXT ·matVecQ8_0NR4SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR V0.B16, V0.B16, V0.B16

loop:
	CBZ  R4, done
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R5), PLDL1KEEP
	PRFM 256(R6), PLDL1KEEP
	PRFM 256(R7), PLDL1KEEP

	// Load shared x block
	VLD1.P 2(R2), V20.H[0]
	VLD1.P 32(R2), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	// Load 4 fp16 weight scales directly into V21.H[0..3]
	VLD1.P 2(R0), V21.H[0]
	VLD1.P 2(R5), V21.H[1]
	VLD1.P 2(R6), V21.H[2]
	VLD1.P 2(R7), V21.H[3]

	// Load 4 x 32B quantized weight blocks
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VLD1.P 32(R5), [V6.B16, V7.B16]
	VLD1.P 32(R6), [V8.B16, V9.B16]
	VLD1.P 32(R7), [V10.B16, V11.B16]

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

	// Reduce all 4 int32x4 sums into V16.S4 = [sum0, sum1, sum2, sum3]
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)

	// Convert all 4 fp16 scales at once & FMA all 4 rows
	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	SUB  $1, R4
	B    loop

done:
	VST1 [V0.S4], (R3)
	RET

// =========================================================================
// func matVecQ8_0NR8SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 8-row shared-x Q8_0 x Q8_0 SDOT micro-kernel: loads x ONCE across 8 output rows!
// =========================================================================
TEXT ·matVecQ8_0NR8SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7
	ADD  R1, R7, R8
	ADD  R1, R8, R9
	ADD  R1, R9, R10
	ADD  R1, R10, R11

	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16

loop:
	CBZ  R4, done

	// Load shared x block ONCE for all 8 rows
	VLD1.P 2(R2), V20.H[0]
	VLD1.P 32(R2), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	// Rows 0..3
	PRFM 256(R0), PLDL1KEEP
	PRFM 256(R5), PLDL1KEEP
	PRFM 256(R6), PLDL1KEEP
	PRFM 256(R7), PLDL1KEEP
	VLD1.P 2(R0), V21.H[0]
	VLD1.P 2(R5), V21.H[1]
	VLD1.P 2(R6), V21.H[2]
	VLD1.P 2(R7), V21.H[3]
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VLD1.P 32(R5), [V6.B16, V7.B16]
	VLD1.P 32(R6), [V8.B16, V9.B16]
	VLD1.P 32(R7), [V10.B16, V11.B16]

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

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	// Rows 4..7 reusing V24, V25, V20!
	PRFM 256(R8), PLDL1KEEP
	PRFM 256(R9), PLDL1KEEP
	PRFM 256(R10), PLDL1KEEP
	PRFM 256(R11), PLDL1KEEP
	VLD1.P 2(R8), V21.H[0]
	VLD1.P 2(R9), V21.H[1]
	VLD1.P 2(R10), V21.H[2]
	VLD1.P 2(R11), V21.H[3]
	VLD1.P 32(R8), [V4.B16, V5.B16]
	VLD1.P 32(R9), [V6.B16, V7.B16]
	VLD1.P 32(R10), [V8.B16, V9.B16]
	VLD1.P 32(R11), [V10.B16, V11.B16]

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

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V1.S4

	SUB  $1, R4
	B    loop

done:
	VST1 [V0.S4, V1.S4], (R3)
	RET

// =========================================================================
// func dotQ4_0SDOTAsm(w *byte, x *byte, nBlocks int) float32
// Single-row Q4_0 x Q8_0 using nibble unpack + ARMv8.2 SDOT.
// =========================================================================
TEXT ·dotQ4_0SDOTAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD nBlocks+16(FP), R2

	FMOVS $0.0, F0
	VMOVI $0x0F, V26.B16
	VMOVI $8, V27.B16

loop:
	CBZ  R2, done
	PRFM 128(R0), PLDL1KEEP
	VLD1.P 2(R0), V20.H[0]
	VLD1.P 2(R1), V20.H[1]
	VLD1.P 16(R0), [V4.B16]
	VLD1.P 32(R1), [V6.B16, V7.B16]

	VAND  V26.B16, V4.B16, V8.B16
	VUSHR $4, V4.B16, V9.B16
	VSUB  V27.B16, V8.B16, V8.B16
	VSUB  V27.B16, V9.B16, V9.B16

	VEOR V16.B16, V16.B16, V16.B16
	SDOT(16, 8, 6)
	SDOT(16, 9, 7)

	FCVTL_4S(20, 20)
	VADDV V16.S4, V16
	SCVTF_4S(16, 16)
	VMOV  V20.S[1], V21.S[0]
	FMULS F21, F20, F20
	FMADDS F20, F0, F16, F0

	SUB  $1, R2
	B    loop

done:
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func matVecQ4_0NR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 4-row shared-x Q4_0 x Q8_0 SDOT micro-kernel.
// =========================================================================
TEXT ·matVecQ4_0NR4SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V26.B16
	VMOVI $8, V27.B16

loop:
	CBZ  R4, done
	PRFM 128(R0), PLDL1KEEP
	PRFM 128(R5), PLDL1KEEP
	PRFM 128(R6), PLDL1KEEP
	PRFM 128(R7), PLDL1KEEP

	VLD1.P 2(R2), V20.H[0]
	VLD1.P 32(R2), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	VLD1.P 2(R0), V21.H[0]
	VLD1.P 2(R5), V21.H[1]
	VLD1.P 2(R6), V21.H[2]
	VLD1.P 2(R7), V21.H[3]

	VLD1.P 16(R0), [V4.B16]
	VLD1.P 16(R5), [V5.B16]
	VLD1.P 16(R6), [V6.B16]
	VLD1.P 16(R7), [V7.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	// Row 0
	VAND  V26.B16, V4.B16, V8.B16
	VUSHR $4, V4.B16, V9.B16
	VSUB  V27.B16, V8.B16, V8.B16
	VSUB  V27.B16, V9.B16, V9.B16
	SDOT(16, 8, 24)
	SDOT(16, 9, 25)

	// Row 1
	VAND  V26.B16, V5.B16, V10.B16
	VUSHR $4, V5.B16, V11.B16
	VSUB  V27.B16, V10.B16, V10.B16
	VSUB  V27.B16, V11.B16, V11.B16
	SDOT(17, 10, 24)
	SDOT(17, 11, 25)

	// Row 2
	VAND  V26.B16, V6.B16, V12.B16
	VUSHR $4, V6.B16, V13.B16
	VSUB  V27.B16, V12.B16, V12.B16
	VSUB  V27.B16, V13.B16, V13.B16
	SDOT(18, 12, 24)
	SDOT(18, 13, 25)

	// Row 3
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

	SUB  $1, R4
	B    loop

done:
	VST1 [V0.S4], (R3)
	RET

// =========================================================================
// func dotQ4_KSDOTAsm(w *byte, x *byte, nBlocks int) float32
// Q4_K (144B) x Q8_K (292B) super-block dot product using ARMv8.2 SDOT.
// =========================================================================
TEXT ·dotQ4_KSDOTAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD nBlocks+16(FP), R2

	FMOVS $0.0, F0
	VMOVI $0x0F, V28.B16

blkLoop:
	CBZ  R2, done
	PRFM 288(R0), PLDL1KEEP

	// Load fp16 dw and dmin from wb[0..3]
	VLD1.P 2(R0), V20.H[0]
	VLD1.P 2(R0), V20.H[1]
	FCVTL_4S(20, 20)           // F20 = dw; V20.S[1] = dmin
	VMOV  V20.S[1], V24.S[0]   // F24 = dmin

	// R0 now points to scales[0..11]; R5 = qs[0..127]
	ADD   $12, R0, R5

	// Load f32 dx from xb[0..3]; R1 now points to qx[0..255]; R6 = bsums[0..31]
	FMOVS.P 4(R1), F21
	ADD   $256, R1, R6

	MOVD  ZR, R7               // sumSc (int32)
	MOVD  ZR, R8               // sumMin (int32)
	MOVD  ZR, R9               // j = 0, 2, 4, 6 (4 chunks)

chunkLoop:
	CMP   $8, R9
	BGE   chunkDone

	// Unpack (sc0, m0) for j=R9 and (sc1, m1) for j+1 into R10,R11 and R12,R13
	CMP   $4, R9
	BGE   highScales

	// j < 4: sc = scales[j] & 63, m = scales[j+4] & 63
	MOVBU (R0)(R9), R10
	AND   $63, R10
	ADD   $4, R9, R14
	MOVBU (R0)(R14), R11
	AND   $63, R11

	ADD   $1, R9, R15
	MOVBU (R0)(R15), R12
	AND   $63, R12
	ADD   $4, R15, R14
	MOVBU (R0)(R14), R13
	AND   $63, R13
	B     haveScales

highScales:
	// j >= 4: sc = (scales[j+4] & 0xF) | ((scales[j-4] >> 6) << 4)
	//         m  = (scales[j+4] >> 4)  | ((scales[j]   >> 6) << 4)
	ADD   $4, R9, R14
	MOVBU (R0)(R14), R15       // scales[j+4]
	AND   $0x0F, R15, R10
	SUB   $4, R9, R16
	MOVBU (R0)(R16), R17       // scales[j-4]
	LSR   $6, R17
	ORR   R17<<4, R10, R10     // sc0

	LSR   $4, R15, R11
	MOVBU (R0)(R9), R17        // scales[j]
	LSR   $6, R17
	ORR   R17<<4, R11, R11     // m0

	// j+1
	ADD   $1, R9, R19
	ADD   $4, R19, R14
	MOVBU (R0)(R14), R15       // scales[j+5]
	AND   $0x0F, R15, R12
	SUB   $4, R19, R16
	MOVBU (R0)(R16), R17       // scales[j-3]
	LSR   $6, R17
	ORR   R17<<4, R12, R12     // sc1

	LSR   $4, R15, R13
	MOVBU (R0)(R19), R17       // scales[j+1]
	LSR   $6, R17
	ORR   R17<<4, R13, R13     // m1

haveScales:
	// Accumulate min terms using precomputed Q8_K bsums (signed int16 pairs)
	MOVH.P 2(R6), R14
	MOVH.P 2(R6), R15
	ADD    R15, R14
	MADD   R14, R8, R11, R8    // sumMin += m0 * (bsums[2*j] + bsums[2*j+1])

	MOVH.P 2(R6), R14
	MOVH.P 2(R6), R15
	ADD    R15, R14
	MADD   R14, R8, R13, R8    // sumMin += m1 * (bsums[2*j+2] + bsums[2*j+3])

	// Load 32 bytes of Q4_K qs and 64 bytes of Q8_K qx
	VLD1.P 32(R5), [V4.B16, V5.B16]
	VLD1.P 64(R1), [V10.B16, V11.B16, V12.B16, V13.B16]

	VAND  V28.B16, V4.B16, V6.B16
	VAND  V28.B16, V5.B16, V7.B16
	VUSHR $4, V4.B16, V8.B16
	VUSHR $4, V5.B16, V9.B16

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	SDOT(16, 6, 10)
	SDOT(16, 7, 11)
	SDOT(17, 8, 12)
	SDOT(17, 9, 13)

	VADDV V16.S4, V16
	VADDV V17.S4, V17
	VMOV  V16.S[0], R14
	VMOV  V17.S[0], R15
	SXTW  R14, R14
	SXTW  R15, R15
	MADD  R14, R7, R10, R7     // sumSc += sc0 * s0
	MADD  R15, R7, R12, R7     // sumSc += sc1 * s1

	ADD   $2, R9
	B     chunkLoop

chunkDone:
	SCVTFWS R7, F22
	SCVTFWS R8, F23
	FMULS   F20, F22, F22      // dw * sumSc
	FMULS   F24, F23, F23      // dmin * sumMin
	FSUBS   F23, F22, F22      // dw*sumSc - dmin*sumMin
	FMADDS  F21, F0, F22, F0   // total += dx * (...)

	MOVD  R5, R0               // R5 already points to next Q4_K block (+144)
	MOVD  R6, R1               // R6 already points to next Q8_K block (+292)
	SUB   $1, R2
	B     blkLoop

done:
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func dotQ6_KSDOTAsm(w *byte, x *byte, nBlocks int) float32
// Q6_K (210B) x Q8_K (292B) super-block dot product using ARMv8.2 SDOT.
// =========================================================================
TEXT ·dotQ6_KSDOTAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD nBlocks+16(FP), R2

	FMOVS $0.0, F0
	VMOVI $0x0F, V28.B16
	VMOVI $0x03, V29.B16
	VMOVI $32, V30.B16

blkLoop:
	CBZ  R2, done
	PRFM 416(R0), PLDL1KEEP

	// wb layout: ql[0..127], qh[128..191], sc[192..207], d[208..209]
	MOVD  R0, R5               // ql
	ADD   $128, R0, R6         // qh
	ADD   $192, R0, R7         // sc
	ADD   $208, R0, R8
	VLD1  (R8), V20.H[0]
	FCVTL_4S(20, 20)           // F20 = dw

	// xb layout: dx[0..3], qx[4..259], bsums[260..291]
	FMOVS.P 4(R1), F21         // F21 = dx; R1 = qx
	MOVD  R1, R9               // R9 = qx cursor

	MOVD  ZR, R10              // blockSum (int64)
	MOVD  $2, R11              // 2 halves (128 elems each)

halfLoop:
	MOVD  ZR, R12              // is = 0, 1 (2 x 16-elem passes per half)

passLoop:
	// Load ql[0..15] and ql[32..47] and qh[0..15]
	VLD1  (R5), [V4.B16]
	ADD   $32, R5, R13
	VLD1  (R13), [V5.B16]
	VLD1  (R6), [V6.B16]

	// q1 = (ql[0..15] & 0xF) | ((qh & 3) << 4) - 32
	VAND  V28.B16, V4.B16, V10.B16
	VAND  V29.B16, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V10.B16, V10.B16
	VSUB  V30.B16, V10.B16, V10.B16

	// q2 = (ql[32..47] & 0xF) | (((qh >> 2) & 3) << 4) - 32
	VAND  V28.B16, V5.B16, V11.B16
	VUSHR $2, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V11.B16, V11.B16
	VSUB  V30.B16, V11.B16, V11.B16

	// q3 = (ql[0..15] >> 4) | (((qh >> 4) & 3) << 4) - 32
	VUSHR $4, V4.B16, V12.B16
	VUSHR $4, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V12.B16, V12.B16
	VSUB  V30.B16, V12.B16, V12.B16

	// q4 = (ql[32..47] >> 4) | (((qh >> 6) & 3) << 4) - 32
	VUSHR $4, V5.B16, V13.B16
	VUSHR $6, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V13.B16, V13.B16
	VSUB  V30.B16, V13.B16, V13.B16

	// Load matching 4 x 16B qx vectors at R9+0, R9+32, R9+64, R9+96
	VLD1  (R9), [V22.B16]
	ADD   $32, R9, R13
	VLD1  (R13), [V23.B16]
	ADD   $64, R9, R13
	VLD1  (R13), [V24.B16]
	ADD   $96, R9, R13
	VLD1  (R13), [V25.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	SDOT(16, 10, 22)
	SDOT(17, 11, 23)
	SDOT(18, 12, 24)
	SDOT(19, 13, 25)

	VADDV V16.S4, V16
	VADDV V17.S4, V17
	VADDV V18.S4, V18
	VADDV V19.S4, V19

	VMOV  V16.S[0], R14
	SXTW  R14, R14
	MOVB  0(R7), R15
	MADD  R14, R10, R15, R10

	VMOV  V17.S[0], R14
	SXTW  R14, R14
	MOVB  2(R7), R15
	MADD  R14, R10, R15, R10

	VMOV  V18.S[0], R14
	SXTW  R14, R14
	MOVB  4(R7), R15
	MADD  R14, R10, R15, R10

	VMOV  V19.S[0], R14
	SXTW  R14, R14
	MOVB  6(R7), R15
	MADD  R14, R10, R15, R10

	// Advance cursors for pass 1 (is=1): +16 for ql, qh, qx; +1 for sc
	ADD   $16, R5
	ADD   $16, R6
	ADD   $16, R9
	ADD   $1, R7

	ADD   $1, R12
	CMP   $2, R12
	BLT   passLoop

	// End of half: ql advanced by 32 -> advance +32 more (total 64); qh advanced by 32 (done);
	// sc advanced by 2 -> advance +6 more (total 8); qx advanced by 32 -> advance +96 more (total 128).
	ADD   $32, R5
	ADD   $6, R7
	ADD   $96, R9

	SUB   $1, R11
	CBNZ  R11, halfLoop

	SCVTFWS R10, F22
	FMULS   F21, F20, F20      // dw * dx
	FMADDS  F20, F0, F22, F0   // total += (dw * dx) * blockSum

	ADD   $210, R0             // next Q6_K block
	ADD   $288, R1             // R1 was already +4 (past dx), so +288 reaches next Q8_K (+292 total)
	SUB   $1, R2
	B     blkLoop

done:
	FMOVS F0, ret+24(FP)
	RET


// =========================================================================
// func dotQ5_0SDOTAsm(w *byte, x *byte, nBlocks int) float32
// Single-row Q5_0 (22B) x Q8_0 (34B) using VTBL + VCMTST high-bit unpack + ARMv8.2 SDOT!
// =========================================================================
TEXT ·dotQ5_0SDOTAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD nBlocks+16(FP), R2

	FMOVS $0.0, F0
	VMOVI $0x0F, V26.B16
	VMOVI $0x10, V27.B16
	MOVD  $·q5TblLo(SB), R10
	VLD1  (R10), [V28.B16]
	MOVD  $·q5TblHi(SB), R10
	VLD1  (R10), [V29.B16]
	MOVD  $·q5BitMask(SB), R10
	VLD1  (R10), [V30.B16]

loop:
	CBZ  R2, done
	PRFM 176(R0), PLDL1KEEP

	VLD1.P 2(R0), V20.H[0]     // dw
	VLD1.P 4(R0), V3.S[0]      // qh (4 bytes into V3.B[0..3])
	VLD1.P 16(R0), [V4.B16]    // qs (16 bytes)

	VLD1.P 2(R1), V20.H[1]     // dx
	VLD1.P 32(R1), [V6.B16, V7.B16]

	// Expand low 16 high-bits of qh -> 0x10 or 0x00
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V4.B16, V8.B16
	VORR   V14.B16, V8.B16, V8.B16
	VSUB   V27.B16, V8.B16, V8.B16

	// Expand high 16 high-bits of qh -> 0x10 or 0x00
	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V4.B16, V9.B16
	VORR   V15.B16, V9.B16, V9.B16
	VSUB   V27.B16, V9.B16, V9.B16

	VEOR V16.B16, V16.B16, V16.B16
	SDOT(16, 8, 6)
	SDOT(16, 9, 7)

	FCVTL_4S(20, 20)
	VADDV  V16.S4, V16
	SCVTF_4S(16, 16)
	VMOV   V20.S[1], V21.S[0]
	FMULS  F21, F20, F20
	FMADDS F20, F0, F16, F0

	SUB  $1, R2
	B    loop

done:
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func matVecQ5_0NR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 4-row shared-x Q5_0 x Q8_0 SDOT micro-kernel: loads x ONCE across 4 rows!
// =========================================================================
TEXT ·matVecQ5_0NR4SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V26.B16
	VMOVI $0x10, V27.B16
	MOVD  $·q5TblLo(SB), R10
	VLD1  (R10), [V28.B16]
	MOVD  $·q5TblHi(SB), R10
	VLD1  (R10), [V29.B16]
	MOVD  $·q5BitMask(SB), R10
	VLD1  (R10), [V30.B16]

loop:
	CBZ  R4, done
	PRFM 176(R0), PLDL1KEEP
	PRFM 176(R5), PLDL1KEEP
	PRFM 176(R6), PLDL1KEEP
	PRFM 176(R7), PLDL1KEEP

	// Load shared x block ONCE
	VLD1.P 2(R2), V20.H[0]
	VLD1.P 32(R2), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	// Row 0
	VLD1.P 2(R0), V21.H[0]
	VLD1.P 4(R0), V3.S[0]
	VLD1.P 16(R0), [V4.B16]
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

	// Row 1
	VLD1.P 2(R5), V21.H[1]
	VLD1.P 4(R5), V3.S[0]
	VLD1.P 16(R5), [V5.B16]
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

	// Row 2
	VLD1.P 2(R6), V21.H[2]
	VLD1.P 4(R6), V3.S[0]
	VLD1.P 16(R6), [V6.B16]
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

	// Row 3
	VLD1.P 2(R7), V21.H[3]
	VLD1.P 4(R7), V3.S[0]
	VLD1.P 16(R7), [V7.B16]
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

	// Reduce all 4 int32x4 sums into V16.S4 = [sum0, sum1, sum2, sum3]
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)

	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	SUB  $1, R4
	B    loop

done:
	VST1 [V0.S4], (R3)
	RET

// =========================================================================
// func dotIQ4_NLSDOTAsm(w *byte, x *byte, nBlocks int) float32
// Single-row IQ4_NL (18B/32) x Q8_0 (34B/32) using hardware VTBL + ARMv8.2 SDOT!
// =========================================================================
TEXT ·dotIQ4_NLSDOTAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD nBlocks+16(FP), R2

	FMOVS $0.0, F0
	VMOVI $0x0F, V26.B16
	MOVD  $·kIQ4NLTable(SB), R10
	VLD1  (R10), [V31.B16]

loop:
	CBZ  R2, done
	PRFM 144(R0), PLDL1KEEP

	VLD1.P 2(R0), V20.H[0]     // dw
	VLD1.P 16(R0), [V4.B16]    // qs (16 bytes)

	VLD1.P 2(R1), V20.H[1]     // dx
	VLD1.P 32(R1), [V6.B16, V7.B16]

	VAND  V26.B16, V4.B16, V8.B16
	VUSHR $4, V4.B16, V9.B16
	VTBL  V8.B16, [V31.B16], V8.B16
	VTBL  V9.B16, [V31.B16], V9.B16

	VEOR V16.B16, V16.B16, V16.B16
	SDOT(16, 8, 6)
	SDOT(16, 9, 7)

	FCVTL_4S(20, 20)
	VADDV  V16.S4, V16
	SCVTF_4S(16, 16)
	VMOV   V20.S[1], V21.S[0]
	FMULS  F21, F20, F20
	FMADDS F20, F0, F16, F0

	SUB  $1, R2
	B    loop

done:
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func matVecIQ4_NLNR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 4-row shared-x IQ4_NL x Q8_0 VTBL+SDOT micro-kernel!
// =========================================================================
TEXT ·matVecIQ4_NLNR4SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V26.B16
	MOVD  $·kIQ4NLTable(SB), R10
	VLD1  (R10), [V31.B16]

loop:
	CBZ  R4, done
	PRFM 144(R0), PLDL1KEEP
	PRFM 144(R5), PLDL1KEEP
	PRFM 144(R6), PLDL1KEEP
	PRFM 144(R7), PLDL1KEEP

	VLD1.P 2(R2), V20.H[0]
	VLD1.P 32(R2), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	VLD1.P 2(R0), V21.H[0]
	VLD1.P 2(R5), V21.H[1]
	VLD1.P 2(R6), V21.H[2]
	VLD1.P 2(R7), V21.H[3]

	VLD1.P 16(R0), [V4.B16]
	VLD1.P 16(R5), [V5.B16]
	VLD1.P 16(R6), [V6.B16]
	VLD1.P 16(R7), [V7.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	// Row 0
	VAND  V26.B16, V4.B16, V8.B16
	VUSHR $4, V4.B16, V9.B16
	VTBL  V8.B16, [V31.B16], V8.B16
	VTBL  V9.B16, [V31.B16], V9.B16
	SDOT(16, 8, 24)
	SDOT(16, 9, 25)

	// Row 1
	VAND  V26.B16, V5.B16, V10.B16
	VUSHR $4, V5.B16, V11.B16
	VTBL  V10.B16, [V31.B16], V10.B16
	VTBL  V11.B16, [V31.B16], V11.B16
	SDOT(17, 10, 24)
	SDOT(17, 11, 25)

	// Row 2
	VAND  V26.B16, V6.B16, V12.B16
	VUSHR $4, V6.B16, V13.B16
	VTBL  V12.B16, [V31.B16], V12.B16
	VTBL  V13.B16, [V31.B16], V13.B16
	SDOT(18, 12, 24)
	SDOT(18, 13, 25)

	// Row 3
	VAND  V26.B16, V7.B16, V14.B16
	VUSHR $4, V7.B16, V15.B16
	VTBL  V14.B16, [V31.B16], V14.B16
	VTBL  V15.B16, [V31.B16], V15.B16
	SDOT(19, 14, 24)
	SDOT(19, 15, 25)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)

	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	SUB  $1, R4
	B    loop

done:
	VST1 [V0.S4], (R3)
	RET

// =========================================================================
// func dotIQ4_XSSDOTAsm(w *byte, x *byte, nBlocks int) float32
// Single-row IQ4_XS (136B/256) x 8x Q8_0 (272B/256) using hardware VTBL + SDOT!
// =========================================================================
TEXT ·dotIQ4_XSSDOTAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD nBlocks+16(FP), R2

	FMOVS $0.0, F0
	VMOVI $0x0F, V26.B16
	MOVD  $·kIQ4NLTable(SB), R10
	VLD1  (R10), [V31.B16]

blkLoop:
	CBZ  R2, done
	PRFM 272(R0), PLDL1KEEP

	VLD1.P  2(R0), V20.H[0]    // fp16 d
	FCVTL_4S(20, 20)           // F20 = d
	MOVHU.P 2(R0), R5          // uint16 scalesH
	MOVWU.P 4(R0), R6          // uint32 scalesL

	FMOVS $0.0, F1
	MOVD  $8, R7

subLoop:
	AND  $0x0F, R6, R8
	AND  $3, R5, R9
	ORR  R9<<4, R8, R8
	SUB  $32, R8, R8
	LSR  $4, R6
	LSR  $2, R5

	VLD1.P 16(R0), [V4.B16]
	VLD1.P 2(R1), V21.H[0]
	VLD1.P 32(R1), [V6.B16, V7.B16]

	VAND  V26.B16, V4.B16, V8.B16
	VUSHR $4, V4.B16, V9.B16
	VTBL  V8.B16, [V31.B16], V8.B16
	VTBL  V9.B16, [V31.B16], V9.B16

	VEOR V16.B16, V16.B16, V16.B16
	SDOT(16, 8, 6)
	SDOT(16, 9, 7)

	VADDV   V16.S4, V16
	SCVTF_4S(16, 16)
	FCVTL_4S(21, 21)
	SCVTFWS R8, F22
	FMULS   F22, F21, F21
	FMADDS  F21, F1, F16, F1

	SUB  $1, R7
	CBNZ R7, subLoop

	FMADDS F20, F0, F1, F0
	SUB    $1, R2
	B      blkLoop

done:
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func matVecIQ4_XSNR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 4-row shared-x IQ4_XS (136B/256) x 8x Q8_0 VTBL+SDOT micro-kernel!
// NOTE: Never uses R18 (Windows/ARM64 TEB).
// =========================================================================
TEXT ·matVecIQ4_XSNR4SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V26.B16
	MOVD  $·kIQ4NLTable(SB), R10
	VLD1  (R10), [V31.B16]

blkLoop:
	CBZ  R4, done
	PRFM 272(R0), PLDL1KEEP
	PRFM 272(R5), PLDL1KEEP
	PRFM 272(R6), PLDL1KEEP
	PRFM 272(R7), PLDL1KEEP

	// Load fp16 d + uint16 scalesH + uint32 scalesL for all 4 rows
	VLD1.P  2(R0), V21.H[0]
	MOVHU.P 2(R0), R8
	MOVWU.P 4(R0), R9

	VLD1.P  2(R5), V21.H[1]
	MOVHU.P 2(R5), R10
	MOVWU.P 4(R5), R11

	VLD1.P  2(R6), V21.H[2]
	MOVHU.P 2(R6), R12
	MOVWU.P 4(R6), R13

	VLD1.P  2(R7), V21.H[3]
	MOVHU.P 2(R7), R14
	MOVWU.P 4(R7), R15

	VEOR V1.B16, V1.B16, V1.B16
	MOVD $8, R1

subLoop:
	// Load shared Q8_0 activation sub-block ONCE for all 4 rows
	VLD1.P 2(R2), V20.H[0]
	VLD1.P 32(R2), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	// Unpack signed 6-bit sub-block scales (ls - 32) into V22.S[0..3]
	AND  $0x0F, R9, R16
	AND  $3, R8, R17
	ORR  R17<<4, R16, R16
	SUB  $32, R16, R16
	LSR  $4, R9
	LSR  $2, R8
	VMOV R16, V22.S[0]

	AND  $0x0F, R11, R16
	AND  $3, R10, R17
	ORR  R17<<4, R16, R16
	SUB  $32, R16, R16
	LSR  $4, R11
	LSR  $2, R10
	VMOV R16, V22.S[1]

	AND  $0x0F, R13, R16
	AND  $3, R12, R17
	ORR  R17<<4, R16, R16
	SUB  $32, R16, R16
	LSR  $4, R13
	LSR  $2, R12
	VMOV R16, V22.S[2]

	AND  $0x0F, R15, R16
	AND  $3, R14, R17
	ORR  R17<<4, R16, R16
	SUB  $32, R16, R16
	LSR  $4, R15
	LSR  $2, R14
	VMOV R16, V22.S[3]

	VLD1.P 16(R0), [V4.B16]
	VLD1.P 16(R5), [V5.B16]
	VLD1.P 16(R6), [V6.B16]
	VLD1.P 16(R7), [V7.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	// Row 0
	VAND  V26.B16, V4.B16, V8.B16
	VUSHR $4, V4.B16, V9.B16
	VTBL  V8.B16, [V31.B16], V8.B16
	VTBL  V9.B16, [V31.B16], V9.B16
	SDOT(16, 8, 24)
	SDOT(16, 9, 25)

	// Row 1
	VAND  V26.B16, V5.B16, V10.B16
	VUSHR $4, V5.B16, V11.B16
	VTBL  V10.B16, [V31.B16], V10.B16
	VTBL  V11.B16, [V31.B16], V11.B16
	SDOT(17, 10, 24)
	SDOT(17, 11, 25)

	// Row 2
	VAND  V26.B16, V6.B16, V12.B16
	VUSHR $4, V6.B16, V13.B16
	VTBL  V12.B16, [V31.B16], V12.B16
	VTBL  V13.B16, [V31.B16], V13.B16
	SDOT(18, 12, 24)
	SDOT(18, 13, 25)

	// Row 3
	VAND  V26.B16, V7.B16, V14.B16
	VUSHR $4, V7.B16, V15.B16
	VTBL  V14.B16, [V31.B16], V14.B16
	VTBL  V15.B16, [V31.B16], V15.B16
	SDOT(19, 14, 24)
	SDOT(19, 15, 25)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	SCVTF_4S(22, 22)
	VFMUL V20.S4, V22.S4, V22.S4
	VFMLA V22.S4, V16.S4, V1.S4

	SUB  $1, R1
	CBNZ R1, subLoop

	FCVTL_4S(21, 21)
	VFMLA V21.S4, V1.S4, V0.S4

	SUB  $1, R4
	B    blkLoop

done:
	VST1 [V0.S4], (R3)
	RET

// =========================================================================
// func dotQ5_1SDOTAsm(w *byte, x *byte, nBlocks int) float32
// Single-row Q5_1 (24B/32) x Q8_0 (34B/32) using VTBL+VCMTST + ARMv8.2 SDOT!
// =========================================================================
TEXT ·dotQ5_1SDOTAsm(SB), NOSPLIT, $0-28
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD nBlocks+16(FP), R2

	FMOVS $0.0, F0
	VMOVI $0x0F, V26.B16
	VMOVI $0x10, V27.B16
	VMOVI $0x01, V31.B16
	MOVD  $·q5TblLo(SB), R10
	VLD1  (R10), [V28.B16]
	MOVD  $·q5TblHi(SB), R10
	VLD1  (R10), [V29.B16]
	MOVD  $·q5BitMask(SB), R10
	VLD1  (R10), [V30.B16]

loop:
	CBZ  R2, done
	PRFM 192(R0), PLDL1KEEP

	VLD1.P 2(R0), V20.H[0]     // dw
	VLD1.P 2(R0), V20.H[1]     // mw
	VLD1.P 4(R0), V3.S[0]      // qh
	VLD1.P 16(R0), [V4.B16]    // qs

	VLD1.P 2(R1), V20.H[2]     // dx
	VLD1.P 32(R1), [V6.B16, V7.B16]

	// Unpack unsigned 5-bit q[0..15] and q[16..31] (range 0..31 -> positive int8!)
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V4.B16, V8.B16
	VORR   V14.B16, V8.B16, V8.B16

	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V4.B16, V9.B16
	VORR   V15.B16, V9.B16, V9.B16

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	SDOT(16, 8, 6)
	SDOT(16, 9, 7)
	SDOT(17, 31, 6)
	SDOT(17, 31, 7)

	FCVTL_4S(20, 20)           // V20.S = [dw, mw, dx, ?]
	VADDV  V16.S4, V16
	VADDV  V17.S4, V17
	SCVTF_4S(16, 16)           // F16 = dot(q, qx)
	SCVTF_4S(17, 17)           // F17 = sum(qx)
	VMOV   V20.S[1], V21.S[0]  // F21 = mw
	VMOV   V20.S[2], V22.S[0]  // F22 = dx
	FMULS  F22, F20, F20       // dw * dx
	FMULS  F22, F21, F21       // mw * dx
	FMADDS F20, F0, F16, F0
	FMADDS F21, F0, F17, F0

	SUB  $1, R2
	B    loop

done:
	FMOVS F0, ret+24(FP)
	RET

// =========================================================================
// func matVecQ5_1NR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 4-row shared-x Q5_1 x Q8_0 VTBL+SDOT micro-kernel! Computes sum(qx) ONCE for all 4 rows!
// =========================================================================
TEXT ·matVecQ5_1NR4SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V26.B16
	VMOVI $0x10, V27.B16
	VMOVI $0x01, V31.B16
	MOVD  $·q5TblLo(SB), R10
	VLD1  (R10), [V28.B16]
	MOVD  $·q5TblHi(SB), R10
	VLD1  (R10), [V29.B16]
	MOVD  $·q5BitMask(SB), R10
	VLD1  (R10), [V30.B16]

loop:
	CBZ  R4, done
	PRFM 192(R0), PLDL1KEEP
	PRFM 192(R5), PLDL1KEEP
	PRFM 192(R6), PLDL1KEEP
	PRFM 192(R7), PLDL1KEEP

	// Load shared x block ONCE and compute dx*sum(qx) ONCE across all 4 rows!
	VLD1.P 2(R2), V20.H[0]
	VLD1.P 32(R2), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	VEOR V23.B16, V23.B16, V23.B16
	SDOT(23, 31, 24)
	SDOT(23, 31, 25)
	VADDV V23.S4, V23
	SCVTF_4S(23, 23)
	VDUP  V23.S[0], V23.S4
	VFMUL V20.S4, V23.S4, V23.S4   // V23.S4 = dx * sum(qx)

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	// Row 0
	VLD1.P 2(R0), V21.H[0]
	VLD1.P 2(R0), V22.H[0]
	VLD1.P 4(R0), V3.S[0]
	VLD1.P 16(R0), [V4.B16]
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V4.B16, V8.B16
	VORR   V14.B16, V8.B16, V8.B16
	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V4.B16, V9.B16
	VORR   V15.B16, V9.B16, V9.B16
	SDOT(16, 8, 24)
	SDOT(16, 9, 25)

	// Row 1
	VLD1.P 2(R5), V21.H[1]
	VLD1.P 2(R5), V22.H[1]
	VLD1.P 4(R5), V3.S[0]
	VLD1.P 16(R5), [V5.B16]
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V5.B16, V10.B16
	VORR   V14.B16, V10.B16, V10.B16
	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V5.B16, V11.B16
	VORR   V15.B16, V11.B16, V11.B16
	SDOT(17, 10, 24)
	SDOT(17, 11, 25)

	// Row 2
	VLD1.P 2(R6), V21.H[2]
	VLD1.P 2(R6), V22.H[2]
	VLD1.P 4(R6), V3.S[0]
	VLD1.P 16(R6), [V6.B16]
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V6.B16, V12.B16
	VORR   V14.B16, V12.B16, V12.B16
	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V6.B16, V13.B16
	VORR   V15.B16, V13.B16, V13.B16
	SDOT(18, 12, 24)
	SDOT(18, 13, 25)

	// Row 3
	VLD1.P 2(R7), V21.H[3]
	VLD1.P 2(R7), V22.H[3]
	VLD1.P 4(R7), V3.S[0]
	VLD1.P 16(R7), [V7.B16]
	VTBL   V28.B16, [V3.B16], V14.B16
	VCMTST V30.B16, V14.B16, V14.B16
	VAND   V27.B16, V14.B16, V14.B16
	VAND   V26.B16, V7.B16, V8.B16
	VORR   V14.B16, V8.B16, V8.B16
	VTBL   V29.B16, [V3.B16], V15.B16
	VCMTST V30.B16, V15.B16, V15.B16
	VAND   V27.B16, V15.B16, V15.B16
	VUSHR  $4, V7.B16, V9.B16
	VORR   V15.B16, V9.B16, V9.B16
	SDOT(19, 8, 24)
	SDOT(19, 9, 25)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)

	FCVTL_4S(21, 21)
	FCVTL_4S(22, 22)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4
	VFMLA V22.S4, V23.S4, V0.S4

	SUB  $1, R4
	B    loop

done:
	VST1 [V0.S4], (R3)
	RET

// =========================================================================
// func matVecQ4_KNR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 4-row shared-x Q4_K (144B/256) x Q8_K (292B/256) branchless NEON + SDOT micro-kernel!
// - Loads Q8_K dx, bsums, and qx[0..255] ONCE across all 4 rows (4x less activation traffic!)
// - Branchless 3-word scale/min unpack + NEON VADDP/SMULL/SMLAL2 for all 32 min terms!
// - Zero VADDV/VMOV scalar stalls inside chunk loop; all 4 rows stay in NEON!
// NOTE: Never uses R18 (Windows/ARM64 TEB).
// =========================================================================
TEXT ·matVecQ4_KNR4SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V28.B16

	// Bitmasks for branchless Q4_K 12-byte scale/min unpacking
	MOVD $0x3F3F3F3F, R20
	MOVD $0x0F0F0F0F, R21
	MOVD $0x30303030, R22

blkLoop:
	CBZ  R4, done
	PRFM 288(R0), PLDL1KEEP
	PRFM 288(R5), PLDL1KEEP
	PRFM 288(R6), PLDL1KEEP
	PRFM 288(R7), PLDL1KEEP

	// Load shared Q8_K dx -> V20.S4, and pairwise-sum 16 int16 bsums -> V22.H8 ONCE!
	FMOVS.P 4(R2), F20
	VDUP V20.S[0], V20.S4
	ADD  $256, R2, R12
	VLD1 (R12), [V22.H8, V23.H8]
	VADDP V23.H8, V22.H8, V22.H8   // V22.H8 = [bsums[0]+bsums[1], ..., bsums[14]+bsums[15]]

	// --- Row 0 header: fp16 dw, dmin + 12B scales -> R8 = sc[0..7], V16 = sumMin0 ---
	VLD1.P  2(R0), V21.H[0]        // dw[0]
	VLD1.P  2(R0), V1.H[0]         // dmin[0]
	MOVWU.P 4(R0), R13             // u0
	MOVWU.P 4(R0), R14             // u1
	MOVWU.P 4(R0), R15             // u2
	AND  R20, R13, R8              // scLo = u0 & 0x3F3F3F3F
	AND  R21, R15, R16
	AND  R13>>2, R22, R17
	ORR  R17, R16, R16             // scHi
	ORR  R16<<32, R8, R8           // R8 = sc[0..7]
	AND  R20, R14, R19             // mLo
	AND  R15>>4, R21, R16
	AND  R14>>2, R22, R17
	ORR  R17, R16, R16             // mHi
	ORR  R16<<32, R19, R19         // R19 = m[0..7]
	VMOV R19, V3.D[0]
	SXTL_8H(3, 3)
	SMULL_4S(16, 3, 22)
	SMLAL2_4S(16, 3, 22)

	// --- Row 1 header -> R9 = sc[0..7], V17 = sumMin1 ---
	VLD1.P  2(R5), V21.H[1]
	VLD1.P  2(R5), V1.H[1]
	MOVWU.P 4(R5), R13
	MOVWU.P 4(R5), R14
	MOVWU.P 4(R5), R15
	AND  R20, R13, R9
	AND  R21, R15, R16
	AND  R13>>2, R22, R17
	ORR  R17, R16, R16
	ORR  R16<<32, R9, R9
	AND  R20, R14, R19
	AND  R15>>4, R21, R16
	AND  R14>>2, R22, R17
	ORR  R17, R16, R16
	ORR  R16<<32, R19, R19
	VMOV R19, V3.D[0]
	SXTL_8H(3, 3)
	SMULL_4S(17, 3, 22)
	SMLAL2_4S(17, 3, 22)

	// --- Row 2 header -> R10 = sc[0..7], V18 = sumMin2 ---
	VLD1.P  2(R6), V21.H[2]
	VLD1.P  2(R6), V1.H[2]
	MOVWU.P 4(R6), R13
	MOVWU.P 4(R6), R14
	MOVWU.P 4(R6), R15
	AND  R20, R13, R10
	AND  R21, R15, R16
	AND  R13>>2, R22, R17
	ORR  R17, R16, R16
	ORR  R16<<32, R10, R10
	AND  R20, R14, R19
	AND  R15>>4, R21, R16
	AND  R14>>2, R22, R17
	ORR  R17, R16, R16
	ORR  R16<<32, R19, R19
	VMOV R19, V3.D[0]
	SXTL_8H(3, 3)
	SMULL_4S(18, 3, 22)
	SMLAL2_4S(18, 3, 22)

	// --- Row 3 header -> R11 = sc[0..7], V19 = sumMin3 ---
	VLD1.P  2(R7), V21.H[3]
	VLD1.P  2(R7), V1.H[3]
	MOVWU.P 4(R7), R13
	MOVWU.P 4(R7), R14
	MOVWU.P 4(R7), R15
	AND  R20, R13, R11
	AND  R21, R15, R16
	AND  R13>>2, R22, R17
	ORR  R17, R16, R16
	ORR  R16<<32, R11, R11
	AND  R20, R14, R19
	AND  R15>>4, R21, R16
	AND  R14>>2, R22, R17
	ORR  R17, R16, R16
	ORR  R16<<32, R19, R19
	VMOV R19, V3.D[0]
	SXTL_8H(3, 3)
	SMULL_4S(19, 3, 22)
	SMLAL2_4S(19, 3, 22)

	// Fold all 4 min terms into V0.S4: out -= (dx * dmin) * sumMin
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	FCVTL_4S(1, 1)
	VFMUL V20.S4, V1.S4, V1.S4
	VFMLS V1.S4, V16.S4, V0.S4

	// Zero int32 sumSc[0..3] in V2.S4; run 4 chunks x 64 elems
	VEOR V2.B16, V2.B16, V2.B16
	MOVD $4, R1

chunkLoop:
	// Load 64B of Q8_K qx ONCE across all 4 rows
	VLD1.P 64(R2), [V24.B16, V25.B16, V26.B16, V27.B16]

	// Extract sc_even -> V22.S[0..3], sc_odd -> V23.S[0..3]
	AND  $0xFF, R8, R13
	VMOV R13, V22.S[0]
	UBFX $8, R8, $8, R14
	VMOV R14, V23.S[0]
	LSR  $16, R8

	AND  $0xFF, R9, R13
	VMOV R13, V22.S[1]
	UBFX $8, R9, $8, R14
	VMOV R14, V23.S[1]
	LSR  $16, R9

	AND  $0xFF, R10, R13
	VMOV R13, V22.S[2]
	UBFX $8, R10, $8, R14
	VMOV R14, V23.S[2]
	LSR  $16, R10

	AND  $0xFF, R11, R13
	VMOV R13, V22.S[3]
	UBFX $8, R11, $8, R14
	VMOV R14, V23.S[3]
	LSR  $16, R11

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

	// Row 0: 32B qs -> 32 low nibbles (V6,V7) + 32 high nibbles (V8,V9)
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VAND  V28.B16, V4.B16, V6.B16
	VAND  V28.B16, V5.B16, V7.B16
	VUSHR $4, V4.B16, V8.B16
	VUSHR $4, V5.B16, V9.B16
	SDOT(16, 6, 24)
	SDOT(16, 7, 25)
	SDOT(12, 8, 26)
	SDOT(12, 9, 27)

	// Row 1
	VLD1.P 32(R5), [V4.B16, V5.B16]
	VAND  V28.B16, V4.B16, V6.B16
	VAND  V28.B16, V5.B16, V7.B16
	VUSHR $4, V4.B16, V8.B16
	VUSHR $4, V5.B16, V9.B16
	SDOT(17, 6, 24)
	SDOT(17, 7, 25)
	SDOT(13, 8, 26)
	SDOT(13, 9, 27)

	// Row 2
	VLD1.P 32(R6), [V4.B16, V5.B16]
	VAND  V28.B16, V4.B16, V6.B16
	VAND  V28.B16, V5.B16, V7.B16
	VUSHR $4, V4.B16, V8.B16
	VUSHR $4, V5.B16, V9.B16
	SDOT(18, 6, 24)
	SDOT(18, 7, 25)
	SDOT(14, 8, 26)
	SDOT(14, 9, 27)

	// Row 3
	VLD1.P 32(R7), [V4.B16, V5.B16]
	VAND  V28.B16, V4.B16, V6.B16
	VAND  V28.B16, V5.B16, V7.B16
	VUSHR $4, V4.B16, V8.B16
	VUSHR $4, V5.B16, V9.B16
	SDOT(19, 6, 24)
	SDOT(19, 7, 25)
	SDOT(15, 8, 26)
	SDOT(15, 9, 27)

	// Reduce 4x low-nibble sums & 4x high-nibble sums, multiply-add into V2.S4
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	MLA_4S(2, 16, 22)

	VADDP V13.S4, V12.S4, V12.S4
	VADDP V15.S4, V14.S4, V14.S4
	VADDP V14.S4, V12.S4, V12.S4
	MLA_4S(2, 12, 23)

	SUB  $1, R1
	CBNZ R1, chunkLoop

	// Fold sumSc into V0.S4: out += (dx * dw) * sumSc
	SCVTF_4S(2, 2)
	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V2.S4, V0.S4

	// Advance R2 past bsums[0..31] to next Q8_K block (R0,R5,R6,R7 already +144B!)
	ADD  $32, R2
	SUB  $1, R4
	B    blkLoop

done:
	VST1 [V0.S4], (R3)
	RET

// =========================================================================
// func matVecQ6_KNR4SDOTAsm(wBase *byte, wStride uintptr, x *byte, out *float32, nBlocks int)
// 4-row shared-x Q6_K (210B/256) x Q8_K (292B/256) NEON + SDOT micro-kernel!
// Loads Q8_K qx ONCE across all 4 rows and accumulates all 4 rows in NEON (0 VADDV stalls!).
// NOTE: Never uses R18 (Windows/ARM64 TEB).
// =========================================================================
TEXT ·matVecQ6_KNR4SDOTAsm(SB), NOSPLIT, $0-40
	MOVD wBase+0(FP), R0
	MOVD wStride+8(FP), R1
	MOVD x+16(FP), R2
	MOVD out+24(FP), R3
	MOVD nBlocks+32(FP), R4

	ADD  R1, R0, R5
	ADD  R1, R5, R6
	ADD  R1, R6, R7

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V28.B16
	VMOVI $0x03, V29.B16
	VMOVI $32, V30.B16

blkLoop:
	CBZ  R4, done
	PRFM 416(R0), PLDL1KEEP
	PRFM 416(R5), PLDL1KEEP
	PRFM 416(R6), PLDL1KEEP
	PRFM 416(R7), PLDL1KEEP

	// Load fp16 dw[0..3] at offset +208 of each Q6_K super-block
	ADD  $208, R0, R13
	VLD1 (R13), V21.H[0]
	ADD  $208, R5, R13
	VLD1 (R13), V21.H[1]
	ADD  $208, R6, R13
	VLD1 (R13), V21.H[2]
	ADD  $208, R7, R13
	VLD1 (R13), V21.H[3]

	// Load shared Q8_K dx -> V20.S4; R12 = qx cursor
	FMOVS.P 4(R2), F20
	VDUP V20.S[0], V20.S4
	MOVD R2, R12

	// Zero 4x int32x4 super-block accumulators (V1, V2, V3, V23)
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V23.B16, V23.B16, V23.B16

	MOVD $0, R9                // ql offset
	MOVD $128, R10             // qh offset
	MOVD $192, R11             // sc offset
	MOVD $2, R1                // 2 halves

halfLoop:
	MOVD $2, R8                // 2 passes per half

passLoop:
	// Load shared 4x 16B qx vectors ONCE for all 4 rows
	VLD1 (R12), [V24.B16]
	ADD  $32, R12, R13
	VLD1 (R13), [V25.B16]
	ADD  $64, R12, R13
	VLD1 (R13), [V26.B16]
	ADD  $96, R12, R13
	VLD1 (R13), [V27.B16]

	// --- Row 0 ---
	ADD  R9, R0, R13
	VLD1 (R13), [V4.B16]
	ADD  $32, R13, R14
	VLD1 (R14), [V5.B16]
	ADD  R10, R0, R13
	VLD1 (R13), [V6.B16]

	VAND  V28.B16, V4.B16, V10.B16
	VAND  V29.B16, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V10.B16, V10.B16
	VSUB  V30.B16, V10.B16, V10.B16

	VAND  V28.B16, V5.B16, V11.B16
	VUSHR $2, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V11.B16, V11.B16
	VSUB  V30.B16, V11.B16, V11.B16

	VUSHR $4, V4.B16, V12.B16
	VUSHR $4, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V12.B16, V12.B16
	VSUB  V30.B16, V12.B16, V12.B16

	VUSHR $4, V5.B16, V13.B16
	VUSHR $6, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V13.B16, V13.B16
	VSUB  V30.B16, V13.B16, V13.B16

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	SDOT(16, 10, 24)
	SDOT(17, 11, 25)
	SDOT(18, 12, 26)
	SDOT(19, 13, 27)
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	ADD   R11, R0, R13
	MOVB  0(R13), R14
	MOVB  2(R13), R15
	MOVB  4(R13), R16
	MOVB  6(R13), R17
	VMOV  R14, V22.S[0]
	VMOV  R15, V22.S[1]
	VMOV  R16, V22.S[2]
	VMOV  R17, V22.S[3]
	MLA_4S(1, 16, 22)

	// --- Row 1 ---
	ADD  R9, R5, R13
	VLD1 (R13), [V4.B16]
	ADD  $32, R13, R14
	VLD1 (R14), [V5.B16]
	ADD  R10, R5, R13
	VLD1 (R13), [V6.B16]

	VAND  V28.B16, V4.B16, V10.B16
	VAND  V29.B16, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V10.B16, V10.B16
	VSUB  V30.B16, V10.B16, V10.B16

	VAND  V28.B16, V5.B16, V11.B16
	VUSHR $2, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V11.B16, V11.B16
	VSUB  V30.B16, V11.B16, V11.B16

	VUSHR $4, V4.B16, V12.B16
	VUSHR $4, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V12.B16, V12.B16
	VSUB  V30.B16, V12.B16, V12.B16

	VUSHR $4, V5.B16, V13.B16
	VUSHR $6, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V13.B16, V13.B16
	VSUB  V30.B16, V13.B16, V13.B16

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	SDOT(16, 10, 24)
	SDOT(17, 11, 25)
	SDOT(18, 12, 26)
	SDOT(19, 13, 27)
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	ADD   R11, R5, R13
	MOVB  0(R13), R14
	MOVB  2(R13), R15
	MOVB  4(R13), R16
	MOVB  6(R13), R17
	VMOV  R14, V22.S[0]
	VMOV  R15, V22.S[1]
	VMOV  R16, V22.S[2]
	VMOV  R17, V22.S[3]
	MLA_4S(2, 16, 22)

	// --- Row 2 ---
	ADD  R9, R6, R13
	VLD1 (R13), [V4.B16]
	ADD  $32, R13, R14
	VLD1 (R14), [V5.B16]
	ADD  R10, R6, R13
	VLD1 (R13), [V6.B16]

	VAND  V28.B16, V4.B16, V10.B16
	VAND  V29.B16, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V10.B16, V10.B16
	VSUB  V30.B16, V10.B16, V10.B16

	VAND  V28.B16, V5.B16, V11.B16
	VUSHR $2, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V11.B16, V11.B16
	VSUB  V30.B16, V11.B16, V11.B16

	VUSHR $4, V4.B16, V12.B16
	VUSHR $4, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V12.B16, V12.B16
	VSUB  V30.B16, V12.B16, V12.B16

	VUSHR $4, V5.B16, V13.B16
	VUSHR $6, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V13.B16, V13.B16
	VSUB  V30.B16, V13.B16, V13.B16

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	SDOT(16, 10, 24)
	SDOT(17, 11, 25)
	SDOT(18, 12, 26)
	SDOT(19, 13, 27)
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	ADD   R11, R6, R13
	MOVB  0(R13), R14
	MOVB  2(R13), R15
	MOVB  4(R13), R16
	MOVB  6(R13), R17
	VMOV  R14, V22.S[0]
	VMOV  R15, V22.S[1]
	VMOV  R16, V22.S[2]
	VMOV  R17, V22.S[3]
	MLA_4S(3, 16, 22)

	// --- Row 3 ---
	ADD  R9, R7, R13
	VLD1 (R13), [V4.B16]
	ADD  $32, R13, R14
	VLD1 (R14), [V5.B16]
	ADD  R10, R7, R13
	VLD1 (R13), [V6.B16]

	VAND  V28.B16, V4.B16, V10.B16
	VAND  V29.B16, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V10.B16, V10.B16
	VSUB  V30.B16, V10.B16, V10.B16

	VAND  V28.B16, V5.B16, V11.B16
	VUSHR $2, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V11.B16, V11.B16
	VSUB  V30.B16, V11.B16, V11.B16

	VUSHR $4, V4.B16, V12.B16
	VUSHR $4, V6.B16, V14.B16
	VAND  V29.B16, V14.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V12.B16, V12.B16
	VSUB  V30.B16, V12.B16, V12.B16

	VUSHR $4, V5.B16, V13.B16
	VUSHR $6, V6.B16, V14.B16
	VSHL  $4, V14.B16, V14.B16
	VORR  V14.B16, V13.B16, V13.B16
	VSUB  V30.B16, V13.B16, V13.B16

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	SDOT(16, 10, 24)
	SDOT(17, 11, 25)
	SDOT(18, 12, 26)
	SDOT(19, 13, 27)
	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	ADD   R11, R7, R13
	MOVB  0(R13), R14
	MOVB  2(R13), R15
	MOVB  4(R13), R16
	MOVB  6(R13), R17
	VMOV  R14, V22.S[0]
	VMOV  R15, V22.S[1]
	VMOV  R16, V22.S[2]
	VMOV  R17, V22.S[3]
	MLA_4S(23, 16, 22)

	// Advance pass offsets
	ADD  $16, R9
	ADD  $16, R10
	ADD  $1, R11
	ADD  $16, R12
	SUB  $1, R8
	CBNZ R8, passLoop

	// End of half adjustments
	ADD  $32, R9
	ADD  $6, R11
	ADD  $96, R12
	SUB  $1, R1
	CBNZ R1, halfLoop

	// Reduce [V1, V2, V3, V23] -> V1.S4 = [sum0, sum1, sum2, sum3]
	VADDP V2.S4, V1.S4, V1.S4
	VADDP V23.S4, V3.S4, V3.S4
	VADDP V3.S4, V1.S4, V1.S4
	SCVTF_4S(1, 1)

	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V1.S4, V0.S4

	ADD  $210, R0
	ADD  $210, R5
	ADD  $210, R6
	ADD  $210, R7
	ADD  $288, R2
	SUB  $1, R4
	B    blkLoop

done:
	VST1 [V0.S4], (R3)
	RET


// =========================================================================
// KleidiAI-Style Single-Stream Sequential NR=4 Interleaved (I4) ARM64 Kernels!
// ALL 4 weight rows are read from ONE single sequential pointer (R0) in cache-line order,
// eliminating 3 of 4 DRAM prefetcher streams, eliminating strided loads, and using
// pre-unpacked scales/mins with ZERO GPR bit-unpacking and ZERO GPR->NEON VMOV stalls!
// NOTE: Never uses R18 (Windows TEB) or R27..R30 (Go assembler/g/FP/LR).
// =========================================================================

// func matVecQ8_0_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)
TEXT ·matVecQ8_0_I4SDOTAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD out+16(FP), R2
	MOVD nBlocks+24(FP), R3

	VEOR V0.B16, V0.B16, V0.B16

loop:
	CBZ  R3, done
	PRFM 544(R0), PLDL1KEEP

	VLD1.P 2(R1), V20.H[0]
	VLD1.P 32(R1), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	// Single sequential stream: 8B d0..3 + 128B qs0..3 in 3 loads!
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

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)

	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	SUB  $1, R3
	B    loop

done:
	VST1 [V0.S4], (R2)
	RET

// func matVecIQ4_NL_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)
TEXT ·matVecIQ4_NL_I4SDOTAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD out+16(FP), R2
	MOVD nBlocks+24(FP), R3

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V26.B16
	MOVD  $·kIQ4NLTable(SB), R10
	VLD1  (R10), [V31.B16]

loop:
	CBZ  R3, done
	PRFM 288(R0), PLDL1KEEP

	VLD1.P 2(R1), V20.H[0]
	VLD1.P 32(R1), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	// Single sequential stream: 8B d0..3 + 64B qs0..3 in JUST 2 LOADS!
	FMOVD.P 8(R0), F21
	VLD1.P  64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	VAND  V26.B16, V4.B16, V8.B16
	VUSHR $4, V4.B16, V9.B16
	VTBL  V8.B16, [V31.B16], V8.B16
	VTBL  V9.B16, [V31.B16], V9.B16
	SDOT(16, 8, 24)
	SDOT(16, 9, 25)

	VAND  V26.B16, V5.B16, V10.B16
	VUSHR $4, V5.B16, V11.B16
	VTBL  V10.B16, [V31.B16], V10.B16
	VTBL  V11.B16, [V31.B16], V11.B16
	SDOT(17, 10, 24)
	SDOT(17, 11, 25)

	VAND  V26.B16, V6.B16, V12.B16
	VUSHR $4, V6.B16, V13.B16
	VTBL  V12.B16, [V31.B16], V12.B16
	VTBL  V13.B16, [V31.B16], V13.B16
	SDOT(18, 12, 24)
	SDOT(18, 13, 25)

	VAND  V26.B16, V7.B16, V14.B16
	VUSHR $4, V7.B16, V15.B16
	VTBL  V14.B16, [V31.B16], V14.B16
	VTBL  V15.B16, [V31.B16], V15.B16
	SDOT(19, 14, 24)
	SDOT(19, 15, 25)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)

	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V16.S4, V0.S4

	SUB  $1, R3
	B    loop

done:
	VST1 [V0.S4], (R2)
	RET

// func matVecIQ4_XS_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)
TEXT ·matVecIQ4_XS_I4SDOTAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD out+16(FP), R2
	MOVD nBlocks+24(FP), R3

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V26.B16
	MOVD  $·kIQ4NLTable(SB), R10
	VLD1  (R10), [V31.B16]

blkLoop:
	CBZ  R3, done
	PRFM 552(R0), PLDL1KEEP

	VLD1.P 8(R0), V21.D[0]
	VEOR   V1.B16, V1.B16, V1.B16
	MOVD   $8, R4

subLoop:
	VLD1.P 2(R1), V20.H[0]
	VLD1.P 32(R1), [V24.B16, V25.B16]
	FCVTL_4S(20, 20)
	VDUP V20.S[0], V20.S4

	// Single sequential stream: 4B signed int8 scales + 64B qs0..3 (0 GPRs, 0 VMOV!)
	FMOVS.P 4(R0), F22
	SXTL_8H(22, 22)
	SXTL_4S(22, 22)
	VLD1.P  64(R0), [V4.B16, V5.B16, V6.B16, V7.B16]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

	VAND  V26.B16, V4.B16, V8.B16
	VUSHR $4, V4.B16, V9.B16
	VTBL  V8.B16, [V31.B16], V8.B16
	VTBL  V9.B16, [V31.B16], V9.B16
	SDOT(16, 8, 24)
	SDOT(16, 9, 25)

	VAND  V26.B16, V5.B16, V10.B16
	VUSHR $4, V5.B16, V11.B16
	VTBL  V10.B16, [V31.B16], V10.B16
	VTBL  V11.B16, [V31.B16], V11.B16
	SDOT(17, 10, 24)
	SDOT(17, 11, 25)

	VAND  V26.B16, V6.B16, V12.B16
	VUSHR $4, V6.B16, V13.B16
	VTBL  V12.B16, [V31.B16], V12.B16
	VTBL  V13.B16, [V31.B16], V13.B16
	SDOT(18, 12, 24)
	SDOT(18, 13, 25)

	VAND  V26.B16, V7.B16, V14.B16
	VUSHR $4, V7.B16, V15.B16
	VTBL  V14.B16, [V31.B16], V14.B16
	VTBL  V15.B16, [V31.B16], V15.B16
	SDOT(19, 14, 24)
	SDOT(19, 15, 25)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	SCVTF_4S(22, 22)
	VFMUL V20.S4, V22.S4, V22.S4
	VFMLA V22.S4, V16.S4, V1.S4

	SUB  $1, R4
	CBNZ R4, subLoop

	FCVTL_4S(21, 21)
	VFMLA V21.S4, V1.S4, V0.S4

	SUB  $1, R3
	B    blkLoop

done:
	VST1 [V0.S4], (R2)
	RET

// func matVecQ4_K_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)
// 100% NEON sequential Q4_K_I4 (624B/4 rows x 256 elems) x Q8_K: ZERO GPR unpacking, ZERO VMOV!
TEXT ·matVecQ4_K_I4SDOTAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD out+16(FP), R2
	MOVD nBlocks+24(FP), R3

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V28.B16

blkLoop:
	CBZ  R3, done
	PRFM 624(R0), PLDL1KEEP

	FMOVS.P 4(R1), F20
	VDUP  V20.S[0], V20.S4
	ADD   $256, R1, R5
	VLD1  (R5), [V22.H8, V23.H8]
	VADDP V23.H8, V22.H8, V22.H8

	// Single sequential header load: dw0..3 (8B), dmin0..3 (8B), m0..3[0..7] (32B)!
	VLD1.P 8(R0), V21.D[0]
	VLD1.P 8(R0), V1.D[0]
	VLD1.P 32(R0), [V4.B16, V5.B16]
	SXTL_8H(6, 4)
	SXTL2_8H(7, 4)
	SXTL_8H(8, 5)
	SXTL2_8H(9, 5)
	SMULL_4S(16, 6, 22)
	SMLAL2_4S(16, 6, 22)
	SMULL_4S(17, 7, 22)
	SMLAL2_4S(17, 7, 22)
	SMULL_4S(18, 8, 22)
	SMLAL2_4S(18, 8, 22)
	SMULL_4S(19, 9, 22)
	SMLAL2_4S(19, 9, 22)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	SCVTF_4S(16, 16)
	FCVTL_4S(1, 1)
	VFMUL V20.S4, V1.S4, V1.S4
	VFMLS V1.S4, V16.S4, V0.S4

	VEOR V2.B16, V2.B16, V2.B16
	MOVD $4, R4

chunkLoop:
	VLD1.P 64(R1), [V24.B16, V25.B16, V26.B16, V27.B16]

	// Load pre-unpacked sc_even[0..3] & sc_odd[0..3] in 1 load (skip 8B transposed m)
	FMOVD.P 8(R0), F22
	ADD     $8, R0
	SXTL_8H(22, 22)
	SXTL2_4S(23, 22)           // sc_odd[0..3]
	SXTL_4S(22, 22)            // sc_even[0..3]

	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

	// Row 0
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VAND  V28.B16, V4.B16, V6.B16
	VAND  V28.B16, V5.B16, V7.B16
	VUSHR $4, V4.B16, V8.B16
	VUSHR $4, V5.B16, V9.B16
	SDOT(16, 6, 24)
	SDOT(16, 7, 25)
	SDOT(12, 8, 26)
	SDOT(12, 9, 27)

	// Row 1
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VAND  V28.B16, V4.B16, V6.B16
	VAND  V28.B16, V5.B16, V7.B16
	VUSHR $4, V4.B16, V8.B16
	VUSHR $4, V5.B16, V9.B16
	SDOT(17, 6, 24)
	SDOT(17, 7, 25)
	SDOT(13, 8, 26)
	SDOT(13, 9, 27)

	// Row 2
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VAND  V28.B16, V4.B16, V6.B16
	VAND  V28.B16, V5.B16, V7.B16
	VUSHR $4, V4.B16, V8.B16
	VUSHR $4, V5.B16, V9.B16
	SDOT(18, 6, 24)
	SDOT(18, 7, 25)
	SDOT(14, 8, 26)
	SDOT(14, 9, 27)

	// Row 3
	VLD1.P 32(R0), [V4.B16, V5.B16]
	VAND  V28.B16, V4.B16, V6.B16
	VAND  V28.B16, V5.B16, V7.B16
	VUSHR $4, V4.B16, V8.B16
	VUSHR $4, V5.B16, V9.B16
	SDOT(19, 6, 24)
	SDOT(19, 7, 25)
	SDOT(15, 8, 26)
	SDOT(15, 9, 27)

	VADDP V17.S4, V16.S4, V16.S4
	VADDP V19.S4, V18.S4, V18.S4
	VADDP V18.S4, V16.S4, V16.S4
	MLA_4S(2, 16, 22)

	VADDP V13.S4, V12.S4, V12.S4
	VADDP V15.S4, V14.S4, V14.S4
	VADDP V14.S4, V12.S4, V12.S4
	MLA_4S(2, 12, 23)

	SUB  $1, R4
	CBNZ R4, chunkLoop

	SCVTF_4S(2, 2)
	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V2.S4, V0.S4

	ADD  $32, R1
	SUB  $1, R3
	B    blkLoop

done:
	VST1 [V0.S4], (R2)
	RET

// Helper macro for 1 sequential row of Q6_K_I4 decode (52B: 32B ql + 16B qh + 4B sc)
#define Q6K_I4_SDOT_ROW(accReg) \
	VLD1.P  32(R0), [V4.B16, V5.B16]; \
	VLD1.P  16(R0), [V6.B16]; \
	FMOVS.P 4(R0), F22; \
	SXTL_8H(22, 22); \
	SXTL_4S(22, 22); \
	VAND  V28.B16, V4.B16, V10.B16; \
	VAND  V29.B16, V6.B16, V14.B16; \
	VSHL  $4, V14.B16, V14.B16; \
	VORR  V14.B16, V10.B16, V10.B16; \
	VSUB  V30.B16, V10.B16, V10.B16; \
	VAND  V28.B16, V5.B16, V11.B16; \
	VUSHR $2, V6.B16, V14.B16; \
	VAND  V29.B16, V14.B16, V14.B16; \
	VSHL  $4, V14.B16, V14.B16; \
	VORR  V14.B16, V11.B16, V11.B16; \
	VSUB  V30.B16, V11.B16, V11.B16; \
	VUSHR $4, V4.B16, V12.B16; \
	VUSHR $4, V6.B16, V14.B16; \
	VAND  V29.B16, V14.B16, V14.B16; \
	VSHL  $4, V14.B16, V14.B16; \
	VORR  V14.B16, V12.B16, V12.B16; \
	VSUB  V30.B16, V12.B16, V12.B16; \
	VUSHR $4, V5.B16, V13.B16; \
	VUSHR $6, V6.B16, V14.B16; \
	VSHL  $4, V14.B16, V14.B16; \
	VORR  V14.B16, V13.B16, V13.B16; \
	VSUB  V30.B16, V13.B16, V13.B16; \
	VEOR  V16.B16, V16.B16, V16.B16; \
	VEOR  V17.B16, V17.B16, V17.B16; \
	VEOR  V18.B16, V18.B16, V18.B16; \
	VEOR  V19.B16, V19.B16, V19.B16; \
	SDOT(16, 10, 24); \
	SDOT(17, 11, 25); \
	SDOT(18, 12, 26); \
	SDOT(19, 13, 27); \
	VADDP V17.S4, V16.S4, V16.S4; \
	VADDP V19.S4, V18.S4, V18.S4; \
	VADDP V18.S4, V16.S4, V16.S4; \
	MLA_4S(accReg, 16, 22)

// func matVecQ6_K_I4SDOTAsm(w *byte, x *byte, out *float32, nBlocks int)
// 100% NEON sequential pass-order Q6_K_I4 (840B/4 rows x 256 elems) x Q8_K: 0% RAM overhead, 0 VMOV!
TEXT ·matVecQ6_K_I4SDOTAsm(SB), NOSPLIT, $0-32
	MOVD w+0(FP), R0
	MOVD x+8(FP), R1
	MOVD out+16(FP), R2
	MOVD nBlocks+24(FP), R3

	VEOR  V0.B16, V0.B16, V0.B16
	VMOVI $0x0F, V28.B16
	VMOVI $0x03, V29.B16
	VMOVI $32, V30.B16

blkLoop:
	CBZ  R3, done
	PRFM 840(R0), PLDL1KEEP

	VLD1.P  8(R0), V21.D[0]
	FMOVS.P 4(R1), F20
	VDUP    V20.S[0], V20.S4
	MOVD    R1, R6

	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V23.B16, V23.B16, V23.B16
	MOVD $2, R4

halfLoop:
	MOVD $2, R5

passLoop:
	VLD1 (R6), [V24.B16]
	ADD  $32, R6, R7
	VLD1 (R7), [V25.B16]
	ADD  $64, R6, R7
	VLD1 (R7), [V26.B16]
	ADD  $96, R6, R7
	VLD1 (R7), [V27.B16]

	Q6K_I4_SDOT_ROW(1)
	Q6K_I4_SDOT_ROW(2)
	Q6K_I4_SDOT_ROW(3)
	Q6K_I4_SDOT_ROW(23)

	ADD  $16, R6
	SUB  $1, R5
	CBNZ R5, passLoop

	ADD  $96, R6
	SUB  $1, R4
	CBNZ R4, halfLoop

	VADDP V2.S4, V1.S4, V1.S4
	VADDP V23.S4, V3.S4, V3.S4
	VADDP V3.S4, V1.S4, V1.S4
	SCVTF_4S(1, 1)

	FCVTL_4S(21, 21)
	VFMUL V20.S4, V21.S4, V21.S4
	VFMLA V21.S4, V1.S4, V0.S4

	ADD  $288, R1
	SUB  $1, R3
	B    blkLoop

done:
	VST1 [V0.S4], (R2)
	RET
