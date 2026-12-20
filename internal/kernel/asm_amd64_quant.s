//go:build amd64

#include "textflag.h"

// =========================================================================
// x86_64 AVX2 + FMA + F16C + AVX-512 High-Throughput Quantized MatVec & KV Kernels
//
// Operand-order reminder for Go Plan9 amd64 assembly (AT&T reversed):
//   VPSIGNB    src2(sign), src1(val), dst    -> dst = sign_op(val, sign)
//   VPMADDUBSW src2(s8),   src1(u8),  dst    -> dst = pairwise(u8 * s8) -> 16 x s16
//   VPMADDWD   src2,       src1,      dst    -> dst = pairwise(s16 * s16) -> 8 x s32
//   VPSHUFB    src2(idx),  src1(lut), dst    -> dst = lut[idx]
// =========================================================================

// Constants in RODATA (32-byte aligned for YMM loads)
DATA ones16<>+0(SB)/8,  $0x0001000100010001
DATA ones16<>+8(SB)/8,  $0x0001000100010001
DATA ones16<>+16(SB)/8, $0x0001000100010001
DATA ones16<>+24(SB)/8, $0x0001000100010001
GLOBL ones16<>(SB), RODATA|NOPTR, $32

DATA mask0F<>+0(SB)/8,  $0x0F0F0F0F0F0F0F0F
DATA mask0F<>+8(SB)/8,  $0x0F0F0F0F0F0F0F0F
DATA mask0F<>+16(SB)/8, $0x0F0F0F0F0F0F0F0F
DATA mask0F<>+24(SB)/8, $0x0F0F0F0F0F0F0F0F
GLOBL mask0F<>(SB), RODATA|NOPTR, $32

DATA eight8<>+0(SB)/8,  $0x0808080808080808
DATA eight8<>+8(SB)/8,  $0x0808080808080808
DATA eight8<>+16(SB)/8, $0x0808080808080808
DATA eight8<>+24(SB)/8, $0x0808080808080808
GLOBL eight8<>(SB), RODATA|NOPTR, $32

// Horizontal sum of 8 float32 lanes in Yreg -> scalar float32 in Xreg (clobbers X15)
#define HSUM_YPS(Yreg, Xreg) \
	VEXTRACTF128 $1, Yreg, X15; \
	VADDPS X15, Xreg, Xreg; \
	VHADDPS Xreg, Xreg, Xreg; \
	VHADDPS Xreg, Xreg, Xreg

// Signed int8x32 dot product: Yw (s8) . Yx (s8) -> Ytmp (8 x f32) using Y15=ones16, clobbers Y13, Y14
#define DOT_S8X32_TO_F32(Yw, Yx, Ytmp) \
	VPSIGNB Yw, Yw, Y13; \
	VPSIGNB Yw, Yx, Y14; \
	VPMADDUBSW Y14, Y13, Ytmp; \
	VPMADDWD Y15, Ytmp, Ytmp; \
	VCVTDQ2PS Ytmp, Ytmp

// =========================================================================
// func dotQ8_0AVX2Asm(w, x *byte, nBlocks int) float32
// =========================================================================
TEXT ·dotQ8_0AVX2Asm(SB), NOSPLIT, $0-28
	MOVQ w+0(FP), R8
	MOVQ x+8(FP), R9
	MOVQ nBlocks+16(FP), CX

	VXORPS  Y0, Y0, Y0
	VMOVDQU ones16<>(SB), Y15

dq8_loop:
	TESTQ CX, CX
	JZ    dq8_done

	// Convert fp16 scales w.d & x.d -> broadcast f32 product in Y12
	MOVWLZX   0(R8), AX
	MOVD      AX, X11
	VCVTPH2PS X11, X11
	MOVWLZX   0(R9), DX
	MOVD      DX, X12
	VCVTPH2PS X12, X12
	VMULSS    X11, X12, X12
	VBROADCASTSS X12, Y12

	VMOVDQU 2(R8), Y10
	VMOVDQU 2(R9), Y11
	DOT_S8X32_TO_F32(Y10, Y11, Y10)
	VFMADD231PS Y12, Y10, Y0

	ADDQ $34, R8
	ADDQ $34, R9
	DECQ CX
	JMP  dq8_loop

dq8_done:
	HSUM_YPS(Y0, X0)
	VZEROUPPER
	MOVSS X0, ret+24(FP)
	RET

// =========================================================================
// func matVecQ8_0_I8AVX2Asm(wGroup8, x *byte, out8 *float32, nBlocks int)
// Single-stream sequential 8-row Q8_0_I8 (272B/block: 16B fp16 d0..7 + 256B qs0..7).
// Loads shared x once, converts ALL 8 FP16 scales in ONE VCVTPH2PS!
// =========================================================================
TEXT ·matVecQ8_0_I8AVX2Asm(SB), NOSPLIT, $0-32
	MOVQ wGroup8+0(FP), R8
	MOVQ x+8(FP), R9
	MOVQ out8+16(FP), DI
	MOVQ nBlocks+24(FP), CX

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	VMOVDQU ones16<>(SB), Y15

q8i8_avx2_loop:
	TESTQ CX, CX
	JZ    q8i8_avx2_done

	PREFETCHT0 544(R8)
	PREFETCHT0 608(R8)

	// Load shared x: fp16 scale -> Y8 (8x f32), 32B qs -> Y9
	MOVWLZX   0(R9), AX
	MOVD      AX, X8
	VCVTPH2PS X8, X8
	VBROADCASTSS X8, Y8
	VMOVDQU   2(R9), Y9

	// Convert ALL 8 row FP16 scales in ONE instruction and multiply by x.d!
	VCVTPH2PS 0(R8), Y10
	VMULPS    Y8, Y10, Y10 // Y10 = [s0, s1, s2, s3 | s4, s5, s6, s7]

	// Rows 0..3 (broadcast lane from low 128b of Y10 -> X10)
	VMOVDQU 16(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0x00, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y0

	VMOVDQU 48(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0x55, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y1

	VMOVDQU 80(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0xAA, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y2

	VMOVDQU 112(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0xFF, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y3

	// Rows 4..7 (extract upper 128b of Y10 -> X10)
	VEXTRACTF128 $1, Y10, X10

	VMOVDQU 144(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0x00, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y4

	VMOVDQU 176(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0x55, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y5

	VMOVDQU 208(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0xAA, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y6

	VMOVDQU 240(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0xFF, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y7

	ADDQ $272, R8
	ADDQ $34, R9
	DECQ CX
	JMP  q8i8_avx2_loop

q8i8_avx2_done:
	HSUM_YPS(Y0, X0); MOVSS X0, 0(DI)
	HSUM_YPS(Y1, X1); MOVSS X1, 4(DI)
	HSUM_YPS(Y2, X2); MOVSS X2, 8(DI)
	HSUM_YPS(Y3, X3); MOVSS X3, 12(DI)
	HSUM_YPS(Y4, X4); MOVSS X4, 16(DI)
	HSUM_YPS(Y5, X5); MOVSS X5, 20(DI)
	HSUM_YPS(Y6, X6); MOVSS X6, 24(DI)
	HSUM_YPS(Y7, X7); MOVSS X7, 28(DI)
	VZEROUPPER
	RET

// =========================================================================
// func matVecQ8_0_I4AVX2Asm(wGroup4, x *byte, out4 *float32, nBlocks int)
// Single-stream 4-row Q8_0_I4 (136B/block: 8B fp16 d0..3 + 128B qs0..3).
// =========================================================================
TEXT ·matVecQ8_0_I4AVX2Asm(SB), NOSPLIT, $0-32
	MOVQ wGroup4+0(FP), R8
	MOVQ x+8(FP), R9
	MOVQ out4+16(FP), DI
	MOVQ nBlocks+24(FP), CX

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VMOVDQU ones16<>(SB), Y15

q8i4_avx2_loop:
	TESTQ CX, CX
	JZ    q8i4_avx2_done
	PREFETCHT0 272(R8)

	MOVWLZX   0(R9), AX
	MOVD      AX, X8
	VCVTPH2PS X8, X8
	VBROADCASTSS X8, X8
	VMOVDQU   2(R9), Y9

	VCVTPH2PS 0(R8), X10
	VMULPS    X8, X10, X10

	VMOVDQU 8(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0x00, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y0

	VMOVDQU 40(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0x55, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y1

	VMOVDQU 72(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0xAA, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y2

	VMOVDQU 104(R8), Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS $0xFF, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y3

	ADDQ $136, R8
	ADDQ $34, R9
	DECQ CX
	JMP  q8i4_avx2_loop

q8i4_avx2_done:
	HSUM_YPS(Y0, X0); MOVSS X0, 0(DI)
	HSUM_YPS(Y1, X1); MOVSS X1, 4(DI)
	HSUM_YPS(Y2, X2); MOVSS X2, 8(DI)
	HSUM_YPS(Y3, X3); MOVSS X3, 12(DI)
	VZEROUPPER
	RET

// =========================================================================
// func matVecQ4_0_I4AVX2Asm(wGroup4, x *byte, out4 *float32, nBlocks int)
// Single-stream 4-row Q4_0_I4 (72B/block: 8B fp16 d0..3 + 4x16B packed nibbles).
// Also powers Exact 4-Bit Residual MIPS LM-Head on x86_64!
// Note: low nibbles dot x[0..15], high nibbles dot x[16..31], centered by -8.
// =========================================================================
TEXT ·matVecQ4_0_I4AVX2Asm(SB), NOSPLIT, $0-32
	MOVQ wGroup4+0(FP), R8
	MOVQ x+8(FP), R9
	MOVQ out4+16(FP), DI
	MOVQ nBlocks+24(FP), CX

	VXORPS  Y0, Y0, Y0
	VXORPS  Y1, Y1, Y1
	VXORPS  Y2, Y2, Y2
	VXORPS  Y3, Y3, Y3
	VMOVDQU mask0F<>(SB), Y5
	VMOVDQU eight8<>(SB), Y6
	VMOVDQU ones16<>(SB), Y15

q4i4_avx2_loop:
	TESTQ CX, CX
	JZ    q4i4_avx2_done
	PREFETCHT0 288(R8)

	MOVWLZX   0(R9), AX
	MOVD      AX, X8
	VCVTPH2PS X8, X8
	VBROADCASTSS X8, X8
	VMOVDQU   2(R9), Y9 // Y9 = [x0..15 | x16..31]

	VCVTPH2PS 0(R8), X10
	VMULPS    X8, X10, X10

	// Row 0: 16B packed -> unpack [lo16 | hi16] into Y11, subtract 8 -> signed [-8..+7]
	VMOVDQU     8(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSUBB      Y6, Y11, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0x00, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y0

	// Row 1
	VMOVDQU     24(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSUBB      Y6, Y11, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0x55, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y1

	// Row 2
	VMOVDQU     40(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSUBB      Y6, Y11, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0xAA, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y2

	// Row 3
	VMOVDQU     56(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSUBB      Y6, Y11, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0xFF, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y3

	ADDQ $72, R8
	ADDQ $34, R9
	DECQ CX
	JMP  q4i4_avx2_loop

q4i4_avx2_done:
	HSUM_YPS(Y0, X0); MOVSS X0, 0(DI)
	HSUM_YPS(Y1, X1); MOVSS X1, 4(DI)
	HSUM_YPS(Y2, X2); MOVSS X2, 8(DI)
	HSUM_YPS(Y3, X3); MOVSS X3, 12(DI)
	VZEROUPPER
	RET

// =========================================================================
// func matVecIQ4_NL_I4AVX2Asm(wGroup4, x, lut16 *byte, out4 *float32, nBlocks int)
// Single-stream 4-row IQ4_NL_I4 (72B/block) using hardware VPSHUFB 32-way LUT!
// =========================================================================
TEXT ·matVecIQ4_NL_I4AVX2Asm(SB), NOSPLIT, $0-40
	MOVQ wGroup4+0(FP), R8
	MOVQ x+8(FP), R9
	MOVQ lut16+16(FP), R10
	MOVQ out4+24(FP), DI
	MOVQ nBlocks+32(FP), CX

	VXORPS      Y0, Y0, Y0
	VXORPS      Y1, Y1, Y1
	VXORPS      Y2, Y2, Y2
	VXORPS      Y3, Y3, Y3
	VMOVDQU     mask0F<>(SB), Y5
	VBROADCASTI128 0(R10), Y6 // Y6 = [lut16 | lut16] for 32-way VPSHUFB!
	VMOVDQU     ones16<>(SB), Y15

iq4nl_avx2_loop:
	TESTQ CX, CX
	JZ    iq4nl_avx2_done
	PREFETCHT0 288(R8)

	MOVWLZX      0(R9), AX
	MOVD         AX, X8
	VCVTPH2PS    X8, X8
	VBROADCASTSS X8, X8
	VMOVDQU      2(R9), Y9

	VCVTPH2PS 0(R8), X10
	VMULPS    X8, X10, X10

	// Row 0
	VMOVDQU     8(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSHUFB     Y11, Y6, Y11 // 32 signed IQ4NL values in 1 instruction!
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0x00, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y0

	// Row 1
	VMOVDQU     24(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSHUFB     Y11, Y6, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0x55, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y1

	// Row 2
	VMOVDQU     40(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSHUFB     Y11, Y6, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0xAA, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y2

	// Row 3
	VMOVDQU     56(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSHUFB     Y11, Y6, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0xFF, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y3

	ADDQ $72, R8
	ADDQ $34, R9
	DECQ CX
	JMP  iq4nl_avx2_loop

iq4nl_avx2_done:
	HSUM_YPS(Y0, X0); MOVSS X0, 0(DI)
	HSUM_YPS(Y1, X1); MOVSS X1, 4(DI)
	HSUM_YPS(Y2, X2); MOVSS X2, 8(DI)
	HSUM_YPS(Y3, X3); MOVSS X3, 12(DI)
	VZEROUPPER
	RET

// =========================================================================
// func matVecIQ4_XS_I4AVX2Asm(wGroup4, x, lut16 *byte, out4 *float32, nSuperBlocks int)
// Single-stream 4-row IQ4_XS_I4 (552B/256-elem super-block: [8B fp16 d0..3] +
// 8 sub-blocks x [4B int8 s0..3 | 64B qs0..3]) using hardware VPSHUFB!
// =========================================================================
TEXT ·matVecIQ4_XS_I4AVX2Asm(SB), NOSPLIT, $0-40
	MOVQ wGroup4+0(FP), R8
	MOVQ x+8(FP), R9
	MOVQ lut16+16(FP), R10
	MOVQ out4+24(FP), DI
	MOVQ nSuperBlocks+32(FP), CX

	VXORPS         Y0, Y0, Y0
	VXORPS         Y1, Y1, Y1
	VXORPS         Y2, Y2, Y2
	VXORPS         Y3, Y3, Y3
	VMOVDQU        mask0F<>(SB), Y5
	VBROADCASTI128 0(R10), Y6
	VMOVDQU        ones16<>(SB), Y15

iq4xs_sb_loop:
	TESTQ CX, CX
	JZ    iq4xs_done
	PREFETCHT0 552(R8)

	// Load super-block FP16 d0..3 -> X7
	VCVTPH2PS 0(R8), X7
	ADDQ      $8, R8
	MOVQ      $8, DX // 8 sub-blocks of 32 elems

iq4xs_sub_loop:
	// Load shared x sub-block: fp16 scale -> X8, 32B qs -> Y9
	MOVWLZX      0(R9), AX
	MOVD         AX, X8
	VCVTPH2PS    X8, X8
	VBROADCASTSS X8, X8
	VMOVDQU      2(R9), Y9

	// Load 4 signed int8 sub-scales s0..3 -> float32 in X10, multiply by d0..3 * x.d
	VPMOVSXBD 0(R8), X10
	VCVTDQ2PS X10, X10
	VMULPS    X7, X10, X10
	VMULPS    X8, X10, X10

	// Row 0
	VMOVDQU     4(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSHUFB     Y11, Y6, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0x00, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y0

	// Row 1
	VMOVDQU     20(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSHUFB     Y11, Y6, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0x55, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y1

	// Row 2
	VMOVDQU     36(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSHUFB     Y11, Y6, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0xAA, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y2

	// Row 3
	VMOVDQU     52(R8), X11
	VPSRLW      $4, X11, X12
	VINSERTI128 $1, X12, Y11, Y11
	VPAND       Y5, Y11, Y11
	VPSHUFB     Y11, Y6, Y11
	DOT_S8X32_TO_F32(Y11, Y9, Y11)
	VPERMILPS   $0xFF, X10, X12
	VINSERTF128 $1, X12, Y12, Y12
	VFMADD231PS Y12, Y11, Y3

	ADDQ $68, R8
	ADDQ $34, R9
	DECQ DX
	JNZ  iq4xs_sub_loop

	DECQ CX
	JMP  iq4xs_sb_loop

iq4xs_done:
	HSUM_YPS(Y0, X0); MOVSS X0, 0(DI)
	HSUM_YPS(Y1, X1); MOVSS X1, 4(DI)
	HSUM_YPS(Y2, X2); MOVSS X2, 8(DI)
	HSUM_YPS(Y3, X3); MOVSS X3, 12(DI)
	VZEROUPPER
	RET

// =========================================================================
// func matVecQ4_K_I4AVX2Asm(wGroup4, xQ8K *byte, out4 *float32, nSuperBlocks int)
// Single-stream 4-row Q4_K_I4 (624B/256-elem super-block) vs Q8_K (292B/blk).
// Unsigned 4-bit nibbles (0..15) feed directly into VPMADDUBSW with ZERO VPSIGNB!
// =========================================================================
TEXT ·matVecQ4_K_I4AVX2Asm(SB), NOSPLIT, $32-32
	// Local stack 32B: 0(SP)=f32 acc0..3 (16B), 16(SP)=f32 dw*dx (16B)
	MOVQ wGroup4+0(FP), R8
	MOVQ xQ8K+8(FP), R9
	MOVQ out4+16(FP), DI
	MOVQ nSuperBlocks+24(FP), CX

	VXORPS  X0, X0, X0
	VMOVUPS X0, 0(SP) // running FP32 accumulators for rows 0..3
	VMOVDQU mask0F<>(SB), Y5
	VMOVDQU ones16<>(SB), Y15

q4k_sb_loop:
	TESTQ CX, CX
	JZ    q4k_done
	PREFETCHT0 624(R8)
	PREFETCHT0 688(R8)

	// Load xQ8K.d -> broadcast in X6; convert dw0..3 -> X7, dmin0..3 -> X8
	VBROADCASTSS 0(R9), X6
	VCVTPH2PS    0(R8), X7
	VMULPS       X6, X7, X7
	VMOVUPS      X7, 16(SP) // save dx * dw[0..3]
	VCVTPH2PS    8(R8), X8
	VMULPS       X6, X8, X8 // X8 = dx * dmin[0..3]

	// Compute min-term subtraction: sum_{j=0..7} m[r][j] * (bsums[2j]+bsums[2j+1])
	// Load 16 int16 bsums at 260(R9) -> pairwise add to 8 int32s in Y10!
	VMOVDQU  ones16<>(SB), Y15
	VMOVDQU  260(R9), Y10
	VPMADDWD Y15, Y10, Y10     // 8 x int32 sums of pairs: bsums[2j]+bsums[2j+1]
	VPMOVZXBD 16(R8), Y11; VPMULLD Y10, Y11, Y11; VCVTDQ2PS Y11, Y11; HSUM_YPS(Y11, X11)
	VPMOVZXBD 24(R8), Y12; VPMULLD Y10, Y12, Y12; VCVTDQ2PS Y12, Y12; HSUM_YPS(Y12, X12)
	VPMOVZXBD 32(R8), Y13; VPMULLD Y10, Y13, Y13; VCVTDQ2PS Y13, Y13; HSUM_YPS(Y13, X13)
	VPMOVZXBD 40(R8), Y14; VPMULLD Y10, Y14, Y14; VCVTDQ2PS Y14, Y14; HSUM_YPS(Y14, X14)
	VMOVDQU  ones16<>(SB), Y15 // HSUM_YPS clobbers X15; reload ones16 for chunk loop!
	VUNPCKLPS X12, X11, X11 // [m0, m1, ?, ?]
	VUNPCKLPS X14, X13, X13 // [m2, m3, ?, ?]
	VMOVLHPS  X13, X11, X11 // [m0, m1, m2, m3]
	VMOVUPS   0(SP), X7
	VFNMADD231PS X8, X11, X7 // acc -= (dx * dmin) * minSum
	VMOVUPS   X7, 0(SP)

	// Zero integer 8-lane accumulators for the 4 rows across the 4 chunks (256 elems)
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3

	LEAQ 48(R8), R10 // chunk cursor (4 chunks x 144B)
	LEAQ 4(R9), R11  // xQ8K.qs cursor (4 chunks x 64B)
	MOVQ $4, DX

q4k_chunk_loop:
	VMOVDQU 0(R11), Y6  // xLo (32 signed int8)
	VMOVDQU 32(R11), Y7 // xHi (32 signed int8)

	// Row 0
	VMOVDQU    16(R10), Y8
	VPAND      Y5, Y8, Y9         // lo nibbles (u8 0..15)
	VPSRLW     $4, Y8, Y10
	VPAND      Y5, Y10, Y10       // hi nibbles (u8 0..15)
	VPMADDUBSW Y6, Y9, Y9
	VPMADDWD   Y15, Y9, Y9
	MOVBLZX    0(R10), AX
	MOVD       AX, X11
	VPBROADCASTD X11, Y11
	VPMULLD    Y11, Y9, Y9
	VPADDD     Y9, Y0, Y0
	VPMADDUBSW Y7, Y10, Y10
	VPMADDWD   Y15, Y10, Y10
	MOVBLZX    4(R10), AX
	MOVD       AX, X11
	VPBROADCASTD X11, Y11
	VPMULLD    Y11, Y10, Y10
	VPADDD     Y10, Y0, Y0

	// Row 1
	VMOVDQU    48(R10), Y8
	VPAND      Y5, Y8, Y9
	VPSRLW     $4, Y8, Y10
	VPAND      Y5, Y10, Y10
	VPMADDUBSW Y6, Y9, Y9
	VPMADDWD   Y15, Y9, Y9
	MOVBLZX    1(R10), AX
	MOVD       AX, X11
	VPBROADCASTD X11, Y11
	VPMULLD    Y11, Y9, Y9
	VPADDD     Y9, Y1, Y1
	VPMADDUBSW Y7, Y10, Y10
	VPMADDWD   Y15, Y10, Y10
	MOVBLZX    5(R10), AX
	MOVD       AX, X11
	VPBROADCASTD X11, Y11
	VPMULLD    Y11, Y10, Y10
	VPADDD     Y10, Y1, Y1

	// Row 2
	VMOVDQU    80(R10), Y8
	VPAND      Y5, Y8, Y9
	VPSRLW     $4, Y8, Y10
	VPAND      Y5, Y10, Y10
	VPMADDUBSW Y6, Y9, Y9
	VPMADDWD   Y15, Y9, Y9
	MOVBLZX    2(R10), AX
	MOVD       AX, X11
	VPBROADCASTD X11, Y11
	VPMULLD    Y11, Y9, Y9
	VPADDD     Y9, Y2, Y2
	VPMADDUBSW Y7, Y10, Y10
	VPMADDWD   Y15, Y10, Y10
	MOVBLZX    6(R10), AX
	MOVD       AX, X11
	VPBROADCASTD X11, Y11
	VPMULLD    Y11, Y10, Y10
	VPADDD     Y10, Y2, Y2

	// Row 3
	VMOVDQU    112(R10), Y8
	VPAND      Y5, Y8, Y9
	VPSRLW     $4, Y8, Y10
	VPAND      Y5, Y10, Y10
	VPMADDUBSW Y6, Y9, Y9
	VPMADDWD   Y15, Y9, Y9
	MOVBLZX    3(R10), AX
	MOVD       AX, X11
	VPBROADCASTD X11, Y11
	VPMULLD    Y11, Y9, Y9
	VPADDD     Y9, Y3, Y3
	VPMADDUBSW Y7, Y10, Y10
	VPMADDWD   Y15, Y10, Y10
	MOVBLZX    7(R10), AX
	MOVD       AX, X11
	VPBROADCASTD X11, Y11
	VPMULLD    Y11, Y10, Y10
	VPADDD     Y10, Y3, Y3

	ADDQ $144, R10
	ADDQ $64, R11
	DECQ DX
	JNZ  q4k_chunk_loop

	// Convert 4 row integer sums to float32, pack [s0,s1,s2,s3], FMA with dw*dx into 0(SP)!
	VCVTDQ2PS Y0, Y0; HSUM_YPS(Y0, X0)
	VCVTDQ2PS Y1, Y1; HSUM_YPS(Y1, X1)
	VCVTDQ2PS Y2, Y2; HSUM_YPS(Y2, X2)
	VCVTDQ2PS Y3, Y3; HSUM_YPS(Y3, X3)
	VUNPCKLPS X1, X0, X0
	VUNPCKLPS X3, X2, X2
	VMOVLHPS  X2, X0, X0
	VMOVUPS   16(SP), X7 // dx * dw[0..3]
	VMOVUPS   0(SP), X8  // running acc[0..3]
	VFMADD231PS X7, X0, X8
	VMOVUPS   X8, 0(SP)

	ADDQ $624, R8
	ADDQ $292, R9
	DECQ CX
	JMP  q4k_sb_loop

q4k_done:
	VMOVUPS 0(SP), X0
	VMOVUPS X0, 0(DI)
	VZEROUPPER
	RET

// =========================================================================
// func matVecBF16NR4AVX2Asm(wBase *byte, wStride uintptr, x *float32, out4 *float32, k int)
// 4-row BF16 MatVec via AVX2 VPMOVZXWD + VPSLLD $16 + VFMADD231PS (8 elems/iter x 4 rows).
// =========================================================================
TEXT ·matVecBF16NR4AVX2Asm(SB), NOSPLIT, $0-40
	MOVQ wBase+0(FP), R8
	MOVQ wStride+8(FP), R9
	MOVQ x+16(FP), SI
	MOVQ out4+24(FP), DI
	MOVQ k+32(FP), CX

	LEAQ (R8)(R9*1), R10
	LEAQ (R10)(R9*1), R11
	LEAQ (R11)(R9*1), R12

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3

bf16_avx2_loop:
	CMPQ CX, $8
	JL   bf16_avx2_done

	VMOVUPS   (SI), Y4
	VPMOVZXWD (R8), Y5;  VPSLLD $16, Y5, Y5; VFMADD231PS Y5, Y4, Y0
	VPMOVZXWD (R10), Y6; VPSLLD $16, Y6, Y6; VFMADD231PS Y6, Y4, Y1
	VPMOVZXWD (R11), Y7; VPSLLD $16, Y7, Y7; VFMADD231PS Y7, Y4, Y2
	VPMOVZXWD (R12), Y8; VPSLLD $16, Y8, Y8; VFMADD231PS Y8, Y4, Y3

	ADDQ $32, SI
	ADDQ $16, R8
	ADDQ $16, R10
	ADDQ $16, R11
	ADDQ $16, R12
	SUBQ $8, CX
	JMP  bf16_avx2_loop

bf16_avx2_done:
	HSUM_YPS(Y0, X0); MOVSS X0, 0(DI)
	HSUM_YPS(Y1, X1); MOVSS X1, 4(DI)
	HSUM_YPS(Y2, X2); MOVSS X2, 8(DI)
	HSUM_YPS(Y3, X3); MOVSS X3, 12(DI)
	VZEROUPPER
	RET

// =========================================================================
// func matVecBF16NR4AVX512Asm(wBase *byte, wStride uintptr, x *float32, out4 *float32, k int)
// 4-row BF16 MatVec via AVX-512 ZMM (16 BF16 elements per row per iteration = 64 FMAs/iter!).
// =========================================================================
TEXT ·matVecBF16NR4AVX512Asm(SB), NOSPLIT, $0-40
	MOVQ wBase+0(FP), R8
	MOVQ wStride+8(FP), R9
	MOVQ x+16(FP), SI
	MOVQ out4+24(FP), DI
	MOVQ k+32(FP), CX

	LEAQ (R8)(R9*1), R10
	LEAQ (R10)(R9*1), R11
	LEAQ (R11)(R9*1), R12

	VXORPS Z0, Z0, Z0
	VXORPS Z1, Z1, Z1
	VXORPS Z2, Z2, Z2
	VXORPS Z3, Z3, Z3

bf16_avx512_loop:
	CMPQ CX, $16
	JL   bf16_avx512_done

	VMOVUPS   (SI), Z4
	VPMOVZXWD (R8), Z5;  VPSLLD $16, Z5, Z5; VFMADD231PS Z5, Z4, Z0
	VPMOVZXWD (R10), Z6; VPSLLD $16, Z6, Z6; VFMADD231PS Z6, Z4, Z1
	VPMOVZXWD (R11), Z7; VPSLLD $16, Z7, Z7; VFMADD231PS Z7, Z4, Z2
	VPMOVZXWD (R12), Z8; VPSLLD $16, Z8, Z8; VFMADD231PS Z8, Z4, Z3

	ADDQ $64, SI
	ADDQ $32, R8
	ADDQ $32, R10
	ADDQ $32, R11
	ADDQ $32, R12
	SUBQ $16, CX
	JMP  bf16_avx512_loop

bf16_avx512_done:
	VEXTRACTF32X8 $1, Z0, Y14; VADDPS Y14, Y0, Y0; HSUM_YPS(Y0, X0); MOVSS X0, 0(DI)
	VEXTRACTF32X8 $1, Z1, Y14; VADDPS Y14, Y1, Y1; HSUM_YPS(Y1, X1); MOVSS X1, 4(DI)
	VEXTRACTF32X8 $1, Z2, Y14; VADDPS Y14, Y2, Y2; HSUM_YPS(Y2, X2); MOVSS X2, 8(DI)
	VEXTRACTF32X8 $1, Z3, Y14; VADDPS Y14, Y3, Y3; HSUM_YPS(Y3, X3); MOVSS X3, 12(DI)
	VZEROUPPER
	RET

// =========================================================================
// func matVecF16NR4AVX2Asm(wBase *byte, wStride uintptr, x *float32, out4 *float32, k int)
// 4-row FP16 MatVec via hardware F16C VCVTPH2PS + AVX2 VFMADD231PS!
// =========================================================================
TEXT ·matVecF16NR4AVX2Asm(SB), NOSPLIT, $0-40
	MOVQ wBase+0(FP), R8
	MOVQ wStride+8(FP), R9
	MOVQ x+16(FP), SI
	MOVQ out4+24(FP), DI
	MOVQ k+32(FP), CX

	LEAQ (R8)(R9*1), R10
	LEAQ (R10)(R9*1), R11
	LEAQ (R11)(R9*1), R12

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3

f16_avx2_loop:
	CMPQ CX, $8
	JL   f16_avx2_done

	VMOVUPS   (SI), Y4
	VCVTPH2PS (R8), Y5;  VFMADD231PS Y5, Y4, Y0
	VCVTPH2PS (R10), Y6; VFMADD231PS Y6, Y4, Y1
	VCVTPH2PS (R11), Y7; VFMADD231PS Y7, Y4, Y2
	VCVTPH2PS (R12), Y8; VFMADD231PS Y8, Y4, Y3

	ADDQ $32, SI
	ADDQ $16, R8
	ADDQ $16, R10
	ADDQ $16, R11
	ADDQ $16, R12
	SUBQ $8, CX
	JMP  f16_avx2_loop

f16_avx2_done:
	HSUM_YPS(Y0, X0); MOVSS X0, 0(DI)
	HSUM_YPS(Y1, X1); MOVSS X1, 4(DI)
	HSUM_YPS(Y2, X2); MOVSS X2, 8(DI)
	HSUM_YPS(Y3, X3); MOVSS X3, 12(DI)
	VZEROUPPER
	RET

// =========================================================================
// func dotF32Q8KVAVX2Asm(q *float32, kb *byte, nBlocks int) float32
// AVX2 Q8_0 KV cache dot product (36B/blk: 4B f32 scale + 32B int8).
// =========================================================================
TEXT ·dotF32Q8KVAVX2Asm(SB), NOSPLIT, $0-28
	MOVQ q+0(FP), SI
	MOVQ kb+8(FP), R8
	MOVQ nBlocks+16(FP), CX

	VXORPS Y0, Y0, Y0

dq8kv_loop:
	TESTQ CX, CX
	JZ    dq8kv_done

	VBROADCASTSS 0(R8), Y5
	VXORPS       Y1, Y1, Y1

	VPMOVSXBD 4(R8), Y2;  VCVTDQ2PS Y2, Y2; VFMADD231PS 0(SI), Y2, Y1
	VPMOVSXBD 12(R8), Y3; VCVTDQ2PS Y3, Y3; VFMADD231PS 32(SI), Y3, Y1
	VPMOVSXBD 20(R8), Y4; VCVTDQ2PS Y4, Y4; VFMADD231PS 64(SI), Y4, Y1
	VPMOVSXBD 28(R8), Y6; VCVTDQ2PS Y6, Y6; VFMADD231PS 96(SI), Y6, Y1

	VFMADD231PS Y5, Y1, Y0

	ADDQ $128, SI
	ADDQ $36, R8
	DECQ CX
	JMP  dq8kv_loop

dq8kv_done:
	HSUM_YPS(Y0, X0)
	VZEROUPPER
	MOVSS X0, ret+24(FP)
	RET

// =========================================================================
// func axpyQ8KVAVX2Asm(out *float32, vb *byte, weight float32, nBlocks int)
// AVX2 Q8_0 KV cache weighted V accumulation (36B/blk).
// =========================================================================
TEXT ·axpyQ8KVAVX2Asm(SB), NOSPLIT, $0-32
	MOVQ         out+0(FP), DI
	MOVQ         vb+8(FP), R8
	VBROADCASTSS weight+16(FP), Y7
	MOVQ         nBlocks+24(FP), CX

aq8kv_loop:
	TESTQ CX, CX
	JZ    aq8kv_done

	VBROADCASTSS 0(R8), Y5
	VMULPS       Y7, Y5, Y5

	VPMOVSXBD 4(R8), Y1;  VCVTDQ2PS Y1, Y1; VMOVUPS 0(DI), Y0;  VFMADD231PS Y5, Y1, Y0; VMOVUPS Y0, 0(DI)
	VPMOVSXBD 12(R8), Y2; VCVTDQ2PS Y2, Y2; VMOVUPS 32(DI), Y0; VFMADD231PS Y5, Y2, Y0; VMOVUPS Y0, 32(DI)
	VPMOVSXBD 20(R8), Y3; VCVTDQ2PS Y3, Y3; VMOVUPS 64(DI), Y0; VFMADD231PS Y5, Y3, Y0; VMOVUPS Y0, 64(DI)
	VPMOVSXBD 28(R8), Y4; VCVTDQ2PS Y4, Y4; VMOVUPS 96(DI), Y0; VFMADD231PS Y5, Y4, Y0; VMOVUPS Y0, 96(DI)

	ADDQ $128, DI
	ADDQ $36, R8
	DECQ CX
	JMP  aq8kv_loop

aq8kv_done:
	VZEROUPPER
	RET

// =========================================================================
// func updateMinMaxF32AVX2Asm(dstMin, dstMax, src *float32, n int)
// 8-wide AVX2 Quest (ICML 2024) page bounding box update.
// =========================================================================
TEXT ·updateMinMaxF32AVX2Asm(SB), NOSPLIT, $0-32
	MOVQ dstMin+0(FP), DI
	MOVQ dstMax+8(FP), DX
	MOVQ src+16(FP), SI
	MOVQ n+24(FP), CX

umm_avx2_loop:
	CMPQ CX, $8
	JL   umm_avx2_done
	VMOVUPS (SI), Y0
	VMINPS  (DI), Y0, Y1
	VMAXPS  (DX), Y0, Y2
	VMOVUPS Y1, (DI)
	VMOVUPS Y2, (DX)
	ADDQ $32, SI
	ADDQ $32, DI
	ADDQ $32, DX
	SUBQ $8, CX
	JMP  umm_avx2_loop

umm_avx2_done:
	VZEROUPPER
	RET

// =========================================================================
// func questPageScoresF32AVX2Asm(q, kMinBase, kMaxBase *float32, pageStrideBytes uintptr, headDim, nPages int, scale float32, dst *float32)
// 8-wide AVX2 Quest (ICML 2024) page upper-bound attention scoring.
// =========================================================================
TEXT ·questPageScoresF32AVX2Asm(SB), NOSPLIT, $0-64
	MOVQ  q+0(FP), R8
	MOVQ  kMinBase+8(FP), R9
	MOVQ  kMaxBase+16(FP), R10
	MOVQ  pageStrideBytes+24(FP), R11
	MOVQ  headDim+32(FP), R12
	MOVQ  nPages+40(FP), CX
	MOVSS scale+48(FP), X7
	MOVQ  dst+56(FP), DI

qps_avx2_page:
	TESTQ CX, CX
	JZ    qps_avx2_done

	VXORPS Y0, Y0, Y0
	MOVQ   R8, SI
	MOVQ   R9, AX
	MOVQ   R10, DX
	MOVQ   R12, BX

qps_avx2_dim:
	CMPQ BX, $8
	JL   qps_avx2_red
	VMOVUPS (SI), Y1
	VMULPS  (AX), Y1, Y2
	VMULPS  (DX), Y1, Y3
	VMAXPS  Y3, Y2, Y2
	VADDPS  Y2, Y0, Y0
	ADDQ    $32, SI
	ADDQ    $32, AX
	ADDQ    $32, DX
	SUBQ    $8, BX
	JMP     qps_avx2_dim

qps_avx2_red:
	HSUM_YPS(Y0, X0)
	VMULSS X7, X0, X0
	MOVSS  X0, (DI)
	ADDQ   $4, DI
	ADDQ   R11, R9
	ADDQ   R11, R10
	DECQ   CX
	JMP    qps_avx2_page

qps_avx2_done:
	VZEROUPPER
	RET
