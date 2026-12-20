//go:build amd64

#include "textflag.h"

// func cpuidAMD64() uint32
// Bit 0 = AVX2 + OSXSAVE(YMM), Bit 1 = FMA, Bit 2 = F16C,
// Bit 3 = AVX512F+BW+VL + OSXSAVE(ZMM), Bit 4 = AVX512VNNI, Bit 5 = AVX512BF16
TEXT ·cpuidAMD64(SB), NOSPLIT, $0-4
	MOVL $1, AX
	CPUID
	MOVL $0, R8
	// Check OSXSAVE (ECX bit 27) and AVX (ECX bit 28)
	TESTL $(1<<27), CX
	JZ    done
	TESTL $(1<<28), CX
	JZ    done
	MOVL  CX, R9
	// Check XCR0 enables XMM (bit 1) + YMM (bit 2)
	XORL  CX, CX
	XGETBV
	MOVL  AX, R10
	ANDL  $6, AX
	CMPL  AX, $6
	JNE   done
	// Check FMA (ECX bit 12) and F16C (ECX bit 29)
	TESTL $(1<<12), R9
	JZ    checkF16C
	ORL   $2, R8
checkF16C:
	TESTL $(1<<29), R9
	JZ    checkLeaf7
	ORL   $4, R8
checkLeaf7:
	MOVL  $7, AX
	XORL  CX, CX
	CPUID
	TESTL $(1<<5), BX // AVX2
	JZ    done
	ORL   $1, R8
	// Check OS XCR0 enables opmask+ZMM_Hi256+Hi16_ZMM (bits 5,6,7 => 0xE6 with XMM+YMM)
	ANDL  $0xE6, R10
	CMPL  R10, $0xE6
	JNE   done
	// Require AVX512F (BX bit 16), AVX512BW (BX bit 30), AVX512VL (BX bit 31)
	MOVL  $0xC0010000, AX
	MOVL  BX, DX
	ANDL  AX, DX
	CMPL  DX, AX
	JNE   done
	ORL   $8, R8
	// AVX512_VNNI (ECX bit 11)
	TESTL $(1<<11), CX
	JZ    checkBF16
	ORL   $16, R8
checkBF16:
	MOVL  $7, AX
	MOVL  $1, CX
	CPUID
	TESTL $(1<<5), AX // AVX512_BF16
	JZ    done
	ORL   $32, R8
done:
	MOVL R8, ret+0(FP)
	RET

// func dotF32Fast(a, b *float32, n int) float32
TEXT ·dotF32Fast(SB), NOSPLIT, $0-28
	MOVQ a+0(FP), SI
	MOVQ b+8(FP), DI
	MOVQ n+16(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
loop16:
	CMPQ CX, $16
	JL   loop8
	VMOVUPS 0(SI), Y2
	VMOVUPS 32(SI), Y3
	VFMADD231PS 0(DI), Y2, Y0
	VFMADD231PS 32(DI), Y3, Y1
	ADDQ $64, SI
	ADDQ $64, DI
	SUBQ $16, CX
	JMP  loop16
loop8:
	VADDPS Y1, Y0, Y0
	CMPQ CX, $8
	JL   reduce
	VMOVUPS 0(SI), Y2
	VFMADD231PS 0(DI), Y2, Y0
	ADDQ $32, SI
	ADDQ $32, DI
	SUBQ $8, CX
reduce:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
tail:
	TESTQ CX, CX
	JZ    done
	VMOVSS (SI), X2
	VFMADD231SS (DI), X2, X0
	ADDQ $4, SI
	ADDQ $4, DI
	DECQ CX
	JMP  tail
done:
	VZEROUPPER
	MOVSS X0, ret+24(FP)
	RET

// func sumSqF32Fast(x *float32, n int) float32
TEXT ·sumSqF32Fast(SB), NOSPLIT, $0-20
	MOVQ x+0(FP), SI
	MOVQ n+8(FP), CX
	VXORPS Y0, Y0, Y0
loop8:
	CMPQ CX, $8
	JL   reduce
	VMOVUPS (SI), Y2
	VFMADD231PS Y2, Y2, Y0
	ADDQ $32, SI
	SUBQ $8, CX
	JMP  loop8
reduce:
	VEXTRACTF128 $1, Y0, X1
	VADDPS X1, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
tail:
	TESTQ CX, CX
	JZ    done
	VMOVSS (SI), X2
	VFMADD231SS X2, X2, X0
	ADDQ $4, SI
	DECQ CX
	JMP  tail
done:
	VZEROUPPER
	MOVSS X0, ret+16(FP)
	RET

// func axpyF32Fast(y, x *float32, a float32, n int)
TEXT ·axpyF32Fast(SB), NOSPLIT, $0-32
	MOVQ y+0(FP), DI
	MOVQ x+8(FP), SI
	VBROADCASTSS a+16(FP), Y4
	MOVQ n+24(FP), CX
loop8:
	CMPQ CX, $8
	JL   tail
	VMOVUPS (DI), Y0
	VMOVUPS (SI), Y1
	VFMADD231PS Y4, Y1, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	SUBQ $8, CX
	JMP  loop8
tail:
	TESTQ CX, CX
	JZ    done
	VMOVSS (DI), X0
	VMOVSS (SI), X1
	VFMADD231SS X4, X1, X0
	VMOVSS X0, (DI)
	ADDQ $4, DI
	ADDQ $4, SI
	DECQ CX
	JMP  tail
done:
	VZEROUPPER
	RET

// func addF32Fast(dst, a, b *float32, n int)
TEXT ·addF32Fast(SB), NOSPLIT, $0-32
	MOVQ dst+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ b+16(FP), DX
	MOVQ n+24(FP), CX
loop8:
	CMPQ CX, $8
	JL   tail
	VMOVUPS (SI), Y0
	VADDPS (DX), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	SUBQ $8, CX
	JMP  loop8
tail:
	TESTQ CX, CX
	JZ    done
	VMOVSS (SI), X0
	VADDSS (DX), X0, X0
	VMOVSS X0, (DI)
	ADDQ $4, DI
	ADDQ $4, SI
	ADDQ $4, DX
	DECQ CX
	JMP  tail
done:
	VZEROUPPER
	RET

// func mulScaleF32Fast(dst, x, w *float32, scale float32, n int)
TEXT ·mulScaleF32Fast(SB), NOSPLIT, $0-40
	MOVQ dst+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ w+16(FP), DX
	VBROADCASTSS scale+24(FP), Y4
	MOVQ n+32(FP), CX
loop8:
	CMPQ CX, $8
	JL   tail
	VMOVUPS (SI), Y0
	VMULPS Y4, Y0, Y0
	VMULPS (DX), Y0, Y0
	VMOVUPS Y0, (DI)
	ADDQ $32, DI
	ADDQ $32, SI
	ADDQ $32, DX
	SUBQ $8, CX
	JMP  loop8
tail:
	TESTQ CX, CX
	JZ    done
	VMOVSS (SI), X0
	VMULSS X4, X0, X0
	VMULSS (DX), X0, X0
	VMOVSS X0, (DI)
	ADDQ $4, DI
	ADDQ $4, SI
	ADDQ $4, DX
	DECQ CX
	JMP  tail
done:
	VZEROUPPER
	RET

// func matVecF32NR4AVX2Asm(wBase *float32, wStride uintptr, x *float32, out *float32, k int)
TEXT ·matVecF32NR4AVX2Asm(SB), NOSPLIT, $0-40
	MOVQ wBase+0(FP), R8
	MOVQ wStride+8(FP), R9
	MOVQ x+16(FP), SI
	MOVQ out+24(FP), DI
	MOVQ k+32(FP), CX

	LEAQ (R8)(R9*1), R10
	LEAQ (R10)(R9*1), R11
	LEAQ (R11)(R9*1), R12

	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
loop8:
	CMPQ CX, $8
	JL   reduce
	VMOVUPS (SI), Y4
	VFMADD231PS (R8), Y4, Y0
	VFMADD231PS (R10), Y4, Y1
	VFMADD231PS (R11), Y4, Y2
	VFMADD231PS (R12), Y4, Y3
	ADDQ $32, SI
	ADDQ $32, R8
	ADDQ $32, R10
	ADDQ $32, R11
	ADDQ $32, R12
	SUBQ $8, CX
	JMP  loop8
reduce:
	VEXTRACTF128 $1, Y0, X4
	VADDPS X4, X0, X0
	VHADDPS X0, X0, X0
	VHADDPS X0, X0, X0
	MOVSS X0, 0(DI)

	VEXTRACTF128 $1, Y1, X4
	VADDPS X4, X1, X1
	VHADDPS X1, X1, X1
	VHADDPS X1, X1, X1
	MOVSS X1, 4(DI)

	VEXTRACTF128 $1, Y2, X4
	VADDPS X4, X2, X2
	VHADDPS X2, X2, X2
	VHADDPS X2, X2, X2
	MOVSS X2, 8(DI)

	VEXTRACTF128 $1, Y3, X4
	VADDPS X4, X3, X3
	VHADDPS X3, X3, X3
	VHADDPS X3, X3, X3
	MOVSS X3, 12(DI)

	VZEROUPPER
	RET
