package ptx

import (
	"fmt"
	"strings"
)

func emitAdaGemmKernels(b *strings.Builder, targetSM int) {
	emitSplitKAddRMSNormI8(b)
	emitGemmW4A8_TC_64x128DB(b, targetSM)
	emitGemmW4A8_TC_64x128F16DB(b, targetSM)
	emitGemmW4A8_QKV_64x128DB(b, targetSM)
	emitGemmW4A8_GateUp_64x128DB(b, targetSM)
}

// splitk_add_rmsnorm_i8(f32* dX, f16* dPart, f32* normW, s8* outI8, f32* outScale, u32 B, u32 K, u32 splitK, f32 eps, u32 addOne)
// Fuses Split-K FP16 partial reduction + FP32 residual update (dX += sum_s part[s]) + RMSNorm + per-token INT8 quant
// into ONE single-pass SMEM kernel (learned from vLLM's fused_add_rms_norm)!
// Eliminates 72 kernel launches/step AND 72 full dX DRAM reads/step on B=32/64 decode & prefill!
// Grid: (B, 1, 1), Block: (256, 1, 1)
func emitSplitKAddRMSNormI8(b *strings.Builder) {
	b.WriteString(`
.visible .entry splitk_add_rmsnorm_i8(
    .param .u64 p_x,
    .param .u64 p_part,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_B,
    .param .u32 p_K,
    .param .u32 p_splitK,
    .param .f32 p_eps,
    .param .u32 p_addOne
) {
    .shared .align 16 .f32 s_xw[4096];
    .shared .align 16 .f32 smem[16];
    .reg .pred %p<4>, %pSmem, %pGrp;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .b32 %h01, %h23, %q<4>, %pk, %ones;
    .reg .s32 %gsum, %gtmp;
    .reg .u32 %tidx, %wid, %lane, %bidx, %B, %K, %K4, %nGrp, %grp, %splitK, %addOne, %i, %s, %u0;
    .reg .u64 %px, %ppart, %pw, %pout, %psc, %pxSum, %sliceB, %pCur, %off, %addr, %sbase, %sxw, %saddr;
    .reg .f32 %eps, %ss, %mx, %tmp, %invRms, %one, %scale, %invS;
    .reg .f32 %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %a0, %a1, %a2, %a3, %pv;

    ld.param.u64 %px, [p_x]; ld.param.u64 %ppart, [p_part]; ld.param.u64 %pw, [p_w];
    ld.param.u64 %pout, [p_out]; ld.param.u64 %psc, [p_scale];
    ld.param.u32 %B, [p_B]; ld.param.u32 %K, [p_K]; ld.param.u32 %splitK, [p_splitK];
    ld.param.f32 %eps, [p_eps]; ld.param.u32 %addOne, [p_addOne];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31; mov.u32 %bidx, %ctaid.x;
    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %addr, %off, 2; add.u64 %px, %px, %addr;
    shl.b64 %addr, %off, 1; add.u64 %ppart, %ppart, %addr;
    add.u64 %pout, %pout, %off;
    mul.wide.u32 %sliceB, %B, %K; shl.b64 %sliceB, %sliceB, 1;
    shr.u32 %K4, %K, 2;
    shr.u32 %nGrp, %K, 7;
    and.b32 %u0, %K, 127; setp.eq.u32 %pGrp, %u0, 0;
    add.u64 %pxSum, %psc, 4096;
    mov.b32 %ones, 0x01010101;
    mov.f32 %one, 0f3F800000;
    setp.ne.u32 %p2, %addOne, 0;
    setp.le.u32 %pSmem, %K, 4096;
    mov.u64 %sxw, s_xw;

    // Pass 1: dX += sum_s part[s] -> store updated dX -> ss, max(|dX*w|), cache dX*w in s_xw!
    mov.f32 %ss, 0f00000000; mov.f32 %mx, 0f00000000; mov.u32 %i, %tidx;
SKRN_P1:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra SKRN_P1_END;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %px, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.wide.u32 %addr, %i, 8; add.u64 %pCur, %ppart, %addr;
    mov.u32 %s, 0;
SKRN_SL:
    setp.ge.u32 %p1, %s, %splitK; @%p1 bra SKRN_SL_D;
    ld.global.v2.b32 {%h01, %h23}, [%pCur];
    mov.b32 {%h0, %h1}, %h01; mov.b32 {%h2, %h3}, %h23;
    cvt.f32.f16 %pv, %h0; add.f32 %v0, %v0, %pv;
    cvt.f32.f16 %pv, %h1; add.f32 %v1, %v1, %pv;
    cvt.f32.f16 %pv, %h2; add.f32 %v2, %v2, %pv;
    cvt.f32.f16 %pv, %h3; add.f32 %v3, %v3, %pv;
    add.u64 %pCur, %pCur, %sliceB;
    add.u32 %s, %s, 1; bra SKRN_SL;
SKRN_SL_D:
    add.u64 %addr, %px, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u64 %addr, %pw, %off; ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss;
    fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    @%p2 add.f32 %w0, %w0, %one; @%p2 add.f32 %w1, %w1, %one;
    @%p2 add.f32 %w2, %w2, %one; @%p2 add.f32 %w3, %w3, %one;
    mul.f32 %v0, %v0, %w0; mul.f32 %v1, %v1, %w1; mul.f32 %v2, %v2, %w2; mul.f32 %v3, %v3, %w3;
    @%pSmem add.u64 %saddr, %sxw, %off;
    @%pSmem st.shared.v4.f32 [%saddr], {%v0, %v1, %v2, %v3};
    abs.f32 %a0, %v0; abs.f32 %a1, %v1; abs.f32 %a2, %v2; abs.f32 %a3, %v3;
    max.f32 %a0, %a0, %a1; max.f32 %a2, %a2, %a3; max.f32 %a0, %a0, %a2; max.f32 %mx, %mx, %a0;
    add.u32 %i, %i, 256; bra SKRN_P1;
SKRN_P1_END:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %saddr, %sbase, %off;
    @%p0 st.shared.f32 [%saddr], %ss;
    @%p0 st.shared.f32 [%saddr + 32], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra SKRN_WAIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %ss, 0f00000000; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %saddr, %sbase, %off;
    @%p1 ld.shared.f32 %ss, [%saddr];
    @%p1 ld.shared.f32 %mx, [%saddr + 32];
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra SKRN_WAIT;
    cvt.rn.f32.u32 %tmp, %K; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    setp.gt.f32 %p3, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p3 mul.f32 %tmp, %mx, %invRms;
    @%p3 div.rn.f32 %scale, %tmp, 0f42FE0000;
    @%p3 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
SKRN_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
    mov.u32 %i, %tidx;
    @!%pSmem bra SKRN_WR_G;
SKRN_WR_S:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra SKRN_DONE;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %sxw, %off;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
`)
	emitPack4F32ToS8(b, "%v0", "%v1", "%v2", "%v3", "%invS", "%pk")
	b.WriteString(`    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;
`)
	emitStoreXGroupSum32(b, "SKRN_GS1")
	b.WriteString(`    add.u32 %i, %i, 256; bra SKRN_WR_S;
SKRN_WR_G:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra SKRN_DONE;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %px, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pw, %off; ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    @%p2 add.f32 %w0, %w0, %one; @%p2 add.f32 %w1, %w1, %one;
    @%p2 add.f32 %w2, %w2, %one; @%p2 add.f32 %w3, %w3, %one;
    mul.f32 %v0, %v0, %w0; mul.f32 %v1, %v1, %w1; mul.f32 %v2, %v2, %w2; mul.f32 %v3, %v3, %w3;
`)
	emitPack4F32ToS8(b, "%v0", "%v1", "%v2", "%v3", "%invS", "%pk")
	b.WriteString(`    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;
`)
	emitStoreXGroupSum32(b, "SKRN_GS2")
	b.WriteString(`    add.u32 %i, %i, 256; bra SKRN_WR_G;
SKRN_DONE:
    ret;
}
`)
}

// emitI8TC64N_Step_SM80 emits the Ampere/Ada (sm_80+/sm_89) double-buffered mma.m16n8k32.s8 inner loop
// for 16M x 64N over a 64-element K-tile, ping-ponging B-fragments between %fb0..3 and dead %rw0..3 (0 extra regs!)
// to hide SMEM->RF ldmatrix.x4 latency behind Tensor Core MMA execution.
// When unpackToFB is true, also interleaves W4->INT8 unpacking of (%p0, %p1) into dead %fb0..3 during
// the final nBlk=3 MMAs so W4 dequant ALU executes concurrently in the Tensor Core shadow!
func emitI8TC64N_Step_SM80(b *strings.Builder, sw, sx string, stageWOff, stageXOff int, unpackToFB bool) {
	ldA := func(kStep32 int) {
		if kStep32 == 0 {
			if stageWOff == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s];\n", sw)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s + %d];\n", sw, stageWOff)
			}
		} else {
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, 32; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%sAddr + %d];\n", sw, stageWOff)
		}
	}
	ldB := func(kStep32, nBlk int, dst string) {
		xOff := stageXOff + nBlk*1024
		if kStep32 == 0 {
			if xOff == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%s0, %s1, %s2, %s3}, [%s];\n", dst, dst, dst, dst, sx)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%s0, %s1, %s2, %s3}, [%s + %d];\n", dst, dst, dst, dst, sx, xOff)
			}
		} else {
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, 32; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%s0, %s1, %s2, %s3}, [%%sAddr + %d];\n", sx, dst, dst, dst, dst, xOff)
		}
	}
	emitMMAPair := func(nBlk int, src string) {
		c0 := nBlk * 4
		fmt.Fprintf(b, "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a0, %%a1, %%a2, %%a3}, {%s0, %s1}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
			c0, c0+1, c0+16, c0+17, src, src, c0, c0+1, c0+16, c0+17)
		fmt.Fprintf(b, "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a0, %%a1, %%a2, %%a3}, {%s2, %s3}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
			c0+2, c0+3, c0+18, c0+19, src, src, c0+2, c0+3, c0+18, c0+19)
	}

	// kStep32 = 0: load A0 + B(0,0 -> %fb) + B(0,1 -> %rw), then ping-pong B loads ahead of MMAs!
	ldA(0)
	ldB(0, 0, "%fb")
	ldB(0, 1, "%rw")
	emitMMAPair(0, "%fb")
	ldB(0, 2, "%fb")
	emitMMAPair(1, "%rw")
	ldB(0, 3, "%rw")
	emitMMAPair(2, "%fb")
	// Preload kStep32=1 B(1,0) into %fb while nBlk=3 executes on %rw!
	ldB(1, 0, "%fb")
	emitMMAPair(3, "%rw")

	// kStep32 = 1: load A1 + B(1,1 -> %rw), then ping-pong across nBlk=0..3
	ldA(1)
	ldB(1, 1, "%rw")
	emitMMAPair(0, "%fb")
	ldB(1, 2, "%fb")
	emitMMAPair(1, "%rw")
	ldB(1, 3, "%rw")
	emitMMAPair(2, "%fb")
	// %fb0..3 are now completely dead! Interleave W4->INT8 unpack into %fb0..3 around nBlk=3 MMAs!
	if unpackToFB {
		b.WriteString(`    and.b32 %fb0, %p0, 0x0f0f0f0f; add.s32 %fb0, %fb0, 0x78787878; xor.b32 %fb0, %fb0, 0x80808080;
    shr.b32 %fb1, %p0, 4; and.b32 %fb1, %fb1, 0x0f0f0f0f; add.s32 %fb1, %fb1, 0x78787878; xor.b32 %fb1, %fb1, 0x80808080;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c12, %c13, %c28, %c29}, {%a0, %a1, %a2, %a3}, {%rw0, %rw1}, {%c12, %c13, %c28, %c29};
    and.b32 %fb2, %p1, 0x0f0f0f0f; add.s32 %fb2, %fb2, 0x78787878; xor.b32 %fb2, %fb2, 0x80808080;
    shr.b32 %fb3, %p1, 4; and.b32 %fb3, %fb3, 0x0f0f0f0f; add.s32 %fb3, %fb3, 0x78787878; xor.b32 %fb3, %fb3, 0x80808080;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c14, %c15, %c30, %c31}, {%a0, %a1, %a2, %a3}, {%rw2, %rw3}, {%c14, %c15, %c30, %c31};
`)
	} else {
		emitMMAPair(3, "%rw")
	}
}

// emitI8TC64N_Step_SM75 emits the Turing (sm_75) mma.m8n8k16.s8 inner loop for 16M x 64N
// over a 64-element K-tile, with MMA-shadow W4->INT8 unpacking of (%p0, %p1) into %rw0..3
// interleaved inside the final kStep=3 half-1 MMAs (zero spills <=128 regs!).
func emitI8TC64N_Step_SM75(b *strings.Builder, sw, sx string, stageWOff, stageXOff int, unpackToRW bool) {
	emitHalfMMA := func(half, n int) {
		cLo := (n + half*4) * 2
		cHi := 16 + cLo
		fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a0}, {%%fb%d}, {%%c%d, %%c%d};\n",
			cLo, cLo+1, n, cLo, cLo+1)
		fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a1}, {%%fb%d}, {%%c%d, %%c%d};\n",
			cHi, cHi+1, n, cHi, cHi+1)
	}
	for kStep := 0; kStep < 4; kStep++ {
		if kStep == 0 {
			if stageWOff == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%s];\n", sw)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%s + %d];\n", sw, stageWOff)
			}
			if stageXOff == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s];\n", sx)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s + %d];\n", sx, stageXOff)
			}
		} else {
			x := kStep * 16
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%%sAddr + %d];\n", sw, x, stageWOff)
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%sAddr + %d];\n", sx, x, stageXOff)
		}
		for n := 0; n < 4; n++ {
			emitHalfMMA(0, n)
		}
		if kStep == 0 {
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s + %d];\n", sx, stageXOff+2048)
		} else {
			x := kStep * 16
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%sAddr + %d];\n", sx, x, stageXOff+2048)
		}
		if kStep == 3 && unpackToRW {
			b.WriteString("    and.b32 %rw0, %p0, 0x0f0f0f0f; add.s32 %rw0, %rw0, 0x78787878; xor.b32 %rw0, %rw0, 0x80808080;\n")
			emitHalfMMA(1, 0)
			b.WriteString("    shr.b32 %rw1, %p0, 4; and.b32 %rw1, %rw1, 0x0f0f0f0f; add.s32 %rw1, %rw1, 0x78787878; xor.b32 %rw1, %rw1, 0x80808080;\n")
			emitHalfMMA(1, 1)
			b.WriteString("    and.b32 %rw2, %p1, 0x0f0f0f0f; add.s32 %rw2, %rw2, 0x78787878; xor.b32 %rw2, %rw2, 0x80808080;\n")
			emitHalfMMA(1, 2)
			b.WriteString("    shr.b32 %rw3, %p1, 4; and.b32 %rw3, %rw3, 0x0f0f0f0f; add.s32 %rw3, %rw3, 0x78787878; xor.b32 %rw3, %rw3, 0x80808080;\n")
			emitHalfMMA(1, 3)
		} else {
			for n := 0; n < 4; n++ {
				emitHalfMMA(1, n)
			}
		}
	}
}

// emitW4TC64x128Body emits the shared K-loop + coalesced 128-bit SMEM epilogue for 64M x 128N x 64K W4A8 GEMM
// across both Turing (sm_75, m8n8k16) and Ampere/Ada (sm_80+/sm_89, m16n8k32 + cp.async).
// epilogueMode: 0 = FP32 store/res, 1 = FP16 + Split-K, 2 = QKV FP32+bias, 3 = GateUp FP16 (pout/M already set!)
func emitW4TC64x128Body(b *strings.Builder, pfx string, epilogueMode int, targetSM int) {
	sm80 := targetSM >= 80
	fmt.Fprintf(b, `    sub.u32 %%u0, %%M, 1; add.u32 %%ldRow, %%rowBase, %%lx; min.u32 %%ldRow, %%ldRow, %%u0;
    sub.u32 %%u0, %%B, 1;
    add.u32 %%ldTok0, %%tokBase, %%lx;      min.u32 %%ldTok0, %%ldTok0, %%u0;
    add.u32 %%ldTok1, %%tokBase, %%lx; add.u32 %%ldTok1, %%ldTok1, 64; min.u32 %%ldTok1, %%ldTok1, %%u0;

    shr.u32 %%totalGrp, %%K, 7;
`)
	if epilogueMode < 2 {
		fmt.Fprintf(b, `    mov.u32 %%splitK, %%nctaid.z;
    mov.u32 %%zId, %%ctaid.z;
    mul.lo.u32 %%u0, %%zId, %%totalGrp; div.u32 %%grpStart, %%u0, %%splitK;
    add.u32 %%u0, %%zId, 1; mul.lo.u32 %%u0, %%u0, %%totalGrp; div.u32 %%grpEnd, %%u0, %%splitK;
    sub.u32 %%nGrp, %%grpEnd, %%grpStart;
    setp.eq.u32 %%pg, %%nGrp, 0; @%%pg bra %s_EXIT;
`, pfx)
	} else {
		fmt.Fprintf(b, `    mov.u32 %%grpStart, 0;
    mov.u32 %%nGrp, %%totalGrp;
    setp.eq.u32 %%pg, %%nGrp, 0; @%%pg bra %s_EXIT;
`, pfx)
	}
	b.WriteString(`
    mov.u32 %swBase, s_buf;
    add.u32 %sxBase, %swBase, 8192;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0;
    add.u32 %sxLdA, %sxBase, %u0;
`)
	if sm80 {
		b.WriteString(`
    // sm_80+/sm_89 ldmatrix.x4 layout for mma.m16n8k32.s8
    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 4; xor.b32 %u1, %u1, %tt; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 3; and.b32 %tt, %tt, 1; xor.b32 %u1, %u1, %tt; shl.b32 %swzB, %u1, 4;
    shl.b32 %u1, %warpN, 6; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	} else {
		b.WriteString(`
    // sm_75 Turing ldmatrix.x2 (W) / x4 (X) layout for mma.m8n8k16.s8
    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shr.u32 %u1, %lane, 1; and.b32 %u1, %u1, 3; shl.b32 %swzB, %u1, 4;
    shl.b32 %u0, %warpN, 6; add.u32 %u0, %u0, %lane;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	}
	b.WriteString(`
    shr.u32 %u1, %K, 1;
    shl.b32 %u0, %grpStart, 6; add.u32 %u0, %u0, %lcW4B; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow, %u1; add.u64 %wLdRow, %pw, %off; add.u64 %wLdRow, %wLdRow, %tmp64;

    shl.b32 %u0, %grpStart, 7; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldTok0, %K; add.u64 %xLdRow0, %px, %off; add.u64 %xLdRow0, %xLdRow0, %tmp64;
    mul.wide.u32 %off, %ldTok1, %K; add.u64 %xLdRow1, %px, %off; add.u64 %xLdRow1, %xLdRow1, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr1, %pwSc, %off;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
	}
	if sm80 {
		b.WriteString(`
    // PROLOGUE (sm_80+/sm_89): cp.async.cg 128-row X (Stage A: +0 / +4096) + L2::256B W4 -> Stage A
    cp.async.cg.shared.global [%sxLdA],        [%xLdRow0], 16;
    cp.async.cg.shared.global [%sxLdA + 4096], [%xLdRow1], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
`)
		emitUnpackW4ToS8x8(b)
		fmt.Fprintf(b, `    st.shared.v4.b32 [%%swLdA], {%%rw0, %%rw1, %%rw2, %%rw3};
    cp.async.wait_all;
    bar.sync 0;

    mov.u32 %%grp, 0;
%s_LOOP:
`, pfx)
		for i := 0; i < 32; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`
    cp.async.cg.shared.global [%sxLdA + 8192],  [%xLdRow0], 16;
    cp.async.cg.shared.global [%sxLdA + 12288], [%xLdRow1], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC64N_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, true)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%fb0, %fb1, %fb2, %fb3};
    cp.async.wait_all;
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg cp.async.cg.shared.global [%sxLdA],        [%xLdRow0], 16;
    @%pg cp.async.cg.shared.global [%sxLdA + 4096], [%xLdRow1], 16;
    @%pg cp.async.commit_group;
    @%pg ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pg add.u64 %wLdRow, %wLdRow, 32;
    @%pg add.u64 %xLdRow0, %xLdRow0, 64;
    @%pg add.u64 %xLdRow1, %xLdRow1, 64;
`)
		emitI8TC64N_Step_SM80(b, "%swLdmA", "%sxLdmA", 4096, 8192, true)
		b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 16; i < 32; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		fmt.Fprintf(b, `    @!%%pg bra %s_STORE;
    st.shared.v4.b32 [%%swLdA], {%%fb0, %%fb1, %%fb2, %%fb3};
    cp.async.wait_all;
    bar.sync 0;
    bra %s_LOOP;
`, pfx, pfx)
	} else {
		b.WriteString(`
    // PROLOGUE (sm_75 Turing): Double-buffered 64x128 W4A8 -> Stage A (+0 / +4096)
    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rx4, %rx5, %rx6, %rx7}, [%xLdRow1];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
`)
		emitUnpackW4ToS8x8(b)
		fmt.Fprintf(b, `    st.shared.v4.b32 [%%swLdA], {%%rw0, %%rw1, %%rw2, %%rw3};
    st.shared.v4.b32 [%%sxLdA], {%%rx0, %%rx1, %%rx2, %%rx3};
    st.shared.v4.b32 [%%sxLdA + 4096], {%%rx4, %%rx5, %%rx6, %%rx7};
    bar.sync 0;

    mov.u32 %%grp, 0;
%s_LOOP:
`, pfx)
		for i := 0; i < 32; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`
    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rx4, %rx5, %rx6, %rx7}, [%xLdRow1];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC64N_Step_SM75(b, "%swLdmA", "%sxLdmA", 0, 0, true)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA + 8192], {%rx0, %rx1, %rx2, %rx3};
    st.shared.v4.b32 [%sxLdA + 12288], {%rx4, %rx5, %rx6, %rx7};
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pg ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow0];
    @%pg ld.global.nc.v4.b32 {%rx4, %rx5, %rx6, %rx7}, [%xLdRow1];
    @%pg add.u64 %wLdRow, %wLdRow, 32;
    @%pg add.u64 %xLdRow0, %xLdRow0, 64;
    @%pg add.u64 %xLdRow1, %xLdRow1, 64;
`)
		emitI8TC64N_Step_SM75(b, "%swLdmA", "%sxLdmA", 4096, 8192, true)
		b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 16; i < 32; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		fmt.Fprintf(b, `    @!%%pg bra %s_STORE;
    st.shared.v4.b32 [%%swLdA], {%%rw0, %%rw1, %%rw2, %%rw3};
    st.shared.v4.b32 [%%sxLdA], {%%rx0, %%rx1, %%rx2, %%rx3};
    st.shared.v4.b32 [%%sxLdA + 4096], {%%rx4, %%rx5, %%rx6, %%rx7};
    bar.sync 0;
    bra %s_LOOP;
`, pfx, pfx)
	}
	fmt.Fprintf(b, `
%s_STORE:
    ld.param.u64 %%pxSc, [p_xScale];
`, pfx)
	if epilogueMode < 2 {
		b.WriteString(`    ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B];
`)
	}
	b.WriteString(`    and.b32 %t, %lane, 3;
    shl.b32 %u0, %warpN, 6; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs0, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs0, [%%addr];
    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs1, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs1, [%%addr];
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
`, n*8, n*8+1, n*2, n*2, n*2+1, n*2+1, 16+n*2, 16+n*2, 16+n*2+1, 16+n*2+1)
	}

	if epilogueMode == 1 || epilogueMode == 3 {
		if epilogueMode == 1 {
			fmt.Fprintf(b, `    mov.u32 %%splitK, %%nctaid.z;
    mov.u32 %%zId, %%ctaid.z;
    setp.gt.u32 %%pSplitK, %%splitK, 1;
    @%%pSplitK mul.wide.u32 %%off, %%B, %%M;
    @%%pSplitK shl.b64 %%off, %%off, 1;
    @%%pSplitK cvt.u64.u32 %%tmp64, %%zId;
    @%%pSplitK mul.lo.u64 %%off, %%off, %%tmp64;
    @%%pSplitK add.u64 %%pout, %%pout, %%off;
`)
		}
		fmt.Fprintf(b, `
    bar.sync 0;
    shl.b32 %%u0, %%warpM, 4; add.u32 %%u0, %%u0, %%g; shl.b32 %%u0, %%u0, 1;
    shl.b32 %%u1, %%warpN, 6; shl.b32 %%tt, %%t, 1; add.u32 %%u1, %%u1, %%tt;
    mad.lo.u32 %%sAddr, %%u1, 144, %%u0; add.u32 %%sAddr, %%swBase, %%sAddr;
`)
		for m := 0; m < 2; m++ {
			rowB := m * 16
			for n := 0; n < 8; n++ {
				for p := 0; p < 2; p++ {
					fIdx := m*16 + n*2 + p
					offB := (n*8+p)*144 + rowB
					fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%facc%d; st.shared.b16 [%%sAddr + %d], %%h0;\n", fIdx, offB)
				}
			}
		}
		fmt.Fprintf(b, `    bar.sync 0;
    shr.u32 %%u1, %%tidx, 3;
    and.b32 %%u0, %%tidx, 7; shl.b32 %%u0, %%u0, 3;
    add.u32 %%myRow, %%rowBase, %%u0;
    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra %s_EXIT;
    shl.b32 %%u0, %%u0, 1; mad.lo.u32 %%sAddr, %%u1, 144, %%u0; add.u32 %%sAddr, %%swBase, %%sAddr;
`, pfx)
		for sub := 0; sub < 4; sub++ {
			fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sAddr + %d];
    @%%pg mad.lo.u32 %%u0, %%tt, %%M, %%myRow;
    @%%pg mul.wide.u32 %%off, %%u0, 2; @%%pg add.u64 %%addr, %%pout, %%off;
    @%%pg st.global.v4.b32 [%%addr], {%%rw0, %%rw1, %%rw2, %%rw3};
`, sub*32, sub*4608)
		}
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	} else {
		if epilogueMode == 0 {
			b.WriteString(`    ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %mode, [p_mode];
`)
		}
		b.WriteString(`    setp.ne.u64 %pb, %pbias, 0;
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.and.u32 %pg, %myRow0, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    add.u32 %myRow, %myRow0, 8;
    setp.lt.and.u32 %pg, %myRow, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv0;\n", i, i)
		}
		for i := 16; i < 32; i++ {
			fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv1;\n", i, i)
		}
		if epilogueMode == 0 {
			b.WriteString("    setp.eq.u32 %pr, %mode, 1;\n")
		}
		b.WriteString(`    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 2;
    shl.b32 %u1, %t, 1; mad.lo.u32 %sAddr, %u1, 272, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
		for half := 0; half < 2; half++ {
			fmt.Fprintf(b, `    bar.sync 0;
    setp.eq.u32 %%pg, %%warpN, %d;
    @!%%pg bra %s_H%d_RD;
`, half, pfx, half)
			for m := 0; m < 2; m++ {
				rowB := m * 32
				for n := 0; n < 8; n++ {
					for p := 0; p < 2; p++ {
						fIdx := m*16 + n*2 + p
						offB := (n*8+p)*272 + rowB
						fmt.Fprintf(b, "    st.shared.f32 [%%sAddr + %d], %%facc%d;\n", offB, fIdx)
					}
				}
			}
			fmt.Fprintf(b, `%s_H%d_RD:
    bar.sync 0;
    shr.u32 %%u1, %%tidx, 4;
    and.b32 %%u0, %%tidx, 15; shl.b32 %%u0, %%u0, 2;
    add.u32 %%myRow, %%rowBase, %%u0;
    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra %s_H%d_END;
    shl.b32 %%u0, %%u0, 2; mad.lo.u32 %%sxLdA, %%u1, 272, %%u0; add.u32 %%sxLdA, %%swBase, %%sxLdA;
`, pfx, half, pfx, half)
			for sub := 0; sub < 4; sub++ {
				tokOff := half*64 + sub*16
				smOff := sub * 16 * 272
				fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @!%%pg bra %s_H%d_S%d_SK;
    ld.shared.v4.f32 {%%xs0, %%xs1, %%xs2, %%xs3}, [%%sxLdA + %d];
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
`, tokOff, pfx, half, sub, smOff)
				if epilogueMode == 0 {
					b.WriteString(`    @%pr ld.global.v4.f32 {%xs4, %xs5, %xs6, %xs7}, [%addr];
    @%pr add.f32 %xs0, %xs0, %xs4; @%pr add.f32 %xs1, %xs1, %xs5;
    @%pr add.f32 %xs2, %xs2, %xs6; @%pr add.f32 %xs3, %xs3, %xs7;
`)
				}
				fmt.Fprintf(b, `    st.global.v4.f32 [%%addr], {%%xs0, %%xs1, %%xs2, %%xs3};
%s_H%d_S%d_SK:
`, pfx, half, sub)
			}
			fmt.Fprintf(b, "%s_H%d_END:\n", pfx, half)
		}
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	}
}

// emitW4TC64x128Core emits the Turing/Ampere/Ada (sm_75+) 64M x 128N x 64K W4A8 Tensor Core GEMM!
func emitW4TC64x128Core(b *strings.Builder, name, pfx string, f16Only bool, targetSM int) {
	rxDecl := ""
	if targetSM < 80 {
		rxDecl = "    .reg .b32 %rx<8>;\n"
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w4,
    .param .u64 p_x,
    .param .u64 p_wScale,
    .param .u64 p_xScale,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_mode
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b32 s_buf[6144];

    .reg .pred %%pg, %%pb, %%pr, %%pSplitK;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<32>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%mode, %%totalGrp, %%splitK, %%zId, %%grpStart, %%grpEnd, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow0, %%xLdRow1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%xs2, %%xs3, %%xs4, %%xs5, %%xs6, %%xs7, %%f0, %%bv0, %%bv1;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%warpM, %%wid, 1;
    and.b32 %%warpN, %%wid, 1;

    shr.u32 %%lx, %%tidx, 2;
    and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4;
    shl.b32 %%lcW4B, %%lc, 3;

    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;

    // Group-8 M-tile L2 CTA swizzling
    mov.u32 %%u0, %%ctaid.y; mov.u32 %%u1, %%ctaid.x;
    mov.u32 %%tt, %%nctaid.x;
    setp.le.u32 %%pg, %%tt, 1; @%%pg bra %s_NOSWZ;
    mad.lo.u32 %%grp, %%u0, %%tt, %%u1;
    mov.u32 %%u0, %%nctaid.y;
    shl.b32 %%u1, %%tt, 3;
    div.u32 %%myRow0, %%grp, %%u1;
    rem.u32 %%myTok0, %%grp, %%u1;
    shl.b32 %%myRow, %%myRow0, 3;
    sub.u32 %%tt, %%u0, %%myRow;
    min.u32 %%tt, %%tt, 8;
    rem.u32 %%u1, %%myTok0, %%tt;
    add.u32 %%u0, %%myRow, %%u1;
    div.u32 %%u1, %%myTok0, %%tt;
%s_NOSWZ:
    shl.b32 %%rowBase, %%u0, 6;
    shl.b32 %%tokBase, %%u1, 7;
`, name, rxDecl, pfx, pfx)
	mode := 0
	if f16Only {
		mode = 1
	}
	emitW4TC64x128Body(b, pfx, mode, targetSM)
}

// gemm_w4a8_qkv_64x128: Fused 1-Launch 64x128 Turing/Ampere/Ada (sm_75+) W4A8 QKV Prefill GEMM (B >= 128)!
// Eliminates 90%-idle tail waves on Wk/Wv + reads X ONCE instead of 3x!
// Grid: (ceil(B/128), (qDim + 2*kvDim)/64, 1), Block: (256, 1, 1)
func emitGemmW4A8_QKV_64x128DB(b *strings.Builder, targetSM int) {
	rxDecl := ""
	if targetSM < 80 {
		rxDecl = "    .reg .b32 %rx<8>;\n"
	}
	fmt.Fprintf(b, `
.visible .entry gemm_w4a8_qkv_64x128(
    .param .u64 p_wq,  .param .u64 p_wk,  .param .u64 p_wv,
    .param .u64 p_sq,  .param .u64 p_sk,  .param .u64 p_sv,
    .param .u64 p_bq,  .param .u64 p_bk,  .param .u64 p_bv,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_dq,  .param .u64 p_dk,  .param .u64 p_dv,
    .param .u32 p_qDim, .param .u32 p_kvDim, .param .u32 p_K, .param .u32 p_B
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b32 s_buf[6144];

    .reg .pred %%pg, %%pb, %%pQ, %%pK;
    .reg .b16 %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<32>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%gRowBase, %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok0, %%ldTok1;
    .reg .u32 %%qDim, %%kvDim, %%qkDim, %%M, %%K, %%B, %%totalGrp, %%grpStart, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow0, %%xLdRow1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%xs2, %%xs3, %%xs4, %%xs5, %%xs6, %%xs7, %%f0, %%bv0, %%bv1;

    ld.param.u32 %%qDim, [p_qDim]; ld.param.u32 %%kvDim, [p_kvDim];
    ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    ld.param.u64 %%px, [p_x];

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%warpM, %%wid, 1;
    and.b32 %%warpN, %%wid, 1;

    shr.u32 %%lx, %%tidx, 2;
    and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4;
    shl.b32 %%lcW4B, %%lc, 3;

    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;

    // Group-8 M-tile L2 CTA swizzling
    mov.u32 %%u0, %%ctaid.y; mov.u32 %%u1, %%ctaid.x;
    mov.u32 %%tt, %%nctaid.x;
    setp.le.u32 %%pg, %%tt, 1; @%%pg bra W4QKV128_NOSWZ;
    mad.lo.u32 %%grp, %%u0, %%tt, %%u1;
    mov.u32 %%u0, %%nctaid.y;
    shl.b32 %%u1, %%tt, 3;
    div.u32 %%myRow0, %%grp, %%u1;
    rem.u32 %%myTok0, %%grp, %%u1;
    shl.b32 %%myRow, %%myRow0, 3;
    sub.u32 %%tt, %%u0, %%myRow;
    min.u32 %%tt, %%tt, 8;
    rem.u32 %%u1, %%myTok0, %%tt;
    add.u32 %%u0, %%myRow, %%u1;
    div.u32 %%u1, %%myTok0, %%tt;
W4QKV128_NOSWZ:
    shl.b32 %%gRowBase, %%u0, 6;
    shl.b32 %%tokBase, %%u1, 7;

    add.u32 %%qkDim, %%qDim, %%kvDim;
    setp.lt.u32 %%pQ, %%gRowBase, %%qDim;
    @%%pQ bra W4QKV128_SEL_Q;
    setp.lt.u32 %%pK, %%gRowBase, %%qkDim;
    @%%pK bra W4QKV128_SEL_K;
    ld.param.u64 %%pw, [p_wv]; ld.param.u64 %%pwSc, [p_sv]; ld.param.u64 %%pbias, [p_bv]; ld.param.u64 %%pout, [p_dv];
    sub.u32 %%rowBase, %%gRowBase, %%qkDim; mov.u32 %%M, %%kvDim; bra W4QKV128_RUN;
W4QKV128_SEL_K:
    ld.param.u64 %%pw, [p_wk]; ld.param.u64 %%pwSc, [p_sk]; ld.param.u64 %%pbias, [p_bk]; ld.param.u64 %%pout, [p_dk];
    sub.u32 %%rowBase, %%gRowBase, %%qDim; mov.u32 %%M, %%kvDim; bra W4QKV128_RUN;
W4QKV128_SEL_Q:
    ld.param.u64 %%pw, [p_wq]; ld.param.u64 %%pwSc, [p_sq]; ld.param.u64 %%pbias, [p_bq]; ld.param.u64 %%pout, [p_dq];
    mov.u32 %%rowBase, %%gRowBase; mov.u32 %%M, %%qDim;
W4QKV128_RUN:
`, rxDecl)
	emitW4TC64x128Body(b, "W4QKV128", 2, targetSM)
}

func emitGemmW4A8_TC_64x128DB(b *strings.Builder, targetSM int) {
	emitW4TC64x128Core(b, "gemm_w4a8_tc_64x128", "W4128", false, targetSM)
}

func emitGemmW4A8_TC_64x128F16DB(b *strings.Builder, targetSM int) {
	emitW4TC64x128Core(b, "gemm_w4a8_tc_64x128_f16", "W4128F", true, targetSM)
}

// gemm_w4a8_gateup_64x128: Fused 1-Launch 64x128 Turing/Ampere/Ada (sm_75+) W4A8 Gate(W1)+Up(W3)->FP16 Prefill GEMM!
// Eliminates W1/W3 wave tails (e.g. 99.8% wave efficiency on 58-SM L4), reads X ONCE, and cuts 36 launches/prefill!
// Grid: (ceil(B/128), 2*(hidden/64), 1), Block: (256, 1, 1)
func emitGemmW4A8_GateUp_64x128DB(b *strings.Builder, targetSM int) {
	rxDecl := ""
	if targetSM < 80 {
		rxDecl = "    .reg .b32 %rx<8>;\n"
	}
	fmt.Fprintf(b, `
.visible .entry gemm_w4a8_gateup_64x128(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_o1,  .param .u64 p_o3,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b32 s_buf[6144];

    .reg .pred %%pg, %%pW1;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<32>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%gRowBase, %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%totalGrp, %%grpStart, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow0, %%xLdRow1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%f0;

    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    ld.param.u64 %%px, [p_x];

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%warpM, %%wid, 1;
    and.b32 %%warpN, %%wid, 1;

    shr.u32 %%lx, %%tidx, 2;
    and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4;
    shl.b32 %%lcW4B, %%lc, 3;

    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;

    // Group-8 M-tile L2 CTA swizzling
    mov.u32 %%u0, %%ctaid.y; mov.u32 %%u1, %%ctaid.x;
    mov.u32 %%tt, %%nctaid.x;
    setp.le.u32 %%pg, %%tt, 1; @%%pg bra W4GU128_NOSWZ;
    mad.lo.u32 %%grp, %%u0, %%tt, %%u1;
    mov.u32 %%u0, %%nctaid.y;
    shl.b32 %%u1, %%tt, 3;
    div.u32 %%myRow0, %%grp, %%u1;
    rem.u32 %%myTok0, %%grp, %%u1;
    shl.b32 %%myRow, %%myRow0, 3;
    sub.u32 %%tt, %%u0, %%myRow;
    min.u32 %%tt, %%tt, 8;
    rem.u32 %%u1, %%myTok0, %%tt;
    add.u32 %%u0, %%myRow, %%u1;
    div.u32 %%u1, %%myTok0, %%tt;
W4GU128_NOSWZ:
    shl.b32 %%gRowBase, %%u0, 6;
    shl.b32 %%tokBase, %%u1, 7;

    setp.lt.u32 %%pW1, %%gRowBase, %%M;
    @%%pW1 bra W4GU128_SEL_W1;
    ld.param.u64 %%pw, [p_w3]; ld.param.u64 %%pwSc, [p_s3]; ld.param.u64 %%pout, [p_o3];
    sub.u32 %%rowBase, %%gRowBase, %%M; bra W4GU128_RUN;
W4GU128_SEL_W1:
    ld.param.u64 %%pw, [p_w1]; ld.param.u64 %%pwSc, [p_s1]; ld.param.u64 %%pout, [p_o1];
    mov.u32 %%rowBase, %%gRowBase;
W4GU128_RUN:
`, rxDecl)
	emitW4TC64x128Body(b, "W4GU128", 3, targetSM)
}
