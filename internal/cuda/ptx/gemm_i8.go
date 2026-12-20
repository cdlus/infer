package ptx

import (
	"fmt"
	"strings"
)

func emitGemmI8PrefillKernels(b *strings.Builder, targetSM int) {
	emitQuantF32ToI8(b)
	emitRMSNormI8(b)
	emitSwiGLUI8IO(b)
	emitHad32F16ToI8(b)
	emitDequantQ8_0SOAToI8(b)
	emitDequantQ4KToI8(b)
	emitDequantQ6KAToI8(b)
	emitGemmI8_TC_128x128DB(b)
	emitGemmI8_TC_32x32DB(b)
	emitQuantI8ToW4G128(b)
	emitGemmW4A8_TC_64x32DB(b, targetSM)
	emitGemmW4A8_TC_64x16DB(b)
	emitGemmW4A8_QKV_64x16DB(b)
	emitGemmW4A8_GateUp_64x16DB(b)
	emitGemmW4A8_TC_64x64DB(b, targetSM)
	emitGemmW4A8_TC_64x64F16DB(b, targetSM)
	emitGemmW4A8_QKV_64x64DB(b, targetSM)
	emitGemmW4A8_GateUp_64x64DB(b, targetSM)
	emitGemmW4A8_Reg_16x8(b, targetSM)
	emitGemmW4A8_QKV_Reg_16x8(b, targetSM)
	emitGemmW4A8_GateUp_Reg_16x8(b, targetSM)
	emitGemmW4A8_Reg_16x16(b, targetSM)
	emitGemmW4A8_QKV_Reg_16x16(b, targetSM)
	emitGemmW4A8_GateUp_Reg_16x16(b, targetSM)
	emitGemmW4A8_Reg_16x32(b, targetSM)
	emitGemmW4A8_QKV_Reg_16x32(b, targetSM)
	emitGemmW4A8_GateUp_Reg_16x32(b, targetSM)
	emitGemmW4A8_Reg_16x64(b, targetSM)
	emitGemmW4A8_QKV_Reg_16x64(b, targetSM)
	emitGemmW4A8_GateUp_Reg_16x64(b, targetSM)
}

// emitI8TC32_Step_SM80 emits the Ampere/Ada (sm_80+/sm_89) 4x-larger mma.m16n8k32.s8 inner loop
// over a 64-element K-tile (ONLY 8 MMAs + 6 ldmatrix.x4 instead of 32 m8n8k16 + 8 ldmatrix!).
// emitI8TC32_Step_SM80 emits the Ampere/Ada (sm_80+/sm_89) double-buffered mma.m16n8k32.s8 inner loop
// over a 64-element K-tile, reusing dead %rw0..%rw3 as the 2nd B-fragment buffer (0 extra regs!)
// to hide SMEM->RF ldmatrix.x4 latency behind Tensor Core MMA execution.
func emitI8TC32_Step_SM80(b *strings.Builder, sw, sx string, stageWOff, stageXOff int, unpackToFB bool) {
	// kStep32 = 0: load A0, B0(n0 -> %fb), B1(n1 -> %rw) upfront
	if stageWOff == 0 {
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s];\n", sw)
	} else {
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s + %d];\n", sw, stageWOff)
	}
	if stageXOff == 0 {
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s];\n", sx)
	} else {
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s + %d];\n", sx, stageXOff)
	}
	fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%rw0, %%rw1, %%rw2, %%rw3}, [%s + %d];\n", sx, stageXOff+1024)
	b.WriteString(`    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c0, %c1, %c8,  %c9},  {%a0, %a1, %a2, %a3}, {%fb0, %fb1}, {%c0, %c1, %c8,  %c9};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c2, %c3, %c10, %c11}, {%a0, %a1, %a2, %a3}, {%fb2, %fb3}, {%c2, %c3, %c10, %c11};
`)
	// Prefetch kStep32 = 1 B0 into %fb while n1 MMAs execute on %rw!
	fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, 32; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%sAddr + %d];\n", sx, stageXOff)
	b.WriteString(`    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c4, %c5, %c12, %c13}, {%a0, %a1, %a2, %a3}, {%rw0, %rw1}, {%c4, %c5, %c12, %c13};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c6, %c7, %c14, %c15}, {%a0, %a1, %a2, %a3}, {%rw2, %rw3}, {%c6, %c7, %c14, %c15};
`)
	// kStep32 = 1: load A1 and B1(n1 -> %rw), then execute MMAs on preloaded %fb followed by %rw
	fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, 32; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%sAddr + %d];\n", sw, stageWOff)
	fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, 32; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sAddr + %d];\n", sx, stageXOff+1024)
	b.WriteString(`    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c0, %c1, %c8,  %c9},  {%a0, %a1, %a2, %a3}, {%fb0, %fb1}, {%c0, %c1, %c8,  %c9};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c2, %c3, %c10, %c11}, {%a0, %a1, %a2, %a3}, {%fb2, %fb3}, {%c2, %c3, %c10, %c11};
`)
	if unpackToFB {
		// %fb0..3 are now dead: interleave W4->INT8 unpack in the Tensor Core MMA shadow (0 extra regs)!
		b.WriteString(`    and.b32 %fb0, %p0, 0x0f0f0f0f; add.s32 %fb0, %fb0, 0x78787878; xor.b32 %fb0, %fb0, 0x80808080;
    shr.b32 %fb1, %p0, 4; and.b32 %fb1, %fb1, 0x0f0f0f0f; add.s32 %fb1, %fb1, 0x78787878; xor.b32 %fb1, %fb1, 0x80808080;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c4, %c5, %c12, %c13}, {%a0, %a1, %a2, %a3}, {%rw0, %rw1}, {%c4, %c5, %c12, %c13};
    and.b32 %fb2, %p1, 0x0f0f0f0f; add.s32 %fb2, %fb2, 0x78787878; xor.b32 %fb2, %fb2, 0x80808080;
    shr.b32 %fb3, %p1, 4; and.b32 %fb3, %fb3, 0x0f0f0f0f; add.s32 %fb3, %fb3, 0x78787878; xor.b32 %fb3, %fb3, 0x80808080;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c6, %c7, %c14, %c15}, {%a0, %a1, %a2, %a3}, {%rw2, %rw3}, {%c6, %c7, %c14, %c15};
`)
	} else {
		b.WriteString(`    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c4, %c5, %c12, %c13}, {%a0, %a1, %a2, %a3}, {%rw0, %rw1}, {%c4, %c5, %c12, %c13};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%c6, %c7, %c14, %c15}, {%a0, %a1, %a2, %a3}, {%rw2, %rw3}, {%c6, %c7, %c14, %c15};
`)
	}
}

// emitWarpHadamard32 applies an exact normalized 32x32 Walsh-Hadamard transform (H_32 / sqrt(32))
// across the 32 lanes of a warp in 5 shuffle-butterfly steps (QuaRot/SpinQuant outlier suppression!).
func emitWarpHadamard32(b *strings.Builder, val, tmp, hAdd, hSub, lane, hb, ph string) {
	for _, off := range []int{1, 2, 4, 8, 16} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %s, %s, %d, 31, 0xffffffff;
    and.b32 %s, %s, %d; setp.eq.u32 %s, %s, 0;
    add.f32 %s, %s, %s; sub.f32 %s, %s, %s;
    selp.f32 %s, %s, %s, %s;
`, tmp, val, off, hb, lane, off, ph, hb, hAdd, val, tmp, hSub, tmp, val, val, hAdd, hSub, ph)
	}
	fmt.Fprintf(b, "    mul.f32 %s, %s, 0f3E3504F3;\n", val, val) // 1 / sqrt(32) = 0.176776695
}

func emitWarpMaxF32(b *strings.Builder, v, tmp string) {
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %s, %s, %d, 31, 0xffffffff; max.f32 %s, %s, %s;\n", tmp, v, off, v, v, tmp)
	}
}

func emitPack4F32ToS8(b *strings.Builder, f0, f1, f2, f3, invS, dst string) {
	fmt.Fprintf(b, `    mul.f32 %s, %s, %s; min.f32 %s, %s, 0f42FE0000; max.f32 %s, %s, 0fC2FE0000; cvt.rni.s32.f32 %%q0, %s;
    mul.f32 %s, %s, %s; min.f32 %s, %s, 0f42FE0000; max.f32 %s, %s, 0fC2FE0000; cvt.rni.s32.f32 %%q1, %s;
    mul.f32 %s, %s, %s; min.f32 %s, %s, 0f42FE0000; max.f32 %s, %s, 0fC2FE0000; cvt.rni.s32.f32 %%q2, %s;
    mul.f32 %s, %s, %s; min.f32 %s, %s, 0f42FE0000; max.f32 %s, %s, 0fC2FE0000; cvt.rni.s32.f32 %%q3, %s;
    and.b32 %%q0, %%q0, 255; and.b32 %%q1, %%q1, 255; shl.b32 %%q1, %%q1, 8; or.b32 %%q0, %%q0, %%q1;
    and.b32 %%q2, %%q2, 255; shl.b32 %%q2, %%q2, 16; or.b32 %%q0, %%q0, %%q2;
    shl.b32 %%q3, %%q3, 24; or.b32 %s, %%q0, %%q3;
`,
		f0, f0, invS, f0, f0, f0, f0, f0,
		f1, f1, invS, f1, f1, f1, f1, f1,
		f2, f2, invS, f2, f2, f2, f2, f2,
		f3, f3, invS, f3, f3, f3, f3, f3, dst)
}

// emitStoreXGroupSum32 computes 8 * sum(xI8[group]) across a 32-lane warp (32 lanes x 4 bytes = 128 elems = 1 W4 group!)
// in ONE dp4a.s32.s32 + 5 warp shuffles and writes 1 int32 to dXScale + 4096 + (bidx*nGrp + (i>>5))*4.
// Enables Exact Unsigned-Nibble Zero-Offset W4A8: sum((u - 8) * x) === sum(u * x) - 8 * sum(x)!
func emitStoreXGroupSum32(b *strings.Builder, lbl string) {
	fmt.Fprintf(b, `    @!%%pGrp bra %s;
    dp4a.s32.s32 %%gsum, %%pk, %%ones, 0;
    shfl.sync.bfly.b32 %%gtmp, %%gsum, 16, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    shfl.sync.bfly.b32 %%gtmp, %%gsum,  8, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    shfl.sync.bfly.b32 %%gtmp, %%gsum,  4, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    shfl.sync.bfly.b32 %%gtmp, %%gsum,  2, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    shfl.sync.bfly.b32 %%gtmp, %%gsum,  1, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    setp.eq.u32 %%p1, %%lane, 0;
    @%%p1 shl.b32 %%gsum, %%gsum, 3;
    @%%p1 shr.u32 %%grp, %%i, 5;
    @%%p1 mad.lo.u32 %%grp, %%bidx, %%nGrp, %%grp;
    @%%p1 mul.wide.u32 %%off, %%grp, 4;
    @%%p1 add.u64 %%addr, %%pxSum, %%off;
    @%%p1 st.global.s32 [%%addr], %%gsum;
%s:
`, lbl, lbl)
}

// quant_f32_to_i8(float* x, s8* outI8, float* outScale, u32 K)
// Single-pass SMEM (K<=4096) per-token symmetric INT8 quantization (128-bit v4.f32 loads + packed b32 s8 stores!).
// Reads x ONCE from DRAM instead of twice -> 2x faster on B=8..64 decode!
// Grid: (B, 1, 1), Block: (256, 1, 1)
func emitQuantF32ToI8(b *strings.Builder) {
	b.WriteString(`
.visible .entry quant_f32_to_i8(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_K
) {
    .shared .align 16 .f32 s_x[4096]; // 16 KB SMEM -> 2-4 CTAs/SM, single DRAM pass for K<=4096!
    .shared .align 16 .f32 smem[8];
    .reg .pred %p<3>, %pSmem, %pGrp;
    .reg .b32 %q<4>, %pk, %ones;
    .reg .s32 %gsum, %gtmp;
    .reg .u32 %tidx, %wid, %lane, %bidx, %K, %K4, %nGrp, %grp, %i, %u0;
    .reg .u64 %px, %pout, %psc, %pxSum, %off, %addr, %sbase, %sxbase, %saddr;
    .reg .f32 %mx, %tmp, %v0, %v1, %v2, %v3, %a0, %a1, %a2, %a3, %scale, %invS;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %psc, [p_scale]; ld.param.u32 %K, [p_K];
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31; mov.u32 %bidx, %ctaid.x;
    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %addr, %off, 2; add.u64 %px, %px, %addr;
    add.u64 %pout, %pout, %off;
    shr.u32 %K4, %K, 2;
    shr.u32 %nGrp, %K, 7;
    and.b32 %u0, %K, 127; setp.eq.u32 %pGrp, %u0, 0;
    add.u64 %pxSum, %psc, 4096;
    mov.b32 %ones, 0x01010101;
    setp.le.u32 %pSmem, %K, 4096;
    mov.u64 %sxbase, s_x;

    mov.f32 %mx, 0f00000000; mov.u32 %i, %tidx;
QI8_MX:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra QI8_MX_END;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %px, %off;
    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    @%pSmem add.u64 %saddr, %sxbase, %off;
    @%pSmem st.shared.v4.f32 [%saddr], {%v0, %v1, %v2, %v3};
    abs.f32 %a0, %v0; abs.f32 %a1, %v1; abs.f32 %a2, %v2; abs.f32 %a3, %v3;
    max.f32 %a0, %a0, %a1; max.f32 %a2, %a2, %a3; max.f32 %a0, %a0, %a2; max.f32 %mx, %mx, %a0;
    add.u32 %i, %i, 256; bra QI8_MX;
QI8_MX_END:
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %saddr, %sbase, %off; @%p0 st.shared.f32 [%saddr], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra QI8_WAIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %saddr, %sbase, %off; @%p1 ld.shared.f32 %mx, [%saddr];
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra QI8_WAIT;
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 div.rn.f32 %scale, %mx, 0f42FE0000;
    @%p2 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
QI8_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
    mov.u32 %i, %tidx;
QI8_WR:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra QI8_DONE;
    mul.wide.u32 %off, %i, 16;
    @%pSmem add.u64 %addr, %sxbase, %off; @%pSmem ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    @!%pSmem add.u64 %addr, %px, %off; @!%pSmem ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
`)
	emitPack4F32ToS8(b, "%v0", "%v1", "%v2", "%v3", "%invS", "%pk")
	b.WriteString(`    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;
`)
	emitStoreXGroupSum32(b, "QI8_GS")
	b.WriteString(`    add.u32 %i, %i, 256; bra QI8_WR;
QI8_DONE:
    ret;
}
`)
}

// rmsnorm_i8_f32(float* x, float* w, s8* outI8, float* outScale, u32 K, float eps, u32 addOne)
// Single-pass SMEM (K<=4096) fused vectorized RMSNorm + per-token symmetric INT8 quantization!
// Reads x & w ONCE from DRAM (zero second pass!), merges ss & mx into ONE bar.sync -> 2x faster!
// Grid: (B, 1, 1), Block: (256, 1, 1)
func emitRMSNormI8(b *strings.Builder) {
	b.WriteString(`
.visible .entry rmsnorm_i8_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_K,
    .param .f32 p_eps,
    .param .u32 p_addOne
) {
    .shared .align 16 .f32 s_xw[4096]; // 16 KB SMEM -> caches x[i]*w[i] so Pass 2 has 0 DRAM reads!
    .shared .align 16 .f32 smem[16];   // [0..7]=ss, [8..15]=mx -> single bar.sync!
    .reg .pred %p<4>, %pSmem, %pGrp;
    .reg .b32 %q<4>, %pk, %ones;
    .reg .s32 %gsum, %gtmp;
    .reg .u32 %tidx, %wid, %lane, %bidx, %K, %K4, %nGrp, %grp, %i, %addOne, %u0;
    .reg .u64 %px, %pw, %pout, %psc, %pxSum, %off, %addr, %sbase, %sxw, %saddr;
    .reg .f32 %eps, %ss, %mx, %tmp, %invRms, %one, %scale, %invS;
    .reg .f32 %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %a0, %a1, %a2, %a3;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out]; ld.param.u64 %psc, [p_scale];
    ld.param.u32 %K, [p_K]; ld.param.f32 %eps, [p_eps]; ld.param.u32 %addOne, [p_addOne];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31; mov.u32 %bidx, %ctaid.x;
    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %addr, %off, 2; add.u64 %px, %px, %addr;
    add.u64 %pout, %pout, %off;
    shr.u32 %K4, %K, 2;
    shr.u32 %nGrp, %K, 7;
    and.b32 %u0, %K, 127; setp.eq.u32 %pGrp, %u0, 0;
    add.u64 %pxSum, %psc, 4096;
    mov.b32 %ones, 0x01010101;
    mov.f32 %one, 0f3F800000;
    setp.ne.u32 %p2, %addOne, 0;
    setp.le.u32 %pSmem, %K, 4096;
    mov.u64 %sxw, s_xw;

    // Pass 1: compute sum-of-squares, max(|x*w|), AND cache x*w in s_xw in ONE DRAM read!
    mov.f32 %ss, 0f00000000; mov.f32 %mx, 0f00000000; mov.u32 %i, %tidx;
RNI8_P1:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra RNI8_P1_END;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %px, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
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
    add.u32 %i, %i, 256; bra RNI8_P1;
RNI8_P1_END:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %saddr, %sbase, %off;
    @%p0 st.shared.f32 [%saddr], %ss;
    @%p0 st.shared.f32 [%saddr + 32], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra RNI8_WAIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %ss, 0f00000000; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %saddr, %sbase, %off;
    @%p1 ld.shared.f32 %ss, [%saddr];
    @%p1 ld.shared.f32 %mx, [%saddr + 32];
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra RNI8_WAIT;
    cvt.rn.f32.u32 %tmp, %K; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    setp.gt.f32 %p3, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p3 mul.f32 %tmp, %mx, %invRms;
    @%p3 div.rn.f32 %scale, %tmp, 0f42FE0000;
    @%p3 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
RNI8_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
    mov.u32 %i, %tidx;
    @!%pSmem bra RNI8_WR_G;
RNI8_WR_S:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra RNI8_DONE;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %sxw, %off;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
`)
	emitPack4F32ToS8(b, "%v0", "%v1", "%v2", "%v3", "%invS", "%pk")
	b.WriteString(`    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;
`)
	emitStoreXGroupSum32(b, "RNI8_GS1")
	b.WriteString(`    add.u32 %i, %i, 256; bra RNI8_WR_S;
RNI8_WR_G:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra RNI8_DONE;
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
	emitStoreXGroupSum32(b, "RNI8_GS2")
	b.WriteString(`    add.u32 %i, %i, 256; bra RNI8_WR_G;
RNI8_DONE:
    ret;
}
`)
}

// swiglu_i8_io(f16* gate, f16* up, s8* outI8, float* outScale, u32 hidden)
// Single-pass SMEM + 32-bit coalesced store FP16-in SwiGLU + online H_32/sqrt(32) -> per-token INT8!
// For K <= 12288 (24KB SMEM = 2 CTAs/SM), reads gate/up ONCE and runs SwiGLU+Hadamard ONCE (4x faster than 2-pass!).
// Falls back cleanly to 2-pass for K > 12288.
// Grid: (B, 1, 1), Block: (256, 1, 1)
func emitSwiGLUI8IO(b *strings.Builder) {
	b.WriteString(`
.visible .entry swiglu_i8_io(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_K
) {
    .shared .align 16 .b16 s_rot[12288]; // 24 KB -> 2 CTAs/SM on sm_75, 4 CTAs/SM on sm_89!
    .shared .align 16 .f32 smem[8];
    .reg .pred %p<4>, %pFast, %pVec, %pGrp, %pAct;
    .reg .b16 %hg, %hu, %hr0, %hr1;
    .reg .b32 %q<4>, %pk, %pk0, %pk1, %pk2, %pk3, %h01, %h23, %g01, %g23, %g45, %g67, %u01, %u23, %u45, %u67, %ones;
    .reg .s32 %qs, %gsum, %gtmp;
    .reg .u32 %tidx, %wid, %lane, %bidx, %K, %K4, %K16, %K16A, %nBlk, %nChunk, %nGrp, %grp, %sub, %blk, %elem, %hb, %i;
    .reg .u64 %pg, %pu, %po, %psc, %pxSum, %off, %addr, %sbase, %saddr, %srot;
    .reg .f32 %gv, %uv, %e, %sig, %mx, %tmp, %hAdd, %hSub, %av, %scale, %invS;
    .reg .f32 %f0, %f1, %f2, %f3, %v<8>, %t<8>;

    ld.param.u64 %pg, [p_gate]; ld.param.u64 %pu, [p_up]; ld.param.u64 %po, [p_out];
    ld.param.u64 %psc, [p_scale]; ld.param.u32 %K, [p_K];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31; mov.u32 %bidx, %ctaid.x;
    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %addr, %off, 1; add.u64 %pg, %pg, %addr; add.u64 %pu, %pu, %addr;
    add.u64 %po, %po, %off;
    shr.u32 %nBlk, %K, 5;
    shr.u32 %nChunk, %K, 8;
    shr.u32 %K4, %K, 2;
    shr.u32 %K16, %K, 4;
    add.u32 %K16A, %K16, 31; and.b32 %K16A, %K16A, 0xffffffe0;
    shr.u32 %nGrp, %K, 7;
    and.b32 %hb, %K, 127; setp.eq.u32 %pGrp, %hb, 0;
    add.u64 %pxSum, %psc, 4096;
    mov.b32 %ones, 0x01010101;
    setp.le.u32 %pFast, %K, 12288;
    and.b32 %hb, %K, 255;
    setp.eq.and.u32 %pVec, %hb, 0, %pFast;
    mov.u64 %srot, s_rot;

    mov.f32 %mx, 0f00000000;
    @!%pVec bra SWI8_SCALAR_P1;

    // 128-bit Vectorized Fast Path (K % 256 == 0 && K <= 12288):
    // 8x contiguous FP16 loads (ld.global.nc.v4.b32) + exact H_32 = H_4 (2 shfls) x H_8 (0 shfls in-register!)
    // + 128-bit coalesced st.shared.v4.b32 + 128-bit coalesced st.global.v4.b32 (16x INT8/store)!
    mov.u32 %blk, %wid;
SWI8_VP1:
    setp.ge.u32 %p0, %blk, %nChunk; @%p0 bra SWI8_P1_END;
    shl.b32 %elem, %blk, 8; shl.b32 %i, %lane, 3; add.u32 %elem, %elem, %i;
    mul.wide.u32 %off, %elem, 2;
    add.u64 %addr, %pg, %off; ld.global.nc.v4.b32 {%g01, %g23, %g45, %g67}, [%addr];
    add.u64 %addr, %pu, %off; ld.global.nc.v4.b32 {%u01, %u23, %u45, %u67}, [%addr];
`)
	// Unpack 8x FP16 pairs and compute SiLU(g)*u -> %v0..%v7
	gRegs := [4]string{"%g01", "%g23", "%g45", "%g67"}
	uRegs := [4]string{"%u01", "%u23", "%u45", "%u67"}
	for p := 0; p < 4; p++ {
		vLo, vHi := p*2, p*2+1
		fmt.Fprintf(b, `    mov.b32 {%%hg, %%hr0}, %s; mov.b32 {%%hu, %%hr1}, %s;
    cvt.f32.f16 %%gv, %%hg; cvt.f32.f16 %%uv, %%hu;
    neg.f32 %%e, %%gv; mul.f32 %%e, %%e, 0f3FB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e;
    mul.f32 %%gv, %%gv, %%sig; mul.f32 %%v%d, %%gv, %%uv;
    cvt.f32.f16 %%gv, %%hr0; cvt.f32.f16 %%uv, %%hr1;
    neg.f32 %%e, %%gv; mul.f32 %%e, %%e, 0f3FB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e;
    mul.f32 %%gv, %%gv, %%sig; mul.f32 %%v%d, %%gv, %%uv;
`, gRegs[p], uRegs[p], vLo, vHi)
	}
	// Exact in-register H_8 (XOR masks 1, 2, 4 — zero shuffles!)
	b.WriteString(`    add.f32 %t0, %v0, %v1; sub.f32 %t1, %v0, %v1; add.f32 %t2, %v2, %v3; sub.f32 %t3, %v2, %v3;
    add.f32 %t4, %v4, %v5; sub.f32 %t5, %v4, %v5; add.f32 %t6, %v6, %v7; sub.f32 %t7, %v6, %v7;
    add.f32 %v0, %t0, %t2; sub.f32 %v2, %t0, %t2; add.f32 %v1, %t1, %t3; sub.f32 %v3, %t1, %t3;
    add.f32 %v4, %t4, %t6; sub.f32 %v6, %t4, %t6; add.f32 %v5, %t5, %t7; sub.f32 %v7, %t5, %t7;
    add.f32 %t0, %v0, %v4; sub.f32 %t4, %v0, %v4; add.f32 %t1, %v1, %v5; sub.f32 %t5, %v1, %v5;
    add.f32 %t2, %v2, %v6; sub.f32 %t6, %v2, %v6; add.f32 %t3, %v3, %v7; sub.f32 %t7, %v3, %v7;
`)
	// Exact 2-stage H_4 across 4 neighboring lanes (XOR 1 = elem +/-8, XOR 2 = elem +/-16)
	b.WriteString("    and.b32 %hb, %lane, 1; setp.ne.u32 %p3, %hb, 0;\n")
	for k := 0; k < 8; k++ {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%tmp, %%t%d, 1, 31, 0xffffffff; add.f32 %%hAdd, %%t%d, %%tmp; sub.f32 %%hSub, %%tmp, %%t%d; selp.f32 %%v%d, %%hSub, %%hAdd, %%p3;\n", k, k, k, k)
	}
	b.WriteString("    and.b32 %hb, %lane, 2; setp.ne.u32 %p3, %hb, 0;\n")
	for k := 0; k < 8; k++ {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%tmp, %%v%d, 2, 31, 0xffffffff; add.f32 %%hAdd, %%v%d, %%tmp; sub.f32 %%hSub, %%tmp, %%v%d; selp.f32 %%v%d, %%hSub, %%hAdd, %%p3;\n", k, k, k, k)
	}
	// Normalize by 1/sqrt(32) = 0.176776695 (0f3E3504F3), update max(|v|), pack & 128-bit store to SMEM!
	for k := 0; k < 8; k++ {
		fmt.Fprintf(b, "    mul.f32 %%v%d, %%v%d, 0f3E3504F3; abs.f32 %%av, %%v%d; max.f32 %%mx, %%mx, %%av;\n", k, k, k)
	}
	for p := 0; p < 4; p++ {
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%hr0, %%v%d; cvt.rn.f16.f32 %%hr1, %%v%d; mov.b32 %s, {%%hr0, %%hr1};\n", p*2, p*2+1, gRegs[p])
	}
	b.WriteString(`    add.u64 %addr, %srot, %off; st.shared.v4.b32 [%addr], {%g01, %g23, %g45, %g67};
    add.u32 %blk, %blk, 8; bra SWI8_VP1;

SWI8_SCALAR_P1:
    mov.u32 %blk, %wid;
SWI8_P1:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra SWI8_P1_END;
    shl.b32 %elem, %blk, 5; add.u32 %elem, %elem, %lane;
    mul.wide.u32 %off, %elem, 2;
    add.u64 %addr, %pg, %off; ld.global.b16 %hg, [%addr]; cvt.f32.f16 %gv, %hg;
    add.u64 %addr, %pu, %off; ld.global.b16 %hu, [%addr]; cvt.f32.f16 %uv, %hu;
    neg.f32 %e, %gv; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %gv, %gv, %sig; mul.f32 %gv, %gv, %uv;
`)
	emitWarpHadamard32(b, "%gv", "%tmp", "%hAdd", "%hSub", "%lane", "%hb", "%p3")
	b.WriteString(`    abs.f32 %av, %gv; max.f32 %mx, %mx, %av;
    @%pFast cvt.rn.f16.f32 %hr0, %gv;
    @%pFast add.u64 %addr, %srot, %off;
    @%pFast st.shared.b16 [%addr], %hr0;
    add.u32 %blk, %blk, 8; bra SWI8_P1;
SWI8_P1_END:
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %saddr, %sbase, %off; @%p0 st.shared.f32 [%saddr], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra SWI8_WAIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %saddr, %sbase, %off; @%p1 ld.shared.f32 %mx, [%saddr];
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra SWI8_WAIT;
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 div.rn.f32 %scale, %mx, 0f42FE0000;
    @%p2 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
SWI8_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
    @!%pFast bra SWI8_FB_INIT;
    @!%pVec bra SWI8_FAST_INIT;

    // 128-bit Vectorized Store Path: read 16x FP16 (2x ld.shared.v4.b32) -> pack 16x INT8 -> 1x st.global.v4.b32 + 8-lane xSum8!
    mov.u32 %i, %tidx;
SWI8_VFAST:
    setp.ge.u32 %p0, %i, %K16A; @%p0 bra SWI8_DONE;
    setp.lt.u32 %pAct, %i, %K16;
    mov.s32 %gsum, 0;
    @!%pAct bra SWI8_VGS;
    mul.wide.u32 %off, %i, 32; add.u64 %addr, %srot, %off;
    ld.shared.v4.b32 {%g01, %g23, %g45, %g67}, [%addr];
    ld.shared.v4.b32 {%u01, %u23, %u45, %u67}, [%addr + 16];
`)
	pkRegs := [4]string{"%pk0", "%pk1", "%pk2", "%pk3"}
	srcPairs := [4][2]string{{"%g01", "%g23"}, {"%g45", "%g67"}, {"%u01", "%u23"}, {"%u45", "%u67"}}
	for p := 0; p < 4; p++ {
		fmt.Fprintf(b, `    mov.b32 {%%hr0, %%hr1}, %s; cvt.f32.f16 %%f0, %%hr0; cvt.f32.f16 %%f1, %%hr1;
    mov.b32 {%%hr0, %%hr1}, %s; cvt.f32.f16 %%f2, %%hr0; cvt.f32.f16 %%f3, %%hr1;
`, srcPairs[p][0], srcPairs[p][1])
		emitPack4F32ToS8(b, "%f0", "%f1", "%f2", "%f3", "%invS", pkRegs[p])
	}
	b.WriteString(`    mul.wide.u32 %off, %i, 16; add.u64 %addr, %po, %off; st.global.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
    dp4a.s32.s32 %gsum, %pk0, %ones, 0;
    dp4a.s32.s32 %gsum, %pk1, %ones, %gsum;
    dp4a.s32.s32 %gsum, %pk2, %ones, %gsum;
    dp4a.s32.s32 %gsum, %pk3, %ones, %gsum;
SWI8_VGS:
    shfl.sync.bfly.b32 %gtmp, %gsum, 4, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    shfl.sync.bfly.b32 %gtmp, %gsum, 2, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    shfl.sync.bfly.b32 %gtmp, %gsum, 1, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    and.b32 %hb, %lane, 7;
    setp.eq.and.u32 %p1, %hb, 0, %pAct;
    @%p1 shl.b32 %gsum, %gsum, 3;
    @%p1 shr.u32 %grp, %i, 3;
    @%p1 mad.lo.u32 %grp, %bidx, %nGrp, %grp;
    @%p1 mul.wide.u32 %off, %grp, 4;
    @%p1 add.u64 %addr, %pxSum, %off;
    @%p1 st.global.s32 [%addr], %gsum;
    add.u32 %i, %i, 256; bra SWI8_VFAST;

SWI8_FAST_INIT:
    mov.u32 %i, %tidx;
SWI8_FAST:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra SWI8_DONE;
    mul.wide.u32 %off, %i, 8; add.u64 %addr, %srot, %off;
    ld.shared.v2.b32 {%h01, %h23}, [%addr];
    mov.b32 {%hr0, %hr1}, %h01; cvt.f32.f16 %f0, %hr0; cvt.f32.f16 %f1, %hr1;
    mov.b32 {%hr0, %hr1}, %h23; cvt.f32.f16 %f2, %hr0; cvt.f32.f16 %f3, %hr1;
`)
	emitPack4F32ToS8(b, "%f0", "%f1", "%f2", "%f3", "%invS", "%pk")
	b.WriteString(`    mul.wide.u32 %off, %i, 4; add.u64 %addr, %po, %off; st.global.b32 [%addr], %pk;
`)
	emitStoreXGroupSum32(b, "SWI8_FGS")
	b.WriteString(`    add.u32 %i, %i, 256; bra SWI8_FAST;

SWI8_FB_INIT:
    @!%pGrp bra SWI8_WR_RAW;
    mov.u32 %grp, %wid;
SWI8_FB_G:
    setp.ge.u32 %p0, %grp, %nGrp; @%p0 bra SWI8_DONE;
    mov.s32 %gsum, 0;
    mov.u32 %sub, 0;
SWI8_FB_SUB:
    setp.ge.u32 %p0, %sub, 4; @%p0 bra SWI8_FB_SUM;
    shl.b32 %blk, %grp, 2; add.u32 %blk, %blk, %sub;
    shl.b32 %elem, %blk, 5; add.u32 %elem, %elem, %lane;
    mul.wide.u32 %off, %elem, 2;
    add.u64 %addr, %pg, %off; ld.global.b16 %hg, [%addr]; cvt.f32.f16 %gv, %hg;
    add.u64 %addr, %pu, %off; ld.global.b16 %hu, [%addr]; cvt.f32.f16 %uv, %hu;
    neg.f32 %e, %gv; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %gv, %gv, %sig; mul.f32 %gv, %gv, %uv;
`)
	emitWarpHadamard32(b, "%gv", "%tmp", "%hAdd", "%hSub", "%lane", "%hb", "%p3")
	b.WriteString(`    mul.f32 %gv, %gv, %invS; min.f32 %gv, %gv, 0f42FE0000; max.f32 %gv, %gv, 0fC2FE0000; cvt.rni.s32.f32 %qs, %gv;
    cvt.u64.u32 %off, %elem; add.u64 %addr, %po, %off; st.global.s8 [%addr], %qs;
    add.s32 %gsum, %gsum, %qs;
    add.u32 %sub, %sub, 1; bra SWI8_FB_SUB;
SWI8_FB_SUM:
    shfl.sync.bfly.b32 %gtmp, %gsum, 16, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    shfl.sync.bfly.b32 %gtmp, %gsum,  8, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    shfl.sync.bfly.b32 %gtmp, %gsum,  4, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    shfl.sync.bfly.b32 %gtmp, %gsum,  2, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    shfl.sync.bfly.b32 %gtmp, %gsum,  1, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    setp.eq.u32 %p1, %lane, 0;
    @%p1 shl.b32 %gsum, %gsum, 3;
    @%p1 mad.lo.u32 %blk, %bidx, %nGrp, %grp;
    @%p1 mul.wide.u32 %off, %blk, 4;
    @%p1 add.u64 %addr, %pxSum, %off;
    @%p1 st.global.s32 [%addr], %gsum;
    add.u32 %grp, %grp, 8; bra SWI8_FB_G;

SWI8_WR_RAW:
    mov.u32 %blk, %wid;
SWI8_WR:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra SWI8_DONE;
    shl.b32 %elem, %blk, 5; add.u32 %elem, %elem, %lane;
    mul.wide.u32 %off, %elem, 2;
    add.u64 %addr, %pg, %off; ld.global.b16 %hg, [%addr]; cvt.f32.f16 %gv, %hg;
    add.u64 %addr, %pu, %off; ld.global.b16 %hu, [%addr]; cvt.f32.f16 %uv, %hu;
    neg.f32 %e, %gv; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %gv, %gv, %sig; mul.f32 %gv, %gv, %uv;
`)
	emitWarpHadamard32(b, "%gv", "%tmp", "%hAdd", "%hSub", "%lane", "%hb", "%p3")
	b.WriteString(`    mul.f32 %gv, %gv, %invS; min.f32 %gv, %gv, 0f42FE0000; max.f32 %gv, %gv, 0fC2FE0000; cvt.rni.s32.f32 %qs, %gv;
    cvt.u64.u32 %off, %elem; add.u64 %addr, %po, %off; st.global.s8 [%addr], %qs;
    add.u32 %blk, %blk, 8; bra SWI8_WR;
SWI8_DONE:
    ret;
}
`)
}

// had32_f16_to_i8(f16* wF16, s8* outI8, float* outScale, u32 M, u32 K)
// Offline load-time QuaRot/SpinQuant H_32 rotation + per-row INT8 quantization for w2 (works for ANY dtype!).
// Grid: (M, 1, 1), Block: (128, 1, 1) -> 4 warps/row!
func emitHad32F16ToI8(b *strings.Builder) {
	b.WriteString(`
.visible .entry had32_f16_to_i8(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .shared .align 4 .f32 smem[4];
    .reg .pred %p<4>;
    .reg .b16 %hw;
    .reg .s32 %qs;
    .reg .u32 %tidx, %wid, %lane, %row, %M, %K, %nBlk, %blk, %elem, %hb;
    .reg .u64 %pw, %pout, %psc, %off, %addr, %sbase, %saddr;
    .reg .f32 %v, %av, %mx, %tmp, %hAdd, %hSub, %scale, %invS;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out]; ld.param.u64 %psc, [p_scale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %M; @%p0 bra H32I8_DONE;
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %nBlk, %K, 5;

    mul.wide.u32 %off, %row, %K;
    shl.b64 %addr, %off, 1; add.u64 %pw, %pw, %addr;
    add.u64 %pout, %pout, %off;

    mov.f32 %mx, 0f00000000; mov.u32 %blk, %wid;
H32I8_P1:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra H32I8_P1_END;
    shl.b32 %elem, %blk, 5; add.u32 %elem, %elem, %lane;
    mul.wide.u32 %off, %elem, 2; add.u64 %addr, %pw, %off;
    ld.global.b16 %hw, [%addr]; cvt.f32.f16 %v, %hw;
`)
	emitWarpHadamard32(b, "%v", "%tmp", "%hAdd", "%hSub", "%lane", "%hb", "%p3")
	b.WriteString(`    abs.f32 %av, %v; max.f32 %mx, %mx, %av;
    add.u32 %blk, %blk, 4; bra H32I8_P1;
H32I8_P1_END:
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %saddr, %sbase, %off; @%p0 st.shared.f32 [%saddr], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra H32I8_WAIT;
    setp.lt.u32 %p1, %lane, 4; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %saddr, %sbase, %off; @%p1 ld.shared.f32 %mx, [%saddr];
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra H32I8_WAIT;
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 div.rn.f32 %scale, %mx, 0f42FE0000;
    @%p2 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
H32I8_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];

    mov.u32 %blk, %wid;
H32I8_P2:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra H32I8_DONE;
    shl.b32 %elem, %blk, 5; add.u32 %elem, %elem, %lane;
    mul.wide.u32 %off, %elem, 2; add.u64 %addr, %pw, %off;
    ld.global.b16 %hw, [%addr]; cvt.f32.f16 %v, %hw;
`)
	emitWarpHadamard32(b, "%v", "%tmp", "%hAdd", "%hSub", "%lane", "%hb", "%p3")
	b.WriteString(`    mul.f32 %v, %v, %invS; min.f32 %v, %v, 0f42FE0000; max.f32 %v, %v, 0fC2FE0000; cvt.rni.s32.f32 %qs, %v;
    cvt.u64.u32 %off, %elem; add.u64 %addr, %pout, %off; st.global.s8 [%addr], %qs;
    add.u32 %blk, %blk, 4; bra H32I8_P2;
H32I8_DONE:
    ret;
}
`)
}

// dequant_q8_0_soa_to_i8(u8* w, s8* outI8, float* outScale, u32 M, u32 K)
// Converts Q8_0_SOA (1 scale/32) -> per-row symmetric INT8 + rowScale[M] (half the write traffic of FP16!).
// Grid: (M, 1, 1), Block: (128, 1, 1) -> 1 CTA per row, 4 warps!
func emitDequantQ8_0SOAToI8(b *strings.Builder) {
	b.WriteString(`
.visible .entry dequant_q8_0_soa_to_i8(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .shared .align 4 .f32 smem[4];
    .reg .pred %p<3>;
    .reg .b16 %hd;
    .reg .b32 %v, %q<4>, %pk;
    .reg .s32 %bi0, %bi1, %bi2, %bi3;
    .reg .u32 %tidx, %wid, %lane, %row, %M, %K, %nBlk, %rowStride, %blk, %nWords, %wIdx;
    .reg .u64 %pw, %pout, %psc, %qsBase, %off, %addr, %sbase, %saddr;
    .reg .f32 %d, %mx, %tmp, %scale, %invS, %f0, %f1, %f2, %f3;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out]; ld.param.u64 %psc, [p_scale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %M; @%p0 bra DQ8I8_DONE;
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;

    shr.u32 %nBlk, %K, 5;
    // Per-row Q8_0_SOA layout: rowStride = align16(nBlk * 34); [0..K-1] = qs (s8), [K..K+nBlk*2-1] = scales (f16)
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    mul.wide.u32 %off, %row, %rowStride; add.u64 %qsBase, %pw, %off;
    cvt.u64.u32 %off, %K; add.u64 %pw, %qsBase, %off; // %pw now points to this row's f16 scales!
    mul.wide.u32 %off, %row, %K; add.u64 %pout, %pout, %off;

    // Pass 1: find max(|d_blk|) across row (upper bound = max(|d_blk|) * 127 -> exact & touches only scales!)
    mov.f32 %mx, 0f00000000; mov.u32 %blk, %tidx;
DQ8I8_P1:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra DQ8I8_P1_END;
    mul.wide.u32 %off, %blk, 2; add.u64 %addr, %pw, %off;
    ld.global.b16 %hd, [%addr]; cvt.f32.f16 %d, %hd; abs.f32 %d, %d;
    max.f32 %mx, %mx, %d;
    add.u32 %blk, %blk, 128; bra DQ8I8_P1;
DQ8I8_P1_END:
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %saddr, %sbase, %off; @%p0 st.shared.f32 [%saddr], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra DQ8I8_WAIT;
    setp.lt.u32 %p1, %lane, 4; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %saddr, %sbase, %off; @%p1 ld.shared.f32 %mx, [%saddr];
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra DQ8I8_WAIT;
    // rowScale = max(|d_blk|), so rescaled int8 = round(q * (d_blk / rowScale)) in [-127, 127]!
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 mov.f32 %scale, %mx;
    @%p2 div.rn.f32 %invS, 0f3F800000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
DQ8I8_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];

    // Pass 2: rescale 4 int8s per thread per step (coalesced b32 reads & writes!)
    shr.u32 %nWords, %K, 2;
    mov.u32 %wIdx, %tidx;
DQ8I8_P2:
    setp.ge.u32 %p0, %wIdx, %nWords; @%p0 bra DQ8I8_DONE;
    shr.u32 %blk, %wIdx, 3; // 8 words (32 bytes) per block
    mul.wide.u32 %off, %blk, 2; add.u64 %addr, %pw, %off;
    ld.global.b16 %hd, [%addr]; cvt.f32.f16 %d, %hd; mul.f32 %d, %d, %invS;
    mul.wide.u32 %off, %wIdx, 4; add.u64 %addr, %qsBase, %off;
    ld.global.b32 %v, [%addr];
    bfe.s32 %bi0, %v, 0, 8;  cvt.rn.f32.s32 %f0, %bi0;
    bfe.s32 %bi1, %v, 8, 8;  cvt.rn.f32.s32 %f1, %bi1;
    bfe.s32 %bi2, %v, 16, 8; cvt.rn.f32.s32 %f2, %bi2;
    bfe.s32 %bi3, %v, 24, 8; cvt.rn.f32.s32 %f3, %bi3;
`)
	emitPack4F32ToS8(b, "%f0", "%f1", "%f2", "%f3", "%d", "%pk")
	b.WriteString(`    add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;
    add.u32 %wIdx, %wIdx, 128; bra DQ8I8_P2;
DQ8I8_DONE:
    ret;
}
`)
}

// dequant_q4_k_to_i8(u8* w, s8* outI8, float* outScale, u32 M, u32 K)
// Converts Q4_K (4.5 bpw) -> per-row symmetric INT8 + rowScale[M] (2x less write traffic than FP16!).
// Grid: (M, 1, 1), Block: (128, 1, 1) -> 4 warps/row, Pass 1 scans sub-block max bounds, Pass 2 writes coalesced b32 s8!
func emitDequantQ4KToI8(b *strings.Builder) {
	b.WriteString(`
.visible .entry dequant_q4_k_to_i8(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .shared .align 4 .f32 smem[4];
    .reg .pred %p<4>;
    .reg .b16 %hd, %hdmin;
    .reg .b32 %qw, %q<4>, %pk;
    .reg .u32 %tidx, %wid, %lane, %row, %M, %K, %nSB, %sb, %chunk, %inC, %sub, %isHi, %u0, %u1, %sh;
    .reg .u32 %scW0, %scW1, %scW2, %b0, %b1, %b2, %sc, %mn, %n0, %n1, %n2, %n3;
    .reg .u64 %pw, %pout, %psc, %bp, %off, %addr, %sbase, %saddr;
    .reg .f32 %d, %dmin, %ds, %dm, %mx, %tmp, %scale, %invS, %f0, %f1, %f2, %f3;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out]; ld.param.u64 %psc, [p_scale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %M; @%p0 bra DQ4KI8_DONE;
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %nSB, %K, 8;

    mul.wide.u32 %off, %row, %nSB; mul.lo.u64 %off, %off, 144; add.u64 %pw, %pw, %off;
    mul.wide.u32 %off, %row, %K; add.u64 %pout, %pout, %off;

    // Pass 1: exact row max bound from sub-block scales: max(|d*sc*15 - dmin*mn|, |dmin*mn|) -> touches ONLY 16B header/SB!
    mov.f32 %mx, 0f00000000;
    mov.u32 %sb, %wid;
DQ4KI8_P1:
    setp.ge.u32 %p0, %sb, %nSB; @%p0 bra DQ4KI8_P1_END;
    mul.wide.u32 %off, %sb, 144; add.u64 %bp, %pw, %off;
    // Lanes 0..7 each inspect 1 of the 8 sub-blocks (sub = lane & 7)
    setp.lt.u32 %p1, %lane, 8; @!%p1 bra DQ4KI8_P1_NEXT;
    ld.global.b16 %hd, [%bp]; cvt.f32.f16 %d, %hd;
    ld.global.b16 %hdmin, [%bp + 2]; cvt.f32.f16 %dmin, %hdmin;
    ld.global.u32 %scW0, [%bp + 4]; ld.global.u32 %scW1, [%bp + 8]; ld.global.u32 %scW2, [%bp + 12];
    setp.lt.u32 %p2, %lane, 4;
    @%p2 shl.b32 %sh, %lane, 3;
    @%p2 shr.u32 %sc, %scW0, %sh; @%p2 and.b32 %sc, %sc, 63;
    @%p2 shr.u32 %mn, %scW1, %sh; @%p2 and.b32 %mn, %mn, 63;
    @!%p2 sub.u32 %u0, %lane, 4; @!%p2 shl.b32 %sh, %u0, 3;
    @!%p2 shr.u32 %b0, %scW2, %sh; @!%p2 and.b32 %sc, %b0, 15; @!%p2 shr.u32 %mn, %b0, 4; @!%p2 and.b32 %mn, %mn, 15;
    @!%p2 shr.u32 %b1, %scW0, %sh; @!%p2 shr.u32 %b1, %b1, 2; @!%p2 and.b32 %b1, %b1, 48; @!%p2 or.b32 %sc, %sc, %b1;
    @!%p2 shr.u32 %b2, %scW1, %sh; @!%p2 shr.u32 %b2, %b2, 2; @!%p2 and.b32 %b2, %b2, 48; @!%p2 or.b32 %mn, %mn, %b2;
    cvt.rn.f32.u32 %f0, %sc; mul.f32 %ds, %d, %f0;
    cvt.rn.f32.u32 %f1, %mn; mul.f32 %dm, %dmin, %f1;
    // Extreme values for q in [0, 15]: q=0 -> -dm, q=15 -> 15*ds - dm
    neg.f32 %f1, %dm; fma.rn.f32 %f0, %ds, 0f41700000, %f1; abs.f32 %f0, %f0;
    abs.f32 %f1, %dm; max.f32 %f0, %f0, %f1; max.f32 %mx, %mx, %f0;
DQ4KI8_P1_NEXT:
    add.u32 %sb, %sb, 4; bra DQ4KI8_P1;
DQ4KI8_P1_END:
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %saddr, %sbase, %off; @%p0 st.shared.f32 [%saddr], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra DQ4KI8_WAIT;
    setp.lt.u32 %p1, %lane, 4; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %saddr, %sbase, %off; @%p1 ld.shared.f32 %mx, [%saddr];
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra DQ4KI8_WAIT;
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 div.rn.f32 %scale, %mx, 0f42FE0000;
    @%p2 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
DQ4KI8_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];

    // Pass 2: 32 lanes/warp unpack 1 superblock (256 weights = 8 weights/lane -> 2 coalesced b32 stores/lane!)
    // Lane mapping: chunk = lane >> 3 (0..3 -> 64-elem chunk), inC = lane & 7 (0..7 -> 4 bytes = 8 nibbles!)
    //   lo nibbles -> sub = chunk*2     (elems chunk*64 + inC*4 .. +3)
    //   hi nibbles -> sub = chunk*2 + 1 (elems chunk*64 + 32 + inC*4 .. +3)
    shr.u32 %chunk, %lane, 3; // 0..3
    and.b32 %inC, %lane, 7;   // 0..7
    mov.u32 %sb, %wid;
DQ4KI8_P2:
    setp.ge.u32 %p0, %sb, %nSB; @%p0 bra DQ4KI8_DONE;
    mul.wide.u32 %off, %sb, 144; add.u64 %bp, %pw, %off;
    ld.global.b16 %hd, [%bp]; cvt.f32.f16 %d, %hd; mul.f32 %d, %d, %invS;
    ld.global.b16 %hdmin, [%bp + 2]; cvt.f32.f16 %dmin, %hdmin; mul.f32 %dmin, %dmin, %invS;
    ld.global.u32 %scW0, [%bp + 4]; ld.global.u32 %scW1, [%bp + 8]; ld.global.u32 %scW2, [%bp + 12];

    // Load 4 bytes of qs = 4 lo nibbles + 4 hi nibbles!
    shl.b32 %u0, %chunk, 5; shl.b32 %u1, %inC, 2; add.u32 %u0, %u0, %u1; add.u32 %u0, %u0, 16;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off;
    ld.global.b32 %qw, [%addr];

    // --- Lo nibbles: sub = chunk * 2 ---
    shl.b32 %sub, %chunk, 1;
    setp.lt.u32 %p2, %sub, 4;
    @%p2 shl.b32 %sh, %sub, 3;
    @%p2 shr.u32 %sc, %scW0, %sh; @%p2 and.b32 %sc, %sc, 63;
    @%p2 shr.u32 %mn, %scW1, %sh; @%p2 and.b32 %mn, %mn, 63;
    @!%p2 sub.u32 %u0, %sub, 4; @!%p2 shl.b32 %sh, %u0, 3;
    @!%p2 shr.u32 %b0, %scW2, %sh; @!%p2 and.b32 %sc, %b0, 15; @!%p2 shr.u32 %mn, %b0, 4; @!%p2 and.b32 %mn, %mn, 15;
    @!%p2 shr.u32 %b1, %scW0, %sh; @!%p2 shr.u32 %b1, %b1, 2; @!%p2 and.b32 %b1, %b1, 48; @!%p2 or.b32 %sc, %sc, %b1;
    @!%p2 shr.u32 %b2, %scW1, %sh; @!%p2 shr.u32 %b2, %b2, 2; @!%p2 and.b32 %b2, %b2, 48; @!%p2 or.b32 %mn, %mn, %b2;
    cvt.rn.f32.u32 %f0, %sc; mul.f32 %ds, %d, %f0;
    cvt.rn.f32.u32 %f1, %mn; mul.f32 %dm, %dmin, %f1; neg.f32 %dm, %dm;

    and.b32 %n0, %qw, 15; cvt.rn.f32.u32 %f0, %n0; fma.rn.f32 %f0, %f0, %ds, %dm;
    shr.u32 %n1, %qw, 8;  and.b32 %n1, %n1, 15; cvt.rn.f32.u32 %f1, %n1; fma.rn.f32 %f1, %f1, %ds, %dm;
    shr.u32 %n2, %qw, 16; and.b32 %n2, %n2, 15; cvt.rn.f32.u32 %f2, %n2; fma.rn.f32 %f2, %f2, %ds, %dm;
    shr.u32 %n3, %qw, 24; and.b32 %n3, %n3, 15; cvt.rn.f32.u32 %f3, %n3; fma.rn.f32 %f3, %f3, %ds, %dm;
    min.f32 %f0, %f0, 0f42FE0000; max.f32 %f0, %f0, 0fC2FE0000; cvt.rni.s32.f32 %q0, %f0;
    min.f32 %f1, %f1, 0f42FE0000; max.f32 %f1, %f1, 0fC2FE0000; cvt.rni.s32.f32 %q1, %f1;
    min.f32 %f2, %f2, 0f42FE0000; max.f32 %f2, %f2, 0fC2FE0000; cvt.rni.s32.f32 %q2, %f2;
    min.f32 %f3, %f3, 0f42FE0000; max.f32 %f3, %f3, 0fC2FE0000; cvt.rni.s32.f32 %q3, %f3;
    and.b32 %q0, %q0, 255; and.b32 %q1, %q1, 255; shl.b32 %q1, %q1, 8; or.b32 %q0, %q0, %q1;
    and.b32 %q2, %q2, 255; shl.b32 %q2, %q2, 16; or.b32 %q0, %q0, %q2;
    shl.b32 %q3, %q3, 24; or.b32 %pk, %q0, %q3;
    shl.b32 %u0, %sb, 8; shl.b32 %u1, %chunk, 6; add.u32 %u0, %u0, %u1; shl.b32 %u1, %inC, 2; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;

    // --- Hi nibbles: sub = chunk * 2 + 1 ---
    add.u32 %sub, %sub, 1;
    setp.lt.u32 %p2, %sub, 4;
    @%p2 shl.b32 %sh, %sub, 3;
    @%p2 shr.u32 %sc, %scW0, %sh; @%p2 and.b32 %sc, %sc, 63;
    @%p2 shr.u32 %mn, %scW1, %sh; @%p2 and.b32 %mn, %mn, 63;
    @!%p2 sub.u32 %u0, %sub, 4; @!%p2 shl.b32 %sh, %u0, 3;
    @!%p2 shr.u32 %b0, %scW2, %sh; @!%p2 and.b32 %sc, %b0, 15; @!%p2 shr.u32 %mn, %b0, 4; @!%p2 and.b32 %mn, %mn, 15;
    @!%p2 shr.u32 %b1, %scW0, %sh; @!%p2 shr.u32 %b1, %b1, 2; @!%p2 and.b32 %b1, %b1, 48; @!%p2 or.b32 %sc, %sc, %b1;
    @!%p2 shr.u32 %b2, %scW1, %sh; @!%p2 shr.u32 %b2, %b2, 2; @!%p2 and.b32 %b2, %b2, 48; @!%p2 or.b32 %mn, %mn, %b2;
    cvt.rn.f32.u32 %f0, %sc; mul.f32 %ds, %d, %f0;
    cvt.rn.f32.u32 %f1, %mn; mul.f32 %dm, %dmin, %f1; neg.f32 %dm, %dm;

    shr.u32 %n0, %qw, 4;  and.b32 %n0, %n0, 15; cvt.rn.f32.u32 %f0, %n0; fma.rn.f32 %f0, %f0, %ds, %dm;
    shr.u32 %n1, %qw, 12; and.b32 %n1, %n1, 15; cvt.rn.f32.u32 %f1, %n1; fma.rn.f32 %f1, %f1, %ds, %dm;
    shr.u32 %n2, %qw, 20; and.b32 %n2, %n2, 15; cvt.rn.f32.u32 %f2, %n2; fma.rn.f32 %f2, %f2, %ds, %dm;
    shr.u32 %n3, %qw, 28;                       cvt.rn.f32.u32 %f3, %n3; fma.rn.f32 %f3, %f3, %ds, %dm;
    min.f32 %f0, %f0, 0f42FE0000; max.f32 %f0, %f0, 0fC2FE0000; cvt.rni.s32.f32 %q0, %f0;
    min.f32 %f1, %f1, 0f42FE0000; max.f32 %f1, %f1, 0fC2FE0000; cvt.rni.s32.f32 %q1, %f1;
    min.f32 %f2, %f2, 0f42FE0000; max.f32 %f2, %f2, 0fC2FE0000; cvt.rni.s32.f32 %q2, %f2;
    min.f32 %f3, %f3, 0f42FE0000; max.f32 %f3, %f3, 0fC2FE0000; cvt.rni.s32.f32 %q3, %f3;
    and.b32 %q0, %q0, 255; and.b32 %q1, %q1, 255; shl.b32 %q1, %q1, 8; or.b32 %q0, %q0, %q1;
    and.b32 %q2, %q2, 255; shl.b32 %q2, %q2, 16; or.b32 %q0, %q0, %q2;
    shl.b32 %q3, %q3, 24; or.b32 %pk, %q0, %q3;
    st.global.b32 [%addr + 32], %pk;

    add.u32 %sb, %sb, 4; bra DQ4KI8_P2;
DQ4KI8_DONE:
    ret;
}
`)
}

// dequant_q6_ka_to_i8(u8* w, s8* outI8, float* outScale, u32 M, u32 K)
// Converts Q6_KA (212B/256) -> per-row symmetric INT8 + rowScale[M].
// Grid: (M, 1, 1), Block: (128, 1, 1)
func emitDequantQ6KAToI8(b *strings.Builder) {
	b.WriteString(`
.visible .entry dequant_q6_ka_to_i8(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .shared .align 4 .f32 smem[4];
    .reg .pred %p<3>;
    .reg .b16 %hd;
    .reg .b32 %q<4>, %pk;
    .reg .s32 %sc, %qv;
    .reg .u32 %tidx, %wid, %lane, %row, %M, %K, %nSB, %sb, %half, %quad, %l, %u0, %u1, %ql, %qh, %shLo, %shHi, %val;
    .reg .u64 %pw, %pout, %psc, %bp, %off, %addr, %sbase, %saddr;
    .reg .f32 %d, %fsc, %mx, %tmp, %scale, %invS, %f0, %f1;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out]; ld.param.u64 %psc, [p_scale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %M; @%p0 bra DQ6KI8_DONE;
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %nSB, %K, 8;

    mul.wide.u32 %off, %row, %nSB; mul.lo.u64 %off, %off, 224; add.u64 %pw, %pw, %off;
    mul.wide.u32 %off, %row, %K; add.u64 %pout, %pout, %off;

    // Pass 1: row max bound from 16 int8 scales per superblock: max(|d * sc * 32|)
    mov.f32 %mx, 0f00000000; mov.u32 %sb, %wid;
DQ6KI8_P1:
    setp.ge.u32 %p0, %sb, %nSB; @%p0 bra DQ6KI8_P1_END;
    setp.lt.u32 %p1, %lane, 16; @!%p1 bra DQ6KI8_P1_NEXT;
    mul.wide.u32 %off, %sb, 224; add.u64 %bp, %pw, %off;
    ld.global.b16 %hd, [%bp + 208]; cvt.f32.f16 %d, %hd;
    add.u32 %u0, %lane, 192; cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off;
    ld.global.s8 %sc, [%addr]; cvt.rn.f32.s32 %fsc, %sc;
    mul.f32 %f0, %d, %fsc; mul.f32 %f0, %f0, 0f42000000; abs.f32 %f0, %f0; // *32.0
    max.f32 %mx, %mx, %f0;
DQ6KI8_P1_NEXT:
    add.u32 %sb, %sb, 4; bra DQ6KI8_P1;
DQ6KI8_P1_END:
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %saddr, %sbase, %off; @%p0 st.shared.f32 [%saddr], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra DQ6KI8_WAIT;
    setp.lt.u32 %p1, %lane, 4; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %saddr, %sbase, %off; @%p1 ld.shared.f32 %mx, [%saddr];
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra DQ6KI8_WAIT;
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 div.rn.f32 %scale, %mx, 0f42FE0000;
    @%p2 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
DQ6KI8_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];

    // Pass 2: each lane (0..31) unpacks 8 elements (2 halves x 4 quads) per superblock
    mov.u32 %sb, %wid;
DQ6KI8_P2:
    setp.ge.u32 %p0, %sb, %nSB; @%p0 bra DQ6KI8_DONE;
    mul.wide.u32 %off, %sb, 224; add.u64 %bp, %pw, %off;
    ld.global.b16 %hd, [%bp + 208]; cvt.f32.f16 %d, %hd; mul.f32 %d, %d, %invS;
    mov.u32 %half, 0;
DQ6KI8_HALF:
    setp.ge.u32 %p0, %half, 2; @%p0 bra DQ6KI8_NEXT_SB;
    // Load ql[half*64 + lane], ql[half*64 + 32 + lane], qh[half*32 + lane]
    shl.b32 %u0, %half, 6; add.u32 %u0, %u0, %lane; cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off;
    ld.global.u8 %ql, [%addr];
    ld.global.u8 %u1, [%addr + 32];
    shl.b32 %u0, %half, 5; add.u32 %u0, %u0, %lane; add.u32 %u0, %u0, 128; cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off;
    ld.global.u8 %qh, [%addr];

    // 4 outputs: q0 (offset +0), q1 (+32), q2 (+64), q3 (+96)
    shr.u32 %l, %lane, 4; // 0 if lane<16 else 1
`)
	// Emit 4 quads cleanly
	for q := 0; q < 4; q++ {
		qlSrc := "%ql"
		if q == 1 || q == 3 {
			qlSrc = "%u1"
		}
		loShift := 0
		if q >= 2 {
			loShift = 4
		}
		hiShift := q * 2
		scBase := q * 2
		outOff := q * 32
		fmt.Fprintf(b, `    shl.b32 %%u0, %%half, 3; add.u32 %%u0, %%u0, %d; add.u32 %%u0, %%u0, %%l; add.u32 %%u0, %%u0, 192;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%bp, %%off; ld.global.s8 %%sc, [%%addr]; cvt.rn.f32.s32 %%fsc, %%sc; mul.f32 %%fsc, %%fsc, %%d;
    shr.u32 %%val, %s, %d; and.b32 %%val, %%val, 15;
    shr.u32 %%shHi, %%qh, %d; and.b32 %%shHi, %%shHi, 3; shl.b32 %%shHi, %%shHi, 4;
    or.b32 %%val, %%val, %%shHi; sub.s32 %%qv, %%val, 32;
    cvt.rn.f32.s32 %%f0, %%qv; mul.f32 %%f0, %%f0, %%fsc;
    min.f32 %%f0, %%f0, 0f42FE0000; max.f32 %%f0, %%f0, 0fC2FE0000; cvt.rni.s32.f32 %%q0, %%f0;
    shl.b32 %%u0, %%sb, 8; shl.b32 %%shLo, %%half, 7; add.u32 %%u0, %%u0, %%shLo; add.u32 %%u0, %%u0, %%lane; add.u32 %%u0, %%u0, %d;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%pout, %%off; st.global.s8 [%%addr], %%q0;
`, scBase, qlSrc, loShift, hiShift, outOff)
	}
	b.WriteString(`    add.u32 %half, %half, 1; bra DQ6KI8_HALF;
DQ6KI8_NEXT_SB:
    add.u32 %sb, %sb, 4; bra DQ6KI8_P2;
DQ6KI8_DONE:
    ret;
}
`)
}

// gemm_i8_tc_128x128: Native 130-TOPS (2x FP16!) sm_75 INT8 Tensor Core GEMM (mma.sync.m8n8k16.s8)!
//   - 128M x 128N x 64K tile, EXACTLY 32.0 KB XOR-swizzled 2-stage SMEM -> 2 full CTAs/SM!
//   - 10.67 IMMA per LDSM (2x our FP16 128x128!) & 128 OPS/byte arithmetic intensity (2x FP16!)
//   - 2x-unrolled Stage A/B loop with overlapped LDG.E.128.CONSTANT + clamped OOB-safe pointers (zero SEL!)
//   - Coalesced 128-bit SMEM staging epilogue supporting FP32 store (mode=0), FP32 residual-add (mode=1),
//     and FP16 store + non-atomic Split-K (mode=3)!
// Grid: (ceil(B/128), ceil(M/128), splitK), Block: (256, 1, 1)
func emitGemmI8_TC_128x128DB(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_i8_tc_128x128(
    .param .u64 p_w,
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
.minnctapersm 2
{
    // EXACTLY 32.0 KB (32,768B = 8,192 b32), 128B-aligned:
    //   s_W: 2 stages x (128 rows x 64B int8 = 8,192B) = 16,384B (Stage A: +0,     Stage B: +8192)
    //   s_X: 2 stages x (128 toks x 64B int8 = 8,192B) = 16,384B (Stage A: +16384, Stage B: +24576)
    .shared .align 128 .b32 s_buf[8192];

    .reg .pred %pg, %pb, %pr, %pF16, %pSplitK, %pRowOk;
    .reg .b16 %h0, %h1;
    .reg .b32 %a<8>, %fb<4>, %rg<8>;
    .reg .s32 %c<64>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %warpM, %warpN, %lx, %lc, %lcSmB, %swzB, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myTok0, %ldRow0, %ldRow1, %ldTok0, %ldTok1;
    .reg .u32 %M, %K, %B, %mode, %totalBlk, %splitK, %zId, %blkStart, %blkEnd, %nBlk, %blk;
    .reg .u32 %eRow, %eTok, %gRow, %gTok, %rr, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLd0A, %sxLd0A, %swLdm0A, %sxLdmA, %sAddr, %sEpi;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %off, %addr, %tmp64, %gEpi, %mStep;
    .reg .u64 %wLdRow0, %wLdRow1, %xLdRow0, %xLdRow1;
    .reg .f32 %ws<8>, %xs<8>, %f0, %f1, %f2, %f3, %rv0, %rv1, %rv2, %rv3, %bv0, %bv1, %bv2, %bv3;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;    // 0..7
    and.b32 %lane, %tidx, 31;  // 0..31
    shr.u32 %warpM, %wid, 2;   // 0..1 (64 rows/warp -> 128M)
    and.b32 %warpN, %wid, 3;   // 0..3 (32 toks/warp -> 128N)

    shr.u32 %lx, %tidx, 2;     // 0..63
    and.b32 %lc, %tidx, 3;     // 0..3
    shl.b32 %lcSmB, %lc, 4;    // 0, 16, 32, 48 bytes

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;

    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 7;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 7;

    sub.u32 %u0, %M, 1;
    add.u32 %ldRow0, %rowBase, %lx; add.u32 %ldRow1, %ldRow0, 64;
    min.u32 %ldRow0, %ldRow0, %u0;  min.u32 %ldRow1, %ldRow1, %u0;
    sub.u32 %u0, %B, 1;
    add.u32 %ldTok0, %tokBase, %lx; add.u32 %ldTok1, %ldTok0, 64;
    min.u32 %ldTok0, %ldTok0, %u0;  min.u32 %ldTok1, %ldTok1, %u0;

    // Split-K over K=64 tiles
    shr.u32 %totalBlk, %K, 6;
    mov.u32 %splitK, %nctaid.z;
    mov.u32 %zId, %ctaid.z;
    mul.lo.u32 %u0, %zId, %totalBlk; div.u32 %blkStart, %u0, %splitK;
    add.u32 %u0, %zId, 1; mul.lo.u32 %u0, %u0, %totalBlk; div.u32 %blkEnd, %u0, %splitK;
    sub.u32 %nBlk, %blkEnd, %blkStart;
    setp.eq.u32 %pg, %nBlk, 0; @%pg bra I8DB_EXIT;

    // Zero-spill register diet: keep ONLY swLd0A, sxLd0A, swLdm0A, sxLdmA live across K-loop!
    mov.u32 %swBase, s_buf;
    add.u32 %sxBase, %swBase, 16384;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLd0A, %swBase, %u0;
    add.u32 %sxLd0A, %sxBase, %u0;

    shl.b32 %u0, %warpM, 6; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %swLdm0A, %swBase, %u0;

    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;

    // 1 byte per int8 element!
    shl.b32 %u0, %blkStart, 6; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow0, %K; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %ldRow1, %K; add.u64 %wLdRow1, %pw, %off; add.u64 %wLdRow1, %wLdRow1, %tmp64;
    mul.wide.u32 %off, %ldTok0, %K; add.u64 %xLdRow0, %px, %off; add.u64 %xLdRow0, %xLdRow0, %tmp64;
    mul.wide.u32 %off, %ldTok1, %K; add.u64 %xLdRow1, %px, %off; add.u64 %xLdRow1, %xLdRow1, %tmp64;
`)
	for i := 0; i < 64; i++ {
		fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
	}
	b.WriteString(`
    // === PROLOGUE: Tile 0 -> Stage A ===
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%wLdRow1];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64;
    st.shared.v4.b32 [%swLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%swLd0A + 4096], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%xLdRow1];
    add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
    st.shared.v4.b32 [%sxLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sxLd0A + 4096], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;

    // === 2x-UNROLLED OVERLAPPED DOUBLE-BUFFERED 130-TOPS INT8 LOOP (128 IMMA/TILE, 0 SPILLS!) ===
    mov.u32 %blk, 1;
I8DB_LOOP:
    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra I8DB_EPI_A;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%wLdRow1];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64;
`)
	emitI8TC_LDMatrixHalf(b, "%swLdm0A", "%sxLdmA", 0, 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%swLd0A + 8192], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%swLd0A + 12288], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%xLdRow1];
    add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
`)
	emitI8TC_LDMatrixHalf(b, "%swLdm0A", "%sxLdmA", 0, 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%sxLd0A + 8192], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sxLd0A + 12288], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;

    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra I8DB_EPI_B;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%wLdRow1];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64;
`)
	emitI8TC_LDMatrixHalf(b, "%swLdm0A", "%sxLdmA", 8192, 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%swLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%swLd0A + 4096], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%xLdRow1];
    add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
`)
	emitI8TC_LDMatrixHalf(b, "%swLdm0A", "%sxLdmA", 8192, 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%sxLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sxLd0A + 4096], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra I8DB_LOOP;

I8DB_EPI_A:
`)
	emitI8TC_LDMatrixHalf(b, "%swLdm0A", "%sxLdmA", 0, 0, 4)
	b.WriteString("    bra I8DB_STORE;\n\nI8DB_EPI_B:\n")
	emitI8TC_LDMatrixHalf(b, "%swLdm0A", "%sxLdmA", 8192, 0, 4)
	b.WriteString(`
I8DB_STORE:
    // Reload & recompute all epilogue indices AFTER K-loop (drops K-loop live regs -> 0 spills!)
    ld.param.u64 %pwSc, [p_wScale]; ld.param.u64 %pxSc, [p_xScale];
    ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B]; ld.param.u32 %mode, [p_mode];
    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %warpM, %wid, 2; and.b32 %warpN, %wid, 3;
    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 7;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 7;
    mov.u32 %splitK, %nctaid.z; mov.u32 %zId, %ctaid.z;
    mov.u32 %swBase, s_buf;
    shr.u32 %g, %lane, 2; and.b32 %t, %lane, 3;
    shl.b32 %u0, %warpM, 6; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;

    // Load this lane's 8 wScales (myRow0 + m*8) and 8 xScales (myTok0 + n*8 + {0,1}) once!
`)
	for m := 0; m < 8; m++ {
		fmt.Fprintf(b, "    add.u32 %%rr, %%myRow0, %d; setp.lt.u32 %%pg, %%rr, %%M; mov.f32 %%ws%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%rr, 4; @%%pg add.u64 %%addr, %%pwSc, %%off; @%%pg ld.global.nc.f32 %%ws%d, [%%addr];\n", m*8, m, m)
	}
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8, n*2, n*2)
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8+1, n*2+1, n*2+1)
	}
	b.WriteString(`
    setp.eq.u32 %pF16, %mode, 3;
    @%pF16 bra I8DB_EPI_F16;

    // === COALESCED 128-BIT FP32 STAGING EPILOGUE (4 strips of 32 toks x 128 rows x 4B, stride=528B = 16.9KB!) ===
    setp.ne.u64 %pb, %pbias, 0;
    setp.eq.u32 %pr, %mode, 1;

    and.b32 %eRow, %tidx, 31; shl.b32 %eRow, %eRow, 2; // 0, 4, ..., 124 (4 floats/thread -> 32 threads = 128 rows!)
    shr.u32 %eTok, %tidx, 5;                            // 0..7
    add.u32 %gRow, %rowBase, %eRow;
    setp.lt.u32 %pRowOk, %gRow, %M;

    mul.lo.u32 %u0, %eTok, 528; shl.b32 %u1, %eRow, 2; add.u32 %u0, %u0, %u1;
    add.u32 %sEpi, %swBase, %u0;
    mul.wide.u32 %mStep, %M, 32; // 8 tokens * M * 4 bytes

    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000; mov.f32 %bv2, 0f00000000; mov.f32 %bv3, 0f00000000;
    setp.lt.and.u32 %pg, %gRow, %M, %pb;
    @%pg mul.wide.u32 %off, %gRow, 4; @%pg add.u64 %addr, %pbias, %off;
    @%pg ld.global.v4.f32 {%bv0, %bv1, %bv2, %bv3}, [%addr];

    // Per-lane SMEM base: s_buf + (t*2)*528 + (warpM*64 + g)*4
    mul.lo.u32 %u0, %t, 1056;
    shl.b32 %u1, %warpM, 6; add.u32 %u1, %u1, %g; shl.b32 %u1, %u1, 2;
    add.u32 %u0, %u0, %u1; add.u32 %sAddr, %swBase, %u0;
`)
	for wn := 0; wn < 4; wn++ {
		fmt.Fprintf(b, "    bar.sync 0;\n    setp.eq.u32 %%pg, %%warpN, %d; @!%%pg bra I8DB_W%d_DRAIN;\n", wn, wn)
		for m := 0; m < 8; m++ {
			for n := 0; n < 4; n++ {
				c0 := m*8 + n*2
				off0 := n*8*528 + m*32
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; mul.f32 %%f0, %%f0, %%ws%d; mul.f32 %%f0, %%f0, %%xs%d; st.shared.f32 [%%sAddr + %d], %%f0;\n", c0, m, n*2, off0)
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f1, %%c%d; mul.f32 %%f1, %%f1, %%ws%d; mul.f32 %%f1, %%f1, %%xs%d; st.shared.f32 [%%sAddr + %d], %%f1;\n", c0+1, m, n*2+1, off0+528)
			}
		}
		fmt.Fprintf(b, `I8DB_W%d_DRAIN:
    bar.sync 0;
    add.u32 %%gTok, %%tokBase, %d; add.u32 %%gTok, %%gTok, %%eTok;
    mad.lo.u32 %%u0, %%gTok, %%M, %%gRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%gEpi, %%pout, %%off;
`, wn, wn*32)
		for tStep := 0; tStep < 4; tStep++ {
			skip := fmt.Sprintf("I8DB_W%dT%d_SKIP", wn, tStep)
			fmt.Fprintf(b, `    add.u32 %%tt, %%gTok, %d; setp.lt.and.u32 %%pg, %%tt, %%B, %%pRowOk; @!%%pg bra %s;
    ld.shared.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%sEpi + %d];
    add.f32 %%f0, %%f0, %%bv0; add.f32 %%f1, %%f1, %%bv1; add.f32 %%f2, %%f2, %%bv2; add.f32 %%f3, %%f3, %%bv3;
    @%%pr ld.global.v4.f32 {%%rv0, %%rv1, %%rv2, %%rv3}, [%%gEpi];
    @%%pr add.f32 %%f0, %%f0, %%rv0; @%%pr add.f32 %%f1, %%f1, %%rv1; @%%pr add.f32 %%f2, %%f2, %%rv2; @%%pr add.f32 %%f3, %%f3, %%rv3;
    st.global.v4.f32 [%%gEpi], {%%f0, %%f1, %%f2, %%f3};
%s:
    add.u64 %%gEpi, %%gEpi, %%mStep;
`, tStep*8, skip, tStep*8*528, skip)
		}
	}
	b.WriteString(`    ret;

    // === COALESCED 128-BIT FP16 STAGING EPILOGUE (2 halves of 64 toks x 128 rows x 2B, stride=272B = 17.4KB!) ===
    // Supports non-atomic Split-K: when splitK > 1, each z-split writes to p_out + zId * (B * M * 2) bytes!
I8DB_EPI_F16:
    setp.gt.u32 %pSplitK, %splitK, 1;
    @%pSplitK mul.wide.u32 %off, %B, %M;
    @%pSplitK shl.b64 %off, %off, 1;
    @%pSplitK cvt.u64.u32 %tmp64, %zId;
    @%pSplitK mul.lo.u64 %off, %off, %tmp64;
    @%pSplitK add.u64 %pout, %pout, %off;

    and.b32 %eRow, %tidx, 15; shl.b32 %eRow, %eRow, 3; // 0, 8, ..., 120 (8 f16 = 16B/thread -> 16 threads = 128 rows!)
    shr.u32 %eTok, %tidx, 4;                            // 0..15 (16 tokens in parallel!)
    add.u32 %gRow, %rowBase, %eRow;
    setp.lt.u32 %pRowOk, %gRow, %M;

    mul.lo.u32 %u0, %eTok, 272; shl.b32 %u1, %eRow, 1; add.u32 %u0, %u0, %u1;
    add.u32 %sEpi, %swBase, %u0;
    mul.wide.u32 %mStep, %M, 32; // 16 tokens * M * 2 bytes

    // Per-lane SMEM base: s_buf + ((warpN&1)*32 + t*2)*272 + (warpM*64 + g)*2
    and.b32 %u0, %warpN, 1; shl.b32 %u0, %u0, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; mul.lo.u32 %u0, %u0, 272;
    shl.b32 %u1, %warpM, 6; add.u32 %u1, %u1, %g; shl.b32 %u1, %u1, 1;
    add.u32 %u0, %u0, %u1; add.u32 %sAddr, %swBase, %u0;
`)
	for half := 0; half < 2; half++ {
		fmt.Fprintf(b, "    bar.sync 0;\n    shr.u32 %%u0, %%warpN, 1; setp.eq.u32 %%pg, %%u0, %d; @!%%pg bra I8DB_H%d_DRAIN;\n", half, half)
		for m := 0; m < 8; m++ {
			for n := 0; n < 4; n++ {
				c0 := m*8 + n*2
				off0 := n*8*272 + m*16
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; mul.f32 %%f0, %%f0, %%ws%d; mul.f32 %%f0, %%f0, %%xs%d; cvt.rn.f16.f32 %%h0, %%f0; st.shared.b16 [%%sAddr + %d], %%h0;\n", c0, m, n*2, off0)
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f1, %%c%d; mul.f32 %%f1, %%f1, %%ws%d; mul.f32 %%f1, %%f1, %%xs%d; cvt.rn.f16.f32 %%h1, %%f1; st.shared.b16 [%%sAddr + %d], %%h1;\n", c0+1, m, n*2+1, off0+272)
			}
		}
		fmt.Fprintf(b, `I8DB_H%d_DRAIN:
    bar.sync 0;
    add.u32 %%gTok, %%tokBase, %d; add.u32 %%gTok, %%gTok, %%eTok;
    mad.lo.u32 %%u0, %%gTok, %%M, %%gRow; mul.wide.u32 %%off, %%u0, 2; add.u64 %%gEpi, %%pout, %%off;
`, half, half*64)
		for tStep := 0; tStep < 4; tStep++ {
			fmt.Fprintf(b, `    add.u32 %%tt, %%gTok, %d; setp.lt.and.u32 %%pg, %%tt, %%B, %%pRowOk;
    @%%pg ld.shared.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%sEpi + %d];
    @%%pg st.global.v4.b32 [%%gEpi], {%%rg0, %%rg1, %%rg2, %%rg3};
    add.u64 %%gEpi, %%gEpi, %%mStep;
`, tStep*16, tStep*16*272)
		}
	}
	b.WriteString("I8DB_EXIT:\n    ret;\n}\n")
}

// emitI8TC_LDMatrixHalf emits kStep in [kStart, kEnd) of 3 ldmatrix.x4 + 32 mma.sync.m8n8k16.s8 (10.67 IMMA/LDSM!)
// Uses immediate offsets + stageOff (0 or 8192) on sw0 & sx so sw1/swB/sxB never occupy live registers!
func emitI8TC_LDMatrixHalf(b *strings.Builder, sw0, sx string, stageOff, kStart, kEnd int) {
	w1Off := stageOff + 2048
	if kStart == 0 {
		if stageOff == 0 {
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s];\n", sw0)
		} else {
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s + %d];\n", sw0, stageOff)
		}
	}
	for kStep := kStart; kStep < kEnd; kStep++ {
		if kStep == 0 {
			if stageOff == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s];\n", sx)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s + %d];\n", sx, stageOff)
			}
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%s + %d];\n", sw0, w1Off)
		} else {
			x := kStep * 16
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%sAddr + %d];\n", sx, x, stageOff)
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%%sAddr + %d];\n", sw0, x, w1Off)
		}
		for m := 0; m < 4; m++ {
			for n := 0; n < 4; n++ {
				c := m*8 + n*2
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a%d}, {%%fb%d}, {%%c%d, %%c%d};\n",
					c, c+1, m, n, c, c+1)
			}
		}
		if kStep < 3 {
			nx := (kStep + 1) * 16
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%sAddr + %d];\n", sw0, nx, stageOff)
		}
		for m := 4; m < 8; m++ {
			for n := 0; n < 4; n++ {
				c := m*8 + n*2
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a%d}, {%%fb%d}, {%%c%d, %%c%d};\n",
					c, c+1, m, n, c, c+1)
			}
		}
	}
}

// gemm_i8_tc_32x32: Overlapped Double-Buffered 64x32x64 130-TOPS INT8 Tensor Core GEMM + Non-Atomic Split-K!
// Issues 2xW (32B/thr) + X (16B/thr) global loads SIMULTANEOUSLY before all 32 mma.m8n8k16.s8 ops
// (fully hides GDDR6 latency!), uses 12.0 KB SMEM (5 CTAs/SM with 64KB carveout!), and supports Split-K (mode=3).
// Grid: (ceil(B/32), ceil(M/64), splitK), Block: (128, 1, 1)
func emitGemmI8_TC_32x32DB(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_i8_tc_32x32(
    .param .u64 p_w,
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
.maxntid 128, 1, 1
{
    // EXACTLY 12.0 KB (12,288B = 3,072 b32), 128B-aligned:
    //   s_W: 2 stages x (64 rows x 64B int8 = 4,096B) = 8,192B (Stage A: +0,    Stage B: +4096)
    //   s_X: 2 stages x (32 toks x 64B int8 = 2,048B) = 4,096B (Stage A: +8192, Stage B: +10240)
    .shared .align 128 .b32 s_buf[3072];

    .reg .pred %pg, %pb, %pr, %pF16, %pSplitK;
    .reg .b16 %h0;
    .reg .b32 %a0, %a1, %fb<4>, %rw<8>, %rx<4>;
    .reg .s32 %c<16>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %lx, %lc, %lcSmB, %swzB, %swzW, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow0, %ldRow1, %ldTok;
    .reg .u32 %M, %K, %B, %mode, %totalBlk, %splitK, %zId, %blkStart, %blkEnd, %nBlk, %blk, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %off, %addr, %tmp64;
    .reg .u64 %wLdRow0, %wLdRow1, %xLdRow;
    .reg .f32 %ws0, %ws1, %xs<8>, %f0, %rv, %bv0, %bv1;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;    // 0..3 (16 rows/warp -> 64M)
    and.b32 %lane, %tidx, 31;  // 0..31

    shr.u32 %lx, %tidx, 2;     // 0..31 (row/tok within 32-row half)
    and.b32 %lc, %tidx, 3;     // 0..3  (16B chunk within BK=64)
    shl.b32 %lcSmB, %lc, 4;    // 0, 16, 32, 48 bytes

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;

    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 6;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 5;

    sub.u32 %u0, %M, 1;
    add.u32 %ldRow0, %rowBase, %lx; add.u32 %ldRow1, %ldRow0, 32;
    min.u32 %ldRow0, %ldRow0, %u0;  min.u32 %ldRow1, %ldRow1, %u0;
    sub.u32 %u0, %B, 1;
    add.u32 %ldTok, %tokBase, %lx;  min.u32 %ldTok, %ldTok, %u0;

    // Split-K over K=64 tiles
    shr.u32 %totalBlk, %K, 6;
    mov.u32 %splitK, %nctaid.z;
    mov.u32 %zId, %ctaid.z;
    mul.lo.u32 %u0, %zId, %totalBlk; div.u32 %blkStart, %u0, %splitK;
    add.u32 %u0, %zId, 1; mul.lo.u32 %u0, %u0, %totalBlk; div.u32 %blkEnd, %u0, %splitK;
    sub.u32 %nBlk, %blkEnd, %blkStart;
    setp.eq.u32 %pg, %nBlk, 0; @%pg bra I8S_EXIT;

    mov.u32 %swBase, s_buf;
    add.u32 %sxBase, %swBase, 8192;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0;
    add.u32 %sxLdA, %sxBase, %u0;

    shl.b32 %u0, %wid, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shl.b32 %u0, %lane, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;

    shl.b32 %u0, %blkStart, 6; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow0, %K; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %ldRow1, %K; add.u64 %wLdRow1, %pw, %off; add.u64 %wLdRow1, %wLdRow1, %tmp64;
    mul.wide.u32 %off, %ldTok,  %K; add.u64 %xLdRow,  %px, %off; add.u64 %xLdRow,  %xLdRow,  %tmp64;

    mov.s32 %c0, 0;  mov.s32 %c1, 0;  mov.s32 %c2, 0;  mov.s32 %c3, 0;
    mov.s32 %c4, 0;  mov.s32 %c5, 0;  mov.s32 %c6, 0;  mov.s32 %c7, 0;
    mov.s32 %c8, 0;  mov.s32 %c9, 0;  mov.s32 %c10, 0; mov.s32 %c11, 0;
    mov.s32 %c12, 0; mov.s32 %c13, 0; mov.s32 %c14, 0; mov.s32 %c15, 0;

    // === PROLOGUE: Tile 0 -> Stage A (all 3 loads issued simultaneously!) ===
    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%wLdRow1];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64; add.u64 %xLdRow, %xLdRow, 64;
    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sxLdA],        {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    // === 2x-UNROLLED FULLY-OVERLAPPED DOUBLE-BUFFERED 64x32x64 LOOP (32 IMMA/TILE!) ===
    mov.u32 %blk, 1;
I8S_LOOP:
    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra I8S_EPI_A;

    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%wLdRow1];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64; add.u64 %xLdRow, %xLdRow, 64;
`)
	emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 0, 0, 0, 4)
	b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 6144], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sxLdA + 2048], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    add.u32 %blk, %blk, 1;

    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra I8S_EPI_B;

    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%wLdRow1];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64; add.u64 %xLdRow, %xLdRow, 64;
`)
	emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 4096, 2048, 0, 4)
	b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sxLdA],        {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra I8S_LOOP;

I8S_EPI_A:
`)
	emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 0, 0, 0, 4)
	b.WriteString("    bra I8S_STORE;\n\nI8S_EPI_B:\n")
	emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 4096, 2048, 0, 4)
	b.WriteString(`
I8S_STORE:
    ld.param.u64 %pwSc, [p_wScale]; ld.param.u64 %pxSc, [p_xScale];
    ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B]; ld.param.u32 %mode, [p_mode];

    setp.eq.u32 %pF16, %mode, 3;
    setp.gt.u32 %pSplitK, %splitK, 1;
    @%pSplitK mul.wide.u32 %off, %B, %M;
    @%pSplitK shl.b64 %off, %off, 1;
    @%pSplitK cvt.u64.u32 %tmp64, %zId;
    @%pSplitK mul.lo.u64 %off, %off, %tmp64;
    @%pSplitK add.u64 %pout, %pout, %off;

    shr.u32 %g, %lane, 2; and.b32 %t, %lane, 3;
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    shl.b32 %u0, %t, 1; add.u32 %myTok0, %tokBase, %u0;

    // Load 8 xScales ONCE for both row halves!
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8, n*2, n*2)
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8+1, n*2+1, n*2+1)
	}
	b.WriteString(`
    setp.ne.u64 %pb, %pbias, 0;
    setp.eq.u32 %pr, %mode, 1;

    // Load wScale & bias for row0 and row0+8
    mov.f32 %ws0, 0f00000000; mov.f32 %bv0, 0f00000000;
    setp.lt.u32 %pg, %myRow0, %M;
    @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pwSc, %off; @%pg ld.global.nc.f32 %ws0, [%addr];
    setp.lt.and.u32 %pg, %myRow0, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];

    add.u32 %myRow, %myRow0, 8;
    mov.f32 %ws1, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.u32 %pg, %myRow, %M;
    @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pwSc, %off; @%pg ld.global.nc.f32 %ws1, [%addr];
    setp.lt.and.u32 %pg, %myRow, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
	for m := 0; m < 2; m++ {
		if m == 0 {
			b.WriteString("    mov.u32 %myRow, %myRow0;\n")
		} else {
			b.WriteString("    add.u32 %myRow, %myRow0, 8;\n")
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra I8S_M%d_END;\n", m)
		for n := 0; n < 4; n++ {
			for p := 0; p < 2; p++ {
				cIdx := m*8 + n*2 + p
				xIdx := n*2 + p
				tokOff := n*8 + p
				lbl := fmt.Sprintf("I8S_SK_%d_%d_%d", m, n, p)
				lblF16 := fmt.Sprintf("I8S_F16_%d_%d_%d", m, n, p)
				fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.ge.u32 %%pg, %%tt, %%B; @%%pg bra %s;
    cvt.rn.f32.s32 %%f0, %%c%d; mul.f32 %%f0, %%f0, %%ws%d; mul.f32 %%f0, %%f0, %%xs%d;
    @%%pF16 bra %s;
    add.f32 %%f0, %%f0, %%bv%d;
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr];
    @%%pr add.f32 %%f0, %%f0, %%rv;
    st.global.f32 [%%addr], %%f0;
    bra %s;
%s:
    cvt.rn.f16.f32 %%h0, %%f0;
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
%s:
`, tokOff, lbl, cIdx, m, xIdx, lblF16, m, lbl, lblF16, lbl)
			}
		}
		fmt.Fprintf(b, "I8S_M%d_END:\n", m)
	}
	b.WriteString("I8S_EXIT:\n    ret;\n}\n")
}

func emitI8TC32_Step(b *strings.Builder, sw, sx string, stageWOff, stageXOff, kStart, kEnd int) {
	for kStep := kStart; kStep < kEnd; kStep++ {
		if kStep == 0 {
			if stageWOff == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%s];\n", sw)
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s];\n", sx)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%s + %d];\n", sw, stageWOff)
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s + %d];\n", sx, stageXOff)
			}
		} else {
			x := kStep * 16
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%%sAddr + %d];\n", sw, x, stageWOff)
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%sAddr + %d];\n", sx, x, stageXOff)
		}
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a0}, {%%fb%d}, {%%c%d, %%c%d};\n",
				n*2, n*2+1, n, n*2, n*2+1)
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a1}, {%%fb%d}, {%%c%d, %%c%d};\n",
				8+n*2, 8+n*2+1, n, 8+n*2, 8+n*2+1)
		}
	}
}

// quant_i8_to_w4g128(s8* wI8, f32* wSc, u8* outW4, f16* outSc, u32 M, u32 K)
// Offline load-time converter: packs per-row INT8 weights (including QuaRot H_32-rotated w2!)
// into 4-bit group-128 Marlin-style nibble-interleaved W4 + f16 group scales (HALF the DRAM of W8!).
// Grid: (M, K/128, 1), Block: (128, 1, 1)
func emitQuantI8ToW4G128(b *strings.Builder) {
	b.WriteString(`
.visible .entry quant_i8_to_w4g128(
    .param .u64 p_wI8,
    .param .u64 p_wSc,
    .param .u64 p_outW4,
    .param .u64 p_outSc,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .shared .align 16 .f32 s_mx[4];
    .shared .align 16 .u8  s_u[128];
    .reg .pred %p<4>;
    .reg .b16 %hs;
    .reg .u32 %tidx, %wid, %lane, %grp, %row, %M, %K, %nGrp, %u<8>, %word, %base;
    .reg .s32 %qi, %q4;
    .reg .u64 %pw, %pwSc, %poW4, %poSc, %off, %addr, %sbase;
    .reg .f32 %v, %av, %mx, %tmp, %rowSc, %gSc, %invS;

    ld.param.u64 %pw, [p_wI8]; ld.param.u64 %pwSc, [p_wSc];
    ld.param.u64 %poW4, [p_outW4]; ld.param.u64 %poSc, [p_outSc];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %row, %ctaid.x; mov.u32 %grp, %ctaid.y;
    setp.ge.u32 %p0, %row, %M; @%p0 bra QW4_EXIT;
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %nGrp, %K, 7;

    // Load 1 signed int8 element per thread (128 consecutive bytes = 100% coalesced!)
    mul.wide.u32 %off, %row, %K;
    shl.b32 %u0, %grp, 7; add.u32 %u0, %u0, %tidx;
    cvt.u64.u32 %addr, %u0; add.u64 %off, %off, %addr;
    add.u64 %addr, %pw, %off;
    ld.global.s8 %qi, [%addr];
    cvt.rn.f32.s32 %v, %qi;
    abs.f32 %av, %v;
    mov.f32 %mx, %av;
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`
    mov.u64 %sbase, s_mx;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sbase, %off; @%p0 st.shared.f32 [%addr], %mx;
    bar.sync 0;

    setp.eq.u32 %p0, %tidx, 0; @!%p0 bra QW4_WAIT;
    ld.shared.f32 %mx, [%sbase];
    ld.shared.f32 %tmp, [%sbase + 4];  max.f32 %mx, %mx, %tmp;
    ld.shared.f32 %tmp, [%sbase + 8];  max.f32 %mx, %mx, %tmp;
    ld.shared.f32 %tmp, [%sbase + 12]; max.f32 %mx, %mx, %tmp;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pwSc, %off; ld.global.f32 %rowSc, [%addr];
    setp.gt.f32 %p1, %mx, 0f00000000;
    mov.f32 %gSc, 0f00000000; mov.f32 %invS, 0f00000000;
    @%p1 div.rn.f32 %tmp, %mx, 0f40E00000; // mx / 7.0
    @%p1 mul.f32 %gSc, %tmp, %rowSc;
    @%p1 div.rn.f32 %invS, 0f40E00000, %mx; // 7.0 / mx
    st.shared.f32 [%sbase], %invS;
    cvt.rn.f16.f32 %hs, %gSc;
    mad.lo.u32 %u0, %row, %nGrp, %grp; mul.wide.u32 %off, %u0, 2; add.u64 %addr, %poSc, %off;
    st.global.b16 [%addr], %hs;

QW4_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
    mul.f32 %v, %v, %invS;
    min.f32 %v, %v, 0f40E00000; max.f32 %v, %v, 0fC0E00000; // clamp [-7, +7]
    cvt.rni.s32.f32 %q4, %v;
    add.s32 %q4, %q4, 8; // unsigned [1..15]
    mov.u64 %sbase, s_u;
    cvt.u64.u32 %off, %tidx; add.u64 %addr, %sbase, %off;
    st.shared.u8 [%addr], %q4;
    bar.sync 0;

    // Threads 0..15 pack 8 consecutive nibbles each: lo=[0..3], hi=[4..7] -> 64B coalesced write!
    setp.ge.u32 %p0, %tidx, 16; @%p0 bra QW4_EXIT;
    shl.b32 %base, %tidx, 3;
    cvt.u64.u32 %off, %base; add.u64 %addr, %sbase, %off;
    ld.shared.u8 %u0, [%addr];     ld.shared.u8 %u1, [%addr + 1];
    ld.shared.u8 %u2, [%addr + 2]; ld.shared.u8 %u3, [%addr + 3];
    ld.shared.u8 %u4, [%addr + 4]; ld.shared.u8 %u5, [%addr + 5];
    ld.shared.u8 %u6, [%addr + 6]; ld.shared.u8 %u7, [%addr + 7];
    shl.b32 %u4, %u4, 4; or.b32 %u0, %u0, %u4;
    shl.b32 %u5, %u5, 4; or.b32 %u1, %u1, %u5;
    shl.b32 %u6, %u6, 4; or.b32 %u2, %u2, %u6;
    shl.b32 %u7, %u7, 4; or.b32 %u3, %u3, %u7;
    shl.b32 %u1, %u1, 8; shl.b32 %u2, %u2, 16; shl.b32 %u3, %u3, 24;
    or.b32 %word, %u0, %u1; or.b32 %word, %word, %u2; or.b32 %word, %word, %u3;

    shr.u32 %u0, %K, 1;
    mul.wide.u32 %off, %row, %u0;
    shl.b32 %u1, %grp, 6; shl.b32 %u2, %tidx, 2; add.u32 %u1, %u1, %u2;
    cvt.u64.u32 %addr, %u1; add.u64 %off, %off, %addr;
    add.u64 %addr, %poW4, %off;
    st.global.u32 [%addr], %word;

QW4_EXIT:
    ret;
}
`)
}

// gemm_w4a8_tc_64x32: Marlin-Style W4A8 130-TOPS INT8 Tensor Core GEMM (4-bit weights x 8-bit acts)!
// Reads HALF the DRAM bytes of W8 (4.125 bpw, group-128 f16 scales), unpacks 4-bit -> signed s8 in
// registers in 3 carry-free bitwise ops, feeds double-buffered ldmatrix + mma.m8n8k16.s8 (130 TOPS!),
// and scales FP32 only ONCE per 128 elements (end of Stage A + Stage B!). Supports Split-K (mode=3)!
// Grid: (ceil(B/32), ceil(M/64), splitK), Block: (128, 1, 1)
func emitGemmW4A8_TC_64x32DB(b *strings.Builder, targetSM int) {
	sm80 := targetSM >= 80
	b.WriteString(`
.visible .entry gemm_w4a8_tc_64x32(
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
.maxntid 128, 1, 1
{
    // EXACTLY 12.0 KB (12,288B = 3,072 b32), 128B-aligned:
    //   s_W: 2 stages x (64 rows x 64B int8 = 4,096B) = 8,192B (Stage A: +0,    Stage B: +4096)
    //   s_X: 2 stages x (32 toks x 64B int8 = 2,048B) = 4,096B (Stage A: +8192, Stage B: +10240)
    .shared .align 128 .b32 s_buf[3072];

    .reg .pred %pg, %pb, %pr, %pF16, %pSplitK;
    .reg .b16 %h0, %hs0, %hs1;
    .reg .b32 %a<4>, %fb<4>, %p0, %p1, %p2, %p3, %rw<8>, %rx<4>;
    .reg .s32 %c<16>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %lx, %lc, %lcSmB, %lcW4B, %swzB, %swzW, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow0, %ldRow1, %ldTok;
    .reg .u32 %M, %K, %B, %mode, %totalGrp, %splitK, %zId, %grpStart, %grpEnd, %nGrp, %grp, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %off, %addr, %tmp64;
    .reg .u64 %wLdRow0, %wLdRow1, %xLdRow, %scPtr0, %scPtr1;
    .reg .f32 %facc<16>, %gs0, %gs1, %xs<8>, %f0, %rv, %bv0, %bv1;

    ld.param.u64 %pw, [p_w4]; ld.param.u64 %px, [p_x]; ld.param.u64 %pwSc, [p_wScale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;    // 0..3 (16 rows/warp -> 64M)
    and.b32 %lane, %tidx, 31;  // 0..31

    shr.u32 %lx, %tidx, 2;     // 0..31
    and.b32 %lc, %tidx, 3;     // 0..3
    shl.b32 %lcSmB, %lc, 4;    // 0, 16, 32, 48 bytes (for X)
    shl.b32 %lcW4B, %lc, 3;    // 0,  8, 16, 24 bytes (for packed W4!)

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;

    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 6;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 5;

    sub.u32 %u0, %M, 1;
    add.u32 %ldRow0, %rowBase, %lx; add.u32 %ldRow1, %ldRow0, 32;
    min.u32 %ldRow0, %ldRow0, %u0;  min.u32 %ldRow1, %ldRow1, %u0;
    sub.u32 %u0, %B, 1;
    add.u32 %ldTok, %tokBase, %lx;  min.u32 %ldTok, %ldTok, %u0;

    // Split-K over 128-element groups (1 group = Stage A + Stage B = 2 x BK=64!)
    shr.u32 %totalGrp, %K, 7;
    mov.u32 %splitK, %nctaid.z;
    mov.u32 %zId, %ctaid.z;
    mul.lo.u32 %u0, %zId, %totalGrp; div.u32 %grpStart, %u0, %splitK;
    add.u32 %u0, %zId, 1; mul.lo.u32 %u0, %u0, %totalGrp; div.u32 %grpEnd, %u0, %splitK;
    sub.u32 %nGrp, %grpEnd, %grpStart;
    setp.eq.u32 %pg, %nGrp, 0; @%pg bra W4A8_EXIT;

    mov.u32 %swBase, s_buf;
    add.u32 %sxBase, %swBase, 8192;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0;
    add.u32 %sxLdA, %sxBase, %u0;
`)
	if sm80 {
		b.WriteString(`    // sm_80+/sm_89 ldmatrix.x4 layout for 4x-larger mma.m16n8k32.s8!
    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 4; xor.b32 %u1, %u1, %tt; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %wid, 4; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 3; and.b32 %tt, %tt, 1; xor.b32 %u1, %u1, %tt; shl.b32 %swzB, %u1, 4;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	} else {
		b.WriteString(`    shl.b32 %u0, %wid, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shl.b32 %u0, %lane, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	}
	b.WriteString(`
    // W4 row stride = K/2 bytes; group offset = grpStart * 64 bytes; lc offset = lc * 8 bytes!
    shr.u32 %u1, %K, 1;
    shl.b32 %u0, %grpStart, 6; add.u32 %u0, %u0, %lcW4B; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow0, %u1; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %ldRow1, %u1; add.u64 %wLdRow1, %pw, %off; add.u64 %wLdRow1, %wLdRow1, %tmp64;

    shl.b32 %u0, %grpStart, 7; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldTok, %K; add.u64 %xLdRow, %px, %off; add.u64 %xLdRow, %xLdRow, %tmp64;

    // Precompute per-lane group-scale pointers for myRow0 & myRow0+8 (clamped to M-1)
    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr1, %pwSc, %off;
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
	}
	if sm80 {
		b.WriteString(`
    // === PROLOGUE (sm_80+/sm_89): cp.async X + L2::256B W4 -> Stage A ===
    cp.async.cg.shared.global [%sxLdA], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow0];
    ld.global.nc.L2::256B.v2.b32 {%p2, %p3}, [%wLdRow1];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x16(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    cp.async.wait_all;
    bar.sync 0;

    mov.u32 %grp, 0;
W4A8_LOOP:
`)
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`
    cp.async.cg.shared.global [%sxLdA + 2048], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow0];
    ld.global.nc.L2::256B.v2.b32 {%p2, %p3}, [%wLdRow1];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, false)
		emitUnpackW4ToS8x16(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 6144], {%rw4, %rw5, %rw6, %rw7};
    cp.async.wait_all;
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg cp.async.cg.shared.global [%sxLdA], [%xLdRow], 16;
    @%pg cp.async.commit_group;
    @%pg ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow0];
    @%pg ld.global.nc.L2::256B.v2.b32 {%p2, %p3}, [%wLdRow1];
    @%pg add.u64 %wLdRow0, %wLdRow0, 32;
    @%pg add.u64 %wLdRow1, %wLdRow1, 32;
    @%pg add.u64 %xLdRow,  %xLdRow,  64;
`)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 4096, 2048, false)
		b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
`)
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 8; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString(`    @!%pg bra W4A8_STORE;
`)
		emitUnpackW4ToS8x16(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    cp.async.wait_all;
    bar.sync 0;
    bra W4A8_LOOP;
`)
	} else {
		b.WriteString(`
    // === PROLOGUE: Group 0 Half 0 -> Stage A ===
    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow0];
    ld.global.nc.v2.b32 {%p2, %p3}, [%wLdRow1];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x16(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sxLdA],        {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    // === MAIN GROUP-128 LOOP: Stage A (64) + Stage B (64) -> 1 FP32 group scale per 128 elems! ===
    mov.u32 %grp, 0;
W4A8_LOOP:
    // Zero INT32 accumulators for this 128-element group
`)
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`
    // Prefetch Group grp Half 1 (into registers while computing Half 0 from Stage A!)
    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow0];
    ld.global.nc.v2.b32 {%p2, %p3}, [%wLdRow1];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 0, 0, 0, 4)
		emitUnpackW4ToS8x16(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 6144], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sxLdA + 2048], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    // Check if there is a next group to prefetch while computing Half 1 from Stage B!
    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow0];
    @%pg ld.global.nc.v2.b32 {%p2, %p3}, [%wLdRow1];
    @%pg ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    @%pg add.u64 %wLdRow0, %wLdRow0, 32;
    @%pg add.u64 %wLdRow1, %wLdRow1, 32;
    @%pg add.u64 %xLdRow,  %xLdRow,  64;
`)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 4096, 2048, 0, 4)
		b.WriteString(`    // Accumulate 128-element INT32 group result into FP32 facc0..facc15 (ONCE per 128 elems!)
    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
`)
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 8; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString(`    @!%pg bra W4A8_STORE;
`)
		emitUnpackW4ToS8x16(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sxLdA],        {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    bra W4A8_LOOP;
`)
	}
	b.WriteString(`
W4A8_STORE:
    ld.param.u64 %pxSc, [p_xScale]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B]; ld.param.u32 %mode, [p_mode];

    setp.eq.u32 %pF16, %mode, 3;
    setp.gt.u32 %pSplitK, %splitK, 1;
    @%pSplitK mul.wide.u32 %off, %B, %M;
    @%pSplitK shl.b64 %off, %off, 1;
    @%pSplitK cvt.u64.u32 %tmp64, %zId;
    @%pSplitK mul.lo.u64 %off, %off, %tmp64;
    @%pSplitK add.u64 %pout, %pout, %off;

    and.b32 %t, %lane, 3;
    shl.b32 %u0, %t, 1; add.u32 %myTok0, %tokBase, %u0;
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8, n*2, n*2)
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8+1, n*2+1, n*2+1)
	}
	b.WriteString(`
    setp.eq.u32 %pF16, %mode, 3;
    @%pF16 bra W4A8_F16_COALESCED;
    setp.ne.u64 %pb, %pbias, 0;
    setp.eq.u32 %pr, %mode, 1;
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.and.u32 %pg, %myRow0, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    add.u32 %myRow, %myRow0, 8;
    setp.lt.and.u32 %pg, %myRow, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
	for m := 0; m < 2; m++ {
		if m == 0 {
			b.WriteString("    mov.u32 %myRow, %myRow0;\n")
		} else {
			b.WriteString("    add.u32 %myRow, %myRow0, 8;\n")
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra W4A8_M%d_END;\n", m)
		for n := 0; n < 4; n++ {
			for p := 0; p < 2; p++ {
				fIdx := m*8 + n*2 + p
				xIdx := n*2 + p
				tokOff := n*8 + p
				lbl := fmt.Sprintf("W4A8_SK_%d_%d_%d", m, n, p)
				fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.ge.u32 %%pg, %%tt, %%B; @%%pg bra %s;
    mul.f32 %%f0, %%facc%d, %%xs%d;
    add.f32 %%f0, %%f0, %%bv%d;
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr];
    @%%pr add.f32 %%f0, %%f0, %%rv;
    st.global.f32 [%%addr], %%f0;
%s:
`, tokOff, lbl, fIdx, xIdx, m, lbl)
			}
		}
		fmt.Fprintf(b, "W4A8_M%d_END:\n", m)
	}
	b.WriteString(`    bra W4A8_EXIT;

W4A8_F16_COALESCED:
    bar.sync 0;
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 1; // localRow0 * 2
    shl.b32 %u1, %t, 1;                                              // localTok0 (0..6)
    mad.lo.u32 %sAddr, %u1, 144, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	for m := 0; m < 2; m++ {
		rowB := m * 16
		for n := 0; n < 4; n++ {
			for p := 0; p < 2; p++ {
				fIdx := m*8 + n*2 + p
				xIdx := n*2 + p
				offB := (n*8+p)*144 + rowB
				fmt.Fprintf(b, "    mul.f32 %%f0, %%facc%d, %%xs%d; cvt.rn.f16.f32 %%h0, %%f0; st.shared.b16 [%%sAddr + %d], %%h0;\n", fIdx, xIdx, offB)
			}
		}
	}
	b.WriteString(`    bar.sync 0;
    // 128 threads x 2 coalesced 128-bit stores (8 contiguous FP16 rows = 16B per store -> 4,096B = 64x32 FP16!)
    shr.u32 %u1, %tidx, 3;                          // eTok = 0..15
    and.b32 %u0, %tidx, 7; shl.b32 %u0, %u0, 3;     // eRow = 0,8,..,56
    add.u32 %myRow, %rowBase, %u0;
    setp.ge.u32 %pg, %myRow, %M; @%pg bra W4A8_EXIT;
    shl.b32 %u0, %u0, 1; mad.lo.u32 %sAddr, %u1, 144, %u0; add.u32 %sAddr, %swBase, %sAddr;

    add.u32 %tt, %tokBase, %u1;
    setp.lt.u32 %pg, %tt, %B;
    @%pg ld.shared.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%sAddr];
    @%pg mad.lo.u32 %u0, %tt, %M, %myRow;
    @%pg mul.wide.u32 %off, %u0, 2; @%pg add.u64 %addr, %pout, %off;
    @%pg st.global.v4.b32 [%addr], {%rw0, %rw1, %rw2, %rw3};

    add.u32 %tt, %tt, 16;
    setp.lt.u32 %pg, %tt, %B;
    @%pg ld.shared.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%sAddr + 2304];
    @%pg mad.lo.u32 %u0, %tt, %M, %myRow;
    @%pg mul.wide.u32 %off, %u0, 2; @%pg add.u64 %addr, %pout, %off;
    @%pg st.global.v4.b32 [%addr], {%rw0, %rw1, %rw2, %rw3};
W4A8_EXIT:
    ret;
}
`)
}

// emitUnpackW4ToS8x16 unpacks 4 packed u32 words (%p0..%p3 = 32 4-bit weights) into 8 signed s8x4 regs (%rw0..%rw7)
// using carry-free signed bias removal: ((u + 0x78787878) ^ 0x80808080) == u - 8 in [-8..+7].
func emitUnpackW4ToS8x16(b *strings.Builder) {
	for i := 0; i < 4; i++ {
		fmt.Fprintf(b, `    and.b32 %%rw%d, %%p%d, 0x0f0f0f0f; add.s32 %%rw%d, %%rw%d, 0x78787878; xor.b32 %%rw%d, %%rw%d, 0x80808080;
    shr.b32 %%rw%d, %%p%d, 4; and.b32 %%rw%d, %%rw%d, 0x0f0f0f0f; add.s32 %%rw%d, %%rw%d, 0x78787878; xor.b32 %%rw%d, %%rw%d, 0x80808080;
`, i*2, i, i*2, i*2, i*2, i*2, i*2+1, i, i*2+1, i*2+1, i*2+1, i*2+1, i*2+1, i*2+1)
	}
}

// gemm_w4a8_tc_64x16: Ultra-Lean 64x16x64 Marlin-Style W4A8 130-TOPS INT8 Tensor Core GEMM for B = 2..16!
// Cuts X SMEM & L2 traffic in HALF (10KB SMEM, 4:1 W:X ratio) and drops 16 accumulator registers vs 64x32
// -> higher SM occupancy & max GDDR6 bandwidth at B=8 and B=16! Supports Split-K (mode=3).
// Grid: (ceil(B/16), ceil(M/64), splitK), Block: (128, 1, 1)
func emitGemmW4A8_TC_64x16DB(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_w4a8_tc_64x16(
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
.maxntid 128, 1, 1
{
    // EXACTLY 10.0 KB (10,240B = 2,560 b32), 128B-aligned:
    //   s_W: 2 stages x (64 rows x 64B int8 = 4,096B) = 8,192B (Stage A: +0,    Stage B: +4096)
    //   s_X: 2 stages x (16 toks x 64B int8 = 1,024B) = 2,048B (Stage A: +8192, Stage B: +9216)
    .shared .align 128 .b32 s_buf[2560];

    .reg .pred %pg, %pb, %pr, %pF16, %pSplitK, %pLdX;
    .reg .b16 %h0, %hs0, %hs1;
    .reg .b32 %a0, %a1, %fb0, %fb1, %p0, %p1, %p2, %p3, %rw<8>, %rx<4>;
    .reg .s32 %c<8>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %lx, %lc, %lcSmB, %lcW4B, %swzW, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow0, %ldRow1, %ldTok;
    .reg .u32 %M, %K, %B, %mode, %totalGrp, %splitK, %zId, %grpStart, %grpEnd, %nGrp, %grp, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %off, %addr, %tmp64;
    .reg .u64 %wLdRow0, %wLdRow1, %xLdRow, %scPtr0, %scPtr1;
    .reg .f32 %facc<8>, %gs0, %gs1, %xs<4>, %f0, %rv, %bv0, %bv1;

    ld.param.u64 %pw, [p_w4]; ld.param.u64 %px, [p_x]; ld.param.u64 %pwSc, [p_wScale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;    // 0..3 (16 rows/warp -> 64M)
    and.b32 %lane, %tidx, 31;  // 0..31

    shr.u32 %lx, %tidx, 2;     // 0..31
    and.b32 %lc, %tidx, 3;     // 0..3
    shl.b32 %lcSmB, %lc, 4;    // 0, 16, 32, 48
    shl.b32 %lcW4B, %lc, 3;    // 0,  8, 16, 24
    setp.lt.u32 %pLdX, %lx, 16;

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;

    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 6;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 4;

    sub.u32 %u0, %M, 1;
    add.u32 %ldRow0, %rowBase, %lx; add.u32 %ldRow1, %ldRow0, 32;
    min.u32 %ldRow0, %ldRow0, %u0;  min.u32 %ldRow1, %ldRow1, %u0;
    sub.u32 %u0, %B, 1;
    and.b32 %u1, %lx, 15; add.u32 %ldTok, %tokBase, %u1; min.u32 %ldTok, %ldTok, %u0;

    shr.u32 %totalGrp, %K, 7;
    mov.u32 %splitK, %nctaid.z;
    mov.u32 %zId, %ctaid.z;
    mul.lo.u32 %u0, %zId, %totalGrp; div.u32 %grpStart, %u0, %splitK;
    add.u32 %u0, %zId, 1; mul.lo.u32 %u0, %u0, %totalGrp; div.u32 %grpEnd, %u0, %splitK;
    sub.u32 %nGrp, %grpEnd, %grpStart;
    setp.eq.u32 %pg, %nGrp, 0; @%pg bra W416_EXIT;

    mov.u32 %swBase, s_buf;
    add.u32 %sxBase, %swBase, 8192;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0;
    add.u32 %sxLdA, %sxBase, %u0;

    shl.b32 %u0, %wid, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    and.b32 %u0, %lane, 15; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %sxLdmA, %sxBase, %u0;

    shr.u32 %u1, %K, 1;
    shl.b32 %u0, %grpStart, 6; add.u32 %u0, %u0, %lcW4B; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow0, %u1; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %ldRow1, %u1; add.u64 %wLdRow1, %pw, %off; add.u64 %wLdRow1, %wLdRow1, %tmp64;

    shl.b32 %u0, %grpStart, 7; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldTok, %K; add.u64 %xLdRow, %px, %off; add.u64 %xLdRow, %xLdRow, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr1, %pwSc, %off;
`)
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
	}
	b.WriteString(`
    // PROLOGUE: Group 0 Half 0 -> Stage A
    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow0];
    ld.global.nc.v2.b32 {%p2, %p3}, [%wLdRow1];
    @%pLdX ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
	emitUnpackW4ToS8x16(b)
	b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    @%pLdX st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    mov.u32 %grp, 0;
W416_LOOP:
    mov.s32 %c0, 0; mov.s32 %c1, 0; mov.s32 %c2, 0; mov.s32 %c3, 0;
    mov.s32 %c4, 0; mov.s32 %c5, 0; mov.s32 %c6, 0; mov.s32 %c7, 0;

    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow0];
    ld.global.nc.v2.b32 {%p2, %p3}, [%wLdRow1];
    @%pLdX ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
	emitW416_Step(b, "%swLdmA", "%sxLdmA", 0, 0)
	emitUnpackW4ToS8x16(b)
	b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 6144], {%rw4, %rw5, %rw6, %rw7};
    @%pLdX st.shared.v4.b32 [%sxLdA + 1024], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow0];
    @%pg ld.global.nc.v2.b32 {%p2, %p3}, [%wLdRow1];
    setp.lt.and.u32 %pb, %grp, %nGrp, %pLdX;
    @%pb ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    @%pg add.u64 %wLdRow0, %wLdRow0, 32;
    @%pg add.u64 %wLdRow1, %wLdRow1, 32;
    @%pg add.u64 %xLdRow,  %xLdRow,  64;
`)
	emitW416_Step(b, "%swLdmA", "%sxLdmA", 4096, 1024)
	b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
`)
	for i := 0; i < 4; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
	}
	for i := 4; i < 8; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
	}
	b.WriteString(`    @!%pg bra W416_STORE;
`)
	emitUnpackW4ToS8x16(b)
	b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    @%pLdX st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    bra W416_LOOP;

W416_STORE:
    ld.param.u64 %pxSc, [p_xScale]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B]; ld.param.u32 %mode, [p_mode];

    setp.eq.u32 %pF16, %mode, 3;
    setp.gt.u32 %pSplitK, %splitK, 1;
    @%pSplitK mul.wide.u32 %off, %B, %M;
    @%pSplitK shl.b64 %off, %off, 1;
    @%pSplitK cvt.u64.u32 %tmp64, %zId;
    @%pSplitK mul.lo.u64 %off, %off, %tmp64;
    @%pSplitK add.u64 %pout, %pout, %off;

    and.b32 %t, %lane, 3;
    shl.b32 %u0, %t, 1; add.u32 %myTok0, %tokBase, %u0;
`)
	for n := 0; n < 2; n++ {
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8, n*2, n*2)
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8+1, n*2+1, n*2+1)
	}
	b.WriteString(`
    setp.ne.u64 %pb, %pbias, 0;
    setp.eq.u32 %pr, %mode, 1;
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.and.u32 %pg, %myRow0, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    add.u32 %myRow, %myRow0, 8;
    setp.lt.and.u32 %pg, %myRow, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
	for m := 0; m < 2; m++ {
		if m == 0 {
			b.WriteString("    mov.u32 %myRow, %myRow0;\n")
		} else {
			b.WriteString("    add.u32 %myRow, %myRow0, 8;\n")
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra W416_M%d_END;\n", m)
		for n := 0; n < 2; n++ {
			for p := 0; p < 2; p++ {
				fIdx := m*4 + n*2 + p
				xIdx := n*2 + p
				tokOff := n*8 + p
				lbl := fmt.Sprintf("W416_SK_%d_%d_%d", m, n, p)
				lblF16 := fmt.Sprintf("W416_F16_%d_%d_%d", m, n, p)
				fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.ge.u32 %%pg, %%tt, %%B; @%%pg bra %s;
    mul.f32 %%f0, %%facc%d, %%xs%d;
    @%%pF16 bra %s;
    add.f32 %%f0, %%f0, %%bv%d;
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr];
    @%%pr add.f32 %%f0, %%f0, %%rv;
    st.global.f32 [%%addr], %%f0;
    bra %s;
%s:
    cvt.rn.f16.f32 %%h0, %%f0;
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
%s:
`, tokOff, lbl, fIdx, xIdx, lblF16, m, lbl, lblF16, lbl)
			}
		}
		fmt.Fprintf(b, "W416_M%d_END:\n", m)
	}
	b.WriteString("W416_EXIT:\n    ret;\n}\n")
}

func emitW416_Step(b *strings.Builder, sw, sx string, stageWOff, stageXOff int) {
	for kStep := 0; kStep < 4; kStep++ {
		if kStep == 0 {
			if stageWOff == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%s];\n", sw)
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%fb0, %%fb1}, [%s];\n", sx)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%s + %d];\n", sw, stageWOff)
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%fb0, %%fb1}, [%s + %d];\n", sx, stageXOff)
			}
		} else {
			x := kStep * 16
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%%sAddr + %d];\n", sw, x, stageWOff)
			fmt.Fprintf(b, "    xor.b32 %%sAddr, %s, %d; ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%fb0, %%fb1}, [%%sAddr + %d];\n", sx, x, stageXOff)
		}
		for n := 0; n < 2; n++ {
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a0}, {%%fb%d}, {%%c%d, %%c%d};\n",
				n*2, n*2+1, n, n*2, n*2+1)
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a1}, {%%fb%d}, {%%c%d, %%c%d};\n",
				4+n*2, 4+n*2+1, n, 4+n*2, 4+n*2+1)
		}
	}
}

// gemm_w4a8_qkv_64x16: Single-Launch Fused Q+K+V W4A8 130-TOPS INT8 TC GEMM for B = 2..16!
// Eliminates SM under-occupancy on small Wk/Wv (16 CTAs -> 96 fused CTAs = 2.4 waves on 40 SMs!)
// and cuts 72 kernel launches/step. Requires qDim%64==0 && kvDim%64==0.
// Grid: (ceil(B/16), (qDim+2*kvDim)/64, 1), Block: (128, 1, 1)
func emitGemmW4A8_QKV_64x16DB(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_w4a8_qkv_64x16(
    .param .u64 p_wq,  .param .u64 p_wk,  .param .u64 p_wv,
    .param .u64 p_sq,  .param .u64 p_sk,  .param .u64 p_sv,
    .param .u64 p_bq,  .param .u64 p_bk,  .param .u64 p_bv,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_dq,  .param .u64 p_dk,  .param .u64 p_dv,
    .param .u32 p_qDim, .param .u32 p_kvDim, .param .u32 p_K, .param .u32 p_B
)
.maxntid 128, 1, 1
{
    .shared .align 128 .b32 s_buf[2560];
    .reg .pred %pg, %pb, %pLdX, %p1, %p2;
    .reg .b16 %hs0, %hs1;
    .reg .b32 %a0, %a1, %fb0, %fb1, %p0, %p1r, %p2r, %p3, %rw<8>, %rx<4>;
    .reg .s32 %c<8>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %lx, %lc, %lcSmB, %lcW4B, %swzW, %ldSwzB;
    .reg .u32 %gRowBase, %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow0, %ldRow1, %ldTok;
    .reg .u32 %qDim, %kvDim, %qkDim, %M, %K, %B, %nGrp, %grp, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %off, %addr, %tmp64;
    .reg .u64 %wLdRow0, %wLdRow1, %xLdRow, %scPtr0, %scPtr1;
    .reg .f32 %facc<8>, %gs0, %gs1, %xs<4>, %f0, %bv0, %bv1;

    ld.param.u32 %qDim, [p_qDim]; ld.param.u32 %kvDim, [p_kvDim];
    ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];
    ld.param.u64 %px, [p_x];

    mov.u32 %u0, %ctaid.y; shl.b32 %gRowBase, %u0, 6;
    add.u32 %qkDim, %qDim, %kvDim;
    setp.lt.u32 %p1, %gRowBase, %qDim; @%p1 bra W4QKV_SEL_Q;
    setp.lt.u32 %p2, %gRowBase, %qkDim; @%p2 bra W4QKV_SEL_K;
    ld.param.u64 %pw, [p_wv]; ld.param.u64 %pwSc, [p_sv]; ld.param.u64 %pbias, [p_bv]; ld.param.u64 %pout, [p_dv];
    sub.u32 %rowBase, %gRowBase, %qkDim; mov.u32 %M, %kvDim; bra W4QKV_RUN;
W4QKV_SEL_K:
    ld.param.u64 %pw, [p_wk]; ld.param.u64 %pwSc, [p_sk]; ld.param.u64 %pbias, [p_bk]; ld.param.u64 %pout, [p_dk];
    sub.u32 %rowBase, %gRowBase, %qDim; mov.u32 %M, %kvDim; bra W4QKV_RUN;
W4QKV_SEL_Q:
    ld.param.u64 %pw, [p_wq]; ld.param.u64 %pwSc, [p_sq]; ld.param.u64 %pbias, [p_bq]; ld.param.u64 %pout, [p_dq];
    mov.u32 %rowBase, %gRowBase; mov.u32 %M, %qDim;

W4QKV_RUN:
    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %lx, %tidx, 2; and.b32 %lc, %tidx, 3;
    shl.b32 %lcSmB, %lc, 4; shl.b32 %lcW4B, %lc, 3;
    setp.lt.u32 %pLdX, %lx, 16;

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 4;

    sub.u32 %u0, %M, 1;
    add.u32 %ldRow0, %rowBase, %lx; add.u32 %ldRow1, %ldRow0, 32;
    min.u32 %ldRow0, %ldRow0, %u0;  min.u32 %ldRow1, %ldRow1, %u0;
    sub.u32 %u0, %B, 1;
    and.b32 %u1, %lx, 15; add.u32 %ldTok, %tokBase, %u1; min.u32 %ldTok, %ldTok, %u0;

    shr.u32 %nGrp, %K, 7;
    setp.eq.u32 %pg, %nGrp, 0; @%pg bra W4QKV_EXIT;

    mov.u32 %swBase, s_buf; add.u32 %sxBase, %swBase, 8192;
    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0; add.u32 %sxLdA, %sxBase, %u0;

    shl.b32 %u0, %wid, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW; add.u32 %swLdmA, %swBase, %u0;
    and.b32 %u0, %lane, 15; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW; add.u32 %sxLdmA, %sxBase, %u0;

    shr.u32 %u1, %K, 1;
    cvt.u64.u32 %tmp64, %lcW4B;
    mul.wide.u32 %off, %ldRow0, %u1; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %ldRow1, %u1; add.u64 %wLdRow1, %pw, %off; add.u64 %wLdRow1, %wLdRow1, %tmp64;
    cvt.u64.u32 %tmp64, %lcSmB;
    mul.wide.u32 %off, %ldTok, %K; add.u64 %xLdRow, %px, %off; add.u64 %xLdRow, %xLdRow, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1; add.u64 %scPtr1, %pwSc, %off;

    mov.f32 %facc0, 0f00000000; mov.f32 %facc1, 0f00000000; mov.f32 %facc2, 0f00000000; mov.f32 %facc3, 0f00000000;
    mov.f32 %facc4, 0f00000000; mov.f32 %facc5, 0f00000000; mov.f32 %facc6, 0f00000000; mov.f32 %facc7, 0f00000000;

    ld.global.nc.v2.b32 {%p0, %p1r}, [%wLdRow0];
    ld.global.nc.v2.b32 {%p2r, %p3}, [%wLdRow1];
    @%pLdX ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
	emitUnpackW4QKV(b)
	b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    @%pLdX st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    mov.u32 %grp, 0;
W4QKV_LOOP:
    mov.s32 %c0, 0; mov.s32 %c1, 0; mov.s32 %c2, 0; mov.s32 %c3, 0;
    mov.s32 %c4, 0; mov.s32 %c5, 0; mov.s32 %c6, 0; mov.s32 %c7, 0;

    ld.global.nc.v2.b32 {%p0, %p1r}, [%wLdRow0];
    ld.global.nc.v2.b32 {%p2r, %p3}, [%wLdRow1];
    @%pLdX ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
	emitW416_Step(b, "%swLdmA", "%sxLdmA", 0, 0)
	emitUnpackW4QKV(b)
	b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 6144], {%rw4, %rw5, %rw6, %rw7};
    @%pLdX st.shared.v4.b32 [%sxLdA + 1024], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v2.b32 {%p0, %p1r}, [%wLdRow0];
    @%pg ld.global.nc.v2.b32 {%p2r, %p3}, [%wLdRow1];
    setp.lt.and.u32 %pb, %grp, %nGrp, %pLdX;
    @%pb ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    @%pg add.u64 %wLdRow0, %wLdRow0, 32;
    @%pg add.u64 %wLdRow1, %wLdRow1, 32;
    @%pg add.u64 %xLdRow,  %xLdRow,  64;
`)
	emitW416_Step(b, "%swLdmA", "%sxLdmA", 4096, 1024)
	b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
`)
	for i := 0; i < 4; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
	}
	for i := 4; i < 8; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
	}
	b.WriteString(`    @!%pg bra W4QKV_STORE;
`)
	emitUnpackW4QKV(b)
	b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    @%pLdX st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    bra W4QKV_LOOP;

W4QKV_STORE:
    ld.param.u64 %pxSc, [p_xScale];
    and.b32 %t, %lane, 3;
    shl.b32 %u0, %t, 1; add.u32 %myTok0, %tokBase, %u0;
`)
	for n := 0; n < 2; n++ {
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8, n*2, n*2)
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8+1, n*2+1, n*2+1)
	}
	b.WriteString(`
    setp.ne.u64 %pb, %pbias, 0;
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.and.u32 %pg, %myRow0, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    add.u32 %myRow, %myRow0, 8;
    setp.lt.and.u32 %pg, %myRow, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
	for m := 0; m < 2; m++ {
		if m == 0 {
			b.WriteString("    mov.u32 %myRow, %myRow0;\n")
		} else {
			b.WriteString("    add.u32 %myRow, %myRow0, 8;\n")
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra W4QKV_M%d_END;\n", m)
		for n := 0; n < 2; n++ {
			for p := 0; p < 2; p++ {
				fIdx := m*4 + n*2 + p
				xIdx := n*2 + p
				tokOff := n*8 + p
				lbl := fmt.Sprintf("W4QKV_SK_%d_%d_%d", m, n, p)
				fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.ge.u32 %%pg, %%tt, %%B; @%%pg bra %s;
    mul.f32 %%f0, %%facc%d, %%xs%d; add.f32 %%f0, %%f0, %%bv%d;
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    st.global.f32 [%%addr], %%f0;
%s:
`, tokOff, lbl, fIdx, xIdx, m, lbl)
			}
		}
		fmt.Fprintf(b, "W4QKV_M%d_END:\n", m)
	}
	b.WriteString("W4QKV_EXIT:\n    ret;\n}\n")
}

// gemm_w4a8_gateup_64x16: Fused 1-Launch W4A8 Gate(W1) + Up(W3) -> FP16 for B <= 16!
// Eliminates 36 kernel launches/step, keeps X hot in L2 across W1 & W3, and eliminates W1/W3 wave tails!
// Grid: (ceil(B/16), 2*(hidden/64), 1), Block: (128, 1, 1)
func emitGemmW4A8_GateUp_64x16DB(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_w4a8_gateup_64x16(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_o1,  .param .u64 p_o3,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid 128, 1, 1
.minnctapersm 4
{
    .shared .align 128 .b32 s_buf[2560];
    .reg .pred %pg, %pb, %pLdX, %pIsUp;
    .reg .b16 %h0, %hs0, %hs1;
    .reg .b32 %a0, %a1, %fb0, %fb1, %p0, %p1r, %p2r, %p3, %rw<8>, %rx<4>;
    .reg .s32 %c<8>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %lx, %lc, %lcSmB, %lcW4B, %swzW, %ldSwzB;
    .reg .u32 %gRowBase, %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow0, %ldRow1, %ldTok;
    .reg .u32 %M, %K, %B, %nGrp, %grp, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %off, %addr, %tmp64;
    .reg .u64 %wLdRow0, %wLdRow1, %xLdRow, %scPtr0, %scPtr1;
    .reg .f32 %facc<8>, %gs0, %gs1, %xs<4>, %f0;

    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];
    ld.param.u64 %px, [p_x];

    mov.u32 %u0, %ctaid.y; shl.b32 %gRowBase, %u0, 6;
    setp.ge.u32 %pIsUp, %gRowBase, %M;
    @%pIsUp bra W4GU_SEL_UP;
    ld.param.u64 %pw, [p_w1]; ld.param.u64 %pwSc, [p_s1]; ld.param.u64 %pout, [p_o1];
    mov.u32 %rowBase, %gRowBase; bra W4GU_RUN;
W4GU_SEL_UP:
    ld.param.u64 %pw, [p_w3]; ld.param.u64 %pwSc, [p_s3]; ld.param.u64 %pout, [p_o3];
    sub.u32 %rowBase, %gRowBase, %M;

W4GU_RUN:
    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %lx, %tidx, 2; and.b32 %lc, %tidx, 3;
    shl.b32 %lcSmB, %lc, 4; shl.b32 %lcW4B, %lc, 3;
    setp.lt.u32 %pLdX, %lx, 16;

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 4;

    sub.u32 %u0, %M, 1;
    add.u32 %ldRow0, %rowBase, %lx; add.u32 %ldRow1, %ldRow0, 32;
    min.u32 %ldRow0, %ldRow0, %u0;  min.u32 %ldRow1, %ldRow1, %u0;
    sub.u32 %u0, %B, 1;
    and.b32 %u1, %lx, 15; add.u32 %ldTok, %tokBase, %u1; min.u32 %ldTok, %ldTok, %u0;

    shr.u32 %nGrp, %K, 7;
    setp.eq.u32 %pg, %nGrp, 0; @%pg bra W4GU_EXIT;

    mov.u32 %swBase, s_buf; add.u32 %sxBase, %swBase, 8192;
    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0; add.u32 %sxLdA, %sxBase, %u0;

    shl.b32 %u0, %wid, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW; add.u32 %swLdmA, %swBase, %u0;
    and.b32 %u0, %lane, 15; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW; add.u32 %sxLdmA, %sxBase, %u0;

    shr.u32 %u1, %K, 1;
    cvt.u64.u32 %tmp64, %lcW4B;
    mul.wide.u32 %off, %ldRow0, %u1; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %ldRow1, %u1; add.u64 %wLdRow1, %pw, %off; add.u64 %wLdRow1, %wLdRow1, %tmp64;
    cvt.u64.u32 %tmp64, %lcSmB;
    mul.wide.u32 %off, %ldTok, %K; add.u64 %xLdRow, %px, %off; add.u64 %xLdRow, %xLdRow, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1; add.u64 %scPtr1, %pwSc, %off;

    mov.f32 %facc0, 0f00000000; mov.f32 %facc1, 0f00000000; mov.f32 %facc2, 0f00000000; mov.f32 %facc3, 0f00000000;
    mov.f32 %facc4, 0f00000000; mov.f32 %facc5, 0f00000000; mov.f32 %facc6, 0f00000000; mov.f32 %facc7, 0f00000000;

    ld.global.nc.v2.b32 {%p0, %p1r}, [%wLdRow0];
    ld.global.nc.v2.b32 {%p2r, %p3}, [%wLdRow1];
    @%pLdX ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
	emitUnpackW4QKV(b)
	b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    @%pLdX st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    mov.u32 %grp, 0;
W4GU_LOOP:
    mov.s32 %c0, 0; mov.s32 %c1, 0; mov.s32 %c2, 0; mov.s32 %c3, 0;
    mov.s32 %c4, 0; mov.s32 %c5, 0; mov.s32 %c6, 0; mov.s32 %c7, 0;

    ld.global.nc.v2.b32 {%p0, %p1r}, [%wLdRow0];
    ld.global.nc.v2.b32 {%p2r, %p3}, [%wLdRow1];
    @%pLdX ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow0, %wLdRow0, 32; add.u64 %wLdRow1, %wLdRow1, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
	emitW416_Step(b, "%swLdmA", "%sxLdmA", 0, 0)
	emitUnpackW4QKV(b)
	b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 6144], {%rw4, %rw5, %rw6, %rw7};
    @%pLdX st.shared.v4.b32 [%sxLdA + 1024], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v2.b32 {%p0, %p1r}, [%wLdRow0];
    @%pg ld.global.nc.v2.b32 {%p2r, %p3}, [%wLdRow1];
    setp.lt.and.u32 %pb, %grp, %nGrp, %pLdX;
    @%pb ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    @%pg add.u64 %wLdRow0, %wLdRow0, 32;
    @%pg add.u64 %wLdRow1, %wLdRow1, 32;
    @%pg add.u64 %xLdRow,  %xLdRow,  64;
`)
	emitW416_Step(b, "%swLdmA", "%sxLdmA", 4096, 1024)
	b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
`)
	for i := 0; i < 4; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
	}
	for i := 4; i < 8; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
	}
	b.WriteString(`    @!%pg bra W4GU_STORE;
`)
	emitUnpackW4QKV(b)
	b.WriteString(`    st.shared.v4.b32 [%swLdA],        {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLdA + 2048], {%rw4, %rw5, %rw6, %rw7};
    @%pLdX st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    bra W4GU_LOOP;

W4GU_STORE:
    ld.param.u64 %pxSc, [p_xScale];
    and.b32 %t, %lane, 3;
    shl.b32 %u0, %t, 1; add.u32 %myTok0, %tokBase, %u0;
`)
	for n := 0; n < 2; n++ {
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8, n*2, n*2)
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8+1, n*2+1, n*2+1)
	}
	for m := 0; m < 2; m++ {
		if m == 0 {
			b.WriteString("    mov.u32 %myRow, %myRow0;\n")
		} else {
			b.WriteString("    add.u32 %myRow, %myRow0, 8;\n")
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra W4GU_M%d_END;\n", m)
		for n := 0; n < 2; n++ {
			for p := 0; p < 2; p++ {
				fIdx := m*4 + n*2 + p
				xIdx := n*2 + p
				tokOff := n*8 + p
				lbl := fmt.Sprintf("W4GU_SK_%d_%d_%d", m, n, p)
				fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.ge.u32 %%pg, %%tt, %%B; @%%pg bra %s;
    mul.f32 %%f0, %%facc%d, %%xs%d;
    cvt.rn.f16.f32 %%h0, %%f0;
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
%s:
`, tokOff, lbl, fIdx, xIdx, lbl)
			}
		}
		fmt.Fprintf(b, "W4GU_M%d_END:\n", m)
	}
	b.WriteString("W4GU_EXIT:\n    ret;\n}\n")
}

func emitUnpackW4QKV(b *strings.Builder) {
	ps := [4]string{"%p0", "%p1r", "%p2r", "%p3"}
	for i, pr := range ps {
		fmt.Fprintf(b, `    and.b32 %%rw%d, %s, 0x0f0f0f0f; add.s32 %%rw%d, %%rw%d, 0x78787878; xor.b32 %%rw%d, %%rw%d, 0x80808080;
    shr.b32 %%rw%d, %s, 4; and.b32 %%rw%d, %%rw%d, 0x0f0f0f0f; add.s32 %%rw%d, %%rw%d, 0x78787878; xor.b32 %%rw%d, %%rw%d, 0x80808080;
`, i*2, pr, i*2, i*2, i*2, i*2, i*2+1, pr, i*2+1, i*2+1, i*2+1, i*2+1, i*2+1, i*2+1)
	}
}

// emitW4TC64x64Core emits the 8-Warp 64x64x64 Marlin-Style W4A8 130-TOPS INT8 Tensor Core loop
// with 128-bit coalesced SMEM epilogue (reusing the 16KB K-loop s_buf — 0 extra SMEM, 16x fewer global store txns!).
// epilogueMode: 0 = full mode (0=f32, 1=f32+res, 3=f16), 1 = QKV f32+bias, 2 = GateUp f16
func emitW4TC64x64Core(b *strings.Builder, pfx string, epilogueMode, targetSM int) {
	sm80 := targetSM >= 80
	fmt.Fprintf(b, `    sub.u32 %%u0, %%M, 1; add.u32 %%ldRow, %%rowBase, %%lx; min.u32 %%ldRow, %%ldRow, %%u0;
    sub.u32 %%u0, %%B, 1; add.u32 %%ldTok, %%tokBase, %%lx; min.u32 %%ldTok, %%ldTok, %%u0;

    shr.u32 %%totalGrp, %%K, 7;
`)
	if epilogueMode == 0 || epilogueMode == 3 || epilogueMode == 4 {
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
	b.WriteString(`    mov.u32 %swBase, s_buf;
    add.u32 %sxBase, %swBase, 8192;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0;
    add.u32 %sxLdA, %sxBase, %u0;
`)
	if sm80 {
		b.WriteString(`    // sm_80+/sm_89 ldmatrix.x4 layout for 4x-larger mma.m16n8k32.s8!
    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 4; xor.b32 %u1, %u1, %tt; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 3; and.b32 %tt, %tt, 1; xor.b32 %u1, %u1, %tt; shl.b32 %swzB, %u1, 4;
    shl.b32 %u1, %warpN, 5; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	} else {
		b.WriteString(`    shl.b32 %u0, %warpM, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	}
	b.WriteString(`
    shr.u32 %u1, %K, 1;
    shl.b32 %u0, %grpStart, 6; add.u32 %u0, %u0, %lcW4B; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow, %u1; add.u64 %wLdRow, %pw, %off; add.u64 %wLdRow, %wLdRow, %tmp64;

    shl.b32 %u0, %grpStart, 7; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldTok, %K; add.u64 %xLdRow, %px, %off; add.u64 %xLdRow, %xLdRow, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr1, %pwSc, %off;
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
	}
	if sm80 {
		b.WriteString(`
    // PROLOGUE (sm_80+/sm_89): cp.async X (register-bypassing!) + L2::256B W4 -> Stage A
    cp.async.cg.shared.global [%sxLdA], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x8(b)
		fmt.Fprintf(b, `    st.shared.v4.b32 [%%swLdA], {%%rw0, %%rw1, %%rw2, %%rw3};
    cp.async.wait_all;
    bar.sync 0;

    mov.u32 %%grp, 0;
%s_LOOP:
`, pfx)
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`
    cp.async.cg.shared.global [%sxLdA + 4096], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, true)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%fb0, %fb1, %fb2, %fb3};
    cp.async.wait_all;
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg cp.async.cg.shared.global [%sxLdA], [%xLdRow], 16;
    @%pg cp.async.commit_group;
    @%pg ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pg add.u64 %wLdRow, %wLdRow, 32;
    @%pg add.u64 %xLdRow, %xLdRow, 64;
`)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 4096, 4096, true)
		b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
`)
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 8; i < 16; i++ {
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
    // PROLOGUE: Group 0 Half 0 -> Stage A
    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x8(b)
		fmt.Fprintf(b, `    st.shared.v4.b32 [%%swLdA], {%%rw0, %%rw1, %%rw2, %%rw3};
    st.shared.v4.b32 [%%sxLdA], {%%rx0, %%rx1, %%rx2, %%rx3};
    bar.sync 0;

    mov.u32 %%grp, 0;
%s_LOOP:
`, pfx)
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`
    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 0, 0, 0, 4)
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA + 4096], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pg ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    @%pg add.u64 %wLdRow, %wLdRow, 32;
    @%pg add.u64 %xLdRow, %xLdRow, 64;
`)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 4096, 4096, 0, 4)
		b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
`)
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 8; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		fmt.Fprintf(b, "    @!%%pg bra %s_STORE;\n", pfx)
		emitUnpackW4ToS8x8(b)
		fmt.Fprintf(b, `    st.shared.v4.b32 [%%swLdA], {%%rw0, %%rw1, %%rw2, %%rw3};
    st.shared.v4.b32 [%%sxLdA], {%%rx0, %%rx1, %%rx2, %%rx3};
    bar.sync 0;
    bra %s_LOOP;
`, pfx)
	}
	fmt.Fprintf(b, `
%s_STORE:
    ld.param.u64 %%pxSc, [p_xScale];
`, pfx)

	if epilogueMode == 3 {
		b.WriteString(`    ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B]; ld.param.u32 %mode, [p_mode];
`)
	} else if epilogueMode == 4 {
		b.WriteString(`    ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B];
    mov.u32 %splitK, %nctaid.z;
    mov.u32 %zId, %ctaid.z;
    setp.gt.u32 %pSplitK, %splitK, 1;
    @%pSplitK mul.wide.u32 %off, %B, %M;
    @%pSplitK shl.b64 %off, %off, 1;
    @%pSplitK cvt.u64.u32 %tmp64, %zId;
    @%pSplitK mul.lo.u64 %off, %off, %tmp64;
    @%pSplitK add.u64 %pout, %pout, %off;
`)
	} else if epilogueMode == 0 {
		b.WriteString(`    ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B]; ld.param.u32 %mode, [p_mode];
    setp.eq.u32 %pF16, %mode, 3;
    setp.gt.u32 %pSplitK, %splitK, 1;
    @%pSplitK mul.wide.u32 %off, %B, %M;
    @%pSplitK shl.b64 %off, %off, 1;
    @%pSplitK cvt.u64.u32 %tmp64, %zId;
    @%pSplitK mul.lo.u64 %off, %off, %tmp64;
    @%pSplitK add.u64 %pout, %pout, %off;
`)
	}

	b.WriteString(`    and.b32 %t, %lane, 3;
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8, n*2, n*2)
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8+1, n*2+1, n*2+1)
	}
	for m := 0; m < 2; m++ {
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    mul.f32 %%facc%d, %%facc%d, %%xs%d;\n", m*8+k, m*8+k, k)
		}
	}

	// Emit coalesced 128-bit FP16 epilogue helper (s_buf[localTok*144 + localRow*2], 2 x st.global.v4.b32/thread!)
	emitF16Coalesced := func(label string) {
		fmt.Fprintf(b, `%s:
    bar.sync 0;
    shl.b32 %%u0, %%warpM, 4; add.u32 %%u0, %%u0, %%g; shl.b32 %%u0, %%u0, 1; // localRow0 * 2
    shl.b32 %%u1, %%warpN, 5; shl.b32 %%tt, %%t, 1; add.u32 %%u1, %%u1, %%tt; // localTok0 (0..63)
    mad.lo.u32 %%sAddr, %%u1, 144, %%u0; add.u32 %%sAddr, %%swBase, %%sAddr;
`, label)
		for m := 0; m < 2; m++ {
			rowB := m * 16
			for n := 0; n < 4; n++ {
				for p := 0; p < 2; p++ {
					fIdx := m*8 + n*2 + p
					offB := (n*8+p)*144 + rowB
					fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%facc%d; st.shared.b16 [%%sAddr + %d], %%h0;\n", fIdx, offB)
				}
			}
		}
		fmt.Fprintf(b, `    bar.sync 0;
    // 256 threads x 2 coalesced 128-bit stores (8 contiguous FP16 rows = 16B per store!)
    shr.u32 %%u1, %%tidx, 3;         // eTok = 0..31
    and.b32 %%u0, %%tidx, 7; shl.b32 %%u0, %%u0, 3; // eRow = 0,8,..,56
    add.u32 %%myRow, %%rowBase, %%u0;
    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra %s_EXIT;
    shl.b32 %%u0, %%u0, 1; mad.lo.u32 %%sAddr, %%u1, 144, %%u0; add.u32 %%sAddr, %%swBase, %%sAddr;

    add.u32 %%tt, %%tokBase, %%u1;
    setp.lt.u32 %%pg, %%tt, %%B;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sAddr];
    @%%pg mad.lo.u32 %%u0, %%tt, %%M, %%myRow;
    @%%pg mul.wide.u32 %%off, %%u0, 2; @%%pg add.u64 %%addr, %%pout, %%off;
    @%%pg st.global.v4.b32 [%%addr], {%%rw0, %%rw1, %%rw2, %%rw3};

    add.u32 %%tt, %%tt, 32;
    setp.lt.u32 %%pg, %%tt, %%B;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sAddr + 4608];
    @%%pg mad.lo.u32 %%u0, %%tt, %%M, %%myRow;
    @%%pg mul.wide.u32 %%off, %%u0, 2; @%%pg add.u64 %%addr, %%pout, %%off;
    @%%pg st.global.v4.b32 [%%addr], {%%rw0, %%rw1, %%rw2, %%rw3};
`, pfx)
	}

	// Emit coalesced 128-bit FP32 epilogue helper (2 x 32-tok passes in s_buf[localTok32*272 + localRow*4])
	emitF32Coalesced := func(withRes bool) {
		b.WriteString(`    setp.ne.u64 %pb, %pbias, 0;
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.and.u32 %pg, %myRow0, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    add.u32 %myRow, %myRow0, 8;
    setp.lt.and.u32 %pg, %myRow, %M, %pb;
    @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv0;\n", i, i)
		}
		for i := 8; i < 16; i++ {
			fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv1;\n", i, i)
		}
		if withRes {
			b.WriteString("    setp.eq.u32 %pr, %mode, 1;\n")
		}
		b.WriteString(`    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 2; // localRow0 * 4
    shl.b32 %u1, %t, 1; mad.lo.u32 %sAddr, %u1, 272, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
		for half := 0; half < 2; half++ {
			fmt.Fprintf(b, `    bar.sync 0;
    setp.eq.u32 %%pg, %%warpN, %d;
    @!%%pg bra %s_H%d_RD;
`, half, pfx, half)
			for m := 0; m < 2; m++ {
				rowB := m * 32
				for n := 0; n < 4; n++ {
					for p := 0; p < 2; p++ {
						fIdx := m*8 + n*2 + p
						offB := (n*8+p)*272 + rowB
						fmt.Fprintf(b, "    st.shared.f32 [%%sAddr + %d], %%facc%d;\n", offB, fIdx)
					}
				}
			}
			fmt.Fprintf(b, `%s_H%d_RD:
    bar.sync 0;
    shr.u32 %%u1, %%tidx, 4;                        // eTok = 0..15
    and.b32 %%u0, %%tidx, 15; shl.b32 %%u0, %%u0, 2; // eRow = 0,4,..,60
    add.u32 %%myRow, %%rowBase, %%u0;
    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra %s_H%d_END;
    shl.b32 %%u0, %%u0, 2; mad.lo.u32 %%sxLdA, %%u1, 272, %%u0; add.u32 %%sxLdA, %%swBase, %%sxLdA;
`, pfx, half, pfx, half)
			for sub := 0; sub < 2; sub++ {
				tokOff := half*32 + sub*16
				smOff := sub * 16 * 272
				fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @!%%pg bra %s_H%d_S%d_SK;
    ld.shared.v4.f32 {%%xs0, %%xs1, %%xs2, %%xs3}, [%%sxLdA + %d];
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
`, tokOff, pfx, half, sub, smOff)
				if withRes {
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
	}

	if epilogueMode == 3 {
		emitF32Coalesced(true)
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	} else if epilogueMode == 4 {
		emitF16Coalesced(pfx + "_F16_EPI")
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	} else if epilogueMode == 0 {
		fmt.Fprintf(b, "    @%%pF16 bra %s_F16_EPI;\n", pfx)
		emitF32Coalesced(true)
		fmt.Fprintf(b, "    bra %s_EXIT;\n", pfx)
		emitF16Coalesced(pfx + "_F16_EPI")
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	} else if epilogueMode == 1 {
		emitF32Coalesced(false)
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	} else {
		emitF16Coalesced(pfx + "_F16_EPI")
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	}
}

// gemm_w4a8_tc_64x64: 8-Warp 64x64x64 Marlin-Style W4A8 130-TOPS INT8 Tensor Core GEMM for B = 33..64!
// Coalesced 128-bit SMEM epilogue + Group-8 L2 CTA swizzle + Split-K support (mode=3).
// Grid: (ceil(B/64), ceil(M/64), splitK), Block: (256, 1, 1)
func emitGemmW4A8_TC_64x64DB(b *strings.Builder, targetSM int) {
	b.WriteString(`
.visible .entry gemm_w4a8_tc_64x64(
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
    .shared .align 128 .b32 s_buf[4096];

    .reg .pred %pg, %pb, %pr, %pF16, %pSplitK;
    .reg .b16 %h0, %hs0, %hs1;
    .reg .b32 %a<4>, %fb<4>, %p0, %p1, %rw<4>, %rx<4>;
    .reg .s32 %c<16>;
    .reg .u32 %tidx, %wid, %lane, %warpM, %warpN, %g, %t, %lx, %lc, %lcSmB, %lcW4B, %swzB, %swzW, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow, %ldTok;
    .reg .u32 %M, %K, %B, %mode, %totalGrp, %splitK, %zId, %grpStart, %grpEnd, %nGrp, %grp, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %off, %addr, %tmp64;
    .reg .u64 %wLdRow, %xLdRow, %scPtr0, %scPtr1;
    .reg .f32 %facc<16>, %gs0, %gs1, %xs<8>, %f0, %bv0, %bv1;

    ld.param.u64 %pw, [p_w4]; ld.param.u64 %px, [p_x]; ld.param.u64 %pwSc, [p_wScale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    shr.u32 %warpM, %wid, 1;
    and.b32 %warpN, %wid, 1;

    shr.u32 %lx, %tidx, 2;
    and.b32 %lc, %tidx, 3;
    shl.b32 %lcSmB, %lc, 4;
    shl.b32 %lcW4B, %lc, 3;

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;

    // Group-8 M-tile L2 CTA swizzling
    mov.u32 %u0, %ctaid.y; mov.u32 %u1, %ctaid.x;
    mov.u32 %tt, %nctaid.x;
    setp.le.u32 %pg, %tt, 1; @%pg bra W464_NOSWZ;
    mad.lo.u32 %grp, %u0, %tt, %u1;
    mov.u32 %u0, %nctaid.y;
    shl.b32 %u1, %tt, 3;
    div.u32 %myRow0, %grp, %u1;
    rem.u32 %myTok0, %grp, %u1;
    shl.b32 %myRow, %myRow0, 3;
    sub.u32 %tt, %u0, %myRow;
    min.u32 %tt, %tt, 8;
    rem.u32 %u1, %myTok0, %tt;
    add.u32 %u0, %myRow, %u1;
    div.u32 %u1, %myTok0, %tt;
W464_NOSWZ:
    shl.b32 %rowBase, %u0, 6;
    shl.b32 %tokBase, %u1, 6;
`)
	emitW4TC64x64Core(b, "W464", 3, targetSM)
}

// gemm_w4a8_tc_64x64_f16: Dedicated 80-register (3 CTAs/SM = 24 warps/SM!) FP16 + Split-K 64x64 W4A8 GEMM
// with 128-bit coalesced SMEM epilogue + Group-8 L2 CTA swizzle for Gate/Up & Split-K W2 at B = 33..64!
func emitGemmW4A8_TC_64x64F16DB(b *strings.Builder, targetSM int) {
	b.WriteString(`
.visible .entry gemm_w4a8_tc_64x64_f16(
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
    .shared .align 128 .b32 s_buf[4096];

    .reg .pred %pg, %pSplitK;
    .reg .b16 %h0, %hs0, %hs1;
    .reg .b32 %a<4>, %fb<4>, %p0, %p1, %rw<4>, %rx<4>;
    .reg .s32 %c<16>;
    .reg .u32 %tidx, %wid, %lane, %warpM, %warpN, %g, %t, %lx, %lc, %lcSmB, %lcW4B, %swzB, %swzW, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow, %ldTok;
    .reg .u32 %M, %K, %B, %totalGrp, %splitK, %zId, %grpStart, %grpEnd, %nGrp, %grp, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %off, %addr, %tmp64;
    .reg .u64 %wLdRow, %xLdRow, %scPtr0, %scPtr1;
    .reg .f32 %facc<16>, %gs0, %gs1, %xs<8>, %f0;

    ld.param.u64 %pw, [p_w4]; ld.param.u64 %px, [p_x]; ld.param.u64 %pwSc, [p_wScale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    shr.u32 %warpM, %wid, 1;
    and.b32 %warpN, %wid, 1;

    shr.u32 %lx, %tidx, 2;
    and.b32 %lc, %tidx, 3;
    shl.b32 %lcSmB, %lc, 4;
    shl.b32 %lcW4B, %lc, 3;

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;

    // Group-8 M-tile L2 CTA swizzling
    mov.u32 %u0, %ctaid.y; mov.u32 %u1, %ctaid.x;
    mov.u32 %tt, %nctaid.x;
    setp.le.u32 %pg, %tt, 1; @%pg bra W464F_NOSWZ;
    mad.lo.u32 %grp, %u0, %tt, %u1;
    mov.u32 %u0, %nctaid.y;
    shl.b32 %u1, %tt, 3;
    div.u32 %myRow0, %grp, %u1;
    rem.u32 %myTok0, %grp, %u1;
    shl.b32 %myRow, %myRow0, 3;
    sub.u32 %tt, %u0, %myRow;
    min.u32 %tt, %tt, 8;
    rem.u32 %u1, %myTok0, %tt;
    add.u32 %u0, %myRow, %u1;
    div.u32 %u1, %myTok0, %tt;
W464F_NOSWZ:
    shl.b32 %rowBase, %u0, 6;
    shl.b32 %tokBase, %u1, 6;
`)
	emitW4TC64x64Core(b, "W464F", 4, targetSM)
}

// gemm_w4a8_qkv_64x64: Fused 1-Launch 64x64 W4A8 QKV GEMM for B = 33..64!
// Eliminates 60% idle SMs on Wk/Wv + reads X once + 128-bit coalesced FP32 stores!
// Grid: (ceil(B/64), (qDim + 2*kvDim)/64, 1), Block: (256, 1, 1)
func emitGemmW4A8_QKV_64x64DB(b *strings.Builder, targetSM int) {
	b.WriteString(`
.visible .entry gemm_w4a8_qkv_64x64(
    .param .u64 p_wq,  .param .u64 p_wk,  .param .u64 p_wv,
    .param .u64 p_sq,  .param .u64 p_sk,  .param .u64 p_sv,
    .param .u64 p_bq,  .param .u64 p_bk,  .param .u64 p_bv,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_dq,  .param .u64 p_dk,  .param .u64 p_dv,
    .param .u32 p_qDim, .param .u32 p_kvDim, .param .u32 p_K, .param .u32 p_B
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b32 s_buf[4096];

    .reg .pred %pg, %pb, %pQ, %pK;
    .reg .b16 %hs0, %hs1;
    .reg .b32 %a<4>, %fb<4>, %p0, %p1, %rw<4>, %rx<4>;
    .reg .s32 %c<16>;
    .reg .u32 %tidx, %wid, %lane, %warpM, %warpN, %g, %t, %lx, %lc, %lcSmB, %lcW4B, %swzB, %swzW, %ldSwzB;
    .reg .u32 %gRowBase, %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow, %ldTok;
    .reg .u32 %qDim, %kvDim, %qkDim, %M, %K, %B, %totalGrp, %grpStart, %nGrp, %grp, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %off, %addr, %tmp64;
    .reg .u64 %wLdRow, %xLdRow, %scPtr0, %scPtr1;
    .reg .f32 %facc<16>, %gs0, %gs1, %xs<8>, %f0, %bv0, %bv1;

    ld.param.u32 %qDim, [p_qDim]; ld.param.u32 %kvDim, [p_kvDim];
    ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];
    ld.param.u64 %px, [p_x];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    shr.u32 %warpM, %wid, 1;
    and.b32 %warpN, %wid, 1;

    shr.u32 %lx, %tidx, 2;
    and.b32 %lc, %tidx, 3;
    shl.b32 %lcSmB, %lc, 4;
    shl.b32 %lcW4B, %lc, 3;

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;

    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 6;
    mov.u32 %u0, %ctaid.y; shl.b32 %gRowBase, %u0, 6;
    add.u32 %qkDim, %qDim, %kvDim;
    setp.lt.u32 %pQ, %gRowBase, %qDim; @%pQ bra W4QKV64_SEL_Q;
    setp.lt.u32 %pK, %gRowBase, %qkDim; @%pK bra W4QKV64_SEL_K;
    ld.param.u64 %pw, [p_wv]; ld.param.u64 %pwSc, [p_sv]; ld.param.u64 %pbias, [p_bv]; ld.param.u64 %pout, [p_dv];
    sub.u32 %rowBase, %gRowBase, %qkDim; mov.u32 %M, %kvDim; bra W4QKV64_RUN;
W4QKV64_SEL_K:
    ld.param.u64 %pw, [p_wk]; ld.param.u64 %pwSc, [p_sk]; ld.param.u64 %pbias, [p_bk]; ld.param.u64 %pout, [p_dk];
    sub.u32 %rowBase, %gRowBase, %qDim; mov.u32 %M, %kvDim; bra W4QKV64_RUN;
W4QKV64_SEL_Q:
    ld.param.u64 %pw, [p_wq]; ld.param.u64 %pwSc, [p_sq]; ld.param.u64 %pbias, [p_bq]; ld.param.u64 %pout, [p_dq];
    mov.u32 %rowBase, %gRowBase; mov.u32 %M, %qDim;
W4QKV64_RUN:
`)
	emitW4TC64x64Core(b, "W4QKV64", 1, targetSM)
}

// gemm_w4a8_gateup_64x64: Fused 1-Launch 64x64 W4A8 Gate(W1)+Up(W3)->FP16 GEMM for B = 33..64!
// Coalesced 128-bit FP16 stores + single X read + balanced SM occupancy!
// Grid: (ceil(B/64), 2*(hidden/64), 1), Block: (256, 1, 1)
func emitGemmW4A8_GateUp_64x64DB(b *strings.Builder, targetSM int) {
	b.WriteString(`
.visible .entry gemm_w4a8_gateup_64x64(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_o1,  .param .u64 p_o3,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid 256, 1, 1
.minnctapersm 3
{
    .shared .align 128 .b32 s_buf[4096];

    .reg .pred %pg, %pIsUp;
    .reg .b16 %h0, %hs0, %hs1;
    .reg .b32 %a<4>, %fb<4>, %p0, %p1, %rw<4>, %rx<4>;
    .reg .s32 %c<16>;
    .reg .u32 %tidx, %wid, %lane, %warpM, %warpN, %g, %t, %lx, %lc, %lcSmB, %lcW4B, %swzB, %swzW, %ldSwzB;
    .reg .u32 %gRowBase, %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow, %ldTok;
    .reg .u32 %M, %K, %B, %totalGrp, %grpStart, %nGrp, %grp, %tt, %u0, %u1;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %off, %addr, %tmp64;
    .reg .u64 %wLdRow, %xLdRow, %scPtr0, %scPtr1;
    .reg .f32 %facc<16>, %gs0, %gs1, %xs<8>, %f0;

    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];
    ld.param.u64 %px, [p_x];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    shr.u32 %warpM, %wid, 1;
    and.b32 %warpN, %wid, 1;

    shr.u32 %lx, %tidx, 2;
    and.b32 %lc, %tidx, 3;
    shl.b32 %lcSmB, %lc, 4;
    shl.b32 %lcW4B, %lc, 3;

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;

    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 6;
    mov.u32 %u0, %ctaid.y; shl.b32 %gRowBase, %u0, 6;
    setp.ge.u32 %pIsUp, %gRowBase, %M;
    @%pIsUp bra W4GU64_SEL_UP;
    ld.param.u64 %pw, [p_w1]; ld.param.u64 %pwSc, [p_s1]; ld.param.u64 %pout, [p_o1];
    mov.u32 %rowBase, %gRowBase; bra W4GU64_RUN;
W4GU64_SEL_UP:
    ld.param.u64 %pw, [p_w3]; ld.param.u64 %pwSc, [p_s3]; ld.param.u64 %pout, [p_o3];
    sub.u32 %rowBase, %gRowBase, %M;
W4GU64_RUN:
`)
	emitW4TC64x64Core(b, "W4GU64", 2, targetSM)
}

func emitUnpackW4ToS8x8(b *strings.Builder) {
	for i := 0; i < 2; i++ {
		fmt.Fprintf(b, `    and.b32 %%rw%d, %%p%d, 0x0f0f0f0f; add.s32 %%rw%d, %%rw%d, 0x78787878; xor.b32 %%rw%d, %%rw%d, 0x80808080;
    shr.b32 %%rw%d, %%p%d, 4; and.b32 %%rw%d, %%rw%d, 0x0f0f0f0f; add.s32 %%rw%d, %%rw%d, 0x78787878; xor.b32 %%rw%d, %%rw%d, 0x80808080;
`, i*2, i, i*2, i*2, i*2, i*2, i*2+1, i, i*2+1, i*2+1, i*2+1, i*2+1, i*2+1, i*2+1)
	}
}

// emitW4Reg16x8Core emits the LiquidGEMM (SC '25) + QServe (MLSys '25) + Marlin (2024)
// Register-Direct W4A8 16x8 Tensor Core loop + 4-warp intra-CTA Warp-K reduction!
// - ZERO SMEM for weights or activations during the entire K-loop!
// - ZERO bar.sync during the entire K-loop (only ONE bar.sync at the very end for 4-warp merge)!
// - 100% coalesced 128-bit ld.global.nc.v4.b32 loads on W4 and L2-hot X!
// - Exploits K-lane commutativity of mma.m8n8k16 so each lane unpacks its own W4 into registers
//   and feeds directly into mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 (~46 regs -> 100% SM occupancy!).
// epilogueMode: 0 = full mode (0=f32, 1=f32+res, 3=f16), 1 = f32+bias only (QKV), 2 = f16 only (GateUp)
func emitW4Reg16x8Core(b *strings.Builder, pfx string, epilogueMode, targetSM int) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	fmt.Fprintf(b, `    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;   // 0..3 (Marlin 4-warp K-slicing!)
    and.b32 %%lane, %%tidx, 31; // 0..31
    shr.u32 %%g, %%lane, 2;     // 0..7 (exact MMA row / token index!)
    and.b32 %%t, %%lane, 3;     // 0..3 (exact 4-byte K-chunk lane!)

    add.u32 %%myRow0, %%rowBase, %%g;
    add.u32 %%myRow1, %%myRow0, 8;
    sub.u32 %%u1, %%M, 1;
    min.u32 %%ldRow0, %%myRow0, %%u1;
    min.u32 %%ldRow1, %%myRow1, %%u1;
    sub.u32 %%u1, %%B, 1;
    min.u32 %%ldTok, %%g, %%u1;
    shl.b32 %%tt0, %%t, 1; add.u32 %%tt1, %%tt0, 1;
    min.u32 %%tt0, %%tt0, %%u1;
    min.u32 %%tt1, %%tt1, %%u1;
    ld.param.u64 %%pxSc, [p_xScale];

    mov.f32 %%facc0, 0f00000000; mov.f32 %%facc1, 0f00000000;
    mov.f32 %%facc2, 0f00000000; mov.f32 %%facc3, 0f00000000;

    shr.u32 %%nGrp, %%K, 7;
    mov.u32 %%grp, %%wid;
    setp.ge.u32 %%pg, %%grp, %%nGrp; @%%pg bra %s_RED;

    // Coalesced 128-bit starting pointers for grp = wid (stride = 4 groups/iter: W+=256B, X+=512B, sc+=8B)
    shr.u32 %%u1, %%K, 1;
    shl.b32 %%u0, %%wid, 6; shl.b32 %%u2, %%t, 4; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldRow0, %%u1; add.u64 %%wPtr0, %%pw, %%off; add.u64 %%wPtr0, %%wPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldRow1, %%u1; add.u64 %%wPtr1, %%pw, %%off; add.u64 %%wPtr1, %%wPtr1, %%tmp64;

    shl.b32 %%u0, %%wid, 7; shl.b32 %%u2, %%t, 5; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldTok, %%K; add.u64 %%xPtr, %%px, %%off; add.u64 %%xPtr, %%xPtr, %%tmp64;

    mad.lo.u32 %%u0, %%ldRow0, %%nGrp, %%wid; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr0, %%pwSc, %%off;
    mad.lo.u32 %%u0, %%ldRow1, %%nGrp, %%wid; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr1, %%pwSc, %%off;

    // Prologue prefetch for grp = wid
    %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0];
    %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1];
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr];
    ld.global.nc.v4.b32 {%%x4, %%x5, %%x6, %%x7}, [%%xPtr + 16];
    ld.global.nc.b16 %%hs0, [%%scPtr0]; ld.global.nc.b16 %%hs1, [%%scPtr1];
    add.u64 %%wPtr0, %%wPtr0, 256; add.u64 %%wPtr1, %%wPtr1, 256;
    add.u64 %%xPtr, %%xPtr, 512;
    add.u64 %%scPtr0, %%scPtr0, 8; add.u64 %%scPtr1, %%scPtr1, 8;

%s_LOOP:
    mov.s32 %%c0, 0; mov.s32 %%c1, 0; mov.s32 %%c2, 0; mov.s32 %%c3, 0;
`, pfx, ldW4, ldW4, pfx)

	if sm80 {
		// sm_80+/sm_89: True 2-Stage Register Double-Buffered mma.m16n8k32.s8 (Ping/Pong)!
		// Launches next group's L2::256B W4 + scale prefetches BEFORE current group's 4 MMAs + 28 unpack ALU ops,
		// hiding GDDR6 weight latency completely behind Tensor Core execution with ZERO movs & ZERO bar.sync!
		emitPingPongStage := func(pReg, qReg, hsReg, npReg, nqReg, nhsReg string, isPong bool) {
			fmt.Fprintf(b, `    add.u32 %%grp, %%grp, 4;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    @%%pg %s {%%%s0, %%%s1, %%%s2, %%%s3}, [%%wPtr0];
    @%%pg %s {%%%s0, %%%s1, %%%s2, %%%s3}, [%%wPtr1];
    @%%pg ld.global.nc.b16 %%%s0, [%%scPtr0]; @%%pg ld.global.nc.b16 %%%s1, [%%scPtr1];
    @%%pg add.u64 %%wPtr0, %%wPtr0, 256; @%%pg add.u64 %%wPtr1, %%wPtr1, 256;
    @%%pg add.u64 %%scPtr0, %%scPtr0, 8; @%%pg add.u64 %%scPtr1, %%scPtr1, 8;
`, ldW4, npReg, npReg, npReg, npReg, ldW4, nqReg, nqReg, nqReg, nqReg, nhsReg, nhsReg)
			for i := 0; i < 4; i++ {
				fmt.Fprintf(b, `    and.b32 %%a0, %%%s%d, 0x0f0f0f0f;
    and.b32 %%a1, %%%s%d, 0x0f0f0f0f;
    shr.b32 %%a2, %%%s%d, 4; and.b32 %%a2, %%a2, 0x0f0f0f0f;
    shr.b32 %%a3, %%%s%d, 4; and.b32 %%a3, %%a3, 0x0f0f0f0f;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c0, %%c1, %%c2, %%c3}, {%%a0, %%a1, %%a2, %%a3}, {%%x%d, %%x%d}, {%%c0, %%c1, %%c2, %%c3};
`, pReg, i, qReg, i, pReg, i, qReg, i, i*2, i*2+1)
			}
			fmt.Fprintf(b, `    sub.u32 %%u2, %%grp, 4;
    mad.lo.u32 %%u0, %%tt0, %%nGrp, %%u2; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pxSc, %%off; ld.global.nc.s32 %%s0, [%%addr + 4096];
    mad.lo.u32 %%u0, %%tt1, %%nGrp, %%u2; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pxSc, %%off; ld.global.nc.s32 %%s1, [%%addr + 4096];
    sub.s32 %%c0, %%c0, %%s0; sub.s32 %%c1, %%c1, %%s1;
    sub.s32 %%c2, %%c2, %%s0; sub.s32 %%c3, %%c3, %%s1;
    cvt.f32.f16 %%gs0, %%%s0; cvt.f32.f16 %%gs1, %%%s1;
    cvt.rn.f32.s32 %%f0, %%c0; fma.rn.f32 %%facc0, %%f0, %%gs0, %%facc0;
    cvt.rn.f32.s32 %%f0, %%c1; fma.rn.f32 %%facc1, %%f0, %%gs0, %%facc1;
    cvt.rn.f32.s32 %%f0, %%c2; fma.rn.f32 %%facc2, %%f0, %%gs1, %%facc2;
    cvt.rn.f32.s32 %%f0, %%c3; fma.rn.f32 %%facc3, %%f0, %%gs1, %%facc3;
    @!%%pg bra %s_RED;
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr];
    ld.global.nc.v4.b32 {%%x4, %%x5, %%x6, %%x7}, [%%xPtr + 16];
    add.u64 %%xPtr, %%xPtr, 512;
`, hsReg, hsReg, pfx)
			if isPong {
				fmt.Fprintf(b, "    bra %s_LOOP;\n", pfx)
			} else {
				b.WriteString("    mov.s32 %c0, 0; mov.s32 %c1, 0; mov.s32 %c2, 0; mov.s32 %c3, 0;\n")
			}
		}
		emitPingPongStage("p", "q", "hs", "np", "nq", "nhs", false)
		emitPingPongStage("np", "nq", "nhs", "p", "q", "hs", true)
	} else {
		// Row 0: 8 interleaved register-direct unsigned-nibble W4->s8 unpack + mma.m8n8k16 (-16 ALU instrs!)
		for i := 0; i < 4; i++ {
			fmt.Fprintf(b, `    and.b32 %%a0, %%p%d, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};
    shr.b32 %%a1, %%p%d, 4; and.b32 %%a1, %%a1, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};
`, i, i*2, i, i*2+1)
		}

		// Staggered prefetch of NEXT group's W0 into dead p0..p3 while Row 1 MMAs execute!
		fmt.Fprintf(b, `    add.u32 %%grp, %%grp, 4;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    @%%pg ld.global.nc.v4.b32 {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0];
    @%%pg add.u64 %%wPtr0, %%wPtr0, 256;
`)

		// Row 1: 8 interleaved register-direct unsigned-nibble W4->s8 unpack + mma.m8n8k16 (-16 ALU instrs!)
		for i := 0; i < 4; i++ {
			fmt.Fprintf(b, `    and.b32 %%a0, %%q%d, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a0}, {%%x%d}, {%%c2, %%c3};
    shr.b32 %%a1, %%q%d, 4; and.b32 %%a1, %%a1, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a1}, {%%x%d}, {%%c2, %%c3};
`, i, i*2, i, i*2+1)
		}

		// Exact int32 offset correction: sum((u-8)*x) === sum(u*x) - 8*sum(x) (2 L1 hits + 4 sub.s32 vs 32 ALU!)
		fmt.Fprintf(b, `    cvt.f32.f16 %%gs0, %%hs0; cvt.f32.f16 %%gs1, %%hs1;
    sub.u32 %%u2, %%grp, 4;
    mad.lo.u32 %%u0, %%tt0, %%nGrp, %%u2; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pxSc, %%off; ld.global.nc.s32 %%s0, [%%addr + 4096];
    mad.lo.u32 %%u0, %%tt1, %%nGrp, %%u2; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pxSc, %%off; ld.global.nc.s32 %%s1, [%%addr + 4096];
    @%%pg ld.global.nc.v4.b32 {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1];
    @%%pg ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr];
    @%%pg ld.global.nc.v4.b32 {%%x4, %%x5, %%x6, %%x7}, [%%xPtr + 16];
    @%%pg ld.global.nc.b16 %%hs0, [%%scPtr0]; @%%pg ld.global.nc.b16 %%hs1, [%%scPtr1];
    @%%pg add.u64 %%wPtr1, %%wPtr1, 256;
    @%%pg add.u64 %%xPtr, %%xPtr, 512;
    @%%pg add.u64 %%scPtr0, %%scPtr0, 8; @%%pg add.u64 %%scPtr1, %%scPtr1, 8;
    sub.s32 %%c0, %%c0, %%s0; sub.s32 %%c1, %%c1, %%s1;
    sub.s32 %%c2, %%c2, %%s0; sub.s32 %%c3, %%c3, %%s1;
    cvt.rn.f32.s32 %%f0, %%c0; fma.rn.f32 %%facc0, %%f0, %%gs0, %%facc0;
    cvt.rn.f32.s32 %%f0, %%c1; fma.rn.f32 %%facc1, %%f0, %%gs0, %%facc1;
    cvt.rn.f32.s32 %%f0, %%c2; fma.rn.f32 %%facc2, %%f0, %%gs1, %%facc2;
    cvt.rn.f32.s32 %%f0, %%c3; fma.rn.f32 %%facc3, %%f0, %%gs1, %%facc3;
    @%%pg bra %s_LOOP;
`, pfx)
	}
	fmt.Fprintf(b, `
%s_RED:
    // Marlin Intra-CTA 4-Warp K-Reduction in 2KB SMEM (ONE bar.sync, ZERO global atomics!)
    mov.u64 %%sBase, s_red;
    mul.wide.u32 %%off, %%tidx, 16; add.u64 %%addr, %%sBase, %%off;
    st.shared.v4.f32 [%%addr], {%%facc0, %%facc1, %%facc2, %%facc3};
    bar.sync 0;

    setp.ne.u32 %%pg, %%wid, 0; @%%pg bra %s_EXIT;
    mul.wide.u32 %%off, %%lane, 16; add.u64 %%addr, %%sBase, %%off;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + 512];
    add.f32 %%facc0, %%facc0, %%r0; add.f32 %%facc1, %%facc1, %%r1;
    add.f32 %%facc2, %%facc2, %%r2; add.f32 %%facc3, %%facc3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + 1024];
    add.f32 %%facc0, %%facc0, %%r0; add.f32 %%facc1, %%facc1, %%r1;
    add.f32 %%facc2, %%facc2, %%r2; add.f32 %%facc3, %%facc3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + 1536];
    add.f32 %%facc0, %%facc0, %%r0; add.f32 %%facc1, %%facc1, %%r1;
    add.f32 %%facc2, %%facc2, %%r2; add.f32 %%facc3, %%facc3, %%r3;

    // Load per-token activation scales for tt0 = t*2, tt1 = t*2 + 1
    ld.param.u64 %%pxSc, [p_xScale];
    shl.b32 %%tt0, %%t, 1; add.u32 %%tt1, %%tt0, 1;
    mov.f32 %%xs0, 0f00000000; mov.f32 %%xs1, 0f00000000;
    setp.lt.u32 %%pT0, %%tt0, %%B; setp.lt.u32 %%pT1, %%tt1, %%B;
    @%%pT0 mul.wide.u32 %%off, %%tt0, 4; @%%pT0 add.u64 %%addr, %%pxSc, %%off; @%%pT0 ld.global.nc.f32 %%xs0, [%%addr];
    @%%pT1 mul.wide.u32 %%off, %%tt1, 4; @%%pT1 add.u64 %%addr, %%pxSc, %%off; @%%pT1 ld.global.nc.f32 %%xs1, [%%addr];
    mul.f32 %%facc0, %%facc0, %%xs0; mul.f32 %%facc1, %%facc1, %%xs1;
    mul.f32 %%facc2, %%facc2, %%xs0; mul.f32 %%facc3, %%facc3, %%xs1;
`, pfx, pfx)

	if epilogueMode == 0 {
		// Full generic mode (0=f32, 1=f32+res, 3=f16)
		fmt.Fprintf(b, `    ld.param.u64 %%pout, [p_out]; ld.param.u64 %%pbias, [p_bias]; ld.param.u32 %%mode, [p_mode];
    setp.eq.u32 %%pF16, %%mode, 3;
    setp.eq.u32 %%pr, %%mode, 1;
    setp.ne.u64 %%pb, %%pbias, 0;
    mov.f32 %%bv0, 0f00000000; mov.f32 %%bv1, 0f00000000;
    setp.lt.and.u32 %%pg, %%myRow0, %%M, %%pb;
    @%%pg mul.wide.u32 %%off, %%myRow0, 4; @%%pg add.u64 %%addr, %%pbias, %%off; @%%pg ld.global.nc.f32 %%bv0, [%%addr];
    setp.lt.and.u32 %%pg, %%myRow1, %%M, %%pb;
    @%%pg mul.wide.u32 %%off, %%myRow1, 4; @%%pg add.u64 %%addr, %%pbias, %%off; @%%pg ld.global.nc.f32 %%bv1, [%%addr];

    setp.lt.u32 %%pR0, %%myRow0, %%M; setp.lt.u32 %%pR1, %%myRow1, %%M;
    @%%pF16 bra %s_F16;
    add.f32 %%facc0, %%facc0, %%bv0; add.f32 %%facc1, %%facc1, %%bv0;
    add.f32 %%facc2, %%facc2, %%bv1; add.f32 %%facc3, %%facc3, %%bv1;

    @!%%pR0 bra %s_M1;
    @!%%pT0 bra %s_M0T1;
    mad.lo.u32 %%u0, %%tt0, %%M, %%myRow0; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr]; @%%pr add.f32 %%facc0, %%facc0, %%rv;
    st.global.f32 [%%addr], %%facc0;
%s_M0T1:
    @!%%pT1 bra %s_M1;
    mad.lo.u32 %%u0, %%tt1, %%M, %%myRow0; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr]; @%%pr add.f32 %%facc1, %%facc1, %%rv;
    st.global.f32 [%%addr], %%facc1;
%s_M1:
    @!%%pR1 bra %s_EXIT;
    @!%%pT0 bra %s_M1T1;
    mad.lo.u32 %%u0, %%tt0, %%M, %%myRow1; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr]; @%%pr add.f32 %%facc2, %%facc2, %%rv;
    st.global.f32 [%%addr], %%facc2;
%s_M1T1:
    @!%%pT1 bra %s_EXIT;
    mad.lo.u32 %%u0, %%tt1, %%M, %%myRow1; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr]; @%%pr add.f32 %%facc3, %%facc3, %%rv;
    st.global.f32 [%%addr], %%facc3;
    bra %s_EXIT;

%s_F16:
    @!%%pR0 bra %s_F16M1;
    @%%pT0 cvt.rn.f16.f32 %%h0, %%facc0; @%%pT0 mad.lo.u32 %%u0, %%tt0, %%M, %%myRow0; @%%pT0 mul.wide.u32 %%off, %%u0, 2; @%%pT0 add.u64 %%addr, %%pout, %%off; @%%pT0 st.global.b16 [%%addr], %%h0;
    @%%pT1 cvt.rn.f16.f32 %%h0, %%facc1; @%%pT1 mad.lo.u32 %%u0, %%tt1, %%M, %%myRow0; @%%pT1 mul.wide.u32 %%off, %%u0, 2; @%%pT1 add.u64 %%addr, %%pout, %%off; @%%pT1 st.global.b16 [%%addr], %%h0;
%s_F16M1:
    @!%%pR1 bra %s_EXIT;
    @%%pT0 cvt.rn.f16.f32 %%h0, %%facc2; @%%pT0 mad.lo.u32 %%u0, %%tt0, %%M, %%myRow1; @%%pT0 mul.wide.u32 %%off, %%u0, 2; @%%pT0 add.u64 %%addr, %%pout, %%off; @%%pT0 st.global.b16 [%%addr], %%h0;
    @%%pT1 cvt.rn.f16.f32 %%h0, %%facc3; @%%pT1 mad.lo.u32 %%u0, %%tt1, %%M, %%myRow1; @%%pT1 mul.wide.u32 %%off, %%u0, 2; @%%pT1 add.u64 %%addr, %%pout, %%off; @%%pT1 st.global.b16 [%%addr], %%h0;
%s_EXIT:
    ret;
}
`, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx)
	} else if epilogueMode == 1 {
		// QKV mode: f32 + optional bias
		fmt.Fprintf(b, `    setp.ne.u64 %%pb, %%pbias, 0;
    mov.f32 %%bv0, 0f00000000; mov.f32 %%bv1, 0f00000000;
    setp.lt.and.u32 %%pg, %%myRow0, %%M, %%pb;
    @%%pg mul.wide.u32 %%off, %%myRow0, 4; @%%pg add.u64 %%addr, %%pbias, %%off; @%%pg ld.global.nc.f32 %%bv0, [%%addr];
    setp.lt.and.u32 %%pg, %%myRow1, %%M, %%pb;
    @%%pg mul.wide.u32 %%off, %%myRow1, 4; @%%pg add.u64 %%addr, %%pbias, %%off; @%%pg ld.global.nc.f32 %%bv1, [%%addr];
    add.f32 %%facc0, %%facc0, %%bv0; add.f32 %%facc1, %%facc1, %%bv0;
    add.f32 %%facc2, %%facc2, %%bv1; add.f32 %%facc3, %%facc3, %%bv1;

    setp.lt.u32 %%pR0, %%myRow0, %%M; setp.lt.u32 %%pR1, %%myRow1, %%M;
    @!%%pR0 bra %s_M1;
    @%%pT0 mad.lo.u32 %%u0, %%tt0, %%M, %%myRow0; @%%pT0 mul.wide.u32 %%off, %%u0, 4; @%%pT0 add.u64 %%addr, %%pout, %%off; @%%pT0 st.global.f32 [%%addr], %%facc0;
    @%%pT1 mad.lo.u32 %%u0, %%tt1, %%M, %%myRow0; @%%pT1 mul.wide.u32 %%off, %%u0, 4; @%%pT1 add.u64 %%addr, %%pout, %%off; @%%pT1 st.global.f32 [%%addr], %%facc1;
%s_M1:
    @!%%pR1 bra %s_EXIT;
    @%%pT0 mad.lo.u32 %%u0, %%tt0, %%M, %%myRow1; @%%pT0 mul.wide.u32 %%off, %%u0, 4; @%%pT0 add.u64 %%addr, %%pout, %%off; @%%pT0 st.global.f32 [%%addr], %%facc2;
    @%%pT1 mad.lo.u32 %%u0, %%tt1, %%M, %%myRow1; @%%pT1 mul.wide.u32 %%off, %%u0, 4; @%%pT1 add.u64 %%addr, %%pout, %%off; @%%pT1 st.global.f32 [%%addr], %%facc3;
%s_EXIT:
    ret;
}
`, pfx, pfx, pfx, pfx)
	} else {
		// GateUp mode: f16 store directly into dHB / dHB2
		fmt.Fprintf(b, `    setp.lt.u32 %%pR0, %%myRow0, %%M; setp.lt.u32 %%pR1, %%myRow1, %%M;
    @!%%pR0 bra %s_M1;
    @%%pT0 cvt.rn.f16.f32 %%h0, %%facc0; @%%pT0 mad.lo.u32 %%u0, %%tt0, %%M, %%myRow0; @%%pT0 mul.wide.u32 %%off, %%u0, 2; @%%pT0 add.u64 %%addr, %%pout, %%off; @%%pT0 st.global.b16 [%%addr], %%h0;
    @%%pT1 cvt.rn.f16.f32 %%h0, %%facc1; @%%pT1 mad.lo.u32 %%u0, %%tt1, %%M, %%myRow0; @%%pT1 mul.wide.u32 %%off, %%u0, 2; @%%pT1 add.u64 %%addr, %%pout, %%off; @%%pT1 st.global.b16 [%%addr], %%h0;
%s_M1:
    @!%%pR1 bra %s_EXIT;
    @%%pT0 cvt.rn.f16.f32 %%h0, %%facc2; @%%pT0 mad.lo.u32 %%u0, %%tt0, %%M, %%myRow1; @%%pT0 mul.wide.u32 %%off, %%u0, 2; @%%pT0 add.u64 %%addr, %%pout, %%off; @%%pT0 st.global.b16 [%%addr], %%h0;
    @%%pT1 cvt.rn.f16.f32 %%h0, %%facc3; @%%pT1 mad.lo.u32 %%u0, %%tt1, %%M, %%myRow1; @%%pT1 mul.wide.u32 %%off, %%u0, 2; @%%pT1 add.u64 %%addr, %%pout, %%off; @%%pT1 st.global.b16 [%%addr], %%h0;
%s_EXIT:
    ret;
}
`, pfx, pfx, pfx, pfx)
	}
}

// gemm_w4a8_reg_16x8: Register-Direct W4A8 16x8 Tensor Core GEMM for B = 2..8!
// Grid: (1, ceil(M/16), 1), Block: (128, 1, 1)
func emitGemmW4A8_Reg_16x8(b *strings.Builder, targetSM int) {
	b.WriteString(`
.visible .entry gemm_w4a8_reg_16x8(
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
.maxntid 128, 1, 1
.minnctapersm 2
{
    .shared .align 16 .f32 s_red[512]; // ONLY 2,048B SMEM -> 100% occupancy!
    .reg .pred %pg, %pb, %pr, %pF16, %pR0, %pR1, %pT0, %pT1;
    .reg .b16 %h0, %hs0, %hs1, %nhs0, %nhs1;
    .reg .b32 %a<4>, %p<4>, %q<4>, %np<4>, %nq<4>, %x<8>;
    .reg .s32 %c<4>, %s0, %s1;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %rowBase, %myRow0, %myRow1, %ldRow0, %ldRow1, %ldTok;
    .reg .u32 %M, %K, %B, %mode, %nGrp, %grp, %tt0, %tt1, %u0, %u1, %u2;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %sBase, %off, %addr, %tmp64, %wPtr0, %wPtr1, %xPtr, %scPtr0, %scPtr1;
    .reg .f32 %facc<4>, %r<4>, %gs0, %gs1, %xs0, %xs1, %f0, %rv, %bv0, %bv1;

    ld.param.u64 %pw, [p_w4]; ld.param.u64 %px, [p_x]; ld.param.u64 %pwSc, [p_wScale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];
    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 4;
`)
	emitW4Reg16x8Core(b, "W4R8", 0, targetSM)
}

// gemm_w4a8_qkv_reg_16x8: Fused 1-Launch Register-Direct QKV for B = 2..8!
// Grid: (1, (qDim + 2*kvDim)/16, 1), Block: (128, 1, 1)
func emitGemmW4A8_QKV_Reg_16x8(b *strings.Builder, targetSM int) {
	b.WriteString(`
.visible .entry gemm_w4a8_qkv_reg_16x8(
    .param .u64 p_wq,  .param .u64 p_wk,  .param .u64 p_wv,
    .param .u64 p_sq,  .param .u64 p_sk,  .param .u64 p_sv,
    .param .u64 p_bq,  .param .u64 p_bk,  .param .u64 p_bv,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_dq,  .param .u64 p_dk,  .param .u64 p_dv,
    .param .u32 p_qDim, .param .u32 p_kvDim, .param .u32 p_K, .param .u32 p_B
)
.maxntid 128, 1, 1
.minnctapersm 2
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %pg, %pb, %pQ, %pK, %pR0, %pR1, %pT0, %pT1;
    .reg .b16 %hs0, %hs1, %nhs0, %nhs1;
    .reg .b32 %a<4>, %p<4>, %q<4>, %np<4>, %nq<4>, %x<8>;
    .reg .s32 %c<4>, %s0, %s1;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %gRowBase, %rowBase, %myRow0, %myRow1, %ldRow0, %ldRow1, %ldTok;
    .reg .u32 %qDim, %kvDim, %qkDim, %M, %K, %B, %nGrp, %grp, %tt0, %tt1, %u0, %u1, %u2;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %sBase, %off, %addr, %tmp64, %wPtr0, %wPtr1, %xPtr, %scPtr0, %scPtr1;
    .reg .f32 %facc<4>, %r<4>, %gs0, %gs1, %xs0, %xs1, %f0, %bv0, %bv1;

    ld.param.u32 %qDim, [p_qDim]; ld.param.u32 %kvDim, [p_kvDim];
    ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];
    ld.param.u64 %px, [p_x];

    mov.u32 %u0, %ctaid.y; shl.b32 %gRowBase, %u0, 4;
    add.u32 %qkDim, %qDim, %kvDim;
    setp.lt.u32 %pQ, %gRowBase, %qDim; @%pQ bra W4QKV8_SEL_Q;
    setp.lt.u32 %pK, %gRowBase, %qkDim; @%pK bra W4QKV8_SEL_K;
    ld.param.u64 %pw, [p_wv]; ld.param.u64 %pwSc, [p_sv]; ld.param.u64 %pbias, [p_bv]; ld.param.u64 %pout, [p_dv];
    sub.u32 %rowBase, %gRowBase, %qkDim; mov.u32 %M, %kvDim; bra W4QKV8_RUN;
W4QKV8_SEL_K:
    ld.param.u64 %pw, [p_wk]; ld.param.u64 %pwSc, [p_sk]; ld.param.u64 %pbias, [p_bk]; ld.param.u64 %pout, [p_dk];
    sub.u32 %rowBase, %gRowBase, %qDim; mov.u32 %M, %kvDim; bra W4QKV8_RUN;
W4QKV8_SEL_Q:
    ld.param.u64 %pw, [p_wq]; ld.param.u64 %pwSc, [p_sq]; ld.param.u64 %pbias, [p_bq]; ld.param.u64 %pout, [p_dq];
    mov.u32 %rowBase, %gRowBase; mov.u32 %M, %qDim;
W4QKV8_RUN:
`)
	emitW4Reg16x8Core(b, "W4QKV8", 1, targetSM)
}

// gemm_w4a8_gateup_reg_16x8: Fused 1-Launch Register-Direct Gate(W1)+Up(W3)->FP16 for B = 2..8!
// Grid: (1, 2*(hidden/16), 1), Block: (128, 1, 1)
func emitGemmW4A8_GateUp_Reg_16x8(b *strings.Builder, targetSM int) {
	b.WriteString(`
.visible .entry gemm_w4a8_gateup_reg_16x8(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_o1,  .param .u64 p_o3,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid 128, 1, 1
.minnctapersm 2
{
    .shared .align 16 .f32 s_red[512];
    .reg .pred %pg, %pIsUp, %pR0, %pR1, %pT0, %pT1;
    .reg .b16 %h0, %hs0, %hs1, %nhs0, %nhs1;
    .reg .b32 %a<4>, %p<4>, %q<4>, %np<4>, %nq<4>, %x<8>;
    .reg .s32 %c<4>, %s0, %s1;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %gRowBase, %rowBase, %myRow0, %myRow1, %ldRow0, %ldRow1, %ldTok;
    .reg .u32 %M, %K, %B, %nGrp, %grp, %tt0, %tt1, %u0, %u1, %u2;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %sBase, %off, %addr, %tmp64, %wPtr0, %wPtr1, %xPtr, %scPtr0, %scPtr1;
    .reg .f32 %facc<4>, %r<4>, %gs0, %gs1, %xs0, %xs1, %f0;

    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B];
    ld.param.u64 %px, [p_x];

    mov.u32 %u0, %ctaid.y; shl.b32 %gRowBase, %u0, 4;
    setp.ge.u32 %pIsUp, %gRowBase, %M;
    @%pIsUp bra W4GU8_SEL_UP;
    ld.param.u64 %pw, [p_w1]; ld.param.u64 %pwSc, [p_s1]; ld.param.u64 %pout, [p_o1];
    mov.u32 %rowBase, %gRowBase; bra W4GU8_RUN;
W4GU8_SEL_UP:
    ld.param.u64 %pw, [p_w3]; ld.param.u64 %pwSc, [p_s3]; ld.param.u64 %pout, [p_o3];
    sub.u32 %rowBase, %gRowBase, %M;
W4GU8_RUN:
`)
	emitW4Reg16x8Core(b, "W4GU8", 2, targetSM)
}

// emitW4Reg16xNCore emits the Register-Direct W4A8 16x(16*nSlices) Tensor Core loop + Marlin K-reduction!
//   nSlices=1, kSlices=4 -> 16x16 (B=9..16,  128 thr, 4KB SMEM, 64 regs, 0 spills)
//   nSlices=2, kSlices=2 -> 16x32 (B=17..32, 128 thr, 2KB SMEM, 64 regs, 0 spills, L1-shared W4 across 2 warpN!)
//   nSlices=4, kSlices=2 -> 16x64 (B=33..64, 256 thr, 4KB SMEM, 64 regs, 0 spills, L1-shared W4 across 4 warpN!)
func emitW4Reg16xNCore(b *strings.Builder, pfx string, epilogueMode, nSlices, kSlices, targetSM int) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	nMask := nSlices - 1
	nShift := 0
	if nSlices == 2 {
		nShift = 1
	} else if nSlices == 4 {
		nShift = 2
	}
	wStep := kSlices * 64
	xStep := kSlices * 128
	scStep := kSlices * 2

	fmt.Fprintf(b, `    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%g, %%lane, 2;
    and.b32 %%t, %%lane, 3;

    add.u32 %%myRow0, %%rowBase, %%g;
    add.u32 %%myRow1, %%myRow0, 8;
    sub.u32 %%u1, %%M, 1;
    min.u32 %%ldRow0, %%myRow0, %%u1;
    min.u32 %%ldRow1, %%myRow1, %%u1;
`)
	if nSlices == 1 {
		b.WriteString(`    sub.u32 %u1, %B, 1;
    min.u32 %ldTok0, %g, %u1;
    add.u32 %u0, %g, 8; min.u32 %ldTok1, %u0, %u1;
    shl.b32 %tt0, %t, 1;
    mov.u32 %grp, %wid;
`)
	} else {
		fmt.Fprintf(b, `    and.b32 %%u2, %%wid, %d;        // warpN = 0..%d
    shl.b32 %%tt0, %%u2, 4;         // tokBase = warpN * 16
    sub.u32 %%u1, %%B, 1;
    add.u32 %%u0, %%tt0, %%g; min.u32 %%ldTok0, %%u0, %%u1;
    add.u32 %%u0, %%u0, 8;    min.u32 %%ldTok1, %%u0, %%u1;
    shl.b32 %%u0, %%t, 1; add.u32 %%tt0, %%tt0, %%u0;
    shr.u32 %%grp, %%wid, %d;       // warpK = 0..%d
`, nMask, nMask, nShift, kSlices-1)
	}
	fmt.Fprintf(b, `    ld.param.u64 %%pxSc, [p_xScale];

    mov.f32 %%facc0, 0f00000000; mov.f32 %%facc1, 0f00000000;
    mov.f32 %%facc2, 0f00000000; mov.f32 %%facc3, 0f00000000;
    mov.f32 %%facc4, 0f00000000; mov.f32 %%facc5, 0f00000000;
    mov.f32 %%facc6, 0f00000000; mov.f32 %%facc7, 0f00000000;

    shr.u32 %%nGrp, %%K, 7;
    setp.ge.u32 %%pg, %%grp, %%nGrp; @%%pg bra %s_RED;

    shr.u32 %%u1, %%K, 1;
    shl.b32 %%u0, %%grp, 6; shl.b32 %%u2, %%t, 4; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldRow0, %%u1; add.u64 %%wPtr0, %%pw, %%off; add.u64 %%wPtr0, %%wPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldRow1, %%u1; add.u64 %%wPtr1, %%pw, %%off; add.u64 %%wPtr1, %%wPtr1, %%tmp64;

    shl.b32 %%u0, %%grp, 7; shl.b32 %%u2, %%t, 5; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldTok0, %%K; add.u64 %%xPtr0, %%px, %%off; add.u64 %%xPtr0, %%xPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldTok1, %%K; add.u64 %%xPtr1, %%px, %%off; add.u64 %%xPtr1, %%xPtr1, %%tmp64;

    mad.lo.u32 %%u0, %%ldRow0, %%nGrp, %%grp; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr0, %%pwSc, %%off;
    mad.lo.u32 %%u0, %%ldRow1, %%nGrp, %%grp; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr1, %%pwSc, %%off;

    // Prologue: load W0, W1, X half-0 (16 tokens), and wScale for grp = warpK
    %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0];
    %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1];
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1];
    ld.global.nc.b16 %%hs0, [%%scPtr0]; ld.global.nc.b16 %%hs1, [%%scPtr1];
    add.u64 %%wPtr0, %%wPtr0, %d; add.u64 %%wPtr1, %%wPtr1, %d;
    add.u64 %%scPtr0, %%scPtr0, %d; add.u64 %%scPtr1, %%scPtr1, %d;

%s_LOOP:
    mov.s32 %%c0, 0; mov.s32 %%c1, 0; mov.s32 %%c2, 0; mov.s32 %%c3, 0;
    mov.s32 %%c4, 0; mov.s32 %%c5, 0; mov.s32 %%c6, 0; mov.s32 %%c7, 0;
`, pfx, ldW4, ldW4, wStep, wStep, scStep, scStep, pfx)

	if sm80 {
		// sm_80+/sm_89: 4x-larger mma.m16n8k32.s8 + Exact Unsigned-Nibble Zero-Offset W4 (-32 ALU instrs/group!)
		for i := 0; i < 2; i++ {
			fmt.Fprintf(b, `    and.b32 %%a0, %%p%d, 0x0f0f0f0f;
    and.b32 %%a1, %%q%d, 0x0f0f0f0f;
    shr.b32 %%a2, %%p%d, 4; and.b32 %%a2, %%a2, 0x0f0f0f0f;
    shr.b32 %%a3, %%q%d, 4; and.b32 %%a3, %%a3, 0x0f0f0f0f;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c0, %%c1, %%c4, %%c5}, {%%a0, %%a1, %%a2, %%a3}, {%%x%d, %%x%d}, {%%c0, %%c1, %%c4, %%c5};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c2, %%c3, %%c6, %%c7}, {%%a0, %%a1, %%a2, %%a3}, {%%y%d, %%y%d}, {%%c2, %%c3, %%c6, %%c7};
`, i, i, i, i, i*2, i*2+1, i*2, i*2+1)
		}
		fmt.Fprintf(b, `    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0 + 16];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1 + 16];
    add.u64 %%xPtr0, %%xPtr0, %d; add.u64 %%xPtr1, %%xPtr1, %d;
`, xStep, xStep)
		for i := 2; i < 4; i++ {
			xi := (i - 2) * 2
			fmt.Fprintf(b, `    and.b32 %%a0, %%p%d, 0x0f0f0f0f;
    and.b32 %%a1, %%q%d, 0x0f0f0f0f;
    shr.b32 %%a2, %%p%d, 4; and.b32 %%a2, %%a2, 0x0f0f0f0f;
    shr.b32 %%a3, %%q%d, 4; and.b32 %%a3, %%a3, 0x0f0f0f0f;
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c0, %%c1, %%c4, %%c5}, {%%a0, %%a1, %%a2, %%a3}, {%%x%d, %%x%d}, {%%c0, %%c1, %%c4, %%c5};
    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c2, %%c3, %%c6, %%c7}, {%%a0, %%a1, %%a2, %%a3}, {%%y%d, %%y%d}, {%%c2, %%c3, %%c6, %%c7};
`, i, i, i, i, xi, xi+1, xi, xi+1)
		}
		fmt.Fprintf(b, `    add.u32 %%grp, %%grp, %d;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    cvt.f32.f16 %%gs0, %%hs0; cvt.f32.f16 %%gs1, %%hs1;
    @%%pg %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0];
    @%%pg %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1];
    @%%pg ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    @%%pg ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1];
    @%%pg ld.global.nc.b16 %%hs0, [%%scPtr0]; @%%pg ld.global.nc.b16 %%hs1, [%%scPtr1];
    @%%pg add.u64 %%wPtr0, %%wPtr0, %d; @%%pg add.u64 %%wPtr1, %%wPtr1, %d;
    @%%pg add.u64 %%scPtr0, %%scPtr0, %d; @%%pg add.u64 %%scPtr1, %%scPtr1, %d;
`, kSlices, ldW4, ldW4, wStep, wStep, scStep, scStep)
	} else {
		// Half 0 (p0, p1 and q0, q1) x (x0..x3 and y0..y3) -> unsigned-nibble W4 (-32 ALU instrs/group!)
		for i := 0; i < 2; i++ {
			fmt.Fprintf(b, `    and.b32 %%a0, %%p%d, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a0}, {%%y%d}, {%%c2, %%c3};
    shr.b32 %%a1, %%p%d, 4; and.b32 %%a1, %%a1, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a1}, {%%y%d}, {%%c2, %%c3};
`, i, i*2, i*2, i, i*2+1, i*2+1)
		}
		for i := 0; i < 2; i++ {
			fmt.Fprintf(b, `    and.b32 %%a0, %%q%d, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a0}, {%%x%d}, {%%c4, %%c5};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a0}, {%%y%d}, {%%c6, %%c7};
    shr.b32 %%a1, %%q%d, 4; and.b32 %%a1, %%a1, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a1}, {%%x%d}, {%%c4, %%c5};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a1}, {%%y%d}, {%%c6, %%c7};
`, i, i*2, i*2, i, i*2+1, i*2+1)
		}

		// Load X half-1 (L2-resident!) into same x0..x3, y0..y3 regs and advance xPtr0/xPtr1 by xStep
		fmt.Fprintf(b, `    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0 + 16];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1 + 16];
    add.u64 %%xPtr0, %%xPtr0, %d; add.u64 %%xPtr1, %%xPtr1, %d;
`, xStep, xStep)

		// Half 1 Row 0 (p2, p3) x (x0..x3 and y0..y3)
		for i := 2; i < 4; i++ {
			xi := (i - 2) * 2
			fmt.Fprintf(b, `    and.b32 %%a0, %%p%d, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a0}, {%%y%d}, {%%c2, %%c3};
    shr.b32 %%a1, %%p%d, 4; and.b32 %%a1, %%a1, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a1}, {%%y%d}, {%%c2, %%c3};
`, i, xi, xi, i, xi+1, xi+1)
		}

		// Staggered prefetch of next group's W0 into dead p0..p3 while Row 1 Half 1 MMAs execute!
		fmt.Fprintf(b, `    add.u32 %%grp, %%grp, %d;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    @%%pg ld.global.nc.v4.b32 {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0];
    @%%pg add.u64 %%wPtr0, %%wPtr0, %d;
`, kSlices, wStep)

		// Half 1 Row 1 (q2, q3) x (x0..x3 and y0..y3)
		for i := 2; i < 4; i++ {
			xi := (i - 2) * 2
			fmt.Fprintf(b, `    and.b32 %%a0, %%q%d, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a0}, {%%x%d}, {%%c4, %%c5};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a0}, {%%y%d}, {%%c6, %%c7};
    shr.b32 %%a1, %%q%d, 4; and.b32 %%a1, %%a1, 0x0f0f0f0f;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a1}, {%%x%d}, {%%c4, %%c5};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a1}, {%%y%d}, {%%c6, %%c7};
`, i, xi, xi, i, xi+1, xi+1)
		}

		// Prefetch next W1, X0, X1, wScale overlapped with FP32 group scaling!
		fmt.Fprintf(b, `    cvt.f32.f16 %%gs0, %%hs0; cvt.f32.f16 %%gs1, %%hs1;
    @%%pg ld.global.nc.v4.b32 {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1];
    @%%pg ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    @%%pg ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1];
    @%%pg ld.global.nc.b16 %%hs0, [%%scPtr0]; @%%pg ld.global.nc.b16 %%hs1, [%%scPtr1];
    @%%pg add.u64 %%wPtr1, %%wPtr1, %d;
    @%%pg add.u64 %%scPtr0, %%scPtr0, %d; @%%pg add.u64 %%scPtr1, %%scPtr1, %d;
`, wStep, scStep, scStep)
	}
	fmt.Fprintf(b, `    // Exact int32 offset correction: sum((u-8)*x) === sum(u*x) - 8*sum(x) (4 L1 hits + 8 sub.s32 vs 32 ALU!)
    sub.u32 %%u2, %%grp, %d;
    sub.u32 %%u1, %%B, 1;
    min.u32 %%u0, %%tt0, %%u1; mad.lo.u32 %%u0, %%u0, %%nGrp, %%u2; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pxSc, %%off; ld.global.nc.s32 %%s0, [%%addr + 4096];
    add.u32 %%u0, %%tt0, 1; min.u32 %%u0, %%u0, %%u1; mad.lo.u32 %%u0, %%u0, %%nGrp, %%u2; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pxSc, %%off; ld.global.nc.s32 %%s1, [%%addr + 4096];
    add.u32 %%u0, %%tt0, 8; min.u32 %%u0, %%u0, %%u1; mad.lo.u32 %%u0, %%u0, %%nGrp, %%u2; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pxSc, %%off; ld.global.nc.s32 %%s2, [%%addr + 4096];
    add.u32 %%u0, %%tt0, 9; min.u32 %%u0, %%u0, %%u1; mad.lo.u32 %%u0, %%u0, %%nGrp, %%u2; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pxSc, %%off; ld.global.nc.s32 %%s3, [%%addr + 4096];
    sub.s32 %%c0, %%c0, %%s0; sub.s32 %%c4, %%c4, %%s0;
    sub.s32 %%c1, %%c1, %%s1; sub.s32 %%c5, %%c5, %%s1;
    sub.s32 %%c2, %%c2, %%s2; sub.s32 %%c6, %%c6, %%s2;
    sub.s32 %%c3, %%c3, %%s3; sub.s32 %%c7, %%c7, %%s3;

    cvt.rn.f32.s32 %%f0, %%c0; fma.rn.f32 %%facc0, %%f0, %%gs0, %%facc0;
    cvt.rn.f32.s32 %%f0, %%c1; fma.rn.f32 %%facc1, %%f0, %%gs0, %%facc1;
    cvt.rn.f32.s32 %%f0, %%c2; fma.rn.f32 %%facc2, %%f0, %%gs0, %%facc2;
    cvt.rn.f32.s32 %%f0, %%c3; fma.rn.f32 %%facc3, %%f0, %%gs0, %%facc3;
    cvt.rn.f32.s32 %%f0, %%c4; fma.rn.f32 %%facc4, %%f0, %%gs1, %%facc4;
    cvt.rn.f32.s32 %%f0, %%c5; fma.rn.f32 %%facc5, %%f0, %%gs1, %%facc5;
    cvt.rn.f32.s32 %%f0, %%c6; fma.rn.f32 %%facc6, %%f0, %%gs1, %%facc6;
    cvt.rn.f32.s32 %%f0, %%c7; fma.rn.f32 %%facc7, %%f0, %%gs1, %%facc7;
    @%%pg bra %s_LOOP;

%s_RED:
`, kSlices, pfx, pfx)

	if kSlices == 4 {
		fmt.Fprintf(b, `    // Marlin Intra-CTA 4-Warp K-Reduction in 4KB SMEM (ONE bar.sync, ZERO global atomics!)
    mov.u64 %%sBase, s_red;
    mul.wide.u32 %%off, %%tidx, 32; add.u64 %%addr, %%sBase, %%off;
    st.shared.v4.f32 [%%addr],      {%%facc0, %%facc1, %%facc2, %%facc3};
    st.shared.v4.f32 [%%addr + 16], {%%facc4, %%facc5, %%facc6, %%facc7};
    bar.sync 0;

    setp.ne.u32 %%pg, %%wid, 0; @%%pg bra %s_EXIT;
    mul.wide.u32 %%off, %%lane, 32; add.u64 %%addr, %%sBase, %%off;
`, pfx)
		for _, wOff := range []int{1024, 2048, 3072} {
			fmt.Fprintf(b, `    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%facc0, %%facc0, %%r0; add.f32 %%facc1, %%facc1, %%r1;
    add.f32 %%facc2, %%facc2, %%r2; add.f32 %%facc3, %%facc3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%facc4, %%facc4, %%r0; add.f32 %%facc5, %%facc5, %%r1;
    add.f32 %%facc6, %%facc6, %%r2; add.f32 %%facc7, %%facc7, %%r3;
`, wOff, wOff+16)
		}
		b.WriteString(`    ld.param.u64 %pxSc, [p_xScale];
    shl.b32 %tt0, %t, 1;
`)
	} else {
		fmt.Fprintf(b, `    // Marlin Intra-CTA 2-Warp K-Reduction per warpN slice (ONE bar.sync, parallel multi-warp epilogue!)
    mov.u64 %%sBase, s_red;
    and.b32 %%u0, %%wid, %d;        // warpN
    shr.u32 %%u1, %%wid, %d;        // warpK (0 or 1)
    shl.b32 %%u2, %%u0, 5; add.u32 %%u2, %%u2, %%lane;
    mul.wide.u32 %%off, %%u2, 32; add.u64 %%addr, %%sBase, %%off;
    setp.eq.u32 %%pg, %%u1, 1;
    @%%pg st.shared.v4.f32 [%%addr],      {%%facc0, %%facc1, %%facc2, %%facc3};
    @%%pg st.shared.v4.f32 [%%addr + 16], {%%facc4, %%facc5, %%facc6, %%facc7};
    bar.sync 0;
    @%%pg bra %s_EXIT;

    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr];
    add.f32 %%facc0, %%facc0, %%r0; add.f32 %%facc1, %%facc1, %%r1;
    add.f32 %%facc2, %%facc2, %%r2; add.f32 %%facc3, %%facc3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + 16];
    add.f32 %%facc4, %%facc4, %%r0; add.f32 %%facc5, %%facc5, %%r1;
    add.f32 %%facc6, %%facc6, %%r2; add.f32 %%facc7, %%facc7, %%r3;

    ld.param.u64 %%pxSc, [p_xScale];
    shl.b32 %%tt0, %%u0, 4; shl.b32 %%u2, %%t, 1; add.u32 %%tt0, %%tt0, %%u2;
`, nMask, nShift, pfx)
	}
	for k := 0; k < 4; k++ {
		offT := (k/2)*8 + (k % 2)
		fmt.Fprintf(b, "    add.u32 %%u0, %%tt0, %d; setp.lt.u32 %%pg, %%u0, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%u0, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", offT, k, k)
	}
	b.WriteString(`    mul.f32 %facc0, %facc0, %xs0; mul.f32 %facc1, %facc1, %xs1;
    mul.f32 %facc2, %facc2, %xs2; mul.f32 %facc3, %facc3, %xs3;
    mul.f32 %facc4, %facc4, %xs0; mul.f32 %facc5, %facc5, %xs1;
    mul.f32 %facc6, %facc6, %xs2; mul.f32 %facc7, %facc7, %xs3;
`)

	if epilogueMode == 0 {
		fmt.Fprintf(b, `    ld.param.u64 %%pout, [p_out]; ld.param.u64 %%pbias, [p_bias]; ld.param.u32 %%mode, [p_mode];
    setp.eq.u32 %%pF16, %%mode, 3;
    setp.eq.u32 %%pr, %%mode, 1;
    setp.ne.u64 %%pb, %%pbias, 0;
    mov.f32 %%bv0, 0f00000000; mov.f32 %%bv1, 0f00000000;
    setp.lt.and.u32 %%pg, %%myRow0, %%M, %%pb;
    @%%pg mul.wide.u32 %%off, %%myRow0, 4; @%%pg add.u64 %%addr, %%pbias, %%off; @%%pg ld.global.nc.f32 %%bv0, [%%addr];
    setp.lt.and.u32 %%pg, %%myRow1, %%M, %%pb;
    @%%pg mul.wide.u32 %%off, %%myRow1, 4; @%%pg add.u64 %%addr, %%pbias, %%off; @%%pg ld.global.nc.f32 %%bv1, [%%addr];
`)
		for m := 0; m < 2; m++ {
			rowReg := "%myRow0"
			if m == 1 {
				rowReg = "%myRow1"
			}
			fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra %s_M%d_END;\n", rowReg, pfx, m)
			for k := 0; k < 4; k++ {
				fIdx := m*4 + k
				tokOff := (k/2)*8 + (k % 2)
				lbl := fmt.Sprintf("%s_SK_%d_%d", pfx, m, k)
				lblF := fmt.Sprintf("%s_F16_%d_%d", pfx, m, k)
				fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra %s;
    @%%pF16 bra %s;
    add.f32 %%f0, %%facc%d, %%bv%d;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%rv;
    st.global.f32 [%%addr], %%f0;
    bra %s;
%s:
    cvt.rn.f16.f32 %%h0, %%facc%d;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
%s:
`, tokOff, lbl, lblF, fIdx, m, rowReg, lbl, lblF, fIdx, rowReg, lbl)
			}
			fmt.Fprintf(b, "%s_M%d_END:\n", pfx, m)
		}
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	} else if epilogueMode == 1 {
		fmt.Fprintf(b, `    setp.ne.u64 %%pb, %%pbias, 0;
    mov.f32 %%bv0, 0f00000000; mov.f32 %%bv1, 0f00000000;
    setp.lt.and.u32 %%pg, %%myRow0, %%M, %%pb;
    @%%pg mul.wide.u32 %%off, %%myRow0, 4; @%%pg add.u64 %%addr, %%pbias, %%off; @%%pg ld.global.nc.f32 %%bv0, [%%addr];
    setp.lt.and.u32 %%pg, %%myRow1, %%M, %%pb;
    @%%pg mul.wide.u32 %%off, %%myRow1, 4; @%%pg add.u64 %%addr, %%pbias, %%off; @%%pg ld.global.nc.f32 %%bv1, [%%addr];
`)
		for m := 0; m < 2; m++ {
			rowReg := "%myRow0"
			if m == 1 {
				rowReg = "%myRow1"
			}
			fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra %s_M%d_END;\n", rowReg, pfx, m)
			for k := 0; k < 4; k++ {
				fIdx := m*4 + k
				tokOff := (k/2)*8 + (k % 2)
				lbl := fmt.Sprintf("%s_SK_%d_%d", pfx, m, k)
				fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra %s;
    add.f32 %%f0, %%facc%d, %%bv%d;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    st.global.f32 [%%addr], %%f0;
%s:
`, tokOff, lbl, fIdx, m, rowReg, lbl)
			}
			fmt.Fprintf(b, "%s_M%d_END:\n", pfx, m)
		}
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	} else {
		for m := 0; m < 2; m++ {
			rowReg := "%myRow0"
			if m == 1 {
				rowReg = "%myRow1"
			}
			fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra %s_M%d_END;\n", rowReg, pfx, m)
			for k := 0; k < 4; k++ {
				fIdx := m*4 + k
				tokOff := (k/2)*8 + (k % 2)
				lbl := fmt.Sprintf("%s_SK_%d_%d", pfx, m, k)
				fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra %s;
    cvt.rn.f16.f32 %%h0, %%facc%d;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
%s:
`, tokOff, lbl, fIdx, rowReg, lbl)
			}
			fmt.Fprintf(b, "%s_M%d_END:\n", pfx, m)
		}
		fmt.Fprintf(b, "%s_EXIT:\n    ret;\n}\n", pfx)
	}
}

func emitGemmW4A8_Reg_16xN(b *strings.Builder, name, pfx string, nSlices, kSlices, targetSM int) {
	threads := nSlices * kSlices * 32
	sred := 1024
	if kSlices == 2 {
		sred = nSlices * 256
	}
	minDir := ""
	if nSlices == 1 {
		minDir = ".minnctapersm 2\n"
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
.maxntid %d, 1, 1
%s{
    .shared .align 16 .f32 s_red[%d];
    .reg .pred %%pg, %%pb, %%pr, %%pF16;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<4>, %%y<4>;
    .reg .s32 %%c<8>, %%s<4>;
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%rowBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%mode, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%sBase, %%off, %%addr, %%tmp64, %%wPtr0, %%wPtr1, %%xPtr0, %%xPtr1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<8>, %%r<4>, %%gs0, %%gs1, %%xs<4>, %%f0, %%rv, %%bv0, %%bv1;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, 4;
`, name, threads, minDir, sred)
	emitW4Reg16xNCore(b, pfx, 0, nSlices, kSlices, targetSM)
}

func emitGemmW4A8_QKV_Reg_16xN(b *strings.Builder, name, pfx string, nSlices, kSlices, targetSM int) {
	threads := nSlices * kSlices * 32
	sred := 1024
	if kSlices == 2 {
		sred = nSlices * 256
	}
	minDir := ""
	if nSlices == 1 {
		minDir = ".minnctapersm 2\n"
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_wq,  .param .u64 p_wk,  .param .u64 p_wv,
    .param .u64 p_sq,  .param .u64 p_sk,  .param .u64 p_sv,
    .param .u64 p_bq,  .param .u64 p_bk,  .param .u64 p_bv,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_dq,  .param .u64 p_dk,  .param .u64 p_dv,
    .param .u32 p_qDim, .param .u32 p_kvDim, .param .u32 p_K, .param .u32 p_B
)
.maxntid %d, 1, 1
%s{
    .shared .align 16 .f32 s_red[%d];
    .reg .pred %%pg, %%pb, %%pQ, %%pK;
    .reg .b16 %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<4>, %%y<4>;
    .reg .s32 %%c<8>, %%s<4>;
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%gRowBase, %%rowBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%qDim, %%kvDim, %%qkDim, %%M, %%K, %%B, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%sBase, %%off, %%addr, %%tmp64, %%wPtr0, %%wPtr1, %%xPtr0, %%xPtr1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<8>, %%r<4>, %%gs0, %%gs1, %%xs<4>, %%f0, %%bv0, %%bv1;

    ld.param.u32 %%qDim, [p_qDim]; ld.param.u32 %%kvDim, [p_kvDim];
    ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    ld.param.u64 %%px, [p_x];

    mov.u32 %%u0, %%ctaid.y; shl.b32 %%gRowBase, %%u0, 4;
    add.u32 %%qkDim, %%qDim, %%kvDim;
    setp.lt.u32 %%pQ, %%gRowBase, %%qDim; @%%pQ bra %s_SEL_Q;
    setp.lt.u32 %%pK, %%gRowBase, %%qkDim; @%%pK bra %s_SEL_K;
    ld.param.u64 %%pw, [p_wv]; ld.param.u64 %%pwSc, [p_sv]; ld.param.u64 %%pbias, [p_bv]; ld.param.u64 %%pout, [p_dv];
    sub.u32 %%rowBase, %%gRowBase, %%qkDim; mov.u32 %%M, %%kvDim; bra %s_RUN;
%s_SEL_K:
    ld.param.u64 %%pw, [p_wk]; ld.param.u64 %%pwSc, [p_sk]; ld.param.u64 %%pbias, [p_bk]; ld.param.u64 %%pout, [p_dk];
    sub.u32 %%rowBase, %%gRowBase, %%qDim; mov.u32 %%M, %%kvDim; bra %s_RUN;
%s_SEL_Q:
    ld.param.u64 %%pw, [p_wq]; ld.param.u64 %%pwSc, [p_sq]; ld.param.u64 %%pbias, [p_bq]; ld.param.u64 %%pout, [p_dq];
    mov.u32 %%rowBase, %%gRowBase; mov.u32 %%M, %%qDim;
%s_RUN:
`, name, threads, minDir, sred, pfx, pfx, pfx, pfx, pfx, pfx, pfx)
	emitW4Reg16xNCore(b, pfx, 1, nSlices, kSlices, targetSM)
}

func emitGemmW4A8_GateUp_Reg_16xN(b *strings.Builder, name, pfx string, nSlices, kSlices, targetSM int) {
	threads := nSlices * kSlices * 32
	sred := 1024
	if kSlices == 2 {
		sred = nSlices * 256
	}
	minDir := ""
	if nSlices == 1 {
		minDir = ".minnctapersm 2\n"
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_o1,  .param .u64 p_o3,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid %d, 1, 1
%s{
    .shared .align 16 .f32 s_red[%d];
    .reg .pred %%pg, %%pIsUp;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<4>, %%y<4>;
    .reg .s32 %%c<8>, %%s<4>;
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%gRowBase, %%rowBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%sBase, %%off, %%addr, %%tmp64, %%wPtr0, %%wPtr1, %%xPtr0, %%xPtr1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<8>, %%r<4>, %%gs0, %%gs1, %%xs<4>, %%f0;

    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    ld.param.u64 %%px, [p_x];

    mov.u32 %%u0, %%ctaid.y; shl.b32 %%gRowBase, %%u0, 4;
    setp.ge.u32 %%pIsUp, %%gRowBase, %%M;
    @%%pIsUp bra %s_SEL_UP;
    ld.param.u64 %%pw, [p_w1]; ld.param.u64 %%pwSc, [p_s1]; ld.param.u64 %%pout, [p_o1];
    mov.u32 %%rowBase, %%gRowBase; bra %s_RUN;
%s_SEL_UP:
    ld.param.u64 %%pw, [p_w3]; ld.param.u64 %%pwSc, [p_s3]; ld.param.u64 %%pout, [p_o3];
    sub.u32 %%rowBase, %%gRowBase, %%M;
%s_RUN:
`, name, threads, minDir, sred, pfx, pfx, pfx, pfx)
	emitW4Reg16xNCore(b, pfx, 2, nSlices, kSlices, targetSM)
}

func emitGemmW4A8_Reg_16x16(b *strings.Builder, sm int)        { emitGemmW4A8_Reg_16xN(b, "gemm_w4a8_reg_16x16", "W4R16", 1, 4, sm) }
func emitGemmW4A8_QKV_Reg_16x16(b *strings.Builder, sm int)    { emitGemmW4A8_QKV_Reg_16xN(b, "gemm_w4a8_qkv_reg_16x16", "W4QKV16R", 1, 4, sm) }
func emitGemmW4A8_GateUp_Reg_16x16(b *strings.Builder, sm int) { emitGemmW4A8_GateUp_Reg_16xN(b, "gemm_w4a8_gateup_reg_16x16", "W4GU16R", 1, 4, sm) }
func emitGemmW4A8_Reg_16x32(b *strings.Builder, sm int)        { emitGemmW4A8_Reg_16xN(b, "gemm_w4a8_reg_16x32", "W4R32", 2, 2, sm) }
func emitGemmW4A8_QKV_Reg_16x32(b *strings.Builder, sm int)    { emitGemmW4A8_QKV_Reg_16xN(b, "gemm_w4a8_qkv_reg_16x32", "W4QKV32R", 2, 2, sm) }
func emitGemmW4A8_GateUp_Reg_16x32(b *strings.Builder, sm int) { emitGemmW4A8_GateUp_Reg_16xN(b, "gemm_w4a8_gateup_reg_16x32", "W4GU32R", 2, 2, sm) }
func emitGemmW4A8_Reg_16x64(b *strings.Builder, sm int)        { emitGemmW4A8_Reg_16xN(b, "gemm_w4a8_reg_16x64", "W4R64", 4, 2, sm) }
func emitGemmW4A8_QKV_Reg_16x64(b *strings.Builder, sm int)    { emitGemmW4A8_QKV_Reg_16xN(b, "gemm_w4a8_qkv_reg_16x64", "W4QKV64R", 4, 2, sm) }
func emitGemmW4A8_GateUp_Reg_16x64(b *strings.Builder, sm int) { emitGemmW4A8_GateUp_Reg_16xN(b, "gemm_w4a8_gateup_reg_16x64", "W4GU64R", 4, 2, sm) }
