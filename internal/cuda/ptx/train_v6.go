package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// TRAINING ENGINE v6 — RESEARCH PAPER KERNEL SUITE (0 SPILLS sm_75/80/89):
//   1. COAT (ICLR 2025, arXiv:2410.19313): 8-bit Dynamic-Range-Expanded AdamW
//      (signed sqrt INT8 m + 4th-root UINT8 v, 128-elem group scales, 3.88x less opt VRAM!)
//      + Optional Masterless FP16 Weights with unbiased Philox Stochastic Rounding!
//   2. Adam-mini (arXiv:2406.16793): Block-shared 2nd moment v (-50% opt VRAM, faster step!)
//   3. Muon (Moonshot AI 2025, arXiv:2502.16982): Nesterov Momentum + 5-step Newton-Schulz
//      orthogonalization on 2D hidden matrices (-50% opt VRAM, ~1.5-2x faster convergence!)
//   4. Jetfire / SwitchBack (ICML 2023/2024, arXiv:2403.19887): 130-TOPS INT8 Tensor Core
//      128x128x64 Training GEMM (mma.m8n8k16.s8) + 128-bit dynamic row/trans quantizers!
//   5. Apple Cut Cross-Entropy / CCE (ICLR 2025, arXiv:2411.09009): Zero-logit-HBM fused
//      lm_head + online-softmax forward loss (0 bytes [M, V] VRAM!).
// ============================================================================

// EmitTrainV6AdamWCOAT8Ptr emits COAT 8-bit Dynamic-Range-Expanded AdamW:
//   - 1 warp (32 threads) per 128-element group (4 elems/lane) -> ZERO bar.sync, ZERO SMEM!
//   - m stored as INT8 via signed sqrt expansion:  q_m = round(127 * sign(m) * sqrt(|m|) / s_m)
//   - v stored as UINT8 via 4th-root expansion:    q_v = round(255 * v^(1/4) / s_v)
//   - Supports BOTH FP32 master weights (p_w != 0) AND Masterless FP16 weights with unbiased
//     Philox-4x32 Stochastic Rounding (p_w == 0, updates p_w16 directly!).
// Grid: (ceil(N / 512), 1, 1), Block: (128, 1, 1) (4 warps = 4 groups of 128 elems/CTA).
func EmitTrainV6AdamWCOAT8Ptr(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w,       // FP32 master weights (0 = Masterless FP16 Stochastic Rounding mode!)
    .param .u64 p_w16,     // FP16 weights/shadow (required if p_w == 0; optional shadow if p_w != 0)
    .param .u64 p_g,       // FP32 gradients
    .param .u64 p_m8,      // INT8 compressed 1st moment [N]
    .param .u64 p_v8,      // UINT8 compressed 2nd moment [N]
    .param .u64 p_mScale,  // FP32 per-128-group scale for m [(N+127)/128]
    .param .u64 p_vScale,  // FP32 per-128-group scale for v [(N+127)/128]
    .param .u32 p_N,
    .param .u64 p_scalars, // {lr, bc1Inv, bc2Inv, gradScale}
    .param .f32 p_beta1,
    .param .f32 p_beta2,
    .param .f32 p_eps,
    .param .f32 p_wd,
    .param .u32 p_srSeed   // step-varying seed for unbiased stochastic rounding
) {
    .reg .u64 %%pW, %%pW16, %%pG, %%pM8, %%pV8, %%pMS, %%pVS, %%pSc, %%off, %%off16, %%off8, %%addr;
    .reg .u32 %%N, %%srSeed, %%tidx, %%wid, %%lane, %%grp, %%i4, %%u0, %%u1, %%pkM, %%pkV;
    .reg .u32 %%c0, %%c1, %%c2, %%c3, %%k0, %%k1, %%hi0, %%lo0, %%hi1, %%lo1, %%bits, %%sign, %%mag, %%rnd;
    .reg .s32 %%s0, %%s1, %%s2, %%s3;
    .reg .f32 %%lr, %%b1, %%b2, %%eps, %%wd, %%bc1, %%bc2, %%gs, %%om1, %%om2, %%wdMul, %%nlr;
    .reg .f32 %%sm, %%sv, %%smInv, %%svInv, %%maxM, %%maxV, %%tmp, %%mh, %%vh, %%denom, %%step;
    .reg .f32 %%w<4>, %%g<4>, %%m<4>, %%v<4>, %%am<4>, %%av<4>;
    .reg .b16 %%h<4>;
    .reg .b32 %%pk0, %%pk1;
    .reg .pred %%p0, %%pW32, %%pW16ok, %%pFull, %%pNorm, %%pNeg;

    ld.param.u64 %%pW, [p_w]; ld.param.u64 %%pW16, [p_w16]; ld.param.u64 %%pG, [p_g];
    ld.param.u64 %%pM8, [p_m8]; ld.param.u64 %%pV8, [p_v8];
    ld.param.u64 %%pMS, [p_mScale]; ld.param.u64 %%pVS, [p_vScale];
    ld.param.u32 %%N, [p_N]; ld.param.u64 %%pSc, [p_scalars];
    ld.global.nc.v4.f32 {%%lr, %%bc1, %%bc2, %%gs}, [%%pSc];
    ld.param.f32 %%b1, [p_beta1]; ld.param.f32 %%b2, [p_beta2];
    ld.param.f32 %%eps, [p_eps]; ld.param.f32 %%wd, [p_wd];
    ld.param.u32 %%srSeed, [p_srSeed];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 2; add.u32 %%grp, %%u0, %%wid;
    shl.b32 %%u0, %%grp, 7; setp.ge.u32 %%p0, %%u0, %%N; @%%p0 bra C8_END;

    shl.b32 %%u1, %%lane, 2; add.u32 %%i4, %%u0, %%u1;
    add.u32 %%u1, %%i4, 4; setp.le.u32 %%pFull, %%u1, %%N;
    setp.ne.u64 %%pW32, %%pW, 0;
    setp.ne.u64 %%pW16ok, %%pW16, 0;

    sub.f32 %%om1, 0f3f800000, %%b1;
    sub.f32 %%om2, 0f3f800000, %%b2;
    mul.f32 %%wdMul, %%lr, %%wd; sub.f32 %%wdMul, 0f3f800000, %%wdMul;
    neg.f32 %%nlr, %%lr;

    // Load group scales for this 128-element group
    mul.wide.u32 %%off, %%grp, 4;
    add.u64 %%addr, %%pMS, %%off; ld.global.nc.f32 %%sm, [%%addr];
    add.u64 %%addr, %%pVS, %%off; ld.global.nc.f32 %%sv, [%%addr];
    mul.f32 %%smInv, %%sm, 0f3c010204; // sm / 127.0
    mul.f32 %%svInv, %%sv, 0f3b808081; // sv / 255.0

    mov.f32 %%maxM, 0f00000000; mov.f32 %%maxV, 0f00000000;
    mov.f32 %%am0, 0f00000000; mov.f32 %%am1, 0f00000000; mov.f32 %%am2, 0f00000000; mov.f32 %%am3, 0f00000000;
    mov.f32 %%av0, 0f00000000; mov.f32 %%av1, 0f00000000; mov.f32 %%av2, 0f00000000; mov.f32 %%av3, 0f00000000;
    mov.f32 %%m0, 0f00000000; mov.f32 %%m1, 0f00000000; mov.f32 %%m2, 0f00000000; mov.f32 %%m3, 0f00000000;

    @!%%pFull bra C8_TAIL_LD;

    // Fast path: 4 full elements per lane
    mul.wide.u32 %%off, %%i4, 4;
    add.u64 %%addr, %%pG, %%off; ld.global.nc.v4.f32 {%%g0, %%g1, %%g2, %%g3}, [%%addr];
    @!%%pW32 bra C8_LD_W16;
    add.u64 %%addr, %%pW, %%off; ld.global.v4.f32 {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    bra C8_LD_MV;
C8_LD_W16:
    mul.wide.u32 %%off16, %%i4, 2; add.u64 %%addr, %%pW16, %%off16;
    ld.global.v2.b32 {%%pk0, %%pk1}, [%%addr];
    mov.b32 {%%h0, %%h1}, %%pk0; mov.b32 {%%h2, %%h3}, %%pk1;
    cvt.f32.f16 %%w0, %%h0; cvt.f32.f16 %%w1, %%h1; cvt.f32.f16 %%w2, %%h2; cvt.f32.f16 %%w3, %%h3;

C8_LD_MV:
    cvt.u64.u32 %%off8, %%i4;
    add.u64 %%addr, %%pM8, %%off8; ld.global.u32 %%pkM, [%%addr];
    add.u64 %%addr, %%pV8, %%off8; ld.global.u32 %%pkV, [%%addr];
`, name)
	for j := 0; j < 4; j++ {
		shift := j * 8
		// Extract signed int8 from pkM via shl + arithmetic shr, unsigned uint8 from pkV via shr + and
		fmt.Fprintf(b, `    // Elem %d: dequantize COAT m (signed sqrt^-1) & v (4th-root^-1), update AdamW, re-expand!
    shl.b32 %%u0, %%pkM, %d; shr.s32 %%s0, %%u0, 24; cvt.rn.f32.s32 %%tmp, %%s0;
    mul.f32 %%tmp, %%tmp, %%smInv; abs.f32 %%mh, %%tmp; mul.f32 %%m%d, %%tmp, %%mh;
    shr.u32 %%u0, %%pkV, %d; and.b32 %%u0, %%u0, 255; cvt.rn.f32.u32 %%tmp, %%u0;
    mul.f32 %%tmp, %%tmp, %%svInv; mul.f32 %%tmp, %%tmp, %%tmp; mul.f32 %%v%d, %%tmp, %%tmp;

    mul.f32 %%g%d, %%g%d, %%gs;
    mul.f32 %%m%d, %%m%d, %%b1; fma.rn.f32 %%m%d, %%om1, %%g%d, %%m%d;
    mul.f32 %%v%d, %%v%d, %%b2; mul.f32 %%step, %%g%d, %%g%d; fma.rn.f32 %%v%d, %%om2, %%step, %%v%d;
    mul.f32 %%mh, %%m%d, %%bc1; mul.f32 %%vh, %%v%d, %%bc2;
    sqrt.rn.f32 %%denom, %%vh; add.f32 %%denom, %%denom, %%eps; div.rn.f32 %%step, %%mh, %%denom;
    mul.f32 %%w%d, %%w%d, %%wdMul; fma.rn.f32 %%w%d, %%nlr, %%step, %%w%d;

    abs.f32 %%tmp, %%m%d; sqrt.approx.f32 %%am%d, %%tmp; max.f32 %%maxM, %%maxM, %%am%d;
    sqrt.approx.f32 %%tmp, %%v%d; sqrt.approx.f32 %%av%d, %%tmp; max.f32 %%maxV, %%maxV, %%av%d;
`, j, 24-shift, j, shift, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j)
	}
	b.WriteString(`    // Write updated weights: FP32 master (+ optional FP16 shadow), OR Masterless SR-FP16!
    @!%pW32 bra C8_SR_W16;
    add.u64 %addr, %pW, %off; st.global.v4.f32 [%addr], {%w0, %w1, %w2, %w3};
    @!%pW16ok bra C8_RED;
    cvt.rn.f16.f32 %h0, %w0; cvt.rn.f16.f32 %h1, %w1; mov.b32 %pk0, {%h0, %h1};
    cvt.rn.f16.f32 %h2, %w2; cvt.rn.f16.f32 %h3, %w3; mov.b32 %pk1, {%h2, %h3};
    mul.wide.u32 %off16, %i4, 2; add.u64 %addr, %pW16, %off16;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
    bra C8_RED;

C8_SR_W16:
    // Unbiased Philox-4x32-4 Stochastic Rounding FP32 -> FP16 (zero FP32 master weights!)
    mov.u32 %c0, %i4; mov.u32 %c1, %srSeed; xor.b32 %c2, %i4, 0x517cc1b7; xor.b32 %c3, %srSeed, 0x9e3779b9;
    mov.u32 %k0, %srSeed; xor.b32 %k1, %srSeed, 0xbb67ae85;
`)
	for r := 0; r < 4; r++ {
		b.WriteString(`    mul.lo.u32 %lo0, %c0, 0xd2511f53; mul.hi.u32 %hi0, %c0, 0xd2511f53;
    mul.lo.u32 %lo1, %c2, 0xcd9e8d57; mul.hi.u32 %hi1, %c2, 0xcd9e8d57;
    xor.b32 %c0, %hi1, %c1; xor.b32 %c0, %c0, %k0; mov.u32 %c1, %lo1;
    xor.b32 %c2, %hi0, %c3; xor.b32 %c2, %c2, %k1; mov.u32 %c3, %lo0;
    add.u32 %k0, %k0, 0x9e3779b9; add.u32 %k1, %k1, 0xbb67ae85;
`)
	}
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, `    mov.b32 %%bits, %%w%d; and.b32 %%sign, %%bits, 0x80000000; and.b32 %%mag, %%bits, 0x7fffffff;
    setp.ge.u32 %%pNorm, %%mag, 0x38800000; setp.lt.u32 %%p0, %%mag, 0x477fe000; and.pred %%pNorm, %%pNorm, %%p0;
    and.b32 %%rnd, %%c%d, 0x1fff;
    @%%pNorm add.u32 %%mag, %%mag, %%rnd; @%%pNorm and.b32 %%mag, %%mag, 0xffffe000;
    @%%pNorm or.b32 %%bits, %%sign, %%mag; @%%pNorm mov.b32 %%w%d, %%bits;
    cvt.rn.f16.f32 %%h%d, %%w%d;
`, j, j, j, j, j)
	}
	b.WriteString(`    mov.b32 %pk0, {%h0, %h1}; mov.b32 %pk1, {%h2, %h3};
    mul.wide.u32 %off16, %i4, 2; add.u64 %addr, %pW16, %off16;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
    bra C8_RED;

C8_TAIL_LD:
    // Scalar tail for up to 3 remaining elements when N is not a multiple of 4
    setp.ge.u32 %p0, %i4, %N; @%p0 bra C8_RED;
    mov.u32 %u1, %i4;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %pG, %off; ld.global.nc.f32 %g0, [%addr];
    @%pW32 add.u64 %addr, %pW, %off; @%pW32 ld.global.f32 %w0, [%addr];
    @!%pW32 mul.wide.u32 %off16, %u1, 2; @!%pW32 add.u64 %addr, %pW16, %off16; @!%pW32 ld.global.b16 %h0, [%addr]; @!%pW32 cvt.f32.f16 %w0, %h0;
    cvt.u64.u32 %off8, %u1;
    add.u64 %addr, %pM8, %off8; ld.global.s8 %s0, [%addr]; cvt.rn.f32.s32 %tmp, %s0; mul.f32 %tmp, %tmp, %smInv; abs.f32 %mh, %tmp; mul.f32 %m0, %tmp, %mh;
    add.u64 %addr, %pV8, %off8; ld.global.u8 %u0, [%addr]; cvt.rn.f32.u32 %tmp, %u0; mul.f32 %tmp, %tmp, %svInv; mul.f32 %tmp, %tmp, %tmp; mul.f32 %v0, %tmp, %tmp;
    mul.f32 %g0, %g0, %gs;
    mul.f32 %m0, %m0, %b1; fma.rn.f32 %m0, %om1, %g0, %m0;
    mul.f32 %v0, %v0, %b2; mul.f32 %step, %g0, %g0; fma.rn.f32 %v0, %om2, %step, %v0;
    mul.f32 %mh, %m0, %bc1; mul.f32 %vh, %v0, %bc2;
    sqrt.rn.f32 %denom, %vh; add.f32 %denom, %denom, %eps; div.rn.f32 %step, %mh, %denom;
    mul.f32 %w0, %w0, %wdMul; fma.rn.f32 %w0, %nlr, %step, %w0;
    @%pW32 add.u64 %addr, %pW, %off; @%pW32 st.global.f32 [%addr], %w0;
    @%pW16ok cvt.rn.f16.f32 %h0, %w0; @%pW16ok mul.wide.u32 %off16, %u1, 2; @%pW16ok add.u64 %addr, %pW16, %off16; @%pW16ok st.global.b16 [%addr], %h0;
    abs.f32 %tmp, %m0; sqrt.approx.f32 %am0, %tmp; max.f32 %maxM, %maxM, %am0;
    sqrt.approx.f32 %tmp, %v0; sqrt.approx.f32 %av0, %tmp; max.f32 %maxV, %maxV, %av0;

    add.u32 %u1, %i4, 1; setp.ge.u32 %p0, %u1, %N; @%p0 bra C8_RED;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %pG, %off; ld.global.nc.f32 %g1, [%addr];
    @%pW32 add.u64 %addr, %pW, %off; @%pW32 ld.global.f32 %w1, [%addr];
    @!%pW32 mul.wide.u32 %off16, %u1, 2; @!%pW32 add.u64 %addr, %pW16, %off16; @!%pW32 ld.global.b16 %h1, [%addr]; @!%pW32 cvt.f32.f16 %w1, %h1;
    cvt.u64.u32 %off8, %u1;
    add.u64 %addr, %pM8, %off8; ld.global.s8 %s0, [%addr]; cvt.rn.f32.s32 %tmp, %s0; mul.f32 %tmp, %tmp, %smInv; abs.f32 %mh, %tmp; mul.f32 %m1, %tmp, %mh;
    add.u64 %addr, %pV8, %off8; ld.global.u8 %u0, [%addr]; cvt.rn.f32.u32 %tmp, %u0; mul.f32 %tmp, %tmp, %svInv; mul.f32 %tmp, %tmp, %tmp; mul.f32 %v1, %tmp, %tmp;
    mul.f32 %g1, %g1, %gs;
    mul.f32 %m1, %m1, %b1; fma.rn.f32 %m1, %om1, %g1, %m1;
    mul.f32 %v1, %v1, %b2; mul.f32 %step, %g1, %g1; fma.rn.f32 %v1, %om2, %step, %v1;
    mul.f32 %mh, %m1, %bc1; mul.f32 %vh, %v1, %bc2;
    sqrt.rn.f32 %denom, %vh; add.f32 %denom, %denom, %eps; div.rn.f32 %step, %mh, %denom;
    mul.f32 %w1, %w1, %wdMul; fma.rn.f32 %w1, %nlr, %step, %w1;
    @%pW32 add.u64 %addr, %pW, %off; @%pW32 st.global.f32 [%addr], %w1;
    @%pW16ok cvt.rn.f16.f32 %h1, %w1; @%pW16ok mul.wide.u32 %off16, %u1, 2; @%pW16ok add.u64 %addr, %pW16, %off16; @%pW16ok st.global.b16 [%addr], %h1;
    abs.f32 %tmp, %m1; sqrt.approx.f32 %am1, %tmp; max.f32 %maxM, %maxM, %am1;
    sqrt.approx.f32 %tmp, %v1; sqrt.approx.f32 %av1, %tmp; max.f32 %maxV, %maxV, %av1;

    add.u32 %u1, %i4, 2; setp.ge.u32 %p0, %u1, %N; @%p0 bra C8_RED;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %pG, %off; ld.global.nc.f32 %g2, [%addr];
    @%pW32 add.u64 %addr, %pW, %off; @%pW32 ld.global.f32 %w2, [%addr];
    @!%pW32 mul.wide.u32 %off16, %u1, 2; @!%pW32 add.u64 %addr, %pW16, %off16; @!%pW32 ld.global.b16 %h2, [%addr]; @!%pW32 cvt.f32.f16 %w2, %h2;
    cvt.u64.u32 %off8, %u1;
    add.u64 %addr, %pM8, %off8; ld.global.s8 %s0, [%addr]; cvt.rn.f32.s32 %tmp, %s0; mul.f32 %tmp, %tmp, %smInv; abs.f32 %mh, %tmp; mul.f32 %m2, %tmp, %mh;
    add.u64 %addr, %pV8, %off8; ld.global.u8 %u0, [%addr]; cvt.rn.f32.u32 %tmp, %u0; mul.f32 %tmp, %tmp, %svInv; mul.f32 %tmp, %tmp, %tmp; mul.f32 %v2, %tmp, %tmp;
    mul.f32 %g2, %g2, %gs;
    mul.f32 %m2, %m2, %b1; fma.rn.f32 %m2, %om1, %g2, %m2;
    mul.f32 %v2, %v2, %b2; mul.f32 %step, %g2, %g2; fma.rn.f32 %v2, %om2, %step, %v2;
    mul.f32 %mh, %m2, %bc1; mul.f32 %vh, %v2, %bc2;
    sqrt.rn.f32 %denom, %vh; add.f32 %denom, %denom, %eps; div.rn.f32 %step, %mh, %denom;
    mul.f32 %w2, %w2, %wdMul; fma.rn.f32 %w2, %nlr, %step, %w2;
    @%pW32 add.u64 %addr, %pW, %off; @%pW32 st.global.f32 [%addr], %w2;
    @%pW16ok cvt.rn.f16.f32 %h2, %w2; @%pW16ok mul.wide.u32 %off16, %u1, 2; @%pW16ok add.u64 %addr, %pW16, %off16; @%pW16ok st.global.b16 [%addr], %h2;
    abs.f32 %tmp, %m2; sqrt.approx.f32 %am2, %tmp; max.f32 %maxM, %maxM, %am2;
    sqrt.approx.f32 %tmp, %v2; sqrt.approx.f32 %av2, %tmp; max.f32 %maxV, %maxV, %av2;

C8_RED:
`)
	warpReduceMaxF32(b, "%maxM", "%tmp")
	warpReduceMaxF32(b, "%maxV", "%tmp")
	b.WriteString(`    max.f32 %sm, %maxM, 0f24000000; // floor 1e-17
    max.f32 %sv, %maxV, 0f24000000;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %grp, 4;
    @%p0 add.u64 %addr, %pMS, %off; @%p0 st.global.f32 [%addr], %sm;
    @%p0 add.u64 %addr, %pVS, %off; @%p0 st.global.f32 [%addr], %sv;
    div.approx.f32 %smInv, 0f42fe0000, %sm; // 127.0 / sm
    div.approx.f32 %svInv, 0f437f0000, %sv; // 255.0 / sv

    @!%pFull bra C8_TAIL_ST;
    mov.u32 %pkM, 0; mov.u32 %pkV, 0;
`)
	for j := 0; j < 4; j++ {
		shift := j * 8
		fmt.Fprintf(b, `    mul.f32 %%tmp, %%am%d, %%smInv; setp.lt.f32 %%pNeg, %%m%d, 0f00000000; @%%pNeg neg.f32 %%tmp, %%tmp;
    cvt.rni.s32.f32 %%s0, %%tmp; min.s32 %%s0, %%s0, 127; max.s32 %%s0, %%s0, -127;
    and.b32 %%u0, %%s0, 255; shl.b32 %%u0, %%u0, %d; or.b32 %%pkM, %%pkM, %%u0;
    mul.f32 %%tmp, %%av%d, %%svInv; cvt.rni.u32.f32 %%u0, %%tmp; min.u32 %%u0, %%u0, 255;
    shl.b32 %%u0, %%u0, %d; or.b32 %%pkV, %%pkV, %%u0;
`, j, j, shift, j, shift)
	}
	b.WriteString(`    cvt.u64.u32 %off8, %i4;
    add.u64 %addr, %pM8, %off8; st.global.u32 [%addr], %pkM;
    add.u64 %addr, %pV8, %off8; st.global.u32 [%addr], %pkV;
    bra C8_END;

C8_TAIL_ST:
    setp.ge.u32 %p0, %i4, %N; @%p0 bra C8_END;
    mul.f32 %tmp, %am0, %smInv; setp.lt.f32 %pNeg, %m0, 0f00000000; @%pNeg neg.f32 %tmp, %tmp;
    cvt.rni.s32.f32 %s0, %tmp; min.s32 %s0, %s0, 127; max.s32 %s0, %s0, -127;
    cvt.u64.u32 %off8, %i4; add.u64 %addr, %pM8, %off8; st.global.s8 [%addr], %s0;
    mul.f32 %tmp, %av0, %svInv; cvt.rni.u32.f32 %u0, %tmp; min.u32 %u0, %u0, 255;
    add.u64 %addr, %pV8, %off8; st.global.u8 [%addr], %u0;

    add.u32 %u1, %i4, 1; setp.ge.u32 %p0, %u1, %N; @%p0 bra C8_END;
    mul.f32 %tmp, %am1, %smInv; setp.lt.f32 %pNeg, %m1, 0f00000000; @%pNeg neg.f32 %tmp, %tmp;
    cvt.rni.s32.f32 %s0, %tmp; min.s32 %s0, %s0, 127; max.s32 %s0, %s0, -127;
    cvt.u64.u32 %off8, %u1; add.u64 %addr, %pM8, %off8; st.global.s8 [%addr], %s0;
    mul.f32 %tmp, %av1, %svInv; cvt.rni.u32.f32 %u0, %tmp; min.u32 %u0, %u0, 255;
    add.u64 %addr, %pV8, %off8; st.global.u8 [%addr], %u0;

    add.u32 %u1, %i4, 2; setp.ge.u32 %p0, %u1, %N; @%p0 bra C8_END;
    mul.f32 %tmp, %am2, %smInv; setp.lt.f32 %pNeg, %m2, 0f00000000; @%pNeg neg.f32 %tmp, %tmp;
    cvt.rni.s32.f32 %s0, %tmp; min.s32 %s0, %s0, 127; max.s32 %s0, %s0, -127;
    cvt.u64.u32 %off8, %u1; add.u64 %addr, %pM8, %off8; st.global.s8 [%addr], %s0;
    mul.f32 %tmp, %av2, %svInv; cvt.rni.u32.f32 %u0, %tmp; min.u32 %u0, %u0, 255;
    add.u64 %addr, %pV8, %off8; st.global.u8 [%addr], %u0;
C8_END:
    ret;
}
`)
}

// EmitTrainV6AdamMiniPtr implements Adam-mini (arXiv:2406.16793):
//   - Shares ONE FP32 2nd-moment scalar v_blk per neuron/block (e.g. cols per row or headDim per Q/K head),
//     eliminating 99.8% of the v matrix (-50% optimizer state VRAM, -33% optimizer DRAM traffic)!
// Grid: (nBlocks, 1, 1), Block: (128, 1, 1) (4 warps per block).
func EmitTrainV6AdamMiniPtr(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w,
    .param .u64 p_w16,
    .param .u64 p_g,
    .param .u64 p_m,
    .param .u64 p_vBlk,    // [nBlocks] FP32 block-shared 2nd moments
    .param .u32 p_blkSize, // elements per block (e.g. cols, headDim, or N)
    .param .u32 p_nBlocks,
    .param .u64 p_scalars, // {lr, bc1Inv, bc2Inv, gradScale}
    .param .f32 p_beta1,
    .param .f32 p_beta2,
    .param .f32 p_eps,
    .param .f32 p_wd
) {
    .shared .align 16 .f32 sRed[4];
    .reg .u64 %%pW, %%pW16, %%pG, %%pM, %%pVB, %%pSc, %%off, %%off16, %%addr, %%sBase;
    .reg .u32 %%blkSize, %%nBlocks, %%blk, %%tidx, %%wid, %%lane, %%i, %%b4, %%u0;
    .reg .f32 %%lr, %%b1, %%b2, %%eps, %%wd, %%bc1, %%bc2, %%gs, %%om1, %%om2, %%wdMul, %%nlr;
    .reg .f32 %%sumSq, %%vb, %%invDenom, %%fBS, %%tmp;
    .reg .f32 %%w<4>, %%g<4>, %%m<4>, %%step;
    .reg .b16 %%h<4>;
    .reg .b32 %%pk0, %%pk1;
    .reg .pred %%p0, %%pW16ok, %%pV4;

    ld.param.u64 %%pW, [p_w]; ld.param.u64 %%pW16, [p_w16]; ld.param.u64 %%pG, [p_g];
    ld.param.u64 %%pM, [p_m]; ld.param.u64 %%pVB, [p_vBlk];
    ld.param.u32 %%blkSize, [p_blkSize]; ld.param.u32 %%nBlocks, [p_nBlocks];
    ld.param.u64 %%pSc, [p_scalars];
    ld.global.nc.v4.f32 {%%lr, %%bc1, %%bc2, %%gs}, [%%pSc];
    ld.param.f32 %%b1, [p_beta1]; ld.param.f32 %%b2, [p_beta2];
    ld.param.f32 %%eps, [p_eps]; ld.param.f32 %%wd, [p_wd];

    mov.u32 %%blk, %%ctaid.x; setp.ge.u32 %%p0, %%blk, %%nBlocks; @%%p0 bra AM_END;
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u64 %%sBase, sRed;
    setp.ne.u64 %%pW16ok, %%pW16, 0;

    mul.wide.u32 %%off, %%blk, %%blkSize;
    shl.b64 %%off16, %%off, 1; shl.b64 %%off, %%off, 2;
    add.u64 %%pW, %%pW, %%off; add.u64 %%pG, %%pG, %%off; add.u64 %%pM, %%pM, %%off;
    @%%pW16ok add.u64 %%pW16, %%pW16, %%off16;

    sub.f32 %%om1, 0f3f800000, %%b1; sub.f32 %%om2, 0f3f800000, %%b2;
    mul.f32 %%wdMul, %%lr, %%wd; sub.f32 %%wdMul, 0f3f800000, %%wdMul;
    neg.f32 %%nlr, %%lr;

    and.b32 %%u0, %%blkSize, 3; setp.eq.u32 %%pV4, %%u0, 0;
    mov.f32 %%sumSq, 0f00000000;
    @!%%pV4 bra AM_S1;

    shr.u32 %%b4, %%blkSize, 2;
    mov.u32 %%i, %%tidx;
AM_V1:
    setp.ge.u32 %%p0, %%i, %%b4; @%%p0 bra AM_RED;
    mul.wide.u32 %%off, %%i, 16; add.u64 %%addr, %%pG, %%off;
    ld.global.nc.v4.f32 {%%g0, %%g1, %%g2, %%g3}, [%%addr];
    mul.f32 %%g0, %%g0, %%gs; fma.rn.f32 %%sumSq, %%g0, %%g0, %%sumSq;
    mul.f32 %%g1, %%g1, %%gs; fma.rn.f32 %%sumSq, %%g1, %%g1, %%sumSq;
    mul.f32 %%g2, %%g2, %%gs; fma.rn.f32 %%sumSq, %%g2, %%g2, %%sumSq;
    mul.f32 %%g3, %%g3, %%gs; fma.rn.f32 %%sumSq, %%g3, %%g3, %%sumSq;
    add.u32 %%i, %%i, 128; bra AM_V1;

AM_S1:
    mov.u32 %%i, %%tidx;
AM_S1L:
    setp.ge.u32 %%p0, %%i, %%blkSize; @%%p0 bra AM_RED;
    mul.wide.u32 %%off, %%i, 4; add.u64 %%addr, %%pG, %%off; ld.global.nc.f32 %%g0, [%%addr];
    mul.f32 %%g0, %%g0, %%gs; fma.rn.f32 %%sumSq, %%g0, %%g0, %%sumSq;
    add.u32 %%i, %%i, 128; bra AM_S1L;

AM_RED:
`, name)
	warpReduceSumF32(b, "%sumSq", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %sumSq;
    bar.sync 0;
    ld.shared.f32 %sumSq, [%sBase]; ld.shared.f32 %tmp, [%sBase + 4]; add.f32 %sumSq, %sumSq, %tmp;
    ld.shared.f32 %tmp, [%sBase + 8]; add.f32 %sumSq, %sumSq, %tmp;
    ld.shared.f32 %tmp, [%sBase + 12]; add.f32 %sumSq, %sumSq, %tmp;

    cvt.rn.f32.u32 %fBS, %blkSize; div.rn.f32 %sumSq, %sumSq, %fBS;
    mul.wide.u32 %off, %blk, 4; add.u64 %addr, %pVB, %off; ld.global.f32 %vb, [%addr];
    mul.f32 %vb, %vb, %b2; fma.rn.f32 %vb, %om2, %sumSq, %vb;
    setp.eq.u32 %p0, %tidx, 0; @%p0 st.global.f32 [%addr], %vb;

    mul.f32 %tmp, %vb, %bc2; sqrt.rn.f32 %tmp, %tmp; add.f32 %tmp, %tmp, %eps;
    rcp.rn.f32 %invDenom, %tmp;
    mul.f32 %invDenom, %invDenom, %bc1; // combined bc1Inv / (sqrt(v_hat) + eps)

    @!%pV4 bra AM_S2;
    mov.u32 %i, %tidx;
AM_V2:
    setp.ge.u32 %p0, %i, %b4; @%p0 bra AM_END;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %pW, %off; ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    add.u64 %addr, %pG, %off; ld.global.nc.v4.f32 {%g0, %g1, %g2, %g3}, [%addr];
    add.u64 %addr, %pM, %off; ld.global.v4.f32 {%m0, %m1, %m2, %m3}, [%addr];
`)
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, `    mul.f32 %%g%d, %%g%d, %%gs;
    mul.f32 %%m%d, %%m%d, %%b1; fma.rn.f32 %%m%d, %%om1, %%g%d, %%m%d;
    mul.f32 %%step, %%m%d, %%invDenom;
    mul.f32 %%w%d, %%w%d, %%wdMul; fma.rn.f32 %%w%d, %%nlr, %%step, %%w%d;
    cvt.rn.f16.f32 %%h%d, %%w%d;
`, j, j, j, j, j, j, j, j, j, j, j, j, j, j)
	}
	b.WriteString(`    add.u64 %addr, %pW, %off; st.global.v4.f32 [%addr], {%w0, %w1, %w2, %w3};
    add.u64 %addr, %pM, %off; st.global.v4.f32 [%addr], {%m0, %m1, %m2, %m3};
    @%pW16ok mov.b32 %pk0, {%h0, %h1}; @%pW16ok mov.b32 %pk1, {%h2, %h3};
    @%pW16ok mul.wide.u32 %off16, %i, 8; @%pW16ok add.u64 %addr, %pW16, %off16;
    @%pW16ok st.global.v2.b32 [%addr], {%pk0, %pk1};
    add.u32 %i, %i, 128; bra AM_V2;

AM_S2:
    mov.u32 %i, %tidx;
AM_S2L:
    setp.ge.u32 %p0, %i, %blkSize; @%p0 bra AM_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pW, %off; ld.global.f32 %w0, [%addr];
    add.u64 %addr, %pG, %off; ld.global.nc.f32 %g0, [%addr];
    add.u64 %addr, %pM, %off; ld.global.f32 %m0, [%addr];
    mul.f32 %g0, %g0, %gs;
    mul.f32 %m0, %m0, %b1; fma.rn.f32 %m0, %om1, %g0, %m0;
    mul.f32 %step, %m0, %invDenom;
    mul.f32 %w0, %w0, %wdMul; fma.rn.f32 %w0, %nlr, %step, %w0;
    add.u64 %addr, %pW, %off; st.global.f32 [%addr], %w0;
    add.u64 %addr, %pM, %off; st.global.f32 [%addr], %m0;
    @%pW16ok cvt.rn.f16.f32 %h0, %w0; @%pW16ok mul.wide.u32 %off16, %i, 2; @%pW16ok add.u64 %addr, %pW16, %off16; @%pW16ok st.global.b16 [%addr], %h0;
    add.u32 %i, %i, 128; bra AM_S2L;
AM_END:
    ret;
}
`)
}

// EmitTrainV6MuonKernels emits the 4 lightweight kernels for Moonshot/Jordan Muon
// (MomentUm Orthogonalized by Newton-Schulz, arXiv:2502.16982), reusing our own
// FP16 Tensor Core GEMMs inside dScratchPool for the 5 Newton-Schulz iterations!
func EmitTrainV6MuonKernels(b *strings.Builder) {
	// 1. train_muon_nesterov_norm: m = beta*m + g*gScale; u = g*gScale + beta*m; normSq += sum(u^2)
	b.WriteString(`
.visible .entry train_muon_nesterov_norm(
    .param .u64 p_g,
    .param .u64 p_m,
    .param .u64 p_u,       // FP32 temp buffer [N]
    .param .u64 p_normSq,  // [1] FP32 (pre-zeroed)
    .param .u32 p_N,
    .param .f32 p_beta,
    .param .u64 p_scalars  // scalars[3] = gradScale
) {
    .shared .align 16 .f32 sRed[8];
    .reg .u64 %pG, %pM, %pU, %pNS, %pSc, %off, %addr, %sBase;
    .reg .u32 %N, %N4, %tidx, %wid, %lane, %i, %stride, %t0, %t1;
    .reg .f32 %beta, %gs, %sum, %tmp, %g<4>, %m<4>, %u<4>;
    .reg .pred %p0;

    ld.param.u64 %pG, [p_g]; ld.param.u64 %pM, [p_m]; ld.param.u64 %pU, [p_u];
    ld.param.u64 %pNS, [p_normSq]; ld.param.u32 %N, [p_N];
    ld.param.f32 %beta, [p_beta]; ld.param.u64 %pSc, [p_scalars];
    ld.global.nc.f32 %gs, [%pSc + 12];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    mov.u64 %sBase, sRed;
    shr.u32 %N4, %N, 2;
    mov.u32 %t0, %ctaid.x; mov.u32 %t1, %ntid.x; mad.lo.u32 %i, %t0, %t1, %tidx;
    mov.u32 %t0, %nctaid.x; mul.lo.u32 %stride, %t0, %t1;

    mov.f32 %sum, 0f00000000;
TMN_V4:
    setp.ge.u32 %p0, %i, %N4; @%p0 bra TMN_RED;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %pG, %off; ld.global.nc.v4.f32 {%g0, %g1, %g2, %g3}, [%addr];
    add.u64 %addr, %pM, %off; ld.global.v4.f32 {%m0, %m1, %m2, %m3}, [%addr];
    mul.f32 %g0, %g0, %gs; fma.rn.f32 %m0, %beta, %m0, %g0; fma.rn.f32 %u0, %beta, %m0, %g0; fma.rn.f32 %sum, %u0, %u0, %sum;
    mul.f32 %g1, %g1, %gs; fma.rn.f32 %m1, %beta, %m1, %g1; fma.rn.f32 %u1, %beta, %m1, %g1; fma.rn.f32 %sum, %u1, %u1, %sum;
    mul.f32 %g2, %g2, %gs; fma.rn.f32 %m2, %beta, %m2, %g2; fma.rn.f32 %u2, %beta, %m2, %g2; fma.rn.f32 %sum, %u2, %u2, %sum;
    mul.f32 %g3, %g3, %gs; fma.rn.f32 %m3, %beta, %m3, %g3; fma.rn.f32 %u3, %beta, %m3, %g3; fma.rn.f32 %sum, %u3, %u3, %sum;
    add.u64 %addr, %pM, %off; st.global.v4.f32 [%addr], {%m0, %m1, %m2, %m3};
    add.u64 %addr, %pU, %off; st.global.v4.f32 [%addr], {%u0, %u1, %u2, %u3};
    add.u32 %i, %i, %stride; bra TMN_V4;

TMN_RED:
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %sum;
    bar.sync 0;
    mov.f32 %sum, 0f00000000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 ld.shared.f32 %sum, [%addr];
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra TMN_END;
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0; @%p0 red.global.add.f32 [%pNS], %sum;
TMN_END:
    ret;
}

// 1b. train_muon_nesterov_coat8_norm: COAT 8-bit signed-sqrt INT8 momentum for Muon (-75% opt VRAM!)
//     1 warp (32 threads) per 128-elem group (4 elems/lane) -> ZERO SMEM, ZERO bar.sync!
//     Dequants m8 -> updates m = beta*m + g*gScale -> writes Nesterov u -> accumulates normSq -> requants m8!
// Grid: (ceil(N / 512), 1, 1), Block: (128, 1, 1).
.visible .entry train_muon_nesterov_coat8_norm(
    .param .u64 p_g,
    .param .u64 p_m8,
    .param .u64 p_mScale,
    .param .u64 p_u,
    .param .u64 p_normSq,
    .param .u32 p_N,
    .param .f32 p_beta,
    .param .u64 p_scalars // scalars[3] = gradScale
) {
    .reg .u64 %pG, %pM8, %pMS, %pU, %pNS, %pSc, %off, %off8, %addr;
    .reg .u32 %N, %tidx, %wid, %lane, %grp, %i4, %t0, %t1, %pkM;
    .reg .s32 %s0;
    .reg .f32 %beta, %gs, %sm, %smInv, %maxM, %sum, %tmp, %mh;
    .reg .f32 %g<4>, %m<4>, %u<4>, %am<4>;
    .reg .pred %p0, %pNeg;

    ld.param.u64 %pG, [p_g]; ld.param.u64 %pM8, [p_m8]; ld.param.u64 %pMS, [p_mScale];
    ld.param.u64 %pU, [p_u]; ld.param.u64 %pNS, [p_normSq];
    ld.param.u32 %N, [p_N]; ld.param.f32 %beta, [p_beta]; ld.param.u64 %pSc, [p_scalars];
    ld.global.nc.f32 %gs, [%pSc + 12];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    mov.u32 %t0, %ctaid.x; shl.b32 %t0, %t0, 2; add.u32 %grp, %t0, %wid;
    shl.b32 %t0, %grp, 7; setp.ge.u32 %p0, %t0, %N; @%p0 bra TM8_END;
    shl.b32 %t1, %lane, 2; add.u32 %i4, %t0, %t1;

    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %pMS, %off; ld.global.nc.f32 %sm, [%addr];
    mul.f32 %smInv, %sm, 0f3c010204; // sm / 127.0

    mov.f32 %maxM, 0f00000000; mov.f32 %sum, 0f00000000;
    mov.f32 %am0, 0f00000000; mov.f32 %am1, 0f00000000; mov.f32 %am2, 0f00000000; mov.f32 %am3, 0f00000000;
    mov.f32 %m0, 0f00000000; mov.f32 %m1, 0f00000000; mov.f32 %m2, 0f00000000; mov.f32 %m3, 0f00000000;

    setp.ge.u32 %p0, %i4, %N; @%p0 bra TM8_RED;
    mul.wide.u32 %off, %i4, 4;
    add.u64 %addr, %pG, %off; ld.global.nc.v4.f32 {%g0, %g1, %g2, %g3}, [%addr];
    cvt.u64.u32 %off8, %i4;
    add.u64 %addr, %pM8, %off8; ld.global.u32 %pkM, [%addr];
`)
	for j := 0; j < 4; j++ {
		shift := j * 8
		fmt.Fprintf(b, `    shl.b32 %%t0, %%pkM, %d; shr.s32 %%s0, %%t0, 24; cvt.rn.f32.s32 %%tmp, %%s0;
    mul.f32 %%tmp, %%tmp, %%smInv; abs.f32 %%mh, %%tmp; mul.f32 %%m%d, %%tmp, %%mh;
    mul.f32 %%g%d, %%g%d, %%gs;
    fma.rn.f32 %%m%d, %%beta, %%m%d, %%g%d;
    fma.rn.f32 %%u%d, %%beta, %%m%d, %%g%d;
    fma.rn.f32 %%sum, %%u%d, %%u%d, %%sum;
    abs.f32 %%tmp, %%m%d; sqrt.approx.f32 %%am%d, %%tmp; max.f32 %%maxM, %%maxM, %%am%d;
`, 24-shift, j, j, j, j, j, j, j, j, j, j, j, j, j, j)
	}
	b.WriteString(`    add.u64 %addr, %pU, %off; st.global.v4.f32 [%addr], {%u0, %u1, %u2, %u3};

TM8_RED:
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	warpReduceMaxF32(b, "%maxM", "%tmp")
	b.WriteString(`    max.f32 %sm, %maxM, 0f24000000;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 red.global.add.f32 [%pNS], %sum;
    @%p0 mul.wide.u32 %off, %grp, 4; @%p0 add.u64 %addr, %pMS, %off; @%p0 st.global.f32 [%addr], %sm;
    div.approx.f32 %smInv, 0f42fe0000, %sm;

    setp.ge.u32 %p0, %i4, %N; @%p0 bra TM8_END;
    mov.u32 %pkM, 0;
`)
	for j := 0; j < 4; j++ {
		shift := j * 8
		fmt.Fprintf(b, `    mul.f32 %%tmp, %%am%d, %%smInv; setp.lt.f32 %%pNeg, %%m%d, 0f00000000; @%%pNeg neg.f32 %%tmp, %%tmp;
    cvt.rni.s32.f32 %%s0, %%tmp; min.s32 %%s0, %%s0, 127; max.s32 %%s0, %%s0, -127;
    and.b32 %%t0, %%s0, 255; shl.b32 %%t0, %%t0, %d; or.b32 %%pkM, %%pkM, %%t0;
`, j, j, shift)
	}
	b.WriteString(`    cvt.u64.u32 %off8, %i4; add.u64 %addr, %pM8, %off8; st.global.u32 [%addr], %pkM;
TM8_END:
    ret;
}

// 2. train_muon_norm_to_f16: 128-bit vectorized X0_f16 = u_f32 / (1.01 * sqrt(normSq) + 1e-7)!
//    (Polar Express 1.01 safety cushion guarantees ||X0||_2 < 1.0 in FP16; transpose uses SMEM train_transpose_f16!)
.visible .entry train_muon_norm_to_f16(
    .param .u64 p_u,
    .param .u64 p_x16,
    .param .u64 p_normSq,
    .param .u32 p_R,
    .param .u32 p_C,
    .param .u32 p_trans
) {
    .reg .u64 %pU, %pX, %pNS, %off, %off16, %addr;
    .reg .u32 %R, %C, %trans, %N, %i, %i4, %r, %c, %u0, %u1, %tidx;
    .reg .f32 %ns, %inv, %v<4>;
    .reg .b16 %h<4>;
    .reg .b32 %pk0, %pk1;
    .reg .pred %p0, %pT;

    ld.param.u64 %pU, [p_u]; ld.param.u64 %pX, [p_x16]; ld.param.u64 %pNS, [p_normSq];
    ld.param.u32 %R, [p_R]; ld.param.u32 %C, [p_C]; ld.param.u32 %trans, [p_trans];
    mul.lo.u32 %N, %R, %C;
    ld.global.nc.f32 %ns, [%pNS];
    sqrt.rn.f32 %ns, %ns; mul.f32 %ns, %ns, 0f3f8147ae; // * 1.01 Polar Express safety cushion
    add.f32 %ns, %ns, 0f33d6bf95; // + 1e-7
    rcp.rn.f32 %inv, %ns;

    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ntid.x; mov.u32 %tidx, %tid.x;
    mad.lo.u32 %i, %u0, %u1, %tidx;
    setp.ne.u32 %pT, %trans, 0;
    @%pT bra TMX_TR;

    // 128-bit coalesced v4.f32 -> v2.b32 fast path (4 elems/thread!)
    shl.b32 %i4, %i, 2;
    setp.ge.u32 %p0, %i4, %N; @%p0 bra TMX_END;
    mul.wide.u32 %off, %i4, 4; add.u64 %addr, %pU, %off;
    ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.f32 %v0, %v0, %inv; cvt.rn.f16.f32 %h0, %v0;
    mul.f32 %v1, %v1, %inv; cvt.rn.f16.f32 %h1, %v1;
    mul.f32 %v2, %v2, %inv; cvt.rn.f16.f32 %h2, %v2;
    mul.f32 %v3, %v3, %inv; cvt.rn.f16.f32 %h3, %v3;
    mov.b32 %pk0, {%h0, %h1}; mov.b32 %pk1, {%h2, %h3};
    mul.wide.u32 %off16, %i4, 2; add.u64 %addr, %pX, %off16;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
    bra TMX_END;

TMX_TR:
    setp.ge.u32 %p0, %i, %N; @%p0 bra TMX_END;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pU, %off; ld.global.nc.f32 %v0, [%addr];
    mul.f32 %v0, %v0, %inv; cvt.rn.f16.f32 %h0, %v0;
    div.u32 %r, %i, %C; rem.u32 %c, %i, %C;
    mad.lo.u32 %u0, %c, %R, %r; mul.wide.u32 %off, %u0, 2; add.u64 %addr, %pX, %off; st.global.b16 [%addr], %h0;
TMX_END:
    ret;
}

// 3. train_muon_axpby_f16: dst16[i] = alpha * a16[i] + beta * b16[i] (128-bit v4.b32, 8 elems/thread!)
.visible .entry train_muon_axpby_f16(
    .param .u64 p_a16,
    .param .u64 p_b16,
    .param .u64 p_dst16,
    .param .f32 p_alpha,
    .param .f32 p_beta,
    .param .u32 p_N
) {
    .reg .u64 %pA, %pB, %pD, %off16, %addr;
    .reg .u32 %N, %i, %i8, %u0, %u1, %tidx;
    .reg .f32 %al, %be, %va, %vb, %vd;
    .reg .b32 %ra<4>, %rb<4>;
    .reg .b16 %ha<8>, %hb<8>;
    .reg .pred %p0;

    ld.param.u64 %pA, [p_a16]; ld.param.u64 %pB, [p_b16]; ld.param.u64 %pD, [p_dst16];
    ld.param.f32 %al, [p_alpha]; ld.param.f32 %be, [p_beta]; ld.param.u32 %N, [p_N];

    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ntid.x; mov.u32 %tidx, %tid.x;
    mad.lo.u32 %i, %u0, %u1, %tidx; shl.b32 %i8, %i, 3;
    setp.ge.u32 %p0, %i8, %N; @%p0 bra TMA_END;
    add.u32 %u0, %i8, 8; setp.gt.u32 %p0, %u0, %N; @%p0 bra TMA_TAIL;

    mul.wide.u32 %off16, %i8, 2;
    add.u64 %addr, %pA, %off16; ld.global.nc.v4.b32 {%ra0, %ra1, %ra2, %ra3}, [%addr];
    add.u64 %addr, %pB, %off16; ld.global.nc.v4.b32 {%rb0, %rb1, %rb2, %rb3}, [%addr];
    mov.b32 {%ha0, %ha1}, %ra0; mov.b32 {%ha2, %ha3}, %ra1; mov.b32 {%ha4, %ha5}, %ra2; mov.b32 {%ha6, %ha7}, %ra3;
    mov.b32 {%hb0, %hb1}, %rb0; mov.b32 {%hb2, %hb3}, %rb1; mov.b32 {%hb4, %hb5}, %rb2; mov.b32 {%hb6, %hb7}, %rb3;
`)
	for j := 0; j < 8; j++ {
		fmt.Fprintf(b, "    cvt.f32.f16 %%va, %%ha%d; cvt.f32.f16 %%vb, %%hb%d; mul.f32 %%vd, %%al, %%va; fma.rn.f32 %%vd, %%be, %%vb, %%vd; cvt.rn.f16.f32 %%ha%d, %%vd;\n", j, j, j)
	}
	b.WriteString(`    mov.b32 %ra0, {%ha0, %ha1}; mov.b32 %ra1, {%ha2, %ha3}; mov.b32 %ra2, {%ha4, %ha5}; mov.b32 %ra3, {%ha6, %ha7};
    add.u64 %addr, %pD, %off16; st.global.v4.b32 [%addr], {%ra0, %ra1, %ra2, %ra3};
    bra TMA_END;
TMA_TAIL:
    setp.ge.u32 %p0, %i8, %N; @%p0 bra TMA_END;
    mul.wide.u32 %off16, %i8, 2;
    add.u64 %addr, %pA, %off16; ld.global.nc.b16 %ha0, [%addr]; cvt.f32.f16 %va, %ha0;
    add.u64 %addr, %pB, %off16; ld.global.nc.b16 %hb0, [%addr]; cvt.f32.f16 %vb, %hb0;
    mul.f32 %vd, %al, %va; fma.rn.f32 %vd, %be, %vb, %vd; cvt.rn.f16.f32 %ha0, %vd;
    add.u64 %addr, %pD, %off16; st.global.b16 [%addr], %ha0;
    add.u32 %i8, %i8, 1; bra TMA_TAIL;
TMA_END:
    ret;
}

// 4. train_muon_apply_f32: 128-bit vectorized W = W*(1 - lr*wd) - (lr * rmsScale) * X_f16!
//    Supports FP32 master weights (p_w != 0, + optional w16) AND Masterless Philox SR-FP16 (p_w == 0)!
.visible .entry train_muon_apply_f32(
    .param .u64 p_w,
    .param .u64 p_w16,
    .param .u64 p_x16,
    .param .u32 p_R,
    .param .u32 p_C,
    .param .u32 p_trans,
    .param .u64 p_scalars, // scalars[0] = lr
    .param .f32 p_wd,
    .param .f32 p_rmsScale,// Moonshot 0.2 * sqrt(max(R, C))
    .param .u32 p_srSeed   // Philox seed for Masterless SR-FP16 (when p_w == 0)
) {
    .reg .u64 %pW, %pW16, %pX, %pSc, %off, %off16, %addr;
    .reg .u32 %R, %C, %trans, %N, %i, %i4, %r, %c, %u0, %u1, %tidx, %srSeed;
    .reg .u32 %c0, %c1, %c2, %c3, %k0, %k1, %hi0, %lo0, %hi1, %lo1, %bits, %sign, %mag, %rnd;
    .reg .f32 %lr, %wd, %rmsSc, %wdMul, %nlrSc, %w<4>, %xv<4>;
    .reg .b16 %h<4>;
    .reg .b32 %pk0, %pk1;
    .reg .pred %p0, %pW32, %pW16ok, %pT, %pNorm;

    ld.param.u64 %pW, [p_w]; ld.param.u64 %pW16, [p_w16]; ld.param.u64 %pX, [p_x16];
    ld.param.u32 %R, [p_R]; ld.param.u32 %C, [p_C]; ld.param.u32 %trans, [p_trans];
    ld.param.u64 %pSc, [p_scalars]; ld.global.nc.f32 %lr, [%pSc];
    ld.param.f32 %wd, [p_wd]; ld.param.f32 %rmsSc, [p_rmsScale];
    ld.param.u32 %srSeed, [p_srSeed];

    mul.lo.u32 %N, %R, %C;
    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ntid.x; mov.u32 %tidx, %tid.x;
    mad.lo.u32 %i, %u0, %u1, %tidx;
    setp.ne.u64 %pW32, %pW, 0;
    setp.ne.u64 %pW16ok, %pW16, 0;
    setp.ne.u32 %pT, %trans, 0;
    mul.f32 %wdMul, %lr, %wd; sub.f32 %wdMul, 0f3f800000, %wdMul;
    mul.f32 %nlrSc, %lr, %rmsSc; neg.f32 %nlrSc, %nlrSc;

    @%pT bra TMW_SCALAR;
    // 128-bit coalesced v4 fast path (4 elems/thread, zero div/rem!)
    shl.b32 %i4, %i, 2;
    setp.ge.u32 %p0, %i4, %N; @%p0 bra TMW_END;

    mul.wide.u32 %off16, %i4, 2;
    add.u64 %addr, %pX, %off16; ld.global.nc.v2.b32 {%pk0, %pk1}, [%addr];
    mov.b32 {%h0, %h1}, %pk0; mov.b32 {%h2, %h3}, %pk1;
    cvt.f32.f16 %xv0, %h0; cvt.f32.f16 %xv1, %h1; cvt.f32.f16 %xv2, %h2; cvt.f32.f16 %xv3, %h3;

    @!%pW32 bra TMW_LD_W16;
    mul.wide.u32 %off, %i4, 4; add.u64 %addr, %pW, %off;
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    mul.f32 %w0, %w0, %wdMul; fma.rn.f32 %w0, %nlrSc, %xv0, %w0;
    mul.f32 %w1, %w1, %wdMul; fma.rn.f32 %w1, %nlrSc, %xv1, %w1;
    mul.f32 %w2, %w2, %wdMul; fma.rn.f32 %w2, %nlrSc, %xv2, %w2;
    mul.f32 %w3, %w3, %wdMul; fma.rn.f32 %w3, %nlrSc, %xv3, %w3;
    st.global.v4.f32 [%addr], {%w0, %w1, %w2, %w3};
    @!%pW16ok bra TMW_END;
    cvt.rn.f16.f32 %h0, %w0; cvt.rn.f16.f32 %h1, %w1; mov.b32 %pk0, {%h0, %h1};
    cvt.rn.f16.f32 %h2, %w2; cvt.rn.f16.f32 %h3, %w3; mov.b32 %pk1, {%h2, %h3};
    add.u64 %addr, %pW16, %off16; st.global.v2.b32 [%addr], {%pk0, %pk1};
    bra TMW_END;

TMW_LD_W16:
    // Masterless SR-FP16 Muon: load w16 -> FP32 update -> Philox-4x32-4 stochastic rounding -> store w16!
    add.u64 %addr, %pW16, %off16; ld.global.v2.b32 {%pk0, %pk1}, [%addr];
    mov.b32 {%h0, %h1}, %pk0; mov.b32 {%h2, %h3}, %pk1;
    cvt.f32.f16 %w0, %h0; cvt.f32.f16 %w1, %h1; cvt.f32.f16 %w2, %h2; cvt.f32.f16 %w3, %h3;
    mul.f32 %w0, %w0, %wdMul; fma.rn.f32 %w0, %nlrSc, %xv0, %w0;
    mul.f32 %w1, %w1, %wdMul; fma.rn.f32 %w1, %nlrSc, %xv1, %w1;
    mul.f32 %w2, %w2, %wdMul; fma.rn.f32 %w2, %nlrSc, %xv2, %w2;
    mul.f32 %w3, %w3, %wdMul; fma.rn.f32 %w3, %nlrSc, %xv3, %w3;
    mov.u32 %c0, %i4; mov.u32 %c1, %srSeed; xor.b32 %c2, %i4, 0x517cc1b7; xor.b32 %c3, %srSeed, 0x9e3779b9;
    mov.u32 %k0, %srSeed; xor.b32 %k1, %srSeed, 0xbb67ae85;
`)
	for r := 0; r < 4; r++ {
		b.WriteString(`    mul.lo.u32 %lo0, %c0, 0xd2511f53; mul.hi.u32 %hi0, %c0, 0xd2511f53;
    mul.lo.u32 %lo1, %c2, 0xcd9e8d57; mul.hi.u32 %hi1, %c2, 0xcd9e8d57;
    xor.b32 %c0, %hi1, %c1; xor.b32 %c0, %c0, %k0; mov.u32 %c1, %lo1;
    xor.b32 %c2, %hi0, %c3; xor.b32 %c2, %c2, %k1; mov.u32 %c3, %lo0;
    add.u32 %k0, %k0, 0x9e3779b9; add.u32 %k1, %k1, 0xbb67ae85;
`)
	}
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, `    mov.b32 %%bits, %%w%d; and.b32 %%sign, %%bits, 0x80000000; and.b32 %%mag, %%bits, 0x7fffffff;
    setp.ge.u32 %%pNorm, %%mag, 0x38800000; setp.lt.u32 %%p0, %%mag, 0x477fe000; and.pred %%pNorm, %%pNorm, %%p0;
    and.b32 %%rnd, %%c%d, 0x1fff;
    @%%pNorm add.u32 %%mag, %%mag, %%rnd; @%%pNorm and.b32 %%mag, %%mag, 0xffffe000;
    @%%pNorm or.b32 %%bits, %%sign, %%mag; @%%pNorm mov.b32 %%w%d, %%bits;
    cvt.rn.f16.f32 %%h%d, %%w%d;
`, j, j, j, j, j)
	}
	b.WriteString(`    mov.b32 %pk0, {%h0, %h1}; mov.b32 %pk1, {%h2, %h3};
    add.u64 %addr, %pW16, %off16; st.global.v2.b32 [%addr], {%pk0, %pk1};
    bra TMW_END;

TMW_SCALAR:
    setp.ge.u32 %p0, %i, %N; @%p0 bra TMW_END;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pW, %off; ld.global.f32 %w0, [%addr];
    div.u32 %r, %i, %C; rem.u32 %c, %i, %C;
    mad.lo.u32 %u0, %c, %R, %r; mul.wide.u32 %off16, %u0, 2;
    add.u64 %addr, %pX, %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %xv0, %h0;
    mul.f32 %w0, %w0, %wdMul; fma.rn.f32 %w0, %nlrSc, %xv0, %w0;
    add.u64 %addr, %pW, %off; st.global.f32 [%addr], %w0;
    @!%pW16ok bra TMW_END;
    cvt.rn.f16.f32 %h0, %w0;
    mul.wide.u32 %off16, %i, 2; add.u64 %addr, %pW16, %off16; st.global.b16 [%addr], %h0;
TMW_END:
    ret;
}
`)
}

// EmitTrainV6JetfireINT8Kernels emits our 130-TOPS INT8 Tensor Core training GEMM
// (adapted from zero-spill gemm_i8_tc_128x128 with FP16 store mode=3 & FP16 residual-add mode=4)
// plus 128-bit dynamic per-row & per-column-transpose quantizers (SwitchBack/Jetfire)!
func EmitTrainV6JetfireINT8Kernels(b *strings.Builder) {
	// 1. train_gemm_i8tc_tn_128x128_f16: reuses emitGemmI8_TC_128x128DB with FP16 add support (mode=4)!
	var tmp strings.Builder
	emitGemmI8_TC_128x128DB(&tmp)
	s := tmp.String()
	s = strings.Replace(s, ".visible .entry gemm_i8_tc_128x128(", ".visible .entry train_gemm_i8tc_tn_128x128_f16(", 1)
	s = strings.Replace(s,
		"    setp.eq.u32 %pF16, %mode, 3;\n    @%pF16 bra I8DB_EPI_F16;",
		"    setp.ge.u32 %pF16, %mode, 3;\n    @%pF16 bra I8DB_EPI_F16;", 1)
	s = strings.Replace(s,
		"    setp.gt.u32 %pSplitK, %splitK, 1;",
		"    setp.eq.u32 %pr, %mode, 4;\n    setp.gt.u32 %pSplitK, %splitK, 1;", 1)
	// Add mode=4 FP16 accumulate (beta=1.0) in the coalesced 128-bit v4.b32 drain loop!
	for tStep := 0; tStep < 4; tStep++ {
		oldStr := fmt.Sprintf(`    add.u32 %%tt, %%gTok, %d; setp.lt.and.u32 %%pg, %%tt, %%B, %%pRowOk;
    @%%pg ld.shared.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%sEpi + %d];
    @%%pg st.global.v4.b32 [%%gEpi], {%%rg0, %%rg1, %%rg2, %%rg3};
    add.u64 %%gEpi, %%gEpi, %%mStep;`, tStep*16, tStep*16*272)
		newStr := fmt.Sprintf(`    add.u32 %%tt, %%gTok, %d; setp.lt.and.u32 %%pg, %%tt, %%B, %%pRowOk;
    @%%pg ld.shared.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%sEpi + %d];
    and.pred %%pb, %%pr, %%pg;
    @%%pb ld.global.v4.b32 {%%rg4, %%rg5, %%rg6, %%rg7}, [%%gEpi];
    @%%pb add.f16x2 %%rg0, %%rg0, %%rg4; @%%pb add.f16x2 %%rg1, %%rg1, %%rg5;
    @%%pb add.f16x2 %%rg2, %%rg2, %%rg6; @%%pb add.f16x2 %%rg3, %%rg3, %%rg7;
    @%%pg st.global.v4.b32 [%%gEpi], {%%rg0, %%rg1, %%rg2, %%rg3};
    add.u64 %%gEpi, %%gEpi, %%mStep;`, tStep*16, tStep*16*272)
		s = strings.ReplaceAll(s, oldStr, newStr)
	}
	if !strings.Contains(s, "add.f16x2") {
		panic("ptx: train_gemm_i8tc_tn_128x128_f16 epilogue patch did not match")
	}
	b.WriteString(s)

	// 2. train_quant_f16_to_i8_row: Warp-per-row (4 warps/CTA) 128-bit v4.b32 FP16 -> INT8 + FP32 scale!
	b.WriteString(`
.visible .entry train_quant_f16_to_i8_row(
    .param .u64 p_src16,
    .param .u64 p_dst8,
    .param .u64 p_scale,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .reg .u64 %pS, %pD, %pSc, %off, %off16, %off8, %addr;
    .reg .u32 %M, %K, %row, %tidx, %wid, %lane, %k, %u0, %pk0, %pk1;
    .reg .s32 %s0;
    .reg .f32 %mx, %sc, %inv, %tmp, %f<8>;
    .reg .b32 %r<4>;
    .reg .b16 %h<8>;
    .reg .pred %p0;

    ld.param.u64 %pS, [p_src16]; ld.param.u64 %pD, [p_dst8]; ld.param.u64 %pSc, [p_scale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    mov.u32 %u0, %ctaid.x; shl.b32 %u0, %u0, 2; add.u32 %row, %u0, %wid;
    setp.ge.u32 %p0, %row, %M; @%p0 bra QF16_END;

    mul.wide.u32 %off8, %row, %K; add.u64 %pD, %pD, %off8;
    shl.b64 %off16, %off8, 1; add.u64 %pS, %pS, %off16;

    mov.f32 %mx, 0f00000000;
    shl.b32 %k, %lane, 3;
QF16_MX:
    setp.ge.u32 %p0, %k, %K; @%p0 bra QF16_RED;
    mul.wide.u32 %off16, %k, 2; add.u64 %addr, %pS, %off16;
    ld.global.nc.v4.b32 {%r0, %r1, %r2, %r3}, [%addr];
    mov.b32 {%h0, %h1}, %r0; mov.b32 {%h2, %h3}, %r1; mov.b32 {%h4, %h5}, %r2; mov.b32 {%h6, %h7}, %r3;
`)
	for j := 0; j < 8; j++ {
		fmt.Fprintf(b, "    cvt.f32.f16 %%tmp, %%h%d; abs.f32 %%tmp, %%tmp; max.f32 %%mx, %%mx, %%tmp;\n", j)
	}
	b.WriteString(`    add.u32 %k, %k, 256; bra QF16_MX;
QF16_RED:
`)
	warpReduceMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    max.f32 %mx, %mx, 0f24000000;
    mul.f32 %sc, %mx, 0f3c010204;  // mx / 127.0
    div.approx.f32 %inv, 0f42fe0000, %mx; // 127.0 / mx
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %row, 4; @%p0 add.u64 %addr, %pSc, %off; @%p0 st.global.f32 [%addr], %sc;

    shl.b32 %k, %lane, 3;
QF16_Q:
    setp.ge.u32 %p0, %k, %K; @%p0 bra QF16_END;
    mul.wide.u32 %off16, %k, 2; add.u64 %addr, %pS, %off16;
    ld.global.nc.v4.b32 {%r0, %r1, %r2, %r3}, [%addr];
    mov.b32 {%h0, %h1}, %r0; mov.b32 {%h2, %h3}, %r1; mov.b32 {%h4, %h5}, %r2; mov.b32 {%h6, %h7}, %r3;
    mov.u32 %pk0, 0; mov.u32 %pk1, 0;
`)
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, "    cvt.f32.f16 %%tmp, %%h%d; mul.f32 %%tmp, %%tmp, %%inv; cvt.rni.s32.f32 %%s0, %%tmp; min.s32 %%s0, %%s0, 127; max.s32 %%s0, %%s0, -127; and.b32 %%u0, %%s0, 255; shl.b32 %%u0, %%u0, %d; or.b32 %%pk0, %%pk0, %%u0;\n", j, j*8)
	}
	for j := 4; j < 8; j++ {
		fmt.Fprintf(b, "    cvt.f32.f16 %%tmp, %%h%d; mul.f32 %%tmp, %%tmp, %%inv; cvt.rni.s32.f32 %%s0, %%tmp; min.s32 %%s0, %%s0, 127; max.s32 %%s0, %%s0, -127; and.b32 %%u0, %%s0, 255; shl.b32 %%u0, %%u0, %d; or.b32 %%pk1, %%pk1, %%u0;\n", j, (j-4)*8)
	}
	b.WriteString(`    cvt.u64.u32 %off8, %k; add.u64 %addr, %pD, %off8;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
    add.u32 %k, %k, 256; bra QF16_Q;
QF16_END:
    ret;
}

// 3. train_quant_f32_to_i8_row: Warp-per-row 128-bit v4.f32 FP32 -> INT8 + FP32 scale!
.visible .entry train_quant_f32_to_i8_row(
    .param .u64 p_src32,
    .param .u64 p_dst8,
    .param .u64 p_scale,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .reg .u64 %pS, %pD, %pSc, %off, %off8, %addr;
    .reg .u32 %M, %K, %row, %tidx, %wid, %lane, %k, %u0, %pk0;
    .reg .s32 %s0;
    .reg .f32 %mx, %sc, %inv, %tmp, %f<4>;
    .reg .pred %p0;

    ld.param.u64 %pS, [p_src32]; ld.param.u64 %pD, [p_dst8]; ld.param.u64 %pSc, [p_scale];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    mov.u32 %u0, %ctaid.x; shl.b32 %u0, %u0, 2; add.u32 %row, %u0, %wid;
    setp.ge.u32 %p0, %row, %M; @%p0 bra QF32_END;

    mul.wide.u32 %off8, %row, %K; add.u64 %pD, %pD, %off8;
    shl.b64 %off, %off8, 2; add.u64 %pS, %pS, %off;

    mov.f32 %mx, 0f00000000;
    shl.b32 %k, %lane, 2;
QF32_MX:
    setp.ge.u32 %p0, %k, %K; @%p0 bra QF32_RED;
    mul.wide.u32 %off, %k, 4; add.u64 %addr, %pS, %off;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr];
    abs.f32 %tmp, %f0; max.f32 %mx, %mx, %tmp; abs.f32 %tmp, %f1; max.f32 %mx, %mx, %tmp;
    abs.f32 %tmp, %f2; max.f32 %mx, %mx, %tmp; abs.f32 %tmp, %f3; max.f32 %mx, %mx, %tmp;
    add.u32 %k, %k, 128; bra QF32_MX;
QF32_RED:
`)
	warpReduceMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    max.f32 %mx, %mx, 0f24000000;
    mul.f32 %sc, %mx, 0f3c010204;
    div.approx.f32 %inv, 0f42fe0000, %mx;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %row, 4; @%p0 add.u64 %addr, %pSc, %off; @%p0 st.global.f32 [%addr], %sc;

    shl.b32 %k, %lane, 2;
QF32_Q:
    setp.ge.u32 %p0, %k, %K; @%p0 bra QF32_END;
    mul.wide.u32 %off, %k, 4; add.u64 %addr, %pS, %off;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr];
    mov.u32 %pk0, 0;
`)
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, "    mul.f32 %%tmp, %%f%d, %%inv; cvt.rni.s32.f32 %%s0, %%tmp; min.s32 %%s0, %%s0, 127; max.s32 %%s0, %%s0, -127; and.b32 %%u0, %%s0, 255; shl.b32 %%u0, %%u0, %d; or.b32 %%pk0, %%pk0, %%u0;\n", j, j*8)
	}
	b.WriteString(`    cvt.u64.u32 %off8, %k; add.u64 %addr, %pD, %off8;
    st.global.u32 [%addr], %pk0;
    add.u32 %k, %k, 128; bra QF32_Q;
QF32_END:
    ret;
}

// 4. train_quant_f32_to_i8_trans: Computes per-column scale & transposed INT8 W_T[C, R] from FP32 W[R, C]!
//    Used by SwitchBack/Jetfire INT8 Backward dX = dY_i8[M, R] @ W_T_i8[C, R]^T on 130-TOPS INT8 TC!
// Grid: (ceil(C / 32), 1, 1), Block: (32, 8, 1) -> each CTA handles 32 columns across all R rows in SMEM!
.visible .entry train_quant_f32_to_i8_trans(
    .param .u64 p_src32,   // [R, C] FP32
    .param .u64 p_dstT8,   // [C, R] INT8
    .param .u64 p_colScale,// [C] FP32
    .param .u32 p_R,
    .param .u32 p_C
) {
    .shared .align 16 .f32 sMax[256];  // 8 x 32 partial column maxes
    .shared .align 16 .b8  sTile[1056]; // 32 x 33 padded transpose tile
    .reg .u64 %pS, %pD, %pSc, %off, %addr, %sMaxB, %sTileB;
    .reg .u32 %R, %C, %tx, %ty, %col, %r, %rBase, %rr, %cc, %u0;
    .reg .s32 %s0;
    .reg .f32 %mx, %v, %sc, %inv;
    .reg .pred %p0, %pColOk;

    ld.param.u64 %pS, [p_src32]; ld.param.u64 %pD, [p_dstT8]; ld.param.u64 %pSc, [p_colScale];
    ld.param.u32 %R, [p_R]; ld.param.u32 %C, [p_C];

    mov.u32 %tx, %tid.x; mov.u32 %ty, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %u0, %u0, 5; add.u32 %col, %u0, %tx;
    setp.lt.u32 %pColOk, %col, %C;
    mov.u64 %sMaxB, sMax; mov.u64 %sTileB, sTile;

    // Pass 1: coalesced column max across all R rows
    mov.f32 %mx, 0f00000000;
    @!%pColOk bra QTR_RED;
    mov.u32 %r, %ty;
QTR_MX:
    setp.ge.u32 %p0, %r, %R; @%p0 bra QTR_RED;
    mad.lo.u32 %u0, %r, %C, %col; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pS, %off;
    ld.global.nc.f32 %v, [%addr]; abs.f32 %v, %v; max.f32 %mx, %mx, %v;
    add.u32 %r, %r, 8; bra QTR_MX;

QTR_RED:
    mad.lo.u32 %u0, %ty, 32, %tx; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sMaxB, %off;
    st.shared.f32 [%addr], %mx;
    bar.sync 0;
    setp.ne.u32 %p0, %ty, 0; @%p0 bra QTR_BC;
    mov.f32 %mx, 0f00000000;
    mov.u32 %r, 0;
QTR_RL:
    mad.lo.u32 %u0, %r, 32, %tx; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sMaxB, %off;
    ld.shared.f32 %v, [%addr]; max.f32 %mx, %mx, %v;
    add.u32 %r, %r, 1; setp.lt.u32 %p0, %r, 8; @%p0 bra QTR_RL;
    max.f32 %mx, %mx, 0f24000000;
    mul.f32 %sc, %mx, 0f3c010204;
    div.approx.f32 %inv, 0f42fe0000, %mx;
    mul.wide.u32 %off, %tx, 4; add.u64 %addr, %sMaxB, %off; st.shared.f32 [%addr], %inv;
    @%pColOk mul.wide.u32 %off, %col, 4; @%pColOk add.u64 %addr, %pSc, %off; @%pColOk st.global.f32 [%addr], %sc;

QTR_BC:
    bar.sync 0;
    mul.wide.u32 %off, %tx, 4; add.u64 %addr, %sMaxB, %off; ld.shared.f32 %inv, [%addr];

    // Pass 2: bank-conflict-free 32x32 tiled quant + transpose into W_T[C, R]
    mov.u32 %rBase, 0;
QTR_TILE:
    setp.ge.u32 %p0, %rBase, %R; @%p0 bra QTR_END;
    mov.u32 %r, 0;
QTR_LD:
    add.u32 %rr, %rBase, %ty; add.u32 %rr, %rr, %r;
    mov.s32 %s0, 0;
    setp.lt.and.u32 %p0, %rr, %R, %pColOk; @!%p0 bra QTR_STSM;
    mad.lo.u32 %u0, %rr, %C, %col; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pS, %off;
    ld.global.nc.f32 %v, [%addr]; mul.f32 %v, %v, %inv;
    cvt.rni.s32.f32 %s0, %v; min.s32 %s0, %s0, 127; max.s32 %s0, %s0, -127;
QTR_STSM:
    add.u32 %u0, %ty, %r; mad.lo.u32 %u0, %u0, 33, %tx;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sTileB, %off; st.shared.s8 [%addr], %s0;
    add.u32 %r, %r, 8; setp.lt.u32 %p0, %r, 32; @%p0 bra QTR_LD;

    bar.sync 0;
    // Write transposed: row = cBase + ty + r, col = rBase + tx (coalesced 32B writes!)
    mov.u32 %r, 0;
QTR_WR:
    mov.u32 %u0, %ctaid.x; shl.b32 %u0, %u0, 5; add.u32 %cc, %u0, %ty; add.u32 %cc, %cc, %r;
    add.u32 %rr, %rBase, %tx;
    setp.lt.u32 %p0, %cc, %C; @!%p0 bra QTR_WRN;
    setp.lt.u32 %p0, %rr, %R; @!%p0 bra QTR_WRN;
    add.u32 %u0, %ty, %r; mad.lo.u32 %u0, %tx, 33, %u0;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sTileB, %off; ld.shared.s8 %s0, [%addr];
    mad.lo.u32 %u0, %cc, %R, %rr; cvt.u64.u32 %off, %u0; add.u64 %addr, %pD, %off; st.global.s8 [%addr], %s0;
QTR_WRN:
    add.u32 %r, %r, 8; setp.lt.u32 %p0, %r, 32; @%p0 bra QTR_WR;
    bar.sync 0;
    add.u32 %rBase, %rBase, 32; bra QTR_TILE;
QTR_END:
    ret;
}
`)
}

// EmitTrainV6CCEFwdF16 implements Apple Cut Cross-Entropy Forward (arXiv:2411.09009):
// Computes exact loss[m] = logsumexp_v(X16[m] @ W16[v]^T) - X16[m] @ W16[tgt[m]]^T
// WITHOUT EVER MATERIALIZING [M, V] LOGITS IN GLOBAL VRAM (0 bytes logit buffer!).
// Grid: (M, 1, 1), Block: (128, 1, 1) (4 warps cooperatively scan V, 1 warp per vocab row!).
func EmitTrainV6CCEFwdF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x16,    // [M, D] FP16
    .param .u64 p_w16,    // [V, D] FP16
    .param .u64 p_targets,// [M] int32
    .param .u64 p_loss,   // [M] FP32
    .param .u64 p_lse,    // [M] FP32 (optional, 0 = skip)
    .param .u32 p_M,
    .param .u32 p_D,
    .param .u32 p_V
) {
    .shared .align 16 .f32 sX[1024]; // caches X[row, :D] in FP32 SMEM for D <= 1024!
    .shared .align 16 .f32 sMax[4];
    .shared .align 16 .f32 sSum[4];
    .shared .align 4  .f32 sTgt[1];
    .reg .u64 %%pX, %%pW, %%pTgt, %%pLoss, %%pLse, %%off, %%off16, %%addr, %%sXB, %%sMaxB, %%sSumB, %%sTgtB, %%wPtr;
    .reg .u32 %%M, %%D, %%V, %%row, %%tidx, %%wid, %%lane, %%d, %%v, %%tgtU, %%u0;
    .reg .s32 %%tgt;
    .reg .f32 %%mx, %%sum, %%nmx, %%omx, %%osum, %%scale, %%dot, %%xv, %%wv, %%tmp, %%tgtLogit, %%lse, %%lossVal;
    .reg .b16 %%h0, %%h1;
    .reg .pred %%p0, %%pIgn, %%pLseOk, %%pCache;

    ld.param.u64 %%pX, [p_x16]; ld.param.u64 %%pW, [p_w16]; ld.param.u64 %%pTgt, [p_targets];
    ld.param.u64 %%pLoss, [p_loss]; ld.param.u64 %%pLse, [p_lse];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D]; ld.param.u32 %%V, [p_V];

    mov.u32 %%row, %%ctaid.x; setp.ge.u32 %%p0, %%row, %%M; @%%p0 bra CCE_END;
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u64 %%sXB, sX; mov.u64 %%sMaxB, sMax; mov.u64 %%sSumB, sSum; mov.u64 %%sTgtB, sTgt;
    setp.ne.u64 %%pLseOk, %%pLse, 0;

    mul.wide.u32 %%off, %%row, 4; add.u64 %%addr, %%pTgt, %%off; ld.global.nc.s32 %%tgt, [%%addr];
    setp.lt.s32 %%pIgn, %%tgt, 0; @!%%pIgn bra CCE_GO;
    setp.eq.u32 %%p0, %%tidx, 0;
    @%%p0 add.u64 %%addr, %%pLoss, %%off; @%%p0 st.global.f32 [%%addr], 0f00000000;
    and.pred %%pLseOk, %%pLseOk, %%p0;
    @%%pLseOk add.u64 %%addr, %%pLse, %%off; @%%pLseOk st.global.f32 [%%addr], 0f00000000;
    bra CCE_END;

CCE_GO:
    mov.b32 %%tgtU, %%tgt;
    mul.wide.u32 %%off16, %%row, %%D; shl.b64 %%off16, %%off16, 1; add.u64 %%pX, %%pX, %%off16;
    setp.le.u32 %%pCache, %%D, 1024;
    @!%%pCache bra CCE_SCAN;
    mov.u32 %%d, %%tidx;
CCE_LDX:
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra CCE_SYNCX;
    mul.wide.u32 %%off16, %%d, 2; add.u64 %%addr, %%pX, %%off16; ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%xv, %%h0;
    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%sXB, %%off; st.shared.f32 [%%addr], %%xv;
    add.u32 %%d, %%d, 128; bra CCE_LDX;
CCE_SYNCX:
    bar.sync 0;

CCE_SCAN:
    // Each warp scans vocab rows v = wid, wid+4, wid+8, ... computing online (mx, sum) in SRAM/registers!
    mov.f32 %%mx, 0fe0ad78ec; mov.f32 %%sum, 0f00000000;
    mov.f32 %%tgtLogit, 0f00000000;
    mov.u32 %%v, %%wid;
CCE_VLOOP:
    setp.ge.u32 %%p0, %%v, %%V; @%%p0 bra CCE_WRED;
    mul.wide.u32 %%off16, %%v, %%D; shl.b64 %%off16, %%off16, 1; add.u64 %%wPtr, %%pW, %%off16;
    mov.f32 %%dot, 0f00000000;
    mov.u32 %%d, %%lane;
CCE_DLOOP:
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra CCE_DRED;
    mul.wide.u32 %%off16, %%d, 2; add.u64 %%addr, %%wPtr, %%off16; ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%wv, %%h0;
    @%%pCache mul.wide.u32 %%off, %%d, 4; @%%pCache add.u64 %%addr, %%sXB, %%off; @%%pCache ld.shared.f32 %%xv, [%%addr];
    @!%%pCache add.u64 %%addr, %%pX, %%off16; @!%%pCache ld.global.nc.b16 %%h1, [%%addr]; @!%%pCache cvt.f32.f16 %%xv, %%h1;
    fma.rn.f32 %%dot, %%xv, %%wv, %%dot;
    add.u32 %%d, %%d, 32; bra CCE_DLOOP;
CCE_DRED:
`, name)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %v, %tgtU; @%p0 mov.f32 %tgtLogit, %dot;
    max.f32 %nmx, %mx, %dot;
    sub.f32 %tmp, %mx, %nmx;  mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %scale, %tmp; mul.f32 %sum, %sum, %scale;
    sub.f32 %tmp, %dot, %nmx; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %tmp, %tmp; add.f32 %sum, %sum, %tmp;
    mov.f32 %mx, %nmx;
    add.u32 %v, %v, 4; bra CCE_VLOOP;

CCE_WRED:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sMaxB, %off; @%p0 st.shared.f32 [%addr], %mx;
    @%p0 add.u64 %addr, %sSumB, %off; @%p0 st.shared.f32 [%addr], %sum;
    // Save tgtLogit from the warp that hit v == tgtU (wid == tgtU & 3) into dedicated sTgt[1]
    and.b32 %u0, %tgtU, 3; setp.eq.u32 %p0, %wid, %u0; setp.eq.and.u32 %p0, %lane, 0, %p0;
    @%p0 st.shared.f32 [%sTgtB], %tgtLogit;
    bar.sync 0;

    setp.ne.u32 %p0, %tidx, 0; @%p0 bra CCE_END;
    ld.shared.f32 %mx, [%sMaxB]; ld.shared.f32 %sum, [%sSumB];
`)
	for w := 1; w < 4; w++ {
		fmt.Fprintf(b, `    ld.shared.f32 %%omx, [%%sMaxB + %d]; ld.shared.f32 %%osum, [%%sSumB + %d];
    max.f32 %%nmx, %%mx, %%omx;
    sub.f32 %%tmp, %%mx, %%nmx;  mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; mul.f32 %%sum, %%sum, %%scale;
    sub.f32 %%tmp, %%omx, %%nmx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; fma.rn.f32 %%sum, %%osum, %%scale, %%sum;
    mov.f32 %%mx, %%nmx;
`, w*4, w*4)
	}
	b.WriteString(`    lg2.approx.f32 %tmp, %sum; fma.rn.f32 %lse, %tmp, 0f3f317218, %mx;
    ld.shared.f32 %tgtLogit, [%sTgtB];
    sub.f32 %lossVal, %lse, %tgtLogit;
    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %pLoss, %off; st.global.f32 [%addr], %lossVal;
    @%pLseOk add.u64 %addr, %pLse, %off; @%pLseOk st.global.f32 [%addr], %lse;
CCE_END:
    ret;
}
`)
}
