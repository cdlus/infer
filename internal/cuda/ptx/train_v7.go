package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// TRAINING ENGINE v7 — COMPRESSION & FAST-ENCODE/DECODE ARCHITECTURE KERNELS:
//   1. ReLU² (modded-nanogpt 2025/2026): 2-matrix FFN with >85% natural sparsity
//      (-33% FFN GEMMs, -50% FFN activation VRAM, zero exp()!)
//   2. QK-Norm (Qwen3 / modded-nanogpt): parameter-free per-head RMSNorm (HD=64)
//      (0 extra params, 0 extra Q/K VRAM, eliminates attention outliers for INT8!)
//   3. Value Residual Learning (ResFormer, Zhou et al. 2024/2025):
//      V_eff = (1 - lam) * V_l + lam * V_0, lam = 0.5*sigmoid(alpha) (0 extra V VRAM!)
//   4. Canon-A Causal Depthwise Conv1d k=4 (Allen-Zhu Physics of LMs Pt 4.1, 2025/2026):
//      y[t] = x[t] + sum_{j=0..3} w[j] * x[t-j] (~30% token savings, 4*D params!)
//   5. Gated Attention G1 (Qwen3-Next, NeurIPS 2025):
//      O_gated = SDPA(Q,K,V) * sigmoid(xNorm @ Wg + bg) (eliminates attention sinks!)
//   6. Hybrid Sliding-Window Attention (SWA) for FA2 Forward & Backward (HD=64):
//      p_win=0 -> full causal, p_win>0 -> attend to [q-W+1..q] (skips out-of-window tiles!)
// ============================================================================

// EmitTrainV7Kernels emits all v7 architectural kernels into b.
func EmitTrainV7Kernels(b *strings.Builder) {
	EmitTrainV7ReLUSqFwdF16IO(b, "train_relusq_fwd_f16io")
	EmitTrainV7ReLUSqBwdF16IO(b, "train_relusq_bwd_f16io")
	EmitTrainV7QKNormFwdF16IO(b, "train_qknorm_fwd_f16io")
	EmitTrainV7QKNormBwdF32(b, "train_qknorm_bwd_f32")
	EmitTrainV7VResFwdF16IO(b, "train_vres_fwd_f16io")
	EmitTrainV7VResBwdF32(b, "train_vres_bwd_f32")
	EmitTrainV7CanonConvFwdF16IO(b, "train_canon_conv_fwd_f16io")
	EmitTrainV7CanonConvBwdDXF16IO(b, "train_canon_conv_bwd_dx_f16io")
	EmitTrainV7CanonConvBwdDWF32(b, "train_canon_conv_bwd_dw_f32")
	EmitTrainV7AttnGateFwdF16IO(b, "train_attngate_fwd_f16io")
	EmitTrainV7AttnGateApplyF16IO(b, "train_attngate_apply_f16io")
	EmitTrainV7AttnGateBwdOF16IO(b, "train_attngate_bwd_o_f16io")
	EmitTrainV7AttnGateBwdDW(b, "train_attngate_bwd_dw")
	EmitTrainV7AttnGateBwdDX(b, "train_attngate_bwd_dx")
	EmitTrainV7FA2FwdHD64F16SWA(b, "train_fa2_fwd_hd64_f16_swa")
	EmitTrainV7FA2BwdHD64SWA(b, "train_fa2_bwd_hd64_swa")
}

// EmitTrainV7ReLUSqFwdF16IO computes out16[i] = max(0, x16[i])^2 (128-bit v4.b32 = 8 FP16s/thread).
// Grid: (ceil(ceil(N/8)/256), 1, 1), Block: (256, 1, 1).
func EmitTrainV7ReLUSqFwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .reg .u64 %%px, %%po, %%off, %%addr;
    .reg .u32 %%N, %%i8, %%end8, %%i;
    .reg .b32 %%r<4>;
    .reg .b16 %%h0, %%h1;
    .reg .f32 %%f0, %%f1;
    .reg .pred %%p0;

    ld.param.u64 %%px, [p_x]; ld.param.u64 %%po, [p_out]; ld.param.u32 %%N, [p_N];
    mov.u32 %%i, %%ctaid.x; shl.b32 %%i, %%i, 8; mov.u32 %%i8, %%tid.x; add.u32 %%i, %%i, %%i8;
    shl.b32 %%i8, %%i, 3;
    setp.ge.u32 %%p0, %%i8, %%N; @%%p0 bra RSQF_END;
    add.u32 %%end8, %%i8, 8; setp.gt.u32 %%p0, %%end8, %%N; @%%p0 bra RSQF_TAIL;

    mul.wide.u32 %%off, %%i8, 2;
    add.u64 %%addr, %%px, %%off; ld.global.nc.v4.b32 {%%r0, %%r1, %%r2, %%r3}, [%%addr];
`, name)
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, `    mov.b32 {%%h0, %%h1}, %%r%d;
    cvt.f32.f16 %%f0, %%h0; max.f32 %%f0, %%f0, 0f00000000; mul.f32 %%f0, %%f0, %%f0; cvt.rn.f16.f32 %%h0, %%f0;
    cvt.f32.f16 %%f1, %%h1; max.f32 %%f1, %%f1, 0f00000000; mul.f32 %%f1, %%f1, %%f1; cvt.rn.f16.f32 %%h1, %%f1;
    mov.b32 %%r%d, {%%h0, %%h1};
`, j, j)
	}
	b.WriteString(`    add.u64 %addr, %po, %off; st.global.v4.b32 [%addr], {%r0, %r1, %r2, %r3};
    ret;
RSQF_TAIL:
    mov.u32 %i, %i8;
RSQF_TL:
    setp.ge.u32 %p0, %i, %N; @%p0 bra RSQF_END;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %px, %off; ld.global.nc.b16 %h0, [%addr];
    cvt.f32.f16 %f0, %h0; max.f32 %f0, %f0, 0f00000000; mul.f32 %f0, %f0, %f0; cvt.rn.f16.f32 %h0, %f0;
    add.u64 %addr, %po, %off; st.global.b16 [%addr], %h0;
    add.u32 %i, %i, 1; bra RSQF_TL;
RSQF_END:
    ret;
}
`)
}

// EmitTrainV7ReLUSqBwdF16IO computes dX16[i] = (x16[i] > 0) ? (2 * x16[i] * dY16[i]) : 0.
// Grid: (ceil(ceil(N/8)/256), 1, 1), Block: (256, 1, 1).
func EmitTrainV7ReLUSqBwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dY,
    .param .u64 p_x,
    .param .u64 p_dX,
    .param .u32 p_N
) {
    .reg .u64 %%pdy, %%px, %%pdx, %%off, %%addr;
    .reg .u32 %%N, %%i8, %%end8, %%i;
    .reg .b32 %%y<4>, %%x<4>;
    .reg .b16 %%h0, %%h1, %%g0, %%g1;
    .reg .f32 %%f0, %%f1, %%d0, %%d1;
    .reg .pred %%p0;

    ld.param.u64 %%pdy, [p_dY]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pdx, [p_dX]; ld.param.u32 %%N, [p_N];
    mov.u32 %%i, %%ctaid.x; shl.b32 %%i, %%i, 8; mov.u32 %%i8, %%tid.x; add.u32 %%i, %%i, %%i8;
    shl.b32 %%i8, %%i, 3;
    setp.ge.u32 %%p0, %%i8, %%N; @%%p0 bra RSQB_END;
    add.u32 %%end8, %%i8, 8; setp.gt.u32 %%p0, %%end8, %%N; @%%p0 bra RSQB_TAIL;

    mul.wide.u32 %%off, %%i8, 2;
    add.u64 %%addr, %%pdy, %%off; ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%addr];
    add.u64 %%addr, %%px, %%off;  ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%addr];
`, name)
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, `    mov.b32 {%%h0, %%h1}, %%x%d; mov.b32 {%%g0, %%g1}, %%y%d;
    cvt.f32.f16 %%f0, %%h0; max.f32 %%f0, %%f0, 0f00000000; cvt.f32.f16 %%d0, %%g0; mul.f32 %%d0, %%d0, %%f0; add.f32 %%d0, %%d0, %%d0; cvt.rn.f16.f32 %%h0, %%d0;
    cvt.f32.f16 %%f1, %%h1; max.f32 %%f1, %%f1, 0f00000000; cvt.f32.f16 %%d1, %%g1; mul.f32 %%d1, %%d1, %%f1; add.f32 %%d1, %%d1, %%d1; cvt.rn.f16.f32 %%h1, %%d1;
    mov.b32 %%x%d, {%%h0, %%h1};
`, j, j, j)
	}
	b.WriteString(`    add.u64 %addr, %pdx, %off; st.global.v4.b32 [%addr], {%x0, %x1, %x2, %x3};
    ret;
RSQB_TAIL:
    mov.u32 %i, %i8;
RSQB_TL:
    setp.ge.u32 %p0, %i, %N; @%p0 bra RSQB_END;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %px, %off; ld.global.nc.b16 %h0, [%addr];
    add.u64 %addr, %pdy, %off; ld.global.nc.b16 %g0, [%addr];
    cvt.f32.f16 %f0, %h0; max.f32 %f0, %f0, 0f00000000; cvt.f32.f16 %d0, %g0; mul.f32 %d0, %d0, %f0; add.f32 %d0, %d0, %d0; cvt.rn.f16.f32 %h0, %d0;
    add.u64 %addr, %pdx, %off; st.global.b16 [%addr], %h0;
    add.u32 %i, %i, 1; bra RSQB_TL;
RSQB_END:
    ret;
}
`)
}

// EmitTrainV7QKNormFwdF16IO applies parameter-free per-head RMSNorm (HD=64) in-place on FP16 Q or K.
// 1 warp (32 lanes x 2 elems = 64) per head, 4 warps/CTA -> ZERO SMEM, ZERO bar.sync!
// Grid: (ceil(Htot/4), 1, 1), Block: (128, 1, 1).
func EmitTrainV7QKNormFwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x,       // [Htot, 64] f16 in-place
    .param .u64 p_invRms,  // [Htot] f32
    .param .u32 p_Htot,
    .param .f32 p_eps
) {
    .reg .u64 %%px, %%pinv, %%off, %%addr;
    .reg .u32 %%Htot, %%tidx, %%wid, %%lane, %%hIdx, %%u0;
    .reg .b32 %%pk;
    .reg .b16 %%h0, %%h1;
    .reg .f32 %%eps, %%f0, %%f1, %%ss, %%tmp, %%r;
    .reg .pred %%p0;

    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pinv, [p_invRms];
    ld.param.u32 %%Htot, [p_Htot]; ld.param.f32 %%eps, [p_eps];
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 2; add.u32 %%hIdx, %%u0, %%wid;
    setp.ge.u32 %%p0, %%hIdx, %%Htot; @%%p0 bra QKNF_END;

    shl.b32 %%u0, %%hIdx, 6; shl.b32 %%tidx, %%lane, 1; add.u32 %%u0, %%u0, %%tidx;
    mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%px, %%off;
    ld.global.b32 %%pk, [%%addr];
    mov.b32 {%%h0, %%h1}, %%pk;
    cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1;
    mul.f32 %%ss, %%f0, %%f0; fma.rn.f32 %%ss, %%f1, %%f1, %%ss;

    shfl.sync.bfly.b32 %%tmp, %%ss, 16, 31, 0xffffffff; add.f32 %%ss, %%ss, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%ss, 8,  31, 0xffffffff; add.f32 %%ss, %%ss, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%ss, 4,  31, 0xffffffff; add.f32 %%ss, %%ss, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%ss, 2,  31, 0xffffffff; add.f32 %%ss, %%ss, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%ss, 1,  31, 0xffffffff; add.f32 %%ss, %%ss, %%tmp;

    fma.rn.f32 %%ss, %%ss, 0f3c800000, %%eps; // ss * (1/64) + eps
    rsqrt.approx.f32 %%r, %%ss;

    setp.eq.u32 %%p0, %%lane, 0; @!%%p0 bra QKNF_ST;
    mul.wide.u32 %%off, %%hIdx, 4; add.u64 %%pinv, %%pinv, %%off;
    st.global.f32 [%%pinv], %%r;
QKNF_ST:
    mul.f32 %%f0, %%f0, %%r; mul.f32 %%f1, %%f1, %%r;
    cvt.rn.f16.f32 %%h0, %%f0; cvt.rn.f16.f32 %%h1, %%f1;
    mov.b32 %%pk, {%%h0, %%h1};
    st.global.b32 [%%addr], %%pk;
QKNF_END:
    ret;
}
`, name)
}

// EmitTrainV7QKNormBwdF32 computes in-place parameter-free RMSNorm backward on FP32 dQ/dK using post-norm FP16 y:
//   dX_i = r * (dY_i - y_i * (1/64) * sum_j(dY_j * y_j))
// Grid: (ceil(Htot/4), 1, 1), Block: (128, 1, 1).
func EmitTrainV7QKNormBwdF32(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dY,      // [Htot, 64] f32 in-place -> dX
    .param .u64 p_y,       // [Htot, 64] f16 post-norm
    .param .u64 p_invRms,  // [Htot] f32
    .param .u32 p_Htot
) {
    .reg .u64 %%pdy, %%py, %%pinv, %%off, %%addrDY, %%addrY;
    .reg .u32 %%Htot, %%tidx, %%wid, %%lane, %%hIdx, %%u0;
    .reg .b32 %%pk;
    .reg .b16 %%h0, %%h1;
    .reg .f32 %%dy0, %%dy1, %%y0, %%y1, %%dot, %%tmp, %%r, %%ndot;
    .reg .pred %%p0;

    ld.param.u64 %%pdy, [p_dY]; ld.param.u64 %%py, [p_y];
    ld.param.u64 %%pinv, [p_invRms]; ld.param.u32 %%Htot, [p_Htot];
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 2; add.u32 %%hIdx, %%u0, %%wid;
    setp.ge.u32 %%p0, %%hIdx, %%Htot; @%%p0 bra QKNB_END;

    shl.b32 %%u0, %%hIdx, 6; shl.b32 %%tidx, %%lane, 1; add.u32 %%u0, %%u0, %%tidx;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addrDY, %%pdy, %%off;
    ld.global.v2.f32 {%%dy0, %%dy1}, [%%addrDY];
    mul.wide.u32 %%off, %%u0, 2; add.u64 %%addrY, %%py, %%off;
    ld.global.nc.b32 %%pk, [%%addrY];
    mov.b32 {%%h0, %%h1}, %%pk;
    cvt.f32.f16 %%y0, %%h0; cvt.f32.f16 %%y1, %%h1;

    mul.f32 %%dot, %%dy0, %%y0; fma.rn.f32 %%dot, %%dy1, %%y1, %%dot;
    shfl.sync.bfly.b32 %%tmp, %%dot, 16, 31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot, 8,  31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot, 4,  31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot, 2,  31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot, 1,  31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;
    mul.f32 %%dot, %%dot, 0f3c800000; // /64
    neg.f32 %%ndot, %%dot;

    mul.wide.u32 %%off, %%hIdx, 4; add.u64 %%pinv, %%pinv, %%off;
    ld.global.nc.f32 %%r, [%%pinv];

    fma.rn.f32 %%dy0, %%y0, %%ndot, %%dy0; mul.f32 %%dy0, %%dy0, %%r;
    fma.rn.f32 %%dy1, %%y1, %%ndot, %%dy1; mul.f32 %%dy1, %%dy1, %%r;
    st.global.v2.f32 [%%addrDY], {%%dy0, %%dy1};
QKNB_END:
    ret;
}
`, name)
}

// EmitTrainV7VResFwdF16IO mixes Layer-0 V into Layer-l V in-place:
//   lam = 0.5 * sigmoid(alpha[h]) in (0, 0.5),  V_eff = (1 - lam) * V + lam * V0
// Grid: (ceil((M*kvDim/2)/256), 1, 1), Block: (256, 1, 1).
func EmitTrainV7VResFwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_v,      // [M, kvDim] f16 in-place
    .param .u64 p_v0,     // [M, kvDim] f16
    .param .u64 p_alpha,  // [nKV] f32
    .param .u32 p_M,
    .param .u32 p_nKV,
    .param .u32 p_hd
) {
    .reg .u64 %%pv, %%pv0, %%pa, %%off, %%addr;
    .reg .u32 %%M, %%nKV, %%hd, %%tot2, %%idx2, %%hd2, %%h, %%u0;
    .reg .b32 %%pkV, %%pk0;
    .reg .b16 %%h0, %%h1, %%z0, %%z1;
    .reg .f32 %%alp, %%lam, %%oml, %%v0, %%v1, %%r0, %%r1, %%tmp;
    .reg .pred %%p0;

    ld.param.u64 %%pv, [p_v]; ld.param.u64 %%pv0, [p_v0]; ld.param.u64 %%pa, [p_alpha];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%nKV, [p_nKV]; ld.param.u32 %%hd, [p_hd];
    shr.u32 %%hd2, %%hd, 1;
    mul.lo.u32 %%u0, %%M, %%nKV; mul.lo.u32 %%tot2, %%u0, %%hd2;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 8; mov.u32 %%idx2, %%tid.x; add.u32 %%idx2, %%idx2, %%u0;
    setp.ge.u32 %%p0, %%idx2, %%tot2; @%%p0 bra VRF_END;

    div.u32 %%u0, %%idx2, %%hd2; rem.u32 %%h, %%u0, %%nKV;
    mul.wide.u32 %%off, %%h, 4; add.u64 %%addr, %%pa, %%off; ld.global.nc.f32 %%alp, [%%addr];
    neg.f32 %%tmp, %%alp; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp;
    add.f32 %%tmp, %%tmp, 0f3f800000; div.approx.f32 %%lam, 0f3f000000, %%tmp; // 0.5 / (1 + exp(-alp))
    sub.f32 %%oml, 0f3f800000, %%lam;

    mul.wide.u32 %%off, %%idx2, 4;
    add.u64 %%addr, %%pv, %%off;  ld.global.b32 %%pkV, [%%addr];
    add.u64 %%pv0, %%pv0, %%off;  ld.global.nc.b32 %%pk0, [%%pv0];
    mov.b32 {%%h0, %%h1}, %%pkV; mov.b32 {%%z0, %%z1}, %%pk0;
    cvt.f32.f16 %%v0, %%h0; cvt.f32.f16 %%r0, %%z0; mul.f32 %%v0, %%v0, %%oml; fma.rn.f32 %%v0, %%r0, %%lam, %%v0;
    cvt.f32.f16 %%v1, %%h1; cvt.f32.f16 %%r1, %%z1; mul.f32 %%v1, %%v1, %%oml; fma.rn.f32 %%v1, %%r1, %%lam, %%v1;
    cvt.rn.f16.f32 %%h0, %%v0; cvt.rn.f16.f32 %%h1, %%v1;
    mov.b32 %%pkV, {%%h0, %%h1};
    st.global.b32 [%%addr], %%pkV;
VRF_END:
    ret;
}
`, name)
}

// EmitTrainV7VResBwdF32 computes exact backward for Value Residual Learning (0 extra V activation VRAM!):
//   dV_raw = (1 - lam) * dV_eff,  dV0 += lam * dV_eff,
//   dAlpha[h] += lam*(1 - 2*lam)/(1 - lam) * sum_{m,d} dV_eff * (V0 - V_eff)
// Grid: (min(128, ceil(M/4)), nKV, 1), Block: (256, 1, 1).
func EmitTrainV7VResBwdF32(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dV,     // [M, kvDim] f32 in-place -> dV_raw
    .param .u64 p_vEff,   // [M, kvDim] f16
    .param .u64 p_v0,     // [M, kvDim] f16
    .param .u64 p_alpha,  // [nKV] f32
    .param .u64 p_dV0,    // [M, kvDim] f32 (+=)
    .param .u64 p_dAlpha, // [nKV] f32 (+= atomic)
    .param .u32 p_M,
    .param .u32 p_nKV,
    .param .u32 p_hd
) {
    .shared .f32 sRed[8];
    .reg .u64 %%pdv, %%pve, %%pv0, %%pa, %%pdv0, %%pda, %%off, %%addr;
    .reg .u32 %%M, %%nKV, %%hd, %%kvDim, %%h, %%tidx, %%wid, %%lane, %%m, %%d, %%strideM, %%idx, %%u0;
    .reg .b16 %%h0, %%z0;
    .reg .f32 %%alp, %%lam, %%oml, %%dFac, %%dv, %%ve, %%v0, %%cur0, %%acc, %%tmp;
    .reg .pred %%p0;

    ld.param.u64 %%pdv, [p_dV]; ld.param.u64 %%pve, [p_vEff]; ld.param.u64 %%pv0, [p_v0];
    ld.param.u64 %%pa, [p_alpha]; ld.param.u64 %%pdv0, [p_dV0]; ld.param.u64 %%pda, [p_dAlpha];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%nKV, [p_nKV]; ld.param.u32 %%hd, [p_hd];

    mov.u32 %%h, %%ctaid.y;
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mul.lo.u32 %%kvDim, %%nKV, %%hd;

    mul.wide.u32 %%off, %%h, 4; add.u64 %%addr, %%pa, %%off; ld.global.nc.f32 %%alp, [%%addr];
    neg.f32 %%tmp, %%alp; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp;
    add.f32 %%tmp, %%tmp, 0f3f800000; div.approx.f32 %%lam, 0f3f000000, %%tmp; // lam in (0, 0.5)
    sub.f32 %%oml, 0f3f800000, %%lam;
    // dFac = lam * (1 - 2*lam) / (1 - lam)
    add.f32 %%tmp, %%lam, %%lam; sub.f32 %%tmp, 0f3f800000, %%tmp;
    mul.f32 %%tmp, %%lam, %%tmp; div.rn.f32 %%dFac, %%tmp, %%oml;

    // 256 threads = 4 rows of 64 (hd=64) per grid-stride step!
    shr.u32 %%u0, %%tidx, 6;     // 0..3 row offset
    and.b32 %%d, %%tidx, 63;     // 0..63 d offset
    mov.u32 %%m, %%ctaid.x; shl.b32 %%m, %%m, 2; add.u32 %%m, %%m, %%u0;
    mov.u32 %%strideM, %%nctaid.x; shl.b32 %%strideM, %%strideM, 2;
    mov.f32 %%acc, 0f00000000;

VRB_LOOP:
    setp.ge.u32 %%p0, %%m, %%M; @%%p0 bra VRB_RED;
    mad.lo.u32 %%idx, %%m, %%kvDim, %%d;
    mad.lo.u32 %%idx, %%h, %%hd, %%idx;

    mul.wide.u32 %%off, %%idx, 4;
    add.u64 %%addr, %%pdv, %%off; ld.global.f32 %%dv, [%%addr];
    mul.wide.u32 %%off, %%idx, 2;
    add.u64 %%addr, %%pve, %%off; ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%ve, %%h0;
    add.u64 %%addr, %%pv0, %%off; ld.global.nc.b16 %%z0, [%%addr]; cvt.f32.f16 %%v0, %%z0;

    sub.f32 %%tmp, %%v0, %%ve;
    fma.rn.f32 %%acc, %%dv, %%tmp, %%acc;

    mul.wide.u32 %%off, %%idx, 4;
    add.u64 %%addr, %%pdv0, %%off; ld.global.f32 %%cur0, [%%addr];
    fma.rn.f32 %%cur0, %%dv, %%lam, %%cur0;
    st.global.f32 [%%addr], %%cur0;

    mul.f32 %%dv, %%dv, %%oml;
    add.u64 %%addr, %%pdv, %%off; st.global.f32 [%%addr], %%dv;

    add.u32 %%m, %%m, %%strideM;
    bra VRB_LOOP;

VRB_RED:
    shfl.sync.bfly.b32 %%tmp, %%acc, 16, 31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 8,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 4,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 2,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 1,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    setp.eq.u32 %%p0, %%lane, 0; @!%%p0 bra VRB_SYNC;
    mov.u64 %%addr, sRed; mul.wide.u32 %%off, %%wid, 4; add.u64 %%addr, %%addr, %%off;
    st.shared.f32 [%%addr], %%acc;
VRB_SYNC:
    bar.sync 0;
    setp.ne.u32 %%p0, %%tidx, 0; @%%p0 bra VRB_END;
    mov.u64 %%addr, sRed;
    ld.shared.f32 %%acc, [%%addr];
    ld.shared.f32 %%tmp, [%%addr + 4];  add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 8];  add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 12]; add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 16]; add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 20]; add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 24]; add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 28]; add.f32 %%acc, %%acc, %%tmp;
    mul.f32 %%acc, %%acc, %%dFac;
    mul.wide.u32 %%off, %%h, 4; add.u64 %%addr, %%pda, %%off;
    red.global.add.f32 [%%addr], %%acc;
VRB_END:
    ret;
}
`, name)
}

// EmitTrainV7CanonConvFwdF16IO computes Allen-Zhu Canon-A residual causal depthwise Conv1d (k=4):
//   y[b, t, d] = x[b, t, d] + sum_{j=0..3} w[j, d] * x[b, t-j, d]
// Grid: (ceil(D/256), B*T, 1), Block: (256, 1, 1).
func EmitTrainV7CanonConvFwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x,   // [B, T, D] f16
    .param .u64 p_w,   // [4, D] f32
    .param .u64 p_y,   // [B, T, D] f16
    .param .u32 p_B,
    .param .u32 p_T,
    .param .u32 p_D
) {
    .reg .u64 %%px, %%pw, %%py, %%off, %%addr;
    .reg .u32 %%B, %%T, %%D, %%d, %%m, %%t, %%idx, %%u0;
    .reg .b16 %%h0;
    .reg .f32 %%x0, %%xj, %%w0, %%acc;
    .reg .pred %%p0;

    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pw, [p_w]; ld.param.u64 %%py, [p_y];
    ld.param.u32 %%B, [p_B]; ld.param.u32 %%T, [p_T]; ld.param.u32 %%D, [p_D];
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 8; mov.u32 %%d, %%tid.x; add.u32 %%d, %%d, %%u0;
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra CCF_END;
    mov.u32 %%m, %%ctaid.y;
    rem.u32 %%t, %%m, %%T;

    mad.lo.u32 %%idx, %%m, %%D, %%d;
    mul.wide.u32 %%off, %%idx, 2; add.u64 %%addr, %%px, %%off;
    ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%x0, %%h0;

    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%pw, %%off; ld.global.nc.f32 %%w0, [%%addr];
    fma.rn.f32 %%acc, %%w0, %%x0, %%x0;

    setp.lt.u32 %%p0, %%t, 1; @%%p0 bra CCF_ST;
    sub.u32 %%u0, %%idx, %%D; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%px, %%off;
    ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%xj, %%h0;
    add.u32 %%u0, %%D, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pw, %%off; ld.global.nc.f32 %%w0, [%%addr];
    fma.rn.f32 %%acc, %%w0, %%xj, %%acc;

    setp.lt.u32 %%p0, %%t, 2; @%%p0 bra CCF_ST;
    shl.b32 %%u0, %%D, 1; sub.u32 %%u0, %%idx, %%u0; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%px, %%off;
    ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%xj, %%h0;
    shl.b32 %%u0, %%D, 1; add.u32 %%u0, %%u0, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pw, %%off; ld.global.nc.f32 %%w0, [%%addr];
    fma.rn.f32 %%acc, %%w0, %%xj, %%acc;

    setp.lt.u32 %%p0, %%t, 3; @%%p0 bra CCF_ST;
    mul.lo.u32 %%u0, %%D, 3; sub.u32 %%u0, %%idx, %%u0; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%px, %%off;
    ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%xj, %%h0;
    mul.lo.u32 %%u0, %%D, 3; add.u32 %%u0, %%u0, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pw, %%off; ld.global.nc.f32 %%w0, [%%addr];
    fma.rn.f32 %%acc, %%w0, %%xj, %%acc;

CCF_ST:
    cvt.rn.f16.f32 %%h0, %%acc;
    mul.wide.u32 %%off, %%idx, 2; add.u64 %%addr, %%py, %%off; st.global.b16 [%%addr], %%h0;
CCF_END:
    ret;
}
`, name)
}

// EmitTrainV7CanonConvBwdDXF16IO computes Canon-A backward wrt x:
//   dX[b, t, d] = dY[b, t, d] + sum_{j=0..3, t+j < T} w[j, d] * dY[b, t+j, d]
// Grid: (ceil(D/256), B*T, 1), Block: (256, 1, 1).
func EmitTrainV7CanonConvBwdDXF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dY,  // [B, T, D] f16
    .param .u64 p_w,   // [4, D] f32
    .param .u64 p_dX,  // [B, T, D] f16
    .param .u32 p_B,
    .param .u32 p_T,
    .param .u32 p_D
) {
    .reg .u64 %%pdy, %%pw, %%pdx, %%off, %%addr;
    .reg .u32 %%B, %%T, %%D, %%d, %%m, %%t, %%idx, %%u0, %%remT;
    .reg .b16 %%h0;
    .reg .f32 %%y0, %%yj, %%w0, %%acc;
    .reg .pred %%p0;

    ld.param.u64 %%pdy, [p_dY]; ld.param.u64 %%pw, [p_w]; ld.param.u64 %%pdx, [p_dX];
    ld.param.u32 %%B, [p_B]; ld.param.u32 %%T, [p_T]; ld.param.u32 %%D, [p_D];
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 8; mov.u32 %%d, %%tid.x; add.u32 %%d, %%d, %%u0;
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra CCBX_END;
    mov.u32 %%m, %%ctaid.y;
    rem.u32 %%t, %%m, %%T;
    sub.u32 %%remT, %%T, %%t; // tokens remaining including t (1..T)

    mad.lo.u32 %%idx, %%m, %%D, %%d;
    mul.wide.u32 %%off, %%idx, 2; add.u64 %%addr, %%pdy, %%off;
    ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%y0, %%h0;

    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%pw, %%off; ld.global.nc.f32 %%w0, [%%addr];
    fma.rn.f32 %%acc, %%w0, %%y0, %%y0;

    setp.le.u32 %%p0, %%remT, 1; @%%p0 bra CCBX_ST;
    add.u32 %%u0, %%idx, %%D; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pdy, %%off;
    ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%yj, %%h0;
    add.u32 %%u0, %%D, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pw, %%off; ld.global.nc.f32 %%w0, [%%addr];
    fma.rn.f32 %%acc, %%w0, %%yj, %%acc;

    setp.le.u32 %%p0, %%remT, 2; @%%p0 bra CCBX_ST;
    shl.b32 %%u0, %%D, 1; add.u32 %%u0, %%idx, %%u0; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pdy, %%off;
    ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%yj, %%h0;
    shl.b32 %%u0, %%D, 1; add.u32 %%u0, %%u0, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pw, %%off; ld.global.nc.f32 %%w0, [%%addr];
    fma.rn.f32 %%acc, %%w0, %%yj, %%acc;

    setp.le.u32 %%p0, %%remT, 3; @%%p0 bra CCBX_ST;
    mul.lo.u32 %%u0, %%D, 3; add.u32 %%u0, %%idx, %%u0; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pdy, %%off;
    ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%yj, %%h0;
    mul.lo.u32 %%u0, %%D, 3; add.u32 %%u0, %%u0, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pw, %%off; ld.global.nc.f32 %%w0, [%%addr];
    fma.rn.f32 %%acc, %%w0, %%yj, %%acc;

CCBX_ST:
    cvt.rn.f16.f32 %%h0, %%acc;
    mul.wide.u32 %%off, %%idx, 2; add.u64 %%addr, %%pdx, %%off; st.global.b16 [%%addr], %%h0;
CCBX_END:
    ret;
}
`, name)
}

// EmitTrainV7CanonConvBwdDWF32 computes Canon-A backward wrt w[4, D] with register shift-line:
//   dW[j, d] += sum_{b, t>=j} dY[b, t, d] * x[b, t-j, d]
// Grid: (ceil(D/256), B, 1), Block: (256, 1, 1).
func EmitTrainV7CanonConvBwdDWF32(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dY,  // [B, T, D] f16
    .param .u64 p_x,   // [B, T, D] f16
    .param .u64 p_dW,  // [4, D] f32 (+= atomic)
    .param .u32 p_B,
    .param .u32 p_T,
    .param .u32 p_D
) {
    .reg .u64 %%pdy, %%px, %%pdw, %%off, %%addr, %%stepB;
    .reg .u32 %%B, %%T, %%D, %%d, %%bIdx, %%t, %%idx, %%u0;
    .reg .b16 %%h0, %%h1;
    .reg .f32 %%dy, %%x0, %%x1, %%x2, %%x3, %%a0, %%a1, %%a2, %%a3;
    .reg .pred %%p0;

    ld.param.u64 %%pdy, [p_dY]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pdw, [p_dW];
    ld.param.u32 %%B, [p_B]; ld.param.u32 %%T, [p_T]; ld.param.u32 %%D, [p_D];
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 8; mov.u32 %%d, %%tid.x; add.u32 %%d, %%d, %%u0;
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra CCBW_END;
    mov.u32 %%bIdx, %%ctaid.y;

    mul.lo.u32 %%u0, %%bIdx, %%T; mad.lo.u32 %%idx, %%u0, %%D, %%d;
    mul.wide.u32 %%off, %%idx, 2;
    add.u64 %%pdy, %%pdy, %%off;
    add.u64 %%px, %%px, %%off;
    mul.wide.u32 %%stepB, %%D, 2;

    mov.f32 %%x1, 0f00000000; mov.f32 %%x2, 0f00000000; mov.f32 %%x3, 0f00000000;
    mov.f32 %%a0, 0f00000000; mov.f32 %%a1, 0f00000000; mov.f32 %%a2, 0f00000000; mov.f32 %%a3, 0f00000000;
    mov.u32 %%t, 0;
CCBW_LOOP:
    setp.ge.u32 %%p0, %%t, %%T; @%%p0 bra CCBW_ST;
    ld.global.nc.b16 %%h0, [%%pdy]; cvt.f32.f16 %%dy, %%h0;
    ld.global.nc.b16 %%h1, [%%px];  cvt.f32.f16 %%x0, %%h1;
    fma.rn.f32 %%a0, %%dy, %%x0, %%a0;
    fma.rn.f32 %%a1, %%dy, %%x1, %%a1;
    fma.rn.f32 %%a2, %%dy, %%x2, %%a2;
    fma.rn.f32 %%a3, %%dy, %%x3, %%a3;
    mov.f32 %%x3, %%x2; mov.f32 %%x2, %%x1; mov.f32 %%x1, %%x0;
    add.u64 %%pdy, %%pdy, %%stepB;
    add.u64 %%px, %%px, %%stepB;
    add.u32 %%t, %%t, 1;
    bra CCBW_LOOP;

CCBW_ST:
    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%pdw, %%off; red.global.add.f32 [%%addr], %%a0;
    add.u32 %%u0, %%D, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pdw, %%off; red.global.add.f32 [%%addr], %%a1;
    shl.b32 %%u0, %%D, 1; add.u32 %%u0, %%u0, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pdw, %%off; red.global.add.f32 [%%addr], %%a2;
    mul.lo.u32 %%u0, %%D, 3; add.u32 %%u0, %%u0, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pdw, %%off; red.global.add.f32 [%%addr], %%a3;
CCBW_END:
    ret;
}
`, name)
}

// EmitTrainV7AttnGateFwdF16IO computes Qwen3-Next G1 per-head sigmoid gate AND applies it to SDPA output:
//   g[m, h] = sigmoid(bg[h] + dot(xNorm[m, :], wg[h, :])),   attnOut[m, h, d] = attnIn[m, h, d] * g[m, h]
// 1 warp per (m, h), 4 warps/CTA (HD=64). Grid: (ceil(M*nH/4), 1, 1), Block: (128, 1, 1).
func EmitTrainV7AttnGateFwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_xNorm,   // [M, D] f16
    .param .u64 p_wg,      // [nH, D] f32
    .param .u64 p_bg,      // [nH] f32
    .param .u64 p_attnIn,  // [M, nH, 64] f16 (raw O)
    .param .u64 p_attnOut, // [M, nH, 64] f16 (gated O)
    .param .u64 p_gate,    // [M, nH] f32
    .param .u32 p_M,
    .param .u32 p_D,
    .param .u32 p_nH
) {
    .reg .u64 %%px, %%pwg, %%pbg, %%pai, %%pao, %%pg, %%off, %%addr, %%xRow, %%wRow;
    .reg .u32 %%M, %%D, %%nH, %%tot, %%tidx, %%wid, %%lane, %%mh, %%m, %%h, %%d, %%u0;
    .reg .b32 %%pk;
    .reg .b16 %%h0, %%h1;
    .reg .f32 %%acc, %%xv, %%wv, %%tmp, %%bg, %%g, %%f0, %%f1;
    .reg .pred %%p0;

    ld.param.u64 %%px, [p_xNorm]; ld.param.u64 %%pwg, [p_wg]; ld.param.u64 %%pbg, [p_bg];
    ld.param.u64 %%pai, [p_attnIn]; ld.param.u64 %%pao, [p_attnOut]; ld.param.u64 %%pg, [p_gate];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D]; ld.param.u32 %%nH, [p_nH];

    mul.lo.u32 %%tot, %%M, %%nH;
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 2; add.u32 %%mh, %%u0, %%wid;
    setp.ge.u32 %%p0, %%mh, %%tot; @%%p0 bra AGF_END;

    div.u32 %%m, %%mh, %%nH; rem.u32 %%h, %%mh, %%nH;
    mul.lo.u32 %%u0, %%m, %%D; mul.wide.u32 %%off, %%u0, 2; add.u64 %%xRow, %%px, %%off;
    mul.lo.u32 %%u0, %%h, %%D; mul.wide.u32 %%off, %%u0, 4; add.u64 %%wRow, %%pwg, %%off;

    mov.f32 %%acc, 0f00000000;
    mov.u32 %%d, %%lane;
AGF_DOT:
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra AGF_RED;
    mul.wide.u32 %%off, %%d, 2; add.u64 %%addr, %%xRow, %%off; ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%xv, %%h0;
    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%wRow, %%off; ld.global.nc.f32 %%wv, [%%addr];
    fma.rn.f32 %%acc, %%xv, %%wv, %%acc;
    add.u32 %%d, %%d, 32; bra AGF_DOT;

AGF_RED:
    shfl.sync.bfly.b32 %%tmp, %%acc, 16, 31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 8,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 4,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 2,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 1,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;

    mul.wide.u32 %%off, %%h, 4; add.u64 %%addr, %%pbg, %%off; ld.global.nc.f32 %%bg, [%%addr];
    add.f32 %%acc, %%acc, %%bg;
    neg.f32 %%tmp, %%acc; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp;
    add.f32 %%tmp, %%tmp, 0f3f800000; div.approx.f32 %%g, 0f3f800000, %%tmp;

    setp.eq.u32 %%p0, %%lane, 0; @!%%p0 bra AGF_SCALE;
    mul.wide.u32 %%off, %%mh, 4; add.u64 %%addr, %%pg, %%off; st.global.f32 [%%addr], %%g;
AGF_SCALE:
    shl.b32 %%u0, %%mh, 6; shl.b32 %%d, %%lane, 1; add.u32 %%u0, %%u0, %%d;
    mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pai, %%off; ld.global.nc.b32 %%pk, [%%addr];
    mov.b32 {%%h0, %%h1}, %%pk;
    cvt.f32.f16 %%f0, %%h0; mul.f32 %%f0, %%f0, %%g; cvt.rn.f16.f32 %%h0, %%f0;
    cvt.f32.f16 %%f1, %%h1; mul.f32 %%f1, %%f1, %%g; cvt.rn.f16.f32 %%h1, %%f1;
    mov.b32 %%pk, {%%h0, %%h1};
    add.u64 %%addr, %%pao, %%off; st.global.b32 [%%addr], %%pk;
AGF_END:
    ret;
}
`, name)
}

// EmitTrainV7AttnGateApplyF16IO recomputes dst16[m,h,d] = src16[m,h,d] * gate[m,h] (HD=64).
// Grid: (ceil(M*nH/4), 1, 1), Block: (128, 1, 1).
func EmitTrainV7AttnGateApplyF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_src,   // [M, nH, 64] f16
    .param .u64 p_gate,  // [M, nH] f32
    .param .u64 p_dst,   // [M, nH, 64] f16
    .param .u32 p_totMH
) {
    .reg .u64 %%ps, %%pg, %%pd, %%off, %%addr;
    .reg .u32 %%tot, %%tidx, %%wid, %%lane, %%mh, %%u0, %%d;
    .reg .b32 %%pk;
    .reg .b16 %%h0, %%h1;
    .reg .f32 %%g, %%f0, %%f1;
    .reg .pred %%p0;

    ld.param.u64 %%ps, [p_src]; ld.param.u64 %%pg, [p_gate]; ld.param.u64 %%pd, [p_dst]; ld.param.u32 %%tot, [p_totMH];
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 2; add.u32 %%mh, %%u0, %%wid;
    setp.ge.u32 %%p0, %%mh, %%tot; @%%p0 bra AGA_END;

    mul.wide.u32 %%off, %%mh, 4; add.u64 %%addr, %%pg, %%off; ld.global.nc.f32 %%g, [%%addr];
    shl.b32 %%u0, %%mh, 6; shl.b32 %%d, %%lane, 1; add.u32 %%u0, %%u0, %%d;
    mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%ps, %%off; ld.global.nc.b32 %%pk, [%%addr];
    mov.b32 {%%h0, %%h1}, %%pk;
    cvt.f32.f16 %%f0, %%h0; mul.f32 %%f0, %%f0, %%g; cvt.rn.f16.f32 %%h0, %%f0;
    cvt.f32.f16 %%f1, %%h1; mul.f32 %%f1, %%f1, %%g; cvt.rn.f16.f32 %%h1, %%f1;
    mov.b32 %%pk, {%%h0, %%h1};
    add.u64 %%addr, %%pd, %%off; st.global.b32 [%%addr], %%pk;
AGA_END:
    ret;
}
`, name)
}

// EmitTrainV7AttnGateBwdOF16IO computes backward through O_gated = O_raw * g:
//   dZ[m,h] = g*(1-g)*sum_d(dO_gated * O_raw),   dO_gated[m,h,d] *= g (-> dO_raw in-place!)
// Grid: (ceil(M*nH/4), 1, 1), Block: (128, 1, 1).
func EmitTrainV7AttnGateBwdOF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dO,    // [M, nH, 64] f16 in-place (dO_gated -> dO_raw)
    .param .u64 p_ORaw,  // [M, nH, 64] f16
    .param .u64 p_gate,  // [M, nH] f32
    .param .u64 p_dZ,    // [M, nH] f32
    .param .u32 p_totMH
) {
    .reg .u64 %%pdo, %%po, %%pg, %%pdz, %%off, %%addrDO, %%addrO;
    .reg .u32 %%tot, %%tidx, %%wid, %%lane, %%mh, %%u0, %%d;
    .reg .b32 %%pkD, %%pkO;
    .reg .b16 %%h0, %%h1, %%o0, %%o1;
    .reg .f32 %%g, %%d0, %%d1, %%r0, %%r1, %%dot, %%tmp, %%dz;
    .reg .pred %%p0;

    ld.param.u64 %%pdo, [p_dO]; ld.param.u64 %%po, [p_ORaw];
    ld.param.u64 %%pg, [p_gate]; ld.param.u64 %%pdz, [p_dZ]; ld.param.u32 %%tot, [p_totMH];
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 2; add.u32 %%mh, %%u0, %%wid;
    setp.ge.u32 %%p0, %%mh, %%tot; @%%p0 bra AGBO_END;

    mul.wide.u32 %%off, %%mh, 4; add.u64 %%addrO, %%pg, %%off; ld.global.nc.f32 %%g, [%%addrO];
    shl.b32 %%u0, %%mh, 6; shl.b32 %%d, %%lane, 1; add.u32 %%u0, %%u0, %%d;
    mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addrDO, %%pdo, %%off; ld.global.b32 %%pkD, [%%addrDO];
    add.u64 %%addrO, %%po, %%off;   ld.global.nc.b32 %%pkO, [%%addrO];
    mov.b32 {%%h0, %%h1}, %%pkD; mov.b32 {%%o0, %%o1}, %%pkO;
    cvt.f32.f16 %%d0, %%h0; cvt.f32.f16 %%d1, %%h1;
    cvt.f32.f16 %%r0, %%o0; cvt.f32.f16 %%r1, %%o1;

    mul.f32 %%dot, %%d0, %%r0; fma.rn.f32 %%dot, %%d1, %%r1, %%dot;
    shfl.sync.bfly.b32 %%tmp, %%dot, 16, 31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot, 8,  31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot, 4,  31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot, 2,  31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot, 1,  31, 0xffffffff; add.f32 %%dot, %%dot, %%tmp;

    setp.eq.u32 %%p0, %%lane, 0; @!%%p0 bra AGBO_ST;
    sub.f32 %%tmp, 0f3f800000, %%g; mul.f32 %%dz, %%g, %%tmp; mul.f32 %%dz, %%dz, %%dot;
    mul.wide.u32 %%off, %%mh, 4; add.u64 %%addrO, %%pdz, %%off; st.global.f32 [%%addrO], %%dz;
AGBO_ST:
    mul.f32 %%d0, %%d0, %%g; mul.f32 %%d1, %%d1, %%g;
    cvt.rn.f16.f32 %%h0, %%d0; cvt.rn.f16.f32 %%h1, %%d1;
    mov.b32 %%pkD, {%%h0, %%h1};
    st.global.b32 [%%addrDO], %%pkD;
AGBO_END:
    ret;
}
`, name)
}

// EmitTrainV7AttnGateBwdDW accumulates dWg[h, d] += sum_m dZ[m,h]*xNorm[m,d] and dBg[h] += sum_m dZ[m,h].
// Grid: (ceil(D/256), nH, 1), Block: (256, 1, 1) — ZERO atomics!
func EmitTrainV7AttnGateBwdDW(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dZ,     // [M, nH] f32
    .param .u64 p_xNorm,  // [M, D] f16
    .param .u64 p_dWg,    // [nH, D] f32 (+=)
    .param .u64 p_dBg,    // [nH] f32 (+=)
    .param .u32 p_M,
    .param .u32 p_D,
    .param .u32 p_nH
) {
    .reg .u64 %%pdz, %%px, %%pdw, %%pdb, %%off, %%addr, %%stepZ, %%stepX;
    .reg .u32 %%M, %%D, %%nH, %%d, %%h, %%m, %%u0;
    .reg .b16 %%h0;
    .reg .f32 %%accW, %%accB, %%dz, %%xv, %%cur;
    .reg .pred %%p0;

    ld.param.u64 %%pdz, [p_dZ]; ld.param.u64 %%px, [p_xNorm];
    ld.param.u64 %%pdw, [p_dWg]; ld.param.u64 %%pdb, [p_dBg];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D]; ld.param.u32 %%nH, [p_nH];

    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 8; mov.u32 %%d, %%tid.x; add.u32 %%d, %%d, %%u0;
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra AGBW_END;
    mov.u32 %%h, %%ctaid.y;

    mul.wide.u32 %%off, %%h, 4; add.u64 %%pdz, %%pdz, %%off;
    mul.wide.u32 %%off, %%d, 2; add.u64 %%px, %%px, %%off;
    mul.wide.u32 %%stepZ, %%nH, 4;
    mul.wide.u32 %%stepX, %%D, 2;

    mov.f32 %%accW, 0f00000000; mov.f32 %%accB, 0f00000000;
    mov.u32 %%m, 0;
AGBW_LOOP:
    setp.ge.u32 %%p0, %%m, %%M; @%%p0 bra AGBW_ST;
    ld.global.nc.f32 %%dz, [%%pdz];
    ld.global.nc.b16 %%h0, [%%px]; cvt.f32.f16 %%xv, %%h0;
    fma.rn.f32 %%accW, %%dz, %%xv, %%accW;
    add.f32 %%accB, %%accB, %%dz;
    add.u64 %%pdz, %%pdz, %%stepZ;
    add.u64 %%px, %%px, %%stepX;
    add.u32 %%m, %%m, 1;
    bra AGBW_LOOP;

AGBW_ST:
    mad.lo.u32 %%u0, %%h, %%D, %%d; mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%addr, %%pdw, %%off; ld.global.f32 %%cur, [%%addr]; add.f32 %%cur, %%cur, %%accW; st.global.f32 [%%addr], %%cur;
    setp.ne.u32 %%p0, %%d, 0; @%%p0 bra AGBW_END;
    mul.wide.u32 %%off, %%h, 4; add.u64 %%addr, %%pdb, %%off; ld.global.f32 %%cur, [%%addr]; add.f32 %%cur, %%cur, %%accB; st.global.f32 [%%addr], %%cur;
AGBW_END:
    ret;
}
`, name)
}

// EmitTrainV7AttnGateBwdDX accumulates dXNorm[m, d] += sum_h dZ[m, h] * wg[h, d] into FP16 dXNorm.
// Grid: (ceil(D/256), M, 1), Block: (256, 1, 1).
func EmitTrainV7AttnGateBwdDX(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dZ,     // [M, nH] f32
    .param .u64 p_wg,     // [nH, D] f32
    .param .u64 p_dXNorm, // [M, D] f16 (+=)
    .param .u32 p_M,
    .param .u32 p_D,
    .param .u32 p_nH
) {
    .reg .u64 %%pdz, %%pwg, %%pdx, %%off, %%addr, %%stepW;
    .reg .u32 %%M, %%D, %%nH, %%d, %%m, %%h, %%u0;
    .reg .b16 %%h0;
    .reg .f32 %%acc, %%dz, %%wv, %%cur;
    .reg .pred %%p0;

    ld.param.u64 %%pdz, [p_dZ]; ld.param.u64 %%pwg, [p_wg]; ld.param.u64 %%pdx, [p_dXNorm];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D]; ld.param.u32 %%nH, [p_nH];

    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 8; mov.u32 %%d, %%tid.x; add.u32 %%d, %%d, %%u0;
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra AGBX_END;
    mov.u32 %%m, %%ctaid.y;

    mul.lo.u32 %%u0, %%m, %%nH; mul.wide.u32 %%off, %%u0, 4; add.u64 %%pdz, %%pdz, %%off;
    mul.wide.u32 %%off, %%d, 4; add.u64 %%pwg, %%pwg, %%off;
    mul.wide.u32 %%stepW, %%D, 4;

    mov.f32 %%acc, 0f00000000;
    mov.u32 %%h, 0;
AGBX_LOOP:
    setp.ge.u32 %%p0, %%h, %%nH; @%%p0 bra AGBX_ST;
    ld.global.nc.f32 %%dz, [%%pdz];
    ld.global.nc.f32 %%wv, [%%pwg];
    fma.rn.f32 %%acc, %%dz, %%wv, %%acc;
    add.u64 %%pdz, %%pdz, 4;
    add.u64 %%pwg, %%pwg, %%stepW;
    add.u32 %%h, %%h, 1;
    bra AGBX_LOOP;

AGBX_ST:
    mad.lo.u32 %%u0, %%m, %%D, %%d; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pdx, %%off; ld.global.b16 %%h0, [%%addr]; cvt.f32.f16 %%cur, %%h0;
    add.f32 %%cur, %%cur, %%acc; cvt.rn.f16.f32 %%h0, %%cur;
    st.global.b16 [%%addr], %%h0;
AGBX_END:
    ret;
}
`, name)
}

// EmitTrainV7FA2FwdHD64F16SWA emits our TC FlashAttention-2 Forward (FP16 out) with exact Sliding-Window
// support: p_win=0 -> full causal, p_win>0 -> attend only to keys k in [q - p_win + 1 .. q], skipping all
// earlier KV tiles for O(T*W) compute!
func EmitTrainV7FA2FwdHD64F16SWA(b *strings.Builder, name string) {
	var tmp strings.Builder
	EmitTrainLab3FA2FwdHD64F16(&tmp, name)
	s := tmp.String()

	repl := func(old, nw string) {
		if !strings.Contains(s, old) {
			panic("EmitTrainV7FA2FwdHD64F16SWA: pattern not found: " + old)
		}
		s = strings.Replace(s, old, nw, 1)
	}
	repl("    .param .f32 p_scale\n)", "    .param .f32 p_scale,\n    .param .u32 p_win\n)")
	repl("    .reg .pred %p0, %p1, %pQ0, %pQ1;", "    .reg .u32 %win;\n    .reg .pred %p0, %p1, %pQ0, %pQ1, %pW;")
	repl("    ld.param.f32 %scale, [p_scale];", "    ld.param.f32 %scale, [p_scale];\n    ld.param.u32 %win, [p_win];\n    setp.eq.u32 %pW, %win, 0;\n    @%pW mov.u32 %win, 0x3fffffff;")
	repl("    mov.u32 %kBase, 0;",
		"    mov.u32 %kBase, 0;\n    setp.gt.u32 %pW, %qBlk, %win;\n    @%pW sub.u32 %u0, %qBlk, %win;\n    @%pW and.b32 %kBase, %u0, 0xffffffe0;")

	// Replace every per-element causal mask with causal + sliding-window mask!
	for n := 0; n < 4; n++ {
		for e := 0; e < 2; e++ {
			s0 := n*4 + e
			s1 := n*4 + 2 + e
			old0 := fmt.Sprintf("    setp.gt.u32 %%p0, %%gK, %%qRow0; @%%p0 mov.f32 %%s%d, 0fff800000;", s0)
			new0 := fmt.Sprintf("    setp.gt.u32 %%p0, %%gK, %%qRow0; add.u32 %%u1, %%gK, %%win; setp.ge.u32 %%pW, %%qRow0, %%u1; or.pred %%p0, %%p0, %%pW; @%%p0 mov.f32 %%s%d, 0fff800000;", s0)
			old1 := fmt.Sprintf("    setp.gt.u32 %%p1, %%gK, %%qRow1; @%%p1 mov.f32 %%s%d, 0fff800000;", s1)
			new1 := fmt.Sprintf("    setp.gt.u32 %%p1, %%gK, %%qRow1; add.u32 %%u1, %%gK, %%win; setp.ge.u32 %%pW, %%qRow1, %%u1; or.pred %%p1, %%p1, %%pW; @%%p1 mov.f32 %%s%d, 0fff800000;", s1)
			repl(old0, new0)
			repl(old1, new1)
		}
	}
	b.WriteString(s)
}

// EmitTrainV7FA2BwdHD64SWA emits our single-load ldmatrix.x4 FA2 Backward with exact Sliding-Window
// support: p_win=0 -> full causal, p_win>0 -> stops Q-tile loop at min(T, kBlk+63+p_win) for O(T*W) compute!
func EmitTrainV7FA2BwdHD64SWA(b *strings.Builder, name string) {
	var tmp strings.Builder
	EmitTrainLab4FA2BwdHD64V4(&tmp, name)
	s := tmp.String()

	repl := func(old, nw string) {
		if !strings.Contains(s, old) {
			panic("EmitTrainV7FA2BwdHD64SWA: pattern not found: " + old)
		}
		s = strings.Replace(s, old, nw, 1)
	}
	repl("    .param .f32 p_scale\n)", "    .param .f32 p_scale,\n    .param .u32 p_win\n)")
	repl("    .reg .pred %p0, %p1, %pK0, %pK1, %pQ0, %pQ1;", "    .reg .u32 %win, %qMax;\n    .reg .pred %p0, %p1, %pK0, %pK1, %pQ0, %pQ1, %pW;")
	repl("    ld.param.f32 %scale, [p_scale];",
		"    ld.param.f32 %scale, [p_scale];\n    ld.param.u32 %win, [p_win];\n    setp.eq.u32 %pW, %win, 0;\n    @%pW mov.u32 %win, 0x3fffffff;")
	repl("    mov.u32 %qBase, %kBlk;\nT4FB_QLOOP:\n    setp.ge.u32 %p0, %qBase, %T; @%p0 bra T4FB_HNEXT;",
		"    add.u32 %u0, %kBlk, 63; add.u32 %u0, %u0, %win; min.u32 %qMax, %T, %u0;\n    setp.eq.u32 %pW, %win, 0x3fffffff; @%pW mov.u32 %qMax, %T;\n    mov.u32 %qBase, %kBlk;\nT4FB_QLOOP:\n    setp.ge.u32 %p0, %qBase, %qMax; @%p0 bra T4FB_HNEXT;")

	for n := 0; n < 4; n++ {
		for e := 0; e < 2; e++ {
			t0, t1 := n*4+e, n*4+2+e
			old0 := fmt.Sprintf("    setp.le.u32 %%p0, %%kRow0, %%gPos; setp.lt.u32 %%p1, %%gPos, %%T; and.pred %%p0, %%p0, %%p1; @!%%p0 mov.f32 %%t%d, 0f00000000;", t0)
			new0 := fmt.Sprintf("    setp.le.u32 %%p0, %%kRow0, %%gPos; setp.lt.u32 %%p1, %%gPos, %%T; and.pred %%p0, %%p0, %%p1; add.u32 %%u1, %%kRow0, %%win; setp.lt.u32 %%pW, %%gPos, %%u1; and.pred %%p0, %%p0, %%pW; @!%%p0 mov.f32 %%t%d, 0f00000000;", t0)
			old1 := fmt.Sprintf("    setp.le.u32 %%p0, %%kRow1, %%gPos; and.pred %%p0, %%p0, %%p1; @!%%p0 mov.f32 %%t%d, 0f00000000;", t1)
			new1 := fmt.Sprintf("    setp.le.u32 %%p0, %%kRow1, %%gPos; and.pred %%p0, %%p0, %%p1; add.u32 %%u1, %%kRow1, %%win; setp.lt.u32 %%pW, %%gPos, %%u1; and.pred %%p0, %%p0, %%pW; @!%%p0 mov.f32 %%t%d, 0f00000000;", t1)
			repl(old0, new0)
			repl(old1, new1)
		}
	}
	b.WriteString(s)
}
