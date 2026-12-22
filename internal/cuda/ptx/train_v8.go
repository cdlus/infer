package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// TRAINING ENGINE v8 — NEXT-GEN COMPRESSION & ULTRA-FAST DECODE KERNELS:
//   1. x0 Embedding Residual Lambdas (modded-nanogpt 2026):
//      x_mix = lam0 * x + lam1 * x0,  lam0 = 0.5 + sigmoid(a0) in (0.5, 1.5),
//      lam1 = tanh(a1) in (-1, 1) -> ZERO extra per-layer VRAM, exact bwd!
//   2. U-Net Cross-Layer Skip Connections (modded-nanogpt 2026):
//      x_in += gamma * x_skip  (symmetric encoder -> decoder bridge!)
//   3. Compact Deterministic Bigram Hash Embeddings (Zero-FLOP Lookup!):
//      h = ((tok[t-1] * 0x9e3779b1) ^ (tok[t] * 0x85ebca6b)) & (nBuckets - 1)
//      x0[m, 0..biDim-1] += biEmb[h, 0..biDim-1]
//   4. Canon-C (pre-MLP) & Cross-Layer KV Sharing (CLA) reuse existing zero-spill kernels!
// ============================================================================

func EmitTrainV8Kernels(b *strings.Builder) {
	EmitTrainV8X0MixFwdF16IO(b, "train_x0mix_fwd_f16io")
	EmitTrainV8X0MixBwdF16IO(b, "train_x0mix_bwd_f16io")
	EmitTrainV8UNetSkipFwdF16IO(b, "train_unet_skip_fwd_f16io")
	EmitTrainV8UNetSkipBwdF16IO(b, "train_unet_skip_bwd_f16io")
	EmitTrainV8AddF32ToF16(b, "train_add_f32_to_f16")
	EmitTrainV8BigramHashFwdF16(b, "train_bigram_hash_fwd_f16")
	EmitTrainV8BigramHashBwdF16(b, "train_bigram_hash_bwd_f16")
}

// EmitTrainV8X0MixFwdF16IO computes x[i] = lam0*x[i] + lam1*x0[i] in-place (2 f16s/thread).
// Grid: (ceil((N/2)/256), 1, 1), Block: (256, 1, 1).
func EmitTrainV8X0MixFwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x,      // [N] f16 in-place
    .param .u64 p_x0,     // [N] f16
    .param .u64 p_alpha,  // [2] f32 {a0, a1}
    .param .u32 p_N
) {
    .reg .u64 %%px, %%px0, %%pa, %%off, %%addr;
    .reg .u32 %%N, %%tot2, %%i2, %%u0;
    .reg .b32 %%pkX, %%pk0;
    .reg .b16 %%h0, %%h1, %%z0, %%z1;
    .reg .f32 %%a0, %%a1, %%s0, %%lam0, %%lam1, %%e2, %%f0, %%f1, %%r0, %%r1, %%tmp;
    .reg .pred %%p0;

    ld.param.u64 %%px, [p_x]; ld.param.u64 %%px0, [p_x0]; ld.param.u64 %%pa, [p_alpha]; ld.param.u32 %%N, [p_N];
    shr.u32 %%tot2, %%N, 1;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 8; mov.u32 %%i2, %%tid.x; add.u32 %%i2, %%i2, %%u0;
    setp.ge.u32 %%p0, %%i2, %%tot2; @%%p0 bra X0F_END;

    ld.global.nc.f32 %%a0, [%%pa];
    ld.global.nc.f32 %%a1, [%%pa + 4];
    // lam0 = 0.5 + sigmoid(a0) in (0.5, 1.5)
    neg.f32 %%tmp, %%a0; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp;
    add.f32 %%tmp, %%tmp, 0f3f800000; div.approx.f32 %%s0, 0f3f800000, %%tmp;
    add.f32 %%lam0, %%s0, 0f3f000000;
    // lam1 = tanh(a1) = 2*sigmoid(2*a1) - 1 in (-1, 1)
    mul.f32 %%tmp, %%a1, 0fc0000000; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%e2, %%tmp;
    add.f32 %%e2, %%e2, 0f3f800000; div.approx.f32 %%lam1, 0f40000000, %%e2; sub.f32 %%lam1, %%lam1, 0f3f800000;

    mul.wide.u32 %%off, %%i2, 4;
    add.u64 %%addr, %%px, %%off;  ld.global.b32 %%pkX, [%%addr];
    add.u64 %%px0, %%px0, %%off;  ld.global.nc.b32 %%pk0, [%%px0];
    mov.b32 {%%h0, %%h1}, %%pkX; mov.b32 {%%z0, %%z1}, %%pk0;
    cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%r0, %%z0; mul.f32 %%f0, %%f0, %%lam0; fma.rn.f32 %%f0, %%r0, %%lam1, %%f0;
    cvt.f32.f16 %%f1, %%h1; cvt.f32.f16 %%r1, %%z1; mul.f32 %%f1, %%f1, %%lam0; fma.rn.f32 %%f1, %%r1, %%lam1, %%f1;
    cvt.rn.f16.f32 %%h0, %%f0; cvt.rn.f16.f32 %%h1, %%f1;
    mov.b32 %%pkX, {%%h0, %%h1};
    st.global.b32 [%%addr], %%pkX;
X0F_END:
    ret;
}
`, name)
}

// EmitTrainV8X0MixBwdF16IO computes exact backward for x0Mix with ZERO extra activation VRAM:
//   xRaw = (xMix - lam1*x0) / lam0;  dX_in = lam0*dX;  dX0 += lam1*dX;
//   dAlpha[0] += s0*(1-s0)*sum(dX*xRaw);  dAlpha[1] += (1-lam1^2)*sum(dX*x0)
// Grid: (min(256, ceil(N/512)), 1, 1), Block: (256, 1, 1).
func EmitTrainV8X0MixBwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dX,     // [N] f16 in-place -> dX_raw
    .param .u64 p_xMix,   // [N] f16
    .param .u64 p_x0,     // [N] f16
    .param .u64 p_alpha,  // [2] f32
    .param .u64 p_dX0,    // [N] f32 (+=)
    .param .u64 p_dAlpha, // [2] f32 (+= atomic)
    .param .u32 p_N
) {
    .shared .f32 sR0[8];
    .shared .f32 sR1[8];
    .reg .u64 %%pdx, %%pxm, %%px0, %%pa, %%pdx0, %%pda, %%off, %%addr;
    .reg .u32 %%N, %%tidx, %%wid, %%lane, %%i, %%stride;
    .reg .b16 %%h0, %%h1, %%h2;
    .reg .f32 %%a0, %%a1, %%s0, %%lam0, %%invL0, %%lam1, %%e2, %%dx, %%xm, %%x0, %%xr, %%cur0, %%acc0, %%acc1, %%tmp, %%d0, %%d1;
    .reg .pred %%p0;

    ld.param.u64 %%pdx, [p_dX]; ld.param.u64 %%pxm, [p_xMix]; ld.param.u64 %%px0, [p_x0];
    ld.param.u64 %%pa, [p_alpha]; ld.param.u64 %%pdx0, [p_dX0]; ld.param.u64 %%pda, [p_dAlpha];
    ld.param.u32 %%N, [p_N];

    ld.global.nc.f32 %%a0, [%%pa];
    ld.global.nc.f32 %%a1, [%%pa + 4];
    neg.f32 %%tmp, %%a0; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp;
    add.f32 %%tmp, %%tmp, 0f3f800000; div.approx.f32 %%s0, 0f3f800000, %%tmp;
    add.f32 %%lam0, %%s0, 0f3f000000;
    div.rn.f32 %%invL0, 0f3f800000, %%lam0;
    mul.f32 %%tmp, %%a1, 0fc0000000; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%e2, %%tmp;
    add.f32 %%e2, %%e2, 0f3f800000; div.approx.f32 %%lam1, 0f40000000, %%e2; sub.f32 %%lam1, %%lam1, 0f3f800000;

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%i, %%ctaid.x; shl.b32 %%i, %%i, 8; add.u32 %%i, %%i, %%tidx;
    mov.u32 %%stride, %%nctaid.x; shl.b32 %%stride, %%stride, 8;
    mov.f32 %%acc0, 0f00000000; mov.f32 %%acc1, 0f00000000;

X0B_LOOP:
    setp.ge.u32 %%p0, %%i, %%N; @%%p0 bra X0B_RED;
    mul.wide.u32 %%off, %%i, 2;
    add.u64 %%addr, %%pdx, %%off; ld.global.b16 %%h0, [%%addr]; cvt.f32.f16 %%dx, %%h0;
    add.u64 %%addr, %%pxm, %%off; ld.global.nc.b16 %%h1, [%%addr]; cvt.f32.f16 %%xm, %%h1;
    add.u64 %%addr, %%px0, %%off; ld.global.nc.b16 %%h2, [%%addr]; cvt.f32.f16 %%x0, %%h2;

    // xRaw = (xMix - lam1*x0) * invL0
    neg.f32 %%tmp, %%lam1; fma.rn.f32 %%xr, %%tmp, %%x0, %%xm; mul.f32 %%xr, %%xr, %%invL0;
    fma.rn.f32 %%acc0, %%dx, %%xr, %%acc0;
    fma.rn.f32 %%acc1, %%dx, %%x0, %%acc1;

    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pdx0, %%off; ld.global.f32 %%cur0, [%%addr];
    fma.rn.f32 %%cur0, %%dx, %%lam1, %%cur0;
    st.global.f32 [%%addr], %%cur0;

    mul.f32 %%dx, %%dx, %%lam0; cvt.rn.f16.f32 %%h0, %%dx;
    mul.wide.u32 %%off, %%i, 2; add.u64 %%addr, %%pdx, %%off; st.global.b16 [%%addr], %%h0;

    add.u32 %%i, %%i, %%stride;
    bra X0B_LOOP;

X0B_RED:
    shfl.sync.bfly.b32 %%tmp, %%acc0, 16, 31, 0xffffffff; add.f32 %%acc0, %%acc0, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc0, 8,  31, 0xffffffff; add.f32 %%acc0, %%acc0, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc0, 4,  31, 0xffffffff; add.f32 %%acc0, %%acc0, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc0, 2,  31, 0xffffffff; add.f32 %%acc0, %%acc0, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc0, 1,  31, 0xffffffff; add.f32 %%acc0, %%acc0, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc1, 16, 31, 0xffffffff; add.f32 %%acc1, %%acc1, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc1, 8,  31, 0xffffffff; add.f32 %%acc1, %%acc1, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc1, 4,  31, 0xffffffff; add.f32 %%acc1, %%acc1, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc1, 2,  31, 0xffffffff; add.f32 %%acc1, %%acc1, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc1, 1,  31, 0xffffffff; add.f32 %%acc1, %%acc1, %%tmp;
    setp.eq.u32 %%p0, %%lane, 0; @!%%p0 bra X0B_SYNC;
    mul.wide.u32 %%off, %%wid, 4;
    mov.u64 %%addr, sR0; add.u64 %%addr, %%addr, %%off; st.shared.f32 [%%addr], %%acc0;
    mov.u64 %%addr, sR1; add.u64 %%addr, %%addr, %%off; st.shared.f32 [%%addr], %%acc1;
X0B_SYNC:
    bar.sync 0;
    setp.ne.u32 %%p0, %%tidx, 0; @%%p0 bra X0B_END;
    mov.u64 %%addr, sR0;
    ld.shared.f32 %%acc0, [%%addr];
    ld.shared.f32 %%tmp, [%%addr + 4];  add.f32 %%acc0, %%acc0, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 8];  add.f32 %%acc0, %%acc0, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 12]; add.f32 %%acc0, %%acc0, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 16]; add.f32 %%acc0, %%acc0, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 20]; add.f32 %%acc0, %%acc0, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 24]; add.f32 %%acc0, %%acc0, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 28]; add.f32 %%acc0, %%acc0, %%tmp;
    sub.f32 %%tmp, 0f3f800000, %%s0; mul.f32 %%d0, %%s0, %%tmp; mul.f32 %%d0, %%d0, %%acc0;
    red.global.add.f32 [%%pda], %%d0;

    mov.u64 %%addr, sR1;
    ld.shared.f32 %%acc1, [%%addr];
    ld.shared.f32 %%tmp, [%%addr + 4];  add.f32 %%acc1, %%acc1, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 8];  add.f32 %%acc1, %%acc1, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 12]; add.f32 %%acc1, %%acc1, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 16]; add.f32 %%acc1, %%acc1, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 20]; add.f32 %%acc1, %%acc1, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 24]; add.f32 %%acc1, %%acc1, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 28]; add.f32 %%acc1, %%acc1, %%tmp;
    mul.f32 %%tmp, %%lam1, %%lam1; sub.f32 %%d1, 0f3f800000, %%tmp; mul.f32 %%d1, %%d1, %%acc1;
    red.global.add.f32 [%%pda + 4], %%d1;
X0B_END:
    ret;
}
`, name)
}

// EmitTrainV8UNetSkipFwdF16IO computes x[i] += gamma * skip[i] in-place (2 f16s/thread).
// Grid: (ceil((N/2)/256), 1, 1), Block: (256, 1, 1).
func EmitTrainV8UNetSkipFwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x,      // [N] f16 in-place
    .param .u64 p_skip,   // [N] f16
    .param .u64 p_gamma,  // [1] f32
    .param .u32 p_N
) {
    .reg .u64 %%px, %%ps, %%pg, %%off, %%addr;
    .reg .u32 %%N, %%tot2, %%i2, %%u0;
    .reg .b32 %%pkX, %%pkS;
    .reg .b16 %%h0, %%h1, %%s0, %%s1;
    .reg .f32 %%g, %%f0, %%f1, %%r0, %%r1;
    .reg .pred %%p0;

    ld.param.u64 %%px, [p_x]; ld.param.u64 %%ps, [p_skip]; ld.param.u64 %%pg, [p_gamma]; ld.param.u32 %%N, [p_N];
    shr.u32 %%tot2, %%N, 1;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 8; mov.u32 %%i2, %%tid.x; add.u32 %%i2, %%i2, %%u0;
    setp.ge.u32 %%p0, %%i2, %%tot2; @%%p0 bra USF_END;

    ld.global.nc.f32 %%g, [%%pg];
    mul.wide.u32 %%off, %%i2, 4;
    add.u64 %%addr, %%px, %%off; ld.global.b32 %%pkX, [%%addr];
    add.u64 %%ps, %%ps, %%off;   ld.global.nc.b32 %%pkS, [%%ps];
    mov.b32 {%%h0, %%h1}, %%pkX; mov.b32 {%%s0, %%s1}, %%pkS;
    cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%r0, %%s0; fma.rn.f32 %%f0, %%g, %%r0, %%f0;
    cvt.f32.f16 %%f1, %%h1; cvt.f32.f16 %%r1, %%s1; fma.rn.f32 %%f1, %%g, %%r1, %%f1;
    cvt.rn.f16.f32 %%h0, %%f0; cvt.rn.f16.f32 %%h1, %%f1;
    mov.b32 %%pkX, {%%h0, %%h1};
    st.global.b32 [%%addr], %%pkX;
USF_END:
    ret;
}
`, name)
}

// EmitTrainV8UNetSkipBwdF16IO computes backward for x_out = x_in + gamma * skip:
//   dSkip[i] = gamma * dX[i] (overwrite, since each skip slot has 1 consumer!),
//   dGamma += sum(dX[i] * skip[i])
// Grid: (min(256, ceil(N/512)), 1, 1), Block: (256, 1, 1).
func EmitTrainV8UNetSkipBwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dX,     // [N] f16
    .param .u64 p_skip,   // [N] f16
    .param .u64 p_gamma,  // [1] f32
    .param .u64 p_dSkip,  // [N] f32 (overwrite!)
    .param .u64 p_dGamma, // [1] f32 (+= atomic)
    .param .u32 p_N
) {
    .shared .f32 sRed[8];
    .reg .u64 %%pdx, %%ps, %%pg, %%pds, %%pdg, %%off, %%addr;
    .reg .u32 %%N, %%tidx, %%wid, %%lane, %%i, %%stride;
    .reg .b16 %%h0, %%h1;
    .reg .f32 %%g, %%dx, %%sv, %%ds, %%acc, %%tmp;
    .reg .pred %%p0;

    ld.param.u64 %%pdx, [p_dX]; ld.param.u64 %%ps, [p_skip]; ld.param.u64 %%pg, [p_gamma];
    ld.param.u64 %%pds, [p_dSkip]; ld.param.u64 %%pdg, [p_dGamma]; ld.param.u32 %%N, [p_N];
    ld.global.nc.f32 %%g, [%%pg];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%i, %%ctaid.x; shl.b32 %%i, %%i, 8; add.u32 %%i, %%i, %%tidx;
    mov.u32 %%stride, %%nctaid.x; shl.b32 %%stride, %%stride, 8;
    mov.f32 %%acc, 0f00000000;

USB_LOOP:
    setp.ge.u32 %%p0, %%i, %%N; @%%p0 bra USB_RED;
    mul.wide.u32 %%off, %%i, 2;
    add.u64 %%addr, %%pdx, %%off; ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%dx, %%h0;
    add.u64 %%addr, %%ps, %%off;  ld.global.nc.b16 %%h1, [%%addr]; cvt.f32.f16 %%sv, %%h1;
    fma.rn.f32 %%acc, %%dx, %%sv, %%acc;
    mul.f32 %%ds, %%dx, %%g;
    mul.wide.u32 %%off, %%i, 4; add.u64 %%addr, %%pds, %%off; st.global.f32 [%%addr], %%ds;
    add.u32 %%i, %%i, %%stride;
    bra USB_LOOP;

USB_RED:
    shfl.sync.bfly.b32 %%tmp, %%acc, 16, 31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 8,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 4,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 2,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc, 1,  31, 0xffffffff; add.f32 %%acc, %%acc, %%tmp;
    setp.eq.u32 %%p0, %%lane, 0; @!%%p0 bra USB_SYNC;
    mov.u64 %%addr, sRed; mul.wide.u32 %%off, %%wid, 4; add.u64 %%addr, %%addr, %%off; st.shared.f32 [%%addr], %%acc;
USB_SYNC:
    bar.sync 0;
    setp.ne.u32 %%p0, %%tidx, 0; @%%p0 bra USB_END;
    mov.u64 %%addr, sRed;
    ld.shared.f32 %%acc, [%%addr];
    ld.shared.f32 %%tmp, [%%addr + 4];  add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 8];  add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 12]; add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 16]; add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 20]; add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 24]; add.f32 %%acc, %%acc, %%tmp;
    ld.shared.f32 %%tmp, [%%addr + 28]; add.f32 %%acc, %%acc, %%tmp;
    red.global.add.f32 [%%pdg], %%acc;
USB_END:
    ret;
}
`, name)
}

// EmitTrainV8AddF32ToF16 adds FP32 src into FP16 dst in-place: dst16[i] += src32[i].
// Grid: (ceil(N/256), 1, 1), Block: (256, 1, 1).
func EmitTrainV8AddF32ToF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dst16,
    .param .u64 p_src32,
    .param .u32 p_N
) {
    .reg .u64 %%pd, %%ps, %%off, %%addr;
    .reg .u32 %%N, %%i, %%u0;
    .reg .b16 %%h0;
    .reg .f32 %%a, %%b;
    .reg .pred %%p0;

    ld.param.u64 %%pd, [p_dst16]; ld.param.u64 %%ps, [p_src32]; ld.param.u32 %%N, [p_N];
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 8; mov.u32 %%i, %%tid.x; add.u32 %%i, %%i, %%u0;
    setp.ge.u32 %%p0, %%i, %%N; @%%p0 bra AF16_END;
    mul.wide.u32 %%off, %%i, 2; add.u64 %%addr, %%pd, %%off; ld.global.b16 %%h0, [%%addr]; cvt.f32.f16 %%a, %%h0;
    mul.wide.u32 %%off, %%i, 4; add.u64 %%ps, %%ps, %%off; ld.global.nc.f32 %%b, [%%ps];
    add.f32 %%a, %%a, %%b; cvt.rn.f16.f32 %%h0, %%a;
    st.global.b16 [%%addr], %%h0;
AF16_END:
    ret;
}
`, name)
}

// EmitTrainV8BigramHashFwdF16 adds deterministic hashed bigram embeddings into x0[m, 0..biDim-1].
// Grid: (B*T, 1, 1), Block: (256, 1, 1).
func EmitTrainV8BigramHashFwdF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_toks,    // [B*T] u32
    .param .u64 p_biEmb,   // [nBuckets, biDim] f32
    .param .u64 p_x0,      // [B*T, D] f16 in-place (+=)
    .param .u32 p_T,
    .param .u32 p_D,
    .param .u32 p_biDim,
    .param .u32 p_mask     // nBuckets - 1 (power of 2!)
) {
    .reg .u64 %%pt, %%pe, %%px, %%off, %%addr;
    .reg .u32 %%T, %%D, %%biDim, %%mask, %%m, %%t, %%d, %%tok0, %%tokP, %%h, %%u0;
    .reg .b16 %%h0;
    .reg .f32 %%xv, %%ev;
    .reg .pred %%p0;

    ld.param.u64 %%pt, [p_toks]; ld.param.u64 %%pe, [p_biEmb]; ld.param.u64 %%px, [p_x0];
    ld.param.u32 %%T, [p_T]; ld.param.u32 %%D, [p_D]; ld.param.u32 %%biDim, [p_biDim]; ld.param.u32 %%mask, [p_mask];

    mov.u32 %%m, %%ctaid.x;
    rem.u32 %%t, %%m, %%T;
    mul.wide.u32 %%off, %%m, 4; add.u64 %%addr, %%pt, %%off; ld.global.nc.u32 %%tok0, [%%addr];
    mul.lo.u32 %%h, %%tok0, 0x85ebca6b;
    setp.eq.u32 %%p0, %%t, 0; @%%p0 bra BHF_MASK;
    sub.u32 %%u0, %%m, 1; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pt, %%off; ld.global.nc.u32 %%tokP, [%%addr];
    mul.lo.u32 %%u0, %%tokP, 0x9e3779b1;
    xor.b32 %%h, %%h, %%u0;
BHF_MASK:
    and.b32 %%h, %%h, %%mask;

    mov.u32 %%d, %%tid.x;
BHF_LOOP:
    setp.ge.u32 %%p0, %%d, %%biDim; @%%p0 bra BHF_END;
    mad.lo.u32 %%u0, %%h, %%biDim, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pe, %%off;
    ld.global.nc.f32 %%ev, [%%addr];
    mad.lo.u32 %%u0, %%m, %%D, %%d; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%px, %%off;
    ld.global.b16 %%h0, [%%addr]; cvt.f32.f16 %%xv, %%h0;
    add.f32 %%xv, %%xv, %%ev; cvt.rn.f16.f32 %%h0, %%xv;
    st.global.b16 [%%addr], %%h0;
    add.u32 %%d, %%d, 256;
    bra BHF_LOOP;
BHF_END:
    ret;
}
`, name)
}

// EmitTrainV8BigramHashBwdF16 scatters dX0[m, 0..biDim-1] into dBiEmb[h, 0..biDim-1] via red.global.add.f32.
// Grid: (B*T, 1, 1), Block: (256, 1, 1).
func EmitTrainV8BigramHashBwdF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dX,      // [B*T, D] f16
    .param .u64 p_toks,    // [B*T] u32
    .param .u64 p_dBiEmb,  // [nBuckets, biDim] f32 (+= atomic)
    .param .u32 p_T,
    .param .u32 p_D,
    .param .u32 p_biDim,
    .param .u32 p_mask
) {
    .reg .u64 %%pdx, %%pt, %%pde, %%off, %%addr;
    .reg .u32 %%T, %%D, %%biDim, %%mask, %%m, %%t, %%d, %%tok0, %%tokP, %%h, %%u0;
    .reg .b16 %%h0;
    .reg .f32 %%dx;
    .reg .pred %%p0;

    ld.param.u64 %%pdx, [p_dX]; ld.param.u64 %%pt, [p_toks]; ld.param.u64 %%pde, [p_dBiEmb];
    ld.param.u32 %%T, [p_T]; ld.param.u32 %%D, [p_D]; ld.param.u32 %%biDim, [p_biDim]; ld.param.u32 %%mask, [p_mask];

    mov.u32 %%m, %%ctaid.x;
    rem.u32 %%t, %%m, %%T;
    mul.wide.u32 %%off, %%m, 4; add.u64 %%addr, %%pt, %%off; ld.global.nc.u32 %%tok0, [%%addr];
    mul.lo.u32 %%h, %%tok0, 0x85ebca6b;
    setp.eq.u32 %%p0, %%t, 0; @%%p0 bra BHB_MASK;
    sub.u32 %%u0, %%m, 1; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pt, %%off; ld.global.nc.u32 %%tokP, [%%addr];
    mul.lo.u32 %%u0, %%tokP, 0x9e3779b1;
    xor.b32 %%h, %%h, %%u0;
BHB_MASK:
    and.b32 %%h, %%h, %%mask;

    mov.u32 %%d, %%tid.x;
BHB_LOOP:
    setp.ge.u32 %%p0, %%d, %%biDim; @%%p0 bra BHB_END;
    mad.lo.u32 %%u0, %%m, %%D, %%d; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pdx, %%off;
    ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%dx, %%h0;
    mad.lo.u32 %%u0, %%h, %%biDim, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pde, %%off;
    red.global.add.f32 [%%addr], %%dx;
    add.u32 %%d, %%d, 256;
    bra BHB_LOOP;
BHB_END:
    ret;
}
`, name)
}
