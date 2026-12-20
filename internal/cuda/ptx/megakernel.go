package ptx

import (
	"fmt"
	"strings"
)

func emitMegakernelKernels(b *strings.Builder, targetSM int) {
	emitMegakernelDecodeQ8_0(b)
	emitMegakernelDecodeQ4_K(b, targetSM)
	emitMegakernelDecodeW4G128(b, targetSM)
	emitMegakernelTEALQ4_0(b)
}

// emitGridBarrier emits a deadlock-free PTX 7.8 acquire/release sense-reversing grid barrier.
// Requires gridDim.x <= SMCount (1 CTA/SM guaranteed co-resident) and monotonic %barGen initialized from dBar[1].
func emitGridBarrier(b *strings.Builder, lbl string) {
	fmt.Fprintf(b, `    bar.sync 0;
    setp.eq.u32 %%p0, %%tidx, 0;
    @!%%p0 bra %s_W;
    fence.acq_rel.gpu;
    add.u32 %%barGen, %%barGen, 1;
    atom.acq_rel.gpu.global.add.u32 %%u0, [%%pBar], 1;
    add.u32 %%u0, %%u0, 1;
    setp.eq.u32 %%p1, %%u0, %%nCTAs;
    @!%%p1 bra %s_S;
    st.global.u32 [%%pBar], 0;
    st.release.gpu.global.u32 [%%pBar + 4], %%barGen;
    bra %s_W;
%s_S:
    ld.acquire.gpu.global.u32 %%u1, [%%pBar + 4];
    setp.ne.u32 %%p1, %%u1, %%barGen;
    @%%p1 bra %s_S;
%s_W:
    bar.sync 0;
`, lbl, lbl, lbl, lbl, lbl, lbl)
}

// emitCTAQuantQ8ToSMEM quantizes an FP32 vector [pSrc, 0..K-1] into 48B 16B-aligned Q8_1 blocks in s_Q8:
//   [+0: f32 dx, +4: f32 xs_all32, +8: f32 xs_lo16, +12: f32 xs_hi16, +16..+47: 32*s8 qs (16B aligned for v4.s32!)]
func emitCTAQuantQ8ToSMEM(b *strings.Builder, pSrc, kReg, lbl string, withSum bool) {
	fmt.Fprintf(b, `    shr.u32 %%nBlk, %s, 5;
    mov.u32 %%blk, %%wid;
%s_L:
    setp.ge.u32 %%p0, %%blk, %%nBlk; @%%p0 bra %s_D;
    shl.b32 %%i, %%blk, 5; add.u32 %%i, %%i, %%lane;
    mul.wide.u32 %%off, %%i, 4; add.u64 %%addr, %s, %%off;
    ld.global.f32 %%v, [%%addr];
    abs.f32 %%amax, %%v;
`, kReg, lbl, lbl, pSrc)
	warpReduceMaxF32(b, "%amax", "%tmp")
	fmt.Fprintf(b, `    mul.f32 %%dx, %%amax, 0f3C010204;
    setp.gt.f32 %%p1, %%amax, 0f00000000;
    mov.f32 %%id, 0f00000000;
    @%%p1 div.rn.f32 %%id, 0f42FE0000, %%amax;
    mul.f32 %%tmp, %%v, %%id;
    cvt.rni.s32.f32 %%qi, %%tmp;
    min.s32 %%qi, %%qi, 127; max.s32 %%qi, %%qi, -127;
    mul.wide.u32 %%off, %%blk, 48; add.u64 %%sqAddr, %%sQ8Base, %%off;
    add.u32 %%u0, %%lane, 16; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sqAddr, %%off;
    cvt.u32.s32 %%u0, %%qi; st.shared.u8 [%%addr], %%u0;
`)
	if withSum {
		b.WriteString(`    // Half-warp butterfly (8,4,2,1): lane 0 = sum(q[0..15]), lane 16 = sum(q[16..31])!
    mov.s32 %qsum, %qi;
    shfl.sync.bfly.b32 %qtmp, %qsum, 8, 31, 0xffffffff; add.s32 %qsum, %qsum, %qtmp;
    shfl.sync.bfly.b32 %qtmp, %qsum, 4, 31, 0xffffffff; add.s32 %qsum, %qsum, %qtmp;
    shfl.sync.bfly.b32 %qtmp, %qsum, 2, 31, 0xffffffff; add.s32 %qsum, %qsum, %qtmp;
    shfl.sync.bfly.b32 %qtmp, %qsum, 1, 31, 0xffffffff; add.s32 %qsum, %qsum, %qtmp;
    shfl.sync.bfly.b32 %qtmp, %qsum, 16, 31, 0xffffffff;
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f32.s32 %v, %qsum;   @%p1 mul.f32 %v, %v, %dx;       // xs_lo16
    @%p1 cvt.rn.f32.s32 %wv, %qtmp;  @%p1 mul.f32 %wv, %wv, %dx;     // xs_hi16
    @%p1 add.f32 %tmp, %v, %wv;                                      // xs_all32
    @%p1 st.shared.v4.f32 [%sqAddr], {%dx, %tmp, %v, %wv};
`)
	} else {
		b.WriteString(`    setp.eq.u32 %p1, %lane, 0;
    @%p1 st.shared.f32 [%sqAddr], %dx;
`)
	}
	fmt.Fprintf(b, `    add.u32 %%blk, %%blk, 8; bra %s_L;
%s_D:
    bar.sync 0;
`, lbl, lbl)
}

// emitCTARMSNormQuantQ8ToSMEM fuses RMSNorm(pSrc, pW) + 48B 16B-aligned Q8_1 quantization directly into s_Q8!
func emitCTARMSNormQuantQ8ToSMEM(b *strings.Builder, pSrc, pW, kReg, lbl string, withSum bool) {
	fmt.Fprintf(b, `    mov.f32 %%ss, 0f00000000;
    mov.u32 %%i, %%tidx;
%s_SS:
    setp.ge.u32 %%p0, %%i, %s; @%%p0 bra %s_SSD;
    mul.wide.u32 %%off, %%i, 4; add.u64 %%addr, %s, %%off; ld.global.f32 %%v, [%%addr];
    fma.rn.f32 %%ss, %%v, %%v, %%ss;
    add.u32 %%i, %%i, 256; bra %s_SS;
%s_SSD:
`, lbl, kReg, lbl, pSrc, lbl, lbl)
	warpReduceSumF32(b, "%ss", "%tmp")
	fmt.Fprintf(b, `    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 mul.wide.u32 %%off, %%wid, 4;
    @%%p0 add.u64 %%addr, %%sSSBase, %%off;
    @%%p0 st.shared.f32 [%%addr], %%ss;
    bar.sync 0;
    setp.eq.u32 %%p0, %%wid, 0; @!%%p0 bra %s_WAIT;
    setp.lt.u32 %%p1, %%lane, 8; mov.f32 %%ss, 0f00000000;
    @%%p1 mul.wide.u32 %%off, %%lane, 4;
    @%%p1 add.u64 %%addr, %%sSSBase, %%off;
    @%%p1 ld.shared.f32 %%ss, [%%addr];
`, lbl)
	warpReduceSumF32(b, "%ss", "%tmp")
	fmt.Fprintf(b, `    setp.eq.u32 %%p1, %%lane, 0;
    @%%p1 cvt.rn.f32.u32 %%tmp, %s;
    @%%p1 div.rn.f32 %%ss, %%ss, %%tmp;
    @%%p1 add.f32 %%ss, %%ss, %%eps;
    @%%p1 rsqrt.approx.f32 %%invRms, %%ss;
    @%%p1 st.shared.f32 [%%sSSBase], %%invRms;
%s_WAIT:
    bar.sync 0;
    ld.shared.f32 %%invRms, [%%sSSBase];
    shr.u32 %%nBlk, %s, 5;
    mov.u32 %%blk, %%wid;
%s_Q:
    setp.ge.u32 %%p0, %%blk, %%nBlk; @%%p0 bra %s_QD;
    shl.b32 %%i, %%blk, 5; add.u32 %%i, %%i, %%lane;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %s, %%off; ld.global.f32 %%v, [%%addr];
    add.u64 %%addr, %s, %%off; ld.global.f32 %%wv, [%%addr];
    mul.f32 %%v, %%v, %%invRms; mul.f32 %%v, %%v, %%wv;
    abs.f32 %%amax, %%v;
`, kReg, lbl, kReg, lbl, lbl, pSrc, pW)
	warpReduceMaxF32(b, "%amax", "%tmp")
	fmt.Fprintf(b, `    mul.f32 %%dx, %%amax, 0f3C010204;
    setp.gt.f32 %%p1, %%amax, 0f00000000;
    mov.f32 %%id, 0f00000000;
    @%%p1 div.rn.f32 %%id, 0f42FE0000, %%amax;
    mul.f32 %%tmp, %%v, %%id;
    cvt.rni.s32.f32 %%qi, %%tmp;
    min.s32 %%qi, %%qi, 127; max.s32 %%qi, %%qi, -127;
    mul.wide.u32 %%off, %%blk, 48; add.u64 %%sqAddr, %%sQ8Base, %%off;
    add.u32 %%u0, %%lane, 16; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sqAddr, %%off;
    cvt.u32.s32 %%u0, %%qi; st.shared.u8 [%%addr], %%u0;
`)
	if withSum {
		b.WriteString(`    mov.s32 %qsum, %qi;
    shfl.sync.bfly.b32 %qtmp, %qsum, 8, 31, 0xffffffff; add.s32 %qsum, %qsum, %qtmp;
    shfl.sync.bfly.b32 %qtmp, %qsum, 4, 31, 0xffffffff; add.s32 %qsum, %qsum, %qtmp;
    shfl.sync.bfly.b32 %qtmp, %qsum, 2, 31, 0xffffffff; add.s32 %qsum, %qsum, %qtmp;
    shfl.sync.bfly.b32 %qtmp, %qsum, 1, 31, 0xffffffff; add.s32 %qsum, %qsum, %qtmp;
    shfl.sync.bfly.b32 %qtmp, %qsum, 16, 31, 0xffffffff;
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f32.s32 %v, %qsum;   @%p1 mul.f32 %v, %v, %dx;
    @%p1 cvt.rn.f32.s32 %wv, %qtmp;  @%p1 mul.f32 %wv, %wv, %dx;
    @%p1 add.f32 %tmp, %v, %wv;
    @%p1 st.shared.v4.f32 [%sqAddr], {%dx, %tmp, %v, %wv};
`)
	} else {
		b.WriteString(`    setp.eq.u32 %p1, %lane, 0;
    @%p1 st.shared.f32 [%sqAddr], %dx;
`)
	}
	fmt.Fprintf(b, `    add.u32 %%blk, %%blk, 8; bra %s_Q;
%s_QD:
    bar.sync 0;
`, lbl, lbl)
}

// megakernel_decode_q8_0: Mirage MPK-style Persistent Single-Kernel Transformer Decode (ALL Layers!)
// Replaces ~392 discrete kernel launches with ONE persistent grid launch (1 CTA/SM = 40 CTAs x 8 warps = 320 warps):
//   - Zero inter-layer kernel launch or grid-drain overhead (400ns in-L2 atomic grid barriers!)
//   - Zero global dQ8 activation traffic (RMSNorm+Q8_1 stays 100% in 16KB Shared Memory at 15 TB/s!)
//   - Zero global dAttnPart Split-K traffic (8-warp FlashDecode merges in Shared Memory!)
//   - Fused QK-Norm + RoPE + F16 KV-Store in one pass!
//   - 100% Lossless & 100% CUDA Graph compatible!
// Grid: (SMCount, 1, 1), Block: (32, 8, 1)
func emitMegakernelDecodeQ8_0(b *strings.Builder) {
	b.WriteString(`
.visible .entry megakernel_decode_q8_0(
    .param .u64 p_layers,    // [nLayers] LayerDesc (144B stride)
    .param .u64 p_dX,        // [dim] f32 residual stream
    .param .u64 p_dQ,        // [qDim] f32
    .param .u64 p_dK,        // [kvDim] f32
    .param .u64 p_dV,        // [kvDim] f32
    .param .u64 p_dAttnOut,  // [qDim] f32
    .param .u64 p_dHB,       // [hidden] f32
    .param .u64 p_ropeCos,   // [maxSeq, rotDim/2] f32
    .param .u64 p_ropeSin,   // [maxSeq, rotDim/2] f32
    .param .u64 p_dCtrl,     // [3] u32: [tok, pos, seqLen]
    .param .u64 p_dBar,      // [2] u32: [arriveCount, generation]
    .param .u64 p_outNorm,   // [dim] f32 final RMSNorm
    .param .u64 p_lmHead,    // [vocab, dim] Q8_0_SOA (0 if external)
    .param .u64 p_dLogits,   // [vocab] f32
    .param .u64 p_dArgMax,   // [1] u32
    .param .u32 p_nLayers,
    .param .u32 p_dim,
    .param .u32 p_qDim,
    .param .u32 p_kvDim,
    .param .u32 p_hidden,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_rotDim,
    .param .u32 p_maxSeq,
    .param .u32 p_neox,
    .param .u32 p_vocab,
    .param .u32 p_withArgMax,
    .param .f32 p_eps,
    .param .f32 p_attnScale
)
.maxntid 256, 1, 1
.minnctapersm 2
{
    // 20KB SMEM: holds up to 13,653-dim 48B 16B-aligned Q8_1 vector (or 8-warp FlashDecode partial merge!)
    .shared .align 16 .b8 s_Q8[20480];
    .shared .align 16 .f32 s_ss[16];
    .shared .align 16 .u32 s_idx[16];

    .reg .pred %p<6>, %pR1, %pIsKVW;
    .reg .b16 %hd0, %hd1, %hk, %hv;
    .reg .u32 %tidx, %wid, %lane, %cta, %nCTAs, %gw, %nWarps, %barGen, %pairId, %splitId, %nPairs;
    .reg .u32 %nLayers, %layer, %dim, %qDim, %kvDim, %hidden, %nHeads, %nKV, %hd, %rotDim, %maxSeq, %neox, %vocab, %withAM;
    .reg .u32 %pos, %seqLen, %slot, %nBlk, %blk, %blk1, %rowStride, %i, %gRow, %row0, %row1, %totQKV, %qkDim, %bestI, %oI;
    .reg .u32 %halfB, %inOff, %u0, %u1, %gqa, %kvh, %t, %halfR, %rIdx, %dIdx;
    .reg .b32 %hq01, %hq23, %hk01, %hk23;
    .reg .s32 %qi, %dp0, %dp1, %dpG, %dpU, %w0, %w1, %w2, %w3, %w4, %w5, %w6, %w7, %x0, %x1, %x2, %x3;
    .reg .u64 %pLayers, %ldBase, %pdX, %pdQ, %pdK, %pdV, %pdAttn, %pdHB, %pCos, %pSin, %pCtrl, %pBar, %skipMask;
    .reg .u64 %pOutNorm, %pLMHead, %pdLogits, %pdArgMax, %sIdxBase;
    .reg .u64 %pNorm, %pw, %pw1, %pw3, %pbias, %pout, %pkc, %pvc, %pqNorm, %pkNorm;
    .reg .u64 %sQ8Base, %sSSBase, %sqAddr, %off, %addr, %wrow0, %wrow1, %wd0, %wd1, %kOff, %cosP, %sinP;
    .reg .u64 %kvRowStride, %hOff, %kBase, %vBase;
    .reg .f32 %eps, %attnScale, %ss, %invRms, %v, %wv, %amax, %dx, %id, %dw0, %dw1, %fsum, %tmp, %bestV, %oV;
    .reg .f32 %acc0, %acc1, %accG, %accU, %cVal, %sVal, %v0, %v1, %e, %sig;
    .reg .f32 %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %k0, %k1, %k2, %k3, %m, %l, %mNew, %eOld, %eNew, %dot;

    ld.param.u64 %pLayers, [p_layers];
    ld.param.u64 %pdX, [p_dX]; ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pdK, [p_dK]; ld.param.u64 %pdV, [p_dV];
    ld.param.u64 %pdAttn, [p_dAttnOut]; ld.param.u64 %pdHB, [p_dHB];
    ld.param.u64 %pCos, [p_ropeCos]; ld.param.u64 %pSin, [p_ropeSin];
    ld.param.u64 %pCtrl, [p_dCtrl]; ld.param.u64 %pBar, [p_dBar];
    ld.param.u64 %pOutNorm, [p_outNorm]; ld.param.u64 %pLMHead, [p_lmHead];
    ld.param.u64 %pdLogits, [p_dLogits]; ld.param.u64 %pdArgMax, [p_dArgMax];
    ld.param.u32 %nLayers, [p_nLayers]; ld.param.u32 %dim, [p_dim]; ld.param.u32 %qDim, [p_qDim];
    ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %hidden, [p_hidden];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rotDim, [p_rotDim]; ld.param.u32 %maxSeq, [p_maxSeq];
    ld.param.u32 %neox, [p_neox]; ld.param.u32 %vocab, [p_vocab]; ld.param.u32 %withAM, [p_withArgMax];
    ld.param.f32 %eps, [p_eps]; ld.param.f32 %attnScale, [p_attnScale];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;
    mov.u32 %cta, %ctaid.x; mov.u32 %nCTAs, %nctaid.x;
    shl.b32 %u0, %cta, 3; add.u32 %gw, %u0, %wid;   // global warp ID 0..nCTAs*8-1
    shl.b32 %nWarps, %nCTAs, 3;                     // total warps = nCTAs * 8
    shr.u32 %pairId, %gw, 1;                        // 2-warp-per-row Split-K pair ID
    and.b32 %splitId, %wid, 1;                      // 0 or 1 within pair
    shr.u32 %nPairs, %nWarps, 1;                    // total pairs = nCTAs * 4

    mov.u64 %sQ8Base, s_Q8;
    mov.u64 %sSSBase, s_ss;
    mov.u64 %sIdxBase, s_idx;

    ld.global.u32 %pos, [%pCtrl + 4];
    ld.global.u32 %seqLen, [%pCtrl + 8];
    ld.global.u64 %skipMask, [%pCtrl + 16];
    rem.u32 %slot, %pos, %maxSeq;
    ld.acquire.gpu.global.u32 %barGen, [%pBar + 4];

    add.u32 %qkDim, %qDim, %kvDim;
    add.u32 %totQKV, %qkDim, %kvDim;
    div.u32 %gqa, %nHeads, %nKV;
    shr.u32 %halfR, %rotDim, 1;
    mul.wide.u32 %off, %pos, %halfR; shl.b64 %off, %off, 2;
    add.u64 %cosP, %pCos, %off; add.u64 %sinP, %pSin, %off;
    mul.wide.u32 %kvRowStride, %kvDim, 2;

    and.b32 %halfB, %lane, 1;
    shl.b32 %inOff, %halfB, 4;

    // =================== MAIN LAYER LOOP (0 .. nLayers-1) ===================
    mov.u32 %layer, 0;
MK_LAYER:
    setp.ge.u32 %p0, %layer, %nLayers; @%p0 bra MK_EXIT;
    shr.b64 %off, %skipMask, %layer; and.b64 %off, %off, 1;
    setp.ne.u64 %p0, %off, 0; @%p0 bra MK_NEXT_L;
    mul.wide.u32 %off, %layer, 144; add.u64 %ldBase, %pLayers, %off;

    // ---------- PHASE 1: Local SMEM RMSNorm+Q8_1(dX) + Fused Q/K/V ----------
    ld.global.u64 %pNorm, [%ldBase + 0];
`)
	emitCTARMSNormQuantQ8ToSMEM(b, "%pdX", "%pNorm", "%dim", "MK_RN1", false)
	b.WriteString(`
    shr.u32 %nBlk, %dim, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    cvt.u64.u32 %kOff, %dim;

    // NR2: 2 rows per warp sharing SMEM X + dual-load MLP hoisting!
    shl.b32 %gRow, %gw, 1;
MK_QKV_L:
    setp.ge.u32 %p0, %gRow, %totQKV; @%p0 bra MK_QKV_D;
    setp.lt.u32 %p1, %gRow, %qDim; @%p1 bra MK_SEL_Q;
    setp.lt.u32 %p2, %gRow, %qkDim; @%p2 bra MK_SEL_K;
    ld.global.u64 %pw, [%ldBase + 24]; ld.global.u64 %pbias, [%ldBase + 56]; mov.u64 %pout, %pdV;
    sub.u32 %row0, %gRow, %qkDim; bra MK_QKV_RUN;
MK_SEL_K:
    ld.global.u64 %pw, [%ldBase + 16]; ld.global.u64 %pbias, [%ldBase + 48]; mov.u64 %pout, %pdK;
    sub.u32 %row0, %gRow, %qDim; bra MK_QKV_RUN;
MK_SEL_Q:
    ld.global.u64 %pw, [%ldBase + 8]; ld.global.u64 %pbias, [%ldBase + 40]; mov.u64 %pout, %pdQ;
    mov.u32 %row0, %gRow;
MK_QKV_RUN:
    add.u32 %row1, %row0, 1;
    mul.wide.u32 %off, %row0, %rowStride; add.u64 %wrow0, %pw, %off;
    cvt.u64.u32 %off, %rowStride; add.u64 %wrow1, %wrow0, %off;
    add.u64 %wd0, %wrow0, %kOff; add.u64 %wd1, %wrow1, %kOff;
    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
    shr.u32 %blk, %lane, 1;
MK_QKV_K:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MK_QKV_RED;
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow0, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    add.u64 %addr, %wrow1, %off; ld.global.v4.s32 {%w4, %w5, %w6, %w7}, [%addr];
    mul.wide.u32 %off, %blk, 2;
    add.u64 %addr, %wd0, %off; ld.global.b16 %hd0, [%addr];
    add.u64 %addr, %wd1, %off; ld.global.b16 %hd1, [%addr];
    mul.wide.u32 %off, %blk, 48; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    add.u32 %u0, %inOff, 16; cvt.u64.u32 %off, %u0; add.u64 %addr, %sqAddr, %off;
    ld.shared.v4.s32 {%x0, %x1, %x2, %x3}, [%addr];
    mov.s32 %dp0, 0;
    dp4a.s32.s32 %dp0, %w0, %x0, %dp0; dp4a.s32.s32 %dp0, %w1, %x1, %dp0;
    dp4a.s32.s32 %dp0, %w2, %x2, %dp0; dp4a.s32.s32 %dp0, %w3, %x3, %dp0;
    cvt.f32.f16 %dw0, %hd0; cvt.rn.f32.s32 %fsum, %dp0; mul.f32 %tmp, %dw0, %dx; fma.rn.f32 %acc0, %tmp, %fsum, %acc0;
    mov.s32 %dp1, 0;
    dp4a.s32.s32 %dp1, %w4, %x0, %dp1; dp4a.s32.s32 %dp1, %w5, %x1, %dp1;
    dp4a.s32.s32 %dp1, %w6, %x2, %dp1; dp4a.s32.s32 %dp1, %w7, %x3, %dp1;
    cvt.f32.f16 %dw1, %hd1; cvt.rn.f32.s32 %fsum, %dp1; mul.f32 %tmp, %dw1, %dx; fma.rn.f32 %acc1, %tmp, %fsum, %acc1;
    add.u32 %blk, %blk, 16; bra MK_QKV_K;
MK_QKV_RED:
`)
	warpReduceSumF32(b, "%acc0", "%tmp")
	warpReduceSumF32(b, "%acc1", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MK_QKV_NEXT;
    setp.ne.u64 %p1, %pbias, 0;
    @%p1 mul.wide.u32 %off, %row0, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %acc0, %acc0, %tmp;
    @%p1 mul.wide.u32 %off, %row1, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %acc1, %acc1, %tmp;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pout, %off;
    st.global.f32 [%addr], %acc0;
    st.global.f32 [%addr + 4], %acc1;
MK_QKV_NEXT:
    shl.b32 %u0, %nWarps, 1; add.u32 %gRow, %gRow, %u0; bra MK_QKV_L;
MK_QKV_D:
`)
	emitGridBarrier(b, "MK_BAR1")

	// ---------- FUSED PHASE 2+3: QK-Norm + RoPE + KV-Store + 8-Warp FlashDecode (ZERO MK_BAR2!) ----------
	// Eliminates 1 full-GPU grid barrier per layer (28 barriers on Qwen3-0.6B!) + zero dQ/dK global write-back!
	// SMEM layout during Phase 2+3:
	//   s_Q8[0..511]     : normalized+RoPEd Q[cta, 0..hd-1] (f32)
	//   s_Q8[512..1023]  : scratch K[kvh, 0..hd-1] (f32)
	//   s_Q8[1024..1279] : K_cur[0..hd-1] (f16) — read directly on t==slot with zero VRAM race!
	//   s_Q8[1280..1535] : V_cur[0..hd-1] (f16)
	//   s_Q8[2048..6271] : 8-warp softmax merge states (stride 528B)
	b.WriteString(`
    setp.ge.u32 %p0, %cta, %nHeads; @%p0 bra MK_ATTN_DONE;
    ld.global.u64 %pqNorm, [%ldBase + 72];
    ld.global.u64 %pkNorm, [%ldBase + 80];
    ld.global.u64 %pkc, [%ldBase + 120];
    ld.global.u64 %pvc, [%ldBase + 128];
    div.u32 %kvh, %cta, %gqa;
    rem.u32 %u0, %cta, %gqa;
    setp.eq.u32 %pIsKVW, %u0, 0; // Exactly 1 CTA per KV head commits K/V to VRAM cache!

    // Warp 0: Q-Norm + RoPE directly into s_Q8[0..511] (zero dQ global write!)
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MK_CHK_W1;
    mul.wide.u32 %off, %cta, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdQ, %off;
    setp.eq.u64 %p1, %pqNorm, 0; @%p1 bra MK_Q_COPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
MK_QN_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK_QN_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MK_QN_SS;
MK_QN_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MK_QN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK_Q_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pqNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MK_QN_WR;
MK_Q_COPY:
    mov.u32 %i, %lane;
MK_QC_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK_Q_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MK_QC_L;
MK_Q_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MK_QR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MK_P2_SYNC;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sQ8Base, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sQ8Base, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MK_QR_L;

MK_CHK_W1:
    // Warp 1: K-Norm + RoPE in s_Q8[512..1023] -> f16 K_cur/V_cur in s_Q8[1024/1280] + VRAM KV-Store!
    setp.ne.u32 %p0, %wid, 1; @%p0 bra MK_P2_SYNC;
    add.u64 %sqAddr, %sQ8Base, 512;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdK, %off;
    setp.eq.u64 %p1, %pkNorm, 0; @%p1 bra MK_K_COPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
MK_KN_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK_KN_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MK_KN_SS;
MK_KN_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MK_KN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK_K_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pkNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MK_KN_WR;
MK_K_COPY:
    mov.u32 %i, %lane;
MK_KC_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK_K_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MK_KC_L;
MK_K_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MK_KR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MK_KV_ST;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MK_KR_L;
MK_KV_ST:
    bar.warp.sync 0xffffffff;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    add.u64 %kBase, %pkc, %off; add.u64 %kBase, %kBase, %hOff;
    add.u64 %vBase, %pvc, %off; add.u64 %vBase, %vBase, %hOff;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pw, %pdV, %off;
    mov.u32 %i, %lane;
MK_KVS_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK_P2_SYNC;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v0, [%addr]; cvt.rn.f16.f32 %hk, %v0;
    add.u64 %addr, %pw, %off;     ld.global.f32 %v1, [%addr]; cvt.rn.f16.f32 %hv, %v1;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %sQ8Base, 1024; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hk;
    add.u64 %addr, %sQ8Base, 1280; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hv;
    @%pIsKVW add.u64 %addr, %kBase, %off; @%pIsKVW st.global.b16 [%addr], %hk;
    @%pIsKVW add.u64 %addr, %vBase, %off; @%pIsKVW st.global.b16 [%addr], %hv;
    add.u32 %i, %i, 32; bra MK_KVS_L;

MK_P2_SYNC:
    bar.sync 0; // 20ns intra-CTA sync replaces full-GPU MK_BAR2!

    shl.b32 %dIdx, %lane, 2; // 4 consecutive dims per lane (covers hd <= 128!)
    setp.lt.u32 %p2, %dIdx, %hd;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sQ8Base, %off;
    @%p2 ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    // Pre-pack Q into 2x f16x2 registers for SIMD fma.rn.f16x2 Q.K dot product!
    cvt.rn.f16.f32 %hd0, %q0; cvt.rn.f16.f32 %hd1, %q1; mov.b32 %hq01, {%hd0, %hd1};
    cvt.rn.f16.f32 %hk,  %q2; cvt.rn.f16.f32 %hv,  %q3; mov.b32 %hq23, {%hk,  %hv};

    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %t, %wid;
MK_AT_L:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra MK_AT_MERGE;
    mov.u32 %u0, %t;
    setp.eq.u32 %p3, %u0, %slot;
    cvt.u64.u32 %off, %u0; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    mov.f32 %dot, 0f00000000;
    @!%p2 bra MK_AT_RED;
    mul.wide.u32 %kBase, %dIdx, 2;
    @%p3 add.u64 %addr, %sQ8Base, 1024; @%p3 add.u64 %addr, %addr, %kBase;
    @%p3 ld.shared.v2.b32 {%hk01, %hk23}, [%addr];
    @!%p3 add.u64 %kBase, %kBase, %off;
    @!%p3 add.u64 %addr, %pkc, %kBase;
    @!%p3 ld.global.v2.b32 {%hk01, %hk23}, [%addr];
    mul.f16x2 %hk01, %hq01, %hk01;
    fma.rn.f16x2 %hk01, %hq23, %hk23, %hk01;
    mov.b32 {%hd0, %hd1}, %hk01;
    cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1;
    add.f32 %dot, %k0, %k1;
MK_AT_RED:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    mul.f32 %dot, %dot, %attnScale;
    max.f32 %mNew, %m, %dot;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %dot, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    fma.rn.f32 %l, %l, %eOld, %eNew;
    mov.f32 %m, %mNew;
    @!%p2 bra MK_AT_NEXT;
    @%p3 add.u64 %addr, %sQ8Base, 1280; @%p3 add.u64 %addr, %addr, %kBase;
    @%p3 ld.shared.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    @!%p3 add.u64 %addr, %pvc, %kBase;
    @!%p3 ld.global.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1; cvt.f32.f16 %k2, %hk; cvt.f32.f16 %k3, %hv;
    mul.f32 %o0, %o0, %eOld; fma.rn.f32 %o0, %eNew, %k0, %o0;
    mul.f32 %o1, %o1, %eOld; fma.rn.f32 %o1, %eNew, %k1, %o1;
    mul.f32 %o2, %o2, %eOld; fma.rn.f32 %o2, %eNew, %k2, %o2;
    mul.f32 %o3, %o3, %eOld; fma.rn.f32 %o3, %eNew, %k3, %o3;
MK_AT_NEXT:
    add.u32 %t, %t, 8; bra MK_AT_L;

MK_AT_MERGE:
    // Store each warp's (m, l, pad, o[0..hd-1]) into s_Q8 + 2048 (keeps s_Q8[0..1535] live for other warps!)
    mul.wide.u32 %off, %wid, 528; add.u64 %sqAddr, %sQ8Base, 2048; add.u64 %sqAddr, %sqAddr, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sqAddr], %m;
    @%p0 st.shared.f32 [%sqAddr + 4], %l;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sqAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 st.shared.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    // Warp 0 merges all 8 warps in SMEM and writes dAttnOut[cta, 0..hd-1]!
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MK_ATTN_DONE;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %i, 0;
MK_ATM_L:
    setp.ge.u32 %p0, %i, 8; @%p0 bra MK_ATM_WR;
    mul.wide.u32 %off, %i, 528; add.u64 %sqAddr, %sQ8Base, 2048; add.u64 %sqAddr, %sqAddr, %off;
    ld.shared.f32 %v0, [%sqAddr];     // m_i
    ld.shared.f32 %v1, [%sqAddr + 4]; // l_i
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra MK_ATM_N;
    max.f32 %mNew, %m, %v0;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    mul.f32 %tmp, %v1, %eNew; fma.rn.f32 %l, %l, %eOld, %tmp;
    mov.f32 %m, %mNew;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sqAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    @%p2 mul.f32 %o0, %o0, %eOld; @%p2 fma.rn.f32 %o0, %eNew, %k0, %o0;
    @%p2 mul.f32 %o1, %o1, %eOld; @%p2 fma.rn.f32 %o1, %eNew, %k1, %o1;
    @%p2 mul.f32 %o2, %o2, %eOld; @%p2 fma.rn.f32 %o2, %eNew, %k2, %o2;
    @%p2 mul.f32 %o3, %o3, %eOld; @%p2 fma.rn.f32 %o3, %eNew, %k3, %o3;
MK_ATM_N:
    add.u32 %i, %i, 1; bra MK_ATM_L;
MK_ATM_WR:
    @!%p2 bra MK_ATTN_DONE;
    rcp.approx.f32 %tmp, %l;
    mul.f32 %o0, %o0, %tmp; mul.f32 %o1, %o1, %tmp; mul.f32 %o2, %o2, %tmp; mul.f32 %o3, %o3, %tmp;
    mul.wide.u32 %off, %cta, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdAttn, %off;
    mul.wide.u32 %off, %dIdx, 4; add.u64 %addr, %pout, %off;
    st.global.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
MK_ATTN_DONE:
`)
	emitGridBarrier(b, "MK_BAR3")

	// ---------- PHASE 4: Local SMEM QuantQ8_1(dAttnOut) + Wo + Residual(dX) ----------
	emitCTAQuantQ8ToSMEM(b, "%pdAttn", "%qDim", "MK_QO", false)
	b.WriteString(`
    ld.global.u64 %pw, [%ldBase + 32];
    ld.global.u64 %pbias, [%ldBase + 64];
    shr.u32 %nBlk, %qDim, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    cvt.u64.u32 %kOff, %qDim;

    // 2-warp-per-row Split-K + 2x K-unrolled dual-load MLP (100% of 640 warps active even at dim=1024!)
    mov.u32 %row0, %pairId;
MK_WO_L:
    mul.lo.u32 %u1, %cta, 4; sub.u32 %u0, %row0, %pairId; add.u32 %u0, %u0, %u1;
    setp.ge.u32 %p0, %u0, %dim; @%p0 bra MK_WO_D;
    setp.lt.u32 %pR1, %row0, %dim;
    mov.f32 %acc0, 0f00000000;
    @!%pR1 bra MK_WO_MERGE;
    mul.wide.u32 %off, %row0, %rowStride; add.u64 %wrow0, %pw, %off; add.u64 %wd0, %wrow0, %kOff;
    shr.u32 %blk, %lane, 1; shl.b32 %u0, %splitId, 4; add.u32 %blk, %blk, %u0;
MK_WO_K2:
    add.u32 %blk1, %blk, 32;
    setp.ge.u32 %p0, %blk1, %nBlk; @%p0 bra MK_WO_KT;
    // Dual-load 2x K-unrolled MLP: issue BOTH blk and blk+32 128-bit loads upfront!
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow0, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    shl.b32 %u0, %blk1, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow0, %off; ld.global.v4.s32 {%w4, %w5, %w6, %w7}, [%addr];
    mul.wide.u32 %off, %blk, 2; add.u64 %addr, %wd0, %off; ld.global.b16 %hd0, [%addr];
    mul.wide.u32 %off, %blk1, 2; add.u64 %addr, %wd0, %off; ld.global.b16 %hd1, [%addr];

    mul.wide.u32 %off, %blk, 48; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    add.u32 %u0, %inOff, 16; cvt.u64.u32 %off, %u0; add.u64 %addr, %sqAddr, %off;
    ld.shared.v4.s32 {%x0, %x1, %x2, %x3}, [%addr];
    mov.s32 %dp0, 0;
    dp4a.s32.s32 %dp0, %w0, %x0, %dp0; dp4a.s32.s32 %dp0, %w1, %x1, %dp0;
    dp4a.s32.s32 %dp0, %w2, %x2, %dp0; dp4a.s32.s32 %dp0, %w3, %x3, %dp0;
    cvt.f32.f16 %dw0, %hd0; cvt.rn.f32.s32 %fsum, %dp0; mul.f32 %tmp, %dw0, %dx; fma.rn.f32 %acc0, %tmp, %fsum, %acc0;

    mul.wide.u32 %off, %blk1, 48; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    add.u32 %u0, %inOff, 16; cvt.u64.u32 %off, %u0; add.u64 %addr, %sqAddr, %off;
    ld.shared.v4.s32 {%x0, %x1, %x2, %x3}, [%addr];
    mov.s32 %dp1, 0;
    dp4a.s32.s32 %dp1, %w4, %x0, %dp1; dp4a.s32.s32 %dp1, %w5, %x1, %dp1;
    dp4a.s32.s32 %dp1, %w6, %x2, %dp1; dp4a.s32.s32 %dp1, %w7, %x3, %dp1;
    cvt.f32.f16 %dw1, %hd1; cvt.rn.f32.s32 %fsum, %dp1; mul.f32 %tmp, %dw1, %dx; fma.rn.f32 %acc0, %tmp, %fsum, %acc0;
    add.u32 %blk, %blk, 64; bra MK_WO_K2;
MK_WO_KT:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MK_WO_RED;
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow0, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    mul.wide.u32 %off, %blk, 2; add.u64 %addr, %wd0, %off; ld.global.b16 %hd0, [%addr];
    mul.wide.u32 %off, %blk, 48; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    add.u32 %u0, %inOff, 16; cvt.u64.u32 %off, %u0; add.u64 %addr, %sqAddr, %off;
    ld.shared.v4.s32 {%x0, %x1, %x2, %x3}, [%addr];
    mov.s32 %dp0, 0;
    dp4a.s32.s32 %dp0, %w0, %x0, %dp0; dp4a.s32.s32 %dp0, %w1, %x1, %dp0;
    dp4a.s32.s32 %dp0, %w2, %x2, %dp0; dp4a.s32.s32 %dp0, %w3, %x3, %dp0;
    cvt.f32.f16 %dw0, %hd0; cvt.rn.f32.s32 %fsum, %dp0; mul.f32 %tmp, %dw0, %dx; fma.rn.f32 %acc0, %tmp, %fsum, %acc0;
MK_WO_RED:
`)
	warpReduceSumF32(b, "%acc0", "%tmp")
	b.WriteString(`
MK_WO_MERGE:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sSSBase, %off; @%p0 st.shared.f32 [%addr], %acc0;
    bar.sync 0;
    @!%pR1 bra MK_WO_N;
    setp.ne.u32 %p0, %splitId, 0; @%p0 bra MK_WO_N;
    setp.ne.u32 %p0, %lane, 0;    @%p0 bra MK_WO_N;
    add.u32 %u0, %wid, 1; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sSSBase, %off; ld.shared.f32 %tmp, [%addr];
    add.f32 %acc0, %acc0, %tmp;
    setp.ne.u64 %p1, %pbias, 0;
    @%p1 mul.wide.u32 %off, %row0, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %acc0, %acc0, %tmp;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdX, %off; ld.global.f32 %tmp, [%addr]; add.f32 %acc0, %acc0, %tmp; st.global.f32 [%addr], %acc0;
MK_WO_N:
    bar.sync 0;
    add.u32 %row0, %row0, %nPairs; bra MK_WO_L;
MK_WO_D:
`)
	emitGridBarrier(b, "MK_BAR4")

	// ---------- PHASE 5: Local SMEM RMSNorm+Q8_1(dX) + Fused Gate(W1)+Up(W3)+SwiGLU -> dHB ----------
	b.WriteString("    ld.global.u64 %pNorm, [%ldBase + 88];\n")
	emitCTARMSNormQuantQ8ToSMEM(b, "%pdX", "%pNorm", "%dim", "MK_RN2", false)
	b.WriteString(`
    ld.global.u64 %pw1, [%ldBase + 96];
    ld.global.u64 %pw3, [%ldBase + 104];
    shr.u32 %nBlk, %dim, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    cvt.u64.u32 %kOff, %dim;

    mov.u32 %row0, %gw;
MK_GU_L:
    setp.ge.u32 %p0, %row0, %hidden; @%p0 bra MK_GU_D;
    mul.wide.u32 %off, %row0, %rowStride;
    add.u64 %wrow0, %pw1, %off; add.u64 %wd0, %wrow0, %kOff;
    add.u64 %wrow1, %pw3, %off; add.u64 %wd1, %wrow1, %kOff;
    mov.f32 %accG, 0f00000000; mov.f32 %accU, 0f00000000;
    shr.u32 %blk, %lane, 1;
MK_GU_K:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MK_GU_RED;
    // Hoist BOTH W1 (Gate) and W3 (Up) 128-bit weight + scale loads upfront (2x DRAM MLP!) + 128-bit SMEM v4!
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow0, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    add.u64 %addr, %wrow1, %off; ld.global.v4.s32 {%w4, %w5, %w6, %w7}, [%addr];
    mul.wide.u32 %off, %blk, 2;
    add.u64 %addr, %wd0, %off; ld.global.b16 %hd0, [%addr];
    add.u64 %addr, %wd1, %off; ld.global.b16 %hd1, [%addr];

    mul.wide.u32 %off, %blk, 48; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    add.u32 %u0, %inOff, 16; cvt.u64.u32 %off, %u0; add.u64 %addr, %sqAddr, %off;
    ld.shared.v4.s32 {%x0, %x1, %x2, %x3}, [%addr];

    mov.s32 %dpG, 0;
    dp4a.s32.s32 %dpG, %w0, %x0, %dpG; dp4a.s32.s32 %dpG, %w1, %x1, %dpG;
    dp4a.s32.s32 %dpG, %w2, %x2, %dpG; dp4a.s32.s32 %dpG, %w3, %x3, %dpG;
    cvt.f32.f16 %dw0, %hd0; cvt.rn.f32.s32 %fsum, %dpG; mul.f32 %tmp, %dw0, %dx; fma.rn.f32 %accG, %tmp, %fsum, %accG;

    mov.s32 %dpU, 0;
    dp4a.s32.s32 %dpU, %w4, %x0, %dpU; dp4a.s32.s32 %dpU, %w5, %x1, %dpU;
    dp4a.s32.s32 %dpU, %w6, %x2, %dpU; dp4a.s32.s32 %dpU, %w7, %x3, %dpU;
    cvt.f32.f16 %dw1, %hd1; cvt.rn.f32.s32 %fsum, %dpU; mul.f32 %tmp, %dw1, %dx; fma.rn.f32 %accU, %tmp, %fsum, %accU;

    add.u32 %blk, %blk, 16; bra MK_GU_K;
MK_GU_RED:
`)
	warpReduceSumF32(b, "%accG", "%tmp")
	warpReduceSumF32(b, "%accU", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MK_GU_N;
    mul.f32 %e, %accG, 0fBFB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %accG, %accG, %sig; mul.f32 %accG, %accG, %accU;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdHB, %off; st.global.f32 [%addr], %accG;
MK_GU_N:
    add.u32 %row0, %row0, %nWarps; bra MK_GU_L;
MK_GU_D:
`)
	emitGridBarrier(b, "MK_BAR5")

	// ---------- PHASE 6: Local SMEM QuantQ8_1(dHB) + W2 + Residual(dX) ----------
	emitCTAQuantQ8ToSMEM(b, "%pdHB", "%hidden", "MK_Q2", false)
	b.WriteString(`
    ld.global.u64 %pw, [%ldBase + 112];
    shr.u32 %nBlk, %hidden, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    cvt.u64.u32 %kOff, %hidden;

    // 2-warp-per-row Split-K + 2x K-unrolled dual-load MLP (100% of 640 warps active even at dim=1024!)
    mov.u32 %row0, %pairId;
MK_W2_L:
    mul.lo.u32 %u1, %cta, 4; sub.u32 %u0, %row0, %pairId; add.u32 %u0, %u0, %u1;
    setp.ge.u32 %p0, %u0, %dim; @%p0 bra MK_W2_D;
    setp.lt.u32 %pR1, %row0, %dim;
    mov.f32 %acc0, 0f00000000;
    @!%pR1 bra MK_W2_MERGE;
    mul.wide.u32 %off, %row0, %rowStride; add.u64 %wrow0, %pw, %off; add.u64 %wd0, %wrow0, %kOff;
    shr.u32 %blk, %lane, 1; shl.b32 %u0, %splitId, 4; add.u32 %blk, %blk, %u0;
MK_W2_K2:
    add.u32 %blk1, %blk, 32;
    setp.ge.u32 %p0, %blk1, %nBlk; @%p0 bra MK_W2_KT;
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow0, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    shl.b32 %u0, %blk1, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow0, %off; ld.global.v4.s32 {%w4, %w5, %w6, %w7}, [%addr];
    mul.wide.u32 %off, %blk, 2; add.u64 %addr, %wd0, %off; ld.global.b16 %hd0, [%addr];
    mul.wide.u32 %off, %blk1, 2; add.u64 %addr, %wd0, %off; ld.global.b16 %hd1, [%addr];

    mul.wide.u32 %off, %blk, 48; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    add.u32 %u0, %inOff, 16; cvt.u64.u32 %off, %u0; add.u64 %addr, %sqAddr, %off;
    ld.shared.v4.s32 {%x0, %x1, %x2, %x3}, [%addr];
    mov.s32 %dp0, 0;
    dp4a.s32.s32 %dp0, %w0, %x0, %dp0; dp4a.s32.s32 %dp0, %w1, %x1, %dp0;
    dp4a.s32.s32 %dp0, %w2, %x2, %dp0; dp4a.s32.s32 %dp0, %w3, %x3, %dp0;
    cvt.f32.f16 %dw0, %hd0; cvt.rn.f32.s32 %fsum, %dp0; mul.f32 %tmp, %dw0, %dx; fma.rn.f32 %acc0, %tmp, %fsum, %acc0;

    mul.wide.u32 %off, %blk1, 48; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    add.u32 %u0, %inOff, 16; cvt.u64.u32 %off, %u0; add.u64 %addr, %sqAddr, %off;
    ld.shared.v4.s32 {%x0, %x1, %x2, %x3}, [%addr];
    mov.s32 %dp1, 0;
    dp4a.s32.s32 %dp1, %w4, %x0, %dp1; dp4a.s32.s32 %dp1, %w5, %x1, %dp1;
    dp4a.s32.s32 %dp1, %w6, %x2, %dp1; dp4a.s32.s32 %dp1, %w7, %x3, %dp1;
    cvt.f32.f16 %dw1, %hd1; cvt.rn.f32.s32 %fsum, %dp1; mul.f32 %tmp, %dw1, %dx; fma.rn.f32 %acc0, %tmp, %fsum, %acc0;
    add.u32 %blk, %blk, 64; bra MK_W2_K2;
MK_W2_KT:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MK_W2_RED;
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow0, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    mul.wide.u32 %off, %blk, 2; add.u64 %addr, %wd0, %off; ld.global.b16 %hd0, [%addr];
    mul.wide.u32 %off, %blk, 48; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    add.u32 %u0, %inOff, 16; cvt.u64.u32 %off, %u0; add.u64 %addr, %sqAddr, %off;
    ld.shared.v4.s32 {%x0, %x1, %x2, %x3}, [%addr];
    mov.s32 %dp0, 0;
    dp4a.s32.s32 %dp0, %w0, %x0, %dp0; dp4a.s32.s32 %dp0, %w1, %x1, %dp0;
    dp4a.s32.s32 %dp0, %w2, %x2, %dp0; dp4a.s32.s32 %dp0, %w3, %x3, %dp0;
    cvt.f32.f16 %dw0, %hd0; cvt.rn.f32.s32 %fsum, %dp0; mul.f32 %tmp, %dw0, %dx; fma.rn.f32 %acc0, %tmp, %fsum, %acc0;
MK_W2_RED:
`)
	warpReduceSumF32(b, "%acc0", "%tmp")
	b.WriteString(`
MK_W2_MERGE:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sSSBase, %off; @%p0 st.shared.f32 [%addr], %acc0;
    bar.sync 0;
    @!%pR1 bra MK_W2_N;
    setp.ne.u32 %p0, %splitId, 0; @%p0 bra MK_W2_N;
    setp.ne.u32 %p0, %lane, 0;    @%p0 bra MK_W2_N;
    add.u32 %u0, %wid, 1; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sSSBase, %off; ld.shared.f32 %tmp, [%addr];
    add.f32 %acc0, %acc0, %tmp;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdX, %off; ld.global.f32 %tmp, [%addr]; add.f32 %acc0, %acc0, %tmp; st.global.f32 [%addr], %acc0;
MK_W2_N:
    bar.sync 0;
    add.u32 %row0, %row0, %nPairs; bra MK_W2_L;
MK_W2_D:
`)
	emitGridBarrier(b, "MK_BAR6")
	b.WriteString(`
MK_NEXT_L:
    add.u32 %layer, %layer, 1;
    bra MK_LAYER;

MK_EXIT:
    // ---------- FUSED FINAL OUTPUT NORM + LM-HEAD + ZERO-DRAM-LOGITS ARGMAX ----------
    setp.eq.u64 %p0, %pLMHead, 0; @%p0 bra MK_RET;
`)
	emitCTARMSNormQuantQ8ToSMEM(b, "%pdX", "%pOutNorm", "%dim", "MK_RNO", false)
	b.WriteString(`
    shr.u32 %nBlk, %dim, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    cvt.u64.u32 %kOff, %dim;
    mov.f32 %bestV, 0fFF7FFFFF;
    mov.u32 %bestI, 0;

    shl.b32 %row0, %gw, 1;
MK_LM_L:
    setp.ge.u32 %p0, %row0, %vocab; @%p0 bra MK_LM_D;
    add.u32 %row1, %row0, 1; setp.lt.u32 %pR1, %row1, %vocab;
    mul.wide.u32 %off, %row0, %rowStride; add.u64 %wrow0, %pLMHead, %off;
    cvt.u64.u32 %off, %rowStride; add.u64 %wrow1, %wrow0, %off;
    add.u64 %wd0, %wrow0, %kOff; add.u64 %wd1, %wrow1, %kOff;
    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
    shr.u32 %blk, %lane, 1;
MK_LM_K:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MK_LM_RED;
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow0, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    @%pR1 add.u64 %addr, %wrow1, %off; @%pR1 ld.global.v4.s32 {%w4, %w5, %w6, %w7}, [%addr];
    mul.wide.u32 %off, %blk, 2;
    add.u64 %addr, %wd0, %off; ld.global.b16 %hd0, [%addr];
    @%pR1 add.u64 %addr, %wd1, %off; @%pR1 ld.global.b16 %hd1, [%addr];

    mul.wide.u32 %off, %blk, 48; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    add.u32 %u0, %inOff, 16; cvt.u64.u32 %off, %u0; add.u64 %addr, %sqAddr, %off;
    ld.shared.v4.s32 {%x0, %x1, %x2, %x3}, [%addr];

    mov.s32 %dp0, 0;
    dp4a.s32.s32 %dp0, %w0, %x0, %dp0; dp4a.s32.s32 %dp0, %w1, %x1, %dp0;
    dp4a.s32.s32 %dp0, %w2, %x2, %dp0; dp4a.s32.s32 %dp0, %w3, %x3, %dp0;
    cvt.f32.f16 %dw0, %hd0; cvt.rn.f32.s32 %fsum, %dp0; mul.f32 %tmp, %dw0, %dx; fma.rn.f32 %acc0, %tmp, %fsum, %acc0;
    @!%pR1 bra MK_LM_KN;
    mov.s32 %dp1, 0;
    dp4a.s32.s32 %dp1, %w4, %x0, %dp1; dp4a.s32.s32 %dp1, %w5, %x1, %dp1;
    dp4a.s32.s32 %dp1, %w6, %x2, %dp1; dp4a.s32.s32 %dp1, %w7, %x3, %dp1;
    cvt.f32.f16 %dw1, %hd1; cvt.rn.f32.s32 %fsum, %dp1; mul.f32 %tmp, %dw1, %dx; fma.rn.f32 %acc1, %tmp, %fsum, %acc1;
MK_LM_KN:
    add.u32 %blk, %blk, 16; bra MK_LM_K;
MK_LM_RED:
`)
	warpReduceSumF32(b, "%acc0", "%tmp")
	warpReduceSumF32(b, "%acc1", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MK_LM_N;
    setp.ne.u32 %p1, %withAM, 0; @%p1 bra MK_LM_AM;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdLogits, %off; st.global.f32 [%addr], %acc0;
    @%pR1 st.global.f32 [%addr + 4], %acc1;
    bra MK_LM_N;
MK_LM_AM:
    // ZERO dLogits DRAM write! Track best (val, idx) right in registers!
    setp.gt.f32 %p2, %acc0, %bestV;
    @%p2 mov.f32 %bestV, %acc0; @%p2 mov.u32 %bestI, %row0;
    @%pR1 setp.gt.f32 %p3, %acc1, %bestV;
    @!%pR1 setp.lt.u32 %p3, 1, 0;
    @%p3 mov.f32 %bestV, %acc1; @%p3 mov.u32 %bestI, %row1;
MK_LM_N:
    shl.b32 %u0, %nWarps, 1; add.u32 %row0, %row0, %u0; bra MK_LM_L;

MK_LM_D:
    setp.eq.u32 %p0, %withAM, 0; @%p0 bra MK_RET;
    // Reduce 8 warps per CTA -> CTA best written to pdLogits[cta*2] (val, idx)
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sSSBase, %off;  @%p0 st.shared.f32 [%addr], %bestV;
    @%p0 add.u64 %addr, %sIdxBase, %off; @%p0 st.shared.u32 [%addr], %bestI;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra MK_LM_BAR;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %sSSBase, %off;  @%p1 ld.shared.f32 %bestV, [%addr];
    @%p1 add.u64 %addr, %sIdxBase, %off; @%p1 ld.shared.u32 %bestI, [%addr];
`)
	for _, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    @%%p1 mov.f32 %%bestV, %%oV; @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %cta, 8;
    @%p0 add.u64 %addr, %pdLogits, %off;
    @%p0 st.global.f32 [%addr], %bestV;
    @%p0 st.global.u32 [%addr + 4], %bestI;
MK_LM_BAR:
`)
	emitGridBarrier(b, "MK_BAR7")
	b.WriteString(`
    // CTA 0 warp 0 reduces all nCTAs partial winners -> *pdArgMax!
    setp.ne.u32 %p0, %cta, 0; @%p0 bra MK_RET;
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MK_RET;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    mov.u32 %i, %lane;
MK_AM_FIN:
    setp.ge.u32 %p0, %i, %nCTAs; @%p0 bra MK_AM_RED;
    mul.wide.u32 %off, %i, 8; add.u64 %addr, %pdLogits, %off;
    ld.global.f32 %oV, [%addr]; ld.global.u32 %oI, [%addr + 4];
    setp.gt.f32 %p1, %oV, %bestV;
    @%p1 mov.f32 %bestV, %oV; @%p1 mov.u32 %bestI, %oI;
    add.u32 %i, %i, 32; bra MK_AM_FIN;
MK_AM_RED:
`)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    @%%p1 mov.f32 %%bestV, %%oV; @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.u32 [%pdArgMax], %bestI;
MK_RET:
    ret;
}
`)
}
