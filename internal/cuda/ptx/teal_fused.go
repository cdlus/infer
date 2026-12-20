package ptx

import (
	"fmt"
	"strings"
)

func emitTEALFusedKernels(b *strings.Builder) {
	emitRMSNormCompactTEALF32(b)
	emitFusedQKRoPEKVAttnF16(b)
	emitMatVecTEALQKVSplitKQ4_0(b)
	emitReduceSplitKQKVF32(b)
	emitMatVecTEALGateUpSplitKQ4_0(b)
	emitSwiGLUSplitKReduceF32(b)
	emitCompactTEALParallelF32(b)
	emitPackColQ4_0ChunkF16(b)
	emitLMHeadTEALQ4_0ArgMax(b)
}

// rmsnorm_compact_teal_f32(f32* x, f32* normW, u32* activeIdx, f32* activeVal, u32* activeCnt, f32* xDrop, u32* auxZero, u32 K, f32 eps, f32 tau, f32* rmsSlot)
// Single-CTA vectorized (v4.f32) fused RMSNorm + TEAL warp-ballot compaction (+ optional R-Sparse x_dropped) with zero global dXB traffic!
// Also zeroes auxZero[0..1] if auxZero != 0, and rolls EMA prevSS/curSS in rmsSlot[0..1] if rmsSlot != 0.
// Supports K <= 4096 (K % 4 == 0) in 16KB SMEM. Grid: (1, 1, 1), Block: (256, 1, 1)
func emitRMSNormCompactTEALF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry rmsnorm_compact_teal_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_idx,
    .param .u64 p_val,
    .param .u64 p_cnt,
    .param .u64 p_drop,
    .param .u64 p_aux,
    .param .u32 p_K,
    .param .f32 p_eps,
    .param .f32 p_tau,
    .param .u64 p_rmsSlot
) {
    .shared .align 16 .f32 s_buf[4096];
    .shared .align 16 .f32 s_ss[8];
    .shared .align 16 .u32 s_cnt[1];
    .reg .pred %p<6>, %pAct, %pHasDrop;
    .reg .u32 %tidx, %wid, %lane, %K, %j, %mask, %wCnt, %wBase, %lMask, %rank, %pos, %tot, %u0;
    .reg .u64 %px, %pw, %pidx, %pval, %pcnt, %pdrop, %paux, %prms, %off, %addr, %sBuf, %sBase, %sCntAddr;
    .reg .f32 %eps, %tau, %ss, %invRms, %v, %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %av, %dv, %thresh, %tmp;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pw, [p_w];
    ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val]; ld.param.u64 %pcnt, [p_cnt];
    ld.param.u64 %pdrop, [p_drop]; ld.param.u64 %paux, [p_aux];
    ld.param.u32 %K, [p_K]; ld.param.f32 %eps, [p_eps]; ld.param.f32 %tau, [p_tau];
    ld.param.u64 %prms, [p_rmsSlot];
    setp.ne.u64 %pHasDrop, %pdrop, 0;

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    mov.u64 %sBuf, s_buf; mov.u64 %sBase, s_ss; mov.u64 %sCntAddr, s_cnt;

    setp.eq.u32 %p0, %tidx, 0; setp.ne.and.u64 %p0, %paux, 0, %p0;
    @%p0 st.global.u32 [%paux], 0;
    @%p0 st.global.u32 [%paux + 4], 0;

    // Self-updating EMA RMS slot rollover for zero-launch inline Wo/W2 compaction!
    setp.eq.u32 %p0, %tidx, 0; setp.ne.and.u64 %p0, %prms, 0, %p0;
    @!%p0 bra RCT_RMS_D;
    ld.global.f32 %v, [%prms];
    ld.global.f32 %tmp, [%prms + 4];
    setp.gt.f32 %p1, %tmp, 0f00000000;
    @!%p1 bra RCT_RMS_Z;
    setp.gt.f32 %p2, %v, 0f00000000;
    @%p2 add.f32 %tmp, %v, %tmp;
    @%p2 mul.f32 %tmp, %tmp, 0f3F000000;
    st.global.f32 [%prms], %tmp;
RCT_RMS_Z:
    st.global.u32 [%prms + 4], 0;
RCT_RMS_D:

    // Pass 1: Vectorized 128-bit load x -> s_buf & compute sum(x^2)
    mov.f32 %ss, 0f00000000;
    shl.b32 %j, %tidx, 2;
RCT_P1:
    setp.ge.u32 %p0, %j, %K; @%p0 bra RCT_P1D;
    mul.wide.u32 %off, %j, 4;
    add.u64 %addr, %px, %off;   ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %sBuf, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    fma.rn.f32 %ss, %v0, %v0, %ss;
    fma.rn.f32 %ss, %v1, %v1, %ss;
    fma.rn.f32 %ss, %v2, %v2, %ss;
    fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %j, %j, 1024; bra RCT_P1;
RCT_P1D:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %ss;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra RCT_W1;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %ss, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %addr, %sBase, %off; @%p1 ld.shared.f32 %ss, [%addr];
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f32.u32 %tmp, %K; @%p1 div.rn.f32 %ss, %ss, %tmp;
    @%p1 add.f32 %ss, %ss, %eps; @%p1 rsqrt.approx.f32 %invRms, %ss;
    @%p1 st.shared.f32 [%sBase], %invRms;
RCT_W1:
    bar.sync 0;
    ld.shared.f32 %invRms, [%sBase];

    // Pass 2: Vectorized 128-bit normalize in SMEM (v = x * invRms * normW) & compute post-norm sum(v^2)
    mov.f32 %ss, 0f00000000;
    shl.b32 %j, %tidx, 2;
RCT_P2:
    setp.ge.u32 %p0, %j, %K; @%p0 bra RCT_P2D;
    mul.wide.u32 %off, %j, 4;
    add.u64 %addr, %sBuf, %off; ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pw, %off;   ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    mul.f32 %v0, %v0, %invRms; mul.f32 %v0, %v0, %w0;
    mul.f32 %v1, %v1, %invRms; mul.f32 %v1, %v1, %w1;
    mul.f32 %v2, %v2, %invRms; mul.f32 %v2, %v2, %w2;
    mul.f32 %v3, %v3, %invRms; mul.f32 %v3, %v3, %w3;
    add.u64 %addr, %sBuf, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    fma.rn.f32 %ss, %v0, %v0, %ss;
    fma.rn.f32 %ss, %v1, %v1, %ss;
    fma.rn.f32 %ss, %v2, %v2, %ss;
    fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %j, %j, 1024; bra RCT_P2;
RCT_P2D:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %ss;
    setp.eq.u32 %p1, %tidx, 0; @%p1 st.shared.u32 [%sCntAddr], 0;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra RCT_W2;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %ss, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %addr, %sBase, %off; @%p1 ld.shared.f32 %ss, [%addr];
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f32.u32 %tmp, %K; @%p1 div.rn.f32 %ss, %ss, %tmp;
    @%p1 sqrt.approx.f32 %ss, %ss; @%p1 mul.f32 %thresh, %ss, %tau;
    @%p1 st.shared.f32 [%sBase], %thresh;
RCT_W2:
    bar.sync 0;
    ld.shared.f32 %thresh, [%sBase];
    mov.u32 %u0, 1; shl.b32 %lMask, %u0, %lane; sub.u32 %lMask, %lMask, 1;

    // Pass 3: Warp-ballot compaction from SMEM -> L2 dActiveIdx/dActiveVal (+ dDropped if R-Sparse)
    mov.u32 %j, %tidx;
RCT_C:
    sub.u32 %u0, %j, %lane;
    setp.ge.u32 %p0, %u0, %K; @%p0 bra RCT_DONE;
    setp.lt.u32 %p1, %j, %K;
    mov.f32 %v, 0f00000000;
    @%p1 mul.wide.u32 %off, %j, 4;
    @%p1 add.u64 %addr, %sBuf, %off; @%p1 ld.shared.f32 %v, [%addr];
    abs.f32 %av, %v;
    setp.gt.and.f32 %pAct, %av, %thresh, %p1;

    and.pred %p4, %pHasDrop, %p1;
    @%p4 selp.f32 %dv, 0f00000000, %v, %pAct;
    @%p4 add.u64 %addr, %pdrop, %off; @%p4 st.global.f32 [%addr], %dv;

    vote.sync.ballot.b32 %mask, %pAct, 0xffffffff;
    setp.eq.u32 %p2, %mask, 0; @%p2 bra RCT_CN;
    popc.b32 %wCnt, %mask;
    mov.u32 %wBase, 0;
    setp.eq.u32 %p3, %lane, 0;
    @%p3 atom.shared.add.u32 %wBase, [%sCntAddr], %wCnt;
    shfl.sync.idx.b32 %wBase, %wBase, 0, 31, 0xffffffff;

    @%pAct and.b32 %u0, %mask, %lMask;
    @%pAct popc.b32 %rank, %u0;
    @%pAct add.u32 %pos, %wBase, %rank;
    @%pAct mul.wide.u32 %off, %pos, 4;
    @%pAct add.u64 %addr, %pidx, %off; @%pAct st.global.u32 [%addr], %j;
    @%pAct add.u64 %addr, %pval, %off; @%pAct st.global.f32 [%addr], %v;
RCT_CN:
    add.u32 %j, %j, 256; bra RCT_C;
RCT_DONE:
    bar.sync 0;
    setp.eq.u32 %p0, %tidx, 0;
    @%p0 ld.shared.u32 %tot, [%sCntAddr];
    @%p0 st.global.u32 [%pcnt], %tot;
    ret;
}
`)
}

// fused_qk_rope_kv_attn_f16: Fuses optional QK-Norm + RoPE + F16 KV-Store + 8-Warp f16x2 FlashDecode
// into ONE single ultra-lean launch (replaces 4-6 launches/layer = 108-180 launches/token!).
// Grid: (nHeads, 1, 1), Block: (32, 8, 1)
func emitFusedQKRoPEKVAttnF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry fused_qk_rope_kv_attn_f16(
    .param .u64 p_dQ,
    .param .u64 p_dK,
    .param .u64 p_dV,
    .param .u64 p_qNorm,
    .param .u64 p_kNorm,
    .param .u64 p_ropeCos,
    .param .u64 p_ropeSin,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_dAttnOut,
    .param .u64 p_dCtrl,
    .param .u64 p_aux,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_rotDim,
    .param .u32 p_maxSeq,
    .param .u32 p_neox,
    .param .f32 p_eps,
    .param .f32 p_attnScale,
    .param .u64 p_idx,
    .param .u64 p_val,
    .param .u64 p_rmsSlot,
    .param .f32 p_tauWo
) {
    // 6.4 KB SMEM: s_buf[0..511]=Q, [512..1023]=K, [1024..1279]=K_cur(f16), [1280..1535]=V_cur(f16), [2048..6271]=8-warp merge
    .shared .align 16 .b8 s_buf[6400];
    .reg .pred %p<5>, %pIsKVW, %pa0, %pa1, %pa2, %pa3;
    .reg .b16 %hd0, %hd1, %hk, %hv;
    .reg .b32 %hq01, %hq23, %hk01, %hk23;
    .reg .u32 %lane, %wid, %cta, %nHeads, %nKV, %hd, %rotDim, %maxSeq, %neox, %kvDim;
    .reg .u32 %pos, %seqLen, %slot, %gqa, %kvh, %halfR, %i, %rIdx, %dIdx, %t, %u0, %u1;
    .reg .u32 %m0, %m1, %m2, %m3, %c0, %c1, %c2, %c3, %wCnt, %wBase, %lMask, %gIdx;
    .reg .u64 %pdQ, %pdK, %pdV, %pqNorm, %pkNorm, %pCos, %pSin, %pkc, %pvc, %pdAttn, %pCtrl, %pAux, %pidx, %pval, %prms;
    .reg .u64 %sBuf, %sAddr, %pout, %cosP, %sinP, %kvRowStride, %hOff, %kBase, %vBase, %off, %addr;
    .reg .f32 %eps, %attnScale, %tauWo, %ss, %invRms, %v, %wv, %v0, %v1, %cVal, %sVal, %e, %tmp;
    .reg .f32 %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %k0, %k1, %k2, %k3, %m, %l, %mNew, %eOld, %eNew, %dot;

    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pdK, [p_dK]; ld.param.u64 %pdV, [p_dV];
    ld.param.u64 %pqNorm, [p_qNorm]; ld.param.u64 %pkNorm, [p_kNorm];
    ld.param.u64 %pCos, [p_ropeCos]; ld.param.u64 %pSin, [p_ropeSin];
    ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u64 %pdAttn, [p_dAttnOut]; ld.param.u64 %pCtrl, [p_dCtrl]; ld.param.u64 %pAux, [p_aux];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rotDim, [p_rotDim];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %neox, [p_neox];
    ld.param.f32 %eps, [p_eps]; ld.param.f32 %attnScale, [p_attnScale];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y; mov.u32 %cta, %ctaid.x;
    mov.u64 %sBuf, s_buf;
    ld.global.u32 %pos, [%pCtrl + 4];
    ld.global.u32 %seqLen, [%pCtrl + 8];
    rem.u32 %slot, %pos, %maxSeq;

    div.u32 %gqa, %nHeads, %nKV;
    div.u32 %kvh, %cta, %gqa;
    rem.u32 %u0, %cta, %gqa;
    setp.eq.u32 %pIsKVW, %u0, 0;
    mul.lo.u32 %kvDim, %nKV, %hd;
    mul.wide.u32 %kvRowStride, %kvDim, 2;
    shr.u32 %halfR, %rotDim, 1;
    mul.wide.u32 %off, %pos, %halfR; shl.b64 %off, %off, 2;
    add.u64 %cosP, %pCos, %off; add.u64 %sinP, %pSin, %off;

    // Warp 0: Q-Norm + RoPE -> s_buf[0..511]
    setp.ne.u32 %p0, %wid, 0; @%p0 bra FRK_W1;
    mul.wide.u32 %off, %cta, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdQ, %off;
    setp.eq.u64 %p1, %pqNorm, 0; @%p1 bra FRK_QC;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
FRK_QN_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FRK_QN_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra FRK_QN_SS;
FRK_QN_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
FRK_QN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FRK_QR;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off;   ld.global.f32 %v, [%addr];
    add.u64 %addr, %pqNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sBuf, %off;   st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FRK_QN_WR;
FRK_QC:
    mov.u32 %i, %lane;
FRK_QC_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FRK_QR;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBuf, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FRK_QC_L;
FRK_QR:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
FRK_QR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra FRK_SYNC;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBuf, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBuf, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBuf, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBuf, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra FRK_QR_L;

FRK_W1:
    setp.ne.u32 %p0, %wid, 1; @%p0 bra FRK_SYNC;
    add.u64 %sAddr, %sBuf, 512;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdK, %off;
    setp.eq.u64 %p1, %pkNorm, 0; @%p1 bra FRK_KC;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
FRK_KN_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FRK_KN_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra FRK_KN_SS;
FRK_KN_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
FRK_KN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FRK_KR;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off;   ld.global.f32 %v, [%addr];
    add.u64 %addr, %pkNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sAddr, %off;  st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FRK_KN_WR;
FRK_KC:
    mov.u32 %i, %lane;
FRK_KC_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FRK_KR;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off;  ld.global.f32 %v, [%addr];
    add.u64 %addr, %sAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FRK_KC_L;
FRK_KR:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
FRK_KR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra FRK_KVS;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sAddr, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sAddr, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sAddr, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sAddr, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra FRK_KR_L;
FRK_KVS:
    bar.warp.sync 0xffffffff;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    add.u64 %kBase, %pkc, %off; add.u64 %kBase, %kBase, %hOff;
    add.u64 %vBase, %pvc, %off; add.u64 %vBase, %vBase, %hOff;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdV, %off;
    mov.u32 %i, %lane;
FRK_KVS_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FRK_SYNC;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sAddr, %off; ld.shared.f32 %v0, [%addr]; cvt.rn.f16.f32 %hk, %v0;
    add.u64 %addr, %pout, %off;  ld.global.f32 %v1, [%addr]; cvt.rn.f16.f32 %hv, %v1;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %sBuf, 1024; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hk;
    add.u64 %addr, %sBuf, 1280; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hv;
    @%pIsKVW add.u64 %addr, %kBase, %off; @%pIsKVW st.global.b16 [%addr], %hk;
    @%pIsKVW add.u64 %addr, %vBase, %off; @%pIsKVW st.global.b16 [%addr], %hv;
    add.u32 %i, %i, 32; bra FRK_KVS_L;

FRK_SYNC:
    bar.sync 0;
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %p2, %dIdx, %hd;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sBuf, %off;
    @%p2 ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    cvt.rn.f16.f32 %hd0, %q0; cvt.rn.f16.f32 %hd1, %q1; mov.b32 %hq01, {%hd0, %hd1};
    cvt.rn.f16.f32 %hk,  %q2; cvt.rn.f16.f32 %hv,  %q3; mov.b32 %hq23, {%hk,  %hv};

    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %t, %wid;
FRK_AT_L:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra FRK_AT_M;
    rem.u32 %u0, %t, %maxSeq;
    setp.eq.u32 %p3, %u0, %slot;
    cvt.u64.u32 %off, %u0; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    mov.f32 %dot, 0f00000000;
    @!%p2 bra FRK_AT_R;
    mul.wide.u32 %kBase, %dIdx, 2;
    @%p3 add.u64 %addr, %sBuf, 1024; @%p3 add.u64 %addr, %addr, %kBase;
    @%p3 ld.shared.v2.b32 {%hk01, %hk23}, [%addr];
    @!%p3 add.u64 %kBase, %kBase, %off;
    @!%p3 add.u64 %addr, %pkc, %kBase;
    @!%p3 ld.global.v2.b32 {%hk01, %hk23}, [%addr];
    mul.f16x2 %hk01, %hq01, %hk01;
    fma.rn.f16x2 %hk01, %hq23, %hk23, %hk01;
    mov.b32 {%hd0, %hd1}, %hk01;
    cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1;
    add.f32 %dot, %k0, %k1;
FRK_AT_R:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    mul.f32 %dot, %dot, %attnScale;
    max.f32 %mNew, %m, %dot;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %dot, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    fma.rn.f32 %l, %l, %eOld, %eNew;
    mov.f32 %m, %mNew;
    @!%p2 bra FRK_AT_N;
    @%p3 add.u64 %addr, %sBuf, 1280; @%p3 add.u64 %addr, %addr, %kBase;
    @%p3 ld.shared.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    @!%p3 add.u64 %addr, %pvc, %kBase;
    @!%p3 ld.global.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1; cvt.f32.f16 %k2, %hk; cvt.f32.f16 %k3, %hv;
    mul.f32 %o0, %o0, %eOld; fma.rn.f32 %o0, %eNew, %k0, %o0;
    mul.f32 %o1, %o1, %eOld; fma.rn.f32 %o1, %eNew, %k1, %o1;
    mul.f32 %o2, %o2, %eOld; fma.rn.f32 %o2, %eNew, %k2, %o2;
    mul.f32 %o3, %o3, %eOld; fma.rn.f32 %o3, %eNew, %k3, %o3;
FRK_AT_N:
    add.u32 %t, %t, 8; bra FRK_AT_L;

FRK_AT_M:
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sBuf, 2048; add.u64 %sAddr, %sAddr, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sAddr], %m;
    @%p0 st.shared.f32 [%sAddr + 4], %l;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 st.shared.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra FRK_EXIT;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %i, 0;
FRK_M_L:
    setp.ge.u32 %p0, %i, 8; @%p0 bra FRK_M_WR;
    mul.wide.u32 %off, %i, 528; add.u64 %sAddr, %sBuf, 2048; add.u64 %sAddr, %sAddr, %off;
    ld.shared.f32 %v0, [%sAddr]; ld.shared.f32 %v1, [%sAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra FRK_M_N;
    max.f32 %mNew, %m, %v0;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    mul.f32 %tmp, %v1, %eNew; fma.rn.f32 %l, %l, %eOld, %tmp;
    mov.f32 %m, %mNew;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    @%p2 mul.f32 %o0, %o0, %eOld; @%p2 fma.rn.f32 %o0, %eNew, %k0, %o0;
    @%p2 mul.f32 %o1, %o1, %eOld; @%p2 fma.rn.f32 %o1, %eNew, %k1, %o1;
    @%p2 mul.f32 %o2, %o2, %eOld; @%p2 fma.rn.f32 %o2, %eNew, %k2, %o2;
    @%p2 mul.f32 %o3, %o3, %eOld; @%p2 fma.rn.f32 %o3, %eNew, %k3, %o3;
FRK_M_N:
    add.u32 %i, %i, 1; bra FRK_M_L;
FRK_M_WR:
    rcp.approx.f32 %tmp, %l;
    mul.f32 %o0, %o0, %tmp; mul.f32 %o1, %o1, %tmp; mul.f32 %o2, %o2, %tmp; mul.f32 %o3, %o3, %tmp;
    ld.param.u64 %prms, [p_rmsSlot];
    setp.ne.u64 %p0, %prms, 0; @%p0 bra FRK_INLINE_COMP;

    @%p2 mul.wide.u32 %off, %cta, %hd; @%p2 shl.b64 %off, %off, 2; @%p2 add.u64 %pout, %pdAttn, %off;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %pout, %off;
    @%p2 st.global.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    // Optionally fuse sum(dAttnOut^2) into p_aux[0] for parallel CompWo (0 extra launches!)
    setp.eq.u64 %p0, %pAux, 0; @%p0 bra FRK_EXIT;
    mov.f32 %ss, 0f00000000;
    @%p2 fma.rn.f32 %ss, %o0, %o0, %ss;
    @%p2 fma.rn.f32 %ss, %o1, %o1, %ss;
    @%p2 fma.rn.f32 %ss, %o2, %o2, %ss;
    @%p2 fma.rn.f32 %ss, %o3, %o3, %ss;
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 red.global.add.f32 [%pAux], %ss;
    bra FRK_EXIT;

FRK_INLINE_COMP:
    // Zero-launch inline TEAL compaction directly from registers -> dActiveIdx/dActiveVal!
    // Eliminates both global dAttnOut write AND the separate CompWo launch (36 launches/tok)!
    mov.f32 %ss, 0f00000000;
    @%p2 fma.rn.f32 %ss, %o0, %o0, %ss;
    @%p2 fma.rn.f32 %ss, %o1, %o1, %ss;
    @%p2 fma.rn.f32 %ss, %o2, %o2, %ss;
    @%p2 fma.rn.f32 %ss, %o3, %o3, %ss;
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 red.global.add.f32 [%prms + 4], %ss;

    ld.global.f32 %v, [%prms];
    ld.param.f32 %tauWo, [p_tauWo];
    mul.lo.u32 %u0, %nHeads, %hd; cvt.rn.f32.u32 %tmp, %u0;
    div.rn.f32 %v, %v, %tmp; sqrt.approx.f32 %v, %v; mul.f32 %v, %v, %tauWo;

    abs.f32 %tmp, %o0; setp.gt.and.f32 %pa0, %tmp, %v, %p2;
    abs.f32 %tmp, %o1; setp.gt.and.f32 %pa1, %tmp, %v, %p2;
    abs.f32 %tmp, %o2; setp.gt.and.f32 %pa2, %tmp, %v, %p2;
    abs.f32 %tmp, %o3; setp.gt.and.f32 %pa3, %tmp, %v, %p2;

    vote.sync.ballot.b32 %m0, %pa0, 0xffffffff; popc.b32 %c0, %m0;
    vote.sync.ballot.b32 %m1, %pa1, 0xffffffff; popc.b32 %c1, %m1;
    vote.sync.ballot.b32 %m2, %pa2, 0xffffffff; popc.b32 %c2, %m2;
    vote.sync.ballot.b32 %m3, %pa3, 0xffffffff; popc.b32 %c3, %m3;

    add.u32 %wCnt, %c0, %c1; add.u32 %wCnt, %wCnt, %c2; add.u32 %wCnt, %wCnt, %c3;
    setp.eq.u32 %p0, %wCnt, 0; @%p0 bra FRK_EXIT;

    mov.u32 %wBase, 0;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 atom.global.add.u32 %wBase, [%pAux + 4], %wCnt;
    shfl.sync.idx.b32 %wBase, %wBase, 0, 31, 0xffffffff;

    ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val];
    mov.u32 %u0, 1; shl.b32 %lMask, %u0, %lane; sub.u32 %lMask, %lMask, 1;
    mad.lo.u32 %gIdx, %cta, %hd, %dIdx;

    @%pa0 and.b32 %u0, %m0, %lMask; @%pa0 popc.b32 %u1, %u0; @%pa0 add.u32 %u1, %wBase, %u1;
    @%pa0 mul.wide.u32 %off, %u1, 4;
    @%pa0 add.u64 %addr, %pidx, %off; @%pa0 st.global.u32 [%addr], %gIdx;
    @%pa0 add.u64 %addr, %pval, %off; @%pa0 st.global.f32 [%addr], %o0;
    add.u32 %wBase, %wBase, %c0; add.u32 %gIdx, %gIdx, 1;

    @%pa1 and.b32 %u0, %m1, %lMask; @%pa1 popc.b32 %u1, %u0; @%pa1 add.u32 %u1, %wBase, %u1;
    @%pa1 mul.wide.u32 %off, %u1, 4;
    @%pa1 add.u64 %addr, %pidx, %off; @%pa1 st.global.u32 [%addr], %gIdx;
    @%pa1 add.u64 %addr, %pval, %off; @%pa1 st.global.f32 [%addr], %o1;
    add.u32 %wBase, %wBase, %c1; add.u32 %gIdx, %gIdx, 1;

    @%pa2 and.b32 %u0, %m2, %lMask; @%pa2 popc.b32 %u1, %u0; @%pa2 add.u32 %u1, %wBase, %u1;
    @%pa2 mul.wide.u32 %off, %u1, 4;
    @%pa2 add.u64 %addr, %pidx, %off; @%pa2 st.global.u32 [%addr], %gIdx;
    @%pa2 add.u64 %addr, %pval, %off; @%pa2 st.global.f32 [%addr], %o2;
    add.u32 %wBase, %wBase, %c2; add.u32 %gIdx, %gIdx, 1;

    @%pa3 and.b32 %u0, %m3, %lMask; @%pa3 popc.b32 %u1, %u0; @%pa3 add.u32 %u1, %wBase, %u1;
    @%pa3 mul.wide.u32 %off, %u1, 4;
    @%pa3 add.u64 %addr, %pidx, %off; @%pa3 st.global.u32 [%addr], %gIdx;
    @%pa3 add.u64 %addr, %pval, %off; @%pa3 st.global.f32 [%addr], %o3;
FRK_EXIT:
    ret;
}
`)
}

// matvec_teal_qkv_splitk_q4_0: 100%-Occupancy (8 CTAs/SM = 1,280 warps!) 256-Row/CTA Full-128B-Cacheline
// Unified Split-K Column-Sparse Q+K+V MatVec using Marlin lop3+f16x2 SIMD and 4KB FP32 SMEM reduction!
// Replaces dense QKV (2.21ms on Qwen3-4B) with a single sparse launch writing atomic-free L2 partials to p_part!
// Grid: ((qDim + 2*kvDim)/256, splitK, 1), Block: (32, 4, 1)
func emitMatVecTEALQKVSplitKQ4_0(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_teal_qkv_splitk_q4_0(
    .param .u64 p_qq, .param .u64 p_dq,
    .param .u64 p_qk, .param .u64 p_dk,
    .param .u64 p_qv, .param .u64 p_dv,
    .param .u64 p_idx, .param .u64 p_val, .param .u64 p_cnt,
    .param .u64 p_part,
    .param .u32 p_qDim,
    .param .u32 p_kvDim
) {
    // 4 warps x 256 rows x f32 = 4,096B SMEM (8 CTAs/SM = 100% Turing occupancy!)
    .shared .align 16 .f32 s_acc[1024];
    .reg .pred %p<3>;
    .reg .b16 %hd0, %hd1, %ht0, %ht1;
    .reg .u32 %lane, %wid, %gBase, %rBase, %r0, %qDim, %kvDim, %qkDim, %totQKV, %M, %mHalf, %mBlk;
    .reg .u32 %splitK, %skIdx, %cnt, %i, %i1, %stride, %stride2, %j0, %j1, %qw0, %qw1, %q, %u0;
    .reg .b32 %cMask, %cExp, %cSub, %hxvd0, %hxvd1, %h0, %h1, %h2, %h3, %ha0, %ha1, %ha2, %ha3;
    .reg .u64 %pq, %pd, %pidx, %pval, %pcnt, %ppart, %qBase, %dBase, %sAddr, %off, %addr;
    .reg .f32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %xv0, %xv1, %dw0, %dw1, %xvd0, %xvd1, %t0, %t1, %t2, %t3;

    ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val]; ld.param.u64 %pcnt, [p_cnt];
    ld.param.u64 %ppart, [p_part];
    ld.param.u32 %qDim, [p_qDim]; ld.param.u32 %kvDim, [p_kvDim];
    add.u32 %qkDim, %qDim, %kvDim;
    add.u32 %totQKV, %qkDim, %kvDim;

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %gBase, %u0, 8; // global row tile base (multiple of 256)

    // Select Q, K, or V matrix for this 256-row CTA tile (zero intra-CTA divergence!)
    setp.lt.u32 %p0, %gBase, %qDim; @%p0 bra MTQKVS_Q;
    setp.lt.u32 %p1, %gBase, %qkDim; @%p1 bra MTQKVS_K;
    ld.param.u64 %pq, [p_qv]; ld.param.u64 %pd, [p_dv];
    mov.u32 %M, %kvDim; sub.u32 %rBase, %gBase, %qkDim;
    bra MTQKVS_GO;
MTQKVS_K:
    ld.param.u64 %pq, [p_qk]; ld.param.u64 %pd, [p_dk];
    mov.u32 %M, %kvDim; sub.u32 %rBase, %gBase, %qDim;
    bra MTQKVS_GO;
MTQKVS_Q:
    ld.param.u64 %pq, [p_qq]; ld.param.u64 %pd, [p_dq];
    mov.u32 %M, %qDim; mov.u32 %rBase, %gBase;

MTQKVS_GO:
    shr.u32 %mHalf, %M, 1; shr.u32 %mBlk, %M, 5;
    shr.u32 %u0, %rBase, 1; shl.b32 %q, %lane, 2; add.u32 %u0, %u0, %q; cvt.u64.u32 %off, %u0;
    add.u64 %qBase, %pq, %off;
    shr.u32 %u0, %rBase, 5; shr.u32 %q, %lane, 2; add.u32 %u0, %u0, %q;
    shl.b32 %u0, %u0, 1; cvt.u64.u32 %off, %u0;
    add.u64 %dBase, %pd, %off;

    ld.global.u32 %cnt, [%pcnt];
    mov.u32 %splitK, %nctaid.y; mov.u32 %skIdx, %ctaid.y;
    shl.b32 %stride, %splitK, 2; shl.b32 %stride2, %stride, 1;
    shl.b32 %i, %skIdx, 2; add.u32 %i, %i, %wid;

    mov.b32 %cMask, 0x000F000F; mov.b32 %cExp, 0x64006400; mov.b32 %cSub, 0x64086408;
    mov.b32 %ha0, 0; mov.b32 %ha1, 0; mov.b32 %ha2, 0; mov.b32 %ha3, 0;

MTQKVS_L2:
    add.u32 %i1, %i, %stride;
    setp.ge.u32 %p0, %i1, %cnt; @%p0 bra MTQKVS_LT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %i1, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j1, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv1, [%addr];

    mul.wide.u32 %off, %j0, %mHalf; add.u64 %addr, %qBase, %off; ld.global.u32 %qw0, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1; add.u64 %addr, %dBase, %off; ld.global.b16 %hd0, [%addr];
    mul.wide.u32 %off, %j1, %mHalf; add.u64 %addr, %qBase, %off; ld.global.u32 %qw1, [%addr];
    mul.wide.u32 %off, %j1, %mBlk; shl.b64 %off, %off, 1; add.u64 %addr, %dBase, %off; ld.global.b16 %hd1, [%addr];

    cvt.f32.f16 %dw0, %hd0; mul.f32 %xvd0, %xv0, %dw0; cvt.rn.f16.f32 %ht0, %xvd0; mov.b32 %hxvd0, {%ht0, %ht0};
    cvt.f32.f16 %dw1, %hd1; mul.f32 %xvd1, %xv1, %dw1; cvt.rn.f16.f32 %ht1, %xvd1; mov.b32 %hxvd1, {%ht1, %ht1};

    lop3.b32 %h0, %qw0, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %ha0, %hxvd0, %h0, %ha0; fma.rn.f16x2 %ha1, %hxvd0, %h1, %ha1;
    fma.rn.f16x2 %ha2, %hxvd0, %h2, %ha2; fma.rn.f16x2 %ha3, %hxvd0, %h3, %ha3;

    lop3.b32 %h0, %qw1, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %ha0, %hxvd1, %h0, %ha0; fma.rn.f16x2 %ha1, %hxvd1, %h1, %ha1;
    fma.rn.f16x2 %ha2, %hxvd1, %h2, %ha2; fma.rn.f16x2 %ha3, %hxvd1, %h3, %ha3;

    add.u32 %i, %i, %stride2; bra MTQKVS_L2;

MTQKVS_LT:
    setp.ge.u32 %p0, %i, %cnt; @%p0 bra MTQKVS_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %j0, %mHalf; add.u64 %addr, %qBase, %off; ld.global.u32 %qw0, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1; add.u64 %addr, %dBase, %off; ld.global.b16 %hd0, [%addr];
    cvt.f32.f16 %dw0, %hd0; mul.f32 %xvd0, %xv0, %dw0; cvt.rn.f16.f32 %ht0, %xvd0; mov.b32 %hxvd0, {%ht0, %ht0};
    lop3.b32 %h0, %qw0, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %ha0, %hxvd0, %h0, %ha0; fma.rn.f16x2 %ha1, %hxvd0, %h1, %ha1;
    fma.rn.f16x2 %ha2, %hxvd0, %h2, %ha2; fma.rn.f16x2 %ha3, %hxvd0, %h3, %ha3;

MTQKVS_DONE:
    mov.b32 {%ht0, %ht1}, %ha0; cvt.f32.f16 %a0, %ht0; cvt.f32.f16 %a4, %ht1;
    mov.b32 {%ht0, %ht1}, %ha1; cvt.f32.f16 %a1, %ht0; cvt.f32.f16 %a5, %ht1;
    mov.b32 {%ht0, %ht1}, %ha2; cvt.f32.f16 %a2, %ht0; cvt.f32.f16 %a6, %ht1;
    mov.b32 {%ht0, %ht1}, %ha3; cvt.f32.f16 %a3, %ht0; cvt.f32.f16 %a7, %ht1;

    mov.u64 %sAddr, s_acc;
    shl.b32 %u0, %wid, 10; shl.b32 %q, %lane, 5; add.u32 %u0, %u0, %q;
    cvt.u64.u32 %off, %u0; add.u64 %sAddr, %sAddr, %off;
    st.shared.v4.f32 [%sAddr], {%a0, %a1, %a2, %a3};
    st.shared.v4.f32 [%sAddr + 16], {%a4, %a5, %a6, %a7};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTQKVS_EXIT;
`)
	for w := 1; w < 4; w++ {
		wOff := w * 1024
		fmt.Fprintf(b, `    ld.shared.v4.f32 {%%t0, %%t1, %%t2, %%t3}, [%%sAddr + %d];
    add.f32 %%a0, %%a0, %%t0; add.f32 %%a1, %%a1, %%t1; add.f32 %%a2, %%a2, %%t2; add.f32 %%a3, %%a3, %%t3;
    ld.shared.v4.f32 {%%t0, %%t1, %%t2, %%t3}, [%%sAddr + %d];
    add.f32 %%a4, %%a4, %%t0; add.f32 %%a5, %%a5, %%t1; add.f32 %%a6, %%a6, %%t2; add.f32 %%a7, %%a7, %%t3;
`, wOff, wOff+16)
	}
	b.WriteString(`
    shl.b32 %u0, %lane, 3; add.u32 %r0, %gBase, %u0;
    mad.lo.u32 %u0, %skIdx, %totQKV, %r0; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %ppart, %off;
    st.global.v4.f32 [%addr],      {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%addr + 16], {%a4, %a5, %a6, %a7};
MTQKVS_EXIT:
    ret;
}
`)
}

// reduce_splitk_qkv_f32: Reduces splitK L2 partials of Q/K/V, adds optional biases & R-Sparse U*z,
// and writes final contiguous dQ, dK, dV vectors!
// Grid: ((qDim + 2*kvDim)/256, 1, 1), Block: (256, 1, 1)
func emitReduceSplitKQKVF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry reduce_splitk_qkv_f32(
    .param .u64 p_part,
    .param .u64 p_dQ, .param .u64 p_dK, .param .u64 p_dV,
    .param .u64 p_bq, .param .u64 p_bk, .param .u64 p_bv,
    .param .u64 p_uq, .param .u64 p_uk, .param .u64 p_uv,
    .param .u64 p_z,     // [z_q: 0..63, z_k: 64..127, z_v: 128..191]
    .param .u32 p_qDim,
    .param .u32 p_kvDim,
    .param .u32 p_splitK,
    .param .u32 p_rank
) {
    .shared .align 16 .f32 s_z[64];
    .reg .pred %p<4>;
    .reg .b16 %hu;
    .reg .u32 %tidx, %gBase, %gRow, %row, %qDim, %kvDim, %qkDim, %totQKV, %M, %splitK, %rank, %s, %u0;
    .reg .u64 %ppart, %pout, %pbias, %pu, %pz, %sZ, %off, %addr;
    .reg .f32 %acc, %tmp, %zv, %uv;

    ld.param.u64 %ppart, [p_part]; ld.param.u64 %pz, [p_z];
    ld.param.u32 %qDim, [p_qDim]; ld.param.u32 %kvDim, [p_kvDim];
    ld.param.u32 %splitK, [p_splitK]; ld.param.u32 %rank, [p_rank];
    add.u32 %qkDim, %qDim, %kvDim;
    add.u32 %totQKV, %qkDim, %kvDim;

    mov.u32 %tidx, %tid.x;
    mov.u32 %u0, %ctaid.x; shl.b32 %gBase, %u0, 8;
    add.u32 %gRow, %gBase, %tidx;

    setp.lt.u32 %p0, %gBase, %qDim; @%p0 bra RQKV_Q;
    setp.lt.u32 %p1, %gBase, %qkDim; @%p1 bra RQKV_K;
    ld.param.u64 %pout, [p_dV]; ld.param.u64 %pbias, [p_bv]; ld.param.u64 %pu, [p_uv];
    add.u64 %pz, %pz, 512; // z_v at slot 128
    mov.u32 %M, %kvDim; sub.u32 %row, %gRow, %qkDim;
    bra RQKV_GO;
RQKV_K:
    ld.param.u64 %pout, [p_dK]; ld.param.u64 %pbias, [p_bk]; ld.param.u64 %pu, [p_uk];
    add.u64 %pz, %pz, 256; // z_k at slot 64
    mov.u32 %M, %kvDim; sub.u32 %row, %gRow, %qDim;
    bra RQKV_GO;
RQKV_Q:
    ld.param.u64 %pout, [p_dQ]; ld.param.u64 %pbias, [p_bq]; ld.param.u64 %pu, [p_uq];
    mov.u32 %M, %qDim; mov.u32 %row, %gRow;

RQKV_GO:
    mov.u64 %sZ, s_z;
    setp.gt.u32 %p0, %rank, 0; setp.ne.and.u64 %p0, %pu, 0, %p0;
    @!%p0 bra RQKV_NOZ;
    setp.lt.u32 %p1, %tidx, %rank;
    @%p1 mul.wide.u32 %off, %tidx, 4;
    @%p1 add.u64 %addr, %pz, %off; @%p1 ld.global.f32 %zv, [%addr];
    @%p1 add.u64 %addr, %sZ, %off; @%p1 st.shared.f32 [%addr], %zv;
    bar.sync 0;
RQKV_NOZ:
    setp.ge.u32 %p1, %row, %M; @%p1 bra RQKV_EXIT;
    mov.f32 %acc, 0f00000000;
    mov.u32 %s, 0;
RQKV_SL:
    setp.ge.u32 %p2, %s, %splitK; @%p2 bra RQKV_RS;
    mad.lo.u32 %u0, %s, %totQKV, %gRow; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %ppart, %off; ld.global.f32 %tmp, [%addr]; add.f32 %acc, %acc, %tmp;
    add.u32 %s, %s, 1; bra RQKV_SL;

RQKV_RS:
    @!%p0 bra RQKV_BIAS;
    mov.u32 %s, 0;
RQKV_RSL:
    setp.ge.u32 %p2, %s, %rank; @%p2 bra RQKV_BIAS;
    mad.lo.u32 %u0, %s, %M, %row; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %pu, %off; ld.global.b16 %hu, [%addr]; cvt.f32.f16 %uv, %hu;
    mul.wide.u32 %off, %s, 4; add.u64 %addr, %sZ, %off; ld.shared.f32 %zv, [%addr];
    fma.rn.f32 %acc, %uv, %zv, %acc;
    add.u32 %s, %s, 1; bra RQKV_RSL;

RQKV_BIAS:
    setp.ne.u64 %p2, %pbias, 0;
    @%p2 mul.wide.u32 %off, %row, 4; @%p2 add.u64 %addr, %pbias, %off; @%p2 ld.global.f32 %tmp, [%addr]; @%p2 add.f32 %acc, %acc, %tmp;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pout, %off; st.global.f32 [%addr], %acc;
RQKV_EXIT:
    ret;
}
`)
}

// matvec_teal_gate_up_splitk_q4_0: 100%-Occupancy (8 CTAs/SM = 1,280 warps!) 256-Row/CTA Full-128B-Cacheline
// Split-K Column-Sparse Gate(W1)+Up(W3) using Marlin lop3+f16x2 SIMD and 4KB FP16 SMEM reduction!
// Eliminates the 50% 86-CTA SM load-imbalance tail AND cuts colD GDDR6 traffic by 17% vs 128-row tiles!
// Writes L2 partials to p_outG[sk*M + r0] and p_outU[sk*M + r0] with ZERO global atomics!
// Grid: (M/256, splitK, 1), Block: (32, 4, 1)
func emitMatVecTEALGateUpSplitKQ4_0(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_teal_gate_up_splitk_q4_0(
    .param .u64 p_q1, .param .u64 p_d1,
    .param .u64 p_q3, .param .u64 p_d3,
    .param .u64 p_idx, .param .u64 p_val, .param .u64 p_cnt,
    .param .u64 p_outG, .param .u64 p_outU,
    .param .u32 p_M
) {
    // 4 warps x 256 rows x 2 (gate+up) x f16 = 4,096B SMEM (8 CTAs/SM = 100% occupancy on T4!)
    .shared .align 16 .b32 s_acc[1024];
    .reg .pred %p<3>;
    .reg .b16 %hd1a, %hd3a, %hd1b, %hd3b, %ht0, %ht1;
    .reg .u32 %lane, %wid, %rBase, %r0, %M, %mHalf, %mBlk, %splitK, %skIdx, %cnt, %i, %i1, %stride, %stride2;
    .reg .u32 %j0, %j1, %qw1a, %qw3a, %qw1b, %qw3b, %q, %u0;
    .reg .b32 %cMask, %cExp, %cSub, %hxvd1, %hxvd3, %h0, %h1, %h2, %h3;
    .reg .b32 %hg0, %hg1, %hg2, %hg3, %hu0, %hu1, %hu2, %hu3;
    .reg .u64 %pq1, %pd1, %pq3, %pd3, %pidx, %pval, %pcnt, %poutG, %poutU;
    .reg .u64 %qBase1, %dBase1, %qBase3, %dBase3, %sAddr, %off, %addr;
    .reg .f32 %xv0, %xv1, %dw, %xvd, %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %t0, %t1;

    ld.param.u64 %pq1, [p_q1]; ld.param.u64 %pd1, [p_d1];
    ld.param.u64 %pq3, [p_q3]; ld.param.u64 %pd3, [p_d3];
    ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val]; ld.param.u64 %pcnt, [p_cnt];
    ld.param.u64 %poutG, [p_outG]; ld.param.u64 %poutU, [p_outU];
    ld.param.u32 %M, [p_M];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %rBase, %u0, 8; // *256 rows/CTA
    shl.b32 %u0, %lane, 3; add.u32 %r0, %rBase, %u0;

    shr.u32 %mHalf, %M, 1; shr.u32 %mBlk, %M, 5;
    // qBase = pq + rBase/2 + lane*4 (32 lanes x 4B = 128B FULL GDDR6 cache line!)
    shr.u32 %u0, %rBase, 1; shl.b32 %q, %lane, 2; add.u32 %u0, %u0, %q; cvt.u64.u32 %off, %u0;
    add.u64 %qBase1, %pq1, %off; add.u64 %qBase3, %pq3, %off;
    shr.u32 %u0, %rBase, 5; shr.u32 %q, %lane, 2; add.u32 %u0, %u0, %q;
    shl.b32 %u0, %u0, 1; cvt.u64.u32 %off, %u0;
    add.u64 %dBase1, %pd1, %off; add.u64 %dBase3, %pd3, %off;

    ld.global.u32 %cnt, [%pcnt];
    mov.u32 %splitK, %nctaid.y; mov.u32 %skIdx, %ctaid.y;
    shl.b32 %stride, %splitK, 2; shl.b32 %stride2, %stride, 1;
    shl.b32 %i, %skIdx, 2; add.u32 %i, %i, %wid;

    mov.b32 %cMask, 0x000F000F; mov.b32 %cExp, 0x64006400; mov.b32 %cSub, 0x64086408;
    mov.b32 %hg0, 0; mov.b32 %hg1, 0; mov.b32 %hg2, 0; mov.b32 %hg3, 0;
    mov.b32 %hu0, 0; mov.b32 %hu1, 0; mov.b32 %hu2, 0; mov.b32 %hu3, 0;

MTGUS_L2:
    add.u32 %i1, %i, %stride;
    setp.ge.u32 %p0, %i1, %cnt; @%p0 bra MTGUS_LT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %i1, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j1, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv1, [%addr];

    // 4 x 128B full cache-line loads + 4 x 16B scale loads in flight simultaneously!
    mul.wide.u32 %off, %j0, %mHalf;
    add.u64 %addr, %qBase1, %off; ld.global.u32 %qw1a, [%addr];
    add.u64 %addr, %qBase3, %off; ld.global.u32 %qw3a, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1;
    add.u64 %addr, %dBase1, %off; ld.global.b16 %hd1a, [%addr];
    add.u64 %addr, %dBase3, %off; ld.global.b16 %hd3a, [%addr];

    mul.wide.u32 %off, %j1, %mHalf;
    add.u64 %addr, %qBase1, %off; ld.global.u32 %qw1b, [%addr];
    add.u64 %addr, %qBase3, %off; ld.global.u32 %qw3b, [%addr];
    mul.wide.u32 %off, %j1, %mBlk; shl.b64 %off, %off, 1;
    add.u64 %addr, %dBase1, %off; ld.global.b16 %hd1b, [%addr];
    add.u64 %addr, %dBase3, %off; ld.global.b16 %hd3b, [%addr];

    // Column j0 Gate + Up
    cvt.f32.f16 %dw, %hd1a; mul.f32 %xvd, %xv0, %dw; cvt.rn.f16.f32 %ht0, %xvd; mov.b32 %hxvd1, {%ht0, %ht0};
    cvt.f32.f16 %dw, %hd3a; mul.f32 %xvd, %xv0, %dw; cvt.rn.f16.f32 %ht1, %xvd; mov.b32 %hxvd3, {%ht1, %ht1};
    lop3.b32 %h0, %qw1a, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1a, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1a, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1a, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %hg0, %hxvd1, %h0, %hg0; fma.rn.f16x2 %hg1, %hxvd1, %h1, %hg1;
    fma.rn.f16x2 %hg2, %hxvd1, %h2, %hg2; fma.rn.f16x2 %hg3, %hxvd1, %h3, %hg3;

    lop3.b32 %h0, %qw3a, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw3a, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw3a, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw3a, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %hu0, %hxvd3, %h0, %hu0; fma.rn.f16x2 %hu1, %hxvd3, %h1, %hu1;
    fma.rn.f16x2 %hu2, %hxvd3, %h2, %hu2; fma.rn.f16x2 %hu3, %hxvd3, %h3, %hu3;

    // Column j1 Gate + Up
    cvt.f32.f16 %dw, %hd1b; mul.f32 %xvd, %xv1, %dw; cvt.rn.f16.f32 %ht0, %xvd; mov.b32 %hxvd1, {%ht0, %ht0};
    cvt.f32.f16 %dw, %hd3b; mul.f32 %xvd, %xv1, %dw; cvt.rn.f16.f32 %ht1, %xvd; mov.b32 %hxvd3, {%ht1, %ht1};
    lop3.b32 %h0, %qw1b, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1b, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1b, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1b, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %hg0, %hxvd1, %h0, %hg0; fma.rn.f16x2 %hg1, %hxvd1, %h1, %hg1;
    fma.rn.f16x2 %hg2, %hxvd1, %h2, %hg2; fma.rn.f16x2 %hg3, %hxvd1, %h3, %hg3;

    lop3.b32 %h0, %qw3b, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw3b, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw3b, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw3b, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %hu0, %hxvd3, %h0, %hu0; fma.rn.f16x2 %hu1, %hxvd3, %h1, %hu1;
    fma.rn.f16x2 %hu2, %hxvd3, %h2, %hu2; fma.rn.f16x2 %hu3, %hxvd3, %h3, %hu3;

    add.u32 %i, %i, %stride2; bra MTGUS_L2;

MTGUS_LT:
    setp.ge.u32 %p0, %i, %cnt; @%p0 bra MTGUS_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %j0, %mHalf;
    add.u64 %addr, %qBase1, %off; ld.global.u32 %qw1a, [%addr];
    add.u64 %addr, %qBase3, %off; ld.global.u32 %qw3a, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1;
    add.u64 %addr, %dBase1, %off; ld.global.b16 %hd1a, [%addr];
    add.u64 %addr, %dBase3, %off; ld.global.b16 %hd3a, [%addr];

    cvt.f32.f16 %dw, %hd1a; mul.f32 %xvd, %xv0, %dw; cvt.rn.f16.f32 %ht0, %xvd; mov.b32 %hxvd1, {%ht0, %ht0};
    cvt.f32.f16 %dw, %hd3a; mul.f32 %xvd, %xv0, %dw; cvt.rn.f16.f32 %ht1, %xvd; mov.b32 %hxvd3, {%ht1, %ht1};
    lop3.b32 %h0, %qw1a, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1a, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1a, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1a, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %hg0, %hxvd1, %h0, %hg0; fma.rn.f16x2 %hg1, %hxvd1, %h1, %hg1;
    fma.rn.f16x2 %hg2, %hxvd1, %h2, %hg2; fma.rn.f16x2 %hg3, %hxvd1, %h3, %hg3;

    lop3.b32 %h0, %qw3a, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw3a, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw3a, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw3a, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %hu0, %hxvd3, %h0, %hu0; fma.rn.f16x2 %hu1, %hxvd3, %h1, %hu1;
    fma.rn.f16x2 %hu2, %hxvd3, %h2, %hu2; fma.rn.f16x2 %hu3, %hxvd3, %h3, %hu3;

MTGUS_DONE:
    // 4-warp FP16 SMEM reduction (only 4,096B -> 8 CTAs/SM = 100% Turing occupancy!)
    mov.u64 %sAddr, s_acc;
    shl.b32 %u0, %wid, 10; shl.b32 %q, %lane, 5; add.u32 %u0, %u0, %q;
    cvt.u64.u32 %off, %u0; add.u64 %sAddr, %sAddr, %off;
    st.shared.v4.b32 [%sAddr],      {%hg0, %hg1, %hg2, %hg3};
    st.shared.v4.b32 [%sAddr + 16], {%hu0, %hu1, %hu2, %hu3};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTGUS_EXIT;
    // Unpack warp 0 Gate -> FP32 a0..a7, sum warps 1..3 in FP32, store to p_outG[skIdx*M + r0]
    mov.b32 {%ht0, %ht1}, %hg0; cvt.f32.f16 %a0, %ht0; cvt.f32.f16 %a4, %ht1;
    mov.b32 {%ht0, %ht1}, %hg1; cvt.f32.f16 %a1, %ht0; cvt.f32.f16 %a5, %ht1;
    mov.b32 {%ht0, %ht1}, %hg2; cvt.f32.f16 %a2, %ht0; cvt.f32.f16 %a6, %ht1;
    mov.b32 {%ht0, %ht1}, %hg3; cvt.f32.f16 %a3, %ht0; cvt.f32.f16 %a7, %ht1;
`)
	for w := 1; w < 4; w++ {
		wOff := w * 1024
		fmt.Fprintf(b, `    ld.shared.v4.b32 {%%h0, %%h1, %%h2, %%h3}, [%%sAddr + %d];
    mov.b32 {%%ht0, %%ht1}, %%h0; cvt.f32.f16 %%t0, %%ht0; cvt.f32.f16 %%t1, %%ht1; add.f32 %%a0, %%a0, %%t0; add.f32 %%a4, %%a4, %%t1;
    mov.b32 {%%ht0, %%ht1}, %%h1; cvt.f32.f16 %%t0, %%ht0; cvt.f32.f16 %%t1, %%ht1; add.f32 %%a1, %%a1, %%t0; add.f32 %%a5, %%a5, %%t1;
    mov.b32 {%%ht0, %%ht1}, %%h2; cvt.f32.f16 %%t0, %%ht0; cvt.f32.f16 %%t1, %%ht1; add.f32 %%a2, %%a2, %%t0; add.f32 %%a6, %%a6, %%t1;
    mov.b32 {%%ht0, %%ht1}, %%h3; cvt.f32.f16 %%t0, %%ht0; cvt.f32.f16 %%t1, %%ht1; add.f32 %%a3, %%a3, %%t0; add.f32 %%a7, %%a7, %%t1;
`, wOff)
	}
	b.WriteString(`
    mad.lo.u32 %u0, %skIdx, %M, %r0; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %poutG, %off;
    st.global.v4.f32 [%addr],      {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%addr + 16], {%a4, %a5, %a6, %a7};

    // Unpack warp 0 Up -> FP32 a0..a7, sum warps 1..3 in FP32, store to p_outU[skIdx*M + r0]
    mov.b32 {%ht0, %ht1}, %hu0; cvt.f32.f16 %a0, %ht0; cvt.f32.f16 %a4, %ht1;
    mov.b32 {%ht0, %ht1}, %hu1; cvt.f32.f16 %a1, %ht0; cvt.f32.f16 %a5, %ht1;
    mov.b32 {%ht0, %ht1}, %hu2; cvt.f32.f16 %a2, %ht0; cvt.f32.f16 %a6, %ht1;
    mov.b32 {%ht0, %ht1}, %hu3; cvt.f32.f16 %a3, %ht0; cvt.f32.f16 %a7, %ht1;
`)
	for w := 1; w < 4; w++ {
		wOff := w*1024 + 16
		fmt.Fprintf(b, `    ld.shared.v4.b32 {%%h0, %%h1, %%h2, %%h3}, [%%sAddr + %d];
    mov.b32 {%%ht0, %%ht1}, %%h0; cvt.f32.f16 %%t0, %%ht0; cvt.f32.f16 %%t1, %%ht1; add.f32 %%a0, %%a0, %%t0; add.f32 %%a4, %%a4, %%t1;
    mov.b32 {%%ht0, %%ht1}, %%h1; cvt.f32.f16 %%t0, %%ht0; cvt.f32.f16 %%t1, %%ht1; add.f32 %%a1, %%a1, %%t0; add.f32 %%a5, %%a5, %%t1;
    mov.b32 {%%ht0, %%ht1}, %%h2; cvt.f32.f16 %%t0, %%ht0; cvt.f32.f16 %%t1, %%ht1; add.f32 %%a2, %%a2, %%t0; add.f32 %%a6, %%a6, %%t1;
    mov.b32 {%%ht0, %%ht1}, %%h3; cvt.f32.f16 %%t0, %%ht0; cvt.f32.f16 %%t1, %%ht1; add.f32 %%a3, %%a3, %%t0; add.f32 %%a7, %%a7, %%t1;
`, wOff)
	}
	b.WriteString(`
    add.u64 %addr, %poutU, %off;
    st.global.v4.f32 [%addr],      {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%addr + 16], {%a4, %a5, %a6, %a7};
MTGUS_EXIT:
    ret;
}
`)
}

// swiglu_splitk_reduce_f32: Reduces splitK L2 partials of Gate (p_inG) and Up (p_inU),
// optionally adds R-Sparse U1*z1 and U3*z3, computes SwiGLU, applies optional RoShift Lazy-Shift (g -= mu),
// and when p_rmsSlot != 0 compacts directly from registers -> dActiveIdx/dActiveVal (eliminating dHB write & CompW2 launch!).
// Grid: (ceil(M/256), 1, 1), Block: (256, 1, 1)
func emitSwiGLUSplitKReduceF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry swiglu_splitk_reduce_f32(
    .param .u64 p_inG,
    .param .u64 p_inU,
    .param .u64 p_out,
    .param .u64 p_aux,
    .param .u64 p_u1, .param .u64 p_z1,
    .param .u64 p_u3, .param .u64 p_z3,
    .param .u32 p_M,
    .param .u32 p_splitK,
    .param .u32 p_rank,
    .param .u64 p_idx,
    .param .u64 p_val,
    .param .u64 p_rmsSlot,
    .param .u64 p_mu,
    .param .f32 p_tauW2
) {
    .shared .align 16 .f32 s_z[128]; // z1[0..63], z3[64..127]
    .reg .pred %p<5>, %pIn, %pAct;
    .reg .b16 %h1, %h3;
    .reg .u32 %tidx, %lane, %m, %M, %splitK, %rank, %s, %u0, %mask, %wCnt, %wBase, %lMask, %pos;
    .reg .u64 %pinG, %pinU, %pout, %paux, %pu1, %pz1, %pu3, %pz3, %pidx, %pval, %prms, %pmu, %sZ, %off, %addr;
    .reg .f32 %g, %u, %tmp, %zv, %uv, %e, %sig, %ss, %tauW2, %thresh;

    ld.param.u64 %pinG, [p_inG]; ld.param.u64 %pinU, [p_inU];
    ld.param.u64 %pout, [p_out]; ld.param.u64 %paux, [p_aux];
    ld.param.u64 %pu1, [p_u1]; ld.param.u64 %pz1, [p_z1];
    ld.param.u64 %pu3, [p_u3]; ld.param.u64 %pz3, [p_z3];
    ld.param.u32 %M, [p_M]; ld.param.u32 %splitK, [p_splitK]; ld.param.u32 %rank, [p_rank];
    ld.param.u64 %prms, [p_rmsSlot]; ld.param.u64 %pmu, [p_mu];

    mov.u32 %tidx, %tid.x; and.b32 %lane, %tidx, 31;
    mov.u64 %sZ, s_z;

    setp.gt.u32 %p0, %rank, 0; setp.ne.and.u64 %p0, %pu1, 0, %p0;
    @!%p0 bra SSR_NOZ;
    setp.lt.u32 %p1, %tidx, %rank;
    @%p1 mul.wide.u32 %off, %tidx, 4;
    @%p1 add.u64 %addr, %pz1, %off; @%p1 ld.global.f32 %zv, [%addr];
    @%p1 add.u64 %addr, %sZ, %off;  @%p1 st.shared.f32 [%addr], %zv;
    @%p1 add.u64 %addr, %pz3, %off; @%p1 ld.global.f32 %zv, [%addr];
    @%p1 add.u64 %addr, %sZ, 256; @%p1 add.u64 %addr, %addr, %off; @%p1 st.shared.f32 [%addr], %zv;
    bar.sync 0;
SSR_NOZ:
    mov.u32 %u0, %ctaid.x; shl.b32 %m, %u0, 8; add.u32 %m, %m, %tidx;
    sub.u32 %u0, %m, %lane; setp.ge.u32 %p1, %u0, %M; @%p1 bra SSR_EXIT;
    setp.lt.u32 %pIn, %m, %M;

    mov.f32 %g, 0f00000000; mov.f32 %u, 0f00000000;
    @!%pIn bra SSR_ACT_DONE;
    mov.u32 %s, 0;
SSR_L:
    setp.ge.u32 %p2, %s, %splitK; @%p2 bra SSR_RS;
    mad.lo.u32 %u0, %s, %M, %m; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pinG, %off; ld.global.f32 %tmp, [%addr]; add.f32 %g, %g, %tmp;
    add.u64 %addr, %pinU, %off; ld.global.f32 %tmp, [%addr]; add.f32 %u, %u, %tmp;
    add.u32 %s, %s, 1; bra SSR_L;

SSR_RS:
    @!%p0 bra SSR_ACT;
    mov.u32 %s, 0;
SSR_RSL:
    setp.ge.u32 %p2, %s, %rank; @%p2 bra SSR_ACT;
    mad.lo.u32 %u0, %s, %M, %m; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %pu1, %off; ld.global.b16 %h1, [%addr];
    add.u64 %addr, %pu3, %off; ld.global.b16 %h3, [%addr];
    mul.wide.u32 %off, %s, 4;
    add.u64 %addr, %sZ, %off; ld.shared.f32 %zv, [%addr];
    cvt.f32.f16 %uv, %h1; fma.rn.f32 %g, %uv, %zv, %g;
    add.u64 %addr, %sZ, 256; add.u64 %addr, %addr, %off; ld.shared.f32 %zv, [%addr];
    cvt.f32.f16 %uv, %h3; fma.rn.f32 %u, %uv, %zv, %u;
    add.u32 %s, %s, 1; bra SSR_RSL;

SSR_ACT:
    mul.f32 %e, %g, 0fBFB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %g, %g, %sig; mul.f32 %g, %g, %u;
    // Optional RoShift Lazy-Shift: g -= mu[m] (W2 * mu pre-folded into W2 bias!)
    setp.ne.u64 %p2, %pmu, 0;
    @%p2 mul.wide.u32 %off, %m, 4; @%p2 add.u64 %addr, %pmu, %off;
    @%p2 ld.global.f32 %tmp, [%addr]; @%p2 sub.f32 %g, %g, %tmp;

SSR_ACT_DONE:
    setp.ne.u64 %p2, %prms, 0; @%p2 bra SSR_INLINE_COMP;

    @%pIn mul.wide.u32 %off, %m, 4; @%pIn add.u64 %addr, %pout, %off; @%pIn st.global.f32 [%addr], %g;
    mul.f32 %ss, %g, %g;
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p2, %lane, 0;
    @%p2 red.global.add.f32 [%paux], %ss;
    bra SSR_EXIT;

SSR_INLINE_COMP:
    // Zero-launch inline TEAL compaction of SwiGLU output directly from registers!
    // Eliminates both global dHB write AND the 36-layer CompW2 launch!
    mul.f32 %ss, %g, %g;
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p2, %lane, 0;
    @%p2 red.global.add.f32 [%prms + 4], %ss;

    ld.global.f32 %thresh, [%prms];
    ld.param.f32 %tauW2, [p_tauW2];
    cvt.rn.f32.u32 %tmp, %M; div.rn.f32 %thresh, %thresh, %tmp; sqrt.approx.f32 %thresh, %thresh;
    mul.f32 %thresh, %thresh, %tauW2;

    abs.f32 %tmp, %g;
    setp.gt.and.f32 %pAct, %tmp, %thresh, %pIn;
    vote.sync.ballot.b32 %mask, %pAct, 0xffffffff;
    setp.eq.u32 %p2, %mask, 0; @%p2 bra SSR_EXIT;

    popc.b32 %wCnt, %mask;
    mov.u32 %wBase, 0;
    setp.eq.u32 %p3, %lane, 0;
    @%p3 atom.global.add.u32 %wBase, [%paux + 4], %wCnt;
    shfl.sync.idx.b32 %wBase, %wBase, 0, 31, 0xffffffff;

    ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val];
    mov.u32 %u0, 1; shl.b32 %lMask, %u0, %lane; sub.u32 %lMask, %lMask, 1;
    @%pAct and.b32 %u0, %mask, %lMask;
    @%pAct popc.b32 %pos, %u0;
    @%pAct add.u32 %pos, %wBase, %pos;
    @%pAct mul.wide.u32 %off, %pos, 4;
    @%pAct add.u64 %addr, %pidx, %off; @%pAct st.global.u32 [%addr], %m;
    @%pAct add.u64 %addr, %pval, %off; @%pAct st.global.f32 [%addr], %g;
SSR_EXIT:
    ret;
}
`)
}

// compact_teal_parallel_f32: Multi-CTA parallel TEAL stream compaction using precomputed dSS = p_aux[0]!
// Replaces single-CTA 0.596ms compaction on hidden=11008 with a 43-CTA 0.04ms parallel sweep!
// Grid: (ceil(K/256), 1, 1), Block: (256, 1, 1)
func emitCompactTEALParallelF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry compact_teal_parallel_f32(
    .param .u64 p_x,
    .param .u64 p_idx,
    .param .u64 p_val,
    .param .u64 p_aux,   // [0]=f32 dSS, [1]=u32 activeCnt (pre-zeroed!)
    .param .u64 p_drop,
    .param .u32 p_K,
    .param .f32 p_tau
) {
    .reg .pred %p<5>, %pAct, %pHasDrop;
    .reg .u32 %tidx, %lane, %K, %j, %mask, %wCnt, %wBase, %lMask, %rank, %pos, %u0;
    .reg .u64 %px, %pidx, %pval, %paux, %pdrop, %off, %addr;
    .reg .f32 %tau, %ss, %v, %av, %dv, %thresh, %tmp;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val];
    ld.param.u64 %paux, [p_aux]; ld.param.u64 %pdrop, [p_drop];
    ld.param.u32 %K, [p_K]; ld.param.f32 %tau, [p_tau];
    setp.ne.u64 %pHasDrop, %pdrop, 0;

    mov.u32 %tidx, %tid.x; and.b32 %lane, %tidx, 31;
    mov.u32 %u0, %ctaid.x; shl.b32 %j, %u0, 8; add.u32 %j, %j, %tidx;

    ld.global.f32 %ss, [%paux];
    cvt.rn.f32.u32 %tmp, %K; div.rn.f32 %ss, %ss, %tmp; sqrt.approx.f32 %ss, %ss;
    mul.f32 %thresh, %ss, %tau;

    setp.lt.u32 %p1, %j, %K;
    mov.f32 %v, 0f00000000;
    @%p1 mul.wide.u32 %off, %j, 4;
    @%p1 add.u64 %addr, %px, %off; @%p1 ld.global.f32 %v, [%addr];
    abs.f32 %av, %v;
    setp.gt.and.f32 %pAct, %av, %thresh, %p1;

    and.pred %p4, %pHasDrop, %p1;
    @%p4 selp.f32 %dv, 0f00000000, %v, %pAct;
    @%p4 add.u64 %addr, %pdrop, %off; @%p4 st.global.f32 [%addr], %dv;

    vote.sync.ballot.b32 %mask, %pAct, 0xffffffff;
    setp.eq.u32 %p2, %mask, 0; @%p2 bra CTP_EXIT;
    popc.b32 %wCnt, %mask;
    mov.u32 %wBase, 0;
    setp.eq.u32 %p3, %lane, 0;
    @%p3 atom.global.add.u32 %wBase, [%paux + 4], %wCnt;
    shfl.sync.idx.b32 %wBase, %wBase, 0, 31, 0xffffffff;

    mov.u32 %u0, 1; shl.b32 %lMask, %u0, %lane; sub.u32 %lMask, %lMask, 1;
    @%pAct and.b32 %u0, %mask, %lMask;
    @%pAct popc.b32 %rank, %u0;
    @%pAct add.u32 %pos, %wBase, %rank;
    @%pAct mul.wide.u32 %off, %pos, 4;
    @%pAct add.u64 %addr, %pidx, %off; @%pAct st.global.u32 [%addr], %j;
    @%pAct add.u64 %addr, %pval, %off; @%pAct st.global.f32 [%addr], %v;
CTP_EXIT:
    ret;
}
`)
}

// pack_col_q4_0_chunk_f16(f16* wF16, u8* colQ, f16* colD, u32 chunkM, u32 totalM, u32 rowOff, u32 K)
// Chunked load-time GPU transpose & column-pack of large matrices (e.g. 151,936 x 2560 LM-Head)
// into SOA column-major Q4_0 with zero extra peak VRAM. Pads localRow >= chunkM with 0.0f cleanly.
// Grid: (ceil(chunkM/32), K, 1), Block: (32, 1, 1)
func emitPackColQ4_0ChunkF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry pack_col_q4_0_chunk_f16(
    .param .u64 p_w,
    .param .u64 p_q,
    .param .u64 p_d,
    .param .u32 p_chunkM,
    .param .u32 p_totalM,
    .param .u32 p_rowOff,
    .param .u32 p_K
) {
    .reg .pred %p<4>;
    .reg .b16 %hw, %hd;
    .reg .u32 %lane, %blk, %gBlk, %col, %chunkM, %totalM, %rowOff, %K, %row, %qi, %qhi, %packed, %mHalf, %mBlk, %u0;
    .reg .s32 %qs;
    .reg .u64 %pw, %pq, %pd, %off, %addr;
    .reg .f32 %v, %amax, %d, %invD, %tmp;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pq, [p_q]; ld.param.u64 %pd, [p_d];
    ld.param.u32 %chunkM, [p_chunkM]; ld.param.u32 %totalM, [p_totalM];
    ld.param.u32 %rowOff, [p_rowOff]; ld.param.u32 %K, [p_K];

    mov.u32 %lane, %tid.x;
    mov.u32 %blk, %ctaid.x;
    mov.u32 %col, %ctaid.y;

    shl.b32 %row, %blk, 5; add.u32 %row, %row, %lane;
    setp.lt.u32 %p3, %row, %chunkM;
    mov.f32 %v, 0f00000000;
    @%p3 mul.wide.u32 %off, %row, %K;
    @%p3 cvt.u64.u32 %addr, %col;
    @%p3 add.u64 %off, %off, %addr;
    @%p3 shl.b64 %off, %off, 1;
    @%p3 add.u64 %addr, %pw, %off;
    @%p3 ld.global.b16 %hw, [%addr];
    @%p3 cvt.f32.f16 %v, %hw;

    abs.f32 %amax, %v;
`)
	warpReduceMaxF32(b, "%amax", "%tmp")
	b.WriteString(`
    mul.f32 %d, %amax, 0f3E124925;
    setp.gt.f32 %p0, %amax, 0f00000000;
    mov.f32 %invD, 0f00000000;
    @%p0 div.rn.f32 %invD, 0f40E00000, %amax;

    shr.u32 %u0, %rowOff, 5; add.u32 %gBlk, %u0, %blk;
    shr.u32 %mBlk, %totalM, 5;
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f16.f32 %hd, %d;
    @%p1 mul.wide.u32 %off, %col, %mBlk;
    @%p1 cvt.u64.u32 %addr, %gBlk;
    @%p1 add.u64 %off, %off, %addr;
    @%p1 shl.b64 %off, %off, 1;
    @%p1 add.u64 %addr, %pd, %off;
    @%p1 st.global.b16 [%addr], %hd;

    mul.f32 %tmp, %v, %invD;
    cvt.rni.s32.f32 %qs, %tmp;
    add.s32 %qs, %qs, 8;
    max.s32 %qs, %qs, 0;
    min.s32 %qs, %qs, 15;
    mov.b32 %qi, %qs;

    shfl.sync.down.b32 %qhi, %qi, 1, 31, 0xffffffff;
    shl.b32 %qhi, %qhi, 4;
    or.b32 %packed, %qi, %qhi;

    and.b32 %u0, %lane, 1;
    setp.eq.u32 %p2, %u0, 0;
    @!%p2 bra PCQ4C_DONE;

    shr.u32 %mHalf, %totalM, 1;
    mul.wide.u32 %off, %col, %mHalf;
    shl.b32 %u0, %gBlk, 4;
    shr.u32 %row, %lane, 1;
    add.u32 %u0, %u0, %row;
    cvt.u64.u32 %addr, %u0;
    add.u64 %off, %off, %addr;
    add.u64 %addr, %pq, %off;
    st.global.u8 [%addr], %packed;
PCQ4C_DONE:
    ret;
}
`)
}

// lmhead_teal_q4_0_argmax: 100%-Occupancy (8 CTAs/SM) Column-Sparse TEAL LM-Head + Fused ArgMax!
// Skips ~50% inactive channels of final dX across 151,936 vocab rows (~100MB vs 219MB DRAM!),
// ZERO Split-K, ZERO global atomics, ZERO logits DRAM traffic (writes 1 (bestV, bestI) pair per CTA!).
// Grid: (vPad/256, 1, 1), Block: (32, 4, 1)
func emitLMHeadTEALQ4_0ArgMax(b *strings.Builder) {
	b.WriteString(`
.visible .entry lmhead_teal_q4_0_argmax(
    .param .u64 p_q,
    .param .u64 p_d,
    .param .u64 p_idx,
    .param .u64 p_val,
    .param .u64 p_cnt,
    .param .u64 p_logits,
    .param .u32 p_V,
    .param .u32 p_vPad
) {
    .shared .align 16 .f32 s_acc[1024];
    .reg .pred %p<4>;
    .reg .b16 %hd0, %hd1, %ht0, %ht1;
    .reg .u32 %lane, %wid, %cta, %rBase, %r0, %rr, %V, %vPad, %mHalf, %mBlk;
    .reg .u32 %cnt, %i, %i1, %j0, %j1, %qw0, %qw1, %q, %u0, %bestI, %oI;
    .reg .b32 %cMask, %cExp, %cSub, %h0, %h1, %h2, %h3;
    .reg .u64 %pq, %pd, %pidx, %pval, %pcnt, %plog, %qBase, %dBase, %sAddr, %off, %addr;
    .reg .f32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %xv0, %xv1, %dw0, %dw1, %xvd0, %xvd1, %t0, %t1, %t2, %t3, %bestV, %oV;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pd, [p_d];
    ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val]; ld.param.u64 %pcnt, [p_cnt];
    ld.param.u64 %plog, [p_logits];
    ld.param.u32 %V, [p_V]; ld.param.u32 %vPad, [p_vPad];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y; mov.u32 %cta, %ctaid.x;
    shl.b32 %rBase, %cta, 8;
    shl.b32 %u0, %lane, 3; add.u32 %r0, %rBase, %u0;

    shr.u32 %mHalf, %vPad, 1; shr.u32 %mBlk, %vPad, 5;
    shr.u32 %u0, %rBase, 1; shl.b32 %q, %lane, 2; add.u32 %u0, %u0, %q; cvt.u64.u32 %off, %u0;
    add.u64 %qBase, %pq, %off;
    shr.u32 %u0, %rBase, 5; shr.u32 %q, %lane, 2; add.u32 %u0, %u0, %q;
    shl.b32 %u0, %u0, 1; cvt.u64.u32 %off, %u0;
    add.u64 %dBase, %pd, %off;

    ld.global.u32 %cnt, [%pcnt];
    mov.u32 %i, %wid;

    mov.b32 %cMask, 0x000F000F; mov.b32 %cExp, 0x64006400; mov.b32 %cSub, 0x64086408;
    mov.f32 %a0, 0f00000000; mov.f32 %a1, 0f00000000; mov.f32 %a2, 0f00000000; mov.f32 %a3, 0f00000000;
    mov.f32 %a4, 0f00000000; mov.f32 %a5, 0f00000000; mov.f32 %a6, 0f00000000; mov.f32 %a7, 0f00000000;

LMTA_L2:
    add.u32 %i1, %i, 4;
    setp.ge.u32 %p0, %i1, %cnt; @%p0 bra LMTA_LT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %i1, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j1, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv1, [%addr];

    mul.wide.u32 %off, %j0, %mHalf; add.u64 %addr, %qBase, %off; ld.global.u32 %qw0, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1; add.u64 %addr, %dBase, %off; ld.global.b16 %hd0, [%addr];
    mul.wide.u32 %off, %j1, %mHalf; add.u64 %addr, %qBase, %off; ld.global.u32 %qw1, [%addr];
    mul.wide.u32 %off, %j1, %mBlk; shl.b64 %off, %off, 1; add.u64 %addr, %dBase, %off; ld.global.b16 %hd1, [%addr];

    cvt.f32.f16 %dw0, %hd0; mul.f32 %xvd0, %xv0, %dw0;
    cvt.f32.f16 %dw1, %hd1; mul.f32 %xvd1, %xv1, %dw1;

    // Exact FP32 logit accumulation (3.55 FLOP/B -> 100% DRAM-bound, zero FP16 ULP drift!)
    lop3.b32 %h0, %qw0, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    mov.b32 {%ht0, %ht1}, %h0; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a0, %xvd0, %t0, %a0; fma.rn.f32 %a4, %xvd0, %t1, %a4;
    mov.b32 {%ht0, %ht1}, %h1; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a1, %xvd0, %t0, %a1; fma.rn.f32 %a5, %xvd0, %t1, %a5;
    mov.b32 {%ht0, %ht1}, %h2; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a2, %xvd0, %t0, %a2; fma.rn.f32 %a6, %xvd0, %t1, %a6;
    mov.b32 {%ht0, %ht1}, %h3; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a3, %xvd0, %t0, %a3; fma.rn.f32 %a7, %xvd0, %t1, %a7;

    lop3.b32 %h0, %qw1, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    mov.b32 {%ht0, %ht1}, %h0; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a0, %xvd1, %t0, %a0; fma.rn.f32 %a4, %xvd1, %t1, %a4;
    mov.b32 {%ht0, %ht1}, %h1; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a1, %xvd1, %t0, %a1; fma.rn.f32 %a5, %xvd1, %t1, %a5;
    mov.b32 {%ht0, %ht1}, %h2; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a2, %xvd1, %t0, %a2; fma.rn.f32 %a6, %xvd1, %t1, %a6;
    mov.b32 {%ht0, %ht1}, %h3; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a3, %xvd1, %t0, %a3; fma.rn.f32 %a7, %xvd1, %t1, %a7;

    add.u32 %i, %i, 8; bra LMTA_L2;

LMTA_LT:
    setp.ge.u32 %p0, %i, %cnt; @%p0 bra LMTA_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %j0, %mHalf; add.u64 %addr, %qBase, %off; ld.global.u32 %qw0, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1; add.u64 %addr, %dBase, %off; ld.global.b16 %hd0, [%addr];
    cvt.f32.f16 %dw0, %hd0; mul.f32 %xvd0, %xv0, %dw0;
    lop3.b32 %h0, %qw0, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub; sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    mov.b32 {%ht0, %ht1}, %h0; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a0, %xvd0, %t0, %a0; fma.rn.f32 %a4, %xvd0, %t1, %a4;
    mov.b32 {%ht0, %ht1}, %h1; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a1, %xvd0, %t0, %a1; fma.rn.f32 %a5, %xvd0, %t1, %a5;
    mov.b32 {%ht0, %ht1}, %h2; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a2, %xvd0, %t0, %a2; fma.rn.f32 %a6, %xvd0, %t1, %a6;
    mov.b32 {%ht0, %ht1}, %h3; cvt.f32.f16 %t0, %ht0; cvt.f32.f16 %t1, %ht1; fma.rn.f32 %a3, %xvd0, %t0, %a3; fma.rn.f32 %a7, %xvd0, %t1, %a7;

LMTA_DONE:
    mov.u64 %sAddr, s_acc;
    shl.b32 %u0, %wid, 10; shl.b32 %q, %lane, 5; add.u32 %u0, %u0, %q;
    cvt.u64.u32 %off, %u0; add.u64 %sAddr, %sAddr, %off;
    st.shared.v4.f32 [%sAddr], {%a0, %a1, %a2, %a3};
    st.shared.v4.f32 [%sAddr + 16], {%a4, %a5, %a6, %a7};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra LMTA_EXIT;
`)
	for w := 1; w < 4; w++ {
		wOff := w * 1024
		fmt.Fprintf(b, `    ld.shared.v4.f32 {%%t0, %%t1, %%t2, %%t3}, [%%sAddr + %d];
    add.f32 %%a0, %%a0, %%t0; add.f32 %%a1, %%a1, %%t1; add.f32 %%a2, %%a2, %%t2; add.f32 %%a3, %%a3, %%t3;
    ld.shared.v4.f32 {%%t0, %%t1, %%t2, %%t3}, [%%sAddr + %d];
    add.f32 %%a4, %%a4, %%t0; add.f32 %%a5, %%a5, %%t1; add.f32 %%a6, %%a6, %%t2; add.f32 %%a7, %%a7, %%t3;
`, wOff, wOff+16)
	}
	b.WriteString(`
    // Fused CTA-local ArgMax across all 256 rows (zero logits DRAM traffic!)
    mov.f32 %bestV, 0fFF7FFFFF;
    mov.u32 %bestI, 0;
`)
	for k := 0; k < 8; k++ {
		fmt.Fprintf(b, "    add.u32 %%rr, %%r0, %d; setp.lt.u32 %%p1, %%rr, %%V; setp.gt.and.f32 %%p1, %%a%d, %%bestV, %%p1; @%%p1 mov.f32 %%bestV, %%a%d; @%%p1 mov.u32 %%bestI, %%rr;\n", k, k, k)
	}
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    setp.eq.f32 %%p2, %%oV, %%bestV;
    setp.lt.u32 %%p3, %%oI, %%bestI;
    and.pred %%p2, %%p2, %%p3;
    or.pred %%p1, %%p1, %%p2;
    @%%p1 mov.f32 %%bestV, %%oV;
    @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra LMTA_EXIT;
    mul.wide.u32 %off, %cta, 8; add.u64 %addr, %plog, %off;
    st.global.f32 [%addr], %bestV;
    st.global.u32 [%addr + 4], %bestI;
LMTA_EXIT:
    ret;
}
`)
}
