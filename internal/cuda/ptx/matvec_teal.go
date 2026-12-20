package ptx

import (
	"fmt"
	"strings"
)

func emitTEALKernels(b *strings.Builder) {
	emitPackColQ4_0F16(b)
	emitCompactTEALF32(b)
	emitMatVecTEALQ4_0(b)
	emitMatVecTEALGateUpQ4_0(b)
	emitRSparseMMNNF16(b)
	emitRSparseMMTNF16(b)
	emitRSparseProjVF16(b)
	emitRSparseAddUF16(b)
	emitTEALFusedKernels(b)
}

// pack_col_q4_0_f16(f16* wF16, u8* colQ, f16* colD, u32 M, u32 K)
// Load-time GPU transpose & column-pack of W[M, K] (row-major FP16) into SOA column-major Q4_0:
//   colQ[j * (M/2) + (r/2)] = (q[r] & 0xF) | ((q[r+1] & 0xF) << 4),  q = clamp(round(w/d) + 8, 0, 15)
//   colD[j * (M/32) + blk]  = f16(d)  where d = max(|w[blk*32..blk*32+31, j]|) / 7.0
// Grid: (M/32, K, 1), Block: (32, 1, 1) -> 1 warp per (32-row block, column j)!
func emitPackColQ4_0F16(b *strings.Builder) {
	b.WriteString(`
.visible .entry pack_col_q4_0_f16(
    .param .u64 p_w,
    .param .u64 p_q,
    .param .u64 p_d,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .reg .pred %p<3>;
    .reg .b16 %hw, %hd;
    .reg .u32 %lane, %blk, %col, %M, %K, %row, %qi, %qhi, %packed, %mHalf, %mBlk, %u0;
    .reg .s32 %qs;
    .reg .u64 %pw, %pq, %pd, %off, %addr;
    .reg .f32 %v, %amax, %d, %invD, %tmp;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pq, [p_q]; ld.param.u64 %pd, [p_d];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %lane, %tid.x;
    mov.u32 %blk, %ctaid.x;
    mov.u32 %col, %ctaid.y;

    shl.b32 %row, %blk, 5; add.u32 %row, %row, %lane;
    mul.wide.u32 %off, %row, %K; cvt.u64.u32 %addr, %col; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %pw, %off;
    ld.global.b16 %hw, [%addr];
    cvt.f32.f16 %v, %hw;

    abs.f32 %amax, %v;
`)
	warpReduceMaxF32(b, "%amax", "%tmp")
	b.WriteString(`
    mul.f32 %d, %amax, 0f3E124925;
    setp.gt.f32 %p0, %amax, 0f00000000;
    mov.f32 %invD, 0f00000000;
    @%p0 div.rn.f32 %invD, 0f40E00000, %amax;

    shr.u32 %mBlk, %M, 5;
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f16.f32 %hd, %d;
    @%p1 mul.wide.u32 %off, %col, %mBlk;
    @%p1 cvt.u64.u32 %addr, %blk;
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
    @!%p2 bra PCQ4_DONE;

    shr.u32 %mHalf, %M, 1;
    mul.wide.u32 %off, %col, %mHalf;
    shl.b32 %u0, %blk, 4;
    shr.u32 %row, %lane, 1;
    add.u32 %u0, %u0, %row;
    cvt.u64.u32 %addr, %u0;
    add.u64 %off, %off, %addr;
    add.u64 %addr, %pq, %off;
    st.global.u8 [%addr], %packed;
PCQ4_DONE:
    ret;
}
`)
}

// compact_teal_f32(float* x, u32* activeIdx, float* activeVal, u32* activeCnt, float* xDrop, u32 K, float tau)
// Single-CTA warp-ballot stream compaction for TEAL (ICLR 2025) + R-Sparse (ICLR 2025) residual!
// When p_drop != 0, writes x_dropped[j] = (|x[j]| <= thresh) ? x[j] : 0.0f in the same pass (0 extra launch!).
// Grid: (1, 1, 1), Block: (256, 1, 1)
func emitCompactTEALF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry compact_teal_f32(
    .param .u64 p_x,
    .param .u64 p_idx,
    .param .u64 p_val,
    .param .u64 p_cnt,
    .param .u64 p_drop,
    .param .u32 p_K,
    .param .f32 p_tau
) {
    .shared .align 4 .f32 s_ss[8];
    .shared .align 4 .u32 s_cnt[1];
    .reg .pred %p<6>, %pAct, %pHasDrop;
    .reg .u32 %tidx, %wid, %lane, %K, %j, %mask, %wCnt, %wBase, %lMask, %rank, %pos, %tot, %u0;
    .reg .u64 %px, %pidx, %pval, %pcnt, %pdrop, %off, %addr, %sBase, %sCntAddr;
    .reg .f32 %tau, %ss, %v, %av, %dv, %thresh, %tmp;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val];
    ld.param.u64 %pcnt, [p_cnt]; ld.param.u64 %pdrop, [p_drop];
    ld.param.u32 %K, [p_K]; ld.param.f32 %tau, [p_tau];
    setp.ne.u64 %pHasDrop, %pdrop, 0;

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;

    mov.f32 %ss, 0f00000000;
    shl.b32 %j, %tidx, 2;
CT_SS:
    setp.ge.u32 %p0, %j, %K; @%p0 bra CT_SS_DONE;
    mul.wide.u32 %off, %j, 4; add.u64 %addr, %px, %off;
    ld.global.v4.f32 {%v, %av, %thresh, %tmp}, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    fma.rn.f32 %ss, %av, %av, %ss;
    fma.rn.f32 %ss, %thresh, %thresh, %ss;
    fma.rn.f32 %ss, %tmp, %tmp, %ss;
    add.u32 %j, %j, 1024; bra CT_SS;
CT_SS_DONE:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    mov.u64 %sBase, s_ss; mov.u64 %sCntAddr, s_cnt;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 st.shared.f32 [%addr], %ss;
    setp.eq.u32 %p1, %tidx, 0;
    @%p1 st.shared.u32 [%sCntAddr], 0;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra CT_WAIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %ss, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %sBase, %off;
    @%p1 ld.shared.f32 %ss, [%addr];
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f32.u32 %tmp, %K;
    @%p1 div.rn.f32 %ss, %ss, %tmp;
    @%p1 sqrt.approx.f32 %ss, %ss;
    @%p1 mul.f32 %thresh, %ss, %tau;
    @%p1 st.shared.f32 [%sBase], %thresh;
CT_WAIT:
    bar.sync 0;
    ld.shared.f32 %thresh, [%sBase];

    mov.u32 %u0, 1; shl.b32 %lMask, %u0, %lane; sub.u32 %lMask, %lMask, 1;

    mov.u32 %j, %tidx;
CT_COMP:
    sub.u32 %u0, %j, %lane;
    setp.ge.u32 %p0, %u0, %K; @%p0 bra CT_DONE;

    setp.lt.u32 %p1, %j, %K;
    mov.f32 %v, 0f00000000;
    @%p1 mul.wide.u32 %off, %j, 4;
    @%p1 add.u64 %addr, %px, %off;
    @%p1 ld.global.f32 %v, [%addr];
    abs.f32 %av, %v;
    setp.gt.and.f32 %pAct, %av, %thresh, %p1;

    // R-Sparse: write x_dropped[j] = active ? 0 : x[j] in the same pass!
    and.pred %p4, %pHasDrop, %p1;
    @%p4 selp.f32 %dv, 0f00000000, %v, %pAct;
    @%p4 mul.wide.u32 %off, %j, 4;
    @%p4 add.u64 %addr, %pdrop, %off;
    @%p4 st.global.f32 [%addr], %dv;

    vote.sync.ballot.b32 %mask, %pAct, 0xffffffff;
    setp.eq.u32 %p2, %mask, 0; @%p2 bra CT_NEXT;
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

CT_NEXT:
    add.u32 %j, %j, 256; bra CT_COMP;

CT_DONE:
    bar.sync 0;
    setp.eq.u32 %p0, %tidx, 0;
    @%p0 ld.shared.u32 %tot, [%sCntAddr];
    @%p0 st.global.u32 [%pcnt], %tot;
    ret;
}
`)
}

// matvec_teal_q4_0: 100%-Coalesced 128B-Cacheline Column-Sparse Q4_0 MatVec (256 rows/CTA = 8 rows/lane)!
// Each warp loads 32 x u32 = 128 contiguous bytes (1 full GDDR6 cache line!) + 16B scales (0.5 sector),
// processes 2 active columns in flight (2x MLP!), and uses deferred -8*sum(xv*d) bias elimination!
// Grid: (M/256, splitK, 1), Block: (32, 4, 1) -> e.g. M=2048 with splitK=16 -> 128 CTAs = 512 warps across 40 SMs!
func emitMatVecTEALQ4_0(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_teal_q4_0(
    .param .u64 p_q,
    .param .u64 p_d,
    .param .u64 p_idx,
    .param .u64 p_val,
    .param .u64 p_cnt,
    .param .u64 p_bias,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_addRes
) {
    // 4 warps x 256 rows x f32 = 4,096B SMEM (16 CTAs/SM -> 100% occupancy!)
    .shared .align 16 .f32 s_acc[1024];
    .reg .pred %p<5>;
    .reg .b16 %hd0, %hd1, %ht0, %ht1;
    .reg .u32 %lane, %wid, %rBase, %r0, %M, %mHalf, %mBlk, %addRes, %splitK, %skIdx, %cnt, %i, %i1, %stride, %stride2;
    .reg .u32 %j0, %j1, %qw0, %qw1, %q, %dOff, %u0;
    .reg .b32 %cMask, %cExp, %cSub, %hxvd0, %hxvd1, %h0, %h1, %h2, %h3, %ha0, %ha1, %ha2, %ha3;
    .reg .u64 %pq, %pd, %pidx, %pval, %pcnt, %pbias, %pout, %off, %addr, %qBase, %dBase, %sAddr;
    .reg .f32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %xv0, %xv1, %dw0, %dw1, %xvd0, %xvd1, %t0, %t1, %t2, %t3;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pd, [p_d];
    ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val]; ld.param.u64 %pcnt, [p_cnt];
    ld.param.u64 %pbias, [p_bias]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %rBase, %u0, 8; // *256 rows/CTA
    shl.b32 %u0, %lane, 3; add.u32 %r0, %rBase, %u0; // 8 rows/lane

    shr.u32 %mHalf, %M, 1;
    shr.u32 %mBlk, %M, 5;
    // qBase = pq + rBase/2 + lane*4 (32 lanes x 4B = 128B full cache line!)
    shr.u32 %u0, %rBase, 1; shl.b32 %q, %lane, 2; add.u32 %u0, %u0, %q; cvt.u64.u32 %off, %u0; add.u64 %qBase, %pq, %off;
    // dBase = pd + ((rBase>>5) + (lane>>2))*2 (8 scales = 16B!)
    shr.u32 %dOff, %rBase, 5; shr.u32 %u0, %lane, 2; add.u32 %dOff, %dOff, %u0;
    shl.b32 %u0, %dOff, 1; cvt.u64.u32 %off, %u0; add.u64 %dBase, %pd, %off;

    ld.global.u32 %cnt, [%pcnt];
    mov.u32 %splitK, %nctaid.y;
    mov.u32 %skIdx, %ctaid.y;
    shl.b32 %stride, %splitK, 2;      // splitK * 4 warps
    shl.b32 %stride2, %stride, 1;     // 2 columns per iteration
    shl.b32 %i, %skIdx, 2; add.u32 %i, %i, %wid;

    mov.b32 %cMask, 0x000F000F;
    mov.b32 %cExp,  0x64006400; // f16x2(1024.0, 1024.0)
    mov.b32 %cSub,  0x64086408; // f16x2(1032.0, 1032.0) -> sub yields exact (q - 8) in f16x2!
    mov.b32 %ha0, 0; mov.b32 %ha1, 0; mov.b32 %ha2, 0; mov.b32 %ha3, 0;

    // 2x unrolled MLP loop + Marlin lop3/f16x2 SIMD unpack (0 quarter-rate I2F instructions!):
    // %ha0=(a0,a4), %ha1=(a1,a5), %ha2=(a2,a6), %ha3=(a3,a7)
MTQ4_LOOP2:
    add.u32 %i1, %i, %stride;
    setp.ge.u32 %p0, %i1, %cnt; @%p0 bra MTQ4_TAIL;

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

    // Column j0: 4 x (lop3 + sub.f16x2 + fma.rn.f16x2) for all 8 rows!
    lop3.b32 %h0, %qw0, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw0, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub;
    sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %ha0, %hxvd0, %h0, %ha0; fma.rn.f16x2 %ha1, %hxvd0, %h1, %ha1;
    fma.rn.f16x2 %ha2, %hxvd0, %h2, %ha2; fma.rn.f16x2 %ha3, %hxvd0, %h3, %ha3;

    // Column j1: 4 x (lop3 + sub.f16x2 + fma.rn.f16x2) for all 8 rows!
    lop3.b32 %h0, %qw1, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %qw1, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub;
    sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %ha0, %hxvd1, %h0, %ha0; fma.rn.f16x2 %ha1, %hxvd1, %h1, %ha1;
    fma.rn.f16x2 %ha2, %hxvd1, %h2, %ha2; fma.rn.f16x2 %ha3, %hxvd1, %h3, %ha3;

    add.u32 %i, %i, %stride2; bra MTQ4_LOOP2;

MTQ4_TAIL:
    setp.ge.u32 %p0, %i, %cnt; @%p0 bra MTQ4_DONE;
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
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub;
    sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %ha0, %hxvd0, %h0, %ha0; fma.rn.f16x2 %ha1, %hxvd0, %h1, %ha1;
    fma.rn.f16x2 %ha2, %hxvd0, %h2, %ha2; fma.rn.f16x2 %ha3, %hxvd0, %h3, %ha3;

MTQ4_DONE:
    // Unpack f16x2 accumulators -> FP32 a0..a7 (already zero-centered by sub.f16x2!)
    mov.b32 {%ht0, %ht1}, %ha0; cvt.f32.f16 %a0, %ht0; cvt.f32.f16 %a4, %ht1;
    mov.b32 {%ht0, %ht1}, %ha1; cvt.f32.f16 %a1, %ht0; cvt.f32.f16 %a5, %ht1;
    mov.b32 {%ht0, %ht1}, %ha2; cvt.f32.f16 %a2, %ht0; cvt.f32.f16 %a6, %ht1;
    mov.b32 {%ht0, %ht1}, %ha3; cvt.f32.f16 %a3, %ht0; cvt.f32.f16 %a7, %ht1;

    // 4-warp SMEM reduction (4 * 256 * 4 = 4,096B) using 128-bit v4.f32 loads/stores!
    mov.u64 %sAddr, s_acc;
    shl.b32 %u0, %wid, 10;           // wid * 1024 bytes (256 floats)
    shl.b32 %q, %lane, 5;            // lane * 32 bytes (8 floats)
    add.u32 %u0, %u0, %q;
    cvt.u64.u32 %off, %u0; add.u64 %sAddr, %sAddr, %off;
    st.shared.v4.f32 [%sAddr], {%a0, %a1, %a2, %a3};
    st.shared.v4.f32 [%sAddr + 16], {%a4, %a5, %a6, %a7};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTQ4_EXIT;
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
    setp.ne.u64 %p1, %pbias, 0;
    setp.eq.and.u32 %p1, %skIdx, 0, %p1;
    @!%p1 bra MTQ4_NOBIAS;
    mul.wide.u32 %off, %r0, 4; add.u64 %addr, %pbias, %off;
    ld.global.v4.f32 {%t0, %t1, %t2, %t3}, [%addr];
    add.f32 %a0, %a0, %t0; add.f32 %a1, %a1, %t1; add.f32 %a2, %a2, %t2; add.f32 %a3, %a3, %t3;
    ld.global.v4.f32 {%t0, %t1, %t2, %t3}, [%addr + 16];
    add.f32 %a4, %a4, %t0; add.f32 %a5, %a5, %t1; add.f32 %a6, %a6, %t2; add.f32 %a7, %a7, %t3;
MTQ4_NOBIAS:
    mul.wide.u32 %off, %r0, 4; add.u64 %addr, %pout, %off;
    setp.gt.u32 %p2, %splitK, 1;
    @%p2 bra MTQ4_ATOMIC;

    setp.ne.u32 %p3, %addRes, 0;
    @!%p3 bra MTQ4_ST;
    ld.global.v4.f32 {%t0, %t1, %t2, %t3}, [%addr];
    add.f32 %a0, %a0, %t0; add.f32 %a1, %a1, %t1; add.f32 %a2, %a2, %t2; add.f32 %a3, %a3, %t3;
    ld.global.v4.f32 {%t0, %t1, %t2, %t3}, [%addr + 16];
    add.f32 %a4, %a4, %t0; add.f32 %a5, %a5, %t1; add.f32 %a6, %a6, %t2; add.f32 %a7, %a7, %t3;
MTQ4_ST:
    st.global.v4.f32 [%addr], {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%addr + 16], {%a4, %a5, %a6, %a7};
    bra MTQ4_EXIT;

MTQ4_ATOMIC:
`)
	for k := 0; k < 8; k++ {
		fmt.Fprintf(b, "    red.global.add.f32 [%%addr + %d], %%a%d;\n", k*4, k)
	}
	b.WriteString(`
MTQ4_EXIT:
    ret;
}
`)
}

// matvec_teal_gate_up_q4_0: Fused 64B-Coalesced 2x-MLP Column-Sparse Gate(W1)+Up(W3)+SwiGLU!
// 128 rows/CTA (4 rows/lane -> 86 CTAs for M=11008, eliminating wave tail!) x 8 warps/CTA,
// 2x unrolled active columns (4 independent column loads in flight!) + 8KB SMEM = 100% occupancy!
// Grid: (M/128, 1, 1), Block: (32, 8, 1)
func emitMatVecTEALGateUpQ4_0(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_teal_gate_up_q4_0(
    .param .u64 p_q1, .param .u64 p_d1,
    .param .u64 p_q3, .param .u64 p_d3,
    .param .u64 p_idx, .param .u64 p_val, .param .u64 p_cnt,
    .param .u64 p_out,
    .param .u64 p_u1, .param .u64 p_z1,
    .param .u64 p_u3, .param .u64 p_z3,
    .param .u32 p_M,
    .param .u32 p_rank,
    .param .u32 p_useGeGLU
) {
    // 8 warps x 128 rows x 2 (gate+up) x f32 = 8,192B SMEM (8 CTAs/SM max!)
    .shared .align 16 .f32 s_acc[2048];
    .reg .pred %p<5>;
    .reg .b16 %hd1a, %hd3a, %hd1b, %hd3b, %uh0, %uh1, %uh2, %uh3, %ht0, %ht1;
    .reg .u32 %lane, %wid, %rBase, %r0, %M, %mHalf, %mBlk, %rank, %rr, %useGe, %cnt, %i, %i1, %j0, %j1;
    .reg .u32 %qw1a, %qw3a, %qw1b, %qw3b, %q, %dOff, %u0;
    .reg .b32 %cMask, %cExp, %cSub, %q13, %hxvd, %h0, %h1, %h2, %h3, %hgu0, %hgu1, %hgu2, %hgu3;
    .reg .u64 %pq1, %pd1, %pq3, %pd3, %pidx, %pval, %pcnt, %pout, %pu1, %pz1, %pu3, %pz3, %off, %addr, %uOff;
    .reg .u64 %qBase1, %dBase1, %qBase3, %dBase3, %sAddr;
    .reg .f32 %g0, %g1, %g2, %g3, %uA0, %uA1, %uA2, %uA3;
    .reg .f32 %xv0, %xv1, %dw, %xvd1, %xvd3, %f0, %f1, %f2, %f3, %zv, %tmp, %e, %sig;

    ld.param.u64 %pq1, [p_q1]; ld.param.u64 %pd1, [p_d1];
    ld.param.u64 %pq3, [p_q3]; ld.param.u64 %pd3, [p_d3];
    ld.param.u64 %pidx, [p_idx]; ld.param.u64 %pval, [p_val]; ld.param.u64 %pcnt, [p_cnt];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pu1, [p_u1]; ld.param.u64 %pz1, [p_z1];
    ld.param.u64 %pu3, [p_u3]; ld.param.u64 %pz3, [p_z3];
    ld.param.u32 %M, [p_M]; ld.param.u32 %rank, [p_rank]; ld.param.u32 %useGe, [p_useGeGLU];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %rBase, %u0, 7; // *128 rows/CTA
    shl.b32 %u0, %lane, 2; add.u32 %r0, %rBase, %u0; // 4 rows/lane

    shr.u32 %mHalf, %M, 1;
    shr.u32 %mBlk, %M, 5;
    // qBase = pq + rBase/2 + lane*2 (32 lanes x 2B = 64B = 2 exact 32B sectors!)
    shr.u32 %u0, %rBase, 1; shl.b32 %q, %lane, 1; add.u32 %u0, %u0, %q; cvt.u64.u32 %off, %u0;
    add.u64 %qBase1, %pq1, %off; add.u64 %qBase3, %pq3, %off;
    shr.u32 %dOff, %rBase, 5; shr.u32 %u0, %lane, 3; add.u32 %dOff, %dOff, %u0; // 4 blocks of 32 rows
    shl.b32 %u0, %dOff, 1; cvt.u64.u32 %off, %u0;
    add.u64 %dBase1, %pd1, %off; add.u64 %dBase3, %pd3, %off;

    ld.global.u32 %cnt, [%pcnt];
    mov.b32 %cMask, 0x000F000F;
    mov.b32 %cExp,  0x64006400; // f16x2(1024.0, 1024.0)
    mov.b32 %cSub,  0x64086408; // f16x2(1032.0, 1032.0) -> sub yields exact (q - 8) in f16x2!
    mov.b32 %hgu0, 0; mov.b32 %hgu1, 0; mov.b32 %hgu2, 0; mov.b32 %hgu3, 0; // packed (gate_k, up_k) f16x2!
    mov.u32 %i, %wid;

    // 2x unrolled MLP loop + fused Gate+Up Marlin lop3/f16x2 SIMD (computes gate & up in 1 fma.rn.f16x2!)
MTGU_LOOP2:
    add.u32 %i1, %i, 8;
    setp.ge.u32 %p0, %i1, %cnt; @%p0 bra MTGU_TAIL;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %i1, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j1, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv1, [%addr];

    mul.wide.u32 %off, %j0, %mHalf;
    add.u64 %addr, %qBase1, %off; ld.global.u16 %qw1a, [%addr];
    add.u64 %addr, %qBase3, %off; ld.global.u16 %qw3a, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1;
    add.u64 %addr, %dBase1, %off; ld.global.b16 %hd1a, [%addr];
    add.u64 %addr, %dBase3, %off; ld.global.b16 %hd3a, [%addr];

    mul.wide.u32 %off, %j1, %mHalf;
    add.u64 %addr, %qBase1, %off; ld.global.u16 %qw1b, [%addr];
    add.u64 %addr, %qBase3, %off; ld.global.u16 %qw3b, [%addr];
    mul.wide.u32 %off, %j1, %mBlk; shl.b64 %off, %off, 1;
    add.u64 %addr, %dBase1, %off; ld.global.b16 %hd1b, [%addr];
    add.u64 %addr, %dBase3, %off; ld.global.b16 %hd3b, [%addr];

    // Column j0: pack (gate, up) into 1 f16x2 lane pair -> 4 x (lop3 + sub.f16x2 + fma.rn.f16x2)!
    cvt.f32.f16 %dw, %hd1a; mul.f32 %xvd1, %xv0, %dw; cvt.rn.f16.f32 %ht0, %xvd1;
    cvt.f32.f16 %dw, %hd3a; mul.f32 %xvd3, %xv0, %dw; cvt.rn.f16.f32 %ht1, %xvd3;
    mov.b32 %hxvd, {%ht0, %ht1};
    prmt.b32 %q13, %qw1a, %qw3a, 0x5410;
    lop3.b32 %h0, %q13, %cMask, %cExp, 0xEA;
    shr.b32 %q, %q13, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %q13, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %q13, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub;
    sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %hgu0, %hxvd, %h0, %hgu0; fma.rn.f16x2 %hgu1, %hxvd, %h1, %hgu1;
    fma.rn.f16x2 %hgu2, %hxvd, %h2, %hgu2; fma.rn.f16x2 %hgu3, %hxvd, %h3, %hgu3;

    // Column j1: pack (gate, up) into 1 f16x2 lane pair -> 4 x (lop3 + sub.f16x2 + fma.rn.f16x2)!
    cvt.f32.f16 %dw, %hd1b; mul.f32 %xvd1, %xv1, %dw; cvt.rn.f16.f32 %ht0, %xvd1;
    cvt.f32.f16 %dw, %hd3b; mul.f32 %xvd3, %xv1, %dw; cvt.rn.f16.f32 %ht1, %xvd3;
    mov.b32 %hxvd, {%ht0, %ht1};
    prmt.b32 %q13, %qw1b, %qw3b, 0x5410;
    lop3.b32 %h0, %q13, %cMask, %cExp, 0xEA;
    shr.b32 %q, %q13, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %q13, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %q13, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub;
    sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %hgu0, %hxvd, %h0, %hgu0; fma.rn.f16x2 %hgu1, %hxvd, %h1, %hgu1;
    fma.rn.f16x2 %hgu2, %hxvd, %h2, %hgu2; fma.rn.f16x2 %hgu3, %hxvd, %h3, %hgu3;

    add.u32 %i, %i, 16; bra MTGU_LOOP2;

MTGU_TAIL:
    setp.ge.u32 %p0, %i, %cnt; @%p0 bra MTGU_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pidx, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pval, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %j0, %mHalf;
    add.u64 %addr, %qBase1, %off; ld.global.u16 %qw1a, [%addr];
    add.u64 %addr, %qBase3, %off; ld.global.u16 %qw3a, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1;
    add.u64 %addr, %dBase1, %off; ld.global.b16 %hd1a, [%addr];
    add.u64 %addr, %dBase3, %off; ld.global.b16 %hd3a, [%addr];
    cvt.f32.f16 %dw, %hd1a; mul.f32 %xvd1, %xv0, %dw; cvt.rn.f16.f32 %ht0, %xvd1;
    cvt.f32.f16 %dw, %hd3a; mul.f32 %xvd3, %xv0, %dw; cvt.rn.f16.f32 %ht1, %xvd3;
    mov.b32 %hxvd, {%ht0, %ht1};
    prmt.b32 %q13, %qw1a, %qw3a, 0x5410;
    lop3.b32 %h0, %q13, %cMask, %cExp, 0xEA;
    shr.b32 %q, %q13, 4;  lop3.b32 %h1, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %q13, 8;  lop3.b32 %h2, %q, %cMask, %cExp, 0xEA;
    shr.b32 %q, %q13, 12; lop3.b32 %h3, %q, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub;
    sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %hgu0, %hxvd, %h0, %hgu0; fma.rn.f16x2 %hgu1, %hxvd, %h1, %hgu1;
    fma.rn.f16x2 %hgu2, %hxvd, %h2, %hgu2; fma.rn.f16x2 %hgu3, %hxvd, %h3, %hgu3;

MTGU_DONE:
    mov.b32 {%ht0, %ht1}, %hgu0; cvt.f32.f16 %g0, %ht0; cvt.f32.f16 %uA0, %ht1;
    mov.b32 {%ht0, %ht1}, %hgu1; cvt.f32.f16 %g1, %ht0; cvt.f32.f16 %uA1, %ht1;
    mov.b32 {%ht0, %ht1}, %hgu2; cvt.f32.f16 %g2, %ht0; cvt.f32.f16 %uA2, %ht1;
    mov.b32 {%ht0, %ht1}, %hgu3; cvt.f32.f16 %g3, %ht0; cvt.f32.f16 %uA3, %ht1;
    // 8-warp SMEM reduction: each warp stores 128 gate + 128 up floats = 1,024 bytes (lane*32 bytes)
    mov.u64 %sAddr, s_acc;
    shl.b32 %u0, %wid, 10;           // wid * 1024 bytes
    shl.b32 %q, %lane, 5;            // lane * 32 bytes (8 floats)
    add.u32 %u0, %u0, %q;
    cvt.u64.u32 %off, %u0; add.u64 %sAddr, %sAddr, %off;
    st.shared.v4.f32 [%sAddr],      {%g0, %g1, %g2, %g3};
    st.shared.v4.f32 [%sAddr + 16], {%uA0, %uA1, %uA2, %uA3};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTGU_EXIT;
`)
	for w := 1; w < 8; w++ {
		wOff := w * 1024
		fmt.Fprintf(b, `    ld.shared.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%sAddr + %d];
    add.f32 %%g0, %%g0, %%f0; add.f32 %%g1, %%g1, %%f1; add.f32 %%g2, %%g2, %%f2; add.f32 %%g3, %%g3, %%f3;
    ld.shared.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%sAddr + %d];
    add.f32 %%uA0, %%uA0, %%f0; add.f32 %%uA1, %%uA1, %%f1; add.f32 %%uA2, %%uA2, %%f2; add.f32 %%uA3, %%uA3, %%f3;
`, wOff, wOff+16)
	}
	b.WriteString(`
    // Optional R-Sparse (ICLR 2025) pre-SwiGLU low-rank residual: gate += U1*z1, up += U3*z3
    setp.eq.u64 %p1, %pu1, 0; @%p1 bra MTGU_ACT;
    setp.eq.u32 %p1, %rank, 0; @%p1 bra MTGU_ACT;
    mov.u32 %rr, 0;
MTGU_RS_L:
    setp.ge.u32 %p2, %rr, %rank; @%p2 bra MTGU_ACT;
    mul.wide.u32 %off, %rr, 4;
    add.u64 %addr, %pz1, %off; ld.global.f32 %zv, [%addr];
    mul.wide.u32 %uOff, %rr, %M; cvt.u64.u32 %off, %r0; add.u64 %uOff, %uOff, %off; shl.b64 %uOff, %uOff, 1;
    add.u64 %addr, %pu1, %uOff;
    ld.global.v4.b16 {%uh0, %uh1, %uh2, %uh3}, [%addr];
    cvt.f32.f16 %f0, %uh0; cvt.f32.f16 %f1, %uh1; cvt.f32.f16 %f2, %uh2; cvt.f32.f16 %f3, %uh3;
    fma.rn.f32 %g0, %f0, %zv, %g0; fma.rn.f32 %g1, %f1, %zv, %g1;
    fma.rn.f32 %g2, %f2, %zv, %g2; fma.rn.f32 %g3, %f3, %zv, %g3;

    mul.wide.u32 %off, %rr, 4;
    add.u64 %addr, %pz3, %off; ld.global.f32 %zv, [%addr];
    add.u64 %addr, %pu3, %uOff;
    ld.global.v4.b16 {%uh0, %uh1, %uh2, %uh3}, [%addr];
    cvt.f32.f16 %f0, %uh0; cvt.f32.f16 %f1, %uh1; cvt.f32.f16 %f2, %uh2; cvt.f32.f16 %f3, %uh3;
    fma.rn.f32 %uA0, %f0, %zv, %uA0; fma.rn.f32 %uA1, %f1, %zv, %uA1;
    fma.rn.f32 %uA2, %f2, %zv, %uA2; fma.rn.f32 %uA3, %f3, %zv, %uA3;
    add.u32 %rr, %rr, 1; bra MTGU_RS_L;
MTGU_ACT:
`)
	for k := 0; k < 4; k++ {
		fmt.Fprintf(b, "    mul.f32 %%e, %%g%d, 0fBFB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e; mul.f32 %%g%d, %%g%d, %%sig; mul.f32 %%g%d, %%g%d, %%uA%d;\n", k, k, k, k, k, k)
	}
	b.WriteString(`
    mul.wide.u32 %off, %r0, 4; add.u64 %addr, %pout, %off;
    st.global.v4.f32 [%addr], {%g0, %g1, %g2, %g3};
MTGU_EXIT:
    ret;
}
`)
}

// rsparse_mm_nn_f16(f16* W[M,K], f32* X[R,K], f32* Y[R,M], u32 M, u32 K, u32 R)
// Load-time Randomized SVD helper: Y[r, m] = sum_k W[m, k] * X[r, k] (8 ranks/CTA, 4 rows/CTA).
// Grid: (ceil(M/4), ceil(R/8), 1), Block: (32, 4, 1)
func emitRSparseMMNNF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry rsparse_mm_nn_f16(
    .param .u64 p_w, .param .u64 p_x, .param .u64 p_y,
    .param .u32 p_M, .param .u32 p_K, .param .u32 p_R
) {
    .reg .pred %p<3>;
    .reg .b16 %hw;
    .reg .u32 %lane, %wid, %row, %rBase, %M, %K, %R, %k, %u0;
    .reg .u64 %pw, %px, %py, %wRow, %xBase, %kStride, %off, %addr;
    .reg .f32 %w, %xv, %tmp, %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %py, [p_y];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %R, [p_R];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M; @%p0 bra RSMN_EXIT;
    mov.u32 %u0, %ctaid.y; shl.b32 %rBase, %u0, 3;

    mul.wide.u32 %off, %row, %K; shl.b64 %off, %off, 1; add.u64 %wRow, %pw, %off;
    mul.wide.u32 %off, %rBase, %K; shl.b64 %off, %off, 2; add.u64 %xBase, %px, %off;
    mul.wide.u32 %kStride, %K, 4;

    mov.f32 %a0, 0f00000000; mov.f32 %a1, 0f00000000; mov.f32 %a2, 0f00000000; mov.f32 %a3, 0f00000000;
    mov.f32 %a4, 0f00000000; mov.f32 %a5, 0f00000000; mov.f32 %a6, 0f00000000; mov.f32 %a7, 0f00000000;

    mov.u32 %k, %lane;
RSMN_L:
    setp.ge.u32 %p0, %k, %K; @%p0 bra RSMN_RED;
    mul.wide.u32 %off, %k, 2; add.u64 %addr, %wRow, %off;
    ld.global.b16 %hw, [%addr]; cvt.f32.f16 %w, %hw;
    mul.wide.u32 %off, %k, 4; add.u64 %addr, %xBase, %off;
`)
	for r := 0; r < 8; r++ {
		if r > 0 {
			b.WriteString("    add.u64 %addr, %addr, %kStride;\n")
		}
		fmt.Fprintf(b, "    ld.global.f32 %%xv, [%%addr]; fma.rn.f32 %%a%d, %%w, %%xv, %%a%d;\n", r, r)
	}
	b.WriteString(`
    add.u32 %k, %k, 32; bra RSMN_L;
RSMN_RED:
`)
	for r := 0; r < 8; r++ {
		warpReduceSumF32(b, fmt.Sprintf("%%a%d", r), "%tmp")
	}
	b.WriteString(`
    setp.ne.u32 %p0, %lane, 0; @%p0 bra RSMN_EXIT;
    mul.wide.u32 %kStride, %M, 4;
    mul.wide.u32 %off, %rBase, %M; cvt.u64.u32 %addr, %row; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %py, %off;
`)
	for r := 0; r < 8; r++ {
		fmt.Fprintf(b, "    add.u32 %%u0, %%rBase, %d; setp.lt.u32 %%p1, %%u0, %%R; @%%p1 st.global.f32 [%%addr], %%a%d; add.u64 %%addr, %%addr, %%kStride;\n", r, r)
	}
	b.WriteString(`
RSMN_EXIT:
    ret;
}
`)
}

// rsparse_mm_tn_f16(f16* W[M,K], f32* Q[R,M], f32* B[R,K], u32 M, u32 K, u32 R)
// Load-time Randomized SVD helper: B[r, k] = sum_m W[m, k] * Q[r, m] (100% coalesced along K!).
// Grid: (ceil(K/32), ceil(R/8), 1), Block: (32, 4, 1)
func emitRSparseMMTNF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry rsparse_mm_tn_f16(
    .param .u64 p_w, .param .u64 p_q, .param .u64 p_b,
    .param .u32 p_M, .param .u32 p_K, .param .u32 p_R
) {
    .shared .align 16 .f32 s_acc[1024]; // 4 warps x 32 lanes x 8 ranks = 4096B
    .reg .pred %p<3>;
    .reg .b16 %hw;
    .reg .u32 %lane, %wid, %k, %rBase, %M, %K, %R, %m, %u0;
    .reg .u64 %pw, %pq, %pb, %wCol, %qBase, %mStride, %wStride, %off, %addr, %sAddr;
    .reg .f32 %w, %qv, %tmp, %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pq, [p_q]; ld.param.u64 %pb, [p_b];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %R, [p_R];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %k, %u0, 5; add.u32 %k, %k, %lane;
    setp.lt.u32 %p2, %k, %K;
    mov.u32 %u0, %ctaid.y; shl.b32 %rBase, %u0, 3;

    mul.wide.u32 %off, %k, 2; add.u64 %wCol, %pw, %off;
    mul.wide.u32 %wStride, %K, 2;
    mul.wide.u32 %off, %rBase, %M; shl.b64 %off, %off, 2; add.u64 %qBase, %pq, %off;
    mul.wide.u32 %mStride, %M, 4;

    mov.f32 %a0, 0f00000000; mov.f32 %a1, 0f00000000; mov.f32 %a2, 0f00000000; mov.f32 %a3, 0f00000000;
    mov.f32 %a4, 0f00000000; mov.f32 %a5, 0f00000000; mov.f32 %a6, 0f00000000; mov.f32 %a7, 0f00000000;

    @!%p2 bra RSMT_RED;
    mov.u32 %m, %wid;
RSMT_L:
    setp.ge.u32 %p0, %m, %M; @%p0 bra RSMT_RED;
    mul.wide.u32 %off, %m, %K; shl.b64 %off, %off, 1; add.u64 %addr, %wCol, %off;
    ld.global.b16 %hw, [%addr]; cvt.f32.f16 %w, %hw;
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %qBase, %off;
`)
	for r := 0; r < 8; r++ {
		if r > 0 {
			b.WriteString("    add.u64 %addr, %addr, %mStride;\n")
		}
		fmt.Fprintf(b, "    ld.global.f32 %%qv, [%%addr]; fma.rn.f32 %%a%d, %%w, %%qv, %%a%d;\n", r, r)
	}
	b.WriteString(`
    add.u32 %m, %m, 4; bra RSMT_L;
RSMT_RED:
    mov.u64 %sAddr, s_acc;
    shl.b32 %u0, %wid, 10; shl.b32 %m, %lane, 5; add.u32 %u0, %u0, %m;
    cvt.u64.u32 %off, %u0; add.u64 %sAddr, %sAddr, %off;
    st.shared.v4.f32 [%sAddr], {%a0, %a1, %a2, %a3};
    st.shared.v4.f32 [%sAddr + 16], {%a4, %a5, %a6, %a7};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra RSMT_EXIT;
    @!%p2 bra RSMT_EXIT;
`)
	for w := 1; w < 4; w++ {
		wOff := w * 1024
		for r := 0; r < 8; r++ {
			fmt.Fprintf(b, "    ld.shared.f32 %%tmp, [%%sAddr + %d]; add.f32 %%a%d, %%a%d, %%tmp;\n", wOff+r*4, r, r)
		}
	}
	b.WriteString(`
    mul.wide.u32 %mStride, %K, 4;
    mul.wide.u32 %off, %rBase, %K; cvt.u64.u32 %addr, %k; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pb, %off;
`)
	for r := 0; r < 8; r++ {
		fmt.Fprintf(b, "    add.u32 %%u0, %%rBase, %d; setp.lt.u32 %%p1, %%u0, %%R; @%%p1 st.global.f32 [%%addr], %%a%d; add.u64 %%addr, %%addr, %%mStride;\n", r, r)
	}
	b.WriteString(`
RSMT_EXIT:
    ret;
}
`)
}

// rsparse_proj_v_f16(f16* V[R,K], f32* xDrop[K], f32* zOut[R], u32 K)
// Runtime R-Sparse low-rank projection: zOut[r] = dot(V[r,:], xDrop[:]) using 100%-coalesced v4 loads!
// Grid: (R, 1, 1), Block: (256, 1, 1)
func emitRSparseProjVF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry rsparse_proj_v_f16(
    .param .u64 p_v, .param .u64 p_x, .param .u64 p_z, .param .u32 p_K
) {
    .shared .align 4 .f32 s_ss[8];
    .reg .pred %p<3>;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .u32 %tidx, %wid, %lane, %r, %K, %k;
    .reg .u64 %pv, %px, %pz, %vRow, %off, %addr, %sBase;
    .reg .f32 %acc, %v0, %v1, %v2, %v3, %x0, %x1, %x2, %x3, %tmp;

    ld.param.u64 %pv, [p_v]; ld.param.u64 %px, [p_x]; ld.param.u64 %pz, [p_z]; ld.param.u32 %K, [p_K];
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    mov.u32 %r, %ctaid.x;

    mul.wide.u32 %off, %r, %K; shl.b64 %off, %off, 1; add.u64 %vRow, %pv, %off;
    mov.f32 %acc, 0f00000000;
    shl.b32 %k, %tidx, 2;
RSPV_L:
    setp.ge.u32 %p0, %k, %K; @%p0 bra RSPV_RED;
    mul.wide.u32 %off, %k, 2; add.u64 %addr, %vRow, %off;
    ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    mul.wide.u32 %off, %k, 4; add.u64 %addr, %px, %off;
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%addr];
    cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1; cvt.f32.f16 %v2, %h2; cvt.f32.f16 %v3, %h3;
    fma.rn.f32 %acc, %v0, %x0, %acc; fma.rn.f32 %acc, %v1, %x1, %acc;
    fma.rn.f32 %acc, %v2, %x2, %acc; fma.rn.f32 %acc, %v3, %x3, %acc;
    add.u32 %k, %k, 1024; bra RSPV_L;
RSPV_RED:
`)
	warpReduceSumF32(b, "%acc", "%tmp")
	b.WriteString(`
    mov.u64 %sBase, s_ss;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %acc;
    bar.sync 0;
    setp.ne.u32 %p0, %wid, 0; @%p0 bra RSPV_EXIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %acc, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %addr, %sBase, %off; @%p1 ld.shared.f32 %acc, [%addr];
`)
	warpReduceSumF32(b, "%acc", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %r, 4; @%p0 add.u64 %addr, %pz, %off; @%p0 st.global.f32 [%addr], %acc;
RSPV_EXIT:
    ret;
}
`)
}

// rsparse_add_u_f16(f16* U[R,M], f32* z[R], f32* out[M], u32 M, u32 R)
// Runtime R-Sparse low-rank reconstruction: out[m] += sum_r U[r, m] * z[r] (100% coalesced along M!).
// Grid: (ceil(M/256), 1, 1), Block: (256, 1, 1)
func emitRSparseAddUF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry rsparse_add_u_f16(
    .param .u64 p_u, .param .u64 p_z, .param .u64 p_out, .param .u32 p_M, .param .u32 p_R
) {
    .shared .align 16 .f32 s_z[64];
    .reg .pred %p<3>;
    .reg .b16 %hu;
    .reg .u32 %tidx, %m, %M, %R, %r, %u0;
    .reg .u64 %pu, %pz, %pout, %mStride, %uCol, %sBase, %off, %addr;
    .reg .f32 %acc, %uv, %zv, %cur;

    ld.param.u64 %pu, [p_u]; ld.param.u64 %pz, [p_z]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %R, [p_R];

    mov.u32 %tidx, %tid.x;
    mov.u64 %sBase, s_z;
    setp.lt.u32 %p0, %tidx, %R;
    @%p0 mul.wide.u32 %off, %tidx, 4;
    @%p0 add.u64 %addr, %pz, %off; @%p0 ld.global.f32 %zv, [%addr];
    @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %zv;
    bar.sync 0;

    mov.u32 %u0, %ctaid.x; shl.b32 %m, %u0, 8; add.u32 %m, %m, %tidx;
    setp.ge.u32 %p0, %m, %M; @%p0 bra RSAU_EXIT;

    mul.wide.u32 %off, %m, 2; add.u64 %uCol, %pu, %off;
    mul.wide.u32 %mStride, %M, 2;
    mov.f32 %acc, 0f00000000;
    mov.u32 %r, 0;
RSAU_L:
    setp.ge.u32 %p0, %r, %R; @%p0 bra RSAU_ST;
    ld.global.b16 %hu, [%uCol]; cvt.f32.f16 %uv, %hu;
    mul.wide.u32 %off, %r, 4; add.u64 %addr, %sBase, %off; ld.shared.f32 %zv, [%addr];
    fma.rn.f32 %acc, %uv, %zv, %acc;
    add.u64 %uCol, %uCol, %mStride;
    add.u32 %r, %r, 1; bra RSAU_L;
RSAU_ST:
    mul.wide.u32 %off, %m, 4; add.u64 %addr, %pout, %off;
    ld.global.f32 %cur, [%addr]; add.f32 %cur, %cur, %acc; st.global.f32 [%addr], %cur;
RSAU_EXIT:
    ret;
}
`)
}
