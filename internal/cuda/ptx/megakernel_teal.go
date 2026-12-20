package ptx

import (
	"fmt"
	"strings"
)

// emitTEALCompactCTA0L2 runs on CTA 0 ONLY: computes post-norm RMS threshold from s_buf[0..K*4-1] (f32, K <= 2048)
// and warp-ballot compacts directly into L2-resident pActIdx/pActVal (+ pDrop if R-Sparse) and writes count to [pAux + 4].
// Because ONLY CTA 0 writes pActIdx/pActVal, every Split-K CTA sees the exact same deterministic array with zero redundant reads!
func emitTEALCompactCTA0L2(b *strings.Builder, kReg, tauReg, lbl string) {
	fmt.Fprintf(b, `    mov.f32 %%ss, 0f00000000;
    mov.u32 %%i, %%tidx;
%s_SS:
    setp.ge.u32 %%p0, %%i, %s; @%%p0 bra %s_SSD;
    mul.wide.u32 %%off, %%i, 4; add.u64 %%addr, %%sBufBase, %%off; ld.shared.f32 %%v, [%%addr];
    fma.rn.f32 %%ss, %%v, %%v, %%ss;
    add.u32 %%i, %%i, 256; bra %s_SS;
%s_SSD:
`, lbl, kReg, lbl, lbl, lbl)
	warpReduceSumF32(b, "%ss", "%tmp")
	fmt.Fprintf(b, `    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%addr, %%sSSBase, %%off; @%%p0 st.shared.f32 [%%addr], %%ss;
    setp.eq.u32 %%p1, %%tidx, 0; @%%p1 st.shared.u32 [%%sCntBase], 0;
    bar.sync 0;
    setp.eq.u32 %%p0, %%wid, 0; @!%%p0 bra %s_W;
    setp.lt.u32 %%p1, %%lane, 8; mov.f32 %%ss, 0f00000000;
    @%%p1 mul.wide.u32 %%off, %%lane, 4; @%%p1 add.u64 %%addr, %%sSSBase, %%off; @%%p1 ld.shared.f32 %%ss, [%%addr];
`, lbl)
	warpReduceSumF32(b, "%ss", "%tmp")
	fmt.Fprintf(b, `    setp.eq.u32 %%p1, %%lane, 0;
    @%%p1 cvt.rn.f32.u32 %%tmp, %s;
    @%%p1 div.rn.f32 %%ss, %%ss, %%tmp;
    @%%p1 sqrt.approx.f32 %%ss, %%ss;
    @%%p1 mul.f32 %%thresh, %%ss, %s;
    @%%p1 st.shared.f32 [%%sSSBase], %%thresh;
%s_W:
    bar.sync 0;
    ld.shared.f32 %%thresh, [%%sSSBase];
    ld.param.u64 %%pTmp0, [p_dActIdx];
    ld.param.u64 %%pTmp1, [p_dActVal];
    ld.param.u64 %%pTmp2, [p_dDrop];
    ld.param.u64 %%pTmp3, [p_dAux];

    mov.u32 %%i, %%tidx;
%s_CL:
    sub.u32 %%u0, %%i, %%lane;
    setp.ge.u32 %%p0, %%u0, %s; @%%p0 bra %s_CD;
    setp.lt.u32 %%p1, %%i, %s;
    mov.f32 %%v, 0f00000000;
    @%%p1 mul.wide.u32 %%off, %%i, 4; @%%p1 add.u64 %%addr, %%sBufBase, %%off; @%%p1 ld.shared.f32 %%v, [%%addr];
    abs.f32 %%tmp, %%v;
    setp.gt.and.f32 %%pAct, %%tmp, %%thresh, %%p1;

    and.pred %%p2, %%pHasRS, %%p1;
    @%%p2 selp.f32 %%tmp, 0f00000000, %%v, %%pAct;
    @%%p2 add.u64 %%addr, %%pTmp2, %%off; @%%p2 st.global.f32 [%%addr], %%tmp;

    vote.sync.ballot.b32 %%mask, %%pAct, 0xffffffff;
    setp.eq.u32 %%p2, %%mask, 0; @%%p2 bra %s_CN;
    popc.b32 %%wCnt, %%mask;
    mov.u32 %%wBase, 0;
    setp.eq.u32 %%p3, %%lane, 0;
    @%%p3 atom.shared.add.u32 %%wBase, [%%sCntBase], %%wCnt;
    shfl.sync.idx.b32 %%wBase, %%wBase, 0, 31, 0xffffffff;

    @%%pAct and.b32 %%u0, %%mask, %%lMask;
    @%%pAct popc.b32 %%u1, %%u0;
    @%%pAct add.u32 %%u1, %%wBase, %%u1;
    @%%pAct mul.wide.u32 %%off, %%u1, 4;
    @%%pAct add.u64 %%addr, %%pTmp0, %%off; @%%pAct st.global.u32 [%%addr], %%i;
    @%%pAct add.u64 %%addr, %%pTmp1, %%off; @%%pAct st.global.f32 [%%addr], %%v;
%s_CN:
    add.u32 %%i, %%i, 256; bra %s_CL;
%s_CD:
    bar.sync 0;
    setp.eq.u32 %%p0, %%tidx, 0;
    @%%p0 ld.shared.u32 %%u0, [%%sCntBase];
    @%%p0 st.global.u32 [%%pTmp3 + 4], %%u0;
`, kReg, tauReg, lbl, lbl, kReg, lbl, kReg, lbl, lbl, lbl, lbl)
}

// emitTEALMatVec256L2 emits the 256-row/CTA (8 rows/lane = 128B full GDDR6 cache line!)
// Marlin lop3+f16x2 SIMD column-sparse MatVec reading L2-resident dActiveIdx/dActiveVal + 8-warp SMEM reduction.
// Expects: %pq, %pd, %rBase, %mHalf, %mBlk, %cnt, %splitIdx, %nSplits set; writes 8 f32 results to %a0..%a7 in warp 0.
func emitTEALMatVec256L2(b *strings.Builder, lbl string) {
	fmt.Fprintf(b, `    ld.param.u64 %%pTmp0, [p_dActIdx];
    ld.param.u64 %%pTmp1, [p_dActVal];
    // qBase = pq + rBase/2 + lane*4 (32 lanes x 4B = 128B full cache line!)
    shr.u32 %%u0, %%rBase, 1; shl.b32 %%u1, %%lane, 2; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%qBase, %%pq, %%off;
    shr.u32 %%u0, %%rBase, 5; shr.u32 %%u1, %%lane, 2; add.u32 %%u0, %%u0, %%u1;
    shl.b32 %%u0, %%u0, 1; cvt.u64.u32 %%off, %%u0; add.u64 %%dBase, %%pd, %%off;

    shl.b32 %%stride, %%nSplits, 3;
    shl.b32 %%stride2, %%stride, 1;
    shl.b32 %%i, %%splitIdx, 3; add.u32 %%i, %%i, %%wid;
    mov.b32 %%ha0, 0; mov.b32 %%ha1, 0; mov.b32 %%ha2, 0; mov.b32 %%ha3, 0;

%s_L2:
    add.u32 %%i1, %%i, %%stride;
    setp.ge.u32 %%p0, %%i1, %%cnt; @%%p0 bra %s_LT;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pTmp0, %%off; ld.global.u32 %%j0, [%%addr];
    add.u64 %%addr, %%pTmp1, %%off; ld.global.f32 %%xv0, [%%addr];
    mul.wide.u32 %%off, %%i1, 4;
    add.u64 %%addr, %%pTmp0, %%off; ld.global.u32 %%j1, [%%addr];
    add.u64 %%addr, %%pTmp1, %%off; ld.global.f32 %%xv1, [%%addr];

    mul.wide.u32 %%off, %%j0, %%mHalf; add.u64 %%addr, %%qBase, %%off; ld.global.u32 %%qw0, [%%addr];
    mul.wide.u32 %%off, %%j0, %%mBlk; shl.b64 %%off, %%off, 1; add.u64 %%addr, %%dBase, %%off; ld.global.b16 %%hd0, [%%addr];
    mul.wide.u32 %%off, %%j1, %%mHalf; add.u64 %%addr, %%qBase, %%off; ld.global.u32 %%qw1, [%%addr];
    mul.wide.u32 %%off, %%j1, %%mBlk; shl.b64 %%off, %%off, 1; add.u64 %%addr, %%dBase, %%off; ld.global.b16 %%hd1, [%%addr];

    cvt.f32.f16 %%dw0, %%hd0; mul.f32 %%xvd0, %%xv0, %%dw0; cvt.rn.f16.f32 %%ht0, %%xvd0; mov.b32 %%hxvd0, {%%ht0, %%ht0};
    cvt.f32.f16 %%dw1, %%hd1; mul.f32 %%xvd1, %%xv1, %%dw1; cvt.rn.f16.f32 %%ht1, %%xvd1; mov.b32 %%hxvd1, {%%ht1, %%ht1};

    lop3.b32 %%h0, %%qw0, %%cMask, %%cExp, 0xEA;
    shr.b32 %%u0, %%qw0, 4;  lop3.b32 %%h1, %%u0, %%cMask, %%cExp, 0xEA;
    shr.b32 %%u0, %%qw0, 8;  lop3.b32 %%h2, %%u0, %%cMask, %%cExp, 0xEA;
    shr.b32 %%u0, %%qw0, 12; lop3.b32 %%h3, %%u0, %%cMask, %%cExp, 0xEA;
    sub.f16x2 %%h0, %%h0, %%cSub; sub.f16x2 %%h1, %%h1, %%cSub;
    sub.f16x2 %%h2, %%h2, %%cSub; sub.f16x2 %%h3, %%h3, %%cSub;
    fma.rn.f16x2 %%ha0, %%hxvd0, %%h0, %%ha0; fma.rn.f16x2 %%ha1, %%hxvd0, %%h1, %%ha1;
    fma.rn.f16x2 %%ha2, %%hxvd0, %%h2, %%ha2; fma.rn.f16x2 %%ha3, %%hxvd0, %%h3, %%ha3;

    lop3.b32 %%h0, %%qw1, %%cMask, %%cExp, 0xEA;
    shr.b32 %%u0, %%qw1, 4;  lop3.b32 %%h1, %%u0, %%cMask, %%cExp, 0xEA;
    shr.b32 %%u0, %%qw1, 8;  lop3.b32 %%h2, %%u0, %%cMask, %%cExp, 0xEA;
    shr.b32 %%u0, %%qw1, 12; lop3.b32 %%h3, %%u0, %%cMask, %%cExp, 0xEA;
    sub.f16x2 %%h0, %%h0, %%cSub; sub.f16x2 %%h1, %%h1, %%cSub;
    sub.f16x2 %%h2, %%h2, %%cSub; sub.f16x2 %%h3, %%h3, %%cSub;
    fma.rn.f16x2 %%ha0, %%hxvd1, %%h0, %%ha0; fma.rn.f16x2 %%ha1, %%hxvd1, %%h1, %%ha1;
    fma.rn.f16x2 %%ha2, %%hxvd1, %%h2, %%ha2; fma.rn.f16x2 %%ha3, %%hxvd1, %%h3, %%ha3;

    add.u32 %%i, %%i, %%stride2; bra %s_L2;
%s_LT:
    setp.ge.u32 %%p0, %%i, %%cnt; @%%p0 bra %s_LD;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pTmp0, %%off; ld.global.u32 %%j0, [%%addr];
    add.u64 %%addr, %%pTmp1, %%off; ld.global.f32 %%xv0, [%%addr];
    mul.wide.u32 %%off, %%j0, %%mHalf; add.u64 %%addr, %%qBase, %%off; ld.global.u32 %%qw0, [%%addr];
    mul.wide.u32 %%off, %%j0, %%mBlk; shl.b64 %%off, %%off, 1; add.u64 %%addr, %%dBase, %%off; ld.global.b16 %%hd0, [%%addr];
    cvt.f32.f16 %%dw0, %%hd0; mul.f32 %%xvd0, %%xv0, %%dw0; cvt.rn.f16.f32 %%ht0, %%xvd0; mov.b32 %%hxvd0, {%%ht0, %%ht0};
    lop3.b32 %%h0, %%qw0, %%cMask, %%cExp, 0xEA;
    shr.b32 %%u0, %%qw0, 4;  lop3.b32 %%h1, %%u0, %%cMask, %%cExp, 0xEA;
    shr.b32 %%u0, %%qw0, 8;  lop3.b32 %%h2, %%u0, %%cMask, %%cExp, 0xEA;
    shr.b32 %%u0, %%qw0, 12; lop3.b32 %%h3, %%u0, %%cMask, %%cExp, 0xEA;
    sub.f16x2 %%h0, %%h0, %%cSub; sub.f16x2 %%h1, %%h1, %%cSub;
    sub.f16x2 %%h2, %%h2, %%cSub; sub.f16x2 %%h3, %%h3, %%cSub;
    fma.rn.f16x2 %%ha0, %%hxvd0, %%h0, %%ha0; fma.rn.f16x2 %%ha1, %%hxvd0, %%h1, %%ha1;
    fma.rn.f16x2 %%ha2, %%hxvd0, %%h2, %%ha2; fma.rn.f16x2 %%ha3, %%hxvd0, %%h3, %%ha3;
%s_LD:
    mov.b32 {%%ht0, %%ht1}, %%ha0; cvt.f32.f16 %%a0, %%ht0; cvt.f32.f16 %%a4, %%ht1;
    mov.b32 {%%ht0, %%ht1}, %%ha1; cvt.f32.f16 %%a1, %%ht0; cvt.f32.f16 %%a5, %%ht1;
    mov.b32 {%%ht0, %%ht1}, %%ha2; cvt.f32.f16 %%a2, %%ht0; cvt.f32.f16 %%a6, %%ht1;
    mov.b32 {%%ht0, %%ht1}, %%ha3; cvt.f32.f16 %%a3, %%ht0; cvt.f32.f16 %%a7, %%ht1;

    // 8-warp SMEM reduction in s_buf[0..8191] (8 warps x 256 floats = 8,192B!)
    shl.b32 %%u0, %%wid, 10; shl.b32 %%u1, %%lane, 5; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%sAddr, %%sBufBase, %%off;
    st.shared.v4.f32 [%%sAddr], {%%a0, %%a1, %%a2, %%a3};
    st.shared.v4.f32 [%%sAddr + 16], {%%a4, %%a5, %%a6, %%a7};
    bar.sync 0;
    setp.ne.u32 %%p0, %%wid, 0; @%%p0 bra %s_REND;
`, lbl, lbl, lbl, lbl, lbl, lbl, lbl)
	for w := 1; w < 8; w++ {
		wOff := w * 1024
		fmt.Fprintf(b, `    ld.shared.v4.f32 {%%t0, %%t1, %%t2, %%t3}, [%%sAddr + %d];
    add.f32 %%a0, %%a0, %%t0; add.f32 %%a1, %%a1, %%t1; add.f32 %%a2, %%a2, %%t2; add.f32 %%a3, %%a3, %%t3;
    ld.shared.v4.f32 {%%t0, %%t1, %%t2, %%t3}, [%%sAddr + %d];
    add.f32 %%a4, %%a4, %%t0; add.f32 %%a5, %%a5, %%t1; add.f32 %%a6, %%a6, %%t2; add.f32 %%a7, %%a7, %%t3;
`, wOff, wOff+16)
	}
	fmt.Fprintf(b, "%s_REND:\n", lbl)
}

// emitRSparseProjL2 computes z[r] = dot(V[r,:], dDrop[0..K-1]) across 1 warp (32 lanes)
// and stores to [pZOut + r*4]. Uses coalesced v4.b16 + v4.f32 loads!
func emitRSparseProjL2(b *strings.Builder, pVReg, rReg, kReg, pZReg, lbl string) {
	fmt.Fprintf(b, `    ld.param.u64 %%pTmp2, [p_dDrop];
    mul.wide.u32 %%off, %s, %s; shl.b64 %%off, %%off, 1; add.u64 %%qBase, %s, %%off;
    mov.f32 %%ss, 0f00000000;
    shl.b32 %%i, %%lane, 2;
%s_L:
    setp.ge.u32 %%p0, %%i, %s; @%%p0 bra %s_D;
    mul.wide.u32 %%off, %%i, 2; add.u64 %%addr, %%qBase, %%off;
    ld.global.v4.b16 {%%hd0, %%hd1, %%ht0, %%ht1}, [%%addr];
    mul.wide.u32 %%off, %%i, 4; add.u64 %%addr, %%pTmp2, %%off;
    ld.global.v4.f32 {%%t0, %%t1, %%t2, %%t3}, [%%addr];
    cvt.f32.f16 %%v, %%hd0; fma.rn.f32 %%ss, %%v, %%t0, %%ss;
    cvt.f32.f16 %%v, %%hd1; fma.rn.f32 %%ss, %%v, %%t1, %%ss;
    cvt.f32.f16 %%v, %%ht0; fma.rn.f32 %%ss, %%v, %%t2, %%ss;
    cvt.f32.f16 %%v, %%ht1; fma.rn.f32 %%ss, %%v, %%t3, %%ss;
    add.u32 %%i, %%i, 128; bra %s_L;
%s_D:
`, rReg, kReg, pVReg, lbl, kReg, lbl, lbl, lbl)
	warpReduceSumF32(b, "%ss", "%tmp")
	fmt.Fprintf(b, `    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 mul.wide.u32 %%off, %s, 4; @%%p0 add.u64 %%addr, %s, %%off; @%%p0 st.global.f32 [%%addr], %%ss;
`, rReg, pZReg)
}

// megakernel_teal_q4_0: Wave 28 v2 Ultra-Lean 120-CTA (3 CTAs/SM = 960 warps!) Persistent TEAL (+ R-Sparse) Megakernel!
//   - Only 8.7 KB SMEM/CTA (leaves 38 KB L1 cache/SM!) + on-demand ld.param loads (<= 80 regs, 0 spills -> 3 CTAs/SM!)
//   - Zero discrete per-layer launches (576-1,008 launches -> 1 launch!)
//   - Zero global FP32 Split-K atomics (atomic-free L2 dPart buffer + single-pass zero-redundant materialization!)
//   - Single-wave 128-row/CTA Gate+Up+SwiGLU (86 tiles <= 120 CTAs = 0 wave tail + 33% less colD DRAM traffic!)
//   - Zero BAR2 grid barrier (fused QK-Norm + RoPE + KV-Store + 8-warp f16x2 FlashDecode!)
//   - Marlin lop3.b32 + f16x2 SIMD unpack on every projection!
//   - 100% CUDA Graph, Burst-8, and Exact MIPS-LM compatible!
// Grid: (SMCount*3, 1, 1), Block: (32, 8, 1)
func emitMegakernelTEALQ4_0(b *strings.Builder) {
	b.WriteString(`
.visible .entry megakernel_teal_q4_0(
    .param .u64 p_layers,     // [nLayers] TEALLayerDesc (304B stride)
    .param .u64 p_dX,         // [dim] f32 residual stream (ping)
    .param .u64 p_dXB,        // [dim] f32 residual stream (pong)
    .param .u64 p_dPart,      // [16 * max(totQKV, dim)] f32 atomic-free Split-K L2 buffer
    .param .u64 p_dAttnOut,   // [qDim] f32
    .param .u64 p_dHB,        // [hidden] f32
    .param .u64 p_dActIdx,    // [maxK] u32 active column indices in L2
    .param .u64 p_dActVal,    // [maxK] f32 active column values in L2
    .param .u64 p_dDrop,      // [maxK] f32 R-Sparse x_dropped in L2
    .param .u64 p_dRSZ,       // [192] f32 R-Sparse z buffers (3 x 64)
    .param .u64 p_dAux,       // [4] u32: [f32 dSS, u32 dCnt, pad, pad]
    .param .u64 p_ropeCos,    // [maxSeq, rotDim/2] f32
    .param .u64 p_ropeSin,    // [maxSeq, rotDim/2] f32
    .param .u64 p_dCtrl,      // [6] u32: [tok, pos, seqLen, pad, skipLo, skipHi]
    .param .u64 p_dBar,       // [2] u32: [arriveCount, generation]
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
    .param .u32 p_rank,
    .param .f32 p_eps,
    .param .f32 p_attnScale,
    .param .f32 p_tauAttn,
    .param .f32 p_tauFFN,
    .param .f32 p_tauW2
)
.maxntid 256, 1, 1
.minnctapersm 3
{
    // Ultra-lean 8.7 KB SMEM/CTA (3 CTAs/SM = 26 KB SMEM + 38 KB L1 cache/SM on T4!):
    //   s_buf[0..8191] : 8KB multi-purpose (CTA 0 x_cur/norm for dim<=2048, OR 8-warp 256-row/128-row s_acc!)
    .shared .align 16 .b8  s_buf[8192];
    .shared .align 16 .f32 s_ss[128]; // 512B: warp sums OR R-Sparse z1[0..63]+z3[0..63] cache!
    .shared .align 16 .u32 s_cnt[4];

    .reg .pred %p<6>, %pAct, %pHasRS, %pIsKVW, %pPendW2;
    .reg .b16 %hd0, %hd1, %ht0, %ht1, %hk, %hv;
    .reg .b32 %cMask, %cExp, %cSub, %hxvd0, %hxvd1, %h0, %h1, %h2, %h3, %ha0, %ha1, %ha2, %ha3;
    .reg .b32 %hq01, %hq23, %hk01, %hk23, %q13;
    .reg .u32 %tidx, %wid, %lane, %cta, %nCTAs, %gw, %barGen, %lMask;
    .reg .u32 %nLayers, %layer, %dim, %qDim, %kvDim, %hidden, %hd, %rank;
    .reg .u32 %pos, %seqLen, %slot, %totQKV, %qkDim, %gqa, %kvh, %halfR, %rIdx, %dIdx, %t;
    .reg .u32 %nTiles, %nSplits, %tileIdx, %splitIdx, %sQKV, %sDim, %rBase, %r0, %mHalf, %mBlk;
    .reg .u32 %cnt, %i, %i1, %stride, %stride2, %j0, %j1, %qw0, %qw1, %qw3a, %qw3b, %mask, %wCnt, %wBase, %rr, %u0, %u1;
    .reg .u64 %ldBase, %pdPart, %pBar, %skipMask, %sBufBase, %sSSBase, %sCntBase, %sAddr;
    .reg .u64 %pTmp0, %pTmp1, %pTmp2, %pTmp3, %pq, %pd, %pq3, %pd3, %qBase, %dBase, %qBase3, %dBase3, %pPrevU2, %off, %addr;
    .reg .f32 %eps, %ss, %invRms, %thresh, %v, %wv, %tmp, %tauQKV;
    .reg .f32 %xv0, %xv1, %dw0, %dw1, %xvd0, %xvd1, %zv, %cVal, %sVal, %e, %sig;
    .reg .f32 %a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %t0, %t1, %t2, %t3;
    .reg .f32 %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %m, %l, %mNew, %eOld, %eNew, %dot;

    ld.param.u64 %pdPart, [p_dPart];
    ld.param.u64 %pBar, [p_dBar];
    ld.param.u32 %nLayers, [p_nLayers]; ld.param.u32 %dim, [p_dim]; ld.param.u32 %qDim, [p_qDim];
    ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %hidden, [p_hidden];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rank, [p_rank];
    ld.param.f32 %eps, [p_eps];
    ld.param.f32 %tauQKV, [p_tauAttn]; mul.f32 %tauQKV, %tauQKV, 0f3F000000;

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;
    mov.u32 %cta, %ctaid.x; mov.u32 %nCTAs, %nctaid.x;
    shl.b32 %u0, %cta, 3; add.u32 %gw, %u0, %wid;

    mov.u32 %u0, 1; shl.b32 %lMask, %u0, %lane; sub.u32 %lMask, %lMask, 1;
    mov.u64 %sBufBase, s_buf; mov.u64 %sSSBase, s_ss; mov.u64 %sCntBase, s_cnt;
    mov.b32 %cMask, 0x000F000F;
    mov.b32 %cExp,  0x64006400;
    mov.b32 %cSub,  0x64086408;

    setp.gt.u32 %pHasRS, %rank, 0;
    setp.lt.u32 %pPendW2, 1, 0;
    mov.u64 %pPrevU2, 0;

    ld.param.u64 %pTmp0, [p_dCtrl];
    ld.global.u32 %pos, [%pTmp0 + 4];
    ld.global.u32 %seqLen, [%pTmp0 + 8];
    ld.global.u64 %skipMask, [%pTmp0 + 16];
    ld.param.u32 %u0, [p_maxSeq];
    rem.u32 %slot, %pos, %u0;
    ld.acquire.gpu.global.u32 %barGen, [%pBar + 4];

    add.u32 %qkDim, %qDim, %kvDim;
    add.u32 %totQKV, %qkDim, %kvDim;
    ld.param.u32 %u0, [p_nHeads]; ld.param.u32 %u1, [p_nKV]; div.u32 %gqa, %u0, %u1;
    ld.param.u32 %u0, [p_rotDim]; shr.u32 %halfR, %u0, 1;

    // Atomic-free K-split counts (clamped to [1, 16]) across all 120 CTAs!
    shr.u32 %u0, %totQKV, 8;
    div.u32 %sQKV, %nCTAs, %u0;
    max.u32 %sQKV, %sQKV, 1; min.u32 %sQKV, %sQKV, 16;

    shr.u32 %u0, %dim, 8;
    div.u32 %sDim, %nCTAs, %u0;
    max.u32 %sDim, %sDim, 1; min.u32 %sDim, %sDim, 16;

    // =================== MAIN LAYER LOOP (0 .. nLayers-1) ===================
    mov.u32 %layer, 0;
MTM_LAYER:
    setp.ge.u32 %p0, %layer, %nLayers; @%p0 bra MTM_EXIT;
    shr.b64 %off, %skipMask, %layer; and.b64 %off, %off, 1;
    setp.ne.u64 %p0, %off, 0; @%p0 bra MTM_NEXT_L;
    ld.param.u64 %pTmp0, [p_layers];
    mul.wide.u32 %off, %layer, 304; add.u64 %ldBase, %pTmp0, %off;

    // ---------- PHASE 1A: Materialize Prev W2 (if pending) + RMSNorm + Compact into L2 ----------
    // When R-Sparse is active & W2 pending: dim/256 CTAs materialize U2*z2 in parallel (0 redundant U2 reads!)
    @!%pPendW2 bra MTM_P1_C0;
    setp.eq.u64 %p2, %pPrevU2, 0;
    @%p2 bra MTM_P1_C0;
    shr.u32 %u0, %dim, 8;
    setp.ge.u32 %p0, %cta, %u0; @%p0 bra MTM_P1_RSB;
    ld.param.u64 %pTmp0, [p_dRSZ];
    setp.lt.u32 %p3, %tidx, %rank;
    @%p3 mul.wide.u32 %off, %tidx, 4;
    @%p3 add.u64 %addr, %pTmp0, %off; @%p3 ld.global.f32 %zv, [%addr];
    @%p3 add.u64 %addr, %sSSBase, 64; @%p3 add.u64 %addr, %addr, %off; @%p3 st.shared.f32 [%addr], %zv;
    bar.sync 0;
    shl.b32 %u0, %cta, 8; add.u32 %i, %u0, %tidx;
    ld.param.u64 %pTmp1, [p_dXB]; ld.param.u64 %pTmp2, [p_dX];
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pTmp1, %off; ld.global.f32 %v, [%addr];
    mov.u32 %rr, 0;
MTM_P1R_SP:
    setp.ge.u32 %p1, %rr, %sDim; @%p1 bra MTM_P1R_U2;
    mad.lo.u32 %u0, %rr, %dim, %i; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pdPart, %off; ld.global.f32 %tmp, [%addr]; add.f32 %v, %v, %tmp;
    add.u32 %rr, %rr, 1; bra MTM_P1R_SP;
MTM_P1R_U2:
    mov.u32 %rr, 0;
MTM_P1R_UL:
    setp.ge.u32 %p1, %rr, %rank; @%p1 bra MTM_P1R_ST;
    mad.lo.u32 %u0, %rr, %dim, %i; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %pPrevU2, %off; ld.global.b16 %ht0, [%addr]; cvt.f32.f16 %tmp, %ht0;
    mul.wide.u32 %off, %rr, 4; add.u64 %addr, %sSSBase, 64; add.u64 %addr, %addr, %off; ld.shared.f32 %zv, [%addr];
    fma.rn.f32 %v, %tmp, %zv, %v;
    add.u32 %rr, %rr, 1; bra MTM_P1R_UL;
MTM_P1R_ST:
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pTmp2, %off; st.global.f32 [%addr], %v;
MTM_P1_RSB:
    setp.lt.u32 %pPendW2, 1, 0; // already materialized into dX!
`)
	emitGridBarrier(b, "MTM_BAR1R")
	b.WriteString(`
MTM_P1_C0:
    // ONLY CTA 0 reads dX (+ dPart if !R-Sparse & pPendW2), commits dX, runs RMSNorm + Compact into L2!
    setp.ne.u32 %p0, %cta, 0; @%p0 bra MTM_P1_BAR;
    ld.param.u64 %pTmp0, [p_dX];
    ld.param.u64 %pTmp1, [p_dXB];
    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %tidx;
    @!%pPendW2 bra MTM_P1_LX;
MTM_P1_M1:
    setp.ge.u32 %p0, %i, %dim; @%p0 bra MTM_P1_SS_RED;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pTmp1, %off; ld.global.f32 %v, [%addr];
    mov.u32 %rr, 0;
MTM_P1_SP:
    setp.ge.u32 %p1, %rr, %sDim; @%p1 bra MTM_P1_SPD;
    mad.lo.u32 %u0, %rr, %dim, %i; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pdPart, %off; ld.global.f32 %tmp, [%addr]; add.f32 %v, %v, %tmp;
    add.u32 %rr, %rr, 1; bra MTM_P1_SP;
MTM_P1_SPD:
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %v;
    add.u64 %addr, %pTmp0, %off;    st.global.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256; bra MTM_P1_M1;

MTM_P1_LX:
    setp.ge.u32 %p0, %i, %dim; @%p0 bra MTM_P1_SS_RED;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pTmp0, %off;    ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256; bra MTM_P1_LX;

MTM_P1_SS_RED:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sSSBase, %off; @%p0 st.shared.f32 [%addr], %ss;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra MTM_P1_RNW;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %ss, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %addr, %sSSBase, %off; @%p1 ld.shared.f32 %ss, [%addr];
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f32.u32 %tmp, %dim; @%p1 div.rn.f32 %ss, %ss, %tmp;
    @%p1 add.f32 %ss, %ss, %eps; @%p1 rsqrt.approx.f32 %invRms, %ss;
    @%p1 st.shared.f32 [%sSSBase], %invRms;
MTM_P1_RNW:
    bar.sync 0;
    ld.shared.f32 %invRms, [%sSSBase];
    ld.global.u64 %pTmp0, [%ldBase + 0];
    mov.u32 %i, %tidx;
MTM_P1_RN:
    setp.ge.u32 %p0, %i, %dim; @%p0 bra MTM_P1_RND;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBufBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pTmp0, %off;    ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 256; bra MTM_P1_RN;
MTM_P1_RND:
    bar.sync 0;
`)
	emitTEALCompactCTA0L2(b, "%dim", "%tauQKV", "MTM_C1")
	b.WriteString(`
MTM_P1_BAR:
    setp.lt.u32 %pPendW2, 1, 0;
`)
	emitGridBarrier(b, "MTM_BAR1C")
	b.WriteString(`
    // Optional R-Sparse V*dDrop for Q, K, V in warps gw < 3*rank (0 extra barriers!)
    @!%pHasRS bra MTM_QKV_GO;
    shl.b32 %u0, %rank, 1; add.u32 %u1, %u0, %rank;
    setp.ge.u32 %p0, %gw, %u1; @%p0 bra MTM_QKV_GO;
    ld.param.u64 %pTmp3, [p_dRSZ];
    setp.lt.u32 %p1, %gw, %rank; @%p1 bra MTM_RS_VQ;
    setp.lt.u32 %p2, %gw, %u0;   @%p2 bra MTM_RS_VK;
    ld.global.u64 %pTmp0, [%ldBase + 232]; sub.u32 %rr, %gw, %u0; add.u64 %pTmp3, %pTmp3, 512; bra MTM_RS_QKV_RUN;
MTM_RS_VK:
    ld.global.u64 %pTmp0, [%ldBase + 216]; sub.u32 %rr, %gw, %rank; add.u64 %pTmp3, %pTmp3, 256; bra MTM_RS_QKV_RUN;
MTM_RS_VQ:
    ld.global.u64 %pTmp0, [%ldBase + 200]; mov.u32 %rr, %gw;
MTM_RS_QKV_RUN:
    setp.eq.u64 %p0, %pTmp0, 0; @%p0 bra MTM_QKV_GO;
`)
	emitRSparseProjL2(b, "%pTmp0", "%rr", "%dim", "%pTmp3", "MTM_RPV1")
	b.WriteString(`
MTM_QKV_GO:
    // Fused Q+K+V (256 rows/tile x sQKV splits = 120/120 CTAs = 960 warps!) -> dPart
    ld.param.u64 %pTmp3, [p_dAux]; ld.global.u32 %cnt, [%pTmp3 + 4];
    shr.u32 %nTiles, %totQKV, 8;
    mov.u32 %nSplits, %sQKV;
    mul.lo.u32 %u0, %nTiles, %nSplits;
    setp.ge.u32 %p0, %cta, %u0; @%p0 bra MTM_QKV_DONE;
    div.u32 %tileIdx, %cta, %nSplits;
    rem.u32 %splitIdx, %cta, %nSplits;
    shl.b32 %u0, %tileIdx, 8;
    setp.lt.u32 %p1, %u0, %qDim;  @%p1 bra MTM_QKV_Q;
    setp.lt.u32 %p2, %u0, %qkDim; @%p2 bra MTM_QKV_K;
    ld.global.u64 %pq, [%ldBase + 40]; ld.global.u64 %pd, [%ldBase + 48];
    sub.u32 %rBase, %u0, %qkDim; shr.u32 %mHalf, %kvDim, 1; shr.u32 %mBlk, %kvDim, 5; bra MTM_QKV_M;
MTM_QKV_K:
    ld.global.u64 %pq, [%ldBase + 24]; ld.global.u64 %pd, [%ldBase + 32];
    sub.u32 %rBase, %u0, %qDim; shr.u32 %mHalf, %kvDim, 1; shr.u32 %mBlk, %kvDim, 5; bra MTM_QKV_M;
MTM_QKV_Q:
    ld.global.u64 %pq, [%ldBase + 8]; ld.global.u64 %pd, [%ldBase + 16];
    mov.u32 %rBase, %u0; shr.u32 %mHalf, %qDim, 1; shr.u32 %mBlk, %qDim, 5;
MTM_QKV_M:
`)
	emitTEALMatVec256L2(b, "MTM_QKV")
	b.WriteString(`
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTM_QKV_DONE;
    shl.b32 %u0, %tileIdx, 8; shl.b32 %u1, %lane, 3; add.u32 %r0, %u0, %u1;
    mad.lo.u32 %u0, %splitIdx, %totQKV, %r0;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pdPart, %off;
    st.global.v4.f32 [%addr],      {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%addr + 16], {%a4, %a5, %a6, %a7};
MTM_QKV_DONE:
`)
	emitGridBarrier(b, "MTM_BAR1")

	// ---------- FUSED PHASE 2+3: Merge QKV dPart + Bias + U*z + QK-Norm + RoPE + KV-Store + f16x2 FlashDecode (ZERO BAR2!) ----------
	b.WriteString(`
    ld.param.u32 %u0, [p_nHeads];
    setp.ge.u32 %p0, %cta, %u0; @%p0 bra MTM_ATTN_DONE;
    div.u32 %kvh, %cta, %gqa;
    rem.u32 %u0, %cta, %gqa;
    setp.eq.u32 %pIsKVW, %u0, 0;
    ld.param.u64 %pq, [p_ropeCos]; ld.param.u64 %pd, [p_ropeSin];
    mul.wide.u32 %off, %pos, %halfR; shl.b64 %off, %off, 2;
    add.u64 %qBase, %pq, %off; add.u64 %dBase, %pd, %off; // cosP, sinP

    // Warp 0: Merge dPart Q + bq + (Uq*zQ) -> optional Q-Norm -> RoPE -> s_buf[0..511]
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTM_CHK_W1;
    ld.global.u64 %pTmp0, [%ldBase + 72];  // bq
    ld.global.u64 %pTmp1, [%ldBase + 192]; // Uq
    ld.param.u64  %pTmp2, [p_dRSZ];
    mul.lo.u32 %rBase, %cta, %hd;
    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %lane;
MTM_Q_MRG:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MTM_Q_MRGD;
    add.u32 %r0, %rBase, %i;
    mov.f32 %v, 0f00000000;
    mov.u32 %rr, 0;
MTM_Q_SPL:
    setp.ge.u32 %p1, %rr, %sQKV; @%p1 bra MTM_Q_SPD;
    mad.lo.u32 %u0, %rr, %totQKV, %r0; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pdPart, %off; ld.global.f32 %tmp, [%addr]; add.f32 %v, %v, %tmp;
    add.u32 %rr, %rr, 1; bra MTM_Q_SPL;
MTM_Q_SPD:
    setp.ne.u64 %p1, %pTmp0, 0;
    @%p1 mul.wide.u32 %off, %r0, 4; @%p1 add.u64 %addr, %pTmp0, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %v, %v, %tmp;
    setp.ne.u64 %p1, %pTmp1, 0; and.pred %p1, %p1, %pHasRS; @!%p1 bra MTM_Q_ST;
    mov.u32 %rr, 0;
MTM_Q_RS:
    setp.ge.u32 %p1, %rr, %rank; @%p1 bra MTM_Q_ST;
    mad.lo.u32 %u0, %rr, %qDim, %r0; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %pTmp1, %off; ld.global.b16 %ht0, [%addr]; cvt.f32.f16 %tmp, %ht0;
    mul.wide.u32 %off, %rr, 4; add.u64 %addr, %pTmp2, %off; ld.global.f32 %zv, [%addr];
    fma.rn.f32 %v, %tmp, %zv, %v;
    add.u32 %rr, %rr, 1; bra MTM_Q_RS;
MTM_Q_ST:
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MTM_Q_MRG;
MTM_Q_MRGD:
    ld.global.u64 %pTmp3, [%ldBase + 104]; // qNorm
    setp.eq.u64 %p1, %pTmp3, 0; @%p1 bra MTM_Q_ROPE;
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MTM_QN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MTM_Q_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBufBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pTmp3, %off;    ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MTM_QN_WR;
MTM_Q_ROPE:
    bar.warp.sync 0xffffffff;
    ld.param.u32 %u1, [p_neox]; setp.ne.u32 %p1, %u1, 0;
    mov.u32 %rIdx, %lane;
MTM_QR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MTM_P2_SYNC;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %qBase, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %dBase, %off; ld.global.f32 %sVal, [%addr];
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBufBase, %off; ld.shared.f32 %t0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBufBase, %off; ld.shared.f32 %t1, [%addr];
    mul.f32 %tmp, %t0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %t1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %t0, %sVal; fma.rn.f32 %tmp, %t1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MTM_QR_L;

MTM_CHK_W1:
    setp.ne.u32 %p0, %wid, 1; @%p0 bra MTM_P2_SYNC;
    add.u64 %sAddr, %sBufBase, 512;
    ld.global.u64 %pTmp0, [%ldBase + 80];  // bk
    ld.global.u64 %pTmp1, [%ldBase + 208]; // Uk
    ld.param.u64  %pTmp2, [p_dRSZ];
    mul.lo.u32 %rBase, %kvh, %hd;
    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %lane;
MTM_K_MRG:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MTM_K_MRGD;
    add.u32 %r0, %rBase, %i;
    add.u32 %u1, %qDim, %r0;
    mov.f32 %v, 0f00000000;
    mov.u32 %rr, 0;
MTM_K_SPL:
    setp.ge.u32 %p1, %rr, %sQKV; @%p1 bra MTM_K_SPD;
    mad.lo.u32 %u0, %rr, %totQKV, %u1; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pdPart, %off; ld.global.f32 %tmp, [%addr]; add.f32 %v, %v, %tmp;
    add.u32 %rr, %rr, 1; bra MTM_K_SPL;
MTM_K_SPD:
    setp.ne.u64 %p1, %pTmp0, 0;
    @%p1 mul.wide.u32 %off, %r0, 4; @%p1 add.u64 %addr, %pTmp0, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %v, %v, %tmp;
    setp.ne.u64 %p1, %pTmp1, 0; and.pred %p1, %p1, %pHasRS; @!%p1 bra MTM_K_ST;
    mov.u32 %rr, 0;
MTM_K_RS:
    setp.ge.u32 %p1, %rr, %rank; @%p1 bra MTM_K_ST;
    mad.lo.u32 %u0, %rr, %kvDim, %r0; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %pTmp1, %off; ld.global.b16 %ht0, [%addr]; cvt.f32.f16 %tmp, %ht0;
    mul.wide.u32 %off, %rr, 4; add.u64 %addr, %pTmp2, 256; add.u64 %addr, %addr, %off; ld.global.f32 %zv, [%addr];
    fma.rn.f32 %v, %tmp, %zv, %v;
    add.u32 %rr, %rr, 1; bra MTM_K_RS;
MTM_K_ST:
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %sAddr, %off; st.shared.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MTM_K_MRG;
MTM_K_MRGD:
    ld.global.u64 %pTmp3, [%ldBase + 112]; // kNorm
    setp.eq.u64 %p1, %pTmp3, 0; @%p1 bra MTM_K_ROPE;
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MTM_KN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MTM_K_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sAddr, %off;  ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pTmp3, %off;  ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sAddr, %off;  st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MTM_KN_WR;
MTM_K_ROPE:
    bar.warp.sync 0xffffffff;
    ld.param.u32 %u1, [p_neox]; setp.ne.u32 %p1, %u1, 0;
    mov.u32 %rIdx, %lane;
MTM_KR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MTM_KV_ST;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %qBase, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %dBase, %off; ld.global.f32 %sVal, [%addr];
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sAddr, %off; ld.shared.f32 %t0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sAddr, %off; ld.shared.f32 %t1, [%addr];
    mul.f32 %tmp, %t0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %t1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sAddr, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %t0, %sVal; fma.rn.f32 %tmp, %t1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sAddr, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MTM_KR_L;
MTM_KV_ST:
    bar.warp.sync 0xffffffff;
    ld.global.u64 %pTmp0, [%ldBase + 88];  // bv
    ld.global.u64 %pTmp1, [%ldBase + 224]; // Uv
    ld.global.u64 %pq3,   [%ldBase + 176]; // kCache
    ld.global.u64 %pd3,   [%ldBase + 184]; // vCache
    mul.wide.u32 %off, %kvDim, 2; cvt.u64.u32 %qBase, %slot; mul.lo.u64 %off, %off, %qBase;
    mul.wide.u32 %dBase, %kvh, %hd; shl.b64 %dBase, %dBase, 1;
    add.u64 %qBase3, %pq3, %off; add.u64 %qBase3, %qBase3, %dBase;
    add.u64 %dBase3, %pd3, %off; add.u64 %dBase3, %dBase3, %dBase;
    mov.u32 %i, %lane;
MTM_KVS_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MTM_P2_SYNC;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sAddr, %off; ld.shared.f32 %t0, [%addr]; cvt.rn.f16.f32 %hk, %t0;
    add.u32 %r0, %rBase, %i;
    add.u32 %u1, %qkDim, %r0;
    mov.f32 %v, 0f00000000;
    mov.u32 %rr, 0;
MTM_V_SPL:
    setp.ge.u32 %p1, %rr, %sQKV; @%p1 bra MTM_V_SPD;
    mad.lo.u32 %u0, %rr, %totQKV, %u1; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pdPart, %off; ld.global.f32 %tmp, [%addr]; add.f32 %v, %v, %tmp;
    add.u32 %rr, %rr, 1; bra MTM_V_SPL;
MTM_V_SPD:
    setp.ne.u64 %p1, %pTmp0, 0;
    @%p1 mul.wide.u32 %off, %r0, 4; @%p1 add.u64 %addr, %pTmp0, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %v, %v, %tmp;
    setp.ne.u64 %p1, %pTmp1, 0; and.pred %p1, %p1, %pHasRS; @!%p1 bra MTM_V_ST;
    mov.u32 %rr, 0;
MTM_V_RS:
    setp.ge.u32 %p1, %rr, %rank; @%p1 bra MTM_V_ST;
    mad.lo.u32 %u0, %rr, %kvDim, %r0; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %pTmp1, %off; ld.global.b16 %ht0, [%addr]; cvt.f32.f16 %tmp, %ht0;
    mul.wide.u32 %off, %rr, 4; add.u64 %addr, %pTmp2, 512; add.u64 %addr, %addr, %off; ld.global.f32 %zv, [%addr];
    fma.rn.f32 %v, %tmp, %zv, %v;
    add.u32 %rr, %rr, 1; bra MTM_V_RS;
MTM_V_ST:
    cvt.rn.f16.f32 %hv, %v;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %sBufBase, 1024; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hk;
    add.u64 %addr, %sBufBase, 1280; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hv;
    @%pIsKVW add.u64 %addr, %qBase3, %off; @%pIsKVW st.global.b16 [%addr], %hk;
    @%pIsKVW add.u64 %addr, %dBase3, %off; @%pIsKVW st.global.b16 [%addr], %hv;
    add.u32 %i, %i, 32; bra MTM_KVS_L;

MTM_P2_SYNC:
    bar.sync 0;

    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %p2, %dIdx, %hd;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sBufBase, %off;
    @%p2 ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    cvt.rn.f16.f32 %hd0, %q0; cvt.rn.f16.f32 %hd1, %q1; mov.b32 %hq01, {%hd0, %hd1};
    cvt.rn.f16.f32 %hk,  %q2; cvt.rn.f16.f32 %hv,  %q3; mov.b32 %hq23, {%hk,  %hv};

    ld.global.u64 %pq3, [%ldBase + 176]; // kCache
    ld.global.u64 %pd3, [%ldBase + 184]; // vCache
    mul.wide.u32 %qBase, %kvDim, 2;      // kvRowStride
    mul.wide.u32 %dBase, %kvh, %hd; shl.b64 %dBase, %dBase, 1; // hOff
    ld.param.u32 %mHalf, [p_maxSeq];
    ld.param.f32 %wv, [p_attnScale];
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %t, %wid;
MTM_AT_L:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra MTM_AT_MERGE;
    rem.u32 %u0, %t, %mHalf;
    setp.eq.u32 %p3, %u0, %slot;
    cvt.u64.u32 %off, %u0; mul.lo.u64 %off, %off, %qBase; add.u64 %off, %off, %dBase;
    mov.f32 %dot, 0f00000000;
    @!%p2 bra MTM_AT_RED;
    mul.wide.u32 %qBase3, %dIdx, 2;
    @%p3 add.u64 %addr, %sBufBase, 1024; @%p3 add.u64 %addr, %addr, %qBase3;
    @%p3 ld.shared.v2.b32 {%hk01, %hk23}, [%addr];
    @!%p3 add.u64 %qBase3, %qBase3, %off;
    @!%p3 add.u64 %addr, %pq3, %qBase3;
    @!%p3 ld.global.v2.b32 {%hk01, %hk23}, [%addr];
    mul.f16x2 %hk01, %hq01, %hk01;
    fma.rn.f16x2 %hk01, %hq23, %hk23, %hk01;
    mov.b32 {%hd0, %hd1}, %hk01;
    cvt.f32.f16 %t0, %hd0; cvt.f32.f16 %t1, %hd1;
    add.f32 %dot, %t0, %t1;
MTM_AT_RED:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    mul.f32 %dot, %dot, %wv;
    max.f32 %mNew, %m, %dot;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %dot, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    fma.rn.f32 %l, %l, %eOld, %eNew;
    mov.f32 %m, %mNew;
    @!%p2 bra MTM_AT_NEXT;
    @%p3 add.u64 %addr, %sBufBase, 1280; @%p3 add.u64 %addr, %addr, %qBase3;
    @%p3 ld.shared.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    @!%p3 add.u64 %addr, %pd3, %qBase3;
    @!%p3 ld.global.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    cvt.f32.f16 %t0, %hd0; cvt.f32.f16 %t1, %hd1; cvt.f32.f16 %t2, %hk; cvt.f32.f16 %t3, %hv;
    mul.f32 %o0, %o0, %eOld; fma.rn.f32 %o0, %eNew, %t0, %o0;
    mul.f32 %o1, %o1, %eOld; fma.rn.f32 %o1, %eNew, %t1, %o1;
    mul.f32 %o2, %o2, %eOld; fma.rn.f32 %o2, %eNew, %t2, %o2;
    mul.f32 %o3, %o3, %eOld; fma.rn.f32 %o3, %eNew, %t3, %o3;
MTM_AT_NEXT:
    add.u32 %t, %t, 8; bra MTM_AT_L;

MTM_AT_MERGE:
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sBufBase, 2048; add.u64 %sAddr, %sAddr, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sAddr], %m;
    @%p0 st.shared.f32 [%sAddr + 4], %l;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 st.shared.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTM_ATTN_DONE;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %i, 0;
MTM_ATM_L:
    setp.ge.u32 %p0, %i, 8; @%p0 bra MTM_ATM_WR;
    mul.wide.u32 %off, %i, 528; add.u64 %sAddr, %sBufBase, 2048; add.u64 %sAddr, %sAddr, %off;
    ld.shared.f32 %t0, [%sAddr];
    ld.shared.f32 %t1, [%sAddr + 4];
    setp.le.f32 %p1, %t1, 0f00000000; @%p1 bra MTM_ATM_N;
    max.f32 %mNew, %m, %t0;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %t0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    mul.f32 %tmp, %t1, %eNew; fma.rn.f32 %l, %l, %eOld, %tmp;
    mov.f32 %m, %mNew;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 ld.shared.v4.f32 {%t0, %t1, %t2, %t3}, [%addr];
    @%p2 mul.f32 %o0, %o0, %eOld; @%p2 fma.rn.f32 %o0, %eNew, %t0, %o0;
    @%p2 mul.f32 %o1, %o1, %eOld; @%p2 fma.rn.f32 %o1, %eNew, %t1, %o1;
    @%p2 mul.f32 %o2, %o2, %eOld; @%p2 fma.rn.f32 %o2, %eNew, %t2, %o2;
    @%p2 mul.f32 %o3, %o3, %eOld; @%p2 fma.rn.f32 %o3, %eNew, %t3, %o3;
MTM_ATM_N:
    add.u32 %i, %i, 1; bra MTM_ATM_L;
MTM_ATM_WR:
    @!%p2 bra MTM_ATTN_DONE;
    rcp.approx.f32 %tmp, %l;
    mul.f32 %o0, %o0, %tmp; mul.f32 %o1, %o1, %tmp; mul.f32 %o2, %o2, %tmp; mul.f32 %o3, %o3, %tmp;
    ld.param.u64 %pTmp0, [p_dAttnOut];
    mul.wide.u32 %off, %cta, %hd; shl.b64 %off, %off, 2; add.u64 %pTmp0, %pTmp0, %off;
    mul.wide.u32 %off, %dIdx, 4; add.u64 %addr, %pTmp0, %off;
    st.global.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
MTM_ATTN_DONE:
`)
	emitGridBarrier(b, "MTM_BAR3")

	// ---------- PHASE 4: CTA 0 Compact(dAttnOut) -> L2 + 120-CTA Atomic-Free Split-K Wo -> dPart ----------
	b.WriteString(`
    setp.ne.u32 %p0, %cta, 0; @%p0 bra MTM_P4_BAR;
    ld.param.u64 %pTmp0, [p_dAttnOut];
    ld.param.u64 %pTmp3, [p_dAux];
    setp.eq.u32 %p1, %tidx, 0; @%p1 st.global.u32 [%pTmp3], 0; // zero dSS for Phase 5->6!
    mov.u32 %i, %tidx;
MTM_P4_LD:
    setp.ge.u32 %p0, %i, %qDim; @%p0 bra MTM_P4_LDD;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pTmp0, %off;    ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 256; bra MTM_P4_LD;
MTM_P4_LDD:
    bar.sync 0;
    ld.param.f32 %wv, [p_tauAttn];
`)
	emitTEALCompactCTA0L2(b, "%qDim", "%wv", "MTM_C4")
	b.WriteString(`
MTM_P4_BAR:
`)
	emitGridBarrier(b, "MTM_BAR4C")
	b.WriteString(`
    @!%pHasRS bra MTM_WO_GO;
    setp.ge.u32 %p0, %gw, %rank; @%p0 bra MTM_WO_GO;
    ld.global.u64 %pTmp0, [%ldBase + 248];
    setp.eq.u64 %p0, %pTmp0, 0; @%p0 bra MTM_WO_GO;
    ld.param.u64 %pTmp3, [p_dRSZ];
`)
	emitRSparseProjL2(b, "%pTmp0", "%gw", "%qDim", "%pTmp3", "MTM_RPV4")
	b.WriteString(`
MTM_WO_GO:
    ld.param.u64 %pTmp3, [p_dAux]; ld.global.u32 %cnt, [%pTmp3 + 4];
    shr.u32 %nTiles, %dim, 8;
    mov.u32 %nSplits, %sDim;
    mul.lo.u32 %u0, %nTiles, %nSplits;
    setp.ge.u32 %p0, %cta, %u0; @%p0 bra MTM_WO_DONE;
    div.u32 %tileIdx, %cta, %nSplits;
    rem.u32 %splitIdx, %cta, %nSplits;
    shl.b32 %rBase, %tileIdx, 8;
    ld.global.u64 %pq, [%ldBase + 56]; ld.global.u64 %pd, [%ldBase + 64];
    shr.u32 %mHalf, %dim, 1; shr.u32 %mBlk, %dim, 5;
`)
	emitTEALMatVec256L2(b, "MTM_WO")
	b.WriteString(`
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTM_WO_DONE;
    shl.b32 %u0, %lane, 3; add.u32 %r0, %rBase, %u0;
    mad.lo.u32 %u0, %splitIdx, %dim, %r0;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pdPart, %off;
    st.global.v4.f32 [%addr],      {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%addr + 16], {%a4, %a5, %a6, %a7};
MTM_WO_DONE:
`)
	emitGridBarrier(b, "MTM_BAR4")

	// ---------- PHASE 5A: Materialize Wo -> dXB + RMSNorm + Compact into L2 ----------
	// When R-Sparse is active: dim/256 CTAs materialize Uo*zO in parallel (0 redundant Uo reads!)
	b.WriteString(`
    ld.global.u64 %pTmp1, [%ldBase + 240]; // Uo
    setp.eq.u64 %p2, %pTmp1, 0;
    @!%pHasRS setp.lt.u32 %p2, 0, 1;
    @%p2 bra MTM_P5_C0;
    shr.u32 %u0, %dim, 8;
    setp.ge.u32 %p0, %cta, %u0; @%p0 bra MTM_P5_RSB;
    ld.param.u64 %pTmp0, [p_dRSZ];
    setp.lt.u32 %p3, %tidx, %rank;
    @%p3 mul.wide.u32 %off, %tidx, 4;
    @%p3 add.u64 %addr, %pTmp0, %off; @%p3 ld.global.f32 %zv, [%addr];
    @%p3 add.u64 %addr, %sSSBase, 64; @%p3 add.u64 %addr, %addr, %off; @%p3 st.shared.f32 [%addr], %zv;
    bar.sync 0;
    shl.b32 %u0, %cta, 8; add.u32 %i, %u0, %tidx;
    ld.param.u64 %pTmp0, [p_dX]; ld.param.u64 %pTmp2, [p_dXB]; ld.global.u64 %pTmp3, [%ldBase + 96];
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pTmp0, %off; ld.global.f32 %v, [%addr];
    setp.ne.u64 %p1, %pTmp3, 0;
    @%p1 add.u64 %addr, %pTmp3, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %v, %v, %tmp;
    mov.u32 %rr, 0;
MTM_P5R_SP:
    setp.ge.u32 %p1, %rr, %sDim; @%p1 bra MTM_P5R_UL;
    mad.lo.u32 %u0, %rr, %dim, %i; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pdPart, %off; ld.global.f32 %tmp, [%addr]; add.f32 %v, %v, %tmp;
    add.u32 %rr, %rr, 1; bra MTM_P5R_SP;
MTM_P5R_UL:
    mov.u32 %rr, 0;
MTM_P5R_U2:
    setp.ge.u32 %p1, %rr, %rank; @%p1 bra MTM_P5R_ST;
    mad.lo.u32 %u0, %rr, %dim, %i; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %pTmp1, %off; ld.global.b16 %ht0, [%addr]; cvt.f32.f16 %tmp, %ht0;
    mul.wide.u32 %off, %rr, 4; add.u64 %addr, %sSSBase, 64; add.u64 %addr, %addr, %off; ld.shared.f32 %zv, [%addr];
    fma.rn.f32 %v, %tmp, %zv, %v;
    add.u32 %rr, %rr, 1; bra MTM_P5R_U2;
MTM_P5R_ST:
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pTmp2, %off; st.global.f32 [%addr], %v;
MTM_P5_RSB:
`)
	emitGridBarrier(b, "MTM_BAR5R")
	b.WriteString(`
MTM_P5_C0:
    setp.ne.u32 %p0, %cta, 0; @%p0 bra MTM_P5_BAR;
    ld.param.u64 %pTmp0, [p_dX];
    ld.param.u64 %pTmp1, [p_dXB];
    ld.global.u64 %pTmp3, [%ldBase + 96]; // bo
    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %tidx;
    @!%p2 bra MTM_P5_LXB; // already materialized into dXB by parallel R-Sparse pass!
MTM_P5_M1:
    setp.ge.u32 %p0, %i, %dim; @%p0 bra MTM_P5_SS_RED;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pTmp0, %off; ld.global.f32 %v, [%addr];
    setp.ne.u64 %p1, %pTmp3, 0;
    @%p1 add.u64 %addr, %pTmp3, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %v, %v, %tmp;
    mov.u32 %rr, 0;
MTM_P5_SP:
    setp.ge.u32 %p1, %rr, %sDim; @%p1 bra MTM_P5_SPD;
    mad.lo.u32 %u0, %rr, %dim, %i; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pdPart, %off; ld.global.f32 %tmp, [%addr]; add.f32 %v, %v, %tmp;
    add.u32 %rr, %rr, 1; bra MTM_P5_SP;
MTM_P5_SPD:
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %v;
    add.u64 %addr, %pTmp1, %off;    st.global.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256; bra MTM_P5_M1;

MTM_P5_LXB:
    setp.ge.u32 %p0, %i, %dim; @%p0 bra MTM_P5_SS_RED;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pTmp1, %off;    ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256; bra MTM_P5_LXB;

MTM_P5_SS_RED:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sSSBase, %off; @%p0 st.shared.f32 [%addr], %ss;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra MTM_P5_RNW;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %ss, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %addr, %sSSBase, %off; @%p1 ld.shared.f32 %ss, [%addr];
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f32.u32 %tmp, %dim; @%p1 div.rn.f32 %ss, %ss, %tmp;
    @%p1 add.f32 %ss, %ss, %eps; @%p1 rsqrt.approx.f32 %invRms, %ss;
    @%p1 st.shared.f32 [%sSSBase], %invRms;
MTM_P5_RNW:
    bar.sync 0;
    ld.shared.f32 %invRms, [%sSSBase];
    ld.global.u64 %pTmp0, [%ldBase + 120];
    mov.u32 %i, %tidx;
MTM_P5_RN:
    setp.ge.u32 %p0, %i, %dim; @%p0 bra MTM_P5_RND;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBufBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pTmp0, %off;    ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sBufBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 256; bra MTM_P5_RN;
MTM_P5_RND:
    bar.sync 0;
    ld.param.f32 %wv, [p_tauFFN];
`)
	emitTEALCompactCTA0L2(b, "%dim", "%wv", "MTM_C5")
	b.WriteString(`
MTM_P5_BAR:
`)
	emitGridBarrier(b, "MTM_BAR5C")
	b.WriteString(`
    // Optional R-Sparse V1 & V3 projections before Gate+Up+SwiGLU (1 conditional barrier only when rank > 0!)
    @!%pHasRS bra MTM_GU_GO;
    shl.b32 %u0, %rank, 1;
    setp.ge.u32 %p0, %gw, %u0; @%p0 bra MTM_GU_RS_BAR;
    ld.param.u64 %pTmp3, [p_dRSZ];
    setp.lt.u32 %p1, %gw, %rank; @%p1 bra MTM_RS_V1;
    ld.global.u64 %pTmp0, [%ldBase + 280]; sub.u32 %rr, %gw, %rank; add.u64 %pTmp3, %pTmp3, 256; bra MTM_RS_GU_RUN;
MTM_RS_V1:
    ld.global.u64 %pTmp0, [%ldBase + 264]; mov.u32 %rr, %gw;
MTM_RS_GU_RUN:
    setp.eq.u64 %p0, %pTmp0, 0; @%p0 bra MTM_GU_RS_BAR;
`)
	emitRSparseProjL2(b, "%pTmp0", "%rr", "%dim", "%pTmp3", "MTM_RPV5")
	b.WriteString(`
MTM_GU_RS_BAR:
`)
	emitGridBarrier(b, "MTM_BAR5RS")
	b.WriteString(`
    ld.param.u64 %pTmp3, [p_dRSZ];
    setp.lt.u32 %p0, %tidx, %rank;
    @%p0 mul.wide.u32 %off, %tidx, 4;
    @%p0 add.u64 %addr, %pTmp3, %off; @%p0 ld.global.f32 %zv, [%addr];
    @%p0 add.u64 %addr, %sSSBase, %off; @%p0 st.shared.f32 [%addr], %zv;
    @%p0 add.u64 %addr, %pTmp3, 256; @%p0 add.u64 %addr, %addr, %off; @%p0 ld.global.f32 %zv, [%addr];
    @%p0 add.u64 %addr, %sSSBase, 256; @%p0 add.u64 %addr, %addr, %off; @%p0 st.shared.f32 [%addr], %zv;
    bar.sync 0;

MTM_GU_GO:
    // Fused 128-row/tile Gate(W1)+Up(W3)+SwiGLU -> dHB + fused sum(dHB^2) into dAux[0]!
    // 128 rows/tile = 4 rows/lane = 64B/col (2 exact sectors!), 86 tiles <= 120 CTAs = 1 SINGLE WAVE (0 wave tail!)
    ld.param.u64 %pTmp0, [p_dActIdx];
    ld.param.u64 %pTmp1, [p_dActVal];
    ld.param.u64 %pTmp3, [p_dAux]; ld.global.u32 %cnt, [%pTmp3 + 4];
    ld.global.u64 %pq,  [%ldBase + 128]; ld.global.u64 %pd,  [%ldBase + 136];
    ld.global.u64 %pq3, [%ldBase + 144]; ld.global.u64 %pd3, [%ldBase + 152];
    shr.u32 %mHalf, %hidden, 1; shr.u32 %mBlk, %hidden, 5;
    shr.u32 %nTiles, %hidden, 7; // hidden / 128

    mov.u32 %tileIdx, %cta;
MTM_GU_TL:
    setp.ge.u32 %p0, %tileIdx, %nTiles; @%p0 bra MTM_GU_DONE;
    shl.b32 %rBase, %tileIdx, 7; // *128 rows/tile
    shl.b32 %u0, %lane, 2; add.u32 %r0, %rBase, %u0; // 4 rows/lane

    // qBase = pq + rBase/2 + lane*2 (32 lanes x 2B = 64B = 2 exact 32B GDDR6 sectors!)
    shr.u32 %u0, %rBase, 1; shl.b32 %u1, %lane, 1; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0;
    add.u64 %qBase, %pq, %off; add.u64 %qBase3, %pq3, %off;
    shr.u32 %u0, %rBase, 5; shr.u32 %u1, %lane, 3; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 1; cvt.u64.u32 %off, %u0;
    add.u64 %dBase, %pd, %off; add.u64 %dBase3, %pd3, %off;

    mov.b32 %ha0, 0; mov.b32 %ha1, 0; mov.b32 %ha2, 0; mov.b32 %ha3, 0;
    mov.u32 %i, %wid;
MTM_GU_L2:
    add.u32 %i1, %i, 8;
    setp.ge.u32 %p0, %i1, %cnt; @%p0 bra MTM_GU_LT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pTmp0, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pTmp1, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %i1, 4;
    add.u64 %addr, %pTmp0, %off; ld.global.u32 %j1, [%addr];
    add.u64 %addr, %pTmp1, %off; ld.global.f32 %xv1, [%addr];

    mul.wide.u32 %off, %j0, %mHalf;
    add.u64 %addr, %qBase,  %off; ld.global.u16 %qw0,  [%addr];
    add.u64 %addr, %qBase3, %off; ld.global.u16 %qw3a, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1;
    add.u64 %addr, %dBase,  %off; ld.global.b16 %hd0, [%addr];
    add.u64 %addr, %dBase3, %off; ld.global.b16 %hd1, [%addr];

    mul.wide.u32 %off, %j1, %mHalf;
    add.u64 %addr, %qBase,  %off; ld.global.u16 %qw1,  [%addr];
    add.u64 %addr, %qBase3, %off; ld.global.u16 %qw3b, [%addr];
    mul.wide.u32 %off, %j1, %mBlk; shl.b64 %off, %off, 1;
    add.u64 %addr, %dBase,  %off; ld.global.b16 %hk, [%addr];
    add.u64 %addr, %dBase3, %off; ld.global.b16 %hv, [%addr];

    cvt.f32.f16 %dw0, %hd0; mul.f32 %xvd0, %xv0, %dw0; cvt.rn.f16.f32 %ht0, %xvd0;
    cvt.f32.f16 %dw1, %hd1; mul.f32 %xvd1, %xv0, %dw1; cvt.rn.f16.f32 %ht1, %xvd1;
    mov.b32 %hxvd0, {%ht0, %ht1};
    prmt.b32 %q13, %qw0, %qw3a, 0x5410;
    lop3.b32 %h0, %q13, %cMask, %cExp, 0xEA;
    shr.b32 %u0, %q13, 4;  lop3.b32 %h1, %u0, %cMask, %cExp, 0xEA;
    shr.b32 %u0, %q13, 8;  lop3.b32 %h2, %u0, %cMask, %cExp, 0xEA;
    shr.b32 %u0, %q13, 12; lop3.b32 %h3, %u0, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub;
    sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %ha0, %hxvd0, %h0, %ha0; fma.rn.f16x2 %ha1, %hxvd0, %h1, %ha1;
    fma.rn.f16x2 %ha2, %hxvd0, %h2, %ha2; fma.rn.f16x2 %ha3, %hxvd0, %h3, %ha3;

    cvt.f32.f16 %dw0, %hk; mul.f32 %xvd0, %xv1, %dw0; cvt.rn.f16.f32 %ht0, %xvd0;
    cvt.f32.f16 %dw1, %hv; mul.f32 %xvd1, %xv1, %dw1; cvt.rn.f16.f32 %ht1, %xvd1;
    mov.b32 %hxvd1, {%ht0, %ht1};
    prmt.b32 %q13, %qw1, %qw3b, 0x5410;
    lop3.b32 %h0, %q13, %cMask, %cExp, 0xEA;
    shr.b32 %u0, %q13, 4;  lop3.b32 %h1, %u0, %cMask, %cExp, 0xEA;
    shr.b32 %u0, %q13, 8;  lop3.b32 %h2, %u0, %cMask, %cExp, 0xEA;
    shr.b32 %u0, %q13, 12; lop3.b32 %h3, %u0, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub;
    sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %ha0, %hxvd1, %h0, %ha0; fma.rn.f16x2 %ha1, %hxvd1, %h1, %ha1;
    fma.rn.f16x2 %ha2, %hxvd1, %h2, %ha2; fma.rn.f16x2 %ha3, %hxvd1, %h3, %ha3;

    add.u32 %i, %i, 16; bra MTM_GU_L2;
MTM_GU_LT:
    setp.ge.u32 %p0, %i, %cnt; @%p0 bra MTM_GU_LD;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pTmp0, %off; ld.global.u32 %j0, [%addr];
    add.u64 %addr, %pTmp1, %off; ld.global.f32 %xv0, [%addr];
    mul.wide.u32 %off, %j0, %mHalf;
    add.u64 %addr, %qBase,  %off; ld.global.u16 %qw0,  [%addr];
    add.u64 %addr, %qBase3, %off; ld.global.u16 %qw3a, [%addr];
    mul.wide.u32 %off, %j0, %mBlk; shl.b64 %off, %off, 1;
    add.u64 %addr, %dBase,  %off; ld.global.b16 %hd0, [%addr];
    add.u64 %addr, %dBase3, %off; ld.global.b16 %hd1, [%addr];
    cvt.f32.f16 %dw0, %hd0; mul.f32 %xvd0, %xv0, %dw0; cvt.rn.f16.f32 %ht0, %xvd0;
    cvt.f32.f16 %dw1, %hd1; mul.f32 %xvd1, %xv0, %dw1; cvt.rn.f16.f32 %ht1, %xvd1;
    mov.b32 %hxvd0, {%ht0, %ht1};
    prmt.b32 %q13, %qw0, %qw3a, 0x5410;
    lop3.b32 %h0, %q13, %cMask, %cExp, 0xEA;
    shr.b32 %u0, %q13, 4;  lop3.b32 %h1, %u0, %cMask, %cExp, 0xEA;
    shr.b32 %u0, %q13, 8;  lop3.b32 %h2, %u0, %cMask, %cExp, 0xEA;
    shr.b32 %u0, %q13, 12; lop3.b32 %h3, %u0, %cMask, %cExp, 0xEA;
    sub.f16x2 %h0, %h0, %cSub; sub.f16x2 %h1, %h1, %cSub;
    sub.f16x2 %h2, %h2, %cSub; sub.f16x2 %h3, %h3, %cSub;
    fma.rn.f16x2 %ha0, %hxvd0, %h0, %ha0; fma.rn.f16x2 %ha1, %hxvd0, %h1, %ha1;
    fma.rn.f16x2 %ha2, %hxvd0, %h2, %ha2; fma.rn.f16x2 %ha3, %hxvd0, %h3, %ha3;
MTM_GU_LD:
    mov.b32 {%ht0, %ht1}, %ha0; cvt.f32.f16 %a0, %ht0; cvt.f32.f16 %a4, %ht1;
    mov.b32 {%ht0, %ht1}, %ha1; cvt.f32.f16 %a1, %ht0; cvt.f32.f16 %a5, %ht1;
    mov.b32 {%ht0, %ht1}, %ha2; cvt.f32.f16 %a2, %ht0; cvt.f32.f16 %a6, %ht1;
    mov.b32 {%ht0, %ht1}, %ha3; cvt.f32.f16 %a3, %ht0; cvt.f32.f16 %a7, %ht1;

    // 8-warp SMEM reduction in s_buf[0..8191] (8 warps x 128 rows x 2 x f32 = 8,192B!)
    shl.b32 %u0, %wid, 10; shl.b32 %u1, %lane, 5; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %sAddr, %sBufBase, %off;
    st.shared.v4.f32 [%sAddr],      {%a0, %a1, %a2, %a3};
    st.shared.v4.f32 [%sAddr + 16], {%a4, %a5, %a6, %a7};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTM_GU_TN;
`)
	for w := 1; w < 8; w++ {
		wOff := w * 1024
		fmt.Fprintf(b, `    ld.shared.v4.f32 {%%t0, %%t1, %%t2, %%t3}, [%%sAddr + %d];
    add.f32 %%a0, %%a0, %%t0; add.f32 %%a1, %%a1, %%t1; add.f32 %%a2, %%a2, %%t2; add.f32 %%a3, %%a3, %%t3;
    ld.shared.v4.f32 {%%t0, %%t1, %%t2, %%t3}, [%%sAddr + %d];
    add.f32 %%a4, %%a4, %%t0; add.f32 %%a5, %%a5, %%t1; add.f32 %%a6, %%a6, %%t2; add.f32 %%a7, %%a7, %%t3;
`, wOff, wOff+16)
	}
	b.WriteString(`
    // Optional R-Sparse pre-SwiGLU U1*z1 and U3*z3
    ld.global.u64 %qBase3, [%ldBase + 256]; ld.global.u64 %dBase3, [%ldBase + 272];
    setp.ne.u64 %p1, %qBase3, 0; and.pred %p1, %p1, %pHasRS; @!%p1 bra MTM_GU_ACT;
    mov.u32 %rr, 0;
MTM_GU_RS:
    setp.ge.u32 %p2, %rr, %rank; @%p2 bra MTM_GU_ACT;
    mad.lo.u32 %u0, %rr, %hidden, %r0; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %qBase3, %off; ld.global.v4.b16 {%hd0, %hd1, %ht0, %ht1}, [%addr];
    mul.wide.u32 %off, %rr, 4; add.u64 %addr, %sSSBase, %off; ld.shared.f32 %zv, [%addr];
    cvt.f32.f16 %t0, %hd0; cvt.f32.f16 %t1, %hd1; cvt.f32.f16 %t2, %ht0; cvt.f32.f16 %t3, %ht1;
    fma.rn.f32 %a0, %t0, %zv, %a0; fma.rn.f32 %a1, %t1, %zv, %a1;
    fma.rn.f32 %a2, %t2, %zv, %a2; fma.rn.f32 %a3, %t3, %zv, %a3;

    mad.lo.u32 %u0, %rr, %hidden, %r0; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %dBase3, %off; ld.global.v4.b16 {%hd0, %hd1, %ht0, %ht1}, [%addr];
    mul.wide.u32 %off, %rr, 4; add.u64 %addr, %sSSBase, 256; add.u64 %addr, %addr, %off; ld.shared.f32 %zv, [%addr];
    cvt.f32.f16 %t0, %hd0; cvt.f32.f16 %t1, %hd1; cvt.f32.f16 %t2, %ht0; cvt.f32.f16 %t3, %ht1;
    fma.rn.f32 %a4, %t0, %zv, %a4; fma.rn.f32 %a5, %t1, %zv, %a5;
    fma.rn.f32 %a6, %t2, %zv, %a6; fma.rn.f32 %a7, %t3, %zv, %a7;
    add.u32 %rr, %rr, 1; bra MTM_GU_RS;
MTM_GU_ACT:
`)
	for k := 0; k < 4; k++ {
		fmt.Fprintf(b, "    mul.f32 %%e, %%a%d, 0fBFB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e; mul.f32 %%a%d, %%a%d, %%sig; mul.f32 %%a%d, %%a%d, %%a%d;\n", k, k, k, k, k, k+4)
	}
	b.WriteString(`
    ld.param.u64 %pTmp2, [p_dHB];
    mul.wide.u32 %off, %r0, 4; add.u64 %addr, %pTmp2, %off;
    st.global.v4.f32 [%addr], {%a0, %a1, %a2, %a3};

    // Fused sum-of-squares of dHB into dAux[0]!
    mul.f32 %ss, %a0, %a0; fma.rn.f32 %ss, %a1, %a1, %ss;
    fma.rn.f32 %ss, %a2, %a2, %ss; fma.rn.f32 %ss, %a3, %a3, %ss;
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 red.global.add.f32 [%pTmp3], %ss;
MTM_GU_TN:
    bar.sync 0;
    add.u32 %tileIdx, %tileIdx, %nCTAs; bra MTM_GU_TL;
MTM_GU_DONE:
    setp.eq.u32 %p0, %cta, 0; setp.eq.and.u32 %p0, %tidx, 0, %p0;
    @%p0 ld.param.u64 %pTmp3, [p_dAux];
    @%p0 st.global.u32 [%pTmp3 + 4], 0; // zero dActiveCnt for Phase 6 parallel compaction!
`)
	emitGridBarrier(b, "MTM_BAR5")

	// ---------- PHASE 6: Parallel 120-CTA Compaction(dHB) + 120-CTA Atomic-Free Split-K W2 -> dPart ----------
	b.WriteString(`
    ld.param.u64 %pTmp0, [p_dActIdx];
    ld.param.u64 %pTmp1, [p_dActVal];
    ld.param.u64 %pTmp2, [p_dDrop];
    ld.param.u64 %pTmp3, [p_dAux];
    ld.param.u64 %pq,    [p_dHB];
    ld.global.f32 %ss, [%pTmp3];
    ld.param.f32 %wv, [p_tauW2];
    cvt.rn.f32.u32 %tmp, %hidden; div.rn.f32 %ss, %ss, %tmp; sqrt.approx.f32 %ss, %ss;
    mul.f32 %thresh, %ss, %wv;

    shl.b32 %stride, %nCTAs, 8;
    shl.b32 %u0, %cta, 8; add.u32 %i, %u0, %tidx;
MTM_C6_L:
    sub.u32 %u0, %i, %lane;
    setp.ge.u32 %p0, %u0, %hidden; @%p0 bra MTM_C6_D;
    setp.lt.u32 %p1, %i, %hidden;
    mov.f32 %v, 0f00000000;
    @%p1 mul.wide.u32 %off, %i, 4; @%p1 add.u64 %addr, %pq, %off; @%p1 ld.global.f32 %v, [%addr];
    abs.f32 %tmp, %v;
    setp.gt.and.f32 %pAct, %tmp, %thresh, %p1;

    and.pred %p2, %pHasRS, %p1;
    @%p2 selp.f32 %tmp, 0f00000000, %v, %pAct;
    @%p2 add.u64 %addr, %pTmp2, %off; @%p2 st.global.f32 [%addr], %tmp;

    vote.sync.ballot.b32 %mask, %pAct, 0xffffffff;
    setp.eq.u32 %p2, %mask, 0; @%p2 bra MTM_C6_N;
    popc.b32 %wCnt, %mask;
    mov.u32 %wBase, 0;
    setp.eq.u32 %p3, %lane, 0;
    @%p3 atom.global.add.u32 %wBase, [%pTmp3 + 4], %wCnt;
    shfl.sync.idx.b32 %wBase, %wBase, 0, 31, 0xffffffff;

    @%pAct and.b32 %u0, %mask, %lMask;
    @%pAct popc.b32 %u1, %u0;
    @%pAct add.u32 %u1, %wBase, %u1;
    @%pAct mul.wide.u32 %off, %u1, 4;
    @%pAct add.u64 %addr, %pTmp0, %off; @%pAct st.global.u32 [%addr], %i;
    @%pAct add.u64 %addr, %pTmp1, %off; @%pAct st.global.f32 [%addr], %v;
MTM_C6_N:
    add.u32 %i, %i, %stride; bra MTM_C6_L;
MTM_C6_D:
`)
	emitGridBarrier(b, "MTM_BAR5B")
	b.WriteString(`
    @!%pHasRS bra MTM_W2_GO;
    setp.ge.u32 %p0, %gw, %rank; @%p0 bra MTM_W2_GO;
    ld.global.u64 %pTmp0, [%ldBase + 296];
    setp.eq.u64 %p0, %pTmp0, 0; @%p0 bra MTM_W2_GO;
    ld.param.u64 %pTmp3, [p_dRSZ];
`)
	emitRSparseProjL2(b, "%pTmp0", "%gw", "%hidden", "%pTmp3", "MTM_RPV6")
	b.WriteString(`
MTM_W2_GO:
    ld.param.u64 %pTmp3, [p_dAux]; ld.global.u32 %cnt, [%pTmp3 + 4];
    shr.u32 %nTiles, %dim, 8;
    mov.u32 %nSplits, %sDim;
    mul.lo.u32 %u0, %nTiles, %nSplits;
    setp.ge.u32 %p0, %cta, %u0; @%p0 bra MTM_W2_DONE;
    div.u32 %tileIdx, %cta, %nSplits;
    rem.u32 %splitIdx, %cta, %nSplits;
    shl.b32 %rBase, %tileIdx, 8;
    ld.global.u64 %pq, [%ldBase + 160]; ld.global.u64 %pd, [%ldBase + 168];
    shr.u32 %mHalf, %dim, 1; shr.u32 %mBlk, %dim, 5;
`)
	emitTEALMatVec256L2(b, "MTM_W2")
	b.WriteString(`
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MTM_W2_DONE;
    shl.b32 %u0, %lane, 3; add.u32 %r0, %rBase, %u0;
    mad.lo.u32 %u0, %splitIdx, %dim, %r0;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pdPart, %off;
    st.global.v4.f32 [%addr],      {%a0, %a1, %a2, %a3};
    st.global.v4.f32 [%addr + 16], {%a4, %a5, %a6, %a7};
MTM_W2_DONE:
    ld.global.u64 %pPrevU2, [%ldBase + 288];
    @!%pHasRS mov.u64 %pPrevU2, 0;
    setp.lt.u32 %pPendW2, 0, 1;
`)
	emitGridBarrier(b, "MTM_BAR6")
	b.WriteString(`
MTM_NEXT_L:
    add.u32 %layer, %layer, 1;
    bra MTM_LAYER;

MTM_EXIT:
    // Final parallel dim/256-CTA materialization of last layer's W2 dPart (+ optional U2*z2) into dX!
    @!%pPendW2 bra MTM_RET;
    shr.u32 %u0, %dim, 8;
    setp.ge.u32 %p0, %cta, %u0; @%p0 bra MTM_RET;
    setp.eq.u64 %p2, %pPrevU2, 0;
    @%p2 bra MTM_EX_L;
    ld.param.u64 %pTmp0, [p_dRSZ];
    setp.lt.u32 %p3, %tidx, %rank;
    @%p3 mul.wide.u32 %off, %tidx, 4;
    @%p3 add.u64 %addr, %pTmp0, %off; @%p3 ld.global.f32 %zv, [%addr];
    @%p3 add.u64 %addr, %sSSBase, 64; @%p3 add.u64 %addr, %addr, %off; @%p3 st.shared.f32 [%addr], %zv;
    bar.sync 0;
MTM_EX_L:
    shl.b32 %u0, %cta, 8; add.u32 %i, %u0, %tidx;
    ld.param.u64 %pTmp1, [p_dXB]; ld.param.u64 %pTmp2, [p_dX];
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pTmp1, %off; ld.global.f32 %v, [%addr];
    mov.u32 %rr, 0;
MTM_EX_SP:
    setp.ge.u32 %p1, %rr, %sDim; @%p1 bra MTM_EX_SPD;
    mad.lo.u32 %u0, %rr, %dim, %i; mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pdPart, %off; ld.global.f32 %tmp, [%addr]; add.f32 %v, %v, %tmp;
    add.u32 %rr, %rr, 1; bra MTM_EX_SP;
MTM_EX_SPD:
    @%p2 bra MTM_EX_ST;
    mov.u32 %rr, 0;
MTM_EX_U2:
    setp.ge.u32 %p1, %rr, %rank; @%p1 bra MTM_EX_ST;
    mad.lo.u32 %u0, %rr, %dim, %i; mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %pPrevU2, %off; ld.global.b16 %ht0, [%addr]; cvt.f32.f16 %tmp, %ht0;
    mul.wide.u32 %off, %rr, 4; add.u64 %addr, %sSSBase, 64; add.u64 %addr, %addr, %off; ld.shared.f32 %zv, [%addr];
    fma.rn.f32 %v, %tmp, %zv, %v;
    add.u32 %rr, %rr, 1; bra MTM_EX_U2;
MTM_EX_ST:
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pTmp2, %off; st.global.f32 [%addr], %v;
MTM_RET:
    ret;
}
`)
}
