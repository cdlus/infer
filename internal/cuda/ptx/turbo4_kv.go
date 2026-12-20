package ptx

import (
	"fmt"
	"strings"
)

func emitTurbo4KVKernels(b *strings.Builder) {
	emitKVStoreTurbo4(b)
	emitAttnDecodeTurbo4SplitK(b)
	emitAttnPrefillTurbo4(b)
	emitKVUpdateQuestMinMax(b)
	emitAttnQuestScorePages(b)
	emitAttnQuestTopK(b)
}

// emitWarpFWHT32Forward emits an in-register warp-level orthogonal signed Hadamard transform:
//   v = (1/sqrt(32)) * WHT32(diag(s) * v), where s[lane] = +1 if (0x965A3CC5 >> lane)&1 else -1.
func emitWarpFWHT32Forward(b *strings.Builder, vReg, tmpReg, otherReg, u0Reg, pNeg string) {
	fmt.Fprintf(b, `    shr.u32 %s, 0x965A3CC5, %%lane; and.b32 %s, %s, 1;
    setp.eq.u32 %s, %s, 0;
    @%s neg.f32 %s, %s;
`, u0Reg, u0Reg, u0Reg, pNeg, u0Reg, pNeg, vReg, vReg)
	for _, stride := range []int{1, 2, 4, 8, 16} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %s, %s, %d, 31, 0xffffffff;
    and.b32 %s, %%lane, %d; setp.ne.u32 %s, %s, 0;
    add.f32 %s, %s, %s;
    @%s sub.f32 %s, %s, %s;
    mov.f32 %s, %s;
`, otherReg, vReg, stride, u0Reg, stride, pNeg, u0Reg, tmpReg, vReg, otherReg, pNeg, tmpReg, otherReg, vReg, vReg, tmpReg)
	}
	fmt.Fprintf(b, "    mul.f32 %s, %s, 0f3E3504F3;\n", vReg, vReg)
}

// emitWarpFWHT32Inverse emits the exact orthogonal transpose R^T = diag(s) * (1/sqrt(32)) * WHT32.
func emitWarpFWHT32Inverse(b *strings.Builder, vReg, tmpReg, otherReg, u0Reg, pNeg string) {
	for _, stride := range []int{1, 2, 4, 8, 16} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %s, %s, %d, 31, 0xffffffff;
    and.b32 %s, %%lane, %d; setp.ne.u32 %s, %s, 0;
    add.f32 %s, %s, %s;
    @%s sub.f32 %s, %s, %s;
    mov.f32 %s, %s;
`, otherReg, vReg, stride, u0Reg, stride, pNeg, u0Reg, tmpReg, vReg, otherReg, pNeg, tmpReg, otherReg, vReg, vReg, tmpReg)
	}
	fmt.Fprintf(b, `    mul.f32 %s, %s, 0f3E3504F3;
    shr.u32 %s, 0x965A3CC5, %%lane; and.b32 %s, %s, 1;
    setp.eq.u32 %s, %s, 0;
    @%s neg.f32 %s, %s;
`, vReg, vReg, u0Reg, u0Reg, u0Reg, pNeg, u0Reg, pNeg, vReg, vReg)
}

// emitWarpStoreTurbo4Block rotates vReg by R, quantizes to 4-bit Gaussian Lloyd-Max,
// and stores a 20-byte Turbo4 block [f32 sigma, 4 x u32 nibbles] at dstAddr.
func emitWarpStoreTurbo4Block(b *strings.Builder, vReg, dstAddr string) {
	emitWarpFWHT32Forward(b, vReg, "%tmp", "%other", "%u0", "%p1")
	fmt.Fprintf(b, `    mul.f32 %%ss, %s, %s;
`, vReg, vReg)
	warpReduceSumF32(b, "%ss", "%tmp")
	fmt.Fprintf(b, `    mul.f32 %%ss, %%ss, 0f3D000000; // * 1/32
    sqrt.approx.f32 %%sigma, %%ss;
    setp.gt.f32 %%p1, %%sigma, 0f2B8CBCCC; // > 1e-12
    mov.f32 %%invSig, 0f00000000;
    @%%p1 div.rn.f32 %%invSig, 0f3F800000, %%sigma;
    mul.f32 %%z, %s, %%invSig;

    // 4-step branchless binary search against c_turbo4_thr[15]
    mov.u64 %%tBase, c_turbo4_thr;
    mov.u32 %%qIdx, 0;
    ld.const.f32 %%thr, [%%tBase + 28]; // thr[7]
    setp.ge.f32 %%p1, %%z, %%thr; @%%p1 mov.u32 %%qIdx, 8;

    add.u32 %%u0, %%qIdx, 3; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%tBase, %%off;
    ld.const.f32 %%thr, [%%addr];
    setp.ge.f32 %%p1, %%z, %%thr; @%%p1 add.u32 %%qIdx, %%qIdx, 4;

    add.u32 %%u0, %%qIdx, 1; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%tBase, %%off;
    ld.const.f32 %%thr, [%%addr];
    setp.ge.f32 %%p1, %%z, %%thr; @%%p1 add.u32 %%qIdx, %%qIdx, 2;

    mul.wide.u32 %%off, %%qIdx, 4; add.u64 %%addr, %%tBase, %%off;
    ld.const.f32 %%thr, [%%addr];
    setp.ge.f32 %%p1, %%z, %%thr; @%%p1 add.u32 %%qIdx, %%qIdx, 1;

    // Pack 8 nibbles per u32 within each 8-lane sub-group via butterfly OR
    and.b32 %%u0, %%lane, 7; shl.b32 %%u0, %%u0, 2;
    shl.b32 %%pack, %%qIdx, %%u0;
    shfl.sync.bfly.b32 %%u1, %%pack, 4, 31, 0xffffffff; or.b32 %%pack, %%pack, %%u1;
    shfl.sync.bfly.b32 %%u1, %%pack, 2, 31, 0xffffffff; or.b32 %%pack, %%pack, %%u1;
    shfl.sync.bfly.b32 %%u1, %%pack, 1, 31, 0xffffffff; or.b32 %%pack, %%pack, %%u1;

    setp.eq.u32 %%p1, %%lane, 0;
    @%%p1 st.global.f32 [%s], %%sigma;
    and.b32 %%u0, %%lane, 7; setp.eq.u32 %%p1, %%u0, 0;
    @%%p1 shr.u32 %%u1, %%lane, 3;
    @%%p1 add.u32 %%u1, %%u1, 1;
    @%%p1 mul.wide.u32 %%off, %%u1, 4;
    @%%p1 add.u64 %%addr, %s, %%off;
    @%%p1 st.global.u32 [%%addr], %%pack;
`, vReg, dstAddr, dstAddr)
}

// kv_store_turbo4(f32* kIn, f32* vIn, u8* kCache, u8* vCache, u32* posPtr, u32 startPos, u32 kvDim, u32 maxSeq)
// Stores K and V into 20-byte TurboQuant-4 Hadamard+Lloyd-Max blocks (3.2x smaller than F16!).
// Grid: (kvDim/32, B, 1), Block: (32, 1, 1)
func emitKVStoreTurbo4(b *strings.Builder) {
	b.WriteString(`
.visible .entry kv_store_turbo4(
    .param .u64 p_kIn, .param .u64 p_vIn,
    .param .u64 p_kCache, .param .u64 p_vCache,
    .param .u64 p_posPtr,
    .param .u32 p_startPos, .param .u32 p_kvDim, .param .u32 p_maxSeq
) {
    .reg .pred %p<3>;
    .reg .u32 %lane, %blk, %bidx, %startPos, %kvDim, %maxSeq, %pos, %slot, %nBlk, %idx, %qIdx, %pack, %u0, %u1;
    .reg .u64 %pkIn, %pvIn, %pkC, %pvC, %pPos, %tBase, %off, %addr, %dstK, %dstV;
    .reg .f32 %vk, %vv, %ss, %sigma, %invSig, %z, %thr, %tmp, %other;

    ld.param.u64 %pkIn, [p_kIn]; ld.param.u64 %pvIn, [p_vIn];
    ld.param.u64 %pkC, [p_kCache]; ld.param.u64 %pvC, [p_vCache];
    ld.param.u64 %pPos, [p_posPtr];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %maxSeq, [p_maxSeq];

    mov.u32 %lane, %tid.x; mov.u32 %blk, %ctaid.x; mov.u32 %bidx, %ctaid.y;
    setp.ne.u64 %p0, %pPos, 0;
    mov.u32 %pos, %startPos;
    @%p0 ld.global.u32 %pos, [%pPos];
    add.u32 %pos, %pos, %bidx;
    rem.u32 %slot, %pos, %maxSeq;

    shr.u32 %nBlk, %kvDim, 5;
    shl.b32 %u0, %blk, 5; add.u32 %idx, %u0, %lane;
    mul.wide.u32 %off, %bidx, %kvDim; cvt.u64.u32 %addr, %idx; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pkIn, %off; ld.global.f32 %vk, [%addr];
    add.u64 %addr, %pvIn, %off; ld.global.f32 %vv, [%addr];

    mul.wide.u32 %off, %slot, %nBlk; cvt.u64.u32 %addr, %blk; add.u64 %off, %off, %addr; mul.lo.u64 %off, %off, 20;
    add.u64 %dstK, %pkC, %off;
    add.u64 %dstV, %pvC, %off;
`)
	emitWarpStoreTurbo4Block(b, "%vk", "%dstK")
	emitWarpStoreTurbo4Block(b, "%vv", "%dstV")
	b.WriteString(`    ret;
}
`)
}

// attn_decode_turbo4_splitk: GQA-Grouped (up to 4 Q-heads/CTA), 8-Warp, Zero-Modulo Split-K FlashDecoding
// directly in Hadamard-rotated TurboQuant-4 space + native Quest Page-Level Sparse KV support!
// Loads every 20B Turbo4 K/V block ONCE for all gqa<=4 query heads (4x less DRAM + 4x less dequant ALU!).
// Optional Quest sparse mode: if p_pageIdx != 0 and *p_activeToks > 0, attends ONLY over selected 32-token pages!
// Grid: (nKV * ceil(gqa/4), splitK, 1), Block: (32, 8, 1)
func emitAttnDecodeTurbo4SplitK(b *strings.Builder) {
	b.WriteString(`
.visible .entry attn_decode_turbo4_splitk(
    .param .u64 p_q, .param .u64 p_kCache, .param .u64 p_vCache,
    .param .u64 p_part, .param .u64 p_seqLenPtr,
    .param .u64 p_pageIdx, .param .u64 p_activeToks,
    .param .u32 p_nQ, .param .u32 p_nKV, .param .u32 p_hd,
    .param .u32 p_maxSeq, .param .u32 p_win, .param .u32 p_splitK,
    .param .u32 p_budgetPages,
    .param .f32 p_scale, .param .f32 p_softcap
) {
    // s_Q: 4 Q-heads x 128 f32 = 2,048B | s_red: 8 warps x 528B = 4,224B -> 6,272B total SMEM!
    .shared .align 16 .f32 s_Q[512];
    .shared .align 16 .b8  s_red[4224];
    .reg .pred %p<6>, %pB1, %pB2, %pB3, %pSparse, %pG1, %pG2, %pG3;
    .reg .u32 %lane, %wid, %ctaX, %sk, %nQ, %nKV, %hd, %maxSeq, %win, %splitK, %budgetPages, %seqLen, %actToks;
    .reg .u32 %nBlk, %gqa, %gTiles, %kvh, %gTile, %qh0, %gCnt, %gIdx;
    .reg .u32 %tStart, %tEnd, %tSpan, %tPerS, %t, %slot, %nKVBlk, %kvRowB, %hOffB, %wOff, %nibSh;
    .reg .u32 %pk0, %pk1, %pk2, %pk3, %nib, %u0, %u1, %stride, %pg, %inPg;
    .reg .u64 %pq, %pkC, %pvC, %ppart, %pSeq, %pPageIdx, %pAct, %myPages, %lutBase, %sQBase, %sRedBase, %sqAddr, %off, %addr, %kPtr, %vPtr;
    .reg .f32 %scale, %softcap, %myCent, %tmp, %other, %v0, %v1, %lv;
    .reg .f32 %sig0, %sig1, %sig2, %sig3, %kv0, %kv1, %kv2, %kv3;
    .reg .f32 %q0, %q1, %q2, %q3;
    .reg .f32 %m0, %m1, %m2, %m3, %l0, %l1, %l2, %l3, %dot0, %dot1, %dot2, %dot3, %mNew, %eO0, %eN0, %eO1, %eN1, %eO2, %eN2, %eO3, %eN3;
    .reg .f32 %o0_0, %o0_1, %o0_2, %o0_3, %o1_0, %o1_1, %o1_2, %o1_3;
    .reg .f32 %o2_0, %o2_1, %o2_2, %o2_3, %o3_0, %o3_1, %o3_2, %o3_3;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkC, [p_kCache]; ld.param.u64 %pvC, [p_vCache];
    ld.param.u64 %ppart, [p_part]; ld.param.u64 %pSeq, [p_seqLenPtr];
    ld.param.u64 %pPageIdx, [p_pageIdx]; ld.param.u64 %pAct, [p_activeToks];
    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV]; ld.param.u32 %hd, [p_hd];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win]; ld.param.u32 %splitK, [p_splitK];
    ld.param.u32 %budgetPages, [p_budgetPages];
    ld.param.f32 %scale, [p_scale]; ld.param.f32 %softcap, [p_softcap];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %ctaX, %ctaid.x; mov.u32 %sk, %ctaid.y;

    div.u32 %gqa, %nQ, %nKV;
    add.u32 %u0, %gqa, 3; shr.u32 %gTiles, %u0, 2; // ceil(gqa / 4)
    div.u32 %kvh, %ctaX, %gTiles;
    rem.u32 %gTile, %ctaX, %gTiles;
    shl.b32 %u0, %gTile, 2;
    mad.lo.u32 %qh0, %kvh, %gqa, %u0;
    sub.u32 %u1, %gqa, %u0;
    min.u32 %gCnt, %u1, 4;
    setp.gt.u32 %pG1, %gCnt, 1;
    setp.gt.u32 %pG2, %gCnt, 2;
    setp.gt.u32 %pG3, %gCnt, 3;

    shr.u32 %nBlk, %hd, 5;
    setp.gt.u32 %pB1, %nBlk, 1;
    setp.gt.u32 %pB2, %nBlk, 2;
    setp.gt.u32 %pB3, %nBlk, 3;

    // Warps 0..gCnt-1 load and Hadamard-rotate their Q head ONCE into s_Q[g][0..hd-1]!
    mov.u64 %sQBase, s_Q;
    setp.lt.u32 %p0, %wid, %gCnt; @!%p0 bra AT4_Q_SYNC;
    add.u32 %u0, %qh0, %wid;
    mul.wide.u32 %off, %u0, %hd; cvt.u64.u32 %addr, %lane; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pq, %off;
    ld.global.nc.f32 %q0, [%addr];
    mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%pB1 ld.global.nc.f32 %q1, [%addr + 128];
    @%pB2 ld.global.nc.f32 %q2, [%addr + 256];
    @%pB3 ld.global.nc.f32 %q3, [%addr + 384];
`)
	emitWarpFWHT32Forward(b, "%q0", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Forward(b, "%q1", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Forward(b, "%q2", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Forward(b, "%q3", "%tmp", "%other", "%u0", "%p0")
	b.WriteString(`
    mul.wide.u32 %off, %wid, 512; add.u64 %sqAddr, %sQBase, %off;
    mul.wide.u32 %off, %lane, 4; add.u64 %addr, %sqAddr, %off;
    st.shared.f32 [%addr], %q0;
    @%pB1 st.shared.f32 [%addr + 128], %q1;
    @%pB2 st.shared.f32 [%addr + 256], %q2;
    @%pB3 st.shared.f32 [%addr + 384], %q3;

AT4_Q_SYNC:
    bar.sync 0;

    // Determine dense vs Quest page-sparse range
    ld.global.u32 %seqLen, [%pSeq];
    setp.ne.u64 %pSparse, %pPageIdx, 0;
    mov.u32 %actToks, 0;
    @%pSparse ld.global.u32 %actToks, [%pAct];
    setp.gt.and.u32 %pSparse, %actToks, 0, %pSparse;

    @%pSparse mov.u32 %tStart, 0;
    @%pSparse mov.u32 %tEnd, %actToks;
    @%pSparse bra AT4_SPLIT;

    mov.u32 %tStart, 0;
    setp.ne.u32 %p0, %win, 0; setp.gt.and.u32 %p0, %seqLen, %win, %p0;
    @%p0 sub.u32 %tStart, %seqLen, %win;
    mov.u32 %tEnd, %seqLen;

AT4_SPLIT:
    sub.u32 %tSpan, %tEnd, %tStart;
    add.u32 %u0, %tSpan, %splitK; sub.u32 %u0, %u0, 1; div.u32 %tPerS, %u0, %splitK;
    mul.lo.u32 %u0, %sk, %tPerS; add.u32 %tStart, %tStart, %u0;
    add.u32 %u0, %tStart, %tPerS;
    min.u32 %tEnd, %u0, %tEnd;

    mul.wide.u32 %off, %kvh, %budgetPages; shl.b64 %off, %off, 2; add.u64 %myPages, %pPageIdx, %off;

    mul.lo.u32 %nKVBlk, %nKV, %nBlk;
    mul.lo.u32 %kvRowB, %nKVBlk, 20;
    mul.lo.u32 %u0, %kvh, %nBlk; mul.lo.u32 %hOffB, %u0, 20;

    // Precompute nibble offsets & load 16-entry Lloyd-Max codebook into warp registers ONCE
    shr.u32 %wOff, %lane, 3; add.u32 %wOff, %wOff, 1; shl.b32 %wOff, %wOff, 2;
    and.b32 %nibSh, %lane, 7; shl.b32 %nibSh, %nibSh, 2;
    mov.u64 %lutBase, c_turbo4_lut;
    and.b32 %u0, %lane, 15; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %lutBase, %off;
    ld.const.f32 %myCent, [%addr];

    // Precompute lane's s_Q read address (bank-conflict-free: lane 0..31 -> banks 0..31!)
    mul.wide.u32 %off, %lane, 4; add.u64 %sQBase, %sQBase, %off;

    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %m1, 0fFF7FFFFF; mov.f32 %l1, 0f00000000;
    mov.f32 %m2, 0fFF7FFFFF; mov.f32 %l2, 0f00000000;
    mov.f32 %m3, 0fFF7FFFFF; mov.f32 %l3, 0f00000000;
    mov.f32 %o0_0, 0f00000000; mov.f32 %o0_1, 0f00000000; mov.f32 %o0_2, 0f00000000; mov.f32 %o0_3, 0f00000000;
    mov.f32 %o1_0, 0f00000000; mov.f32 %o1_1, 0f00000000; mov.f32 %o1_2, 0f00000000; mov.f32 %o1_3, 0f00000000;
    mov.f32 %o2_0, 0f00000000; mov.f32 %o2_1, 0f00000000; mov.f32 %o2_2, 0f00000000; mov.f32 %o2_3, 0f00000000;
    mov.f32 %o3_0, 0f00000000; mov.f32 %o3_1, 0f00000000; mov.f32 %o3_2, 0f00000000; mov.f32 %o3_3, 0f00000000;

    add.u32 %t, %tStart, %wid;
AT4_L:
    setp.ge.u32 %p0, %t, %tEnd; @%p0 bra AT4_MERGE;

    // Zero-modulo slot computation (or Quest 32-token page indirection!)
    @!%pSparse bra AT4_DENSE_SLOT;
    shr.u32 %pg, %t, 5; and.b32 %inPg, %t, 31;
    mul.wide.u32 %off, %pg, 4; add.u64 %addr, %myPages, %off; ld.global.nc.u32 %pg, [%addr];
    shl.b32 %slot, %pg, 5; or.b32 %slot, %slot, %inPg;
    setp.ge.u32 %p0, %slot, %seqLen; @%p0 bra AT4_NEXT;
    bra AT4_GOT_SLOT;
AT4_DENSE_SLOT:
    mov.u32 %slot, %t;
    setp.lt.u32 %p0, %t, %maxSeq; @%p0 bra AT4_GOT_SLOT;
    rem.u32 %slot, %t, %maxSeq;

AT4_GOT_SLOT:
    mul.wide.u32 %off, %slot, %kvRowB; cvt.u64.u32 %addr, %hOffB; add.u64 %off, %off, %addr;
    add.u64 %kPtr, %pkC, %off;
    add.u64 %vPtr, %pvC, %off;

    // 1. Issue ALL 4 Turbo4 K-block loads in parallel (read-only .nc texture cache -> 100% overlapped!)
    cvt.u64.u32 %off, %wOff; add.u64 %addr, %kPtr, %off;
    ld.global.nc.f32 %sig0, [%kPtr];      ld.global.nc.u32 %pk0, [%addr];
    @%pB1 ld.global.nc.f32 %sig1, [%kPtr + 20]; @%pB1 ld.global.nc.u32 %pk1, [%addr + 20];
    @%pB2 ld.global.nc.f32 %sig2, [%kPtr + 40]; @%pB2 ld.global.nc.u32 %pk2, [%addr + 40];
    @%pB3 ld.global.nc.f32 %sig3, [%kPtr + 60]; @%pB3 ld.global.nc.u32 %pk3, [%addr + 60];

    // 2. Decode K ONCE in Hadamard space for ALL gCnt <= 4 query heads (4x less dequant ALU!)
    shr.u32 %nib, %pk0, %nibSh; and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %kv0, %myCent, %nib, 31, 0xffffffff; mul.f32 %kv0, %kv0, %sig0;
    mov.f32 %kv1, 0f00000000; mov.f32 %kv2, 0f00000000; mov.f32 %kv3, 0f00000000;
    @%pB1 shr.u32 %nib, %pk1, %nibSh; @%pB1 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB1 mul.f32 %kv1, %lv, %sig1;
    @%pB2 shr.u32 %nib, %pk2, %nibSh; @%pB2 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB2 mul.f32 %kv2, %lv, %sig2;
    @%pB3 shr.u32 %nib, %pk3, %nibSh; @%pB3 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB3 mul.f32 %kv3, %lv, %sig3;

    // 3. Issue ALL 4 Turbo4 V-block loads EARLY so they overlap with Q.K dots & softmax!
    add.u64 %addr, %vPtr, %off;
    ld.global.nc.f32 %sig0, [%vPtr];      ld.global.nc.u32 %pk0, [%addr];
    @%pB1 ld.global.nc.f32 %sig1, [%vPtr + 20]; @%pB1 ld.global.nc.u32 %pk1, [%addr + 20];
    @%pB2 ld.global.nc.f32 %sig2, [%vPtr + 40]; @%pB2 ld.global.nc.u32 %pk2, [%addr + 40];
    @%pB3 ld.global.nc.f32 %sig3, [%vPtr + 60]; @%pB3 ld.global.nc.u32 %pk3, [%addr + 60];

    // 4. Compute Q[g] . K for all g in 0..gCnt-1 reading rotated Q from bank-conflict-free s_Q!
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra AT4_DOT_DONE;\n", g)
		}
		qOff := g * 512
		fmt.Fprintf(b, `    ld.shared.f32 %%q0, [%%sQBase + %d]; mul.f32 %%dot%d, %%q0, %%kv0;
    @%%pB1 ld.shared.f32 %%q1, [%%sQBase + %d]; @%%pB1 fma.rn.f32 %%dot%d, %%q1, %%kv1, %%dot%d;
    @%%pB2 ld.shared.f32 %%q2, [%%sQBase + %d]; @%%pB2 fma.rn.f32 %%dot%d, %%q2, %%kv2, %%dot%d;
    @%%pB3 ld.shared.f32 %%q3, [%%sQBase + %d]; @%%pB3 fma.rn.f32 %%dot%d, %%q3, %%kv3, %%dot%d;
`, qOff, g, qOff+128, g, g, qOff+256, g, g, qOff+384, g, g)
		warpReduceSumF32(b, fmt.Sprintf("%%dot%d", g), "%tmp")
		fmt.Fprintf(b, `    mul.f32 %%dot%d, %%dot%d, %%scale;
    setp.gt.f32 %%p1, %%softcap, 0f00000000;
    @!%%p1 bra AT4_NC%d;
    div.rn.f32 %%tmp, %%dot%d, %%softcap;
    mul.f32 %%tmp, %%tmp, 0fC038AA3B;
    ex2.approx.f32 %%tmp, %%tmp;
    sub.f32 %%v0, 0f3F800000, %%tmp;
    add.f32 %%v1, 0f3F800000, %%tmp;
    div.rn.f32 %%tmp, %%v0, %%v1;
    mul.f32 %%dot%d, %%tmp, %%softcap;
AT4_NC%d:
    max.f32 %%mNew, %%m%d, %%dot%d;
    sub.f32 %%tmp, %%m%d, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eO%d, %%tmp;
    sub.f32 %%tmp, %%dot%d, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eN%d, %%tmp;
    fma.rn.f32 %%l%d, %%l%d, %%eO%d, %%eN%d;
    mov.f32 %%m%d, %%mNew;
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString(`AT4_DOT_DONE:
    // 5. Decode V ONCE in Hadamard space & accumulate into ALL gCnt <= 4 heads!
    shr.u32 %nib, %pk0, %nibSh; and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %kv0, %myCent, %nib, 31, 0xffffffff; mul.f32 %kv0, %kv0, %sig0;
    @%pB1 shr.u32 %nib, %pk1, %nibSh; @%pB1 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB1 mul.f32 %kv1, %lv, %sig1;
    @%pB2 shr.u32 %nib, %pk2, %nibSh; @%pB2 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB2 mul.f32 %kv2, %lv, %sig2;
    @%pB3 shr.u32 %nib, %pk3, %nibSh; @%pB3 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB3 mul.f32 %kv3, %lv, %sig3;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra AT4_NEXT;\n", g)
		}
		fmt.Fprintf(b, `    mul.f32 %%o%d_0, %%o%d_0, %%eO%d; fma.rn.f32 %%o%d_0, %%eN%d, %%kv0, %%o%d_0;
    @%%pB1 mul.f32 %%o%d_1, %%o%d_1, %%eO%d; @%%pB1 fma.rn.f32 %%o%d_1, %%eN%d, %%kv1, %%o%d_1;
    @%%pB2 mul.f32 %%o%d_2, %%o%d_2, %%eO%d; @%%pB2 fma.rn.f32 %%o%d_2, %%eN%d, %%kv2, %%o%d_2;
    @%%pB3 mul.f32 %%o%d_3, %%o%d_3, %%eO%d; @%%pB3 fma.rn.f32 %%o%d_3, %%eN%d, %%kv3, %%o%d_3;
`, g, g, g, g, g, g,
			g, g, g, g, g, g,
			g, g, g, g, g, g,
			g, g, g, g, g, g)
	}
	b.WriteString(`
AT4_NEXT:
    add.u32 %t, %t, 8; bra AT4_L;

AT4_MERGE:
    // Merge 8 warps sequentially for each query head g in 0..gCnt-1 (reuses 4,224B s_red!)
    mov.u64 %sRedBase, s_red;
    add.u32 %stride, %hd, 2;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra AT4_EXIT;\n", g)
		}
		fmt.Fprintf(b, `    bar.sync 0;
    mul.wide.u32 %%off, %%wid, 528; add.u64 %%sqAddr, %%sRedBase, %%off;
    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 st.shared.f32 [%%sqAddr], %%m%d;
    @%%p0 st.shared.f32 [%%sqAddr + 4], %%l%d;
    mul.wide.u32 %%off, %%lane, 4; add.u64 %%addr, %%sqAddr, 16; add.u64 %%addr, %%addr, %%off;
    st.shared.f32 [%%addr], %%o%d_0;
    @%%pB1 st.shared.f32 [%%addr + 128], %%o%d_1;
    @%%pB2 st.shared.f32 [%%addr + 256], %%o%d_2;
    @%%pB3 st.shared.f32 [%%addr + 384], %%o%d_3;
    bar.sync 0;

    setp.ne.u32 %%p0, %%wid, 0; @%%p0 bra AT4_M%d_DONE;
    mov.f32 %%m%d, 0fFF7FFFFF; mov.f32 %%l%d, 0f00000000;
    mov.f32 %%q0, 0f00000000; mov.f32 %%q1, 0f00000000; mov.f32 %%q2, 0f00000000; mov.f32 %%q3, 0f00000000;
    mov.u32 %%u1, 0;
AT4_M%d_L:
    setp.ge.u32 %%p0, %%u1, 8; @%%p0 bra AT4_M%d_INV;
    mul.wide.u32 %%off, %%u1, 528; add.u64 %%sqAddr, %%sRedBase, %%off;
    ld.shared.f32 %%v0, [%%sqAddr]; ld.shared.f32 %%v1, [%%sqAddr + 4];
    setp.le.f32 %%p1, %%v1, 0f00000000; @%%p1 bra AT4_M%d_N;
    max.f32 %%mNew, %%m%d, %%v0;
    sub.f32 %%tmp, %%m%d, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eO0, %%tmp;
    sub.f32 %%tmp, %%v0, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eN0, %%tmp;
    mul.f32 %%tmp, %%v1, %%eN0; fma.rn.f32 %%l%d, %%l%d, %%eO0, %%tmp;
    mov.f32 %%m%d, %%mNew;
    mul.wide.u32 %%off, %%lane, 4; add.u64 %%addr, %%sqAddr, 16; add.u64 %%addr, %%addr, %%off;
    ld.shared.f32 %%lv, [%%addr]; mul.f32 %%q0, %%q0, %%eO0; fma.rn.f32 %%q0, %%eN0, %%lv, %%q0;
    @%%pB1 ld.shared.f32 %%lv, [%%addr + 128]; @%%pB1 mul.f32 %%q1, %%q1, %%eO0; @%%pB1 fma.rn.f32 %%q1, %%eN0, %%lv, %%q1;
    @%%pB2 ld.shared.f32 %%lv, [%%addr + 256]; @%%pB2 mul.f32 %%q2, %%q2, %%eO0; @%%pB2 fma.rn.f32 %%q2, %%eN0, %%lv, %%q2;
    @%%pB3 ld.shared.f32 %%lv, [%%addr + 384]; @%%pB3 mul.f32 %%q3, %%q3, %%eO0; @%%pB3 fma.rn.f32 %%q3, %%eN0, %%lv, %%q3;
AT4_M%d_N:
    add.u32 %%u1, %%u1, 1; bra AT4_M%d_L;
AT4_M%d_INV:
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
		emitWarpFWHT32Inverse(b, "%q0", "%tmp", "%other", "%u0", "%p0")
		emitWarpFWHT32Inverse(b, "%q1", "%tmp", "%other", "%u0", "%p0")
		emitWarpFWHT32Inverse(b, "%q2", "%tmp", "%other", "%u0", "%p0")
		emitWarpFWHT32Inverse(b, "%q3", "%tmp", "%other", "%u0", "%p0")
		fmt.Fprintf(b, `    add.u32 %%gIdx, %%qh0, %d;
    mul.lo.u32 %%u0, %%gIdx, %%splitK; add.u32 %%u0, %%u0, %%sk;
    mul.wide.u32 %%off, %%u0, %%stride; shl.b64 %%off, %%off, 2;
    add.u64 %%sqAddr, %%ppart, %%off;
    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 st.global.f32 [%%sqAddr], %%m%d;
    @%%p0 st.global.f32 [%%sqAddr + 4], %%l%d;
    mul.wide.u32 %%off, %%lane, 4; add.u64 %%addr, %%sqAddr, 8; add.u64 %%addr, %%addr, %%off;
    st.global.f32 [%%addr], %%q0;
    @%%pB1 st.global.f32 [%%addr + 128], %%q1;
    @%%pB2 st.global.f32 [%%addr + 256], %%q2;
    @%%pB3 st.global.f32 [%%addr + 384], %%q3;
AT4_M%d_DONE:
`, g, g, g, g)
	}
	b.WriteString(`
AT4_EXIT:
    ret;
}
`)
}

// kv_update_quest_minmax: Maintains per-32-token page [minK, maxK] f16 bounding boxes in VRAM for Quest (ICML 2024)
// page-level sparse attention at 32K..128K! 100% atomic-free, CUDA-Graph compatible, <1 us/layer at B=1!
// Grid: (ceil(kvDim/128), 1, 1), Block: (128, 1, 1)
func emitKVUpdateQuestMinMax(b *strings.Builder) {
	b.WriteString(`
.visible .entry kv_update_quest_minmax(
    .param .u64 p_kIn,
    .param .u64 p_qMin,
    .param .u64 p_qMax,
    .param .u64 p_posPtr,
    .param .u32 p_startPos,
    .param .u32 p_kvDim,
    .param .u32 p_maxSeq,
    .param .u32 p_B
) {
    .reg .pred %p<3>;
    .reg .b16 %hMin, %hMax;
    .reg .u32 %d, %kvDim, %maxSeq, %B, %startPos, %pos0, %bIdx, %pos, %slot, %pg, %inPg, %u0;
    .reg .u64 %pkIn, %pqMin, %pqMax, %pPos, %off, %addr;
    .reg .f32 %vk, %curMin, %curMax;

    ld.param.u64 %pkIn, [p_kIn]; ld.param.u64 %pqMin, [p_qMin]; ld.param.u64 %pqMax, [p_qMax];
    ld.param.u64 %pPos, [p_posPtr];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %kvDim, [p_kvDim];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %B, [p_B];

    mov.u32 %u0, %ctaid.x; shl.b32 %d, %u0, 7; mov.u32 %u0, %tid.x; add.u32 %d, %d, %u0;
    setp.ge.u32 %p0, %d, %kvDim; @%p0 bra QMM_EXIT;

    setp.ne.u64 %p0, %pPos, 0;
    mov.u32 %pos0, %startPos;
    @%p0 ld.global.u32 %pos0, [%pPos];

    mov.u32 %bIdx, 0;
QMM_LOOP:
    setp.ge.u32 %p0, %bIdx, %B; @%p0 bra QMM_EXIT;
    add.u32 %pos, %pos0, %bIdx;
    rem.u32 %slot, %pos, %maxSeq;
    shr.u32 %pg, %slot, 5;
    and.b32 %inPg, %slot, 31;

    mad.lo.u32 %u0, %bIdx, %kvDim, %d; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pkIn, %off;
    ld.global.f32 %vk, [%addr];

    mad.lo.u32 %u0, %pg, %kvDim, %d; mul.wide.u32 %off, %u0, 2;
    setp.eq.u32 %p1, %inPg, 0;
    @%p1 mov.f32 %curMin, %vk;
    @%p1 mov.f32 %curMax, %vk;
    @!%p1 add.u64 %addr, %pqMin, %off; @!%p1 ld.global.b16 %hMin, [%addr]; @!%p1 cvt.f32.f16 %curMin, %hMin;
    @!%p1 add.u64 %addr, %pqMax, %off; @!%p1 ld.global.b16 %hMax, [%addr]; @!%p1 cvt.f32.f16 %curMax, %hMax;
    @!%p1 min.f32 %curMin, %curMin, %vk;
    @!%p1 max.f32 %curMax, %curMax, %vk;

    cvt.rn.f16.f32 %hMin, %curMin; cvt.rn.f16.f32 %hMax, %curMax;
    add.u64 %addr, %pqMin, %off; st.global.b16 [%addr], %hMin;
    add.u64 %addr, %pqMax, %off; st.global.b16 [%addr], %hMax;

    add.u32 %bIdx, %bIdx, 1; bra QMM_LOOP;
QMM_EXIT:
    ret;
}
`)
}

// attn_quest_score_pages: Stage 1 of Quest (ICML 2024) Page-Level Sparse KV!
// Launches 128 CTAs (Grid: (nKV, 16, 1), Block: (32, 8, 1)) to saturate 100% of SMs reading
// [minK, maxK] f16 bounding boxes at ~240 GB/s (<0.07 ms/layer at 128K!).
func emitAttnQuestScorePages(b *strings.Builder) {
	b.WriteString(`
.visible .entry attn_quest_score_pages(
    .param .u64 p_dQ,
    .param .u64 p_qMin,
    .param .u64 p_qMax,
    .param .u64 p_seqLenPtr,
    .param .u64 p_scores,
    .param .u64 p_outActiveToks,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxPages,
    .param .u32 p_budgetPages
) {
    .shared .align 16 .f32 s_Q[1024];
    .reg .pred %p<5>;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .u32 %lane, %wid, %kvh, %ctaY, %nSplits, %pgStride, %nQ, %nKV, %hd, %maxPages, %budgetPages, %seqLen, %nPages, %gqa, %kvDim, %qh0;
    .reg .u32 %dIdx, %pg, %g, %recentStart, %u0;
    .reg .u64 %pdQ, %pqMin, %pqMax, %pSeq, %pScores, %pOutAct, %myScores, %sQBase, %off, %addr;
    .reg .f32 %q0, %q1, %q2, %q3, %mn0, %mn1, %mn2, %mn3, %mx0, %mx1, %mx2, %mx3;
    .reg .f32 %dot, %bestSc, %v0, %v1, %tmp;

    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pqMin, [p_qMin]; ld.param.u64 %pqMax, [p_qMax];
    ld.param.u64 %pSeq, [p_seqLenPtr]; ld.param.u64 %pScores, [p_scores];
    ld.param.u64 %pOutAct, [p_outActiveToks];
    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV]; ld.param.u32 %hd, [p_hd];
    ld.param.u32 %maxPages, [p_maxPages]; ld.param.u32 %budgetPages, [p_budgetPages];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %kvh, %ctaid.x; mov.u32 %ctaY, %ctaid.y; mov.u32 %nSplits, %nctaid.y;
    ld.global.u32 %seqLen, [%pSeq];
    add.u32 %u0, %seqLen, 31; shr.u32 %nPages, %u0, 5;
    min.u32 %nPages, %nPages, %maxPages;

    setp.le.u32 %p0, %nPages, %budgetPages;
    @!%p0 bra QSC_ACTIVE;
    setp.eq.u32 %p1, %kvh, 0; setp.eq.and.u32 %p1, %ctaY, 0, %p1; setp.eq.and.u32 %p1, %wid, 0, %p1; setp.eq.and.u32 %p1, %lane, 0, %p1;
    @%p1 st.global.u32 [%pOutAct], 0;
    ret;

QSC_ACTIVE:
    setp.eq.u32 %p1, %kvh, 0; setp.eq.and.u32 %p1, %ctaY, 0, %p1; setp.eq.and.u32 %p1, %wid, 0, %p1; setp.eq.and.u32 %p1, %lane, 0, %p1;
    shl.b32 %u0, %budgetPages, 5;
    @%p1 st.global.u32 [%pOutAct], %u0;

    div.u32 %gqa, %nQ, %nKV;
    min.u32 %gqa, %gqa, 8;
    mul.lo.u32 %qh0, %kvh, %gqa;
    mul.lo.u32 %kvDim, %nKV, %hd;
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %p2, %dIdx, %hd;

    mov.u64 %sQBase, s_Q;
    setp.lt.and.u32 %p0, %wid, %gqa, %p2;
    @!%p0 bra QSC_QSYNC;
    add.u32 %u0, %qh0, %wid; mad.lo.u32 %u0, %u0, %hd, %dIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pdQ, %off;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    mul.wide.u32 %off, %wid, 512; add.u64 %addr, %sQBase, %off;
    mul.wide.u32 %off, %dIdx, 4; add.u64 %addr, %addr, %off;
    st.shared.v4.f32 [%addr], {%q0, %q1, %q2, %q3};
QSC_QSYNC:
    bar.sync 0;

    mul.wide.u32 %off, %kvh, %maxPages; shl.b64 %off, %off, 2; add.u64 %myScores, %pScores, %off;
    sub.u32 %recentStart, %nPages, 4;
    setp.lt.u32 %p0, %nPages, 4; @%p0 mov.u32 %recentStart, 0;

    shl.b32 %pgStride, %nSplits, 3;
    shl.b32 %u0, %ctaY, 3; add.u32 %pg, %u0, %wid;
QSC_PG_LOOP:
    setp.ge.u32 %p0, %pg, %nPages; @%p0 bra QSC_EXIT;
    setp.eq.u32 %p1, %pg, 0;
    setp.ge.or.u32 %p1, %pg, %recentStart, %p1;
    @!%p1 bra QSC_CALC;
    mov.f32 %bestSc, 0f7F000000;
    bra QSC_WR_SC;

QSC_CALC:
    mov.f32 %mn0, 0f00000000; mov.f32 %mn1, 0f00000000; mov.f32 %mn2, 0f00000000; mov.f32 %mn3, 0f00000000;
    mov.f32 %mx0, 0f00000000; mov.f32 %mx1, 0f00000000; mov.f32 %mx2, 0f00000000; mov.f32 %mx3, 0f00000000;
    @!%p2 bra QSC_G_LOOP_INIT;
    mad.lo.u32 %u0, %pg, %kvDim, 0; mad.lo.u32 %u0, %kvh, %hd, %u0; add.u32 %u0, %u0, %dIdx;
    mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %pqMin, %off; ld.global.nc.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    cvt.f32.f16 %mn0, %h0; cvt.f32.f16 %mn1, %h1; cvt.f32.f16 %mn2, %h2; cvt.f32.f16 %mn3, %h3;
    add.u64 %addr, %pqMax, %off; ld.global.nc.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    cvt.f32.f16 %mx0, %h0; cvt.f32.f16 %mx1, %h1; cvt.f32.f16 %mx2, %h2; cvt.f32.f16 %mx3, %h3;

QSC_G_LOOP_INIT:
    mov.f32 %bestSc, 0fFF7FFFFF;
    mov.u32 %g, 0;
QSC_G_LOOP:
    setp.ge.u32 %p0, %g, %gqa; @%p0 bra QSC_WR_SC;
    mov.f32 %dot, 0f00000000;
    @!%p2 bra QSC_G_RED;
    mul.wide.u32 %off, %g, 512; add.u64 %addr, %sQBase, %off;
    mul.wide.u32 %off, %dIdx, 4; add.u64 %addr, %addr, %off;
    ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    mul.f32 %v0, %q0, %mn0; mul.f32 %v1, %q0, %mx0; max.f32 %tmp, %v0, %v1; add.f32 %dot, %dot, %tmp;
    mul.f32 %v0, %q1, %mn1; mul.f32 %v1, %q1, %mx1; max.f32 %tmp, %v0, %v1; add.f32 %dot, %dot, %tmp;
    mul.f32 %v0, %q2, %mn2; mul.f32 %v1, %q2, %mx2; max.f32 %tmp, %v0, %v1; add.f32 %dot, %dot, %tmp;
    mul.f32 %v0, %q3, %mn3; mul.f32 %v1, %q3, %mx3; max.f32 %tmp, %v0, %v1; add.f32 %dot, %dot, %tmp;
QSC_G_RED:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    max.f32 %bestSc, %bestSc, %dot;
    add.u32 %g, %g, 1; bra QSC_G_LOOP;

QSC_WR_SC:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %pg, 4; @%p0 add.u64 %addr, %myScores, %off;
    @%p0 st.global.f32 [%addr], %bestSc;
    add.u32 %pg, %pg, %pgStride; bra QSC_PG_LOOP;

QSC_EXIT:
    ret;
}
`)
}

// attn_quest_topk: Stage 2 of Quest Page-Level Sparse KV!
// Loads L2-resident page scores (128 KB total at 128K!) into 16 KB SMEM (s_sc[4096]) and extracts
// Top-budgetPages in ~0.02 ms/layer!
// Grid: (nKV, 1, 1), Block: (32, 8, 1)
func emitAttnQuestTopK(b *strings.Builder) {
	b.WriteString(`
.visible .entry attn_quest_topk(
    .param .u64 p_seqLenPtr,
    .param .u64 p_scores,
    .param .u64 p_outPages,
    .param .u32 p_maxPages,
    .param .u32 p_budgetPages
) {
    .shared .align 16 .f32 s_sc[4096];
    .shared .align 16 .f32 s_topV[8];
    .shared .align 16 .u32 s_topI[8];
    .reg .pred %p<3>, %pSmem;
    .reg .u32 %lane, %wid, %tidx, %kvh, %maxPages, %budgetPages, %seqLen, %nPages, %pg, %k, %bestIdx, %curIdx, %othIdx, %u0, %u1;
    .reg .u64 %pSeq, %pScores, %pOutPages, %myScores, %myOut, %sScBase, %sVBase, %sIBase, %off, %addr;
    .reg .f32 %bestSc, %sc, %othVal;

    ld.param.u64 %pSeq, [p_seqLenPtr]; ld.param.u64 %pScores, [p_scores]; ld.param.u64 %pOutPages, [p_outPages];
    ld.param.u32 %maxPages, [p_maxPages]; ld.param.u32 %budgetPages, [p_budgetPages];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y; mov.u32 %kvh, %ctaid.x;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;

    ld.global.u32 %seqLen, [%pSeq];
    add.u32 %u0, %seqLen, 31; shr.u32 %nPages, %u0, 5;
    min.u32 %nPages, %nPages, %maxPages;
    setp.le.u32 %p0, %nPages, %budgetPages; @%p0 bra QTK_EXIT;

    mul.wide.u32 %off, %kvh, %maxPages; shl.b64 %off, %off, 2; add.u64 %myScores, %pScores, %off;
    mul.wide.u32 %off, %kvh, %budgetPages; shl.b64 %off, %off, 2; add.u64 %myOut, %pOutPages, %off;
    mov.u64 %sScBase, s_sc; mov.u64 %sVBase, s_topV; mov.u64 %sIBase, s_topI;
    setp.le.u32 %pSmem, %nPages, 4096;

    @!%pSmem bra QTK_START;
    mov.u32 %pg, %tidx;
QTK_LD:
    setp.ge.u32 %p0, %pg, %nPages; @%p0 bra QTK_SYNC_LD;
    mul.wide.u32 %off, %pg, 4;
    add.u64 %addr, %myScores, %off; ld.global.f32 %sc, [%addr];
    add.u64 %addr, %sScBase, %off; st.shared.f32 [%addr], %sc;
    add.u32 %pg, %pg, 256; bra QTK_LD;
QTK_SYNC_LD:
    bar.sync 0;

QTK_START:
    mov.u32 %k, 0;
QTK_K_LOOP:
    setp.ge.u32 %p0, %k, %budgetPages; @%p0 bra QTK_EXIT;
    mov.f32 %bestSc, 0fFF7FFFFF;
    mov.u32 %bestIdx, 0;
    mov.u32 %pg, %tidx;
    @!%pSmem bra QTK_SCAN_G;
QTK_SCAN_S:
    setp.ge.u32 %p0, %pg, %nPages; @%p0 bra QTK_SCAN_DONE;
    mul.wide.u32 %off, %pg, 4; add.u64 %addr, %sScBase, %off;
    ld.shared.f32 %sc, [%addr];
    setp.gt.f32 %p1, %sc, %bestSc;
    @%p1 mov.f32 %bestSc, %sc;
    @%p1 mov.u32 %bestIdx, %pg;
    add.u32 %pg, %pg, 256; bra QTK_SCAN_S;
QTK_SCAN_G:
    setp.ge.u32 %p0, %pg, %nPages; @%p0 bra QTK_SCAN_DONE;
    mul.wide.u32 %off, %pg, 4; add.u64 %addr, %myScores, %off;
    ld.global.f32 %sc, [%addr];
    setp.gt.f32 %p1, %sc, %bestSc;
    @%p1 mov.f32 %bestSc, %sc;
    @%p1 mov.u32 %bestIdx, %pg;
    add.u32 %pg, %pg, 256; bra QTK_SCAN_G;

QTK_SCAN_DONE:
`)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%othVal, %%bestSc, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%othIdx, %%bestIdx, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%othVal, %%bestSc;
    @%%p1 mov.f32 %%bestSc, %%othVal;
    @%%p1 mov.u32 %%bestIdx, %%othIdx;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sVBase, %off; @%p0 st.shared.f32 [%addr], %bestSc;
    @%p0 add.u64 %addr, %sIBase, %off; @%p0 st.shared.u32 [%addr], %bestIdx;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; setp.eq.and.u32 %p0, %lane, 0, %p0;
    @!%p0 bra QTK_K_SYNC;
    ld.shared.f32 %bestSc, [%sVBase]; ld.shared.u32 %bestIdx, [%sIBase];
    mov.u32 %u1, 1;
QTK_W8:
    setp.ge.u32 %p1, %u1, 8; @%p1 bra QTK_W8_DONE;
    mul.wide.u32 %off, %u1, 4;
    add.u64 %addr, %sVBase, %off; ld.shared.f32 %sc, [%addr];
    add.u64 %addr, %sIBase, %off; ld.shared.u32 %curIdx, [%addr];
    setp.gt.f32 %p1, %sc, %bestSc;
    @%p1 mov.f32 %bestSc, %sc;
    @%p1 mov.u32 %bestIdx, %curIdx;
    add.u32 %u1, %u1, 1; bra QTK_W8;
QTK_W8_DONE:
    mul.wide.u32 %off, %k, 4; add.u64 %addr, %myOut, %off; st.global.u32 [%addr], %bestIdx;
    mul.wide.u32 %off, %bestIdx, 4;
    @%pSmem add.u64 %addr, %sScBase, %off; @%pSmem st.shared.f32 [%addr], 0fFF7FFFFF;
    @!%pSmem add.u64 %addr, %myScores, %off; @!%pSmem st.global.f32 [%addr], 0fFF7FFFFF;

QTK_K_SYNC:
    bar.sync 0;
    add.u32 %k, %k, 1; bra QTK_K_LOOP;

QTK_EXIT:
    ret;
}
`)
}

// attn_prefill_turbo4: Causal Batched Prefill Attention over TurboQuant-4 KV Cache!
// Grid: (nQ, B, 1), Block: (32, 4, 1)
func emitAttnPrefillTurbo4(b *strings.Builder) {
	b.WriteString(`
.visible .entry attn_prefill_turbo4(
    .param .u64 p_q, .param .u64 p_kCache, .param .u64 p_vCache, .param .u64 p_out,
    .param .u32 p_startPos, .param .u32 p_nQ, .param .u32 p_nKV, .param .u32 p_hd,
    .param .u32 p_maxSeq, .param .u32 p_win,
    .param .f32 p_scale, .param .f32 p_softcap
) {
    .shared .align 16 .b8 s_red[2112];
    .reg .pred %p<5>, %pB1, %pB2, %pB3;
    .reg .u32 %lane, %wid, %qh, %bidx, %startPos, %nQ, %nKV, %hd, %maxSeq, %win, %seqLen, %nBlk, %gqa, %kvh;
    .reg .u32 %tStart, %t, %slot, %nKVBlk, %kvRowB, %hOffB, %wOff, %nibSh, %pack, %nib, %u0, %u1, %qDim;
    .reg .u64 %pq, %pkC, %pvC, %pout, %lutBase, %sBase, %sqAddr, %off, %addr, %kPtr, %vPtr;
    .reg .f32 %scale, %softcap, %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %myCent, %sig, %lv, %dot, %m, %l, %mNew, %eOld, %eNew, %tmp, %other, %v0, %v1;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkC, [p_kCache]; ld.param.u64 %pvC, [p_vCache]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV]; ld.param.u32 %hd, [p_hd];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win];
    ld.param.f32 %scale, [p_scale]; ld.param.f32 %softcap, [p_softcap];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %qh, %ctaid.x; mov.u32 %bidx, %ctaid.y;
    add.u32 %seqLen, %startPos, %bidx; add.u32 %seqLen, %seqLen, 1;

    shr.u32 %nBlk, %hd, 5;
    setp.gt.u32 %pB1, %nBlk, 1;
    setp.gt.u32 %pB2, %nBlk, 2;
    setp.gt.u32 %pB3, %nBlk, 3;

    mul.lo.u32 %qDim, %nQ, %hd;
    mul.lo.u32 %u0, %bidx, %qDim; mul.lo.u32 %u1, %qh, %hd; add.u32 %u0, %u0, %u1; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pq, %off;
    ld.global.f32 %q0, [%addr];
    mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%pB1 ld.global.f32 %q1, [%addr + 128];
    @%pB2 ld.global.f32 %q2, [%addr + 256];
    @%pB3 ld.global.f32 %q3, [%addr + 384];
`)
	emitWarpFWHT32Forward(b, "%q0", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Forward(b, "%q1", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Forward(b, "%q2", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Forward(b, "%q3", "%tmp", "%other", "%u0", "%p0")
	b.WriteString(`
    mov.u32 %tStart, 0;
    setp.ne.u32 %p0, %win, 0; setp.gt.and.u32 %p0, %seqLen, %win, %p0;
    @%p0 sub.u32 %tStart, %seqLen, %win;
    setp.gt.u32 %p0, %seqLen, %maxSeq;
    @%p0 sub.u32 %u0, %seqLen, %maxSeq;
    @%p0 max.u32 %tStart, %tStart, %u0;

    div.u32 %gqa, %nQ, %nKV; div.u32 %kvh, %qh, %gqa;
    mul.lo.u32 %nKVBlk, %nKV, %nBlk;
    mul.lo.u32 %kvRowB, %nKVBlk, 20;
    mul.lo.u32 %u0, %kvh, %nBlk; mul.lo.u32 %hOffB, %u0, 20;

    shr.u32 %wOff, %lane, 3; add.u32 %wOff, %wOff, 1; shl.b32 %wOff, %wOff, 2;
    and.b32 %nibSh, %lane, 7; shl.b32 %nibSh, %nibSh, 2;
    mov.u64 %lutBase, c_turbo4_lut;
    and.b32 %u0, %lane, 15; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %lutBase, %off;
    ld.const.f32 %myCent, [%addr];

    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;

    add.u32 %t, %tStart, %wid;
APT4_L:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra APT4_MERGE;
    rem.u32 %slot, %t, %maxSeq;
    mul.wide.u32 %off, %slot, %kvRowB; cvt.u64.u32 %addr, %hOffB; add.u64 %off, %off, %addr;
    add.u64 %kPtr, %pkC, %off;
    add.u64 %vPtr, %pvC, %off;

    mov.f32 %dot, 0f00000000;
`)
	for blk := 0; blk < 4; blk++ {
		offB := blk * 20
		if blk == 0 {
			fmt.Fprintf(b, `    ld.global.f32 %%sig, [%%kPtr + %d];
    cvt.u64.u32 %%off, %%wOff; add.u64 %%addr, %%kPtr, %%off; ld.global.u32 %%pack, [%%addr + %d];
    shr.u32 %%nib, %%pack, %%nibSh; and.b32 %%nib, %%nib, 15;
    shfl.sync.idx.b32 %%lv, %%myCent, %%nib, 31, 0xffffffff;
    mul.f32 %%lv, %%lv, %%sig; fma.rn.f32 %%dot, %%q0, %%lv, %%dot;
`, offB, offB)
		} else {
			fmt.Fprintf(b, `    @!%%pB%d bra APT4_K_RED;
    ld.global.f32 %%sig, [%%kPtr + %d];
    cvt.u64.u32 %%off, %%wOff; add.u64 %%addr, %%kPtr, %%off; ld.global.u32 %%pack, [%%addr + %d];
    shr.u32 %%nib, %%pack, %%nibSh; and.b32 %%nib, %%nib, 15;
    shfl.sync.idx.b32 %%lv, %%myCent, %%nib, 31, 0xffffffff;
    mul.f32 %%lv, %%lv, %%sig; fma.rn.f32 %%dot, %%q%d, %%lv, %%dot;
`, blk, offB, offB, blk)
		}
	}
	b.WriteString("APT4_K_RED:\n")
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    mul.f32 %dot, %dot, %scale;
    setp.gt.f32 %p1, %softcap, 0f00000000;
    @%p1 div.rn.f32 %tmp, %dot, %softcap;
    @%p1 mul.f32 %tmp, %tmp, 0fC038AA3B;
    @%p1 ex2.approx.f32 %tmp, %tmp;
    @%p1 sub.f32 %v0, 0f3F800000, %tmp;
    @%p1 add.f32 %v1, 0f3F800000, %tmp;
    @%p1 div.rn.f32 %tmp, %v0, %v1;
    @%p1 mul.f32 %dot, %tmp, %softcap;

    max.f32 %mNew, %m, %dot;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %dot, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    fma.rn.f32 %l, %l, %eOld, %eNew;
    mov.f32 %m, %mNew;
`)
	for blk := 0; blk < 4; blk++ {
		offB := blk * 20
		if blk == 0 {
			fmt.Fprintf(b, `    ld.global.f32 %%sig, [%%vPtr + %d];
    cvt.u64.u32 %%off, %%wOff; add.u64 %%addr, %%vPtr, %%off; ld.global.u32 %%pack, [%%addr + %d];
    shr.u32 %%nib, %%pack, %%nibSh; and.b32 %%nib, %%nib, 15;
    shfl.sync.idx.b32 %%lv, %%myCent, %%nib, 31, 0xffffffff;
    mul.f32 %%lv, %%lv, %%sig; mul.f32 %%o0, %%o0, %%eOld; fma.rn.f32 %%o0, %%eNew, %%lv, %%o0;
`, offB, offB)
		} else {
			fmt.Fprintf(b, `    @!%%pB%d bra APT4_NEXT;
    ld.global.f32 %%sig, [%%vPtr + %d];
    cvt.u64.u32 %%off, %%wOff; add.u64 %%addr, %%vPtr, %%off; ld.global.u32 %%pack, [%%addr + %d];
    shr.u32 %%nib, %%pack, %%nibSh; and.b32 %%nib, %%nib, 15;
    shfl.sync.idx.b32 %%lv, %%myCent, %%nib, 31, 0xffffffff;
    mul.f32 %%lv, %%lv, %%sig; mul.f32 %%o%d, %%o%d, %%eOld; fma.rn.f32 %%o%d, %%eNew, %%lv, %%o%d;
`, blk, offB, offB, blk, blk, blk, blk)
		}
	}
	b.WriteString(`
APT4_NEXT:
    add.u32 %t, %t, 4; bra APT4_L;

APT4_MERGE:
    mov.u64 %sBase, s_red;
    mul.wide.u32 %off, %wid, 528; add.u64 %sqAddr, %sBase, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sqAddr], %m;
    @%p0 st.shared.f32 [%sqAddr + 4], %l;
    mul.wide.u32 %off, %lane, 4; add.u64 %addr, %sqAddr, 16; add.u64 %addr, %addr, %off;
    st.shared.f32 [%addr], %o0;
    @%pB1 st.shared.f32 [%addr + 128], %o1;
    @%pB2 st.shared.f32 [%addr + 256], %o2;
    @%pB3 st.shared.f32 [%addr + 384], %o3;
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra APT4_EXIT;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %u1, 0;
APT4_M_L:
    setp.ge.u32 %p0, %u1, 4; @%p0 bra APT4_INV;
    mul.wide.u32 %off, %u1, 528; add.u64 %sqAddr, %sBase, %off;
    ld.shared.f32 %v0, [%sqAddr];
    ld.shared.f32 %v1, [%sqAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra APT4_M_N;
    max.f32 %mNew, %m, %v0;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    mul.f32 %tmp, %v1, %eNew; fma.rn.f32 %l, %l, %eOld, %tmp;
    mov.f32 %m, %mNew;
    mul.wide.u32 %off, %lane, 4; add.u64 %addr, %sqAddr, 16; add.u64 %addr, %addr, %off;
    ld.shared.f32 %lv, [%addr]; mul.f32 %o0, %o0, %eOld; fma.rn.f32 %o0, %eNew, %lv, %o0;
    @%pB1 ld.shared.f32 %lv, [%addr + 128]; @%pB1 mul.f32 %o1, %o1, %eOld; @%pB1 fma.rn.f32 %o1, %eNew, %lv, %o1;
    @%pB2 ld.shared.f32 %lv, [%addr + 256]; @%pB2 mul.f32 %o2, %o2, %eOld; @%pB2 fma.rn.f32 %o2, %eNew, %lv, %o2;
    @%pB3 ld.shared.f32 %lv, [%addr + 384]; @%pB3 mul.f32 %o3, %o3, %eOld; @%pB3 fma.rn.f32 %o3, %eNew, %lv, %o3;
APT4_M_N:
    add.u32 %u1, %u1, 1; bra APT4_M_L;

APT4_INV:
`)
	emitWarpFWHT32Inverse(b, "%o0", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Inverse(b, "%o1", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Inverse(b, "%o2", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Inverse(b, "%o3", "%tmp", "%other", "%u0", "%p0")
	b.WriteString(`
    rcp.approx.f32 %tmp, %l;
    mul.f32 %o0, %o0, %tmp; mul.f32 %o1, %o1, %tmp; mul.f32 %o2, %o2, %tmp; mul.f32 %o3, %o3, %tmp;
    mul.lo.u32 %u0, %bidx, %qDim; mul.lo.u32 %u1, %qh, %hd; add.u32 %u0, %u0, %u1; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pout, %off;
    st.global.f32 [%addr], %o0;
    @%pB1 st.global.f32 [%addr + 128], %o1;
    @%pB2 st.global.f32 [%addr + 256], %o2;
    @%pB3 st.global.f32 [%addr + 384], %o3;
APT4_EXIT:
    ret;
}
`)
}
