package ptx

import (
	"fmt"
	"strings"
)

func emitBatchDecodeKernels(b *strings.Builder, targetSM int) {
	emitFusedQKNormRoPEKVMultiSeqF16(b)
	emitAttnDecodeMultiSeqF16(b, targetSM)
	emitAttnDecodeMultiSeqF16W4(b, targetSM)
	// attn_decode_f16_gqa_splitk is emitted via EmitLabAttnGQASplitK (8-warp .minnctapersm 2, Wave v31) in ptx.go
	emitFusedQKNormRoPEKVMultiSeqTurbo4(b)
	emitAttnDecodeMultiSeqTurbo4(b, targetSM)
}

// fused_qknorm_rope_kvstore_multiseq_f16: 100% CUDA-Graph compatible single-launch
// QK-Norm + RoPE + F16 KV-Store for B concurrent independent decode streams!
// Supports BOTH contiguous [b*seqCap + pos%seqCap] AND 16-token PagedKV block tables
// (when p_blockTable != 0: physBlk = blockTable[b*maxBlks + (pos>>4)], slot = (physBlk<<4)|(pos&15))
// plus optional per-stream p_posArr[b] (when p_posArr != 0, else uniform dCtrl[1]).
// Grid: (ceil((nHeads+nKV)/4), B, 1), Block: (32, 4, 1)
func emitFusedQKNormRoPEKVMultiSeqF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry fused_qknorm_rope_kvstore_multiseq_f16(
    .param .u64 p_dQ,
    .param .u64 p_dK,
    .param .u64 p_dV,
    .param .u64 p_qNorm,
    .param .u64 p_kNorm,
    .param .u64 p_ropeCos,
    .param .u64 p_ropeSin,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_dCtrl,
    .param .u64 p_blockTable,
    .param .u64 p_posArr,
    .param .u64 p_slotArr,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_rotDim,
    .param .u32 p_seqCap,
    .param .u32 p_maxBlks,
    .param .u32 p_groupK,
    .param .u32 p_neox,
    .param .f32 p_eps
) {
    // 4 warps x 128 f32 = 2,048B SMEM (zero barriers -> 100% occupancy!)
    .shared .align 16 .f32 s_buf[512];
    .reg .pred %p<4>, %pIsK, %pVec4;
    .reg .b16 %hk, %hv, %hk0, %hk1, %hk2, %hk3, %hv0, %hv1, %hv2, %hv3;
    .reg .b32 %pk0, %pk1, %pv0, %pv1;
    .reg .u32 %lane, %wid, %hIdx, %bIdx, %streamIdx, %groupK, %nHeads, %nKV, %totH, %hd, %hd4, %rotDim, %seqCap, %maxBlks, %neox;
    .reg .u32 %pos, %kvPos, %slot, %blkIdx, %physBlk, %halfR, %qDim, %kvDim, %kvh, %i, %rIdx, %u0, %u1;
    .reg .u64 %pdQ, %pdK, %pdV, %pNorm, %pCos, %pSin, %pkc, %pvc, %pCtrl, %pBlkTab, %pPosArr, %pSlotArr, %sBase, %pVec, %pVVec, %cosP, %sinP, %off, %addr;
    .reg .f32 %eps, %ss, %invRms, %v, %wv, %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %cVal, %sVal, %e, %tmp;

    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pdK, [p_dK]; ld.param.u64 %pdV, [p_dV];
    ld.param.u64 %pCos, [p_ropeCos]; ld.param.u64 %pSin, [p_ropeSin];
    ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u64 %pCtrl, [p_dCtrl]; ld.param.u64 %pBlkTab, [p_blockTable]; ld.param.u64 %pPosArr, [p_posArr]; ld.param.u64 %pSlotArr, [p_slotArr];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rotDim, [p_rotDim];
    ld.param.u32 %seqCap, [p_seqCap]; ld.param.u32 %maxBlks, [p_maxBlks]; ld.param.u32 %groupK, [p_groupK]; ld.param.u32 %neox, [p_neox];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %hIdx, %u0, 2; add.u32 %hIdx, %hIdx, %wid;
    add.u32 %totH, %nHeads, %nKV;
    setp.ge.u32 %p0, %hIdx, %totH; @%p0 bra MSQKR_EXIT;

    and.b32 %u0, %hd, 3; setp.eq.u32 %pVec4, %u0, 0;
    shr.u32 %hd4, %hd, 2;

    mov.u32 %bIdx, %ctaid.y;
    mov.u32 %streamIdx, %bIdx;
    setp.gt.u32 %p0, %groupK, 1;
    @%p0 div.u32 %streamIdx, %bIdx, %groupK;
    setp.ne.u64 %p0, %pPosArr, 0;
    @!%p0 ld.global.u32 %pos, [%pCtrl + 4];
    @%p0 mul.wide.u32 %off, %bIdx, 4; @%p0 add.u64 %addr, %pPosArr, %off; @%p0 ld.global.u32 %pos, [%addr];

    mov.u32 %kvPos, %pos;
    setp.ne.u64 %p0, %pSlotArr, 0;
    @%p0 mul.wide.u32 %off, %bIdx, 4; @%p0 add.u64 %addr, %pSlotArr, %off; @%p0 ld.global.u32 %kvPos, [%addr];

    setp.ne.u64 %p0, %pBlkTab, 0;
    @%p0 bra MSQKR_PAGED;
    rem.u32 %u0, %kvPos, %seqCap;
    mad.lo.u32 %slot, %streamIdx, %seqCap, %u0;
    bra MSQKR_SLOT_OK;
MSQKR_PAGED:
    shr.u32 %blkIdx, %kvPos, 4;
    mad.lo.u32 %u0, %streamIdx, %maxBlks, %blkIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pBlkTab, %off;
    ld.global.nc.u32 %physBlk, [%addr];
    shl.b32 %u0, %physBlk, 4; and.b32 %u1, %kvPos, 15; or.b32 %slot, %u0, %u1;
MSQKR_SLOT_OK:

    shr.u32 %halfR, %rotDim, 1;
    mul.wide.u32 %off, %pos, %halfR; shl.b64 %off, %off, 2;
    add.u64 %cosP, %pCos, %off; add.u64 %sinP, %pSin, %off;

    mov.u64 %sBase, s_buf; mul.wide.u32 %off, %wid, 512; add.u64 %sBase, %sBase, %off;
    setp.ge.u32 %pIsK, %hIdx, %nHeads;
    mul.lo.u32 %qDim, %nHeads, %hd;
    mul.lo.u32 %kvDim, %nKV, %hd;

    @%pIsK bra MSQKR_IS_K;
    ld.param.u64 %pNorm, [p_qNorm];
    mad.lo.u32 %u0, %bIdx, %qDim, 0;
    mad.lo.u32 %u0, %hIdx, %hd, %u0;
    mul.wide.u32 %off, %u0, 4; add.u64 %pVec, %pdQ, %off;
    bra MSQKR_LOAD;

MSQKR_IS_K:
    ld.param.u64 %pNorm, [p_kNorm];
    sub.u32 %kvh, %hIdx, %nHeads;
    mad.lo.u32 %u0, %bIdx, %kvDim, 0;
    mad.lo.u32 %u0, %kvh, %hd, %u0;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %pVec, %pdK, %off;
    add.u64 %pVVec, %pdV, %off;

MSQKR_LOAD:
    setp.eq.u64 %p1, %pNorm, 0; @%p1 bra MSQKR_CPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
    @!%pVec4 bra MSQKR_SS;
MSQKR_SSV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSQKR_SSD;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %pVec, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss;
    fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %i, %i, 32; bra MSQKR_SSV;
MSQKR_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSQKR_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pVec, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MSQKR_SS;
MSQKR_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
    @!%pVec4 bra MSQKR_NW;
MSQKR_NWV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSQKR_ROPE;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sBase, %off; ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pNorm, %off; ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    mul.f32 %v0, %v0, %invRms; mul.f32 %v0, %v0, %w0;
    mul.f32 %v1, %v1, %invRms; mul.f32 %v1, %v1, %w1;
    mul.f32 %v2, %v2, %invRms; mul.f32 %v2, %v2, %w2;
    mul.f32 %v3, %v3, %invRms; mul.f32 %v3, %v3, %w3;
    add.u64 %addr, %sBase, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %i, %i, 32; bra MSQKR_NWV;
MSQKR_NW:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSQKR_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pNorm, %off; ld.global.nc.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MSQKR_NW;

MSQKR_CPY:
    mov.u32 %i, %lane;
    @!%pVec4 bra MSQKR_CPYL;
MSQKR_CPYV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSQKR_ROPE;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %pVec, %off;  ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %i, %i, 32; bra MSQKR_CPYV;
MSQKR_CPYL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSQKR_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pVec, %off;  ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MSQKR_CPYL;

MSQKR_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MSQKR_RL:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MSQKR_STORE;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.nc.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.nc.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBase, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBase, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MSQKR_RL;

MSQKR_STORE:
    bar.warp.sync 0xffffffff;
    @%pIsK bra MSQKR_STK;
    mov.u32 %i, %lane;
    @!%pVec4 bra MSQKR_STQL;
MSQKR_STQV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSQKR_EXIT;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sBase, %off; ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pVec, %off;  st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %i, %i, 32; bra MSQKR_STQV;
MSQKR_STQL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSQKR_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pVec, %off;  st.global.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MSQKR_STQL;

MSQKR_STK:
    mul.wide.u32 %off, %slot, %kvDim;
    mul.wide.u32 %addr, %kvh, %hd;
    add.u64 %off, %off, %addr;
    shl.b64 %off, %off, 1;
    add.u64 %pkc, %pkc, %off;
    add.u64 %pvc, %pvc, %off;
    mov.u32 %i, %lane;
    @!%pVec4 bra MSQKR_STKL;
MSQKR_STKV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSQKR_EXIT;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sBase, %off;  ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    cvt.rn.f16.f32 %hk0, %v0; cvt.rn.f16.f32 %hk1, %v1; cvt.rn.f16.f32 %hk2, %v2; cvt.rn.f16.f32 %hk3, %v3;
    mov.b32 %pk0, {%hk0, %hk1}; mov.b32 %pk1, {%hk2, %hk3};
    add.u64 %addr, %pVVec, %off;  ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    cvt.rn.f16.f32 %hv0, %v0; cvt.rn.f16.f32 %hv1, %v1; cvt.rn.f16.f32 %hv2, %v2; cvt.rn.f16.f32 %hv3, %v3;
    mov.b32 %pv0, {%hv0, %hv1}; mov.b32 %pv1, {%hv2, %hv3};
    mul.wide.u32 %off, %i, 8;
    add.u64 %addr, %pkc, %off; st.global.v2.b32 [%addr], {%pk0, %pk1};
    add.u64 %addr, %pvc, %off; st.global.v2.b32 [%addr], {%pv0, %pv1};
    add.u32 %i, %i, 32; bra MSQKR_STKV;
MSQKR_STKL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSQKR_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off;  ld.shared.f32 %v0, [%addr]; cvt.rn.f16.f32 %hk, %v0;
    add.u64 %addr, %pVVec, %off;  ld.global.f32 %v1, [%addr]; cvt.rn.f16.f32 %hv, %v1;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %pkc, %off; st.global.b16 [%addr], %hk;
    add.u64 %addr, %pvc, %off; st.global.b16 [%addr], %hv;
    add.u32 %i, %i, 32; bra MSQKR_STKL;

MSQKR_EXIT:
    ret;
}
`)
}

// attn_decode_multiseq_f16: GQA-Grouped (up to 4 Q-heads/CTA), 8-Warp f16x2 FlashDecode + PagedKV + Canonical-Warp Tree!
// Grid: (nKV * ceil(gqa/4), B, 1), Block: (32, 8, 1) -> 17.9 KB SMEM.
func emitAttnDecodeMultiSeqF16(b *strings.Builder, targetSM int) {
	emitAttnDecodeMultiSeqF16Core(b, targetSM, "attn_decode_multiseq_f16", "MSAD", 8)
}

// attn_decode_multiseq_f16_w4: 4-Warp High-Occupancy GQA FlashDecode + PagedKV + Canonical-Warp Tree!
// Uses ONLY 9.47 KB SMEM (4-6 CTAs/SM on sm_75, 8-10 CTAs/SM on sm_89), ZERO idle warps during
// Q-loading and softmax merge, 2x faster 4-warp merge, and bit-exact Canonical-Warp Tree FlashDecoding!
// Grid: (nKV * ceil(gqa/4), B, 1), Block: (32, 4, 1).
func emitAttnDecodeMultiSeqF16W4(b *strings.Builder, targetSM int) {
	emitAttnDecodeMultiSeqF16Core(b, targetSM, "attn_decode_multiseq_f16_w4", "W4AD", 4)
}

func emitAttnDecodeMultiSeqF16Core(b *strings.Builder, targetSM int, name, pfx string, nWarps int) {
	kvLd := mkLdPrefix(targetSM)
	sRedPerHead := nWarps * 528
	sRedTotal := 4 * sRedPerHead
	warpMask := nWarps - 1
	minDir := ""
	if nWarps >= 8 {
		minDir = ".minnctapersm 3\n"
	} else if nWarps == 4 {
		minDir = ".minnctapersm 2\n"
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dQ,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_dAttnOut,
    .param .u64 p_dCtrl,
    .param .u64 p_blockTable,
    .param .u64 p_seqLens,
    .param .u64 p_treeMask,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_seqCap,
    .param .u32 p_maxBlks,
    .param .u32 p_groupK,
    .param .u32 p_sharedPrefix,
    .param .f32 p_attnScale
)
.maxntid 32, %d, 1
%s{
    // s_Q: 4 Q-heads x 128 f16 (1,024B) | s_red: 4 heads x %d warps x 528B = %dB
    .shared .align 16 .b32 s_Q[256];
    .shared .align 16 .b8  s_red[%d];
    .reg .pred %%p<4>, %%pD, %%pPaged, %%pTree, %%pInTree, %%pG1, %%pG2, %%pG3, %%pGT0, %%pGT1, %%pGT2, %%pGT3;
    .reg .b16 %%hd0, %%hd1, %%hk, %%hv;
    .reg .b32 %%hq01, %%hq23, %%hk01, %%hk23, %%hp01, %%hp23;
    .reg .u32 %%lane, %%wid, %%ctaX, %%bIdx, %%streamIdx, %%groupK, %%sharedPfx, %%nHeads, %%nKV, %%hd, %%seqCap, %%maxBlks, %%kvDim, %%qDim;
    .reg .u32 %%seqLen, %%treeBase, %%treeMask, %%prefixEnd, %%treeLen, %%kIdx, %%rank, %%gqa, %%gTiles, %%kvh, %%gTile, %%qh0, %%gCnt, %%gIdx, %%baseSlot, %%slot, %%blkIdx, %%physBlk, %%dIdx, %%t, %%i, %%u0, %%u1;
    .reg .u64 %%pdQ, %%pkc, %%pvc, %%pdAttn, %%pCtrl, %%pBlkTab, %%pSeqLens, %%pTreeMask, %%myBlkTab, %%sQBase, %%sRedBase, %%sAddr, %%kvRowStride, %%hOff, %%kOff, %%off, %%addr;
    .reg .f32 %%attnScale, %%q0, %%q1, %%q2, %%q3, %%k0, %%k1, %%k2, %%k3, %%v0, %%v1, %%tmp;
    .reg .f32 %%m0, %%m1, %%m2, %%m3, %%l0, %%l1, %%l2, %%l3, %%dot0, %%dot1, %%dot2, %%dot3, %%mNew;
    .reg .f32 %%eO0, %%eN0, %%eN1, %%eN2, %%eN3;
    .reg .f32 %%o0_0, %%o0_1, %%o0_2, %%o0_3, %%o1_0, %%o1_1, %%o1_2, %%o1_3;
    .reg .f32 %%o2_0, %%o2_1, %%o2_2, %%o2_3, %%o3_0, %%o3_1, %%o3_2, %%o3_3;

    ld.param.u64 %%pdQ, [p_dQ]; ld.param.u64 %%pkc, [p_kCache]; ld.param.u64 %%pvc, [p_vCache];
    ld.param.u64 %%pdAttn, [p_dAttnOut]; ld.param.u64 %%pCtrl, [p_dCtrl];
    ld.param.u64 %%pBlkTab, [p_blockTable]; ld.param.u64 %%pSeqLens, [p_seqLens]; ld.param.u64 %%pTreeMask, [p_treeMask];
    ld.param.u32 %%nHeads, [p_nHeads]; ld.param.u32 %%nKV, [p_nKV];
    ld.param.u32 %%hd, [p_hd]; ld.param.u32 %%seqCap, [p_seqCap]; ld.param.u32 %%maxBlks, [p_maxBlks]; ld.param.u32 %%groupK, [p_groupK];
    ld.param.u32 %%sharedPfx, [p_sharedPrefix];
    ld.param.f32 %%attnScale, [p_attnScale];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    // Keep ctaid.x = kvh tile, ctaid.y = bIdx so all KV heads of stream b hit the same DRAM row!
    mov.u32 %%ctaX, %%ctaid.x; mov.u32 %%bIdx, %%ctaid.y;
    mov.u32 %%streamIdx, %%bIdx;
    setp.gt.u32 %%p0, %%groupK, 1;
    @%%p0 div.u32 %%streamIdx, %%bIdx, %%groupK;

    div.u32 %%gqa, %%nHeads, %%nKV;
    add.u32 %%u0, %%gqa, 3; shr.u32 %%gTiles, %%u0, 2;
    div.u32 %%kvh, %%ctaX, %%gTiles;
    rem.u32 %%gTile, %%ctaX, %%gTiles;
    shl.b32 %%u0, %%gTile, 2;
    mad.lo.u32 %%qh0, %%kvh, %%gqa, %%u0;
    sub.u32 %%u1, %%gqa, %%u0;
    min.u32 %%gCnt, %%u1, 4;
    setp.gt.u32 %%pG1, %%gCnt, 1;
    setp.gt.u32 %%pG2, %%gCnt, 2;
    setp.gt.u32 %%pG3, %%gCnt, 3;

    setp.ne.u64 %%p0, %%pSeqLens, 0;
    @!%%p0 ld.global.u32 %%seqLen, [%%pCtrl + 8];
    @%%p0 mul.wide.u32 %%off, %%bIdx, 4; @%%p0 add.u64 %%addr, %%pSeqLens, %%off; @%%p0 ld.global.u32 %%seqLen, [%%addr];
    setp.ne.u64 %%pPaged, %%pBlkTab, 0;
    @!%%pPaged min.u32 %%seqLen, %%seqLen, %%seqCap;
    mul.wide.u32 %%off, %%streamIdx, %%maxBlks; shl.b64 %%off, %%off, 2; add.u64 %%myBlkTab, %%pBlkTab, %%off;

    mul.lo.u32 %%baseSlot, %%streamIdx, %%seqCap;
    mul.lo.u32 %%qDim, %%nHeads, %%hd;
    mul.lo.u32 %%kvDim, %%nKV, %%hd;
    mul.wide.u32 %%kvRowStride, %%kvDim, 2;

    shl.b32 %%dIdx, %%lane, 2;
    setp.lt.u32 %%pD, %%dIdx, %%hd;

    // Warps 0..gCnt-1 load their Q head and pack as f16x2 into s_Q[g][lane] (256B/head, bank-conflict-free!)
    mov.u64 %%sQBase, s_Q;
    setp.lt.and.u32 %%p0, %%wid, %%gCnt, %%pD;
    @!%%p0 bra %s_QSYNC;
    add.u32 %%u1, %%qh0, %%wid;
    mad.lo.u32 %%u0, %%bIdx, %%qDim, 0;
    mad.lo.u32 %%u0, %%u1, %%hd, %%u0;
    add.u32 %%u0, %%u0, %%dIdx;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pdQ, %%off;
    ld.global.nc.v4.f32 {%%q0, %%q1, %%q2, %%q3}, [%%addr];
    cvt.rn.f16.f32 %%hd0, %%q0; cvt.rn.f16.f32 %%hd1, %%q1; mov.b32 %%hq01, {%%hd0, %%hd1};
    cvt.rn.f16.f32 %%hk,  %%q2; cvt.rn.f16.f32 %%hv,  %%q3; mov.b32 %%hq23, {%%hk,  %%hv};
    mul.wide.u32 %%off, %%wid, 256; add.u64 %%addr, %%sQBase, %%off;
    mul.wide.u32 %%off, %%lane, 8; add.u64 %%addr, %%addr, %%off;
    st.shared.v2.b32 [%%addr], {%%hq01, %%hq23};
%s_QSYNC:
    bar.sync 0;

    // Precompute lane's s_Q read address & KV head+dim offset
    mul.wide.u32 %%off, %%lane, 8; add.u64 %%sQBase, %%sQBase, %%off;
    mul.wide.u32 %%hOff, %%kvh, %%hd; shl.b64 %%hOff, %%hOff, 1;
    mul.wide.u32 %%kOff, %%dIdx, 2; add.u64 %%hOff, %%hOff, %%kOff;

    mov.f32 %%m0, 0fFF7FFFFF; mov.f32 %%l0, 0f00000000;
    mov.f32 %%m1, 0fFF7FFFFF; mov.f32 %%l1, 0f00000000;
    mov.f32 %%m2, 0fFF7FFFFF; mov.f32 %%l2, 0f00000000;
    mov.f32 %%m3, 0fFF7FFFFF; mov.f32 %%l3, 0f00000000;
    mov.f32 %%o0_0, 0f00000000; mov.f32 %%o0_1, 0f00000000; mov.f32 %%o0_2, 0f00000000; mov.f32 %%o0_3, 0f00000000;
    mov.f32 %%o1_0, 0f00000000; mov.f32 %%o1_1, 0f00000000; mov.f32 %%o1_2, 0f00000000; mov.f32 %%o1_3, 0f00000000;
    mov.f32 %%o2_0, 0f00000000; mov.f32 %%o2_1, 0f00000000; mov.f32 %%o2_2, 0f00000000; mov.f32 %%o2_3, 0f00000000;
    mov.f32 %%o3_0, 0f00000000; mov.f32 %%o3_1, 0f00000000; mov.f32 %%o3_2, 0f00000000; mov.f32 %%o3_3, 0f00000000;

    setp.ne.u64 %%pTree, %%pTreeMask, 0;
    mov.u32 %%treeBase, 0; mov.u32 %%treeMask, 0;
    @%%pTree ld.global.u32 %%treeBase, [%%pCtrl + 12];
    @%%pTree mul.wide.u32 %%off, %%bIdx, 4; @%%pTree add.u64 %%addr, %%pTreeMask, %%off; @%%pTree ld.global.nc.u32 %%treeMask, [%%addr];

    // Canonical-Warp Tree FlashDecoding:
    //   Phase 1 (0..prefixEnd-1): ZERO tree-mask branching; warp (t & %d) processes token t.
    //   Phase 2 (treeBase..seqLen-1): active ancestor of logical rank r is assigned to warp ((treeBase + r) & %d),
    //   matching sequential decode warp assignment & accumulation order BIT-FOR-BIT across EVERY branch!
    mov.u32 %%prefixEnd, %%seqLen;
    @%%pTree min.u32 %%prefixEnd, %%seqLen, %%treeBase;
    mov.u32 %%treeLen, 0;
    setp.gt.and.u32 %%p0, %%seqLen, %%treeBase, %%pTree;
    @%%p0 sub.u32 %%treeLen, %%seqLen, %%treeBase;

    mul.f32 %%attnScale, %%attnScale, 0f3FB8AA3B; // pre-scale by log2(e) for 1-ex2 online softmax!
    setp.eq.u32 %%pInTree, %%wid, 999;
    mov.u32 %%t, %%wid;
%s_L:
    setp.ge.u32 %%p0, %%t, %%prefixEnd; @%%p0 bra %s_TINIT;
    bra %s_BODY;

%s_TINIT:
    @!%%pTree bra %s_M;
    setp.eq.u32 %%p0, %%treeLen, 0; @%%p0 bra %s_M;
    setp.ne.u32 %%pInTree, %%treeLen, 0;
    mov.u32 %%kIdx, 0;
    mov.u32 %%rank, 0;
%s_TL:
    setp.ge.u32 %%p0, %%kIdx, %%treeLen; @%%p0 bra %s_M;
    shr.u32 %%u0, %%treeMask, %%kIdx;
    and.b32 %%u0, %%u0, 1;
    setp.eq.u32 %%p0, %%u0, 0; @%%p0 bra %s_TNEXT;
    add.u32 %%u1, %%treeBase, %%rank;
    add.u32 %%rank, %%rank, 1;
    and.b32 %%u1, %%u1, %d;
    setp.ne.u32 %%p0, %%u1, %%wid; @%%p0 bra %s_TNEXT;
    add.u32 %%t, %%treeBase, %%kIdx;
    bra %s_BODY;
%s_TNEXT:
    add.u32 %%kIdx, %%kIdx, 1;
    bra %s_TL;

%s_BODY:
    @!%%pPaged bra %s_CONTIG;
    shr.u32 %%blkIdx, %%t, 4;
    mul.wide.u32 %%off, %%blkIdx, 4; add.u64 %%addr, %%myBlkTab, %%off; ld.global.nc.u32 %%physBlk, [%%addr];
    shl.b32 %%u0, %%physBlk, 4; and.b32 %%u1, %%t, 15; or.b32 %%slot, %%u0, %%u1;
    bra %s_GOT_SLOT;
%s_CONTIG:
    setp.lt.u32 %%p0, %%t, %%sharedPfx;
    add.u32 %%slot, %%baseSlot, %%t;
    @%%p0 mov.u32 %%slot, %%t;
%s_GOT_SLOT:
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;

    // 1. Load K[slot] ONCE (read-only + L2::256B on sm_80+) AND issue V[slot] load EARLY to overlap with f16x2 dots + softmax!
    mov.b32 %%hk01, 0; mov.b32 %%hk23, 0;
    mov.b32 %%hp01, 0; mov.b32 %%hp23, 0;
    @%%pD add.u64 %%addr, %%pkc, %%off; @%%pD %s.v2.b32 {%%hk01, %%hk23}, [%%addr];
    @%%pD add.u64 %%addr, %%pvc, %%off; @%%pD %s.v2.b32 {%%hp01, %%hp23}, [%%addr];

    // 2. Score all gCnt <= 4 Q-heads against the SAME K[slot] in native f16x2 + 1-ex2 log2-space softmax!
`, name, nWarps, minDir, nWarps, sRedTotal, sRedTotal, pfx, pfx, warpMask, warpMask, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, warpMask, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, kvLd, kvLd)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra %s_VACC;\n", g, pfx)
		}
		qOff := g * 256
		fmt.Fprintf(b, `    mov.f32 %%dot%d, 0f00000000;
    @!%%pD bra %s_R%d;
    ld.shared.v2.b32 {%%hq01, %%hq23}, [%%sQBase + %d];
    mul.f16x2 %%hq01, %%hq01, %%hk01;
    fma.rn.f16x2 %%hq01, %%hq23, %%hk23, %%hq01;
    mov.b32 {%%hd0, %%hd1}, %%hq01;
    cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    add.f32 %%dot%d, %%k0, %%k1;
%s_R%d:
`, g, pfx, g, qOff, g, pfx, g)
		warpReduceSumF32(b, fmt.Sprintf("%%dot%d", g), "%tmp")
		fmt.Fprintf(b, `    mul.f32 %%dot%d, %%dot%d, %%attnScale;
    setp.gt.f32 %%pGT%d, %%dot%d, %%m%d;
    @%%pGT%d sub.f32 %%tmp, %%m%d, %%dot%d;
    @!%%pGT%d sub.f32 %%tmp, %%dot%d, %%m%d;
    ex2.approx.f32 %%eN%d, %%tmp;
    @%%pGT%d mov.f32 %%m%d, %%dot%d;
    @%%pGT%d fma.rn.f32 %%l%d, %%l%d, %%eN%d, 0f3F800000;
    @!%%pGT%d add.f32 %%l%d, %%l%d, %%eN%d;
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	fmt.Fprintf(b, `%s_VACC:
    // 3. Unpack V[slot] ONCE and accumulate into all gCnt <= 4 heads with ZERO mul.f32 (warp-uniform branch)!
    @!%%pD bra %s_N;
    mov.b32 {%%hd0, %%hd1}, %%hp01; cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    mov.b32 {%%hk,  %%hv},  %%hp23; cvt.f32.f16 %%k2, %%hk;  cvt.f32.f16 %%k3, %%hv;
`, pfx, pfx)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra %s_N;\n", g, pfx)
		}
		fmt.Fprintf(b, `    @%%pGT%d bra %s_VGT%d;
    fma.rn.f32 %%o%d_0, %%eN%d, %%k0, %%o%d_0;
    fma.rn.f32 %%o%d_1, %%eN%d, %%k1, %%o%d_1;
    fma.rn.f32 %%o%d_2, %%eN%d, %%k2, %%o%d_2;
    fma.rn.f32 %%o%d_3, %%eN%d, %%k3, %%o%d_3;
    bra %s_VD%d;
%s_VGT%d:
    fma.rn.f32 %%o%d_0, %%o%d_0, %%eN%d, %%k0;
    fma.rn.f32 %%o%d_1, %%o%d_1, %%eN%d, %%k1;
    fma.rn.f32 %%o%d_2, %%o%d_2, %%eN%d, %%k2;
    fma.rn.f32 %%o%d_3, %%o%d_3, %%eN%d, %%k3;
%s_VD%d:
`, g, pfx, g,
			g, g, g, g, g, g, g, g, g, g, g, g,
			pfx, g,
			pfx, g,
			g, g, g, g, g, g, g, g, g, g, g, g,
			pfx, g)
	}
	fmt.Fprintf(b, `%s_N:
    @%%pInTree add.u32 %%kIdx, %%kIdx, 1;
    @%%pInTree bra %s_TL;
    add.u32 %%t, %%t, %d; bra %s_L;

%s_M:
    // Single-barrier parallel 4-warp merge: convert log2 maxes back to ln-space once, dump all gCnt heads -> 1 bar.sync!
    mov.u64 %%sRedBase, s_red;
    mul.wide.u32 %%off, %%wid, 528; add.u64 %%sAddr, %%sRedBase, %%off;
    setp.eq.u32 %%p0, %%lane, 0;
`, pfx, pfx, nWarps, pfx, pfx)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra %s_MSYNC;\n", g, pfx)
		}
		gOff := g * sRedPerHead
		fmt.Fprintf(b, `    setp.gt.f32 %%p1, %%l%d, 0f00000000;
    @%%p1 mul.f32 %%m%d, %%m%d, 0f3F317218;
    @%%p0 st.shared.f32 [%%sAddr + %d], %%m%d;
    @%%p0 st.shared.f32 [%%sAddr + %d], %%l%d;
    @%%pD mul.wide.u32 %%off, %%dIdx, 4; @%%pD add.u64 %%addr, %%sAddr, %d; @%%pD add.u64 %%addr, %%addr, %%off;
    @%%pD st.shared.v4.f32 [%%addr], {%%o%d_0, %%o%d_1, %%o%d_2, %%o%d_3};
`, g, g, g, gOff, g, gOff+4, g, gOff+16, g, g, g, g)
	}
	fmt.Fprintf(b, `%s_MSYNC:
    bar.sync 0;

    // Warp wid (0..gCnt-1) merges head qh0 + wid across all %d warps IN PARALLEL!
    setp.ge.u32 %%p0, %%wid, %%gCnt; @%%p0 bra %s_EXIT;
    mul.wide.u32 %%off, %%wid, %d; add.u64 %%sRedBase, %%sRedBase, %%off;
    mov.f32 %%m0, 0fFF7FFFFF; mov.f32 %%l0, 0f00000000;
    mov.f32 %%q0, 0f00000000; mov.f32 %%q1, 0f00000000; mov.f32 %%q2, 0f00000000; mov.f32 %%q3, 0f00000000;
    mov.u32 %%i, 0;
%s_ML:
    setp.ge.u32 %%p0, %%i, %d; @%%p0 bra %s_MWR;
    mul.wide.u32 %%off, %%i, 528; add.u64 %%sAddr, %%sRedBase, %%off;
    ld.shared.f32 %%v0, [%%sAddr]; ld.shared.f32 %%v1, [%%sAddr + 4];
    setp.le.f32 %%p1, %%v1, 0f00000000; @%%p1 bra %s_MN;
    max.f32 %%mNew, %%m0, %%v0;
    sub.f32 %%tmp, %%m0, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eO0, %%tmp;
    sub.f32 %%tmp, %%v0, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eN0, %%tmp;
    mul.f32 %%tmp, %%v1, %%eN0; fma.rn.f32 %%l0, %%l0, %%eO0, %%tmp;
    mov.f32 %%m0, %%mNew;
    @%%pD mul.wide.u32 %%off, %%dIdx, 4; @%%pD add.u64 %%addr, %%sAddr, 16; @%%pD add.u64 %%addr, %%addr, %%off;
    @%%pD ld.shared.v4.f32 {%%k0, %%k1, %%k2, %%k3}, [%%addr];
    @%%pD mul.f32 %%q0, %%q0, %%eO0; @%%pD fma.rn.f32 %%q0, %%eN0, %%k0, %%q0;
    @%%pD mul.f32 %%q1, %%q1, %%eO0; @%%pD fma.rn.f32 %%q1, %%eN0, %%k1, %%q1;
    @%%pD mul.f32 %%q2, %%q2, %%eO0; @%%pD fma.rn.f32 %%q2, %%eN0, %%k2, %%q2;
    @%%pD mul.f32 %%q3, %%q3, %%eO0; @%%pD fma.rn.f32 %%q3, %%eN0, %%k3, %%q3;
%s_MN:
    add.u32 %%i, %%i, 1; bra %s_ML;
%s_MWR:
    rcp.approx.f32 %%tmp, %%l0;
    mul.f32 %%q0, %%q0, %%tmp; mul.f32 %%q1, %%q1, %%tmp; mul.f32 %%q2, %%q2, %%tmp; mul.f32 %%q3, %%q3, %%tmp;
    add.u32 %%gIdx, %%qh0, %%wid;
    mad.lo.u32 %%u0, %%bIdx, %%qDim, 0;
    mad.lo.u32 %%u0, %%gIdx, %%hd, %%u0;
    add.u32 %%u0, %%u0, %%dIdx;
    @%%pD mul.wide.u32 %%off, %%u0, 4; @%%pD add.u64 %%addr, %%pdAttn, %%off;
    @%%pD st.global.v4.f32 [%%addr], {%%q0, %%q1, %%q2, %%q3};
%s_EXIT:
    ret;
}
`, pfx, nWarps, pfx, sRedPerHead, pfx, nWarps, pfx, pfx, pfx, pfx, pfx, pfx)
}

// attn_decode_f16_gqa_splitk: GQA-Grouped (up to 4 Q-heads/CTA) + Split-K FlashDecoding!
// Reads every F16 K & V token ONCE for all gqa<=4 Q-heads (4x less KV DRAM/L2 traffic than MHA Split-K!)
// while saturating all SMs via Split-K, native f16x2 Q*K dot, early V load, 1-ex2 zero-mul online softmax,
// and zero-rem contiguous fast path. Outputs directly to dAttnPart for attn_splitk_reduce!
// Grid: (nKV * ceil(gqa/4), nSplits, 1), Block: (32, 4, 1) -> 9.4 KB SMEM (4-6 CTAs/SM!)
func emitAttnDecodeF16GQASplitK(b *strings.Builder, targetSM int) {
	kvLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry attn_decode_f16_gqa_splitk(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_part,
    .param .u64 p_seqLenPtr,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxSeq,
    .param .u32 p_win,
    .param .u32 p_nSplits,
    .param .f32 p_scale
) {
    // s_Q: 4 Q-heads x 128 f16 (1,024B) | s_red: 4 heads x 4 warps x 528B = 8,448B -> 9.47 KB total!
    .shared .align 16 .b32 s_Q[256];
    .shared .align 16 .b8  s_red[8448];
    .reg .pred %p<4>, %pD, %pNoWrap, %pG1, %pG2, %pG3, %pGT0, %pGT1, %pGT2, %pGT3;
    .reg .b16 %hd0, %hd1, %hk, %hv;
    .reg .b32 %hq01, %hq23, %hk01, %hk23, %hp01, %hp23;
    .reg .u32 %lane, %wid, %ctaX, %sp, %nSplits, %nQ, %nKV, %hd, %maxSeq, %win, %kvDim;
    .reg .u32 %seqLen, %kvStart, %tot, %perS, %tStart, %tEnd, %gqa, %gTiles, %kvh, %gTile, %qh0, %gCnt, %gIdx, %slot, %dIdx, %t, %i, %u0, %u1;
    .reg .u64 %pq, %pkc, %pvc, %pPart, %pSeq, %sQBase, %sRedBase, %sAddr, %kvRowStride, %hOff, %off, %addr;
    .reg .f32 %scale, %q0, %q1, %q2, %q3, %k0, %k1, %k2, %k3, %v0, %v1, %tmp;
    .reg .f32 %m0, %m1, %m2, %m3, %l0, %l1, %l2, %l3, %dot0, %dot1, %dot2, %dot3, %mNew;
    .reg .f32 %eO0, %eN0, %eN1, %eN2, %eN3;
    .reg .f32 %o0_0, %o0_1, %o0_2, %o0_3, %o1_0, %o1_1, %o1_2, %o1_3;
    .reg .f32 %o2_0, %o2_1, %o2_2, %o2_3, %o3_0, %o3_1, %o3_2, %o3_3;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
    ld.param.u64 %pPart, [p_part]; ld.param.u64 %pSeq, [p_seqLenPtr];
    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV]; ld.param.u32 %hd, [p_hd];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win]; ld.param.u32 %nSplits, [p_nSplits];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %ctaX, %ctaid.x; mov.u32 %sp, %ctaid.y;

    div.u32 %gqa, %nQ, %nKV;
    add.u32 %u0, %gqa, 3; shr.u32 %gTiles, %u0, 2;
    div.u32 %kvh, %ctaX, %gTiles;
    rem.u32 %gTile, %ctaX, %gTiles;
    shl.b32 %u0, %gTile, 2;
    mad.lo.u32 %qh0, %kvh, %gqa, %u0;
    sub.u32 %u1, %gqa, %u0;
    min.u32 %gCnt, %u1, 4;
    setp.gt.u32 %pG1, %gCnt, 1;
    setp.gt.u32 %pG2, %gCnt, 2;
    setp.gt.u32 %pG3, %gCnt, 3;

    ld.global.u32 %seqLen, [%pSeq];
    mov.u32 %kvStart, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p0, %seqLen, %win, %p0;
    @%p0 sub.u32 %kvStart, %seqLen, %win;
    sub.u32 %tot, %seqLen, %kvStart;
    add.u32 %u0, %tot, %nSplits; sub.u32 %u0, %u0, 1; div.u32 %perS, %u0, %nSplits;
    mad.lo.u32 %tStart, %sp, %perS, %kvStart;
    add.u32 %tEnd, %tStart, %perS; min.u32 %tEnd, %tEnd, %seqLen;
    setp.le.u32 %pNoWrap, %seqLen, %maxSeq;

    mul.lo.u32 %kvDim, %nKV, %hd;
    mul.wide.u32 %kvRowStride, %kvDim, 2;
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %pD, %dIdx, %hd;

    // Warps 0..gCnt-1 load their Q head and pack as f16x2 into s_Q[g][lane]
    mov.u64 %sQBase, s_Q;
    setp.lt.and.u32 %p0, %wid, %gCnt, %pD;
    @!%p0 bra GQASK_QSYNC;
    add.u32 %u1, %qh0, %wid;
    mad.lo.u32 %u0, %u1, %hd, %dIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pq, %off;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    cvt.rn.f16.f32 %hd0, %q0; cvt.rn.f16.f32 %hd1, %q1; mov.b32 %hq01, {%hd0, %hd1};
    cvt.rn.f16.f32 %hk,  %q2; cvt.rn.f16.f32 %hv,  %q3; mov.b32 %hq23, {%hk,  %hv};
    mul.wide.u32 %off, %wid, 256; add.u64 %addr, %sQBase, %off;
    mul.wide.u32 %off, %lane, 8; add.u64 %addr, %addr, %off;
    st.shared.v2.b32 [%addr], {%hq01, %hq23};
GQASK_QSYNC:
    bar.sync 0;

    mul.wide.u32 %off, %lane, 8; add.u64 %sQBase, %sQBase, %off;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    mul.wide.u32 %off, %dIdx, 2; add.u64 %hOff, %hOff, %off;

    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %m1, 0fFF7FFFFF; mov.f32 %l1, 0f00000000;
    mov.f32 %m2, 0fFF7FFFFF; mov.f32 %l2, 0f00000000;
    mov.f32 %m3, 0fFF7FFFFF; mov.f32 %l3, 0f00000000;
    mov.f32 %o0_0, 0f00000000; mov.f32 %o0_1, 0f00000000; mov.f32 %o0_2, 0f00000000; mov.f32 %o0_3, 0f00000000;
    mov.f32 %o1_0, 0f00000000; mov.f32 %o1_1, 0f00000000; mov.f32 %o1_2, 0f00000000; mov.f32 %o1_3, 0f00000000;
    mov.f32 %o2_0, 0f00000000; mov.f32 %o2_1, 0f00000000; mov.f32 %o2_2, 0f00000000; mov.f32 %o2_3, 0f00000000;
    mov.f32 %o3_0, 0f00000000; mov.f32 %o3_1, 0f00000000; mov.f32 %o3_2, 0f00000000; mov.f32 %o3_3, 0f00000000;

    mul.f32 %scale, %scale, 0f3FB8AA3B; // pre-scale by log2(e) for 1-ex2 online softmax!
    add.u32 %t, %tStart, %wid;
GQASK_L:
    setp.ge.u32 %p0, %t, %tEnd; @%p0 bra GQASK_M;
    mov.u32 %slot, %t;
    @!%pNoWrap rem.u32 %slot, %t, %maxSeq;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;

    mov.b32 %hk01, 0; mov.b32 %hk23, 0;
    mov.b32 %hp01, 0; mov.b32 %hp23, 0;
    @%pD add.u64 %addr, %pkc, %off; @%pD ` + kvLd + `.v2.b32 {%hk01, %hk23}, [%addr];
    @%pD add.u64 %addr, %pvc, %off; @%pD ` + kvLd + `.v2.b32 {%hp01, %hp23}, [%addr];
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra GQASK_VACC;\n", g)
		}
		qOff := g * 256
		fmt.Fprintf(b, `    mov.f32 %%dot%d, 0f00000000;
    @!%%pD bra GQASK_R%d;
    ld.shared.v2.b32 {%%hq01, %%hq23}, [%%sQBase + %d];
    mul.f16x2 %%hq01, %%hq01, %%hk01;
    fma.rn.f16x2 %%hq01, %%hq23, %%hk23, %%hq01;
    mov.b32 {%%hd0, %%hd1}, %%hq01;
    cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    add.f32 %%dot%d, %%k0, %%k1;
GQASK_R%d:
`, g, g, qOff, g, g)
		warpReduceSumF32(b, fmt.Sprintf("%%dot%d", g), "%tmp")
		fmt.Fprintf(b, `    mul.f32 %%dot%d, %%dot%d, %%scale;
    setp.gt.f32 %%pGT%d, %%dot%d, %%m%d;
    @%%pGT%d sub.f32 %%tmp, %%m%d, %%dot%d;
    @!%%pGT%d sub.f32 %%tmp, %%dot%d, %%m%d;
    ex2.approx.f32 %%eN%d, %%tmp;
    @%%pGT%d mov.f32 %%m%d, %%dot%d;
    @%%pGT%d fma.rn.f32 %%l%d, %%l%d, %%eN%d, 0f3F800000;
    @!%%pGT%d add.f32 %%l%d, %%l%d, %%eN%d;
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString(`GQASK_VACC:
    @!%pD bra GQASK_N;
    mov.b32 {%hd0, %hd1}, %hp01; cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1;
    mov.b32 {%hk,  %hv},  %hp23; cvt.f32.f16 %k2, %hk;  cvt.f32.f16 %k3, %hv;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra GQASK_N;\n", g)
		}
		fmt.Fprintf(b, `    @%%pGT%d bra GQASK_VGT%d;
    fma.rn.f32 %%o%d_0, %%eN%d, %%k0, %%o%d_0;
    fma.rn.f32 %%o%d_1, %%eN%d, %%k1, %%o%d_1;
    fma.rn.f32 %%o%d_2, %%eN%d, %%k2, %%o%d_2;
    fma.rn.f32 %%o%d_3, %%eN%d, %%k3, %%o%d_3;
    bra GQASK_VD%d;
GQASK_VGT%d:
    fma.rn.f32 %%o%d_0, %%o%d_0, %%eN%d, %%k0;
    fma.rn.f32 %%o%d_1, %%o%d_1, %%eN%d, %%k1;
    fma.rn.f32 %%o%d_2, %%o%d_2, %%eN%d, %%k2;
    fma.rn.f32 %%o%d_3, %%o%d_3, %%eN%d, %%k3;
GQASK_VD%d:
`, g, g,
			g, g, g, g, g, g, g, g, g, g, g, g, g,
			g,
			g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString(`GQASK_N:
    add.u32 %t, %t, 4; bra GQASK_L;

GQASK_M:
    // 1-barrier parallel 4-warp merge: 4 heads x 4 warps x 528B = 8,448B SMEM!
    mov.u64 %sRedBase, s_red;
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %lane, 0;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra GQASK_MSYNC;\n", g)
		}
		gOff := g * 2112
		fmt.Fprintf(b, `    setp.gt.f32 %%p1, %%l%d, 0f00000000;
    @%%p1 mul.f32 %%m%d, %%m%d, 0f3F317218;
    @%%p0 st.shared.f32 [%%sAddr + %d], %%m%d;
    @%%p0 st.shared.f32 [%%sAddr + %d], %%l%d;
    @%%pD mul.wide.u32 %%off, %%dIdx, 4; @%%pD add.u64 %%addr, %%sAddr, %d; @%%pD add.u64 %%addr, %%addr, %%off;
    @%%pD st.shared.v4.f32 [%%addr], {%%o%d_0, %%o%d_1, %%o%d_2, %%o%d_3};
`, g, g, g, gOff, g, gOff+4, g, gOff+16, g, g, g, g)
	}
	b.WriteString(`GQASK_MSYNC:
    bar.sync 0;

    // Warp wid (0..gCnt-1) merges head qh0+wid across 4 warps IN PARALLEL and writes directly to dAttnPart!
    setp.ge.u32 %p0, %wid, %gCnt; @%p0 bra GQASK_EXIT;
    mul.wide.u32 %off, %wid, 2112; add.u64 %sRedBase, %sRedBase, %off;
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.u32 %i, 0;
GQASK_ML:
    setp.ge.u32 %p0, %i, 4; @%p0 bra GQASK_MWR;
    mul.wide.u32 %off, %i, 528; add.u64 %sAddr, %sRedBase, %off;
    ld.shared.f32 %v0, [%sAddr]; ld.shared.f32 %v1, [%sAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra GQASK_MN;
    max.f32 %mNew, %m0, %v0;
    sub.f32 %tmp, %m0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eO0, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eN0, %tmp;
    mul.f32 %tmp, %v1, %eN0; fma.rn.f32 %l0, %l0, %eO0, %tmp;
    mov.f32 %m0, %mNew;
    @%pD mul.wide.u32 %off, %dIdx, 4; @%pD add.u64 %addr, %sAddr, 16; @%pD add.u64 %addr, %addr, %off;
    @%pD ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    @%pD mul.f32 %q0, %q0, %eO0; @%pD fma.rn.f32 %q0, %eN0, %k0, %q0;
    @%pD mul.f32 %q1, %q1, %eO0; @%pD fma.rn.f32 %q1, %eN0, %k1, %q1;
    @%pD mul.f32 %q2, %q2, %eO0; @%pD fma.rn.f32 %q2, %eN0, %k2, %q2;
    @%pD mul.f32 %q3, %q3, %eO0; @%pD fma.rn.f32 %q3, %eN0, %k3, %q3;
GQASK_MN:
    add.u32 %i, %i, 1; bra GQASK_ML;
GQASK_MWR:
    // Store partial state [m, l, o[0..hd-1]] to dAttnPart[((qh0+wid)*nSplits + sp) * (hd+2)]
    add.u32 %gIdx, %qh0, %wid;
    mad.lo.u32 %u0, %gIdx, %nSplits, %sp;
    add.u32 %u1, %hd, 2;
    mul.wide.u32 %off, %u0, %u1; shl.b64 %off, %off, 2;
    add.u64 %pPart, %pPart, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.f32 [%pPart], %m0;
    @%p0 st.global.f32 [%pPart + 4], %l0;
    @%pD mul.wide.u32 %off, %dIdx, 4; @%pD add.u64 %addr, %pPart, %off;
    @%pD st.global.v2.f32 [%addr + 8], {%q0, %q1};
    @%pD st.global.v2.f32 [%addr + 16], {%q2, %q3};
GQASK_EXIT:
    ret;
}
`)
}

// fused_qknorm_rope_kvstore_multiseq_turbo4: Single-launch QK-Norm + RoPE + TurboQuant-4 KV Store
// for B concurrent independent decode streams (2.85x smaller KV VRAM than F16!).
// Supports both contiguous [b*seqCap + pos%seqCap] and 16-token PagedKV block tables!
// Grid: (ceil((nHeads+nKV)/4), B, 1), Block: (32, 4, 1)
func emitFusedQKNormRoPEKVMultiSeqTurbo4(b *strings.Builder) {
	b.WriteString(`
.visible .entry fused_qknorm_rope_kvstore_multiseq_turbo4(
    .param .u64 p_dQ,
    .param .u64 p_dK,
    .param .u64 p_dV,
    .param .u64 p_qNorm,
    .param .u64 p_kNorm,
    .param .u64 p_ropeCos,
    .param .u64 p_ropeSin,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_dCtrl,
    .param .u64 p_blockTable,
    .param .u64 p_posArr,
    .param .u64 p_slotArr,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_rotDim,
    .param .u32 p_seqCap,
    .param .u32 p_maxBlks,
    .param .u32 p_groupK,
    .param .u32 p_neox,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 s_buf[512];
    .reg .pred %p<5>, %pIsK;
    .reg .u32 %lane, %wid, %hIdx, %bIdx, %streamIdx, %groupK, %nHeads, %nKV, %totH, %hd, %rotDim, %seqCap, %maxBlks, %neox;
    .reg .u32 %pos, %slot, %blkIdx, %physBlk, %halfR, %qDim, %kvDim, %kvh, %nBlk, %blk, %i, %rIdx, %u0, %u1, %qIdx, %pack;
    .reg .u64 %pdQ, %pdK, %pdV, %pNorm, %pCos, %pSin, %pkc, %pvc, %pCtrl, %pBlkTab, %pPosArr, %sBase, %pVec, %pVVec, %cosP, %sinP, %tBase, %dstK, %dstV, %off, %addr;
    .reg .f32 %eps, %ss, %invRms, %v, %wv, %v0, %v1, %cVal, %sVal, %e, %tmp, %other, %sigma, %invSig, %z, %thr;

    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pdK, [p_dK]; ld.param.u64 %pdV, [p_dV];
    ld.param.u64 %pCos, [p_ropeCos]; ld.param.u64 %pSin, [p_ropeSin];
    ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u64 %pCtrl, [p_dCtrl]; ld.param.u64 %pBlkTab, [p_blockTable]; ld.param.u64 %pPosArr, [p_posArr];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rotDim, [p_rotDim];
    ld.param.u32 %seqCap, [p_seqCap]; ld.param.u32 %maxBlks, [p_maxBlks]; ld.param.u32 %groupK, [p_groupK]; ld.param.u32 %neox, [p_neox];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %hIdx, %u0, 2; add.u32 %hIdx, %hIdx, %wid;
    add.u32 %totH, %nHeads, %nKV;
    setp.ge.u32 %p0, %hIdx, %totH; @%p0 bra MSQKT_EXIT;

    mov.u32 %bIdx, %ctaid.y;
    mov.u32 %streamIdx, %bIdx;
    setp.gt.u32 %p0, %groupK, 1;
    @%p0 div.u32 %streamIdx, %bIdx, %groupK;
    setp.ne.u64 %p0, %pPosArr, 0;
    @!%p0 ld.global.u32 %pos, [%pCtrl + 4];
    @%p0 mul.wide.u32 %off, %bIdx, 4; @%p0 add.u64 %addr, %pPosArr, %off; @%p0 ld.global.u32 %pos, [%addr];

    setp.ne.u64 %p0, %pBlkTab, 0;
    @%p0 bra MSQKT_PAGED;
    rem.u32 %u0, %pos, %seqCap;
    mad.lo.u32 %slot, %streamIdx, %seqCap, %u0;
    bra MSQKT_SLOT_OK;
MSQKT_PAGED:
    shr.u32 %blkIdx, %pos, 4;
    mad.lo.u32 %u0, %streamIdx, %maxBlks, %blkIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pBlkTab, %off;
    ld.global.nc.u32 %physBlk, [%addr];
    shl.b32 %u0, %physBlk, 4; and.b32 %u1, %pos, 15; or.b32 %slot, %u0, %u1;
MSQKT_SLOT_OK:

    shr.u32 %halfR, %rotDim, 1;
    mul.wide.u32 %off, %pos, %halfR; shl.b64 %off, %off, 2;
    add.u64 %cosP, %pCos, %off; add.u64 %sinP, %pSin, %off;

    mov.u64 %sBase, s_buf; mul.wide.u32 %off, %wid, 512; add.u64 %sBase, %sBase, %off;
    setp.ge.u32 %pIsK, %hIdx, %nHeads;
    mul.lo.u32 %qDim, %nHeads, %hd;
    mul.lo.u32 %kvDim, %nKV, %hd;

    @%pIsK bra MSQKT_IS_K;
    ld.param.u64 %pNorm, [p_qNorm];
    mad.lo.u32 %u0, %bIdx, %qDim, 0; mad.lo.u32 %u0, %hIdx, %hd, %u0;
    mul.wide.u32 %off, %u0, 4; add.u64 %pVec, %pdQ, %off;
    bra MSQKT_LOAD;

MSQKT_IS_K:
    ld.param.u64 %pNorm, [p_kNorm];
    sub.u32 %kvh, %hIdx, %nHeads;
    mad.lo.u32 %u0, %bIdx, %kvDim, 0; mad.lo.u32 %u0, %kvh, %hd, %u0;
    mul.wide.u32 %off, %u0, 4; add.u64 %pVec, %pdK, %off; add.u64 %pVVec, %pdV, %off;

MSQKT_LOAD:
    setp.eq.u64 %p1, %pNorm, 0; @%p1 bra MSQKT_CPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
MSQKT_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSQKT_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pVec, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MSQKT_SS;
MSQKT_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MSQKT_NW:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSQKT_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pNorm, %off; ld.global.nc.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MSQKT_NW;

MSQKT_CPY:
    mov.u32 %i, %lane;
MSQKT_CPYL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSQKT_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pVec, %off;  ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MSQKT_CPYL;

MSQKT_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MSQKT_RL:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MSQKT_STORE;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.nc.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.nc.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBase, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBase, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MSQKT_RL;

MSQKT_STORE:
    bar.warp.sync 0xffffffff;
    @%pIsK bra MSQKT_STK;
    mov.u32 %i, %lane;
MSQKT_STQL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSQKT_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pVec, %off;  st.global.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MSQKT_STQL;

MSQKT_STK:
    // Quantize each 32-dim block of rotated K and V via FWHT32 + Lloyd-Max into Turbo4 cache!
    shr.u32 %nBlk, %hd, 5;
    mul.lo.u32 %u0, %nKV, %nBlk;
    mul.wide.u32 %off, %slot, %u0;
    mul.lo.u32 %u1, %kvh, %nBlk;
    cvt.u64.u32 %addr, %u1; add.u64 %off, %off, %addr;
    mul.lo.u64 %off, %off, 20;
    add.u64 %dstK, %pkc, %off;
    add.u64 %dstV, %pvc, %off;

    mov.u32 %blk, 0;
MSQKT_BLOOP:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MSQKT_EXIT;
    shl.b32 %i, %blk, 5; add.u32 %i, %i, %lane;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v0, [%addr];
    add.u64 %addr, %pVVec, %off; ld.global.f32 %v1, [%addr];
`)
	emitWarpStoreTurbo4Block(b, "%v0", "%dstK")
	emitWarpStoreTurbo4Block(b, "%v1", "%dstV")
	b.WriteString(`    add.u64 %dstK, %dstK, 20; add.u64 %dstV, %dstV, 20;
    add.u32 %blk, %blk, 1; bra MSQKT_BLOOP;

MSQKT_EXIT:
    ret;
}
`)
}

// attn_decode_multiseq_turbo4: GQA-Grouped (up to 4 Q-heads/CTA), 8-Warp Hadamard-Space TurboQuant-4
// Multi-Seq FlashDecode + 16-token PagedKV Block Tables!
// Reads every 20B Turbo4 K/V block ONCE for all gqa<=4 query heads (2.85x less KV VRAM & ~3x less DRAM!).
// Grid: (nKV * ceil(gqa/4), B, 1), Block: (32, 8, 1)
func emitAttnDecodeMultiSeqTurbo4(b *strings.Builder, targetSM int) {
	kvLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry attn_decode_multiseq_turbo4(
    .param .u64 p_dQ,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_dAttnOut,
    .param .u64 p_dCtrl,
    .param .u64 p_blockTable,
    .param .u64 p_seqLens,
    .param .u64 p_treeMask,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_seqCap,
    .param .u32 p_maxBlks,
    .param .u32 p_groupK,
    .param .u32 p_sharedPrefix,
    .param .f32 p_attnScale
) {
    .shared .align 16 .f32 s_Q[512];
    .shared .align 16 .b8  s_red[16896];
    .reg .pred %p<5>, %pB1, %pB2, %pB3, %pPaged, %pG1, %pG2, %pG3;
    .reg .u32 %lane, %wid, %ctaX, %bIdx, %streamIdx, %groupK, %sharedPfx, %nHeads, %nKV, %hd, %seqCap, %maxBlks, %qDim, %nBlk;
    .reg .u32 %seqLen, %gqa, %gTiles, %kvh, %gTile, %qh0, %gCnt, %gIdx, %baseSlot, %slot, %blkIdx, %physBlk;
    .reg .u32 %t, %i, %nKVBlk, %kvRowB, %hOffB, %wOff, %nibSh, %pk0, %pk1, %pk2, %pk3, %nib, %u0, %u1;
    .reg .u64 %pdQ, %pkc, %pvc, %pdAttn, %pCtrl, %pBlkTab, %pSeqLens, %myBlkTab, %lutBase, %sQBase, %sRedBase, %sAddr, %off, %addr, %kPtr, %vPtr;
    .reg .f32 %attnScale, %myCent, %tmp, %other, %v0, %v1, %lv;
    .reg .f32 %sig0, %sig1, %sig2, %sig3, %kv0, %kv1, %kv2, %kv3, %q0, %q1, %q2, %q3;
    .reg .f32 %m0, %m1, %m2, %m3, %l0, %l1, %l2, %l3, %dot0, %dot1, %dot2, %dot3, %mNew;
    .reg .f32 %eO0, %eN0, %eO1, %eN1, %eO2, %eN2, %eO3, %eN3;
    .reg .f32 %o0_0, %o0_1, %o0_2, %o0_3, %o1_0, %o1_1, %o1_2, %o1_3;
    .reg .f32 %o2_0, %o2_1, %o2_2, %o2_3, %o3_0, %o3_1, %o3_2, %o3_3;

    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u64 %pdAttn, [p_dAttnOut]; ld.param.u64 %pCtrl, [p_dCtrl];
    ld.param.u64 %pBlkTab, [p_blockTable]; ld.param.u64 %pSeqLens, [p_seqLens];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %seqCap, [p_seqCap]; ld.param.u32 %maxBlks, [p_maxBlks]; ld.param.u32 %groupK, [p_groupK];
    ld.param.u32 %sharedPfx, [p_sharedPrefix];
    ld.param.f32 %attnScale, [p_attnScale];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    // Keep ctaid.x = kvh tile, ctaid.y = bIdx so all KV heads of stream b hit the same DRAM row!
    mov.u32 %ctaX, %ctaid.x; mov.u32 %bIdx, %ctaid.y;
    mov.u32 %streamIdx, %bIdx;
    setp.gt.u32 %p0, %groupK, 1;
    @%p0 div.u32 %streamIdx, %bIdx, %groupK;

    div.u32 %gqa, %nHeads, %nKV;
    add.u32 %u0, %gqa, 3; shr.u32 %gTiles, %u0, 2;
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

    setp.ne.u64 %p0, %pSeqLens, 0;
    @!%p0 ld.global.u32 %seqLen, [%pCtrl + 8];
    @%p0 mul.wide.u32 %off, %bIdx, 4; @%p0 add.u64 %addr, %pSeqLens, %off; @%p0 ld.global.u32 %seqLen, [%addr];
    setp.ne.u64 %pPaged, %pBlkTab, 0;
    @!%pPaged min.u32 %seqLen, %seqLen, %seqCap;
    mul.wide.u32 %off, %streamIdx, %maxBlks; shl.b64 %off, %off, 2; add.u64 %myBlkTab, %pBlkTab, %off;

    mul.lo.u32 %baseSlot, %streamIdx, %seqCap;
    mul.lo.u32 %qDim, %nHeads, %hd;

    // Warps 0..gCnt-1 load & FWHT32-rotate Q into s_Q[g][0..hd-1]
    mov.u64 %sQBase, s_Q;
    setp.lt.u32 %p0, %wid, %gCnt; @!%p0 bra MSAT_QSYNC;
    add.u32 %u1, %qh0, %wid;
    mad.lo.u32 %u0, %bIdx, %qDim, 0; mad.lo.u32 %u0, %u1, %hd, %u0; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pdQ, %off;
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
    mul.wide.u32 %off, %wid, 512; add.u64 %sAddr, %sQBase, %off;
    mul.wide.u32 %off, %lane, 4; add.u64 %addr, %sAddr, %off;
    st.shared.f32 [%addr], %q0;
    @%pB1 st.shared.f32 [%addr + 128], %q1;
    @%pB2 st.shared.f32 [%addr + 256], %q2;
    @%pB3 st.shared.f32 [%addr + 384], %q3;
MSAT_QSYNC:
    bar.sync 0;

    mul.lo.u32 %nKVBlk, %nKV, %nBlk;
    mul.lo.u32 %kvRowB, %nKVBlk, 20;
    mul.lo.u32 %u0, %kvh, %nBlk; mul.lo.u32 %hOffB, %u0, 20;
    shr.u32 %wOff, %lane, 3; add.u32 %wOff, %wOff, 1; shl.b32 %wOff, %wOff, 2;
    and.b32 %nibSh, %lane, 7; shl.b32 %nibSh, %nibSh, 2;
    mov.u64 %lutBase, c_turbo4_lut;
    and.b32 %u0, %lane, 15; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %lutBase, %off;
    ld.const.f32 %myCent, [%addr];
    mul.wide.u32 %off, %lane, 4; add.u64 %sQBase, %sQBase, %off;

    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %m1, 0fFF7FFFFF; mov.f32 %l1, 0f00000000;
    mov.f32 %m2, 0fFF7FFFFF; mov.f32 %l2, 0f00000000;
    mov.f32 %m3, 0fFF7FFFFF; mov.f32 %l3, 0f00000000;
    mov.f32 %o0_0, 0f00000000; mov.f32 %o0_1, 0f00000000; mov.f32 %o0_2, 0f00000000; mov.f32 %o0_3, 0f00000000;
    mov.f32 %o1_0, 0f00000000; mov.f32 %o1_1, 0f00000000; mov.f32 %o1_2, 0f00000000; mov.f32 %o1_3, 0f00000000;
    mov.f32 %o2_0, 0f00000000; mov.f32 %o2_1, 0f00000000; mov.f32 %o2_2, 0f00000000; mov.f32 %o2_3, 0f00000000;
    mov.f32 %o3_0, 0f00000000; mov.f32 %o3_1, 0f00000000; mov.f32 %o3_2, 0f00000000; mov.f32 %o3_3, 0f00000000;

    mov.u32 %t, %wid;
MSAT_L:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra MSAT_M;
    @!%pPaged bra MSAT_CONTIG;
    shr.u32 %blkIdx, %t, 4;
    mul.wide.u32 %off, %blkIdx, 4; add.u64 %addr, %myBlkTab, %off; ld.global.nc.u32 %physBlk, [%addr];
    shl.b32 %u0, %physBlk, 4; and.b32 %u1, %t, 15; or.b32 %slot, %u0, %u1;
    bra MSAT_GOT_SLOT;
MSAT_CONTIG:
    setp.lt.u32 %p0, %t, %sharedPfx;
    add.u32 %slot, %baseSlot, %t;
    @%p0 mov.u32 %slot, %t;
MSAT_GOT_SLOT:
    mul.wide.u32 %off, %slot, %kvRowB; cvt.u64.u32 %addr, %hOffB; add.u64 %off, %off, %addr;
    add.u64 %kPtr, %pkc, %off; add.u64 %vPtr, %pvc, %off;

    cvt.u64.u32 %off, %wOff; add.u64 %addr, %kPtr, %off;
    ` + kvLd + `.f32 %sig0, [%kPtr];      ` + kvLd + `.u32 %pk0, [%addr];
    @%pB1 ` + kvLd + `.f32 %sig1, [%kPtr + 20]; @%pB1 ` + kvLd + `.u32 %pk1, [%addr + 20];
    @%pB2 ` + kvLd + `.f32 %sig2, [%kPtr + 40]; @%pB2 ` + kvLd + `.u32 %pk2, [%addr + 40];
    @%pB3 ` + kvLd + `.f32 %sig3, [%kPtr + 60]; @%pB3 ` + kvLd + `.u32 %pk3, [%addr + 60];

    shr.u32 %nib, %pk0, %nibSh; and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %kv0, %myCent, %nib, 31, 0xffffffff; mul.f32 %kv0, %kv0, %sig0;
    mov.f32 %kv1, 0f00000000; mov.f32 %kv2, 0f00000000; mov.f32 %kv3, 0f00000000;
    @%pB1 shr.u32 %nib, %pk1, %nibSh; @%pB1 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB1 mul.f32 %kv1, %lv, %sig1;
    @%pB2 shr.u32 %nib, %pk2, %nibSh; @%pB2 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB2 mul.f32 %kv2, %lv, %sig2;
    @%pB3 shr.u32 %nib, %pk3, %nibSh; @%pB3 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB3 mul.f32 %kv3, %lv, %sig3;

    add.u64 %addr, %vPtr, %off;
    ` + kvLd + `.f32 %sig0, [%vPtr];      ` + kvLd + `.u32 %pk0, [%addr];
    @%pB1 ` + kvLd + `.f32 %sig1, [%vPtr + 20]; @%pB1 ` + kvLd + `.u32 %pk1, [%addr + 20];
    @%pB2 ` + kvLd + `.f32 %sig2, [%vPtr + 40]; @%pB2 ` + kvLd + `.u32 %pk2, [%addr + 40];
    @%pB3 ` + kvLd + `.f32 %sig3, [%vPtr + 60]; @%pB3 ` + kvLd + `.u32 %pk3, [%addr + 60];
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra MSAT_VACC;\n", g)
		}
		qOff := g * 512
		fmt.Fprintf(b, `    ld.shared.f32 %%q0, [%%sQBase + %d]; mul.f32 %%dot%d, %%q0, %%kv0;
    @%%pB1 ld.shared.f32 %%q1, [%%sQBase + %d]; @%%pB1 fma.rn.f32 %%dot%d, %%q1, %%kv1, %%dot%d;
    @%%pB2 ld.shared.f32 %%q2, [%%sQBase + %d]; @%%pB2 fma.rn.f32 %%dot%d, %%q2, %%kv2, %%dot%d;
    @%%pB3 ld.shared.f32 %%q3, [%%sQBase + %d]; @%%pB3 fma.rn.f32 %%dot%d, %%q3, %%kv3, %%dot%d;
`, qOff, g, qOff+128, g, g, qOff+256, g, g, qOff+384, g, g)
		warpReduceSumF32(b, fmt.Sprintf("%%dot%d", g), "%tmp")
		fmt.Fprintf(b, `    mul.f32 %%dot%d, %%dot%d, %%attnScale;
    max.f32 %%mNew, %%m%d, %%dot%d;
    sub.f32 %%tmp, %%m%d, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eO%d, %%tmp;
    sub.f32 %%tmp, %%dot%d, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eN%d, %%tmp;
    fma.rn.f32 %%l%d, %%l%d, %%eO%d, %%eN%d;
    mov.f32 %%m%d, %%mNew;
`, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString(`MSAT_VACC:
    shr.u32 %nib, %pk0, %nibSh; and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %kv0, %myCent, %nib, 31, 0xffffffff; mul.f32 %kv0, %kv0, %sig0;
    @%pB1 shr.u32 %nib, %pk1, %nibSh; @%pB1 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB1 mul.f32 %kv1, %lv, %sig1;
    @%pB2 shr.u32 %nib, %pk2, %nibSh; @%pB2 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB2 mul.f32 %kv2, %lv, %sig2;
    @%pB3 shr.u32 %nib, %pk3, %nibSh; @%pB3 and.b32 %nib, %nib, 15; shfl.sync.idx.b32 %lv, %myCent, %nib, 31, 0xffffffff; @%pB3 mul.f32 %kv3, %lv, %sig3;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra MSAT_N;\n", g)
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
	b.WriteString(`MSAT_N:
    add.u32 %t, %t, 8; bra MSAT_L;

MSAT_M:
    // Single-barrier parallel 4-warp merge + parallel FWHT32 inverse!
    mov.u64 %sRedBase, s_red;
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %lane, 0;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra MSAT_MSYNC;\n", g)
		}
		gOff := g * 4224
		fmt.Fprintf(b, `    @%%p0 st.shared.f32 [%%sAddr + %d], %%m%d;
    @%%p0 st.shared.f32 [%%sAddr + %d], %%l%d;
    mul.wide.u32 %%off, %%lane, 4; add.u64 %%addr, %%sAddr, %d; add.u64 %%addr, %%addr, %%off;
    st.shared.f32 [%%addr], %%o%d_0;
    @%%pB1 st.shared.f32 [%%addr + 128], %%o%d_1;
    @%%pB2 st.shared.f32 [%%addr + 256], %%o%d_2;
    @%%pB3 st.shared.f32 [%%addr + 384], %%o%d_3;
`, gOff, g, gOff+4, g, gOff+16, g, g, g, g)
	}
	b.WriteString(`MSAT_MSYNC:
    bar.sync 0;

    setp.ge.u32 %p0, %wid, %gCnt; @%p0 bra MSAT_EXIT;
    mul.wide.u32 %off, %wid, 4224; add.u64 %sRedBase, %sRedBase, %off;
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.u32 %i, 0;
MSAT_ML:
    setp.ge.u32 %p0, %i, 8; @%p0 bra MSAT_MINV;
    mul.wide.u32 %off, %i, 528; add.u64 %sAddr, %sRedBase, %off;
    ld.shared.f32 %v0, [%sAddr]; ld.shared.f32 %v1, [%sAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra MSAT_MN;
    max.f32 %mNew, %m0, %v0;
    sub.f32 %tmp, %m0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eO0, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eN0, %tmp;
    mul.f32 %tmp, %v1, %eN0; fma.rn.f32 %l0, %l0, %eO0, %tmp;
    mov.f32 %m0, %mNew;
    mul.wide.u32 %off, %lane, 4; add.u64 %addr, %sAddr, 16; add.u64 %addr, %addr, %off;
    ld.shared.f32 %lv, [%addr]; mul.f32 %q0, %q0, %eO0; fma.rn.f32 %q0, %eN0, %lv, %q0;
    @%pB1 ld.shared.f32 %lv, [%addr + 128]; @%pB1 mul.f32 %q1, %q1, %eO0; @%pB1 fma.rn.f32 %q1, %eN0, %lv, %q1;
    @%pB2 ld.shared.f32 %lv, [%addr + 256]; @%pB2 mul.f32 %q2, %q2, %eO0; @%pB2 fma.rn.f32 %q2, %eN0, %lv, %q2;
    @%pB3 ld.shared.f32 %lv, [%addr + 384]; @%pB3 mul.f32 %q3, %q3, %eO0; @%pB3 fma.rn.f32 %q3, %eN0, %lv, %q3;
MSAT_MN:
    add.u32 %i, %i, 1; bra MSAT_ML;
MSAT_MINV:
    rcp.approx.f32 %tmp, %l0;
    mul.f32 %q0, %q0, %tmp; mul.f32 %q1, %q1, %tmp; mul.f32 %q2, %q2, %tmp; mul.f32 %q3, %q3, %tmp;
`)
	emitWarpFWHT32Inverse(b, "%q0", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Inverse(b, "%q1", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Inverse(b, "%q2", "%tmp", "%other", "%u0", "%p0")
	emitWarpFWHT32Inverse(b, "%q3", "%tmp", "%other", "%u0", "%p0")
	b.WriteString(`    add.u32 %gIdx, %qh0, %wid;
    mad.lo.u32 %u0, %bIdx, %qDim, 0; mad.lo.u32 %u0, %gIdx, %hd, %u0; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pdAttn, %off;
    st.global.f32 [%addr], %q0;
    @%pB1 st.global.f32 [%addr + 128], %q1;
    @%pB2 st.global.f32 [%addr + 256], %q2;
    @%pB3 st.global.f32 [%addr + 384], %q3;
MSAT_EXIT:
    ret;
}
`)
}
