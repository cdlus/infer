package ptx

import (
	"fmt"
	"strings"
)

// emitTCDecodeAttnKernels emits two hardware Tensor-Core paged/GQA attention kernels:
//
//  1. `attn_decode_multiseq_f16_tc` (TensorRT-LLM XQA / FlashInfer Tensor-Core GQA Decode & Speculative Verify):
//     Packs up to 16 query rows `(groupK * gqa)` sharing a single `(streamIdx, kvh)` into one 16-row
//     hardware FP16->FP32 MMA tile (`mma.sync.aligned.m16n8k16.f16` on sm_80+, `m16n8k8` on sm_75).
//     All 4 warps split along KV sequence in 16-token tiles (1 PagedKV lookup per 16 tokens!) with
//     ZERO CTA barriers inside the KV loop, followed by a 2-half parallel 4-warp online-softmax merge
//     that reuses `s_KV` (total SMEM = 22.3 KB -> 2 CTAs/SM on T4, 4 CTAs/SM on L4/A100!).
//
//  2. `attn_ragged_paged_f16_tc` (FlashInfer BatchPrefillWithPagedKVCache / vLLM Chunked Prefill):
//     Unified ragged attention mixing arbitrary chunked-prefill sequences (q_len > 1) and active
//     decode sequences (q_len == 1) inside ONE Tensor-Core kernel launch via `(qIndptr, kvLens,
//     seqSlots, tileMap)` and 16-token PagedKV or contiguous KV caches.
func emitTCDecodeAttnKernels(b *strings.Builder, targetSM int) {
	emitTCDecodeAttnBody(b, targetSM, false)
	emitTCDecodeAttnBody(b, targetSM, true)
}

func emitTCDecodeAttnBody(b *strings.Builder, targetSM int, ragged bool) {
	isSM80 := targetSM >= 80
	pfx := "TCDEC"
	if ragged {
		pfx = "TCRAG"
	}

	if !ragged {
		b.WriteString(`
// attn_decode_multiseq_f16_tc: XQA / FlashInfer Tensor-Core GQA Decode & Speculative-Verify!
// Grid: (nKV * ceil(groupK * gqa / 16), B_streams, 1), Block: (128, 1, 1)
.visible .entry attn_decode_multiseq_f16_tc(
    .param .u64 p_dQ,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_dAttnOut,
    .param .u64 p_dCtrl,
    .param .u64 p_blockTable,
    .param .u64 p_seqLens,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_seqCap,
    .param .u32 p_maxBlks,
    .param .u32 p_groupK,
    .param .u32 p_sharedPrefix,
    .param .f32 p_attnScale
)
.maxntid 128, 1, 1
{
`)
	} else {
		b.WriteString(`
// attn_ragged_paged_f16_tc: Unified Ragged Chunked-Prefill + Decode Paged Tensor-Core Attention!
// Grid: (nKV, totalMTiles, 1), Block: (128, 1, 1)
// tileMap[tileIdx*2 + 0] = seqIdx, tileMap[tileIdx*2 + 1] = mTile
.visible .entry attn_ragged_paged_f16_tc(
    .param .u64 p_dQ,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_dAttnOut,
    .param .u64 p_qIndptr,
    .param .u64 p_kvLens,
    .param .u64 p_seqSlots,
    .param .u64 p_tileMap,
    .param .u64 p_blockTable,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_seqCap,
    .param .u32 p_maxBlks,
    .param .u32 p_sharedPrefix,
    .param .f32 p_attnScale
)
.maxntid 128, 1, 1
{
`)
	}

	b.WriteString(`    // SMEM = 4,352 (s_Q) + 17,408 (s_KV / merge buffer) + 448 (metadata + s_ml) = 22,208B!
    .shared .align 16 .b32 s_Q[1088];     // 16 rows x 68 b32 (272B stride -> 0 bank conflicts!)
    .shared .align 16 .b32 s_KV[4352];    // 4 warps x 16 rows x 68 b32 (reused as 4x8x128 f32 merge!)
    .shared .align 16 .f32 s_ml[64];      // 4 warps x 8 rows x (m, l)
    .shared .align 16 .u32 s_meta[48];    // [0..15]=bTok, [16..31]=qh, [32..47]=kvEnd

    .reg .pred %p<6>, %pHd128, %pPaged, %pMask, %pD;
    .reg .b16 %h0, %h1;
    .reg .b32 %qa<4>, %kb<4>, %vb<4>, %pa<4>, %pk<4>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %nHeads, %nKV, %hd, %seqCap, %maxBlks, %sharedPfx, %gqa;
    .reg .u32 %kvh, %mTile, %mCnt, %streamIdx, %baseSlot, %maxKvEnd, %kvEnd0, %kvEnd1, %qDim, %kvDim;
    .reg .u32 %tTile, %r, %c, %ldT, %slot, %blkIdx, %physBlk, %kPos, %u0, %u1, %u2, %dIdx, %row, %wp;
    .reg .u64 %pdQ, %pkc, %pvc, %pdAttn, %pBlkTab, %myBlkTab;
    .reg .u64 %sqBase, %skvBase, %mySkv, %smlBase, %sMetaBase, %sqLdm, %skLdm, %svLdm;
    .reg .u64 %rowStride, %hOff, %off, %addr;
    .reg .f32 %attnScale, %m0, %m1, %l0, %l1, %rm0, %rm1, %mNew0, %mNew1, %eOld0, %eOld1, %pSum0, %pSum1, %tmp;
    .reg .f32 %s<8>, %o<64>, %f<8>;
`)

	if !ragged {
		b.WriteString(`    .reg .u32 %ctaX, %groupK, %mTiles, %totM;
    .reg .u64 %pCtrl, %pSeqLens;
    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u64 %pdAttn, [p_dAttnOut]; ld.param.u64 %pCtrl, [p_dCtrl];
    ld.param.u64 %pBlkTab, [p_blockTable]; ld.param.u64 %pSeqLens, [p_seqLens];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %seqCap, [p_seqCap]; ld.param.u32 %maxBlks, [p_maxBlks];
    ld.param.u32 %groupK, [p_groupK]; ld.param.u32 %sharedPfx, [p_sharedPrefix];
    ld.param.f32 %attnScale, [p_attnScale];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %g, %lane, 2; and.b32 %t, %lane, 3;
    mov.u32 %ctaX, %ctaid.x; mov.u32 %streamIdx, %ctaid.y;

    div.u32 %gqa, %nHeads, %nKV;
    mul.lo.u32 %totM, %groupK, %gqa;
    add.u32 %u0, %totM, 15; shr.u32 %mTiles, %u0, 4;
    div.u32 %kvh, %ctaX, %mTiles;
    rem.u32 %mTile, %ctaX, %mTiles;
    shl.b32 %u0, %mTile, 4;
    sub.u32 %mCnt, %totM, %u0;
    min.u32 %mCnt, %mCnt, 16;

    mov.u64 %sMetaBase, s_meta;
    // Lanes 0..15 of CTA populate s_meta: bTok[0..15], qh[0..15], kvEnd[0..15]
    setp.lt.u32 %p0, %tidx, 16;
    @!%p0 bra ` + pfx + `_META_SYNC;
    setp.lt.u32 %p1, %tidx, %mCnt;
    mov.u32 %u1, 0; mov.u32 %u2, 0; mov.u32 %r, 0;
    @!%p1 bra ` + pfx + `_META_ST;
    shl.b32 %u0, %mTile, 4; add.u32 %u0, %u0, %tidx; // qFlat
    div.u32 %c, %u0, %gqa;     // kIdx
    rem.u32 %u2, %u0, %gqa;    // hOff in group
    mad.lo.u32 %u2, %kvh, %gqa, %u2; // qh
    mad.lo.u32 %u1, %streamIdx, %groupK, %c; // bTok
    setp.ne.u64 %p2, %pSeqLens, 0;
    @!%p2 ld.global.u32 %r, [%pCtrl + 8];
    @%p2 mul.wide.u32 %off, %u1, 4; @%p2 add.u64 %addr, %pSeqLens, %off; @%p2 ld.global.u32 %r, [%addr];
` + pfx + `_META_ST:
    mul.wide.u32 %off, %tidx, 4; add.u64 %addr, %sMetaBase, %off;
    st.shared.u32 [%addr], %u1;
    st.shared.u32 [%addr + 64], %u2;
    st.shared.u32 [%addr + 128], %r;
` + pfx + `_META_SYNC:
    bar.sync 0;
`)
	} else {
		b.WriteString(`    .reg .u32 %tileIdx, %seqIdx, %qStart, %qEnd, %qLen, %kvLen, %totM;
    .reg .u64 %pQInd, %pKvLens, %pSeqSlots, %pTileMap;
    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u64 %pdAttn, [p_dAttnOut];
    ld.param.u64 %pQInd, [p_qIndptr]; ld.param.u64 %pKvLens, [p_kvLens];
    ld.param.u64 %pSeqSlots, [p_seqSlots]; ld.param.u64 %pTileMap, [p_tileMap];
    ld.param.u64 %pBlkTab, [p_blockTable];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %seqCap, [p_seqCap]; ld.param.u32 %maxBlks, [p_maxBlks];
    ld.param.u32 %sharedPfx, [p_sharedPrefix];
    ld.param.f32 %attnScale, [p_attnScale];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %g, %lane, 2; and.b32 %t, %lane, 3;
    mov.u32 %kvh, %ctaid.x; mov.u32 %tileIdx, %ctaid.y;

    mul.wide.u32 %off, %tileIdx, 8; add.u64 %addr, %pTileMap, %off;
    ld.global.nc.u32 %seqIdx, [%addr];
    ld.global.nc.u32 %mTile, [%addr + 4];

    mul.wide.u32 %off, %seqIdx, 4;
    add.u64 %addr, %pQInd, %off;     ld.global.nc.u32 %qStart, [%addr]; ld.global.nc.u32 %qEnd, [%addr + 4];
    add.u64 %addr, %pKvLens, %off;   ld.global.nc.u32 %kvLen, [%addr];
    add.u64 %addr, %pSeqSlots, %off; ld.global.nc.u32 %streamIdx, [%addr];
    sub.u32 %qLen, %qEnd, %qStart;

    div.u32 %gqa, %nHeads, %nKV;
    mul.lo.u32 %totM, %qLen, %gqa;
    shl.b32 %u0, %mTile, 4;
    sub.u32 %mCnt, %totM, %u0;
    min.u32 %mCnt, %mCnt, 16;

    mov.u64 %sMetaBase, s_meta;
    setp.lt.u32 %p0, %tidx, 16;
    @!%p0 bra ` + pfx + `_META_SYNC;
    setp.lt.u32 %p1, %tidx, %mCnt;
    mov.u32 %u1, 0; mov.u32 %u2, 0; mov.u32 %r, 0;
    @!%p1 bra ` + pfx + `_META_ST;
    shl.b32 %u0, %mTile, 4; add.u32 %u0, %u0, %tidx; // qFlat
    div.u32 %c, %u0, %gqa;     // j in [0..qLen)
    rem.u32 %u2, %u0, %gqa;
    mad.lo.u32 %u2, %kvh, %gqa, %u2; // qh
    add.u32 %u1, %qStart, %c;        // bTok
    sub.u32 %r, %kvLen, %qLen; add.u32 %r, %r, %c; add.u32 %r, %r, 1; // causal kvEnd = kvLen - qLen + j + 1
` + pfx + `_META_ST:
    mul.wide.u32 %off, %tidx, 4; add.u64 %addr, %sMetaBase, %off;
    st.shared.u32 [%addr], %u1;
    st.shared.u32 [%addr + 64], %u2;
    st.shared.u32 [%addr + 128], %r;
` + pfx + `_META_SYNC:
    bar.sync 0;
`)
	}

	// Common body: compute maxKvEnd, load Q[0..mCnt-1] into s_Q, run 4-warp Tensor Core KV loop, 2-half merge!
	b.WriteString(`
    // Compute maxKvEnd across rows 0..mCnt-1 (last valid row has max kvEnd, take max for generality!)
    mov.u32 %maxKvEnd, 0;
    mov.u32 %r, 0;
` + pfx + `_MAXKV:
    setp.ge.u32 %p0, %r, %mCnt; @%p0 bra ` + pfx + `_MAXKV_D;
    mul.wide.u32 %off, %r, 4; add.u64 %addr, %sMetaBase, %off;
    ld.shared.u32 %u0, [%addr + 128];
    max.u32 %maxKvEnd, %maxKvEnd, %u0;
    add.u32 %r, %r, 1; bra ` + pfx + `_MAXKV;
` + pfx + `_MAXKV_D:

    // Load lane's two rows' causal kvEnd0 (row g) and kvEnd1 (row g+8)
    mul.wide.u32 %off, %g, 4; add.u64 %addr, %sMetaBase, %off;
    ld.shared.u32 %kvEnd0, [%addr + 128];
    ld.shared.u32 %kvEnd1, [%addr + 160];

    setp.eq.u32 %pHd128, %hd, 128;
    setp.ne.u64 %pPaged, %pBlkTab, 0;
    mul.lo.u32 %qDim, %nHeads, %hd;
    mul.lo.u32 %kvDim, %nKV, %hd;
    mul.lo.u32 %baseSlot, %streamIdx, %seqCap;
    mul.wide.u32 %off, %streamIdx, %maxBlks; shl.b64 %off, %off, 2;
    add.u64 %myBlkTab, %pBlkTab, %off;

    mul.wide.u32 %rowStride, %nKV, %hd; shl.b64 %rowStride, %rowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;

    mov.u64 %sqBase, s_Q;
    mov.u64 %skvBase, s_KV;
    mul.wide.u32 %off, %wid, 4352;
    add.u64 %mySkv, %skvBase, %off;
    mov.u64 %smlBase, s_ml;

    // 1. Cooperatively load Q[0..15] (FP32 -> FP16) into s_Q[16 x 272B]
    // 128 threads = 8 rows (tidx >> 4) x 16 groups of 8 elems (tidx & 15) -> 2 iterations!
    shr.u32 %r, %tidx, 4;
    and.b32 %c, %tidx, 15;
    shl.b32 %u1, %c, 3; // elem offset 0..120
    setp.lt.u32 %p3, %u1, %hd;
` + pfx + `_LDQ:
    setp.ge.u32 %p0, %r, 16; @%p0 bra ` + pfx + `_LDQ_D;
    setp.lt.u32 %p1, %r, %mCnt;
    and.pred %p2, %p1, %p3;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0; mov.b32 %pk2, 0; mov.b32 %pk3, 0;
    @!%p2 bra ` + pfx + `_LDQ_ST;
    mul.wide.u32 %off, %r, 4; add.u64 %addr, %sMetaBase, %off;
    ld.shared.u32 %u0, [%addr];       // bTok
    ld.shared.u32 %u2, [%addr + 64];  // qh
    mad.lo.u32 %u0, %u0, %qDim, 0;
    mad.lo.u32 %u0, %u2, %hd, %u0;
    add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pdQ, %off;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%addr + 16];
    cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %pk0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f2; cvt.rn.f16.f32 %h1, %f3; mov.b32 %pk1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %pk2, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f6; cvt.rn.f16.f32 %h1, %f7; mov.b32 %pk3, {%h0, %h1};
` + pfx + `_LDQ_ST:
    @%p3 mul.lo.u32 %u0, %r, 272;
    @%p3 shl.b32 %ldT, %c, 4;
    @%p3 add.u32 %u0, %u0, %ldT;
    @%p3 cvt.u64.u32 %off, %u0;
    @%p3 add.u64 %addr, %sqBase, %off;
    @%p3 st.shared.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
    add.u32 %r, %r, 8; bra ` + pfx + `_LDQ;
` + pfx + `_LDQ_D:
    bar.sync 0;
`)

	// Precompute warp-local ldmatrix shared pointers (s_Q and mySkv!)
	if isSM80 {
		b.WriteString(`
    // sm_80+ m16n8k16 ldmatrix.x4 shared pointers:
    //   sqLdm = s_Q   + (lane & 15) * 272 + ((lane >> 4) << 4)
    //   skLdm = mySkv + ((lane & 7) | ((lane >> 4) << 3)) * 272 + (((lane >> 3) & 1) << 4)
    //   svLdm = mySkv + (lane & 15) * 272 + ((lane >> 4) << 4)
    and.b32 %u0, %lane, 15; mul.lo.u32 %u0, %u0, 272;
    shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %sqLdm, %sqBase, %off;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    mul.lo.u32 %u0, %u0, 272; shr.u32 %u1, %lane, 3; and.b32 %u1, %u1, 1; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %skLdm, %mySkv, %off;

    and.b32 %u0, %lane, 15; mul.lo.u32 %u0, %u0, 272;
    shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %svLdm, %mySkv, %off;
`)
	} else {
		b.WriteString(`
    // sm_75 m16n8k8 ldmatrix shared pointers:
    and.b32 %u0, %lane, 15; mul.wide.u32 %off, %u0, 272;
    add.u64 %sqLdm, %sqBase, %off;
    add.u64 %skLdm, %mySkv, %off;

    and.b32 %u0, %lane, 7; mul.lo.u32 %u0, %u0, 272;
    shr.u32 %u1, %lane, 3; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %svLdm, %mySkv, %off;
`)
	}

	b.WriteString(`
    // Initialize warp online softmax state + 64 FP32 O accumulators
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %m1, 0fFF7FFFFF;
    mov.f32 %l0, 0f00000000; mov.f32 %l1, 0f00000000;
`)
	for i := 0; i < 64; i++ {
		fmt.Fprintf(b, "    mov.f32 %%o%d, 0f00000000;\n", i)
	}

	// Helper: warp-private 16-row KV load into mySkv (1 PagedKV lookup per 16 tokens, ZERO CTA barriers!)
	kvLd := mkLdPrefix(targetSM)
	emitWarpLoadKV16 := func(kvPtr, lbl string) {
		b.WriteString(`
    // 1 PagedKV block lookup for all 16 tokens in this aligned tile (tTile is multiple of 16!)
    mov.u32 %physBlk, 0;
    @%pPaged shr.u32 %blkIdx, %tTile, 4;
    @%pPaged mul.wide.u32 %off, %blkIdx, 4; @%pPaged add.u64 %addr, %myBlkTab, %off;
    @%pPaged ld.global.nc.u32 %physBlk, [%addr];
    @%pPaged shl.b32 %physBlk, %physBlk, 4;

    shr.u32 %r, %lane, 4; // 0..1
    and.b32 %c, %lane, 15; // 0..15 (16B chunks = 8 f16 elems each)
    shl.b32 %u1, %c, 3;
    setp.lt.u32 %p3, %u1, %hd;
` + lbl + `:
    setp.ge.u32 %p0, %r, 16; @%p0 bra ` + lbl + `_D;
    add.u32 %ldT, %tTile, %r;
    setp.lt.u32 %p1, %ldT, %maxKvEnd;
    and.pred %p2, %p1, %p3;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0; mov.b32 %pk2, 0; mov.b32 %pk3, 0;
    @!%p2 bra ` + lbl + `_ST;
    @%pPaged or.b32 %slot, %physBlk, %r;
    @!%pPaged add.u32 %slot, %baseSlot, %ldT;
    not.pred %p4, %pPaged;
    setp.lt.and.u32 %p4, %ldT, %sharedPfx, %p4;
    @%p4 mov.u32 %slot, %ldT;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %rowStride; add.u64 %off, %off, %hOff;
    shl.b32 %u0, %c, 4; cvt.u64.u32 %addr, %u0; add.u64 %addr, ` + kvPtr + `, %addr; add.u64 %addr, %addr, %off;
    ` + kvLd + `.v4.b32 {%pk0, %pk1, %pk2, %pk3}, [%addr];
` + lbl + `_ST:
    @%p3 mul.lo.u32 %u0, %r, 272;
    @%p3 shl.b32 %ldT, %c, 4;
    @%p3 add.u32 %u0, %u0, %ldT;
    @%p3 cvt.u64.u32 %off, %u0;
    @%p3 add.u64 %addr, %mySkv, %off;
    @%p3 st.shared.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
    add.u32 %r, %r, 2; bra ` + lbl + `;
` + lbl + `_D:
    bar.warp.sync 0xffffffff;
`)
	}

	// Main KV loop: each warp w processes tTile = w*16, w*16+64, ...
	b.WriteString(`
    // === WARP-INDEPENDENT TENSOR CORE KV LOOP (step 64 across 4 warps, ZERO CTA barriers!) ===
    shl.b32 %tTile, %wid, 4;
` + pfx + `_LOOP:
    setp.ge.u32 %p0, %tTile, %maxKvEnd; @%p0 bra ` + pfx + `_DONE;
`)
	emitWarpLoadKV16("%pkc", pfx+"_LDK")

	// Q * K^T -> S[16x16] (%s0..%s7)
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    mov.f32 %%s%d, 0f00000000;\n", i)
	}
	if isSM80 {
		for kd := 0; kd < 4; kd++ {
			offB := kd * 32
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%qa0, %%qa1, %%qa2, %%qa3}, [%%sqLdm + %d];\n", offB)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", offB)
			b.WriteString(`    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%qa0, %qa1, %qa2, %qa3}, {%kb0, %kb1}, {%s0, %s1, %s2, %s3};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%qa0, %qa1, %qa2, %qa3}, {%kb2, %kb3}, {%s4, %s5, %s6, %s7};
`)
		}
		b.WriteString("    @!%pHd128 bra " + pfx + "_QK_D;\n")
		for kd := 4; kd < 8; kd++ {
			offB := kd * 32
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%qa0, %%qa1, %%qa2, %%qa3}, [%%sqLdm + %d];\n", offB)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", offB)
			b.WriteString(`    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%qa0, %qa1, %qa2, %qa3}, {%kb0, %kb1}, {%s0, %s1, %s2, %s3};
    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%qa0, %qa1, %qa2, %qa3}, {%kb2, %kb3}, {%s4, %s5, %s6, %s7};
`)
		}
	} else {
		for kd := 0; kd < 8; kd++ {
			offB := kd * 16
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%qa0, %%qa1}, [%%sqLdm + %d];\n", offB)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%kb0, %%kb1}, [%%skLdm + %d];\n", offB)
			b.WriteString(`    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%qa0, %qa1}, {%kb0}, {%s0, %s1, %s2, %s3};
    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%qa0, %qa1}, {%kb1}, {%s4, %s5, %s6, %s7};
`)
		}
		b.WriteString("    @!%pHd128 bra " + pfx + "_QK_D;\n")
		for kd := 8; kd < 16; kd++ {
			offB := kd * 16
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%qa0, %%qa1}, [%%sqLdm + %d];\n", offB)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%kb0, %%kb1}, [%%skLdm + %d];\n", offB)
			b.WriteString(`    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s0, %s1, %s2, %s3}, {%qa0, %qa1}, {%kb0}, {%s0, %s1, %s2, %s3};
    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%s4, %s5, %s6, %s7}, {%qa0, %qa1}, {%kb1}, {%s4, %s5, %s6, %s7};
`)
		}
	}
	b.WriteString(pfx + "_QK_D:\n    bar.warp.sync 0xffffffff;\n")

	// Load V[tTile..tTile+15] into mySkv (overwrites K)
	emitWarpLoadKV16("%pvc", pfx+"_LDV")

	// Scale, causal mask (per-row kvEnd0 / kvEnd1), online softmax & pack P[16x16] into pa0..pa3
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    mul.f32 %%s%d, %%s%d, %%attnScale;\n", i, i)
	}
	b.WriteString("    shl.b32 %u0, %t, 1; add.u32 %u0, %tTile, %u0;\n")
	for n := 0; n < 2; n++ {
		for e := 0; e < 2; e++ {
			kOff := n*8 + e
			s0 := n*4 + e
			s1 := n*4 + 2 + e
			fmt.Fprintf(b, "    add.u32 %%kPos, %%u0, %d;\n", kOff)
			fmt.Fprintf(b, "    setp.ge.u32 %%pMask, %%kPos, %%kvEnd0; @%%pMask mov.f32 %%s%d, 0fC9742400;\n", s0)
			fmt.Fprintf(b, "    setp.ge.u32 %%pMask, %%kPos, %%kvEnd1; @%%pMask mov.f32 %%s%d, 0fC9742400;\n", s1)
		}
	}

	// Row 0 online softmax
	b.WriteString(`
    setp.lt.u32 %p0, %tTile, %kvEnd0;
    max.f32 %rm0, %s0, %s1; max.f32 %tmp, %s4, %s5; max.f32 %rm0, %rm0, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm0, 2, 31, 0xffffffff; max.f32 %rm0, %rm0, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm0, 1, 31, 0xffffffff; max.f32 %rm0, %rm0, %tmp;
    max.f32 %mNew0, %m0, %rm0; @!%p0 mov.f32 %mNew0, %m0;
    sub.f32 %tmp, %m0, %mNew0; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld0, %tmp;
    @!%p0 mov.f32 %eOld0, 0f3F800000;
    mov.f32 %m0, %mNew0;
`)
	for _, s := range []int{0, 1, 4, 5} {
		fmt.Fprintf(b, "    sub.f32 %%tmp, %%s%d, %%mNew0; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%s%d, %%tmp; @!%%p0 mov.f32 %%s%d, 0f00000000;\n", s, s, s)
	}
	b.WriteString(`    add.f32 %pSum0, %s0, %s1; add.f32 %tmp, %s4, %s5; add.f32 %pSum0, %pSum0, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum0, 2, 31, 0xffffffff; add.f32 %pSum0, %pSum0, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum0, 1, 31, 0xffffffff; add.f32 %pSum0, %pSum0, %tmp;
    fma.rn.f32 %l0, %l0, %eOld0, %pSum0;
`)
	for d := 0; d < 16; d++ {
		fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, %%eOld0; mul.f32 %%o%d, %%o%d, %%eOld0;\n", d*4, d*4, d*4+1, d*4+1)
	}
	b.WriteString(`    cvt.rn.f16.f32 %h0, %s0; cvt.rn.f16.f32 %h1, %s1; mov.b32 %pa0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %s4; cvt.rn.f16.f32 %h1, %s5; mov.b32 %pa2, {%h0, %h1};

    // Row 1 online softmax
    setp.lt.u32 %p0, %tTile, %kvEnd1;
    max.f32 %rm1, %s2, %s3; max.f32 %tmp, %s6, %s7; max.f32 %rm1, %rm1, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm1, 2, 31, 0xffffffff; max.f32 %rm1, %rm1, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm1, 1, 31, 0xffffffff; max.f32 %rm1, %rm1, %tmp;
    max.f32 %mNew1, %m1, %rm1; @!%p0 mov.f32 %mNew1, %m1;
    sub.f32 %tmp, %m1, %mNew1; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld1, %tmp;
    @!%p0 mov.f32 %eOld1, 0f3F800000;
    mov.f32 %m1, %mNew1;
`)
	for _, s := range []int{2, 3, 6, 7} {
		fmt.Fprintf(b, "    sub.f32 %%tmp, %%s%d, %%mNew1; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%s%d, %%tmp; @!%%p0 mov.f32 %%s%d, 0f00000000;\n", s, s, s)
	}
	b.WriteString(`    add.f32 %pSum1, %s2, %s3; add.f32 %tmp, %s6, %s7; add.f32 %pSum1, %pSum1, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum1, 2, 31, 0xffffffff; add.f32 %pSum1, %pSum1, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum1, 1, 31, 0xffffffff; add.f32 %pSum1, %pSum1, %tmp;
    fma.rn.f32 %l1, %l1, %eOld1, %pSum1;
`)
	for d := 0; d < 16; d++ {
		fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, %%eOld1; mul.f32 %%o%d, %%o%d, %%eOld1;\n", d*4+2, d*4+2, d*4+3, d*4+3)
	}
	b.WriteString(`    cvt.rn.f16.f32 %h0, %s2; cvt.rn.f16.f32 %h1, %s3; mov.b32 %pa1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %s6; cvt.rn.f16.f32 %h1, %s7; mov.b32 %pa3, {%h0, %h1};
`)

	// Tensor Core P*V: O[16 x hd] += P[16 x 16] * V[16 x hd]
	if isSM80 {
		for dPair := 0; dPair < 4; dPair++ {
			offB := dPair * 32
			o0 := dPair * 8
			o1 := o0 + 4
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%svLdm + %d];\n", offB)
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%pa0, %%pa1, %%pa2, %%pa3}, {%%vb0, %%vb1}, {%%o%d, %%o%d, %%o%d, %%o%d};\n",
				o0, o0+1, o0+2, o0+3, o0, o0+1, o0+2, o0+3)
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%pa0, %%pa1, %%pa2, %%pa3}, {%%vb2, %%vb3}, {%%o%d, %%o%d, %%o%d, %%o%d};\n",
				o1, o1+1, o1+2, o1+3, o1, o1+1, o1+2, o1+3)
		}
		b.WriteString("    @!%pHd128 bra " + pfx + "_PV_D;\n")
		for dPair := 4; dPair < 8; dPair++ {
			offB := dPair * 32
			o0 := dPair * 8
			o1 := o0 + 4
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%svLdm + %d];\n", offB)
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%pa0, %%pa1, %%pa2, %%pa3}, {%%vb0, %%vb1}, {%%o%d, %%o%d, %%o%d, %%o%d};\n",
				o0, o0+1, o0+2, o0+3, o0, o0+1, o0+2, o0+3)
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%pa0, %%pa1, %%pa2, %%pa3}, {%%vb2, %%vb3}, {%%o%d, %%o%d, %%o%d, %%o%d};\n",
				o1, o1+1, o1+2, o1+3, o1, o1+1, o1+2, o1+3)
		}
	} else {
		for kStep := 0; kStep < 2; kStep++ {
			for dGrp := 0; dGrp < 2; dGrp++ {
				offB := kStep*8*272 + dGrp*64
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%svLdm + %d];\n", offB)
				for n := 0; n < 4; n++ {
					o := (dGrp*4 + n) * 4
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%pa%d, %%pa%d}, {%%vb%d}, {%%o%d, %%o%d, %%o%d, %%o%d};\n",
						o, o+1, o+2, o+3, kStep*2, kStep*2+1, n, o, o+1, o+2, o+3)
				}
			}
		}
		b.WriteString("    @!%pHd128 bra " + pfx + "_PV_D;\n")
		for kStep := 0; kStep < 2; kStep++ {
			for dGrp := 2; dGrp < 4; dGrp++ {
				offB := kStep*8*272 + dGrp*64
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%svLdm + %d];\n", offB)
				for n := 0; n < 4; n++ {
					o := (dGrp*4 + n) * 4
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%pa%d, %%pa%d}, {%%vb%d}, {%%o%d, %%o%d, %%o%d, %%o%d};\n",
						o, o+1, o+2, o+3, kStep*2, kStep*2+1, n, o, o+1, o+2, o+3)
				}
			}
		}
	}

	b.WriteString(pfx + `_PV_D:
    bar.warp.sync 0xffffffff;
    add.u32 %tTile, %tTile, 64;
    bra ` + pfx + `_LOOP;

` + pfx + `_DONE:
    bar.sync 0;

    // =========================================================================
    // 2-HALF PARALLEL 4-WARP ONLINE-SOFTMAX MERGE (reuses s_KV -> 0 extra SMEM!)
    // =========================================================================
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %pD, %dIdx, %hd;
`)

	emitHalfMerge := func(half int) {
		hlbl := fmt.Sprintf("%s_H%d", pfx, half)
		mReg, lReg := "%m0", "%l0"
		oOff := 0
		rowBase := 0
		if half == 1 {
			mReg, lReg = "%m1", "%l1"
			oOff = 2
			rowBase = 8
		}
		// 1. Each warp writes its 8 rows into s_KV[w*4096 + g*512 + t*8 + d*32] and (m, l) into s_ml[(w*8+g)*8]
		fmt.Fprintf(b, `
    // Half %d: store 4 warps x 8 rows into s_KV (16,384B) & s_ml (256B)
    shl.b32 %%u0, %%wid, 3; add.u32 %%u0, %%u0, %%g; shl.b32 %%u0, %%u0, 3;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%smlBase, %%off;
    setp.eq.u32 %%p0, %%t, 0;
    @%%p0 st.shared.v2.f32 [%%addr], {%s, %s};

    shl.b32 %%u0, %%wid, 12; // * 4096
    shl.b32 %%u1, %%g, 9;    // * 512
    add.u32 %%u0, %%u0, %%u1;
    shl.b32 %%u1, %%t, 3;    // * 8
    add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%skvBase, %%off;
`, half, mReg, lReg)
		for d := 0; d < 8; d++ {
			fmt.Fprintf(b, "    st.shared.v2.f32 [%%addr + %d], {%%o%d, %%o%d};\n", d*32, d*4+oOff, d*4+oOff+1)
		}
		fmt.Fprintf(b, "    @!%%pHd128 bra %s_SYNC;\n", hlbl)
		for d := 8; d < 16; d++ {
			fmt.Fprintf(b, "    st.shared.v2.f32 [%%addr + %d], {%%o%d, %%o%d};\n", d*32, d*4+oOff, d*4+oOff+1)
		}
		fmt.Fprintf(b, `%s_SYNC:
    bar.sync 0;

    // All 4 warps merge 2 rows each in parallel (warp wid merges r = wid*2, wid*2+1)!
    shl.b32 %%r, %%wid, 1;
    mov.u32 %%c, 0;
%s_RLOOP:
    setp.ge.u32 %%p0, %%c, 2; @%%p0 bra %s_RDONE;
    add.u32 %%row, %%r, %%c;
    add.u32 %%u2, %%row, %d; // global row in 0..15
    setp.ge.u32 %%p0, %%u2, %%mCnt; @%%p0 bra %s_RNEXT;

    mov.f32 %%rm0, 0fFF7FFFFF; mov.f32 %%pSum0, 0f00000000;
    mov.f32 %%f0, 0f00000000; mov.f32 %%f1, 0f00000000; mov.f32 %%f2, 0f00000000; mov.f32 %%f3, 0f00000000;
    mov.u32 %%wp, 0;
%s_WLOOP:
    setp.ge.u32 %%p0, %%wp, 4; @%%p0 bra %s_WDONE;
    shl.b32 %%u0, %%wp, 3; add.u32 %%u0, %%u0, %%row; shl.b32 %%u0, %%u0, 3;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%smlBase, %%off;
    ld.shared.v2.f32 {%%mNew0, %%eOld0}, [%%addr]; // m_wp, l_wp
    setp.eq.f32 %%p1, %%eOld0, 0f00000000; @%%p1 bra %s_WNEXT;

    max.f32 %%mNew1, %%rm0, %%mNew0;
    sub.f32 %%tmp, %%rm0, %%mNew1; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%rm1, %%tmp;
    sub.f32 %%tmp, %%mNew0, %%mNew1; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eOld1, %%tmp;
    mul.f32 %%pSum0, %%pSum0, %%rm1; fma.rn.f32 %%pSum0, %%eOld0, %%eOld1, %%pSum0;
    mov.f32 %%rm0, %%mNew1;

    @%%pD shl.b32 %%u0, %%wp, 12;
    @%%pD shl.b32 %%u1, %%row, 9;
    @%%pD add.u32 %%u0, %%u0, %%u1;
    @%%pD shl.b32 %%u1, %%dIdx, 2;
    @%%pD add.u32 %%u0, %%u0, %%u1;
    @%%pD cvt.u64.u32 %%off, %%u0; @%%pD add.u64 %%addr, %%skvBase, %%off;
    @%%pD ld.shared.v4.f32 {%%f4, %%f5, %%f6, %%f7}, [%%addr];
    mul.f32 %%f0, %%f0, %%rm1; fma.rn.f32 %%f0, %%eOld1, %%f4, %%f0;
    mul.f32 %%f1, %%f1, %%rm1; fma.rn.f32 %%f1, %%eOld1, %%f5, %%f1;
    mul.f32 %%f2, %%f2, %%rm1; fma.rn.f32 %%f2, %%eOld1, %%f6, %%f2;
    mul.f32 %%f3, %%f3, %%rm1; fma.rn.f32 %%f3, %%eOld1, %%f7, %%f3;
%s_WNEXT:
    add.u32 %%wp, %%wp, 1; bra %s_WLOOP;

%s_WDONE:
    setp.gt.f32 %%p0, %%pSum0, 0f00000000;
    mov.f32 %%tmp, 0f00000000;
    @%%p0 div.rn.f32 %%tmp, 0f3F800000, %%pSum0;
    mul.f32 %%f0, %%f0, %%tmp; mul.f32 %%f1, %%f1, %%tmp;
    mul.f32 %%f2, %%f2, %%tmp; mul.f32 %%f3, %%f3, %%tmp;

    mul.wide.u32 %%off, %%u2, 4; add.u64 %%addr, %%sMetaBase, %%off;
    ld.shared.u32 %%u0, [%%addr];      // bTok
    ld.shared.u32 %%u1, [%%addr + 64]; // qh
    mad.lo.u32 %%u0, %%u0, %%qDim, 0;
    mad.lo.u32 %%u0, %%u1, %%hd, %%u0;
    add.u32 %%u0, %%u0, %%dIdx;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pdAttn, %%off;
    @%%pD st.global.v4.f32 [%%addr], {%%f0, %%f1, %%f2, %%f3};

%s_RNEXT:
    add.u32 %%c, %%c, 1; bra %s_RLOOP;
%s_RDONE:
`, hlbl, hlbl, hlbl, rowBase, hlbl, hlbl, hlbl, hlbl, hlbl, hlbl, hlbl, hlbl, hlbl, hlbl)
	}

	emitHalfMerge(0)
	b.WriteString("    setp.le.u32 %p0, %mCnt, 8; @%p0 bra " + pfx + "_EXIT;\n    bar.sync 0;\n")
	emitHalfMerge(1)
	b.WriteString(pfx + "_EXIT:\n    ret;\n}\n")
}
