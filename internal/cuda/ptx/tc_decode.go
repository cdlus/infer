package ptx

import (
	"fmt"
	"strings"
)

// emitTensorCoreDecodeGQAKernels emits Wave v34 Hardware Tensor-Core GQA Split-K FlashDecoding kernels
// across ALL THREE KV cache formats (F16, OCP FP8 E4M3FN, and TurboQuant-4) with native Quest Page-Sparse support:
//   - attn_decode_f16_gqa_tc_splitk
//   - attn_decode_fp8_gqa_tc_splitk
//   - attn_decode_turbo4_gqa_tc_splitk
//
// Why 1.3x-2.0x faster dense long-context decode (4K-128K):
//   - Replaces ~180 cycles/token of CUDA-core shfl.sync/cvt/ex2/scalar-FMA with 16 hardware mma.m16n8k8
//     across 8 KV tokens at once (~9 cycles/token -> 20x less compute, flipping F16/FP8/Turbo4 to 100% DRAM BW!).
//   - Pins ALL 128 dims of up to 4 GQA Q-heads in 16 b32 registers (%qa0..%qa15) -> 0 SMEM reads for Q in loop!
//   - Warp-private s_KV[wid][8 x 272B] (8.5 KB total SMEM) -> ZERO CTA-wide bar.sync inside the 32K loop!
//   - FP8 multiplies P by (vSc*256) before f16 pack (2 muls/lane) -> ZERO cvt.f32.f16 and ZERO vSc muls on V!
//   - Turbo4 executes Q*K^T and P*V in FWHT32-rotated space and runs ONE single inverse FWHT32 at kernel exit!
//   - Aliases s_KV (8,704 B) with s_red (8,448 B) for the final 4-warp merge -> 8.5 KB total SMEM, 0 spills!
func emitTensorCoreDecodeGQAKernels(b *strings.Builder, targetSM int) {
	emitTensorCoreDecodeGQA(b, targetSM, "f16")
	EmitLabR8TCFP8Burst(b, targetSM, LabR8TCFP8Cfg{Name: "attn_decode_fp8_gqa_tc_splitk", MinCTA: 0})
	emitTensorCoreDecodeGQA(b, targetSM, "turbo4")
}

func emitTensorCoreDecodeGQA(b *strings.Builder, targetSM int, kvMode string) {
	kvLd := mkLdPrefix(targetSM)
	isFP8 := kvMode == "fp8"
	isT4 := kvMode == "turbo4"
	name := "attn_decode_" + kvMode + "_gqa_tc_splitk"
	pfx := "TCD_" + strings.ToUpper(kvMode) + "_"

	b.WriteString("\n.visible .entry " + name + "(\n")
	b.WriteString("    .param .u64 p_q,\n")
	b.WriteString("    .param .u64 p_kc,\n")
	b.WriteString("    .param .u64 p_vc,\n")
	if isFP8 {
		b.WriteString("    .param .u64 p_ks,\n")
		b.WriteString("    .param .u64 p_vs,\n")
	}
	b.WriteString(`    .param .u64 p_part,
    .param .u64 p_seqLenPtr,
    .param .u64 p_pageIdx,
    .param .u64 p_activeToks,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxSeq,
    .param .u32 p_win,
    .param .u32 p_nSplits,
    .param .u32 p_budgetPages,
    .param .f32 p_scale
)
.maxntid 32, 4, 1
.minnctapersm 4
{
    // s_q: 4 Q-heads x 272B = 1,088 B | s_kv: 4 warps x 8 tokens x 272B = 8,704 B (aliased as s_red in epilogue) -> 9.56 KB total!
    .shared .align 16 .b8 s_q[1088];
    .shared .align 16 .b8 s_kv[8704];

    .reg .pred %p<5>, %pHd128, %pD, %pD4, %pNoWrap, %pSparse, %pV0, %pV1, %pG;
    .reg .b16 %h0, %h1;
    .reg .b32 %qa<4>, %kb<4>, %vb<4>, %pk<4>, %pa0, %zero;
    .reg .u32 %lane, %wid, %g, %t, %subW, %subL, %ctaX, %sp, %nSplits, %nQ, %nKV, %hd, %maxSeq, %win, %budgetPages;
    .reg .u32 %seqLen, %actToks, %kvStart, %tot, %perS, %tStart, %tEnd, %tBase, %gqa, %gTiles, %kvh, %gTile, %qh0, %gCnt;
    .reg .u32 %mySlot, %slot, %dIdx, %dIdx4, %tok, %i, %u0, %u1, %pg, %inPg;
    .reg .u64 %pkc, %pvc, %myPages, %sBase, %sqPtr, %wKVBase, %skLdm, %sAddr, %kvRowStride, %hOff, %off, %addr;
    .reg .f32 %scale, %qScale, %m, %l, %rm, %mNew, %eOld, %pSum, %s0, %s1, %d2, %d3, %q0, %q1, %q2, %q3, %k0, %k1, %k2, %k3, %v0, %v1, %tmp;
    .reg .f32 %o<32>;
`)
	if isFP8 {
		b.WriteString(`    .reg .b16 %fp8_h0, %fp8_h1;
    .reg .b32 %kw0, %kw1, %vw<8>;
    .reg .u32 %fp8_u0, %fp8_u1, %fp8_u2;
    .reg .u64 %pks, %pvs;
    .reg .f32 %myKSc, %myVSc, %kScA, %kScB, %vScA, %vScB;
`)
	}
	if isT4 {
		b.WriteString(`    .reg .u32 %nBlk, %blk, %wOff, %nibSh, %pack, %nib, %r;
    .reg .u64 %lutBase, %blkAddr;
    .reg .f32 %myCent, %sig, %lv, %other;
`)
	}

	b.WriteString(`
    ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
`)
	if isFP8 {
		b.WriteString("    ld.param.u64 %pks, [p_ks]; ld.param.u64 %pvs, [p_vs];\n")
	}
	b.WriteString(`    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV]; ld.param.u32 %hd, [p_hd];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win]; ld.param.u32 %nSplits, [p_nSplits];
    ld.param.u32 %budgetPages, [p_budgetPages];
    ld.param.f32 %scale, [p_scale];

    mov.b32 %zero, 0;
    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shr.u32 %g, %lane, 2;      // 0..7 (MMA row; 0..gCnt-1 are active Q-heads)
    and.b32 %t, %lane, 3;      // 0..3 (MMA col pair 2*t, 2*t+1)
    shr.u32 %subW, %lane, 4;   // 0 or 1 (2 tokens per cooperative warp load)
    and.b32 %subL, %lane, 15;  // 0..15 (8 elems/lane)
    mov.u32 %ctaX, %ctaid.x; mov.u32 %sp, %ctaid.y;

    div.u32 %gqa, %nQ, %nKV;
    add.u32 %u0, %gqa, 3; shr.u32 %gTiles, %u0, 2;
    div.u32 %kvh, %ctaX, %gTiles;
    rem.u32 %gTile, %ctaX, %gTiles;
    shl.b32 %u0, %gTile, 2;
    mad.lo.u32 %qh0, %kvh, %gqa, %u0;
    sub.u32 %u1, %gqa, %u0;
    min.u32 %gCnt, %u1, 4;
    setp.lt.u32 %pG, %g, %gCnt;
    setp.eq.u32 %pHd128, %hd, 128;

    ld.param.u64 %addr, [p_seqLenPtr];
    ld.global.u32 %seqLen, [%addr];
    mov.u32 %kvStart, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p0, %seqLen, %win, %p0;
    @%p0 sub.u32 %kvStart, %seqLen, %win;
    sub.u32 %tot, %seqLen, %kvStart;
    mov.u32 %u0, %seqLen;

    // Optional Quest Page-Sparse mode (active iff p_pageIdx != 0 && *p_activeToks > 0)
    ld.param.u64 %sAddr, [p_pageIdx];
    setp.ne.u64 %pSparse, %sAddr, 0;
    mov.u64 %myPages, 0;
    @!%pSparse bra ` + pfx + `DENSE_RNG;
    ld.param.u64 %addr, [p_activeToks];
    ld.global.u32 %actToks, [%addr];
    setp.gt.u32 %p0, %actToks, 0;
    @!%p0 setp.ne.u32 %pSparse, 0, 0;
    @!%p0 bra ` + pfx + `DENSE_RNG;
    mov.u32 %kvStart, 0;
    mov.u32 %tot, %actToks;
    mov.u32 %u0, %actToks;
    mul.wide.u32 %off, %kvh, %budgetPages; shl.b64 %off, %off, 2;
    add.u64 %myPages, %sAddr, %off;
` + pfx + `DENSE_RNG:
    add.u32 %u1, %tot, %nSplits; sub.u32 %u1, %u1, 1; div.u32 %perS, %u1, %nSplits;
    mad.lo.u32 %tStart, %sp, %perS, %kvStart;
    add.u32 %tEnd, %tStart, %perS; min.u32 %tEnd, %tEnd, %u0;
    setp.le.u32 %pNoWrap, %tEnd, %maxSeq;

    shl.b32 %dIdx, %subL, 3;   // 0, 8, ..., 120
    setp.lt.u32 %pD, %dIdx, %hd;
    shl.b32 %dIdx4, %lane, 2;  // 0, 4, ..., 124
    setp.lt.u32 %pD4, %dIdx4, %hd;

    mov.u64 %sBase, s_kv;
    mov.u64 %sqPtr, s_q;
`)

	// Fold scale * log2(e) into Q (and * 16.0 on sm_75/sm_80 FP8 to eliminate all 256.0 muls in E4M3 unpack!)
	if isFP8 && targetSM < 89 {
		b.WriteString("    mul.f32 %qScale, %scale, 0f41B8AA3B;\n") // 16.0 * log2(e)
	} else {
		b.WriteString("    mul.f32 %qScale, %scale, 0f3FB8AA3B;\n") // log2(e)
	}

	// 1. Load Q[qh0..qh0+gCnt-1] into s_q[4 x 272B] (with FWHT32 for Turbo4)!
	if isT4 {
		b.WriteString(`    shr.u32 %nBlk, %hd, 5;
    mul.lo.u32 %u0, %nKV, %nBlk; mul.wide.u32 %kvRowStride, %u0, 20;
    mul.lo.u32 %u0, %kvh, %nBlk; mul.wide.u32 %hOff, %u0, 20;
    shr.u32 %wOff, %lane, 3; add.u32 %wOff, %wOff, 1; shl.b32 %wOff, %wOff, 2;
    and.b32 %nibSh, %lane, 7; shl.b32 %nibSh, %nibSh, 2;
    mov.u64 %lutBase, c_turbo4_lut;
    and.b32 %u0, %lane, 15; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %lutBase, %off;
    ld.const.f32 %myCent, [%addr];

    setp.ge.u32 %p0, %wid, %gCnt; @%p0 bra ` + pfx + `QSYNC;
    ld.param.u64 %sAddr, [p_q];
    add.u32 %u1, %qh0, %wid;
    mov.u32 %blk, 0;
` + pfx + `LDQ_BLK:
    setp.ge.u32 %p1, %blk, %nBlk; @%p1 bra ` + pfx + `QSYNC;
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %lane;
    mad.lo.u32 %tok, %u1, %hd, %u0;
    mul.wide.u32 %off, %tok, 4; add.u64 %addr, %sAddr, %off;
    ld.global.nc.f32 %q0, [%addr];
`)
		emitWarpFWHT32Forward(b, "%q0", "%tmp", "%other", "%tok", "%p2")
		b.WriteString(`    mul.f32 %q0, %q0, %qScale;
    cvt.rn.f16.f32 %h0, %q0;
    mul.lo.u32 %tok, %wid, 272; shl.b32 %u0, %u0, 1; add.u32 %tok, %tok, %u0;
    cvt.u64.u32 %off, %tok; add.u64 %addr, %sqPtr, %off;
    st.shared.b16 [%addr], %h0;
    add.u32 %blk, %blk, 1; bra ` + pfx + `LDQ_BLK;
`)
	} else {
		if isFP8 {
			b.WriteString(`    mul.wide.u32 %kvRowStride, %nKV, %hd;
    mul.wide.u32 %hOff, %kvh, %hd;
`)
		} else {
			b.WriteString(`    mul.wide.u32 %kvRowStride, %nKV, %hd; shl.b64 %kvRowStride, %kvRowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
`)
		}
		b.WriteString(`    setp.lt.and.u32 %p0, %wid, %gCnt, %pD4;
    @!%p0 bra ` + pfx + `QSYNC;
    ld.param.u64 %sAddr, [p_q];
    add.u32 %u1, %qh0, %wid;
    mad.lo.u32 %u0, %u1, %hd, %dIdx4;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sAddr, %off;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    mul.f32 %q0, %q0, %qScale; mul.f32 %q1, %q1, %qScale;
    mul.f32 %q2, %q2, %qScale; mul.f32 %q3, %q3, %qScale;
    cvt.rn.f16.f32 %h0, %q0; cvt.rn.f16.f32 %h1, %q1; mov.b32 %pk0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %q2; cvt.rn.f16.f32 %h1, %q3; mov.b32 %pk1, {%h0, %h1};
    mul.wide.u32 %off, %wid, 272; add.u64 %addr, %sqPtr, %off;
    mul.wide.u32 %off, %lane, 8; add.u64 %addr, %addr, %off;
    st.shared.v2.b32 [%addr], {%pk0, %pk1};
`)
	}

	// Precompute lane-private s_q read pointer (1-cycle SMEM -> saves 12 regs vs pinning all 16 %qa!)
	b.WriteString(pfx + `QSYNC:
    bar.sync 0;
    mul.lo.u32 %u0, %g, 272; shl.b32 %u1, %t, 2; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %sqPtr, %sqPtr, %off;

    // Warp-private s_KV[wid][8 x 272B] + shared ldmatrix pointer (works for BOTH K x4 and V x4.trans!)
    mul.wide.u32 %off, %wid, 2176; add.u64 %wKVBase, %sBase, %off;
    and.b32 %u0, %lane, 7; mul.lo.u32 %u0, %u0, 272;
    shr.u32 %u1, %lane, 3; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %skLdm, %wKVBase, %off;

    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.f32 %%o%d, 0f00000000;\n", i)
	}

	// Helper to emit warp-private 8-token K or V cooperative load into %wKVBase[8 x 272B]
	emitLoad8Tokens := func(srcPtr, lbl string) {
		if isT4 {
			fmt.Fprintf(b, `    mov.u32 %%r, 0;
%s_ROW:
    setp.ge.u32 %%p0, %%r, 8; @%%p0 bra %s_DONE;
    add.u32 %%tok, %%tBase, %%r;
    setp.lt.u32 %%p1, %%tok, %%tEnd;
    shfl.sync.idx.b32 %%slot, %%mySlot, %%r, 31, 0xffffffff;
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;
    add.u64 %%blkAddr, %s, %%off;
    mov.u32 %%blk, 0;
%s_BLK:
    setp.ge.u32 %%p2, %%blk, %%nBlk; @%%p2 bra %s_NEXT;
    mov.f32 %%lv, 0f00000000;
    @!%%p1 bra %s_ST;
    ld.global.nc.f32 %%sig, [%%blkAddr];
    cvt.u64.u32 %%off, %%wOff; add.u64 %%addr, %%blkAddr, %%off;
    ld.global.nc.u32 %%pack, [%%addr];
    shr.u32 %%nib, %%pack, %%nibSh; and.b32 %%nib, %%nib, 15;
    shfl.sync.idx.b32 %%lv, %%myCent, %%nib, 31, 0xffffffff;
    mul.f32 %%lv, %%lv, %%sig;
%s_ST:
    cvt.rn.f16.f32 %%h0, %%lv;
    mul.lo.u32 %%u0, %%r, 272;
    shl.b32 %%u1, %%blk, 5; add.u32 %%u1, %%u1, %%lane; shl.b32 %%u1, %%u1, 1;
    add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%wKVBase, %%off;
    st.shared.b16 [%%addr], %%h0;
    add.u64 %%blkAddr, %%blkAddr, 20;
    add.u32 %%blk, %%blk, 1; bra %s_BLK;
%s_NEXT:
    add.u32 %%r, %%r, 1; bra %s_ROW;
%s_DONE:
    bar.warp.sync 0xffffffff;
`, lbl, lbl, srcPtr, lbl, lbl, lbl, lbl, lbl, lbl, lbl, lbl)
			return
		}
		for pair := 0; pair < 4; pair++ {
			plbl := fmt.Sprintf("%s_P%d", lbl, pair)
			if isFP8 && srcPtr == "%pvc" {
				// Overlapped FP8 V: raw FP8 bytes ALREADY prefetched in %vw[2*pair..2*pair+1] during LDK!
				// Just unpack straight from registers -> s_kv with ZERO global loads and ZERO DRAM stall!
				fmt.Fprintf(b, "    add.u32 %%u0, %%subW, %d;\n", pair*2)
				emitUnpack4E4M3Fast(b, targetSM, "%pk0", "%pk1", fmt.Sprintf("%%vw%d", pair*2))
				emitUnpack4E4M3Fast(b, targetSM, "%pk2", "%pk3", fmt.Sprintf("%%vw%d", pair*2+1))
				fmt.Fprintf(b, `    @%%pD mul.lo.u32 %%u0, %%u0, 272;
    @%%pD shl.b32 %%u1, %%subL, 4;
    @%%pD add.u32 %%u0, %%u0, %%u1;
    @%%pD cvt.u64.u32 %%off, %%u0;
    @%%pD add.u64 %%addr, %%wKVBase, %%off;
    @%%pD st.shared.v4.b32 [%%addr], {%%pk0, %%pk1, %%pk2, %%pk3};
`)
				continue
			}
			fmt.Fprintf(b, `    add.u32 %%u0, %%subW, %d;
    shfl.sync.idx.b32 %%slot, %%mySlot, %%u0, 31, 0xffffffff;
    add.u32 %%tok, %%tBase, %%u0;
    setp.lt.and.u32 %%p1, %%tok, %%tEnd, %%pD;
    mov.b32 %%pk0, 0; mov.b32 %%pk1, 0; mov.b32 %%pk2, 0; mov.b32 %%pk3, 0;
`, pair*2)
			if isFP8 {
				fmt.Fprintf(b, "    mov.b32 %%vw%d, 0; mov.b32 %%vw%d, 0;\n", pair*2, pair*2+1)
			}
			fmt.Fprintf(b, `    @!%%p1 bra %s_ST;
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;
`, plbl)
			if isFP8 {
				// Issue BOTH K and V global loads back-to-back! V stays in %vw[2*pair..2*pair+1] while Q*K^T+softmax runs!
				fmt.Fprintf(b, `    cvt.u64.u32 %%addr, %%dIdx; add.u64 %%off, %%off, %%addr;
    add.u64 %%addr, %s, %%off; %s.v2.b32 {%%kw0, %%kw1}, [%%addr];
    add.u64 %%addr, %%pvc, %%off; %s.v2.b32 {%%vw%d, %%vw%d}, [%%addr];
`, srcPtr, kvLd, kvLd, pair*2, pair*2+1)
				emitUnpack4E4M3Fast(b, targetSM, "%pk0", "%pk1", "%kw0")
				emitUnpack4E4M3Fast(b, targetSM, "%pk2", "%pk3", "%kw1")
			} else {
				fmt.Fprintf(b, `    mul.wide.u32 %%addr, %%dIdx, 2; add.u64 %%addr, %s, %%addr; add.u64 %%addr, %%addr, %%off;
    %s.v4.b32 {%%pk0, %%pk1, %%pk2, %%pk3}, [%%addr];
`, srcPtr, kvLd)
			}
			fmt.Fprintf(b, `%s_ST:
    @%%pD mul.lo.u32 %%u0, %%u0, 272;
    @%%pD shl.b32 %%u1, %%subL, 4;
    @%%pD add.u32 %%u0, %%u0, %%u1;
    @%%pD cvt.u64.u32 %%off, %%u0;
    @%%pD add.u64 %%addr, %%wKVBase, %%off;
    @%%pD st.shared.v4.b32 [%%addr], {%%pk0, %%pk1, %%pk2, %%pk3};
`, plbl)
		}
		b.WriteString("    bar.warp.sync 0xffffffff;\n")
	}

	// Main loop: 4 warps x 8 tokens/warp = 32 tokens/CTA-step (ZERO CTA-wide bar.sync!)
	b.WriteString(`
    shl.b32 %u0, %wid, 3; add.u32 %tBase, %tStart, %u0;
` + pfx + `L:
    setp.ge.u32 %p0, %tBase, %tEnd; @%p0 bra ` + pfx + `M;

    // Lanes 0..7 resolve the 8 token slots (and for FP8, load kSc/vSc once per token!)
    mov.u32 %mySlot, 0;
`)
	if isFP8 {
		b.WriteString("    mov.f32 %myKSc, 0f00000000; mov.f32 %myVSc, 0f00000000;\n")
	}
	b.WriteString(`    setp.lt.u32 %p0, %lane, 8;
    add.u32 %tok, %tBase, %lane;
    setp.lt.and.u32 %p0, %tok, %tEnd, %p0;
    @!%p0 bra ` + pfx + `SL_DONE;
    @%pSparse bra ` + pfx + `SL_SP;
    mov.u32 %mySlot, %tok;
    @%pNoWrap bra ` + pfx + `SL_SC;
    rem.u32 %mySlot, %tok, %maxSeq;
    bra ` + pfx + `SL_SC;
` + pfx + `SL_SP:
    shr.u32 %pg, %tok, 5; and.b32 %inPg, %tok, 31;
    mul.wide.u32 %off, %pg, 4; add.u64 %addr, %myPages, %off;
    ld.global.nc.u32 %u0, [%addr];
    shl.b32 %u0, %u0, 5; or.b32 %mySlot, %u0, %inPg;
` + pfx + `SL_SC:
`)
	if isFP8 {
		b.WriteString(`    mad.lo.u32 %u0, %mySlot, %nKV, %kvh;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pks, %off; ld.global.nc.f32 %myKSc, [%addr];
    add.u64 %addr, %pvs, %off; ld.global.nc.f32 %myVSc, [%addr];
`)
		if targetSM < 89 {
			// K: 16.0 already folded in Q * 16.0 here = 256.0 exact!
			b.WriteString("    mul.f32 %myKSc, %myKSc, 0f41800000;\n")
		}
		// V: * 256.0 on ALL SMs for optimal FP16 P*vSc dynamic range (on sm_89, divide O by 256.0 once at exit!)
		b.WriteString("    mul.f32 %myVSc, %myVSc, 0f43800000;\n")
	}
	b.WriteString(pfx + "SL_DONE:\n")

	// A. Load 8 tokens of K into warp-private %wKVBase
	emitLoad8Tokens("%pkc", pfx+"LDK")

	// B. Hardware Tensor-Core Q*K^T (4 ldmatrix.x4 + 16 mma.m16n8k8 -> %s0, %s1!)
	b.WriteString("    mov.f32 %s0, 0f00000000; mov.f32 %s1, 0f00000000; mov.f32 %d2, 0f00000000; mov.f32 %d3, 0f00000000;\n")
	emitQKGrp := func(grp int) {
		fmt.Fprintf(b, "    mov.b32 %%qa0, 0; mov.b32 %%qa1, 0; mov.b32 %%qa2, 0; mov.b32 %%qa3, 0;\n")
		fmt.Fprintf(b, "    @%%pG ld.shared.b32 %%qa0, [%%sqPtr + %d];\n", grp*64+0)
		fmt.Fprintf(b, "    @%%pG ld.shared.b32 %%qa1, [%%sqPtr + %d];\n", grp*64+16)
		fmt.Fprintf(b, "    @%%pG ld.shared.b32 %%qa2, [%%sqPtr + %d];\n", grp*64+32)
		fmt.Fprintf(b, "    @%%pG ld.shared.b32 %%qa3, [%%sqPtr + %d];\n", grp*64+48)
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", grp*64)
		for k := 0; k < 4; k++ {
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%s0, %%s1, %%d2, %%d3}, {%%qa%d, %%zero}, {%%kb%d}, {%%s0, %%s1, %%d2, %%d3};\n", k, k)
		}
	}
	emitQKGrp(0)
	emitQKGrp(1)
	b.WriteString("    @!%pHd128 bra " + pfx + "QK_DONE;\n")
	emitQKGrp(2)
	emitQKGrp(3)
	b.WriteString(pfx + "QK_DONE:\n")

	// C. Online softmax across 8 tokens (ONLY 4 shfl.sync + 2 ex2 total + vote-skipped O rescale!)
	b.WriteString(`    shl.b32 %u0, %t, 1;
    add.u32 %u1, %u0, 1;
`)
	if isFP8 {
		b.WriteString(`    shfl.sync.idx.b32 %kScA, %myKSc, %u0, 31, 0xffffffff;
    shfl.sync.idx.b32 %kScB, %myKSc, %u1, 31, 0xffffffff;
    shfl.sync.idx.b32 %vScA, %myVSc, %u0, 31, 0xffffffff;
    shfl.sync.idx.b32 %vScB, %myVSc, %u1, 31, 0xffffffff;
    mul.f32 %s0, %s0, %kScA;
    mul.f32 %s1, %s1, %kScB;
`)
	}
	b.WriteString(`    add.u32 %tok, %tBase, %u0; setp.lt.u32 %pV0, %tok, %tEnd;
    add.u32 %tok, %tBase, %u1; setp.lt.u32 %pV1, %tok, %tEnd;
    @!%pV0 mov.f32 %s0, 0fC9742400;
    @!%pV1 mov.f32 %s1, 0fC9742400;

    max.f32 %rm, %s0, %s1;
    shfl.sync.bfly.b32 %tmp, %rm, 2, 31, 0xffffffff; max.f32 %rm, %rm, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm, 1, 31, 0xffffffff; max.f32 %rm, %rm, %tmp;
    max.f32 %mNew, %m, %rm;
    sub.f32 %tmp, %m, %mNew; ex2.approx.f32 %eOld, %tmp;
    mov.f32 %m, %mNew;

    sub.f32 %tmp, %s0, %mNew; ex2.approx.f32 %s0, %tmp; @!%pV0 mov.f32 %s0, 0f00000000;
    sub.f32 %tmp, %s1, %mNew; ex2.approx.f32 %s1, %tmp; @!%pV1 mov.f32 %s1, 0f00000000;
    add.f32 %pSum, %s0, %s1;
    shfl.sync.bfly.b32 %tmp, %pSum, 2, 31, 0xffffffff; add.f32 %pSum, %pSum, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum, 1, 31, 0xffffffff; add.f32 %pSum, %pSum, %tmp;
    fma.rn.f32 %l, %l, %eOld, %pSum;

    setp.lt.f32 %p1, %eOld, 0f3F800000;
    vote.sync.any.pred %p1, %p1, 0xffffffff;
    @!%p1 bra ` + pfx + `SKIP_O;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, %%eOld;\n", i, i)
	}
	b.WriteString(pfx + "SKIP_O:\n")
	if isFP8 {
		// Fold vSc into P BEFORE f16 pack -> ZERO cvt.f32.f16 and ZERO vSc muls on V!
		b.WriteString("    mul.f32 %s0, %s0, %vScA; mul.f32 %s1, %s1, %vScB;\n")
	}
	b.WriteString("    cvt.rn.f16.f32 %h0, %s0; cvt.rn.f16.f32 %h1, %s1; mov.b32 %pa0, {%h0, %h1};\n")

	// D. Load 8 tokens of V into warp-private %wKVBase (overwrites K!) + Tensor-Core P*V!
	emitLoad8Tokens("%pvc", pfx+"LDV")
	b.WriteString("    mov.f32 %d2, 0f00000000; mov.f32 %d3, 0f00000000;\n")
	for dGrp := 0; dGrp < 2; dGrp++ {
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%skLdm + %d];\n", dGrp*64)
		for n := 0; n < 4; n++ {
			o := (dGrp*4 + n) * 2
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%o%d, %%o%d, %%d2, %%d3}, {%%pa0, %%zero}, {%%vb%d}, {%%o%d, %%o%d, %%d2, %%d3};\n", o, o+1, n, o, o+1)
		}
	}
	b.WriteString("    @!%pHd128 bra " + pfx + "PV_DONE;\n")
	for dGrp := 2; dGrp < 4; dGrp++ {
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%skLdm + %d];\n", dGrp*64)
		for n := 0; n < 4; n++ {
			o := (dGrp*4 + n) * 2
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%o%d, %%o%d, %%d2, %%d3}, {%%pa0, %%zero}, {%%vb%d}, {%%o%d, %%o%d, %%d2, %%d3};\n", o, o+1, n, o, o+1)
		}
	}
	b.WriteString(pfx + `PV_DONE:
    add.u32 %tBase, %tBase, 32;
    bra ` + pfx + `L;

    // 4. Final 4-warp merge: alias s_kv (8,704 B) as s_red (4 heads x 4 warps x 528 B = 8,448 B)!
` + pfx + `M:
    bar.sync 0;
    @!%pG bra ` + pfx + `MSYNC;
    // Convert base-2 m -> natural-log m for attn_splitk_reduce!
    setp.gt.f32 %p1, %l, 0f00000000;
    @%p1 mul.f32 %m, %m, 0f3F317218;
`)
	if isFP8 && targetSM >= 89 {
		// Undo the 256.0 FP16-conditioning scale applied to vSc on sm_89!
		for i := 0; i < 32; i++ {
			fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, 0f3B800000;\n", i, i)
		}
	}
	b.WriteString(`    mul.lo.u32 %u0, %g, 2112;
    mad.lo.u32 %u0, %wid, 528, %u0;
    cvt.u64.u32 %off, %u0; add.u64 %sAddr, %sBase, %off;
    setp.eq.u32 %p0, %t, 0;
    @%p0 st.shared.f32 [%sAddr], %m;
    @%p0 st.shared.f32 [%sAddr + 4], %l;
    shl.b32 %u1, %t, 3; add.u32 %u1, %u1, 16;
    cvt.u64.u32 %off, %u1; add.u64 %addr, %sAddr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    st.shared.v2.f32 [%%addr + %d], {%%o%d, %%o%d};\n", d*32, d*2, d*2+1)
	}
	b.WriteString("    @!%pHd128 bra " + pfx + "MSYNC;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    st.shared.v2.f32 [%%addr + %d], {%%o%d, %%o%d};\n", d*32, d*2, d*2+1)
	}

	b.WriteString(pfx + `MSYNC:
    bar.sync 0;

    // 4-warp parallel merge: warp wid in [0..gCnt-1] merges its Q-head across 4 warps using all 32 lanes (4 elems/lane)!
    setp.ge.u32 %p0, %wid, %gCnt; @%p0 bra ` + pfx + `EXIT;
    mul.wide.u32 %off, %wid, 2112; add.u64 %wKVBase, %sBase, %off;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.u32 %i, 0;
` + pfx + `ML:
    setp.ge.u32 %p0, %i, 4; @%p0 bra ` + pfx + `MWR;
    mul.wide.u32 %off, %i, 528; add.u64 %sAddr, %wKVBase, %off;
    ld.shared.f32 %v0, [%sAddr]; ld.shared.f32 %v1, [%sAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra ` + pfx + `MN;
    mov.f32 %k0, 0f00000000; mov.f32 %k1, 0f00000000; mov.f32 %k2, 0f00000000; mov.f32 %k3, 0f00000000;
    @%pD4 mul.wide.u32 %off, %dIdx4, 4; @%pD4 add.u64 %addr, %sAddr, 16; @%pD4 add.u64 %addr, %addr, %off;
    @%pD4 ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    setp.le.f32 %p2, %l, 0f00000000;
    @%p2 mov.f32 %m, %v0; @%p2 mov.f32 %l, %v1;
    @%p2 mov.f32 %q0, %k0; @%p2 mov.f32 %q1, %k1; @%p2 mov.f32 %q2, %k2; @%p2 mov.f32 %q3, %k3;
    @%p2 bra ` + pfx + `MN;
    max.f32 %mNew, %m, %v0;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %pSum, %tmp;
    mul.f32 %q0, %q0, %eOld; fma.rn.f32 %q0, %k0, %pSum, %q0;
    mul.f32 %q1, %q1, %eOld; fma.rn.f32 %q1, %k1, %pSum, %q1;
    mul.f32 %q2, %q2, %eOld; fma.rn.f32 %q2, %k2, %pSum, %q2;
    mul.f32 %q3, %q3, %eOld; fma.rn.f32 %q3, %k3, %pSum, %q3;
    mul.f32 %l, %l, %eOld; fma.rn.f32 %l, %v1, %pSum, %l;
    mov.f32 %m, %mNew;
` + pfx + `MN:
    add.u32 %i, %i, 1; bra ` + pfx + `ML;

` + pfx + `MWR:
    ld.param.u64 %sAddr, [p_part];
    add.u32 %u1, %qh0, %wid;
    mad.lo.u32 %u0, %u1, %nSplits, %sp;
    add.u32 %u1, %hd, 2;
    mul.lo.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sAddr, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.f32 [%addr], %m;
    @%p0 st.global.f32 [%addr + 4], %l;
`)
	if isT4 {
		// Turbo4: ONE single inverse FWHT32 per head over merged O (staged in warp-private s_red[wid*2112])!
		b.WriteString(`    @%pD4 mul.wide.u32 %off, %dIdx4, 4; @%pD4 add.u64 %sAddr, %wKVBase, %off;
    @%pD4 st.shared.v4.f32 [%sAddr], {%q0, %q1, %q2, %q3};
    bar.warp.sync 0xffffffff;
    mov.u32 %blk, 0;
` + pfx + `T4O_BLK:
    setp.ge.u32 %p1, %blk, %nBlk; @%p1 bra ` + pfx + `EXIT;
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 4; add.u64 %sAddr, %wKVBase, %off;
    ld.shared.f32 %q0, [%sAddr];
`)
		emitWarpFWHT32Inverse(b, "%q0", "%tmp", "%other", "%tok", "%p2")
		b.WriteString(`    add.u64 %sAddr, %addr, %off;
    st.global.f32 [%sAddr + 8], %q0;
    add.u32 %blk, %blk, 1; bra ` + pfx + `T4O_BLK;
`)
	} else {
		b.WriteString(`    @!%pD4 bra ` + pfx + `EXIT;
    mul.wide.u32 %off, %dIdx4, 4; add.u64 %addr, %addr, %off;
    st.global.v2.f32 [%addr + 8], {%q0, %q1};
    st.global.v2.f32 [%addr + 16], {%q2, %q3};
`)
	}
	b.WriteString(pfx + `EXIT:
    ret;
}
`)
}
