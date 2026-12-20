package ptx

import (
	"fmt"
	"strings"
)

// emitFlashAttn2GQAKernels emits Wave v33 GQA-Packed Tensor-Core FlashAttention-2 prefill kernels
// across ALL THREE KV cache formats (F16, OCP FP8 E4M3FN, and TurboQuant-4):
//   - attn_prefill_f16_gqa_tc
//   - attn_prefill_fp8_gqa_tc
//   - attn_prefill_turbo4_gqa_tc
//
// Key Architecture (4x less K/V DRAM traffic + 4x less causal diagonal waste + 10x-18x faster FP8/Turbo4 prefill!):
//   - Packs 4 GQA query heads x 16 query tokens = 64 query rows per CTA (row r = (tok = qBase + r/4, qh = qh0 + r%4)).
//   - All 4 GQA query heads share ONE single 32-token K/V tile load (and FP8/Turbo4 dequant!) in s_KV[32 x 272B].
//   - Grid: (nKV * (gqa/4), ceil(B/16), 1), Block: (128, 1, 1) (4 warps, 16 rows/warp = exact mma.m16n8k8 / m16n8k16 M=16!).
//   - Requires: gqa >= 4 && gqa%4 == 0 && (hd == 64 || hd == 128).
func emitFlashAttn2GQAKernels(b *strings.Builder, targetSM int) {
	emitFlashAttn2GQATC(b, targetSM, "f16")
	emitFlashAttn2GQATC(b, targetSM, "fp8")
	emitFlashAttn2GQATC(b, targetSM, "turbo4")
}

func emitFlashAttn2GQATC(b *strings.Builder, targetSM int, kvMode string) {
	sm80 := targetSM >= 80
	isFP8 := kvMode == "fp8"
	isT4 := kvMode == "turbo4"
	name := "attn_prefill_" + kvMode + "_gqa_tc"
	pfx := "FAGQA_" + strings.ToUpper(kvMode) + "_"

	b.WriteString("\n.visible .entry " + name + "(\n")
	b.WriteString("    .param .u64 p_q,\n")
	b.WriteString("    .param .u64 p_kc,\n")
	b.WriteString("    .param .u64 p_vc,\n")
	if isFP8 {
		b.WriteString("    .param .u64 p_ks,\n")
		b.WriteString("    .param .u64 p_vs,\n")
	}
	b.WriteString(`    .param .u64 p_out,
    .param .u32 p_startPos,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxSeq,
    .param .u32 p_win,
    .param .f32 p_scale,
    .param .f32 p_softcap,
    .param .u32 p_B,
    .param .u32 p_outF16
)
.maxntid 128, 1, 1
.minnctapersm 2
{
    .shared .align 16 .b32 s_Q[4352];  // 64 rows x 272B = 17,408 B (also reused for Turbo4 O inverse FWHT!)
    .shared .align 16 .b32 s_KV[2176]; // 32 rows x 272B =  8,704 B (reused for K then V -> 25.5 KB total = 2 CTAs/SM!)

    .reg .pred %p<6>, %pR0, %pR1, %pHd128, %pCap, %pMask, %pOutF16, %pNoWrap, %pInt, %pNext;
    .reg .b16 %h0, %h1;
    .reg .b32 %qa<4>, %kb<4>, %vb<4>, %pa<8>, %pk<4>, %sh<8>, %oh<32>, %eOldH;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %ctaX, %gTiles, %gTile, %qh0, %qhR0, %qhR1, %qBase, %B, %outF16, %nQ, %nKV, %hd, %maxSeq, %win, %startPos, %gqa, %kvh;
    .reg .u32 %row0, %row1, %kvEnd0, %kvEnd1, %kvStart0, %kvStart1, %minStart, %maxEnd, %wKvEndMin, %wKvStartMax, %tTile, %tNext, %r, %r0, %c, %ldT, %slot, %u0, %u1, %kPos;
    .reg .u64 %pq, %pkc, %pvc, %pout, %off, %addr, %sqBase, %skvBase, %skvWrBase, %sqLdm, %skLdm, %svLdm, %rowStride, %hOff, %qStride, %oStride;
    .reg .f32 %scale, %qScale, %softcap, %m0, %m1, %l0, %l1, %rm0, %rm1, %mNew0, %mNew1, %eOld0, %eOld1, %pSum0, %pSum1, %tmp, %invL0, %invL1;
    .reg .f32 %s<16>, %f<8>;
`)
	if isFP8 {
		b.WriteString(`    .reg .b16 %fp8_h0, %fp8_h1;
    .reg .b32 %kw<8>, %sc2, %hp23;
    .reg .u32 %fp8_u0, %fp8_u1, %fp8_u2;
    .reg .u64 %pks, %pvs;
    .reg .f32 %kvSc<4>;
`)
	} else if !isT4 {
		b.WriteString("    .reg .b32 %vk<16>;\n")
	}
	if isT4 {
		b.WriteString(`    .reg .u32 %nBlk, %blk, %wOff, %nibSh, %pack, %nib, %rLoc;
    .reg .u64 %lutBase, %blkAddr;
    .reg .f32 %myCent, %sig, %lv, %other;
`)
	}

	b.WriteString(`
    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
`)
	if isFP8 {
		b.WriteString("    ld.param.u64 %pks, [p_ks]; ld.param.u64 %pvs, [p_vs];\n")
	}
	b.WriteString(`    ld.param.u64 %pout, [p_out];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win];
    ld.param.f32 %scale, [p_scale]; ld.param.f32 %softcap, [p_softcap]; ld.param.u32 %B, [p_B];
    ld.param.u32 %outF16, [p_outF16]; setp.ne.u32 %pOutF16, %outF16, 0;

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;   // 0..3
    and.b32 %lane, %tidx, 31; // 0..31
    shr.u32 %g, %lane, 2;     // 0..7
    and.b32 %t, %lane, 3;     // 0..3

    // GQA-Packed CTA mapping: ctaid.x = kvh * (gqa/4) + gTile; ctaid.y = reversed 16-token query tile!
    mov.u32 %ctaX, %ctaid.x;
    div.u32 %gqa, %nQ, %nKV;
    shr.u32 %gTiles, %gqa, 2;
    div.u32 %kvh, %ctaX, %gTiles;
    rem.u32 %gTile, %ctaX, %gTiles;
    shl.b32 %u0, %gTile, 2;
    mad.lo.u32 %qh0, %kvh, %gqa, %u0;

    mov.u32 %u0, %nctaid.y; sub.u32 %u0, %u0, 1; mov.u32 %u1, %ctaid.y; sub.u32 %u0, %u0, %u1;
    shl.b32 %qBase, %u0, 4; // *16 query tokens/CTA (16 tokens x 4 Q-heads = 64 rows!)

    setp.eq.u32 %pHd128, %hd, 128;
    setp.gt.f32 %pCap, %softcap, 0f00000000;

    // Warp row mapping: r0 = wid*16 + g -> tok0 = qBase + (r0 >> 2), qhR0 = qh0 + (r0 & 3)
    //                   r1 = r0 + 8     -> tok1 = qBase + (r1 >> 2), qhR1 = qh0 + (r1 & 3)
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g;
    shr.u32 %u1, %u0, 2; add.u32 %row0, %qBase, %u1;
    and.b32 %u1, %u0, 3; add.u32 %qhR0, %qh0, %u1;
    add.u32 %u0, %u0, 8;
    shr.u32 %u1, %u0, 2; add.u32 %row1, %qBase, %u1;
    and.b32 %u1, %u0, 3; add.u32 %qhR1, %qh0, %u1;
    setp.lt.u32 %pR0, %row0, %B;
    setp.lt.u32 %pR1, %row1, %B;

    // Per-row causal [kvStart, kvEnd)
    add.u32 %kvEnd0, %startPos, %row0; add.u32 %kvEnd0, %kvEnd0, 1;
    add.u32 %kvEnd1, %startPos, %row1; add.u32 %kvEnd1, %kvEnd1, 1;
    mov.u32 %kvStart0, 0; mov.u32 %kvStart1, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p1, %kvEnd0, %win, %p0; @%p1 sub.u32 %kvStart0, %kvEnd0, %win;
    setp.gt.and.u32 %p1, %kvEnd1, %win, %p0; @%p1 sub.u32 %kvStart1, %kvEnd1, %win;

    // CTA-wide KV range [minStart, maxEnd) + warp-uniform interior bounds [wKvStartMax, wKvEndMin)
    add.u32 %u0, %qBase, 16; min.u32 %u0, %u0, %B; add.u32 %maxEnd, %startPos, %u0;
    setp.le.u32 %pNoWrap, %maxEnd, %maxSeq;
    add.u32 %u0, %startPos, %qBase; add.u32 %u0, %u0, 1;
    mov.u32 %minStart, 0;
    setp.gt.and.u32 %p1, %u0, %win, %p0; @%p1 sub.u32 %minStart, %u0, %win;

    // Warp wid owns 16 rows = 4 query tokens [qBase + wid*4 .. qBase + wid*4 + 3]
    shl.b32 %u0, %wid, 2; add.u32 %u0, %qBase, %u0;
    add.u32 %wKvEndMin, %startPos, %u0; add.u32 %wKvEndMin, %wKvEndMin, 1;
    add.u32 %u1, %wKvEndMin, 3;
    mov.u32 %wKvStartMax, 0;
    setp.gt.and.u32 %p1, %u1, %win, %p0; @%p1 sub.u32 %wKvStartMax, %u1, %win;

    mov.f32 %qScale, %scale;
    @!%pCap mul.f32 %qScale, %qScale, 0f3FB8AA3B;

    mov.u64 %sqBase, s_Q; mov.u64 %skvBase, s_KV;
    mul.wide.u32 %qStride, %nQ, %hd; shl.b64 %qStride, %qStride, 2;
    mov.u64 %oStride, %qStride; @%pOutF16 shr.b64 %oStride, %oStride, 1;
`)
	if isT4 {
		b.WriteString(`    shr.u32 %nBlk, %hd, 5;
    mul.lo.u32 %u0, %nKV, %nBlk; mul.wide.u32 %rowStride, %u0, 20;
    mul.lo.u32 %u0, %kvh, %nBlk; mul.wide.u32 %hOff, %u0, 20;
    shr.u32 %wOff, %lane, 3; add.u32 %wOff, %wOff, 1; shl.b32 %wOff, %wOff, 2;
    and.b32 %nibSh, %lane, 7; shl.b32 %nibSh, %nibSh, 2;
    mov.u64 %lutBase, c_turbo4_lut;
    and.b32 %u0, %lane, 15; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %lutBase, %off;
    ld.const.f32 %myCent, [%addr];

    // 1. Turbo4: Cooperatively load Q[16 toks x 4 Q-heads], rotate via FWHT32, store FP16 into s_Q[64 x 272B]!
    mov.u32 %r, %wid;
` + pfx + `LDQ_ROW:
    setp.ge.u32 %p0, %r, 64; @%p0 bra ` + pfx + `LDQ_DONE;
    shr.u32 %u0, %r, 2; add.u32 %u0, %qBase, %u0; // tok
    and.b32 %u1, %r, 3; add.u32 %u1, %qh0, %u1;   // qh
    setp.lt.u32 %p1, %u0, %B;
    mov.u32 %blk, 0;
` + pfx + `LDQ_BLK:
    setp.ge.u32 %p2, %blk, %nBlk; @%p2 bra ` + pfx + `LDQ_NEXT;
    mov.f32 %f0, 0f00000000;
    @!%p1 bra ` + pfx + `LDQ_ROT;
    cvt.u64.u32 %off, %u0; mul.lo.u64 %off, %off, %qStride;
    shl.b32 %ldT, %blk, 5; add.u32 %ldT, %ldT, %lane;
    mad.lo.u32 %slot, %u1, %hd, %ldT;
    mul.wide.u32 %addr, %slot, 4; add.u64 %addr, %pq, %addr; add.u64 %addr, %addr, %off;
    ld.global.nc.f32 %f0, [%addr];
` + pfx + `LDQ_ROT:
`)
		emitWarpFWHT32Forward(b, "%f0", "%tmp", "%other", "%ldT", "%p2")
		b.WriteString(`    mul.f32 %f0, %f0, %qScale;
    cvt.rn.f16.f32 %h0, %f0;
    mul.lo.u32 %ldT, %r, 272;
    shl.b32 %slot, %blk, 5; add.u32 %slot, %slot, %lane; shl.b32 %slot, %slot, 1;
    add.u32 %ldT, %ldT, %slot; cvt.u64.u32 %off, %ldT; add.u64 %addr, %sqBase, %off;
    st.shared.b16 [%addr], %h0;
    add.u32 %blk, %blk, 1; bra ` + pfx + `LDQ_BLK;
` + pfx + `LDQ_NEXT:
    add.u32 %r, %r, 4; bra ` + pfx + `LDQ_ROW;
` + pfx + `LDQ_DONE:
    bar.sync 0;
`)
	} else {
		if isFP8 {
			b.WriteString(`    mul.wide.u32 %rowStride, %nKV, %hd;
    mul.wide.u32 %hOff, %kvh, %hd;
`)
		} else {
			b.WriteString(`    mul.wide.u32 %rowStride, %nKV, %hd; shl.b64 %rowStride, %rowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
`)
		}
		b.WriteString(`
    // 1. Cooperatively load Q[qBase..qBase+15, qh0..qh0+3, 0..hd-1] (FP32 -> FP16) into s_Q[64 x 272B]!
    shr.u32 %r, %tidx, 4;    // 0..7
    and.b32 %c, %tidx, 15;   // 0..15
    shl.b32 %u1, %c, 3;      // elem offset (0, 8, ..., 120)
    setp.lt.u32 %p3, %u1, %hd;
` + pfx + `LDQ:
    setp.ge.u32 %p0, %r, 64; @%p0 bra ` + pfx + `LDQ_DONE;
    shr.u32 %u0, %r, 2; add.u32 %u0, %qBase, %u0; // tok
    setp.lt.u32 %p1, %u0, %B;
    setp.lt.and.u32 %p2, %u1, %hd, %p1;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0; mov.b32 %pk2, 0; mov.b32 %pk3, 0;
    @!%p2 bra ` + pfx + `LDQ_ST;
    cvt.u64.u32 %off, %u0; mul.lo.u64 %off, %off, %qStride;
    and.b32 %ldT, %r, 3; add.u32 %ldT, %qh0, %ldT;
    mad.lo.u32 %ldT, %ldT, %hd, %u1;
    mul.wide.u32 %addr, %ldT, 4; add.u64 %addr, %pq, %addr; add.u64 %addr, %addr, %off;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%addr + 16];
    mul.f32 %f0, %f0, %qScale; mul.f32 %f1, %f1, %qScale; mul.f32 %f2, %f2, %qScale; mul.f32 %f3, %f3, %qScale;
    mul.f32 %f4, %f4, %qScale; mul.f32 %f5, %f5, %qScale; mul.f32 %f6, %f6, %qScale; mul.f32 %f7, %f7, %qScale;
    cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %pk0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f2; cvt.rn.f16.f32 %h1, %f3; mov.b32 %pk1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %pk2, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f6; cvt.rn.f16.f32 %h1, %f7; mov.b32 %pk3, {%h0, %h1};
` + pfx + `LDQ_ST:
    @%p3 mul.lo.u32 %u0, %r, 272;
    @%p3 shl.b32 %ldT, %c, 4;
    @%p3 add.u32 %u0, %u0, %ldT;
    @%p3 cvt.u64.u32 %off, %u0;
    @%p3 add.u64 %addr, %sqBase, %off;
    @%p3 st.shared.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
    add.u32 %r, %r, 8; bra ` + pfx + `LDQ;
` + pfx + `LDQ_DONE:
    bar.sync 0;
`)
	}

	// Precompute ldmatrix shared pointers (m16n8k8 on sm_75, m16n8k16 on sm_80+)
	if sm80 {
		b.WriteString(`
    shl.b32 %u0, %wid, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    mul.lo.u32 %u0, %u0, 272; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %sqLdm, %sqBase, %off;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    mul.lo.u32 %u0, %u0, 272; shr.u32 %u1, %lane, 3; and.b32 %u1, %u1, 1; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %skLdm, %skvBase, %off;

    and.b32 %u0, %lane, 15; mul.lo.u32 %u0, %u0, 272;
    shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %svLdm, %skvBase, %off;
`)
	} else {
		b.WriteString(`
    shl.b32 %u0, %wid, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 272; add.u64 %sqLdm, %sqBase, %off;

    mul.wide.u32 %off, %lane, 272; add.u64 %skLdm, %skvBase, %off;

    and.b32 %u0, %lane, 7; mul.lo.u32 %u0, %u0, 272;
    shr.u32 %u1, %lane, 3; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %svLdm, %skvBase, %off;
`)
	}

	b.WriteString(`
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %m1, 0fFF7FFFFF;
    mov.f32 %l0, 0f00000000; mov.f32 %l1, 0f00000000;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.b32 %%oh%d, 0;\n", i)
	}
	if !isT4 {
		b.WriteString(`    shr.u32 %r0, %tidx, 4;
    mul.lo.u32 %u0, %r0, 272; shl.b32 %u1, %c, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %skvWrBase, %skvBase, %off;
`)
		if isFP8 {
			b.WriteString("    shl.b32 %u0, %c, 3; cvt.u64.u32 %off, %u0; add.u64 %hOff, %hOff, %off;\n")
		} else {
			b.WriteString("    shl.b32 %u0, %c, 4; cvt.u64.u32 %off, %u0; add.u64 %hOff, %hOff, %off;\n")
		}
	}

	// Helpers for cooperative 32-token K or V loads (software-pipelined prefetch/commit for F16 & FP8!)
	emitPrefetch4 := func(srcPtr, scPtr, tBaseReg, lbl string) {
		for k := 0; k < 4; k++ {
			fmt.Fprintf(b, "    add.u32 %%ldT, %s, %%r0;\n", tBaseReg)
			if k > 0 {
				fmt.Fprintf(b, "    add.u32 %%ldT, %%ldT, %d;\n", k*8)
			}
			fmt.Fprintf(b, "    setp.lt.and.u32 %%p2, %%ldT, %%maxEnd, %%p3;\n")
			if isFP8 {
				fmt.Fprintf(b, `    mov.b32 %%kw%d, 0; mov.b32 %%kw%d, 0; mov.f32 %%kvSc%d, 0f00000000;
    @!%%p2 bra %s_%d;
    mov.u32 %%slot, %%ldT;
    @%%pNoWrap bra %s_NW%d;
    rem.u32 %%slot, %%ldT, %%maxSeq;
%s_NW%d:
    mad.lo.u32 %%u0, %%slot, %%nKV, %%kvh;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %s, %%off;
    ld.global.nc.f32 %%kvSc%d, [%%addr];
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%rowStride; add.u64 %%off, %%off, %%hOff;
    add.u64 %%addr, %s, %%off;
    ld.global.nc.v2.b32 {%%kw%d, %%kw%d}, [%%addr];
%s_%d:
`, k*2, k*2+1, k, lbl, k, lbl, k, lbl, k, scPtr, k, srcPtr, k*2, k*2+1, lbl, k)
			} else {
				v := k * 4
				fmt.Fprintf(b, `    mov.b32 %%vk%d, 0; mov.b32 %%vk%d, 0; mov.b32 %%vk%d, 0; mov.b32 %%vk%d, 0;
    @!%%p2 bra %s_%d;
    mov.u32 %%slot, %%ldT;
    @%%pNoWrap bra %s_NW%d;
    rem.u32 %%slot, %%ldT, %%maxSeq;
%s_NW%d:
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%rowStride; add.u64 %%off, %%off, %%hOff;
    add.u64 %%addr, %s, %%off;
    ld.global.nc.v4.b32 {%%vk%d, %%vk%d, %%vk%d, %%vk%d}, [%%addr];
%s_%d:
`, v, v+1, v+2, v+3, lbl, k, lbl, k, lbl, k, srcPtr, v, v+1, v+2, v+3, lbl, k)
			}
		}
	}
	emitCommit4 := func() {
		for k := 0; k < 4; k++ {
			if isFP8 {
				if targetSM < 89 {
					fmt.Fprintf(b, "    mul.f32 %%kvSc%d, %%kvSc%d, 0f43800000;\n", k, k)
				}
				fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%kvSc%d; mov.b32 %%sc2, {%%h0, %%h0};\n", k)
				emitUnpack4E4M3Fast(b, targetSM, "%pk0", "%pk1", fmt.Sprintf("%%kw%d", k*2))
				emitUnpack4E4M3Fast(b, targetSM, "%pk2", "%pk3", fmt.Sprintf("%%kw%d", k*2+1))
				fmt.Fprintf(b, `    mul.rn.f16x2 %%pk0, %%pk0, %%sc2;
    mul.rn.f16x2 %%pk1, %%pk1, %%sc2;
    mul.rn.f16x2 %%pk2, %%pk2, %%sc2;
    mul.rn.f16x2 %%pk3, %%pk3, %%sc2;
    @%%p3 st.shared.v4.b32 [%%skvWrBase + %d], {%%pk0, %%pk1, %%pk2, %%pk3};
`, k*8*272)
			} else {
				v := k * 4
				fmt.Fprintf(b, "    @%%p3 st.shared.v4.b32 [%%skvWrBase + %d], {%%vk%d, %%vk%d, %%vk%d, %%vk%d};\n", k*8*272, v, v+1, v+2, v+3)
			}
		}
	}
	emitLoadT4Tile := func(srcPtr, lbl string) {
		fmt.Fprintf(b, `    mov.u32 %%r, %%wid;
%s_ROW:
    setp.ge.u32 %%p0, %%r, 32; @%%p0 bra %s_DONE;
    add.u32 %%ldT, %%tTile, %%r;
    setp.lt.u32 %%p1, %%ldT, %%maxEnd;
    mov.u32 %%slot, %%ldT;
    @%%pNoWrap bra %s_NW;
    rem.u32 %%slot, %%ldT, %%maxSeq;
%s_NW:
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%rowStride; add.u64 %%off, %%off, %%hOff;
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
    add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%skvBase, %%off;
    st.shared.b16 [%%addr], %%h0;
    add.u64 %%blkAddr, %%blkAddr, 20;
    add.u32 %%blk, %%blk, 1; bra %s_BLK;
%s_NEXT:
    add.u32 %%r, %%r, 4; bra %s_ROW;
%s_DONE:
    bar.sync 0;
`, lbl, lbl, lbl, lbl, srcPtr, lbl, lbl, lbl, lbl, lbl, lbl, lbl, lbl)
	}

	b.WriteString("\n    // === MAIN KV TILE LOOP (step 32 KV tokens, shared across all 4 GQA Q-heads!) ===\n")
	b.WriteString("    mov.u32 %tTile, %minStart;\n")
	if !isT4 {
		b.WriteString("    setp.ge.u32 %p0, %tTile, %maxEnd; @%p0 bra " + pfx + "DONE;\n")
		emitPrefetch4("%pkc", "%pks", "%tTile", pfx+"LDK0")
		emitCommit4()
		b.WriteString("    bar.sync 0;\n")
		b.WriteString(pfx + "TILE:\n")
		// Prefetch V[tTile] BEFORE Q*K^T (100% overlapped with Q*K^T + Softmax!)
		emitPrefetch4("%pvc", "%pvs", "%tTile", pfx+"LDV")
	} else {
		b.WriteString(pfx + "TILE:\n")
		b.WriteString("    setp.ge.u32 %p0, %tTile, %maxEnd; @%p0 bra " + pfx + "DONE;\n")
		emitLoadT4Tile("%pkc", pfx+"LDK")
	}

	// B. Wave v34 2x-Throughput FP16-Accum Tensor Core Q*K^T!
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    mov.b32 %%sh%d, 0;\n", i)
	}
	if sm80 {
		emitQK16 := func(kdStart, kdEnd int) {
			for kd := kdStart; kd < kdEnd; kd++ {
				offB := kd * 32
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%qa0, %%qa1, %%qa2, %%qa3}, [%%sqLdm + %d];\n", offB)
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", offB)
				b.WriteString(`    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%sh0, %sh1}, {%qa0, %qa1, %qa2, %qa3}, {%kb0, %kb1}, {%sh0, %sh1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%sh2, %sh3}, {%qa0, %qa1, %qa2, %qa3}, {%kb2, %kb3}, {%sh2, %sh3};
`)
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", 4352+offB)
				b.WriteString(`    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%sh4, %sh5}, {%qa0, %qa1, %qa2, %qa3}, {%kb0, %kb1}, {%sh4, %sh5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%sh6, %sh7}, {%qa0, %qa1, %qa2, %qa3}, {%kb2, %kb3}, {%sh6, %sh7};
`)
			}
		}
		emitQK16(0, 4)
		b.WriteString("    @!%pHd128 bra " + pfx + "QK_DONE;\n")
		emitQK16(4, 8)
	} else {
		for kd := 0; kd < 8; kd++ {
			offB := kd * 16
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%qa0, %%qa1}, [%%sqLdm + %d];\n", offB)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", offB)
			for n := 0; n < 4; n++ {
				sh := n * 2
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%sh%d, %%sh%d}, {%%qa0, %%qa1}, {%%kb%d}, {%%sh%d, %%sh%d};\n",
					sh, sh+1, n, sh, sh+1)
			}
		}
		b.WriteString("    @!%pHd128 bra " + pfx + "QK_DONE;\n")
		for kd := 8; kd < 16; kd++ {
			offB := kd * 16
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%qa0, %%qa1}, [%%sqLdm + %d];\n", offB)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", offB)
			for n := 0; n < 4; n++ {
				sh := n * 2
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%sh%d, %%sh%d}, {%%qa0, %%qa1}, {%%kb%d}, {%%sh%d, %%sh%d};\n",
					sh, sh+1, n, sh, sh+1)
			}
		}
	}
	if isT4 {
		b.WriteString(pfx + "QK_DONE:\n    bar.sync 0;\n")
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%sh%d; cvt.f32.f16 %%s%d, %%h0; cvt.f32.f16 %%s%d, %%h1;\n", i, i*2, i*2+1)
		}
		emitLoadT4Tile("%pvc", pfx+"LDV")
	} else {
		b.WriteString(pfx + "QK_DONE:\n")
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%sh%d; cvt.f32.f16 %%s%d, %%h0; cvt.f32.f16 %%s%d, %%h1;\n", i, i*2, i*2+1)
		}
	}

	// D. Optional softcap, interior-tile causal mask skip, and base-2 online softmax + vote-skipped O rescale!
	b.WriteString("    @!%pCap bra " + pfx + "NOCAP;\n")
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    div.rn.f32 %%tmp, %%s%d, %%softcap; mul.f32 %%tmp, %%tmp, 0fC038AA3B; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%tmp, %%tmp, 0f3F800000; div.rn.f32 %%tmp, 0f40000000, %%tmp; sub.f32 %%tmp, %%tmp, 0f3F800000; mul.f32 %%s%d, %%softcap, %%tmp; mul.f32 %%s%d, %%s%d, 0f3FB8AA3B;\n", i, i, i, i)
	}
	b.WriteString(pfx + `NOCAP:
    add.u32 %u0, %tTile, 32;
    setp.le.u32 %pInt, %u0, %wKvEndMin;
    setp.ge.and.u32 %pInt, %tTile, %wKvStartMax, %pInt;
    @%pInt bra ` + pfx + `MASK_DONE;
    shl.b32 %u0, %t, 1; add.u32 %u0, %tTile, %u0;
`)
	for n := 0; n < 4; n++ {
		for e := 0; e < 2; e++ {
			kOff := n*8 + e
			s0 := n*4 + e
			s1 := n*4 + 2 + e
			fmt.Fprintf(b, "    add.u32 %%kPos, %%u0, %d;\n", kOff)
			fmt.Fprintf(b, "    setp.ge.u32 %%pMask, %%kPos, %%kvEnd0; setp.lt.or.u32 %%pMask, %%kPos, %%kvStart0, %%pMask; @%%pMask mov.f32 %%s%d, 0fC9742400;\n", s0)
			fmt.Fprintf(b, "    setp.ge.u32 %%pMask, %%kPos, %%kvEnd1; setp.lt.or.u32 %%pMask, %%kPos, %%kvStart1, %%pMask; @%%pMask mov.f32 %%s%d, 0fC9742400;\n", s1)
		}
	}

	b.WriteString(pfx + `MASK_DONE:
    setp.lt.u32 %p0, %tTile, %kvEnd0;
    max.f32 %rm0, %s0, %s1; max.f32 %tmp, %s4, %s5; max.f32 %rm0, %rm0, %tmp;
    max.f32 %tmp, %s8, %s9; max.f32 %rm0, %rm0, %tmp; max.f32 %tmp, %s12, %s13; max.f32 %rm0, %rm0, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm0, 2, 31, 0xffffffff; max.f32 %rm0, %rm0, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm0, 1, 31, 0xffffffff; max.f32 %rm0, %rm0, %tmp;
    max.f32 %mNew0, %m0, %rm0;
    @!%p0 mov.f32 %mNew0, %m0;
    sub.f32 %tmp, %m0, %mNew0; ex2.approx.f32 %eOld0, %tmp;
    @!%p0 mov.f32 %eOld0, 0f3F800000;
    mul.f32 %tmp, %l0, %eOld0;
    setp.gt.f32 %p1, %tmp, 0f43000000;
    @%p1 add.f32 %mNew0, %mNew0, 0f40800000;
    @%p1 mul.f32 %eOld0, %eOld0, 0f3D800000;
    mov.f32 %m0, %mNew0;
`)
	for _, s := range []int{0, 1, 4, 5, 8, 9, 12, 13} {
		fmt.Fprintf(b, "    sub.f32 %%tmp, %%s%d, %%mNew0; ex2.approx.f32 %%s%d, %%tmp; @!%%p0 mov.f32 %%s%d, 0f00000000;\n", s, s, s)
	}
	b.WriteString(`    add.f32 %pSum0, %s0, %s1; add.f32 %tmp, %s4, %s5; add.f32 %pSum0, %pSum0, %tmp;
    add.f32 %tmp, %s8, %s9; add.f32 %pSum0, %pSum0, %tmp; add.f32 %tmp, %s12, %s13; add.f32 %pSum0, %pSum0, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum0, 2, 31, 0xffffffff; add.f32 %pSum0, %pSum0, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum0, 1, 31, 0xffffffff; add.f32 %pSum0, %pSum0, %tmp;
    fma.rn.f32 %l0, %l0, %eOld0, %pSum0;
    setp.lt.f32 %p1, %eOld0, 0f3F800000;
    vote.sync.any.pred %p1, %p1, 0xffffffff;
    @!%p1 bra ` + pfx + `SKIP_O0;
    cvt.rn.f16.f32 %h0, %eOld0; mov.b32 %eOldH, {%h0, %h0};
`)
	for d := 0; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d, %%oh%d, %%eOldH;\n", d*2, d*2)
	}
	b.WriteString(pfx + "SKIP_O0:\n")
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%s%d; cvt.rn.f16.f32 %%h1, %%s%d; mov.b32 %%pa%d, {%%h0, %%h1};\n", n*4, n*4+1, n*2)
	}

	b.WriteString(`
    setp.lt.u32 %p0, %tTile, %kvEnd1;
    max.f32 %rm1, %s2, %s3; max.f32 %tmp, %s6, %s7; max.f32 %rm1, %rm1, %tmp;
    max.f32 %tmp, %s10, %s11; max.f32 %rm1, %rm1, %tmp; max.f32 %tmp, %s14, %s15; max.f32 %rm1, %rm1, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm1, 2, 31, 0xffffffff; max.f32 %rm1, %rm1, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm1, 1, 31, 0xffffffff; max.f32 %rm1, %rm1, %tmp;
    max.f32 %mNew1, %m1, %rm1;
    @!%p0 mov.f32 %mNew1, %m1;
    sub.f32 %tmp, %m1, %mNew1; ex2.approx.f32 %eOld1, %tmp;
    @!%p0 mov.f32 %eOld1, 0f3F800000;
    mul.f32 %tmp, %l1, %eOld1;
    setp.gt.f32 %p1, %tmp, 0f43000000;
    @%p1 add.f32 %mNew1, %mNew1, 0f40800000;
    @%p1 mul.f32 %eOld1, %eOld1, 0f3D800000;
    mov.f32 %m1, %mNew1;
`)
	for _, s := range []int{2, 3, 6, 7, 10, 11, 14, 15} {
		fmt.Fprintf(b, "    sub.f32 %%tmp, %%s%d, %%mNew1; ex2.approx.f32 %%s%d, %%tmp; @!%%p0 mov.f32 %%s%d, 0f00000000;\n", s, s, s)
	}
	b.WriteString(`    add.f32 %pSum1, %s2, %s3; add.f32 %tmp, %s6, %s7; add.f32 %pSum1, %pSum1, %tmp;
    add.f32 %tmp, %s10, %s11; add.f32 %pSum1, %pSum1, %tmp; add.f32 %tmp, %s14, %s15; add.f32 %pSum1, %pSum1, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum1, 2, 31, 0xffffffff; add.f32 %pSum1, %pSum1, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum1, 1, 31, 0xffffffff; add.f32 %pSum1, %pSum1, %tmp;
    fma.rn.f32 %l1, %l1, %eOld1, %pSum1;
    setp.lt.f32 %p1, %eOld1, 0f3F800000;
    vote.sync.any.pred %p1, %p1, 0xffffffff;
    @!%p1 bra ` + pfx + `SKIP_O1;
    cvt.rn.f16.f32 %h0, %eOld1; mov.b32 %eOldH, {%h0, %h0};
`)
	for d := 0; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d, %%oh%d, %%eOldH;\n", d*2+1, d*2+1)
	}
	b.WriteString(pfx + "SKIP_O1:\n")
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%s%d; cvt.rn.f16.f32 %%h1, %%s%d; mov.b32 %%pa%d, {%%h0, %%h1};\n", n*4+2, n*4+3, n*2+1)
	}

	if !isT4 {
		b.WriteString("    bar.sync 0;\n")
		emitCommit4()
		b.WriteString(`    bar.sync 0;
    add.u32 %tNext, %tTile, 32;
    setp.lt.u32 %pNext, %tNext, %maxEnd;
    @!%pNext bra ` + pfx + `PV;
`)
		emitPrefetch4("%pkc", "%pks", "%tNext", pfx+"LDKN")
		b.WriteString(pfx + "PV:\n")
	}
	// E. Wave v34 Direct FP16-Accum Tensor Core P*V into %oh0..%oh31 (ZERO cvt.f32.f16, ZERO add.f32 per tile!)
	if sm80 {
		emitPV16 := func(dStart, dEnd int) {
			for kStep := 0; kStep < 2; kStep++ {
				tOffB := kStep * 4352
				p0, p1, p2, p3 := kStep*4, kStep*4+1, kStep*4+2, kStep*4+3
				for dPair := dStart; dPair < dEnd; dPair++ {
					offB := tOffB + dPair*32
					oh0 := dPair * 4
					oh1 := oh0 + 2
					fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%svLdm + %d];\n", offB)
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%%oh%d, %%oh%d}, {%%pa%d, %%pa%d, %%pa%d, %%pa%d}, {%%vb0, %%vb1}, {%%oh%d, %%oh%d};\n", oh0, oh0+1, p0, p1, p2, p3, oh0, oh0+1)
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%%oh%d, %%oh%d}, {%%pa%d, %%pa%d, %%pa%d, %%pa%d}, {%%vb2, %%vb3}, {%%oh%d, %%oh%d};\n", oh1, oh1+1, p0, p1, p2, p3, oh1, oh1+1)
				}
			}
		}
		emitPV16(0, 4)
		b.WriteString("    @!%pHd128 bra " + pfx + "PV_DONE;\n")
		emitPV16(4, 8)
	} else {
		emitPV75 := func(dStart, dEnd int) {
			for kStep := 0; kStep < 4; kStep++ {
				for dGrp := dStart; dGrp < dEnd; dGrp++ {
					offB := kStep*8*272 + dGrp*64
					fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%svLdm + %d];\n", offB)
					for n := 0; n < 4; n++ {
						oh := (dGrp*4 + n) * 2
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%oh%d, %%oh%d}, {%%pa%d, %%pa%d}, {%%vb%d}, {%%oh%d, %%oh%d};\n",
							oh, oh+1, kStep*2, kStep*2+1, n, oh, oh+1)
					}
				}
			}
		}
		emitPV75(0, 2)
		b.WriteString("    @!%pHd128 bra " + pfx + "PV_DONE;\n")
		emitPV75(2, 4)
	}

	if !isT4 {
		b.WriteString(pfx + `PV_DONE:
    @!%pNext bra ` + pfx + `DONE;
    bar.sync 0;
`)
		emitCommit4()
		b.WriteString(`    bar.sync 0;
    mov.u32 %tTile, %tNext;
    bra ` + pfx + `TILE;
`)
	} else {
		b.WriteString(pfx + `PV_DONE:
    bar.sync 0;
    add.u32 %tTile, %tTile, 32;
    bra ` + pfx + `TILE;
`)
	}
	b.WriteString("\n" + pfx + `DONE:
    setp.gt.f32 %p0, %l0, 0f00000000; mov.f32 %invL0, 0f00000000; @%p0 div.rn.f32 %invL0, 0f3F800000, %l0;
    setp.gt.f32 %p0, %l1, 0f00000000; mov.f32 %invL1, 0f00000000; @%p0 div.rn.f32 %invL1, 0f3F800000, %l1;
`)

	if isT4 {
		// Turbo4 Epilogue: unpack %oh -> normalize -> stage 32 rows in free s_Q (16 KB) -> warp-level inverse FWHT32 -> global FP32 store!
		for pass := 0; pass < 2; pass++ {
			invL := "%invL0"
			ohOff := 0
			rowBaseOff := 0
			if pass == 1 {
				invL = "%invL1"
				ohOff = 1
				rowBaseOff = 8
			}
			pLbl := fmt.Sprintf("%sT4E%d_", pfx, pass)
			fmt.Fprintf(b, `    // Turbo4 Epilogue Pass %d: stage 32 rows -> s_Q[32 x 128 f32] -> inverse FWHT32 -> st.global.f32
    shl.b32 %%rLoc, %%wid, 3; add.u32 %%rLoc, %%rLoc, %%g;
    shl.b32 %%u0, %%rLoc, 9; // *512B (128 f32)
    shl.b32 %%u1, %%t, 3; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sqBase, %%off;
`, pass)
			for d := 0; d < 8; d++ {
				fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %s; mul.f32 %%f1, %%f1, %s; st.shared.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
					d*2+ohOff, invL, invL, d*32)
			}
			fmt.Fprintf(b, "    @!%%pHd128 bra %sSYNC;\n", pLbl)
			for d := 8; d < 16; d++ {
				fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %s; mul.f32 %%f1, %%f1, %s; st.shared.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
					d*2+ohOff, invL, invL, d*32)
			}
			fmt.Fprintf(b, `%sSYNC:
    bar.sync 0;
    mov.u32 %%r, 0;
%sROW:
    setp.ge.u32 %%p0, %%r, 8; @%%p0 bra %sDONE;
    shl.b32 %%u0, %%wid, 4; add.u32 %%u0, %%u0, %d; add.u32 %%u0, %%u0, %%r; // original s_Q rowIdx 0..63
    shr.u32 %%u1, %%u0, 2; add.u32 %%u1, %%qBase, %%u1; // tok
    setp.ge.u32 %%p1, %%u1, %%B; @%%p1 bra %sNEXT;
    and.b32 %%ldT, %%u0, 3; add.u32 %%ldT, %%qh0, %%ldT; // qh
    shl.b32 %%rLoc, %%wid, 3; add.u32 %%rLoc, %%rLoc, %%r;
    mov.u32 %%blk, 0;
%sBLK:
    setp.ge.u32 %%p2, %%blk, %%nBlk; @%%p2 bra %sNEXT;
    shl.b32 %%slot, %%rLoc, 7; shl.b32 %%kPos, %%blk, 5; add.u32 %%slot, %%slot, %%kPos; add.u32 %%slot, %%slot, %%lane;
    mul.wide.u32 %%off, %%slot, 4; add.u64 %%addr, %%sqBase, %%off;
    ld.shared.f32 %%f0, [%%addr];
`, pLbl, pLbl, pLbl, rowBaseOff, pLbl, pLbl, pLbl)
			emitWarpFWHT32Inverse(b, "%f0", "%tmp", "%other", "%slot", "%p2")
			fmt.Fprintf(b, `    cvt.u64.u32 %%off, %%u1; mul.lo.u64 %%off, %%off, %%oStride;
    shl.b32 %%kPos, %%blk, 5; add.u32 %%kPos, %%kPos, %%lane;
    mad.lo.u32 %%slot, %%ldT, %%hd, %%kPos;
    mul.wide.u32 %%addr, %%slot, 4; add.u64 %%addr, %%pout, %%addr; add.u64 %%addr, %%addr, %%off;
    st.global.f32 [%%addr], %%f0;
    add.u32 %%blk, %%blk, 1; bra %sBLK;
%sNEXT:
    add.u32 %%r, %%r, 1; bra %sROW;
%sDONE:
    bar.sync 0;
`, pLbl, pLbl, pLbl, pLbl)
		}
		b.WriteString("    ret;\n}\n")
		return
	}

	// F16 & FP8 Epilogue: direct FP32 or FP16 global store to O[tok, qhR, 0..hd-1]!
	b.WriteString("    @%pOutF16 bra " + pfx + "ST_F16;\n")

	// FP32 output path
	b.WriteString(`    @!%pR0 bra ` + pfx + `ST_R1;
    cvt.u64.u32 %off, %row0; mul.lo.u64 %off, %off, %oStride;
    mul.lo.u32 %u0, %qhR0, %hd; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %addr, %u0, 4; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL0; mul.f32 %%f1, %%f1, %%invL0; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2, d*32)
	}
	b.WriteString("    @!%pHd128 bra " + pfx + "ST_R1;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL0; mul.f32 %%f1, %%f1, %%invL0; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2, d*32)
	}
	b.WriteString(pfx + `ST_R1:
    @!%pR1 bra ` + pfx + `EXIT;
    cvt.u64.u32 %off, %row1; mul.lo.u64 %off, %off, %oStride;
    mul.lo.u32 %u0, %qhR1, %hd; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %addr, %u0, 4; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL1; mul.f32 %%f1, %%f1, %%invL1; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2+1, d*32)
	}
	b.WriteString("    @!%pHd128 bra " + pfx + "EXIT;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL1; mul.f32 %%f1, %%f1, %%invL1; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2+1, d*32)
	}
	b.WriteString("    ret;\n\n" + pfx + `ST_F16:
    @!%pR0 bra ` + pfx + `ST16_R1;
    cvt.rn.f16.f32 %h0, %invL0; mov.b32 %eOldH, {%h0, %h0};
    cvt.u64.u32 %off, %row0; mul.lo.u64 %off, %off, %oStride;
    mul.lo.u32 %u0, %qhR0, %hd; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %addr, %u0, 2; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2, d*16)
	}
	b.WriteString("    @!%pHd128 bra " + pfx + "ST16_R1;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2, d*16)
	}
	b.WriteString(pfx + `ST16_R1:
    @!%pR1 bra ` + pfx + `EXIT;
    cvt.rn.f16.f32 %h0, %invL1; mov.b32 %eOldH, {%h0, %h0};
    cvt.u64.u32 %off, %row1; mul.lo.u64 %off, %off, %oStride;
    mul.lo.u32 %u0, %qhR1, %hd; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %addr, %u0, 2; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2+1, d*16)
	}
	b.WriteString("    @!%pHd128 bra " + pfx + "EXIT;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2+1, d*16)
	}
	b.WriteString(pfx + "EXIT:\n    ret;\n}\n")
}
