package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Kernel Lab — Round 7b Second-Generation Inventions (Learned from Round 7!)
//   Key Empirical Lessons from Round 7:
//     1. 128-bit ld.global.nc.v4.b32 W4 loads (4 lanes/group) beat 64-bit v2.b32
//        (8 lanes/group) by ~2% on W2/Wo/DualGU due to GDDR6 transaction width.
//     2. 4w x 2r L2-direct Inline-Sign beat prod QKV by +10.73%!
//     3. SMEM-Pinned X + xGroupSum across ~120 vocab rows beat prod LM-Head by +5.32%!
//     4. Zero-SMEM 8-Lane FP8 f16x2 beat Wave v34 TC FP8 by +23.7% EVEN at 152 regs
//        (3 CTAs/SM)! Moving Q to 1KB s_Q frees 24 regs -> ~116 regs -> 0 spills at
//        .minnctapersm 4 -> unlocks wave-exact splits=20!
//     5. Ping-Pong Pipelined Flash-FFN 64x64 beat Round 6 Flash-FFN by +10.82%
//        (and +33% vs DualGU64!). Scaling Ping-Pong Flash-FFN to 64x128 targets
//        46.5% of total Prefill time!
// ============================================================================

// ============================================================================
// FAMILY Z2b: 8-Lane Sub-Warp f16x2-Accum FP8 FlashDecoding with 1KB s_Q SMEM!
//   - Frees 24 registers vs Z2 (152 -> ~116 regs) -> 0 SPILLS at .minnctapersm 4!
//   - Keeps 100% 128-bit v4.b32 coalesced FP8 loads (4 tokens/warp = 16 tok/CTA)
//   - Keeps 100% f16x2 O accumulators (32 regs) + exact Power-of-2 overflow guard!
//   - Unlocks wave-exact splits=20 (4 CTAs/SM on T4) -> targeting ~11-12ms @ 32K!
// ============================================================================

type LabZ2bFP8Sub8SQCfg struct {
	Name   string
	MinCTA int // 0, 3, or 4
}

func EmitLabZ2bFP8Sub8SQ(b *strings.Builder, targetSM int, cfg LabZ2bFP8Sub8SQCfg) {
	kvLd := mkLdPrefix(targetSM)
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_ks,
    .param .u64 p_vs,
    .param .u64 p_part,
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
%s{
    // s_Q: 4 Q-heads x 256B = 1,024B | s_red: 16 sub-warps x 528B = 8,448B -> 9.47 KB SMEM!
    .shared .align 16 .b8 s_Q[1024];
    .shared .align 16 .b8 s_red[8448];
    .reg .pred %%p<5>, %%pD, %%pD4, %%pNoWrap, %%pSparse, %%pVal, %%pG<4>, %%pGT<4>, %%pOv;
    .reg .b16 %%hd0, %%hd1, %%fp8_h0, %%fp8_h1;
    .reg .b32 %%oh0_<8>, %%oh1_<8>, %%oh2_<8>, %%oh3_<8>;
    .reg .b32 %%hq<8>, %%kw<4>, %%vw<4>, %%hk<8>, %%hAcc, %%hSc, %%hShr;
    .reg .u32 %%lane, %%wid, %%subW, %%subL, %%ctaX, %%sp, %%nSplits, %%nQ, %%nKV, %%hd, %%maxSeq, %%win, %%budgetPages;
    .reg .u32 %%seqLen, %%actToks, %%kvStart, %%tot, %%perS, %%tStart, %%tEnd, %%tBase, %%gqa, %%gTiles, %%kvh, %%gTile, %%qh0, %%gCnt;
    .reg .u32 %%slot, %%dIdx, %%dIdx4, %%t, %%i, %%u0, %%u1, %%pg, %%inPg, %%fp8_u0, %%fp8_u1, %%fp8_u2;
    .reg .u64 %%pkc, %%pvc, %%pks, %%pvs, %%myPages, %%sQBase, %%sRedBase, %%sAddr, %%kvRowStride, %%hOff, %%off, %%addr;
    .reg .f32 %%scale, %%kSc, %%vSc, %%scK, %%v0, %%v1, %%k0, %%k1, %%k2, %%k3, %%tmp;
    .reg .f32 %%m<4>, %%l<4>, %%dot<4>, %%eN<4>, %%mNew, %%eO0, %%eN0m;

    ld.param.u64 %%pkc, [p_kc]; ld.param.u64 %%pvc, [p_vc];
    ld.param.u64 %%pks, [p_ks]; ld.param.u64 %%pvs, [p_vs];
    ld.param.u32 %%nQ, [p_nQ]; ld.param.u32 %%nKV, [p_nKV]; ld.param.u32 %%hd, [p_hd];
    ld.param.u32 %%maxSeq, [p_maxSeq]; ld.param.u32 %%win, [p_win]; ld.param.u32 %%nSplits, [p_nSplits];
    ld.param.u32 %%budgetPages, [p_budgetPages];
    ld.param.f32 %%scale, [p_scale];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shr.u32 %%subW, %%lane, 3;   // 0..3 (4 tokens/warp)
    and.b32 %%subL, %%lane, 7;   // 0..7 (16 FP8 elems/lane = 128-bit v4.b32)
    mov.u32 %%ctaX, %%ctaid.x; mov.u32 %%sp, %%ctaid.y;

    div.u32 %%gqa, %%nQ, %%nKV;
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

    ld.param.u64 %%addr, [p_seqLenPtr];
    ld.global.u32 %%seqLen, [%%addr];
    mov.u32 %%kvStart, 0;
    setp.gt.u32 %%p0, %%win, 0;
    setp.gt.and.u32 %%p0, %%seqLen, %%win, %%p0;
    @%%p0 sub.u32 %%kvStart, %%seqLen, %%win;
    sub.u32 %%tot, %%seqLen, %%kvStart;
    mov.u32 %%u0, %%seqLen;

    ld.param.u64 %%addr, [p_pageIdx];
    setp.ne.u64 %%pSparse, %%addr, 0;
    mov.u64 %%myPages, 0;
    @!%%pSparse bra Z2B_RNG;
    ld.param.u64 %%off, [p_activeToks];
    ld.global.u32 %%actToks, [%%off];
    setp.gt.u32 %%p0, %%actToks, 0;
    @!%%p0 setp.ne.u32 %%pSparse, 0, 0;
    @!%%p0 bra Z2B_RNG;
    mov.u32 %%kvStart, 0; mov.u32 %%tot, %%actToks; mov.u32 %%u0, %%actToks;
    mul.wide.u32 %%off, %%kvh, %%budgetPages; shl.b64 %%off, %%off, 2;
    add.u64 %%myPages, %%addr, %%off;
Z2B_RNG:
    add.u32 %%u1, %%tot, %%nSplits; sub.u32 %%u1, %%u1, 1; div.u32 %%perS, %%u1, %%nSplits;
    mad.lo.u32 %%tStart, %%sp, %%perS, %%kvStart;
    add.u32 %%tEnd, %%tStart, %%perS; min.u32 %%tEnd, %%tEnd, %%u0;
    setp.le.u32 %%pNoWrap, %%tEnd, %%maxSeq;

    shl.b32 %%dIdx, %%subL, 4;   // 0, 16, ..., 112 (16 elems/lane)
    setp.lt.u32 %%pD, %%dIdx, %%hd;
    shl.b32 %%dIdx4, %%lane, 2;  // 0, 4, ..., 124
    setp.lt.u32 %%pD4, %%dIdx4, %%hd;

    // Cooperatively load up to 4 Q heads into s_Q[4 x 256B] (1 warp per Q-head!)
    mov.u64 %%sQBase, s_Q;
    setp.lt.and.u32 %%p0, %%wid, %%gCnt, %%pD4;
    @!%%p0 bra Z2B_QSYNC;
    ld.param.u64 %%sRedBase, [p_q];
    add.u32 %%u1, %%qh0, %%wid;
    mad.lo.u32 %%u0, %%u1, %%hd, %%dIdx4;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%sRedBase, %%off;
    ld.global.nc.v4.f32 {%%k0, %%k1, %%k2, %%k3}, [%%addr];
`, cfg.Name, minDir)
	if targetSM < 89 {
		b.WriteString("    mul.f32 %k0, %k0, 0f41800000; mul.f32 %k1, %k1, 0f41800000; mul.f32 %k2, %k2, 0f41800000; mul.f32 %k3, %k3, 0f41800000;\n")
	}
	b.WriteString(`    cvt.rn.f16.f32 %hd0, %k0; cvt.rn.f16.f32 %hd1, %k1; mov.b32 %hq0, {%hd0, %hd1};
    cvt.rn.f16.f32 %hd0, %k2; cvt.rn.f16.f32 %hd1, %k3; mov.b32 %hq1, {%hd0, %hd1};
    shl.b32 %u0, %wid, 8; shl.b32 %u1, %dIdx4, 1; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sQBase, %off;
    st.shared.v2.b32 [%addr], {%hq0, %hq1};
Z2B_QSYNC:
    bar.sync 0;
    shl.b32 %u0, %dIdx, 1; cvt.u64.u32 %off, %u0; add.u64 %sQBase, %sQBase, %off;

    mul.wide.u32 %kvRowStride, %nKV, %hd;
    mad.lo.u32 %u0, %kvh, %hd, %dIdx; cvt.u64.u32 %hOff, %u0;
    mov.b32 %hShr, 0x2C002C00; // (0.0625, 0.0625)
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %m1, 0fFF7FFFFF; mov.f32 %l1, 0f00000000;
    mov.f32 %m2, 0fFF7FFFFF; mov.f32 %l2, 0f00000000;
    mov.f32 %m3, 0fFF7FFFFF; mov.f32 %l3, 0f00000000;
`)
	for g := 0; g < 4; g++ {
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    mov.b32 %%oh%d_%d, 0;\n", g, k)
		}
	}
	if targetSM < 89 {
		b.WriteString("    mul.f32 %scale, %scale, 0f41B8AA3B;\n")
	} else {
		b.WriteString("    mul.f32 %scale, %scale, 0f3FB8AA3B;\n")
	}

	b.WriteString(`    shl.b32 %u0, %wid, 2; add.u32 %tBase, %tStart, %u0;
Z2B_L:
    setp.ge.u32 %p0, %tBase, %tEnd; @%p0 bra Z2B_M;
    add.u32 %t, %tBase, %subW;
    setp.lt.u32 %pVal, %t, %tEnd;
    mov.u32 %slot, %t;
    @!%pVal bra Z2B_SLOK;
    @%pSparse bra Z2B_SP;
    @%pNoWrap bra Z2B_SLOK;
    rem.u32 %slot, %t, %maxSeq;
    bra Z2B_SLOK;
Z2B_SP:
    shr.u32 %pg, %t, 5; and.b32 %inPg, %t, 31;
    mul.wide.u32 %off, %pg, 4; add.u64 %addr, %myPages, %off;
    ld.global.nc.u32 %u0, [%addr];
    shl.b32 %u0, %u0, 5; or.b32 %slot, %u0, %inPg;
Z2B_SLOK:
    mov.f32 %kSc, 0f00000000; mov.f32 %vSc, 0f00000000;
    mov.b32 %kw0, 0; mov.b32 %kw1, 0; mov.b32 %kw2, 0; mov.b32 %kw3, 0;
    mov.b32 %vw0, 0; mov.b32 %vw1, 0; mov.b32 %vw2, 0; mov.b32 %vw3, 0;
    @!%pVal bra Z2B_UK;
    mad.lo.u32 %u0, %slot, %nKV, %kvh;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pks, %off; ld.global.nc.f32 %kSc, [%addr];
    add.u64 %addr, %pvs, %off; ld.global.nc.f32 %vSc, [%addr];
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    @%pD add.u64 %addr, %pkc, %off; @%pD ` + kvLd + `.v4.b32 {%kw0, %kw1, %kw2, %kw3}, [%addr];
    @%pD add.u64 %addr, %pvc, %off; @%pD ` + kvLd + `.v4.b32 {%vw0, %vw1, %vw2, %vw3}, [%addr];
Z2B_UK:
`)
	for k := 0; k < 4; k++ {
		emitUnpack4E4M3Fast(b, targetSM, fmt.Sprintf("%%hk%d", k*2), fmt.Sprintf("%%hk%d", k*2+1), fmt.Sprintf("%%kw%d", k))
	}
	b.WriteString("    mul.f32 %scK, %scale, %kSc;\n")
	if targetSM < 89 {
		b.WriteString("    mul.f32 %vSc, %vSc, 0f43800000;\n")
	}

	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra Z2B_VACC;\n", g)
		}
		fmt.Fprintf(b, `    mov.f32 %%dot%d, 0f00000000;
    @!%%pD bra Z2B_R%d;
    ld.shared.v4.b32 {%%hq0, %%hq1, %%hq2, %%hq3}, [%%sQBase + %d];
    ld.shared.v4.b32 {%%hq4, %%hq5, %%hq6, %%hq7}, [%%sQBase + %d];
    mul.rn.f16x2 %%hAcc, %%hq0, %%hk0;
    fma.rn.f16x2 %%hAcc, %%hq1, %%hk1, %%hAcc;
    fma.rn.f16x2 %%hAcc, %%hq2, %%hk2, %%hAcc;
    fma.rn.f16x2 %%hAcc, %%hq3, %%hk3, %%hAcc;
    fma.rn.f16x2 %%hAcc, %%hq4, %%hk4, %%hAcc;
    fma.rn.f16x2 %%hAcc, %%hq5, %%hk5, %%hAcc;
    fma.rn.f16x2 %%hAcc, %%hq6, %%hk6, %%hAcc;
    fma.rn.f16x2 %%hAcc, %%hq7, %%hk7, %%hAcc;
    mov.b32 {%%hd0, %%hd1}, %%hAcc;
    cvt.f32.f16 %%v0, %%hd0; cvt.f32.f16 %%v1, %%hd1;
    add.f32 %%dot%d, %%v0, %%v1;
Z2B_R%d:
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 4, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 2, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 1, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    mul.f32 %%dot%d, %%dot%d, %%scK;
    setp.gt.and.f32 %%pGT%d, %%dot%d, %%m%d, %%pVal;
    @%%pGT%d sub.f32 %%tmp, %%m%d, %%dot%d;
    @!%%pGT%d sub.f32 %%tmp, %%dot%d, %%m%d;
    ex2.approx.f32 %%eN%d, %%tmp;
    @!%%pVal mov.f32 %%eN%d, 0f00000000;
    @%%pGT%d mov.f32 %%m%d, %%dot%d;
    @%%pGT%d fma.rn.f32 %%l%d, %%l%d, %%eN%d, 0f3F800000;
    @!%%pGT%d add.f32 %%l%d, %%l%d, %%eN%d;
`, g, g, g*256, g*256+16, g, g,
			g, g, g, g, g, g, g, g, g, g, g,
			g, g, g, g, g, g, g, g, g, g, g,
			g, g, g, g, g, g, g, g, g, g, g)
	}

	// Reuse %hk0..%hk7 for unpacked V (saves 8 MORE registers!)
	b.WriteString("Z2B_VACC:\n    @!%pD bra Z2B_N;\n")
	for k := 0; k < 4; k++ {
		emitUnpack4E4M3Fast(b, targetSM, fmt.Sprintf("%%hk%d", k*2), fmt.Sprintf("%%hk%d", k*2+1), fmt.Sprintf("%%vw%d", k))
	}
	b.WriteString("    cvt.rn.f16.f32 %hd0, %vSc; mov.b32 %hAcc, {%hd0, %hd0};\n")
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra Z2B_N;\n", g)
		}
		fmt.Fprintf(b, "    @%%pGT%d bra Z2B_VGT%d;\n", g, g)
		fmt.Fprintf(b, "    mul.f32 %%tmp, %%eN%d, %%vSc; cvt.rn.f16.f32 %%hd0, %%tmp; mov.b32 %%hSc, {%%hd0, %%hd0};\n", g)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    fma.rn.f16x2 %%oh%d_%d, %%hSc, %%hk%d, %%oh%d_%d;\n", g, k, k, g, k)
		}
		fmt.Fprintf(b, "    bra Z2B_OV%d;\nZ2B_VGT%d:\n", g, g)
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%hd0, %%eN%d; mov.b32 %%hSc, {%%hd0, %%hd0};\n", g)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d_%d, %%oh%d_%d, %%hSc; fma.rn.f16x2 %%oh%d_%d, %%hAcc, %%hk%d, %%oh%d_%d;\n", g, k, g, k, g, k, k, g, k)
		}
		fmt.Fprintf(b, `Z2B_OV%d:
    setp.gt.f32 %%pOv, %%l%d, 0f43000000;
    @!%%pOv bra Z2B_VD%d;
    add.f32 %%m%d, %%m%d, 0f40800000;
    mul.f32 %%l%d, %%l%d, 0f3D800000;
`, g, g, g, g, g, g, g)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d_%d, %%oh%d_%d, %%hShr;\n", g, k, g, k)
		}
		fmt.Fprintf(b, "Z2B_VD%d:\n", g)
	}

	b.WriteString(`Z2B_N:
    add.u32 %tBase, %tBase, 16; bra Z2B_L;

Z2B_M:
    mov.u64 %sRedBase, s_red;
    shl.b32 %u0, %wid, 2; add.u32 %u0, %u0, %subW;
    mul.wide.u32 %off, %u0, 528; add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %subL, 0;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra Z2B_EXIT;\n", g)
		}
		fmt.Fprintf(b, `    setp.gt.f32 %%p1, %%l%d, 0f00000000;
    @%%p1 mul.f32 %%m%d, %%m%d, 0f3F317218;
    @%%p0 st.shared.f32 [%%sAddr], %%m%d;
    @%%p0 st.shared.f32 [%%sAddr + 4], %%l%d;
    @!%%pD bra Z2B_EW%d;
    mul.wide.u32 %%off, %%dIdx, 4; add.u64 %%addr, %%sAddr, 16; add.u64 %%addr, %%addr, %%off;
`, g, g, g, g, g, g)
		for k := 0; k < 4; k++ {
			fmt.Fprintf(b, `    mov.b32 {%%hd0, %%hd1}, %%oh%d_%d; cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    mov.b32 {%%hd0, %%hd1}, %%oh%d_%d; cvt.f32.f16 %%k2, %%hd0; cvt.f32.f16 %%k3, %%hd1;
    st.shared.v4.f32 [%%addr + %d], {%%k0, %%k1, %%k2, %%k3};
`, g, k*2, g, k*2+1, k*16)
		}
		fmt.Fprintf(b, `Z2B_EW%d:
    bar.sync 0;
    setp.ne.u32 %%p1, %%wid, 0; @%%p1 bra Z2B_ED%d;
    mov.f32 %%mNew, 0fFF7FFFFF; mov.f32 %%eO0, 0f00000000;
    mov.f32 %%k0, 0f00000000; mov.f32 %%k1, 0f00000000; mov.f32 %%k2, 0f00000000; mov.f32 %%k3, 0f00000000;
    mov.u32 %%i, 0;
Z2B_ML%d:
    setp.ge.u32 %%p1, %%i, 16; @%%p1 bra Z2B_MW%d;
    mul.wide.u32 %%off, %%i, 528; add.u64 %%addr, %%sRedBase, %%off;
    ld.shared.f32 %%v0, [%%addr]; ld.shared.f32 %%v1, [%%addr + 4];
    setp.le.f32 %%p2, %%v1, 0f00000000; @%%p2 bra Z2B_MN%d;
    mov.f32 %%dot0, 0f00000000; mov.f32 %%dot1, 0f00000000; mov.f32 %%dot2, 0f00000000; mov.f32 %%dot3, 0f00000000;
    @%%pD4 mul.wide.u32 %%off, %%dIdx4, 4; @%%pD4 add.u64 %%addr, %%addr, 16; @%%pD4 add.u64 %%addr, %%addr, %%off;
    @%%pD4 ld.shared.v4.f32 {%%dot0, %%dot1, %%dot2, %%dot3}, [%%addr];
    setp.le.f32 %%p3, %%eO0, 0f00000000;
    @%%p3 mov.f32 %%mNew, %%v0; @%%p3 mov.f32 %%eO0, %%v1;
    @%%p3 mov.f32 %%k0, %%dot0; @%%p3 mov.f32 %%k1, %%dot1; @%%p3 mov.f32 %%k2, %%dot2; @%%p3 mov.f32 %%k3, %%dot3;
    @%%p3 bra Z2B_MN%d;
    max.f32 %%scK, %%mNew, %%v0;
    sub.f32 %%tmp, %%mNew, %%scK; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eN0m, %%tmp;
    sub.f32 %%tmp, %%v0, %%scK;   mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%kSc, %%tmp;
    mul.f32 %%k0, %%k0, %%eN0m; fma.rn.f32 %%k0, %%dot0, %%kSc, %%k0;
    mul.f32 %%k1, %%k1, %%eN0m; fma.rn.f32 %%k1, %%dot1, %%kSc, %%k1;
    mul.f32 %%k2, %%k2, %%eN0m; fma.rn.f32 %%k2, %%dot2, %%kSc, %%k2;
    mul.f32 %%k3, %%k3, %%eN0m; fma.rn.f32 %%k3, %%dot3, %%kSc, %%k3;
    mul.f32 %%eO0, %%eO0, %%eN0m; fma.rn.f32 %%eO0, %%v1, %%kSc, %%eO0;
    mov.f32 %%mNew, %%scK;
Z2B_MN%d:
    add.u32 %%i, %%i, 1; bra Z2B_ML%d;
Z2B_MW%d:
    ld.param.u64 %%addr, [p_part];
    add.u32 %%u1, %%qh0, %d;
    mad.lo.u32 %%u0, %%u1, %%nSplits, %%sp;
    add.u32 %%u1, %%hd, 2; mul.lo.u32 %%u0, %%u0, %%u1;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%addr, %%off;
    setp.eq.u32 %%p1, %%lane, 0;
    @%%p1 st.global.f32 [%%addr], %%mNew;
    @%%p1 st.global.f32 [%%addr + 4], %%eO0;
    @%%pD4 mul.wide.u32 %%off, %%dIdx4, 4; @%%pD4 add.u64 %%addr, %%addr, %%off;
    @%%pD4 st.global.v2.f32 [%%addr + 8], {%%k0, %%k1};
    @%%pD4 st.global.v2.f32 [%%addr + 16], {%%k2, %%k3};
Z2B_ED%d:
    bar.sync 0;
`, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString("Z2B_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY Z1g: 4-Lane/Group (128-bit v4.b32 W4!) + SMEM-Pinned-X Persistent LM-Head!
//   Combines our Round 7 lesson #1 (128-bit v4.b32 W4 DRAM coalescing) with
//   Round 7 lesson #3 (SMEM-pinned X + xGroupSum across ~120 vocab rows)!
// ============================================================================

type LabZ1gLM4Cfg struct {
	Name         string
	NRowsPerWarp int // 2 or 4
	Unsigned     bool
	MinCTA       int // 2 or 4
}

func EmitLabZ1gLM4SMEMX(b *strings.Builder, targetSM int, cfg LabZ1gLM4Cfg) {
	sm80 := targetSM >= 80
	ldW := "ld.global.nc.v4.b32"
	if sm80 {
		ldW = "ld.global.nc.L2::256B.v4.b32"
	}
	nr := cfg.NRowsPerWarp
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w4,
    .param .u64 p_wScale,
    .param .u64 p_x,
    .param .u64 p_xScale,
    .param .u64 p_partOut,
    .param .u32 p_V,
    .param .u32 p_K
)
.maxntid 32, 8, 1
%s{
    .shared .align 16 .b8  s_x[4096];
    .shared .align 16 .s32 s_xs[32];
    .shared .align 16 .f32 s_bv[8];
    .shared .align 16 .u32 s_bi[8];
    .reg .pred %%p<4>, %%pR<4>, %%pAct, %%pSx;
    .reg .b16 %%hs<4>;
    .reg .b32 %%w0_<4>, %%w1_<4>, %%w2_<4>, %%w3_<4>, %%x<8>, %%a0, %%a1;
    .reg .s32 %%dp<4>, %%dtmp, %%xsVal;
    .reg .u32 %%lane, %%wid, %%tidx, %%cta, %%nCTAs, %%gw, %%nWarps, %%V, %%K, %%kHalf, %%nGrp;
    .reg .u32 %%gInP, %%kSub, %%row<4>, %%rowStep, %%gBase, %%grp, %%i, %%bestI, %%oI, %%u0, %%u1;
    .reg .u64 %%pw, %%pwSc, %%px, %%pxSc, %%pOut, %%sXBase, %%sXsBase, %%off, %%addr, %%tmp64, %%rOff<4>, %%sOff<4>;
    .reg .f32 %%acc<4>, %%gs<4>, %%f0, %%bestV, %%oV, %%tmp;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pOut, [p_partOut];
    ld.param.u32 %%V, [p_V]; ld.param.u32 %%K, [p_K];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shl.b32 %%u0, %%wid, 5; add.u32 %%tidx, %%u0, %%lane;
    mov.u32 %%cta, %%ctaid.x; mov.u32 %%nCTAs, %%nctaid.x;
    shl.b32 %%gw, %%cta, 3; add.u32 %%gw, %%gw, %%wid;
    shl.b32 %%nWarps, %%nCTAs, 3;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 2; and.b32 %%kSub, %%lane, 3;
    mov.f32 %%bestV, 0fFF7FFFFF; mov.u32 %%bestI, 0;

    // Cache X + xGroupSum ONCE per CTA in SMEM!
    setp.le.u32 %%pSx, %%K, 4096;
    mov.u64 %%sXBase, s_x; mov.u64 %%sXsBase, s_xs;
    @!%%pSx bra Z1G_SXD;
    shl.b32 %%i, %%tidx, 4;
Z1G_SXL:
    setp.ge.u32 %%p0, %%i, %%K; @%%p0 bra Z1G_SXS;
    cvt.u64.u32 %%off, %%i;
    add.u64 %%addr, %%px, %%off; ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%addr];
    add.u64 %%addr, %%sXBase, %%off; st.shared.v4.b32 [%%addr], {%%x0, %%x1, %%x2, %%x3};
    add.u32 %%i, %%i, 4096; bra Z1G_SXL;
Z1G_SXS:
    setp.lt.u32 %%p0, %%tidx, %%nGrp;
    @%%p0 mul.wide.u32 %%off, %%tidx, 4; @%%p0 add.u64 %%addr, %%pxSc, %%off; @%%p0 ld.global.nc.s32 %%xsVal, [%%addr + 4096];
    @%%p0 add.u64 %%addr, %%sXsBase, %%off; @%%p0 st.shared.s32 [%%addr], %%xsVal;
Z1G_SXD:
    bar.sync 0;

    mul.lo.u32 %%row0, %%gw, %d;
    mul.lo.u32 %%rowStep, %%nWarps, %d;
Z1G_ROW:
    setp.ge.u32 %%p0, %%row0, %%V; @%%p0 bra Z1G_RED;
    mul.wide.u32 %%rOff0, %%row0, %%kHalf;
    mul.wide.u32 %%sOff0, %%row0, %%nGrp; shl.b64 %%sOff0, %%sOff0, 1;
    mov.f32 %%acc0, 0f00000000;
`, cfg.Name, minDir, nr, nr)
	for r := 1; r < nr; r++ {
		fmt.Fprintf(b, `    add.u32 %%row%d, %%row0, %d; setp.lt.u32 %%pR%d, %%row%d, %%V;
    mul.wide.u32 %%rOff%d, %%row%d, %%kHalf;
    mul.wide.u32 %%sOff%d, %%row%d, %%nGrp; shl.b64 %%sOff%d, %%sOff%d, 1;
    mov.f32 %%acc%d, 0f00000000;
`, r, r, r, r, r, r, r, r, r, r, r)
	}
	b.WriteString("    mov.u32 %gBase, 0;\nZ1G_KL:\n    add.u32 %grp, %gBase, %gInP; setp.lt.u32 %pAct, %grp, %nGrp;\n")
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, "    mov.s32 %%dp%d, 0;\n", r)
	}
	b.WriteString(`    @!%pAct bra Z1G_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %u1, %kSub, 5; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0;
    @%pSx add.u64 %addr, %sXBase, %off; @%pSx ld.shared.v4.b32 {%x0, %x1, %x2, %x3}, [%addr]; @%pSx ld.shared.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];
    @!%pSx add.u64 %addr, %px, %off; @!%pSx ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr]; @!%pSx ld.global.nc.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];
    shl.b32 %u0, %grp, 6; shl.b32 %u1, %kSub, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %grp, 2;
`)
	for r := 0; r < nr; r++ {
		pr := ""
		if r > 0 {
			pr = fmt.Sprintf("@%%pR%d ", r)
		}
		fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pw, %%rOff%d; %sadd.u64 %%addr, %%addr, %%tmp64; %s%s {%%w%d_0, %%w%d_1, %%w%d_2, %%w%d_3}, [%%addr];\n", pr, r, pr, pr, ldW, r, r, r, r)
		fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pwSc, %%sOff%d; %sadd.u64 %%addr, %%addr, %%off; %sld.global.nc.b16 %%hs%d, [%%addr];\n", pr, r, pr, pr, r)
	}
	for r := 0; r < nr; r++ {
		for i := 0; i < 4; i++ {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d_%d", r, i), false, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a0, %%x%d, %%dp%d;\n", r, i*2, r)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d_%d", r, i), true, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a1, %%x%d, %%dp%d;\n", r, i*2+1, r)
		}
	}
	b.WriteString("Z1G_SHFL:\n")
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 2, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 1, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
`, r, r, r, r, r, r)
	}
	b.WriteString("    setp.eq.and.u32 %p1, %kSub, 0, %pAct;\n    @!%p1 bra Z1G_KN;\n")
	if cfg.Unsigned {
		b.WriteString(`    mul.wide.u32 %off, %grp, 4;
    @%pSx add.u64 %addr, %sXsBase, %off; @%pSx ld.shared.s32 %xsVal, [%addr];
    @!%pSx add.u64 %addr, %pxSc, %off; @!%pSx ld.global.nc.s32 %xsVal, [%addr + 4096];
`)
		for r := 0; r < nr; r++ {
			fmt.Fprintf(b, "    sub.s32 %%dp%d, %%dp%d, %%xsVal;\n", r, r)
		}
	}
	for r := 0; r < nr; r++ {
		pr := ""
		if r > 0 {
			pr = fmt.Sprintf("@%%pR%d ", r)
		}
		fmt.Fprintf(b, "    %scvt.f32.f16 %%gs%d, %%hs%d; %scvt.rn.f32.s32 %%f0, %%dp%d; %sfma.rn.f32 %%acc%d, %%f0, %%gs%d, %%acc%d;\n", pr, r, r, pr, r, pr, r, r, r)
	}
	b.WriteString("Z1G_KN:\n    add.u32 %gBase, %gBase, 8; setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra Z1G_KL;\n")
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%tmp, %%acc%d, 16, 31, 0xffffffff; add.f32 %%acc%d, %%acc%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc%d,  8, 31, 0xffffffff; add.f32 %%acc%d, %%acc%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc%d,  4, 31, 0xffffffff; add.f32 %%acc%d, %%acc%d, %%tmp;
`, r, r, r, r, r, r, r, r, r)
		if r == 0 {
			b.WriteString("    setp.gt.f32 %p0, %acc0, %bestV; @%p0 mov.f32 %bestV, %acc0; @%p0 mov.u32 %bestI, %row0;\n")
		} else {
			fmt.Fprintf(b, "    setp.gt.and.f32 %%p0, %%acc%d, %%bestV, %%pR%d; @%%p0 mov.f32 %%bestV, %%acc%d; @%%p0 mov.u32 %%bestI, %%row%d;\n", r, r, r, r)
		}
	}
	b.WriteString(`    add.u32 %row0, %row0, %rowStep; bra Z1G_ROW;
Z1G_RED:
    setp.eq.u32 %p0, %lane, 0;
    mov.u64 %addr, s_bv; @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %addr, %off; @%p0 st.shared.f32 [%addr], %bestV;
    mov.u64 %addr, s_bi; @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %addr, %off; @%p0 st.shared.u32 [%addr], %bestI;
    bar.sync 0;
    setp.ne.u32 %p0, %wid, 0; @%p0 bra Z1G_EXIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    mov.u64 %addr, s_bv; @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %addr, %addr, %off; @%p1 ld.shared.f32 %bestV, [%addr];
    mov.u64 %addr, s_bi; @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %addr, %addr, %off; @%p1 ld.shared.u32 %bestI, [%addr];
    shfl.sync.bfly.b32 %oV, %bestV, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %oI, %bestI, 4, 31, 0xffffffff;
    setp.gt.f32 %p0, %oV, %bestV; setp.eq.f32 %p2, %oV, %bestV; setp.lt.u32 %p3, %oI, %bestI; and.pred %p2, %p2, %p3; or.pred %p0, %p0, %p2;
    @%p0 mov.f32 %bestV, %oV; @%p0 mov.u32 %bestI, %oI;
    shfl.sync.bfly.b32 %oV, %bestV, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %oI, %bestI, 2, 31, 0xffffffff;
    setp.gt.f32 %p0, %oV, %bestV; setp.eq.f32 %p2, %oV, %bestV; setp.lt.u32 %p3, %oI, %bestI; and.pred %p2, %p2, %p3; or.pred %p0, %p0, %p2;
    @%p0 mov.f32 %bestV, %oV; @%p0 mov.u32 %bestI, %oI;
    shfl.sync.bfly.b32 %oV, %bestV, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %oI, %bestI, 1, 31, 0xffffffff;
    setp.gt.f32 %p0, %oV, %bestV; setp.eq.f32 %p2, %oV, %bestV; setp.lt.u32 %p3, %oI, %bestI; and.pred %p2, %p2, %p3; or.pred %p0, %p0, %p2;
    @%p0 mov.f32 %bestV, %oV; @%p0 mov.u32 %bestI, %oI;
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra Z1G_EXIT;
    mul.wide.u32 %off, %cta, 8; add.u64 %addr, %pOut, %off;
    st.global.f32 [%addr], %bestV; st.global.u32 [%addr + 4], %bestI;
Z1G_EXIT:
    ret;
}
`)
}

// ============================================================================
// FAMILY Z1e: 4-Lane/Group (128-bit v4.b32 W4!) + 4w x 2r Inline-Sign QKV!
//   Tests whether 128-bit v4.b32 W4 + 4w x 2r beats z1_qkv_w4_r2_l2x_c2 (+10.73%)!
// ============================================================================

type LabZ1eQKV4Cfg struct {
	Name         string
	NWarps       int // 4 or 8
	NRowsPerWarp int // 1 or 2
	MinCTA       int // 2 or 4
}

func EmitLabZ1eQKV4(b *strings.Builder, targetSM int, cfg LabZ1eQKV4Cfg) {
	sm80 := targetSM >= 80
	ldW := "ld.global.nc.v4.b32"
	if sm80 {
		ldW = "ld.global.nc.L2::256B.v4.b32"
	}
	nr := cfg.NRowsPerWarp
	rowsPerCTA := cfg.NWarps * nr
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_wq,  .param .u64 p_wk,  .param .u64 p_wv,
    .param .u64 p_sq,  .param .u64 p_sk,  .param .u64 p_sv,
    .param .u64 p_bq,  .param .u64 p_bk,  .param .u64 p_bv,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_dq,  .param .u64 p_dk,  .param .u64 p_dv,
    .param .u32 p_qDim,.param .u32 p_kvDim,.param .u32 p_K
)
.maxntid 32, %d, 1
%s{
    .reg .pred %%p<4>, %%pR0, %%pR1, %%pAct, %%pb, %%pQ, %%pK;
    .reg .b16 %%hs0, %%hs1;
    .reg .b32 %%w0_<4>, %%w1_<4>, %%x<8>, %%a0, %%a1;
    .reg .s32 %%dp0, %%dp1, %%dtmp;
    .reg .u32 %%lane, %%wid, %%qDim, %%kvDim, %%qkDim, %%M, %%K, %%kHalf, %%nGrp, %%gInP, %%kSub;
    .reg .u32 %%gRowBase, %%rowBase, %%row0, %%row1, %%gBase, %%grp, %%u0, %%u1;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pOut, %%pBias, %%off, %%addr, %%tmp64, %%rOff0, %%rOff1, %%sOff0, %%sOff1;
    .reg .f32 %%acc0, %%acc1, %%gs0, %%gs1, %%f0, %%xSc, %%bv, %%tmp;

    ld.param.u32 %%qDim, [p_qDim]; ld.param.u32 %%kvDim, [p_kvDim]; ld.param.u32 %%K, [p_K];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    mov.u32 %%u0, %%ctaid.x; mul.lo.u32 %%gRowBase, %%u0, %d;
    add.u32 %%qkDim, %%qDim, %%kvDim;
    setp.lt.u32 %%pQ, %%gRowBase, %%qDim; @%%pQ bra Z1E_Q;
    setp.lt.u32 %%pK, %%gRowBase, %%qkDim; @%%pK bra Z1E_K;
    ld.param.u64 %%pw, [p_wv]; ld.param.u64 %%pwSc, [p_sv]; ld.param.u64 %%pBias, [p_bv]; ld.param.u64 %%pOut, [p_dv];
    sub.u32 %%rowBase, %%gRowBase, %%qkDim; mov.u32 %%M, %%kvDim; bra Z1E_RUN;
Z1E_K:
    ld.param.u64 %%pw, [p_wk]; ld.param.u64 %%pwSc, [p_sk]; ld.param.u64 %%pBias, [p_bk]; ld.param.u64 %%pOut, [p_dk];
    sub.u32 %%rowBase, %%gRowBase, %%qDim; mov.u32 %%M, %%kvDim; bra Z1E_RUN;
Z1E_Q:
    ld.param.u64 %%pw, [p_wq]; ld.param.u64 %%pwSc, [p_sq]; ld.param.u64 %%pBias, [p_bq]; ld.param.u64 %%pOut, [p_dq];
    mov.u32 %%rowBase, %%gRowBase; mov.u32 %%M, %%qDim;
Z1E_RUN:
    mad.lo.u32 %%row0, %%wid, %d, %%rowBase;
    setp.lt.u32 %%pR0, %%row0, %%M; @!%%pR0 bra Z1E_EXIT;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 2; and.b32 %%kSub, %%lane, 3;
    mul.wide.u32 %%rOff0, %%row0, %%kHalf;
    mul.wide.u32 %%sOff0, %%row0, %%nGrp; shl.b64 %%sOff0, %%sOff0, 1;
    mov.f32 %%acc0, 0f00000000;
`, cfg.Name, cfg.NWarps, minDir, rowsPerCTA, nr)
	if nr == 2 {
		b.WriteString(`    add.u32 %row1, %row0, 1; setp.lt.u32 %pR1, %row1, %M;
    mul.wide.u32 %rOff1, %row1, %kHalf;
    mul.wide.u32 %sOff1, %row1, %nGrp; shl.b64 %sOff1, %sOff1, 1;
    mov.f32 %acc1, 0f00000000;
`)
	}
	b.WriteString("    mov.u32 %gBase, 0;\nZ1E_KL:\n    add.u32 %grp, %gBase, %gInP; setp.lt.u32 %pAct, %grp, %nGrp;\n    mov.s32 %dp0, 0;\n")
	if nr == 2 {
		b.WriteString("    mov.s32 %dp1, 0;\n")
	}
	fmt.Fprintf(b, `    @!%%pAct bra Z1E_SHFL;
    shl.b32 %%u0, %%grp, 7; shl.b32 %%u1, %%kSub, 5; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%px, %%off;
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%addr];
    ld.global.nc.v4.b32 {%%x4, %%x5, %%x6, %%x7}, [%%addr + 16];
    shl.b32 %%u0, %%grp, 6; shl.b32 %%u1, %%kSub, 4; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%grp, 2;
    add.u64 %%addr, %%pw, %%rOff0; add.u64 %%addr, %%addr, %%tmp64; %s {%%w0_0, %%w0_1, %%w0_2, %%w0_3}, [%%addr];
    add.u64 %%addr, %%pwSc, %%sOff0; add.u64 %%addr, %%addr, %%off; ld.global.nc.b16 %%hs0, [%%addr];
`, ldW)
	if nr == 2 {
		fmt.Fprintf(b, `    @%%pR1 add.u64 %%addr, %%pw, %%rOff1; @%%pR1 add.u64 %%addr, %%addr, %%tmp64; @%%pR1 %s {%%w1_0, %%w1_1, %%w1_2, %%w1_3}, [%%addr];
    @%%pR1 add.u64 %%addr, %%pwSc, %%sOff1; @%%pR1 add.u64 %%addr, %%addr, %%off; @%%pR1 ld.global.nc.b16 %%hs1, [%%addr];
`, ldW)
	}
	for i := 0; i < 4; i++ {
		emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w0_%d", i), false, false)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dp0, %%a0, %%x%d, %%dp0;\n", i*2)
		emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w0_%d", i), true, false)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dp0, %%a1, %%x%d, %%dp0;\n", i*2+1)
		if nr == 2 {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w1_%d", i), false, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp1, %%a0, %%x%d, %%dp1;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w1_%d", i), true, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp1, %%a1, %%x%d, %%dp1;\n", i*2+1)
		}
	}
	b.WriteString(`Z1E_SHFL:
    shfl.sync.bfly.b32 %dtmp, %dp0, 2, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp0, 1, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
`)
	if nr == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %dtmp, %dp1, 2, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp1, 1, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
`)
	}
	b.WriteString(`    setp.eq.and.u32 %p1, %kSub, 0, %pAct; @!%p1 bra Z1E_KN;
    cvt.f32.f16 %gs0, %hs0; cvt.rn.f32.s32 %f0, %dp0; fma.rn.f32 %acc0, %f0, %gs0, %acc0;
`)
	if nr == 2 {
		b.WriteString("    @%pR1 cvt.f32.f16 %gs1, %hs1; @%pR1 cvt.rn.f32.s32 %f0, %dp1; @%pR1 fma.rn.f32 %acc1, %f0, %gs1, %acc1;\n")
	}
	b.WriteString(`Z1E_KN:
    add.u32 %gBase, %gBase, 8; setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra Z1E_KL;
    shfl.sync.bfly.b32 %tmp, %acc0, 16, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0,  8, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0,  4, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
`)
	if nr == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %tmp, %acc1, 16, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc1,  8, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc1,  4, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
`)
	}
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra Z1E_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc]; setp.ne.u64 %pb, %pBias, 0;
    mul.f32 %acc0, %acc0, %xSc; mul.wide.u32 %off, %row0, 4;
    @%pb add.u64 %addr, %pBias, %off; @%pb ld.global.nc.f32 %bv, [%addr]; @%pb add.f32 %acc0, %acc0, %bv;
    add.u64 %addr, %pOut, %off; st.global.f32 [%addr], %acc0;
`)
	if nr == 2 {
		b.WriteString(`    @!%pR1 bra Z1E_EXIT;
    mul.f32 %acc1, %acc1, %xSc; mul.wide.u32 %off, %row1, 4;
    @%pb add.u64 %addr, %pBias, %off; @%pb ld.global.nc.f32 %bv, [%addr]; @%pb add.f32 %acc1, %acc1, %bv;
    add.u64 %addr, %pOut, %off; st.global.f32 [%addr], %acc1;
`)
	}
	b.WriteString("Z1E_EXIT:\n    ret;\n}\n")
}
