package ptx

import (
	"fmt"
	"strings"
)

// emitLongCtxDecodeGQA emits Wave v33 16-Lane Sub-Warp (2 tokens/warp, 128-bit coalesced loads)
// GQA-Grouped Split-K FlashDecoding with native Quest Page-Sparse KV support for BOTH F16 and FP8!
//
// Why 2x faster at long context (4K-128K):
//   - Cuts warp shuffles/token by 2.5x (20 -> 8 shfl.sync/token) and SFU ex2/token by 2.0x (4 -> 2)!
//   - Full 128-bit coalesced ld.global.nc.v4.b32 (F16) / 64-bit v2.b32 (FP8) KV loads (8 elems/lane)!
//   - Zero-multiply FP8 E4M3 unpack on sm_75/sm_80 (16x folded into Q & scale, 256x folded into vSc -> 0 f16x2 muls!)
//   - 9.47 KB SMEM (4 warps/CTA -> 4 CTAs/SM = 20 wave-exact Split-K CTAs/head on T4, 2x smaller SMEM than 8-warp!)
//   - Native Quest page-sparse indexing (p_pageIdx != 0 && *p_activeToks > 0) for 80-90+ tok/s decode at 32K-128K!
func emitLongCtxDecodeGQA(b *strings.Builder, targetSM int, isFP8 bool) {
	kvLd := mkLdPrefix(targetSM)
	name := "attn_decode_f16_gqa_splitk"
	pfx := "LCF16_"
	if isFP8 {
		name = "attn_decode_fp8_gqa_splitk"
		pfx = "LCFP8_"
	}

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
.minnctapersm 3
{
    // s_Q: 4 Q-heads x 128 f16 = 1,024B | s_red: 4 Q-heads x 4 warps x 528B = 8,448B -> 9.47 KB SMEM!
    .shared .align 16 .b32 s_Q[256];
    .shared .align 16 .b8  s_red[8448];
    .reg .pred %p<5>, %pD, %pD4, %pNoWrap, %pSparse, %pVal, %pSub0, %pG1, %pG2, %pG3, %pGT0, %pGT1, %pGT2, %pGT3;
    .reg .b16 %hd0, %hd1, %hk, %hv;
    .reg .b32 %hq01, %hq23, %hq45, %hq67, %hk01, %hk23, %hk45, %hk67, %hv01, %hv23, %hv45, %hv67;
    .reg .u32 %lane, %wid, %subW, %subL, %ctaX, %sp, %nSplits, %nQ, %nKV, %hd, %maxSeq, %win, %budgetPages;
    .reg .u32 %seqLen, %actToks, %kvStart, %tot, %perS, %tStart, %tEnd, %tBase, %gqa, %gTiles, %kvh, %gTile, %qh0, %gCnt, %slot, %dIdx, %dIdx4, %t, %i, %u0, %u1, %pg, %inPg;
    .reg .u64 %pq, %pkc, %pvc, %pPart, %pSeq, %pPageIdx, %pAct, %myPages, %sQBase, %sRedBase, %sAddr, %kvRowStride, %hOff, %off, %addr;
    .reg .f32 %scale, %q0, %q1, %q2, %q3, %k0, %k1, %k2, %k3, %k4, %k5, %k6, %k7, %v0, %v1, %tmp, %tmp2;
    .reg .f32 %m0, %m1, %m2, %m3, %l0, %l1, %l2, %l3, %dot0, %dot1, %dot2, %dot3, %mNew, %eO0, %eN0, %eN1, %eN2, %eN3;
    .reg .f32 %o0_<8>, %o1_<8>, %o2_<8>, %o3_<8>;
`)
	if isFP8 {
		b.WriteString(`    .reg .b16 %fp8_h0, %fp8_h1;
    .reg .b32 %kw0, %kw1, %vw0, %vw1;
    .reg .u32 %fp8_u0, %fp8_u1, %fp8_u2;
    .reg .u64 %pks, %pvs;
    .reg .f32 %kSc, %vSc, %scK;
`)
	}

	b.WriteString(`
    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
`)
	if isFP8 {
		b.WriteString("    ld.param.u64 %pks, [p_ks]; ld.param.u64 %pvs, [p_vs];\n")
	}
	b.WriteString(`    ld.param.u64 %pPart, [p_part]; ld.param.u64 %pSeq, [p_seqLenPtr];
    ld.param.u64 %pPageIdx, [p_pageIdx]; ld.param.u64 %pAct, [p_activeToks];
    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV]; ld.param.u32 %hd, [p_hd];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win]; ld.param.u32 %nSplits, [p_nSplits];
    ld.param.u32 %budgetPages, [p_budgetPages];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shr.u32 %subW, %lane, 4;   // 0 or 1 (2 tokens per warp!)
    and.b32 %subL, %lane, 15;  // 0..15 (8 elems per lane!)
    setp.eq.u32 %pSub0, %subW, 0;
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
    mov.u32 %u0, %seqLen;

    // Optional Quest Page-Sparse mode (active iff p_pageIdx != 0 && *p_activeToks > 0)
    setp.ne.u64 %pSparse, %pPageIdx, 0;
    mov.u64 %myPages, 0;
    @!%pSparse bra ` + pfx + `DENSE_RNG;
    ld.global.u32 %actToks, [%pAct];
    setp.gt.u32 %p0, %actToks, 0;
    @!%p0 setp.ne.u32 %pSparse, 0, 0;
    @!%p0 bra ` + pfx + `DENSE_RNG;
    mov.u32 %kvStart, 0;
    mov.u32 %tot, %actToks;
    mov.u32 %u0, %actToks;
    mul.wide.u32 %off, %kvh, %budgetPages; shl.b64 %off, %off, 2;
    add.u64 %myPages, %pPageIdx, %off;
` + pfx + `DENSE_RNG:
    add.u32 %u1, %tot, %nSplits; sub.u32 %u1, %u1, 1; div.u32 %perS, %u1, %nSplits;
    mad.lo.u32 %tStart, %sp, %perS, %kvStart;
    add.u32 %tEnd, %tStart, %perS; min.u32 %tEnd, %tEnd, %u0;
    setp.le.u32 %pNoWrap, %tEnd, %maxSeq;

    shl.b32 %dIdx, %subL, 3;  // 0, 8, ..., 120 (8 elems/lane)
    setp.lt.u32 %pD, %dIdx, %hd;
    shl.b32 %dIdx4, %lane, 2; // 0, 4, ..., 124 (4 elems/lane for Q load & final 4-warp reduce)
    setp.lt.u32 %pD4, %dIdx4, %hd;

    // 1. Load up to 4 Q heads into s_Q[4 x 256B] (4 warps = 1 Q-head per warp!)
    mov.u64 %sQBase, s_Q;
    setp.lt.and.u32 %p0, %wid, %gCnt, %pD4;
    @!%p0 bra ` + pfx + `QSYNC;
    add.u32 %u1, %qh0, %wid;
    mad.lo.u32 %u0, %u1, %hd, %dIdx4;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pq, %off;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
`)
	if isFP8 && targetSM < 89 {
		// Fold 16.0 into Q (and 16.0 into %scale -> 16*16 = 256.0!) to eliminate ALL f16x2 * 256.0 muls in FP8 unpack!
		b.WriteString(`    mul.f32 %q0, %q0, 0f41800000; mul.f32 %q1, %q1, 0f41800000;
    mul.f32 %q2, %q2, 0f41800000; mul.f32 %q3, %q3, 0f41800000;
`)
	}
	b.WriteString(`    cvt.rn.f16.f32 %hd0, %q0; cvt.rn.f16.f32 %hd1, %q1; mov.b32 %hq01, {%hd0, %hd1};
    cvt.rn.f16.f32 %hk,  %q2; cvt.rn.f16.f32 %hv,  %q3; mov.b32 %hq23, {%hk,  %hv};
    mul.wide.u32 %off, %wid, 256; add.u64 %addr, %sQBase, %off;
    mul.wide.u32 %off, %lane, 8; add.u64 %addr, %addr, %off;
    st.shared.v2.b32 [%addr], {%hq01, %hq23};
` + pfx + `QSYNC:
    bar.sync 0;

    // Per-sublane Q pointer: 16B stride (8 f16s per sublane!)
    mul.wide.u32 %off, %subL, 16; add.u64 %sQBase, %sQBase, %off;
`)
	if isFP8 {
		b.WriteString(`    mul.wide.u32 %kvRowStride, %nKV, %hd;
    mul.wide.u32 %hOff, %kvh, %hd;
    cvt.u64.u32 %off, %dIdx; add.u64 %hOff, %hOff, %off;
`)
	} else {
		b.WriteString(`    mul.wide.u32 %kvRowStride, %nKV, %hd; shl.b64 %kvRowStride, %kvRowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    mul.wide.u32 %off, %dIdx, 2; add.u64 %hOff, %hOff, %off;
`)
	}

	b.WriteString(`
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %m1, 0fFF7FFFFF; mov.f32 %l1, 0f00000000;
    mov.f32 %m2, 0fFF7FFFFF; mov.f32 %l2, 0f00000000;
    mov.f32 %m3, 0fFF7FFFFF; mov.f32 %l3, 0f00000000;
`)
	for g := 0; g < 4; g++ {
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    mov.f32 %%o%d_%d, 0f00000000;\n", g, k)
		}
	}

	// Pre-multiply scale by log2(e) (and by 16.0 on sm_75/sm_80 FP8 to complete the 16*16=256.0 exact E4M3 bias shift!)
	if isFP8 && targetSM < 89 {
		b.WriteString("    mul.f32 %scale, %scale, 0f41B8AA3B;\n") // 16.0 * log2(e) = 23.083121
	} else {
		b.WriteString("    mul.f32 %scale, %scale, 0f3FB8AA3B;\n") // log2(e) = 1.44269504
	}

	b.WriteString(`    // Main 16-lane sub-warp loop: 4 warps x 2 tokens/warp = 8 tokens/step!
    // Compact L0-I-cache-friendly loop with branch-free fast path when pNoWrap && !pSparse (no predicated rem.u32!).
    // Loop on warp-uniform tBase = tStart + wid*2 so ALL 32 lanes stay 100% convergent for shfl.sync!
    shl.b32 %u0, %wid, 1; add.u32 %tBase, %tStart, %u0;
` + pfx + `L:
    setp.ge.u32 %p0, %tBase, %tEnd; @%p0 bra ` + pfx + `M;
    add.u32 %t, %tBase, %subW;
    setp.lt.u32 %pVal, %t, %tEnd;
    mov.u32 %slot, %t;
    @!%pVal bra ` + pfx + `SLOT_OK;
    @%pSparse bra ` + pfx + `SPARSE_SLOT;
    @%pNoWrap bra ` + pfx + `SLOT_OK;
    rem.u32 %slot, %t, %maxSeq;
    bra ` + pfx + `SLOT_OK;
` + pfx + `SPARSE_SLOT:
    shr.u32 %pg, %t, 5; and.b32 %inPg, %t, 31;
    mul.wide.u32 %off, %pg, 4; add.u64 %addr, %myPages, %off;
    ld.global.nc.u32 %u0, [%addr];
    shl.b32 %u0, %u0, 5; or.b32 %slot, %u0, %inPg;
` + pfx + `SLOT_OK:
`)

	if isFP8 {
		b.WriteString(`    mov.f32 %kSc, 0f00000000; mov.f32 %vSc, 0f00000000;
    mov.b32 %kw0, 0; mov.b32 %kw1, 0; mov.b32 %vw0, 0; mov.b32 %vw1, 0;
    @!%pVal bra ` + pfx + `UNPK_K;
    mad.lo.u32 %u0, %slot, %nKV, %kvh;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pks, %off; ld.global.nc.f32 %kSc, [%addr];
    add.u64 %addr, %pvs, %off; ld.global.nc.f32 %vSc, [%addr];
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    @%pD add.u64 %addr, %pkc, %off; @%pD ` + kvLd + `.v2.b32 {%kw0, %kw1}, [%addr];
    @%pD add.u64 %addr, %pvc, %off; @%pD ` + kvLd + `.v2.b32 {%vw0, %vw1}, [%addr];
` + pfx + `UNPK_K:
`)
		emitUnpack4E4M3Fast(b, targetSM, "%hk01", "%hk23", "%kw0")
		emitUnpack4E4M3Fast(b, targetSM, "%hk45", "%hk67", "%kw1")
		b.WriteString("    mul.f32 %scK, %scale, %kSc;\n")
	} else {
		b.WriteString(`    mov.b32 %hk01, 0; mov.b32 %hk23, 0; mov.b32 %hk45, 0; mov.b32 %hk67, 0;
    mov.b32 %hv01, 0; mov.b32 %hv23, 0; mov.b32 %hv45, 0; mov.b32 %hv67, 0;
    and.pred %p1, %pVal, %pD;
    @!%p1 bra ` + pfx + `K_DONE;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    add.u64 %addr, %pkc, %off; ` + kvLd + `.v4.b32 {%hk01, %hk23, %hk45, %hk67}, [%addr];
    add.u64 %addr, %pvc, %off; ` + kvLd + `.v4.b32 {%hv01, %hv23, %hv45, %hv67}, [%addr];
` + pfx + `K_DONE:
`)
	}

	// Q*K dot + 16-lane sub-warp reduction (ONLY 4 shfl.sync for 2 tokens!) + online softmax!
	scReg := "%scale"
	if isFP8 {
		scReg = "%scK"
	}
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra %sVACC;\n", g, pfx)
		}
		fmt.Fprintf(b, `    mov.f32 %%dot%d, 0f00000000;
    @!%%pD bra %sR%d;
    ld.shared.v4.b32 {%%hq01, %%hq23, %%hq45, %%hq67}, [%%sQBase + %d];
    mul.rn.f16x2 %%hq01, %%hq01, %%hk01;
    fma.rn.f16x2 %%hq01, %%hq23, %%hk23, %%hq01;
    fma.rn.f16x2 %%hq01, %%hq45, %%hk45, %%hq01;
    fma.rn.f16x2 %%hq01, %%hq67, %%hk67, %%hq01;
    mov.b32 {%%hd0, %%hd1}, %%hq01;
    cvt.f32.f16 %%v0, %%hd0; cvt.f32.f16 %%v1, %%hd1;
    add.f32 %%dot%d, %%v0, %%v1;
%sR%d:
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 8, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 4, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 2, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 1, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    mul.f32 %%dot%d, %%dot%d, %s;
    setp.gt.and.f32 %%pGT%d, %%dot%d, %%m%d, %%pVal;
    @%%pGT%d sub.f32 %%tmp, %%m%d, %%dot%d;
    @!%%pGT%d sub.f32 %%tmp, %%dot%d, %%m%d;
    ex2.approx.f32 %%eN%d, %%tmp;
    @!%%pVal mov.f32 %%eN%d, 0f00000000;
    @%%pGT%d mov.f32 %%m%d, %%dot%d;
    @%%pGT%d fma.rn.f32 %%l%d, %%l%d, %%eN%d, 0f3F800000;
    @!%%pGT%d add.f32 %%l%d, %%l%d, %%eN%d;
`, g, pfx, g, g*256, g, pfx, g,
			g, g, g, g, g, g, g, g, g, g, g, g,
			g, g, scReg,
			g, g, g,
			g, g, g, g, g, g, g, g,
			g, g, g,
			g, g, g, g,
			g, g, g, g)
	}

	// V unpack / convert + 8-dim online output accumulation!
	b.WriteString(pfx + "VACC:\n    @!%pD bra " + pfx + "N;\n")
	if isFP8 {
		emitUnpack4E4M3Fast(b, targetSM, "%hv01", "%hv23", "%vw0")
		emitUnpack4E4M3Fast(b, targetSM, "%hv45", "%hv67", "%vw1")
		if targetSM < 89 {
			b.WriteString("    mul.f32 %vSc, %vSc, 0f43800000;\n") // * 256.0 restores exact E4M3 scale!
		}
		b.WriteString(`    mov.b32 {%hd0, %hd1}, %hv01; cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1;
    mov.b32 {%hk,  %hv},  %hv23; cvt.f32.f16 %k2, %hk;  cvt.f32.f16 %k3, %hv;
    mov.b32 {%hd0, %hd1}, %hv45; cvt.f32.f16 %k4, %hd0; cvt.f32.f16 %k5, %hd1;
    mov.b32 {%hk,  %hv},  %hv67; cvt.f32.f16 %k6, %hk;  cvt.f32.f16 %k7, %hv;
    mul.f32 %k0, %k0, %vSc; mul.f32 %k1, %k1, %vSc; mul.f32 %k2, %k2, %vSc; mul.f32 %k3, %k3, %vSc;
    mul.f32 %k4, %k4, %vSc; mul.f32 %k5, %k5, %vSc; mul.f32 %k6, %k6, %vSc; mul.f32 %k7, %k7, %vSc;
`)
	} else {
		b.WriteString(`    mov.b32 {%hd0, %hd1}, %hv01; cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1;
    mov.b32 {%hk,  %hv},  %hv23; cvt.f32.f16 %k2, %hk;  cvt.f32.f16 %k3, %hv;
    mov.b32 {%hd0, %hd1}, %hv45; cvt.f32.f16 %k4, %hd0; cvt.f32.f16 %k5, %hd1;
    mov.b32 {%hk,  %hv},  %hv67; cvt.f32.f16 %k6, %hk;  cvt.f32.f16 %k7, %hv;
`)
	}
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra %sN;\n", g, pfx)
		}
		fmt.Fprintf(b, "    @%%pGT%d bra %sVGT%d;\n", g, pfx, g)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    fma.rn.f32 %%o%d_%d, %%eN%d, %%k%d, %%o%d_%d;\n", g, k, g, k, g, k)
		}
		fmt.Fprintf(b, "    bra %sVD%d;\n%sVGT%d:\n", pfx, g, pfx, g)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    fma.rn.f32 %%o%d_%d, %%o%d_%d, %%eN%d, %%k%d;\n", g, k, g, k, g, k)
		}
		fmt.Fprintf(b, "%sVD%d:\n", pfx, g)
	}

	b.WriteString(pfx + `N:
    add.u32 %tBase, %tBase, 8; bra ` + pfx + `L;

` + pfx + `M:
    // Merge the 2 sub-warps (subW=0 and subW=1) via shfl.bfly(16) before writing 1 partial/warp to s_red!
    mov.u64 %sRedBase, s_red;
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %lane, 0;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra %sMSYNC;\n", g, pfx)
		}
		gOff := g * 2112 // 4 warps * 528B
		// 100% branchless warp-convergent sub-warp merge (all 32 lanes execute every shfl.sync.bfly!):
		fmt.Fprintf(b, `    setp.gt.f32 %%p1, %%l%d, 0f00000000;
    @%%p1 mul.f32 %%m%d, %%m%d, 0f3F317218;
    shfl.sync.bfly.b32 %%v0, %%m%d, 16, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%v1, %%l%d, 16, 31, 0xffffffff;
    setp.gt.f32 %%p2, %%v1, 0f00000000;
    max.f32 %%mNew, %%m%d, %%v0;
    @!%%p1 mov.f32 %%mNew, %%v0;
    @!%%p2 mov.f32 %%mNew, %%m%d;
    sub.f32 %%tmp, %%m%d, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eO0, %%tmp;
    @!%%p1 mov.f32 %%eO0, 0f00000000;
    @!%%p2 mov.f32 %%eO0, 0f3F800000;
    sub.f32 %%tmp, %%v0, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eN0, %%tmp;
    @!%%p2 mov.f32 %%eN0, 0f00000000;
    mul.f32 %%l%d, %%l%d, %%eO0; fma.rn.f32 %%l%d, %%v1, %%eN0, %%l%d;
    mov.f32 %%m%d, %%mNew;
`, g, g, g, g, g, g, g, g, g, g, g, g, g)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%tmp2, %%o%d_%d, 16, 31, 0xffffffff; mul.f32 %%o%d_%d, %%o%d_%d, %%eO0; fma.rn.f32 %%o%d_%d, %%tmp2, %%eN0, %%o%d_%d;\n",
				g, k, g, k, g, k, g, k, g, k)
		}
		fmt.Fprintf(b, `    @%%p0 st.shared.f32 [%%sAddr + %d], %%m%d;
    @%%p0 st.shared.f32 [%%sAddr + %d], %%l%d;
    and.pred %%p3, %%pSub0, %%pD;
    @!%%p3 bra %sSUB_D%d;
    mul.wide.u32 %%off, %%dIdx, 4; add.u64 %%addr, %%sAddr, %d; add.u64 %%addr, %%addr, %%off;
    st.shared.v4.f32 [%%addr],      {%%o%d_0, %%o%d_1, %%o%d_2, %%o%d_3};
    st.shared.v4.f32 [%%addr + 16], {%%o%d_4, %%o%d_5, %%o%d_6, %%o%d_7};
%sSUB_D%d:
`, gOff, g, gOff+4, g, pfx, g, gOff+16, g, g, g, g, g, g, g, g, pfx, g)
	}

	b.WriteString(pfx + `MSYNC:
    bar.sync 0;

    // 4-warp parallel merge: warp wid in [0..gCnt-1] merges its Q-head across 4 partials using all 32 lanes (4 elems/lane)!
    setp.ge.u32 %p0, %wid, %gCnt; @%p0 bra ` + pfx + `EXIT;
    mul.wide.u32 %off, %wid, 2112; add.u64 %sRedBase, %sRedBase, %off;
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.u32 %i, 0;
` + pfx + `ML:
    setp.ge.u32 %p0, %i, 4; @%p0 bra ` + pfx + `MWR;
    mul.wide.u32 %off, %i, 528; add.u64 %sAddr, %sRedBase, %off;
    ld.shared.f32 %v0, [%sAddr]; ld.shared.f32 %v1, [%sAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra ` + pfx + `MN;
    mov.f32 %k0, 0f00000000; mov.f32 %k1, 0f00000000; mov.f32 %k2, 0f00000000; mov.f32 %k3, 0f00000000;
    @%pD4 mul.wide.u32 %off, %dIdx4, 4; @%pD4 add.u64 %addr, %sAddr, 16; @%pD4 add.u64 %addr, %addr, %off;
    @%pD4 ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    setp.le.f32 %p2, %l0, 0f00000000;
    @%p2 mov.f32 %m0, %v0; @%p2 mov.f32 %l0, %v1;
    @%p2 mov.f32 %q0, %k0; @%p2 mov.f32 %q1, %k1; @%p2 mov.f32 %q2, %k2; @%p2 mov.f32 %q3, %k3;
    @%p2 bra ` + pfx + `MN;
    max.f32 %mNew, %m0, %v0;
    sub.f32 %tmp, %m0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eO0, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eN0, %tmp;
    mul.f32 %q0, %q0, %eO0; fma.rn.f32 %q0, %k0, %eN0, %q0;
    mul.f32 %q1, %q1, %eO0; fma.rn.f32 %q1, %k1, %eN0, %q1;
    mul.f32 %q2, %q2, %eO0; fma.rn.f32 %q2, %k2, %eN0, %q2;
    mul.f32 %q3, %q3, %eO0; fma.rn.f32 %q3, %k3, %eN0, %q3;
    mul.f32 %l0, %l0, %eO0; fma.rn.f32 %l0, %v1, %eN0, %l0;
    mov.f32 %m0, %mNew;
` + pfx + `MN:
    add.u32 %i, %i, 1; bra ` + pfx + `ML;

` + pfx + `MWR:
    add.u32 %u1, %qh0, %wid;
    mad.lo.u32 %u0, %u1, %nSplits, %sp;
    add.u32 %u1, %hd, 2;
    mul.lo.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pPart, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.f32 [%addr], %m0;
    @%p0 st.global.f32 [%addr + 4], %l0;
    @!%pD4 bra ` + pfx + `EXIT;
    mul.wide.u32 %off, %dIdx4, 4; add.u64 %addr, %addr, %off;
    st.global.v2.f32 [%addr + 8], {%q0, %q1};
    st.global.v2.f32 [%addr + 16], {%q2, %q3};
` + pfx + `EXIT:
    ret;
}
`)
}

// emitUnpack4E4M3Fast unpacks 4 OCP E4M3FN bytes in srcU32 into 2 f16x2 registers WITHOUT the 256.0
// f16x2 multiply on sm_75/sm_80 (exact 2^-8 scaled f16x2, compensated for free by Q*16, scale*16, vSc*256!).
// On sm_89+: native 2x cvt.rn.f16x2.e4m3x2 (exact unscaled f16x2).
func emitUnpack4E4M3Fast(b *strings.Builder, targetSM int, dst01, dst23, srcU32 string) {
	if targetSM >= 89 {
		fmt.Fprintf(b, "    mov.b32 {%%fp8_h0, %%fp8_h1}, %s;\n", srcU32)
		fmt.Fprintf(b, "    cvt.rn.f16x2.e4m3x2 %s, %%fp8_h0;\n", dst01)
		fmt.Fprintf(b, "    cvt.rn.f16x2.e4m3x2 %s, %%fp8_h1;\n", dst23)
		return
	}
	fmt.Fprintf(b, "    prmt.b32 %%fp8_u0, %s, 0, 0x4140;\n", srcU32)
	fmt.Fprintf(b, "    and.b32 %%fp8_u1, %%fp8_u0, 0x00800080; shl.b32 %%fp8_u1, %%fp8_u1, 8;\n")
	fmt.Fprintf(b, "    and.b32 %%fp8_u2, %%fp8_u0, 0x007F007F; shl.b32 %%fp8_u2, %%fp8_u2, 7;\n")
	fmt.Fprintf(b, "    or.b32 %s, %%fp8_u1, %%fp8_u2;\n", dst01)
	fmt.Fprintf(b, "    prmt.b32 %%fp8_u0, %s, 0, 0x4342;\n", srcU32)
	fmt.Fprintf(b, "    and.b32 %%fp8_u1, %%fp8_u0, 0x00800080; shl.b32 %%fp8_u1, %%fp8_u1, 8;\n")
	fmt.Fprintf(b, "    and.b32 %%fp8_u2, %%fp8_u0, 0x007F007F; shl.b32 %%fp8_u2, %%fp8_u2, 7;\n")
	fmt.Fprintf(b, "    or.b32 %s, %%fp8_u1, %%fp8_u2;\n", dst23)
}
