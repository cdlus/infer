package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// Family E: B=32 Register-Direct W4A8 (KSlices=2 vs 4!) & B=64 TC 64x64 Sweeps
// Targets 61% of B=32 runtime (currently hardcoded to kSlices=2!) and 75% of B=64!
// ============================================================================

type LabW4Reg32Cfg struct {
	Name           string
	KSlices        int  // 2 (128 thr, prod) or 4 (256 thr!)
	UnsignedNibble bool // true = xSum8, false = inline sign
	MinCTA         int  // 0 or 2
}

// EmitLabW4Reg32 emits a standalone parameterized 16x32 Register-Direct W4A8 GEMM (NSlices=2, KSlices=2 or 4).
// Exact 10-param signature of gemm_w4a8_reg_16x32. Grid: (1, ceil(M/16), 1), Block: (2*KSlices*32, 1, 1).
func EmitLabW4Reg32(b *strings.Builder, targetSM int, cfg LabW4Reg32Cfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := 2 * cfg.KSlices * 32 // 128 (KSlices=2) or 256 (KSlices=4)
	sredElems := threads * 8        // 8 floats/lane -> 4KB (KSlices=2) or 8KB (KSlices=4)
	wStep := cfg.KSlices * 64
	xStep := cfg.KSlices * 128
	scStep := cfg.KSlices * 2
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w4,   .param .u64 p_x,
    .param .u64 p_wScale, .param .u64 p_xScale,
    .param .u64 p_out,  .param .u64 p_bias,
    .param .u32 p_M,    .param .u32 p_K,
    .param .u32 p_B,    .param .u32 p_mode
)
.maxntid %d, 1, 1
%s{
    .shared .align 16 .f32 s_red[%d];
    .reg .pred %%pg, %%pb, %%pr, %%pF16;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<4>, %%y<4>;
    .reg .s32 %%c<8>, %%s<4>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpN, %%warpK, %%g, %%t, %%rowBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%mode, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%sBase, %%off, %%addr, %%tmp64;
    .reg .u64 %%wPtr0, %%wPtr1, %%xPtr0, %%xPtr1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<8>, %%r<4>, %%gs0, %%gs1, %%xs<4>, %%f0, %%rv, %%bv0, %%bv1;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale]; ld.param.u64 %%pxSc, [p_xScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, 4;

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    and.b32 %%warpN, %%wid, 1;
    shr.u32 %%warpK, %%wid, 1;
    shr.u32 %%g, %%lane, 2; and.b32 %%t, %%lane, 3;

    add.u32 %%myRow0, %%rowBase, %%g; add.u32 %%myRow1, %%myRow0, 8;
    sub.u32 %%u1, %%M, 1;
    min.u32 %%ldRow0, %%myRow0, %%u1; min.u32 %%ldRow1, %%myRow1, %%u1;

    shl.b32 %%u0, %%warpN, 4;
    sub.u32 %%u1, %%B, 1;
    add.u32 %%u2, %%u0, %%g; min.u32 %%ldTok0, %%u2, %%u1;
    add.u32 %%u2, %%u2, 8;   min.u32 %%ldTok1, %%u2, %%u1;
    shl.b32 %%u2, %%t, 1; add.u32 %%tt0, %%u0, %%u2;

    mov.f32 %%facc0, 0f00000000; mov.f32 %%facc1, 0f00000000; mov.f32 %%facc2, 0f00000000; mov.f32 %%facc3, 0f00000000;
    mov.f32 %%facc4, 0f00000000; mov.f32 %%facc5, 0f00000000; mov.f32 %%facc6, 0f00000000; mov.f32 %%facc7, 0f00000000;

    shr.u32 %%nGrp, %%K, 7;
    mov.u32 %%grp, %%warpK;
    setp.ge.u32 %%pg, %%grp, %%nGrp; @%%pg bra LR32_RED;

    shr.u32 %%u1, %%K, 1;
    shl.b32 %%u0, %%warpK, 6; shl.b32 %%u2, %%t, 4; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldRow0, %%u1; add.u64 %%wPtr0, %%pw, %%off; add.u64 %%wPtr0, %%wPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldRow1, %%u1; add.u64 %%wPtr1, %%pw, %%off; add.u64 %%wPtr1, %%wPtr1, %%tmp64;

    shl.b32 %%u0, %%warpK, 7; shl.b32 %%u2, %%t, 5; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldTok0, %%K; add.u64 %%xPtr0, %%px, %%off; add.u64 %%xPtr0, %%xPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldTok1, %%K; add.u64 %%xPtr1, %%px, %%off; add.u64 %%xPtr1, %%xPtr1, %%tmp64;

    mad.lo.u32 %%u0, %%ldRow0, %%nGrp, %%warpK; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr0, %%pwSc, %%off;
    mad.lo.u32 %%u0, %%ldRow1, %%nGrp, %%warpK; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr1, %%pwSc, %%off;

LR32_LOOP:
    mov.s32 %%c0, 0; mov.s32 %%c1, 0; mov.s32 %%c2, 0; mov.s32 %%c3, 0;
    mov.s32 %%c4, 0; mov.s32 %%c5, 0; mov.s32 %%c6, 0; mov.s32 %%c7, 0;
    %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0]; add.u64 %%wPtr0, %%wPtr0, %d;
    %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1]; add.u64 %%wPtr1, %%wPtr1, %d;
    ld.global.nc.b16 %%hs0, [%%scPtr0]; add.u64 %%scPtr0, %%scPtr0, %d;
    ld.global.nc.b16 %%hs1, [%%scPtr1]; add.u64 %%scPtr1, %%scPtr1, %d;
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1];
`, cfg.Name, threads, minDir, sredElems, ldW4, wStep, ldW4, wStep, scStep, scStep)
	for half := 0; half < 2; half++ {
		if half == 1 {
			fmt.Fprintf(b, `    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0 + 16];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1 + 16];
    add.u64 %%xPtr0, %%xPtr0, %d; add.u64 %%xPtr1, %%xPtr1, %d;
`, xStep, xStep)
		}
		for j := 0; j < 2; j++ {
			i := half*2 + j
			if sm80 {
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, cfg.UnsignedNibble)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), false, cfg.UnsignedNibble)
				emitW4UnpackExpr(b, "%a2", fmt.Sprintf("%%p%d", i), true, cfg.UnsignedNibble)
				emitW4UnpackExpr(b, "%a3", fmt.Sprintf("%%q%d", i), true, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c0, %%c1, %%c4, %%c5}, {%%a0, %%a1, %%a2, %%a3}, {%%x%d, %%x%d}, {%%c0, %%c1, %%c4, %%c5};\n", j*2, j*2+1)
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c2, %%c3, %%c6, %%c7}, {%%a0, %%a1, %%a2, %%a3}, {%%y%d, %%y%d}, {%%c2, %%c3, %%c6, %%c7};\n", j*2, j*2+1)
			} else {
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};\n", j*2)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a0}, {%%y%d}, {%%c2, %%c3};\n", j*2)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", i), true, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};\n", j*2+1)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a1}, {%%y%d}, {%%c2, %%c3};\n", j*2+1)
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a0}, {%%x%d}, {%%c4, %%c5};\n", j*2)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a0}, {%%y%d}, {%%c6, %%c7};\n", j*2)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a1}, {%%x%d}, {%%c4, %%c5};\n", j*2+1)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a1}, {%%y%d}, {%%c6, %%c7};\n", j*2+1)
			}
		}
	}
	if cfg.UnsignedNibble {
		b.WriteString(`    sub.u32 %u1, %B, 1;
    min.u32 %u0, %tt0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s0, [%addr + 4096];
    add.u32 %u0, %tt0, 1; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s1, [%addr + 4096];
    add.u32 %u0, %tt0, 8; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s2, [%addr + 4096];
    add.u32 %u0, %tt0, 9; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s3, [%addr + 4096];
    sub.s32 %c0, %c0, %s0; sub.s32 %c4, %c4, %s0;
    sub.s32 %c1, %c1, %s1; sub.s32 %c5, %c5, %s1;
    sub.s32 %c2, %c2, %s2; sub.s32 %c6, %c6, %s2;
    sub.s32 %c3, %c3, %s3; sub.s32 %c7, %c7, %s3;
`)
	}
	fmt.Fprintf(b, `    cvt.f32.f16 %%gs0, %%hs0; cvt.f32.f16 %%gs1, %%hs1;
    cvt.rn.f32.s32 %%f0, %%c0; fma.rn.f32 %%facc0, %%f0, %%gs0, %%facc0;
    cvt.rn.f32.s32 %%f0, %%c1; fma.rn.f32 %%facc1, %%f0, %%gs0, %%facc1;
    cvt.rn.f32.s32 %%f0, %%c2; fma.rn.f32 %%facc2, %%f0, %%gs0, %%facc2;
    cvt.rn.f32.s32 %%f0, %%c3; fma.rn.f32 %%facc3, %%f0, %%gs0, %%facc3;
    cvt.rn.f32.s32 %%f0, %%c4; fma.rn.f32 %%facc4, %%f0, %%gs1, %%facc4;
    cvt.rn.f32.s32 %%f0, %%c5; fma.rn.f32 %%facc5, %%f0, %%gs1, %%facc5;
    cvt.rn.f32.s32 %%f0, %%c6; fma.rn.f32 %%facc6, %%f0, %%gs1, %%facc6;
    cvt.rn.f32.s32 %%f0, %%c7; fma.rn.f32 %%facc7, %%f0, %%gs1, %%facc7;
    add.u32 %%grp, %%grp, %d;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    @%%pg bra LR32_LOOP;

LR32_RED:
    // Store every warp's accumulators indexed by [warpK * 2 + warpN][lane] (1024B/warp)
    mov.u64 %%sBase, s_red;
    mul.wide.u32 %%off, %%tidx, 32; add.u64 %%addr, %%sBase, %%off;
    st.shared.v4.f32 [%%addr],      {%%facc0, %%facc1, %%facc2, %%facc3};
    st.shared.v4.f32 [%%addr + 16], {%%facc4, %%facc5, %%facc6, %%facc7};
    bar.sync 0;
    setp.ne.u32 %%pg, %%warpK, 0; @%%pg bra LR32_EXIT;
    shl.b32 %%u0, %%warpN, 5; add.u32 %%u0, %%u0, %%lane;
    mul.wide.u32 %%off, %%u0, 32; add.u64 %%addr, %%sBase, %%off;
`, cfg.KSlices)
	// Each K-slice stride is 2 warps = 2048B!
	for w := 1; w < cfg.KSlices; w++ {
		offB := w * 2048
		fmt.Fprintf(b, `    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%facc0, %%facc0, %%r0; add.f32 %%facc1, %%facc1, %%r1;
    add.f32 %%facc2, %%facc2, %%r2; add.f32 %%facc3, %%facc3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%facc4, %%facc4, %%r0; add.f32 %%facc5, %%facc5, %%r1;
    add.f32 %%facc6, %%facc6, %%r2; add.f32 %%facc7, %%facc7, %%r3;
`, offB, offB+16)
	}
	for k := 0; k < 4; k++ {
		offT := (k/2)*8 + (k % 2)
		fmt.Fprintf(b, "    add.u32 %%u0, %%tt0, %d; setp.lt.u32 %%pg, %%u0, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%u0, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", offT, k, k)
	}
	b.WriteString(`    mul.f32 %facc0, %facc0, %xs0; mul.f32 %facc1, %facc1, %xs1;
    mul.f32 %facc2, %facc2, %xs2; mul.f32 %facc3, %facc3, %xs3;
    mul.f32 %facc4, %facc4, %xs0; mul.f32 %facc5, %facc5, %xs1;
    mul.f32 %facc6, %facc6, %xs2; mul.f32 %facc7, %facc7, %xs3;
    ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias]; ld.param.u32 %mode, [p_mode];
    setp.eq.u32 %pF16, %mode, 3; setp.eq.u32 %pr, %mode, 1; setp.ne.u64 %pb, %pbias, 0;
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.and.u32 %pg, %myRow0, %M, %pb; @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    setp.lt.and.u32 %pg, %myRow1, %M, %pb; @%pg mul.wide.u32 %off, %myRow1, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
	for m := 0; m < 2; m++ {
		rowReg := "%myRow0"
		if m == 1 {
			rowReg = "%myRow1"
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra LR32_M%d_END;\n", rowReg, m)
		for k := 0; k < 4; k++ {
			idx := m*4 + k
			offT := (k/2)*8 + (k % 2)
			fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra LR32_E_%d_%d;
    @%%pF16 bra LR32_H_%d_%d;
    add.f32 %%f0, %%facc%d, %%bv%d;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%rv;
    st.global.f32 [%%addr], %%f0;
    bra LR32_E_%d_%d;
LR32_H_%d_%d:
    cvt.rn.f16.f32 %%h0, %%facc%d;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
LR32_E_%d_%d:
`, offT, m, k, m, k, idx, m, rowReg, m, k, m, k, idx, rowReg, m, k)
		}
		fmt.Fprintf(b, "LR32_M%d_END:\n", m)
	}
	b.WriteString("LR32_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// Family E2: Parameterized 64x64 W4A8 TC GEMM F16-Out (+Split-K) for B=64
// Sweeps SwizzleM (0 vs 8), MinCTA (0 vs 2 vs 3), and lean reg allocation!
// ============================================================================

type LabW4TC64Cfg struct {
	Name     string
	SwizzleM int // 0 or 8
	MinCTA   int // 0, 2, or 3
}

func EmitLabW4TC64F16(b *strings.Builder, targetSM int, cfg LabW4TC64Cfg) {
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w4,   .param .u64 p_x,
    .param .u64 p_wScale, .param .u64 p_xScale,
    .param .u64 p_out,  .param .u64 p_bias,
    .param .u32 p_M,    .param .u32 p_K,
    .param .u32 p_B,    .param .u32 p_mode
)
.maxntid 256, 1, 1
%s{
    .shared .align 128 .b32 s_buf[4096];
    .reg .pred %%pg, %%pSplitK;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>, %%rx<4>;
    .reg .s32 %%c<16>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok;
    .reg .u32 %%M, %%K, %%B, %%totalGrp, %%splitK, %%zId, %%grpStart, %%grpEnd, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<16>, %%gs0, %%gs1, %%xs<8>, %%f0;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    shr.u32 %%warpM, %%wid, 1; and.b32 %%warpN, %%wid, 1;
    shr.u32 %%lx, %%tidx, 2; and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4; shl.b32 %%lcW4B, %%lc, 3;
    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;
    shr.u32 %%u0, %%lane, 1; and.b32 %%u0, %%u0, 3; shl.b32 %%swzB, %%u0, 4;
    and.b32 %%u0, %%lane, 15; shr.u32 %%u0, %%u0, 1; and.b32 %%u0, %%u0, 3; shl.b32 %%swzW, %%u0, 4;

    mov.u32 %%u0, %%ctaid.y; mov.u32 %%u1, %%ctaid.x;
`, cfg.Name, minDir)
	if cfg.SwizzleM == 8 {
		b.WriteString(`    mov.u32 %tt, %nctaid.x;
    setp.le.u32 %pg, %tt, 1; @%pg bra LAB64F_NOSWZ;
    mad.lo.u32 %grp, %u0, %tt, %u1;
    mov.u32 %u0, %nctaid.y;
    shl.b32 %u1, %tt, 3;
    div.u32 %myRow0, %grp, %u1; rem.u32 %myTok0, %grp, %u1;
    shl.b32 %myRow, %myRow0, 3;
    sub.u32 %tt, %u0, %myRow; min.u32 %tt, %tt, 8;
    rem.u32 %u1, %myTok0, %tt; add.u32 %u0, %myRow, %u1;
    div.u32 %u1, %myTok0, %tt;
LAB64F_NOSWZ:
`)
	}
	b.WriteString(`    shl.b32 %rowBase, %u0, 6; shl.b32 %tokBase, %u1, 6;
`)
	emitW4TC64x64Core(b, "LAB64F", 4, targetSM)
}

// ============================================================================
// Family F: Zero-SMEM Register-Cached RMSNormI8, QuantF32ToI8 & Had32Quant
// Targets ~1.0ms/step elementwise overhead (Norm2 + QAttn + Had32Quant)!
// ============================================================================

type LabNormQuantCfg struct {
	Name     string
	NWarps   int  // 2, 4, or 8 (RMSNorm/Quant) | 8 or 16 (Had32Quant)
	RegCache bool // true = ZERO large SMEM buffer (keep values in registers!)
	MinCTA   int  // 0, 2, or 4
	MaxK     int  // 4096 (RMSNorm/Quant) or 12288 (Had32Quant)
}

// EmitLabRMSNormI8 emits a parameterized RMSNorm + INT8 (+ xSum8) kernel with exact 7-param signature of rmsnorm_i8_f32.
// Grid: (B, 1, 1), Block: (NWarps*32, 1, 1).
func EmitLabRMSNormI8(b *strings.Builder, _ int, cfg LabNormQuantCfg) {
	threads := cfg.NWarps * 32
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	maxIters := (cfg.MaxK/4 + threads - 1) / threads // e.g. K=2560/4096: 4 iters @ 256thr, 8 iters @ 128thr
	sXwDecl := ""
	if !cfg.RegCache {
		sXwDecl = "    .shared .align 16 .f32 s_xw[4096];\n"
	}
	rvDecl := ""
	if cfg.RegCache {
		rvDecl = fmt.Sprintf("    .reg .f32 %%rv<%d>;\n", maxIters*4)
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x,     .param .u64 p_w,
    .param .u64 p_out,   .param .u64 p_scale,
    .param .u32 p_K,     .param .f32 p_eps,
    .param .u32 p_addOne
)
.maxntid %d, 1, 1
%s{
%s    .shared .align 16 .f32 smem[64];
    .reg .pred %%p<4>, %%pSmem, %%pGrp;
    .reg .b32 %%q<4>, %%pk, %%ones;
    .reg .s32 %%gsum, %%gtmp;
    .reg .u32 %%tidx, %%wid, %%lane, %%bidx, %%K, %%K4, %%nGrp, %%grp, %%i, %%addOne, %%u0;
    .reg .u64 %%px, %%pw, %%pout, %%psc, %%pxSum, %%off, %%addr, %%sbase, %%sxw, %%saddr;
    .reg .f32 %%eps, %%ss, %%mx, %%tmp, %%invRms, %%one, %%scale, %%invS;
    .reg .f32 %%v0, %%v1, %%v2, %%v3, %%w0, %%w1, %%w2, %%w3, %%a0, %%a1, %%a2, %%a3;
%s
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pw, [p_w]; ld.param.u64 %%pout, [p_out]; ld.param.u64 %%psc, [p_scale];
    ld.param.u32 %%K, [p_K]; ld.param.f32 %%eps, [p_eps]; ld.param.u32 %%addOne, [p_addOne];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31; mov.u32 %%bidx, %%ctaid.x;
    mul.wide.u32 %%off, %%bidx, %%K;
    shl.b64 %%addr, %%off, 2; add.u64 %%px, %%px, %%addr;
    add.u64 %%pout, %%pout, %%off;
    shr.u32 %%K4, %%K, 2;
    shr.u32 %%nGrp, %%K, 7;
    and.b32 %%u0, %%K, 127; setp.eq.u32 %%pGrp, %%u0, 0;
    add.u64 %%pxSum, %%psc, 4096;
    mov.b32 %%ones, 0x01010101;
    mov.f32 %%one, 0f3F800000;
    setp.ne.u32 %%p2, %%addOne, 0;
    mov.f32 %%ss, 0f00000000; mov.f32 %%mx, 0f00000000;
`, cfg.Name, threads, minDir, sXwDecl, rvDecl)

	if cfg.RegCache {
		// Unrolled Pass 1 keeping x*w entirely in registers (ZERO 16KB SMEM!)
		for it := 0; it < maxIters; it++ {
			r := it * 4
			fmt.Fprintf(b, `    add.u32 %%i, %%tidx, %d;
    setp.lt.u32 %%p0, %%i, %%K4; @!%%p0 bra LRN_R1_%d;
    mul.wide.u32 %%off, %%i, 16;
    add.u64 %%addr, %%px, %%off; ld.global.v4.f32 {%%v0, %%v1, %%v2, %%v3}, [%%addr];
    add.u64 %%addr, %%pw, %%off; ld.global.nc.v4.f32 {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    fma.rn.f32 %%ss, %%v0, %%v0, %%ss; fma.rn.f32 %%ss, %%v1, %%v1, %%ss;
    fma.rn.f32 %%ss, %%v2, %%v2, %%ss; fma.rn.f32 %%ss, %%v3, %%v3, %%ss;
    @%%p2 add.f32 %%w0, %%w0, %%one; @%%p2 add.f32 %%w1, %%w1, %%one;
    @%%p2 add.f32 %%w2, %%w2, %%one; @%%p2 add.f32 %%w3, %%w3, %%one;
    mul.f32 %%rv%d, %%v0, %%w0; mul.f32 %%rv%d, %%v1, %%w1;
    mul.f32 %%rv%d, %%v2, %%w2; mul.f32 %%rv%d, %%v3, %%w3;
    abs.f32 %%a0, %%rv%d; abs.f32 %%a1, %%rv%d; abs.f32 %%a2, %%rv%d; abs.f32 %%a3, %%rv%d;
    max.f32 %%a0, %%a0, %%a1; max.f32 %%a2, %%a2, %%a3; max.f32 %%a0, %%a0, %%a2; max.f32 %%mx, %%mx, %%a0;
LRN_R1_%d:
`, it*threads, it, r, r+1, r+2, r+3, r, r+1, r+2, r+3, it)
		}
	} else {
		fmt.Fprintf(b, `    setp.le.u32 %%pSmem, %%K, 4096;
    mov.u64 %%sxw, s_xw;
    mov.u32 %%i, %%tidx;
LRN_P1:
    setp.ge.u32 %%p0, %%i, %%K4; @%%p0 bra LRN_P1_END;
    mul.wide.u32 %%off, %%i, 16;
    add.u64 %%addr, %%px, %%off; ld.global.v4.f32 {%%v0, %%v1, %%v2, %%v3}, [%%addr];
    add.u64 %%addr, %%pw, %%off; ld.global.nc.v4.f32 {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    fma.rn.f32 %%ss, %%v0, %%v0, %%ss; fma.rn.f32 %%ss, %%v1, %%v1, %%ss;
    fma.rn.f32 %%ss, %%v2, %%v2, %%ss; fma.rn.f32 %%ss, %%v3, %%v3, %%ss;
    @%%p2 add.f32 %%w0, %%w0, %%one; @%%p2 add.f32 %%w1, %%w1, %%one;
    @%%p2 add.f32 %%w2, %%w2, %%one; @%%p2 add.f32 %%w3, %%w3, %%one;
    mul.f32 %%v0, %%v0, %%w0; mul.f32 %%v1, %%v1, %%w1; mul.f32 %%v2, %%v2, %%w2; mul.f32 %%v3, %%v3, %%w3;
    @%%pSmem add.u64 %%saddr, %%sxw, %%off;
    @%%pSmem st.shared.v4.f32 [%%saddr], {%%v0, %%v1, %%v2, %%v3};
    abs.f32 %%a0, %%v0; abs.f32 %%a1, %%v1; abs.f32 %%a2, %%v2; abs.f32 %%a3, %%v3;
    max.f32 %%a0, %%a0, %%a1; max.f32 %%a2, %%a2, %%a3; max.f32 %%a0, %%a0, %%a2; max.f32 %%mx, %%mx, %%a0;
    add.u32 %%i, %%i, %d; bra LRN_P1;
LRN_P1_END:
`, threads)
	}

	warpReduceSumF32(b, "%ss", "%tmp")
	emitWarpMaxF32(b, "%mx", "%tmp")
	fmt.Fprintf(b, `    mov.u64 %%sbase, smem;
    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%saddr, %%sbase, %%off;
    @%%p0 st.shared.f32 [%%saddr], %%ss;
    @%%p0 st.shared.f32 [%%saddr + 128], %%mx;
    bar.sync 0;
    setp.eq.u32 %%p0, %%wid, 0; @!%%p0 bra LRN_WAIT;
    setp.lt.u32 %%p1, %%lane, %d; mov.f32 %%ss, 0f00000000; mov.f32 %%mx, 0f00000000;
    @%%p1 mul.wide.u32 %%off, %%lane, 4; @%%p1 add.u64 %%saddr, %%sbase, %%off;
    @%%p1 ld.shared.f32 %%ss, [%%saddr];
    @%%p1 ld.shared.f32 %%mx, [%%saddr + 128];
`, cfg.NWarps)
	warpReduceSumF32(b, "%ss", "%tmp")
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra LRN_WAIT;
    cvt.rn.f32.u32 %tmp, %K; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    setp.gt.f32 %p3, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p3 mul.f32 %tmp, %mx, %invRms;
    @%p3 div.rn.f32 %scale, %tmp, 0f42FE0000;
    @%p3 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
LRN_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
`)
	if cfg.RegCache {
		for it := 0; it < maxIters; it++ {
			r := it * 4
			fmt.Fprintf(b, `    add.u32 %%i, %%tidx, %d;
    setp.ge.u32 %%p0, %%i, %%K4; @%%p0 bra LRN_R2_%d;
`, it*threads, it)
			emitPack4F32ToS8(b, fmt.Sprintf("%%rv%d", r), fmt.Sprintf("%%rv%d", r+1), fmt.Sprintf("%%rv%d", r+2), fmt.Sprintf("%%rv%d", r+3), "%invS", "%pk")
			b.WriteString("    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;\n")
			emitStoreXGroupSum32(b, fmt.Sprintf("LRN_GS_%d", it))
			fmt.Fprintf(b, "LRN_R2_%d:\n", it)
		}
		b.WriteString("    ret;\n}\n")
	} else {
		b.WriteString(`    mov.u32 %i, %tidx;
LRN_WR_S:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra LRN_DONE;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %sxw, %off;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
`)
		emitPack4F32ToS8(b, "%v0", "%v1", "%v2", "%v3", "%invS", "%pk")
		b.WriteString("    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;\n")
		emitStoreXGroupSum32(b, "LRN_GS_S")
		fmt.Fprintf(b, "    add.u32 %%i, %%i, %d; bra LRN_WR_S;\nLRN_DONE:\n    ret;\n}\n", threads)
	}
}

// EmitLabQuantF32ToI8 emits a parameterized Quant F32 -> INT8 (+ xSum8) kernel with exact 4-param signature of quant_f32_to_i8.
// Grid: (B, 1, 1), Block: (NWarps*32, 1, 1).
func EmitLabQuantF32ToI8(b *strings.Builder, _ int, cfg LabNormQuantCfg) {
	threads := cfg.NWarps * 32
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	maxIters := (cfg.MaxK/4 + threads - 1) / threads
	sXDecl := ""
	if !cfg.RegCache {
		sXDecl = "    .shared .align 16 .f32 s_x[4096];\n"
	}
	rvDecl := ""
	if cfg.RegCache {
		rvDecl = fmt.Sprintf("    .reg .f32 %%rv<%d>;\n", maxIters*4)
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_K
)
.maxntid %d, 1, 1
%s{
%s    .shared .align 16 .f32 smem[32];
    .reg .pred %%p<3>, %%pGrp;
    .reg .b32 %%q<4>, %%pk, %%ones;
    .reg .s32 %%gsum, %%gtmp;
    .reg .u32 %%tidx, %%wid, %%lane, %%bidx, %%K, %%K4, %%nGrp, %%grp, %%i, %%u0;
    .reg .u64 %%px, %%pout, %%psc, %%pxSum, %%off, %%addr, %%sbase, %%sxbase, %%saddr;
    .reg .f32 %%mx, %%tmp, %%v0, %%v1, %%v2, %%v3, %%a0, %%a1, %%a2, %%a3, %%scale, %%invS;
%s
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pout, [p_out]; ld.param.u64 %%psc, [p_scale]; ld.param.u32 %%K, [p_K];
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31; mov.u32 %%bidx, %%ctaid.x;
    mul.wide.u32 %%off, %%bidx, %%K;
    shl.b64 %%addr, %%off, 2; add.u64 %%px, %%px, %%addr;
    add.u64 %%pout, %%pout, %%off;
    shr.u32 %%K4, %%K, 2;
    shr.u32 %%nGrp, %%K, 7;
    and.b32 %%u0, %%K, 127; setp.eq.u32 %%pGrp, %%u0, 0;
    add.u64 %%pxSum, %%psc, 4096;
    mov.b32 %%ones, 0x01010101;
    mov.f32 %%mx, 0f00000000;
`, cfg.Name, threads, minDir, sXDecl, rvDecl)

	if cfg.RegCache {
		for it := 0; it < maxIters; it++ {
			r := it * 4
			fmt.Fprintf(b, `    add.u32 %%i, %%tidx, %d;
    setp.lt.u32 %%p0, %%i, %%K4; @!%%p0 bra LQI_R1_%d;
    mul.wide.u32 %%off, %%i, 16; add.u64 %%addr, %%px, %%off;
    ld.global.v4.f32 {%%rv%d, %%rv%d, %%rv%d, %%rv%d}, [%%addr];
    abs.f32 %%a0, %%rv%d; abs.f32 %%a1, %%rv%d; abs.f32 %%a2, %%rv%d; abs.f32 %%a3, %%rv%d;
    max.f32 %%a0, %%a0, %%a1; max.f32 %%a2, %%a2, %%a3; max.f32 %%a0, %%a0, %%a2; max.f32 %%mx, %%mx, %%a0;
LQI_R1_%d:
`, it*threads, it, r, r+1, r+2, r+3, r, r+1, r+2, r+3, it)
		}
	} else {
		fmt.Fprintf(b, `    mov.u64 %%sxbase, s_x;
    mov.u32 %%i, %%tidx;
LQI_P1:
    setp.ge.u32 %%p0, %%i, %%K4; @%%p0 bra LQI_P1_END;
    mul.wide.u32 %%off, %%i, 16; add.u64 %%addr, %%px, %%off;
    ld.global.v4.f32 {%%v0, %%v1, %%v2, %%v3}, [%%addr];
    add.u64 %%saddr, %%sxbase, %%off; st.shared.v4.f32 [%%saddr], {%%v0, %%v1, %%v2, %%v3};
    abs.f32 %%a0, %%v0; abs.f32 %%a1, %%v1; abs.f32 %%a2, %%v2; abs.f32 %%a3, %%v3;
    max.f32 %%a0, %%a0, %%a1; max.f32 %%a2, %%a2, %%a3; max.f32 %%a0, %%a0, %%a2; max.f32 %%mx, %%mx, %%a0;
    add.u32 %%i, %%i, %d; bra LQI_P1;
LQI_P1_END:
`, threads)
	}

	emitWarpMaxF32(b, "%mx", "%tmp")
	fmt.Fprintf(b, `    mov.u64 %%sbase, smem;
    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%saddr, %%sbase, %%off; @%%p0 st.shared.f32 [%%saddr], %%mx;
    bar.sync 0;
    setp.eq.u32 %%p0, %%wid, 0; @!%%p0 bra LQI_WAIT;
    setp.lt.u32 %%p1, %%lane, %d; mov.f32 %%mx, 0f00000000;
    @%%p1 mul.wide.u32 %%off, %%lane, 4; @%%p1 add.u64 %%saddr, %%sbase, %%off; @%%p1 ld.shared.f32 %%mx, [%%saddr];
`, cfg.NWarps)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra LQI_WAIT;
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 div.rn.f32 %scale, %mx, 0f42FE0000;
    @%p2 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
LQI_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
`)
	if cfg.RegCache {
		for it := 0; it < maxIters; it++ {
			r := it * 4
			fmt.Fprintf(b, `    add.u32 %%i, %%tidx, %d;
    setp.ge.u32 %%p0, %%i, %%K4; @%%p0 bra LQI_R2_%d;
`, it*threads, it)
			emitPack4F32ToS8(b, fmt.Sprintf("%%rv%d", r), fmt.Sprintf("%%rv%d", r+1), fmt.Sprintf("%%rv%d", r+2), fmt.Sprintf("%%rv%d", r+3), "%invS", "%pk")
			b.WriteString("    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;\n")
			emitStoreXGroupSum32(b, fmt.Sprintf("LQI_GS_%d", it))
			fmt.Fprintf(b, "LQI_R2_%d:\n", it)
		}
		b.WriteString("    ret;\n}\n")
	} else {
		b.WriteString(`    mov.u32 %i, %tidx;
LQI_WR:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra LQI_DONE;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %sxbase, %off;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
`)
		emitPack4F32ToS8(b, "%v0", "%v1", "%v2", "%v3", "%invS", "%pk")
		b.WriteString("    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;\n")
		emitStoreXGroupSum32(b, "LQI_GS_S")
		fmt.Fprintf(b, "    add.u32 %%i, %%i, %d; bra LQI_WR;\nLQI_DONE:\n    ret;\n}\n", threads)
	}
}

// EmitLabHad32QuantSweep emits a parameterized FP16 -> H_32 -> INT8 (+ xSum8) kernel!
// When RegCache=true: ZERO 24KB s_rot SMEM! Keeps rotated f16x2 pairs in registers (12 b32 regs @ 16 warps, 20 @ 8 warps)!
// Signature: (inF16, outI8, outScale, K) | Grid: (B, 1, 1), Block: (NWarps*32, 1, 1).
func EmitLabHad32QuantSweep(b *strings.Builder, _ int, cfg LabNormQuantCfg) {
	threads := cfg.NWarps * 32
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	maxChunks := (cfg.MaxK + 255) / 256
	maxIters := (maxChunks + cfg.NWarps - 1) / cfg.NWarps // e.g. K=9728 (38 chunks): 5 iters @ 8w, 3 iters @ 16w!
	sRotDecl := ""
	if !cfg.RegCache {
		sRotDecl = "    .shared .align 16 .b16 s_rot[12288];\n"
	}
	rcDecl := ""
	if cfg.RegCache {
		rcDecl = fmt.Sprintf("    .reg .b32 %%rc<%d>;\n", maxIters*4)
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_K
)
.maxntid %d, 1, 1
%s{
%s    .shared .align 16 .f32 smem[32];
    .reg .pred %%p<4>, %%pAct;
    .reg .b16 %%hr0, %%hr1;
    .reg .b32 %%q<4>, %%pk0, %%pk1, %%pk2, %%pk3, %%g01, %%g23, %%g45, %%g67, %%u01, %%u23, %%u45, %%u67, %%ones;
%s    .reg .s32 %%gsum, %%gtmp;
    .reg .u32 %%tidx, %%wid, %%lane, %%bidx, %%K, %%K16, %%K16A, %%nChunk, %%nGrp, %%grp, %%blk, %%elem, %%hb, %%i;
    .reg .u64 %%pin, %%po, %%psc, %%pxSum, %%off, %%addr, %%sbase, %%saddr, %%srot;
    .reg .f32 %%mx, %%tmp, %%hAdd, %%hSub, %%av, %%scale, %%invS, %%f0, %%f1, %%f2, %%f3, %%v<8>, %%t<8>;

    ld.param.u64 %%pin, [p_in]; ld.param.u64 %%po, [p_out]; ld.param.u64 %%psc, [p_scale]; ld.param.u32 %%K, [p_K];
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31; mov.u32 %%bidx, %%ctaid.x;
    mul.wide.u32 %%off, %%bidx, %%K;
    shl.b64 %%addr, %%off, 1; add.u64 %%pin, %%pin, %%addr;
    add.u64 %%po, %%po, %%off;
    shr.u32 %%nChunk, %%K, 8;
    shr.u32 %%nGrp, %%K, 7;
    add.u64 %%pxSum, %%psc, 4096;
    mov.b32 %%ones, 0x01010101;
    mov.f32 %%mx, 0f00000000;
`, cfg.Name, threads, minDir, sRotDecl, rcDecl)

	emitH32Body := func(dstRegs [4]string) {
		b.WriteString(`    shl.b32 %elem, %blk, 8; shl.b32 %i, %lane, 3; add.u32 %elem, %elem, %i;
    mul.wide.u32 %off, %elem, 2;
    add.u64 %addr, %pin, %off; ld.global.nc.v4.b32 {%g01, %g23, %g45, %g67}, [%addr];
    mov.b32 {%hr0, %hr1}, %g01; cvt.f32.f16 %v0, %hr0; cvt.f32.f16 %v1, %hr1;
    mov.b32 {%hr0, %hr1}, %g23; cvt.f32.f16 %v2, %hr0; cvt.f32.f16 %v3, %hr1;
    mov.b32 {%hr0, %hr1}, %g45; cvt.f32.f16 %v4, %hr0; cvt.f32.f16 %v5, %hr1;
    mov.b32 {%hr0, %hr1}, %g67; cvt.f32.f16 %v6, %hr0; cvt.f32.f16 %v7, %hr1;
    add.f32 %t0, %v0, %v1; sub.f32 %t1, %v0, %v1; add.f32 %t2, %v2, %v3; sub.f32 %t3, %v2, %v3;
    add.f32 %t4, %v4, %v5; sub.f32 %t5, %v4, %v5; add.f32 %t6, %v6, %v7; sub.f32 %t7, %v6, %v7;
    add.f32 %v0, %t0, %t2; sub.f32 %v2, %t0, %t2; add.f32 %v1, %t1, %t3; sub.f32 %v3, %t1, %t3;
    add.f32 %v4, %t4, %t6; sub.f32 %v6, %t4, %t6; add.f32 %v5, %t5, %t7; sub.f32 %v7, %t5, %t7;
    add.f32 %t0, %v0, %v4; sub.f32 %t4, %v0, %v4; add.f32 %t1, %v1, %v5; sub.f32 %t5, %v1, %v5;
    add.f32 %t2, %v2, %v6; sub.f32 %t6, %v2, %v6; add.f32 %t3, %v3, %v7; sub.f32 %t7, %v3, %v7;
    and.b32 %hb, %lane, 1; setp.ne.u32 %p3, %hb, 0;
`)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%tmp, %%t%d, 1, 31, 0xffffffff; add.f32 %%hAdd, %%t%d, %%tmp; sub.f32 %%hSub, %%tmp, %%t%d; selp.f32 %%v%d, %%hSub, %%hAdd, %%p3;\n", k, k, k, k)
		}
		b.WriteString("    and.b32 %hb, %lane, 2; setp.ne.u32 %p3, %hb, 0;\n")
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%tmp, %%v%d, 2, 31, 0xffffffff; add.f32 %%hAdd, %%v%d, %%tmp; sub.f32 %%hSub, %%tmp, %%v%d; selp.f32 %%v%d, %%hSub, %%hAdd, %%p3;\n", k, k, k, k)
		}
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    mul.f32 %%v%d, %%v%d, 0f3E3504F3; abs.f32 %%av, %%v%d; max.f32 %%mx, %%mx, %%av;\n", k, k, k)
		}
		for p := 0; p < 4; p++ {
			fmt.Fprintf(b, "    cvt.rn.f16.f32 %%hr0, %%v%d; cvt.rn.f16.f32 %%hr1, %%v%d; mov.b32 %s, {%%hr0, %%hr1};\n", p*2, p*2+1, dstRegs[p])
		}
	}

	if cfg.RegCache {
		for it := 0; it < maxIters; it++ {
			r := it * 4
			fmt.Fprintf(b, "    add.u32 %%blk, %%wid, %d;\n    setp.ge.u32 %%p0, %%blk, %%nChunk; @%%p0 bra LHQS_R1_%d;\n", it*cfg.NWarps, it)
			emitH32Body([4]string{
				fmt.Sprintf("%%rc%d", r), fmt.Sprintf("%%rc%d", r+1),
				fmt.Sprintf("%%rc%d", r+2), fmt.Sprintf("%%rc%d", r+3),
			})
			fmt.Fprintf(b, "LHQS_R1_%d:\n", it)
		}
	} else {
		b.WriteString("    mov.u64 %srot, s_rot;\n    mov.u32 %blk, %wid;\nLHQS_P1:\n    setp.ge.u32 %p0, %blk, %nChunk; @%p0 bra LHQS_P1_END;\n")
		emitH32Body([4]string{"%g01", "%g23", "%g45", "%g67"})
		fmt.Fprintf(b, "    add.u64 %%addr, %%srot, %%off; st.shared.v4.b32 [%%addr], {%%g01, %%g23, %%g45, %%g67};\n    add.u32 %%blk, %%blk, %d; bra LHQS_P1;\nLHQS_P1_END:\n", cfg.NWarps)
	}

	emitWarpMaxF32(b, "%mx", "%tmp")
	fmt.Fprintf(b, `    mov.u64 %%sbase, smem;
    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%saddr, %%sbase, %%off; @%%p0 st.shared.f32 [%%saddr], %%mx;
    bar.sync 0;
    setp.eq.u32 %%p0, %%wid, 0; @!%%p0 bra LHQS_WAIT;
    setp.lt.u32 %%p1, %%lane, %d; mov.f32 %%mx, 0f00000000;
    @%%p1 mul.wide.u32 %%off, %%lane, 4; @%%p1 add.u64 %%saddr, %%sbase, %%off; @%%p1 ld.shared.f32 %%mx, [%%saddr];
`, cfg.NWarps)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra LHQS_WAIT;
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 div.rn.f32 %scale, %mx, 0f42FE0000;
    @%p2 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
LHQS_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
`)
	if cfg.RegCache {
		// Pass 2 from registers: ZERO SMEM reads, 8B coalesced st.global.v2.b32 per lane + 16-lane xSum8 butterfly!
		for it := 0; it < maxIters; it++ {
			r := it * 4
			fmt.Fprintf(b, `    add.u32 %%blk, %%wid, %d;
    setp.ge.u32 %%p0, %%blk, %%nChunk; @%%p0 bra LHQS_R2_%d;
    mov.b32 {%%hr0, %%hr1}, %%rc%d; cvt.f32.f16 %%f0, %%hr0; cvt.f32.f16 %%f1, %%hr1;
    mov.b32 {%%hr0, %%hr1}, %%rc%d; cvt.f32.f16 %%f2, %%hr0; cvt.f32.f16 %%f3, %%hr1;
`, it*cfg.NWarps, it, r, r+1)
			emitPack4F32ToS8(b, "%f0", "%f1", "%f2", "%f3", "%invS", "%pk0")
			fmt.Fprintf(b, `    mov.b32 {%%hr0, %%hr1}, %%rc%d; cvt.f32.f16 %%f0, %%hr0; cvt.f32.f16 %%f1, %%hr1;
    mov.b32 {%%hr0, %%hr1}, %%rc%d; cvt.f32.f16 %%f2, %%hr0; cvt.f32.f16 %%f3, %%hr1;
`, r+2, r+3)
			emitPack4F32ToS8(b, "%f0", "%f1", "%f2", "%f3", "%invS", "%pk1")
			fmt.Fprintf(b, `    shl.b32 %%elem, %%blk, 8; shl.b32 %%i, %%lane, 3; add.u32 %%elem, %%elem, %%i;
    cvt.u64.u32 %%off, %%elem; add.u64 %%addr, %%po, %%off;
    st.global.v2.b32 [%%addr], {%%pk0, %%pk1};
    dp4a.s32.s32 %%gsum, %%pk0, %%ones, 0;
    dp4a.s32.s32 %%gsum, %%pk1, %%ones, %%gsum;
    shfl.sync.bfly.b32 %%gtmp, %%gsum, 8, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    shfl.sync.bfly.b32 %%gtmp, %%gsum, 4, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    shfl.sync.bfly.b32 %%gtmp, %%gsum, 2, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    shfl.sync.bfly.b32 %%gtmp, %%gsum, 1, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    and.b32 %%hb, %%lane, 15; setp.eq.u32 %%p1, %%hb, 0;
    @%%p1 shl.b32 %%gsum, %%gsum, 3;
    @%%p1 shl.b32 %%grp, %%blk, 1;
    @%%p1 shr.u32 %%i, %%lane, 4;
    @%%p1 add.u32 %%grp, %%grp, %%i;
    @%%p1 mad.lo.u32 %%grp, %%bidx, %%nGrp, %%grp;
    @%%p1 mul.wide.u32 %%off, %%grp, 4;
    @%%p1 add.u64 %%addr, %%pxSum, %%off;
    @%%p1 st.global.s32 [%%addr], %%gsum;
LHQS_R2_%d:
`, it)
		}
		b.WriteString("    ret;\n}\n")
	} else {
		fmt.Fprintf(b, `    shr.u32 %%K16, %%K, 4;
    add.u32 %%K16A, %%K16, 31; and.b32 %%K16A, %%K16A, 0xffffffe0;
    mov.u32 %%i, %%tidx;
LHQS_WR:
    setp.ge.u32 %%p0, %%i, %%K16A; @%%p0 bra LHQS_DONE;
    setp.lt.u32 %%pAct, %%i, %%K16;
    mov.s32 %%gsum, 0;
    @!%%pAct bra LHQS_GS;
    mul.wide.u32 %%off, %%i, 32; add.u64 %%addr, %%srot, %%off;
    ld.shared.v4.b32 {%%g01, %%g23, %%g45, %%g67}, [%%addr];
    ld.shared.v4.b32 {%%u01, %%u23, %%u45, %%u67}, [%%addr + 16];
`)
		pkRegs := [4]string{"%pk0", "%pk1", "%pk2", "%pk3"}
		srcPairs := [4][2]string{{"%g01", "%g23"}, {"%g45", "%g67"}, {"%u01", "%u23"}, {"%u45", "%u67"}}
		for p := 0; p < 4; p++ {
			fmt.Fprintf(b, `    mov.b32 {%%hr0, %%hr1}, %s; cvt.f32.f16 %%f0, %%hr0; cvt.f32.f16 %%f1, %%hr1;
    mov.b32 {%%hr0, %%hr1}, %s; cvt.f32.f16 %%f2, %%hr0; cvt.f32.f16 %%f3, %%hr1;
`, srcPairs[p][0], srcPairs[p][1])
			emitPack4F32ToS8(b, "%f0", "%f1", "%f2", "%f3", "%invS", pkRegs[p])
		}
		fmt.Fprintf(b, `    mul.wide.u32 %%off, %%i, 16; add.u64 %%addr, %%po, %%off; st.global.v4.b32 [%%addr], {%%pk0, %%pk1, %%pk2, %%pk3};
    dp4a.s32.s32 %%gsum, %%pk0, %%ones, 0;
    dp4a.s32.s32 %%gsum, %%pk1, %%ones, %%gsum;
    dp4a.s32.s32 %%gsum, %%pk2, %%ones, %%gsum;
    dp4a.s32.s32 %%gsum, %%pk3, %%ones, %%gsum;
LHQS_GS:
    shfl.sync.bfly.b32 %%gtmp, %%gsum, 4, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    shfl.sync.bfly.b32 %%gtmp, %%gsum, 2, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    shfl.sync.bfly.b32 %%gtmp, %%gsum, 1, 31, 0xffffffff; add.s32 %%gsum, %%gsum, %%gtmp;
    and.b32 %%hb, %%lane, 7;
    setp.eq.and.u32 %%p1, %%hb, 0, %%pAct;
    @%%p1 shl.b32 %%gsum, %%gsum, 3;
    @%%p1 shr.u32 %%grp, %%i, 3;
    @%%p1 mad.lo.u32 %%grp, %%bidx, %%nGrp, %%grp;
    @%%p1 mul.wide.u32 %%off, %%grp, 4;
    @%%p1 add.u64 %%addr, %%pxSum, %%off;
    @%%p1 st.global.s32 [%%addr], %%gsum;
    add.u32 %%i, %%i, %d; bra LHQS_WR;
LHQS_DONE:
    ret;
}
`, threads)
	}
}

// ============================================================================
// Family G: B=1 Fused Persistent dp4a W4A8 LM-Head + In-Register ArgMax
// Eliminates 304KB FP16 logit writes + 304KB reads + 7/8th wasted MMA columns!
// Writes ONLY 1 (maxVal, maxIdx) per CTA to dLogits -> finish with 1-warp argmax!
// ============================================================================

type LabLMHeadW4Cfg struct {
	Name         string
	NWarps       int  // 4 or 8 warps/CTA
	NRowsPerWarp int  // 1 or 2 rows per warp per stride (reuses SMEM X across 2 rows!)
	Unsigned     bool // true = unsigned nibble + s_xSum8, false = inline sign
	MinCTA       int  // 0, 2, or 4
}

// EmitLabLMHeadW4ArgMax emits a fused B=1 W4A8 LM-Head + In-Register ArgMax kernel.
// Signature: (w4, wScale, xI8, xScale, dPartOut, V, K)
// Output layout in dPartOut: [nCTAs] f32 maxVal at +0, [nCTAs] u32 maxIdx at +nCTAs*4 (or interleaved 8B pairs for lmhead_mips_finish: [cta*2]=val, [cta*2+1]=idx!).
// Grid: (nCTAs, 1, 1), Block: (32, NWarps, 1).
func EmitLabLMHeadW4ArgMax(b *strings.Builder, targetSM int, cfg LabLMHeadW4Cfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.NWarps * 32
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}

	// Lane mapping for 1 group of 128 weights (64 bytes W4 = 4 lanes x 16B = 32 nibbles/lane?):
	// Even better: 32 lanes process 8 groups of 128 = 1024 elements in ONE pass!
	// Wait: each lane covers 16B W4 = 32 elements (4 lanes = 1 group of 128 elements!).
	// Let grpInPass = lane >> 2 (0..7 -> 8 groups per iteration!), kSub = lane & 3 (0..3 -> 16B W4 / 32B X!).
	// Every 4 lanes share ONE wScale and ONE xSum8, reduce dp4a across 4 lanes via shfl.bfly(2, 1),
	// multiply by wScale, then after the K loop reduce across the 8 groups via shfl.bfly(16, 8, 4)!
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
.maxntid 32, %d, 1
%s{
    .shared .align 16 .b32 s_x[1024];    // up to K=4096 INT8 bytes (4KB)
    .shared .align 16 .s32 s_xs[32];     // up to 32 groups xSum8 (128B)
    .shared .align 16 .f32 s_bv[16];
    .shared .align 16 .u32 s_bi[16];
    .reg .pred %%p<4>, %%pR1, %%pAct;
    .reg .b16 %%hs0, %%hs1;
    .reg .b32 %%w0, %%w1, %%w2, %%w3, %%q0, %%q1, %%q2, %%q3, %%a0, %%a1;
    .reg .b32 %%x0, %%x1, %%x2, %%x3, %%x4, %%x5, %%x6, %%x7;
    .reg .s32 %%dp0, %%dp1, %%dtmp, %%xsVal;
    .reg .u32 %%lane, %%wid, %%tidx, %%cta, %%nCTAs, %%gw, %%nWarps, %%V, %%K, %%kHalf, %%nGrp, %%kWords;
    .reg .u32 %%gInP, %%kSub, %%row, %%row1, %%rowStep, %%gBase, %%grp, %%i, %%bestI, %%oI, %%u0;
    .reg .u64 %%pw, %%pwSc, %%px, %%pxSc, %%pOut, %%sXBase, %%sXSBase, %%wPtr0, %%wPtr1, %%scPtr0, %%scPtr1, %%off, %%addr, %%tmp64;
    .reg .f32 %%acc0, %%acc1, %%gs0, %%gs1, %%f0, %%bestV, %%oV, %%tmp;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pOut, [p_partOut];
    ld.param.u32 %%V, [p_V]; ld.param.u32 %%K, [p_K];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shl.b32 %%u0, %%wid, 5; add.u32 %%tidx, %%u0, %%lane;
    mov.u32 %%cta, %%ctaid.x; mov.u32 %%nCTAs, %%nctaid.x;
    mul.lo.u32 %%gw, %%cta, %d; add.u32 %%gw, %%gw, %%wid;
    mul.lo.u32 %%nWarps, %%nCTAs, %d;

    shr.u32 %%kHalf, %%K, 1;
    shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%kWords, %%K, 2;
    shr.u32 %%gInP, %%lane, 2; // 0..7
    and.b32 %%kSub, %%lane, 3; // 0..3

    mov.u64 %%sXBase, s_x; mov.u64 %%sXSBase, s_xs;
    mov.u32 %%i, %%tidx;
LLM_LDX:
    setp.ge.u32 %%p0, %%i, %%kWords; @%%p0 bra LLM_LDXS;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%px, %%off; ld.global.nc.b32 %%a0, [%%addr];
    add.u64 %%addr, %%sXBase, %%off; st.shared.b32 [%%addr], %%a0;
    add.u32 %%i, %%i, %d; bra LLM_LDX;
LLM_LDXS:
    setp.lt.u32 %%p0, %%tidx, %%nGrp;
    @%%p0 mul.wide.u32 %%off, %%tidx, 4;
    @%%p0 add.u64 %%addr, %%pxSc, %%off; @%%p0 ld.global.nc.s32 %%dp0, [%%addr + 4096];
    @%%p0 add.u64 %%addr, %%sXSBase, %%off; @%%p0 st.shared.s32 [%%addr], %%dp0;
    bar.sync 0;

    mov.f32 %%bestV, 0fFF7FFFFF; mov.u32 %%bestI, 0;
`, cfg.Name, cfg.NWarps, minDir, cfg.NWarps, cfg.NWarps, threads)

	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    shl.b32 %row, %gw, 1; shl.b32 %rowStep, %nWarps, 1;\n")
	} else {
		b.WriteString("    mov.u32 %row, %gw; mov.u32 %rowStep, %nWarps;\n")
	}

	b.WriteString(`LLM_ROW:
    setp.ge.u32 %p0, %row, %V; @%p0 bra LLM_RED;
    mov.f32 %acc0, 0f00000000;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    add.u32 %row1, %row, 1;
    setp.lt.u32 %pR1, %row1, %V;
    mov.f32 %acc1, 0f00000000;
`)
	}
	b.WriteString(`    mov.u32 %gBase, 0;
LLM_K:
    add.u32 %grp, %gBase, %gInP;
    setp.lt.u32 %pAct, %grp, %nGrp;
    mov.s32 %dp0, 0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    mov.s32 %dp1, 0;\n")
	}
	b.WriteString(`    @!%pAct bra LLM_SHFL;
    // Load 32 bytes of X from SMEM for (grp, kSub)
    shl.b32 %u0, %grp, 7; shl.b32 %i, %kSub, 5; add.u32 %u0, %u0, %i;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sXBase, %off;
    ld.shared.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    ld.shared.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];
    // Load 16 bytes of W4 for row0
    shl.b32 %u0, %grp, 6; shl.b32 %i, %kSub, 4; add.u32 %u0, %u0, %i; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %row, %kHalf; add.u64 %wPtr0, %pw, %off; add.u64 %wPtr0, %wPtr0, %tmp64;
`)
	fmt.Fprintf(b, "    %s {%%w0, %%w1, %%w2, %%w3}, [%%wPtr0];\n", ldW4)
	b.WriteString(`    mad.lo.u32 %u0, %row, %nGrp, %grp; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr0, %pwSc, %off;
    ld.global.nc.b16 %hs0, [%scPtr0];
`)
	if cfg.NRowsPerWarp == 2 {
		fmt.Fprintf(b, `    @%%pR1 mul.wide.u32 %%off, %%row1, %%kHalf; @%%pR1 add.u64 %%wPtr1, %%pw, %%off; @%%pR1 add.u64 %%wPtr1, %%wPtr1, %%tmp64;
    @%%pR1 %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1];
    @%%pR1 mad.lo.u32 %%u0, %%row1, %%nGrp, %%grp; @%%pR1 mul.wide.u32 %%off, %%u0, 2; @%%pR1 add.u64 %%scPtr1, %%pwSc, %%off;
    @%%pR1 ld.global.nc.b16 %%hs1, [%%scPtr1];
`, ldW4)
	}
	for i := 0; i < 4; i++ {
		emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d", i), false, cfg.Unsigned)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dp0, %%a0, %%x%d, %%dp0;\n", i*2)
		emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d", i), true, cfg.Unsigned)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dp0, %%a1, %%x%d, %%dp0;\n", i*2+1)
		if cfg.NRowsPerWarp == 2 {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp1, %%a0, %%x%d, %%dp1;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp1, %%a1, %%x%d, %%dp1;\n", i*2+1)
		}
	}
	b.WriteString(`LLM_SHFL:
    // All 32 lanes reconverged! Reduce 4 lanes (kSub 0..3) per group via butterfly 2, 1!
    shfl.sync.bfly.b32 %dtmp, %dp0, 2, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp0, 1, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %dtmp, %dp1, 2, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp1, 1, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
`)
	}
	if cfg.Unsigned {
		b.WriteString(`    @%pAct mul.wide.u32 %off, %grp, 4; @%pAct add.u64 %addr, %sXSBase, %off; @%pAct ld.shared.s32 %xsVal, [%addr];
    @%pAct sub.s32 %dp0, %dp0, %xsVal;
`)
		if cfg.NRowsPerWarp == 2 {
			b.WriteString("    @%pAct sub.s32 %dp1, %dp1, %xsVal;\n")
		}
	}
	b.WriteString(`    setp.eq.and.u32 %p1, %kSub, 0, %pAct;
    @%p1 cvt.f32.f16 %gs0, %hs0;
    @%p1 cvt.rn.f32.s32 %f0, %dp0;
    @%p1 fma.rn.f32 %acc0, %f0, %gs0, %acc0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    @%p1 cvt.f32.f16 %gs1, %hs1;
    @%p1 cvt.rn.f32.s32 %f0, %dp1;
    @%p1 fma.rn.f32 %acc1, %f0, %gs1, %acc1;
`)
	}
	b.WriteString(`    add.u32 %gBase, %gBase, 8;
    setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra LLM_K;

    // Reduce acc0 (and acc1) across the 8 group-leader lanes (kSub==0 at lanes 0,4,8,12,16,20,24,28)!
    shfl.sync.bfly.b32 %tmp, %acc0, 16, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0, 8, 31, 0xffffffff;  add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0, 4, 31, 0xffffffff;  add.f32 %acc0, %acc0, %tmp;
    setp.gt.f32 %p0, %acc0, %bestV;
    @%p0 mov.f32 %bestV, %acc0; @%p0 mov.u32 %bestI, %row;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %tmp, %acc1, 16, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc1, 8, 31, 0xffffffff;  add.f32 %acc1, %acc1, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc1, 4, 31, 0xffffffff;  add.f32 %acc1, %acc1, %tmp;
    setp.gt.and.f32 %p0, %acc1, %bestV, %pR1;
    @%p0 mov.f32 %bestV, %acc1; @%p0 mov.u32 %bestI, %row1;
`)
	}
	fmt.Fprintf(b, `    add.u32 %%row, %%row, %%rowStep; bra LLM_ROW;

LLM_RED:
    setp.eq.u32 %%p0, %%lane, 0;
    mov.u64 %%addr, s_bv; @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%addr, %%addr, %%off; @%%p0 st.shared.f32 [%%addr], %%bestV;
    mov.u64 %%addr, s_bi; @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%addr, %%addr, %%off; @%%p0 st.shared.u32 [%%addr], %%bestI;
    bar.sync 0;
    setp.ne.u32 %%p0, %%wid, 0; @%%p0 bra LLM_EXIT;
    setp.lt.u32 %%p1, %%lane, %d;
    mov.f32 %%bestV, 0fFF7FFFFF; mov.u32 %%bestI, 0;
    mov.u64 %%addr, s_bv; @%%p1 mul.wide.u32 %%off, %%lane, 4; @%%p1 add.u64 %%addr, %%addr, %%off; @%%p1 ld.shared.f32 %%bestV, [%%addr];
    mov.u64 %%addr, s_bi; @%%p1 mul.wide.u32 %%off, %%lane, 4; @%%p1 add.u64 %%addr, %%addr, %%off; @%%p1 ld.shared.u32 %%bestI, [%%addr];
    shfl.sync.bfly.b32 %%oV, %%bestV, 4, 31, 0xffffffff; shfl.sync.bfly.b32 %%oI, %%bestI, 4, 31, 0xffffffff;
    setp.gt.f32 %%p0, %%oV, %%bestV; setp.eq.f32 %%p2, %%oV, %%bestV; setp.lt.u32 %%p3, %%oI, %%bestI; and.pred %%p2, %%p2, %%p3; or.pred %%p0, %%p0, %%p2;
    @%%p0 mov.f32 %%bestV, %%oV; @%%p0 mov.u32 %%bestI, %%oI;
    shfl.sync.bfly.b32 %%oV, %%bestV, 2, 31, 0xffffffff; shfl.sync.bfly.b32 %%oI, %%bestI, 2, 31, 0xffffffff;
    setp.gt.f32 %%p0, %%oV, %%bestV; setp.eq.f32 %%p2, %%oV, %%bestV; setp.lt.u32 %%p3, %%oI, %%bestI; and.pred %%p2, %%p2, %%p3; or.pred %%p0, %%p0, %%p2;
    @%%p0 mov.f32 %%bestV, %%oV; @%%p0 mov.u32 %%bestI, %%oI;
    shfl.sync.bfly.b32 %%oV, %%bestV, 1, 31, 0xffffffff; shfl.sync.bfly.b32 %%oI, %%bestI, 1, 31, 0xffffffff;
    setp.gt.f32 %%p0, %%oV, %%bestV; setp.eq.f32 %%p2, %%oV, %%bestV; setp.lt.u32 %%p3, %%oI, %%bestI; and.pred %%p2, %%p2, %%p3; or.pred %%p0, %%p0, %%p2;
    @%%p0 mov.f32 %%bestV, %%oV; @%%p0 mov.u32 %%bestI, %%oI;
    setp.eq.u32 %%p0, %%lane, 0; @!%%p0 bra LLM_EXIT;
    // Write (bestV, bestI) pair at dPartOut[cta*2] matching lmhead_mips_finish layout!
    mul.wide.u32 %%off, %%cta, 8; add.u64 %%addr, %%pOut, %%off;
    st.global.f32 [%%addr], %%bestV;
    st.global.u32 [%%addr + 4], %%bestI;
LLM_EXIT:
    ret;
}
`, cfg.NWarps)
}
