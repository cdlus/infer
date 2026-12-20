package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Kernel Lab — Round 5 Sweeps (Families R, S, T, U, V)
//   R: B=64 Zero-SMEM 16x64 Inline-Sign Reg64 (Wo/W2/LM-Head) & QKVReg64 (QKV)
//   S: pp512 Prefill 64x128 (.minnctapersm 2 + SwizzleM) & 2D-Tiled DualGU 16x128/16x64 + Reg 16x128
//   T: B=32 & B=16 Reg16xN (KSlices=2/4/8 x Inline-Sign vs Unsigned x MinCTA) on W2/Wo/LM-Head
//   U: B=1 L2-Direct matvec_w4a8 (W2 & Wo: W4/W8 x R1/R2 x s/u x MinCTA)
//   V: B=32 & B=64 Low-Warp / Zero-s_red FlashDecode MultiSeq Attention (NWarps=1/2/4/8 x MinCTA)
// ============================================================================

type LabW4RegNCfg struct {
	Name           string
	NSlices        int  // 1 (16x16), 2 (16x32), 4 (16x64), or 8 (16x128)
	KSlices        int  // 1 (ZERO SMEM, ZERO barriers!), 2, 4, or 8
	UnsignedNibble bool // false = inline sign, true = xSum8
	MinCTA         int  // 0, 2, or 4
	Tiled2D        bool // true => tokBase = ctaid.x * (NSlices*16), gridX = ceil(B / (NSlices*16))
}

// EmitLabW4Reg16xN emits a generalized Register-Direct W4A8 GEMM 16x(16*NSlices) supporting:
//   - KSlices=1: ZERO SMEM, ZERO bar.sync!
//   - KSlices=2/4/8: single-barrier intra-CTA FP32 reduction!
//   - Optional 2D tiling (Tiled2D=true) across ctaid.x for arbitrary B (e.g. pp512)!
// Exact 10-param signature of gemm_w4a8_reg_16xN: (w4, x, wScale, xScale, out, bias, M, K, B, mode).
func EmitLabW4Reg16xN(b *strings.Builder, targetSM int, cfg LabW4RegNCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.NSlices * cfg.KSlices * 32
	nMask := cfg.NSlices - 1
	nShift := 0
	for s := cfg.NSlices; s > 1; s >>= 1 {
		nShift++
	}
	tileNShift := nShift + 4 // log2(NSlices * 16)
	wStep := cfg.KSlices * 64
	xStep := cfg.KSlices * 128
	scStep := cfg.KSlices * 2
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	sredDecl := ""
	if cfg.KSlices > 1 {
		sredDecl = fmt.Sprintf("    .shared .align 16 .f32 s_red[%d];\n", threads*8)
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
%s    .reg .pred %%pg, %%pb, %%pr, %%pF16;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<4>, %%y<4>;
    .reg .s32 %%c<8>, %%s<4>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpN, %%warpK, %%g, %%t, %%rowBase, %%tokBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%mode, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%sBase, %%off, %%addr, %%tmp64;
    .reg .u64 %%wPtr0, %%wPtr1, %%xPtr0, %%xPtr1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<8>, %%r<4>, %%gs0, %%gs1, %%xs<4>, %%f0, %%rv, %%bv0, %%bv1;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale]; ld.param.u64 %%pxSc, [p_xScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, 4;
`, cfg.Name, threads, minDir, sredDecl)

	if cfg.Tiled2D {
		fmt.Fprintf(b, "    mov.u32 %%u0, %%ctaid.x; shl.b32 %%tokBase, %%u0, %d;\n", tileNShift)
	} else {
		b.WriteString("    mov.u32 %tokBase, 0;\n")
	}

	fmt.Fprintf(b, `    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    and.b32 %%warpN, %%wid, %d; shr.u32 %%warpK, %%wid, %d;
    shr.u32 %%g, %%lane, 2; and.b32 %%t, %%lane, 3;

    add.u32 %%myRow0, %%rowBase, %%g; add.u32 %%myRow1, %%myRow0, 8;
    sub.u32 %%u1, %%M, 1;
    min.u32 %%ldRow0, %%myRow0, %%u1; min.u32 %%ldRow1, %%myRow1, %%u1;

    shl.b32 %%u0, %%warpN, 4; add.u32 %%u0, %%tokBase, %%u0;
    sub.u32 %%u1, %%B, 1;
    add.u32 %%u2, %%u0, %%g; min.u32 %%ldTok0, %%u2, %%u1;
    add.u32 %%u2, %%u2, 8;   min.u32 %%ldTok1, %%u2, %%u1;
    shl.b32 %%u2, %%t, 1; add.u32 %%tt0, %%u0, %%u2;

    mov.f32 %%facc0, 0f00000000; mov.f32 %%facc1, 0f00000000; mov.f32 %%facc2, 0f00000000; mov.f32 %%facc3, 0f00000000;
    mov.f32 %%facc4, 0f00000000; mov.f32 %%facc5, 0f00000000; mov.f32 %%facc6, 0f00000000; mov.f32 %%facc7, 0f00000000;

    shr.u32 %%nGrp, %%K, 7;
    mov.u32 %%grp, %%warpK;
    setp.ge.u32 %%pg, %%grp, %%nGrp; @%%pg bra LRN_RED;

    shr.u32 %%u1, %%K, 1;
    shl.b32 %%u0, %%warpK, 6; shl.b32 %%u2, %%t, 4; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldRow0, %%u1; add.u64 %%wPtr0, %%pw, %%off; add.u64 %%wPtr0, %%wPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldRow1, %%u1; add.u64 %%wPtr1, %%pw, %%off; add.u64 %%wPtr1, %%wPtr1, %%tmp64;

    shl.b32 %%u0, %%warpK, 7; shl.b32 %%u2, %%t, 5; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldTok0, %%K; add.u64 %%xPtr0, %%px, %%off; add.u64 %%xPtr0, %%xPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldTok1, %%K; add.u64 %%xPtr1, %%px, %%off; add.u64 %%xPtr1, %%xPtr1, %%tmp64;

    mad.lo.u32 %%u0, %%ldRow0, %%nGrp, %%warpK; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr0, %%pwSc, %%off;
    mad.lo.u32 %%u0, %%ldRow1, %%nGrp, %%warpK; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr1, %%pwSc, %%off;

LRN_LOOP:
    mov.s32 %%c0, 0; mov.s32 %%c1, 0; mov.s32 %%c2, 0; mov.s32 %%c3, 0;
    mov.s32 %%c4, 0; mov.s32 %%c5, 0; mov.s32 %%c6, 0; mov.s32 %%c7, 0;
    %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0]; add.u64 %%wPtr0, %%wPtr0, %d;
    %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1]; add.u64 %%wPtr1, %%wPtr1, %d;
    ld.global.nc.b16 %%hs0, [%%scPtr0]; add.u64 %%scPtr0, %%scPtr0, %d;
    ld.global.nc.b16 %%hs1, [%%scPtr1]; add.u64 %%scPtr1, %%scPtr1, %d;
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1];
`, nMask, nShift, ldW4, wStep, ldW4, wStep, scStep, scStep)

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
    @%%pg bra LRN_LOOP;

LRN_RED:
`, cfg.KSlices)

	if cfg.KSlices > 1 {
		b.WriteString(`    mov.u64 %sBase, s_red;
    mul.wide.u32 %off, %tidx, 32; add.u64 %addr, %sBase, %off;
    st.shared.v4.f32 [%addr],      {%facc0, %facc1, %facc2, %facc3};
    st.shared.v4.f32 [%addr + 16], {%facc4, %facc5, %facc6, %facc7};
    bar.sync 0;
    setp.ne.u32 %pg, %warpK, 0; @%pg bra LRN_EXIT;
    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 32; add.u64 %addr, %sBase, %off;
`)
		strideB := cfg.NSlices * 1024
		for w := 1; w < cfg.KSlices; w++ {
			offB := w * strideB
			fmt.Fprintf(b, `    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%facc0, %%facc0, %%r0; add.f32 %%facc1, %%facc1, %%r1;
    add.f32 %%facc2, %%facc2, %%r2; add.f32 %%facc3, %%facc3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%facc4, %%facc4, %%r0; add.f32 %%facc5, %%facc5, %%r1;
    add.f32 %%facc6, %%facc6, %%r2; add.f32 %%facc7, %%facc7, %%r3;
`, offB, offB+16)
		}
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
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra LRN_M%d_END;\n", rowReg, m)
		for k := 0; k < 4; k++ {
			idx := m*4 + k
			offT := (k/2)*8 + (k % 2)
			fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra LRN_E_%d_%d;
    @%%pF16 bra LRN_H_%d_%d;
    add.f32 %%f0, %%facc%d, %%bv%d;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%rv;
    st.global.f32 [%%addr], %%f0;
    bra LRN_E_%d_%d;
LRN_H_%d_%d:
    cvt.rn.f16.f32 %%h0, %%facc%d;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
LRN_E_%d_%d:
`, offT, m, k, m, k, idx, m, rowReg, m, k, m, k, idx, rowReg, m, k)
		}
		fmt.Fprintf(b, "LRN_M%d_END:\n", m)
	}
	b.WriteString("LRN_EXIT:\n    ret;\n}\n")
}

// EmitLabW4QKVReg16xN emits a generalized Fused QKV Register-Direct W4A8 GEMM 16x(16*NSlices)!
// When KSlices==1: ZERO SMEM, ZERO bar.sync!
// Exact 18-param signature of gemm_w4a8_qkv_reg_16x64.
func EmitLabW4QKVReg16xN(b *strings.Builder, targetSM int, cfg LabW4RegNCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.NSlices * cfg.KSlices * 32
	nMask := cfg.NSlices - 1
	nShift := 0
	for s := cfg.NSlices; s > 1; s >>= 1 {
		nShift++
	}
	wStep := cfg.KSlices * 64
	xStep := cfg.KSlices * 128
	scStep := cfg.KSlices * 2
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	sredDecl := ""
	if cfg.KSlices > 1 {
		sredDecl = fmt.Sprintf("    .shared .align 16 .f32 s_red[%d];\n", threads*8)
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_wq,  .param .u64 p_wk,  .param .u64 p_wv,
    .param .u64 p_sq,  .param .u64 p_sk,  .param .u64 p_sv,
    .param .u64 p_bq,  .param .u64 p_bk,  .param .u64 p_bv,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_dq,  .param .u64 p_dk,  .param .u64 p_dv,
    .param .u32 p_qDim, .param .u32 p_kvDim, .param .u32 p_K, .param .u32 p_B
)
.maxntid %d, 1, 1
%s{
%s    .reg .pred %%pg, %%pb, %%pQ, %%pK;
    .reg .b16 %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<4>, %%y<4>;
    .reg .s32 %%c<8>, %%s<4>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpN, %%warpK, %%g, %%t, %%gRowBase, %%rowBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%qDim, %%kvDim, %%qkDim, %%M, %%K, %%B, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%sBase, %%off, %%addr, %%tmp64;
    .reg .u64 %%wPtr0, %%wPtr1, %%xPtr0, %%xPtr1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<8>, %%r<4>, %%gs0, %%gs1, %%xs<4>, %%f0, %%bv0, %%bv1;

    ld.param.u32 %%qDim, [p_qDim]; ld.param.u32 %%kvDim, [p_kvDim];
    ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale];

    mov.u32 %%u0, %%ctaid.y; shl.b32 %%gRowBase, %%u0, 4;
    add.u32 %%qkDim, %%qDim, %%kvDim;
    setp.lt.u32 %%pQ, %%gRowBase, %%qDim; @%%pQ bra LQKV_SEL_Q;
    setp.lt.u32 %%pK, %%gRowBase, %%qkDim; @%%pK bra LQKV_SEL_K;
    ld.param.u64 %%pw, [p_wv]; ld.param.u64 %%pwSc, [p_sv]; ld.param.u64 %%pbias, [p_bv]; ld.param.u64 %%pout, [p_dv];
    sub.u32 %%rowBase, %%gRowBase, %%qkDim; mov.u32 %%M, %%kvDim; bra LQKV_RUN;
LQKV_SEL_K:
    ld.param.u64 %%pw, [p_wk]; ld.param.u64 %%pwSc, [p_sk]; ld.param.u64 %%pbias, [p_bk]; ld.param.u64 %%pout, [p_dk];
    sub.u32 %%rowBase, %%gRowBase, %%qDim; mov.u32 %%M, %%kvDim; bra LQKV_RUN;
LQKV_SEL_Q:
    ld.param.u64 %%pw, [p_wq]; ld.param.u64 %%pwSc, [p_sq]; ld.param.u64 %%pbias, [p_bq]; ld.param.u64 %%pout, [p_dq];
    mov.u32 %%rowBase, %%gRowBase; mov.u32 %%M, %%qDim;
LQKV_RUN:
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    and.b32 %%warpN, %%wid, %d; shr.u32 %%warpK, %%wid, %d;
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
    setp.ge.u32 %%pg, %%grp, %%nGrp; @%%pg bra LQKV_RED;

    shr.u32 %%u1, %%K, 1;
    shl.b32 %%u0, %%warpK, 6; shl.b32 %%u2, %%t, 4; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldRow0, %%u1; add.u64 %%wPtr0, %%pw, %%off; add.u64 %%wPtr0, %%wPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldRow1, %%u1; add.u64 %%wPtr1, %%pw, %%off; add.u64 %%wPtr1, %%wPtr1, %%tmp64;

    shl.b32 %%u0, %%warpK, 7; shl.b32 %%u2, %%t, 5; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldTok0, %%K; add.u64 %%xPtr0, %%px, %%off; add.u64 %%xPtr0, %%xPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldTok1, %%K; add.u64 %%xPtr1, %%px, %%off; add.u64 %%xPtr1, %%xPtr1, %%tmp64;

    mad.lo.u32 %%u0, %%ldRow0, %%nGrp, %%warpK; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr0, %%pwSc, %%off;
    mad.lo.u32 %%u0, %%ldRow1, %%nGrp, %%warpK; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr1, %%pwSc, %%off;

LQKV_LOOP:
    mov.s32 %%c0, 0; mov.s32 %%c1, 0; mov.s32 %%c2, 0; mov.s32 %%c3, 0;
    mov.s32 %%c4, 0; mov.s32 %%c5, 0; mov.s32 %%c6, 0; mov.s32 %%c7, 0;
    %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0]; add.u64 %%wPtr0, %%wPtr0, %d;
    %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1]; add.u64 %%wPtr1, %%wPtr1, %d;
    ld.global.nc.b16 %%hs0, [%%scPtr0]; add.u64 %%scPtr0, %%scPtr0, %d;
    ld.global.nc.b16 %%hs1, [%%scPtr1]; add.u64 %%scPtr1, %%scPtr1, %d;
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1];
`, cfg.Name, threads, minDir, sredDecl, nMask, nShift, ldW4, wStep, ldW4, wStep, scStep, scStep)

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
    @%%pg bra LQKV_LOOP;

LQKV_RED:
`, cfg.KSlices)

	if cfg.KSlices > 1 {
		b.WriteString(`    mov.u64 %sBase, s_red;
    mul.wide.u32 %off, %tidx, 32; add.u64 %addr, %sBase, %off;
    st.shared.v4.f32 [%addr],      {%facc0, %facc1, %facc2, %facc3};
    st.shared.v4.f32 [%addr + 16], {%facc4, %facc5, %facc6, %facc7};
    bar.sync 0;
    setp.ne.u32 %pg, %warpK, 0; @%pg bra LQKV_EXIT;
    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 32; add.u64 %addr, %sBase, %off;
`)
		strideB := cfg.NSlices * 1024
		for w := 1; w < cfg.KSlices; w++ {
			offB := w * strideB
			fmt.Fprintf(b, `    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%facc0, %%facc0, %%r0; add.f32 %%facc1, %%facc1, %%r1;
    add.f32 %%facc2, %%facc2, %%r2; add.f32 %%facc3, %%facc3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%facc4, %%facc4, %%r0; add.f32 %%facc5, %%facc5, %%r1;
    add.f32 %%facc6, %%facc6, %%r2; add.f32 %%facc7, %%facc7, %%r3;
`, offB, offB+16)
		}
	}

	for k := 0; k < 4; k++ {
		offT := (k/2)*8 + (k % 2)
		fmt.Fprintf(b, "    add.u32 %%u0, %%tt0, %d; setp.lt.u32 %%pg, %%u0, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%u0, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", offT, k, k)
	}
	b.WriteString(`    mul.f32 %facc0, %facc0, %xs0; mul.f32 %facc1, %facc1, %xs1;
    mul.f32 %facc2, %facc2, %xs2; mul.f32 %facc3, %facc3, %xs3;
    mul.f32 %facc4, %facc4, %xs0; mul.f32 %facc5, %facc5, %xs1;
    mul.f32 %facc6, %facc6, %xs2; mul.f32 %facc7, %facc7, %xs3;
    setp.ne.u64 %pb, %pbias, 0;
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.and.u32 %pg, %myRow0, %M, %pb; @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    setp.lt.and.u32 %pg, %myRow1, %M, %pb; @%pg mul.wide.u32 %off, %myRow1, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
	for m := 0; m < 2; m++ {
		rowReg := "%myRow0"
		if m == 1 {
			rowReg = "%myRow1"
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra LQKV_M%d_END;\n", rowReg, m)
		for k := 0; k < 4; k++ {
			idx := m*4 + k
			offT := (k/2)*8 + (k % 2)
			fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra LQKV_E_%d_%d;
    add.f32 %%f0, %%facc%d, %%bv%d;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    st.global.f32 [%%addr], %%f0;
LQKV_E_%d_%d:
`, offT, m, k, idx, m, rowReg, m, k)
		}
		fmt.Fprintf(b, "LQKV_M%d_END:\n", m)
	}
	b.WriteString("LQKV_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// Family S: pp512 Prefill 64x128 Occupancy Sweeps & 2D-Tiled Zero-SMEM DualGU 16x(64/128)
// ============================================================================

type LabTC128Cfg struct {
	Name     string
	MinCTA   int // 0 or 2
	SwizzleM int // 0 or 8
}

// EmitLabW4TC64x128 emits a parameterized gemm_w4a8_tc_64x128 (F32/residual epilogue) with MinCTA & SwizzleM!
func EmitLabW4TC64x128(b *strings.Builder, targetSM int, cfg LabTC128Cfg) {
	rxDecl := ""
	if targetSM < 80 {
		rxDecl = "    .reg .b32 %rx<8>;\n"
	}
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
    .shared .align 128 .b32 s_buf[6144];
    .reg .pred %%pg, %%pb, %%pr, %%pSplitK;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<32>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%mode, %%totalGrp, %%splitK, %%zId, %%grpStart, %%grpEnd, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow0, %%xLdRow1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%xs2, %%xs3, %%xs4, %%xs5, %%xs6, %%xs7, %%f0, %%bv0, %%bv1;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    shr.u32 %%warpM, %%wid, 1; and.b32 %%warpN, %%wid, 1;
    shr.u32 %%lx, %%tidx, 2; and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4; shl.b32 %%lcW4B, %%lc, 3;
    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;

    mov.u32 %%u0, %%ctaid.y; mov.u32 %%u1, %%ctaid.x;
`, cfg.Name, minDir, rxDecl)
	if cfg.SwizzleM == 8 {
		b.WriteString(`    mov.u32 %tt, %nctaid.x;
    setp.le.u32 %pg, %tt, 1; @%pg bra L128_NOSWZ;
    mad.lo.u32 %grp, %u0, %tt, %u1;
    mov.u32 %u0, %nctaid.y;
    shl.b32 %u1, %tt, 3;
    div.u32 %myRow0, %grp, %u1; rem.u32 %myTok0, %grp, %u1;
    shl.b32 %myRow, %myRow0, 3;
    sub.u32 %tt, %u0, %myRow; min.u32 %tt, %tt, 8;
    rem.u32 %u1, %myTok0, %tt; add.u32 %u0, %myRow, %u1;
    div.u32 %u1, %myTok0, %tt;
L128_NOSWZ:
`)
	}
	b.WriteString("    shl.b32 %rowBase, %u0, 6; shl.b32 %tokBase, %u1, 7;\n")
	emitW4TC64x128Body(b, "L128", 0, targetSM)
}

// EmitLabW4TC64x128GateUp emits a parameterized gemm_w4a8_gateup_64x128 with MinCTA & SwizzleM!
func EmitLabW4TC64x128GateUp(b *strings.Builder, targetSM int, cfg LabTC128Cfg) {
	rxDecl := ""
	if targetSM < 80 {
		rxDecl = "    .reg .b32 %rx<8>;\n"
	}
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_o1,  .param .u64 p_o3,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid 256, 1, 1
%s{
    .shared .align 128 .b32 s_buf[6144];
    .reg .pred %%pg, %%pIsUp;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<32>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%gRowBase, %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%totalGrp, %%grpStart, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow0, %%xLdRow1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%f0;

    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    ld.param.u64 %%px, [p_x];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    shr.u32 %%warpM, %%wid, 1; and.b32 %%warpN, %%wid, 1;
    shr.u32 %%lx, %%tidx, 2; and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4; shl.b32 %%lcW4B, %%lc, 3;
    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;

    mov.u32 %%u0, %%ctaid.y; mov.u32 %%u1, %%ctaid.x;
`, cfg.Name, minDir, rxDecl)
	if cfg.SwizzleM == 8 {
		b.WriteString(`    mov.u32 %tt, %nctaid.x;
    setp.le.u32 %pg, %tt, 1; @%pg bra LGU128_NOSWZ;
    mad.lo.u32 %grp, %u0, %tt, %u1;
    mov.u32 %u0, %nctaid.y;
    shl.b32 %u1, %tt, 3;
    div.u32 %myRow0, %grp, %u1; rem.u32 %myTok0, %grp, %u1;
    shl.b32 %myRow, %myRow0, 3;
    sub.u32 %tt, %u0, %myRow; min.u32 %tt, %tt, 8;
    rem.u32 %u1, %myTok0, %tt; add.u32 %u0, %myRow, %u1;
    div.u32 %u1, %myTok0, %tt;
LGU128_NOSWZ:
`)
	}
	b.WriteString(`    shl.b32 %gRowBase, %u0, 6; shl.b32 %tokBase, %u1, 7;
    setp.ge.u32 %pIsUp, %gRowBase, %M;
    @%pIsUp bra LGU128_SEL_UP;
    ld.param.u64 %pw, [p_w1]; ld.param.u64 %pwSc, [p_s1]; ld.param.u64 %pout, [p_o1];
    mov.u32 %rowBase, %gRowBase; bra LGU128_RUN;
LGU128_SEL_UP:
    ld.param.u64 %pw, [p_w3]; ld.param.u64 %pwSc, [p_s3]; ld.param.u64 %pout, [p_o3];
    sub.u32 %rowBase, %gRowBase, %M;
LGU128_RUN:
`)
	emitW4TC64x128Body(b, "LGU128", 3, targetSM)
}

// EmitLabDualGateUpTiled emits a 2D-tiled Zero-SMEM DualGateUp+SwiGLU 16x(16*NSlices) for pp512!
// Supports NSlices=4 (16x64, 128 thr) or NSlices=8 (16x128, 256 thr), KSlices=1 (ZERO SMEM, ZERO bar.sync!).
// Grid: (ceil(B/(16*NSlices)), ceil(M/16), 1), Block: (NSlices*32, 1, 1).
func EmitLabDualGateUpTiled(b *strings.Builder, targetSM int, cfg LabDualGUNSCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.NSlices * 32
	nShift := 0
	for s := cfg.NSlices; s > 1; s >>= 1 {
		nShift++
	}
	tileNShift := nShift + 4 // 6 for 64, 7 for 128
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_out,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid %d, 1, 1
%s{
    .reg .pred %%pg;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<4>, %%y<4>;
    .reg .s32 %%c<8>;
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%rowBase, %%tokBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%w1P0, %%w1P1, %%w3P0, %%w3P1, %%xPtr0, %%xPtr1, %%s1P0, %%s1P1, %%s3P0, %%s3P1;
    .reg .f32 %%fg<8>, %%fu<8>, %%gs0, %%gs1, %%xs<4>, %%f0, %%e, %%sig;

    ld.param.u64 %%pw1, [p_w1]; ld.param.u64 %%pw3, [p_w3];
    ld.param.u64 %%ps1, [p_s1]; ld.param.u64 %%ps3, [p_s3];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pout, [p_out];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, 4;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%tokBase, %%u0, %d;

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    shr.u32 %%g, %%lane, 2; and.b32 %%t, %%lane, 3;

    add.u32 %%myRow0, %%rowBase, %%g; add.u32 %%myRow1, %%myRow0, 8;
    sub.u32 %%u1, %%M, 1;
    min.u32 %%ldRow0, %%myRow0, %%u1; min.u32 %%ldRow1, %%myRow1, %%u1;

    shl.b32 %%u0, %%wid, 4; add.u32 %%u0, %%tokBase, %%u0;
    sub.u32 %%u1, %%B, 1;
    add.u32 %%u2, %%u0, %%g; min.u32 %%ldTok0, %%u2, %%u1;
    add.u32 %%u2, %%u2, 8;   min.u32 %%ldTok1, %%u2, %%u1;
    shl.b32 %%u2, %%t, 1; add.u32 %%tt0, %%u0, %%u2;

    mov.f32 %%fg0, 0f00000000; mov.f32 %%fg1, 0f00000000; mov.f32 %%fg2, 0f00000000; mov.f32 %%fg3, 0f00000000;
    mov.f32 %%fg4, 0f00000000; mov.f32 %%fg5, 0f00000000; mov.f32 %%fg6, 0f00000000; mov.f32 %%fg7, 0f00000000;
    mov.f32 %%fu0, 0f00000000; mov.f32 %%fu1, 0f00000000; mov.f32 %%fu2, 0f00000000; mov.f32 %%fu3, 0f00000000;
    mov.f32 %%fu4, 0f00000000; mov.f32 %%fu5, 0f00000000; mov.f32 %%fu6, 0f00000000; mov.f32 %%fu7, 0f00000000;

    shr.u32 %%nGrp, %%K, 7;
    mov.u32 %%grp, 0;
    setp.ge.u32 %%pg, %%grp, %%nGrp; @%%pg bra LDGUT_STORE;

    shr.u32 %%u1, %%K, 1;
    shl.b32 %%u0, %%t, 4; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldRow0, %%u1; add.u64 %%off, %%off, %%tmp64;
    add.u64 %%w1P0, %%pw1, %%off; add.u64 %%w3P0, %%pw3, %%off;
    mul.wide.u32 %%off, %%ldRow1, %%u1; add.u64 %%off, %%off, %%tmp64;
    add.u64 %%w1P1, %%pw1, %%off; add.u64 %%w3P1, %%pw3, %%off;

    shl.b32 %%u0, %%t, 5; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldTok0, %%K; add.u64 %%xPtr0, %%px, %%off; add.u64 %%xPtr0, %%xPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldTok1, %%K; add.u64 %%xPtr1, %%px, %%off; add.u64 %%xPtr1, %%xPtr1, %%tmp64;

    mul.wide.u32 %%off, %%ldRow0, %%nGrp; shl.b64 %%off, %%off, 1;
    add.u64 %%s1P0, %%ps1, %%off; add.u64 %%s3P0, %%ps3, %%off;
    mul.wide.u32 %%off, %%ldRow1, %%nGrp; shl.b64 %%off, %%off, 1;
    add.u64 %%s1P1, %%ps1, %%off; add.u64 %%s3P1, %%ps3, %%off;

LDGUT_LOOP:
`, cfg.Name, threads, minDir, tileNShift)

	emitBranch := func(accPfx, wP0, wP1, sP0, sP1 string, advanceX bool) {
		fmt.Fprintf(b, `    mov.s32 %%c0, 0; mov.s32 %%c1, 0; mov.s32 %%c2, 0; mov.s32 %%c3, 0;
    mov.s32 %%c4, 0; mov.s32 %%c5, 0; mov.s32 %%c6, 0; mov.s32 %%c7, 0;
    %s {%%p0, %%p1, %%p2, %%p3}, [%s]; add.u64 %s, %s, 64;
    %s {%%q0, %%q1, %%q2, %%q3}, [%s]; add.u64 %s, %s, 64;
    ld.global.nc.b16 %%hs0, [%s]; add.u64 %s, %s, 2;
    ld.global.nc.b16 %%hs1, [%s]; add.u64 %s, %s, 2;
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1];
`, ldW4, wP0, wP0, wP0, ldW4, wP1, wP1, wP1, sP0, sP0, sP0, sP1, sP1, sP1)
		for half := 0; half < 2; half++ {
			if half == 1 {
				b.WriteString("    ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%xPtr0 + 16];\n    ld.global.nc.v4.b32 {%y0, %y1, %y2, %y3}, [%xPtr1 + 16];\n")
				if advanceX {
					b.WriteString("    add.u64 %xPtr0, %xPtr0, 128; add.u64 %xPtr1, %xPtr1, 128;\n")
				}
			}
			for j := 0; j < 2; j++ {
				i := half*2 + j
				if sm80 {
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, false)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), false, false)
					emitW4UnpackExpr(b, "%a2", fmt.Sprintf("%%p%d", i), true, false)
					emitW4UnpackExpr(b, "%a3", fmt.Sprintf("%%q%d", i), true, false)
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c0, %%c1, %%c4, %%c5}, {%%a0, %%a1, %%a2, %%a3}, {%%x%d, %%x%d}, {%%c0, %%c1, %%c4, %%c5};\n", j*2, j*2+1)
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c2, %%c3, %%c6, %%c7}, {%%a0, %%a1, %%a2, %%a3}, {%%y%d, %%y%d}, {%%c2, %%c3, %%c6, %%c7};\n", j*2, j*2+1)
				} else {
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, false)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};\n", j*2)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a0}, {%%y%d}, {%%c2, %%c3};\n", j*2)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", i), true, false)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};\n", j*2+1)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a1}, {%%y%d}, {%%c2, %%c3};\n", j*2+1)
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, false)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a0}, {%%x%d}, {%%c4, %%c5};\n", j*2)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a0}, {%%y%d}, {%%c6, %%c7};\n", j*2)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, false)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a1}, {%%x%d}, {%%c4, %%c5};\n", j*2+1)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a1}, {%%y%d}, {%%c6, %%c7};\n", j*2+1)
				}
			}
		}
		fmt.Fprintf(b, `    cvt.f32.f16 %%gs0, %%hs0; cvt.f32.f16 %%gs1, %%hs1;
    cvt.rn.f32.s32 %%f0, %%c0; fma.rn.f32 %s0, %%f0, %%gs0, %s0;
    cvt.rn.f32.s32 %%f0, %%c1; fma.rn.f32 %s1, %%f0, %%gs0, %s1;
    cvt.rn.f32.s32 %%f0, %%c2; fma.rn.f32 %s2, %%f0, %%gs0, %s2;
    cvt.rn.f32.s32 %%f0, %%c3; fma.rn.f32 %s3, %%f0, %%gs0, %s3;
    cvt.rn.f32.s32 %%f0, %%c4; fma.rn.f32 %s4, %%f0, %%gs1, %s4;
    cvt.rn.f32.s32 %%f0, %%c5; fma.rn.f32 %s5, %%f0, %%gs1, %s5;
    cvt.rn.f32.s32 %%f0, %%c6; fma.rn.f32 %s6, %%f0, %%gs1, %s6;
    cvt.rn.f32.s32 %%f0, %%c7; fma.rn.f32 %s7, %%f0, %%gs1, %s7;
`, accPfx, accPfx, accPfx, accPfx, accPfx, accPfx, accPfx, accPfx,
			accPfx, accPfx, accPfx, accPfx, accPfx, accPfx, accPfx, accPfx)
	}
	emitBranch("%fg", "%w1P0", "%w1P1", "%s1P0", "%s1P1", false)
	emitBranch("%fu", "%w3P0", "%w3P1", "%s3P0", "%s3P1", true)
	b.WriteString(`    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg bra LDGUT_LOOP;

LDGUT_STORE:
`)
	for k := 0; k < 4; k++ {
		offT := (k/2)*8 + (k % 2)
		fmt.Fprintf(b, "    add.u32 %%u0, %%tt0, %d; setp.lt.u32 %%pg, %%u0, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%u0, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", offT, k, k)
	}
	for m := 0; m < 2; m++ {
		rowReg := "%myRow0"
		if m == 1 {
			rowReg = "%myRow1"
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra LDGUT_M%d_END;\n", rowReg, m)
		for k := 0; k < 4; k++ {
			idx := m*4 + k
			offT := (k/2)*8 + (k % 2)
			fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra LDGUT_E_%d_%d;
    mul.f32 %%f0, %%fg%d, %%xs%d;
    mul.f32 %%e, %%f0, 0fBFB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e;
    mul.f32 %%f0, %%f0, %%sig;
    mul.f32 %%sig, %%fu%d, %%xs%d; mul.f32 %%f0, %%f0, %%sig;
    cvt.rn.f16.f32 %%h0, %%f0;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
LDGUT_E_%d_%d:
`, offT, m, k, idx, k, idx, k, rowReg, m, k)
		}
		fmt.Fprintf(b, "LDGUT_M%d_END:\n", m)
	}
	b.WriteString("    ret;\n}\n")
}

// ============================================================================
// Family V: Low-Warp / Zero-s_red FlashDecode MultiSeq Attention (NWarps=1/2/4/8)
// Targets B=32 (13.3%) and B=64 (14.5%) MultiSeq Attention!
// When NWarps==1: ZERO s_red SMEM (1KB total vs 17.9KB!), ZERO bar.sync, direct register writeout!
// ============================================================================

type LabAttnMultiSeqCfg struct {
	Name   string
	NWarps int // 1, 2, 4, or 8
	MinCTA int // 0, 2, 3, or 4
}

func EmitLabAttnDecodeMultiSeqF16(b *strings.Builder, targetSM int, cfg LabAttnMultiSeqCfg) {
	kvLd := mkLdPrefix(targetSM)
	nWarps := cfg.NWarps
	sRedPerHead := nWarps * 528
	sRedTotal := 4 * sRedPerHead
	warpMask := nWarps - 1
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	sRedDecl := ""
	if nWarps > 1 {
		sRedDecl = fmt.Sprintf("    .shared .align 16 .b8  s_red[%d];\n", sRedTotal)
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
    .shared .align 16 .b32 s_Q[256];
%s    .reg .pred %%p<4>, %%pD, %%pPaged, %%pTree, %%pInTree, %%pG1, %%pG2, %%pG3, %%pGT0, %%pGT1, %%pGT2, %%pGT3;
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

    mov.u64 %%sQBase, s_Q;
    mov.u32 %%i, %%wid;
LAD_QL:
    setp.lt.and.u32 %%p0, %%i, %%gCnt, %%pD;
    @!%%p0 bra LAD_QSYNC;
    add.u32 %%u1, %%qh0, %%i;
    mad.lo.u32 %%u0, %%bIdx, %%qDim, 0;
    mad.lo.u32 %%u0, %%u1, %%hd, %%u0;
    add.u32 %%u0, %%u0, %%dIdx;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pdQ, %%off;
    ld.global.nc.v4.f32 {%%q0, %%q1, %%q2, %%q3}, [%%addr];
    cvt.rn.f16.f32 %%hd0, %%q0; cvt.rn.f16.f32 %%hd1, %%q1; mov.b32 %%hq01, {%%hd0, %%hd1};
    cvt.rn.f16.f32 %%hk,  %%q2; cvt.rn.f16.f32 %%hv,  %%q3; mov.b32 %%hq23, {%%hk,  %%hv};
    mul.wide.u32 %%off, %%i, 256; add.u64 %%addr, %%sQBase, %%off;
    mul.wide.u32 %%off, %%lane, 8; add.u64 %%addr, %%addr, %%off;
    st.shared.v2.b32 [%%addr], {%%hq01, %%hq23};
    add.u32 %%i, %%i, %d;
    bra LAD_QL;
LAD_QSYNC:
`, cfg.Name, nWarps, minDir, sRedDecl, nWarps)

	if nWarps > 1 {
		b.WriteString("    bar.sync 0;\n")
	}

	fmt.Fprintf(b, `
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

    mov.u32 %%prefixEnd, %%seqLen;
    @%%pTree min.u32 %%prefixEnd, %%seqLen, %%treeBase;
    mov.u32 %%treeLen, 0;
    setp.gt.and.u32 %%p0, %%seqLen, %%treeBase, %%pTree;
    @%%p0 sub.u32 %%treeLen, %%seqLen, %%treeBase;

    mul.f32 %%attnScale, %%attnScale, 0f3FB8AA3B;
    setp.eq.u32 %%pInTree, %%wid, 999;
    mov.u32 %%t, %%wid;
LAD_L:
    setp.ge.u32 %%p0, %%t, %%prefixEnd; @%%p0 bra LAD_TINIT;
    bra LAD_BODY;

LAD_TINIT:
    @!%%pTree bra LAD_M;
    setp.eq.u32 %%p0, %%treeLen, 0; @%%p0 bra LAD_M;
    setp.ne.u32 %%pInTree, %%treeLen, 0;
    mov.u32 %%kIdx, 0;
    mov.u32 %%rank, 0;
LAD_TL:
    setp.ge.u32 %%p0, %%kIdx, %%treeLen; @%%p0 bra LAD_M;
    shr.u32 %%u0, %%treeMask, %%kIdx;
    and.b32 %%u0, %%u0, 1;
    setp.eq.u32 %%p0, %%u0, 0; @%%p0 bra LAD_TNEXT;
    add.u32 %%u1, %%treeBase, %%rank;
    add.u32 %%rank, %%rank, 1;
    and.b32 %%u1, %%u1, %d;
    setp.ne.u32 %%p0, %%u1, %%wid; @%%p0 bra LAD_TNEXT;
    add.u32 %%t, %%treeBase, %%kIdx;
    bra LAD_BODY;
LAD_TNEXT:
    add.u32 %%kIdx, %%kIdx, 1;
    bra LAD_TL;

LAD_BODY:
    @!%%pPaged bra LAD_CONTIG;
    shr.u32 %%blkIdx, %%t, 4;
    mul.wide.u32 %%off, %%blkIdx, 4; add.u64 %%addr, %%myBlkTab, %%off; ld.global.nc.u32 %%physBlk, [%%addr];
    shl.b32 %%u0, %%physBlk, 4; and.b32 %%u1, %%t, 15; or.b32 %%slot, %%u0, %%u1;
    bra LAD_GOT_SLOT;
LAD_CONTIG:
    setp.lt.u32 %%p0, %%t, %%sharedPfx;
    add.u32 %%slot, %%baseSlot, %%t;
    @%%p0 mov.u32 %%slot, %%t;
LAD_GOT_SLOT:
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;

    mov.b32 %%hk01, 0; mov.b32 %%hk23, 0;
    mov.b32 %%hp01, 0; mov.b32 %%hp23, 0;
    @%%pD add.u64 %%addr, %%pkc, %%off; @%%pD %s.v2.b32 {%%hk01, %%hk23}, [%%addr];
    @%%pD add.u64 %%addr, %%pvc, %%off; @%%pD %s.v2.b32 {%%hp01, %%hp23}, [%%addr];
`, warpMask, kvLd, kvLd)

	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra LAD_VACC;\n", g)
		}
		qOff := g * 256
		fmt.Fprintf(b, `    mov.f32 %%dot%d, 0f00000000;
    @!%%pD bra LAD_R%d;
    ld.shared.v2.b32 {%%hq01, %%hq23}, [%%sQBase + %d];
    mul.f16x2 %%hq01, %%hq01, %%hk01;
    fma.rn.f16x2 %%hq01, %%hq23, %%hk23, %%hq01;
    mov.b32 {%%hd0, %%hd1}, %%hq01;
    cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    add.f32 %%dot%d, %%k0, %%k1;
LAD_R%d:
`, g, g, qOff, g, g)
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
	b.WriteString(`LAD_VACC:
    @!%pD bra LAD_N;
    mov.b32 {%hd0, %hd1}, %hp01; cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1;
    mov.b32 {%hk,  %hv},  %hp23; cvt.f32.f16 %k2, %hk;  cvt.f32.f16 %k3, %hv;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra LAD_N;\n", g)
		}
		fmt.Fprintf(b, `    @%%pGT%d bra LAD_VGT%d;
    fma.rn.f32 %%o%d_0, %%eN%d, %%k0, %%o%d_0;
    fma.rn.f32 %%o%d_1, %%eN%d, %%k1, %%o%d_1;
    fma.rn.f32 %%o%d_2, %%eN%d, %%k2, %%o%d_2;
    fma.rn.f32 %%o%d_3, %%eN%d, %%k3, %%o%d_3;
    bra LAD_VD%d;
LAD_VGT%d:
    fma.rn.f32 %%o%d_0, %%o%d_0, %%eN%d, %%k0;
    fma.rn.f32 %%o%d_1, %%o%d_1, %%eN%d, %%k1;
    fma.rn.f32 %%o%d_2, %%o%d_2, %%eN%d, %%k2;
    fma.rn.f32 %%o%d_3, %%o%d_3, %%eN%d, %%k3;
LAD_VD%d:
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	fmt.Fprintf(b, `LAD_N:
    @%%pInTree add.u32 %%kIdx, %%kIdx, 1;
    @%%pInTree bra LAD_TL;
    add.u32 %%t, %%t, %d; bra LAD_L;

LAD_M:
`, nWarps)

	if nWarps == 1 {
		// ZERO s_red SMEM, ZERO bar.sync: divide directly in registers and write out all gCnt heads!
		b.WriteString("    @!%pD bra LAD_EXIT;\n")
		for g := 0; g < 4; g++ {
			if g > 0 {
				fmt.Fprintf(b, "    @!%%pG%d bra LAD_EXIT;\n", g)
			}
			fmt.Fprintf(b, `    rcp.approx.f32 %%tmp, %%l%d;
    mul.f32 %%q0, %%o%d_0, %%tmp; mul.f32 %%q1, %%o%d_1, %%tmp; mul.f32 %%q2, %%o%d_2, %%tmp; mul.f32 %%q3, %%o%d_3, %%tmp;
    add.u32 %%gIdx, %%qh0, %d;
    mad.lo.u32 %%u0, %%bIdx, %%qDim, 0;
    mad.lo.u32 %%u0, %%gIdx, %%hd, %%u0;
    add.u32 %%u0, %%u0, %%dIdx;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pdAttn, %%off;
    st.global.v4.f32 [%%addr], {%%q0, %%q1, %%q2, %%q3};
`, g, g, g, g, g, g)
		}
		b.WriteString("LAD_EXIT:\n    ret;\n}\n")
		return
	}

	b.WriteString(`    mov.u64 %sRedBase, s_red;
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %lane, 0;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra LAD_MSYNC;\n", g)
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
	fmt.Fprintf(b, `LAD_MSYNC:
    bar.sync 0;

    // Warp wid merges heads g = wid, wid+nWarps, ... < gCnt (works cleanly for nWarps=2, 4, 8!)
    mov.u32 %%gIdx, %%wid;
LAD_GL:
    setp.ge.u32 %%p0, %%gIdx, %%gCnt; @%%p0 bra LAD_EXIT;
    mov.u64 %%sRedBase, s_red;
    mul.wide.u32 %%off, %%gIdx, %d; add.u64 %%sRedBase, %%sRedBase, %%off;
    mov.f32 %%m0, 0fFF7FFFFF; mov.f32 %%l0, 0f00000000;
    mov.f32 %%q0, 0f00000000; mov.f32 %%q1, 0f00000000; mov.f32 %%q2, 0f00000000; mov.f32 %%q3, 0f00000000;
    mov.u32 %%i, 0;
LAD_ML:
    setp.ge.u32 %%p0, %%i, %d; @%%p0 bra LAD_MWR;
    mul.wide.u32 %%off, %%i, 528; add.u64 %%sAddr, %%sRedBase, %%off;
    ld.shared.f32 %%v0, [%%sAddr]; ld.shared.f32 %%v1, [%%sAddr + 4];
    setp.le.f32 %%p1, %%v1, 0f00000000; @%%p1 bra LAD_MN;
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
LAD_MN:
    add.u32 %%i, %%i, 1; bra LAD_ML;
LAD_MWR:
    rcp.approx.f32 %%tmp, %%l0;
    mul.f32 %%q0, %%q0, %%tmp; mul.f32 %%q1, %%q1, %%tmp; mul.f32 %%q2, %%q2, %%tmp; mul.f32 %%q3, %%q3, %%tmp;
    add.u32 %%u1, %%qh0, %%gIdx;
    mad.lo.u32 %%u0, %%bIdx, %%qDim, 0;
    mad.lo.u32 %%u0, %%u1, %%hd, %%u0;
    add.u32 %%u0, %%u0, %%dIdx;
    @%%pD mul.wide.u32 %%off, %%u0, 4; @%%pD add.u64 %%addr, %%pdAttn, %%off;
    @%%pD st.global.v4.f32 [%%addr], {%%q0, %%q1, %%q2, %%q3};
    add.u32 %%gIdx, %%gIdx, %d; bra LAD_GL;
LAD_EXIT:
    ret;
}
`, sRedPerHead, nWarps, nWarps)
}
