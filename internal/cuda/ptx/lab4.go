package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Kernel Lab — Round 4 Sweeps (Families M, N, O, P, Q)
//   M: B=64 DualGateUp+SwiGLU 16x64 (KSlices=1 Zero-SMEM & KSlices=2) + B=32 KSlices=1 Zero-SMEM!
//   N: B=1 Zero-SMEM L2-Direct dp4a (DualGateUp, QKV, LM-Head) + 16/32-warp B=1 Norm/Quant/Had32!
//   O: B=8 & B=16 DualGateUp+SwiGLU (KSlices=2/4/8 x Inline-Sign vs Unsigned)!
//   P: B=32/B=64 LM-Head (unblocked Reg16x32 vs TC32 vs TC64_f16)!
//   Q: pp512 Prefill attn_prefill_f16_tc (.maxntid 128, 1, 1 + .minnctapersm)!
// ============================================================================

type LabDualGUNSCfg struct {
	Name           string
	NSlices        int  // 2 (B=32) or 4 (B=64)
	KSlices        int  // 1 (ZERO SMEM, ZERO barriers!) or 2
	UnsignedNibble bool // false = inline sign, true = xSum8
	MinCTA         int  // 0, 2, or 4
}

// EmitLabDualGateUpNS emits a generalized Register-Direct Fused DualGateUp+SwiGLU 16x(16*NSlices) kernel!
// When KSlices==1: ZERO SMEM, ZERO bar.sync (each warp owns 16 rows x 16 tokens across full K)!
// Signature: (w1, w3, s1, s3, x, xScale, outF16, M, K, B)
// Grid: (1, ceil(M/16), 1), Block: (NSlices*KSlices*32, 1, 1).
func EmitLabDualGateUpNS(b *strings.Builder, targetSM int, cfg LabDualGUNSCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.NSlices * cfg.KSlices * 32
	nMask := cfg.NSlices - 1
	nShift := 1
	if cfg.NSlices == 4 {
		nShift = 2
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
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_out,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid %d, 1, 1
%s{
%s    .reg .pred %%pg;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<4>, %%y<4>;
    .reg .s32 %%c<8>, %%s<4>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpN, %%warpK, %%g, %%t, %%rowBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pout, %%sBase, %%off, %%addr, %%tmp64;
    .reg .u64 %%w1P0, %%w1P1, %%w3P0, %%w3P1, %%xPtr0, %%xPtr1, %%s1P0, %%s1P1, %%s3P0, %%s3P1;
    .reg .f32 %%fg<8>, %%fu<8>, %%r<4>, %%gs0, %%gs1, %%xs<4>, %%f0, %%e, %%sig;

    ld.param.u64 %%pw1, [p_w1]; ld.param.u64 %%pw3, [p_w3];
    ld.param.u64 %%ps1, [p_s1]; ld.param.u64 %%ps3, [p_s3];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pout, [p_out];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, 4;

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

    mov.f32 %%fg0, 0f00000000; mov.f32 %%fg1, 0f00000000; mov.f32 %%fg2, 0f00000000; mov.f32 %%fg3, 0f00000000;
    mov.f32 %%fg4, 0f00000000; mov.f32 %%fg5, 0f00000000; mov.f32 %%fg6, 0f00000000; mov.f32 %%fg7, 0f00000000;
    mov.f32 %%fu0, 0f00000000; mov.f32 %%fu1, 0f00000000; mov.f32 %%fu2, 0f00000000; mov.f32 %%fu3, 0f00000000;
    mov.f32 %%fu4, 0f00000000; mov.f32 %%fu5, 0f00000000; mov.f32 %%fu6, 0f00000000; mov.f32 %%fu7, 0f00000000;

    shr.u32 %%nGrp, %%K, 7;
    mov.u32 %%grp, %%warpK;
    setp.ge.u32 %%pg, %%grp, %%nGrp; @%%pg bra LDGUNS_RED;

    shr.u32 %%u1, %%K, 1;
    shl.b32 %%u0, %%warpK, 6; shl.b32 %%u2, %%t, 4; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldRow0, %%u1; add.u64 %%off, %%off, %%tmp64;
    add.u64 %%w1P0, %%pw1, %%off; add.u64 %%w3P0, %%pw3, %%off;
    mul.wide.u32 %%off, %%ldRow1, %%u1; add.u64 %%off, %%off, %%tmp64;
    add.u64 %%w1P1, %%pw1, %%off; add.u64 %%w3P1, %%pw3, %%off;

    shl.b32 %%u0, %%warpK, 7; shl.b32 %%u2, %%t, 5; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldTok0, %%K; add.u64 %%xPtr0, %%px, %%off; add.u64 %%xPtr0, %%xPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldTok1, %%K; add.u64 %%xPtr1, %%px, %%off; add.u64 %%xPtr1, %%xPtr1, %%tmp64;

    mad.lo.u32 %%u0, %%ldRow0, %%nGrp, %%warpK; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%s1P0, %%ps1, %%off; add.u64 %%s3P0, %%ps3, %%off;
    mad.lo.u32 %%u0, %%ldRow1, %%nGrp, %%warpK; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%s1P1, %%ps1, %%off; add.u64 %%s3P1, %%ps3, %%off;

LDGUNS_LOOP:
`, cfg.Name, threads, minDir, sredDecl, nMask, nShift)

	emitBranch := func(accPfx, wP0, wP1, sP0, sP1 string, advanceX bool) {
		fmt.Fprintf(b, `    mov.s32 %%c0, 0; mov.s32 %%c1, 0; mov.s32 %%c2, 0; mov.s32 %%c3, 0;
    mov.s32 %%c4, 0; mov.s32 %%c5, 0; mov.s32 %%c6, 0; mov.s32 %%c7, 0;
    %s {%%p0, %%p1, %%p2, %%p3}, [%s]; add.u64 %s, %s, %d;
    %s {%%q0, %%q1, %%q2, %%q3}, [%s]; add.u64 %s, %s, %d;
    ld.global.nc.b16 %%hs0, [%s]; add.u64 %s, %s, %d;
    ld.global.nc.b16 %%hs1, [%s]; add.u64 %s, %s, %d;
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1];
`, ldW4, wP0, wP0, wP0, wStep, ldW4, wP1, wP1, wP1, wStep, sP0, sP0, sP0, scStep, sP1, sP1, sP1, scStep)
		for half := 0; half < 2; half++ {
			if half == 1 {
				b.WriteString("    ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%xPtr0 + 16];\n    ld.global.nc.v4.b32 {%y0, %y1, %y2, %y3}, [%xPtr1 + 16];\n")
				if advanceX {
					fmt.Fprintf(b, "    add.u64 %%xPtr0, %%xPtr0, %d; add.u64 %%xPtr1, %%xPtr1, %d;\n", xStep, xStep)
				}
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
			if !advanceX {
				b.WriteString(`    sub.u32 %u1, %B, 1;
    min.u32 %u0, %tt0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s0, [%addr + 4096];
    add.u32 %u0, %tt0, 1; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s1, [%addr + 4096];
    add.u32 %u0, %tt0, 8; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s2, [%addr + 4096];
    add.u32 %u0, %tt0, 9; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s3, [%addr + 4096];
`)
			}
			b.WriteString(`    sub.s32 %c0, %c0, %s0; sub.s32 %c4, %c4, %s0;
    sub.s32 %c1, %c1, %s1; sub.s32 %c5, %c5, %s1;
    sub.s32 %c2, %c2, %s2; sub.s32 %c6, %c6, %s2;
    sub.s32 %c3, %c3, %s3; sub.s32 %c7, %c7, %s3;
`)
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

	fmt.Fprintf(b, `    add.u32 %%grp, %%grp, %d;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    @%%pg bra LDGUNS_LOOP;

LDGUNS_RED:
`, cfg.KSlices)

	if cfg.KSlices > 1 {
		strideB := cfg.NSlices * 1024
		b.WriteString(`    mov.u64 %sBase, s_red;
    mul.wide.u32 %off, %tidx, 32; add.u64 %addr, %sBase, %off;
    st.shared.v4.f32 [%addr],      {%fg0, %fg1, %fg2, %fg3};
    st.shared.v4.f32 [%addr + 16], {%fg4, %fg5, %fg6, %fg7};
    bar.sync 0;
    setp.eq.u32 %pg, %warpK, 0; @!%pg bra LDGUNS_UP;
    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 32; add.u64 %addr, %sBase, %off;
`)
		for w := 1; w < cfg.KSlices; w++ {
			offB := w * strideB
			fmt.Fprintf(b, `    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%fg0, %%fg0, %%r0; add.f32 %%fg1, %%fg1, %%r1;
    add.f32 %%fg2, %%fg2, %%r2; add.f32 %%fg3, %%fg3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%fg4, %%fg4, %%r0; add.f32 %%fg5, %%fg5, %%r1;
    add.f32 %%fg6, %%fg6, %%r2; add.f32 %%fg7, %%fg7, %%r3;
`, offB, offB+16)
		}
		b.WriteString(`LDGUNS_UP:
    bar.sync 0;
    mul.wide.u32 %off, %tidx, 32; add.u64 %addr, %sBase, %off;
    st.shared.v4.f32 [%addr],      {%fu0, %fu1, %fu2, %fu3};
    st.shared.v4.f32 [%addr + 16], {%fu4, %fu5, %fu6, %fu7};
    bar.sync 0;
    setp.ne.u32 %pg, %warpK, 0; @%pg bra LDGUNS_EXIT;
    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 32; add.u64 %addr, %sBase, %off;
`)
		for w := 1; w < cfg.KSlices; w++ {
			offB := w * strideB
			fmt.Fprintf(b, `    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%fu0, %%fu0, %%r0; add.f32 %%fu1, %%fu1, %%r1;
    add.f32 %%fu2, %%fu2, %%r2; add.f32 %%fu3, %%fu3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%fu4, %%fu4, %%r0; add.f32 %%fu5, %%fu5, %%r1;
    add.f32 %%fu6, %%fu6, %%r2; add.f32 %%fu7, %%fu7, %%r3;
`, offB, offB+16)
		}
	}
	for k := 0; k < 4; k++ {
		offT := (k/2)*8 + (k % 2)
		fmt.Fprintf(b, "    add.u32 %%u0, %%tt0, %d; setp.lt.u32 %%pg, %%u0, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%u0, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", offT, k, k)
	}
	for m := 0; m < 2; m++ {
		rowReg := "%myRow0"
		if m == 1 {
			rowReg = "%myRow1"
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra LDGUNS_M%d_END;\n", rowReg, m)
		for k := 0; k < 4; k++ {
			idx := m*4 + k
			offT := (k/2)*8 + (k % 2)
			fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra LDGUNS_S_%d_%d;
    mul.f32 %%fg%d, %%fg%d, %%xs%d; mul.f32 %%fu%d, %%fu%d, %%xs%d;
    neg.f32 %%e, %%fg%d; mul.f32 %%e, %%e, 0f3FB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e;
    mul.f32 %%f0, %%fg%d, %%sig; mul.f32 %%f0, %%f0, %%fu%d;
    cvt.rn.f16.f32 %%h0, %%f0;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
LDGUNS_S_%d_%d:
`, offT, m, k, idx, idx, k, idx, idx, k, idx, idx, idx, rowReg, m, k)
		}
		fmt.Fprintf(b, "LDGUNS_M%d_END:\n", m)
	}
	b.WriteString("LDGUNS_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// Family N: B=1 Zero-SMEM L2-Direct dp4a MatVecs (DualGU, QKV, LM-Head)
// Eliminates SMEM copies + bar.sync! Works for ANY K % 128 == 0!
// ============================================================================

// EmitLabMatVecW4DualGU_L2 emits a Zero-SMEM, Zero-Barrier L1/L2-direct B=1 dp4a DualGateUp+SwiGLU!
func EmitLabMatVecW4DualGU_L2(b *strings.Builder, targetSM int, cfg LabB1MatVecCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	rowsPerCTA := cfg.NWarps * cfg.NRowsPerWarp
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w1,    .param .u64 p_w3,
    .param .u64 p_s1,    .param .u64 p_s3,
    .param .u64 p_x,     .param .u64 p_xScale,
    .param .u64 p_out,
    .param .u32 p_M,     .param .u32 p_K
)
.maxntid 32, %d, 1
%s{
    .reg .pred %%p<4>, %%pR0, %%pR1, %%pAct;
    .reg .b16 %%h0, %%h1, %%hs0, %%hs1;
    .reg .b32 %%w0, %%w1, %%w2, %%w3, %%q0, %%q1, %%q2, %%q3, %%a0, %%a1, %%pk;
    .reg .b32 %%x0, %%x1, %%x2, %%x3, %%x4, %%x5, %%x6, %%x7;
    .reg .s32 %%dg0, %%du0, %%dg1, %%du1, %%dtmp, %%xsVal;
    .reg .u32 %%lane, %%wid, %%M, %%K, %%kHalf, %%nGrp, %%gInP, %%kSub;
    .reg .u32 %%row0, %%row1, %%gBase, %%grp, %%i, %%u0;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pOut;
    .reg .u64 %%off, %%addr, %%tmp64, %%rOff0, %%rOff1, %%sOff0, %%sOff1;
    .reg .f32 %%ag0, %%au0, %%ag1, %%au1, %%gs0, %%gs1, %%f0, %%f1, %%xSc, %%e, %%sig, %%tmp;

    ld.param.u64 %%pw1, [p_w1]; ld.param.u64 %%pw3, [p_w3];
    ld.param.u64 %%ps1, [p_s1]; ld.param.u64 %%ps3, [p_s3];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pOut, [p_out];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 2; and.b32 %%kSub, %%lane, 3;

    mov.u32 %%u0, %%ctaid.x; mul.lo.u32 %%row0, %%u0, %d;
`, cfg.Name, cfg.NWarps, minDir, rowsPerCTA)

	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shl.b32 %u0, %wid, 1; add.u32 %row0, %row0, %u0;
    add.u32 %row1, %row0, 1;
    setp.lt.u32 %pR0, %row0, %M; setp.lt.u32 %pR1, %row1, %M;
    @!%pR0 bra LMGUL_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf; mul.wide.u32 %rOff1, %row1, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mul.wide.u32 %sOff1, %row1, %nGrp; shl.b64 %sOff1, %sOff1, 1;
    mov.f32 %ag0, 0f00000000; mov.f32 %au0, 0f00000000;
    mov.f32 %ag1, 0f00000000; mov.f32 %au1, 0f00000000;
`)
	} else {
		b.WriteString(`    add.u32 %row0, %row0, %wid;
    setp.lt.u32 %pR0, %row0, %M; @!%pR0 bra LMGUL_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mov.f32 %ag0, 0f00000000; mov.f32 %au0, 0f00000000;
`)
	}

	b.WriteString(`    mov.u32 %gBase, 0;
LMGUL_K:
    add.u32 %grp, %gBase, %gInP;
    setp.lt.u32 %pAct, %grp, %nGrp;
    mov.s32 %dg0, 0; mov.s32 %du0, 0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    mov.s32 %dg1, 0; mov.s32 %du1, 0;\n")
	}
	b.WriteString(`    @!%pAct bra LMGUL_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %i, %kSub, 5; add.u32 %u0, %u0, %i;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %px, %off;
    ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    ld.global.nc.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];

    shl.b32 %u0, %grp, 6; shl.b32 %i, %kSub, 4; add.u32 %u0, %u0, %i; cvt.u64.u32 %tmp64, %u0;
    add.u64 %off, %rOff0, %tmp64;
`)
	fmt.Fprintf(b, "    add.u64 %%addr, %%pw1, %%off; %s {%%w0, %%w1, %%w2, %%w3}, [%%addr];\n", ldW4)
	fmt.Fprintf(b, "    add.u64 %%addr, %%pw3, %%off; %s {%%q0, %%q1, %%q2, %%q3}, [%%addr];\n", ldW4)
	for i := 0; i < 4; i++ {
		emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d", i), false, cfg.Unsigned)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dg0, %%a0, %%x%d, %%dg0;\n", i*2)
		emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d", i), true, cfg.Unsigned)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dg0, %%a1, %%x%d, %%dg0;\n", i*2+1)
		emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, cfg.Unsigned)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%du0, %%a0, %%x%d, %%du0;\n", i*2)
		emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, cfg.Unsigned)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%du0, %%a1, %%x%d, %%du0;\n", i*2+1)
	}
	if cfg.NRowsPerWarp == 2 {
		fmt.Fprintf(b, `    @!%%pR1 bra LMGUL_SHFL;
    add.u64 %%off, %%rOff1, %%tmp64;
    add.u64 %%addr, %%pw1, %%off; %s {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    add.u64 %%addr, %%pw3, %%off; %s {%%q0, %%q1, %%q2, %%q3}, [%%addr];
`, ldW4, ldW4)
		for i := 0; i < 4; i++ {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d", i), false, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dg1, %%a0, %%x%d, %%dg1;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d", i), true, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dg1, %%a1, %%x%d, %%dg1;\n", i*2+1)
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%du1, %%a0, %%x%d, %%du1;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%du1, %%a1, %%x%d, %%du1;\n", i*2+1)
		}
	}
	b.WriteString(`LMGUL_SHFL:
    shfl.sync.bfly.b32 %dtmp, %dg0, 2, 31, 0xffffffff; add.s32 %dg0, %dg0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dg0, 1, 31, 0xffffffff; add.s32 %dg0, %dg0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du0, 2, 31, 0xffffffff; add.s32 %du0, %du0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du0, 1, 31, 0xffffffff; add.s32 %du0, %du0, %dtmp;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %dtmp, %dg1, 2, 31, 0xffffffff; add.s32 %dg1, %dg1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dg1, 1, 31, 0xffffffff; add.s32 %dg1, %dg1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du1, 2, 31, 0xffffffff; add.s32 %du1, %du1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du1, 1, 31, 0xffffffff; add.s32 %du1, %du1, %dtmp;
`)
	}
	b.WriteString("    setp.eq.and.u32 %p1, %kSub, 0, %pAct;\n    @!%p1 bra LMGUL_NEXTK;\n")
	if cfg.Unsigned {
		b.WriteString("    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %xsVal, [%addr + 4096];\n    sub.s32 %dg0, %dg0, %xsVal; sub.s32 %du0, %du0, %xsVal;\n")
		if cfg.NRowsPerWarp == 2 {
			b.WriteString("    sub.s32 %dg1, %dg1, %xsVal; sub.s32 %du1, %du1, %xsVal;\n")
		}
	}
	b.WriteString(`    mul.wide.u32 %off, %grp, 2;
    add.u64 %tmp64, %sOff0, %off;
    add.u64 %addr, %ps1, %tmp64; ld.global.nc.b16 %hs0, [%addr]; cvt.f32.f16 %gs0, %hs0;
    add.u64 %addr, %ps3, %tmp64; ld.global.nc.b16 %hs1, [%addr]; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %dg0; fma.rn.f32 %ag0, %f0, %gs0, %ag0;
    cvt.rn.f32.s32 %f0, %du0; fma.rn.f32 %au0, %f0, %gs1, %au0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    @!%pR1 bra LMGUL_NEXTK;
    add.u64 %tmp64, %sOff1, %off;
    add.u64 %addr, %ps1, %tmp64; ld.global.nc.b16 %hs0, [%addr]; cvt.f32.f16 %gs0, %hs0;
    add.u64 %addr, %ps3, %tmp64; ld.global.nc.b16 %hs1, [%addr]; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %dg1; fma.rn.f32 %ag1, %f0, %gs0, %ag1;
    cvt.rn.f32.s32 %f0, %du1; fma.rn.f32 %au1, %f0, %gs1, %au1;
`)
	}
	b.WriteString(`LMGUL_NEXTK:
    add.u32 %gBase, %gBase, 8;
    setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra LMGUL_K;

    shfl.sync.bfly.b32 %tmp, %ag0, 16, 31, 0xffffffff; add.f32 %ag0, %ag0, %tmp;
    shfl.sync.bfly.b32 %tmp, %ag0,  8, 31, 0xffffffff; add.f32 %ag0, %ag0, %tmp;
    shfl.sync.bfly.b32 %tmp, %ag0,  4, 31, 0xffffffff; add.f32 %ag0, %ag0, %tmp;
    shfl.sync.bfly.b32 %tmp, %au0, 16, 31, 0xffffffff; add.f32 %au0, %au0, %tmp;
    shfl.sync.bfly.b32 %tmp, %au0,  8, 31, 0xffffffff; add.f32 %au0, %au0, %tmp;
    shfl.sync.bfly.b32 %tmp, %au0,  4, 31, 0xffffffff; add.f32 %au0, %au0, %tmp;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %tmp, %ag1, 16, 31, 0xffffffff; add.f32 %ag1, %ag1, %tmp;
    shfl.sync.bfly.b32 %tmp, %ag1,  8, 31, 0xffffffff; add.f32 %ag1, %ag1, %tmp;
    shfl.sync.bfly.b32 %tmp, %ag1,  4, 31, 0xffffffff; add.f32 %ag1, %ag1, %tmp;
    shfl.sync.bfly.b32 %tmp, %au1, 16, 31, 0xffffffff; add.f32 %au1, %au1, %tmp;
    shfl.sync.bfly.b32 %tmp, %au1,  8, 31, 0xffffffff; add.f32 %au1, %au1, %tmp;
    shfl.sync.bfly.b32 %tmp, %au1,  4, 31, 0xffffffff; add.f32 %au1, %au1, %tmp;
`)
	}
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra LMGUL_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc];
    mul.f32 %ag0, %ag0, %xSc; mul.f32 %au0, %au0, %xSc;
    neg.f32 %e, %ag0; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %f0, %ag0, %sig; mul.f32 %f0, %f0, %au0;
    cvt.rn.f16.f32 %h0, %f0;
    mul.wide.u32 %off, %row0, 2; add.u64 %addr, %pOut, %off;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    @!%pR1 st.global.b16 [%addr], %h0;
    @!%pR1 bra LMGUL_EXIT;
    mul.f32 %ag1, %ag1, %xSc; mul.f32 %au1, %au1, %xSc;
    neg.f32 %e, %ag1; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %f1, %ag1, %sig; mul.f32 %f1, %f1, %au1;
    cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk, {%h0, %h1}; st.global.b32 [%addr], %pk;
`)
	} else {
		b.WriteString("    st.global.b16 [%addr], %h0;\n")
	}
	b.WriteString("LMGUL_EXIT:\n    ret;\n}\n")
}

// EmitLabMatVecW4QKV_L2 emits a Zero-SMEM, Zero-Barrier L1/L2-direct B=1 dp4a Fused QKV!
func EmitLabMatVecW4QKV_L2(b *strings.Builder, targetSM int, cfg LabB1MatVecCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	rowsPerCTA := cfg.NWarps * cfg.NRowsPerWarp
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
    .reg .b32 %%w0, %%w1, %%w2, %%w3, %%q0, %%q1, %%q2, %%q3, %%a0, %%a1;
    .reg .b32 %%x0, %%x1, %%x2, %%x3, %%x4, %%x5, %%x6, %%x7;
    .reg .s32 %%dp0, %%dp1, %%dtmp, %%xsVal;
    .reg .u32 %%lane, %%wid, %%qDim, %%kvDim, %%qkDim, %%M, %%K, %%kHalf, %%nGrp, %%gInP, %%kSub;
    .reg .u32 %%gRowBase, %%rowBase, %%row0, %%row1, %%gBase, %%grp, %%i, %%u0;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pOut, %%pBias;
    .reg .u64 %%off, %%addr, %%tmp64, %%rOff0, %%rOff1, %%sOff0, %%sOff1;
    .reg .f32 %%acc0, %%acc1, %%gs0, %%gs1, %%f0, %%xSc, %%bv, %%tmp;

    ld.param.u32 %%qDim, [p_qDim]; ld.param.u32 %%kvDim, [p_kvDim]; ld.param.u32 %%K, [p_K];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale];

    mov.u32 %%u0, %%ctaid.x; mul.lo.u32 %%gRowBase, %%u0, %d;
    add.u32 %%qkDim, %%qDim, %%kvDim;
    setp.lt.u32 %%pQ, %%gRowBase, %%qDim; @%%pQ bra LMQKVL_SEL_Q;
    setp.lt.u32 %%pK, %%gRowBase, %%qkDim; @%%pK bra LMQKVL_SEL_K;
    ld.param.u64 %%pw, [p_wv]; ld.param.u64 %%pwSc, [p_sv]; ld.param.u64 %%pBias, [p_bv]; ld.param.u64 %%pOut, [p_dv];
    sub.u32 %%rowBase, %%gRowBase, %%qkDim; mov.u32 %%M, %%kvDim; bra LMQKVL_RUN;
LMQKVL_SEL_K:
    ld.param.u64 %%pw, [p_wk]; ld.param.u64 %%pwSc, [p_sk]; ld.param.u64 %%pBias, [p_bk]; ld.param.u64 %%pOut, [p_dk];
    sub.u32 %%rowBase, %%gRowBase, %%qDim; mov.u32 %%M, %%kvDim; bra LMQKVL_RUN;
LMQKVL_SEL_Q:
    ld.param.u64 %%pw, [p_wq]; ld.param.u64 %%pwSc, [p_sq]; ld.param.u64 %%pBias, [p_bq]; ld.param.u64 %%pOut, [p_dq];
    mov.u32 %%rowBase, %%gRowBase; mov.u32 %%M, %%qDim;
LMQKVL_RUN:
    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 2; and.b32 %%kSub, %%lane, 3;
`, cfg.Name, cfg.NWarps, minDir, rowsPerCTA)

	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shl.b32 %u0, %wid, 1; add.u32 %row0, %rowBase, %u0;
    add.u32 %row1, %row0, 1;
    setp.lt.u32 %pR0, %row0, %M; setp.lt.u32 %pR1, %row1, %M;
    @!%pR0 bra LMQKVL_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf; mul.wide.u32 %rOff1, %row1, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mul.wide.u32 %sOff1, %row1, %nGrp; shl.b64 %sOff1, %sOff1, 1;
    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
`)
	} else {
		b.WriteString(`    add.u32 %row0, %rowBase, %wid;
    setp.lt.u32 %pR0, %row0, %M; @!%pR0 bra LMQKVL_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mov.f32 %acc0, 0f00000000;
`)
	}

	b.WriteString(`    mov.u32 %gBase, 0;
LMQKVL_K:
    add.u32 %grp, %gBase, %gInP;
    setp.lt.u32 %pAct, %grp, %nGrp;
    mov.s32 %dp0, 0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    mov.s32 %dp1, 0;\n")
	}
	b.WriteString(`    @!%pAct bra LMQKVL_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %i, %kSub, 5; add.u32 %u0, %u0, %i;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %px, %off;
    ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    ld.global.nc.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];
    shl.b32 %u0, %grp, 6; shl.b32 %i, %kSub, 4; add.u32 %u0, %u0, %i; cvt.u64.u32 %tmp64, %u0;
    add.u64 %off, %rOff0, %tmp64; add.u64 %addr, %pw, %off;
`)
	fmt.Fprintf(b, "    %s {%%w0, %%w1, %%w2, %%w3}, [%%addr];\n", ldW4)
	if cfg.NRowsPerWarp == 2 {
		fmt.Fprintf(b, "    @%%pR1 add.u64 %%off, %%rOff1, %%tmp64; @%%pR1 add.u64 %%addr, %%pw, %%off; @%%pR1 %s {%%q0, %%q1, %%q2, %%q3}, [%%addr];\n", ldW4)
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
	b.WriteString(`LMQKVL_SHFL:
    shfl.sync.bfly.b32 %dtmp, %dp0, 2, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp0, 1, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %dtmp, %dp1, 2, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp1, 1, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
`)
	}
	b.WriteString("    setp.eq.and.u32 %p1, %kSub, 0, %pAct;\n    @!%p1 bra LMQKVL_NEXTK;\n")
	if cfg.Unsigned {
		b.WriteString("    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %xsVal, [%addr + 4096];\n    sub.s32 %dp0, %dp0, %xsVal;\n")
		if cfg.NRowsPerWarp == 2 {
			b.WriteString("    sub.s32 %dp1, %dp1, %xsVal;\n")
		}
	}
	b.WriteString(`    mul.wide.u32 %off, %grp, 2;
    add.u64 %addr, %pwSc, %sOff0; add.u64 %addr, %addr, %off; ld.global.nc.b16 %hs0, [%addr]; cvt.f32.f16 %gs0, %hs0;
    cvt.rn.f32.s32 %f0, %dp0; fma.rn.f32 %acc0, %f0, %gs0, %acc0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    @%pR1 add.u64 %addr, %pwSc, %sOff1; @%pR1 add.u64 %addr, %addr, %off; @%pR1 ld.global.nc.b16 %hs1, [%addr];
    @%pR1 cvt.f32.f16 %gs1, %hs1; @%pR1 cvt.rn.f32.s32 %f0, %dp1; @%pR1 fma.rn.f32 %acc1, %f0, %gs1, %acc1;
`)
	}
	b.WriteString(`LMQKVL_NEXTK:
    add.u32 %gBase, %gBase, 8;
    setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra LMQKVL_K;

    shfl.sync.bfly.b32 %tmp, %acc0, 16, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0,  8, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0,  4, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %tmp, %acc1, 16, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc1,  8, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc1,  4, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
`)
	}
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra LMQKVL_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc];
    setp.ne.u64 %pb, %pBias, 0;
    mul.f32 %acc0, %acc0, %xSc;
    mul.wide.u32 %off, %row0, 4;
    mov.f32 %bv, 0f00000000; @%pb add.u64 %addr, %pBias, %off; @%pb ld.global.nc.f32 %bv, [%addr];
    add.f32 %acc0, %acc0, %bv;
    add.u64 %addr, %pOut, %off; st.global.f32 [%addr], %acc0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    @!%pR1 bra LMQKVL_EXIT;
    mul.f32 %acc1, %acc1, %xSc;
    mul.wide.u32 %off, %row1, 4;
    mov.f32 %bv, 0f00000000; @%pb add.u64 %addr, %pBias, %off; @%pb ld.global.nc.f32 %bv, [%addr];
    add.f32 %acc1, %acc1, %bv;
    add.u64 %addr, %pOut, %off; st.global.f32 [%addr], %acc1;
`)
	}
	b.WriteString("LMQKVL_EXIT:\n    ret;\n}\n")
}

// EmitLabLMHeadW4ArgMax_L2 emits a Zero-X-SMEM L1/L2-direct persistent dp4a W4A8 LM-Head + ArgMax!
func EmitLabLMHeadW4ArgMax_L2(b *strings.Builder, targetSM int, cfg LabLMHeadW4Cfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w4,    .param .u64 p_wScale,
    .param .u64 p_x,     .param .u64 p_xScale,
    .param .u64 p_partOut,
    .param .u32 p_V,     .param .u32 p_K
)
.maxntid 32, %d, 1
%s{
    .shared .align 16 .f32 s_bv[16];
    .shared .align 16 .u32 s_bi[16];
    .reg .pred %%p<4>, %%pR1, %%pAct;
    .reg .b16 %%hs0, %%hs1;
    .reg .b32 %%w0, %%w1, %%w2, %%w3, %%q0, %%q1, %%q2, %%q3, %%a0, %%a1;
    .reg .b32 %%x0, %%x1, %%x2, %%x3, %%x4, %%x5, %%x6, %%x7;
    .reg .s32 %%dp0, %%dp1, %%dtmp, %%xsVal;
    .reg .u32 %%lane, %%wid, %%cta, %%nCTAs, %%gw, %%nWarps, %%V, %%K, %%kHalf, %%nGrp;
    .reg .u32 %%gInP, %%kSub, %%row, %%row1, %%rowStep, %%gBase, %%grp, %%i, %%bestI, %%oI, %%u0;
    .reg .u64 %%pw, %%pwSc, %%px, %%pxSc, %%pOut, %%wPtr0, %%wPtr1, %%scPtr0, %%scPtr1, %%off, %%addr, %%tmp64;
    .reg .f32 %%acc0, %%acc1, %%gs0, %%gs1, %%f0, %%bestV, %%oV, %%tmp;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pOut, [p_partOut];
    ld.param.u32 %%V, [p_V]; ld.param.u32 %%K, [p_K];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    mov.u32 %%cta, %%ctaid.x; mov.u32 %%nCTAs, %%nctaid.x;
    mul.lo.u32 %%gw, %%cta, %d; add.u32 %%gw, %%gw, %%wid;
    mul.lo.u32 %%nWarps, %%nCTAs, %d;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 2; and.b32 %%kSub, %%lane, 3;
    mov.f32 %%bestV, 0fFF7FFFFF; mov.u32 %%bestI, 0;
`, cfg.Name, cfg.NWarps, minDir, cfg.NWarps, cfg.NWarps)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    shl.b32 %row, %gw, 1; shl.b32 %rowStep, %nWarps, 1;\n")
	} else {
		b.WriteString("    mov.u32 %row, %gw; mov.u32 %rowStep, %nWarps;\n")
	}
	b.WriteString("LLML_ROW:\n    setp.ge.u32 %p0, %row, %V; @%p0 bra LLML_RED;\n    mov.f32 %acc0, 0f00000000;\n")
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    add.u32 %row1, %row, 1; setp.lt.u32 %pR1, %row1, %V; mov.f32 %acc1, 0f00000000;\n")
	}
	b.WriteString("    mov.u32 %gBase, 0;\nLLML_K:\n    add.u32 %grp, %gBase, %gInP; setp.lt.u32 %pAct, %grp, %nGrp; mov.s32 %dp0, 0;\n")
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    mov.s32 %dp1, 0;\n")
	}
	b.WriteString(`    @!%pAct bra LLML_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %i, %kSub, 5; add.u32 %u0, %u0, %i;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %px, %off;
    ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    ld.global.nc.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];
    shl.b32 %u0, %grp, 6; shl.b32 %i, %kSub, 4; add.u32 %u0, %u0, %i; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %row, %kHalf; add.u64 %wPtr0, %pw, %off; add.u64 %wPtr0, %wPtr0, %tmp64;
`)
	fmt.Fprintf(b, "    %s {%%w0, %%w1, %%w2, %%w3}, [%%wPtr0];\n", ldW4)
	b.WriteString("    mad.lo.u32 %u0, %row, %nGrp, %grp; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr0, %pwSc, %off; ld.global.nc.b16 %hs0, [%scPtr0];\n")
	if cfg.NRowsPerWarp == 2 {
		fmt.Fprintf(b, `    @%%pR1 mul.wide.u32 %%off, %%row1, %%kHalf; @%%pR1 add.u64 %%wPtr1, %%pw, %%off; @%%pR1 add.u64 %%wPtr1, %%wPtr1, %%tmp64;
    @%%pR1 %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1];
    @%%pR1 mad.lo.u32 %%u0, %%row1, %%nGrp, %%grp; @%%pR1 mul.wide.u32 %%off, %%u0, 2; @%%pR1 add.u64 %%scPtr1, %%pwSc, %%off; @%%pR1 ld.global.nc.b16 %%hs1, [%%scPtr1];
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
	b.WriteString(`LLML_SHFL:
    shfl.sync.bfly.b32 %dtmp, %dp0, 2, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp0, 1, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %dtmp, %dp1, 2, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp1, 1, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
`)
	}
	b.WriteString("    setp.eq.and.u32 %p1, %kSub, 0, %pAct;\n    @!%p1 bra LLML_NK;\n")
	if cfg.Unsigned {
		b.WriteString("    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %xsVal, [%addr + 4096];\n    sub.s32 %dp0, %dp0, %xsVal;\n")
		if cfg.NRowsPerWarp == 2 {
			b.WriteString("    sub.s32 %dp1, %dp1, %xsVal;\n")
		}
	}
	b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.rn.f32.s32 %f0, %dp0; fma.rn.f32 %acc0, %f0, %gs0, %acc0;\n")
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    @%pR1 cvt.f32.f16 %gs1, %hs1; @%pR1 cvt.rn.f32.s32 %f0, %dp1; @%pR1 fma.rn.f32 %acc1, %f0, %gs1, %acc1;\n")
	}
	b.WriteString(`LLML_NK:
    add.u32 %gBase, %gBase, 8;
    setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra LLML_K;
    shfl.sync.bfly.b32 %tmp, %acc0, 16, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0,  8, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0,  4, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    setp.gt.f32 %p0, %acc0, %bestV; @%p0 mov.f32 %bestV, %acc0; @%p0 mov.u32 %bestI, %row;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %tmp, %acc1, 16, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc1,  8, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc1,  4, 31, 0xffffffff; add.f32 %acc1, %acc1, %tmp;
    setp.gt.and.f32 %p0, %acc1, %bestV, %pR1; @%p0 mov.f32 %bestV, %acc1; @%p0 mov.u32 %bestI, %row1;
`)
	}
	fmt.Fprintf(b, `    add.u32 %%row, %%row, %%rowStep; bra LLML_ROW;
LLML_RED:
    setp.eq.u32 %%p0, %%lane, 0;
    mov.u64 %%addr, s_bv; @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%addr, %%addr, %%off; @%%p0 st.shared.f32 [%%addr], %%bestV;
    mov.u64 %%addr, s_bi; @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%addr, %%addr, %%off; @%%p0 st.shared.u32 [%%addr], %%bestI;
    bar.sync 0;
    setp.ne.u32 %%p0, %%wid, 0; @%%p0 bra LLML_EXIT;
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
    setp.eq.u32 %%p0, %%lane, 0; @!%%p0 bra LLML_EXIT;
    mul.wide.u32 %%off, %%cta, 8; add.u64 %%addr, %%pOut, %%off;
    st.global.f32 [%%addr], %%bestV; st.global.u32 [%%addr + 4], %%bestI;
LLML_EXIT:
    ret;
}
`, cfg.NWarps)
}

// ============================================================================
// Family Q: pp512 Prefill attn_prefill_f16_tc Occupancy Sweep (.maxntid + .minnctapersm)
// ============================================================================

func EmitLabAttnPrefillF16TC(b *strings.Builder, targetSM int, name string, minCTA int) {
	var tmp strings.Builder
	emitAttnPrefillF16TC(&tmp, targetSM)
	s := tmp.String()
	s = strings.Replace(s, ".visible .entry attn_prefill_f16_tc(", ".visible .entry "+name+"(", 1)
	dir := "\n.maxntid 128, 1, 1\n"
	if minCTA > 0 {
		dir = fmt.Sprintf("\n.maxntid 128, 1, 1\n.minnctapersm %d\n", minCTA)
	}
	s = strings.Replace(s, "\n) {\n", "\n)"+dir+"{\n", 1)
	b.WriteString(s)
}
