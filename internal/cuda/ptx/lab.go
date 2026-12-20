package ptx

import (
	"fmt"
	"strings"
)

// BuildStandaloneKernel wraps a single experimental kernel emitter into a complete,
// self-contained PTX module for targetSM (75, 80, 89) so the CUDA Kernel Lab can
// JIT-compile, spill-check, parity-test, and benchmark dozens of candidate kernels
// in complete isolation without bloating the production BuildModule() bundle.
func BuildStandaloneKernel(targetSM int, emitFn func(*strings.Builder, int)) string {
	sm := 75
	ptxVer := "7.8"
	if targetSM >= 89 {
		sm = 89
		ptxVer = "8.1"
	} else if targetSM >= 80 {
		sm = 80
		ptxVer = "7.8"
	}
	var b strings.Builder
	b.Grow(32 * 1024)
	fmt.Fprintf(&b, ".version %s\n.target sm_%d\n.address_size 64\n\n", ptxVer, sm)
	emitFn(&b, sm)
	return b.String()
}

// ============================================================================
// Family A: Parameterized Register-Direct W4A8 GEMM Generator (B=1..16)
// Sweeps TileM (16, 32), TileN (8, 16), KSlices (2, 4, 8), UnsignedNibble (true/false),
// and .minnctapersm occupancy hints with zero production boilerplate!
// ============================================================================

type LabW4RegCfg struct {
	Name           string
	TileM          int  // 8 (native m8n8k16), 16, or 32
	TileN          int  // 8 (B=1..8) or 16 (B=9..16)
	KSlices        int  // 2, 4, or 8 warps splitting K per CTA
	UnsignedNibble bool // true = exact xSum8 (dXScale+4096), false = inline add+xor
	PrefetchW      bool // software-pipelined next-K-group W4 prefetch (TileN=8, TileM=16)
	MinCTA         int  // 0 (none) or 2, 4 (.minnctapersm hint)
}

func emitW4UnpackExpr(b *strings.Builder, dst, src string, hi, unsigned bool) {
	if hi {
		if unsigned {
			fmt.Fprintf(b, "    shr.b32 %s, %s, 4; and.b32 %s, %s, 0x0f0f0f0f;\n", dst, src, dst, dst)
		} else {
			fmt.Fprintf(b, "    shr.b32 %s, %s, 4; and.b32 %s, %s, 0x0f0f0f0f; add.s32 %s, %s, 0x78787878; xor.b32 %s, %s, 0x80808080;\n", dst, src, dst, dst, dst, dst, dst, dst)
		}
	} else {
		if unsigned {
			fmt.Fprintf(b, "    and.b32 %s, %s, 0x0f0f0f0f;\n", dst, src)
		} else {
			fmt.Fprintf(b, "    and.b32 %s, %s, 0x0f0f0f0f; add.s32 %s, %s, 0x78787878; xor.b32 %s, %s, 0x80808080;\n", dst, src, dst, dst, dst, dst)
		}
	}
}

// EmitLabW4RegGEMM emits a standalone parameterized W4A8 Register-Direct GEMM kernel
// with the exact 10-param signature of gemm_w4a8_reg_16x8 (mode: 0=f32, 1=f32+res, 3=f16).
// Grid: (1, ceil(M/TileM), 1), Block: (KSlices*32, 1, 1).
func EmitLabW4RegGEMM(b *strings.Builder, targetSM int, cfg LabW4RegCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.KSlices * 32
	nM := cfg.TileM / 8     // 1 (TileM=8), 2 (TileM=16), or 4 (TileM=32)
	nN := cfg.TileN / 8     // 1 (TileN=8) or 2 (TileN=16)
	nAcc := nM * nN * 2     // floats per lane: 2 (8x8), 4 (16x8 or 8x16), 8 (32x8 or 16x16)
	sredElems := threads * nAcc
	wStep := cfg.KSlices * 64
	xStep := cfg.KSlices * 128
	scStep := cfg.KSlices * 2
	mShift := 4
	if cfg.TileM == 8 {
		mShift = 3
	} else if cfg.TileM == 32 {
		mShift = 5
	}
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w4,
    .param .u64 p_x,
    .param .u64 p_wScale,
    .param .u64 p_xScale,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_mode
)
.maxntid %d, 1, 1
%s{
    .shared .align 16 .f32 s_red[%d];
    .reg .pred %%pg, %%pb, %%pr, %%pF16, %%pNext;
    .reg .b16 %%h0, %%hs<4>, %%nhs<2>;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%np<4>, %%nq<4>, %%x<8>, %%y<4>;
    .reg .s32 %%c<%d>, %%s<4>;
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%rowBase, %%myRow<4>, %%ldRow<4>, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%mode, %%nGrp, %%grp, %%grpNext, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%sBase, %%off, %%addr, %%tmp64;
    .reg .u64 %%wPtr<4>, %%xPtr0, %%xPtr1, %%scPtr<4>;
    .reg .f32 %%facc<%d>, %%r<4>, %%gs<4>, %%xs<4>, %%f0, %%rv, %%bv<4>;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale]; ld.param.u64 %%pxSc, [p_xScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, %d;

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%g, %%lane, 2;
    and.b32 %%t, %%lane, 3;

    sub.u32 %%u1, %%M, 1;
`, cfg.Name, threads, minDir, sredElems, nAcc, nAcc, mShift)
	for m := 0; m < nM; m++ {
		if m == 0 {
			fmt.Fprintf(b, "    add.u32 %%myRow0, %%rowBase, %%g; min.u32 %%ldRow0, %%myRow0, %%u1;\n")
		} else {
			fmt.Fprintf(b, "    add.u32 %%myRow%d, %%myRow0, %d; min.u32 %%ldRow%d, %%myRow%d, %%u1;\n", m, m*8, m, m)
		}
	}
	b.WriteString(`    sub.u32 %u1, %B, 1;
    min.u32 %ldTok0, %g, %u1;
`)
	if nN == 2 {
		b.WriteString("    add.u32 %u0, %g, 8; min.u32 %ldTok1, %u0, %u1;\n")
	}
	b.WriteString("    shl.b32 %tt0, %t, 1;\n")
	for i := 0; i < nAcc; i++ {
		fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
	}
	fmt.Fprintf(b, `
    shr.u32 %%nGrp, %%K, 7;
    mov.u32 %%grp, %%wid;
    setp.ge.u32 %%pg, %%grp, %%nGrp; @%%pg bra LABR_RED;

    shr.u32 %%u1, %%K, 1;
    shl.b32 %%u0, %%wid, 6; shl.b32 %%u2, %%t, 4; add.u32 %%u0, %%u0, %%u2; cvt.u64.u32 %%tmp64, %%u0;
`)
	for m := 0; m < nM; m++ {
		fmt.Fprintf(b, "    mul.wide.u32 %%off, %%ldRow%d, %%u1; add.u64 %%wPtr%d, %%pw, %%off; add.u64 %%wPtr%d, %%wPtr%d, %%tmp64;\n", m, m, m, m)
	}
	b.WriteString(`    shl.b32 %u0, %wid, 7; shl.b32 %u2, %t, 5; add.u32 %u0, %u0, %u2; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldTok0, %K; add.u64 %xPtr0, %px, %off; add.u64 %xPtr0, %xPtr0, %tmp64;
`)
	if nN == 2 {
		b.WriteString("    mul.wide.u32 %off, %ldTok1, %K; add.u64 %xPtr1, %px, %off; add.u64 %xPtr1, %xPtr1, %tmp64;\n")
	}
	for m := 0; m < nM; m++ {
		fmt.Fprintf(b, "    mad.lo.u32 %%u0, %%ldRow%d, %%nGrp, %%wid; mul.wide.u32 %%off, %%u0, 2; add.u64 %%scPtr%d, %%pwSc, %%off;\n", m, m)
	}

	b.WriteString("\nLABR_LOOP:\n")
	for i := 0; i < nAcc; i++ {
		fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
	}

	if nN == 1 && nM == 1 {
		// TileM = 8, TileN = 8: native m8n8k16 with half the registers & 2x CTAs!
		fmt.Fprintf(b, `    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%x4, %%x5, %%x6, %%x7}, [%%xPtr0 + 16];
    add.u64 %%xPtr0, %%xPtr0, %d;
    %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0]; add.u64 %%wPtr0, %%wPtr0, %d;
    ld.global.nc.b16 %%hs0, [%%scPtr0]; add.u64 %%scPtr0, %%scPtr0, %d;
`, xStep, ldW4, wStep, scStep)
		for i := 0; i < 4; i++ {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, cfg.UnsignedNibble)
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", i), true, cfg.UnsignedNibble)
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};\n", i*2+1)
		}
		if cfg.UnsignedNibble {
			b.WriteString(`    sub.u32 %u1, %B, 1;
    min.u32 %u0, %tt0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s0, [%addr + 4096];
    add.u32 %u0, %tt0, 1; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s1, [%addr + 4096];
    sub.s32 %c0, %c0, %s0; sub.s32 %c1, %c1, %s1;
`)
		}
		b.WriteString(`    cvt.f32.f16 %gs0, %hs0;
    cvt.rn.f32.s32 %f0, %c0; fma.rn.f32 %facc0, %f0, %gs0, %facc0;
    cvt.rn.f32.s32 %f0, %c1; fma.rn.f32 %facc1, %f0, %gs0, %facc1;
`)
	} else if nN == 1 && nM == 2 && cfg.PrefetchW {
		// Software-pipelined 2-stage W4 prefetch loop for TileM=16, TileN=8!
		// Prologue loads group 0 into %p0..3, %q0..3, %hs0, %hs1 BEFORE the loop.
		// Replace the just-emitted LABR_LOOP label by emitting prologue before a new LABR_PFLOOP!
		fmt.Fprintf(b, `    %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0]; add.u64 %%wPtr0, %%wPtr0, %d;
    %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1]; add.u64 %%wPtr1, %%wPtr1, %d;
    ld.global.nc.b16 %%hs0, [%%scPtr0]; add.u64 %%scPtr0, %%scPtr0, %d;
    ld.global.nc.b16 %%hs1, [%%scPtr1]; add.u64 %%scPtr1, %%scPtr1, %d;
LABR_PFL:
    mov.s32 %%c0, 0; mov.s32 %%c1, 0; mov.s32 %%c2, 0; mov.s32 %%c3, 0;
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%x4, %%x5, %%x6, %%x7}, [%%xPtr0 + 16];
    add.u64 %%xPtr0, %%xPtr0, %d;
    add.u32 %%grpNext, %%grp, %d;
    setp.lt.u32 %%pNext, %%grpNext, %%nGrp;
    @%%pNext %s {%%np0, %%np1, %%np2, %%np3}, [%%wPtr0]; @%%pNext add.u64 %%wPtr0, %%wPtr0, %d;
    @%%pNext %s {%%nq0, %%nq1, %%nq2, %%nq3}, [%%wPtr1]; @%%pNext add.u64 %%wPtr1, %%wPtr1, %d;
    @%%pNext ld.global.nc.b16 %%nhs0, [%%scPtr0]; @%%pNext add.u64 %%scPtr0, %%scPtr0, %d;
    @%%pNext ld.global.nc.b16 %%nhs1, [%%scPtr1]; @%%pNext add.u64 %%scPtr1, %%scPtr1, %d;
`, ldW4, wStep, ldW4, wStep, scStep, scStep, xStep, cfg.KSlices, ldW4, wStep, ldW4, wStep, scStep, scStep)
		if sm80 {
			for i := 0; i < 4; i++ {
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, cfg.UnsignedNibble)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), false, cfg.UnsignedNibble)
				emitW4UnpackExpr(b, "%a2", fmt.Sprintf("%%p%d", i), true, cfg.UnsignedNibble)
				emitW4UnpackExpr(b, "%a3", fmt.Sprintf("%%q%d", i), true, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c0, %%c1, %%c2, %%c3}, {%%a0, %%a1, %%a2, %%a3}, {%%x%d, %%x%d}, {%%c0, %%c1, %%c2, %%c3};\n", i*2, i*2+1)
			}
		} else {
			for i := 0; i < 4; i++ {
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};\n", i*2)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", i), true, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};\n", i*2+1)
			}
			for i := 0; i < 4; i++ {
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a0}, {%%x%d}, {%%c2, %%c3};\n", i*2)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, cfg.UnsignedNibble)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a1}, {%%x%d}, {%%c2, %%c3};\n", i*2+1)
			}
		}
		if cfg.UnsignedNibble {
			b.WriteString(`    sub.u32 %u1, %B, 1;
    min.u32 %u0, %tt0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s0, [%addr + 4096];
    add.u32 %u0, %tt0, 1; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s1, [%addr + 4096];
    sub.s32 %c0, %c0, %s0; sub.s32 %c1, %c1, %s1; sub.s32 %c2, %c2, %s0; sub.s32 %c3, %c3, %s1;
`)
		}
		b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %c0; fma.rn.f32 %facc0, %f0, %gs0, %facc0;
    cvt.rn.f32.s32 %f0, %c1; fma.rn.f32 %facc1, %f0, %gs0, %facc1;
    cvt.rn.f32.s32 %f0, %c2; fma.rn.f32 %facc2, %f0, %gs1, %facc2;
    cvt.rn.f32.s32 %f0, %c3; fma.rn.f32 %facc3, %f0, %gs1, %facc3;
    mov.b32 %p0, %np0; mov.b32 %p1, %np1; mov.b32 %p2, %np2; mov.b32 %p3, %np3;
    mov.b32 %q0, %nq0; mov.b32 %q1, %nq1; mov.b32 %q2, %nq2; mov.b32 %q3, %nq3;
    mov.b16 %hs0, %nhs0; mov.b16 %hs1, %nhs1;
    mov.u32 %grp, %grpNext;
    @%pNext bra LABR_PFL;
    bra LABR_RED;
`)
	} else if nN == 1 {
		// TileN = 8: load all 32 bytes of X into %x0..%x7 ONCE and reuse across all nM rows!
		fmt.Fprintf(b, `    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%x4, %%x5, %%x6, %%x7}, [%%xPtr0 + 16];
    add.u64 %%xPtr0, %%xPtr0, %d;
`, xStep)
		for mPair := 0; mPair < nM/2; mPair++ {
			m0, m1 := mPair*2, mPair*2+1
			cBase := mPair * 4
			fmt.Fprintf(b, `    %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr%d]; add.u64 %%wPtr%d, %%wPtr%d, %d;
    %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr%d]; add.u64 %%wPtr%d, %%wPtr%d, %d;
    ld.global.nc.b16 %%hs%d, [%%scPtr%d]; add.u64 %%scPtr%d, %%scPtr%d, %d;
    ld.global.nc.b16 %%hs%d, [%%scPtr%d]; add.u64 %%scPtr%d, %%scPtr%d, %d;
`, ldW4, m0, m0, m0, wStep, ldW4, m1, m1, m1, wStep, m0, m0, m0, m0, scStep, m1, m1, m1, m1, scStep)
			if sm80 {
				for i := 0; i < 4; i++ {
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, cfg.UnsignedNibble)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), false, cfg.UnsignedNibble)
					emitW4UnpackExpr(b, "%a2", fmt.Sprintf("%%p%d", i), true, cfg.UnsignedNibble)
					emitW4UnpackExpr(b, "%a3", fmt.Sprintf("%%q%d", i), true, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a0, %%a1, %%a2, %%a3}, {%%x%d, %%x%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
						cBase, cBase+1, cBase+2, cBase+3, i*2, i*2+1, cBase, cBase+1, cBase+2, cBase+3)
				}
			} else {
				for i := 0; i < 4; i++ {
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a0}, {%%x%d}, {%%c%d, %%c%d};\n", cBase, cBase+1, i*2, cBase, cBase+1)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", i), true, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a1}, {%%x%d}, {%%c%d, %%c%d};\n", cBase, cBase+1, i*2+1, cBase, cBase+1)
				}
				for i := 0; i < 4; i++ {
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a0}, {%%x%d}, {%%c%d, %%c%d};\n", cBase+2, cBase+3, i*2, cBase+2, cBase+3)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c%d, %%c%d}, {%%a1}, {%%x%d}, {%%c%d, %%c%d};\n", cBase+2, cBase+3, i*2+1, cBase+2, cBase+3)
				}
			}
		}
		if cfg.UnsignedNibble {
			b.WriteString(`    sub.u32 %u1, %B, 1;
    min.u32 %u0, %tt0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s0, [%addr + 4096];
    add.u32 %u0, %tt0, 1; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s1, [%addr + 4096];
`)
			for m := 0; m < nM; m++ {
				fmt.Fprintf(b, "    sub.s32 %%c%d, %%c%d, %%s0; sub.s32 %%c%d, %%c%d, %%s1;\n", m*2, m*2, m*2+1, m*2+1)
			}
		}
		for m := 0; m < nM; m++ {
			fmt.Fprintf(b, "    cvt.f32.f16 %%gs%d, %%hs%d;\n", m, m)
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs%d, %%facc%d;\n", m*2, m*2, m, m*2)
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs%d, %%facc%d;\n", m*2+1, m*2+1, m, m*2+1)
		}
	} else {
		// TileN = 16 (nM=2 -> 16x16): half-0 X then half-1 X!
		fmt.Fprintf(b, `    %s {%%p0, %%p1, %%p2, %%p3}, [%%wPtr0]; add.u64 %%wPtr0, %%wPtr0, %d;
    %s {%%q0, %%q1, %%q2, %%q3}, [%%wPtr1]; add.u64 %%wPtr1, %%wPtr1, %d;
    ld.global.nc.b16 %%hs0, [%%scPtr0]; add.u64 %%scPtr0, %%scPtr0, %d;
    ld.global.nc.b16 %%hs1, [%%scPtr1]; add.u64 %%scPtr1, %%scPtr1, %d;
    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1];
`, ldW4, wStep, ldW4, wStep, scStep, scStep)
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
		b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %c0; fma.rn.f32 %facc0, %f0, %gs0, %facc0;
    cvt.rn.f32.s32 %f0, %c1; fma.rn.f32 %facc1, %f0, %gs0, %facc1;
    cvt.rn.f32.s32 %f0, %c2; fma.rn.f32 %facc2, %f0, %gs0, %facc2;
    cvt.rn.f32.s32 %f0, %c3; fma.rn.f32 %facc3, %f0, %gs0, %facc3;
    cvt.rn.f32.s32 %f0, %c4; fma.rn.f32 %facc4, %f0, %gs1, %facc4;
    cvt.rn.f32.s32 %f0, %c5; fma.rn.f32 %facc5, %f0, %gs1, %facc5;
    cvt.rn.f32.s32 %f0, %c6; fma.rn.f32 %facc6, %f0, %gs1, %facc6;
    cvt.rn.f32.s32 %f0, %c7; fma.rn.f32 %facc7, %f0, %gs1, %facc7;
`)
	}

	if !(nN == 1 && nM == 2 && cfg.PrefetchW) {
		fmt.Fprintf(b, `    add.u32 %%grp, %%grp, %d;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    @%%pg bra LABR_LOOP;
`, cfg.KSlices)
	}
	fmt.Fprintf(b, `
LABR_RED:
    mov.u64 %%sBase, s_red;
    mul.wide.u32 %%off, %%tidx, %d; add.u64 %%addr, %%sBase, %%off;
`, nAcc*4)
	if nAcc == 2 {
		b.WriteString("    st.shared.v2.f32 [%addr], {%facc0, %facc1};\n")
	} else {
		for v := 0; v < nAcc; v += 4 {
			fmt.Fprintf(b, "    st.shared.v4.f32 [%%addr + %d], {%%facc%d, %%facc%d, %%facc%d, %%facc%d};\n", v*4, v, v+1, v+2, v+3)
		}
	}
	b.WriteString(`    bar.sync 0;
    setp.ne.u32 %pg, %wid, 0; @%pg bra LABR_EXIT;
`)
	fmt.Fprintf(b, "    mul.wide.u32 %%off, %%lane, %d; add.u64 %%addr, %%sBase, %%off;\n", nAcc*4)
	warpStride := 32 * nAcc * 4
	for w := 1; w < cfg.KSlices; w++ {
		if nAcc == 2 {
			fmt.Fprintf(b, "    ld.shared.v2.f32 {%%r0, %%r1}, [%%addr + %d];\n", w*warpStride)
			b.WriteString("    add.f32 %facc0, %facc0, %r0; add.f32 %facc1, %facc1, %r1;\n")
		} else {
			for v := 0; v < nAcc; v += 4 {
				fmt.Fprintf(b, "    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];\n", w*warpStride+v*4)
				fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%r0; add.f32 %%facc%d, %%facc%d, %%r1;\n", v, v, v+1, v+1)
				fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%r2; add.f32 %%facc%d, %%facc%d, %%r3;\n", v+2, v+2, v+3, v+3)
			}
		}
	}

	// Scale by per-token xScale and apply bias / residual / mode=3 FP16 epilogue
	nToks := nN * 2
	for k := 0; k < nToks; k++ {
		offT := (k/2)*8 + (k % 2)
		fmt.Fprintf(b, "    add.u32 %%u0, %%tt0, %d; setp.lt.u32 %%pg, %%u0, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%u0, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", offT, k, k)
	}
	for m := 0; m < nM; m++ {
		for k := 0; k < nToks; k++ {
			idx := m*nToks + k
			fmt.Fprintf(b, "    mul.f32 %%facc%d, %%facc%d, %%xs%d;\n", idx, idx, k)
		}
	}
	b.WriteString(`    ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias]; ld.param.u32 %mode, [p_mode];
    setp.eq.u32 %pF16, %mode, 3;
    setp.eq.u32 %pr, %mode, 1;
    setp.ne.u64 %pb, %pbias, 0;
`)
	for m := 0; m < nM; m++ {
		fmt.Fprintf(b, "    mov.f32 %%bv%d, 0f00000000; setp.lt.and.u32 %%pg, %%myRow%d, %%M, %%pb; @%%pg mul.wide.u32 %%off, %%myRow%d, 4; @%%pg add.u64 %%addr, %%pbias, %%off; @%%pg ld.global.nc.f32 %%bv%d, [%%addr];\n", m, m, m, m)
	}
	for m := 0; m < nM; m++ {
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %%myRow%d, %%M; @%%pg bra LABR_M%d_END;\n", m, m)
		for k := 0; k < nToks; k++ {
			idx := m*nToks + k
			offT := (k/2)*8 + (k % 2)
			fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra LABR_E_%d_%d;
    @%%pF16 bra LABR_H_%d_%d;
    add.f32 %%f0, %%facc%d, %%bv%d;
    mad.lo.u32 %%u0, %%u1, %%M, %%myRow%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%rv, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%rv;
    st.global.f32 [%%addr], %%f0;
    bra LABR_E_%d_%d;
LABR_H_%d_%d:
    cvt.rn.f16.f32 %%h0, %%facc%d;
    mad.lo.u32 %%u0, %%u1, %%M, %%myRow%d; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
LABR_E_%d_%d:
`, offT, m, k, m, k, idx, m, m, m, k, m, k, idx, m, m, k)
		}
		fmt.Fprintf(b, "LABR_M%d_END:\n", m)
	}
	b.WriteString("LABR_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// Family B: Fused Dual-GEMM Gate(W1) + Up(W3) + In-Register SwiGLU -> FP16 dHB
// Reads X ONCE per 16 rows (half X loads), computes SiLU(gate)*up in registers,
// eliminates dHB2 entirely, and pairs with single-input had32_quant_f16_to_i8!
// ============================================================================

type LabDualGateUpCfg struct {
	Name           string
	TileN          int  // 8 (B=1..8) or 16 (B=9..16)
	KSlices        int  // 2, 4, or 8
	UnsignedNibble bool
	MinCTA         int
}

// EmitLabDualGateUpSwiGLU emits a fused W1+W3+SwiGLU Dual-GEMM kernel writing FP16 SwiGLU directly to p_out!
// Signature: (w1, w3, s1, s3, x, xScale, outF16, M, K, B)
// Grid: (1, ceil(M/16), 1), Block: (KSlices*32, 1, 1).
func EmitLabDualGateUpSwiGLU(b *strings.Builder, targetSM int, cfg LabDualGateUpCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.KSlices * 32
	nN := cfg.TileN / 8
	nAccHalf := 2 * nN * 2 // 4 (TileN=8) or 8 (TileN=16) per matrix (W1 + W3 = 2*nAccHalf!)
	sredElems := threads * 2 * nAccHalf
	wStep := cfg.KSlices * 64
	xStep := cfg.KSlices * 128
	scStep := cfg.KSlices * 2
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
    .shared .align 16 .f32 s_red[%d];
    .reg .pred %%pg;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<8>, %%y<4>;
    .reg .s32 %%c<%d>, %%s<4>;
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%rowBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pout, %%sBase, %%off, %%addr, %%tmp64;
    .reg .u64 %%w1Ptr0, %%w1Ptr1, %%w3Ptr0, %%w3Ptr1, %%s1Ptr0, %%s1Ptr1, %%s3Ptr0, %%s3Ptr1, %%xPtr0, %%xPtr1;
    .reg .f32 %%gacc<%d>, %%uacc<%d>, %%r<4>, %%gs0, %%gs1, %%xs<4>, %%f0, %%e, %%sig;

    ld.param.u64 %%pw1, [p_w1]; ld.param.u64 %%pw3, [p_w3];
    ld.param.u64 %%ps1, [p_s1]; ld.param.u64 %%ps3, [p_s3];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pout, [p_out];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    shr.u32 %%g, %%lane, 2; and.b32 %%t, %%lane, 3;
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, 4;
    add.u32 %%myRow0, %%rowBase, %%g; add.u32 %%myRow1, %%myRow0, 8;
    sub.u32 %%u1, %%M, 1;
    min.u32 %%ldRow0, %%myRow0, %%u1; min.u32 %%ldRow1, %%myRow1, %%u1;
    sub.u32 %%u1, %%B, 1;
    min.u32 %%ldTok0, %%g, %%u1;
`, cfg.Name, threads, minDir, sredElems, nAccHalf, nAccHalf, nAccHalf)
	if nN == 2 {
		b.WriteString("    add.u32 %u0, %g, 8; min.u32 %ldTok1, %u0, %u1;\n")
	}
	b.WriteString("    shl.b32 %tt0, %t, 1;\n")
	for i := 0; i < nAccHalf; i++ {
		fmt.Fprintf(b, "    mov.f32 %%gacc%d, 0f00000000; mov.f32 %%uacc%d, 0f00000000;\n", i, i)
	}
	b.WriteString(`
    shr.u32 %nGrp, %K, 7;
    mov.u32 %grp, %wid;
    setp.ge.u32 %pg, %grp, %nGrp; @%pg bra LABDG_RED;

    shr.u32 %u1, %K, 1;
    shl.b32 %u0, %wid, 6; shl.b32 %u2, %t, 4; add.u32 %u0, %u0, %u2; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow0, %u1; add.u64 %off, %off, %tmp64;
    add.u64 %w1Ptr0, %pw1, %off; add.u64 %w3Ptr0, %pw3, %off;
    mul.wide.u32 %off, %ldRow1, %u1; add.u64 %off, %off, %tmp64;
    add.u64 %w1Ptr1, %pw1, %off; add.u64 %w3Ptr1, %pw3, %off;

    shl.b32 %u0, %wid, 7; shl.b32 %u2, %t, 5; add.u32 %u0, %u0, %u2; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldTok0, %K; add.u64 %xPtr0, %px, %off; add.u64 %xPtr0, %xPtr0, %tmp64;
`)
	if nN == 2 {
		b.WriteString("    mul.wide.u32 %off, %ldTok1, %K; add.u64 %xPtr1, %px, %off; add.u64 %xPtr1, %xPtr1, %tmp64;\n")
	}
	b.WriteString(`    mad.lo.u32 %u0, %ldRow0, %nGrp, %wid; mul.wide.u32 %off, %u0, 2;
    add.u64 %s1Ptr0, %ps1, %off; add.u64 %s3Ptr0, %ps3, %off;
    mad.lo.u32 %u0, %ldRow1, %nGrp, %wid; mul.wide.u32 %off, %u0, 2;
    add.u64 %s1Ptr1, %ps1, %off; add.u64 %s3Ptr1, %ps3, %off;

LABDG_LOOP:
`)
	if cfg.UnsignedNibble {
		b.WriteString(`    sub.u32 %u1, %B, 1;
    min.u32 %u0, %tt0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s0, [%addr + 4096];
    add.u32 %u0, %tt0, 1; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s1, [%addr + 4096];
`)
		if nN == 2 {
			b.WriteString(`    add.u32 %u0, %tt0, 8; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s2, [%addr + 4096];
    add.u32 %u0, %tt0, 9; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %nGrp, %grp; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %s3, [%addr + 4096];
`)
		}
	}

	if nN == 1 {
		// Load X ONCE into %x0..%x7, run W1 -> %gacc, then W3 -> %uacc on the SAME %x0..%x7!
		fmt.Fprintf(b, `    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0];
    ld.global.nc.v4.b32 {%%x4, %%x5, %%x6, %%x7}, [%%xPtr0 + 16];
    add.u64 %%xPtr0, %%xPtr0, %d;
`, xStep)
		for pass := 0; pass < 2; pass++ {
			wTag := "1"
			accTag := "gacc"
			if pass == 1 {
				wTag = "3"
				accTag = "uacc"
			}
			fmt.Fprintf(b, `    mov.s32 %%c0, 0; mov.s32 %%c1, 0; mov.s32 %%c2, 0; mov.s32 %%c3, 0;
    %s {%%p0, %%p1, %%p2, %%p3}, [%%w%sPtr0]; add.u64 %%w%sPtr0, %%w%sPtr0, %d;
    %s {%%q0, %%q1, %%q2, %%q3}, [%%w%sPtr1]; add.u64 %%w%sPtr1, %%w%sPtr1, %d;
    ld.global.nc.b16 %%hs0, [%%s%sPtr0]; add.u64 %%s%sPtr0, %%s%sPtr0, %d;
    ld.global.nc.b16 %%hs1, [%%s%sPtr1]; add.u64 %%s%sPtr1, %%s%sPtr1, %d;
`, ldW4, wTag, wTag, wTag, wStep, ldW4, wTag, wTag, wTag, wStep, wTag, wTag, wTag, scStep, wTag, wTag, wTag, scStep)
			if sm80 {
				for i := 0; i < 4; i++ {
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, cfg.UnsignedNibble)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), false, cfg.UnsignedNibble)
					emitW4UnpackExpr(b, "%a2", fmt.Sprintf("%%p%d", i), true, cfg.UnsignedNibble)
					emitW4UnpackExpr(b, "%a3", fmt.Sprintf("%%q%d", i), true, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%%c0, %%c1, %%c2, %%c3}, {%%a0, %%a1, %%a2, %%a3}, {%%x%d, %%x%d}, {%%c0, %%c1, %%c2, %%c3};\n", i*2, i*2+1)
				}
			} else {
				for i := 0; i < 4; i++ {
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", i), false, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};\n", i*2)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", i), true, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};\n", i*2+1)
				}
				for i := 0; i < 4; i++ {
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a0}, {%%x%d}, {%%c2, %%c3};\n", i*2)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, cfg.UnsignedNibble)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a1}, {%%x%d}, {%%c2, %%c3};\n", i*2+1)
				}
			}
			if cfg.UnsignedNibble {
				b.WriteString("    sub.s32 %c0, %c0, %s0; sub.s32 %c1, %c1, %s1; sub.s32 %c2, %c2, %s0; sub.s32 %c3, %c3, %s1;\n")
			}
			fmt.Fprintf(b, `    cvt.f32.f16 %%gs0, %%hs0; cvt.f32.f16 %%gs1, %%hs1;
    cvt.rn.f32.s32 %%f0, %%c0; fma.rn.f32 %%%s0, %%f0, %%gs0, %%%s0;
    cvt.rn.f32.s32 %%f0, %%c1; fma.rn.f32 %%%s1, %%f0, %%gs0, %%%s1;
    cvt.rn.f32.s32 %%f0, %%c2; fma.rn.f32 %%%s2, %%f0, %%gs1, %%%s2;
    cvt.rn.f32.s32 %%f0, %%c3; fma.rn.f32 %%%s3, %%f0, %%gs1, %%%s3;
`, accTag, accTag, accTag, accTag, accTag, accTag, accTag, accTag)
		}
	} else {
		// TileN = 16: two X halves per group, reusing each loaded X half across BOTH W1 and W3!
		for pass := 0; pass < 2; pass++ {
			wTag := "1"
			accTag := "gacc"
			if pass == 1 {
				wTag = "3"
				accTag = "uacc"
			}
			for k := 0; k < 8; k++ {
				fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", k)
			}
			fmt.Fprintf(b, `    %s {%%p0, %%p1, %%p2, %%p3}, [%%w%sPtr0]; add.u64 %%w%sPtr0, %%w%sPtr0, %d;
    %s {%%q0, %%q1, %%q2, %%q3}, [%%w%sPtr1]; add.u64 %%w%sPtr1, %%w%sPtr1, %d;
    ld.global.nc.b16 %%hs0, [%%s%sPtr0]; add.u64 %%s%sPtr0, %%s%sPtr0, %d;
    ld.global.nc.b16 %%hs1, [%%s%sPtr1]; add.u64 %%s%sPtr1, %%s%sPtr1, %d;
`, ldW4, wTag, wTag, wTag, wStep, ldW4, wTag, wTag, wTag, wStep, wTag, wTag, wTag, scStep, wTag, wTag, wTag, scStep)
			for half := 0; half < 2; half++ {
				if half == 0 {
					b.WriteString(`    ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%xPtr0];
    ld.global.nc.v4.b32 {%y0, %y1, %y2, %y3}, [%xPtr1];
`)
				} else {
					b.WriteString(`    ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%xPtr0 + 16];
    ld.global.nc.v4.b32 {%y0, %y1, %y2, %y3}, [%xPtr1 + 16];
`)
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
				b.WriteString(`    sub.s32 %c0, %c0, %s0; sub.s32 %c4, %c4, %s0;
    sub.s32 %c1, %c1, %s1; sub.s32 %c5, %c5, %s1;
    sub.s32 %c2, %c2, %s2; sub.s32 %c6, %c6, %s2;
    sub.s32 %c3, %c3, %s3; sub.s32 %c7, %c7, %s3;
`)
			}
			fmt.Fprintf(b, "    cvt.f32.f16 %%gs0, %%hs0; cvt.f32.f16 %%gs1, %%hs1;\n")
			for k := 0; k < 4; k++ {
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%%s%d, %%f0, %%gs0, %%%s%d;\n", k, accTag, k, accTag, k)
			}
			for k := 4; k < 8; k++ {
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%%s%d, %%f0, %%gs1, %%%s%d;\n", k, accTag, k, accTag, k)
			}
		}
		fmt.Fprintf(b, "    add.u64 %%xPtr0, %%xPtr0, %d; add.u64 %%xPtr1, %%xPtr1, %d;\n", xStep, xStep)
	}

	fmt.Fprintf(b, `    add.u32 %%grp, %%grp, %d;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    @%%pg bra LABDG_LOOP;

LABDG_RED:
    mov.u64 %%sBase, s_red;
    mul.wide.u32 %%off, %%tidx, %d; add.u64 %%addr, %%sBase, %%off;
`, cfg.KSlices, 2*nAccHalf*4)
	for v := 0; v < nAccHalf; v += 4 {
		fmt.Fprintf(b, "    st.shared.v4.f32 [%%addr + %d], {%%gacc%d, %%gacc%d, %%gacc%d, %%gacc%d};\n", v*4, v, v+1, v+2, v+3)
		fmt.Fprintf(b, "    st.shared.v4.f32 [%%addr + %d], {%%uacc%d, %%uacc%d, %%uacc%d, %%uacc%d};\n", (nAccHalf+v)*4, v, v+1, v+2, v+3)
	}
	b.WriteString(`    bar.sync 0;
    setp.ne.u32 %pg, %wid, 0; @%pg bra LABDG_EXIT;
`)
	fmt.Fprintf(b, "    mul.wide.u32 %%off, %%lane, %d; add.u64 %%addr, %%sBase, %%off;\n", 2*nAccHalf*4)
	warpStride := 32 * 2 * nAccHalf * 4
	for w := 1; w < cfg.KSlices; w++ {
		for v := 0; v < nAccHalf; v += 4 {
			fmt.Fprintf(b, "    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];\n", w*warpStride+v*4)
			fmt.Fprintf(b, "    add.f32 %%gacc%d, %%gacc%d, %%r0; add.f32 %%gacc%d, %%gacc%d, %%r1; add.f32 %%gacc%d, %%gacc%d, %%r2; add.f32 %%gacc%d, %%gacc%d, %%r3;\n", v, v, v+1, v+1, v+2, v+2, v+3, v+3)
			fmt.Fprintf(b, "    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];\n", w*warpStride+(nAccHalf+v)*4)
			fmt.Fprintf(b, "    add.f32 %%uacc%d, %%uacc%d, %%r0; add.f32 %%uacc%d, %%uacc%d, %%r1; add.f32 %%uacc%d, %%uacc%d, %%r2; add.f32 %%uacc%d, %%uacc%d, %%r3;\n", v, v, v+1, v+1, v+2, v+2, v+3, v+3)
		}
	}

	nToks := nN * 2
	for k := 0; k < nToks; k++ {
		offT := (k/2)*8 + (k % 2)
		fmt.Fprintf(b, "    add.u32 %%u0, %%tt0, %d; setp.lt.u32 %%pg, %%u0, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%u0, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", offT, k, k)
	}
	// In-register SwiGLU: silu(gate * xs) * (up * xs) -> FP16 store to single p_out buffer!
	for m := 0; m < 2; m++ {
		rowReg := "%myRow0"
		if m == 1 {
			rowReg = "%myRow1"
		}
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra LABDG_M%d_END;\n", rowReg, m)
		for k := 0; k < nToks; k++ {
			idx := m*nToks + k
			offT := (k/2)*8 + (k % 2)
			fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra LABDG_E_%d_%d;
    mul.f32 %%f0, %%gacc%d, %%xs%d;
    mul.f32 %%e, %%uacc%d, %%xs%d;
    neg.f32 %%sig, %%f0; mul.f32 %%sig, %%sig, 0f3FB8AA3B; ex2.approx.f32 %%sig, %%sig; add.f32 %%sig, %%sig, 0f3F800000; rcp.approx.f32 %%sig, %%sig;
    mul.f32 %%f0, %%f0, %%sig; mul.f32 %%f0, %%f0, %%e;
    cvt.rn.f16.f32 %%h0, %%f0;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
LABDG_E_%d_%d:
`, offT, m, k, idx, k, idx, k, rowReg, m, k)
		}
		fmt.Fprintf(b, "LABDG_M%d_END:\n", m)
	}
	b.WriteString("LABDG_EXIT:\n    ret;\n}\n")
}

// EmitLabHad32QuantF16ToI8 emits a single-input FP16 -> H_32 -> INT8 (+ xSum8) quantizer
// paired with EmitLabDualGateUpSwiGLU (reads ONE FP16 buffer instead of two, ZERO ex2.approx!).
// Signature: (inF16, outI8, outScale, K) | Grid: (B, 1, 1), Block: (256, 1, 1).
func EmitLabHad32QuantF16ToI8(b *strings.Builder, _ int) {
	emitHad32QuantF16ToI8Named(b, "lab_had32_quant_f16_to_i8")
}

func emitHad32QuantF16ToI8Named(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_K
) {`, name)
	b.WriteString(`
    .shared .align 16 .b16 s_rot[12288];
    .shared .align 16 .f32 smem[8];
    .reg .pred %p<4>, %pAct;
    .reg .b16 %hr0, %hr1;
    .reg .b32 %q<4>, %pk0, %pk1, %pk2, %pk3, %g01, %g23, %g45, %g67, %u01, %u23, %u45, %u67, %ones;
    .reg .s32 %gsum, %gtmp;
    .reg .u32 %tidx, %wid, %lane, %bidx, %K, %K16, %K16A, %nChunk, %nGrp, %grp, %blk, %elem, %hb, %i;
    .reg .u64 %pin, %po, %psc, %pxSum, %off, %addr, %sbase, %saddr, %srot;
    .reg .f32 %mx, %tmp, %hAdd, %hSub, %av, %scale, %invS, %f0, %f1, %f2, %f3, %v<8>, %t<8>;

    ld.param.u64 %pin, [p_in]; ld.param.u64 %po, [p_out]; ld.param.u64 %psc, [p_scale]; ld.param.u32 %K, [p_K];
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31; mov.u32 %bidx, %ctaid.x;
    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %addr, %off, 1; add.u64 %pin, %pin, %addr;
    add.u64 %po, %po, %off;
    shr.u32 %nChunk, %K, 8;
    shr.u32 %K16, %K, 4;
    add.u32 %K16A, %K16, 31; and.b32 %K16A, %K16A, 0xffffffe0;
    shr.u32 %nGrp, %K, 7;
    add.u64 %pxSum, %psc, 4096;
    mov.b32 %ones, 0x01010101;
    mov.u64 %srot, s_rot;

    mov.f32 %mx, 0f00000000;
    mov.u32 %blk, %wid;
LHQ_P1:
    setp.ge.u32 %p0, %blk, %nChunk; @%p0 bra LHQ_P1_END;
    shl.b32 %elem, %blk, 8; shl.b32 %i, %lane, 3; add.u32 %elem, %elem, %i;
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
`)
	b.WriteString("    and.b32 %hb, %lane, 1; setp.ne.u32 %p3, %hb, 0;\n")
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
	gRegs := [4]string{"%g01", "%g23", "%g45", "%g67"}
	for p := 0; p < 4; p++ {
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%hr0, %%v%d; cvt.rn.f16.f32 %%hr1, %%v%d; mov.b32 %s, {%%hr0, %%hr1};\n", p*2, p*2+1, gRegs[p])
	}
	b.WriteString(`    add.u64 %addr, %srot, %off; st.shared.v4.b32 [%addr], {%g01, %g23, %g45, %g67};
    add.u32 %blk, %blk, 8; bra LHQ_P1;
LHQ_P1_END:
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %saddr, %sbase, %off; @%p0 st.shared.f32 [%saddr], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra LHQ_WAIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %saddr, %sbase, %off; @%p1 ld.shared.f32 %mx, [%saddr];
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra LHQ_WAIT;
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 div.rn.f32 %scale, %mx, 0f42FE0000;
    @%p2 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
LHQ_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
    mov.u32 %i, %tidx;
LHQ_WR:
    setp.ge.u32 %p0, %i, %K16A; @%p0 bra LHQ_DONE;
    setp.lt.u32 %pAct, %i, %K16;
    mov.s32 %gsum, 0;
    @!%pAct bra LHQ_GS;
    mul.wide.u32 %off, %i, 32; add.u64 %addr, %srot, %off;
    ld.shared.v4.b32 {%g01, %g23, %g45, %g67}, [%addr];
    ld.shared.v4.b32 {%u01, %u23, %u45, %u67}, [%addr + 16];
`)
	pkRegs := [4]string{"%pk0", "%pk1", "%pk2", "%pk3"}
	srcPairs := [4][2]string{{"%g01", "%g23"}, {"%g45", "%g67"}, {"%u01", "%u23"}, {"%u45", "%u67"}}
	for p := 0; p < 4; p++ {
		fmt.Fprintf(b, `    mov.b32 {%%hr0, %%hr1}, %s; cvt.f32.f16 %%f0, %%hr0; cvt.f32.f16 %%f1, %%hr1;
    mov.b32 {%%hr0, %%hr1}, %s; cvt.f32.f16 %%f2, %%hr0; cvt.f32.f16 %%f3, %%hr1;
`, srcPairs[p][0], srcPairs[p][1])
		emitPack4F32ToS8(b, "%f0", "%f1", "%f2", "%f3", "%invS", pkRegs[p])
	}
	b.WriteString(`    mul.wide.u32 %off, %i, 16; add.u64 %addr, %po, %off; st.global.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
    dp4a.s32.s32 %gsum, %pk0, %ones, 0;
    dp4a.s32.s32 %gsum, %pk1, %ones, %gsum;
    dp4a.s32.s32 %gsum, %pk2, %ones, %gsum;
    dp4a.s32.s32 %gsum, %pk3, %ones, %gsum;
LHQ_GS:
    shfl.sync.bfly.b32 %gtmp, %gsum, 4, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    shfl.sync.bfly.b32 %gtmp, %gsum, 2, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    shfl.sync.bfly.b32 %gtmp, %gsum, 1, 31, 0xffffffff; add.s32 %gsum, %gsum, %gtmp;
    and.b32 %hb, %lane, 7;
    setp.eq.and.u32 %p1, %hb, 0, %pAct;
    @%p1 shl.b32 %gsum, %gsum, 3;
    @%p1 shr.u32 %grp, %i, 3;
    @%p1 mad.lo.u32 %grp, %bidx, %nGrp, %grp;
    @%p1 mul.wide.u32 %off, %grp, 4;
    @%p1 add.u64 %addr, %pxSum, %off;
    @%p1 st.global.s32 [%addr], %gsum;
    add.u32 %i, %i, 256; bra LHQ_WR;
LHQ_DONE:
    ret;
}
`)
}

// ============================================================================
// Family C: Parameterized Multi-Seq GQA Attention Sweep (NWarps=2/4/8, Unroll2, MinCTA)
// ============================================================================

type LabAttnCfg struct {
	Name    string
	NWarps  int  // 2, 4, or 8
	Unroll2 bool // 2-token software-pipelined KV preload
	MinCTA  int  // 0 (none) or 2, 4
}

// EmitLabMultiSeqAttnF16 emits a standalone parameterized GQA Multi-Seq F16 attention kernel
// with the exact 16-param signature of attn_decode_multiseq_f16.
// Grid: (nKV * ceil(gqa/4), B, 1), Block: (32, NWarps, 1).
func EmitLabMultiSeqAttnF16(b *strings.Builder, targetSM int, cfg LabAttnCfg) {
	kvLd := mkLdPrefix(targetSM)
	sRedPerHead := cfg.NWarps * 528
	sRedTotal := 4 * sRedPerHead
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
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
.maxntid %d, 1, 1
%s{
    .shared .align 16 .b32 s_Q[256];
    .shared .align 16 .b8  s_red[%d];
    .reg .pred %%p<4>, %%pD, %%pG1, %%pG2, %%pG3, %%pGT0, %%pGT1, %%pGT2, %%pGT3, %%pNext, %%pLd;
    .reg .b16 %%hd0, %%hd1, %%hk, %%hv;
    .reg .b32 %%hq01, %%hq23, %%hk01, %%hk23, %%hp01, %%hp23, %%nk01, %%nk23, %%np01, %%np23;
    .reg .u32 %%lane, %%wid, %%ctaX, %%bIdx, %%streamIdx, %%groupK, %%sharedPfx, %%nHeads, %%nKV, %%hd, %%seqCap, %%kvDim, %%qDim;
    .reg .u32 %%seqLen, %%gqa, %%gTiles, %%kvh, %%gTile, %%qh0, %%gCnt, %%gIdx, %%baseSlot, %%slot, %%dIdx, %%t, %%tNext, %%i, %%u0, %%u1;
    .reg .u64 %%pdQ, %%pkc, %%pvc, %%pdAttn, %%pCtrl, %%pSeqLens, %%sQBase, %%sRedBase, %%sAddr, %%kvRowStride, %%hOff, %%kOff, %%off, %%addr;
    .reg .f32 %%attnScale, %%q0, %%q1, %%q2, %%q3, %%k0, %%k1, %%k2, %%k3, %%v0, %%v1, %%tmp;
    .reg .f32 %%m0, %%m1, %%m2, %%m3, %%l0, %%l1, %%l2, %%l3, %%dot0, %%dot1, %%dot2, %%dot3, %%mNew;
    .reg .f32 %%eO0, %%eN0, %%eN1, %%eN2, %%eN3;
    .reg .f32 %%o0_0, %%o0_1, %%o0_2, %%o0_3, %%o1_0, %%o1_1, %%o1_2, %%o1_3;
    .reg .f32 %%o2_0, %%o2_1, %%o2_2, %%o2_3, %%o3_0, %%o3_1, %%o3_2, %%o3_3;

    ld.param.u64 %%pdQ, [p_dQ]; ld.param.u64 %%pkc, [p_kCache]; ld.param.u64 %%pvc, [p_vCache];
    ld.param.u64 %%pdAttn, [p_dAttnOut]; ld.param.u64 %%pCtrl, [p_dCtrl]; ld.param.u64 %%pSeqLens, [p_seqLens];
    ld.param.u32 %%nHeads, [p_nHeads]; ld.param.u32 %%nKV, [p_nKV];
    ld.param.u32 %%hd, [p_hd]; ld.param.u32 %%seqCap, [p_seqCap]; ld.param.u32 %%groupK, [p_groupK];
    ld.param.u32 %%sharedPfx, [p_sharedPrefix]; ld.param.f32 %%attnScale, [p_attnScale];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    mov.u32 %%ctaX, %%ctaid.x; mov.u32 %%bIdx, %%ctaid.y;
    mov.u32 %%streamIdx, %%bIdx;
    setp.gt.u32 %%p0, %%groupK, 1; @%%p0 div.u32 %%streamIdx, %%bIdx, %%groupK;

    div.u32 %%gqa, %%nHeads, %%nKV;
    add.u32 %%u0, %%gqa, 3; shr.u32 %%gTiles, %%u0, 2;
    div.u32 %%kvh, %%ctaX, %%gTiles;
    rem.u32 %%gTile, %%ctaX, %%gTiles;
    shl.b32 %%u0, %%gTile, 2;
    mad.lo.u32 %%qh0, %%kvh, %%gqa, %%u0;
    sub.u32 %%u1, %%gqa, %%u0;
    min.u32 %%gCnt, %%u1, 4;
    setp.gt.u32 %%pG1, %%gCnt, 1; setp.gt.u32 %%pG2, %%gCnt, 2; setp.gt.u32 %%pG3, %%gCnt, 3;

    setp.ne.u64 %%p0, %%pSeqLens, 0;
    @!%%p0 ld.global.u32 %%seqLen, [%%pCtrl + 8];
    @%%p0 mul.wide.u32 %%off, %%bIdx, 4; @%%p0 add.u64 %%addr, %%pSeqLens, %%off; @%%p0 ld.global.u32 %%seqLen, [%%addr];
    min.u32 %%seqLen, %%seqLen, %%seqCap;

    mul.lo.u32 %%baseSlot, %%streamIdx, %%seqCap;
    mul.lo.u32 %%qDim, %%nHeads, %%hd;
    mul.lo.u32 %%kvDim, %%nKV, %%hd;
    mul.wide.u32 %%kvRowStride, %%kvDim, 2;
    shl.b32 %%dIdx, %%lane, 2;
    setp.lt.u32 %%pD, %%dIdx, %%hd;

    mov.u64 %%sQBase, s_Q;
    mov.u32 %%i, %%wid;
LABA_QL:
    setp.lt.and.u32 %%p0, %%i, %%gCnt, %%pD; @!%%p0 bra LABA_QSYNC;
    add.u32 %%u1, %%qh0, %%i;
    mad.lo.u32 %%u0, %%bIdx, %%qDim, 0; mad.lo.u32 %%u0, %%u1, %%hd, %%u0; add.u32 %%u0, %%u0, %%dIdx;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pdQ, %%off;
    ld.global.nc.v4.f32 {%%q0, %%q1, %%q2, %%q3}, [%%addr];
    cvt.rn.f16.f32 %%hd0, %%q0; cvt.rn.f16.f32 %%hd1, %%q1; mov.b32 %%hq01, {%%hd0, %%hd1};
    cvt.rn.f16.f32 %%hk,  %%q2; cvt.rn.f16.f32 %%hv,  %%q3; mov.b32 %%hq23, {%%hk,  %%hv};
    mul.wide.u32 %%off, %%i, 256; add.u64 %%addr, %%sQBase, %%off;
    mul.wide.u32 %%off, %%lane, 8; add.u64 %%addr, %%addr, %%off;
    st.shared.v2.b32 [%%addr], {%%hq01, %%hq23};
    add.u32 %%i, %%i, %d; bra LABA_QL;
LABA_QSYNC:
    bar.sync 0;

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

    mul.f32 %%attnScale, %%attnScale, 0f3FB8AA3B;
    mov.u32 %%t, %%wid;
`, cfg.Name, cfg.NWarps*32, minDir, sRedTotal, cfg.NWarps)

	emitScoreAndAccum := func(lbl string, k0, k1, v0, v1 string) {
		for g := 0; g < 4; g++ {
			if g > 0 {
				fmt.Fprintf(b, "    @!%%pG%d bra %s_VACC;\n", g, lbl)
			}
			fmt.Fprintf(b, `    mov.f32 %%dot%d, 0f00000000;
    @!%%pD bra %s_R%d;
    ld.shared.v2.b32 {%%hq01, %%hq23}, [%%sQBase + %d];
    mul.f16x2 %%hq01, %%hq01, %s;
    fma.rn.f16x2 %%hq01, %%hq23, %s, %%hq01;
    mov.b32 {%%hd0, %%hd1}, %%hq01;
    cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    add.f32 %%dot%d, %%k0, %%k1;
%s_R%d:
`, g, lbl, g, g*256, k0, k1, g, lbl, g)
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
    @!%%pD bra %s_DONE;
    mov.b32 {%%hd0, %%hd1}, %s; cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    mov.b32 {%%hk,  %%hv},  %s; cvt.f32.f16 %%k2, %%hk;  cvt.f32.f16 %%k3, %%hv;
`, lbl, lbl, v0, v1)
		for g := 0; g < 4; g++ {
			if g > 0 {
				fmt.Fprintf(b, "    @!%%pG%d bra %s_DONE;\n", g, lbl)
			}
			fmt.Fprintf(b, `    @%%pGT%d bra %s_VGT%d;
    fma.rn.f32 %%o%d_0, %%eN%d, %%k0, %%o%d_0; fma.rn.f32 %%o%d_1, %%eN%d, %%k1, %%o%d_1;
    fma.rn.f32 %%o%d_2, %%eN%d, %%k2, %%o%d_2; fma.rn.f32 %%o%d_3, %%eN%d, %%k3, %%o%d_3;
    bra %s_VD%d;
%s_VGT%d:
    fma.rn.f32 %%o%d_0, %%o%d_0, %%eN%d, %%k0; fma.rn.f32 %%o%d_1, %%o%d_1, %%eN%d, %%k1;
    fma.rn.f32 %%o%d_2, %%o%d_2, %%eN%d, %%k2; fma.rn.f32 %%o%d_3, %%o%d_3, %%eN%d, %%k3;
%s_VD%d:
`, g, lbl, g, g, g, g, g, g, g, g, g, g, g, g, g, lbl, g, lbl, g, g, g, g, g, g, g, g, g, g, g, g, g, lbl, g)
		}
		fmt.Fprintf(b, "%s_DONE:\n", lbl)
	}

	if cfg.Unroll2 {
		// Software-pipelined 2-stage KV prefetch loop!
		fmt.Fprintf(b, `    setp.ge.u32 %%p0, %%t, %%seqLen; @%%p0 bra LABA_M;
    add.u32 %%slot, %%baseSlot, %%t;
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;
    mov.b32 %%hk01, 0; mov.b32 %%hk23, 0; mov.b32 %%hp01, 0; mov.b32 %%hp23, 0;
    @%%pD add.u64 %%addr, %%pkc, %%off; @%%pD %s.v2.b32 {%%hk01, %%hk23}, [%%addr];
    @%%pD add.u64 %%addr, %%pvc, %%off; @%%pD %s.v2.b32 {%%hp01, %%hp23}, [%%addr];
LABA_PL:
    add.u32 %%tNext, %%t, %d;
    setp.lt.u32 %%pNext, %%tNext, %%seqLen;
    and.pred %%pLd, %%pNext, %%pD;
    mov.b32 %%nk01, 0; mov.b32 %%nk23, 0; mov.b32 %%np01, 0; mov.b32 %%np23, 0;
    @%%pLd add.u32 %%slot, %%baseSlot, %%tNext;
    @%%pLd cvt.u64.u32 %%off, %%slot; @%%pLd mul.lo.u64 %%off, %%off, %%kvRowStride; @%%pLd add.u64 %%off, %%off, %%hOff;
    @%%pLd add.u64 %%addr, %%pkc, %%off; @%%pLd %s.v2.b32 {%%nk01, %%nk23}, [%%addr];
    @%%pLd add.u64 %%addr, %%pvc, %%off; @%%pLd %s.v2.b32 {%%np01, %%np23}, [%%addr];
`, kvLd, kvLd, cfg.NWarps, kvLd, kvLd)
		emitScoreAndAccum("LABA_P0", "%hk01", "%hk23", "%hp01", "%hp23")
		fmt.Fprintf(b, `    @!%%pNext bra LABA_M;
    add.u32 %%t, %%tNext, %d;
    setp.lt.u32 %%pNext, %%t, %%seqLen;
    and.pred %%pLd, %%pNext, %%pD;
    mov.b32 %%hk01, 0; mov.b32 %%hk23, 0; mov.b32 %%hp01, 0; mov.b32 %%hp23, 0;
    @%%pLd add.u32 %%slot, %%baseSlot, %%t;
    @%%pLd cvt.u64.u32 %%off, %%slot; @%%pLd mul.lo.u64 %%off, %%off, %%kvRowStride; @%%pLd add.u64 %%off, %%off, %%hOff;
    @%%pLd add.u64 %%addr, %%pkc, %%off; @%%pLd %s.v2.b32 {%%hk01, %%hk23}, [%%addr];
    @%%pLd add.u64 %%addr, %%pvc, %%off; @%%pLd %s.v2.b32 {%%hp01, %%hp23}, [%%addr];
`, cfg.NWarps, kvLd, kvLd)
		emitScoreAndAccum("LABA_P1", "%nk01", "%nk23", "%np01", "%np23")
		b.WriteString("    @%pNext bra LABA_PL;\n")
	} else {
		fmt.Fprintf(b, `LABA_L:
    setp.ge.u32 %%p0, %%t, %%seqLen; @%%p0 bra LABA_M;
    add.u32 %%slot, %%baseSlot, %%t;
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;
    mov.b32 %%hk01, 0; mov.b32 %%hk23, 0; mov.b32 %%hp01, 0; mov.b32 %%hp23, 0;
    @%%pD add.u64 %%addr, %%pkc, %%off; @%%pD %s.v2.b32 {%%hk01, %%hk23}, [%%addr];
    @%%pD add.u64 %%addr, %%pvc, %%off; @%%pD %s.v2.b32 {%%hp01, %%hp23}, [%%addr];
`, kvLd, kvLd)
		emitScoreAndAccum("LABA_S", "%hk01", "%hk23", "%hp01", "%hp23")
		fmt.Fprintf(b, "    add.u32 %%t, %%t, %d; bra LABA_L;\n", cfg.NWarps)
	}

	b.WriteString(`LABA_M:
    mov.u64 %sRedBase, s_red;
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %lane, 0;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra LABA_MSYNC;\n", g)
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
	fmt.Fprintf(b, `LABA_MSYNC:
    bar.sync 0;
    mov.u32 %%gIdx, %%wid;
LABA_MH:
    setp.ge.u32 %%p0, %%gIdx, %%gCnt; @%%p0 bra LABA_EXIT;
    mov.u64 %%sRedBase, s_red;
    mul.wide.u32 %%off, %%gIdx, %d; add.u64 %%sRedBase, %%sRedBase, %%off;
    mov.f32 %%m0, 0fFF7FFFFF; mov.f32 %%l0, 0f00000000;
    mov.f32 %%q0, 0f00000000; mov.f32 %%q1, 0f00000000; mov.f32 %%q2, 0f00000000; mov.f32 %%q3, 0f00000000;
    mov.u32 %%i, 0;
LABA_ML:
    setp.ge.u32 %%p0, %%i, %d; @%%p0 bra LABA_MWR;
    mul.wide.u32 %%off, %%i, 528; add.u64 %%sAddr, %%sRedBase, %%off;
    ld.shared.f32 %%v0, [%%sAddr]; ld.shared.f32 %%v1, [%%sAddr + 4];
    setp.le.f32 %%p1, %%v1, 0f00000000; @%%p1 bra LABA_MN;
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
LABA_MN:
    add.u32 %%i, %%i, 1; bra LABA_ML;
LABA_MWR:
    rcp.approx.f32 %%tmp, %%l0;
    mul.f32 %%q0, %%q0, %%tmp; mul.f32 %%q1, %%q1, %%tmp; mul.f32 %%q2, %%q2, %%tmp; mul.f32 %%q3, %%q3, %%tmp;
    add.u32 %%u1, %%qh0, %%gIdx;
    mad.lo.u32 %%u0, %%bIdx, %%qDim, 0; mad.lo.u32 %%u0, %%u1, %%hd, %%u0; add.u32 %%u0, %%u0, %%dIdx;
    @%%pD mul.wide.u32 %%off, %%u0, 4; @%%pD add.u64 %%addr, %%pdAttn, %%off;
    @%%pD st.global.v4.f32 [%%addr], {%%q0, %%q1, %%q2, %%q3};
    add.u32 %%gIdx, %%gIdx, %d; bra LABA_MH;
LABA_EXIT:
    ret;
}
`, sRedPerHead, cfg.NWarps, cfg.NWarps)
}

// ============================================================================
// Family D: High-Batch & Prefill W4A8 Tensor Core GEMM Sweep (128x64 vs 64x128)
// Sweeps symmetric 128M x 64N x 64K (20% less traffic, 128-bit W4 loads, 1x cp.async,
// works at BOTH B=64 AND B=512!) vs 64M x 128N x 64K across L2 cache hints,
// cp.async.cg vs cp.async.ca, MinCTA (0 vs 2), and SwizzleM (0, 4, 8)!
// ============================================================================

type LabW4TCCfg struct {
	Name      string
	Tile128M  bool   // true = 128M x 64N x 64K (8x1 warps), false = 64M x 128N x 64K (4x2 warps)
	L2Hint    string // "L2::256B", "L2::128B", or ""
	AsyncCA   bool   // true = cp.async.ca (cache in L1+L2), false = cp.async.cg (L2 only)
	SwizzleM  int    // 0 (none), 4, or 8
	MinCTA    int    // 0 (none) or 2
}

func emitLabUnpackP23ToRW(b *strings.Builder) {
	b.WriteString(`    and.b32 %rw0, %p2, 0x0f0f0f0f; add.s32 %rw0, %rw0, 0x78787878; xor.b32 %rw0, %rw0, 0x80808080;
    shr.b32 %rw1, %p2, 4; and.b32 %rw1, %rw1, 0x0f0f0f0f; add.s32 %rw1, %rw1, 0x78787878; xor.b32 %rw1, %rw1, 0x80808080;
    and.b32 %rw2, %p3, 0x0f0f0f0f; add.s32 %rw2, %rw2, 0x78787878; xor.b32 %rw2, %rw2, 0x80808080;
    shr.b32 %rw3, %p3, 4; and.b32 %rw3, %rw3, 0x0f0f0f0f; add.s32 %rw3, %rw3, 0x78787878; xor.b32 %rw3, %rw3, 0x80808080;
`)
}

// EmitLabW4TCF16 emits a standalone parameterized 128x64 or 64x128 FP16-out (+Split-K) W4A8 TC GEMM.
// Exact 10-param signature of gemm_w4a8_tc_64x128_f16: (w4, x, wScale, xScale, outF16, bias, M, K, B, mode).
// Grid: (ceil(B/TileN), ceil(M/TileM), splitK), Block: (256, 1, 1).
func EmitLabW4TCF16(b *strings.Builder, targetSM int, cfg LabW4TCCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc"
	if sm80 && cfg.L2Hint != "" {
		ldW4 = "ld.global.nc." + cfg.L2Hint
	}
	cpAsync := "cp.async.cg.shared.global"
	if cfg.AsyncCA {
		cpAsync = "cp.async.ca.shared.global"
	}
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	rxDecl := ""
	if !sm80 {
		rxDecl = "    .reg .b32 %rx<8>;\n"
	}

	if !cfg.Tile128M {
		// 64M x 128N x 64K parameterized variant (same tile as prod, sweeping L2Hint, AsyncCA, SwizzleM, MinCTA)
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
    .reg .pred %%pg, %%pSplitK;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<32>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%totalGrp, %%splitK, %%zId, %%grpStart, %%grpEnd, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow0, %%xLdRow1, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%f0;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    shr.u32 %%warpM, %%wid, 1; and.b32 %%warpN, %%wid, 1;
    shr.u32 %%lx, %%tidx, 2; and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4; shl.b32 %%lcW4B, %%lc, 3;
    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;

    mov.u32 %%u0, %%ctaid.y; mov.u32 %%u1, %%ctaid.x;
`, cfg.Name, minDir, rxDecl)
		if cfg.SwizzleM > 0 {
			swShift := 2
			if cfg.SwizzleM == 8 {
				swShift = 3
			}
			fmt.Fprintf(b, `    mov.u32 %%tt, %%nctaid.x;
    setp.le.u32 %%pg, %%tt, 1; @%%pg bra LABTC64_NOSWZ;
    mad.lo.u32 %%grp, %%u0, %%tt, %%u1;
    mov.u32 %%u0, %%nctaid.y;
    shl.b32 %%u1, %%tt, %d;
    div.u32 %%myRow0, %%grp, %%u1; rem.u32 %%myTok0, %%grp, %%u1;
    shl.b32 %%myRow, %%myRow0, %d;
    sub.u32 %%tt, %%u0, %%myRow; min.u32 %%tt, %%tt, %d;
    rem.u32 %%u1, %%myTok0, %%tt; add.u32 %%u0, %%myRow, %%u1;
    div.u32 %%u1, %%myTok0, %%tt;
LABTC64_NOSWZ:
`, swShift, swShift, cfg.SwizzleM)
		}
		b.WriteString(`    shl.b32 %rowBase, %u0, 6; shl.b32 %tokBase, %u1, 7;
    sub.u32 %u0, %M, 1; add.u32 %ldRow, %rowBase, %lx; min.u32 %ldRow, %ldRow, %u0;
    sub.u32 %u0, %B, 1;
    add.u32 %ldTok0, %tokBase, %lx; min.u32 %ldTok0, %ldTok0, %u0;
    add.u32 %ldTok1, %tokBase, %lx; add.u32 %ldTok1, %ldTok1, 64; min.u32 %ldTok1, %ldTok1, %u0;

    shr.u32 %totalGrp, %K, 7;
    mov.u32 %splitK, %nctaid.z; mov.u32 %zId, %ctaid.z;
    mul.lo.u32 %u0, %zId, %totalGrp; div.u32 %grpStart, %u0, %splitK;
    add.u32 %u0, %zId, 1; mul.lo.u32 %u0, %u0, %totalGrp; div.u32 %grpEnd, %u0, %splitK;
    sub.u32 %nGrp, %grpEnd, %grpStart;
    setp.eq.u32 %pg, %nGrp, 0; @%pg bra LABTC64_EXIT;

    mov.u32 %swBase, s_buf; add.u32 %sxBase, %swBase, 8192;
    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0; add.u32 %sxLdA, %sxBase, %u0;
`)
		if sm80 {
			b.WriteString(`    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 4; xor.b32 %u1, %u1, %tt; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 3; and.b32 %tt, %tt, 1; xor.b32 %u1, %u1, %tt; shl.b32 %swzB, %u1, 4;
    shl.b32 %u1, %warpN, 6; add.u32 %u0, %u1, %u0; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
		} else {
			b.WriteString(`    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shr.u32 %u1, %lane, 1; and.b32 %u1, %u1, 3; shl.b32 %swzB, %u1, 4;
    shl.b32 %u0, %warpN, 6; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
		}
		b.WriteString(`    shr.u32 %u1, %K, 1;
    shl.b32 %u0, %grpStart, 6; add.u32 %u0, %u0, %lcW4B; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow, %u1; add.u64 %wLdRow, %pw, %off; add.u64 %wLdRow, %wLdRow, %tmp64;

    shl.b32 %u0, %grpStart, 7; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldTok0, %K; add.u64 %xLdRow0, %px, %off; add.u64 %xLdRow0, %xLdRow0, %tmp64;
    mul.wide.u32 %off, %ldTok1, %K; add.u64 %xLdRow1, %px, %off; add.u64 %xLdRow1, %xLdRow1, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1; mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr1, %pwSc, %off;
`)
		for i := 0; i < 32; i++ {
			fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
		}
		if sm80 {
			fmt.Fprintf(b, `    %s [%%sxLdA], [%%xLdRow0], 16;
    %s [%%sxLdA + 4096], [%%xLdRow1], 16;
    cp.async.commit_group;
    %s.v2.b32 {%%p0, %%p1}, [%%wLdRow];
    add.u64 %%wLdRow, %%wLdRow, 32; add.u64 %%xLdRow0, %%xLdRow0, 64; add.u64 %%xLdRow1, %%xLdRow1, 64;
`, cpAsync, cpAsync, ldW4)
			emitUnpackW4ToS8x8(b)
			b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    cp.async.wait_all;
    bar.sync 0;

    mov.u32 %grp, 0;
LABTC64_LOOP:
`)
			for i := 0; i < 32; i++ {
				fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
			}
			fmt.Fprintf(b, `    %s [%%sxLdA + 8192], [%%xLdRow0], 16;
    %s [%%sxLdA + 12288], [%%xLdRow1], 16;
    cp.async.commit_group;
    %s.v2.b32 {%%p0, %%p1}, [%%wLdRow];
    add.u64 %%wLdRow, %%wLdRow, 32; add.u64 %%xLdRow0, %%xLdRow0, 64; add.u64 %%xLdRow1, %%xLdRow1, 64;
    ld.global.nc.b16 %%hs0, [%%scPtr0]; ld.global.nc.b16 %%hs1, [%%scPtr1];
    add.u64 %%scPtr0, %%scPtr0, 2; add.u64 %%scPtr1, %%scPtr1, 2;
`, cpAsync, cpAsync, ldW4)
			emitI8TC64N_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, true)
			fmt.Fprintf(b, `    st.shared.v4.b32 [%%swLdA + 4096], {%%fb0, %%fb1, %%fb2, %%fb3};
    cp.async.wait_all;
    bar.sync 0;

    add.u32 %%grp, %%grp, 1;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    @%%pg %s [%%sxLdA], [%%xLdRow0], 16;
    @%%pg %s [%%sxLdA + 4096], [%%xLdRow1], 16;
    @%%pg cp.async.commit_group;
    @%%pg %s.v2.b32 {%%p0, %%p1}, [%%wLdRow];
    @%%pg add.u64 %%wLdRow, %%wLdRow, 32;
    @%%pg add.u64 %%xLdRow0, %%xLdRow0, 64;
    @%%pg add.u64 %%xLdRow1, %%xLdRow1, 64;
`, cpAsync, cpAsync, ldW4)
			emitI8TC64N_Step_SM80(b, "%swLdmA", "%sxLdmA", 4096, 8192, true)
			b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
			for i := 0; i < 16; i++ {
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
			}
			for i := 16; i < 32; i++ {
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
			}
			b.WriteString(`    @!%pg bra LABTC64_STORE;
    st.shared.v4.b32 [%swLdA], {%fb0, %fb1, %fb2, %fb3};
    cp.async.wait_all;
    bar.sync 0;
    bra LABTC64_LOOP;
`)
		} else {
			b.WriteString(`    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rx4, %rx5, %rx6, %rx7}, [%xLdRow1];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
`)
			emitUnpackW4ToS8x8(b)
			b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    st.shared.v4.b32 [%sxLdA + 4096], {%rx4, %rx5, %rx6, %rx7};
    bar.sync 0;
    mov.u32 %grp, 0;
LABTC64_LOOP:
`)
			for i := 0; i < 32; i++ {
				fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
			}
			b.WriteString(`    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rx4, %rx5, %rx6, %rx7}, [%xLdRow1];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
			emitI8TC64N_Step_SM75(b, "%swLdmA", "%sxLdmA", 0, 0, true)
			b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA + 8192], {%rx0, %rx1, %rx2, %rx3};
    st.shared.v4.b32 [%sxLdA + 12288], {%rx4, %rx5, %rx6, %rx7};
    bar.sync 0;
    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pg ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow0];
    @%pg ld.global.nc.v4.b32 {%rx4, %rx5, %rx6, %rx7}, [%xLdRow1];
    @%pg add.u64 %wLdRow, %wLdRow, 32; @%pg add.u64 %xLdRow0, %xLdRow0, 64; @%pg add.u64 %xLdRow1, %xLdRow1, 64;
`)
			emitI8TC64N_Step_SM75(b, "%swLdmA", "%sxLdmA", 4096, 8192, true)
			b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
			for i := 0; i < 16; i++ {
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
			}
			for i := 16; i < 32; i++ {
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
			}
			b.WriteString(`    @!%pg bra LABTC64_STORE;
    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    st.shared.v4.b32 [%sxLdA + 4096], {%rx4, %rx5, %rx6, %rx7};
    bar.sync 0;
    bra LABTC64_LOOP;
`)
		}
		b.WriteString(`
LABTC64_STORE:
    ld.param.u64 %pxSc, [p_xScale]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B];
    and.b32 %t, %lane, 3;
    shl.b32 %u0, %warpN, 6; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;
`)
		for n := 0; n < 8; n++ {
			fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs0, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs0, [%%addr];
    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs1, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs1, [%%addr];
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
`, n*8, n*8+1, n*2, n*2, n*2+1, n*2+1, 16+n*2, 16+n*2, 16+n*2+1, 16+n*2+1)
		}
		b.WriteString(`    mov.u32 %splitK, %nctaid.z; mov.u32 %zId, %ctaid.z;
    setp.gt.u32 %pSplitK, %splitK, 1;
    @%pSplitK mul.wide.u32 %off, %B, %M; @%pSplitK shl.b64 %off, %off, 1;
    @%pSplitK cvt.u64.u32 %tmp64, %zId; @%pSplitK mul.lo.u64 %off, %off, %tmp64; @%pSplitK add.u64 %pout, %pout, %off;
    bar.sync 0;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 1;
    shl.b32 %u1, %warpN, 6; shl.b32 %tt, %t, 1; add.u32 %u1, %u1, %tt;
    mad.lo.u32 %sAddr, %u1, 144, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
		for m := 0; m < 2; m++ {
			rowB := m * 16
			for n := 0; n < 8; n++ {
				for p := 0; p < 2; p++ {
					fIdx := m*16 + n*2 + p
					offB := (n*8+p)*144 + rowB
					fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%facc%d; st.shared.b16 [%%sAddr + %d], %%h0;\n", fIdx, offB)
				}
			}
		}
		b.WriteString(`    bar.sync 0;
    shr.u32 %u1, %tidx, 3; and.b32 %u0, %tidx, 7; shl.b32 %u0, %u0, 3;
    add.u32 %myRow, %rowBase, %u0; setp.ge.u32 %pg, %myRow, %M; @%pg bra LABTC64_EXIT;
    shl.b32 %u0, %u0, 1; mad.lo.u32 %sAddr, %u1, 144, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
		for sub := 0; sub < 4; sub++ {
			fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sAddr + %d];
    @%%pg mad.lo.u32 %%u0, %%tt, %%M, %%myRow;
    @%%pg mul.wide.u32 %%off, %%u0, 2; @%%pg add.u64 %%addr, %%pout, %%off;
    @%%pg st.global.v4.b32 [%%addr], {%%rw0, %%rw1, %%rw2, %%rw3};
`, sub*32, sub*4608)
		}
		b.WriteString("LABTC64_EXIT:\n    ret;\n}\n")
		return
	}

	// =========================================================================
	// NEW SYMMETRIC 128M x 64N x 64K W4A8 TC GEMM (8 warps = 8M x 1N):
	//   - W4 load: 4KB = 128-bit coalesced v4.b32 per thread (2x wider loads!)
	//   - X  load: 4KB = ONE cp.async 16B per thread (HALF the X traffic & cp.async!)
	//   - Total traffic: 8KB/CTA vs 10KB/CTA (-20% vs 64x128, +50% AI vs 64x64!)
	//   - Works natively at BOTH B=64 (zero wasted columns!) AND B=512 Prefill!
	// =========================================================================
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
    .reg .pred %%pg, %%pSplitK;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p<4>, %%rw<4>;
%s    .reg .s32 %%c<32>;
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%lxW, %%lcW, %%lxX, %%lcX, %%swzB, %%swzW;
    .reg .u32 %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok0;
    .reg .u32 %%M, %%K, %%B, %%totalGrp, %%splitK, %%zId, %%grpStart, %%grpEnd, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA0, %%swLdA1, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow0, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%f0;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;

    // 256 threads load 128x64 W4 (16B/thread -> lxW=0..127, lcW=0..1)
    shr.u32 %%lxW, %%tidx, 1; and.b32 %%lcW, %%tidx, 1;
    // 256 threads load 64x64 X (16B/thread -> lxX=0..63, lcX=0..3)
    shr.u32 %%lxX, %%tidx, 2; and.b32 %%lcX, %%tidx, 3;

    mov.u32 %%u0, %%ctaid.y; mov.u32 %%u1, %%ctaid.x;
`, cfg.Name, minDir, rxDecl)
	if cfg.SwizzleM > 0 {
		swShift := 2
		if cfg.SwizzleM == 8 {
			swShift = 3
		}
		fmt.Fprintf(b, `    mov.u32 %%tt, %%nctaid.x;
    setp.le.u32 %%pg, %%tt, 1; @%%pg bra LABTC128_NOSWZ;
    mad.lo.u32 %%grp, %%u0, %%tt, %%u1;
    mov.u32 %%u0, %%nctaid.y;
    shl.b32 %%u1, %%tt, %d;
    div.u32 %%myRow0, %%grp, %%u1; rem.u32 %%myTok0, %%grp, %%u1;
    shl.b32 %%myRow, %%myRow0, %d;
    sub.u32 %%tt, %%u0, %%myRow; min.u32 %%tt, %%tt, %d;
    rem.u32 %%u1, %%myTok0, %%tt; add.u32 %%u0, %%myRow, %%u1;
    div.u32 %%u1, %%myTok0, %%tt;
LABTC128_NOSWZ:
`, swShift, swShift, cfg.SwizzleM)
	}
	b.WriteString(`    shl.b32 %rowBase, %u0, 7; shl.b32 %tokBase, %u1, 6;
    sub.u32 %u0, %M, 1; add.u32 %ldRow, %rowBase, %lxW; min.u32 %ldRow, %ldRow, %u0;
    sub.u32 %u0, %B, 1; add.u32 %ldTok0, %tokBase, %lxX; min.u32 %ldTok0, %ldTok0, %u0;

    shr.u32 %totalGrp, %K, 7;
    mov.u32 %splitK, %nctaid.z; mov.u32 %zId, %ctaid.z;
    mul.lo.u32 %u0, %zId, %totalGrp; div.u32 %grpStart, %u0, %splitK;
    add.u32 %u0, %zId, 1; mul.lo.u32 %u0, %u0, %totalGrp; div.u32 %grpEnd, %u0, %splitK;
    sub.u32 %nGrp, %grpEnd, %grpStart;
    setp.eq.u32 %pg, %nGrp, 0; @%pg bra LABTC128_EXIT;

    // SMEM layout (24KB): W Stage A [0..8191], W Stage B [8192..16383], X Stage A [16384..20479], X Stage B [20480..24575]
    mov.u32 %swBase, s_buf; add.u32 %sxBase, %swBase, 16384;
    shr.u32 %u0, %lxW, 1; and.b32 %u0, %u0, 3; shl.b32 %u1, %lcW, 1; xor.b32 %u0, %u0, %u1; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %lxW, 6; add.u32 %u0, %u0, %u1;
    add.u32 %swLdA0, %swBase, %u0;
    xor.b32 %swLdA1, %swLdA0, 16;

    shr.u32 %u0, %lxX, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %u0, %lcX; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %lxX, 6; add.u32 %u0, %u0, %u1;
    add.u32 %sxLdA, %sxBase, %u0;
`)
	if sm80 {
		b.WriteString(`    // sm_80+/sm_89 ldmatrix.x4 layout: 8 warps = warpM=wid (0..7), warpN=0
    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 4; xor.b32 %u1, %u1, %tt; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %wid, 4; add.u32 %u0, %u1, %u0; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 3; and.b32 %tt, %tt, 1; xor.b32 %u1, %u1, %tt; shl.b32 %swzB, %u1, 4;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	} else {
		b.WriteString(`    // sm_75 Turing ldmatrix layout: 8 warps = warpM=wid (0..7), warpN=0
    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %wid, 4; add.u32 %u0, %u1, %u0; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shr.u32 %u1, %lane, 1; and.b32 %u1, %u1, 3; shl.b32 %swzB, %u1, 4;
    shl.b32 %u0, %lane, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	}
	b.WriteString(`    shr.u32 %u1, %K, 1;
    shl.b32 %u0, %grpStart, 6; shl.b32 %tt, %lcW, 4; add.u32 %u0, %u0, %tt; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow, %u1; add.u64 %wLdRow, %pw, %off; add.u64 %wLdRow, %wLdRow, %tmp64;

    shl.b32 %u0, %grpStart, 7; shl.b32 %tt, %lcX, 4; add.u32 %u0, %u0, %tt; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldTok0, %K; add.u64 %xLdRow0, %px, %off; add.u64 %xLdRow0, %xLdRow0, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1; mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1; mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr1, %pwSc, %off;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
	}
	if sm80 {
		fmt.Fprintf(b, `    // PROLOGUE: 1x cp.async X (4KB) + 128-bit coalesced W4 (4KB) -> Stage A
    %s [%%sxLdA], [%%xLdRow0], 16;
    cp.async.commit_group;
    %s.v4.b32 {%%p0, %%p1, %%p2, %%p3}, [%%wLdRow];
    add.u64 %%wLdRow, %%wLdRow, 32; add.u64 %%xLdRow0, %%xLdRow0, 64;
`, cpAsync, ldW4)
		emitUnpackW4ToS8x8(b)
		b.WriteString("    st.shared.v4.b32 [%swLdA0], {%rw0, %rw1, %rw2, %rw3};\n")
		emitLabUnpackP23ToRW(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA1], {%rw0, %rw1, %rw2, %rw3};
    cp.async.wait_all;
    bar.sync 0;

    mov.u32 %grp, 0;
LABTC128_LOOP:
`)
		for i := 0; i < 32; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		fmt.Fprintf(b, `    %s [%%sxLdA + 4096], [%%xLdRow0], 16;
    cp.async.commit_group;
    %s.v4.b32 {%%p0, %%p1, %%p2, %%p3}, [%%wLdRow];
    add.u64 %%wLdRow, %%wLdRow, 32; add.u64 %%xLdRow0, %%xLdRow0, 64;
    ld.global.nc.b16 %%hs0, [%%scPtr0]; ld.global.nc.b16 %%hs1, [%%scPtr1];
    add.u64 %%scPtr0, %%scPtr0, 2; add.u64 %%scPtr1, %%scPtr1, 2;
`, cpAsync, ldW4)
		emitI8TC64N_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, true)
		b.WriteString("    st.shared.v4.b32 [%swLdA0 + 8192], {%fb0, %fb1, %fb2, %fb3};\n")
		emitLabUnpackP23ToRW(b)
		fmt.Fprintf(b, `    st.shared.v4.b32 [%%swLdA1 + 8192], {%%rw0, %%rw1, %%rw2, %%rw3};
    cp.async.wait_all;
    bar.sync 0;

    add.u32 %%grp, %%grp, 1;
    setp.lt.u32 %%pg, %%grp, %%nGrp;
    @%%pg %s [%%sxLdA], [%%xLdRow0], 16;
    @%%pg cp.async.commit_group;
    @%%pg %s.v4.b32 {%%p0, %%p1, %%p2, %%p3}, [%%wLdRow];
    @%%pg add.u64 %%wLdRow, %%wLdRow, 32;
    @%%pg add.u64 %%xLdRow0, %%xLdRow0, 64;
`, cpAsync, ldW4)
		emitI8TC64N_Step_SM80(b, "%swLdmA", "%sxLdmA", 8192, 4096, true)
		b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 16; i < 32; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString(`    @!%pg bra LABTC128_STORE;
    st.shared.v4.b32 [%swLdA0], {%fb0, %fb1, %fb2, %fb3};
`)
		emitLabUnpackP23ToRW(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA1], {%rw0, %rw1, %rw2, %rw3};
    cp.async.wait_all;
    bar.sync 0;
    bra LABTC128_LOOP;
`)
	} else {
		b.WriteString(`    ld.global.nc.v4.b32 {%p0, %p1, %p2, %p3}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow0];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow0, %xLdRow0, 64;
`)
		emitUnpackW4ToS8x8(b)
		b.WriteString("    st.shared.v4.b32 [%swLdA0], {%rw0, %rw1, %rw2, %rw3};\n")
		emitLabUnpackP23ToRW(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA1], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    mov.u32 %grp, 0;
LABTC128_LOOP:
`)
		for i := 0; i < 32; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`    ld.global.nc.v4.b32 {%p0, %p1, %p2, %p3}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow0];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow0, %xLdRow0, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC64N_Step_SM75(b, "%swLdmA", "%sxLdmA", 0, 0, true)
		b.WriteString("    st.shared.v4.b32 [%swLdA0 + 8192], {%rw0, %rw1, %rw2, %rw3};\n")
		emitLabUnpackP23ToRW(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA1 + 8192], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA + 4096], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v4.b32 {%p0, %p1, %p2, %p3}, [%wLdRow];
    @%pg ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow0];
    @%pg add.u64 %wLdRow, %wLdRow, 32; @%pg add.u64 %xLdRow0, %xLdRow0, 64;
`)
		emitI8TC64N_Step_SM75(b, "%swLdmA", "%sxLdmA", 8192, 4096, true)
		b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 16; i < 32; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString(`    @!%pg bra LABTC128_STORE;
    st.shared.v4.b32 [%swLdA0], {%rw0, %rw1, %rw2, %rw3};
`)
		emitLabUnpackP23ToRW(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA1], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    bra LABTC128_LOOP;
`)
	}
	b.WriteString(`
LABTC128_STORE:
    ld.param.u64 %pxSc, [p_xScale]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %B, [p_B];
    and.b32 %t, %lane, 3;
    shl.b32 %u1, %t, 1; add.u32 %myTok0, %tokBase, %u1;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs0, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs0, [%%addr];
    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs1, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs1, [%%addr];
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
`, n*8, n*8+1, n*2, n*2, n*2+1, n*2+1, 16+n*2, 16+n*2, 16+n*2+1, 16+n*2+1)
	}
	b.WriteString(`    mov.u32 %splitK, %nctaid.z; mov.u32 %zId, %ctaid.z;
    setp.gt.u32 %pSplitK, %splitK, 1;
    @%pSplitK mul.wide.u32 %off, %B, %M; @%pSplitK shl.b64 %off, %off, 1;
    @%pSplitK cvt.u64.u32 %tmp64, %zId; @%pSplitK mul.lo.u64 %off, %off, %tmp64; @%pSplitK add.u64 %pout, %pout, %off;
    bar.sync 0;
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 1;
    shl.b32 %u1, %t, 1;
    mad.lo.u32 %sAddr, %u1, 272, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	for m := 0; m < 2; m++ {
		rowB := m * 16
		for n := 0; n < 8; n++ {
			for p := 0; p < 2; p++ {
				fIdx := m*16 + n*2 + p
				offB := (n*8+p)*272 + rowB
				fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%facc%d; st.shared.b16 [%%sAddr + %d], %%h0;\n", fIdx, offB)
			}
		}
	}
	b.WriteString(`    bar.sync 0;
    shr.u32 %u1, %tidx, 4; and.b32 %u0, %tidx, 15; shl.b32 %u0, %u0, 3;
    add.u32 %myRow, %rowBase, %u0; setp.ge.u32 %pg, %myRow, %M; @%pg bra LABTC128_EXIT;
    shl.b32 %u0, %u0, 1; mad.lo.u32 %sAddr, %u1, 272, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	for sub := 0; sub < 4; sub++ {
		fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sAddr + %d];
    @%%pg mad.lo.u32 %%u0, %%tt, %%M, %%myRow;
    @%%pg mul.wide.u32 %%off, %%u0, 2; @%%pg add.u64 %%addr, %%pout, %%off;
    @%%pg st.global.v4.b32 [%%addr], {%%rw0, %%rw1, %%rw2, %%rw3};
`, sub*16, sub*4352)
	}
	b.WriteString("LABTC128_EXIT:\n    ret;\n}\n")
}
