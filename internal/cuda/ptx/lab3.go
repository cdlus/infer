package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Kernel Lab — Round 3 Sweeps (Families H, I, J, K, L)
// Targets the top remaining Wave v27 bottlenecks:
//   H: B=1 Dedicated dp4a W4A8 MatVecs (DualGateUp+SwiGLU, W2/Wo, QKV — 76.4% of B=1!)
//   I: B=32 Fused DualGateUp+SwiGLU (16x32 Reg-Direct + lean TC 64x32 F16 — 40.6% of B=32!)
//   J: B=64 QKV (21.0% of B=64!) & Zero-SMEM Register-Cached SplitKAddRMSNormI8
//   K: pp512 Prefill 64x128 TC GEMM (MinCTA & SwizzleM — 86.3% of pp512!)
//   L: TC-GQA Multi-Seq Attention (.maxntid + .minnctapersm — 12% of B=16/32/64!)
// ============================================================================

type LabB1MatVecCfg struct {
	Name         string
	NWarps       int  // 4 or 8 warps/CTA
	NRowsPerWarp int  // 1 or 2 rows per warp
	Unsigned     bool // true = unsigned nibble + xSum8, false = inline sign
	SmemX        bool // true = cache X in SMEM, false = L1/L2 direct ld.global.nc
	MinCTA       int  // 0, 2, or 4
}

// EmitLabMatVecW4DualGU emits a dedicated B=1 dp4a W4A8 Fused DualGateUp+SwiGLU -> FP16 kernel!
// Signature: (w1, w3, s1, s3, x, xScale, outF16, M, K)
// Grid: (ceil(M / (NWarps * NRowsPerWarp)), 1, 1), Block: (32, NWarps, 1).
// Requires K <= 4096 (K % 128 == 0). Reuses SMEM-cached X across BOTH W1 and W3 (and 2 rows when NRowsPerWarp==2)!
func EmitLabMatVecW4DualGU(b *strings.Builder, targetSM int, cfg LabB1MatVecCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.NWarps * 32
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
    .shared .align 16 .b32 s_x[1024];
    .shared .align 16 .s32 s_xs[32];
    .reg .pred %%p<4>, %%pR0, %%pR1, %%pAct;
    .reg .b16 %%h0, %%h1, %%hs0, %%hs1;
    .reg .b32 %%w0, %%w1, %%w2, %%w3, %%q0, %%q1, %%q2, %%q3, %%a0, %%a1, %%pk;
    .reg .b32 %%x0, %%x1, %%x2, %%x3, %%x4, %%x5, %%x6, %%x7;
    .reg .s32 %%dg0, %%du0, %%dg1, %%du1, %%dtmp, %%xsVal;
    .reg .u32 %%lane, %%wid, %%tidx, %%M, %%K, %%kHalf, %%nGrp, %%kWords, %%gInP, %%kSub;
    .reg .u32 %%row0, %%row1, %%gBase, %%grp, %%i, %%u0;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pOut, %%sXBase, %%sXSBase;
    .reg .u64 %%off, %%addr, %%tmp64, %%rOff0, %%rOff1, %%sOff0, %%sOff1;
    .reg .f32 %%ag0, %%au0, %%ag1, %%au1, %%gs0, %%gs1, %%f0, %%f1, %%xSc, %%e, %%sig, %%tmp;

    ld.param.u64 %%pw1, [p_w1]; ld.param.u64 %%pw3, [p_w3];
    ld.param.u64 %%ps1, [p_s1]; ld.param.u64 %%ps3, [p_s3];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pOut, [p_out];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shl.b32 %%u0, %%wid, 5; add.u32 %%tidx, %%u0, %%lane;
    shr.u32 %%kHalf, %%K, 1;
    shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%kWords, %%K, 2;
    shr.u32 %%gInP, %%lane, 2;
    and.b32 %%kSub, %%lane, 3;

    mov.u64 %%sXBase, s_x; mov.u64 %%sXSBase, s_xs;
    mov.u32 %%i, %%tidx;
LMGU_LDX:
    setp.ge.u32 %%p0, %%i, %%kWords; @%%p0 bra LMGU_LDXS;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%px, %%off; ld.global.nc.b32 %%a0, [%%addr];
    add.u64 %%addr, %%sXBase, %%off; st.shared.b32 [%%addr], %%a0;
    add.u32 %%i, %%i, %d; bra LMGU_LDX;
LMGU_LDXS:
    setp.lt.u32 %%p0, %%tidx, %%nGrp;
    @%%p0 mul.wide.u32 %%off, %%tidx, 4;
    @%%p0 add.u64 %%addr, %%pxSc, %%off; @%%p0 ld.global.nc.s32 %%dg0, [%%addr + 4096];
    @%%p0 add.u64 %%addr, %%sXSBase, %%off; @%%p0 st.shared.s32 [%%addr], %%dg0;
    bar.sync 0;

    mov.u32 %%u0, %%ctaid.x;
    mul.lo.u32 %%row0, %%u0, %d;
`, cfg.Name, cfg.NWarps, minDir, threads, rowsPerCTA)

	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shl.b32 %u0, %wid, 1; add.u32 %row0, %row0, %u0;
    add.u32 %row1, %row0, 1;
    setp.lt.u32 %pR0, %row0, %M;
    setp.lt.u32 %pR1, %row1, %M;
    @!%pR0 bra LMGU_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf;
    mul.wide.u32 %rOff1, %row1, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mul.wide.u32 %sOff1, %row1, %nGrp; shl.b64 %sOff1, %sOff1, 1;
    mov.f32 %ag0, 0f00000000; mov.f32 %au0, 0f00000000;
    mov.f32 %ag1, 0f00000000; mov.f32 %au1, 0f00000000;
`)
	} else {
		b.WriteString(`    add.u32 %row0, %row0, %wid;
    setp.lt.u32 %pR0, %row0, %M;
    @!%pR0 bra LMGU_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mov.f32 %ag0, 0f00000000; mov.f32 %au0, 0f00000000;
`)
	}

	b.WriteString(`    mov.u32 %gBase, 0;
LMGU_K:
    add.u32 %grp, %gBase, %gInP;
    setp.lt.u32 %pAct, %grp, %nGrp;
    mov.s32 %dg0, 0; mov.s32 %du0, 0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    mov.s32 %dg1, 0; mov.s32 %du1, 0;\n")
	}
	b.WriteString(`    @!%pAct bra LMGU_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %i, %kSub, 5; add.u32 %u0, %u0, %i;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sXBase, %off;
    ld.shared.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    ld.shared.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];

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
		fmt.Fprintf(b, `    @!%%pR1 bra LMGU_SHFL;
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
	b.WriteString(`LMGU_SHFL:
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
	b.WriteString(`    setp.eq.and.u32 %p1, %kSub, 0, %pAct;
    @!%p1 bra LMGU_NEXTK;
`)
	if cfg.Unsigned {
		b.WriteString(`    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %sXSBase, %off; ld.shared.s32 %xsVal, [%addr];
    sub.s32 %dg0, %dg0, %xsVal; sub.s32 %du0, %du0, %xsVal;
`)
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
		b.WriteString(`    @!%pR1 bra LMGU_NEXTK;
    add.u64 %tmp64, %sOff1, %off;
    add.u64 %addr, %ps1, %tmp64; ld.global.nc.b16 %hs0, [%addr]; cvt.f32.f16 %gs0, %hs0;
    add.u64 %addr, %ps3, %tmp64; ld.global.nc.b16 %hs1, [%addr]; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %dg1; fma.rn.f32 %ag1, %f0, %gs0, %ag1;
    cvt.rn.f32.s32 %f0, %du1; fma.rn.f32 %au1, %f0, %gs1, %au1;
`)
	}
	b.WriteString(`LMGU_NEXTK:
    add.u32 %gBase, %gBase, 8;
    setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra LMGU_K;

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
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra LMGU_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc];
    mul.f32 %ag0, %ag0, %xSc; mul.f32 %au0, %au0, %xSc;
    neg.f32 %e, %ag0; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %f0, %ag0, %sig; mul.f32 %f0, %f0, %au0;
    cvt.rn.f16.f32 %h0, %f0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    mul.wide.u32 %off, %row0, 2; add.u64 %addr, %pOut, %off;
    @!%pR1 st.global.b16 [%addr], %h0;
    @!%pR1 bra LMGU_EXIT;
    mul.f32 %ag1, %ag1, %xSc; mul.f32 %au1, %au1, %xSc;
    neg.f32 %e, %ag1; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %f1, %ag1, %sig; mul.f32 %f1, %f1, %au1;
    cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk, {%h0, %h1};
    st.global.b32 [%addr], %pk;
`)
	} else {
		b.WriteString(`    mul.wide.u32 %off, %row0, 2; add.u64 %addr, %pOut, %off;
    st.global.b16 [%addr], %h0;
`)
	}
	b.WriteString(`LMGU_EXIT:
    ret;
}
`)
}

// EmitLabMatVecW4 emits a dedicated B=1 dp4a W4A8 MatVec kernel (Wo / W2) supporting K <= 16384!
// Signature: (w4, x, wScale, xScale, out, bias, M, K, mode) — mode 0=store f32, 1=res add f32, 3=store f16.
// Grid: (ceil(M / (NWarps * NRowsPerWarp)), 1, 1), Block: (32, NWarps, 1).
func EmitLabMatVecW4(b *strings.Builder, targetSM int, cfg LabB1MatVecCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.NWarps * 32
	rowsPerCTA := cfg.NWarps * cfg.NRowsPerWarp
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	smemDecl := ""
	if cfg.SmemX {
		smemDecl = "    .shared .align 16 .b32 s_x[4096];\n    .shared .align 16 .s32 s_xs[128];\n"
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w4,    .param .u64 p_x,
    .param .u64 p_wScale,.param .u64 p_xScale,
    .param .u64 p_out,   .param .u64 p_bias,
    .param .u32 p_M,     .param .u32 p_K,
    .param .u32 p_mode
)
.maxntid 32, %d, 1
%s{
%s    .reg .pred %%p<4>, %%pR0, %%pR1, %%pAct, %%pb, %%pr, %%pF16;
    .reg .b16 %%h0, %%h1, %%hs0, %%hs1;
    .reg .b32 %%w0, %%w1, %%w2, %%w3, %%q0, %%q1, %%q2, %%q3, %%a0, %%a1, %%pk;
    .reg .b32 %%x0, %%x1, %%x2, %%x3, %%x4, %%x5, %%x6, %%x7;
    .reg .s32 %%dp0, %%dp1, %%dtmp, %%xsVal;
    .reg .u32 %%lane, %%wid, %%tidx, %%M, %%K, %%mode, %%kHalf, %%nGrp, %%kWords, %%gInP, %%kSub;
    .reg .u32 %%row0, %%row1, %%gBase, %%grp, %%i, %%u0;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pOut, %%pBias, %%sXBase, %%sXSBase;
    .reg .u64 %%off, %%addr, %%tmp64, %%rOff0, %%rOff1, %%sOff0, %%sOff1;
    .reg .f32 %%acc0, %%acc1, %%gs0, %%gs1, %%f0, %%xSc, %%bv, %%rv, %%tmp;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x];
    ld.param.u64 %%pwSc, [p_wScale]; ld.param.u64 %%pxSc, [p_xScale];
    ld.param.u64 %%pOut, [p_out]; ld.param.u64 %%pBias, [p_bias];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%mode, [p_mode];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shl.b32 %%u0, %%wid, 5; add.u32 %%tidx, %%u0, %%lane;
    shr.u32 %%kHalf, %%K, 1;
    shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%kWords, %%K, 2;
    shr.u32 %%gInP, %%lane, 2;
    and.b32 %%kSub, %%lane, 3;
`, cfg.Name, cfg.NWarps, minDir, smemDecl)

	if cfg.SmemX {
		fmt.Fprintf(b, `    mov.u64 %%sXBase, s_x; mov.u64 %%sXSBase, s_xs;
    mov.u32 %%i, %%tidx;
LMVW_LDX:
    setp.ge.u32 %%p0, %%i, %%kWords; @%%p0 bra LMVW_LDXS;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%px, %%off; ld.global.nc.b32 %%a0, [%%addr];
    add.u64 %%addr, %%sXBase, %%off; st.shared.b32 [%%addr], %%a0;
    add.u32 %%i, %%i, %d; bra LMVW_LDX;
LMVW_LDXS:
    mov.u32 %%i, %%tidx;
LMVW_LDXSL:
    setp.ge.u32 %%p0, %%i, %%nGrp; @%%p0 bra LMVW_SYNC;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pxSc, %%off; ld.global.nc.s32 %%dp0, [%%addr + 4096];
    add.u64 %%addr, %%sXSBase, %%off; st.shared.s32 [%%addr], %%dp0;
    add.u32 %%i, %%i, %d; bra LMVW_LDXSL;
LMVW_SYNC:
    bar.sync 0;
`, threads, threads)
	}

	fmt.Fprintf(b, `    mov.u32 %%u0, %%ctaid.x;
    mul.lo.u32 %%row0, %%u0, %d;
`, rowsPerCTA)

	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shl.b32 %u0, %wid, 1; add.u32 %row0, %row0, %u0;
    add.u32 %row1, %row0, 1;
    setp.lt.u32 %pR0, %row0, %M;
    setp.lt.u32 %pR1, %row1, %M;
    @!%pR0 bra LMVW_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf;
    mul.wide.u32 %rOff1, %row1, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mul.wide.u32 %sOff1, %row1, %nGrp; shl.b64 %sOff1, %sOff1, 1;
    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
`)
	} else {
		b.WriteString(`    add.u32 %row0, %row0, %wid;
    setp.lt.u32 %pR0, %row0, %M;
    @!%pR0 bra LMVW_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mov.f32 %acc0, 0f00000000;
`)
	}

	b.WriteString(`    mov.u32 %gBase, 0;
LMVW_K:
    add.u32 %grp, %gBase, %gInP;
    setp.lt.u32 %pAct, %grp, %nGrp;
    mov.s32 %dp0, 0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    mov.s32 %dp1, 0;\n")
	}
	b.WriteString(`    @!%pAct bra LMVW_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %i, %kSub, 5; add.u32 %u0, %u0, %i;
    cvt.u64.u32 %off, %u0;
`)
	if cfg.SmemX {
		b.WriteString(`    add.u64 %addr, %sXBase, %off;
    ld.shared.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    ld.shared.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];
`)
	} else {
		b.WriteString(`    add.u64 %addr, %px, %off;
    ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    ld.global.nc.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];
`)
	}
	b.WriteString(`    shl.b32 %u0, %grp, 6; shl.b32 %i, %kSub, 4; add.u32 %u0, %u0, %i; cvt.u64.u32 %tmp64, %u0;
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
	b.WriteString(`LMVW_SHFL:
    shfl.sync.bfly.b32 %dtmp, %dp0, 2, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp0, 1, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %dtmp, %dp1, 2, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp1, 1, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
`)
	}
	b.WriteString(`    setp.eq.and.u32 %p1, %kSub, 0, %pAct;
    @!%p1 bra LMVW_NEXTK;
`)
	if cfg.Unsigned {
		if cfg.SmemX {
			b.WriteString("    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %sXSBase, %off; ld.shared.s32 %xsVal, [%addr];\n")
		} else {
			b.WriteString("    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %xsVal, [%addr + 4096];\n")
		}
		b.WriteString("    sub.s32 %dp0, %dp0, %xsVal;\n")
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
	b.WriteString(`LMVW_NEXTK:
    add.u32 %gBase, %gBase, 8;
    setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra LMVW_K;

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
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra LMVW_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc];
    mul.f32 %acc0, %acc0, %xSc;
    setp.eq.u32 %pF16, %mode, 3;
    @%pF16 bra LMVW_F16;
    setp.ne.u64 %pb, %pBias, 0;
    setp.eq.u32 %pr, %mode, 1;
    mul.wide.u32 %off, %row0, 4;
    mov.f32 %bv, 0f00000000; @%pb add.u64 %addr, %pBias, %off; @%pb ld.global.nc.f32 %bv, [%addr];
    add.f32 %acc0, %acc0, %bv;
    add.u64 %addr, %pOut, %off;
    @%pr ld.global.f32 %rv, [%addr]; @%pr add.f32 %acc0, %acc0, %rv;
    st.global.f32 [%addr], %acc0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    @!%pR1 bra LMVW_EXIT;
    mul.f32 %acc1, %acc1, %xSc;
    mul.wide.u32 %off, %row1, 4;
    mov.f32 %bv, 0f00000000; @%pb add.u64 %addr, %pBias, %off; @%pb ld.global.nc.f32 %bv, [%addr];
    add.f32 %acc1, %acc1, %bv;
    add.u64 %addr, %pOut, %off;
    @%pr ld.global.f32 %rv, [%addr]; @%pr add.f32 %acc1, %acc1, %rv;
    st.global.f32 [%addr], %acc1;
`)
	}
	b.WriteString(`    bra LMVW_EXIT;
LMVW_F16:
    cvt.rn.f16.f32 %h0, %acc0;
    mul.wide.u32 %off, %row0, 2; add.u64 %addr, %pOut, %off;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    @!%pR1 st.global.b16 [%addr], %h0;
    @!%pR1 bra LMVW_EXIT;
    mul.f32 %acc1, %acc1, %xSc; cvt.rn.f16.f32 %h1, %acc1;
    mov.b32 %pk, {%h0, %h1}; st.global.b32 [%addr], %pk;
`)
	} else {
		b.WriteString("    st.global.b16 [%addr], %h0;\n")
	}
	b.WriteString(`LMVW_EXIT:
    ret;
}
`)
}

// EmitLabMatVecW4QKV emits a dedicated B=1 dp4a W4A8 Fused 1-Launch QKV kernel!
// Signature: (wq, wk, wv, sq, sk, sv, bq, bk, bv, x, xScale, dq, dk, dv, qDim, kvDim, K)
// Grid: (ceil((qDim + 2*kvDim) / (NWarps * NRowsPerWarp)), 1, 1), Block: (32, NWarps, 1).
// Requires qDim % rowsPerCTA == 0 && kvDim % rowsPerCTA == 0 && K <= 4096.
func EmitLabMatVecW4QKV(b *strings.Builder, targetSM int, cfg LabB1MatVecCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := cfg.NWarps * 32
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
    .shared .align 16 .b32 s_x[1024];
    .shared .align 16 .s32 s_xs[32];
    .reg .pred %%p<4>, %%pR0, %%pR1, %%pAct, %%pb, %%pQ, %%pK;
    .reg .b16 %%hs0, %%hs1;
    .reg .b32 %%w0, %%w1, %%w2, %%w3, %%q0, %%q1, %%q2, %%q3, %%a0, %%a1;
    .reg .b32 %%x0, %%x1, %%x2, %%x3, %%x4, %%x5, %%x6, %%x7;
    .reg .s32 %%dp0, %%dp1, %%dtmp, %%xsVal;
    .reg .u32 %%lane, %%wid, %%tidx, %%qDim, %%kvDim, %%qkDim, %%M, %%K, %%kHalf, %%nGrp, %%kWords, %%gInP, %%kSub;
    .reg .u32 %%gRowBase, %%rowBase, %%row0, %%row1, %%gBase, %%grp, %%i, %%u0;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pOut, %%pBias, %%sXBase, %%sXSBase;
    .reg .u64 %%off, %%addr, %%tmp64, %%rOff0, %%rOff1, %%sOff0, %%sOff1;
    .reg .f32 %%acc0, %%acc1, %%gs0, %%gs1, %%f0, %%xSc, %%bv, %%tmp;

    ld.param.u32 %%qDim, [p_qDim]; ld.param.u32 %%kvDim, [p_kvDim]; ld.param.u32 %%K, [p_K];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale];

    mov.u32 %%u0, %%ctaid.x; mul.lo.u32 %%gRowBase, %%u0, %d;
    add.u32 %%qkDim, %%qDim, %%kvDim;
    setp.lt.u32 %%pQ, %%gRowBase, %%qDim; @%%pQ bra LMQKV_SEL_Q;
    setp.lt.u32 %%pK, %%gRowBase, %%qkDim; @%%pK bra LMQKV_SEL_K;
    ld.param.u64 %%pw, [p_wv]; ld.param.u64 %%pwSc, [p_sv]; ld.param.u64 %%pBias, [p_bv]; ld.param.u64 %%pOut, [p_dv];
    sub.u32 %%rowBase, %%gRowBase, %%qkDim; mov.u32 %%M, %%kvDim; bra LMQKV_RUN;
LMQKV_SEL_K:
    ld.param.u64 %%pw, [p_wk]; ld.param.u64 %%pwSc, [p_sk]; ld.param.u64 %%pBias, [p_bk]; ld.param.u64 %%pOut, [p_dk];
    sub.u32 %%rowBase, %%gRowBase, %%qDim; mov.u32 %%M, %%kvDim; bra LMQKV_RUN;
LMQKV_SEL_Q:
    ld.param.u64 %%pw, [p_wq]; ld.param.u64 %%pwSc, [p_sq]; ld.param.u64 %%pBias, [p_bq]; ld.param.u64 %%pOut, [p_dq];
    mov.u32 %%rowBase, %%gRowBase; mov.u32 %%M, %%qDim;
LMQKV_RUN:
    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shl.b32 %%u0, %%wid, 5; add.u32 %%tidx, %%u0, %%lane;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7; shr.u32 %%kWords, %%K, 2;
    shr.u32 %%gInP, %%lane, 2; and.b32 %%kSub, %%lane, 3;

    mov.u64 %%sXBase, s_x; mov.u64 %%sXSBase, s_xs;
    mov.u32 %%i, %%tidx;
LMQKV_LDX:
    setp.ge.u32 %%p0, %%i, %%kWords; @%%p0 bra LMQKV_LDXS;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%px, %%off; ld.global.nc.b32 %%a0, [%%addr];
    add.u64 %%addr, %%sXBase, %%off; st.shared.b32 [%%addr], %%a0;
    add.u32 %%i, %%i, %d; bra LMQKV_LDX;
LMQKV_LDXS:
    setp.lt.u32 %%p0, %%tidx, %%nGrp;
    @%%p0 mul.wide.u32 %%off, %%tidx, 4;
    @%%p0 add.u64 %%addr, %%pxSc, %%off; @%%p0 ld.global.nc.s32 %%dp0, [%%addr + 4096];
    @%%p0 add.u64 %%addr, %%sXSBase, %%off; @%%p0 st.shared.s32 [%%addr], %%dp0;
    bar.sync 0;
`, cfg.Name, cfg.NWarps, minDir, rowsPerCTA, threads)

	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shl.b32 %u0, %wid, 1; add.u32 %row0, %rowBase, %u0;
    add.u32 %row1, %row0, 1;
    setp.lt.u32 %pR0, %row0, %M; setp.lt.u32 %pR1, %row1, %M;
    @!%pR0 bra LMQKV_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf; mul.wide.u32 %rOff1, %row1, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mul.wide.u32 %sOff1, %row1, %nGrp; shl.b64 %sOff1, %sOff1, 1;
    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
`)
	} else {
		b.WriteString(`    add.u32 %row0, %rowBase, %wid;
    setp.lt.u32 %pR0, %row0, %M; @!%pR0 bra LMQKV_EXIT;
    mul.wide.u32 %rOff0, %row0, %kHalf;
    mul.wide.u32 %sOff0, %row0, %nGrp; shl.b64 %sOff0, %sOff0, 1;
    mov.f32 %acc0, 0f00000000;
`)
	}

	b.WriteString(`    mov.u32 %gBase, 0;
LMQKV_K:
    add.u32 %grp, %gBase, %gInP;
    setp.lt.u32 %pAct, %grp, %nGrp;
    mov.s32 %dp0, 0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString("    mov.s32 %dp1, 0;\n")
	}
	b.WriteString(`    @!%pAct bra LMQKV_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %i, %kSub, 5; add.u32 %u0, %u0, %i;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sXBase, %off;
    ld.shared.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    ld.shared.v4.b32 {%x4, %x5, %x6, %x7}, [%addr + 16];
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
	b.WriteString(`LMQKV_SHFL:
    shfl.sync.bfly.b32 %dtmp, %dp0, 2, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp0, 1, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %dtmp, %dp1, 2, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp1, 1, 31, 0xffffffff; add.s32 %dp1, %dp1, %dtmp;
`)
	}
	b.WriteString(`    setp.eq.and.u32 %p1, %kSub, 0, %pAct;
    @!%p1 bra LMQKV_NEXTK;
`)
	if cfg.Unsigned {
		b.WriteString("    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %sXSBase, %off; ld.shared.s32 %xsVal, [%addr];\n    sub.s32 %dp0, %dp0, %xsVal;\n")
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
	b.WriteString(`LMQKV_NEXTK:
    add.u32 %gBase, %gBase, 8;
    setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra LMQKV_K;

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
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra LMQKV_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc];
    setp.ne.u64 %pb, %pBias, 0;
    mul.f32 %acc0, %acc0, %xSc;
    mul.wide.u32 %off, %row0, 4;
    mov.f32 %bv, 0f00000000; @%pb add.u64 %addr, %pBias, %off; @%pb ld.global.nc.f32 %bv, [%addr];
    add.f32 %acc0, %acc0, %bv;
    add.u64 %addr, %pOut, %off; st.global.f32 [%addr], %acc0;
`)
	if cfg.NRowsPerWarp == 2 {
		b.WriteString(`    @!%pR1 bra LMQKV_EXIT;
    mul.f32 %acc1, %acc1, %xSc;
    mul.wide.u32 %off, %row1, 4;
    mov.f32 %bv, 0f00000000; @%pb add.u64 %addr, %pBias, %off; @%pb ld.global.nc.f32 %bv, [%addr];
    add.f32 %acc1, %acc1, %bv;
    add.u64 %addr, %pOut, %off; st.global.f32 [%addr], %acc1;
`)
	}
	b.WriteString(`LMQKV_EXIT:
    ret;
}
`)
}

// ============================================================================
// Family I: B=32 Fused DualGateUp+SwiGLU 16x32 Reg-Direct & Lean TC 64x32 F16
// ============================================================================

type LabDualGU32Cfg struct {
	Name           string
	KSlices        int  // 2 (128 thr) or 4 (256 thr)
	UnsignedNibble bool // false = inline sign, true = xSum8
	MinCTA         int  // 0 or 2
}

// EmitLabDualGateUp32 emits a Fused Dual-GEMM Gate(W1)+Up(W3)+In-Register SwiGLU -> FP16 for B=17..32!
// Signature: (w1, w3, s1, s3, x, xScale, outF16, M, K, B)
// Grid: (1, ceil(M/16), 1), Block: (2*KSlices*32, 1, 1).
func EmitLabDualGateUp32(b *strings.Builder, targetSM int, cfg LabDualGU32Cfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	threads := 2 * cfg.KSlices * 32
	sredElems := threads * 8 // reused for Gate pass then Up pass!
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
    and.b32 %%warpN, %%wid, 1; shr.u32 %%warpK, %%wid, 1;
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
    setp.ge.u32 %%pg, %%grp, %%nGrp; @%%pg bra LDGU32_RED;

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

LDGU32_LOOP:
    // Load X half-0 once, compute W1 half-0 + W3 half-0, then load X half-1 once, compute W1 half-1 + W3 half-1!
    // Wait: to keep only 8 s32 accumulators (0 spills!), do W1 full group (H0+H1) OR hold X in L1 and do W1 then W3!
    // Since X (32*128=4KB) is L1-hot, doing W1 (reusing c0..c7) then W3 keeps regs <= 72!
`, cfg.Name, threads, minDir, sredElems)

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
    @%%pg bra LDGU32_LOOP;

LDGU32_RED:
    mov.u64 %%sBase, s_red;
    mul.wide.u32 %%off, %%tidx, 32; add.u64 %%addr, %%sBase, %%off;
    // Pass 1: reduce Gate (fg0..7)
    st.shared.v4.f32 [%%addr],      {%%fg0, %%fg1, %%fg2, %%fg3};
    st.shared.v4.f32 [%%addr + 16], {%%fg4, %%fg5, %%fg6, %%fg7};
    bar.sync 0;
    setp.eq.u32 %%pg, %%warpK, 0;
    @!%%pg bra LDGU32_UP;
    shl.b32 %%u0, %%warpN, 5; add.u32 %%u0, %%u0, %%lane;
    mul.wide.u32 %%off, %%u0, 32; add.u64 %%addr, %%sBase, %%off;
`, cfg.KSlices)
	for w := 1; w < cfg.KSlices; w++ {
		offB := w * 2048
		fmt.Fprintf(b, `    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%fg0, %%fg0, %%r0; add.f32 %%fg1, %%fg1, %%r1;
    add.f32 %%fg2, %%fg2, %%r2; add.f32 %%fg3, %%fg3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%fg4, %%fg4, %%r0; add.f32 %%fg5, %%fg5, %%r1;
    add.f32 %%fg6, %%fg6, %%r2; add.f32 %%fg7, %%fg7, %%r3;
`, offB, offB+16)
	}
	b.WriteString(`LDGU32_UP:
    bar.sync 0;
    // Pass 2: reduce Up (%fu0..7) reusing s_red!
    mul.wide.u32 %off, %tidx, 32; add.u64 %addr, %sBase, %off;
    st.shared.v4.f32 [%addr],      {%fu0, %fu1, %fu2, %fu3};
    st.shared.v4.f32 [%addr + 16], {%fu4, %fu5, %fu6, %fu7};
    bar.sync 0;
    setp.ne.u32 %pg, %warpK, 0; @%pg bra LDGU32_EXIT;
    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 32; add.u64 %addr, %sBase, %off;
`)
	for w := 1; w < cfg.KSlices; w++ {
		offB := w * 2048
		fmt.Fprintf(b, `    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%fu0, %%fu0, %%r0; add.f32 %%fu1, %%fu1, %%r1;
    add.f32 %%fu2, %%fu2, %%r2; add.f32 %%fu3, %%fu3, %%r3;
    ld.shared.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr + %d];
    add.f32 %%fu4, %%fu4, %%r0; add.f32 %%fu5, %%fu5, %%r1;
    add.f32 %%fu6, %%fu6, %%r2; add.f32 %%fu7, %%fu7, %%r3;
`, offB, offB+16)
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
		fmt.Fprintf(b, "    setp.ge.u32 %%pg, %s, %%M; @%%pg bra LDGU32_M%d_END;\n", rowReg, m)
		for k := 0; k < 4; k++ {
			idx := m*4 + k
			offT := (k/2)*8 + (k % 2)
			fmt.Fprintf(b, `    add.u32 %%u1, %%tt0, %d; setp.ge.u32 %%pg, %%u1, %%B; @%%pg bra LDGU32_S_%d_%d;
    mul.f32 %%fg%d, %%fg%d, %%xs%d; mul.f32 %%fu%d, %%fu%d, %%xs%d;
    neg.f32 %%e, %%fg%d; mul.f32 %%e, %%e, 0f3FB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e;
    mul.f32 %%f0, %%fg%d, %%sig; mul.f32 %%f0, %%f0, %%fu%d;
    cvt.rn.f16.f32 %%h0, %%f0;
    mad.lo.u32 %%u0, %%u1, %%M, %s; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
LDGU32_S_%d_%d:
`, offT, m, k, idx, idx, k, idx, idx, k, idx, idx, idx, rowReg, m, k)
		}
		fmt.Fprintf(b, "LDGU32_M%d_END:\n", m)
	}
	b.WriteString("LDGU32_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// Family J: Zero-SMEM Register-Cached SplitKAddRMSNormI8
// ============================================================================

type LabSplitKRNICfg struct {
	Name   string
	NWarps int // 4 or 8
	MinCTA int // 0 or 2
}

// EmitLabSplitKAddRMSNormI8 emits a Zero-SMEM register-cached splitk_add_rmsnorm_i8 (K<=4096 reg-cache + K>4096 fallback).
// Exact 10-param signature of splitk_add_rmsnorm_i8. Grid: (B, 1, 1), Block: (NWarps*32, 1, 1).
func EmitLabSplitKAddRMSNormI8(b *strings.Builder, _ int, cfg LabSplitKRNICfg) {
	threads := cfg.NWarps * 32
	maxIters := (4096/4 + threads - 1) / threads
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x,
    .param .u64 p_part,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u64 p_scale,
    .param .u32 p_B,
    .param .u32 p_K,
    .param .u32 p_splitK,
    .param .f32 p_eps,
    .param .u32 p_addOne
)
.maxntid %d, 1, 1
%s{
    .shared .align 16 .f32 smem[32];
    .reg .pred %%p<4>, %%pReg, %%pGrp;
    .reg .b16 %%h0, %%h1, %%h2, %%h3;
    .reg .b32 %%h01, %%h23, %%q<4>, %%pk, %%ones;
    .reg .s32 %%gsum, %%gtmp;
    .reg .u32 %%tidx, %%wid, %%lane, %%bidx, %%B, %%K, %%K4, %%nGrp, %%grp, %%splitK, %%addOne, %%i, %%s, %%u0;
    .reg .u64 %%px, %%ppart, %%pw, %%pout, %%psc, %%pxSum, %%sliceB, %%pCur, %%off, %%addr, %%sbase, %%saddr;
    .reg .f32 %%eps, %%ss, %%mx, %%tmp, %%invRms, %%one, %%scale, %%invS;
    .reg .f32 %%v0, %%v1, %%v2, %%v3, %%w0, %%w1, %%w2, %%w3, %%a0, %%a1, %%a2, %%a3, %%pv;
    .reg .f32 %%rv<%d>;

    ld.param.u64 %%px, [p_x]; ld.param.u64 %%ppart, [p_part]; ld.param.u64 %%pw, [p_w];
    ld.param.u64 %%pout, [p_out]; ld.param.u64 %%psc, [p_scale];
    ld.param.u32 %%B, [p_B]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%splitK, [p_splitK];
    ld.param.f32 %%eps, [p_eps]; ld.param.u32 %%addOne, [p_addOne];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31; mov.u32 %%bidx, %%ctaid.x;
    mul.wide.u32 %%off, %%bidx, %%K;
    shl.b64 %%addr, %%off, 2; add.u64 %%px, %%px, %%addr;
    shl.b64 %%addr, %%off, 1; add.u64 %%ppart, %%ppart, %%addr;
    add.u64 %%pout, %%pout, %%off;
    mul.wide.u32 %%sliceB, %%B, %%K; shl.b64 %%sliceB, %%sliceB, 1;
    shr.u32 %%K4, %%K, 2;
    shr.u32 %%nGrp, %%K, 7;
    and.b32 %%u0, %%K, 127; setp.eq.u32 %%pGrp, %%u0, 0;
    add.u64 %%pxSum, %%psc, 4096;
    mov.b32 %%ones, 0x01010101;
    mov.f32 %%one, 0f3F800000;
    setp.ne.u32 %%p2, %%addOne, 0;
    setp.le.u32 %%pReg, %%K, 4096;

    mov.f32 %%ss, 0f00000000; mov.f32 %%mx, 0f00000000;
    @!%%pReg bra LSKRN_P1_G;
`, cfg.Name, threads, minDir, maxIters*4)

	for it := 0; it < maxIters; it++ {
		r := it * 4
		fmt.Fprintf(b, `    add.u32 %%i, %%tidx, %d;
    setp.lt.u32 %%p0, %%i, %%K4; @!%%p0 bra LSKRN_R1_%d;
    mul.wide.u32 %%off, %%i, 16;
    add.u64 %%addr, %%px, %%off; ld.global.v4.f32 {%%v0, %%v1, %%v2, %%v3}, [%%addr];
    mul.wide.u32 %%addr, %%i, 8; add.u64 %%pCur, %%ppart, %%addr;
    mov.u32 %%s, 0;
LSKRN_SL_%d:
    setp.ge.u32 %%p1, %%s, %%splitK; @%%p1 bra LSKRN_SLD_%d;
    ld.global.v2.b32 {%%h01, %%h23}, [%%pCur];
    mov.b32 {%%h0, %%h1}, %%h01; mov.b32 {%%h2, %%h3}, %%h23;
    cvt.f32.f16 %%pv, %%h0; add.f32 %%v0, %%v0, %%pv;
    cvt.f32.f16 %%pv, %%h1; add.f32 %%v1, %%v1, %%pv;
    cvt.f32.f16 %%pv, %%h2; add.f32 %%v2, %%v2, %%pv;
    cvt.f32.f16 %%pv, %%h3; add.f32 %%v3, %%v3, %%pv;
    add.u64 %%pCur, %%pCur, %%sliceB;
    add.u32 %%s, %%s, 1; bra LSKRN_SL_%d;
LSKRN_SLD_%d:
    add.u64 %%addr, %%px, %%off; st.global.v4.f32 [%%addr], {%%v0, %%v1, %%v2, %%v3};
    add.u64 %%addr, %%pw, %%off; ld.global.nc.v4.f32 {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    fma.rn.f32 %%ss, %%v0, %%v0, %%ss; fma.rn.f32 %%ss, %%v1, %%v1, %%ss;
    fma.rn.f32 %%ss, %%v2, %%v2, %%ss; fma.rn.f32 %%ss, %%v3, %%v3, %%ss;
    @%%p2 add.f32 %%w0, %%w0, %%one; @%%p2 add.f32 %%w1, %%w1, %%one;
    @%%p2 add.f32 %%w2, %%w2, %%one; @%%p2 add.f32 %%w3, %%w3, %%one;
    mul.f32 %%rv%d, %%v0, %%w0; mul.f32 %%rv%d, %%v1, %%w1;
    mul.f32 %%rv%d, %%v2, %%w2; mul.f32 %%rv%d, %%v3, %%w3;
    abs.f32 %%a0, %%rv%d; abs.f32 %%a1, %%rv%d; abs.f32 %%a2, %%rv%d; abs.f32 %%a3, %%rv%d;
    max.f32 %%a0, %%a0, %%a1; max.f32 %%a2, %%a2, %%a3; max.f32 %%a0, %%a0, %%a2; max.f32 %%mx, %%mx, %%a0;
LSKRN_R1_%d:
`, it*threads, it, it, it, it, it, r, r+1, r+2, r+3, r, r+1, r+2, r+3, it)
	}
	fmt.Fprintf(b, `    bra LSKRN_P1_END;
LSKRN_P1_G:
    mov.u32 %%i, %%tidx;
LSKRN_P1_GL:
    setp.ge.u32 %%p0, %%i, %%K4; @%%p0 bra LSKRN_P1_END;
    mul.wide.u32 %%off, %%i, 16;
    add.u64 %%addr, %%px, %%off; ld.global.v4.f32 {%%v0, %%v1, %%v2, %%v3}, [%%addr];
    mul.wide.u32 %%addr, %%i, 8; add.u64 %%pCur, %%ppart, %%addr;
    mov.u32 %%s, 0;
LSKRN_GSL:
    setp.ge.u32 %%p1, %%s, %%splitK; @%%p1 bra LSKRN_GSLD;
    ld.global.v2.b32 {%%h01, %%h23}, [%%pCur];
    mov.b32 {%%h0, %%h1}, %%h01; mov.b32 {%%h2, %%h3}, %%h23;
    cvt.f32.f16 %%pv, %%h0; add.f32 %%v0, %%v0, %%pv;
    cvt.f32.f16 %%pv, %%h1; add.f32 %%v1, %%v1, %%pv;
    cvt.f32.f16 %%pv, %%h2; add.f32 %%v2, %%v2, %%pv;
    cvt.f32.f16 %%pv, %%h3; add.f32 %%v3, %%v3, %%pv;
    add.u64 %%pCur, %%pCur, %%sliceB;
    add.u32 %%s, %%s, 1; bra LSKRN_GSL;
LSKRN_GSLD:
    add.u64 %%addr, %%px, %%off; st.global.v4.f32 [%%addr], {%%v0, %%v1, %%v2, %%v3};
    add.u64 %%addr, %%pw, %%off; ld.global.nc.v4.f32 {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    fma.rn.f32 %%ss, %%v0, %%v0, %%ss; fma.rn.f32 %%ss, %%v1, %%v1, %%ss;
    fma.rn.f32 %%ss, %%v2, %%v2, %%ss; fma.rn.f32 %%ss, %%v3, %%v3, %%ss;
    @%%p2 add.f32 %%w0, %%w0, %%one; @%%p2 add.f32 %%w1, %%w1, %%one;
    @%%p2 add.f32 %%w2, %%w2, %%one; @%%p2 add.f32 %%w3, %%w3, %%one;
    mul.f32 %%v0, %%v0, %%w0; mul.f32 %%v1, %%v1, %%w1; mul.f32 %%v2, %%v2, %%w2; mul.f32 %%v3, %%v3, %%w3;
    abs.f32 %%a0, %%v0; abs.f32 %%a1, %%v1; abs.f32 %%a2, %%v2; abs.f32 %%a3, %%v3;
    max.f32 %%a0, %%a0, %%a1; max.f32 %%a2, %%a2, %%a3; max.f32 %%a0, %%a0, %%a2; max.f32 %%mx, %%mx, %%a0;
    add.u32 %%i, %%i, %d; bra LSKRN_P1_GL;
LSKRN_P1_END:
`, threads)
	warpReduceSumF32(b, "%ss", "%tmp")
	emitWarpMaxF32(b, "%mx", "%tmp")
	fmt.Fprintf(b, `    mov.u64 %%sbase, smem;
    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%saddr, %%sbase, %%off;
    @%%p0 st.shared.f32 [%%saddr], %%ss;
    @%%p0 st.shared.f32 [%%saddr + 64], %%mx;
    bar.sync 0;
    setp.eq.u32 %%p0, %%wid, 0; @!%%p0 bra LSKRN_WAIT;
    setp.lt.u32 %%p1, %%lane, %d; mov.f32 %%ss, 0f00000000; mov.f32 %%mx, 0f00000000;
    @%%p1 mul.wide.u32 %%off, %%lane, 4; @%%p1 add.u64 %%saddr, %%sbase, %%off;
    @%%p1 ld.shared.f32 %%ss, [%%saddr];
    @%%p1 ld.shared.f32 %%mx, [%%saddr + 64];
`, cfg.NWarps)
	warpReduceSumF32(b, "%ss", "%tmp")
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra LSKRN_WAIT;
    cvt.rn.f32.u32 %tmp, %K; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    setp.gt.f32 %p3, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p3 mul.f32 %tmp, %mx, %invRms;
    @%p3 div.rn.f32 %scale, %tmp, 0f42FE0000;
    @%p3 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%sbase], %invS;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %psc, %off; st.global.f32 [%addr], %scale;
LSKRN_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%sbase];
    @!%pReg bra LSKRN_WR_G;
`)
	for it := 0; it < maxIters; it++ {
		r := it * 4
		fmt.Fprintf(b, `    add.u32 %%i, %%tidx, %d;
    setp.ge.u32 %%p0, %%i, %%K4; @%%p0 bra LSKRN_R2_%d;
`, it*threads, it)
		emitPack4F32ToS8(b, fmt.Sprintf("%%rv%d", r), fmt.Sprintf("%%rv%d", r+1), fmt.Sprintf("%%rv%d", r+2), fmt.Sprintf("%%rv%d", r+3), "%invS", "%pk")
		b.WriteString("    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;\n")
		emitStoreXGroupSum32(b, fmt.Sprintf("LSKRN_GSR_%d", it))
		fmt.Fprintf(b, "LSKRN_R2_%d:\n", it)
	}
	b.WriteString(`    ret;
LSKRN_WR_G:
    mov.u32 %i, %tidx;
LSKRN_WR_GL:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra LSKRN_DONE;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %px, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pw, %off; ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    @%p2 add.f32 %w0, %w0, %one; @%p2 add.f32 %w1, %w1, %one;
    @%p2 add.f32 %w2, %w2, %one; @%p2 add.f32 %w3, %w3, %one;
    mul.f32 %v0, %v0, %w0; mul.f32 %v1, %v1, %w1; mul.f32 %v2, %v2, %w2; mul.f32 %v3, %v3, %w3;
`)
	emitPack4F32ToS8(b, "%v0", "%v1", "%v2", "%v3", "%invS", "%pk")
	b.WriteString("    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;\n")
	emitStoreXGroupSum32(b, "LSKRN_GSG")
	fmt.Fprintf(b, "    add.u32 %%i, %%i, %d; bra LSKRN_WR_GL;\nLSKRN_DONE:\n    ret;\n}\n", threads)
}

// ============================================================================
// Family K: pp512 Prefill 64x128 TC GEMM (MinCTA x SwizzleM Sweep)
// ============================================================================

type LabTC64x128Cfg struct {
	Name     string
	SwizzleM int // 0, 4, or 8
	MinCTA   int // 0 or 2
}

func EmitLabW4TC64x128F16(b *strings.Builder, targetSM int, cfg LabTC64x128Cfg) {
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
    .param .u64 p_w4,    .param .u64 p_x,
    .param .u64 p_wScale,.param .u64 p_xScale,
    .param .u64 p_out,   .param .u64 p_bias,
    .param .u32 p_M,     .param .u32 p_K,
    .param .u32 p_B,     .param .u32 p_mode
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
		sh := 2
		if cfg.SwizzleM == 8 {
			sh = 3
		}
		fmt.Fprintf(b, `    mov.u32 %%tt, %%nctaid.x;
    setp.le.u32 %%pg, %%tt, 1; @%%pg bra L128F_NOSWZ;
    mad.lo.u32 %%grp, %%u0, %%tt, %%u1;
    mov.u32 %%u0, %%nctaid.y;
    shl.b32 %%u1, %%tt, %d;
    div.u32 %%myRow0, %%grp, %%u1; rem.u32 %%myTok0, %%grp, %%u1;
    shl.b32 %%myRow, %%myRow0, %d;
    sub.u32 %%tt, %%u0, %%myRow; min.u32 %%tt, %%tt, %d;
    rem.u32 %%u1, %%myTok0, %%tt; add.u32 %%u0, %%myRow, %%u1;
    div.u32 %%u1, %%myTok0, %%tt;
L128F_NOSWZ:
`, sh, sh, cfg.SwizzleM)
	}
	b.WriteString("    shl.b32 %rowBase, %u0, 6; shl.b32 %tokBase, %u1, 7;\n")
	emitW4TC64x128Body(b, "L128F", 1, targetSM)
}

// ============================================================================
// Family L: TC-GQA Multi-Seq Attention Occupancy Sweep (.maxntid + .minnctapersm)
// ============================================================================

func EmitLabTCDecodeAttn(b *strings.Builder, targetSM int, name string, minCTA int) {
	var tmp strings.Builder
	emitTCDecodeAttnBody(&tmp, targetSM, false)
	s := tmp.String()
	s = strings.Replace(s, ".visible .entry attn_decode_multiseq_f16_tc(", ".visible .entry "+name+"(", 1)
	dir := "\n.maxntid 128, 1, 1\n"
	if minCTA > 0 {
		dir = fmt.Sprintf("\n.maxntid 128, 1, 1\n.minnctapersm %d\n", minCTA)
	}
	s = strings.Replace(s, "\n) {\n", "\n)"+dir+"{\n", 1)
	b.WriteString(s)
}
