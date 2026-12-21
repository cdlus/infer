package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Kernel Lab — Round 7 Original First-Principles Kernels (Families Z1-Z5)
//   Z1: B=1 Zero-Dead-Lane 8-Lane/Grp + Software-Pipelined + Reg/SMEM-Pinned-X
//       W4A8 dp4a MatVecs (Wo/W2, Fused QKV, Fused DualGateUp, Persistent LM-Head)
//   Z2: 32K FP8 Zero-SMEM 8-Lane Sub-Warp f16x2-Accum Overlapped-V FlashDecoding
//       (4 tokens/warp, 128-bit v4.b32 FP8 loads, Q & O pinned in f16x2 regs!)
//   Z3: 32K F16 Zero-SMEM 16-Lane Sub-Warp f16x2-Accum Pipelined FlashDecoding
//       (2 tokens/warp, Q & O pinned in 16+16 f16x2 regs, 0 ld.shared, 0 cvt!)
//   Z4: Ping-Pong Pipelined Flash-FFN 64x64 (24KB SMEM, 2 bar.sync/grp) &
//       Flash-FFN 64x128 for B=512/640 Prefill (2x weight reuse + fused SwiGLU)
//   Z5: Zero-SMEM KSlices=1 Multi-Row (64-128 rows/CTA) Register-Direct
//       DualGateUp+SwiGLU for B=8 & B=16 TreeVerify (0 barriers, 0 SMEM)
// ============================================================================

// ============================================================================
// FAMILY Z1a: B=1 8-Lane/Group (4 groups/step -> 0 dead lanes on K=2560,4096,9728)
//             + Optional 2-Stage Software-Pipelined W Prefetch + Multi-Row (Wo/W2)
// ============================================================================

type LabZ1MatVecCfg struct {
	Name         string
	NWarps       int  // 4 or 8
	NRowsPerWarp int  // 1, 2, or 4
	Pipe         bool // 2-stage software-pipelined W prefetch overlapped with dp4a+shfl
	Unsigned     bool // false = inline sign, true = xGroupSum
	MinCTA       int  // 0, 2, or 4
}

// EmitLabZ1MatVec emits a B=1 8-lane/group (4 groups/step, 100% active lanes on nGrp=20,32,76)
// W4A8 dp4a MatVec with optional 2-stage software pipelining and 1/2/4 rows per warp.
// Signature matches matvec_w4a8: (w4, x, wScale, xScale, out, bias, M, K, addMode)
// Grid: (ceil(M / (NWarps*NRowsPerWarp)), 1, 1), Block: (32, NWarps, 1).
func EmitLabZ1MatVec(b *strings.Builder, targetSM int, cfg LabZ1MatVecCfg) {
	sm80 := targetSM >= 80
	ldW := "ld.global.nc.v2.b32"
	if sm80 {
		ldW = "ld.global.nc.L2::256B.v2.b32"
	}
	rowsPerCTA := cfg.NWarps * cfg.NRowsPerWarp
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	nr := cfg.NRowsPerWarp
	if nr < 1 {
		nr = 1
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
    .param .u32 p_addMode
)
.maxntid 32, %d, 1
%s{
    .reg .pred %%p<4>, %%pR<4>, %%pAct, %%pNext, %%pAdd, %%pb;
    .reg .b16 %%hs<4>, %%nhs<4>;
    .reg .b32 %%w0_<2>, %%w1_<2>, %%w2_<2>, %%w3_<2>, %%nw0_<2>, %%nw1_<2>, %%nw2_<2>, %%nw3_<2>;
    .reg .b32 %%x<4>, %%nx<4>, %%a0, %%a1;
    .reg .s32 %%dp<4>, %%dtmp, %%xsVal;
    .reg .u32 %%lane, %%wid, %%M, %%K, %%kHalf, %%nGrp, %%addMode, %%gInP, %%kSub, %%rowBase, %%row<4>, %%gBase, %%grp, %%nG, %%u0, %%u1;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pOut, %%pBias, %%off, %%addr, %%tmp64, %%rOff<4>, %%sOff<4>;
    .reg .f32 %%acc<4>, %%gs<4>, %%f0, %%xSc, %%bv, %%tmp;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pOut, [p_out]; ld.param.u64 %%pBias, [p_bias];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%addMode, [p_addMode];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    mov.u32 %%u0, %%ctaid.x; mul.lo.u32 %%rowBase, %%u0, %d;
    mad.lo.u32 %%row0, %%wid, %d, %%rowBase;
    setp.lt.u32 %%pR0, %%row0, %%M;
    @!%%pR0 bra Z1MV_EXIT;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    // 8 lanes/group -> 4 groups per warp step (100%% active lanes on nGrp = 20, 32, 76!)
    shr.u32 %%gInP, %%lane, 3;   // 0..3
    and.b32 %%kSub, %%lane, 7;   // 0..7 (8B W4 = 16 weights, 16B X = 16 int8s)
    mul.wide.u32 %%rOff0, %%row0, %%kHalf;
    mul.wide.u32 %%sOff0, %%row0, %%nGrp; shl.b64 %%sOff0, %%sOff0, 1;
    mov.f32 %%acc0, 0f00000000;
`, cfg.Name, cfg.NWarps, minDir, rowsPerCTA, nr)

	for r := 1; r < nr; r++ {
		fmt.Fprintf(b, `    add.u32 %%row%d, %%row0, %d; setp.lt.u32 %%pR%d, %%row%d, %%M;
    mul.wide.u32 %%rOff%d, %%row%d, %%kHalf;
    mul.wide.u32 %%sOff%d, %%row%d, %%nGrp; shl.b64 %%sOff%d, %%sOff%d, 1;
    mov.f32 %%acc%d, 0f00000000;
`, r, r, r, r, r, r, r, r, r, r, r)
	}

	if cfg.Pipe {
		// Prologue: load first 4 groups (grp = gInP) into %nw / %nx / %nhs!
		b.WriteString(`    mov.u32 %gBase, 0;
    mov.u32 %grp, %gInP;
    setp.lt.u32 %pAct, %grp, %nGrp;
    @!%pAct bra Z1MV_PIPE_END;
    shl.b32 %u0, %grp, 7; shl.b32 %u1, %kSub, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %px, %off;
    ld.global.nc.v4.b32 {%nx0, %nx1, %nx2, %nx3}, [%addr];
    shl.b32 %u0, %grp, 6; shl.b32 %u1, %kSub, 3; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %grp, 2;
`)
		for r := 0; r < nr; r++ {
			pr := ""
			if r > 0 {
				pr = fmt.Sprintf("@%%pR%d ", r)
			}
			fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pw, %%rOff%d; %sadd.u64 %%addr, %%addr, %%tmp64; %s%s {%%nw%d_0, %%nw%d_1}, [%%addr];\n", pr, r, pr, pr, ldW, r, r)
			fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pwSc, %%sOff%d; %sadd.u64 %%addr, %%addr, %%off; %sld.global.nc.b16 %%nhs%d, [%%addr];\n", pr, r, pr, pr, r)
		}
		b.WriteString("Z1MV_PL:\n")
		// Copy prefetched stage -> active stage, then immediately issue NEXT stage loads BEFORE dp4a!
		b.WriteString("    mov.b32 %x0, %nx0; mov.b32 %x1, %nx1; mov.b32 %x2, %nx2; mov.b32 %x3, %nx3;\n")
		for r := 0; r < nr; r++ {
			fmt.Fprintf(b, "    mov.b32 %%w%d_0, %%nw%d_0; mov.b32 %%w%d_1, %%nw%d_1; mov.b16 %%hs%d, %%nhs%d;\n", r, r, r, r, r, r)
		}
		b.WriteString(`    add.u32 %nG, %grp, 4;
    setp.lt.u32 %pNext, %nG, %nGrp;
    @!%pNext bra Z1MV_PCOMP;
    shl.b32 %u0, %nG, 7; shl.b32 %u1, %kSub, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %px, %off;
    ld.global.nc.v4.b32 {%nx0, %nx1, %nx2, %nx3}, [%addr];
    shl.b32 %u0, %nG, 6; shl.b32 %u1, %kSub, 3; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %nG, 2;
`)
		for r := 0; r < nr; r++ {
			pr := ""
			if r > 0 {
				pr = fmt.Sprintf("@%%pR%d ", r)
			}
			fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pw, %%rOff%d; %sadd.u64 %%addr, %%addr, %%tmp64; %s%s {%%nw%d_0, %%nw%d_1}, [%%addr];\n", pr, r, pr, pr, ldW, r, r)
			fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pwSc, %%sOff%d; %sadd.u64 %%addr, %%addr, %%off; %sld.global.nc.b16 %%nhs%d, [%%addr];\n", pr, r, pr, pr, r)
		}
		b.WriteString("Z1MV_PCOMP:\n")
		for r := 0; r < nr; r++ {
			fmt.Fprintf(b, "    mov.s32 %%dp%d, 0;\n", r)
			for i := 0; i < 2; i++ {
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d_%d", r, i), false, cfg.Unsigned)
				fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a0, %%x%d, %%dp%d;\n", r, i*2, r)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d_%d", r, i), true, cfg.Unsigned)
				fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a1, %%x%d, %%dp%d;\n", r, i*2+1, r)
			}
			// 8-lane sub-warp reduction (xor 4, 2, 1)
			fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 4, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 2, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 1, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
`, r, r, r, r, r, r, r, r, r)
		}
		b.WriteString("    setp.eq.and.u32 %p1, %kSub, 0, %pAct;\n    @!%p1 bra Z1MV_PNEXT;\n")
		if cfg.Unsigned {
			b.WriteString("    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %xsVal, [%addr + 4096];\n")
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
		b.WriteString(`Z1MV_PNEXT:
    mov.u32 %grp, %nG;
    mov.pred %pAct, %pNext;
    add.u32 %gBase, %gBase, 4;
    setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra Z1MV_PL;
Z1MV_PIPE_END:
`)
	} else {
		// Non-pipelined 8-lane/group loop (lower regs -> higher occupancy!)
		b.WriteString("    mov.u32 %gBase, 0;\nZ1MV_KL:\n    add.u32 %grp, %gBase, %gInP; setp.lt.u32 %pAct, %grp, %nGrp;\n")
		for r := 0; r < nr; r++ {
			fmt.Fprintf(b, "    mov.s32 %%dp%d, 0;\n", r)
		}
		b.WriteString(`    @!%pAct bra Z1MV_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %u1, %kSub, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %px, %off;
    ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    shl.b32 %u0, %grp, 6; shl.b32 %u1, %kSub, 3; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %grp, 2;
`)
		for r := 0; r < nr; r++ {
			pr := ""
			if r > 0 {
				pr = fmt.Sprintf("@%%pR%d ", r)
			}
			fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pw, %%rOff%d; %sadd.u64 %%addr, %%addr, %%tmp64; %s%s {%%w%d_0, %%w%d_1}, [%%addr];\n", pr, r, pr, pr, ldW, r, r)
			fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pwSc, %%sOff%d; %sadd.u64 %%addr, %%addr, %%off; %sld.global.nc.b16 %%hs%d, [%%addr];\n", pr, r, pr, pr, r)
		}
		for r := 0; r < nr; r++ {
			for i := 0; i < 2; i++ {
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d_%d", r, i), false, cfg.Unsigned)
				fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a0, %%x%d, %%dp%d;\n", r, i*2, r)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d_%d", r, i), true, cfg.Unsigned)
				fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a1, %%x%d, %%dp%d;\n", r, i*2+1, r)
			}
		}
		b.WriteString("Z1MV_SHFL:\n")
		for r := 0; r < nr; r++ {
			fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 4, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 2, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 1, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
`, r, r, r, r, r, r, r, r, r)
		}
		b.WriteString("    setp.eq.and.u32 %p1, %kSub, 0, %pAct;\n    @!%p1 bra Z1MV_KN;\n")
		if cfg.Unsigned {
			b.WriteString("    mul.wide.u32 %off, %grp, 4; add.u64 %addr, %pxSc, %off; ld.global.nc.s32 %xsVal, [%addr + 4096];\n")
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
		b.WriteString("Z1MV_KN:\n    add.u32 %gBase, %gBase, 4; setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra Z1MV_KL;\n")
	}

	// Final reduction across the 4 group-leaders (lanes 0, 8, 16, 24 -> xor 16, 8)
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%tmp, %%acc%d, 16, 31, 0xffffffff; add.f32 %%acc%d, %%acc%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc%d,  8, 31, 0xffffffff; add.f32 %%acc%d, %%acc%d, %%tmp;
`, r, r, r, r, r, r)
	}
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra Z1MV_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc];
    setp.ne.u32 %pAdd, %addMode, 0;
    setp.ne.u64 %pb, %pBias, 0;
`)
	for r := 0; r < nr; r++ {
		if r > 0 {
			fmt.Fprintf(b, "    @!%%pR%d bra Z1MV_EXIT;\n", r)
		}
		fmt.Fprintf(b, `    mul.f32 %%acc%d, %%acc%d, %%xSc;
    mul.wide.u32 %%off, %%row%d, 4;
    @%%pb add.u64 %%addr, %%pBias, %%off; @%%pb ld.global.nc.f32 %%bv, [%%addr]; @%%pb add.f32 %%acc%d, %%acc%d, %%bv;
    add.u64 %%addr, %%pOut, %%off;
    @%%pAdd ld.global.f32 %%tmp, [%%addr]; @%%pAdd add.f32 %%acc%d, %%acc%d, %%tmp;
    st.global.f32 [%%addr], %%acc%d;
`, r, r, r, r, r, r, r, r)
	}
	b.WriteString("Z1MV_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY Z1b: B=1 8-Lane/Group + SMEM-Cached X Fused QKV (0 dead lanes on K=2560!)
// ============================================================================

type LabZ1QKVCfg struct {
	Name         string
	NWarps       int  // 4 or 8
	NRowsPerWarp int  // 1, 2, or 4
	SmemX        bool // Cache X (<= 4096B) once in SMEM per CTA!
	MinCTA       int  // 0, 2, or 4
}

func EmitLabZ1QKV(b *strings.Builder, targetSM int, cfg LabZ1QKVCfg) {
	sm80 := targetSM >= 80
	ldW := "ld.global.nc.v2.b32"
	if sm80 {
		ldW = "ld.global.nc.L2::256B.v2.b32"
	}
	nr := cfg.NRowsPerWarp
	rowsPerCTA := cfg.NWarps * nr
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	smemDecl := ""
	if cfg.SmemX {
		smemDecl = "    .shared .align 16 .b8 s_x[4096];\n"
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
%s    .reg .pred %%p<4>, %%pR<4>, %%pAct, %%pb, %%pQ, %%pK, %%pSx;
    .reg .b16 %%hs<4>;
    .reg .b32 %%w0_<2>, %%w1_<2>, %%w2_<2>, %%w3_<2>, %%x<4>, %%a0, %%a1;
    .reg .s32 %%dp<4>, %%dtmp;
    .reg .u32 %%lane, %%wid, %%tidx, %%qDim, %%kvDim, %%qkDim, %%M, %%K, %%kHalf, %%nGrp, %%gInP, %%kSub;
    .reg .u32 %%gRowBase, %%rowBase, %%row<4>, %%gBase, %%grp, %%u0, %%u1, %%i;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pOut, %%pBias, %%sXBase;
    .reg .u64 %%off, %%addr, %%tmp64, %%rOff<4>, %%sOff<4>;
    .reg .f32 %%acc<4>, %%gs<4>, %%f0, %%xSc, %%bv, %%tmp;

    ld.param.u32 %%qDim, [p_qDim]; ld.param.u32 %%kvDim, [p_kvDim]; ld.param.u32 %%K, [p_K];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shl.b32 %%u0, %%wid, 5; add.u32 %%tidx, %%u0, %%lane;
    mov.u32 %%u0, %%ctaid.x; mul.lo.u32 %%gRowBase, %%u0, %d;
    add.u32 %%qkDim, %%qDim, %%kvDim;
    setp.lt.u32 %%pQ, %%gRowBase, %%qDim; @%%pQ bra Z1QKV_Q;
    setp.lt.u32 %%pK, %%gRowBase, %%qkDim; @%%pK bra Z1QKV_K;
    ld.param.u64 %%pw, [p_wv]; ld.param.u64 %%pwSc, [p_sv]; ld.param.u64 %%pBias, [p_bv]; ld.param.u64 %%pOut, [p_dv];
    sub.u32 %%rowBase, %%gRowBase, %%qkDim; mov.u32 %%M, %%kvDim; bra Z1QKV_RUN;
Z1QKV_K:
    ld.param.u64 %%pw, [p_wk]; ld.param.u64 %%pwSc, [p_sk]; ld.param.u64 %%pBias, [p_bk]; ld.param.u64 %%pOut, [p_dk];
    sub.u32 %%rowBase, %%gRowBase, %%qDim; mov.u32 %%M, %%kvDim; bra Z1QKV_RUN;
Z1QKV_Q:
    ld.param.u64 %%pw, [p_wq]; ld.param.u64 %%pwSc, [p_sq]; ld.param.u64 %%pBias, [p_bq]; ld.param.u64 %%pOut, [p_dq];
    mov.u32 %%rowBase, %%gRowBase; mov.u32 %%M, %%qDim;
Z1QKV_RUN:
`, cfg.Name, cfg.NWarps, minDir, smemDecl, rowsPerCTA)

	if cfg.SmemX {
		b.WriteString(`    setp.le.u32 %pSx, %K, 4096;
    mov.u64 %sXBase, s_x;
    @!%pSx bra Z1QKV_SXD;
    shl.b32 %i, %tidx, 4;
Z1QKV_SXL:
    setp.ge.u32 %p0, %i, %K; @%p0 bra Z1QKV_SXD;
    cvt.u64.u32 %off, %i;
    add.u64 %addr, %px, %off; ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    add.u64 %addr, %sXBase, %off; st.shared.v4.b32 [%addr], {%x0, %x1, %x2, %x3};
`)
		fmt.Fprintf(b, "    add.u32 %%i, %%i, %d; bra Z1QKV_SXL;\nZ1QKV_SXD:\n    bar.sync 0;\n", cfg.NWarps*32*16)
	}

	fmt.Fprintf(b, `    mad.lo.u32 %%row0, %%wid, %d, %%rowBase;
    setp.lt.u32 %%pR0, %%row0, %%M; @!%%pR0 bra Z1QKV_EXIT;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 3; and.b32 %%kSub, %%lane, 7;
    mul.wide.u32 %%rOff0, %%row0, %%kHalf;
    mul.wide.u32 %%sOff0, %%row0, %%nGrp; shl.b64 %%sOff0, %%sOff0, 1;
    mov.f32 %%acc0, 0f00000000;
`, nr)
	for r := 1; r < nr; r++ {
		fmt.Fprintf(b, `    add.u32 %%row%d, %%row0, %d; setp.lt.u32 %%pR%d, %%row%d, %%M;
    mul.wide.u32 %%rOff%d, %%row%d, %%kHalf;
    mul.wide.u32 %%sOff%d, %%row%d, %%nGrp; shl.b64 %%sOff%d, %%sOff%d, 1;
    mov.f32 %%acc%d, 0f00000000;
`, r, r, r, r, r, r, r, r, r, r, r)
	}
	b.WriteString("    mov.u32 %gBase, 0;\nZ1QKV_KL:\n    add.u32 %grp, %gBase, %gInP; setp.lt.u32 %pAct, %grp, %nGrp;\n")
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, "    mov.s32 %%dp%d, 0;\n", r)
	}
	b.WriteString(`    @!%pAct bra Z1QKV_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %u1, %kSub, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0;
`)
	if cfg.SmemX {
		b.WriteString(`    @%pSx add.u64 %addr, %sXBase, %off; @%pSx ld.shared.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    @!%pSx add.u64 %addr, %px, %off; @!%pSx ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
`)
	} else {
		b.WriteString("    add.u64 %addr, %px, %off; ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];\n")
	}
	b.WriteString(`    shl.b32 %u0, %grp, 6; shl.b32 %u1, %kSub, 3; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %grp, 2;
`)
	for r := 0; r < nr; r++ {
		pr := ""
		if r > 0 {
			pr = fmt.Sprintf("@%%pR%d ", r)
		}
		fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pw, %%rOff%d; %sadd.u64 %%addr, %%addr, %%tmp64; %s%s {%%w%d_0, %%w%d_1}, [%%addr];\n", pr, r, pr, pr, ldW, r, r)
		fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pwSc, %%sOff%d; %sadd.u64 %%addr, %%addr, %%off; %sld.global.nc.b16 %%hs%d, [%%addr];\n", pr, r, pr, pr, r)
	}
	for r := 0; r < nr; r++ {
		for i := 0; i < 2; i++ {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d_%d", r, i), false, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a0, %%x%d, %%dp%d;\n", r, i*2, r)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d_%d", r, i), true, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a1, %%x%d, %%dp%d;\n", r, i*2+1, r)
		}
	}
	b.WriteString("Z1QKV_SHFL:\n")
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 4, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 2, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 1, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
`, r, r, r, r, r, r, r, r, r)
	}
	b.WriteString("    setp.eq.and.u32 %p1, %kSub, 0, %pAct;\n    @!%p1 bra Z1QKV_KN;\n")
	for r := 0; r < nr; r++ {
		pr := ""
		if r > 0 {
			pr = fmt.Sprintf("@%%pR%d ", r)
		}
		fmt.Fprintf(b, "    %scvt.f32.f16 %%gs%d, %%hs%d; %scvt.rn.f32.s32 %%f0, %%dp%d; %sfma.rn.f32 %%acc%d, %%f0, %%gs%d, %%acc%d;\n", pr, r, r, pr, r, pr, r, r, r)
	}
	b.WriteString("Z1QKV_KN:\n    add.u32 %gBase, %gBase, 4; setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra Z1QKV_KL;\n")
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%tmp, %%acc%d, 16, 31, 0xffffffff; add.f32 %%acc%d, %%acc%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc%d,  8, 31, 0xffffffff; add.f32 %%acc%d, %%acc%d, %%tmp;
`, r, r, r, r, r, r)
	}
	b.WriteString("    setp.ne.u32 %p0, %lane, 0; @%p0 bra Z1QKV_EXIT;\n    ld.global.nc.f32 %xSc, [%pxSc];\n    setp.ne.u64 %pb, %pBias, 0;\n")
	for r := 0; r < nr; r++ {
		if r > 0 {
			fmt.Fprintf(b, "    @!%%pR%d bra Z1QKV_EXIT;\n", r)
		}
		fmt.Fprintf(b, `    mul.f32 %%acc%d, %%acc%d, %%xSc;
    mul.wide.u32 %%off, %%row%d, 4;
    @%%pb add.u64 %%addr, %%pBias, %%off; @%%pb ld.global.nc.f32 %%bv, [%%addr]; @%%pb add.f32 %%acc%d, %%acc%d, %%bv;
    add.u64 %%addr, %%pOut, %%off; st.global.f32 [%%addr], %%acc%d;
`, r, r, r, r, r, r)
	}
	b.WriteString("Z1QKV_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY Z1c: B=1 8-Lane/Group + SMEM-Cached X DualGateUp+SwiGLU (0 dead lanes!)
// ============================================================================

type LabZ1DualGUCfg struct {
	Name         string
	NWarps       int  // 4 or 8
	NRowsPerWarp int  // 1 or 2
	SmemX        bool
	MinCTA       int
}

func EmitLabZ1DualGU(b *strings.Builder, targetSM int, cfg LabZ1DualGUCfg) {
	sm80 := targetSM >= 80
	ldW := "ld.global.nc.v2.b32"
	if sm80 {
		ldW = "ld.global.nc.L2::256B.v2.b32"
	}
	nr := cfg.NRowsPerWarp
	rowsPerCTA := cfg.NWarps * nr
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	smemDecl := ""
	if cfg.SmemX {
		smemDecl = "    .shared .align 16 .b8 s_x[4096];\n"
	}

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_out,
    .param .u32 p_M,   .param .u32 p_K
)
.maxntid 32, %d, 1
%s{
%s    .reg .pred %%p<4>, %%pR0, %%pR1, %%pAct, %%pSx;
    .reg .b16 %%h0, %%h1, %%hs0, %%hs1, %%hs2, %%hs3;
    .reg .b32 %%w0, %%w1, %%u0w, %%u1w, %%w2, %%w3, %%u2w, %%u3w, %%x<4>, %%a0, %%a1, %%pk;
    .reg .s32 %%dg0, %%du0, %%dg1, %%du1, %%dtmp;
    .reg .u32 %%lane, %%wid, %%tidx, %%M, %%K, %%kHalf, %%nGrp, %%gInP, %%kSub, %%rowBase, %%row0, %%row1, %%gBase, %%grp, %%u0, %%u1, %%i;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pOut, %%sXBase;
    .reg .u64 %%off, %%addr, %%tmp64, %%rOff0, %%rOff1, %%sOff0, %%sOff1;
    .reg .f32 %%ag0, %%au0, %%ag1, %%au1, %%gs0, %%gs1, %%f0, %%f1, %%e, %%sig, %%xSc, %%tmp;

    ld.param.u64 %%pw1, [p_w1]; ld.param.u64 %%pw3, [p_w3];
    ld.param.u64 %%ps1, [p_s1]; ld.param.u64 %%ps3, [p_s3];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pOut, [p_out];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shl.b32 %%u0, %%wid, 5; add.u32 %%tidx, %%u0, %%lane;
`, cfg.Name, cfg.NWarps, minDir, smemDecl)

	if cfg.SmemX {
		b.WriteString(`    setp.le.u32 %pSx, %K, 4096;
    mov.u64 %sXBase, s_x;
    @!%pSx bra Z1DGU_SXD;
    shl.b32 %i, %tidx, 4;
Z1DGU_SXL:
    setp.ge.u32 %p0, %i, %K; @%p0 bra Z1DGU_SXD;
    cvt.u64.u32 %off, %i;
    add.u64 %addr, %px, %off; ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    add.u64 %addr, %sXBase, %off; st.shared.v4.b32 [%addr], {%x0, %x1, %x2, %x3};
`)
		fmt.Fprintf(b, "    add.u32 %%i, %%i, %d; bra Z1DGU_SXL;\nZ1DGU_SXD:\n    bar.sync 0;\n", cfg.NWarps*32*16)
	}

	fmt.Fprintf(b, `    mov.u32 %%u0, %%ctaid.x; mul.lo.u32 %%rowBase, %%u0, %d;
    mad.lo.u32 %%row0, %%wid, %d, %%rowBase;
    setp.lt.u32 %%pR0, %%row0, %%M; @!%%pR0 bra Z1DGU_EXIT;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 3; and.b32 %%kSub, %%lane, 7;
    mul.wide.u32 %%rOff0, %%row0, %%kHalf;
    mul.wide.u32 %%sOff0, %%row0, %%nGrp; shl.b64 %%sOff0, %%sOff0, 1;
    mov.f32 %%ag0, 0f00000000; mov.f32 %%au0, 0f00000000;
`, rowsPerCTA, nr)
	if nr == 2 {
		b.WriteString(`    add.u32 %row1, %row0, 1; setp.lt.u32 %pR1, %row1, %M;
    mul.wide.u32 %rOff1, %row1, %kHalf;
    mul.wide.u32 %sOff1, %row1, %nGrp; shl.b64 %sOff1, %sOff1, 1;
    mov.f32 %ag1, 0f00000000; mov.f32 %au1, 0f00000000;
`)
	}
	b.WriteString("    mov.u32 %gBase, 0;\nZ1DGU_KL:\n    add.u32 %grp, %gBase, %gInP; setp.lt.u32 %pAct, %grp, %nGrp;\n    mov.s32 %dg0, 0; mov.s32 %du0, 0;\n")
	if nr == 2 {
		b.WriteString("    mov.s32 %dg1, 0; mov.s32 %du1, 0;\n")
	}
	b.WriteString(`    @!%pAct bra Z1DGU_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %u1, %kSub, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0;
`)
	if cfg.SmemX {
		b.WriteString(`    @%pSx add.u64 %addr, %sXBase, %off; @%pSx ld.shared.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    @!%pSx add.u64 %addr, %px, %off; @!%pSx ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
`)
	} else {
		b.WriteString("    add.u64 %addr, %px, %off; ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];\n")
	}
	fmt.Fprintf(b, `    shl.b32 %%u0, %%grp, 6; shl.b32 %%u1, %%kSub, 3; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%tmp64, %%u0;
    add.u64 %%off, %%rOff0, %%tmp64;
    add.u64 %%addr, %%pw1, %%off; %s {%%w0, %%w1}, [%%addr];
    add.u64 %%addr, %%pw3, %%off; %s {%%u0w, %%u1w}, [%%addr];
    mul.wide.u32 %%off, %%grp, 2; add.u64 %%addr, %%sOff0, %%off;
    add.u64 %%off, %%ps1, %%addr; ld.global.nc.b16 %%hs0, [%%off];
    add.u64 %%off, %%ps3, %%addr; ld.global.nc.b16 %%hs1, [%%off];
`, ldW, ldW)
	if nr == 2 {
		fmt.Fprintf(b, `    @%%pR1 add.u64 %%off, %%rOff1, %%tmp64;
    @%%pR1 add.u64 %%addr, %%pw1, %%off; @%%pR1 %s {%%w2, %%w3}, [%%addr];
    @%%pR1 add.u64 %%addr, %%pw3, %%off; @%%pR1 %s {%%u2w, %%u3w}, [%%addr];
    mul.wide.u32 %%off, %%grp, 2; @%%pR1 add.u64 %%addr, %%sOff1, %%off;
    @%%pR1 add.u64 %%off, %%ps1, %%addr; @%%pR1 ld.global.nc.b16 %%hs2, [%%off];
    @%%pR1 add.u64 %%off, %%ps3, %%addr; @%%pR1 ld.global.nc.b16 %%hs3, [%%off];
`, ldW, ldW)
	}
	for i := 0; i < 2; i++ {
		emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d", i), false, false)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dg0, %%a0, %%x%d, %%dg0;\n", i*2)
		emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d", i), true, false)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dg0, %%a1, %%x%d, %%dg0;\n", i*2+1)
		emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%u%dw", i), false, false)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%du0, %%a0, %%x%d, %%du0;\n", i*2)
		emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%u%dw", i), true, false)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%du0, %%a1, %%x%d, %%du0;\n", i*2+1)
		if nr == 2 {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d", i+2), false, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dg1, %%a0, %%x%d, %%dg1;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d", i+2), true, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dg1, %%a1, %%x%d, %%dg1;\n", i*2+1)
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%u%dw", i+2), false, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%du1, %%a0, %%x%d, %%du1;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%u%dw", i+2), true, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%du1, %%a1, %%x%d, %%du1;\n", i*2+1)
		}
	}
	b.WriteString(`Z1DGU_SHFL:
    shfl.sync.bfly.b32 %dtmp, %dg0, 4, 31, 0xffffffff; add.s32 %dg0, %dg0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dg0, 2, 31, 0xffffffff; add.s32 %dg0, %dg0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dg0, 1, 31, 0xffffffff; add.s32 %dg0, %dg0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du0, 4, 31, 0xffffffff; add.s32 %du0, %du0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du0, 2, 31, 0xffffffff; add.s32 %du0, %du0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du0, 1, 31, 0xffffffff; add.s32 %du0, %du0, %dtmp;
`)
	if nr == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %dtmp, %dg1, 4, 31, 0xffffffff; add.s32 %dg1, %dg1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dg1, 2, 31, 0xffffffff; add.s32 %dg1, %dg1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dg1, 1, 31, 0xffffffff; add.s32 %dg1, %dg1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du1, 4, 31, 0xffffffff; add.s32 %du1, %du1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du1, 2, 31, 0xffffffff; add.s32 %du1, %du1, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du1, 1, 31, 0xffffffff; add.s32 %du1, %du1, %dtmp;
`)
	}
	b.WriteString(`    setp.eq.and.u32 %p1, %kSub, 0, %pAct;
    @!%p1 bra Z1DGU_KN;
    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %dg0; fma.rn.f32 %ag0, %f0, %gs0, %ag0;
    cvt.rn.f32.s32 %f0, %du0; fma.rn.f32 %au0, %f0, %gs1, %au0;
`)
	if nr == 2 {
		b.WriteString(`    @%pR1 cvt.f32.f16 %gs0, %hs2; @%pR1 cvt.f32.f16 %gs1, %hs3;
    @%pR1 cvt.rn.f32.s32 %f0, %dg1; @%pR1 fma.rn.f32 %ag1, %f0, %gs0, %ag1;
    @%pR1 cvt.rn.f32.s32 %f0, %du1; @%pR1 fma.rn.f32 %au1, %f0, %gs1, %au1;
`)
	}
	b.WriteString(`Z1DGU_KN:
    add.u32 %gBase, %gBase, 4; setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra Z1DGU_KL;
    shfl.sync.bfly.b32 %tmp, %ag0, 16, 31, 0xffffffff; add.f32 %ag0, %ag0, %tmp;
    shfl.sync.bfly.b32 %tmp, %ag0,  8, 31, 0xffffffff; add.f32 %ag0, %ag0, %tmp;
    shfl.sync.bfly.b32 %tmp, %au0, 16, 31, 0xffffffff; add.f32 %au0, %au0, %tmp;
    shfl.sync.bfly.b32 %tmp, %au0,  8, 31, 0xffffffff; add.f32 %au0, %au0, %tmp;
`)
	if nr == 2 {
		b.WriteString(`    shfl.sync.bfly.b32 %tmp, %ag1, 16, 31, 0xffffffff; add.f32 %ag1, %ag1, %tmp;
    shfl.sync.bfly.b32 %tmp, %ag1,  8, 31, 0xffffffff; add.f32 %ag1, %ag1, %tmp;
    shfl.sync.bfly.b32 %tmp, %au1, 16, 31, 0xffffffff; add.f32 %au1, %au1, %tmp;
    shfl.sync.bfly.b32 %tmp, %au1,  8, 31, 0xffffffff; add.f32 %au1, %au1, %tmp;
`)
	}
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra Z1DGU_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc];
    mul.f32 %ag0, %ag0, %xSc; mul.f32 %au0, %au0, %xSc;
    neg.f32 %e, %ag0; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %f0, %ag0, %sig; mul.f32 %f0, %f0, %au0;
    cvt.rn.f16.f32 %h0, %f0;
    mul.wide.u32 %off, %row0, 2; add.u64 %addr, %pOut, %off;
`)
	if nr == 2 {
		b.WriteString(`    @!%pR1 st.global.b16 [%addr], %h0;
    @!%pR1 bra Z1DGU_EXIT;
    mul.f32 %ag1, %ag1, %xSc; mul.f32 %au1, %au1, %xSc;
    neg.f32 %e, %ag1; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %f1, %ag1, %sig; mul.f32 %f1, %f1, %au1;
    cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk, {%h0, %h1}; st.global.b32 [%addr], %pk;
`)
	} else {
		b.WriteString("    st.global.b16 [%addr], %h0;\n")
	}
	b.WriteString("Z1DGU_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY Z1d: B=1 Persistent W4A8 LM-Head + ArgMax with:
//   - 8 lanes/group (0 dead lanes on K=2560 -> 5 exact steps!)
//   - 100% SMEM-Pinned X (loaded ONCE per CTA across ALL 119 vocab rows!)
//   - 2 or 4 rows per warp (amortizes X & hides DRAM latency!)
// ============================================================================

type LabZ1LMHeadCfg struct {
	Name         string
	NWarps       int  // 8
	NRowsPerWarp int  // 2 or 4
	Unsigned     bool // false = inline sign, true = SMEM-pinned xGroupSum!
	MinCTA       int  // 2 or 4
}

func EmitLabZ1LMHead(b *strings.Builder, targetSM int, cfg LabZ1LMHeadCfg) {
	sm80 := targetSM >= 80
	ldW := "ld.global.nc.v2.b32"
	if sm80 {
		ldW = "ld.global.nc.L2::256B.v2.b32"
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
.maxntid 32, %d, 1
%s{
    .shared .align 16 .b8  s_x[4096];
    .shared .align 16 .s32 s_xs[32];
    .shared .align 16 .f32 s_bv[8];
    .shared .align 16 .u32 s_bi[8];
    .reg .pred %%p<4>, %%pR<4>, %%pAct, %%pSx;
    .reg .b16 %%hs<4>;
    .reg .b32 %%w0_<2>, %%w1_<2>, %%w2_<2>, %%w3_<2>, %%x<4>, %%a0, %%a1;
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
    mul.lo.u32 %%gw, %%cta, %d; add.u32 %%gw, %%gw, %%wid;
    mul.lo.u32 %%nWarps, %%nCTAs, %d;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 3; and.b32 %%kSub, %%lane, 7;
    mov.f32 %%bestV, 0fFF7FFFFF; mov.u32 %%bestI, 0;

    // Load X (and xGroupSum) ONCE per CTA into SMEM (reused across all ~120 vocab rows!)
    setp.le.u32 %%pSx, %%K, 4096;
    mov.u64 %%sXBase, s_x;
    mov.u64 %%sXsBase, s_xs;
    @!%%pSx bra Z1LM_SXD;
    shl.b32 %%i, %%tidx, 4;
Z1LM_SXL:
    setp.ge.u32 %%p0, %%i, %%K; @%%p0 bra Z1LM_SXS;
    cvt.u64.u32 %%off, %%i;
    add.u64 %%addr, %%px, %%off; ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%addr];
    add.u64 %%addr, %%sXBase, %%off; st.shared.v4.b32 [%%addr], {%%x0, %%x1, %%x2, %%x3};
    add.u32 %%i, %%i, %d; bra Z1LM_SXL;
Z1LM_SXS:
    setp.lt.u32 %%p0, %%tidx, %%nGrp;
    @%%p0 mul.wide.u32 %%off, %%tidx, 4; @%%p0 add.u64 %%addr, %%pxSc, %%off; @%%p0 ld.global.nc.s32 %%xsVal, [%%addr + 4096];
    @%%p0 add.u64 %%addr, %%sXsBase, %%off; @%%p0 st.shared.s32 [%%addr], %%xsVal;
Z1LM_SXD:
    bar.sync 0;

    mul.lo.u32 %%row0, %%gw, %d;
    mul.lo.u32 %%rowStep, %%nWarps, %d;
Z1LM_ROW:
    setp.ge.u32 %%p0, %%row0, %%V; @%%p0 bra Z1LM_RED;
    mul.wide.u32 %%rOff0, %%row0, %%kHalf;
    mul.wide.u32 %%sOff0, %%row0, %%nGrp; shl.b64 %%sOff0, %%sOff0, 1;
    mov.f32 %%acc0, 0f00000000;
`, cfg.Name, cfg.NWarps, minDir, cfg.NWarps, cfg.NWarps, cfg.NWarps*32*16, nr, nr)
	for r := 1; r < nr; r++ {
		fmt.Fprintf(b, `    add.u32 %%row%d, %%row0, %d; setp.lt.u32 %%pR%d, %%row%d, %%V;
    mul.wide.u32 %%rOff%d, %%row%d, %%kHalf;
    mul.wide.u32 %%sOff%d, %%row%d, %%nGrp; shl.b64 %%sOff%d, %%sOff%d, 1;
    mov.f32 %%acc%d, 0f00000000;
`, r, r, r, r, r, r, r, r, r, r, r)
	}
	b.WriteString("    mov.u32 %gBase, 0;\nZ1LM_KL:\n    add.u32 %grp, %gBase, %gInP; setp.lt.u32 %pAct, %grp, %nGrp;\n")
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, "    mov.s32 %%dp%d, 0;\n", r)
	}
	b.WriteString(`    @!%pAct bra Z1LM_SHFL;
    shl.b32 %u0, %grp, 7; shl.b32 %u1, %kSub, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0;
    @%pSx add.u64 %addr, %sXBase, %off; @%pSx ld.shared.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    @!%pSx add.u64 %addr, %px, %off; @!%pSx ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    shl.b32 %u0, %grp, 6; shl.b32 %u1, %kSub, 3; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %grp, 2;
`)
	for r := 0; r < nr; r++ {
		pr := ""
		if r > 0 {
			pr = fmt.Sprintf("@%%pR%d ", r)
		}
		fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pw, %%rOff%d; %sadd.u64 %%addr, %%addr, %%tmp64; %s%s {%%w%d_0, %%w%d_1}, [%%addr];\n", pr, r, pr, pr, ldW, r, r)
		fmt.Fprintf(b, "    %sadd.u64 %%addr, %%pwSc, %%sOff%d; %sadd.u64 %%addr, %%addr, %%off; %sld.global.nc.b16 %%hs%d, [%%addr];\n", pr, r, pr, pr, r)
	}
	for r := 0; r < nr; r++ {
		for i := 0; i < 2; i++ {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d_%d", r, i), false, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a0, %%x%d, %%dp%d;\n", r, i*2, r)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d_%d", r, i), true, cfg.Unsigned)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dp%d, %%a1, %%x%d, %%dp%d;\n", r, i*2+1, r)
		}
	}
	b.WriteString("Z1LM_SHFL:\n")
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 4, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 2, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
    shfl.sync.bfly.b32 %%dtmp, %%dp%d, 1, 31, 0xffffffff; add.s32 %%dp%d, %%dp%d, %%dtmp;
`, r, r, r, r, r, r, r, r, r)
	}
	b.WriteString("    setp.eq.and.u32 %p1, %kSub, 0, %pAct;\n    @!%p1 bra Z1LM_KN;\n")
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
	b.WriteString("Z1LM_KN:\n    add.u32 %gBase, %gBase, 4; setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra Z1LM_KL;\n")
	for r := 0; r < nr; r++ {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%tmp, %%acc%d, 16, 31, 0xffffffff; add.f32 %%acc%d, %%acc%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%acc%d,  8, 31, 0xffffffff; add.f32 %%acc%d, %%acc%d, %%tmp;
`, r, r, r, r, r, r)
		if r == 0 {
			b.WriteString("    setp.gt.f32 %p0, %acc0, %bestV; @%p0 mov.f32 %bestV, %acc0; @%p0 mov.u32 %bestI, %row0;\n")
		} else {
			fmt.Fprintf(b, "    setp.gt.and.f32 %%p0, %%acc%d, %%bestV, %%pR%d; @%%p0 mov.f32 %%bestV, %%acc%d; @%%p0 mov.u32 %%bestI, %%row%d;\n", r, r, r, r)
		}
	}
	fmt.Fprintf(b, `    add.u32 %%row0, %%row0, %%rowStep; bra Z1LM_ROW;
Z1LM_RED:
    setp.eq.u32 %%p0, %%lane, 0;
    mov.u64 %%addr, s_bv; @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%addr, %%addr, %%off; @%%p0 st.shared.f32 [%%addr], %%bestV;
    mov.u64 %%addr, s_bi; @%%p0 mul.wide.u32 %%off, %%wid, 4; @%%p0 add.u64 %%addr, %%addr, %%off; @%%p0 st.shared.u32 [%%addr], %%bestI;
    bar.sync 0;
    setp.ne.u32 %%p0, %%wid, 0; @%%p0 bra Z1LM_EXIT;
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
    setp.eq.u32 %%p0, %%lane, 0; @!%%p0 bra Z1LM_EXIT;
    mul.wide.u32 %%off, %%cta, 8; add.u64 %%addr, %%pOut, %%off;
    st.global.f32 [%%addr], %%bestV; st.global.u32 [%%addr + 4], %%bestI;
Z1LM_EXIT:
    ret;
}
`, cfg.NWarps)
}

// ============================================================================
// FAMILY Z2: 32K FP8 Zero-SMEM 8-Lane Sub-Warp f16x2-Accum Overlapped-V FlashDecoding
//   - 8 lanes/token (4 tokens/warp, 16 tokens/CTA) -> ONE 128-bit v4.b32 for K, ONE for V!
//   - Q (32 f16x2 regs) & O (32 f16x2 regs) 100% pinned in registers -> 0 SMEM in 32K loop!
//   - Exact Power-of-2 FP16 overflow guard (l > 128 -> m += 4, l *= 0.0625, o *= 0.0625)!
//   - Only 3 butterfly shuffles (xor 4, 2, 1) per dot product & 0 cvt.f32.f16 on V!
// ============================================================================

type LabZ2FP8Sub8Cfg struct {
	Name   string
	MinCTA int // 0, 4, or 5
}

func EmitLabZ2FP8Sub8(b *strings.Builder, targetSM int, cfg LabZ2FP8Sub8Cfg) {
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
    // Epilogue-only s_red: 16 sub-warps x 528B = 8,448B (reused sequentially across g=0..gCnt-1!)
    .shared .align 16 .b8 s_red[8448];
    .reg .pred %%p<5>, %%pD, %%pD4, %%pNoWrap, %%pSparse, %%pVal, %%pG<4>, %%pGT<4>, %%pOv;
    .reg .b16 %%hd0, %%hd1, %%fp8_h0, %%fp8_h1;
    .reg .b32 %%q0_<8>, %%q1_<8>, %%q2_<8>, %%q3_<8>;
    .reg .b32 %%oh0_<8>, %%oh1_<8>, %%oh2_<8>, %%oh3_<8>;
    .reg .b32 %%kw<4>, %%vw<4>, %%hk<8>, %%hv<8>, %%hAcc, %%hSc, %%hShr;
    .reg .u32 %%lane, %%wid, %%subW, %%subL, %%ctaX, %%sp, %%nSplits, %%nQ, %%nKV, %%hd, %%maxSeq, %%win, %%budgetPages;
    .reg .u32 %%seqLen, %%actToks, %%kvStart, %%tot, %%perS, %%tStart, %%tEnd, %%tBase, %%gqa, %%gTiles, %%kvh, %%gTile, %%qh0, %%gCnt;
    .reg .u32 %%slot, %%dIdx, %%dIdx4, %%t, %%i, %%u0, %%u1, %%pg, %%inPg, %%fp8_u0, %%fp8_u1, %%fp8_u2;
    .reg .u64 %%pkc, %%pvc, %%pks, %%pvs, %%myPages, %%sRedBase, %%sAddr, %%kvRowStride, %%hOff, %%off, %%addr;
    .reg .f32 %%scale, %%kSc, %%vSc, %%scK, %%v0, %%v1, %%k0, %%k1, %%k2, %%k3, %%tmp;
    .reg .f32 %%m<4>, %%l<4>, %%dot<4>, %%eN<4>, %%mNew, %%eO0, %%eN0m;

    ld.param.u64 %%pkc, [p_kc]; ld.param.u64 %%pvc, [p_vc];
    ld.param.u64 %%pks, [p_ks]; ld.param.u64 %%pvs, [p_vs];
    ld.param.u32 %%nQ, [p_nQ]; ld.param.u32 %%nKV, [p_nKV]; ld.param.u32 %%hd, [p_hd];
    ld.param.u32 %%maxSeq, [p_maxSeq]; ld.param.u32 %%win, [p_win]; ld.param.u32 %%nSplits, [p_nSplits];
    ld.param.u32 %%budgetPages, [p_budgetPages];
    ld.param.f32 %%scale, [p_scale];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shr.u32 %%subW, %%lane, 3;   // 0..3 (4 tokens/warp!)
    and.b32 %%subL, %%lane, 7;   // 0..7 (16 elems/lane = 128-bit v4.b32 FP8 load!)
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
    @!%%pSparse bra Z2F8_RNG;
    ld.param.u64 %%off, [p_activeToks];
    ld.global.u32 %%actToks, [%%off];
    setp.gt.u32 %%p0, %%actToks, 0;
    @!%%p0 setp.ne.u32 %%pSparse, 0, 0;
    @!%%p0 bra Z2F8_RNG;
    mov.u32 %%kvStart, 0; mov.u32 %%tot, %%actToks; mov.u32 %%u0, %%actToks;
    mul.wide.u32 %%off, %%kvh, %%budgetPages; shl.b64 %%off, %%off, 2;
    add.u64 %%myPages, %%addr, %%off;
Z2F8_RNG:
    add.u32 %%u1, %%tot, %%nSplits; sub.u32 %%u1, %%u1, 1; div.u32 %%perS, %%u1, %%nSplits;
    mad.lo.u32 %%tStart, %%sp, %%perS, %%kvStart;
    add.u32 %%tEnd, %%tStart, %%perS; min.u32 %%tEnd, %%tEnd, %%u0;
    setp.le.u32 %%pNoWrap, %%tEnd, %%maxSeq;

    shl.b32 %%dIdx, %%subL, 4;   // 0, 16, ..., 112 (16 FP8 elems/lane)
    setp.lt.u32 %%pD, %%dIdx, %%hd;
    shl.b32 %%dIdx4, %%lane, 2;  // 0, 4, ..., 124 (4 elems/lane for final epilogue)
    setp.lt.u32 %%pD4, %%dIdx4, %%hd;

    // Load ALL 4 GQA Q-heads directly into 32 f16x2 registers (0 SMEM reads in loop!)
    ld.param.u64 %%sRedBase, [p_q];
`, cfg.Name, minDir)

	for g := 0; g < 4; g++ {
		if g == 0 {
			b.WriteString("    @!%pD bra Z2F8_QEND;\n")
		} else {
			fmt.Fprintf(b, "    @!%%pG%d bra Z2F8_QEND;\n", g)
		}
		fmt.Fprintf(b, "    add.u32 %%u0, %%qh0, %d; mad.lo.u32 %%u0, %%u0, %%hd, %%dIdx; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%sRedBase, %%off;\n", g)
		for k := 0; k < 4; k++ {
			fmt.Fprintf(b, "    ld.global.nc.v4.f32 {%%k0, %%k1, %%k2, %%k3}, [%%addr + %d];\n", k*16)
			if targetSM < 89 {
				b.WriteString("    mul.f32 %k0, %k0, 0f41800000; mul.f32 %k1, %k1, 0f41800000; mul.f32 %k2, %k2, 0f41800000; mul.f32 %k3, %k3, 0f41800000;\n")
			}
			fmt.Fprintf(b, "    cvt.rn.f16.f32 %%hd0, %%k0; cvt.rn.f16.f32 %%hd1, %%k1; mov.b32 %%q%d_%d, {%%hd0, %%hd1};\n", g, k*2)
			fmt.Fprintf(b, "    cvt.rn.f16.f32 %%hd0, %%k2; cvt.rn.f16.f32 %%hd1, %%k3; mov.b32 %%q%d_%d, {%%hd0, %%hd1};\n", g, k*2+1)
		}
	}
	b.WriteString(`Z2F8_QEND:
    mul.wide.u32 %kvRowStride, %nKV, %hd;
    mad.lo.u32 %u0, %kvh, %hd, %dIdx; cvt.u64.u32 %hOff, %u0;
    mov.b32 %hShr, 0x2C002C00; // (0.0625, 0.0625) exact power-of-2 shift!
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
		b.WriteString("    mul.f32 %scale, %scale, 0f41B8AA3B;\n") // 16 * log2(e)
	} else {
		b.WriteString("    mul.f32 %scale, %scale, 0f3FB8AA3B;\n") // log2(e)
	}

	b.WriteString(`    // Main 8-lane sub-warp loop: 4 warps x 4 tokens/warp = 16 tokens/step, 128-bit v4.b32 FP8 loads!
    shl.b32 %u0, %wid, 2; add.u32 %tBase, %tStart, %u0;
Z2F8_L:
    setp.ge.u32 %p0, %tBase, %tEnd; @%p0 bra Z2F8_M;
    add.u32 %t, %tBase, %subW;
    setp.lt.u32 %pVal, %t, %tEnd;
    mov.u32 %slot, %t;
    @!%pVal bra Z2F8_SLOK;
    @%pSparse bra Z2F8_SP;
    @%pNoWrap bra Z2F8_SLOK;
    rem.u32 %slot, %t, %maxSeq;
    bra Z2F8_SLOK;
Z2F8_SP:
    shr.u32 %pg, %t, 5; and.b32 %inPg, %t, 31;
    mul.wide.u32 %off, %pg, 4; add.u64 %addr, %myPages, %off;
    ld.global.nc.u32 %u0, [%addr];
    shl.b32 %u0, %u0, 5; or.b32 %slot, %u0, %inPg;
Z2F8_SLOK:
    mov.f32 %kSc, 0f00000000; mov.f32 %vSc, 0f00000000;
    mov.b32 %kw0, 0; mov.b32 %kw1, 0; mov.b32 %kw2, 0; mov.b32 %kw3, 0;
    mov.b32 %vw0, 0; mov.b32 %vw1, 0; mov.b32 %vw2, 0; mov.b32 %vw3, 0;
    @!%pVal bra Z2F8_UK;
    mad.lo.u32 %u0, %slot, %nKV, %kvh;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pks, %off; ld.global.nc.f32 %kSc, [%addr];
    add.u64 %addr, %pvs, %off; ld.global.nc.f32 %vSc, [%addr];
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    @%pD add.u64 %addr, %pkc, %off; @%pD ` + kvLd + `.v4.b32 {%kw0, %kw1, %kw2, %kw3}, [%addr];
    @%pD add.u64 %addr, %pvc, %off; @%pD ` + kvLd + `.v4.b32 {%vw0, %vw1, %vw2, %vw3}, [%addr];
Z2F8_UK:
`)
	for k := 0; k < 4; k++ {
		emitUnpack4E4M3Fast(b, targetSM, fmt.Sprintf("%%hk%d", k*2), fmt.Sprintf("%%hk%d", k*2+1), fmt.Sprintf("%%kw%d", k))
	}
	b.WriteString("    mul.f32 %scK, %scale, %kSc;\n")
	if targetSM < 89 {
		b.WriteString("    mul.f32 %vSc, %vSc, 0f43800000;\n") // vSc * 256.0
	}

	// Q*K dot (8 fma.rn.f16x2 per head, ZERO ld.shared!) + 3-step 8-lane reduction + online softmax!
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra Z2F8_VACC;\n", g)
		}
		fmt.Fprintf(b, "    mul.rn.f16x2 %%hAcc, %%q%d_0, %%hk0;\n", g)
		for k := 1; k < 8; k++ {
			fmt.Fprintf(b, "    fma.rn.f16x2 %%hAcc, %%q%d_%d, %%hk%d, %%hAcc;\n", g, k, k)
		}
		fmt.Fprintf(b, `    mov.b32 {%%hd0, %%hd1}, %%hAcc;
    cvt.f32.f16 %%v0, %%hd0; cvt.f32.f16 %%v1, %%hd1;
    add.f32 %%dot%d, %%v0, %%v1;
    @!%%pD mov.f32 %%dot%d, 0f00000000;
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
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}

	b.WriteString("Z2F8_VACC:\n    @!%pD bra Z2F8_N;\n")
	for k := 0; k < 4; k++ {
		emitUnpack4E4M3Fast(b, targetSM, fmt.Sprintf("%%hv%d", k*2), fmt.Sprintf("%%hv%d", k*2+1), fmt.Sprintf("%%vw%d", k))
	}
	// Pre-pack vSc into %hAcc once for the pGT branch (eNew=1.0 -> add hv * vSc)
	b.WriteString("    cvt.rn.f16.f32 %hd0, %vSc; mov.b32 %hAcc, {%hd0, %hd0};\n")
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra Z2F8_N;\n", g)
		}
		fmt.Fprintf(b, "    @%%pGT%d bra Z2F8_VGT%d;\n", g, g)
		// !pGT: oh += (eN * vSc) * hv
		fmt.Fprintf(b, "    mul.f32 %%tmp, %%eN%d, %%vSc; cvt.rn.f16.f32 %%hd0, %%tmp; mov.b32 %%hSc, {%%hd0, %%hd0};\n", g)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    fma.rn.f16x2 %%oh%d_%d, %%hSc, %%hv%d, %%oh%d_%d;\n", g, k, k, g, k)
		}
		fmt.Fprintf(b, "    bra Z2F8_OV%d;\nZ2F8_VGT%d:\n", g, g)
		// pGT: oh = oh * eN + vSc * hv (2 ops, zero cvt.f32.f16!)
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%hd0, %%eN%d; mov.b32 %%hSc, {%%hd0, %%hd0};\n", g)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d_%d, %%oh%d_%d, %%hSc; fma.rn.f16x2 %%oh%d_%d, %%hAcc, %%hv%d, %%oh%d_%d;\n", g, k, g, k, g, k, k, g, k)
		}
		// Exact Power-of-2 FP16 overflow guard: if l > 128.0 -> m += 4.0, l *= 0.0625, oh *= 0.0625
		fmt.Fprintf(b, `Z2F8_OV%d:
    setp.gt.f32 %%pOv, %%l%d, 0f43000000;
    @!%%pOv bra Z2F8_VD%d;
    add.f32 %%m%d, %%m%d, 0f40800000;
    mul.f32 %%l%d, %%l%d, 0f3D800000;
`, g, g, g, g, g, g, g)
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d_%d, %%oh%d_%d, %%hShr;\n", g, k, g, k)
		}
		fmt.Fprintf(b, "Z2F8_VD%d:\n", g)
	}

	b.WriteString(`Z2F8_N:
    add.u32 %tBase, %tBase, 16; bra Z2F8_L;

Z2F8_M:
    // Epilogue: sequentially merge 16 sub-warps per Q-head via s_red[16 x 528B] (0% overhead at 32K!)
    mov.u64 %sRedBase, s_red;
    shl.b32 %u0, %wid, 2; add.u32 %u0, %u0, %subW; // mySubIdx 0..15
    mul.wide.u32 %off, %u0, 528; add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %subL, 0;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra Z2F8_EXIT;\n", g)
		}
		// Convert log2-domain m_g -> ln-domain (m * ln(2)) and store (m, l, oh[16] as f32) to s_red[mySubIdx]
		fmt.Fprintf(b, `    setp.gt.f32 %%p1, %%l%d, 0f00000000;
    @%%p1 mul.f32 %%m%d, %%m%d, 0f3F317218;
    @%%p0 st.shared.f32 [%%sAddr], %%m%d;
    @%%p0 st.shared.f32 [%%sAddr + 4], %%l%d;
    @!%%pD bra Z2F8_EW%d;
    mul.wide.u32 %%off, %%dIdx, 4; add.u64 %%addr, %%sAddr, 16; add.u64 %%addr, %%addr, %%off;
`, g, g, g, g, g, g)
		for k := 0; k < 4; k++ {
			fmt.Fprintf(b, `    mov.b32 {%%hd0, %%hd1}, %%oh%d_%d; cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    mov.b32 {%%hd0, %%hd1}, %%oh%d_%d; cvt.f32.f16 %%k2, %%hd0; cvt.f32.f16 %%k3, %%hd1;
    st.shared.v4.f32 [%%addr + %d], {%%k0, %%k1, %%k2, %%k3};
`, g, k*2, g, k*2+1, k*16)
		}
		fmt.Fprintf(b, `Z2F8_EW%d:
    bar.sync 0;
    // Warp 0 reduces all 16 sub-warp partials (32 lanes x 4 elems = 128 dims!) and writes partOut[qh0+g, sp]
    setp.ne.u32 %%p1, %%wid, 0; @%%p1 bra Z2F8_ED%d;
    mov.f32 %%mNew, 0fFF7FFFFF; mov.f32 %%eO0, 0f00000000;
    mov.f32 %%k0, 0f00000000; mov.f32 %%k1, 0f00000000; mov.f32 %%k2, 0f00000000; mov.f32 %%k3, 0f00000000;
    mov.u32 %%i, 0;
Z2F8_ML%d:
    setp.ge.u32 %%p1, %%i, 16; @%%p1 bra Z2F8_MW%d;
    mul.wide.u32 %%off, %%i, 528; add.u64 %%addr, %%sRedBase, %%off;
    ld.shared.f32 %%v0, [%%addr]; ld.shared.f32 %%v1, [%%addr + 4];
    setp.le.f32 %%p2, %%v1, 0f00000000; @%%p2 bra Z2F8_MN%d;
    mov.f32 %%dot0, 0f00000000; mov.f32 %%dot1, 0f00000000; mov.f32 %%dot2, 0f00000000; mov.f32 %%dot3, 0f00000000;
    @%%pD4 mul.wide.u32 %%off, %%dIdx4, 4; @%%pD4 add.u64 %%addr, %%addr, 16; @%%pD4 add.u64 %%addr, %%addr, %%off;
    @%%pD4 ld.shared.v4.f32 {%%dot0, %%dot1, %%dot2, %%dot3}, [%%addr];
    setp.le.f32 %%p3, %%eO0, 0f00000000;
    @%%p3 mov.f32 %%mNew, %%v0; @%%p3 mov.f32 %%eO0, %%v1;
    @%%p3 mov.f32 %%k0, %%dot0; @%%p3 mov.f32 %%k1, %%dot1; @%%p3 mov.f32 %%k2, %%dot2; @%%p3 mov.f32 %%k3, %%dot3;
    @%%p3 bra Z2F8_MN%d;
    max.f32 %%scK, %%mNew, %%v0;
    sub.f32 %%tmp, %%mNew, %%scK; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eN0m, %%tmp;
    sub.f32 %%tmp, %%v0, %%scK;   mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%kSc, %%tmp;
    mul.f32 %%k0, %%k0, %%eN0m; fma.rn.f32 %%k0, %%dot0, %%kSc, %%k0;
    mul.f32 %%k1, %%k1, %%eN0m; fma.rn.f32 %%k1, %%dot1, %%kSc, %%k1;
    mul.f32 %%k2, %%k2, %%eN0m; fma.rn.f32 %%k2, %%dot2, %%kSc, %%k2;
    mul.f32 %%k3, %%k3, %%eN0m; fma.rn.f32 %%k3, %%dot3, %%kSc, %%k3;
    mul.f32 %%eO0, %%eO0, %%eN0m; fma.rn.f32 %%eO0, %%v1, %%kSc, %%eO0;
    mov.f32 %%mNew, %%scK;
Z2F8_MN%d:
    add.u32 %%i, %%i, 1; bra Z2F8_ML%d;
Z2F8_MW%d:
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
Z2F8_ED%d:
    bar.sync 0;
`, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString("Z2F8_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY Z3: 32K F16 Zero-SMEM 16-Lane Sub-Warp f16x2-Accum FlashDecoding
//   - Q pinned in 16 f16x2 regs, O accumulated in 16 f16x2 regs (0 ld.shared, 0 cvt.f32.f16!)
//   - Optional 2-stage K/V software pipeline (Pipe=true)
//   - Only ~72 regs -> fits .minnctapersm 4 / 5 / 6 -> splits=20 wave-exact!
// ============================================================================

type LabZ3F16Sub16Cfg struct {
	Name   string
	Pipe   bool
	MinCTA int // 4 or 5
}

func EmitLabZ3F16Sub16(b *strings.Builder, targetSM int, cfg LabZ3F16Sub16Cfg) {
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
    .shared .align 16 .b8 s_red[4224]; // 8 sub-warps x 528B (reused per head in epilogue!)
    .reg .pred %%p<5>, %%pD, %%pD4, %%pNoWrap, %%pSparse, %%pVal, %%pNVal, %%pG<4>, %%pGT<4>, %%pOv;
    .reg .b16 %%hd0, %%hd1;
    .reg .b32 %%q0_<4>, %%q1_<4>, %%q2_<4>, %%q3_<4>;
    .reg .b32 %%oh0_<4>, %%oh1_<4>, %%oh2_<4>, %%oh3_<4>;
    .reg .b32 %%hk<4>, %%hv<4>, %%nhk<4>, %%nhv<4>, %%hAcc, %%hSc, %%hShr;
    .reg .u32 %%lane, %%wid, %%subW, %%subL, %%ctaX, %%sp, %%nSplits, %%nQ, %%nKV, %%hd, %%maxSeq, %%win, %%budgetPages;
    .reg .u32 %%seqLen, %%actToks, %%kvStart, %%tot, %%perS, %%tStart, %%tEnd, %%tBase, %%gqa, %%gTiles, %%kvh, %%gTile, %%qh0, %%gCnt;
    .reg .u32 %%slot, %%dIdx, %%dIdx4, %%t, %%i, %%u0, %%u1, %%pg, %%inPg;
    .reg .u64 %%pkc, %%pvc, %%myPages, %%sRedBase, %%sAddr, %%kvRowStride, %%hOff, %%off, %%addr;
    .reg .f32 %%scale, %%v0, %%v1, %%k0, %%k1, %%k2, %%k3, %%tmp;
    .reg .f32 %%m<4>, %%l<4>, %%dot<4>, %%eN<4>, %%mNew, %%eO0, %%eN0m, %%scK, %%kSc;

    ld.param.u64 %%pkc, [p_kc]; ld.param.u64 %%pvc, [p_vc];
    ld.param.u32 %%nQ, [p_nQ]; ld.param.u32 %%nKV, [p_nKV]; ld.param.u32 %%hd, [p_hd];
    ld.param.u32 %%maxSeq, [p_maxSeq]; ld.param.u32 %%win, [p_win]; ld.param.u32 %%nSplits, [p_nSplits];
    ld.param.u32 %%budgetPages, [p_budgetPages];
    ld.param.f32 %%scale, [p_scale];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shr.u32 %%subW, %%lane, 4;   // 0 or 1 (2 tokens/warp)
    and.b32 %%subL, %%lane, 15;  // 0..15 (8 f16 elems/lane = 128-bit v4.b32)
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
    @!%%pSparse bra Z3F16_RNG;
    ld.param.u64 %%off, [p_activeToks];
    ld.global.u32 %%actToks, [%%off];
    setp.gt.u32 %%p0, %%actToks, 0;
    @!%%p0 setp.ne.u32 %%pSparse, 0, 0;
    @!%%p0 bra Z3F16_RNG;
    mov.u32 %%kvStart, 0; mov.u32 %%tot, %%actToks; mov.u32 %%u0, %%actToks;
    mul.wide.u32 %%off, %%kvh, %%budgetPages; shl.b64 %%off, %%off, 2;
    add.u64 %%myPages, %%addr, %%off;
Z3F16_RNG:
    add.u32 %%u1, %%tot, %%nSplits; sub.u32 %%u1, %%u1, 1; div.u32 %%perS, %%u1, %%nSplits;
    mad.lo.u32 %%tStart, %%sp, %%perS, %%kvStart;
    add.u32 %%tEnd, %%tStart, %%perS; min.u32 %%tEnd, %%tEnd, %%u0;
    setp.le.u32 %%pNoWrap, %%tEnd, %%maxSeq;

    shl.b32 %%dIdx, %%subL, 3;   // 0, 8, ..., 120
    setp.lt.u32 %%pD, %%dIdx, %%hd;
    shl.b32 %%dIdx4, %%lane, 2;
    setp.lt.u32 %%pD4, %%dIdx4, %%hd;

    // Pin ALL 4 GQA Q-heads in 16 f16x2 registers -> ZERO ld.shared in 32K loop!
    ld.param.u64 %%sRedBase, [p_q];
`, cfg.Name, minDir)

	for g := 0; g < 4; g++ {
		if g == 0 {
			b.WriteString("    @!%pD bra Z3F16_QEND;\n")
		} else {
			fmt.Fprintf(b, "    @!%%pG%d bra Z3F16_QEND;\n", g)
		}
		fmt.Fprintf(b, "    add.u32 %%u0, %%qh0, %d; mad.lo.u32 %%u0, %%u0, %%hd, %%dIdx; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%sRedBase, %%off;\n", g)
		for k := 0; k < 2; k++ {
			fmt.Fprintf(b, `    ld.global.nc.v4.f32 {%%k0, %%k1, %%k2, %%k3}, [%%addr + %d];
    cvt.rn.f16.f32 %%hd0, %%k0; cvt.rn.f16.f32 %%hd1, %%k1; mov.b32 %%q%d_%d, {%%hd0, %%hd1};
    cvt.rn.f16.f32 %%hd0, %%k2; cvt.rn.f16.f32 %%hd1, %%k3; mov.b32 %%q%d_%d, {%%hd0, %%hd1};
`, k*16, g, k*2, g, k*2+1)
		}
	}
	b.WriteString(`Z3F16_QEND:
    mul.wide.u32 %kvRowStride, %nKV, %hd; shl.b64 %kvRowStride, %kvRowStride, 1;
    mad.lo.u32 %u0, %kvh, %hd, %dIdx; mul.wide.u32 %hOff, %u0, 2;
    mov.b32 %hShr, 0x2C002C00; // (0.0625, 0.0625)
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %m1, 0fFF7FFFFF; mov.f32 %l1, 0f00000000;
    mov.f32 %m2, 0fFF7FFFFF; mov.f32 %l2, 0f00000000;
    mov.f32 %m3, 0fFF7FFFFF; mov.f32 %l3, 0f00000000;
    mul.f32 %scale, %scale, 0f3FB8AA3B; // log2(e)
`)
	for g := 0; g < 4; g++ {
		for k := 0; k < 4; k++ {
			fmt.Fprintf(b, "    mov.b32 %%oh%d_%d, 0;\n", g, k)
		}
	}

	emitSlotLoad := func(lbl, tReg, valPred, dstK, dstV string) {
		fmt.Fprintf(b, `    setp.lt.u32 %s, %s, %%tEnd;
    mov.b32 %s0, 0; mov.b32 %s1, 0; mov.b32 %s2, 0; mov.b32 %s3, 0;
    mov.b32 %s0, 0; mov.b32 %s1, 0; mov.b32 %s2, 0; mov.b32 %s3, 0;
    and.pred %%p1, %s, %%pD;
    @!%%p1 bra %s_D;
    mov.u32 %%slot, %s;
    @%%pSparse bra %s_SP;
    @%%pNoWrap bra %s_LD;
    rem.u32 %%slot, %s, %%maxSeq;
    bra %s_LD;
%s_SP:
    shr.u32 %%pg, %s, 5; and.b32 %%inPg, %s, 31;
    mul.wide.u32 %%off, %%pg, 4; add.u64 %%addr, %%myPages, %%off;
    ld.global.nc.u32 %%u0, [%%addr];
    shl.b32 %%u0, %%u0, 5; or.b32 %%slot, %%u0, %%inPg;
%s_LD:
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;
    add.u64 %%addr, %%pkc, %%off; %s.v4.b32 {%s0, %s1, %s2, %s3}, [%%addr];
    add.u64 %%addr, %%pvc, %%off; %s.v4.b32 {%s0, %s1, %s2, %s3}, [%%addr];
%s_D:
`, valPred, tReg, dstK, dstK, dstK, dstK, dstV, dstV, dstV, dstV, valPred, lbl, tReg, lbl, lbl, tReg, lbl, lbl, tReg, tReg, lbl, kvLd, dstK, dstK, dstK, dstK, kvLd, dstV, dstV, dstV, dstV, lbl)
	}

	b.WriteString("    shl.b32 %u0, %wid, 1; add.u32 %tBase, %tStart, %u0;\n")
	if cfg.Pipe {
		b.WriteString("    setp.ge.u32 %p0, %tBase, %tEnd; @%p0 bra Z3F16_M;\n    add.u32 %t, %tBase, %subW;\n")
		emitSlotLoad("Z3P0", "%t", "%pNVal", "%nhk", "%nhv")
		b.WriteString(`Z3F16_L:
    mov.b32 %hk0, %nhk0; mov.b32 %hk1, %nhk1; mov.b32 %hk2, %nhk2; mov.b32 %hk3, %nhk3;
    mov.b32 %hv0, %nhv0; mov.b32 %hv1, %nhv1; mov.b32 %hv2, %nhv2; mov.b32 %hv3, %nhv3;
    mov.pred %pVal, %pNVal;
    add.u32 %tBase, %tBase, 8;
    add.u32 %t, %tBase, %subW;
`)
		emitSlotLoad("Z3P1", "%t", "%pNVal", "%nhk", "%nhv")
	} else {
		b.WriteString("Z3F16_L:\n    setp.ge.u32 %p0, %tBase, %tEnd; @%p0 bra Z3F16_M;\n    add.u32 %t, %tBase, %subW;\n")
		emitSlotLoad("Z3NP", "%t", "%pVal", "%hk", "%hv")
	}

	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra Z3F16_VA;\n", g)
		}
		fmt.Fprintf(b, `    mul.rn.f16x2 %%hAcc, %%q%d_0, %%hk0;
    fma.rn.f16x2 %%hAcc, %%q%d_1, %%hk1, %%hAcc;
    fma.rn.f16x2 %%hAcc, %%q%d_2, %%hk2, %%hAcc;
    fma.rn.f16x2 %%hAcc, %%q%d_3, %%hk3, %%hAcc;
    mov.b32 {%%hd0, %%hd1}, %%hAcc;
    cvt.f32.f16 %%v0, %%hd0; cvt.f32.f16 %%v1, %%hd1;
    add.f32 %%dot%d, %%v0, %%v1;
    @!%%pD mov.f32 %%dot%d, 0f00000000;
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 8, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 4, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 2, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    shfl.sync.bfly.b32 %%tmp, %%dot%d, 1, 31, 0xffffffff; add.f32 %%dot%d, %%dot%d, %%tmp;
    mul.f32 %%dot%d, %%dot%d, %%scale;
    setp.gt.and.f32 %%pGT%d, %%dot%d, %%m%d, %%pVal;
    @%%pGT%d sub.f32 %%tmp, %%m%d, %%dot%d;
    @!%%pGT%d sub.f32 %%tmp, %%dot%d, %%m%d;
    ex2.approx.f32 %%eN%d, %%tmp;
    @!%%pVal mov.f32 %%eN%d, 0f00000000;
    @%%pGT%d mov.f32 %%m%d, %%dot%d;
    @%%pGT%d fma.rn.f32 %%l%d, %%l%d, %%eN%d, 0f3F800000;
    @!%%pGT%d add.f32 %%l%d, %%l%d, %%eN%d;
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString("Z3F16_VA:\n    @!%pD bra Z3F16_N;\n")
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra Z3F16_N;\n", g)
		}
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%hd0, %%eN%d; mov.b32 %%hSc, {%%hd0, %%hd0};\n    @%%pGT%d bra Z3F16_VGT%d;\n", g, g, g)
		for k := 0; k < 4; k++ {
			fmt.Fprintf(b, "    fma.rn.f16x2 %%oh%d_%d, %%hSc, %%hv%d, %%oh%d_%d;\n", g, k, k, g, k)
		}
		fmt.Fprintf(b, "    bra Z3F16_OV%d;\nZ3F16_VGT%d:\n", g, g)
		for k := 0; k < 4; k++ {
			fmt.Fprintf(b, "    fma.rn.f16x2 %%oh%d_%d, %%oh%d_%d, %%hSc, %%hv%d;\n", g, k, g, k, k)
		}
		fmt.Fprintf(b, `Z3F16_OV%d:
    setp.gt.f32 %%pOv, %%l%d, 0f43000000;
    @!%%pOv bra Z3F16_VD%d;
    add.f32 %%m%d, %%m%d, 0f40800000;
    mul.f32 %%l%d, %%l%d, 0f3D800000;
    mul.rn.f16x2 %%oh%d_0, %%oh%d_0, %%hShr;
    mul.rn.f16x2 %%oh%d_1, %%oh%d_1, %%hShr;
    mul.rn.f16x2 %%oh%d_2, %%oh%d_2, %%hShr;
    mul.rn.f16x2 %%oh%d_3, %%oh%d_3, %%hShr;
Z3F16_VD%d:
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	if cfg.Pipe {
		b.WriteString("Z3F16_N:\n    setp.lt.u32 %p0, %tBase, %tEnd; @%p0 bra Z3F16_L;\n")
	} else {
		b.WriteString("Z3F16_N:\n    add.u32 %tBase, %tBase, 8; bra Z3F16_L;\n")
	}

	// Epilogue: 8 sub-warps per CTA merged via s_red[8 x 528B]
	b.WriteString(`Z3F16_M:
    mov.u64 %sRedBase, s_red;
    shl.b32 %u0, %wid, 1; add.u32 %u0, %u0, %subW; // 0..7
    mul.wide.u32 %off, %u0, 528; add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %subL, 0;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra Z3F16_EXIT;\n", g)
		}
		fmt.Fprintf(b, `    setp.gt.f32 %%p1, %%l%d, 0f00000000;
    @%%p1 mul.f32 %%m%d, %%m%d, 0f3F317218;
    @%%p0 st.shared.f32 [%%sAddr], %%m%d;
    @%%p0 st.shared.f32 [%%sAddr + 4], %%l%d;
    @!%%pD bra Z3F16_EW%d;
    mul.wide.u32 %%off, %%dIdx, 4; add.u64 %%addr, %%sAddr, 16; add.u64 %%addr, %%addr, %%off;
    mov.b32 {%%hd0, %%hd1}, %%oh%d_0; cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    mov.b32 {%%hd0, %%hd1}, %%oh%d_1; cvt.f32.f16 %%k2, %%hd0; cvt.f32.f16 %%k3, %%hd1;
    st.shared.v4.f32 [%%addr], {%%k0, %%k1, %%k2, %%k3};
    mov.b32 {%%hd0, %%hd1}, %%oh%d_2; cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    mov.b32 {%%hd0, %%hd1}, %%oh%d_3; cvt.f32.f16 %%k2, %%hd0; cvt.f32.f16 %%k3, %%hd1;
    st.shared.v4.f32 [%%addr + 16], {%%k0, %%k1, %%k2, %%k3};
Z3F16_EW%d:
    bar.sync 0;
    setp.ne.u32 %%p1, %%wid, 0; @%%p1 bra Z3F16_ED%d;
    mov.f32 %%mNew, 0fFF7FFFFF; mov.f32 %%eO0, 0f00000000;
    mov.f32 %%k0, 0f00000000; mov.f32 %%k1, 0f00000000; mov.f32 %%k2, 0f00000000; mov.f32 %%k3, 0f00000000;
    mov.u32 %%i, 0;
Z3F16_ML%d:
    setp.ge.u32 %%p1, %%i, 8; @%%p1 bra Z3F16_MW%d;
    mul.wide.u32 %%off, %%i, 528; add.u64 %%addr, %%sRedBase, %%off;
    ld.shared.f32 %%v0, [%%addr]; ld.shared.f32 %%v1, [%%addr + 4];
    setp.le.f32 %%p2, %%v1, 0f00000000; @%%p2 bra Z3F16_MN%d;
    mov.f32 %%dot0, 0f00000000; mov.f32 %%dot1, 0f00000000; mov.f32 %%dot2, 0f00000000; mov.f32 %%dot3, 0f00000000;
    @%%pD4 mul.wide.u32 %%off, %%dIdx4, 4; @%%pD4 add.u64 %%addr, %%addr, 16; @%%pD4 add.u64 %%addr, %%addr, %%off;
    @%%pD4 ld.shared.v4.f32 {%%dot0, %%dot1, %%dot2, %%dot3}, [%%addr];
    setp.le.f32 %%p3, %%eO0, 0f00000000;
    @%%p3 mov.f32 %%mNew, %%v0; @%%p3 mov.f32 %%eO0, %%v1;
    @%%p3 mov.f32 %%k0, %%dot0; @%%p3 mov.f32 %%k1, %%dot1; @%%p3 mov.f32 %%k2, %%dot2; @%%p3 mov.f32 %%k3, %%dot3;
    @%%p3 bra Z3F16_MN%d;
    max.f32 %%scK, %%mNew, %%v0;
    sub.f32 %%tmp, %%mNew, %%scK; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eN0m, %%tmp;
    sub.f32 %%tmp, %%v0, %%scK;   mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%kSc, %%tmp;
    mul.f32 %%k0, %%k0, %%eN0m; fma.rn.f32 %%k0, %%dot0, %%kSc, %%k0;
    mul.f32 %%k1, %%k1, %%eN0m; fma.rn.f32 %%k1, %%dot1, %%kSc, %%k1;
    mul.f32 %%k2, %%k2, %%eN0m; fma.rn.f32 %%k2, %%dot2, %%kSc, %%k2;
    mul.f32 %%k3, %%k3, %%eN0m; fma.rn.f32 %%k3, %%dot3, %%kSc, %%k3;
    mul.f32 %%eO0, %%eO0, %%eN0m; fma.rn.f32 %%eO0, %%v1, %%kSc, %%eO0;
    mov.f32 %%mNew, %%scK;
Z3F16_MN%d:
    add.u32 %%i, %%i, 1; bra Z3F16_ML%d;
Z3F16_MW%d:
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
Z3F16_ED%d:
    bar.sync 0;
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString("Z3F16_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY Z4: Ping-Pong Pipelined Flash-FFN 64x64 (24KB SMEM, 2 bar.sync/grp!)
//   - s_W0 (+0, 8KB), s_W1 (+8192, 8KB), s_X (+16384, 8KB) = 24KB (2 CTAs/SM!)
//   - Overlaps W3[grp] DRAM load with W1[grp] TC MMA, and W1[grp+1]+X[grp+1]
//     DRAM load with W3[grp] TC MMA! Cuts bar.sync from 4 -> 2 per K-group!
// ============================================================================

type LabZ4FlashFFNPipeCfg struct {
	Name   string
	MinCTA int // 0 or 2
}

func EmitLabZ4FlashFFNPipe64x64(b *strings.Builder, targetSM int, cfg LabZ4FlashFFNPipeCfg) {
	sm80 := targetSM >= 80
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	ldW4 := "ld.global.nc.v2.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v2.b32"
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_out,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid 256, 1, 1
%s{
    // 24KB SMEM: s_W0 (+0, 8KB), s_W1 (+8192, 8KB), s_X (+16384, 8KB) -> 2 CTAs/SM on T4!
    .shared .align 128 .b32 s_buf[6144];
    .reg .pred %%pg;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%q0, %%q1, %%rw<4>, %%rx<8>;
    .reg .s32 %%c<16>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok;
    .reg .u32 %%M, %%K, %%B, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%w1Row, %%w3Row, %%xRow, %%s1P0, %%s1P1, %%s3P0, %%s3P1;
    .reg .f32 %%fg<16>, %%fu<16>, %%gs0, %%gs1, %%xs0, %%xs1, %%f0, %%e, %%sig;

    ld.param.u64 %%pw1, [p_w1]; ld.param.u64 %%pw3, [p_w3];
    ld.param.u64 %%ps1, [p_s1]; ld.param.u64 %%ps3, [p_s3];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pout, [p_out];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    shr.u32 %%warpM, %%wid, 1; and.b32 %%warpN, %%wid, 1;
    shr.u32 %%lx, %%tidx, 2; and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4; shl.b32 %%lcW4B, %%lc, 3;
    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;

    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, 6;
    mov.u32 %%u1, %%ctaid.x; shl.b32 %%tokBase, %%u1, 6;
    sub.u32 %%u0, %%M, 1; add.u32 %%ldRow, %%rowBase, %%lx; min.u32 %%ldRow, %%ldRow, %%u0;
    sub.u32 %%u0, %%B, 1; add.u32 %%ldTok, %%tokBase, %%lx; min.u32 %%ldTok, %%ldTok, %%u0;

    shr.u32 %%nGrp, %%K, 7;
    setp.eq.u32 %%pg, %%nGrp, 0; @%%pg bra Z4FFN_EXIT;

    mov.u32 %%swBase, s_buf;
    add.u32 %%sxBase, %%swBase, 16384;
    shl.b32 %%u0, %%lx, 6; add.u32 %%u0, %%u0, %%ldSwzB;
    add.u32 %%swLdA, %%swBase, %%u0;
    add.u32 %%sxLdA, %%sxBase, %%u0;
`, cfg.Name, minDir)

	if sm80 {
		b.WriteString(`    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 4; xor.b32 %u1, %u1, %tt; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 3; and.b32 %tt, %tt, 1; xor.b32 %u1, %u1, %tt; shl.b32 %swzB, %u1, 4;
    shl.b32 %u1, %warpN, 5; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	} else {
		b.WriteString(`    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shr.u32 %u1, %lane, 1; and.b32 %u1, %u1, 3; shl.b32 %swzB, %u1, 4;
    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	}

	b.WriteString(`    shr.u32 %u1, %K, 1;
    cvt.u64.u32 %tmp64, %lcW4B;
    mul.wide.u32 %off, %ldRow, %u1; add.u64 %off, %off, %tmp64;
    add.u64 %w1Row, %pw1, %off; add.u64 %w3Row, %pw3, %off;
    cvt.u64.u32 %tmp64, %lcSmB;
    mul.wide.u32 %off, %ldTok, %K; add.u64 %xRow, %px, %off; add.u64 %xRow, %xRow, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1;
    add.u64 %s1P0, %ps1, %off; add.u64 %s3P0, %ps3, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1;
    add.u64 %s1P1, %ps1, %off; add.u64 %s3P1, %ps3, %off;
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%fg%d, 0f00000000; mov.f32 %%fu%d, 0f00000000;\n", i, i)
	}

	// Prologue: load X[0] -> s_X (+16384), W1[0] -> s_W0 (+0), bar.sync 0
	b.WriteString(`    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xRow];
    ld.global.nc.v4.b32 {%rx4, %rx5, %rx6, %rx7}, [%xRow + 64];
    add.u64 %xRow, %xRow, 128;
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    st.shared.v4.b32 [%sxLdA + 4096], {%rx4, %rx5, %rx6, %rx7};
`)
	fmt.Fprintf(b, "    %s {%%p0, %%p1}, [%%w1Row];\n", ldW4)
	fmt.Fprintf(b, "    %s {%%q0, %%q1}, [%%w1Row + 32]; add.u64 %%w1Row, %%w1Row, 64;\n", ldW4)
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};\n    mov.b32 %p0, %q0; mov.b32 %p1, %q1;\n")
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};\n    bar.sync 0;\n    mov.u32 %grp, 0;\nZ4FFN_LOOP:\n")

	// Phase 1: Prefetch W3[grp] (BOTH halves!) OVERLAPPED with W1[grp] * s_X TC MMA!
	fmt.Fprintf(b, "    %s {%%p0, %%p1}, [%%w3Row];\n", ldW4)
	fmt.Fprintf(b, "    %s {%%q0, %%q1}, [%%w3Row + 32]; add.u64 %%w3Row, %%w3Row, 64;\n", ldW4)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
	}
	b.WriteString("    ld.global.nc.b16 %hs0, [%s1P0]; ld.global.nc.b16 %hs1, [%s1P1];\n    add.u64 %s1P0, %s1P0, 2; add.u64 %s1P1, %s1P1, 2;\n")
	if sm80 {
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, false)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 4096, 4096, false)
	} else {
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 0, 0, 0, 4)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 4096, 4096, 0, 4)
	}
	b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%fg%d, %%f0, %%gs0, %%fg%d;\n", i, i, i)
	}
	for i := 8; i < 16; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%fg%d, %%f0, %%gs1, %%fg%d;\n", i, i, i)
	}
	// Unpack prefetched W3[grp] -> s_W1 (+8192 / +12288), ONLY 1 bar.sync!
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA + 8192], {%rw0, %rw1, %rw2, %rw3};\n    mov.b32 %p0, %q0; mov.b32 %p1, %q1;\n")
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA + 12288], {%rw0, %rw1, %rw2, %rw3};\n    bar.sync 0;\n")

	// Phase 2: Prefetch W1[grp+1] + X[grp+1] into registers OVERLAPPED with W3[grp] * s_X TC MMA!
	b.WriteString("    add.u32 %grp, %grp, 1;\n    setp.lt.u32 %pg, %grp, %nGrp;\n")
	fmt.Fprintf(b, "    @%%pg %s {%%p0, %%p1}, [%%w1Row];\n", ldW4)
	fmt.Fprintf(b, "    @%%pg %s {%%q0, %%q1}, [%%w1Row + 32]; @%%pg add.u64 %%w1Row, %%w1Row, 64;\n", ldW4)
	b.WriteString(`    @%pg ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xRow];
    @%pg ld.global.nc.v4.b32 {%rx4, %rx5, %rx6, %rx7}, [%xRow + 64];
    @%pg add.u64 %xRow, %xRow, 128;
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
	}
	b.WriteString("    ld.global.nc.b16 %hs0, [%s3P0]; ld.global.nc.b16 %hs1, [%s3P1];\n    add.u64 %s3P0, %s3P0, 2; add.u64 %s3P1, %s3P1, 2;\n")
	if sm80 {
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 8192, 0, false)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 12288, 4096, false)
	} else {
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 8192, 0, 0, 4)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 12288, 4096, 0, 4)
	}
	b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%fu%d, %%f0, %%gs0, %%fu%d;\n", i, i, i)
	}
	for i := 8; i < 16; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%fu%d, %%f0, %%gs1, %%fu%d;\n", i, i, i)
	}
	b.WriteString("    @!%pg bra Z4FFN_EPI;\n    bar.sync 0;\n    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};\n    st.shared.v4.b32 [%sxLdA + 4096], {%rx4, %rx5, %rx6, %rx7};\n")
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};\n    mov.b32 %p0, %q0; mov.b32 %p1, %q1;\n")
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};\n    bar.sync 0;\n    bra Z4FFN_LOOP;\n")

	// Epilogue: identical single-barrier SwiGLU -> coalesced 128-bit F16 store!
	b.WriteString(`Z4FFN_EPI:
    bar.sync 0;
    ld.param.u64 %pxSc, [p_xScale];
    and.b32 %t, %lane, 3;
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 1;
    shl.b32 %u1, %warpN, 5; shl.b32 %tt, %t, 1; add.u32 %u1, %u1, %tt;
    mad.lo.u32 %sAddr, %u1, 144, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs0, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs0, [%%addr];
    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs1, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs1, [%%addr];
`, n*8, n*8+1)
		for m := 0; m < 2; m++ {
			rowB := m * 16
			for p := 0; p < 2; p++ {
				fIdx := m*8 + n*2 + p
				xsReg := "%xs0"
				if p == 1 {
					xsReg = "%xs1"
				}
				offB := (n*8+p)*144 + rowB
				fmt.Fprintf(b, `    mul.f32 %%f0, %%fg%d, %s;
    mul.f32 %%e, %%f0, 0fBFB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e;
    mul.f32 %%f0, %%f0, %%sig;
    mul.f32 %%sig, %%fu%d, %s; mul.f32 %%f0, %%f0, %%sig;
    cvt.rn.f16.f32 %%h0, %%f0; st.shared.b16 [%%sAddr + %d], %%h0;
`, fIdx, xsReg, fIdx, xsReg, offB)
			}
		}
	}
	b.WriteString(`    bar.sync 0;
    shr.u32 %u1, %tidx, 3;
    and.b32 %u0, %tidx, 7; shl.b32 %u0, %u0, 3;
    add.u32 %myRow, %rowBase, %u0;
    setp.ge.u32 %pg, %myRow, %M; @%pg bra Z4FFN_EXIT;
    shl.b32 %u0, %u0, 1; mad.lo.u32 %sAddr, %u1, 144, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	for sub := 0; sub < 2; sub++ {
		fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sAddr + %d];
    @%%pg mad.lo.u32 %%u0, %%tt, %%M, %%myRow;
    @%%pg mul.wide.u32 %%off, %%u0, 2; @%%pg add.u64 %%addr, %%pout, %%off;
    @%%pg st.global.v4.b32 [%%addr], {%%rw0, %%rw1, %%rw2, %%rw3};
`, sub*32, sub*32*144)
	}
	b.WriteString("Z4FFN_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY Z5: Zero-SMEM KSlices=1 Multi-Row (64/128 rows/CTA) Register-Direct
//            DualGateUp+SwiGLU for B=8 & B=16 TreeVerify (0 SMEM, 0 bar.sync!)
//   - Each warp owns 16 rows x TileN (8 or 16) tokens across FULL K!
//   - NWarps=4 -> 64 rows/CTA (152 CTAs on H=9728 = 3.8 waves on T4!)
//   - Only ~52-64 regs -> fits 6-8 CTAs/SM -> saturates T4 DRAM BW on B=8/B=16!
// ============================================================================

type LabZ5DualGURegCfg struct {
	Name   string
	TileN  int // 8 or 16
	NWarps int // 4 or 8
	MinCTA int // 0, 2, 4, or 6
}

func EmitLabZ5DualGUReg(b *strings.Builder, targetSM int, cfg LabZ5DualGURegCfg) {
	sm80 := targetSM >= 80
	ldW4 := "ld.global.nc.v4.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v4.b32"
	}
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	is16 := cfg.TileN == 16
	rowsPerCTA := cfg.NWarps * 16

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_out,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid 32, %d, 1
%s{
    .reg .pred %%pg;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%p<4>, %%q<4>, %%x<4>, %%y<4>;
    .reg .s32 %%c<8>;
    .reg .u32 %%lane, %%wid, %%g, %%t, %%rowBase, %%myRow0, %%myRow1, %%ldRow0, %%ldRow1, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%nGrp, %%grp, %%tt0, %%u0, %%u1, %%u2;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%w1P0, %%w1P1, %%w3P0, %%w3P1, %%xPtr0, %%xPtr1, %%s1P0, %%s1P1, %%s3P0, %%s3P1;
    .reg .f32 %%fg<8>, %%fu<8>, %%gs0, %%gs1, %%xs<4>, %%f0, %%e, %%sig;

    ld.param.u64 %%pw1, [p_w1]; ld.param.u64 %%pw3, [p_w3];
    ld.param.u64 %%ps1, [p_s1]; ld.param.u64 %%ps3, [p_s3];
    ld.param.u64 %%px, [p_x]; ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pout, [p_out];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    shr.u32 %%g, %%lane, 2; and.b32 %%t, %%lane, 3;
    mov.u32 %%u0, %%ctaid.y; mul.lo.u32 %%rowBase, %%u0, %d;
    shl.b32 %%u1, %%wid, 4; add.u32 %%rowBase, %%rowBase, %%u1;
    setp.ge.u32 %%pg, %%rowBase, %%M; @%%pg bra Z5DGU_EXIT;

    add.u32 %%myRow0, %%rowBase, %%g; add.u32 %%myRow1, %%myRow0, 8;
    sub.u32 %%u1, %%M, 1;
    min.u32 %%ldRow0, %%myRow0, %%u1; min.u32 %%ldRow1, %%myRow1, %%u1;

    sub.u32 %%u1, %%B, 1;
    min.u32 %%ldTok0, %%g, %%u1;
    add.u32 %%u2, %%g, 8; min.u32 %%ldTok1, %%u2, %%u1;
    shl.b32 %%tt0, %%t, 1;

    shr.u32 %%nGrp, %%K, 7;
    setp.eq.u32 %%pg, %%nGrp, 0; @%%pg bra Z5DGU_EXIT;

    shr.u32 %%u1, %%K, 1;
    shl.b32 %%u2, %%t, 4; cvt.u64.u32 %%tmp64, %%u2;
    mul.wide.u32 %%off, %%ldRow0, %%u1; add.u64 %%off, %%off, %%tmp64;
    add.u64 %%w1P0, %%pw1, %%off; add.u64 %%w3P0, %%pw3, %%off;
    mul.wide.u32 %%off, %%ldRow1, %%u1; add.u64 %%off, %%off, %%tmp64;
    add.u64 %%w1P1, %%pw1, %%off; add.u64 %%w3P1, %%pw3, %%off;

    shl.b32 %%u2, %%t, 5; cvt.u64.u32 %%tmp64, %%u2;
    mul.wide.u32 %%off, %%ldTok0, %%K; add.u64 %%xPtr0, %%px, %%off; add.u64 %%xPtr0, %%xPtr0, %%tmp64;
    mul.wide.u32 %%off, %%ldTok1, %%K; add.u64 %%xPtr1, %%px, %%off; add.u64 %%xPtr1, %%xPtr1, %%tmp64;

    mul.wide.u32 %%off, %%ldRow0, %%nGrp; shl.b64 %%off, %%off, 1;
    add.u64 %%s1P0, %%ps1, %%off; add.u64 %%s3P0, %%ps3, %%off;
    mul.wide.u32 %%off, %%ldRow1, %%nGrp; shl.b64 %%off, %%off, 1;
    add.u64 %%s1P1, %%ps1, %%off; add.u64 %%s3P1, %%ps3, %%off;
`, cfg.Name, cfg.NWarps, minDir, rowsPerCTA)

	nAcc := 4
	if is16 {
		nAcc = 8
	}
	for i := 0; i < nAcc; i++ {
		fmt.Fprintf(b, "    mov.f32 %%fg%d, 0f00000000; mov.f32 %%fu%d, 0f00000000;\n", i, i)
	}

	b.WriteString("    mov.u32 %grp, 0;\nZ5DGU_L:\n")
	// Load X ONCE (tok0..7 and if TileN==16 tok8..15), reused across BOTH W1 and W3!
	// Unroll 2 half-groups of 64 elems (t*32 + 0, t*32 + 16)? No, 1 group = 128 elems = 4 lanes * 32 elems!
	// Each lane t in 0..3 owns 32 contiguous elems -> 2x v4.b32 of X (32B), 1x v4.b32 of W4 (16B)!
	emitDualHalf := func(sub int) {
		xOff := sub * 16
		// Load X chunk (16 bytes/lane = 64 bytes across t=0..3)
		fmt.Fprintf(b, "    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0 + %d];\n", xOff)
		if is16 {
			fmt.Fprintf(b, "    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1 + %d];\n", xOff)
		}
		// Load W1 (row0 & row1) for this half: 8 bytes/lane = 16 weights/lane?
		// Wait: 16 weights = 8 bytes (v2.b32) per lane! Full group (32 weights/lane) = v4.b32!
		if sub == 0 {
			fmt.Fprintf(b, "    %s {%%p0, %%p1, %%p2, %%p3}, [%%w1P0]; add.u64 %%w1P0, %%w1P0, 64;\n", ldW4)
			fmt.Fprintf(b, "    %s {%%q0, %%q1, %%q2, %%q3}, [%%w1P1]; add.u64 %%w1P1, %%w1P1, 64;\n", ldW4)
		}
		// Unpack W1 sub-half (p0,p1 for sub=0; p2,p3 for sub=1) -> mma.m8n8k16!
		for k := 0; k < 2; k++ {
			wIdx := sub*2 + k
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", wIdx), false, false)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", wIdx), true, false)
			emitW4UnpackExpr(b, "%a2", fmt.Sprintf("%%q%d", wIdx), false, false)
			emitW4UnpackExpr(b, "%a3", fmt.Sprintf("%%q%d", wIdx), true, false)
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};\n", k*2)
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};\n", k*2+1)
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a2}, {%%x%d}, {%%c2, %%c3};\n", k*2)
			fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a3}, {%%x%d}, {%%c2, %%c3};\n", k*2+1)
			if is16 {
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a0}, {%%y%d}, {%%c4, %%c5};\n", k*2)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a1}, {%%y%d}, {%%c4, %%c5};\n", k*2+1)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a2}, {%%y%d}, {%%c6, %%c7};\n", k*2)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a3}, {%%y%d}, {%%c6, %%c7};\n", k*2+1)
			}
		}
	}

	// Better: load X0..3 (low 16B) & X4..7? No, we only have %x0..3! Do W1 then W3?
	// Wait: to avoid reloading X for W3, process 64-elem half-group at a time:
	//   Load X[0..15] -> run W1[0..15] AND W3[0..15] -> Load X[16..31] -> run W1[16..31] AND W3[16..31]!
	// That keeps X in 4 regs (8 regs for TileN=16), ZERO X reload, and needs 2x %c?
	// Even cleaner: we have %c0..7 (8 regs)! For TileN=8, W1 uses %c0..3, W3 uses %c4..7 -> BOTH in parallel with ONE X load!!
	_ = emitDualHalf
	if !is16 {
		// TileN=8: W1 uses %c0..3, W3 uses %c4..7 -> SINGLE X LOAD per group, ZERO SMEM, ZERO BARRIERS!
		b.WriteString("    mov.s32 %c0, 0; mov.s32 %c1, 0; mov.s32 %c2, 0; mov.s32 %c3, 0;\n")
		b.WriteString("    mov.s32 %c4, 0; mov.s32 %c5, 0; mov.s32 %c6, 0; mov.s32 %c7, 0;\n")
		for half := 0; half < 2; half++ {
			fmt.Fprintf(b, "    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0 + %d];\n", half*16)
			fmt.Fprintf(b, "    ld.global.nc.v2.b32 {%%p0, %%p1}, [%%w1P0 + %d];\n", half*8)
			fmt.Fprintf(b, "    ld.global.nc.v2.b32 {%%q0, %%q1}, [%%w1P1 + %d];\n", half*8)
			fmt.Fprintf(b, "    ld.global.nc.v2.b32 {%%p2, %%p3}, [%%w3P0 + %d];\n", half*8)
			fmt.Fprintf(b, "    ld.global.nc.v2.b32 {%%q2, %%q3}, [%%w3P1 + %d];\n", half*8)
			for k := 0; k < 2; k++ {
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", k), false, false)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", k), true, false)
				emitW4UnpackExpr(b, "%a2", fmt.Sprintf("%%q%d", k), false, false)
				emitW4UnpackExpr(b, "%a3", fmt.Sprintf("%%q%d", k), true, false)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};\n", k*2)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};\n", k*2+1)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a2}, {%%x%d}, {%%c2, %%c3};\n", k*2)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a3}, {%%x%d}, {%%c2, %%c3};\n", k*2+1)
				emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", k+2), false, false)
				emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", k+2), true, false)
				emitW4UnpackExpr(b, "%a2", fmt.Sprintf("%%q%d", k+2), false, false)
				emitW4UnpackExpr(b, "%a3", fmt.Sprintf("%%q%d", k+2), true, false)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a0}, {%%x%d}, {%%c4, %%c5};\n", k*2)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a1}, {%%x%d}, {%%c4, %%c5};\n", k*2+1)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a2}, {%%x%d}, {%%c6, %%c7};\n", k*2)
				fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a3}, {%%x%d}, {%%c6, %%c7};\n", k*2+1)
			}
		}
		b.WriteString(`    add.u64 %xPtr0, %xPtr0, 128;
    add.u64 %w1P0, %w1P0, 64; add.u64 %w1P1, %w1P1, 64;
    add.u64 %w3P0, %w3P0, 64; add.u64 %w3P1, %w3P1, 64;
    ld.global.nc.b16 %hs0, [%s1P0]; ld.global.nc.b16 %hs1, [%s1P1]; add.u64 %s1P0, %s1P0, 2; add.u64 %s1P1, %s1P1, 2;
    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %c0; fma.rn.f32 %fg0, %f0, %gs0, %fg0;
    cvt.rn.f32.s32 %f0, %c1; fma.rn.f32 %fg1, %f0, %gs0, %fg1;
    cvt.rn.f32.s32 %f0, %c2; fma.rn.f32 %fg2, %f0, %gs1, %fg2;
    cvt.rn.f32.s32 %f0, %c3; fma.rn.f32 %fg3, %f0, %gs1, %fg3;
    ld.global.nc.b16 %hs0, [%s3P0]; ld.global.nc.b16 %hs1, [%s3P1]; add.u64 %s3P0, %s3P0, 2; add.u64 %s3P1, %s3P1, 2;
    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %c4; fma.rn.f32 %fu0, %f0, %gs0, %fu0;
    cvt.rn.f32.s32 %f0, %c5; fma.rn.f32 %fu1, %f0, %gs0, %fu1;
    cvt.rn.f32.s32 %f0, %c6; fma.rn.f32 %fu2, %f0, %gs1, %fu2;
    cvt.rn.f32.s32 %f0, %c7; fma.rn.f32 %fu3, %f0, %gs1, %fu3;
`)
	} else {
		// TileN=16: W1 pass (%c0..7), then W3 pass (%c0..7) — L1 hits X with 100% coalesced v4.b32 W loads!
		for pass := 0; pass < 2; pass++ {
			w0Reg, w1Reg, s0Reg, s1Reg, accPfx := "%w1P0", "%w1P1", "%s1P0", "%s1P1", "%fg"
			if pass == 1 {
				w0Reg, w1Reg, s0Reg, s1Reg, accPfx = "%w3P0", "%w3P1", "%s3P0", "%s3P1", "%fu"
			}
			for i := 0; i < 8; i++ {
				fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
			}
			fmt.Fprintf(b, "    %s {%%p0, %%p1, %%p2, %%p3}, [%s]; add.u64 %s, %s, 64;\n", ldW4, w0Reg, w0Reg, w0Reg)
			fmt.Fprintf(b, "    %s {%%q0, %%q1, %%q2, %%q3}, [%s]; add.u64 %s, %s, 64;\n", ldW4, w1Reg, w1Reg, w1Reg)
			for half := 0; half < 2; half++ {
				fmt.Fprintf(b, "    ld.global.nc.v4.b32 {%%x0, %%x1, %%x2, %%x3}, [%%xPtr0 + %d];\n", half*16)
				fmt.Fprintf(b, "    ld.global.nc.v4.b32 {%%y0, %%y1, %%y2, %%y3}, [%%xPtr1 + %d];\n", half*16)
				for k := 0; k < 2; k++ {
					wIdx := half*2 + k
					emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%p%d", wIdx), false, false)
					emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%p%d", wIdx), true, false)
					emitW4UnpackExpr(b, "%a2", fmt.Sprintf("%%q%d", wIdx), false, false)
					emitW4UnpackExpr(b, "%a3", fmt.Sprintf("%%q%d", wIdx), true, false)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a0}, {%%x%d}, {%%c0, %%c1};\n", k*2)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c0, %%c1}, {%%a1}, {%%x%d}, {%%c0, %%c1};\n", k*2+1)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a2}, {%%x%d}, {%%c2, %%c3};\n", k*2)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c2, %%c3}, {%%a3}, {%%x%d}, {%%c2, %%c3};\n", k*2+1)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a0}, {%%y%d}, {%%c4, %%c5};\n", k*2)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c4, %%c5}, {%%a1}, {%%y%d}, {%%c4, %%c5};\n", k*2+1)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a2}, {%%y%d}, {%%c6, %%c7};\n", k*2)
					fmt.Fprintf(b, "    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%c6, %%c7}, {%%a3}, {%%y%d}, {%%c6, %%c7};\n", k*2+1)
				}
			}
			fmt.Fprintf(b, "    ld.global.nc.b16 %%hs0, [%s]; ld.global.nc.b16 %%hs1, [%s]; add.u64 %s, %s, 2; add.u64 %s, %s, 2;\n", s0Reg, s1Reg, s0Reg, s0Reg, s1Reg, s1Reg)
			b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
			for i, sc := range []string{"%gs0", "%gs0", "%gs1", "%gs1", "%gs0", "%gs0", "%gs1", "%gs1"} {
				fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %s%d, %%f0, %s, %s%d;\n", i, accPfx, i, sc, accPfx, i)
			}
		}
		b.WriteString("    add.u64 %xPtr0, %xPtr0, 128; add.u64 %xPtr1, %xPtr1, 128;\n")
	}

	b.WriteString("    add.u32 %grp, %grp, 1; setp.lt.u32 %pg, %grp, %nGrp; @%pg bra Z5DGU_L;\n")
	// Epilogue: in-register SwiGLU -> FP16 store!
	b.WriteString(`    setp.lt.u32 %pg, %tt0, %B; mov.f32 %xs0, 0f00000000; @%pg mul.wide.u32 %off, %tt0, 4; @%pg add.u64 %addr, %pxSc, %off; @%pg ld.global.nc.f32 %xs0, [%addr];
    add.u32 %u0, %tt0, 1; setp.lt.u32 %pg, %u0, %B; mov.f32 %xs1, 0f00000000; @%pg mul.wide.u32 %off, %u0, 4; @%pg add.u64 %addr, %pxSc, %off; @%pg ld.global.nc.f32 %xs1, [%addr];
`)
	if is16 {
		b.WriteString(`    add.u32 %u0, %tt0, 8; setp.lt.u32 %pg, %u0, %B; mov.f32 %xs2, 0f00000000; @%pg mul.wide.u32 %off, %u0, 4; @%pg add.u64 %addr, %pxSc, %off; @%pg ld.global.nc.f32 %xs2, [%addr];
    add.u32 %u0, %tt0, 9; setp.lt.u32 %pg, %u0, %B; mov.f32 %xs3, 0f00000000; @%pg mul.wide.u32 %off, %u0, 4; @%pg add.u64 %addr, %pxSc, %off; @%pg ld.global.nc.f32 %xs3, [%addr];
`)
	}
	emitStoreSwi := func(idx int, rowReg string, tokOff int, xsReg string) {
		fmt.Fprintf(b, `    add.u32 %%u0, %%tt0, %d;
    setp.lt.u32 %%pg, %%u0, %%B;
    setp.lt.and.u32 %%pg, %s, %%M, %%pg;
    @!%%pg bra Z5ST_%d;
    mul.f32 %%f0, %%fg%d, %s;
    mul.f32 %%e, %%f0, 0fBFB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e;
    mul.f32 %%f0, %%f0, %%sig;
    mul.f32 %%sig, %%fu%d, %s; mul.f32 %%f0, %%f0, %%sig;
    cvt.rn.f16.f32 %%h0, %%f0;
    mad.lo.u32 %%u1, %%u0, %%M, %s; mul.wide.u32 %%off, %%u1, 2; add.u64 %%addr, %%pout, %%off;
    st.global.b16 [%%addr], %%h0;
Z5ST_%d:
`, tokOff, rowReg, idx, idx, xsReg, idx, xsReg, rowReg, idx)
	}
	emitStoreSwi(0, "%myRow0", 0, "%xs0")
	emitStoreSwi(1, "%myRow0", 1, "%xs1")
	emitStoreSwi(2, "%myRow1", 0, "%xs0")
	emitStoreSwi(3, "%myRow1", 1, "%xs1")
	if is16 {
		emitStoreSwi(4, "%myRow0", 8, "%xs2")
		emitStoreSwi(5, "%myRow0", 9, "%xs3")
		emitStoreSwi(6, "%myRow1", 8, "%xs2")
		emitStoreSwi(7, "%myRow1", 9, "%xs3")
	}
	b.WriteString("Z5DGU_EXIT:\n    ret;\n}\n")
}
