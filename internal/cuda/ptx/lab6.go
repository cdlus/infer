package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Kernel Lab — Round 6 Structural Sweeps (Families W1, W2, X, Y)
//   W1: 128M x 64N x 64K W4A8 TC GEMM (512 thr = 8M x 2N, 16 accs/thr, 24KB SMEM, 2x fewer X loads!)
//       -> Targets B=64 (LM-Head, QKV, W2, Wo) & pp512!
//   W2: 128M x 128N x 64K W4A8 TC GEMM (512 thr = 8M x 2N, 32 accs/thr, 32KB SMEM, 1 v4.b32 X load/thr!)
//       -> Targets pp512 (W2, Wo, GateUp)!
//   X:  Flash-FFN Fused TC 64x64 DualGateUp + In-Register SwiGLU (256 thr, 16KB SMEM, 1x X load, 3x less DRAM!)
//       -> Targets pp512 (42.3% of prefill!) AND B=64!
//   Y:  B=1 Long-Context attn_decode_f16_gqa_splitk (.maxntid + MinCTA + NWarps=2/4/8 + nSplits sweep)
// ============================================================================

type LabTC128x64Cfg struct {
	Name   string
	Mode   int // 0=F32/res (W2/Wo), 1=F16 (LM-Head), 2=QKV F32+bias
	MinCTA int // 0 or 1
}

// EmitLabW4TC128x64 emits a 128M x 64N x 64K W4A8 Tensor Core GEMM (512 thr = 8M x 2N, 16 accs/thr, 24KB SMEM).
// Halves X global/L2 loads and SMEM reads vs 64x64!
// Grid: (ceil(B/64), ceil(M/128), 1), Block: (512, 1, 1).
func EmitLabW4TC128x64(b *strings.Builder, targetSM int, cfg LabTC128x64Cfg) {
	sm80 := targetSM >= 80
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	rxDecl := ""
	if !sm80 {
		rxDecl = "    .reg .b32 %rx<4>;\n"
	}

	if cfg.Mode == 2 {
		fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_wq,  .param .u64 p_wk,  .param .u64 p_wv,
    .param .u64 p_sq,  .param .u64 p_sk,  .param .u64 p_sv,
    .param .u64 p_bq,  .param .u64 p_bk,  .param .u64 p_bv,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_dq,  .param .u64 p_dk,  .param .u64 p_dv,
    .param .u32 p_qDim, .param .u32 p_kvDim, .param .u32 p_K, .param .u32 p_B
)
.maxntid 512, 1, 1
%s{
    .shared .align 128 .b32 s_buf[6144];
    .reg .pred %%pg, %%pb, %%pr, %%pLdX, %%pQ, %%pK;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<16>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%gRowBase, %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok;
    .reg .u32 %%qDim, %%kvDim, %%qkDim, %%M, %%K, %%B, %%mode, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<16>, %%gs0, %%gs1, %%xs<8>, %%f0, %%bv0, %%bv1;

    ld.param.u32 %%qDim, [p_qDim]; ld.param.u32 %%kvDim, [p_kvDim];
    ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    ld.param.u64 %%px, [p_x];

    mov.u32 %%u0, %%ctaid.y; shl.b32 %%gRowBase, %%u0, 7;
    mov.u32 %%u1, %%ctaid.x; shl.b32 %%tokBase, %%u1, 6;
    add.u32 %%qkDim, %%qDim, %%kvDim;
    setp.lt.u32 %%pQ, %%gRowBase, %%qDim; @%%pQ bra L12864_SEL_Q;
    setp.lt.u32 %%pK, %%gRowBase, %%qkDim; @%%pK bra L12864_SEL_K;
    ld.param.u64 %%pw, [p_wv]; ld.param.u64 %%pwSc, [p_sv]; ld.param.u64 %%pbias, [p_bv]; ld.param.u64 %%pout, [p_dv];
    sub.u32 %%rowBase, %%gRowBase, %%qkDim; mov.u32 %%M, %%kvDim; bra L12864_RUN;
L12864_SEL_K:
    ld.param.u64 %%pw, [p_wk]; ld.param.u64 %%pwSc, [p_sk]; ld.param.u64 %%pbias, [p_bk]; ld.param.u64 %%pout, [p_dk];
    sub.u32 %%rowBase, %%gRowBase, %%qDim; mov.u32 %%M, %%kvDim; bra L12864_RUN;
L12864_SEL_Q:
    ld.param.u64 %%pw, [p_wq]; ld.param.u64 %%pwSc, [p_sq]; ld.param.u64 %%pbias, [p_bq]; ld.param.u64 %%pout, [p_dq];
    mov.u32 %%rowBase, %%gRowBase; mov.u32 %%M, %%qDim;
L12864_RUN:
`, cfg.Name, minDir, rxDecl)
	} else {
		fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w4,   .param .u64 p_x,
    .param .u64 p_wScale, .param .u64 p_xScale,
    .param .u64 p_out,  .param .u64 p_bias,
    .param .u32 p_M,    .param .u32 p_K,
    .param .u32 p_B,    .param .u32 p_mode
)
.maxntid 512, 1, 1
%s{
    .shared .align 128 .b32 s_buf[6144];
    .reg .pred %%pg, %%pb, %%pr, %%pLdX;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<16>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok;
    .reg .u32 %%M, %%K, %%B, %%mode, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<16>, %%gs0, %%gs1, %%xs<8>, %%f0, %%bv0, %%bv1;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, 7;
    mov.u32 %%u1, %%ctaid.x; shl.b32 %%tokBase, %%u1, 6;
`, cfg.Name, minDir, rxDecl)
	}

	b.WriteString(`    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %warpM, %wid, 1; and.b32 %warpN, %wid, 1;
    shr.u32 %lx, %tidx, 2; and.b32 %lc, %tidx, 3;
    shl.b32 %lcSmB, %lc, 4; shl.b32 %lcW4B, %lc, 3;
    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    setp.lt.u32 %pLdX, %tidx, 256;

    sub.u32 %u0, %M, 1; add.u32 %ldRow, %rowBase, %lx; min.u32 %ldRow, %ldRow, %u0;
    sub.u32 %u0, %B, 1; and.b32 %u1, %lx, 63; add.u32 %ldTok, %tokBase, %u1; min.u32 %ldTok, %ldTok, %u0;

    shr.u32 %nGrp, %K, 7;
    setp.eq.u32 %pg, %nGrp, 0; @%pg bra L12864_EXIT;

    mov.u32 %swBase, s_buf;
    add.u32 %sxBase, %swBase, 16384;
    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0;
    and.b32 %u0, %lx, 63; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %sxLdA, %sxBase, %u0;
`)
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
    mul.wide.u32 %off, %ldRow, %u1; add.u64 %wLdRow, %pw, %off; add.u64 %wLdRow, %wLdRow, %tmp64;
    cvt.u64.u32 %tmp64, %lcSmB;
    mul.wide.u32 %off, %ldTok, %K; add.u64 %xLdRow, %px, %off; add.u64 %xLdRow, %xLdRow, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1; add.u64 %scPtr1, %pwSc, %off;
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
	}
	if sm80 {
		b.WriteString(`    @%pLdX cp.async.cg.shared.global [%sxLdA], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    cp.async.wait_all;
    bar.sync 0;

    mov.u32 %grp, 0;
L12864_LOOP:
`)
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`    @%pLdX cp.async.cg.shared.global [%sxLdA + 4096], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, true)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 8192], {%fb0, %fb1, %fb2, %fb3};
    cp.async.wait_all;
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    setp.lt.and.u32 %pr, %grp, %nGrp, %pLdX;
    @%pr cp.async.cg.shared.global [%sxLdA], [%xLdRow], 16;
    cp.async.commit_group;
    @%pg ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pg add.u64 %wLdRow, %wLdRow, 32;
    @%pg add.u64 %xLdRow, %xLdRow, 64;
`)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 8192, 4096, true)
		b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 8; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString(`    @!%pg bra L12864_STORE;
    st.shared.v4.b32 [%swLdA], {%fb0, %fb1, %fb2, %fb3};
    cp.async.wait_all;
    bar.sync 0;
    bra L12864_LOOP;
`)
	} else {
		b.WriteString(`    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pLdX ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    @%pLdX st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    mov.u32 %grp, 0;
L12864_LOOP:
`)
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pLdX ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 0, 0, 0, 4)
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 8192], {%rw0, %rw1, %rw2, %rw3};
    @%pLdX st.shared.v4.b32 [%sxLdA + 4096], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    setp.lt.and.u32 %pr, %grp, %nGrp, %pLdX;
    @%pg ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pr ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    @%pg add.u64 %wLdRow, %wLdRow, 32;
    @%pg add.u64 %xLdRow, %xLdRow, 64;
`)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 8192, 4096, 0, 4)
		b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 8; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString("    @!%pg bra L12864_STORE;\n")
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    @%pLdX st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    bra L12864_LOOP;
`)
	}

	b.WriteString(`
L12864_STORE:
    ld.param.u64 %pxSc, [p_xScale];
`)
	if cfg.Mode != 2 {
		b.WriteString("    ld.param.u64 %pout, [p_out];\n")
	}
	b.WriteString(`    and.b32 %t, %lane, 3;
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs0, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs0, [%%addr];
    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs1, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs1, [%%addr];
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
`, n*8, n*8+1, n*2, n*2, n*2+1, n*2+1, 8+n*2, 8+n*2, 8+n*2+1, 8+n*2+1)
	}

	if cfg.Mode == 1 {
		// Single-barrier coalesced 128-bit F16 store: 64 tokens x 272B stride = 17,408B <= 24,576B!
		b.WriteString(`    bar.sync 0;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 1;
    shl.b32 %u1, %warpN, 5; shl.b32 %tt, %t, 1; add.u32 %u1, %u1, %tt;
    mad.lo.u32 %sAddr, %u1, 272, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
		for m := 0; m < 2; m++ {
			rowB := m * 16
			for n := 0; n < 4; n++ {
				for p := 0; p < 2; p++ {
					fIdx := m*8 + n*2 + p
					offB := (n*8+p)*272 + rowB
					fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%facc%d; st.shared.b16 [%%sAddr + %d], %%h0;\n", fIdx, offB)
				}
			}
		}
		b.WriteString(`    bar.sync 0;
    shr.u32 %u1, %tidx, 4;        // tok within 0..31
    and.b32 %u0, %tidx, 15; shl.b32 %u0, %u0, 3; // row within 0..120 step 8
    add.u32 %myRow, %rowBase, %u0;
    setp.ge.u32 %pg, %myRow, %M; @%pg bra L12864_EXIT;
    shl.b32 %u0, %u0, 1; mad.lo.u32 %sAddr, %u1, 272, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
		for sub := 0; sub < 2; sub++ {
			fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sAddr + %d];
    @%%pg mad.lo.u32 %%u0, %%tt, %%M, %%myRow;
    @%%pg mul.wide.u32 %%off, %%u0, 2; @%%pg add.u64 %%addr, %%pout, %%off;
    @%%pg st.global.v4.b32 [%%addr], {%%rw0, %%rw1, %%rw2, %%rw3};
`, sub*32, sub*32*272)
		}
		b.WriteString("L12864_EXIT:\n    ret;\n}\n")
		return
	}

	// F32 / residual / QKV epilogue: 2 halves (warpN=0 then warpN=1), 32 tokens x 528B = 16,896B <= 24,576B!
	if cfg.Mode == 0 {
		b.WriteString("    ld.param.u64 %pbias, [p_bias]; ld.param.u32 %mode, [p_mode];\n")
	}
	b.WriteString(`    setp.ne.u64 %pb, %pbias, 0;
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.and.u32 %pg, %myRow0, %M, %pb; @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    add.u32 %myRow, %myRow0, 8;
    setp.lt.and.u32 %pg, %myRow, %M, %pb; @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv0;\n", i, i)
	}
	for i := 8; i < 16; i++ {
		fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv1;\n", i, i)
	}
	if cfg.Mode == 0 {
		b.WriteString("    setp.eq.u32 %pr, %mode, 1;\n")
	}
	b.WriteString(`    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 2;
    shl.b32 %u1, %t, 1; mad.lo.u32 %sAddr, %u1, 528, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	for half := 0; half < 2; half++ {
		fmt.Fprintf(b, `    bar.sync 0;
    setp.eq.u32 %%pg, %%warpN, %d; @!%%pg bra L12864_H%d_RD;
`, half, half)
		for m := 0; m < 2; m++ {
			rowB := m * 32
			for n := 0; n < 4; n++ {
				for p := 0; p < 2; p++ {
					fIdx := m*8 + n*2 + p
					offB := (n*8+p)*528 + rowB
					fmt.Fprintf(b, "    st.shared.f32 [%%sAddr + %d], %%facc%d;\n", offB, fIdx)
				}
			}
		}
		fmt.Fprintf(b, `L12864_H%d_RD:
    bar.sync 0;
    shr.u32 %%u1, %%tidx, 5;          // tok within 0..15
    and.b32 %%u0, %%tidx, 31; shl.b32 %%u0, %%u0, 2; // row within 0..124 step 4
    add.u32 %%myRow, %%rowBase, %%u0;
    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra L12864_H%d_END;
    shl.b32 %%u0, %%u0, 2; mad.lo.u32 %%sxLdA, %%u1, 528, %%u0; add.u32 %%sxLdA, %%swBase, %%sxLdA;
`, half, half)
		for sub := 0; sub < 2; sub++ {
			tokOff := half*32 + sub*16
			smOff := sub * 16 * 528
			fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B; @!%%pg bra L12864_H%d_S%d_SK;
    ld.shared.v4.f32 {%%xs0, %%xs1, %%xs2, %%xs3}, [%%sxLdA + %d];
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
`, tokOff, half, sub, smOff)
			if cfg.Mode == 0 {
				b.WriteString(`    @%pr ld.global.v4.f32 {%xs4, %xs5, %xs6, %xs7}, [%addr];
    @%pr add.f32 %xs0, %xs0, %xs4; @%pr add.f32 %xs1, %xs1, %xs5;
    @%pr add.f32 %xs2, %xs2, %xs6; @%pr add.f32 %xs3, %xs3, %xs7;
`)
			}
			fmt.Fprintf(b, `    st.global.v4.f32 [%%addr], {%%xs0, %%xs1, %%xs2, %%xs3};
L12864_H%d_S%d_SK:
`, half, sub)
		}
		fmt.Fprintf(b, "L12864_H%d_END:\n", half)
	}
	b.WriteString("L12864_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// Family W2: 128M x 128N x 64K W4A8 TC GEMM (512 thr = 8M x 2N, 32 accs/thr, 32KB SMEM!)
// Only 1 v4.b32 X load per thread (4 %rx regs on sm_75 vs 8 on 64x128!), HALF X L2 traffic!
// Grid: (ceil(B/128), ceil(M/128), 1), Block: (512, 1, 1).
// ============================================================================

type LabTC128x128Cfg struct {
	Name   string
	Mode   int // 0=F32/res (W2/Wo), 3=GateUp F16
	MinCTA int // 0 or 1
}

func EmitLabW4TC128x128(b *strings.Builder, targetSM int, cfg LabTC128x128Cfg) {
	sm80 := targetSM >= 80
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	rxDecl := ""
	if !sm80 {
		rxDecl = "    .reg .b32 %rx<4>;\n"
	}

	if cfg.Mode == 3 {
		fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w1,  .param .u64 p_w3,
    .param .u64 p_s1,  .param .u64 p_s3,
    .param .u64 p_x,   .param .u64 p_xScale,
    .param .u64 p_o1,  .param .u64 p_o3,
    .param .u32 p_M,   .param .u32 p_K, .param .u32 p_B
)
.maxntid 512, 1, 1
%s{
    .shared .align 128 .b32 s_buf[8192];
    .reg .pred %%pg, %%pIsUp;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<32>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%gRowBase, %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok;
    .reg .u32 %%M, %%K, %%B, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%f0;

    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    ld.param.u64 %%px, [p_x];
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%gRowBase, %%u0, 7;
    mov.u32 %%u1, %%ctaid.x; shl.b32 %%tokBase, %%u1, 7;
    setp.ge.u32 %%pIsUp, %%gRowBase, %%M;
    @%%pIsUp bra L128128_SEL_UP;
    ld.param.u64 %%pw, [p_w1]; ld.param.u64 %%pwSc, [p_s1]; ld.param.u64 %%pout, [p_o1];
    mov.u32 %%rowBase, %%gRowBase; bra L128128_RUN;
L128128_SEL_UP:
    ld.param.u64 %%pw, [p_w3]; ld.param.u64 %%pwSc, [p_s3]; ld.param.u64 %%pout, [p_o3];
    sub.u32 %%rowBase, %%gRowBase, %%M;
L128128_RUN:
`, cfg.Name, minDir, rxDecl)
	} else {
		fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w4,   .param .u64 p_x,
    .param .u64 p_wScale, .param .u64 p_xScale,
    .param .u64 p_out,  .param .u64 p_bias,
    .param .u32 p_M,    .param .u32 p_K,
    .param .u32 p_B,    .param .u32 p_mode
)
.maxntid 512, 1, 1
%s{
    .shared .align 128 .b32 s_buf[8192];
    .reg .pred %%pg, %%pb, %%pr;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>;
%s    .reg .s32 %%c<32>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok;
    .reg .u32 %%M, %%K, %%B, %%mode, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pout, %%pbias, %%off, %%addr, %%tmp64;
    .reg .u64 %%wLdRow, %%xLdRow, %%scPtr0, %%scPtr1;
    .reg .f32 %%facc<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%xs2, %%xs3, %%xs4, %%xs5, %%xs6, %%xs7, %%f0, %%bv0, %%bv1;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%B, [p_B];
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%rowBase, %%u0, 7;
    mov.u32 %%u1, %%ctaid.x; shl.b32 %%tokBase, %%u1, 7;
`, cfg.Name, minDir, rxDecl)
	}

	b.WriteString(`    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %warpM, %wid, 1; and.b32 %warpN, %wid, 1;
    shr.u32 %lx, %tidx, 2; and.b32 %lc, %tidx, 3;
    shl.b32 %lcSmB, %lc, 4; shl.b32 %lcW4B, %lc, 3;
    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;

    sub.u32 %u0, %M, 1; add.u32 %ldRow, %rowBase, %lx; min.u32 %ldRow, %ldRow, %u0;
    sub.u32 %u0, %B, 1; add.u32 %ldTok, %tokBase, %lx; min.u32 %ldTok, %ldTok, %u0;

    shr.u32 %nGrp, %K, 7;
    setp.eq.u32 %pg, %nGrp, 0; @%pg bra L128128_EXIT;

    mov.u32 %swBase, s_buf;
    add.u32 %sxBase, %swBase, 16384;
    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB;
    add.u32 %swLdA, %swBase, %u0;
    add.u32 %sxLdA, %sxBase, %u0;
`)
	if sm80 {
		b.WriteString(`    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 4; xor.b32 %u1, %u1, %tt; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3;
    shr.u32 %tt, %lane, 3; and.b32 %tt, %tt, 1; xor.b32 %u1, %u1, %tt; shl.b32 %swzB, %u1, 4;
    shl.b32 %u1, %warpN, 6; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	} else {
		b.WriteString(`    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shr.u32 %u1, %lane, 1; and.b32 %u1, %u1, 3; shl.b32 %swzB, %u1, 4;
    shl.b32 %u0, %warpN, 6; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	}
	b.WriteString(`    shr.u32 %u1, %K, 1;
    cvt.u64.u32 %tmp64, %lcW4B;
    mul.wide.u32 %off, %ldRow, %u1; add.u64 %wLdRow, %pw, %off; add.u64 %wLdRow, %wLdRow, %tmp64;
    cvt.u64.u32 %tmp64, %lcSmB;
    mul.wide.u32 %off, %ldTok, %K; add.u64 %xLdRow, %px, %off; add.u64 %xLdRow, %xLdRow, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1; add.u64 %scPtr1, %pwSc, %off;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
	}
	if sm80 {
		b.WriteString(`    cp.async.cg.shared.global [%sxLdA], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    cp.async.wait_all;
    bar.sync 0;

    mov.u32 %grp, 0;
L128128_LOOP:
`)
		for i := 0; i < 32; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`    cp.async.cg.shared.global [%sxLdA + 8192], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC64N_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, true)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 8192], {%fb0, %fb1, %fb2, %fb3};
    cp.async.wait_all;
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg cp.async.cg.shared.global [%sxLdA], [%xLdRow], 16;
    @%pg cp.async.commit_group;
    @%pg ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pg add.u64 %wLdRow, %wLdRow, 32;
    @%pg add.u64 %xLdRow, %xLdRow, 64;
`)
		emitI8TC64N_Step_SM80(b, "%swLdmA", "%sxLdmA", 8192, 8192, true)
		b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 16; i < 32; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString(`    @!%pg bra L128128_STORE;
    st.shared.v4.b32 [%swLdA], {%fb0, %fb1, %fb2, %fb3};
    cp.async.wait_all;
    bar.sync 0;
    bra L128128_LOOP;
`)
	} else {
		b.WriteString(`    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    mov.u32 %grp, 0;
L128128_LOOP:
`)
		for i := 0; i < 32; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC64N_Step_SM75(b, "%swLdmA", "%sxLdmA", 0, 0, true)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 8192], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA + 8192], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pg ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    @%pg add.u64 %wLdRow, %wLdRow, 32;
    @%pg add.u64 %xLdRow, %xLdRow, 64;
`)
		emitI8TC64N_Step_SM75(b, "%swLdmA", "%sxLdmA", 8192, 8192, true)
		b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 16; i < 32; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString(`    @!%pg bra L128128_STORE;
    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    bra L128128_LOOP;
`)
	}

	b.WriteString(`
L128128_STORE:
    ld.param.u64 %pxSc, [p_xScale];
`)
	if cfg.Mode == 0 {
		b.WriteString("    ld.param.u64 %pout, [p_out];\n")
	}
	b.WriteString(`    and.b32 %t, %lane, 3;
    shl.b32 %u0, %warpN, 6; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs0, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs0, [%%addr];
    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs1, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs1, [%%addr];
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
    mul.f32 %%facc%d, %%facc%d, %%xs0; mul.f32 %%facc%d, %%facc%d, %%xs1;
`, n*8, n*8+1, n*2, n*2, n*2+1, n*2+1, 16+n*2, 16+n*2, 16+n*2+1, 16+n*2+1)
	}

	if cfg.Mode == 3 {
		// 2-half coalesced F16 store: each half is 64 tokens x 272B = 17,408B <= 32,768B!
		b.WriteString(`    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 1;
    shl.b32 %u1, %t, 1; mad.lo.u32 %sAddr, %u1, 272, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
		for half := 0; half < 2; half++ {
			fmt.Fprintf(b, "    bar.sync 0;\n    setp.eq.u32 %%pg, %%warpN, %d; @!%%pg bra L128128_F%d_RD;\n", half, half)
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
			fmt.Fprintf(b, `L128128_F%d_RD:
    bar.sync 0;
    shr.u32 %%u1, %%tidx, 4;          // tok 0..31
    and.b32 %%u0, %%tidx, 15; shl.b32 %%u0, %%u0, 3; // row 0..120 step 8
    add.u32 %%myRow, %%rowBase, %%u0;
    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra L128128_F%d_END;
    shl.b32 %%u0, %%u0, 1; mad.lo.u32 %%sxLdA, %%u1, 272, %%u0; add.u32 %%sxLdA, %%swBase, %%sxLdA;
`, half, half)
			for sub := 0; sub < 2; sub++ {
				fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sxLdA + %d];
    @%%pg mad.lo.u32 %%u0, %%tt, %%M, %%myRow;
    @%%pg mul.wide.u32 %%off, %%u0, 2; @%%pg add.u64 %%addr, %%pout, %%off;
    @%%pg st.global.v4.b32 [%%addr], {%%rw0, %%rw1, %%rw2, %%rw3};
`, half*64+sub*32, sub*32*272)
			}
			fmt.Fprintf(b, "L128128_F%d_END:\n", half)
		}
		b.WriteString("L128128_EXIT:\n    ret;\n}\n")
		return
	}

	// F32 / residual epilogue: 4 quarters of 32 tokens x 528B = 16,896B <= 32,768B!
	b.WriteString(`    ld.param.u64 %pbias, [p_bias]; ld.param.u32 %mode, [p_mode];
    setp.ne.u64 %pb, %pbias, 0;
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    setp.lt.and.u32 %pg, %myRow0, %M, %pb; @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    add.u32 %myRow, %myRow0, 8;
    setp.lt.and.u32 %pg, %myRow, %M, %pb; @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv0;\n", i, i)
	}
	for i := 16; i < 32; i++ {
		fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv1;\n", i, i)
	}
	b.WriteString(`    setp.eq.u32 %pr, %mode, 1;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 2;
    shl.b32 %u1, %t, 1; mad.lo.u32 %sAddr, %u1, 528, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	for q := 0; q < 4; q++ {
		wn := q / 2
		nBase := (q % 2) * 4
		fmt.Fprintf(b, "    bar.sync 0;\n    setp.eq.u32 %%pg, %%warpN, %d; @!%%pg bra L128128_Q%d_RD;\n", wn, q)
		for m := 0; m < 2; m++ {
			rowB := m * 32
			for n := 0; n < 4; n++ {
				for p := 0; p < 2; p++ {
					fIdx := m*16 + (nBase+n)*2 + p
					offB := (n*8+p)*528 + rowB
					fmt.Fprintf(b, "    st.shared.f32 [%%sAddr + %d], %%facc%d;\n", offB, fIdx)
				}
			}
		}
		fmt.Fprintf(b, `L128128_Q%d_RD:
    bar.sync 0;
    shr.u32 %%u1, %%tidx, 5;          // tok 0..15
    and.b32 %%u0, %%tidx, 31; shl.b32 %%u0, %%u0, 2; // row 0..124 step 4
    add.u32 %%myRow, %%rowBase, %%u0;
    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra L128128_Q%d_END;
    shl.b32 %%u0, %%u0, 2; mad.lo.u32 %%sxLdA, %%u1, 528, %%u0; add.u32 %%sxLdA, %%swBase, %%sxLdA;
`, q, q)
		for sub := 0; sub < 2; sub++ {
			tokOff := q*32 + sub*16
			smOff := sub * 16 * 528
			fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B; @!%%pg bra L128128_Q%d_S%d_SK;
    ld.shared.v4.f32 {%%xs0, %%xs1, %%xs2, %%xs3}, [%%sxLdA + %d];
    mad.lo.u32 %%u0, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.v4.f32 {%%xs4, %%xs5, %%xs6, %%xs7}, [%%addr];
    @%%pr add.f32 %%xs0, %%xs0, %%xs4; @%%pr add.f32 %%xs1, %%xs1, %%xs5;
    @%%pr add.f32 %%xs2, %%xs2, %%xs6; @%%pr add.f32 %%xs3, %%xs3, %%xs7;
    st.global.v4.f32 [%%addr], {%%xs0, %%xs1, %%xs2, %%xs3};
L128128_Q%d_S%d_SK:
`, tokOff, q, sub, smOff, q, sub)
		}
		fmt.Fprintf(b, "L128128_Q%d_END:\n", q)
	}
	b.WriteString("L128128_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// Family X: Flash-FFN Fused TC 64x64 DualGateUp + In-Register SwiGLU (16KB SMEM, 256 thr!)
// Reads X ONCE into SMEM (8KB for 128-K group), executes W1xX -> fg<16> AND W3xX -> fu<16>
// reusing the exact same X in SMEM + same 16 s32 MMA accs, computes SiLU(fg)*fu in registers,
// and writes ONE coalesced F16 matrix (3x less DRAM traffic than GateUp + SwiGLU)!
// Grid: (ceil(B/64), ceil(M/64), 1), Block: (256, 1, 1).
// ============================================================================

type LabFlashFFNCfg struct {
	Name   string
	MinCTA int // 0 or 2
}

func EmitLabFlashFFN64x64(b *strings.Builder, targetSM int, cfg LabFlashFFNCfg) {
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
    // 16KB SMEM: s_W0 (+0, 4KB), s_W1 (+4096, 4KB), s_X0 (+8192, 4KB), s_X1 (+12288, 4KB)!
    .shared .align 128 .b32 s_buf[4096];
    .reg .pred %%pg;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%rw<4>, %%rx<4>;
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
    setp.eq.u32 %%pg, %%nGrp, 0; @%%pg bra LFFFN_EXIT;

    mov.u32 %%swBase, s_buf;
    add.u32 %%sxBase, %%swBase, 8192;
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

	// Main K-group loop: load X0+X1 ONCE (8KB), run W1_0/W1_1 -> fg<16>, then load W3_0/W3_1 & reuse X0+X1 -> fu<16>!
	b.WriteString("    mov.u32 %grp, 0;\nLFFFN_LOOP:\n")
	if sm80 {
		b.WriteString(`    cp.async.cg.shared.global [%sxLdA],        [%xRow], 16;
    cp.async.cg.shared.global [%sxLdA + 4096], [%xRow + 64], 16;
    cp.async.commit_group;
    add.u64 %xRow, %xRow, 128;
`)
	} else {
		b.WriteString(`    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xRow];
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xRow + 64];
    st.shared.v4.b32 [%sxLdA + 4096], {%rx0, %rx1, %rx2, %rx3};
    add.u64 %xRow, %xRow, 128;
`)
	}
	// Branch 1: W1
	fmt.Fprintf(b, "    %s {%%p0, %%p1}, [%%w1Row];\n", ldW4)
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};\n")
	fmt.Fprintf(b, "    %s {%%p0, %%p1}, [%%w1Row + 32]; add.u64 %%w1Row, %%w1Row, 64;\n", ldW4)
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};\n")
	if sm80 {
		b.WriteString("    cp.async.wait_all;\n")
	}
	b.WriteString("    bar.sync 0;\n")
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

	// Branch 2: W3 (reuses s_X0 & s_X1 STILL IN SMEM — ZERO X global loads!)
	b.WriteString("    bar.sync 0;\n")
	fmt.Fprintf(b, "    %s {%%p0, %%p1}, [%%w3Row];\n", ldW4)
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};\n")
	fmt.Fprintf(b, "    %s {%%p0, %%p1}, [%%w3Row + 32]; add.u64 %%w3Row, %%w3Row, 64;\n", ldW4)
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};\n    bar.sync 0;\n")
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
	}
	b.WriteString("    ld.global.nc.b16 %hs0, [%s3P0]; ld.global.nc.b16 %hs1, [%s3P1];\n    add.u64 %s3P0, %s3P0, 2; add.u64 %s3P1, %s3P1, 2;\n")
	if sm80 {
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, false)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 4096, 4096, false)
	} else {
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 0, 0, 0, 4)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 4096, 4096, 0, 4)
	}
	b.WriteString("    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%fu%d, %%f0, %%gs0, %%fu%d;\n", i, i, i)
	}
	for i := 8; i < 16; i++ {
		fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%fu%d, %%f0, %%gs1, %%fu%d;\n", i, i, i)
	}
	b.WriteString(`    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    bar.sync 0;
    @%pg bra LFFFN_LOOP;

    // In-Register SwiGLU(fg, fu) + Single-Barrier Coalesced 128-bit F16 Store!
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
    shr.u32 %u1, %tidx, 3;        // tok 0..31
    and.b32 %u0, %tidx, 7; shl.b32 %u0, %u0, 3; // row 0..56 step 8
    add.u32 %myRow, %rowBase, %u0;
    setp.ge.u32 %pg, %myRow, %M; @%pg bra LFFFN_EXIT;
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
	b.WriteString("LFFFN_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// Family Y: B=1 Long-Context attn_decode_f16_gqa_splitk (.maxntid + MinCTA + NWarps=2/4/8)
// ============================================================================

type LabAttnGQASplitKCfg struct {
	Name   string
	NWarps int // 2, 4, or 8
	MinCTA int // 0, 2, or 4
}

func EmitLabAttnGQASplitK(b *strings.Builder, targetSM int, cfg LabAttnGQASplitKCfg) {
	kvLd := mkLdPrefix(targetSM)
	nw := cfg.NWarps
	sRedPerHead := nw * 528
	sRedTotal := 4 * sRedPerHead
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
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxSeq,
    .param .u32 p_win,
    .param .u32 p_nSplits,
    .param .f32 p_scale
)
.maxntid 32, %d, 1
%s{
    .shared .align 16 .b32 s_Q[256];
    .shared .align 16 .b8  s_red[%d];
    .reg .pred %%p<4>, %%pD, %%pNoWrap, %%pG1, %%pG2, %%pG3, %%pGT0, %%pGT1, %%pGT2, %%pGT3;
    .reg .b16 %%hd0, %%hd1, %%hk, %%hv;
    .reg .b32 %%hq01, %%hq23, %%hk01, %%hk23, %%hp01, %%hp23;
    .reg .u32 %%lane, %%wid, %%ctaX, %%sp, %%nSplits, %%nQ, %%nKV, %%hd, %%maxSeq, %%win, %%kvDim;
    .reg .u32 %%seqLen, %%kvStart, %%tot, %%perS, %%tStart, %%tEnd, %%gqa, %%gTiles, %%kvh, %%gTile, %%qh0, %%gCnt, %%gIdx, %%slot, %%dIdx, %%t, %%i, %%u0, %%u1;
    .reg .u64 %%pq, %%pkc, %%pvc, %%pPart, %%pSeq, %%sQBase, %%sRedBase, %%sAddr, %%kvRowStride, %%hOff, %%off, %%addr;
    .reg .f32 %%scale, %%q0, %%q1, %%q2, %%q3, %%k0, %%k1, %%k2, %%k3, %%v0, %%v1, %%tmp;
    .reg .f32 %%m0, %%m1, %%m2, %%m3, %%l0, %%l1, %%l2, %%l3, %%dot0, %%dot1, %%dot2, %%dot3, %%mNew;
    .reg .f32 %%eO0, %%eN0, %%eN1, %%eN2, %%eN3;
    .reg .f32 %%o0_0, %%o0_1, %%o0_2, %%o0_3, %%o1_0, %%o1_1, %%o1_2, %%o1_3;
    .reg .f32 %%o2_0, %%o2_1, %%o2_2, %%o2_3, %%o3_0, %%o3_1, %%o3_2, %%o3_3;

    ld.param.u64 %%pq, [p_q]; ld.param.u64 %%pkc, [p_kc]; ld.param.u64 %%pvc, [p_vc];
    ld.param.u64 %%pPart, [p_part]; ld.param.u64 %%pSeq, [p_seqLenPtr];
    ld.param.u32 %%nQ, [p_nQ]; ld.param.u32 %%nKV, [p_nKV]; ld.param.u32 %%hd, [p_hd];
    ld.param.u32 %%maxSeq, [p_maxSeq]; ld.param.u32 %%win, [p_win]; ld.param.u32 %%nSplits, [p_nSplits];
    ld.param.f32 %%scale, [p_scale];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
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

    ld.global.u32 %%seqLen, [%%pSeq];
    mov.u32 %%kvStart, 0;
    setp.gt.u32 %%p0, %%win, 0;
    @!%%p0 bra LGQA_W;
    setp.gt.u32 %%p1, %%seqLen, %%win;
    @%%p1 sub.u32 %%kvStart, %%seqLen, %%win;
LGQA_W:
    sub.u32 %%tot, %%seqLen, %%kvStart;
    add.u32 %%u0, %%tot, %%nSplits; sub.u32 %%u0, %%u0, 1; div.u32 %%perS, %%u0, %%nSplits;
    mul.lo.u32 %%u0, %%sp, %%perS; add.u32 %%tStart, %%kvStart, %%u0;
    add.u32 %%tEnd, %%tStart, %%perS; min.u32 %%tEnd, %%tEnd, %%seqLen;
    setp.le.u32 %%pNoWrap, %%tEnd, %%maxSeq;

    mul.lo.u32 %%kvDim, %%nKV, %%hd;
    mul.wide.u32 %%kvRowStride, %%kvDim, 2;
    shl.b32 %%dIdx, %%lane, 2;
    setp.lt.u32 %%pD, %%dIdx, %%hd;

    mov.u64 %%sQBase, s_Q;
    mov.u32 %%i, %%wid;
LGQA_QL:
    setp.lt.and.u32 %%p0, %%i, %%gCnt, %%pD;
    @!%%p0 bra LGQA_QSYNC;
    add.u32 %%u1, %%qh0, %%i;
    mad.lo.u32 %%u0, %%u1, %%hd, %%dIdx;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pq, %%off;
    ld.global.nc.v4.f32 {%%q0, %%q1, %%q2, %%q3}, [%%addr];
    cvt.rn.f16.f32 %%hd0, %%q0; cvt.rn.f16.f32 %%hd1, %%q1; mov.b32 %%hq01, {%%hd0, %%hd1};
    cvt.rn.f16.f32 %%hk,  %%q2; cvt.rn.f16.f32 %%hv,  %%q3; mov.b32 %%hq23, {%%hk,  %%hv};
    mul.wide.u32 %%off, %%i, 256; add.u64 %%addr, %%sQBase, %%off;
    mul.wide.u32 %%off, %%lane, 8; add.u64 %%addr, %%addr, %%off;
    st.shared.v2.b32 [%%addr], {%%hq01, %%hq23};
    add.u32 %%i, %%i, %d; bra LGQA_QL;
LGQA_QSYNC:
    bar.sync 0;

    mul.wide.u32 %%off, %%lane, 8; add.u64 %%sQBase, %%sQBase, %%off;
    mul.wide.u32 %%hOff, %%kvh, %%hd; shl.b64 %%hOff, %%hOff, 1;
    mul.wide.u32 %%off, %%dIdx, 2; add.u64 %%hOff, %%hOff, %%off;

    mov.f32 %%m0, 0fFF7FFFFF; mov.f32 %%l0, 0f00000000;
    mov.f32 %%m1, 0fFF7FFFFF; mov.f32 %%l1, 0f00000000;
    mov.f32 %%m2, 0fFF7FFFFF; mov.f32 %%l2, 0f00000000;
    mov.f32 %%m3, 0fFF7FFFFF; mov.f32 %%l3, 0f00000000;
    mov.f32 %%o0_0, 0f00000000; mov.f32 %%o0_1, 0f00000000; mov.f32 %%o0_2, 0f00000000; mov.f32 %%o0_3, 0f00000000;
    mov.f32 %%o1_0, 0f00000000; mov.f32 %%o1_1, 0f00000000; mov.f32 %%o1_2, 0f00000000; mov.f32 %%o1_3, 0f00000000;
    mov.f32 %%o2_0, 0f00000000; mov.f32 %%o2_1, 0f00000000; mov.f32 %%o2_2, 0f00000000; mov.f32 %%o2_3, 0f00000000;
    mov.f32 %%o3_0, 0f00000000; mov.f32 %%o3_1, 0f00000000; mov.f32 %%o3_2, 0f00000000; mov.f32 %%o3_3, 0f00000000;

    mul.f32 %%scale, %%scale, 0f3FB8AA3B;
    add.u32 %%t, %%tStart, %%wid;
LGQA_L:
    setp.ge.u32 %%p0, %%t, %%tEnd; @%%p0 bra LGQA_M;
    mov.u32 %%slot, %%t;
    @!%%pNoWrap rem.u32 %%slot, %%t, %%maxSeq;
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;

    mov.b32 %%hk01, 0; mov.b32 %%hk23, 0;
    mov.b32 %%hp01, 0; mov.b32 %%hp23, 0;
    @%%pD add.u64 %%addr, %%pkc, %%off; @%%pD %s.v2.b32 {%%hk01, %%hk23}, [%%addr];
    @%%pD add.u64 %%addr, %%pvc, %%off; @%%pD %s.v2.b32 {%%hp01, %%hp23}, [%%addr];
`, cfg.Name, nw, minDir, sRedTotal, nw, kvLd, kvLd)

	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra LGQA_VACC;\n", g)
		}
		fmt.Fprintf(b, `    mov.f32 %%dot%d, 0f00000000;
    @!%%pD bra LGQA_R%d;
    ld.shared.v2.b32 {%%hq01, %%hq23}, [%%sQBase + %d];
    mul.f16x2 %%hq01, %%hq01, %%hk01;
    fma.rn.f16x2 %%hq01, %%hq23, %%hk23, %%hq01;
    mov.b32 {%%hd0, %%hd1}, %%hq01;
    cvt.f32.f16 %%k0, %%hd0; cvt.f32.f16 %%k1, %%hd1;
    add.f32 %%dot%d, %%k0, %%k1;
LGQA_R%d:
`, g, g, g*256, g, g)
		warpReduceSumF32(b, fmt.Sprintf("%%dot%d", g), "%tmp")
		fmt.Fprintf(b, `    mul.f32 %%dot%d, %%dot%d, %%scale;
    setp.gt.f32 %%pGT%d, %%dot%d, %%m%d;
    @%%pGT%d sub.f32 %%tmp, %%m%d, %%dot%d;
    @!%%pGT%d sub.f32 %%tmp, %%dot%d, %%m%d;
    ex2.approx.f32 %%eN%d, %%tmp;
    @%%pGT%d mov.f32 %%m%d, %%dot%d;
    @%%pGT%d fma.rn.f32 %%l%d, %%l%d, %%eN%d, 0f3F800000;
    @!%%pGT%d add.f32 %%l%d, %%l%d, %%eN%d;
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString(`LGQA_VACC:
    @!%pD bra LGQA_N;
    mov.b32 {%hd0, %hd1}, %hp01; cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1;
    mov.b32 {%hk,  %hv},  %hp23; cvt.f32.f16 %k2, %hk;  cvt.f32.f16 %k3, %hv;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra LGQA_N;\n", g)
		}
		fmt.Fprintf(b, `    @%%pGT%d bra LGQA_VGT%d;
    fma.rn.f32 %%o%d_0, %%eN%d, %%k0, %%o%d_0;
    fma.rn.f32 %%o%d_1, %%eN%d, %%k1, %%o%d_1;
    fma.rn.f32 %%o%d_2, %%eN%d, %%k2, %%o%d_2;
    fma.rn.f32 %%o%d_3, %%eN%d, %%k3, %%o%d_3;
    bra LGQA_VD%d;
LGQA_VGT%d:
    fma.rn.f32 %%o%d_0, %%o%d_0, %%eN%d, %%k0;
    fma.rn.f32 %%o%d_1, %%o%d_1, %%eN%d, %%k1;
    fma.rn.f32 %%o%d_2, %%o%d_2, %%eN%d, %%k2;
    fma.rn.f32 %%o%d_3, %%o%d_3, %%eN%d, %%k3;
LGQA_VD%d:
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	fmt.Fprintf(b, `LGQA_N:
    add.u32 %%t, %%t, %d; bra LGQA_L;

LGQA_M:
    mov.u64 %%sRedBase, s_red;
    mul.wide.u32 %%off, %%wid, 528; add.u64 %%sAddr, %%sRedBase, %%off;
    setp.eq.u32 %%p0, %%lane, 0;
`, nw)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra LGQA_MSYNC;\n", g)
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
	fmt.Fprintf(b, `LGQA_MSYNC:
    bar.sync 0;

    mov.u32 %%gIdx, %%wid;
LGQA_GL:
    setp.ge.u32 %%p0, %%gIdx, %%gCnt; @%%p0 bra LGQA_EXIT;
    mov.u64 %%sRedBase, s_red;
    mul.wide.u32 %%off, %%gIdx, %d; add.u64 %%sRedBase, %%sRedBase, %%off;
    mov.f32 %%m0, 0fFF7FFFFF; mov.f32 %%l0, 0f00000000;
    mov.f32 %%q0, 0f00000000; mov.f32 %%q1, 0f00000000; mov.f32 %%q2, 0f00000000; mov.f32 %%q3, 0f00000000;
    mov.u32 %%i, 0;
LGQA_ML:
    setp.ge.u32 %%p0, %%i, %d; @%%p0 bra LGQA_MWR;
    mul.wide.u32 %%off, %%i, 528; add.u64 %%sAddr, %%sRedBase, %%off;
    ld.shared.f32 %%v0, [%%sAddr]; ld.shared.f32 %%v1, [%%sAddr + 4];
    setp.le.f32 %%p1, %%v1, 0f00000000; @%%p1 bra LGQA_MN;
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
LGQA_MN:
    add.u32 %%i, %%i, 1; bra LGQA_ML;
LGQA_MWR:
    // Write split partial to dAttnPart[(qh0+gIdx)*nSplits + sp] with stride (hd+2) floats!
    add.u32 %%u1, %%qh0, %%gIdx;
    mad.lo.u32 %%u0, %%u1, %%nSplits, %%sp;
    add.u32 %%u1, %%hd, 2;
    mul.lo.u32 %%u0, %%u0, %%u1;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%sAddr, %%pPart, %%off;
    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 st.global.f32 [%%sAddr], %%m0;
    @%%p0 st.global.f32 [%%sAddr + 4], %%l0;
    @%%pD mul.wide.u32 %%off, %%dIdx, 4; @%%pD add.u64 %%addr, %%sAddr, %%off;
    @%%pD st.global.v2.f32 [%%addr + 8], {%%q0, %%q1};
    @%%pD st.global.v2.f32 [%%addr + 16], {%%q2, %%q3};
    add.u32 %%gIdx, %%gIdx, %d; bra LGQA_GL;
LGQA_EXIT:
    ret;
}
`, sRedPerHead, nw, nw)
}
