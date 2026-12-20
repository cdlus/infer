package ptx

import (
	"fmt"
	"strings"
)

// emitStreamKGemmKernels emits Marlin-style Striped / Stream-K Persistent W4A8 Tensor Core GEMM
// (`gemm_w4a8_tc_64x64_streamk`) with zero wave quantization across any SM count (40 T4, 48 3070 Ti,
// 58 L4, 108 A100) and in-place L2 global reduction:
//
//   - Grid: (numCTAs, 1, 1) where numCTAs = min(totalWork, smCount * 2), Block: (256, 1, 1)
//   - Work units: totalWork = mTiles * bTiles * totalGrp (each unit = 128-elem W4G128 K-group of a 64x64 tile).
//   - Each persistent CTA claims a contiguous stripe [workStart, workEnd), processing full tiles with
//     zero synchronization overhead and split boundary tiles with:
//       * mode == 1 (residual add dX += W*X, e.g. Wo & W2): 100% lock-free, deadlock-free hardware L2
//         `red.global.add.f32` directly into dX (zero scratch buffer, zero second kernel launch!).
//       * mode == 0 (overwrite out = W*X): Marlin ordered serial L2 reduction via auto-resetting
//         `p_locks[outTile]` (zero cuMemset between calls, 100% CUDA-Graph compatible!).
func emitStreamKGemmKernels(b *strings.Builder, targetSM int) {
	sm80 := targetSM >= 80
	b.WriteString(`
.visible .entry gemm_w4a8_tc_64x64_streamk(
    .param .u64 p_w4,
    .param .u64 p_x,
    .param .u64 p_wScale,
    .param .u64 p_xScale,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u64 p_locks,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_mode
)
.maxntid 256, 1, 1
{
    .shared .align 128 .b32 s_buf[4096];

    .reg .pred %pg, %pb, %pr, %pFull, %pFirst, %pLast;
    .reg .b16 %hs0, %hs1;
    .reg .b32 %a<4>, %fb<4>, %p0, %p1, %rw<4>, %rx<4>;
    .reg .s32 %c<16>;
    .reg .u32 %tidx, %wid, %lane, %warpM, %warpN, %g, %t, %lx, %lc, %lcSmB, %lcW4B, %swzB, %swzW, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myRow, %myTok0, %ldRow, %ldTok;
    .reg .u32 %M, %K, %B, %mode, %mTiles, %bTiles, %numOutTiles, %totalGrp, %totalWork;
    .reg .u32 %numCTAs, %ctaIdx, %workStart, %workEnd, %curWork, %nextWork, %tileEnd, %outTile, %mTile, %bTile;
    .reg .u32 %grpStart, %grpEnd, %nGrp, %grp, %tt, %u0, %u1, %lockVal;
    .reg .u32 %swBase, %sxBase, %swLdA, %sxLdA, %swLdmA, %sxLdmA, %sAddr;
    .reg .u64 %pw, %px, %pwSc, %pxSc, %pout, %pbias, %plocks, %lockAddr, %off, %addr, %tmp64;
    .reg .u64 %wLdRow, %xLdRow, %scPtr0, %scPtr1;
    .reg .f32 %facc<16>, %gs0, %gs1, %xs<8>, %f0, %bv0, %bv1;

    ld.param.u64 %pw, [p_w4]; ld.param.u64 %px, [p_x]; ld.param.u64 %pwSc, [p_wScale];
    ld.param.u64 %pxSc, [p_xScale]; ld.param.u64 %pout, [p_out];
    ld.param.u64 %pbias, [p_bias]; ld.param.u64 %plocks, [p_locks];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %mode, [p_mode];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    shr.u32 %warpM, %wid, 1;
    and.b32 %warpN, %wid, 1;
    shr.u32 %g, %lane, 2;
    and.b32 %t, %lane, 3;

    shr.u32 %lx, %tidx, 2;
    and.b32 %lc, %tidx, 3;
    shl.b32 %lcSmB, %lc, 4;
    shl.b32 %lcW4B, %lc, 3;

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;
    and.b32 %u0, %lane, 15; shr.u32 %u0, %u0, 1; and.b32 %u0, %u0, 3; shl.b32 %swzW, %u0, 4;

    mov.u32 %swBase, s_buf;
    add.u32 %sxBase, %swBase, 8192;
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
    shl.b32 %u1, %warpN, 5; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	} else {
		b.WriteString(`    shl.b32 %u0, %warpM, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	}

	b.WriteString(`
    // Stream-K Striped Partitioning across all CTAs (ZERO tail waves on any SM count!)
    add.u32 %u0, %M, 63; shr.u32 %mTiles, %u0, 6;
    add.u32 %u0, %B, 63; shr.u32 %bTiles, %u0, 6;
    mul.lo.u32 %numOutTiles, %mTiles, %bTiles;
    shr.u32 %totalGrp, %K, 7;
    mul.lo.u32 %totalWork, %numOutTiles, %totalGrp;

    mov.u32 %ctaIdx, %ctaid.x;
    mov.u32 %numCTAs, %nctaid.x;
    mul.lo.u32 %u0, %ctaIdx, %totalWork;
    div.u32 %workStart, %u0, %numCTAs;
    add.u32 %u0, %ctaIdx, 1;
    mul.lo.u32 %u0, %u0, %totalWork;
    div.u32 %workEnd, %u0, %numCTAs;

    setp.eq.u32 %pr, %mode, 1;
    setp.ne.u64 %pb, %pbias, 0;

    mov.u32 %curWork, %workStart;
SKW4_OUTER:
    setp.ge.u32 %pg, %curWork, %workEnd; @%pg bra SKW4_EXIT;

    div.u32 %outTile, %curWork, %totalGrp;
    rem.u32 %grpStart, %curWork, %totalGrp;
    add.u32 %u0, %outTile, 1; mul.lo.u32 %tileEnd, %u0, %totalGrp;
    min.u32 %nextWork, %workEnd, %tileEnd;
    sub.u32 %nGrp, %nextWork, %curWork;
    add.u32 %grpEnd, %grpStart, %nGrp;

    // Decode outTile -> (mTile, bTile)
    rem.u32 %mTile, %outTile, %mTiles;
    div.u32 %bTile, %outTile, %mTiles;
    shl.b32 %rowBase, %mTile, 6;
    shl.b32 %tokBase, %bTile, 6;

    sub.u32 %u0, %M, 1; add.u32 %ldRow, %rowBase, %lx; min.u32 %ldRow, %ldRow, %u0;
    sub.u32 %u0, %B, 1; add.u32 %ldTok, %tokBase, %lx; min.u32 %ldTok, %ldTok, %u0;

    shr.u32 %u1, %K, 1;
    shl.b32 %u0, %grpStart, 6; add.u32 %u0, %u0, %lcW4B; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow, %u1; add.u64 %wLdRow, %pw, %off; add.u64 %wLdRow, %wLdRow, %tmp64;

    shl.b32 %u0, %grpStart, 7; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldTok, %K; add.u64 %xLdRow, %px, %off; add.u64 %xLdRow, %xLdRow, %tmp64;

    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr0, %pwSc, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1;
    mad.lo.u32 %u0, %u0, %totalGrp, %grpStart; mul.wide.u32 %off, %u0, 2; add.u64 %scPtr1, %pwSc, %off;
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%facc%d, 0f00000000;\n", i)
	}

	// Inner W4A8 double-buffered TC loop over nGrp K-groups (identical to gemm_w4a8_tc_64x64!)
	if sm80 {
		b.WriteString(`
    cp.async.cg.shared.global [%sxLdA], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    cp.async.wait_all;
    bar.sync 0;

    mov.u32 %grp, 0;
SKW4_LOOP:
`)
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`    cp.async.cg.shared.global [%sxLdA + 4096], [%xLdRow], 16;
    cp.async.commit_group;
    ld.global.nc.L2::256B.v2.b32 {%p0, %p1}, [%wLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, 0, true)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%fb0, %fb1, %fb2, %fb3};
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
		emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 4096, 4096, true)
		b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
`)
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 8; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString(`    @!%pg bra SKW4_STORE;
    st.shared.v4.b32 [%swLdA], {%fb0, %fb1, %fb2, %fb3};
    cp.async.wait_all;
    bar.sync 0;
    bra SKW4_LOOP;
`)
	} else {
		b.WriteString(`
    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
`)
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    mov.u32 %grp, 0;
SKW4_LOOP:
`)
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		b.WriteString(`    ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    add.u64 %wLdRow, %wLdRow, 32; add.u64 %xLdRow, %xLdRow, 64;
    ld.global.nc.b16 %hs0, [%scPtr0]; ld.global.nc.b16 %hs1, [%scPtr1];
    add.u64 %scPtr0, %scPtr0, 2; add.u64 %scPtr1, %scPtr1, 2;
`)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 0, 0, 0, 4)
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA + 4096], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    @%pg ld.global.nc.v2.b32 {%p0, %p1}, [%wLdRow];
    @%pg ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    @%pg add.u64 %wLdRow, %wLdRow, 32;
    @%pg add.u64 %xLdRow, %xLdRow, 64;
`)
		emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 4096, 4096, 0, 4)
		b.WriteString(`    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
`)
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs0, %%facc%d;\n", i, i, i)
		}
		for i := 8; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %%facc%d, %%f0, %%gs1, %%facc%d;\n", i, i, i)
		}
		b.WriteString("    @!%pg bra SKW4_STORE;\n")
		emitUnpackW4ToS8x8(b)
		b.WriteString(`    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;
    bra SKW4_LOOP;
`)
	}

	// =========================================================================
	// MARLIN STRIPED / STREAM-K IN-PLACE L2 REDUCTION EPILOGUE
	// =========================================================================
	b.WriteString(`
SKW4_STORE:
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8, n*2, n*2)
		fmt.Fprintf(b, "    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs%d, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs%d, [%%addr];\n", n*8+1, n*2+1, n*2+1)
	}
	for m := 0; m < 2; m++ {
		for k := 0; k < 8; k++ {
			fmt.Fprintf(b, "    mul.f32 %%facc%d, %%facc%d, %%xs%d;\n", m*8+k, m*8+k, k)
		}
	}

	b.WriteString(`
    setp.eq.u32 %pFirst, %grpStart, 0;
    setp.eq.u32 %pLast, %grpEnd, %totalGrp;
    and.pred %pFull, %pFirst, %pLast;

    // Add bias ONLY on the first chunk of each output tile (grpStart == 0)!
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000;
    and.pred %pg, %pb, %pFirst;
    setp.lt.and.u32 %pg, %myRow0, %M, %pg;
    @%pg mul.wide.u32 %off, %myRow0, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv0, [%addr];
    add.u32 %myRow, %myRow0, 8;
    and.pred %pg, %pb, %pFirst;
    setp.lt.and.u32 %pg, %myRow, %M, %pg;
    @%pg mul.wide.u32 %off, %myRow, 4; @%pg add.u64 %addr, %pbias, %off; @%pg ld.global.nc.f32 %bv1, [%addr];
`)
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv0;\n", i, i)
	}
	for i := 8; i < 16; i++ {
		fmt.Fprintf(b, "    add.f32 %%facc%d, %%facc%d, %%bv1;\n", i, i)
	}

	b.WriteString(`
    // If mode == 0 (overwrite) AND split tile AND NOT first chunk: wait for prior chunk in L2!
    mul.wide.u32 %off, %outTile, 4; add.u64 %lockAddr, %plocks, %off;
    @%pFull bra SKW4_EPI_GO;
    @%pr bra SKW4_EPI_GO;
    @%pFirst bra SKW4_EPI_GO;
    setp.eq.u32 %pg, %tidx, 0;
    @!%pg bra SKW4_SPIN_SYNC;
SKW4_SPIN:
    ld.global.acquire.gpu.u32 %lockVal, [%lockAddr];
    setp.ne.u32 %pg, %lockVal, %grpStart;
    @%pg bra SKW4_SPIN;
SKW4_SPIN_SYNC:
    bar.sync 0;

SKW4_EPI_GO:
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 2;
    shl.b32 %u1, %t, 1; mad.lo.u32 %sAddr, %u1, 272, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	// 2 x 32-token coalesced SMEM staging -> global store / add / lock-free red.global.add.f32!
	for half := 0; half < 2; half++ {
		fmt.Fprintf(b, `    bar.sync 0;
    setp.eq.u32 %%pg, %%warpN, %d;
    @!%%pg bra SKW4_H%d_RD;
`, half, half)
		for m := 0; m < 2; m++ {
			rowB := m * 32
			for n := 0; n < 4; n++ {
				for p := 0; p < 2; p++ {
					fIdx := m*8 + n*2 + p
					offB := (n*8+p)*272 + rowB
					fmt.Fprintf(b, "    st.shared.f32 [%%sAddr + %d], %%facc%d;\n", offB, fIdx)
				}
			}
		}
		fmt.Fprintf(b, `SKW4_H%d_RD:
    bar.sync 0;
    shr.u32 %%u1, %%tidx, 4;                         // eTok = 0..15
    and.b32 %%u0, %%tidx, 15; shl.b32 %%u0, %%u0, 2; // eRow = 0,4,..,60
    add.u32 %%myRow, %%rowBase, %%u0;
    setp.ge.u32 %%pg, %%myRow, %%M; @%%pg bra SKW4_H%d_END;
    shl.b32 %%u0, %%u0, 2; mad.lo.u32 %%u0, %%u1, 272, %%u0; add.u32 %%u0, %%swBase, %%u0;
`, half, half)
		for sub := 0; sub < 2; sub++ {
			tokOff := half*32 + sub*16
			smOff := sub * 16 * 272
			lbl := fmt.Sprintf("SKW4_H%d_S%d", half, sub)
			fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @!%%pg bra %s_SK;
    ld.shared.v4.f32 {%%xs0, %%xs1, %%xs2, %%xs3}, [%%u0 + %d];
    mad.lo.u32 %%u1, %%tt, %%M, %%myRow; mul.wide.u32 %%off, %%u1, 4; add.u64 %%addr, %%pout, %%off;
    shr.u32 %%u1, %%tidx, 4; // restore eTok

    // Fast path 1: Full tile (mode==0 overwrite OR mode==1 residual add)
    @!%%pFull bra %s_SPLIT;
    @%%pr ld.global.v4.f32 {%%xs4, %%xs5, %%xs6, %%xs7}, [%%addr];
    @%%pr add.f32 %%xs0, %%xs0, %%xs4; @%%pr add.f32 %%xs1, %%xs1, %%xs5;
    @%%pr add.f32 %%xs2, %%xs2, %%xs6; @%%pr add.f32 %%xs3, %%xs3, %%xs7;
    st.global.v4.f32 [%%addr], {%%xs0, %%xs1, %%xs2, %%xs3};
    bra %s_SK;

%s_SPLIT:
    // Fast path 2: Split tile + mode==1 (Wo/W2 residual add) -> lock-free hardware L2 red.global.add.f32!
    @!%%pr bra %s_M0SPLIT;
    red.global.add.f32 [%%addr], %%xs0;
    red.global.add.f32 [%%addr + 4], %%xs1;
    red.global.add.f32 [%%addr + 8], %%xs2;
    red.global.add.f32 [%%addr + 12], %%xs3;
    bra %s_SK;

%s_M0SPLIT:
    // Split tile + mode==0 (ordered Marlin serial L2 reduction: .cg bypasses SM L1 for 100%% L2 coherency!)
    @!%%pFirst ld.global.cg.v4.f32 {%%xs4, %%xs5, %%xs6, %%xs7}, [%%addr];
    @!%%pFirst add.f32 %%xs0, %%xs0, %%xs4; @!%%pFirst add.f32 %%xs1, %%xs1, %%xs5;
    @!%%pFirst add.f32 %%xs2, %%xs2, %%xs6; @!%%pFirst add.f32 %%xs3, %%xs3, %%xs7;
    st.global.cg.v4.f32 [%%addr], {%%xs0, %%xs1, %%xs2, %%xs3};
%s_SK:
`, tokOff, lbl, smOff, lbl, lbl, lbl, lbl, lbl, lbl, lbl)
		}
		fmt.Fprintf(b, "SKW4_H%d_END:\n", half)
	}

	b.WriteString(`
    bar.sync 0;
    // Release Marlin lock for mode==0 split tiles (last chunk resets lock to 0 -> auto-resetting!)
    @%pFull bra SKW4_NEXT_TILE;
    @%pr bra SKW4_NEXT_TILE;
    fence.acq_rel.gpu;
    setp.eq.u32 %pg, %tidx, 0;
    @!%pg bra SKW4_NEXT_TILE;
    mov.u32 %u0, %grpEnd;
    @%pLast mov.u32 %u0, 0;
    st.global.release.gpu.u32 [%lockAddr], %u0;

SKW4_NEXT_TILE:
    mov.u32 %curWork, %nextWork;
    bra SKW4_OUTER;

SKW4_EXIT:
    ret;
}
`)
}
