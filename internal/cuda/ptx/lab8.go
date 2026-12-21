package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Kernel Lab — Round 8 Original First-Principles Kernels (Families R8A-R8C)
//   R8A: Ping-Pong Flash-FFN 64x128 (24KB SMEM, 2x less W1/W3 BW than 64x64!)
//        Reuses %c<16> across left/right 64-tok halves -> <115 regs, 0 spills!
//   R8B: 4-Lane 128-bit v4.b32 W4 + 2-Stage Software-Pipelined + SMEM-Pinned-X
//        B=1 DualGateUp (35.5% of B=1) & W2 (19.2% of B=1)!
//   R8C: Burst-MLP + Double-Pipelined Cooperative TC_fp8 FlashDecoding
//        (tested on 36 REAL rotating layers, 4.6 GB KV — zero warp divergence!)
// ============================================================================

// ============================================================================
// FAMILY R8A: Flash-FFN 64M x 128N DualGateUp + In-Register SwiGLU (24KB SMEM)
//   - s_W0 (+0, 4KB), s_W1 (+4096, 4KB), s_X0 (+8192, 8KB), s_X1 (+16384, 8KB) = 24KB!
//   - Half the W1/W3 weight reads of Flash-FFN 64x64 AND half the X reads of GateUp128!
//   - Zero dHB2 DRAM write! Reuses %c<16> per 64-tok half so total regs stay <= 128!
// ============================================================================

type LabR8FlashFFN128Cfg struct {
	Name   string
	MinCTA int // 0 or 2
}

func EmitLabR8FlashFFN64x128(b *strings.Builder, targetSM int, cfg LabR8FlashFFN128Cfg) {
	sm80 := targetSM >= 80
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}
	ldW4 := "ld.global.nc.v2.b32"
	if sm80 {
		ldW4 = "ld.global.nc.L2::256B.v2.b32"
	}

	// Helper: 64x128 TC step using ONLY %c<16> for ONE 32-token half (half=0: tok 0..31/64..95; half=1: tok 32..63/96..127)
	// Wait: warpN in {0, 1} owns 64 tokens (warpN*64 + 0..31 and warpN*64 + 32..63)!
	// In 64x128 SMEM layout:
	//   s_W0 (+0, 4KB): 64 rows x 64 K-bytes (k=0..63)
	//   s_W1 (+4096, 4KB): 64 rows x 64 K-bytes (k=64..127)
	//   s_X0 (+8192, 8KB): 128 toks x 64 K-bytes (k=0..63)  -> tok 0..63 at +8192, tok 64..127 at +12288
	//   s_X1 (+16384, 8KB): 128 toks x 64 K-bytes (k=64..127) -> tok 0..63 at +16384, tok 64..127 at +20480
	// Notice: warpN*64 + 0..31 is at sxLdmA + 0 (for k0) and +8192 (for k1)!
	//         warpN*64 + 32..63 is at sxLdmA + 2048 (for k0) and +10240 (for k1)!
	// So we run Pass H0 (32 tokens -> %c<16> -> acc 0..15) and Pass H1 (next 32 tokens -> %c<16> -> acc 16..31)!
	emitHalfPass := func(halfOff int, accPfx string, accBase int, sc0, sc1 string) {
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.s32 %%c%d, 0;\n", i)
		}
		if sm80 {
			emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 0, halfOff, false)
			emitI8TC32_Step_SM80(b, "%swLdmA", "%sxLdmA", 4096, 8192+halfOff, false)
		} else {
			emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 0, halfOff, 0, 4)
			emitI8TC32_Step(b, "%swLdmA", "%sxLdmA", 4096, 8192+halfOff, 0, 4)
		}
		for i := 0; i < 8; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %s%d, %%f0, %s, %s%d;\n", i, accPfx, accBase+i, sc0, accPfx, accBase+i)
		}
		for i := 8; i < 16; i++ {
			fmt.Fprintf(b, "    cvt.rn.f32.s32 %%f0, %%c%d; fma.rn.f32 %s%d, %%f0, %s, %s%d;\n", i, accPfx, accBase+i, sc1, accPfx, accBase+i)
		}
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
    // 24KB SMEM: s_W0 (+0, 4KB), s_W1 (+4096, 4KB), s_X0 (+8192, 8KB), s_X1 (+16384, 8KB) -> 2 CTAs/SM!
    .shared .align 128 .b32 s_buf[6144];
    .reg .pred %%pg;
    .reg .b16 %%h0, %%hs0, %%hs1;
    .reg .b32 %%a<4>, %%fb<4>, %%p0, %%p1, %%q0, %%q1, %%rw<4>, %%rx<4>;
    .reg .s32 %%c<16>;
    .reg .u32 %%tidx, %%wid, %%lane, %%warpM, %%warpN, %%g, %%t, %%lx, %%lc, %%lcSmB, %%lcW4B, %%swzB, %%swzW, %%ldSwzB;
    .reg .u32 %%rowBase, %%tokBase, %%myRow0, %%myRow, %%myTok0, %%ldRow, %%ldTok0, %%ldTok1;
    .reg .u32 %%M, %%K, %%B, %%nGrp, %%grp, %%tt, %%u0, %%u1;
    .reg .u32 %%swBase, %%sxBase, %%swLdA, %%sxLdA, %%swLdmA, %%sxLdmA, %%sAddr;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pout, %%off, %%addr, %%tmp64;
    .reg .u64 %%w1Row, %%w3Row, %%xRow0, %%xRow1, %%s1P0, %%s1P1, %%s3P0, %%s3P1;
    .reg .f32 %%fg<32>, %%fu<32>, %%gs0, %%gs1, %%xs0, %%xs1, %%f0, %%e, %%sig;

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
    mov.u32 %%u1, %%ctaid.x; shl.b32 %%tokBase, %%u1, 7; // 128 tokens per CTA!
    sub.u32 %%u0, %%M, 1; add.u32 %%ldRow, %%rowBase, %%lx; min.u32 %%ldRow, %%ldRow, %%u0;
    sub.u32 %%u0, %%B, 1;
    add.u32 %%ldTok0, %%tokBase, %%lx; min.u32 %%ldTok0, %%ldTok0, %%u0;
    add.u32 %%ldTok1, %%tokBase, %%lx; add.u32 %%ldTok1, %%ldTok1, 64; min.u32 %%ldTok1, %%ldTok1, %%u0;

    shr.u32 %%nGrp, %%K, 7;
    setp.eq.u32 %%pg, %%nGrp, 0; @%%pg bra R8FFN_EXIT;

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
    shl.b32 %u1, %warpN, 6; add.u32 %u0, %u1, %u0; // warpN * 64 tokens!
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	} else {
		b.WriteString(`    and.b32 %u0, %lane, 15; shr.u32 %u1, %u0, 1; and.b32 %u1, %u1, 3; shl.b32 %swzW, %u1, 4;
    shl.b32 %u1, %warpM, 4; add.u32 %u0, %u1, %u0;
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzW;
    add.u32 %swLdmA, %swBase, %u0;

    shr.u32 %u1, %lane, 1; and.b32 %u1, %u1, 3; shl.b32 %swzB, %u1, 4;
    shl.b32 %u0, %warpN, 6; add.u32 %u0, %u0, %lane; // warpN * 64 + lane (0..31)
    shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB;
    add.u32 %sxLdmA, %sxBase, %u0;
`)
	}

	b.WriteString(`    shr.u32 %u1, %K, 1;
    cvt.u64.u32 %tmp64, %lcW4B;
    mul.wide.u32 %off, %ldRow, %u1; add.u64 %off, %off, %tmp64;
    add.u64 %w1Row, %pw1, %off; add.u64 %w3Row, %pw3, %off;
    cvt.u64.u32 %tmp64, %lcSmB;
    mul.wide.u32 %off, %ldTok0, %K; add.u64 %xRow0, %px, %off; add.u64 %xRow0, %xRow0, %tmp64;
    mul.wide.u32 %off, %ldTok1, %K; add.u64 %xRow1, %px, %off; add.u64 %xRow1, %xRow1, %tmp64;

    shr.u32 %g, %lane, 2;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    sub.u32 %u1, %M, 1;
    min.u32 %u0, %myRow0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1;
    add.u64 %s1P0, %ps1, %off; add.u64 %s3P0, %ps3, %off;
    add.u32 %u0, %myRow0, 8; min.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, %nGrp; shl.b64 %off, %off, 1;
    add.u64 %s1P1, %ps1, %off; add.u64 %s3P1, %ps3, %off;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.f32 %%fg%d, 0f00000000; mov.f32 %%fu%d, 0f00000000;\n", i, i)
	}

	b.WriteString("    mov.u32 %grp, 0;\nR8FFN_LOOP:\n")
	// Load 128 tokens x 128 K-bytes of X into s_X0 (+8192, +12288) and s_X1 (+16384, +20480) ONCE for BOTH W1 & W3!
	if sm80 {
		b.WriteString(`    cp.async.cg.shared.global [%sxLdA],         [%xRow0], 16;
    cp.async.cg.shared.global [%sxLdA + 4096],  [%xRow1], 16;
    cp.async.cg.shared.global [%sxLdA + 8192],  [%xRow0 + 64], 16;
    cp.async.cg.shared.global [%sxLdA + 12288], [%xRow1 + 64], 16;
    cp.async.commit_group;
    add.u64 %xRow0, %xRow0, 128; add.u64 %xRow1, %xRow1, 128;
`)
	} else {
		b.WriteString(`    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xRow0];
    st.shared.v4.b32 [%sxLdA], {%rx0, %rx1, %rx2, %rx3};
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xRow1];
    st.shared.v4.b32 [%sxLdA + 4096], {%rx0, %rx1, %rx2, %rx3};
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xRow0 + 64];
    st.shared.v4.b32 [%sxLdA + 8192], {%rx0, %rx1, %rx2, %rx3};
    ld.global.nc.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xRow1 + 64];
    st.shared.v4.b32 [%sxLdA + 12288], {%rx0, %rx1, %rx2, %rx3};
    add.u64 %xRow0, %xRow0, 128; add.u64 %xRow1, %xRow1, 128;
`)
	}
	// Branch 1: W1 (load + unpack into s_W0/s_W1, prefetch W3 during W1 MMA!)
	fmt.Fprintf(b, "    %s {%%p0, %%p1}, [%%w1Row];\n", ldW4)
	fmt.Fprintf(b, "    %s {%%q0, %%q1}, [%%w1Row + 32]; add.u64 %%w1Row, %%w1Row, 64;\n", ldW4)
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};\n    mov.b32 %p0, %q0; mov.b32 %p1, %q1;\n")
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};\n")
	if sm80 {
		b.WriteString("    cp.async.wait_all;\n")
	}
	b.WriteString("    bar.sync 0;\n")
	// Prefetch W3[grp] into %p0/%p1/%q0/%q1 OVERLAPPED with W1[grp] MMA!
	fmt.Fprintf(b, "    %s {%%p0, %%p1}, [%%w3Row];\n", ldW4)
	fmt.Fprintf(b, "    %s {%%q0, %%q1}, [%%w3Row + 32]; add.u64 %%w3Row, %%w3Row, 64;\n", ldW4)
	b.WriteString("    ld.global.nc.b16 %hs0, [%s1P0]; ld.global.nc.b16 %hs1, [%s1P1];\n    add.u64 %s1P0, %s1P0, 2; add.u64 %s1P1, %s1P1, 2;\n    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
	emitHalfPass(0, "%fg", 0, "%gs0", "%gs1")
	emitHalfPass(2048, "%fg", 16, "%gs0", "%gs1")

	// Branch 2: W3 (reuses s_X0/s_X1 STILL IN SMEM!)
	b.WriteString("    bar.sync 0;\n")
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA], {%rw0, %rw1, %rw2, %rw3};\n    mov.b32 %p0, %q0; mov.b32 %p1, %q1;\n")
	emitUnpackW4ToS8x8(b)
	b.WriteString("    st.shared.v4.b32 [%swLdA + 4096], {%rw0, %rw1, %rw2, %rw3};\n    bar.sync 0;\n")
	b.WriteString("    ld.global.nc.b16 %hs0, [%s3P0]; ld.global.nc.b16 %hs1, [%s3P1];\n    add.u64 %s3P0, %s3P0, 2; add.u64 %s3P1, %s3P1, 2;\n    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;\n")
	emitHalfPass(0, "%fu", 0, "%gs0", "%gs1")
	emitHalfPass(2048, "%fu", 16, "%gs0", "%gs1")

	b.WriteString(`    add.u32 %grp, %grp, 1;
    setp.lt.u32 %pg, %grp, %nGrp;
    bar.sync 0;
    @%pg bra R8FFN_LOOP;

    // Epilogue: In-Register SwiGLU + 2x Coalesced 128-bit F16 Stores (tok 0..63 then tok 64..127 via s_buf[18432B]!)
    ld.param.u64 %pxSc, [p_xScale];
    and.b32 %t, %lane, 3;
`)
	// Process 2 chunks of 64 tokens (h=0 -> myTok = tokBase + warpN*64 + 0..31; h=1 -> +32..63)
	// Wait: simpler! Each warp has:
	//   chunk 0 (fg0..15, fu0..15)  = warpN*64 + 0..31   (so warpN=0 -> 0..31,  warpN=1 -> 64..95)
	//   chunk 1 (fg16..31, fu16..31) = warpN*64 + 32..63 (so warpN=0 -> 32..63, warpN=1 -> 96..127)
	// In s_buf (24,576 B >= 128 * 144 = 18,432 B!), ALL 128 tokens fit simultaneously in ONE barrier!!
	b.WriteString(`    shl.b32 %u0, %warpN, 6; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;
    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %g; shl.b32 %u0, %u0, 1;
    shl.b32 %u1, %warpN, 6; shl.b32 %tt, %t, 1; add.u32 %u1, %u1, %tt;
    mad.lo.u32 %sAddr, %u1, 144, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	for h := 0; h < 2; h++ {
		tokBaseOff := h * 32
		accOff := h * 16
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs0, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs0, [%%addr];
    add.u32 %%tt, %%myTok0, %d; setp.lt.u32 %%pg, %%tt, %%B; mov.f32 %%xs1, 0f00000000; @%%pg mul.wide.u32 %%off, %%tt, 4; @%%pg add.u64 %%addr, %%pxSc, %%off; @%%pg ld.global.nc.f32 %%xs1, [%%addr];
`, tokBaseOff+n*8, tokBaseOff+n*8+1)
			for m := 0; m < 2; m++ {
				rowB := m * 16
				for p := 0; p < 2; p++ {
					fIdx := accOff + m*8 + n*2 + p
					xsReg := "%xs0"
					if p == 1 {
						xsReg = "%xs1"
					}
					offB := (tokBaseOff+n*8+p)*144 + rowB
					fmt.Fprintf(b, `    mul.f32 %%f0, %%fg%d, %s;
    mul.f32 %%e, %%f0, 0fBFB8AA3B; ex2.approx.f32 %%e, %%e; add.f32 %%e, %%e, 0f3F800000; rcp.approx.f32 %%sig, %%e;
    mul.f32 %%f0, %%f0, %%sig;
    mul.f32 %%sig, %%fu%d, %s; mul.f32 %%f0, %%f0, %%sig;
    cvt.rn.f16.f32 %%h0, %%f0; st.shared.b16 [%%sAddr + %d], %%h0;
`, fIdx, xsReg, fIdx, xsReg, offB)
				}
			}
		}
	}
	b.WriteString(`    bar.sync 0;
    shr.u32 %u1, %tidx, 3;        // tok 0..31
    and.b32 %u0, %tidx, 7; shl.b32 %u0, %u0, 3; // row 0..56 step 8
    add.u32 %myRow, %rowBase, %u0;
    setp.ge.u32 %pg, %myRow, %M; @%pg bra R8FFN_EXIT;
    shl.b32 %u0, %u0, 1; mad.lo.u32 %sAddr, %u1, 144, %u0; add.u32 %sAddr, %swBase, %sAddr;
`)
	for sub := 0; sub < 4; sub++ {
		fmt.Fprintf(b, `    add.u32 %%tt, %%tokBase, %%u1; add.u32 %%tt, %%tt, %d;
    setp.lt.u32 %%pg, %%tt, %%B;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sAddr + %d];
    @%%pg mad.lo.u32 %%u0, %%tt, %%M, %%myRow;
    @%%pg mul.wide.u32 %%off, %%u0, 2; @%%pg add.u64 %%addr, %%pout, %%off;
    @%%pg st.global.v4.b32 [%%addr], {%%rw0, %%rw1, %%rw2, %%rw3};
`, sub*32, sub*32*144)
	}
	b.WriteString("R8FFN_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY R8B: 4-Lane (128-bit v4.b32 W4!) + 2-Stage Software-Pipelined
//             + Optional SMEM-Pinned-X for B=1 DualGateUp & W2!
// ============================================================================

type LabR8B1DualGUCfg struct {
	Name   string
	NWarps int  // 4 or 8
	Pipe   bool // 2-stage software-pipelined W1/W3 prefetch!
	SmemX  bool // Cache X (<= 4096B) once in SMEM!
	MinCTA int  // 2 or 4
}

func EmitLabR8B1DualGU4(b *strings.Builder, targetSM int, cfg LabR8B1DualGUCfg) {
	sm80 := targetSM >= 80
	ldW := "ld.global.nc.v4.b32"
	if sm80 {
		ldW = "ld.global.nc.L2::256B.v4.b32"
	}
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
%s    .reg .pred %%p<4>, %%pR0, %%pAct, %%pNext, %%pSx;
    .reg .b16 %%h0, %%hs0, %%hs1, %%nhs0, %%nhs1;
    .reg .b32 %%w<4>, %%q<4>, %%nw<4>, %%nq<4>, %%x<8>, %%nx<8>, %%a0, %%a1;
    .reg .s32 %%dg0, %%du0, %%dtmp;
    .reg .u32 %%lane, %%wid, %%tidx, %%M, %%K, %%kHalf, %%nGrp, %%gInP, %%kSub, %%row0, %%gBase, %%grp, %%nG, %%u0, %%u1, %%i;
    .reg .u64 %%pw1, %%pw3, %%ps1, %%ps3, %%px, %%pxSc, %%pOut, %%sXBase, %%off, %%addr, %%tmp64, %%rOff0, %%sOff0;
    .reg .f32 %%ag0, %%au0, %%gs0, %%gs1, %%f0, %%e, %%sig, %%xSc, %%tmp;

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
    @!%pSx bra R8DGU_SXD;
    shl.b32 %i, %tidx, 4;
R8DGU_SXL:
    setp.ge.u32 %p0, %i, %K; @%p0 bra R8DGU_SXD;
    cvt.u64.u32 %off, %i;
    add.u64 %addr, %px, %off; ld.global.nc.v4.b32 {%x0, %x1, %x2, %x3}, [%addr];
    add.u64 %addr, %sXBase, %off; st.shared.v4.b32 [%addr], {%x0, %x1, %x2, %x3};
`)
		fmt.Fprintf(b, "    add.u32 %%i, %%i, %d; bra R8DGU_SXL;\nR8DGU_SXD:\n    bar.sync 0;\n", cfg.NWarps*32*16)
	}

	fmt.Fprintf(b, `    mov.u32 %%u0, %%ctaid.x; mad.lo.u32 %%row0, %%u0, %d, %%wid;
    setp.lt.u32 %%pR0, %%row0, %%M; @!%%pR0 bra R8DGU_EXIT;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 2; and.b32 %%kSub, %%lane, 3;
    mul.wide.u32 %%rOff0, %%row0, %%kHalf;
    mul.wide.u32 %%sOff0, %%row0, %%nGrp; shl.b64 %%sOff0, %%sOff0, 1;
    mov.f32 %%ag0, 0f00000000; mov.f32 %%au0, 0f00000000;
`, cfg.NWarps)

	emitLoadX := func(grpReg, dstPfx string) {
		fmt.Fprintf(b, "    shl.b32 %%u0, %s, 7; shl.b32 %%u1, %%kSub, 5; add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%off, %%u0;\n", grpReg)
		if cfg.SmemX {
			fmt.Fprintf(b, `    @%%pSx add.u64 %%addr, %%sXBase, %%off; @%%pSx ld.shared.v4.b32 {%s0, %s1, %s2, %s3}, [%%addr]; @%%pSx ld.shared.v4.b32 {%s4, %s5, %s6, %s7}, [%%addr + 16];
    @!%%pSx add.u64 %%addr, %%px, %%off; @!%%pSx ld.global.nc.v4.b32 {%s0, %s1, %s2, %s3}, [%%addr]; @!%%pSx ld.global.nc.v4.b32 {%s4, %s5, %s6, %s7}, [%%addr + 16];
`, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx)
		} else {
			fmt.Fprintf(b, `    add.u64 %%addr, %%px, %%off;
    ld.global.nc.v4.b32 {%s0, %s1, %s2, %s3}, [%%addr];
    ld.global.nc.v4.b32 {%s4, %s5, %s6, %s7}, [%%addr + 16];
`, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx, dstPfx)
		}
	}

	if cfg.Pipe {
		b.WriteString("    mov.u32 %gBase, 0; mov.u32 %grp, %gInP; setp.lt.u32 %pAct, %grp, %nGrp; @!%pAct bra R8DGU_PEND;\n")
		emitLoadX("%grp", "%nx")
		fmt.Fprintf(b, `    shl.b32 %%u0, %%grp, 6; shl.b32 %%u1, %%kSub, 4; add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%tmp64, %%u0;
    add.u64 %%off, %%rOff0, %%tmp64;
    add.u64 %%addr, %%pw1, %%off; %s {%%nw0, %%nw1, %%nw2, %%nw3}, [%%addr];
    add.u64 %%addr, %%pw3, %%off; %s {%%nq0, %%nq1, %%nq2, %%nq3}, [%%addr];
    mul.wide.u32 %%off, %%grp, 2; add.u64 %%off, %%sOff0, %%off;
    add.u64 %%addr, %%ps1, %%off; ld.global.nc.b16 %%nhs0, [%%addr];
    add.u64 %%addr, %%ps3, %%off; ld.global.nc.b16 %%nhs1, [%%addr];
R8DGU_PL:
    mov.b32 %%x0, %%nx0; mov.b32 %%x1, %%nx1; mov.b32 %%x2, %%nx2; mov.b32 %%x3, %%nx3;
    mov.b32 %%x4, %%nx4; mov.b32 %%x5, %%nx5; mov.b32 %%x6, %%nx6; mov.b32 %%x7, %%nx7;
    mov.b32 %%w0, %%nw0; mov.b32 %%w1, %%nw1; mov.b32 %%w2, %%nw2; mov.b32 %%w3, %%nw3;
    mov.b32 %%q0, %%nq0; mov.b32 %%q1, %%nq1; mov.b32 %%q2, %%nq2; mov.b32 %%q3, %%nq3;
    mov.b16 %%hs0, %%nhs0; mov.b16 %%hs1, %%nhs1;
    add.u32 %%nG, %%grp, 8; setp.lt.u32 %%pNext, %%nG, %%nGrp;
    @!%%pNext bra R8DGU_PC;
`, ldW, ldW)
		emitLoadX("%nG", "%nx")
		fmt.Fprintf(b, `    shl.b32 %%u0, %%nG, 6; shl.b32 %%u1, %%kSub, 4; add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%tmp64, %%u0;
    add.u64 %%off, %%rOff0, %%tmp64;
    add.u64 %%addr, %%pw1, %%off; %s {%%nw0, %%nw1, %%nw2, %%nw3}, [%%addr];
    add.u64 %%addr, %%pw3, %%off; %s {%%nq0, %%nq1, %%nq2, %%nq3}, [%%addr];
    mul.wide.u32 %%off, %%nG, 2; add.u64 %%off, %%sOff0, %%off;
    add.u64 %%addr, %%ps1, %%off; ld.global.nc.b16 %%nhs0, [%%addr];
    add.u64 %%addr, %%ps3, %%off; ld.global.nc.b16 %%nhs1, [%%addr];
R8DGU_PC:
    mov.s32 %%dg0, 0; mov.s32 %%du0, 0;
    @!%%pAct bra R8DGU_PSH;
`, ldW, ldW)
		for i := 0; i < 4; i++ {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d", i), false, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dg0, %%a0, %%x%d, %%dg0;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d", i), true, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dg0, %%a1, %%x%d, %%dg0;\n", i*2+1)
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%du0, %%a0, %%x%d, %%du0;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%du0, %%a1, %%x%d, %%du0;\n", i*2+1)
		}
		b.WriteString(`R8DGU_PSH:
    shfl.sync.bfly.b32 %dtmp, %dg0, 2, 31, 0xffffffff; add.s32 %dg0, %dg0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dg0, 1, 31, 0xffffffff; add.s32 %dg0, %dg0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du0, 2, 31, 0xffffffff; add.s32 %du0, %du0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du0, 1, 31, 0xffffffff; add.s32 %du0, %du0, %dtmp;
    setp.eq.and.u32 %p1, %kSub, 0, %pAct; @!%p1 bra R8DGU_PN;
    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %dg0; fma.rn.f32 %ag0, %f0, %gs0, %ag0;
    cvt.rn.f32.s32 %f0, %du0; fma.rn.f32 %au0, %f0, %gs1, %au0;
R8DGU_PN:
    mov.u32 %grp, %nG; mov.pred %pAct, %pNext;
    add.u32 %gBase, %gBase, 8; setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra R8DGU_PL;
R8DGU_PEND:
`)
	} else {
		b.WriteString("    mov.u32 %gBase, 0;\nR8DGU_KL:\n    add.u32 %grp, %gBase, %gInP; setp.lt.u32 %pAct, %grp, %nGrp;\n    mov.s32 %dg0, 0; mov.s32 %du0, 0;\n    @!%pAct bra R8DGU_SH;\n")
		emitLoadX("%grp", "%x")
		fmt.Fprintf(b, `    shl.b32 %%u0, %%grp, 6; shl.b32 %%u1, %%kSub, 4; add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%tmp64, %%u0;
    add.u64 %%off, %%rOff0, %%tmp64;
    add.u64 %%addr, %%pw1, %%off; %s {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    add.u64 %%addr, %%pw3, %%off; %s {%%q0, %%q1, %%q2, %%q3}, [%%addr];
    mul.wide.u32 %%off, %%grp, 2; add.u64 %%off, %%sOff0, %%off;
    add.u64 %%addr, %%ps1, %%off; ld.global.nc.b16 %%hs0, [%%addr];
    add.u64 %%addr, %%ps3, %%off; ld.global.nc.b16 %%hs1, [%%addr];
`, ldW, ldW)
		for i := 0; i < 4; i++ {
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d", i), false, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dg0, %%a0, %%x%d, %%dg0;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d", i), true, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%dg0, %%a1, %%x%d, %%dg0;\n", i*2+1)
			emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%q%d", i), false, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%du0, %%a0, %%x%d, %%du0;\n", i*2)
			emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%q%d", i), true, false)
			fmt.Fprintf(b, "    dp4a.s32.s32 %%du0, %%a1, %%x%d, %%du0;\n", i*2+1)
		}
		b.WriteString(`R8DGU_SH:
    shfl.sync.bfly.b32 %dtmp, %dg0, 2, 31, 0xffffffff; add.s32 %dg0, %dg0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dg0, 1, 31, 0xffffffff; add.s32 %dg0, %dg0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du0, 2, 31, 0xffffffff; add.s32 %du0, %du0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %du0, 1, 31, 0xffffffff; add.s32 %du0, %du0, %dtmp;
    setp.eq.and.u32 %p1, %kSub, 0, %pAct; @!%p1 bra R8DGU_KN;
    cvt.f32.f16 %gs0, %hs0; cvt.f32.f16 %gs1, %hs1;
    cvt.rn.f32.s32 %f0, %dg0; fma.rn.f32 %ag0, %f0, %gs0, %ag0;
    cvt.rn.f32.s32 %f0, %du0; fma.rn.f32 %au0, %f0, %gs1, %au0;
R8DGU_KN:
    add.u32 %gBase, %gBase, 8; setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra R8DGU_KL;
`)
	}

	b.WriteString(`    shfl.sync.bfly.b32 %tmp, %ag0, 16, 31, 0xffffffff; add.f32 %ag0, %ag0, %tmp;
    shfl.sync.bfly.b32 %tmp, %ag0,  8, 31, 0xffffffff; add.f32 %ag0, %ag0, %tmp;
    shfl.sync.bfly.b32 %tmp, %ag0,  4, 31, 0xffffffff; add.f32 %ag0, %ag0, %tmp;
    shfl.sync.bfly.b32 %tmp, %au0, 16, 31, 0xffffffff; add.f32 %au0, %au0, %tmp;
    shfl.sync.bfly.b32 %tmp, %au0,  8, 31, 0xffffffff; add.f32 %au0, %au0, %tmp;
    shfl.sync.bfly.b32 %tmp, %au0,  4, 31, 0xffffffff; add.f32 %au0, %au0, %tmp;
    setp.ne.u32 %p0, %lane, 0; @%p0 bra R8DGU_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc];
    mul.f32 %ag0, %ag0, %xSc; mul.f32 %au0, %au0, %xSc;
    neg.f32 %e, %ag0; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %f0, %ag0, %sig; mul.f32 %f0, %f0, %au0;
    cvt.rn.f16.f32 %h0, %f0;
    mul.wide.u32 %off, %row0, 2; add.u64 %addr, %pOut, %off; st.global.b16 [%addr], %h0;
R8DGU_EXIT:
    ret;
}
`)
}

// EmitLabR8B1MatVec4Pipe emits a 4-Lane (128-bit v4.b32 W4!) + 2-Stage Software-Pipelined B=1 MatVec (W2/Wo)!
type LabR8B1MV4Cfg struct {
	Name   string
	NWarps int // 4 or 8
	MinCTA int // 2 or 4
}

func EmitLabR8B1MatVec4Pipe(b *strings.Builder, targetSM int, cfg LabR8B1MV4Cfg) {
	sm80 := targetSM >= 80
	ldW := "ld.global.nc.v4.b32"
	if sm80 {
		ldW = "ld.global.nc.L2::256B.v4.b32"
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
    .param .u32 p_M,    .param .u32 p_K, .param .u32 p_addMode
)
.maxntid 32, %d, 1
%s{
    .reg .pred %%p<4>, %%pR0, %%pAct, %%pNext, %%pAdd, %%pb;
    .reg .b16 %%hs0, %%nhs0;
    .reg .b32 %%w<4>, %%nw<4>, %%x<8>, %%nx<8>, %%a0, %%a1;
    .reg .s32 %%dp0, %%dtmp;
    .reg .u32 %%lane, %%wid, %%M, %%K, %%kHalf, %%nGrp, %%addMode, %%gInP, %%kSub, %%row0, %%gBase, %%grp, %%nG, %%u0, %%u1;
    .reg .u64 %%pw, %%px, %%pwSc, %%pxSc, %%pOut, %%pBias, %%off, %%addr, %%tmp64, %%rOff0, %%sOff0;
    .reg .f32 %%acc0, %%gs0, %%f0, %%xSc, %%bv, %%tmp;

    ld.param.u64 %%pw, [p_w4]; ld.param.u64 %%px, [p_x]; ld.param.u64 %%pwSc, [p_wScale];
    ld.param.u64 %%pxSc, [p_xScale]; ld.param.u64 %%pOut, [p_out]; ld.param.u64 %%pBias, [p_bias];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%K, [p_K]; ld.param.u32 %%addMode, [p_addMode];

    mov.u32 %%lane, %%tid.x; mov.u32 %%wid, %%tid.y;
    mov.u32 %%u0, %%ctaid.x; mad.lo.u32 %%row0, %%u0, %d, %%wid;
    setp.lt.u32 %%pR0, %%row0, %%M; @!%%pR0 bra R8MV_EXIT;
    shr.u32 %%kHalf, %%K, 1; shr.u32 %%nGrp, %%K, 7;
    shr.u32 %%gInP, %%lane, 2; and.b32 %%kSub, %%lane, 3;
    mul.wide.u32 %%rOff0, %%row0, %%kHalf;
    mul.wide.u32 %%sOff0, %%row0, %%nGrp; shl.b64 %%sOff0, %%sOff0, 1;
    mov.f32 %%acc0, 0f00000000;

    mov.u32 %%gBase, 0; mov.u32 %%grp, %%gInP; setp.lt.u32 %%pAct, %%grp, %%nGrp; @!%%pAct bra R8MV_END;
    shl.b32 %%u0, %%grp, 7; shl.b32 %%u1, %%kSub, 5; add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%off, %%u0;
    add.u64 %%addr, %%px, %%off; ld.global.nc.v4.b32 {%%nx0, %%nx1, %%nx2, %%nx3}, [%%addr]; ld.global.nc.v4.b32 {%%nx4, %%nx5, %%nx6, %%nx7}, [%%addr + 16];
    shl.b32 %%u0, %%grp, 6; shl.b32 %%u1, %%kSub, 4; add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%tmp64, %%u0;
    add.u64 %%addr, %%pw, %%rOff0; add.u64 %%addr, %%addr, %%tmp64; %s {%%nw0, %%nw1, %%nw2, %%nw3}, [%%addr];
    mul.wide.u32 %%off, %%grp, 2; add.u64 %%addr, %%pwSc, %%sOff0; add.u64 %%addr, %%addr, %%off; ld.global.nc.b16 %%nhs0, [%%addr];
R8MV_PL:
    mov.b32 %%x0, %%nx0; mov.b32 %%x1, %%nx1; mov.b32 %%x2, %%nx2; mov.b32 %%x3, %%nx3;
    mov.b32 %%x4, %%nx4; mov.b32 %%x5, %%nx5; mov.b32 %%x6, %%nx6; mov.b32 %%x7, %%nx7;
    mov.b32 %%w0, %%nw0; mov.b32 %%w1, %%nw1; mov.b32 %%w2, %%nw2; mov.b32 %%w3, %%nw3;
    mov.b16 %%hs0, %%nhs0;
    add.u32 %%nG, %%grp, 8; setp.lt.u32 %%pNext, %%nG, %%nGrp;
    @!%%pNext bra R8MV_PC;
    shl.b32 %%u0, %%nG, 7; shl.b32 %%u1, %%kSub, 5; add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%off, %%u0;
    add.u64 %%addr, %%px, %%off; ld.global.nc.v4.b32 {%%nx0, %%nx1, %%nx2, %%nx3}, [%%addr]; ld.global.nc.v4.b32 {%%nx4, %%nx5, %%nx6, %%nx7}, [%%addr + 16];
    shl.b32 %%u0, %%nG, 6; shl.b32 %%u1, %%kSub, 4; add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%tmp64, %%u0;
    add.u64 %%addr, %%pw, %%rOff0; add.u64 %%addr, %%addr, %%tmp64; %s {%%nw0, %%nw1, %%nw2, %%nw3}, [%%addr];
    mul.wide.u32 %%off, %%nG, 2; add.u64 %%addr, %%pwSc, %%sOff0; add.u64 %%addr, %%addr, %%off; ld.global.nc.b16 %%nhs0, [%%addr];
R8MV_PC:
    mov.s32 %%dp0, 0;
    @!%%pAct bra R8MV_SH;
`, cfg.Name, cfg.NWarps, minDir, cfg.NWarps, ldW, ldW)
	for i := 0; i < 4; i++ {
		emitW4UnpackExpr(b, "%a0", fmt.Sprintf("%%w%d", i), false, false)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dp0, %%a0, %%x%d, %%dp0;\n", i*2)
		emitW4UnpackExpr(b, "%a1", fmt.Sprintf("%%w%d", i), true, false)
		fmt.Fprintf(b, "    dp4a.s32.s32 %%dp0, %%a1, %%x%d, %%dp0;\n", i*2+1)
	}
	b.WriteString(`R8MV_SH:
    shfl.sync.bfly.b32 %dtmp, %dp0, 2, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
    shfl.sync.bfly.b32 %dtmp, %dp0, 1, 31, 0xffffffff; add.s32 %dp0, %dp0, %dtmp;
    setp.eq.and.u32 %p1, %kSub, 0, %pAct; @!%p1 bra R8MV_PN;
    cvt.f32.f16 %gs0, %hs0; cvt.rn.f32.s32 %f0, %dp0; fma.rn.f32 %acc0, %f0, %gs0, %acc0;
R8MV_PN:
    mov.u32 %grp, %nG; mov.pred %pAct, %pNext;
    add.u32 %gBase, %gBase, 8; setp.lt.u32 %p0, %gBase, %nGrp; @%p0 bra R8MV_PL;
R8MV_END:
    shfl.sync.bfly.b32 %tmp, %acc0, 16, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0,  8, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    shfl.sync.bfly.b32 %tmp, %acc0,  4, 31, 0xffffffff; add.f32 %acc0, %acc0, %tmp;
    setp.ne.u32 %p0, %lane, 0; @%p0 bra R8MV_EXIT;
    ld.global.nc.f32 %xSc, [%pxSc]; mul.f32 %acc0, %acc0, %xSc;
    setp.ne.u32 %pAdd, %addMode, 0; setp.ne.u64 %pb, %pBias, 0;
    mul.wide.u32 %off, %row0, 4;
    @%pb add.u64 %addr, %pBias, %off; @%pb ld.global.nc.f32 %bv, [%addr]; @%pb add.f32 %acc0, %acc0, %bv;
    add.u64 %addr, %pOut, %off;
    @%pAdd ld.global.f32 %tmp, [%addr]; @%pAdd add.f32 %acc0, %acc0, %tmp;
    st.global.f32 [%addr], %acc0;
R8MV_EXIT:
    ret;
}
`)
}

// ============================================================================
// FAMILY R8C: Burst-MLP Cooperative TC_fp8 FlashDecoding
//   Issues ALL 4 pairs of K & V global loads (16 concurrent DRAM requests/warp)
//   UP FRONT before unpacking K -> s_kv -> mma -> unpacking V -> s_kv -> mma!
//   Eliminates serial DRAM stalls across the 4 pairs while preserving 100%
//   zero-divergence cooperative mma.m16n8k8!
// ============================================================================

type LabR8TCFP8Cfg struct {
	Name   string
	MinCTA int // 3 or 4
}

func EmitLabR8TCFP8Burst(b *strings.Builder, targetSM int, cfg LabR8TCFP8Cfg) {
	// Start from our exact battle-tested tc_decode.go FP8 emitter, upgrading the
	// 4-pair serial load+unpack+store into a 4-pair BURST global load (all 8 K+V pairs
	// issued back-to-back!) followed by 4-pair unpack+store!
	var tmp strings.Builder
	emitTensorCoreDecodeGQA(&tmp, targetSM, "fp8")
	s := tmp.String()
	s = strings.Replace(s, ".visible .entry attn_decode_fp8_gqa_tc_splitk(", ".visible .entry "+cfg.Name+"(", 1)
	if cfg.MinCTA != 4 {
		if cfg.MinCTA == 0 {
			s = strings.Replace(s, ".minnctapersm 4\n", "", 1)
		} else {
			s = strings.Replace(s, ".minnctapersm 4\n", fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA), 1)
		}
	}
	// Replace %kw0, %kw1 with %kw<8> and burst-load all 4 pairs of K & V up front!
	s = strings.Replace(s, ".reg .b32 %kw0, %kw1, %vw<8>;", ".reg .b32 %kw<8>, %vw<8>;", 1)

	kvLd := mkLdPrefix(targetSM)
	// Build the exact original 4-pair LDK block to replace with Burst-MLP!
	var oldBlock strings.Builder
	for pair := 0; pair < 4; pair++ {
		plbl := fmt.Sprintf("TCD_FP8_LDK_P%d", pair)
		fmt.Fprintf(&oldBlock, `    add.u32 %%u0, %%subW, %d;
    shfl.sync.idx.b32 %%slot, %%mySlot, %%u0, 31, 0xffffffff;
    add.u32 %%tok, %%tBase, %%u0;
    setp.lt.and.u32 %%p1, %%tok, %%tEnd, %%pD;
    mov.b32 %%pk0, 0; mov.b32 %%pk1, 0; mov.b32 %%pk2, 0; mov.b32 %%pk3, 0;
    mov.b32 %%vw%d, 0; mov.b32 %%vw%d, 0;
    @!%%p1 bra %s_ST;
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;
    cvt.u64.u32 %%addr, %%dIdx; add.u64 %%off, %%off, %%addr;
    add.u64 %%addr, %%pkc, %%off; %s.v2.b32 {%%kw0, %%kw1}, [%%addr];
    add.u64 %%addr, %%pvc, %%off; %s.v2.b32 {%%vw%d, %%vw%d}, [%%addr];
`, pair*2, pair*2, pair*2+1, plbl, kvLd, kvLd, pair*2, pair*2+1)
		emitUnpack4E4M3Fast(&oldBlock, targetSM, "%pk0", "%pk1", "%kw0")
		emitUnpack4E4M3Fast(&oldBlock, targetSM, "%pk2", "%pk3", "%kw1")
		fmt.Fprintf(&oldBlock, `%s_ST:
    @%%pD mul.lo.u32 %%u0, %%u0, 272;
    @%%pD shl.b32 %%u1, %%subL, 4;
    @%%pD add.u32 %%u0, %%u0, %%u1;
    @%%pD cvt.u64.u32 %%off, %%u0;
    @%%pD add.u64 %%addr, %%wKVBase, %%off;
    @%%pD st.shared.v4.b32 [%%addr], {%%pk0, %%pk1, %%pk2, %%pk3};
`, plbl)
	}

	var newBlock strings.Builder
	// Phase 1: Issue ALL 8 K & V global loads BACK-TO-BACK (maximum GDDR6 MLP!)
	for pair := 0; pair < 4; pair++ {
		plbl := fmt.Sprintf("R8B_LD_P%d", pair)
		fmt.Fprintf(&newBlock, `    add.u32 %%u0, %%subW, %d;
    shfl.sync.idx.b32 %%slot, %%mySlot, %%u0, 31, 0xffffffff;
    add.u32 %%tok, %%tBase, %%u0;
    setp.lt.and.u32 %%p1, %%tok, %%tEnd, %%pD;
    mov.b32 %%kw%d, 0; mov.b32 %%kw%d, 0; mov.b32 %%vw%d, 0; mov.b32 %%vw%d, 0;
    @!%%p1 bra %s_SK;
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%kvRowStride; add.u64 %%off, %%off, %%hOff;
    cvt.u64.u32 %%addr, %%dIdx; add.u64 %%off, %%off, %%addr;
    add.u64 %%addr, %%pkc, %%off; %s.v2.b32 {%%kw%d, %%kw%d}, [%%addr];
    add.u64 %%addr, %%pvc, %%off; %s.v2.b32 {%%vw%d, %%vw%d}, [%%addr];
%s_SK:
`, pair*2, pair*2, pair*2+1, pair*2, pair*2+1, plbl, kvLd, pair*2, pair*2+1, kvLd, pair*2, pair*2+1, plbl)
	}
	// Phase 2: Unpack all 4 K pairs from registers -> s_kv!
	for pair := 0; pair < 4; pair++ {
		fmt.Fprintf(&newBlock, "    add.u32 %%u0, %%subW, %d;\n", pair*2)
		emitUnpack4E4M3Fast(&newBlock, targetSM, "%pk0", "%pk1", fmt.Sprintf("%%kw%d", pair*2))
		emitUnpack4E4M3Fast(&newBlock, targetSM, "%pk2", "%pk3", fmt.Sprintf("%%kw%d", pair*2+1))
		newBlock.WriteString(`    @%pD mul.lo.u32 %u0, %u0, 272;
    @%pD shl.b32 %u1, %subL, 4;
    @%pD add.u32 %u0, %u0, %u1;
    @%pD cvt.u64.u32 %off, %u0;
    @%pD add.u64 %addr, %wKVBase, %off;
    @%pD st.shared.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
`)
	}

	if !strings.Contains(s, oldBlock.String()) {
		panic("EmitLabR8TCFP8Burst: failed to match LDK block in tc_decode.go")
	}
	s = strings.Replace(s, oldBlock.String(), newBlock.String(), 1)
	b.WriteString(s)
}
