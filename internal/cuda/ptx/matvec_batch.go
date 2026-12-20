package ptx

import (
	"fmt"
	"strings"
)

func emitMatVecBatchKernels(b *strings.Builder) {
	emitMatVecQ5_0A(b)
	emitMatVecQ4_K_TC8(b)
	emitMatVecQ6_KA_TC8(b)
	emitMatVecQ8_0SOA_TC8(b)
}

// matvec_q5_0a_q8_1: 24B aligned Q5_0A [f16 d, u16 pad, u32 qh, 16*u8 qs] x 40B Q8_1 via hardware dp4a!
// Uses carry-free magic multiplier 0x02040810 to expand 4 high-bits into 0x10101010 in 2 instructions.
// Grid: (ceil(M/4), B, 1), Block: (32, 4, 1)
func emitMatVecQ5_0A(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_q5_0a_q8_1(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_addRes
) {
    .reg .pred %p<4>;
    .reg .b16 %hd;
    .reg .u32 %lane, %wid, %row, %bidx, %M, %K, %nBlk, %blk, %addRes, %u0, %qh, %hb, %hm;
    .reg .s32 %dp, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3, %q;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %xp;
    .reg .f32 %acc, %dw, %dx, %xs, %tmp, %fsum;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M; @%p0 bra MVQ5_EXIT;

    mov.u32 %bidx, %ctaid.y;
    shr.u32 %nBlk, %K, 5;

    mul.wide.u32 %off, %row, %nBlk; mul.lo.u64 %off, %off, 24; add.u64 %wrow, %pw, %off;
    mul.wide.u32 %off, %bidx, %nBlk; mul.lo.u64 %off, %off, 40; add.u64 %px, %px, %off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %lane;
MVQ5_LOOP:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MVQ5_DONE;

    mul.wide.u32 %off, %blk, 24; add.u64 %wp, %wrow, %off;
    mul.wide.u32 %off, %blk, 40; add.u64 %xp, %px, %off;

    ld.global.b16 %hd, [%wp]; cvt.f32.f16 %dw, %hd;
    ld.global.u32 %qh, [%wp + 4];
    ld.global.f32 %dx, [%xp]; ld.global.f32 %xs, [%xp + 4];

    ld.global.v2.s32 {%w0, %w1}, [%wp + 8];
    ld.global.v2.s32 {%w2, %w3}, [%wp + 16];
    mov.s32 %dp, 0;

    ld.global.v2.s32 {%x0, %x1}, [%xp + 8];
    ld.global.v2.s32 {%x2, %x3}, [%xp + 16];
    and.b32 %hb, %qh, 15; mul.lo.u32 %hm, %hb, 0x02040810; and.b32 %hm, %hm, 0x10101010;
    and.b32 %q, %w0, 0x0f0f0f0f; or.b32 %q, %q, %hm; dp4a.s32.s32 %dp, %q, %x0, %dp;

    shr.b32 %hb, %qh, 4; and.b32 %hb, %hb, 15; mul.lo.u32 %hm, %hb, 0x02040810; and.b32 %hm, %hm, 0x10101010;
    and.b32 %q, %w1, 0x0f0f0f0f; or.b32 %q, %q, %hm; dp4a.s32.s32 %dp, %q, %x1, %dp;

    shr.b32 %hb, %qh, 8; and.b32 %hb, %hb, 15; mul.lo.u32 %hm, %hb, 0x02040810; and.b32 %hm, %hm, 0x10101010;
    and.b32 %q, %w2, 0x0f0f0f0f; or.b32 %q, %q, %hm; dp4a.s32.s32 %dp, %q, %x2, %dp;

    shr.b32 %hb, %qh, 12; and.b32 %hb, %hb, 15; mul.lo.u32 %hm, %hb, 0x02040810; and.b32 %hm, %hm, 0x10101010;
    and.b32 %q, %w3, 0x0f0f0f0f; or.b32 %q, %q, %hm; dp4a.s32.s32 %dp, %q, %x3, %dp;

    ld.global.v2.s32 {%x0, %x1}, [%xp + 24];
    ld.global.v2.s32 {%x2, %x3}, [%xp + 32];
    shr.b32 %hb, %qh, 16; and.b32 %hb, %hb, 15; mul.lo.u32 %hm, %hb, 0x02040810; and.b32 %hm, %hm, 0x10101010;
    shr.b32 %q, %w0, 4; and.b32 %q, %q, 0x0f0f0f0f; or.b32 %q, %q, %hm; dp4a.s32.s32 %dp, %q, %x0, %dp;

    shr.b32 %hb, %qh, 20; and.b32 %hb, %hb, 15; mul.lo.u32 %hm, %hb, 0x02040810; and.b32 %hm, %hm, 0x10101010;
    shr.b32 %q, %w1, 4; and.b32 %q, %q, 0x0f0f0f0f; or.b32 %q, %q, %hm; dp4a.s32.s32 %dp, %q, %x1, %dp;

    shr.b32 %hb, %qh, 24; and.b32 %hb, %hb, 15; mul.lo.u32 %hm, %hb, 0x02040810; and.b32 %hm, %hm, 0x10101010;
    shr.b32 %q, %w2, 4; and.b32 %q, %q, 0x0f0f0f0f; or.b32 %q, %q, %hm; dp4a.s32.s32 %dp, %q, %x2, %dp;

    shr.b32 %hb, %qh, 28; mul.lo.u32 %hm, %hb, 0x02040810; and.b32 %hm, %hm, 0x10101010;
    shr.b32 %q, %w3, 4; and.b32 %q, %q, 0x0f0f0f0f; or.b32 %q, %q, %hm; dp4a.s32.s32 %dp, %q, %x3, %dp;

    cvt.rn.f32.s32 %fsum, %dp;
    mul.f32 %tmp, %dx, %fsum;
    fma.rn.f32 %tmp, %xs, 0fC1800000, %tmp;
    fma.rn.f32 %acc, %dw, %tmp, %acc;

    add.u32 %blk, %blk, 32; bra MVQ5_LOOP;
MVQ5_DONE:
`)
	emitMatVecEpilogue(b, "MVQ5")
}

// ============================================================================
// 4-Warp In-CTA Split-K + 128-bit Parallel MLP + 130-TOPS INT8 TC Verify (B=2..16)
// ============================================================================
// All 4 warps in a CTA cooperate along K on the SAME 8 rows (4x higher SM warp
// occupancy on M=256..2048 -> hides all GDDR6 latency!), staging 128B cache lines
// into warp-local SMEM (bar.warp.sync), running mma.sync.m8n8k16.s8, and reducing
// across the 4 warps once in SMEM at the end (ZERO atomicAdd!).
// Grid: (ceil(M/8), ceil(B/8), 1), Block: (32, 4, 1) -> 8 rows/CTA, 4 Split-K warps!

func emitTC8SplitKReduceEpilogue(b *strings.Builder, pfx string) {
	b.WriteString(`
    // 4-warp Split-K reduction via s_W (reuses 1,024B of s_W -> 0 extra SMEM!)
    bar.sync 0;
    mov.u64 %addr, s_W;
    shl.b32 %u0, %wid, 8;            // wid * 256 bytes (64 floats)
    shl.b32 %rRow0, %lane, 3;        // lane * 8 bytes (2 floats: acc0, acc1)
    add.u32 %u0, %u0, %rRow0;
    cvt.u64.u32 %off, %u0;
    add.u64 %addr, %addr, %off;
    st.shared.f32 [%addr], %acc0;
    st.shared.f32 [%addr + 4], %acc1;
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra ` + pfx + `_EXIT;
    @!%pRowOk bra ` + pfx + `_EXIT;

    // Warp 0 accumulates warps 1, 2, 3
    ld.shared.f32 %tmp, [%addr + 256]; add.f32 %acc0, %acc0, %tmp;
    ld.shared.f32 %tmp, [%addr + 260]; add.f32 %acc1, %acc1, %tmp;
    ld.shared.f32 %tmp, [%addr + 512]; add.f32 %acc0, %acc0, %tmp;
    ld.shared.f32 %tmp, [%addr + 516]; add.f32 %acc1, %acc1, %tmp;
    ld.shared.f32 %tmp, [%addr + 768]; add.f32 %acc0, %acc0, %tmp;
    ld.shared.f32 %tmp, [%addr + 772]; add.f32 %acc1, %acc1, %tmp;

    setp.ne.u64 %p1, %pbias, 0;
    mov.f32 %bv, 0f00000000;
    @%p1 mul.wide.u32 %off, %row, 4;
    @%p1 add.u64 %addr, %pbias, %off;
    @%p1 ld.global.f32 %bv, [%addr];
    setp.ne.u32 %p2, %addRes, 0;

    @!%pT0 bra ` + pfx + `_EXIT;
    add.f32 %acc0, %acc0, %bv;
    mul.lo.u32 %u0, %tok0, %M; add.u32 %u0, %u0, %row;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pout, %off;
    @%p2 ld.global.f32 %tmp, [%addr];
    @%p2 add.f32 %acc0, %acc0, %tmp;
    st.global.f32 [%addr], %acc0;

    @!%pT1 bra ` + pfx + `_EXIT;
    add.f32 %acc1, %acc1, %bv;
    mul.lo.u32 %u0, %tok1, %M; add.u32 %u0, %u0, %row;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pout, %off;
    @%p2 ld.global.f32 %tmp, [%addr];
    @%p2 add.f32 %acc1, %acc1, %tmp;
    st.global.f32 [%addr], %acc1;
` + pfx + `_EXIT:
    ret;
}
`)
}

// matvec_q4_k_b8: 130-TOPS INT8 Tensor Core (mma.m8n8k16.s8) 32-Token Batched Q4_K x Q8_1!
// Reads every 144B Q4_K superblock ONCE across up to 32 tokens directly into registers (0 weight SMEM!),
// tiles x into 10KB XOR-swizzled bank-conflict-free SMEM, and runs hardware mma.m8n8k16.s8 (0 warp reductions!).
// Grid: (ceil(M/32), ceil(B/32), 1), Block: (32, 4, 1) -> 32 rows/CTA, 4 warps/CTA
func emitMatVecQ4_K_TC8(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_q4_k_b8(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
) {
    // 32 tokens x 256B XOR-swizzled int8 qs (8192B) + 32 tokens x 8 blocks x 8B {dx,xs} (2048B) = 10240B SMEM
    .shared .align 16 .b8 s_xqs[8192];
    .shared .align 16 .b8 s_xds[2048];
    .reg .pred %p<4>, %pRowOk, %pW0, %pScLo;
    .reg .b16 %hd, %hdmin;
    .reg .u32 %lane, %wid, %g, %t, %row, %safeRow, %tokBase, %bRem, %M, %K, %B, %nSB, %sb, %c, %addRes;
    .reg .u32 %ldBlk, %ldW, %ldHalf, %ldIn, %tCur, %u0, %u1, %swiz;
    .reg .u32 %scW0, %scW1, %scW2, %sh, %b0, %b1, %b2, %s0, %m0, %s1, %m1, %wA, %wB;
    .reg .s32 %wlo0, %wlo1, %whi0, %whi1, %x0, %x1, %x2, %x3, %dp0, %dp1, %dp2, %dp3;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %qsp, %xRowStride, %xp0, %sX, %sD;
    .reg .f32 %acc<8>, %d, %dmin, %d0, %d1, %dm0, %dm1, %dx0, %xs0, %dx1, %xs1, %f0, %f1, %bv, %tmp;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.y; shl.b32 %tokBase, %u0, 5;
    setp.ge.u32 %p0, %tokBase, %B; @%p0 bra MVQ4KB_EXIT;
    sub.u32 %bRem, %B, %tokBase;
    min.u32 %bRem, %bRem, 32;

    // Each warp owns 8 rows: g = lane>>2 (row within warp), t = lane&3 (4B K-word & output token pair!)
    shr.u32 %g, %lane, 2;
    and.b32 %t, %lane, 3;
    mov.u32 %u0, %ctaid.x; shl.b32 %u0, %u0, 5;
    shl.b32 %u1, %wid, 3; add.u32 %row, %u0, %u1; add.u32 %row, %row, %g;
    setp.lt.u32 %pRowOk, %row, %M;
    sub.u32 %u1, %M, 1;
    min.u32 %safeRow, %row, %u1;

    // Cooperative x load lane indices: ldBlk = lane>>2 (0..7), ldW = lane&3 (0..3 -> 8B v2.s32)
    mov.u32 %ldBlk, %g;
    mov.u32 %ldW, %t;
    shr.u32 %ldHalf, %ldW, 1;
    and.b32 %u0, %ldW, 1; shl.b32 %ldIn, %u0, 3;
    setp.eq.u32 %pW0, %ldW, 0;

    shr.u32 %nSB, %K, 8;
    mul.wide.u32 %off, %safeRow, %nSB; mul.lo.u64 %off, %off, 144; add.u64 %wrow, %pw, %off;
    mul.wide.u32 %xRowStride, %nSB, 320;
    cvt.u64.u32 %off, %tokBase; mul.lo.u64 %off, %off, %xRowStride; add.u64 %px, %px, %off;

    mov.u64 %sX, s_xqs;
    mov.u64 %sD, s_xds;

    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
    mov.f32 %acc2, 0f00000000; mov.f32 %acc3, 0f00000000;
    mov.f32 %acc4, 0f00000000; mov.f32 %acc5, 0f00000000;
    mov.f32 %acc6, 0f00000000; mov.f32 %acc7, 0f00000000;

    mov.u32 %sb, 0;
MVQ4KB_LOOP:
    setp.ge.u32 %p0, %sb, %nSB; @%p0 bra MVQ4KB_DONE;

    // 1. Cooperative 100%-coalesced XOR-swizzled x load into SMEM for all bRem tokens (<= 32)
    mov.u32 %tCur, %wid;
MVQ4KB_XLD:
    setp.ge.u32 %p1, %tCur, %bRem; @%p1 bra MVQ4KB_XSYNC;
    cvt.u64.u32 %off, %tCur; mul.lo.u64 %off, %off, %xRowStride; add.u64 %xp0, %px, %off;
    mul.wide.u32 %off, %sb, 320; add.u64 %xp0, %xp0, %off;
    mul.wide.u32 %off, %ldBlk, 40; add.u64 %xp0, %xp0, %off;
    shl.b32 %u0, %ldW, 3; add.u32 %u0, %u0, 8; cvt.u64.u32 %off, %u0; add.u64 %addr, %xp0, %off;
    ld.global.v2.s32 {%x0, %x1}, [%addr];

    // Bank-conflict-free XOR swizzle: swiz16 = (ldBlk*32 + ldHalf*16) ^ ((tCur & 7) << 4)
    shl.b32 %u0, %ldBlk, 5; shl.b32 %u1, %ldHalf, 4; or.b32 %u0, %u0, %u1;
    and.b32 %u1, %tCur, 7; shl.b32 %u1, %u1, 4; xor.b32 %swiz, %u0, %u1;
    shl.b32 %u0, %tCur, 8; add.u32 %u0, %u0, %swiz; add.u32 %u0, %u0, %ldIn;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sX, %off;
    st.shared.v2.s32 [%addr], {%x0, %x1};

    @%pW0 ld.global.v2.f32 {%dx0, %xs0}, [%xp0];
    @%pW0 shl.b32 %u0, %tCur, 6;
    @%pW0 shl.b32 %u1, %ldBlk, 3;
    @%pW0 add.u32 %u0, %u0, %u1;
    @%pW0 cvt.u64.u32 %off, %u0;
    @%pW0 add.u64 %addr, %sD, %off;
    @%pW0 st.shared.v2.f32 [%addr], {%dx0, %xs0};

    add.u32 %tCur, %tCur, 4;
    bra MVQ4KB_XLD;

MVQ4KB_XSYNC:
    bar.sync 0;

    // 2. Load 16B Q4_K superblock header ONCE for all 4 chunks & all 32 tokens
    mul.wide.u32 %off, %sb, 144; add.u64 %wp, %wrow, %off;
    ld.global.v4.u32 {%u0, %scW0, %scW1, %scW2}, [%wp];
    mov.b32 {%hd, %hdmin}, %u0;
    cvt.f32.f16 %d, %hd; cvt.f32.f16 %dmin, %hdmin;
    neg.f32 %dmin, %dmin;

    // 3. Process all 4 chunks of 64 elements via hardware mma.m8n8k16.s8 (130 TOPS!)
    mov.u32 %c, 0;
MVQ4KB_CLOOP:
    setp.ge.u32 %p0, %c, 4; @%p0 bra MVQ4KB_NEXT;
`)
	emitQ4KScaleDecodeFromRegs(b, "%c", "%s0", "%m0", "%s1", "%m1", "MVQ4KB_SC")
	b.WriteString(`
    cvt.rn.f32.u32 %d0, %s0; mul.f32 %d0, %d0, %d;
    cvt.rn.f32.u32 %d1, %s1; mul.f32 %d1, %d1, %d;
    cvt.rn.f32.u32 %dm0, %m0; mul.f32 %dm0, %dm0, %dmin;
    cvt.rn.f32.u32 %dm1, %m1; mul.f32 %dm1, %dm1, %dmin;

    // Load 32B chunk (4 lanes x 8B = 1 full 32B sector per row!) & unpack ONCE for all 32 tokens!
    shl.b32 %u0, %c, 5; add.u32 %u0, %u0, 16; shl.b32 %u1, %t, 2; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %qsp, %wp, %off;
    ld.global.u32 %wA, [%qsp];
    ld.global.u32 %wB, [%qsp + 16];
    and.b32 %wlo0, %wA, 0x0f0f0f0f;
    and.b32 %wlo1, %wB, 0x0f0f0f0f;
    shr.b32 %whi0, %wA, 4; and.b32 %whi0, %whi0, 0x0f0f0f0f;
    shr.b32 %whi1, %wB, 4; and.b32 %whi1, %whi1, 0x0f0f0f0f;
`)
	for tb := 0; tb < 4; tb++ {
		if tb > 0 {
			fmt.Fprintf(b, "    setp.le.u32 %%p1, %%bRem, %d; @%%p1 bra MVQ4KB_CNEXT;\n", tb*8)
		}
		fmt.Fprintf(b, `    // 8-token tile %d (tokens %d..%d): 4 hardware INT8 Tensor Core MMAs = 4,096 MACs!
    // xlo0: blk=2*c, half16=0 -> base = c*64
    shl.b32 %%u0, %%c, 6; shl.b32 %%u1, %%g, 4; xor.b32 %%swiz, %%u0, %%u1;
    shl.b32 %%u0, %%g, 8; add.u32 %%u0, %%u0, %%swiz; shl.b32 %%u1, %%t, 2; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sX, %%off;
    ld.shared.s32 %%x0, [%%addr + %d];

    // xlo1: blk=2*c, half16=1 -> base = c*64 + 16
    shl.b32 %%u0, %%c, 6; or.b32 %%u0, %%u0, 16; shl.b32 %%u1, %%g, 4; xor.b32 %%swiz, %%u0, %%u1;
    shl.b32 %%u0, %%g, 8; add.u32 %%u0, %%u0, %%swiz; shl.b32 %%u1, %%t, 2; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sX, %%off;
    ld.shared.s32 %%x1, [%%addr + %d];

    // xhi0: blk=2*c+1, half16=0 -> base = c*64 + 32
    shl.b32 %%u0, %%c, 6; or.b32 %%u0, %%u0, 32; shl.b32 %%u1, %%g, 4; xor.b32 %%swiz, %%u0, %%u1;
    shl.b32 %%u0, %%g, 8; add.u32 %%u0, %%u0, %%swiz; shl.b32 %%u1, %%t, 2; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sX, %%off;
    ld.shared.s32 %%x2, [%%addr + %d];

    // xhi1: blk=2*c+1, half16=1 -> base = c*64 + 48
    shl.b32 %%u0, %%c, 6; or.b32 %%u0, %%u0, 48; shl.b32 %%u1, %%g, 4; xor.b32 %%swiz, %%u0, %%u1;
    shl.b32 %%u0, %%g, 8; add.u32 %%u0, %%u0, %%swiz; shl.b32 %%u1, %%t, 2; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sX, %%off;
    ld.shared.s32 %%x3, [%%addr + %d];

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0; mov.s32 %%dp2, 0; mov.s32 %%dp3, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%dp0, %%dp1}, {%%wlo0}, {%%x0}, {%%dp0, %%dp1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%dp0, %%dp1}, {%%wlo1}, {%%x1}, {%%dp0, %%dp1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%dp2, %%dp3}, {%%whi0}, {%%x2}, {%%dp2, %%dp3};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%dp2, %%dp3}, {%%whi1}, {%%x3}, {%%dp2, %%dp3};

    // Scale output tokens tok0 = tb*8 + t*2 + 0, tok1 = tb*8 + t*2 + 1 (8-way broadcast -> 0 bank conflicts!)
    // blk 2*c (lo)
    shl.b32 %%u0, %%t, 7; shl.b32 %%u1, %%c, 4; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sD, %%off;
    ld.shared.v2.f32 {%%dx0, %%xs0}, [%%addr + %d];
    ld.shared.v2.f32 {%%dx1, %%xs1}, [%%addr + %d];
    cvt.rn.f32.s32 %%f0, %%dp0; mul.f32 %%tmp, %%d0, %%dx0; fma.rn.f32 %%acc%d, %%tmp, %%f0, %%acc%d;
    fma.rn.f32 %%acc%d, %%dm0, %%xs0, %%acc%d;
    cvt.rn.f32.s32 %%f1, %%dp1; mul.f32 %%tmp, %%d0, %%dx1; fma.rn.f32 %%acc%d, %%tmp, %%f1, %%acc%d;
    fma.rn.f32 %%acc%d, %%dm0, %%xs1, %%acc%d;

    // blk 2*c+1 (hi)
    ld.shared.v2.f32 {%%dx0, %%xs0}, [%%addr + %d];
    ld.shared.v2.f32 {%%dx1, %%xs1}, [%%addr + %d];
    cvt.rn.f32.s32 %%f0, %%dp2; mul.f32 %%tmp, %%d1, %%dx0; fma.rn.f32 %%acc%d, %%tmp, %%f0, %%acc%d;
    fma.rn.f32 %%acc%d, %%dm1, %%xs0, %%acc%d;
    cvt.rn.f32.s32 %%f1, %%dp3; mul.f32 %%tmp, %%d1, %%dx1; fma.rn.f32 %%acc%d, %%tmp, %%f1, %%acc%d;
    fma.rn.f32 %%acc%d, %%dm1, %%xs1, %%acc%d;
`, tb, tb*8, tb*8+7,
			tb*2048, tb*2048, tb*2048, tb*2048,
			tb*512, tb*512+64,
			tb*2, tb*2, tb*2, tb*2,
			tb*2+1, tb*2+1, tb*2+1, tb*2+1,
			tb*512+8, tb*512+72,
			tb*2, tb*2, tb*2, tb*2,
			tb*2+1, tb*2+1, tb*2+1, tb*2+1)
	}
	b.WriteString(`
MVQ4KB_CNEXT:
    add.u32 %c, %c, 1;
    bra MVQ4KB_CLOOP;

MVQ4KB_NEXT:
    bar.sync 0;
    add.u32 %sb, %sb, 1;
    bra MVQ4KB_LOOP;

MVQ4KB_DONE:
    @!%pRowOk bra MVQ4KB_EXIT;
    mov.f32 %bv, 0f00000000;
    setp.ne.u64 %p0, %pbias, 0;
    @%p0 mul.wide.u32 %off, %row, 4; @%p0 add.u64 %addr, %pbias, %off; @%p0 ld.global.f32 %bv, [%addr];
    setp.ne.u32 %p2, %addRes, 0;
`)
	for tb := 0; tb < 4; tb++ {
		fmt.Fprintf(b, `    // Store tile %d: tok0 = tokBase + %d + t*2, tok1 = tok0 + 1
    shl.b32 %%u0, %%t, 1; add.u32 %%u0, %%u0, %d;
    setp.ge.u32 %%p1, %%u0, %%bRem; @%%p1 bra MVQ4KB_EXIT;
    add.u32 %%u1, %%tokBase, %%u0; mad.lo.u32 %%u1, %%u1, %%M, %%row; mul.wide.u32 %%off, %%u1, 4; add.u64 %%addr, %%pout, %%off;
    add.f32 %%acc%d, %%acc%d, %%bv;
    @%%p2 ld.global.f32 %%tmp, [%%addr]; @%%p2 add.f32 %%acc%d, %%acc%d, %%tmp;
    st.global.f32 [%%addr], %%acc%d;

    add.u32 %%u0, %%u0, 1;
    setp.ge.u32 %%p1, %%u0, %%bRem; @%%p1 bra MVQ4KB_EXIT;
    add.u32 %%u1, %%tokBase, %%u0; mad.lo.u32 %%u1, %%u1, %%M, %%row; mul.wide.u32 %%off, %%u1, 4; add.u64 %%addr, %%pout, %%off;
    add.f32 %%acc%d, %%acc%d, %%bv;
    @%%p2 ld.global.f32 %%tmp, [%%addr]; @%%p2 add.f32 %%acc%d, %%acc%d, %%tmp;
    st.global.f32 [%%addr], %%acc%d;
`, tb, tb*8, tb*8,
			tb*2, tb*2, tb*2, tb*2, tb*2,
			tb*2+1, tb*2+1, tb*2+1, tb*2+1, tb*2+1)
	}
	b.WriteString(`
MVQ4KB_EXIT:
    ret;
}
`)
}

// matvec_q6_ka_b8: 130-TOPS INT8 Tensor Core (mma.m8n8k16.s8) 32-Token Batched Q6_KA x Q8_1!
// Exact 1:1 match with Q6_K's 16-element scale granularity: unpacks 6-bit signed weights ONCE per
// 224B superblock directly into registers (0 weight SMEM!) and feeds mma.m8n8k16.s8 across up to 32 tokens!
// Grid: (ceil(M/32), ceil(B/32), 1), Block: (32, 4, 1) -> 32 rows/CTA, 4 warps/CTA
func emitMatVecQ6_KA_TC8(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_q6_ka_b8(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
) {
    // 32 tokens x 256B XOR-swizzled int8 qs (8192B) + 32 tokens x 8 blocks x 4B dx (1024B) = 9216B SMEM
    .shared .align 16 .b8 s_xqs[8192];
    .shared .align 16 .b8 s_xd[1024];
    .reg .pred %p<4>, %pRowOk, %pW0;
    .reg .b16 %hd;
    .reg .u32 %lane, %wid, %g, %t, %row, %safeRow, %tokBase, %bRem, %M, %K, %B, %nSB, %sb, %half, %seg, %addRes;
    .reg .u32 %ldBlk, %ldW, %ldHalf, %ldIn, %tCur, %u0, %u1, %swiz, %ql0, %ql1, %qh;
    .reg .s32 %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3, %dp0, %dp1, %dp2, %dp3, %dp4, %dp5, %dp6, %dp7, %sc;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %qlp, %qhp, %scp, %xRowStride, %xp0, %sX, %sD;
    .reg .f32 %acc<8>, %d, %ds0, %ds1, %ds2, %ds3, %dx0, %dx1, %fv, %bv, %tmp;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.y; shl.b32 %tokBase, %u0, 5;
    setp.ge.u32 %p0, %tokBase, %B; @%p0 bra MVQ6KB_EXIT;
    sub.u32 %bRem, %B, %tokBase;
    min.u32 %bRem, %bRem, 32;

    shr.u32 %g, %lane, 2;
    and.b32 %t, %lane, 3;
    mov.u32 %u0, %ctaid.x; shl.b32 %u0, %u0, 5;
    shl.b32 %u1, %wid, 3; add.u32 %row, %u0, %u1; add.u32 %row, %row, %g;
    setp.lt.u32 %pRowOk, %row, %M;
    sub.u32 %u1, %M, 1;
    min.u32 %safeRow, %row, %u1;

    mov.u32 %ldBlk, %g;
    mov.u32 %ldW, %t;
    shr.u32 %ldHalf, %ldW, 1;
    and.b32 %u0, %ldW, 1; shl.b32 %ldIn, %u0, 3;
    setp.eq.u32 %pW0, %ldW, 0;

    shr.u32 %nSB, %K, 8;
    mul.wide.u32 %off, %safeRow, %nSB; mul.lo.u64 %off, %off, 224; add.u64 %wrow, %pw, %off;
    mul.wide.u32 %xRowStride, %nSB, 320;
    cvt.u64.u32 %off, %tokBase; mul.lo.u64 %off, %off, %xRowStride; add.u64 %px, %px, %off;

    mov.u64 %sX, s_xqs;
    mov.u64 %sD, s_xd;

    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
    mov.f32 %acc2, 0f00000000; mov.f32 %acc3, 0f00000000;
    mov.f32 %acc4, 0f00000000; mov.f32 %acc5, 0f00000000;
    mov.f32 %acc6, 0f00000000; mov.f32 %acc7, 0f00000000;

    mov.u32 %sb, 0;
MVQ6KB_LOOP:
    setp.ge.u32 %p0, %sb, %nSB; @%p0 bra MVQ6KB_DONE;

    // 1. Cooperative 100%-coalesced XOR-swizzled x load into SMEM for all bRem tokens (<= 32)
    mov.u32 %tCur, %wid;
MVQ6KB_XLD:
    setp.ge.u32 %p1, %tCur, %bRem; @%p1 bra MVQ6KB_XSYNC;
    cvt.u64.u32 %off, %tCur; mul.lo.u64 %off, %off, %xRowStride; add.u64 %xp0, %px, %off;
    mul.wide.u32 %off, %sb, 320; add.u64 %xp0, %xp0, %off;
    mul.wide.u32 %off, %ldBlk, 40; add.u64 %xp0, %xp0, %off;
    shl.b32 %u0, %ldW, 3; add.u32 %u0, %u0, 8; cvt.u64.u32 %off, %u0; add.u64 %addr, %xp0, %off;
    ld.global.v2.s32 {%x0, %x1}, [%addr];

    shl.b32 %u0, %ldBlk, 5; shl.b32 %u1, %ldHalf, 4; or.b32 %u0, %u0, %u1;
    and.b32 %u1, %tCur, 7; shl.b32 %u1, %u1, 4; xor.b32 %swiz, %u0, %u1;
    shl.b32 %u0, %tCur, 8; add.u32 %u0, %u0, %swiz; add.u32 %u0, %u0, %ldIn;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sX, %off;
    st.shared.v2.s32 [%addr], {%x0, %x1};

    @%pW0 ld.global.f32 %dx0, [%xp0];
    @%pW0 shl.b32 %u0, %tCur, 5;
    @%pW0 shl.b32 %u1, %ldBlk, 2;
    @%pW0 add.u32 %u0, %u0, %u1;
    @%pW0 cvt.u64.u32 %off, %u0;
    @%pW0 add.u64 %addr, %sD, %off;
    @%pW0 st.shared.f32 [%addr], %dx0;

    add.u32 %tCur, %tCur, 4;
    bra MVQ6KB_XLD;

MVQ6KB_XSYNC:
    bar.sync 0;

    // 2. Superblock f16 scale d
    mul.wide.u32 %off, %sb, 224; add.u64 %wp, %wrow, %off;
    ld.global.b16 %hd, [%wp + 208]; cvt.f32.f16 %d, %hd;

    // 3. Process 2 halves x 2 segments (4 x 16-elem sub-blocks per half = 256 elems) via 130-TOPS INT8 TC!
    mov.u32 %half, 0;
MVQ6KB_HLOOP:
    setp.ge.u32 %p0, %half, 2; @%p0 bra MVQ6KB_NEXT;
    mov.u32 %seg, 0;
MVQ6KB_SLOOP:
    setp.ge.u32 %p0, %seg, 2; @%p0 bra MVQ6KB_HNEXT;

    shl.b32 %u0, %half, 6; shl.b32 %u1, %seg, 4; add.u32 %u0, %u0, %u1; shl.b32 %u1, %t, 2; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %qlp, %wp, %off;
    ld.global.u32 %ql0, [%qlp];
    ld.global.u32 %ql1, [%qlp + 32];

    shl.b32 %u0, %half, 5; add.u32 %u0, %u0, 128; shl.b32 %u1, %seg, 4; add.u32 %u0, %u0, %u1; shl.b32 %u1, %t, 2; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %qhp, %wp, %off;
    ld.global.u32 %qh, [%qhp];

    // Unpack 4 x 16-element signed 6-bit weights ONCE for all 32 tokens!
    and.b32 %u0, %ql0, 0x0f0f0f0f; and.b32 %u1, %qh, 0x03030303; shl.b32 %u1, %u1, 4; or.b32 %w0, %u0, %u1;
    add.s32 %w0, %w0, 0x60606060; xor.b32 %w0, %w0, 0x80808080;

    and.b32 %u0, %ql1, 0x0f0f0f0f; shr.b32 %u1, %qh, 2; and.b32 %u1, %u1, 0x03030303; shl.b32 %u1, %u1, 4; or.b32 %w1, %u0, %u1;
    add.s32 %w1, %w1, 0x60606060; xor.b32 %w1, %w1, 0x80808080;

    shr.b32 %u0, %ql0, 4; and.b32 %u0, %u0, 0x0f0f0f0f; shr.b32 %u1, %qh, 4; and.b32 %u1, %u1, 0x03030303; shl.b32 %u1, %u1, 4; or.b32 %w2, %u0, %u1;
    add.s32 %w2, %w2, 0x60606060; xor.b32 %w2, %w2, 0x80808080;

    shr.b32 %u0, %ql1, 4; and.b32 %u0, %u0, 0x0f0f0f0f; shr.b32 %u1, %qh, 6; and.b32 %u1, %u1, 0x03030303; shl.b32 %u1, %u1, 4; or.b32 %w3, %u0, %u1;
    add.s32 %w3, %w3, 0x60606060; xor.b32 %w3, %w3, 0x80808080;

    shl.b32 %u0, %half, 3; add.u32 %u0, %u0, 192; add.u32 %u0, %u0, %seg;
    cvt.u64.u32 %off, %u0; add.u64 %scp, %wp, %off;
    ld.global.s8 %sc, [%scp];     cvt.rn.f32.s32 %ds0, %sc; mul.f32 %ds0, %ds0, %d;
    ld.global.s8 %sc, [%scp + 2]; cvt.rn.f32.s32 %ds1, %sc; mul.f32 %ds1, %ds1, %d;
    ld.global.s8 %sc, [%scp + 4]; cvt.rn.f32.s32 %ds2, %sc; mul.f32 %ds2, %ds2, %d;
    ld.global.s8 %sc, [%scp + 6]; cvt.rn.f32.s32 %ds3, %sc; mul.f32 %ds3, %ds3, %d;
`)
	for tb := 0; tb < 4; tb++ {
		if tb > 0 {
			fmt.Fprintf(b, "    setp.le.u32 %%p1, %%bRem, %d; @%%p1 bra MVQ6KB_SNEXT;\n", tb*8)
		}
		fmt.Fprintf(b, `    // 8-token tile %d: blk = half*4 + {0,1,2,3}, half16 = seg
    shl.b32 %%u0, %%half, 7; shl.b32 %%u1, %%seg, 4; or.b32 %%u0, %%u0, %%u1;
    shl.b32 %%u1, %%g, 4; xor.b32 %%swiz, %%u0, %%u1;
    shl.b32 %%u0, %%g, 8; add.u32 %%u0, %%u0, %%swiz; shl.b32 %%u1, %%t, 2; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sX, %%off;
    ld.shared.s32 %%x0, [%%addr + %d];

    shl.b32 %%u0, %%half, 7; shl.b32 %%u1, %%seg, 4; or.b32 %%u0, %%u0, %%u1; or.b32 %%u0, %%u0, 32;
    shl.b32 %%u1, %%g, 4; xor.b32 %%swiz, %%u0, %%u1;
    shl.b32 %%u0, %%g, 8; add.u32 %%u0, %%u0, %%swiz; shl.b32 %%u1, %%t, 2; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sX, %%off;
    ld.shared.s32 %%x1, [%%addr + %d];

    shl.b32 %%u0, %%half, 7; shl.b32 %%u1, %%seg, 4; or.b32 %%u0, %%u0, %%u1; or.b32 %%u0, %%u0, 64;
    shl.b32 %%u1, %%g, 4; xor.b32 %%swiz, %%u0, %%u1;
    shl.b32 %%u0, %%g, 8; add.u32 %%u0, %%u0, %%swiz; shl.b32 %%u1, %%t, 2; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sX, %%off;
    ld.shared.s32 %%x2, [%%addr + %d];

    shl.b32 %%u0, %%half, 7; shl.b32 %%u1, %%seg, 4; or.b32 %%u0, %%u0, %%u1; or.b32 %%u0, %%u0, 96;
    shl.b32 %%u1, %%g, 4; xor.b32 %%swiz, %%u0, %%u1;
    shl.b32 %%u0, %%g, 8; add.u32 %%u0, %%u0, %%swiz; shl.b32 %%u1, %%t, 2; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sX, %%off;
    ld.shared.s32 %%x3, [%%addr + %d];

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0; mov.s32 %%dp2, 0; mov.s32 %%dp3, 0;
    mov.s32 %%dp4, 0; mov.s32 %%dp5, 0; mov.s32 %%dp6, 0; mov.s32 %%dp7, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%dp0, %%dp1}, {%%w0}, {%%x0}, {%%dp0, %%dp1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%dp2, %%dp3}, {%%w1}, {%%x1}, {%%dp2, %%dp3};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%dp4, %%dp5}, {%%w2}, {%%x2}, {%%dp4, %%dp5};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%%dp6, %%dp7}, {%%w3}, {%%x3}, {%%dp6, %%dp7};

    // Scale by ds{0..3} * dx[tok0, tok1] (tok0 = tb*8 + t*2, tok1 = tok0 + 1)
    shl.b32 %%u0, %%t, 6; shl.b32 %%u1, %%half, 4; add.u32 %%u0, %%u0, %%u1;
    cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sD, %%off;

    ld.shared.f32 %%dx0, [%%addr + %d]; ld.shared.f32 %%dx1, [%%addr + %d];
    cvt.rn.f32.s32 %%fv, %%dp0; mul.f32 %%tmp, %%ds0, %%dx0; fma.rn.f32 %%acc%d, %%tmp, %%fv, %%acc%d;
    cvt.rn.f32.s32 %%fv, %%dp1; mul.f32 %%tmp, %%ds0, %%dx1; fma.rn.f32 %%acc%d, %%tmp, %%fv, %%acc%d;

    ld.shared.f32 %%dx0, [%%addr + %d]; ld.shared.f32 %%dx1, [%%addr + %d];
    cvt.rn.f32.s32 %%fv, %%dp2; mul.f32 %%tmp, %%ds1, %%dx0; fma.rn.f32 %%acc%d, %%tmp, %%fv, %%acc%d;
    cvt.rn.f32.s32 %%fv, %%dp3; mul.f32 %%tmp, %%ds1, %%dx1; fma.rn.f32 %%acc%d, %%tmp, %%fv, %%acc%d;

    ld.shared.f32 %%dx0, [%%addr + %d]; ld.shared.f32 %%dx1, [%%addr + %d];
    cvt.rn.f32.s32 %%fv, %%dp4; mul.f32 %%tmp, %%ds2, %%dx0; fma.rn.f32 %%acc%d, %%tmp, %%fv, %%acc%d;
    cvt.rn.f32.s32 %%fv, %%dp5; mul.f32 %%tmp, %%ds2, %%dx1; fma.rn.f32 %%acc%d, %%tmp, %%fv, %%acc%d;

    ld.shared.f32 %%dx0, [%%addr + %d]; ld.shared.f32 %%dx1, [%%addr + %d];
    cvt.rn.f32.s32 %%fv, %%dp6; mul.f32 %%tmp, %%ds3, %%dx0; fma.rn.f32 %%acc%d, %%tmp, %%fv, %%acc%d;
    cvt.rn.f32.s32 %%fv, %%dp7; mul.f32 %%tmp, %%ds3, %%dx1; fma.rn.f32 %%acc%d, %%tmp, %%fv, %%acc%d;
`, tb,
			tb*2048, tb*2048, tb*2048, tb*2048,
			tb*256, tb*256+32, tb*2, tb*2, tb*2+1, tb*2+1,
			tb*256+4, tb*256+36, tb*2, tb*2, tb*2+1, tb*2+1,
			tb*256+8, tb*256+40, tb*2, tb*2, tb*2+1, tb*2+1,
			tb*256+12, tb*256+44, tb*2, tb*2, tb*2+1, tb*2+1)
	}
	b.WriteString(`
MVQ6KB_SNEXT:
    add.u32 %seg, %seg, 1;
    bra MVQ6KB_SLOOP;
MVQ6KB_HNEXT:
    add.u32 %half, %half, 1;
    bra MVQ6KB_HLOOP;

MVQ6KB_NEXT:
    bar.sync 0;
    add.u32 %sb, %sb, 1;
    bra MVQ6KB_LOOP;

MVQ6KB_DONE:
    @!%pRowOk bra MVQ6KB_EXIT;
    mov.f32 %bv, 0f00000000;
    setp.ne.u64 %p0, %pbias, 0;
    @%p0 mul.wide.u32 %off, %row, 4; @%p0 add.u64 %addr, %pbias, %off; @%p0 ld.global.f32 %bv, [%addr];
    setp.ne.u32 %p2, %addRes, 0;
`)
	for tb := 0; tb < 4; tb++ {
		fmt.Fprintf(b, `    shl.b32 %%u0, %%t, 1; add.u32 %%u0, %%u0, %d;
    setp.ge.u32 %%p1, %%u0, %%bRem; @%%p1 bra MVQ6KB_EXIT;
    add.u32 %%u1, %%tokBase, %%u0; mad.lo.u32 %%u1, %%u1, %%M, %%row; mul.wide.u32 %%off, %%u1, 4; add.u64 %%addr, %%pout, %%off;
    add.f32 %%acc%d, %%acc%d, %%bv;
    @%%p2 ld.global.f32 %%tmp, [%%addr]; @%%p2 add.f32 %%acc%d, %%acc%d, %%tmp;
    st.global.f32 [%%addr], %%acc%d;

    add.u32 %%u0, %%u0, 1;
    setp.ge.u32 %%p1, %%u0, %%bRem; @%%p1 bra MVQ6KB_EXIT;
    add.u32 %%u1, %%tokBase, %%u0; mad.lo.u32 %%u1, %%u1, %%M, %%row; mul.wide.u32 %%off, %%u1, 4; add.u64 %%addr, %%pout, %%off;
    add.f32 %%acc%d, %%acc%d, %%bv;
    @%%p2 ld.global.f32 %%tmp, [%%addr]; @%%p2 add.f32 %%acc%d, %%acc%d, %%tmp;
    st.global.f32 [%%addr], %%acc%d;
`, tb*8,
			tb*2, tb*2, tb*2, tb*2, tb*2,
			tb*2+1, tb*2+1, tb*2+1, tb*2+1, tb*2+1)
	}
	b.WriteString(`
MVQ6KB_EXIT:
    ret;
}
`)
}

// matvec_q8_0_soa_b8: 4-Warp In-CTA Split-K + 128-bit Parallel MLP + 130-TOPS INT8 TC Q8_0_SOA x Q8_1!
// Grid: (ceil(M/8), ceil(B/8), 1), Block: (32, 4, 1)
func emitMatVecQ8_0SOA_TC8(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_q8_0_soa_b8(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
) {
    .shared .align 16 .u32 s_W[1152];
    .reg .pred %p<4>, %pRowOk, %pT0, %pT1, %pScaleLd;
    .reg .b16 %hd;
    .reg .u32 %lane, %wid, %g, %t, %r4, %c4, %rowBase, %row, %rRow0, %rRow4, %rRowS, %tokBase, %tokG, %tok0, %tok1, %tok1Safe;
    .reg .u32 %M, %K, %B, %mMax, %bMax, %nBlk, %rowStride, %blk, %j, %addRes, %u0, %tOff;
    .reg .u32 %ld0, %ld1, %ld2, %ld3, %ld4, %ld5, %ld6, %ld7, %sd0, %sd1;
    .reg .b32 %a0, %a1, %xb0, %xb1;
    .reg .s32 %dp0, %dp1;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wRowStride, %kOff, %wp0, %wp4, %wdP, %sWarp, %sSt0, %sSt4, %sStD, %sp, %sq, %sd;
    .reg .u64 %xRowStride, %pxG, %px0, %px1, %xpG, %xp0, %xp1, %tOff64;
    .reg .f32 %acc0, %acc1, %bv, %dw, %dx, %f0, %tmp;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shr.u32 %g, %lane, 2;
    and.b32 %t, %lane, 3;
    shl.b32 %tOff, %t, 2;
    cvt.u64.u32 %tOff64, %tOff;
    shr.u32 %r4, %lane, 3;
    and.b32 %u0, %lane, 7; shl.b32 %c4, %u0, 4;
    setp.lt.u32 %pScaleLd, %lane, 8;

    mov.u32 %u0, %ctaid.x; shl.b32 %rowBase, %u0, 3; // *8 rows/CTA (4 Split-K warps!)
    setp.ge.u32 %p0, %rowBase, %M; @%p0 bra MVQ8SB_EXIT;

    add.u32 %row, %rowBase, %g;
    setp.lt.u32 %pRowOk, %row, %M;
    sub.u32 %mMax, %M, 1;

    mov.u32 %u0, %ctaid.y; shl.b32 %tokBase, %u0, 3;
    setp.ge.u32 %p0, %tokBase, %B; @%p0 bra MVQ8SB_EXIT;

    sub.u32 %bMax, %B, 1;
    add.u32 %tokG, %tokBase, %g; min.u32 %tokG, %tokG, %bMax;
    shl.b32 %u0, %t, 1;
    add.u32 %tok0, %tokBase, %u0; setp.lt.u32 %pT0, %tok0, %B; min.u32 %u0, %tok0, %bMax;
    add.u32 %tok1, %tok0, 1;      setp.lt.u32 %pT1, %tok1, %B; min.u32 %tok1Safe, %tok1, %bMax;

    shr.u32 %nBlk, %K, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    cvt.u64.u32 %wRowStride, %rowStride;
    cvt.u64.u32 %kOff, %K;

    mul.wide.u32 %xRowStride, %nBlk, 40;
    cvt.u64.u32 %off, %tokG;     mul.lo.u64 %off, %off, %xRowStride; add.u64 %pxG, %px, %off;
    cvt.u64.u32 %off, %u0;       mul.lo.u64 %off, %off, %xRowStride; add.u64 %px0, %px, %off;
    cvt.u64.u32 %off, %tok1Safe; mul.lo.u64 %off, %off, %xRowStride; add.u64 %px1, %px, %off;
    add.u64 %pxG, %pxG, 8; add.u64 %pxG, %pxG, %tOff64;

    add.u32 %rRow0, %rowBase, %r4; min.u32 %rRow0, %rRow0, %mMax;
    add.u32 %rRow4, %rowBase, %r4; add.u32 %rRow4, %rRow4, 4; min.u32 %rRow4, %rRow4, %mMax;
    add.u32 %rRowS, %rowBase, %lane; min.u32 %rRowS, %rRowS, %mMax;

    mul.wide.u32 %addr, %wid, 128;
    cvt.u64.u32 %off, %rRow0; mul.lo.u64 %off, %off, %wRowStride; add.u64 %wp0, %pw, %off; add.u64 %wp0, %wp0, %addr; cvt.u64.u32 %off, %c4; add.u64 %wp0, %wp0, %off;
    cvt.u64.u32 %off, %rRow4; mul.lo.u64 %off, %off, %wRowStride; add.u64 %wp4, %pw, %off; add.u64 %wp4, %wp4, %addr; cvt.u64.u32 %off, %c4; add.u64 %wp4, %wp4, %off;
    mul.wide.u32 %addr, %wid, 8;
    cvt.u64.u32 %off, %rRowS; mul.lo.u64 %off, %off, %wRowStride; add.u64 %wdP, %pw, %off; add.u64 %wdP, %wdP, %kOff; add.u64 %wdP, %wdP, %addr;

    mov.u64 %sWarp, s_W;
    mul.wide.u32 %off, %wid, 1152; add.u64 %sWarp, %sWarp, %off;
    mul.wide.u32 %off, %g, 144; add.u64 %sp, %sWarp, %off;
    mul.wide.u32 %off, %r4, 144; add.u64 %sSt0, %sWarp, %off; cvt.u64.u32 %off, %c4; add.u64 %sSt0, %sSt0, %off;
    add.u64 %sSt4, %sSt0, 576;
    mul.wide.u32 %off, %lane, 144; add.u64 %sStD, %sWarp, %off; add.u64 %sStD, %sStD, 128;

    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
    shl.b32 %blk, %wid, 2; // wid * 4 blocks
MVQ8SB_LOOP:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MVQ8SB_DONE;

    ld.global.v4.u32 {%ld0, %ld1, %ld2, %ld3}, [%wp0];
    ld.global.v4.u32 {%ld4, %ld5, %ld6, %ld7}, [%wp4];
    @%pScaleLd ld.global.v2.u32 {%sd0, %sd1}, [%wdP];

    st.shared.v4.u32 [%sSt0], {%ld0, %ld1, %ld2, %ld3};
    st.shared.v4.u32 [%sSt4], {%ld4, %ld5, %ld6, %ld7};
    @%pScaleLd st.shared.v2.u32 [%sStD], {%sd0, %sd1};
    bar.warp.sync 0xffffffff;

    mul.wide.u32 %off, %blk, 40;
    add.u64 %xpG, %pxG, %off;
    add.u64 %xp0, %px0, %off;
    add.u64 %xp1, %px1, %off;

    add.u64 %sq, %sp, %tOff64;
    add.u64 %sd, %sp, 128;
    mov.u32 %j, 0;
MVQ8SB_SUB:
    setp.ge.u32 %p0, %j, 4; @%p0 bra MVQ8SB_NEXT;
    add.u32 %u0, %blk, %j; setp.ge.u32 %p0, %u0, %nBlk; @%p0 bra MVQ8SB_NEXT;

    ld.shared.b32 %a0, [%sq];
    ld.shared.b32 %a1, [%sq + 16];
    ld.global.b32 %xb0, [%xpG];
    ld.global.b32 %xb1, [%xpG + 16];
    mov.s32 %dp0, 0; mov.s32 %dp1, 0;
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%dp0, %dp1}, {%a0}, {%xb0}, {%dp0, %dp1};
    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%dp0, %dp1}, {%a1}, {%xb1}, {%dp0, %dp1};

    ld.shared.b16 %hd, [%sd]; cvt.f32.f16 %dw, %hd;
    ld.global.f32 %dx, [%xp0]; cvt.rn.f32.s32 %f0, %dp0; mul.f32 %tmp, %dw, %dx; fma.rn.f32 %acc0, %tmp, %f0, %acc0;
    ld.global.f32 %dx, [%xp1]; cvt.rn.f32.s32 %f0, %dp1; mul.f32 %tmp, %dw, %dx; fma.rn.f32 %acc1, %tmp, %f0, %acc1;

    add.u64 %sq, %sq, 32; add.u64 %sd, %sd, 2;
    add.u64 %xpG, %xpG, 40; add.u64 %xp0, %xp0, 40; add.u64 %xp1, %xp1, 40;
    add.u32 %j, %j, 1; bra MVQ8SB_SUB;

MVQ8SB_NEXT:
    add.u64 %wp0, %wp0, 512; add.u64 %wp4, %wp4, 512; add.u64 %wdP, %wdP, 32;
    add.u32 %blk, %blk, 16; bra MVQ8SB_LOOP;
MVQ8SB_DONE:
`)
	emitTC8SplitKReduceEpilogue(b, "MVQ8SB")
}
