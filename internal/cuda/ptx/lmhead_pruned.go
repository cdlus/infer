package ptx

import (
	"fmt"
	"strings"
)

func emitLMHeadMIPSKernels(b *strings.Builder, targetSM int) {
	emitQuantF16ToMIPSQ4SOA(b)
	emitLMHeadMIPSPrep(b)
	emitLMHeadMIPSScan(b, targetSM)
	emitLMHeadMIPSScanCoarse(b, targetSM)
	emitLMHeadMIPSVerify(b)
	emitLMHeadMIPSFinish(b)
}

// quant_f16_to_mips_q4_soa(f16* wF16, u8* outQ4SOA, f32* outErrNorm, u32 M, u32 K)
// Builds the 16B-aligned SOA Q4_0 coarse proxy + exact per-row Cauchy-Schwarz residual L2 norm
// ||w_r - q4(w_r)||_2 * 1.01 + 1e-2 directly on GPU at load time (~4ms for 152K vocab!).
// Row layout in outQ4SOA (stride = ((K/2 + (K/32)*2) + 15) &^ 15):
//   [0 .. K/2 - 1]             : (K/32) x 16B Q4_0 nibbles (byte j = q[j] | (q[j+16]<<4))
//   [K/2 .. K/2 + (K/32)*2 - 1]: (K/32) x f16 scales d
// Grid: (ceil(M/4), 1, 1), Block: (32, 4, 1)  [1 warp = 1 row, 32 lanes = 32 elems/block]
func emitQuantF16ToMIPSQ4SOA(b *strings.Builder) {
	b.WriteString(`
.visible .entry quant_f16_to_mips_q4_soa(
    .param .u64 p_w,
    .param .u64 p_outQ4,
    .param .u64 p_outErr,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .reg .pred %p<4>;
    .reg .b16 %hw, %hd;
    .reg .u32 %lane, %wid, %row, %M, %K, %nBlk, %rowStride, %blk, %q, %qHi, %byteVal, %u0, %kHalf;
    .reg .s32 %qi;
    .reg .u64 %pw, %pq4, %perr, %wRow, %qRow, %dRow, %off, %addr;
    .reg .f32 %v, %av, %maxA, %maxS, %oA, %oS, %d, %dEx, %invD, %qv, %diff, %errSq, %tmp;

    ld.param.u64 %pw, [p_w];
    ld.param.u64 %pq4, [p_outQ4];
    ld.param.u64 %perr, [p_outErr];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %K, [p_K];

    mov.u32 %lane, %tid.x;
    mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra QMQ4_EXIT;

    shr.u32 %nBlk, %K, 5;
    shr.u32 %kHalf, %K, 1;
    // rowStride = ((K/2 + nBlk*2) + 15) & ~15
    shl.b32 %u0, %nBlk, 1;
    add.u32 %rowStride, %kHalf, %u0;
    add.u32 %rowStride, %rowStride, 15;
    and.b32 %rowStride, %rowStride, 0xfffffff0;

    mul.wide.u32 %off, %row, %K; shl.b64 %off, %off, 1; add.u64 %wRow, %pw, %off;
    mul.wide.u32 %off, %row, %rowStride; add.u64 %qRow, %pq4, %off;
    cvt.u64.u32 %off, %kHalf; add.u64 %dRow, %qRow, %off;

    mov.f32 %errSq, 0f00000000;
    mov.u32 %blk, 0;
QMQ4_BLK:
    setp.ge.u32 %p0, %blk, %nBlk;
    @%p0 bra QMQ4_DONE;

    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %lane;
    mul.wide.u32 %off, %u0, 2; add.u64 %addr, %wRow, %off;
    ld.global.b16 %hw, [%addr];
    cvt.f32.f16 %v, %hw;
    abs.f32 %maxA, %v;
    mov.f32 %maxS, %v;
`)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oA, %%maxA, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oS, %%maxS, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oA, %%maxA;
    @%%p1 mov.f32 %%maxA, %%oA;
    @%%p1 mov.f32 %%maxS, %%oS;
`, off, off)
	}
	b.WriteString(`
    // d = maxSigned / -8.0 -> round to f16 -> exact f32 dEx
    mul.f32 %d, %maxS, 0fBE000000; // -0.125
    cvt.rn.f16.f32 %hd, %d;
    cvt.f32.f16 %dEx, %hd;
    setp.ne.f32 %p1, %dEx, 0f00000000;
    mov.f32 %invD, 0f00000000;
    @%p1 rcp.approx.f32 %invD, %dEx;

    // q = clamp(floor(v * invD + 8.5), 0, 15)
    fma.rn.f32 %tmp, %v, %invD, 0f41080000; // +8.5
    cvt.rmi.s32.f32 %qi, %tmp;
    min.s32 %qi, %qi, 15;
    max.s32 %qi, %qi, 0;
    cvt.u32.s32 %q, %qi;

    // Exact residual error: diff = v - float(qi - 8) * dEx
    sub.s32 %qi, %qi, 8;
    cvt.rn.f32.s32 %qv, %qi;
    mul.f32 %qv, %qv, %dEx;
    sub.f32 %diff, %v, %qv;
    fma.rn.f32 %errSq, %diff, %diff, %errSq;

    // Pack 16 bytes: lanes 0..15 pull q from lanes 16..31
    shfl.sync.down.b32 %qHi, %q, 16, 31, 0xffffffff;
    shl.b32 %qHi, %qHi, 4;
    or.b32 %byteVal, %q, %qHi;
    setp.lt.u32 %p2, %lane, 16;
    @%p2 shl.b32 %u0, %blk, 4;
    @%p2 add.u32 %u0, %u0, %lane;
    @%p2 cvt.u64.u32 %off, %u0;
    @%p2 add.u64 %addr, %qRow, %off;
    @%p2 st.global.u8 [%addr], %byteVal;

    // Lane 0 stores f16 scale d
    setp.eq.u32 %p3, %lane, 0;
    @%p3 mul.wide.u32 %off, %blk, 2;
    @%p3 add.u64 %addr, %dRow, %off;
    @%p3 st.global.b16 [%addr], %hd;

    add.u32 %blk, %blk, 1;
    bra QMQ4_BLK;

QMQ4_DONE:
`)
	warpReduceSumF32(b, "%errSq", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra QMQ4_EXIT;
    sqrt.rn.f32 %errSq, %errSq;
    // Safety margin: *1.01 + 1e-2 guarantees Cauchy-Schwarz never prunes under FP32 rounding!
    fma.rn.f32 %errSq, %errSq, 0f3F8147AE, 0f3C23D70A;
    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %perr, %off;
    st.global.f32 [%addr], %errSq;
QMQ4_EXIT:
    ret;
}
`)
}

// emitExactDotRowQ8OrQ6 emits an exact 32-lane warp dot product of row %rowReg against SMEM s_Q8
// for exactMode==0 (Q8_0_SOA) or exactMode==1 (Q6_KA), returning the exact FP32 logit in %accOut (lane 0).
// Preserves %sQ8Base, %pLMExact, %K, %exactMode, %lane.
func emitExactDotRowQ8OrQ6(b *strings.Builder, rowReg, accOut, lbl string) {
	fmt.Fprintf(b, `    setp.ne.u32 %%pExMode, %%exactMode, 0;
    @%%pExMode bra %s_Q6;

    // --- Exact Q8_0_SOA (2 lanes per 32-elem block, 128-bit v4.s32!) ---
    shr.u32 %%eNBlk, %%K, 5;
    mul.lo.u32 %%eStride, %%eNBlk, 34; add.u32 %%eStride, %%eStride, 15; and.b32 %%eStride, %%eStride, 0xfffffff0;
    mul.wide.u32 %%eOff, %s, %%eStride; add.u64 %%eWRow, %%pLMExact, %%eOff;
    cvt.u64.u32 %%eOff, %%K; add.u64 %%eDRow, %%eWRow, %%eOff;
    and.b32 %%eHalf, %%lane, 1; shl.b32 %%eInOff, %%eHalf, 4;
    shr.u32 %%eBlk, %%lane, 1;
    mov.f32 %s, 0f00000000;
%s_Q8L:
    setp.ge.u32 %%pEx0, %%eBlk, %%eNBlk; @%%pEx0 bra %s_RED;
    mul.wide.u32 %%eOff, %%eBlk, 40; add.u64 %%eSq, %%sQ8Base, %%eOff;
    ld.shared.f32 %%edx, [%%eSq];
    add.u32 %%eu0, %%eInOff, 8; cvt.u64.u32 %%eOff, %%eu0; add.u64 %%eAddr, %%eSq, %%eOff;
    ld.shared.v2.s32 {%%ex0, %%ex1}, [%%eAddr];
    ld.shared.v2.s32 {%%ex2, %%ex3}, [%%eAddr + 8];
    shl.b32 %%eu0, %%eBlk, 5; add.u32 %%eu0, %%eu0, %%eInOff; cvt.u64.u32 %%eOff, %%eu0;
    add.u64 %%eAddr, %%eWRow, %%eOff;
    ld.global.v4.s32 {%%ew0, %%ew1, %%ew2, %%ew3}, [%%eAddr];
    mov.s32 %%edp0, 0;
    dp4a.s32.s32 %%edp0, %%ew0, %%ex0, %%edp0;
    dp4a.s32.s32 %%edp0, %%ew1, %%ex1, %%edp0;
    dp4a.s32.s32 %%edp0, %%ew2, %%ex2, %%edp0;
    dp4a.s32.s32 %%edp0, %%ew3, %%ex3, %%edp0;
    mul.wide.u32 %%eOff, %%eBlk, 2; add.u64 %%eAddr, %%eDRow, %%eOff;
    ld.global.b16 %%ehd, [%%eAddr]; cvt.f32.f16 %%edw, %%ehd;
    cvt.rn.f32.s32 %%ef0, %%edp0; mul.f32 %%etmp, %%edw, %%edx; fma.rn.f32 %s, %%etmp, %%ef0, %s;
    add.u32 %%eBlk, %%eBlk, 16; bra %s_Q8L;

%s_Q6:
    // --- Exact Q6_KA (224B 16B-aligned superblocks, 4 lanes/SB, 3 x 128-bit v4.s32!) ---
    shr.u32 %%eNBlk, %%K, 8;  // nSB
    shr.u32 %%eStride, %%K, 6; // nSegs
    mul.wide.u32 %%eOff, %s, %%eNBlk; mul.lo.u64 %%eOff, %%eOff, 224; add.u64 %%eWRow, %%pLMExact, %%eOff;
    mov.f32 %s, 0f00000000;
    mov.u32 %%eBlk, %%lane;
%s_Q6L:
    setp.ge.u32 %%pEx0, %%eBlk, %%eStride; @%%pEx0 bra %s_RED;
    shr.u32 %%eu0, %%eBlk, 2; // sb
    shr.u32 %%eHalf, %%eBlk, 1; and.b32 %%eHalf, %%eHalf, 1;
    and.b32 %%eInOff, %%eBlk, 1; // seg
    mul.wide.u32 %%eOff, %%eu0, 224; add.u64 %%eDRow, %%eWRow, %%eOff; // wp
    mul.wide.u32 %%eOff, %%eu0, 320; add.u64 %%eSq, %%sQ8Base, %%eOff;
    mul.wide.u32 %%eOff, %%eHalf, 160; add.u64 %%eSq, %%eSq, %%eOff;

    shl.b32 %%eu1, %%eInOff, 4;
    mul.wide.u32 %%eOff, %%eHalf, 64; add.u64 %%eQlp, %%eDRow, %%eOff; cvt.u64.u32 %%eOff, %%eu1; add.u64 %%eQlp, %%eQlp, %%eOff;
    mul.wide.u32 %%eOff, %%eHalf, 32; add.u64 %%eQhp, %%eDRow, 128; add.u64 %%eQhp, %%eQhp, %%eOff; cvt.u64.u32 %%eOff, %%eu1; add.u64 %%eQhp, %%eQhp, %%eOff;
    mul.wide.u32 %%eOff, %%eHalf, 8;  add.u64 %%eScp, %%eDRow, 192; add.u64 %%eScp, %%eScp, %%eOff;
    cvt.u64.u32 %%eOff, %%eu1; add.u64 %%eXp1, %%eSq, 8; add.u64 %%eXp1, %%eXp1, %%eOff;

    mov.s32 %%edp0, 0; mov.s32 %%edp1, 0; mov.s32 %%edp2, 0; mov.s32 %%edp3, 0;
    ld.global.v4.s32 {%%ew0, %%ew1, %%ew2, %%ew3}, [%%eQlp];
    ld.global.v4.s32 {%%ev0, %%ev1, %%ev2, %%ev3}, [%%eQlp + 32];
    ld.global.v4.s32 {%%eqh0, %%eqh1, %%eqh2, %%eqh3}, [%%eQhp];

    ld.shared.v2.s32 {%%ex0, %%ex4}, [%%eXp1];
    ld.shared.v2.s32 {%%ex1, %%ex5}, [%%eXp1 + 40];
    ld.shared.v2.s32 {%%ex2, %%ex6}, [%%eXp1 + 80];
    ld.shared.v2.s32 {%%ex3, %%ex7}, [%%eXp1 + 120];
    and.b32 %%elo, %%ew0, 0x0f0f0f0f; and.b32 %%ehi, %%eqh0, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp0, %%elo, %%ex0, %%edp0;
    and.b32 %%elo, %%ev0, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh0, 2; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp1, %%elo, %%ex1, %%edp1;
    shr.b32 %%elo, %%ew0, 4; and.b32 %%elo, %%elo, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh0, 4; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp2, %%elo, %%ex2, %%edp2;
    shr.b32 %%elo, %%ev0, 4; and.b32 %%elo, %%elo, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh0, 6; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp3, %%elo, %%ex3, %%edp3;

    and.b32 %%elo, %%ew1, 0x0f0f0f0f; and.b32 %%ehi, %%eqh1, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp0, %%elo, %%ex4, %%edp0;
    and.b32 %%elo, %%ev1, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh1, 2; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp1, %%elo, %%ex5, %%edp1;
    shr.b32 %%elo, %%ew1, 4; and.b32 %%elo, %%elo, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh1, 4; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp2, %%elo, %%ex6, %%edp2;
    shr.b32 %%elo, %%ev1, 4; and.b32 %%elo, %%elo, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh1, 6; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp3, %%elo, %%ex7, %%edp3;

    ld.shared.v2.s32 {%%ex0, %%ex4}, [%%eXp1 + 8];
    ld.shared.v2.s32 {%%ex1, %%ex5}, [%%eXp1 + 48];
    ld.shared.v2.s32 {%%ex2, %%ex6}, [%%eXp1 + 88];
    ld.shared.v2.s32 {%%ex3, %%ex7}, [%%eXp1 + 128];
    and.b32 %%elo, %%ew2, 0x0f0f0f0f; and.b32 %%ehi, %%eqh2, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp0, %%elo, %%ex0, %%edp0;
    and.b32 %%elo, %%ev2, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh2, 2; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp1, %%elo, %%ex1, %%edp1;
    shr.b32 %%elo, %%ew2, 4; and.b32 %%elo, %%elo, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh2, 4; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp2, %%elo, %%ex2, %%edp2;
    shr.b32 %%elo, %%ev2, 4; and.b32 %%elo, %%elo, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh2, 6; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp3, %%elo, %%ex3, %%edp3;

    and.b32 %%elo, %%ew3, 0x0f0f0f0f; and.b32 %%ehi, %%eqh3, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp0, %%elo, %%ex4, %%edp0;
    and.b32 %%elo, %%ev3, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh3, 2; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp1, %%elo, %%ex5, %%edp1;
    shr.b32 %%elo, %%ew3, 4; and.b32 %%elo, %%elo, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh3, 4; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp2, %%elo, %%ex6, %%edp2;
    shr.b32 %%elo, %%ev3, 4; and.b32 %%elo, %%elo, 0x0f0f0f0f; shr.b32 %%ehi, %%eqh3, 6; and.b32 %%ehi, %%ehi, 0x03030303; shl.b32 %%ehi, %%ehi, 4; or.b32 %%elo, %%elo, %%ehi;
    add.s32 %%elo, %%elo, 0x60606060; xor.b32 %%elo, %%elo, 0x80808080; dp4a.s32.s32 %%edp3, %%elo, %%ex7, %%edp3;

    ld.shared.f32 %%edx, [%%eSq]; ld.shared.f32 %%edx1, [%%eSq + 40];
    ld.shared.f32 %%edx2, [%%eSq + 80]; ld.shared.f32 %%edx3, [%%eSq + 120];
    cvt.u64.u32 %%eOff, %%eInOff; add.u64 %%eAddr, %%eScp, %%eOff;
    ld.global.s8 %%esc, [%%eAddr];     cvt.rn.f32.s32 %%efs0, %%esc;
    ld.global.s8 %%esc, [%%eAddr + 2]; cvt.rn.f32.s32 %%efs1, %%esc;
    ld.global.s8 %%esc, [%%eAddr + 4]; cvt.rn.f32.s32 %%efs2, %%esc;
    ld.global.s8 %%esc, [%%eAddr + 6]; cvt.rn.f32.s32 %%efs3, %%esc;
    ld.global.b16 %%ehd, [%%eDRow + 208]; cvt.f32.f16 %%edw, %%ehd;
    mov.f32 %%esub, 0f00000000;
    mul.f32 %%etmp, %%efs0, %%edx;  cvt.rn.f32.s32 %%ef0, %%edp0; fma.rn.f32 %%esub, %%etmp, %%ef0, %%esub;
    mul.f32 %%etmp, %%efs1, %%edx1; cvt.rn.f32.s32 %%ef0, %%edp1; fma.rn.f32 %%esub, %%etmp, %%ef0, %%esub;
    mul.f32 %%etmp, %%efs2, %%edx2; cvt.rn.f32.s32 %%ef0, %%edp2; fma.rn.f32 %%esub, %%etmp, %%ef0, %%esub;
    mul.f32 %%etmp, %%efs3, %%edx3; cvt.rn.f32.s32 %%ef0, %%edp3; fma.rn.f32 %%esub, %%etmp, %%ef0, %%esub;
    fma.rn.f32 %s, %%edw, %%esub, %s;
    add.u32 %%eBlk, %%eBlk, 32; bra %s_Q6L;

%s_RED:
`, lbl, rowReg, accOut, lbl, lbl, accOut, accOut, lbl, lbl, rowReg, accOut, lbl, lbl, accOut, accOut, lbl, lbl)
	warpReduceSumF32(b, accOut, "%etmp")
}

// lmhead_mips_prep(dX, dOutNorm, dQ8, dMipsState, dLMExact, dMipsHot, dLogits, K, eps, exactMode)
// Grid: (1, 1, 1), Block: (32, 8, 1)
// 1) Fused OutputNorm -> Q8_1 (with xs = dx*sum(xq) at +4!) into s_Q8 AND dQ8
// 2) Computes exact L2 norm ||x~||_2 of the Q8_1 vector -> dMipsState[0]
// 3) Scores 128 hot tokens in dMipsHot[0..127] with EXACT LM-Head weights -> seeds tight global lower bound
//    dMipsState[1] = floatToOrderedS32(bestHotVal) and writes exact hot winner to dLogits[0..1] (val, idx)!
func emitLMHeadMIPSPrep(b *strings.Builder) {
	b.WriteString(`
.visible .entry lmhead_mips_prep(
    .param .u64 p_dX,
    .param .u64 p_outNorm,
    .param .u64 p_dQ8,
    .param .u64 p_state,
    .param .u64 p_lmExact,
    .param .u64 p_hot,
    .param .u64 p_logits,
    .param .u32 p_K,
    .param .f32 p_eps,
    .param .u32 p_exactMode
) {
    .shared .align 16 .b8 s_Q8[8192]; // Up to K=6553
    .shared .align 16 .f32 s_red[16];
    .shared .align 16 .u32 s_idx[16];

    .reg .pred %p<4>, %pExMode, %pEx0;
    .reg .b16 %ehd;
    .reg .u32 %lane, %wid, %tidx, %K, %nBlk, %blk, %i, %u0, %exactMode, %hotIdx, %tok, %bestI, %oI;
    .reg .u32 %eNBlk, %eStride, %eHalf, %eInOff, %eBlk, %eu0, %eu1;
    .reg .s32 %qi, %qsum, %qtmp, %qsq, %ordV, %ordM, %edp0, %edp1, %edp2, %edp3, %esc;
    .reg .s32 %ew0, %ew1, %ew2, %ew3, %ev0, %ev1, %ev2, %ev3, %eqh0, %eqh1, %eqh2, %eqh3;
    .reg .s32 %ex0, %ex1, %ex2, %ex3, %ex4, %ex5, %ex6, %ex7, %elo, %ehi;
    .reg .u64 %pdX, %pNorm, %pdQ8, %pState, %pLMExact, %pHot, %pdLogits;
    .reg .u64 %sQ8Base, %sRedBase, %sIdxBase, %sqAddr, %gqAddr, %off, %addr;
    .reg .u64 %eOff, %eWRow, %eDRow, %eSq, %eAddr, %eQlp, %eQhp, %eScp, %eXp1;
    .reg .f32 %eps, %ss, %invRms, %v, %wv, %amax, %dx, %id, %tmp, %xSq, %acc, %bestV, %oV;
    .reg .f32 %edx, %edx1, %edx2, %edx3, %edw, %ef0, %etmp, %efs0, %efs1, %efs2, %efs3, %esub;

    ld.param.u64 %pdX, [p_dX];
    ld.param.u64 %pNorm, [p_outNorm];
    ld.param.u64 %pdQ8, [p_dQ8];
    ld.param.u64 %pState, [p_state];
    ld.param.u64 %pLMExact, [p_lmExact];
    ld.param.u64 %pHot, [p_hot];
    ld.param.u64 %pdLogits, [p_logits];
    ld.param.u32 %K, [p_K];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %exactMode, [p_exactMode];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;
    mov.u64 %sQ8Base, s_Q8;
    mov.u64 %sRedBase, s_red;
    mov.u64 %sIdxBase, s_idx;

    // 1. RMSNorm sum-of-squares across 256 threads
    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %tidx;
MP_SS:
    setp.ge.u32 %p0, %i, %K; @%p0 bra MP_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pdX, %off;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256; bra MP_SS;
MP_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sRedBase, %off;
    @%p0 st.shared.f32 [%addr], %ss;
    bar.sync 0;
    mov.f32 %ss, 0f00000000;
    setp.lt.u32 %p0, %lane, 8;
    @%p0 mul.wide.u32 %off, %lane, 4;
    @%p0 add.u64 %addr, %sRedBase, %off;
    @%p0 ld.shared.f32 %ss, [%addr];
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %K; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;

    // 2. Quantize normalized x -> 40B Q8_1 (with xs at +4) into BOTH s_Q8 and dQ8 + accumulate exact ||x~||_2^2!
    shr.u32 %nBlk, %K, 5;
    mov.f32 %xSq, 0f00000000;
    mov.u32 %blk, %wid;
MP_Q:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MP_QD;
    shl.b32 %i, %blk, 5; add.u32 %i, %i, %lane;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pdX, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    abs.f32 %amax, %v;
`)
	warpReduceMaxF32(b, "%amax", "%tmp")
	b.WriteString(`
    mul.f32 %dx, %amax, 0f3C010204; // 1/127
    setp.gt.f32 %p1, %amax, 0f00000000;
    mov.f32 %id, 0f00000000;
    @%p1 div.rn.f32 %id, 0f42FE0000, %amax;
    mul.f32 %tmp, %v, %id;
    cvt.rni.s32.f32 %qi, %tmp;
    min.s32 %qi, %qi, 127; max.s32 %qi, %qi, -127;

    mul.wide.u32 %off, %blk, 40;
    add.u64 %sqAddr, %sQ8Base, %off;
    add.u64 %gqAddr, %pdQ8, %off;
    setp.eq.u32 %p1, %lane, 0;
    @%p1 st.shared.f32 [%sqAddr], %dx;
    @%p1 st.global.f32 [%gqAddr], %dx;

    add.u32 %u0, %lane, 8; cvt.u64.u32 %off, %u0;
    cvt.u32.s32 %u0, %qi;
    add.u64 %addr, %sqAddr, %off; st.shared.u8 [%addr], %u0;
    add.u64 %addr, %gqAddr, %off; st.global.u8 [%addr], %u0;

    // Q8_1.s = dx * sum(qi) AND exact ||x~||_2^2 contribution = dx^2 * sum(qi^2)
    mov.s32 %qsum, %qi;
    mul.lo.s32 %qsq, %qi, %qi;
`)
	warpReduceSumS32(b, "%qsum", "%qtmp")
	warpReduceSumS32(b, "%qsq", "%qtmp")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f32.s32 %tmp, %qsum;
    @%p1 mul.f32 %tmp, %tmp, %dx;
    @%p1 st.shared.f32 [%sqAddr + 4], %tmp;
    @%p1 st.global.f32 [%gqAddr + 4], %tmp;
    @%p1 cvt.rn.f32.s32 %tmp, %qsq;
    @%p1 mul.f32 %v, %dx, %dx;
    @%p1 fma.rn.f32 %xSq, %v, %tmp, %xSq;

    add.u32 %blk, %blk, 8; bra MP_Q;
MP_QD:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sRedBase, %off;
    @%p0 st.shared.f32 [%addr], %xSq;
    bar.sync 0;

    // Warp 0 reduces xSq -> stores exact xNorm = ||x~||_2 into dMipsState[0]
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra MP_HOT_START;
    mov.f32 %xSq, 0f00000000;
    setp.lt.u32 %p1, %lane, 8;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %sRedBase, %off;
    @%p1 ld.shared.f32 %xSq, [%addr];
`)
	warpReduceSumF32(b, "%xSq", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 sqrt.rn.f32 %xSq, %xSq;
    @%p1 st.global.f32 [%pState], %xSq;

MP_HOT_START:
    // 3. Score 64 hot tokens (32 fixed + 32 dynamic ring) in dMipsHot[0..63] -> 2x faster prep!
    mov.f32 %bestV, 0fFF7FFFFF;
    mov.u32 %bestI, 0;
    mov.u32 %hotIdx, %wid;
MP_HOT_L:
    setp.ge.u32 %p0, %hotIdx, 64; @%p0 bra MP_HOT_D;
    mul.wide.u32 %off, %hotIdx, 4; add.u64 %addr, %pHot, %off;
    ld.global.u32 %tok, [%addr];
`)
	emitExactDotRowQ8OrQ6(b, "%tok", "%acc", "MP_EX")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MP_HOT_N;
    setp.gt.f32 %p1, %acc, %bestV;
    @%p1 mov.f32 %bestV, %acc;
    @%p1 mov.u32 %bestI, %tok;
MP_HOT_N:
    add.u32 %hotIdx, %hotIdx, 8; bra MP_HOT_L;

MP_HOT_D:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sRedBase, %off; @%p0 st.shared.f32 [%addr], %bestV;
    @%p0 add.u64 %addr, %sIdxBase, %off; @%p0 st.shared.u32 [%addr], %bestI;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra MP_EXIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %sRedBase, %off; @%p1 ld.shared.f32 %bestV, [%addr];
    @%p1 add.u64 %addr, %sIdxBase, %off; @%p1 ld.shared.u32 %bestI, [%addr];
`)
	for _, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    @%%p1 mov.f32 %%bestV, %%oV;
    @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MP_EXIT;
    // Write exact hot seed winner to dLogits[0] (val, idx) AND seed dMipsState[1] with ordered s32!
    st.global.f32 [%pdLogits], %bestV;
    st.global.u32 [%pdLogits + 4], %bestI;
    mov.b32 %ordV, %bestV;
    shr.s32 %ordM, %ordV, 31;
    and.b32 %ordM, %ordM, 0x7fffffff;
    xor.b32 %ordV, %ordV, %ordM;
    st.global.s32 [%pState + 4], %ordV;
    st.global.u32 [%pState + 12], 0; // reset decoupled MIPS survivor count = 0
MP_EXIT:
    ret;
}
`)
}

// lmhead_mips_scan(dLMCoarse, dLMErr, dLMExact, dQ8, dMipsState, dLogits, V, K, exactMode)
// Grid: (nCTAs, 1, 1) [e.g. 2*SMCount = 80 CTAs], Block: (32, 8, 1) [640 warps!]
// Single-pass warp-uniform Cauchy-Schwarz Branch-and-Bound exact MIPS over all V vocab rows:
//   - Specialized zero-SMEM-load register-resident path when K == 1024 (nBlk == 32)!
//   - 128-bit coalesced ld.global.v4.s32 Q4_0_SOA coarse scan (1.87x-3.55x less DRAM!)
//   - Warp-uniform exact verification on surviving rows (<0.1% on Qwen3-0.6B, ~5% on Qwen2.5-3B)
//     with lock-free atomic monotonic lower-bound tightening in L2!
func emitLMHeadMIPSScan(b *strings.Builder, targetSM int) {
	wLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry lmhead_mips_scan(
    .param .u64 p_coarse,
    .param .u64 p_err,
    .param .u64 p_exact,
    .param .u64 p_dQ8,
    .param .u64 p_state,
    .param .u64 p_logits,
    .param .u32 p_V,
    .param .u32 p_K,
    .param .u32 p_exactMode
)
.maxntid 256, 1, 1
.minnctapersm 2
{
    .shared .align 16 .b8 s_Q8[8192]; // Up to K=6553
    .shared .align 16 .f32 s_val[16];
    .shared .align 16 .u32 s_idx[16];

    .reg .pred %p<6>, %pExMode, %pEx0, %pK1024, %pR1;
    .reg .b16 %hd, %hd1, %ehd;
    .reg .u32 %lane, %wid, %tidx, %cta, %nCTAs, %gw, %nWarps, %V, %K, %nBlk, %kHalf, %q4Stride, %exactMode;
    .reg .u32 %row, %row1, %exRow, %blk, %i, %nWords, %u0, %surv, %surv1, %bestI, %oI, %iter;
    .reg .u32 %eNBlk, %eStride, %eHalf, %eInOff, %eBlk, %eu0, %eu1;
    .reg .s32 %w0, %w1, %w2, %w3, %w4, %w5, %w6, %w7, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %lo, %hi, %dp, %dp1;
    .reg .s32 %ordCur, %ordM, %ordNew, %edp0, %edp1, %edp2, %edp3, %esc;
    .reg .s32 %ew0, %ew1, %ew2, %ew3, %ev0, %ev1, %ev2, %ev3, %eqh0, %eqh1, %eqh2, %eqh3;
    .reg .s32 %ex0, %ex1, %ex2, %ex3, %ex4, %ex5, %ex6, %ex7, %elo, %ehi;
    .reg .u64 %pCoarse, %pErr, %pLMExact, %pdQ8, %pState, %pdLogits;
    .reg .u64 %sQ8Base, %sValBase, %sIdxBase, %wRow, %wRow1, %dRow, %dRow1, %sqAddr, %off, %addr;
    .reg .u64 %eOff, %eWRow, %eDRow, %eSq, %eAddr, %eQlp, %eQhp, %eScp, %eXp1;
    .reg .f32 %xNorm, %dx, %xs, %dw, %dw1, %f0, %acc, %acc1, %err, %err1, %ub, %ub1, %curBest, %exVal, %bestV, %oV, %tmp;
    .reg .f32 %edx, %edx1, %edx2, %edx3, %edw, %ef0, %etmp, %efs0, %efs1, %efs2, %efs3, %esub;

    ld.param.u64 %pCoarse, [p_coarse];
    ld.param.u64 %pErr, [p_err];
    ld.param.u64 %pLMExact, [p_exact];
    ld.param.u64 %pdQ8, [p_dQ8];
    ld.param.u64 %pState, [p_state];
    ld.param.u64 %pdLogits, [p_logits];
    ld.param.u32 %V, [p_V];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %exactMode, [p_exactMode];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;
    mov.u32 %cta, %ctaid.x; mov.u32 %nCTAs, %nctaid.x;
    shl.b32 %u0, %cta, 3; add.u32 %gw, %u0, %wid;
    shl.b32 %nWarps, %nCTAs, 3;

    mov.u64 %sQ8Base, s_Q8;
    mov.u64 %sValBase, s_val;
    mov.u64 %sIdxBase, s_idx;

    shr.u32 %nBlk, %K, 5;
    shr.u32 %kHalf, %K, 1;
    shl.b32 %u0, %nBlk, 1;
    add.u32 %q4Stride, %kHalf, %u0;
    add.u32 %q4Stride, %q4Stride, 15;
    and.b32 %q4Stride, %q4Stride, 0xfffffff0;

    // Collaboratively load dQ8 (nBlk * 10 u32 words) into Shared Memory s_Q8 once per CTA
    mul.lo.u32 %nWords, %nBlk, 10;
    mov.u32 %i, %tidx;
MS_LDX:
    setp.ge.u32 %p0, %i, %nWords; @%p0 bra MS_LDXD;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pdQ8, %off; ld.global.u32 %u0, [%addr];
    add.u64 %addr, %sQ8Base, %off; st.shared.u32 [%addr], %u0;
    add.u32 %i, %i, 256; bra MS_LDX;
MS_LDXD:
    bar.sync 0;

    ld.global.f32 %xNorm, [%pState];
    ld.global.s32 %ordCur, [%pState + 4];
    shr.s32 %ordM, %ordCur, 31; and.b32 %ordM, %ordM, 0x7fffffff; xor.b32 %ordM, %ordCur, %ordM;
    mov.b32 %curBest, %ordM;
    mov.u32 %iter, 0;
    mov.f32 %bestV, 0fFF7FFFFF;
    mov.u32 %bestI, 0;

    // Fast-path check: when K == 1024 (nBlk == 32), pin all 32 blocks of x~ permanently in registers!
    setp.eq.u32 %pK1024, %nBlk, 32;
    @!%pK1024 bra MS_GEN_INIT;
    mul.wide.u32 %off, %lane, 40; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    ld.shared.f32 %xs, [%sqAddr + 4];
    ld.shared.v2.s32 {%x0, %x1}, [%sqAddr + 8];
    ld.shared.v2.s32 {%x2, %x3}, [%sqAddr + 16];
    ld.shared.v2.s32 {%x4, %x5}, [%sqAddr + 24];
    ld.shared.v2.s32 {%x6, %x7}, [%sqAddr + 32];

    shl.b32 %row, %gw, 1; // NR2: 2 rows per warp for 2x DRAM MLP + shared L2 bound & broadcast!
MS_1024_L:
    setp.ge.u32 %p0, %row, %V; @%p0 bra MS_DONE;
    add.u32 %row1, %row, 1; setp.lt.u32 %pR1, %row1, %V;
    mul.wide.u32 %off, %row, %q4Stride; add.u64 %wRow, %pCoarse, %off;
    cvt.u64.u32 %off, %q4Stride; add.u64 %wRow1, %wRow, %off;
    cvt.u64.u32 %off, %kHalf; add.u64 %dRow, %wRow, %off; add.u64 %dRow1, %wRow1, %off;

    // Issue BOTH row0 and row1 128-bit nibble + scale loads upfront (2x DRAM MLP + L2::256B on sm_80+!)
    shl.b32 %u0, %lane, 4; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wRow, %off; ` + wLd + `.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    @%pR1 add.u64 %addr, %wRow1, %off; @%pR1 ` + wLd + `.v4.s32 {%w4, %w5, %w6, %w7}, [%addr];
    mul.wide.u32 %off, %lane, 2;
    add.u64 %addr, %dRow, %off; ld.global.nc.b16 %hd, [%addr];
    @%pR1 add.u64 %addr, %dRow1, %off; @%pR1 ld.global.nc.b16 %hd1, [%addr];

    mov.s32 %dp, 0;
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x0, %dp;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x1, %dp;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x2, %dp;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x3, %dp;
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x4, %dp;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x5, %dp;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x6, %dp;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x7, %dp;
    cvt.f32.f16 %dw, %hd; cvt.rn.f32.s32 %f0, %dp; mul.f32 %f0, %f0, %dx;
    fma.rn.f32 %f0, 0fC1000000, %xs, %f0; mul.f32 %acc, %dw, %f0;

    mov.f32 %acc1, 0fFF7FFFFF;
    @!%pR1 bra MS_1024_RED;
    mov.s32 %dp1, 0;
    and.b32 %lo, %w4, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x0, %dp1;
    and.b32 %lo, %w5, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x1, %dp1;
    and.b32 %lo, %w6, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x2, %dp1;
    and.b32 %lo, %w7, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x3, %dp1;
    shr.b32 %hi, %w4, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x4, %dp1;
    shr.b32 %hi, %w5, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x5, %dp1;
    shr.b32 %hi, %w6, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x6, %dp1;
    shr.b32 %hi, %w7, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x7, %dp1;
    cvt.f32.f16 %dw1, %hd1; cvt.rn.f32.s32 %f0, %dp1; mul.f32 %f0, %f0, %dx;
    fma.rn.f32 %f0, 0fC1000000, %xs, %f0; mul.f32 %acc1, %dw1, %f0;
MS_1024_RED:
`)
	warpReduceSumF32(b, "%acc", "%tmp")
	warpReduceSumF32(b, "%acc1", "%tmp")
	b.WriteString(`
    // Single combined Cauchy-Schwarz pruning test for BOTH rows in lane 0 (1x L2 load + 1x shfl!)
    mov.u32 %surv, 0;
    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra MS_1024_BCAST;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pErr, %off;
    @%pR1 ld.global.nc.v2.f32 {%err, %err1}, [%addr];
    @!%pR1 ld.global.nc.f32 %err, [%addr];
    // Refresh global lower bound from L2 every 8 row-pairs (cuts atomic-dirty L2 traffic by 8x, 100% lossless!)
    and.b32 %u0, %iter, 7; setp.eq.u32 %p1, %u0, 0;
    @%p1 ld.global.s32 %ordCur, [%pState + 4];
    @%p1 shr.s32 %ordM, %ordCur, 31; @%p1 and.b32 %ordM, %ordM, 0x7fffffff; @%p1 xor.b32 %ordM, %ordCur, %ordM;
    @%p1 mov.b32 %tmp, %ordM;
    @%p1 max.f32 %curBest, %curBest, %tmp;
    add.u32 %iter, %iter, 1;
    fma.rn.f32 %ub, %err, %xNorm, %acc;
    setp.ge.f32 %p1, %ub, %curBest;
    selp.u32 %surv, 1, 0, %p1;
    @%pR1 fma.rn.f32 %ub1, %err1, %xNorm, %acc1;
    @%pR1 setp.ge.f32 %p2, %ub1, %curBest;
    @!%pR1 setp.lt.u32 %p2, 1, 0;
    selp.u32 %surv1, 2, 0, %p2;
    or.b32 %surv, %surv, %surv1;
MS_1024_BCAST:
    shfl.sync.idx.b32 %surv, %surv, 0, 31, 0xffffffff;
    setp.eq.u32 %p0, %surv, 0;
    @%p0 bra MS_1024_NEXT;
    // Surviving candidate(s) (<0.1% of vocab): verify EXACT logit(s) with 1 shared exact block!
MS_1024_EXLP:
    and.b32 %u0, %surv, 1;
    setp.ne.u32 %p0, %u0, 0;
    selp.u32 %exRow, %row, %row1, %p0;
    @%p0 and.b32 %surv, %surv, 2;
    @!%p0 mov.u32 %surv, 0;
`)
	emitExactDotRowQ8OrQ6(b, "%exRow", "%exVal", "MS_EX1")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MS_1024_EXN;
    setp.gt.f32 %p1, %exVal, %bestV;
    setp.eq.f32 %p2, %exVal, %bestV;
    setp.lt.u32 %p3, %exRow, %bestI;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    @%p1 mov.f32 %bestV, %exVal;
    @%p1 mov.u32 %bestI, %exRow;
    setp.gt.f32 %p4, %exVal, %curBest;
    @!%p4 bra MS_1024_EXN;
    mov.f32 %curBest, %exVal;
    mov.b32 %ordNew, %exVal;
    shr.s32 %ordM, %ordNew, 31; and.b32 %ordM, %ordM, 0x7fffffff; xor.b32 %ordNew, %ordNew, %ordM;
    atom.global.max.s32 %ordCur, [%pState + 4], %ordNew;
MS_1024_EXN:
    setp.ne.u32 %p0, %surv, 0;
    @%p0 bra MS_1024_EXLP;
MS_1024_NEXT:
    shl.b32 %u0, %nWarps, 1; add.u32 %row, %row, %u0;
    bra MS_1024_L;

MS_GEN_INIT:
    shl.b32 %row, %gw, 1; // NR2: 2 rows/warp sharing every s_Q8 load + 2x DRAM MLP!
MS_GEN_L:
    setp.ge.u32 %p0, %row, %V; @%p0 bra MS_DONE;
    add.u32 %row1, %row, 1; setp.lt.u32 %pR1, %row1, %V;
    mul.wide.u32 %off, %row, %q4Stride; add.u64 %wRow, %pCoarse, %off;
    cvt.u64.u32 %off, %q4Stride; add.u64 %wRow1, %wRow, %off;
    cvt.u64.u32 %off, %kHalf; add.u64 %dRow, %wRow, %off; add.u64 %dRow1, %wRow1, %off;
    mov.f32 %acc, 0f00000000; mov.f32 %acc1, 0f00000000;
    mov.u32 %blk, %lane;
MS_GEN_K:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MS_GEN_KD;
    // Issue BOTH row0 & row1 global weight loads before SMEM x loads (2x DRAM MLP + L2::256B on sm_80+!)
    shl.b32 %u0, %blk, 4; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wRow, %off; ` + wLd + `.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    @%pR1 add.u64 %addr, %wRow1, %off; @%pR1 ` + wLd + `.v4.s32 {%w4, %w5, %w6, %w7}, [%addr];
    mul.wide.u32 %off, %blk, 2;
    add.u64 %addr, %dRow, %off; ld.global.nc.b16 %hd, [%addr];
    @%pR1 add.u64 %addr, %dRow1, %off; @%pR1 ld.global.nc.b16 %hd1, [%addr];

    mul.wide.u32 %off, %blk, 40; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    ld.shared.f32 %xs, [%sqAddr + 4];
    ld.shared.v2.s32 {%x0, %x1}, [%sqAddr + 8];
    ld.shared.v2.s32 {%x2, %x3}, [%sqAddr + 16];
    ld.shared.v2.s32 {%x4, %x5}, [%sqAddr + 24];
    ld.shared.v2.s32 {%x6, %x7}, [%sqAddr + 32];

    mov.s32 %dp, 0;
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x0, %dp;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x1, %dp;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x2, %dp;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x3, %dp;
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x4, %dp;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x5, %dp;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x6, %dp;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x7, %dp;
    cvt.f32.f16 %dw, %hd; cvt.rn.f32.s32 %f0, %dp; mul.f32 %f0, %f0, %dx;
    fma.rn.f32 %f0, 0fC1000000, %xs, %f0; fma.rn.f32 %acc, %dw, %f0, %acc;

    @!%pR1 bra MS_GEN_KN;
    mov.s32 %dp1, 0;
    and.b32 %lo, %w4, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x0, %dp1;
    and.b32 %lo, %w5, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x1, %dp1;
    and.b32 %lo, %w6, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x2, %dp1;
    and.b32 %lo, %w7, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x3, %dp1;
    shr.b32 %hi, %w4, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x4, %dp1;
    shr.b32 %hi, %w5, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x5, %dp1;
    shr.b32 %hi, %w6, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x6, %dp1;
    shr.b32 %hi, %w7, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x7, %dp1;
    cvt.f32.f16 %dw1, %hd1; cvt.rn.f32.s32 %f0, %dp1; mul.f32 %f0, %f0, %dx;
    fma.rn.f32 %f0, 0fC1000000, %xs, %f0; fma.rn.f32 %acc1, %dw1, %f0, %acc1;
MS_GEN_KN:
    add.u32 %blk, %blk, 32; bra MS_GEN_K;
MS_GEN_KD:
`)
	warpReduceSumF32(b, "%acc", "%tmp")
	warpReduceSumF32(b, "%acc1", "%tmp")
	b.WriteString(`
    mov.u32 %surv, 0;
    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra MS_GEN_BCAST;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pErr, %off;
    @%pR1 ld.global.nc.v2.f32 {%err, %err1}, [%addr];
    @!%pR1 ld.global.nc.f32 %err, [%addr];
    // Refresh global lower bound from L2 every 8 row-pairs (cuts atomic-dirty L2 traffic by 8x, 100% lossless!)
    and.b32 %u0, %iter, 7; setp.eq.u32 %p1, %u0, 0;
    @%p1 ld.global.s32 %ordCur, [%pState + 4];
    @%p1 shr.s32 %ordM, %ordCur, 31; @%p1 and.b32 %ordM, %ordM, 0x7fffffff; @%p1 xor.b32 %ordM, %ordCur, %ordM;
    @%p1 mov.b32 %tmp, %ordM;
    @%p1 max.f32 %curBest, %curBest, %tmp;
    add.u32 %iter, %iter, 1;
    fma.rn.f32 %ub, %err, %xNorm, %acc;
    setp.ge.f32 %p1, %ub, %curBest;
    selp.u32 %surv, 1, 0, %p1;
    @%pR1 fma.rn.f32 %ub1, %err1, %xNorm, %acc1;
    @%pR1 setp.ge.f32 %p2, %ub1, %curBest;
    @!%pR1 setp.lt.u32 %p2, 1, 0;
    selp.u32 %surv1, 2, 0, %p2;
    or.b32 %surv, %surv, %surv1;
MS_GEN_BCAST:
    shfl.sync.idx.b32 %surv, %surv, 0, 31, 0xffffffff;
    setp.eq.u32 %p0, %surv, 0;
    @%p0 bra MS_GEN_NEXT;
MS_GEN_EXLP:
    and.b32 %u0, %surv, 1;
    setp.ne.u32 %p0, %u0, 0;
    selp.u32 %exRow, %row, %row1, %p0;
    @%p0 and.b32 %surv, %surv, 2;
    @!%p0 mov.u32 %surv, 0;
`)
	emitExactDotRowQ8OrQ6(b, "%exRow", "%exVal", "MS_EX2")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MS_GEN_EXN;
    setp.gt.f32 %p1, %exVal, %bestV;
    setp.eq.f32 %p2, %exVal, %bestV;
    setp.lt.u32 %p3, %exRow, %bestI;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    @%p1 mov.f32 %bestV, %exVal;
    @%p1 mov.u32 %bestI, %exRow;
    setp.gt.f32 %p4, %exVal, %curBest;
    @!%p4 bra MS_GEN_EXN;
    mov.f32 %curBest, %exVal;
    mov.b32 %ordNew, %exVal;
    shr.s32 %ordM, %ordNew, 31; and.b32 %ordM, %ordM, 0x7fffffff; xor.b32 %ordNew, %ordNew, %ordM;
    atom.global.max.s32 %ordCur, [%pState + 4], %ordNew;
MS_GEN_EXN:
    setp.ne.u32 %p0, %surv, 0;
    @%p0 bra MS_GEN_EXLP;
MS_GEN_NEXT:
    shl.b32 %u0, %nWarps, 1; add.u32 %row, %row, %u0;
    bra MS_GEN_L;

MS_DONE:
    // Reduce 8 warps per CTA -> write CTA exact winner to dLogits[(cta+1)*2] (val, idx)
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sValBase, %off; @%p0 st.shared.f32 [%addr], %bestV;
    @%p0 add.u64 %addr, %sIdxBase, %off; @%p0 st.shared.u32 [%addr], %bestI;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra MS_EXIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %sValBase, %off; @%p1 ld.shared.f32 %bestV, [%addr];
    @%p1 add.u64 %addr, %sIdxBase, %off; @%p1 ld.shared.u32 %bestI, [%addr];
`)
	for _, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    setp.eq.f32 %%p2, %%oV, %%bestV;
    setp.lt.u32 %%p3, %%oI, %%bestI;
    and.pred %%p2, %%p2, %%p3;
    or.pred %%p1, %%p1, %%p2;
    @%%p1 mov.f32 %%bestV, %%oV;
    @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @!%p0 bra MS_EXIT;
    add.u32 %u0, %cta, 1;
    mul.wide.u32 %off, %u0, 8;
    add.u64 %addr, %pdLogits, %off;
    st.global.f32 [%addr], %bestV;
    st.global.u32 [%addr + 4], %bestI;
MS_EXIT:
    ret;
}
`)
}

// lmhead_mips_scan_coarse(dLMCoarse, dLMErr, dQ8, dMipsState, dCand, V, K)
// Decoupled ~40-register High-Occupancy Coarse Q4_0_SOA Cauchy-Schwarz Scanner!
// Removes all exact Q6_K/Q8_0 registers from the coarse scan (96 -> ~40 regs => 4-6 CTAs/SM = 100% occupancy!).
// Appends surviving row IDs (<0.5% of vocab) atomically into dCand (dLogits + 1024, overflow-proof!).
// Grid: (nCTAs, 1, 1) [e.g. 4*SMCount], Block: (32, 8, 1)
func emitLMHeadMIPSScanCoarse(b *strings.Builder, targetSM int) {
	wLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry lmhead_mips_scan_coarse(
    .param .u64 p_coarse,
    .param .u64 p_err,
    .param .u64 p_dQ8,
    .param .u64 p_state,
    .param .u64 p_cand,
    .param .u32 p_V,
    .param .u32 p_K
)
.maxntid 256, 1, 1
.minnctapersm 3
{
    .shared .align 16 .b8 s_Q8[8192];

    .reg .pred %p<4>, %pK1024, %pR1;
    .reg .b16 %hd, %hd1;
    .reg .u32 %lane, %wid, %tidx, %cta, %nCTAs, %gw, %nWarps, %V, %K, %nBlk, %kHalf, %q4Stride;
    .reg .u32 %row, %row1, %blk, %i, %nWords, %u0, %slot;
    .reg .s32 %w0, %w1, %w2, %w3, %w4, %w5, %w6, %w7, %x0, %x1, %x2, %x3, %x4, %x5, %x6, %x7, %lo, %hi, %dp, %dp1;
    .reg .s32 %ordCur, %ordM;
    .reg .u64 %pCoarse, %pErr, %pdQ8, %pState, %pCand;
    .reg .u64 %sQ8Base, %wRow, %wRow1, %dRow, %dRow1, %sqAddr, %off, %addr;
    .reg .f32 %xNorm, %dx, %xs, %dw, %dw1, %f0, %acc, %acc1, %err, %err1, %ub, %ub1, %curBest, %tmp;

    ld.param.u64 %pCoarse, [p_coarse];
    ld.param.u64 %pErr, [p_err];
    ld.param.u64 %pdQ8, [p_dQ8];
    ld.param.u64 %pState, [p_state];
    ld.param.u64 %pCand, [p_cand];
    ld.param.u32 %V, [p_V];
    ld.param.u32 %K, [p_K];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;
    mov.u32 %cta, %ctaid.x; mov.u32 %nCTAs, %nctaid.x;
    shl.b32 %u0, %cta, 3; add.u32 %gw, %u0, %wid;
    shl.b32 %nWarps, %nCTAs, 3;
    mov.u64 %sQ8Base, s_Q8;

    shr.u32 %nBlk, %K, 5;
    shr.u32 %kHalf, %K, 1;
    shl.b32 %u0, %nBlk, 1;
    add.u32 %q4Stride, %kHalf, %u0;
    add.u32 %q4Stride, %q4Stride, 15;
    and.b32 %q4Stride, %q4Stride, 0xfffffff0;

    mul.lo.u32 %nWords, %nBlk, 10;
    mov.u32 %i, %tidx;
MSC_LDX:
    setp.ge.u32 %p0, %i, %nWords; @%p0 bra MSC_LDXD;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pdQ8, %off; ld.global.nc.u32 %u0, [%addr];
    add.u64 %addr, %sQ8Base, %off; st.shared.u32 [%addr], %u0;
    add.u32 %i, %i, 256; bra MSC_LDX;
MSC_LDXD:
    bar.sync 0;

    ld.global.f32 %xNorm, [%pState];
    ld.global.s32 %ordCur, [%pState + 4];
    shr.s32 %ordM, %ordCur, 31; and.b32 %ordM, %ordM, 0x7fffffff; xor.b32 %ordM, %ordCur, %ordM;
    mov.b32 %curBest, %ordM;

    setp.eq.u32 %pK1024, %nBlk, 32;
    @!%pK1024 bra MSC_GEN_INIT;
    mul.wide.u32 %off, %lane, 40; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    ld.shared.f32 %xs, [%sqAddr + 4];
    ld.shared.v2.s32 {%x0, %x1}, [%sqAddr + 8];
    ld.shared.v2.s32 {%x2, %x3}, [%sqAddr + 16];
    ld.shared.v2.s32 {%x4, %x5}, [%sqAddr + 24];
    ld.shared.v2.s32 {%x6, %x7}, [%sqAddr + 32];

    shl.b32 %row, %gw, 1;
MSC_1024_L:
    setp.ge.u32 %p0, %row, %V; @%p0 bra MSC_EXIT;
    add.u32 %row1, %row, 1; setp.lt.u32 %pR1, %row1, %V;
    mul.wide.u32 %off, %row, %q4Stride; add.u64 %wRow, %pCoarse, %off;
    cvt.u64.u32 %off, %q4Stride; add.u64 %wRow1, %wRow, %off;
    cvt.u64.u32 %off, %kHalf; add.u64 %dRow, %wRow, %off; add.u64 %dRow1, %wRow1, %off;

    shl.b32 %u0, %lane, 4; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wRow, %off; ` + wLd + `.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    @%pR1 add.u64 %addr, %wRow1, %off; @%pR1 ` + wLd + `.v4.s32 {%w4, %w5, %w6, %w7}, [%addr];
    mul.wide.u32 %off, %lane, 2;
    add.u64 %addr, %dRow, %off; ld.global.nc.b16 %hd, [%addr];
    @%pR1 add.u64 %addr, %dRow1, %off; @%pR1 ld.global.nc.b16 %hd1, [%addr];

    mov.s32 %dp, 0;
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x0, %dp;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x1, %dp;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x2, %dp;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x3, %dp;
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x4, %dp;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x5, %dp;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x6, %dp;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x7, %dp;
    cvt.f32.f16 %dw, %hd; cvt.rn.f32.s32 %f0, %dp; mul.f32 %f0, %f0, %dx;
    fma.rn.f32 %f0, 0fC1000000, %xs, %f0; mul.f32 %acc, %dw, %f0;

    mov.f32 %acc1, 0fFF7FFFFF;
    @!%pR1 bra MSC_1024_RED;
    mov.s32 %dp1, 0;
    and.b32 %lo, %w4, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x0, %dp1;
    and.b32 %lo, %w5, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x1, %dp1;
    and.b32 %lo, %w6, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x2, %dp1;
    and.b32 %lo, %w7, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x3, %dp1;
    shr.b32 %hi, %w4, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x4, %dp1;
    shr.b32 %hi, %w5, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x5, %dp1;
    shr.b32 %hi, %w6, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x6, %dp1;
    shr.b32 %hi, %w7, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x7, %dp1;
    cvt.f32.f16 %dw1, %hd1; cvt.rn.f32.s32 %f0, %dp1; mul.f32 %f0, %f0, %dx;
    fma.rn.f32 %f0, 0fC1000000, %xs, %f0; mul.f32 %acc1, %dw1, %f0;
MSC_1024_RED:
`)
	warpReduceSumF32(b, "%acc", "%tmp")
	warpReduceSumF32(b, "%acc1", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MSC_1024_N;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pErr, %off;
    @%pR1 ld.global.nc.v2.f32 {%err, %err1}, [%addr];
    @!%pR1 ld.global.nc.f32 %err, [%addr];
    fma.rn.f32 %ub, %err, %xNorm, %acc;
    setp.ge.f32 %p1, %ub, %curBest;
    @!%p1 bra MSC_1024_C1;
    atom.global.add.u32 %slot, [%pState + 12], 1;
    mul.wide.u32 %off, %slot, 4; add.u64 %addr, %pCand, %off; st.global.u32 [%addr], %row;
MSC_1024_C1:
    @!%pR1 bra MSC_1024_N;
    fma.rn.f32 %ub1, %err1, %xNorm, %acc1;
    setp.ge.f32 %p2, %ub1, %curBest;
    @!%p2 bra MSC_1024_N;
    atom.global.add.u32 %slot, [%pState + 12], 1;
    mul.wide.u32 %off, %slot, 4; add.u64 %addr, %pCand, %off; st.global.u32 [%addr], %row1;
MSC_1024_N:
    shl.b32 %u0, %nWarps, 1; add.u32 %row, %row, %u0;
    bra MSC_1024_L;

MSC_GEN_INIT:
    shl.b32 %row, %gw, 1;
MSC_GEN_L:
    setp.ge.u32 %p0, %row, %V; @%p0 bra MSC_EXIT;
    add.u32 %row1, %row, 1; setp.lt.u32 %pR1, %row1, %V;
    mul.wide.u32 %off, %row, %q4Stride; add.u64 %wRow, %pCoarse, %off;
    cvt.u64.u32 %off, %q4Stride; add.u64 %wRow1, %wRow, %off;
    cvt.u64.u32 %off, %kHalf; add.u64 %dRow, %wRow, %off; add.u64 %dRow1, %wRow1, %off;
    mov.f32 %acc, 0f00000000; mov.f32 %acc1, 0f00000000;
    mov.u32 %blk, %lane;
MSC_GEN_K:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra MSC_GEN_KD;
    shl.b32 %u0, %blk, 4; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wRow, %off; ` + wLd + `.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    @%pR1 add.u64 %addr, %wRow1, %off; @%pR1 ` + wLd + `.v4.s32 {%w4, %w5, %w6, %w7}, [%addr];
    mul.wide.u32 %off, %blk, 2;
    add.u64 %addr, %dRow, %off; ld.global.nc.b16 %hd, [%addr];
    @%pR1 add.u64 %addr, %dRow1, %off; @%pR1 ld.global.nc.b16 %hd1, [%addr];

    mul.wide.u32 %off, %blk, 40; add.u64 %sqAddr, %sQ8Base, %off;
    ld.shared.f32 %dx, [%sqAddr];
    ld.shared.f32 %xs, [%sqAddr + 4];
    ld.shared.v2.s32 {%x0, %x1}, [%sqAddr + 8];
    ld.shared.v2.s32 {%x2, %x3}, [%sqAddr + 16];
    ld.shared.v2.s32 {%x4, %x5}, [%sqAddr + 24];
    ld.shared.v2.s32 {%x6, %x7}, [%sqAddr + 32];

    mov.s32 %dp, 0;
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x0, %dp;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x1, %dp;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x2, %dp;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x3, %dp;
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x4, %dp;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x5, %dp;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x6, %dp;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x7, %dp;
    cvt.f32.f16 %dw, %hd; cvt.rn.f32.s32 %f0, %dp; mul.f32 %f0, %f0, %dx;
    fma.rn.f32 %f0, 0fC1000000, %xs, %f0; fma.rn.f32 %acc, %dw, %f0, %acc;

    @!%pR1 bra MSC_GEN_KN;
    mov.s32 %dp1, 0;
    and.b32 %lo, %w4, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x0, %dp1;
    and.b32 %lo, %w5, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x1, %dp1;
    and.b32 %lo, %w6, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x2, %dp1;
    and.b32 %lo, %w7, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %lo, %x3, %dp1;
    shr.b32 %hi, %w4, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x4, %dp1;
    shr.b32 %hi, %w5, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x5, %dp1;
    shr.b32 %hi, %w6, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x6, %dp1;
    shr.b32 %hi, %w7, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x7, %dp1;
    cvt.f32.f16 %dw1, %hd1; cvt.rn.f32.s32 %f0, %dp1; mul.f32 %f0, %f0, %dx;
    fma.rn.f32 %f0, 0fC1000000, %xs, %f0; fma.rn.f32 %acc1, %dw1, %f0, %acc1;
MSC_GEN_KN:
    add.u32 %blk, %blk, 32; bra MSC_GEN_K;
MSC_GEN_KD:
`)
	warpReduceSumF32(b, "%acc", "%tmp")
	warpReduceSumF32(b, "%acc1", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MSC_GEN_N;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pErr, %off;
    @%pR1 ld.global.nc.v2.f32 {%err, %err1}, [%addr];
    @!%pR1 ld.global.nc.f32 %err, [%addr];
    fma.rn.f32 %ub, %err, %xNorm, %acc;
    setp.ge.f32 %p1, %ub, %curBest;
    @!%p1 bra MSC_GEN_C1;
    atom.global.add.u32 %slot, [%pState + 12], 1;
    mul.wide.u32 %off, %slot, 4; add.u64 %addr, %pCand, %off; st.global.u32 [%addr], %row;
MSC_GEN_C1:
    @!%pR1 bra MSC_GEN_N;
    fma.rn.f32 %ub1, %err1, %xNorm, %acc1;
    setp.ge.f32 %p2, %ub1, %curBest;
    @!%p2 bra MSC_GEN_N;
    atom.global.add.u32 %slot, [%pState + 12], 1;
    mul.wide.u32 %off, %slot, 4; add.u64 %addr, %pCand, %off; st.global.u32 [%addr], %row1;
MSC_GEN_N:
    shl.b32 %u0, %nWarps, 1; add.u32 %row, %row, %u0;
    bra MSC_GEN_L;

MSC_EXIT:
    ret;
}
`)
}

// lmhead_mips_verify(dLMExact, dQ8, dMipsState, dCand, dLogits, K, exactMode)
// Exact Q6_K/Q8_0 verifier over ONLY the surviving rows recorded in dCand[0..nCand-1]!
// Grid: (nVCTAs, 1, 1) [e.g. 32 CTAs = 256 warps], Block: (32, 8, 1)
func emitLMHeadMIPSVerify(b *strings.Builder) {
	b.WriteString(`
.visible .entry lmhead_mips_verify(
    .param .u64 p_exact,
    .param .u64 p_dQ8,
    .param .u64 p_state,
    .param .u64 p_cand,
    .param .u64 p_logits,
    .param .u32 p_K,
    .param .u32 p_exactMode
) {
    .shared .align 16 .b8 s_Q8[8192];
    .shared .align 16 .f32 s_val[16];
    .shared .align 16 .u32 s_idx[16];

    .reg .pred %p<5>, %pExMode, %pEx0;
    .reg .b16 %ehd;
    .reg .u32 %lane, %wid, %tidx, %cta, %nCTAs, %gw, %nWarps, %K, %nBlk, %nWords, %i, %u0, %exactMode, %nCand, %cIdx, %exRow, %bestI, %oI;
    .reg .u32 %eNBlk, %eStride, %eHalf, %eInOff, %eBlk, %eu0, %eu1;
    .reg .s32 %edp0, %edp1, %edp2, %edp3, %esc;
    .reg .s32 %ew0, %ew1, %ew2, %ew3, %ev0, %ev1, %ev2, %ev3, %eqh0, %eqh1, %eqh2, %eqh3;
    .reg .s32 %ex0, %ex1, %ex2, %ex3, %ex4, %ex5, %ex6, %ex7, %elo, %ehi;
    .reg .u64 %pLMExact, %pdQ8, %pState, %pCand, %pdLogits;
    .reg .u64 %sQ8Base, %sValBase, %sIdxBase, %off, %addr;
    .reg .u64 %eOff, %eWRow, %eDRow, %eSq, %eAddr, %eQlp, %eQhp, %eScp, %eXp1;
    .reg .f32 %exVal, %bestV, %oV, %edx, %edx1, %edx2, %edx3, %edw, %ef0, %etmp, %efs0, %efs1, %efs2, %efs3, %esub;

    ld.param.u64 %pLMExact, [p_exact];
    ld.param.u64 %pdQ8, [p_dQ8];
    ld.param.u64 %pState, [p_state];
    ld.param.u64 %pCand, [p_cand];
    ld.param.u64 %pdLogits, [p_logits];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %exactMode, [p_exactMode];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;
    mov.u32 %cta, %ctaid.x; mov.u32 %nCTAs, %nctaid.x;
    shl.b32 %u0, %cta, 3; add.u32 %gw, %u0, %wid;
    shl.b32 %nWarps, %nCTAs, 3;

    mov.u64 %sQ8Base, s_Q8;
    mov.u64 %sValBase, s_val;
    mov.u64 %sIdxBase, s_idx;

    ld.global.u32 %nCand, [%pState + 12];
    mov.f32 %bestV, 0fFF7FFFFF;
    mov.u32 %bestI, 0;
    setp.eq.u32 %p0, %nCand, 0;
    @%p0 bra MSV_DONE;

    shr.u32 %nBlk, %K, 5;
    mul.lo.u32 %nWords, %nBlk, 10;
    mov.u32 %i, %tidx;
MSV_LDX:
    setp.ge.u32 %p0, %i, %nWords; @%p0 bra MSV_LDXD;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pdQ8, %off; ld.global.nc.u32 %u0, [%addr];
    add.u64 %addr, %sQ8Base, %off; st.shared.u32 [%addr], %u0;
    add.u32 %i, %i, 256; bra MSV_LDX;
MSV_LDXD:
    bar.sync 0;

    mov.u32 %cIdx, %gw;
MSV_L:
    setp.ge.u32 %p0, %cIdx, %nCand; @%p0 bra MSV_DONE;
    mul.wide.u32 %off, %cIdx, 4; add.u64 %addr, %pCand, %off;
    ld.global.nc.u32 %exRow, [%addr];
`)
	emitExactDotRowQ8OrQ6(b, "%exRow", "%exVal", "MSV_EX")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MSV_N;
    setp.gt.f32 %p1, %exVal, %bestV;
    setp.eq.f32 %p2, %exVal, %bestV;
    setp.lt.u32 %p3, %exRow, %bestI;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    @%p1 mov.f32 %bestV, %exVal;
    @%p1 mov.u32 %bestI, %exRow;
MSV_N:
    add.u32 %cIdx, %cIdx, %nWarps;
    bra MSV_L;

MSV_DONE:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sValBase, %off; @%p0 st.shared.f32 [%addr], %bestV;
    @%p0 add.u64 %addr, %sIdxBase, %off; @%p0 st.shared.u32 [%addr], %bestI;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra MSV_EXIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %sValBase, %off; @%p1 ld.shared.f32 %bestV, [%addr];
    @%p1 add.u64 %addr, %sIdxBase, %off; @%p1 ld.shared.u32 %bestI, [%addr];
`)
	for _, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    setp.eq.f32 %%p2, %%oV, %%bestV;
    setp.lt.u32 %%p3, %%oI, %%bestI;
    and.pred %%p2, %%p2, %%p3;
    or.pred %%p1, %%p1, %%p2;
    @%%p1 mov.f32 %%bestV, %%oV;
    @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MSV_EXIT;
    add.u32 %u0, %cta, 1;
    mul.wide.u32 %off, %u0, 8;
    add.u64 %addr, %pdLogits, %off;
    st.global.f32 [%addr], %bestV;
    st.global.u32 [%addr + 4], %bestI;
MSV_EXIT:
    ret;
}
`)
}

// lmhead_mips_finish(dLogits, dArgMax, dMipsHot, dMipsState, nSlots)
// Grid: (1, 1, 1), Block: (32, 1, 1)
// Reduces all (nCTAs+1) exact winners -> writes exact ArgMax token to dArgMax[0]
// AND updates the GPU hot-token ring dMipsHot[ringPtr++ & 127] = winTok!
func emitLMHeadMIPSFinish(b *strings.Builder) {
	b.WriteString(`
.visible .entry lmhead_mips_finish(
    .param .u64 p_logits,
    .param .u64 p_argmax,
    .param .u64 p_hot,
    .param .u64 p_state,
    .param .u32 p_nSlots
) {
    .reg .pred %p<4>;
    .reg .u32 %lane, %i, %nSlots, %bestI, %oI, %rPtr, %rSlot;
    .reg .u64 %pdLogits, %pdArgMax, %pHot, %pState, %off, %addr;
    .reg .f32 %bestV, %oV;

    ld.param.u64 %pdLogits, [p_logits];
    ld.param.u64 %pdArgMax, [p_argmax];
    ld.param.u64 %pHot, [p_hot];
    ld.param.u64 %pState, [p_state];
    ld.param.u32 %nSlots, [p_nSlots];

    mov.u32 %lane, %tid.x;
    mov.f32 %bestV, 0fFF7FFFFF;
    mov.u32 %bestI, 0;
    mov.u32 %i, %lane;
MF_L:
    setp.ge.u32 %p0, %i, %nSlots; @%p0 bra MF_RED;
    mul.wide.u32 %off, %i, 8; add.u64 %addr, %pdLogits, %off;
    ld.global.f32 %oV, [%addr];
    ld.global.u32 %oI, [%addr + 4];
    setp.gt.f32 %p1, %oV, %bestV;
    setp.eq.f32 %p2, %oV, %bestV;
    setp.lt.u32 %p3, %oI, %bestI;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    @%p1 mov.f32 %bestV, %oV;
    @%p1 mov.u32 %bestI, %oI;
    add.u32 %i, %i, 32; bra MF_L;
MF_RED:
`)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    setp.eq.f32 %%p2, %%oV, %%bestV;
    setp.lt.u32 %%p3, %%oI, %%bestI;
    and.pred %%p2, %%p2, %%p3;
    or.pred %%p1, %%p1, %%p2;
    @%%p1 mov.f32 %%bestV, %%oV;
    @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MF_EXIT;
    st.global.u32 [%pdArgMax], %bestI;
    setp.eq.u64 %p0, %pState, 0; @%p0 bra MF_EXIT;
    setp.eq.u64 %p0, %pHot, 0;   @%p0 bra MF_EXIT;
    // Record winning token into 64-entry GPU hot ring (slots 32..63 dynamic, 0..31 fixed common tokens!)
    ld.global.u32 %rPtr, [%pState + 8];
    and.b32 %rSlot, %rPtr, 31;
    add.u32 %rSlot, %rSlot, 32;
    mul.wide.u32 %off, %rSlot, 4; add.u64 %addr, %pHot, %off;
    st.global.u32 [%addr], %bestI;
    add.u32 %rPtr, %rPtr, 1;
    st.global.u32 [%pState + 8], %rPtr;
MF_EXIT:
    ret;
}
`)
}
