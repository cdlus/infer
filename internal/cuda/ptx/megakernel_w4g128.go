package ptx

import (
	"fmt"
	"strings"
)

// emitCTAQuantQ8Had32ToSMEM applies exact normalized Walsh-Hadamard H_32/sqrt(32) in warp registers
// and quantizes the rotated FP32 vector [pSrc, 0..K-1] into 48B 16B-aligned Q8_1 blocks in s_Q8:
//   [+0: f32 dx, +4: f32 xs_all32, +8: f32 xs_lo16, +12: f32 xs_hi16, +16..+47: 32*s8 qs]
// Used before QuaRot-rotated W4G128 w2 inside megakernel_decode_w4g128 (zero extra DRAM traffic!).
func emitCTAQuantQ8Had32ToSMEM(b *strings.Builder, pSrc, kReg, lbl string) {
	fmt.Fprintf(b, `    shr.u32 %%nBlk, %s, 5;
    mov.u32 %%blk, %%wid;
%s_L:
    setp.ge.u32 %%p0, %%blk, %%nBlk; @%%p0 bra %s_D;
    shl.b32 %%i, %%blk, 5; add.u32 %%i, %%i, %%lane;
    mul.wide.u32 %%off, %%i, 4; add.u64 %%addr, %s, %%off;
    ld.global.f32 %%v, [%%addr];
`, kReg, lbl, lbl, pSrc)
	emitWarpHadamard32(b, "%v", "%tmp", "%v0", "%v1", "%lane", "%u0", "%p1")
	b.WriteString(`    abs.f32 %amax, %v;
`)
	warpReduceMaxF32(b, "%amax", "%tmp")
	fmt.Fprintf(b, `    mul.f32 %%dx, %%amax, 0f3C010204;
    setp.gt.f32 %%p1, %%amax, 0f00000000;
    mov.f32 %%id, 0f00000000;
    @%%p1 div.rn.f32 %%id, 0f42FE0000, %%amax;
    mul.f32 %%tmp, %%v, %%id;
    cvt.rni.s32.f32 %%qi, %%tmp;
    min.s32 %%qi, %%qi, 127; max.s32 %%qi, %%qi, -127;
    mul.wide.u32 %%off, %%blk, 48; add.u64 %%sqAddr, %%sQ8Base, %%off;
    add.u32 %%u0, %%lane, 16; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sqAddr, %%off;
    cvt.u32.s32 %%u0, %%qi; st.shared.u8 [%%addr], %%u0;
    mov.s32 %%qsum, %%qi;
    shfl.sync.bfly.b32 %%qtmp, %%qsum, 8, 31, 0xffffffff; add.s32 %%qsum, %%qsum, %%qtmp;
    shfl.sync.bfly.b32 %%qtmp, %%qsum, 4, 31, 0xffffffff; add.s32 %%qsum, %%qsum, %%qtmp;
    shfl.sync.bfly.b32 %%qtmp, %%qsum, 2, 31, 0xffffffff; add.s32 %%qsum, %%qsum, %%qtmp;
    shfl.sync.bfly.b32 %%qtmp, %%qsum, 1, 31, 0xffffffff; add.s32 %%qsum, %%qsum, %%qtmp;
    shfl.sync.bfly.b32 %%qtmp, %%qsum, 16, 31, 0xffffffff;
    setp.eq.u32 %%p1, %%lane, 0;
    @%%p1 cvt.rn.f32.s32 %%v, %%qsum;   @%%p1 mul.f32 %%v, %%v, %%dx;
    @%%p1 cvt.rn.f32.s32 %%wv, %%qtmp;  @%%p1 mul.f32 %%wv, %%wv, %%dx;
    @%%p1 add.f32 %%tmp, %%v, %%wv;
    @%%p1 st.shared.v4.f32 [%%sqAddr], {%%dx, %%tmp, %%v, %%wv};
    add.u32 %%blk, %%blk, 8; bra %s_L;
%s_D:
    bar.sync 0;
`, lbl, lbl)
}

// emitW4G128DotNR2SMEM computes TWO consecutive rows (row0, row0+1) of a W4G128 matrix x SMEM-Q8_1
// in a single 32-lane warp pass, sharing s_Q8 loads across both rows with 100% coalesced 1024B/warp loads!
func emitW4G128DotNR2SMEM(b *strings.Builder, pwReg, psReg, row0Reg, kReg, acc0Reg, acc1Reg, lbl string, targetSM int) {
	ld := mkLdPrefix(targetSM)
	fmt.Fprintf(b, `    shr.u32 %%nBlk, %s, 5;
    shr.u32 %%u0, %s, 1; mul.wide.u32 %%off, %s, %%u0; add.u64 %%wrow0, %s, %%off;
    cvt.u64.u32 %%off, %%u0; add.u64 %%wrow1, %%wrow0, %%off;
    shr.u32 %%u1, %s, 6; mul.wide.u32 %%off, %s, %%u1; add.u64 %%srow0, %s, %%off;
    cvt.u64.u32 %%off, %%u1; add.u64 %%srow1, %%srow0, %%off;
    mov.f32 %s, 0f00000000; mov.f32 %s, 0f00000000;
    mov.u32 %%blk, %%lane;
%s_L:
    setp.ge.u32 %%p0, %%blk, %%nBlk; @%%p0 bra %s_D;
    shl.b32 %%u0, %%blk, 4; cvt.u64.u32 %%off, %%u0;
    add.u64 %%wp, %%wrow0, %%off; add.u64 %%wp1, %%wrow1, %%off;
    and.b32 %%u0, %%blk, 0xfffffffc; shr.u32 %%u0, %%u0, 1; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sp0, %%srow0, %%off; add.u64 %%sp1, %%srow1, %%off;
    mul.wide.u32 %%off, %%blk, 48; add.u64 %%xp0, %%sQ8Base, %%off;

    %s.v4.s32 {%%w0, %%w1, %%w2, %%w3}, [%%wp];
    %s.v4.s32 {%%v0w, %%v1w, %%v2w, %%v3w}, [%%wp1];
    %s.b16 %%hd0, [%%sp0];
    %s.b16 %%hd1, [%%sp1];

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 16];
    and.b32 %%lo, %%w0, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x0, %%dp0;
    shr.b32 %%hi, %%w0, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x1, %%dp0;
    and.b32 %%lo, %%w1, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x2, %%dp0;
    shr.b32 %%hi, %%w1, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x3, %%dp0;
    and.b32 %%lo, %%v0w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x0, %%dp1;
    shr.b32 %%hi, %%v0w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x1, %%dp1;
    and.b32 %%lo, %%v1w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x2, %%dp1;
    shr.b32 %%hi, %%v1w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 32];
    and.b32 %%lo, %%w2, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x0, %%dp0;
    shr.b32 %%hi, %%w2, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x1, %%dp0;
    and.b32 %%lo, %%w3, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x2, %%dp0;
    shr.b32 %%hi, %%w3, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x3, %%dp0;
    and.b32 %%lo, %%v2w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x0, %%dp1;
    shr.b32 %%hi, %%v2w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x1, %%dp1;
    and.b32 %%lo, %%v3w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x2, %%dp1;
    shr.b32 %%hi, %%v3w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v2.f32 {%%dx0, %%xs0}, [%%xp0];
    cvt.f32.f16 %%dw0, %%hd0; cvt.f32.f16 %%dw1, %%hd1;
    cvt.rn.f32.s32 %%f0, %%dp0; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC1000000, %%xs0, %%f0; fma.rn.f32 %s, %%dw0, %%f0, %s;
    cvt.rn.f32.s32 %%f1, %%dp1; mul.f32 %%f1, %%f1, %%dx0; fma.rn.f32 %%f1, 0fC1000000, %%xs0, %%f1; fma.rn.f32 %s, %%dw1, %%f1, %s;
    add.u32 %%blk, %%blk, 32; bra %s_L;
%s_D:
`, kReg, kReg, row0Reg, pwReg, kReg, row0Reg, psReg, acc0Reg, acc1Reg, lbl, lbl, ld, ld, ld, ld, acc0Reg, acc0Reg, acc1Reg, acc1Reg, lbl, lbl)
	warpReduceSumF32(b, acc0Reg, "%tmp")
	warpReduceSumF32(b, acc1Reg, "%tmp")
}

// emitW4G128GateUpSMEM fuses W1 (gate) + W3 (up) in ONE 32-lane warp pass (1024B/warp coalesced DRAM MLP)!
func emitW4G128GateUpSMEM(b *strings.Builder, pw1Reg, ps1Reg, pw3Reg, ps3Reg, rowReg, kReg, accGReg, accUReg, lbl string, targetSM int) {
	ld := mkLdPrefix(targetSM)
	fmt.Fprintf(b, `    shr.u32 %%nBlk, %s, 5;
    shr.u32 %%u0, %s, 1; mul.wide.u32 %%off, %s, %%u0;
    add.u64 %%wrow0, %s, %%off; add.u64 %%wrow1, %s, %%off;
    shr.u32 %%u1, %s, 6; mul.wide.u32 %%off, %s, %%u1;
    add.u64 %%srow0, %s, %%off; add.u64 %%srow1, %s, %%off;
    mov.f32 %s, 0f00000000; mov.f32 %s, 0f00000000;
    mov.u32 %%blk, %%lane;
%s_L:
    setp.ge.u32 %%p0, %%blk, %%nBlk; @%%p0 bra %s_D;
    shl.b32 %%u0, %%blk, 4; cvt.u64.u32 %%off, %%u0;
    add.u64 %%wp, %%wrow0, %%off; add.u64 %%wp1, %%wrow1, %%off;
    and.b32 %%u0, %%blk, 0xfffffffc; shr.u32 %%u0, %%u0, 1; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sp0, %%srow0, %%off; add.u64 %%sp1, %%srow1, %%off;
    mul.wide.u32 %%off, %%blk, 48; add.u64 %%xp0, %%sQ8Base, %%off;

    %s.v4.s32 {%%w0, %%w1, %%w2, %%w3}, [%%wp];
    %s.v4.s32 {%%v0w, %%v1w, %%v2w, %%v3w}, [%%wp1];
    %s.b16 %%hd0, [%%sp0];
    %s.b16 %%hd1, [%%sp1];

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 16];
    and.b32 %%lo, %%w0, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x0, %%dp0;
    shr.b32 %%hi, %%w0, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x1, %%dp0;
    and.b32 %%lo, %%w1, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x2, %%dp0;
    shr.b32 %%hi, %%w1, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x3, %%dp0;
    and.b32 %%lo, %%v0w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x0, %%dp1;
    shr.b32 %%hi, %%v0w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x1, %%dp1;
    and.b32 %%lo, %%v1w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x2, %%dp1;
    shr.b32 %%hi, %%v1w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 32];
    and.b32 %%lo, %%w2, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x0, %%dp0;
    shr.b32 %%hi, %%w2, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x1, %%dp0;
    and.b32 %%lo, %%w3, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x2, %%dp0;
    shr.b32 %%hi, %%w3, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x3, %%dp0;
    and.b32 %%lo, %%v2w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x0, %%dp1;
    shr.b32 %%hi, %%v2w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x1, %%dp1;
    and.b32 %%lo, %%v3w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x2, %%dp1;
    shr.b32 %%hi, %%v3w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v2.f32 {%%dx0, %%xs0}, [%%xp0];
    cvt.f32.f16 %%dw0, %%hd0; cvt.f32.f16 %%dw1, %%hd1;
    cvt.rn.f32.s32 %%f0, %%dp0; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC1000000, %%xs0, %%f0; fma.rn.f32 %s, %%dw0, %%f0, %s;
    cvt.rn.f32.s32 %%f1, %%dp1; mul.f32 %%f1, %%f1, %%dx0; fma.rn.f32 %%f1, 0fC1000000, %%xs0, %%f1; fma.rn.f32 %s, %%dw1, %%f1, %s;
    add.u32 %%blk, %%blk, 32; bra %s_L;
%s_D:
`, kReg, kReg, rowReg, pw1Reg, pw3Reg, kReg, rowReg, ps1Reg, ps3Reg, accGReg, accUReg, lbl, lbl, ld, ld, ld, ld, accGReg, accGReg, accUReg, accUReg, lbl, lbl)
	warpReduceSumF32(b, accGReg, "%tmp")
	warpReduceSumF32(b, accUReg, "%tmp")
}

// emitW4G128DotNR2Split2SMEM computes ONE half of TWO consecutive rows (row0, row0+1) of W4G128 x SMEM-Q8_1
// (stride 64 blocks) for 2-warp-per-pair Split-K on Wo & W2 -> 2x DRAM MLP + 2x fewer SMEM reads & barriers!
func emitW4G128DotNR2Split2SMEM(b *strings.Builder, pwReg, psReg, row0Reg, kReg, splitReg, acc0Reg, acc1Reg, lbl string, targetSM int) {
	ld := mkLdPrefix(targetSM)
	fmt.Fprintf(b, `    shr.u32 %%nBlk, %s, 5;
    shr.u32 %%u0, %s, 1; mul.wide.u32 %%off, %s, %%u0; add.u64 %%wrow0, %s, %%off;
    cvt.u64.u32 %%off, %%u0; add.u64 %%wrow1, %%wrow0, %%off;
    shr.u32 %%u1, %s, 6; mul.wide.u32 %%off, %s, %%u1; add.u64 %%srow0, %s, %%off;
    cvt.u64.u32 %%off, %%u1; add.u64 %%srow1, %%srow0, %%off;
    mov.f32 %s, 0f00000000; mov.f32 %s, 0f00000000;
    shl.b32 %%u0, %s, 5; add.u32 %%blk, %%lane, %%u0;
%s_L:
    setp.ge.u32 %%p0, %%blk, %%nBlk; @%%p0 bra %s_D;
    shl.b32 %%u0, %%blk, 4; cvt.u64.u32 %%off, %%u0;
    add.u64 %%wp, %%wrow0, %%off; add.u64 %%wp1, %%wrow1, %%off;
    and.b32 %%u0, %%blk, 0xfffffffc; shr.u32 %%u0, %%u0, 1; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sp0, %%srow0, %%off; add.u64 %%sp1, %%srow1, %%off;
    mul.wide.u32 %%off, %%blk, 48; add.u64 %%xp0, %%sQ8Base, %%off;

    %s.v4.s32 {%%w0, %%w1, %%w2, %%w3}, [%%wp];
    %s.v4.s32 {%%v0w, %%v1w, %%v2w, %%v3w}, [%%wp1];
    %s.b16 %%hd0, [%%sp0];
    %s.b16 %%hd1, [%%sp1];

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 16];
    and.b32 %%lo, %%w0, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x0, %%dp0;
    shr.b32 %%hi, %%w0, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x1, %%dp0;
    and.b32 %%lo, %%w1, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x2, %%dp0;
    shr.b32 %%hi, %%w1, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x3, %%dp0;
    and.b32 %%lo, %%v0w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x0, %%dp1;
    shr.b32 %%hi, %%v0w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x1, %%dp1;
    and.b32 %%lo, %%v1w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x2, %%dp1;
    shr.b32 %%hi, %%v1w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 32];
    and.b32 %%lo, %%w2, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x0, %%dp0;
    shr.b32 %%hi, %%w2, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x1, %%dp0;
    and.b32 %%lo, %%w3, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%lo, %%x2, %%dp0;
    shr.b32 %%hi, %%w3, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp0, %%hi, %%x3, %%dp0;
    and.b32 %%lo, %%v2w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x0, %%dp1;
    shr.b32 %%hi, %%v2w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x1, %%dp1;
    and.b32 %%lo, %%v3w, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%lo, %%x2, %%dp1;
    shr.b32 %%hi, %%v3w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.u32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v2.f32 {%%dx0, %%xs0}, [%%xp0];
    cvt.f32.f16 %%dw0, %%hd0; cvt.f32.f16 %%dw1, %%hd1;
    cvt.rn.f32.s32 %%f0, %%dp0; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC1000000, %%xs0, %%f0; fma.rn.f32 %s, %%dw0, %%f0, %s;
    cvt.rn.f32.s32 %%f1, %%dp1; mul.f32 %%f1, %%f1, %%dx0; fma.rn.f32 %%f1, 0fC1000000, %%xs0, %%f1; fma.rn.f32 %s, %%dw1, %%f1, %s;
    add.u32 %%blk, %%blk, 64; bra %s_L;
%s_D:
`, kReg, kReg, row0Reg, pwReg, kReg, row0Reg, psReg, acc0Reg, acc1Reg, splitReg, lbl, lbl, ld, ld, ld, ld, acc0Reg, acc0Reg, acc1Reg, acc1Reg, lbl, lbl)
	warpReduceSumF32(b, acc0Reg, "%tmp")
	warpReduceSumF32(b, acc1Reg, "%tmp")
}

// megakernel_decode_w4g128: Unified Persistent Single-Kernel B=1 Transformer Decode on W4G128 (4.125 bpw)!
// Key advantages over Q4_K/Q6_KA megakernel:
//   - 18% less weight DRAM traffic per token (uniform 4.125 bpw across all 7 layer matrices!)
//   - 16-lane sub-warp exact-fit QKV (4 rows/warp) & Gate+Up (2 rows/warp): 100% lane util on K=2560 (80=5*16)!
//   - NR2-Split2 Wo & W2: 2x DRAM MLP (1024B/warp), 2x fewer SMEM reads & barriers, in-SMEM H_32 for W2!
//   - GQA-Grouped L1-Shared Split-K FlashDecode across ALL SMs when seqLen > 64 (4x less KV DRAM traffic!)
//   - 3 CTAs/SM co-resident on T4 (120 CTAs) & L4 (174 CTAs), enabling ~2.38 GiB VRAM Diet!
// Grid: (SMCount*3, 1, 1), Block: (32, 8, 1)
func emitMegakernelDecodeW4G128(b *strings.Builder, targetSM int) {
	kvLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry megakernel_decode_w4g128(
    .param .u64 p_layers,    // [nLayers] LayerDescW4 (192B stride)
    .param .u64 p_dX,
    .param .u64 p_dQ,
    .param .u64 p_dK,
    .param .u64 p_dV,
    .param .u64 p_dAttnOut,
    .param .u64 p_dAttnPart, // [nHeads * 32 * (hd + 4)] f32 Split-K attention partials
    .param .u64 p_dHB,
    .param .u64 p_ropeCos,
    .param .u64 p_ropeSin,
    .param .u64 p_dCtrl,
    .param .u64 p_dBar,
    .param .u32 p_nLayers,
    .param .u32 p_dim,
    .param .u32 p_qDim,
    .param .u32 p_kvDim,
    .param .u32 p_hidden,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_rotDim,
    .param .u32 p_maxSeq,
    .param .u32 p_neox,
    .param .u32 p_splitMinSeq,
    .param .f32 p_eps,
    .param .f32 p_attnScale
)
.maxntid 256, 1, 1
.minnctapersm 3
{
    // 18KB SMEM + 128B ping-pong s_ss[32]: holds up to 12,288-dim Q8_1 -> fits 3 CTAs/SM on T4/L4!
    .shared .align 16 .b8 s_Q8[18432];
    .shared .align 16 .f32 s_ss[32];

    .reg .pred %p<6>, %pIsKVW, %pSplitA;
    .reg .b16 %hd0, %hd1, %hk, %hv;
    .reg .b32 %hq01, %hq23, %hk01, %hk23;
    .reg .u32 %tidx, %wid, %lane, %subW, %subL, %cta, %nCTAs, %gw, %nWarps, %barGen;
    .reg .u32 %nLayers, %layer, %dim, %qDim, %kvDim, %hidden, %nHeads, %nKV, %hd, %rotDim, %maxSeq, %neox, %splitMinSeq;
    .reg .u32 %pos, %seqLen, %slot, %nBlk, %blk, %i, %gRow, %row0, %row1, %totQKV, %qkDim;
    .reg .u32 %u0, %u1, %gqa, %kvh, %t, %halfR, %rIdx, %dIdx, %pairId, %splitId, %nPairs, %ping;
    .reg .u32 %nSplits, %sp, %qLoc, %wSub, %nSub, %partStride;
    .reg .s32 %qi, %qsum, %qtmp, %dp0, %dp1, %w0, %w1, %w2, %w3, %v0w, %v1w, %v2w, %v3w;
    .reg .s32 %x0, %x1, %x2, %x3, %lo, %hi;
    .reg .u64 %pLayers, %ldBase, %pdX, %pdQ, %pdK, %pdV, %pdAttn, %pdPart, %pdHB, %pCos, %pSin, %pCtrl, %pBar, %skipMask;
    .reg .u64 %pNorm, %pw, %ps, %pw1, %ps1, %pw3, %ps3, %pbias, %pout, %pkc, %pvc, %pqNorm, %pkNorm;
    .reg .u64 %sQ8Base, %sSSBase, %sqAddr, %off, %addr, %wrow0, %wrow1, %srow0, %srow1, %wp, %wp1, %sp0, %sp1, %xp0, %cosP, %sinP;
    .reg .u64 %kvRowStride, %hOff, %kBase, %vBase;
    .reg .f32 %eps, %attnScale, %ss, %invRms, %v, %wv, %amax, %dx, %id, %dw0, %dw1, %dx0, %xs0;
    .reg .f32 %f0, %f1, %tmp, %acc0, %acc1, %accG, %accU, %cVal, %sVal, %v0, %v1, %e, %sig;
    .reg .f32 %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %k0, %k1, %k2, %k3, %m, %l, %mNew, %eOld, %eNew, %dot;

    ld.param.u64 %pLayers, [p_layers];
    ld.param.u64 %pdX, [p_dX]; ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pdK, [p_dK]; ld.param.u64 %pdV, [p_dV];
    ld.param.u64 %pdAttn, [p_dAttnOut]; ld.param.u64 %pdPart, [p_dAttnPart]; ld.param.u64 %pdHB, [p_dHB];
    ld.param.u64 %pCos, [p_ropeCos]; ld.param.u64 %pSin, [p_ropeSin];
    ld.param.u64 %pCtrl, [p_dCtrl]; ld.param.u64 %pBar, [p_dBar];
    ld.param.u32 %nLayers, [p_nLayers]; ld.param.u32 %dim, [p_dim]; ld.param.u32 %qDim, [p_qDim];
    ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %hidden, [p_hidden];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rotDim, [p_rotDim]; ld.param.u32 %maxSeq, [p_maxSeq];
    ld.param.u32 %neox, [p_neox]; ld.param.u32 %splitMinSeq, [p_splitMinSeq];
    ld.param.f32 %eps, [p_eps]; ld.param.f32 %attnScale, [p_attnScale];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shr.u32 %subW, %lane, 4; and.b32 %subL, %lane, 15;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;
    mov.u32 %cta, %ctaid.x; mov.u32 %nCTAs, %nctaid.x;
    shl.b32 %u0, %cta, 3; add.u32 %gw, %u0, %wid;
    shl.b32 %nWarps, %nCTAs, 3;
    shr.u32 %pairId, %gw, 1;
    and.b32 %splitId, %wid, 1;
    shr.u32 %nPairs, %nWarps, 1;

    mov.u64 %sQ8Base, s_Q8;
    mov.u64 %sSSBase, s_ss;

    ld.global.u32 %pos, [%pCtrl + 4];
    ld.global.u32 %seqLen, [%pCtrl + 8];
    ld.global.u64 %skipMask, [%pCtrl + 16];
    rem.u32 %slot, %pos, %maxSeq;
    ld.acquire.gpu.global.u32 %barGen, [%pBar + 4];

    add.u32 %qkDim, %qDim, %kvDim;
    add.u32 %totQKV, %qkDim, %kvDim;
    div.u32 %gqa, %nHeads, %nKV;
    shr.u32 %halfR, %rotDim, 1;
    mul.wide.u32 %off, %pos, %halfR; shl.b64 %off, %off, 2;
    add.u64 %cosP, %pCos, %off; add.u64 %sinP, %pSin, %off;
    mul.wide.u32 %kvRowStride, %kvDim, 2;

    // Enable GQA-Grouped L1-Shared Split-K Attention when seqLen > splitMinSeq and gqa in {1, 2, 4}
    div.u32 %nSplits, %nCTAs, %nKV;
    min.u32 %nSplits, %nSplits, 32;
    setp.gt.u32 %pSplitA, %seqLen, %splitMinSeq;
    setp.gt.and.u32 %pSplitA, %nSplits, 1, %pSplitA;
    setp.le.and.u32 %pSplitA, %gqa, 4, %pSplitA;
    rem.u32 %u0, 8, %gqa;
    setp.eq.and.u32 %pSplitA, %u0, 0, %pSplitA;
    setp.ne.and.u64 %pSplitA, %pdPart, 0, %pSplitA;
    add.u32 %partStride, %hd, 4;

    mov.u32 %layer, 0;
MKW_LAYER:
    setp.ge.u32 %p0, %layer, %nLayers; @%p0 bra MKW_RET;
    shr.b64 %off, %skipMask, %layer; and.b64 %off, %off, 1;
    setp.ne.u64 %p0, %off, 0; @%p0 bra MKW_NEXT_L;
    mul.wide.u32 %off, %layer, 192; add.u64 %ldBase, %pLayers, %off;

    // ---------- PHASE 1: Local SMEM RMSNorm+Q8_1(dX) + 32-lane NR2 W4G128 Q/K/V ----------
    ld.global.u64 %pNorm, [%ldBase + 0];
`)
	emitCTARMSNormQuantQ8ToSMEM(b, "%pdX", "%pNorm", "%dim", "MKW_RN1", true)
	b.WriteString(`
    shl.b32 %gRow, %gw, 1;
MKW_QKV_L:
    setp.ge.u32 %p0, %gRow, %totQKV; @%p0 bra MKW_QKV_D;
    setp.lt.u32 %p1, %gRow, %qDim; @%p1 bra MKW_SEL_Q;
    setp.lt.u32 %p2, %gRow, %qkDim; @%p2 bra MKW_SEL_K;
    ld.global.u64 %pw, [%ldBase + 40]; ld.global.u64 %ps, [%ldBase + 48];
    ld.global.u64 %pbias, [%ldBase + 88]; mov.u64 %pout, %pdV;
    sub.u32 %row0, %gRow, %qkDim; bra MKW_QKV_RUN;
MKW_SEL_K:
    ld.global.u64 %pw, [%ldBase + 24]; ld.global.u64 %ps, [%ldBase + 32];
    ld.global.u64 %pbias, [%ldBase + 80]; mov.u64 %pout, %pdK;
    sub.u32 %row0, %gRow, %qDim; bra MKW_QKV_RUN;
MKW_SEL_Q:
    ld.global.u64 %pw, [%ldBase + 8]; ld.global.u64 %ps, [%ldBase + 16];
    ld.global.u64 %pbias, [%ldBase + 72]; mov.u64 %pout, %pdQ;
    mov.u32 %row0, %gRow;
MKW_QKV_RUN:
`)
	emitW4G128DotNR2SMEM(b, "%pw", "%ps", "%row0", "%dim", "%acc0", "%acc1", "MKW_QKVD", targetSM)
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MKW_QKV_N;
    add.u32 %row1, %row0, 1;
    setp.ne.u64 %p1, %pbias, 0;
    @%p1 mul.wide.u32 %off, %row0, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %acc0, %acc0, %tmp;
    @%p1 mul.wide.u32 %off, %row1, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %acc1, %acc1, %tmp;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pout, %off;
    st.global.v2.f32 [%addr], {%acc0, %acc1};
MKW_QKV_N:
    shl.b32 %u0, %nWarps, 1; add.u32 %gRow, %gRow, %u0; bra MKW_QKV_L;
MKW_QKV_D:
`)
	emitGridBarrier(b, "MKW_BAR1")

	// ---------- FUSED PHASE 2+3: QK-Norm + RoPE + KV-Store + Adaptive FlashDecode ----------
	// Short context (seqLen <= 64): 1 CTA/head, zero dAttnPart traffic, zero extra grid barrier!
	// Long context  (seqLen > 64):  GQA-Grouped L1-Shared Split-K across ALL SMs (4x less KV DRAM + 3.75x more SMs!)
	b.WriteString(`
    @%pSplitA bra MKW_SPLITA;

    // --- Short-Context Path (seqLen <= 64): 1 CTA per Q head ---
    setp.ge.u32 %p0, %cta, %nHeads; @%p0 bra MKW_ATTN_DONE;
    ld.global.u64 %pqNorm, [%ldBase + 104];
    ld.global.u64 %pkNorm, [%ldBase + 112];
    ld.global.u64 %pkc, [%ldBase + 176];
    ld.global.u64 %pvc, [%ldBase + 184];
    div.u32 %kvh, %cta, %gqa;
    rem.u32 %u0, %cta, %gqa;
    setp.eq.u32 %pIsKVW, %u0, 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra MKW_CHK_W1;
    mul.wide.u32 %off, %cta, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdQ, %off;
    setp.eq.u64 %p1, %pqNorm, 0; @%p1 bra MKW_Q_COPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
MKW_QN_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_QN_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MKW_QN_SS;
MKW_QN_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MKW_QN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_Q_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pqNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MKW_QN_WR;
MKW_Q_COPY:
    mov.u32 %i, %lane;
MKW_QC_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_Q_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MKW_QC_L;
MKW_Q_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MKW_QR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MKW_P2_SYNC;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sQ8Base, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sQ8Base, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MKW_QR_L;

MKW_CHK_W1:
    setp.ne.u32 %p0, %wid, 1; @%p0 bra MKW_P2_SYNC;
    add.u64 %sqAddr, %sQ8Base, 512;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdK, %off;
    setp.eq.u64 %p1, %pkNorm, 0; @%p1 bra MKW_K_COPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
MKW_KN_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_KN_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MKW_KN_SS;
MKW_KN_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MKW_KN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_K_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pkNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MKW_KN_WR;
MKW_K_COPY:
    mov.u32 %i, %lane;
MKW_KC_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_K_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MKW_KC_L;
MKW_K_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MKW_KR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MKW_KV_ST;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MKW_KR_L;
MKW_KV_ST:
    bar.warp.sync 0xffffffff;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    add.u64 %kBase, %pkc, %off; add.u64 %kBase, %kBase, %hOff;
    add.u64 %vBase, %pvc, %off; add.u64 %vBase, %vBase, %hOff;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pw, %pdV, %off;
    mov.u32 %i, %lane;
MKW_KVS_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_P2_SYNC;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v0, [%addr]; cvt.rn.f16.f32 %hk, %v0;
    add.u64 %addr, %pw, %off;     ld.global.f32 %v1, [%addr]; cvt.rn.f16.f32 %hv, %v1;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %sQ8Base, 1024; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hk;
    add.u64 %addr, %sQ8Base, 1280; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hv;
    @%pIsKVW add.u64 %addr, %kBase, %off; @%pIsKVW st.global.b16 [%addr], %hk;
    @%pIsKVW add.u64 %addr, %vBase, %off; @%pIsKVW st.global.b16 [%addr], %hv;
    add.u32 %i, %i, 32; bra MKW_KVS_L;

MKW_P2_SYNC:
    bar.sync 0;

    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %p2, %dIdx, %hd;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sQ8Base, %off;
    @%p2 ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    cvt.rn.f16.f32 %hd0, %q0; cvt.rn.f16.f32 %hd1, %q1; mov.b32 %hq01, {%hd0, %hd1};
    cvt.rn.f16.f32 %hk,  %q2; cvt.rn.f16.f32 %hv,  %q3; mov.b32 %hq23, {%hk,  %hv};

    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %t, %wid;
MKW_AT_L:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra MKW_AT_MERGE;
    mov.u32 %u0, %t;
    setp.eq.u32 %p3, %u0, %slot;
    cvt.u64.u32 %off, %u0; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    mov.f32 %dot, 0f00000000;
    @!%p2 bra MKW_AT_RED;
    mul.wide.u32 %kBase, %dIdx, 2;
    @%p3 add.u64 %addr, %sQ8Base, 1024; @%p3 add.u64 %addr, %addr, %kBase;
    @%p3 ld.shared.v2.b32 {%hk01, %hk23}, [%addr];
    @!%p3 add.u64 %kBase, %kBase, %off;
    @!%p3 add.u64 %addr, %pkc, %kBase;
    @!%p3 ` + kvLd + `.v2.b32 {%hk01, %hk23}, [%addr];
    mul.f16x2 %hk01, %hq01, %hk01;
    fma.rn.f16x2 %hk01, %hq23, %hk23, %hk01;
    mov.b32 {%hd0, %hd1}, %hk01;
    cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1;
    add.f32 %dot, %k0, %k1;
MKW_AT_RED:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    mul.f32 %dot, %dot, %attnScale;
    max.f32 %mNew, %m, %dot;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %dot, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    fma.rn.f32 %l, %l, %eOld, %eNew;
    mov.f32 %m, %mNew;
    @!%p2 bra MKW_AT_NEXT;
    @%p3 add.u64 %addr, %sQ8Base, 1280; @%p3 add.u64 %addr, %addr, %kBase;
    @%p3 ld.shared.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    @!%p3 add.u64 %addr, %pvc, %kBase;
    @!%p3 ` + kvLd + `.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1; cvt.f32.f16 %k2, %hk; cvt.f32.f16 %k3, %hv;
    mul.f32 %o0, %o0, %eOld; fma.rn.f32 %o0, %eNew, %k0, %o0;
    mul.f32 %o1, %o1, %eOld; fma.rn.f32 %o1, %eNew, %k1, %o1;
    mul.f32 %o2, %o2, %eOld; fma.rn.f32 %o2, %eNew, %k2, %o2;
    mul.f32 %o3, %o3, %eOld; fma.rn.f32 %o3, %eNew, %k3, %o3;
MKW_AT_NEXT:
    add.u32 %t, %t, 8; bra MKW_AT_L;

MKW_AT_MERGE:
    mul.wide.u32 %off, %wid, 528; add.u64 %sqAddr, %sQ8Base, 2048; add.u64 %sqAddr, %sqAddr, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sqAddr], %m;
    @%p0 st.shared.f32 [%sqAddr + 4], %l;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sqAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 st.shared.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra MKW_ATTN_DONE;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %i, 0;
MKW_ATM_L:
    setp.ge.u32 %p0, %i, 8; @%p0 bra MKW_ATM_WR;
    mul.wide.u32 %off, %i, 528; add.u64 %sqAddr, %sQ8Base, 2048; add.u64 %sqAddr, %sqAddr, %off;
    ld.shared.f32 %v0, [%sqAddr];
    ld.shared.f32 %v1, [%sqAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra MKW_ATM_N;
    max.f32 %mNew, %m, %v0;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    mul.f32 %tmp, %v1, %eNew; fma.rn.f32 %l, %l, %eOld, %tmp;
    mov.f32 %m, %mNew;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sqAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    @%p2 mul.f32 %o0, %o0, %eOld; @%p2 fma.rn.f32 %o0, %eNew, %k0, %o0;
    @%p2 mul.f32 %o1, %o1, %eOld; @%p2 fma.rn.f32 %o1, %eNew, %k1, %o1;
    @%p2 mul.f32 %o2, %o2, %eOld; @%p2 fma.rn.f32 %o2, %eNew, %k2, %o2;
    @%p2 mul.f32 %o3, %o3, %eOld; @%p2 fma.rn.f32 %o3, %eNew, %k3, %o3;
MKW_ATM_N:
    add.u32 %i, %i, 1; bra MKW_ATM_L;
MKW_ATM_WR:
    @!%p2 bra MKW_ATTN_DONE;
    rcp.approx.f32 %tmp, %l;
    mul.f32 %o0, %o0, %tmp; mul.f32 %o1, %o1, %tmp; mul.f32 %o2, %o2, %tmp; mul.f32 %o3, %o3, %tmp;
    mul.wide.u32 %off, %cta, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdAttn, %off;
    mul.wide.u32 %off, %dIdx, 4; add.u64 %addr, %pout, %off;
    st.global.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    bra MKW_ATTN_DONE;

    // --- Long-Context Path (seqLen > 64): GQA-Grouped L1-Shared Split-K FlashDecode across ALL SMs! ---
MKW_SPLITA:
    mul.lo.u32 %u0, %nKV, %nSplits;
    setp.ge.u32 %p0, %cta, %u0; @%p0 bra MKW_SP_BAR;
    ld.global.u64 %pqNorm, [%ldBase + 104];
    ld.global.u64 %pkNorm, [%ldBase + 112];
    ld.global.u64 %pkc, [%ldBase + 176];
    ld.global.u64 %pvc, [%ldBase + 184];
    div.u32 %kvh, %cta, %nSplits;
    rem.u32 %sp, %cta, %nSplits;
    setp.eq.u32 %pIsKVW, %sp, 0;

    // Warps 0..gqa-1 compute Q-Norm + RoPE for all gqa heads in parallel into s_Q8[wid*512]!
    setp.ge.u32 %p0, %wid, %gqa; @%p0 bra MKW_SP_CHKK;
    mad.lo.u32 %u0, %kvh, %gqa, %wid;
    mul.wide.u32 %off, %u0, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdQ, %off;
    mul.wide.u32 %off, %wid, 512; add.u64 %sqAddr, %sQ8Base, %off;
    setp.eq.u64 %p1, %pqNorm, 0; @%p1 bra MKW_SP_QCP;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
MKW_SP_QSS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_SP_QSSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MKW_SP_QSS;
MKW_SP_QSSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MKW_SP_QWR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_SP_QR;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pqNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MKW_SP_QWR;
MKW_SP_QCP:
    mov.u32 %i, %lane;
MKW_SP_QCPL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_SP_QR;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MKW_SP_QCPL;
MKW_SP_QR:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MKW_SP_QRL:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MKW_SP_SYNC;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MKW_SP_QRL;

MKW_SP_CHKK:
    // Warp 7 computes K-Norm + RoPE -> s_Q8[2560]=K_cur(f16), s_Q8[2816]=V_cur(f16) + VRAM KV-Store (on sp==0)!
    setp.ne.u32 %p0, %wid, 7; @%p0 bra MKW_SP_SYNC;
    add.u64 %sqAddr, %sQ8Base, 2048;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdK, %off;
    setp.eq.u64 %p1, %pkNorm, 0; @%p1 bra MKW_SP_KCP;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
MKW_SP_KSS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_SP_KSSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MKW_SP_KSS;
MKW_SP_KSSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MKW_SP_KWR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_SP_KR;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pkNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MKW_SP_KWR;
MKW_SP_KCP:
    mov.u32 %i, %lane;
MKW_SP_KCPL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_SP_KR;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MKW_SP_KCPL;
MKW_SP_KR:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MKW_SP_KRL:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MKW_SP_KVST;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra MKW_SP_KRL;
MKW_SP_KVST:
    bar.warp.sync 0xffffffff;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    add.u64 %kBase, %pkc, %off; add.u64 %kBase, %kBase, %hOff;
    add.u64 %vBase, %pvc, %off; add.u64 %vBase, %vBase, %hOff;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pw, %pdV, %off;
    mov.u32 %i, %lane;
MKW_SP_KVSL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MKW_SP_SYNC;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v0, [%addr]; cvt.rn.f16.f32 %hk, %v0;
    add.u64 %addr, %pw, %off;     ld.global.f32 %v1, [%addr]; cvt.rn.f16.f32 %hv, %v1;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %sQ8Base, 2560; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hk;
    add.u64 %addr, %sQ8Base, 2816; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hv;
    @%pIsKVW add.u64 %addr, %kBase, %off; @%pIsKVW st.global.b16 [%addr], %hk;
    @%pIsKVW add.u64 %addr, %vBase, %off; @%pIsKVW st.global.b16 [%addr], %hv;
    add.u32 %i, %i, 32; bra MKW_SP_KVSL;

MKW_SP_SYNC:
    bar.sync 0;

    // L1-Shared GQA sweep: warps sharing wSub read the EXACT SAME K[t]/V[t] in the same SM!
    rem.u32 %qLoc, %wid, %gqa;
    div.u32 %wSub, %wid, %gqa;
    div.u32 %nSub, 8, %gqa;
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %p2, %dIdx, %hd;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mul.wide.u32 %off, %qLoc, 512; add.u64 %sqAddr, %sQ8Base, %off;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sqAddr, %off;
    @%p2 ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    cvt.rn.f16.f32 %hd0, %q0; cvt.rn.f16.f32 %hd1, %q1; mov.b32 %hq01, {%hd0, %hd1};
    cvt.rn.f16.f32 %hk,  %q2; cvt.rn.f16.f32 %hv,  %q3; mov.b32 %hq23, {%hk,  %hv};

    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mad.lo.u32 %t, %sp, %nSub, %wSub;
    mul.lo.u32 %u1, %nSplits, %nSub;
MKW_SP_L:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra MKW_SP_MRG;
    setp.eq.u32 %p3, %t, %slot;
    cvt.u64.u32 %off, %t; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    mov.f32 %dot, 0f00000000;
    @!%p2 bra MKW_SP_RED;
    mul.wide.u32 %kBase, %dIdx, 2;
    @%p3 add.u64 %addr, %sQ8Base, 2560; @%p3 add.u64 %addr, %addr, %kBase;
    @%p3 ld.shared.v2.b32 {%hk01, %hk23}, [%addr];
    @!%p3 add.u64 %kBase, %kBase, %off;
    @!%p3 add.u64 %addr, %pkc, %kBase;
    @!%p3 ` + kvLd + `.v2.b32 {%hk01, %hk23}, [%addr];
    mul.f16x2 %hk01, %hq01, %hk01;
    fma.rn.f16x2 %hk01, %hq23, %hk23, %hk01;
    mov.b32 {%hd0, %hd1}, %hk01;
    cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1;
    add.f32 %dot, %k0, %k1;
MKW_SP_RED:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    mul.f32 %dot, %dot, %attnScale;
    max.f32 %mNew, %m, %dot;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %dot, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    fma.rn.f32 %l, %l, %eOld, %eNew;
    mov.f32 %m, %mNew;
    @!%p2 bra MKW_SP_NX;
    @%p3 add.u64 %addr, %sQ8Base, 2816; @%p3 add.u64 %addr, %addr, %kBase;
    @%p3 ld.shared.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    @!%p3 add.u64 %addr, %pvc, %kBase;
    @!%p3 ` + kvLd + `.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1; cvt.f32.f16 %k2, %hk; cvt.f32.f16 %k3, %hv;
    mul.f32 %o0, %o0, %eOld; fma.rn.f32 %o0, %eNew, %k0, %o0;
    mul.f32 %o1, %o1, %eOld; fma.rn.f32 %o1, %eNew, %k1, %o1;
    mul.f32 %o2, %o2, %eOld; fma.rn.f32 %o2, %eNew, %k2, %o2;
    mul.f32 %o3, %o3, %eOld; fma.rn.f32 %o3, %eNew, %k3, %o3;
MKW_SP_NX:
    add.u32 %t, %t, %u1; bra MKW_SP_L;

MKW_SP_MRG:
    // Store all 8 warp partials to s_Q8 + 3072 (8 * 528 = 4224B) -> 1 bar.sync 0 -> Warps 0..gqa-1 merge in parallel!
    mul.wide.u32 %off, %wid, 528; add.u64 %sqAddr, %sQ8Base, 3072; add.u64 %sqAddr, %sqAddr, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sqAddr], %m;
    @%p0 st.shared.f32 [%sqAddr + 4], %l;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sqAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 st.shared.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.ge.u32 %p0, %wid, %gqa; @%p0 bra MKW_SP_BAR;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %i, 0;
MKW_SPM_L:
    setp.ge.u32 %p0, %i, %nSub; @%p0 bra MKW_SPM_ST;
    mad.lo.u32 %u0, %i, %gqa, %wid;
    mul.wide.u32 %off, %u0, 528; add.u64 %sqAddr, %sQ8Base, 3072; add.u64 %sqAddr, %sqAddr, %off;
    ld.shared.f32 %v0, [%sqAddr];
    ld.shared.f32 %v1, [%sqAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra MKW_SPM_N;
    max.f32 %mNew, %m, %v0;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    mul.f32 %tmp, %v1, %eNew; fma.rn.f32 %l, %l, %eOld, %tmp;
    mov.f32 %m, %mNew;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sqAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 ld.shared.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    @%p2 mul.f32 %o0, %o0, %eOld; @%p2 fma.rn.f32 %o0, %eNew, %k0, %o0;
    @%p2 mul.f32 %o1, %o1, %eOld; @%p2 fma.rn.f32 %o1, %eNew, %k1, %o1;
    @%p2 mul.f32 %o2, %o2, %eOld; @%p2 fma.rn.f32 %o2, %eNew, %k2, %o2;
    @%p2 mul.f32 %o3, %o3, %eOld; @%p2 fma.rn.f32 %o3, %eNew, %k3, %o3;
MKW_SPM_N:
    add.u32 %i, %i, 1; bra MKW_SPM_L;
MKW_SPM_ST:
    // Write 16B-aligned partial [o[0..hd-1], m, l, pad, pad] to dAttnPart[((qh*32 + sp) * partStride) * 4]!
    mad.lo.u32 %u0, %kvh, %gqa, %wid;
    shl.b32 %u0, %u0, 5; add.u32 %u0, %u0, %sp;
    mul.wide.u32 %off, %u0, %partStride; shl.b64 %off, %off, 2; add.u64 %pout, %pdPart, %off;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %pout, %off;
    @%p2 st.global.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %hd, 4; @%p0 add.u64 %addr, %pout, %off;
    @%p0 st.global.f32 [%addr], %m;
    @%p0 st.global.f32 [%addr + 4], %l;

MKW_SP_BAR:
`)
	emitGridBarrier(b, "MKW_BAR_AT")
	b.WriteString(`
    // Split-K Final Merge: CTAs 0..nHeads-1 (Warp 0) reduce nSplits partials from L2 -> dAttnOut!
    setp.ge.u32 %p0, %cta, %nHeads; @%p0 bra MKW_ATTN_DONE;
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MKW_ATTN_DONE;
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %p2, %dIdx, %hd;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %i, 0;
MKW_SPR_L:
    setp.ge.u32 %p0, %i, %nSplits; @%p0 bra MKW_SPR_WR;
    shl.b32 %u0, %cta, 5; add.u32 %u0, %u0, %i;
    mul.wide.u32 %off, %u0, %partStride; shl.b64 %off, %off, 2; add.u64 %pout, %pdPart, %off;
    mul.wide.u32 %off, %hd, 4; add.u64 %addr, %pout, %off;
    ld.global.f32 %v0, [%addr];
    ld.global.f32 %v1, [%addr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra MKW_SPR_N;
    max.f32 %mNew, %m, %v0;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    mul.f32 %tmp, %v1, %eNew; fma.rn.f32 %l, %l, %eOld, %tmp;
    mov.f32 %m, %mNew;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %pout, %off;
    @%p2 ld.global.v4.f32 {%k0, %k1, %k2, %k3}, [%addr];
    @%p2 mul.f32 %o0, %o0, %eOld; @%p2 fma.rn.f32 %o0, %eNew, %k0, %o0;
    @%p2 mul.f32 %o1, %o1, %eOld; @%p2 fma.rn.f32 %o1, %eNew, %k1, %o1;
    @%p2 mul.f32 %o2, %o2, %eOld; @%p2 fma.rn.f32 %o2, %eNew, %k2, %o2;
    @%p2 mul.f32 %o3, %o3, %eOld; @%p2 fma.rn.f32 %o3, %eNew, %k3, %o3;
MKW_SPR_N:
    add.u32 %i, %i, 1; bra MKW_SPR_L;
MKW_SPR_WR:
    @!%p2 bra MKW_ATTN_DONE;
    rcp.approx.f32 %tmp, %l;
    mul.f32 %o0, %o0, %tmp; mul.f32 %o1, %o1, %tmp; mul.f32 %o2, %o2, %tmp; mul.f32 %o3, %o3, %tmp;
    mul.wide.u32 %off, %cta, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdAttn, %off;
    mul.wide.u32 %off, %dIdx, 4; add.u64 %addr, %pout, %off;
    st.global.v4.f32 [%addr], {%o0, %o1, %o2, %o3};

MKW_ATTN_DONE:
`)
	emitGridBarrier(b, "MKW_BAR3")

	// ---------- PHASE 4: Local SMEM QuantQ8_1(dAttnOut) + Ping-Pong 1-Barrier NR2-Split2 W4G128 Wo + Residual(dX) ----------
	emitCTAQuantQ8ToSMEM(b, "%pdAttn", "%qDim", "MKW_QO", true)
	b.WriteString(`
    ld.global.u64 %pw, [%ldBase + 56];
    ld.global.u64 %ps, [%ldBase + 64];
    ld.global.u64 %pbias, [%ldBase + 96];
    shl.b32 %row0, %pairId, 1;
    mov.u32 %ping, 0;
MKW_WO_L:
    shl.b32 %u1, %cta, 3; shl.b32 %u0, %pairId, 1; sub.u32 %u0, %row0, %u0; add.u32 %u0, %u0, %u1;
    setp.ge.u32 %p0, %u0, %dim; @%p0 bra MKW_WO_D;
    setp.lt.u32 %p5, %row0, %dim;
    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
    @!%p5 bra MKW_WO_MERGE;
`)
	emitW4G128DotNR2Split2SMEM(b, "%pw", "%ps", "%row0", "%qDim", "%splitId", "%acc0", "%acc1", "MKW_WOD", targetSM)
	b.WriteString(`
MKW_WO_MERGE:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 shl.b32 %u0, %wid, 3; @%p0 add.u32 %u0, %u0, %ping;
    @%p0 cvt.u64.u32 %off, %u0; @%p0 add.u64 %addr, %sSSBase, %off;
    @%p0 st.shared.v2.f32 [%addr], {%acc0, %acc1};
    bar.sync 0;
    @!%p5 bra MKW_WO_N;
    setp.ne.u32 %p0, %splitId, 0; @%p0 bra MKW_WO_N;
    setp.ne.u32 %p0, %lane, 0;    @%p0 bra MKW_WO_N;
    add.u32 %u0, %wid, 1; shl.b32 %u0, %u0, 3; add.u32 %u0, %u0, %ping;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sSSBase, %off;
    ld.shared.v2.f32 {%v0, %v1}, [%addr];
    add.f32 %acc0, %acc0, %v0; add.f32 %acc1, %acc1, %v1;
    setp.ne.u64 %p1, %pbias, 0;
    @%p1 mul.wide.u32 %off, %row0, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.v2.f32 {%v0, %v1}, [%addr];
    @%p1 add.f32 %acc0, %acc0, %v0; @%p1 add.f32 %acc1, %acc1, %v1;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdX, %off;
    ld.global.v2.f32 {%v0, %v1}, [%addr];
    add.f32 %acc0, %acc0, %v0; add.f32 %acc1, %acc1, %v1;
    st.global.v2.f32 [%addr], {%acc0, %acc1};
MKW_WO_N:
    xor.b32 %ping, %ping, 64;
    shl.b32 %u0, %nPairs, 1; add.u32 %row0, %row0, %u0; bra MKW_WO_L;
MKW_WO_D:
`)
	emitGridBarrier(b, "MKW_BAR4")

	// ---------- PHASE 5: Local SMEM RMSNorm+Q8_1(dX) + 32-lane Fused W4G128 Gate(W1)+Up(W3)+SwiGLU -> dHB ----------
	b.WriteString("    ld.global.u64 %pNorm, [%ldBase + 120];\n")
	emitCTARMSNormQuantQ8ToSMEM(b, "%pdX", "%pNorm", "%dim", "MKW_RN2", true)
	b.WriteString(`
    ld.global.u64 %pw1, [%ldBase + 128];
    ld.global.u64 %ps1, [%ldBase + 136];
    ld.global.u64 %pw3, [%ldBase + 144];
    ld.global.u64 %ps3, [%ldBase + 152];
    mov.u32 %row0, %gw;
MKW_GU_L:
    setp.ge.u32 %p0, %row0, %hidden; @%p0 bra MKW_GU_D;
`)
	emitW4G128GateUpSMEM(b, "%pw1", "%ps1", "%pw3", "%ps3", "%row0", "%dim", "%accG", "%accU", "MKW_GUD", targetSM)
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MKW_GU_N;
    mul.f32 %e, %accG, 0fBFB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %accG, %accG, %sig; mul.f32 %accG, %accG, %accU;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdHB, %off; st.global.f32 [%addr], %accG;
MKW_GU_N:
    add.u32 %row0, %row0, %nWarps; bra MKW_GU_L;
MKW_GU_D:
`)
	emitGridBarrier(b, "MKW_BAR5")

	// ---------- PHASE 6: Local SMEM Had32+QuantQ8_1(dHB) + Ping-Pong 1-Barrier NR2-Split2 W4G128 W2 + Residual(dX) ----------
	emitCTAQuantQ8Had32ToSMEM(b, "%pdHB", "%hidden", "MKW_Q2")
	b.WriteString(`
    ld.global.u64 %pw, [%ldBase + 160];
    ld.global.u64 %ps, [%ldBase + 168];
    shl.b32 %row0, %pairId, 1;
    mov.u32 %ping, 0;
MKW_W2_L:
    shl.b32 %u1, %cta, 3; shl.b32 %u0, %pairId, 1; sub.u32 %u0, %row0, %u0; add.u32 %u0, %u0, %u1;
    setp.ge.u32 %p0, %u0, %dim; @%p0 bra MKW_W2_D;
    setp.lt.u32 %p5, %row0, %dim;
    mov.f32 %acc0, 0f00000000; mov.f32 %acc1, 0f00000000;
    @!%p5 bra MKW_W2_MERGE;
`)
	emitW4G128DotNR2Split2SMEM(b, "%pw", "%ps", "%row0", "%hidden", "%splitId", "%acc0", "%acc1", "MKW_W2D", targetSM)
	b.WriteString(`
MKW_W2_MERGE:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 shl.b32 %u0, %wid, 3; @%p0 add.u32 %u0, %u0, %ping;
    @%p0 cvt.u64.u32 %off, %u0; @%p0 add.u64 %addr, %sSSBase, %off;
    @%p0 st.shared.v2.f32 [%addr], {%acc0, %acc1};
    bar.sync 0;
    @!%p5 bra MKW_W2_N;
    setp.ne.u32 %p0, %splitId, 0; @%p0 bra MKW_W2_N;
    setp.ne.u32 %p0, %lane, 0;    @%p0 bra MKW_W2_N;
    add.u32 %u0, %wid, 1; shl.b32 %u0, %u0, 3; add.u32 %u0, %u0, %ping;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %sSSBase, %off;
    ld.shared.v2.f32 {%v0, %v1}, [%addr];
    add.f32 %acc0, %acc0, %v0; add.f32 %acc1, %acc1, %v1;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdX, %off;
    ld.global.v2.f32 {%v0, %v1}, [%addr];
    add.f32 %acc0, %acc0, %v0; add.f32 %acc1, %acc1, %v1;
    st.global.v2.f32 [%addr], {%acc0, %acc1};
MKW_W2_N:
    xor.b32 %ping, %ping, 64;
    shl.b32 %u0, %nPairs, 1; add.u32 %row0, %row0, %u0; bra MKW_W2_L;
MKW_W2_D:
`)
	emitGridBarrier(b, "MKW_BAR6")
	b.WriteString(`
MKW_NEXT_L:
    add.u32 %layer, %layer, 1;
    bra MKW_LAYER;

MKW_RET:
    ret;
}
`)
}
