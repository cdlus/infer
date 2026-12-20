package ptx

import (
	"fmt"
	"strings"
)

func mkLdPrefix(targetSM int) string {
	if targetSM >= 80 {
		return "ld.global.nc.L2::256B"
	}
	return "ld.global.nc"
}

// emitQ4KDotSMEM computes a single-row Q4_K x SMEM-Q8_1 dot product across a warp (32 lanes),
// storing the warp-reduced FP32 result in accReg (valid in lane 0).
// Hoists all 3 x 128-bit v4 global loads (48B/lane = 1,536B/warp in flight!) with L2::256B prefetch on sm_80+.
func emitQ4KDotSMEM(b *strings.Builder, pwReg, rowReg, kReg, accReg, lbl string, targetSM int) {
	ld := mkLdPrefix(targetSM)
	fmt.Fprintf(b, `    shr.u32 %%nSB, %s, 8; shr.u32 %%nChunks, %s, 6;
    mul.wide.u32 %%off, %s, %%nSB; mul.lo.u64 %%off, %%off, 144; add.u64 %%wrow0, %s, %%off;
    mov.f32 %s, 0f00000000;
    mov.u32 %%idx, %%lane;
%s_L:
    setp.ge.u32 %%p0, %%idx, %%nChunks; @%%p0 bra %s_D;
    shr.u32 %%sb, %%idx, 2; and.b32 %%c, %%idx, 3;
    mul.wide.u32 %%off, %%sb, 144; add.u64 %%wp, %%wrow0, %%off;
    mul.wide.u32 %%off, %%idx, 96; add.u64 %%xp0, %%sQ8Base, %%off; add.u64 %%xp1, %%xp0, 48;
    shl.b32 %%u0, %%c, 5; add.u32 %%u0, %%u0, 16; cvt.u64.u32 %%off, %%u0; add.u64 %%qsp, %%wp, %%off;

    // Issue ALL 48B of superblock data (16B header + 32B nibbles) in 3 x 128-bit v4 loads upfront!
    %s.v4.u32 {%%u0, %%scW0, %%scW1, %%scW2}, [%%wp];
    %s.v4.s32 {%%w0, %%w1, %%w2, %%w3}, [%%qsp];
    %s.v4.s32 {%%v0w, %%v1w, %%v2w, %%v3w}, [%%qsp + 16];
    mov.b32 {%%hd0, %%hd1}, %%u0;

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 16];
    and.b32 %%lo, %%w0, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x0, %%dp0;
    and.b32 %%lo, %%w1, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x1, %%dp0;
    and.b32 %%lo, %%w2, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x2, %%dp0;
    and.b32 %%lo, %%w3, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x3, %%dp0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 16];
    shr.b32 %%hi, %%w0, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x0, %%dp1;
    shr.b32 %%hi, %%w1, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x1, %%dp1;
    shr.b32 %%hi, %%w2, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x2, %%dp1;
    shr.b32 %%hi, %%w3, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 32];
    and.b32 %%lo, %%v0w, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x0, %%dp0;
    and.b32 %%lo, %%v1w, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x1, %%dp0;
    and.b32 %%lo, %%v2w, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x2, %%dp0;
    and.b32 %%lo, %%v3w, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x3, %%dp0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 32];
    shr.b32 %%hi, %%v0w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x0, %%dp1;
    shr.b32 %%hi, %%v1w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x1, %%dp1;
    shr.b32 %%hi, %%v2w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x2, %%dp1;
    shr.b32 %%hi, %%v3w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v2.f32 {%%dx0, %%xs0}, [%%xp0];
    ld.shared.v2.f32 {%%dx1, %%xs1}, [%%xp1];
    cvt.f32.f16 %%dw0, %%hd0; cvt.f32.f16 %%dw1, %%hd1;
`, kReg, kReg, rowReg, pwReg, accReg, lbl, lbl, ld, ld, ld)
	emitQ4KScaleDecodeFromRegs(b, "%c", "%s0", "%m0", "%s1", "%m1", lbl+"_SC")
	fmt.Fprintf(b, `    cvt.rn.f32.u32 %%fs0, %%s0; cvt.rn.f32.u32 %%fm0, %%m0;
    cvt.rn.f32.u32 %%fs1, %%s1; cvt.rn.f32.u32 %%fm1, %%m1;
    cvt.rn.f32.s32 %%f0, %%dp0; cvt.rn.f32.s32 %%f1, %%dp1;
    mul.f32 %%tmp, %%fs0, %%dx0; mul.f32 %%subSum, %%tmp, %%f0;
    mul.f32 %%tmp, %%fs1, %%dx1; fma.rn.f32 %%subSum, %%tmp, %%f1, %%subSum;
    mul.f32 %%minSum, %%fm0, %%xs0; fma.rn.f32 %%minSum, %%fm1, %%xs1, %%minSum;
    fma.rn.f32 %s, %%dw0, %%subSum, %s;
    neg.f32 %%dw1, %%dw1;
    fma.rn.f32 %s, %%dw1, %%minSum, %s;
    add.u32 %%idx, %%idx, 32; bra %s_L;
%s_D:
`, accReg, accReg, accReg, accReg, lbl, lbl)
	warpReduceSumF32(b, accReg, "%tmp")
}

// emitQ4KGateUpSMEM fuses W1 (gate) + W3 (up) in ONE loop over SMEM-Q8_1!
// Issues W1 and W3 global loads back-to-back (4x DRAM MLP) with L2::256B prefetch on sm_80+.
func emitQ4KGateUpSMEM(b *strings.Builder, pw1Reg, pw3Reg, rowReg, kReg, accGReg, accUReg, lbl string, targetSM int) {
	ld := mkLdPrefix(targetSM)
	fmt.Fprintf(b, `    shr.u32 %%nSB, %s, 8; shr.u32 %%nChunks, %s, 6;
    mul.wide.u32 %%off, %s, %%nSB; mul.lo.u64 %%off, %%off, 144;
    add.u64 %%wrow0, %s, %%off; add.u64 %%wrow1, %s, %%off;
    mov.f32 %s, 0f00000000; mov.f32 %s, 0f00000000;
    mov.u32 %%idx, %%lane;
%s_L:
    setp.ge.u32 %%p0, %%idx, %%nChunks; @%%p0 bra %s_D;
    shr.u32 %%sb, %%idx, 2; and.b32 %%c, %%idx, 3;
    mul.wide.u32 %%off, %%sb, 144;
    add.u64 %%wp, %%wrow0, %%off; add.u64 %%wp1, %%wrow1, %%off;
    mul.wide.u32 %%off, %%idx, 96; add.u64 %%xp0, %%sQ8Base, %%off; add.u64 %%xp1, %%xp0, 48;
    shl.b32 %%u0, %%c, 5; add.u32 %%u0, %%u0, 16; cvt.u64.u32 %%off, %%u0;
    add.u64 %%qsp, %%wp, %%off; add.u64 %%qsp1, %%wp1, %%off;

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0; mov.s32 %%dpG, 0; mov.s32 %%dpU, 0;
    // Half 0 + BOTH 16B headers hoisted upfront (4x DRAM MLP, zero post-dp4a header stalls!)
    %s.v4.u32 {%%u0, %%scW0, %%scW1, %%scW2}, [%%wp];
    %s.v4.s32 {%%qh0, %%qh1, %%qh2, %%qh3}, [%%wp1];
    %s.v4.s32 {%%w0, %%w1, %%w2, %%w3}, [%%qsp];
    %s.v4.s32 {%%v0w, %%v1w, %%v2w, %%v3w}, [%%qsp1];
    mov.b32 {%%hd0, %%hd1}, %%u0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 16];
    and.b32 %%lo, %%w0, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x0, %%dp0;
    and.b32 %%lo, %%w1, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x1, %%dp0;
    and.b32 %%lo, %%w2, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x2, %%dp0;
    and.b32 %%lo, %%w3, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x3, %%dp0;
    and.b32 %%lo, %%v0w, 0x0f0f0f0f; dp4a.s32.s32 %%dpG, %%lo, %%x0, %%dpG;
    and.b32 %%lo, %%v1w, 0x0f0f0f0f; dp4a.s32.s32 %%dpG, %%lo, %%x1, %%dpG;
    and.b32 %%lo, %%v2w, 0x0f0f0f0f; dp4a.s32.s32 %%dpG, %%lo, %%x2, %%dpG;
    and.b32 %%lo, %%v3w, 0x0f0f0f0f; dp4a.s32.s32 %%dpG, %%lo, %%x3, %%dpG;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 16];
    shr.b32 %%hi, %%w0, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x0, %%dp1;
    shr.b32 %%hi, %%w1, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x1, %%dp1;
    shr.b32 %%hi, %%w2, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x2, %%dp1;
    shr.b32 %%hi, %%w3, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x3, %%dp1;
    shr.b32 %%hi, %%v0w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dpU, %%hi, %%x0, %%dpU;
    shr.b32 %%hi, %%v1w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dpU, %%hi, %%x1, %%dpU;
    shr.b32 %%hi, %%v2w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dpU, %%hi, %%x2, %%dpU;
    shr.b32 %%hi, %%v3w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dpU, %%hi, %%x3, %%dpU;

    // Half 1: issue BOTH W1 and W3 16B loads simultaneously + 128-bit SMEM v4 loads!
    %s.v4.s32 {%%w0, %%w1, %%w2, %%w3}, [%%qsp + 16];
    %s.v4.s32 {%%v0w, %%v1w, %%v2w, %%v3w}, [%%qsp1 + 16];
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 32];
    and.b32 %%lo, %%w0, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x0, %%dp0;
    and.b32 %%lo, %%w1, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x1, %%dp0;
    and.b32 %%lo, %%w2, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x2, %%dp0;
    and.b32 %%lo, %%w3, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x3, %%dp0;
    and.b32 %%lo, %%v0w, 0x0f0f0f0f; dp4a.s32.s32 %%dpG, %%lo, %%x0, %%dpG;
    and.b32 %%lo, %%v1w, 0x0f0f0f0f; dp4a.s32.s32 %%dpG, %%lo, %%x1, %%dpG;
    and.b32 %%lo, %%v2w, 0x0f0f0f0f; dp4a.s32.s32 %%dpG, %%lo, %%x2, %%dpG;
    and.b32 %%lo, %%v3w, 0x0f0f0f0f; dp4a.s32.s32 %%dpG, %%lo, %%x3, %%dpG;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 32];
    shr.b32 %%hi, %%w0, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x0, %%dp1;
    shr.b32 %%hi, %%w1, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x1, %%dp1;
    shr.b32 %%hi, %%w2, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x2, %%dp1;
    shr.b32 %%hi, %%w3, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x3, %%dp1;
    shr.b32 %%hi, %%v0w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dpU, %%hi, %%x0, %%dpU;
    shr.b32 %%hi, %%v1w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dpU, %%hi, %%x1, %%dpU;
    shr.b32 %%hi, %%v2w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dpU, %%hi, %%x2, %%dpU;
    shr.b32 %%hi, %%v3w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dpU, %%hi, %%x3, %%dpU;

    ld.shared.v2.f32 {%%dx0, %%xs0}, [%%xp0];
    ld.shared.v2.f32 {%%dx1, %%xs1}, [%%xp1];

    // Accumulate W1 (Gate) from pre-hoisted header!
    cvt.f32.f16 %%dw0, %%hd0; cvt.f32.f16 %%dw1, %%hd1;
`, kReg, kReg, rowReg, pw1Reg, pw3Reg, accGReg, accUReg, lbl, lbl, ld, ld, ld, ld, ld, ld)
	emitQ4KScaleDecodeFromRegs(b, "%c", "%s0", "%m0", "%s1", "%m1", lbl+"_SCG")
	fmt.Fprintf(b, `    cvt.rn.f32.u32 %%fs0, %%s0; cvt.rn.f32.u32 %%fm0, %%m0;
    cvt.rn.f32.u32 %%fs1, %%s1; cvt.rn.f32.u32 %%fm1, %%m1;
    cvt.rn.f32.s32 %%f0, %%dp0; cvt.rn.f32.s32 %%f1, %%dp1;
    mul.f32 %%tmp, %%fs0, %%dx0; mul.f32 %%subSum, %%tmp, %%f0;
    mul.f32 %%tmp, %%fs1, %%dx1; fma.rn.f32 %%subSum, %%tmp, %%f1, %%subSum;
    mul.f32 %%minSum, %%fm0, %%xs0; fma.rn.f32 %%minSum, %%fm1, %%xs1, %%minSum;
    fma.rn.f32 %s, %%dw0, %%subSum, %s;
    neg.f32 %%dw1, %%dw1;
    fma.rn.f32 %s, %%dw1, %%minSum, %s;

    // Accumulate W3 (Up) from pre-hoisted header in qh0..3 (zero DRAM stall)!
    mov.b32 %%u0, %%qh0; mov.b32 %%scW0, %%qh1; mov.b32 %%scW1, %%qh2; mov.b32 %%scW2, %%qh3;
    mov.b32 {%%hd0, %%hd1}, %%u0;
    cvt.f32.f16 %%dw0, %%hd0; cvt.f32.f16 %%dw1, %%hd1;
`, accGReg, accGReg, accGReg, accGReg)
	emitQ4KScaleDecodeFromRegs(b, "%c", "%s0", "%m0", "%s1", "%m1", lbl+"_SCU")
	fmt.Fprintf(b, `    cvt.rn.f32.u32 %%fs0, %%s0; cvt.rn.f32.u32 %%fm0, %%m0;
    cvt.rn.f32.u32 %%fs1, %%s1; cvt.rn.f32.u32 %%fm1, %%m1;
    cvt.rn.f32.s32 %%f0, %%dpG; cvt.rn.f32.s32 %%f1, %%dpU;
    mul.f32 %%tmp, %%fs0, %%dx0; mul.f32 %%subSum, %%tmp, %%f0;
    mul.f32 %%tmp, %%fs1, %%dx1; fma.rn.f32 %%subSum, %%tmp, %%f1, %%subSum;
    mul.f32 %%minSum, %%fm0, %%xs0; fma.rn.f32 %%minSum, %%fm1, %%xs1, %%minSum;
    fma.rn.f32 %s, %%dw0, %%subSum, %s;
    neg.f32 %%dw1, %%dw1;
    fma.rn.f32 %s, %%dw1, %%minSum, %s;
    add.u32 %%idx, %%idx, 32; bra %s_L;
%s_D:
`, accUReg, accUReg, accUReg, accUReg, lbl, lbl)
	warpReduceSumF32(b, accGReg, "%tmp")
	warpReduceSumF32(b, accUReg, "%tmp")
}

// emitQ4KDotSMEMSplit2 computes ONE half of a Q4_K x SMEM-Q8_1 dot product (stride 64 chunks,
// initial idx = lane + splitIdx*32) for 2-warp-per-row cooperative Split-K on Wo & W2!
func emitQ4KDotSMEMSplit2(b *strings.Builder, pwReg, rowReg, kReg, splitReg, accReg, lbl string, targetSM int) {
	ld := mkLdPrefix(targetSM)
	fmt.Fprintf(b, `    shr.u32 %%nSB, %s, 8; shr.u32 %%nChunks, %s, 6;
    mul.wide.u32 %%off, %s, %%nSB; mul.lo.u64 %%off, %%off, 144; add.u64 %%wrow0, %s, %%off;
    mov.f32 %s, 0f00000000;
    shl.b32 %%u0, %s, 5; add.u32 %%idx, %%lane, %%u0;
%s_L:
    setp.ge.u32 %%p0, %%idx, %%nChunks; @%%p0 bra %s_D;
    shr.u32 %%sb, %%idx, 2; and.b32 %%c, %%idx, 3;
    mul.wide.u32 %%off, %%sb, 144; add.u64 %%wp, %%wrow0, %%off;
    mul.wide.u32 %%off, %%idx, 96; add.u64 %%xp0, %%sQ8Base, %%off; add.u64 %%xp1, %%xp0, 48;
    shl.b32 %%u0, %%c, 5; add.u32 %%u0, %%u0, 16; cvt.u64.u32 %%off, %%u0; add.u64 %%qsp, %%wp, %%off;

    %s.v4.u32 {%%u0, %%scW0, %%scW1, %%scW2}, [%%wp];
    %s.v4.s32 {%%w0, %%w1, %%w2, %%w3}, [%%qsp];
    %s.v4.s32 {%%v0w, %%v1w, %%v2w, %%v3w}, [%%qsp + 16];
    mov.b32 {%%hd0, %%hd1}, %%u0;

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 16];
    and.b32 %%lo, %%w0, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x0, %%dp0;
    and.b32 %%lo, %%w1, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x1, %%dp0;
    and.b32 %%lo, %%w2, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x2, %%dp0;
    and.b32 %%lo, %%w3, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x3, %%dp0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 16];
    shr.b32 %%hi, %%w0, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x0, %%dp1;
    shr.b32 %%hi, %%w1, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x1, %%dp1;
    shr.b32 %%hi, %%w2, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x2, %%dp1;
    shr.b32 %%hi, %%w3, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp0 + 32];
    and.b32 %%lo, %%v0w, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x0, %%dp0;
    and.b32 %%lo, %%v1w, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x1, %%dp0;
    and.b32 %%lo, %%v2w, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x2, %%dp0;
    and.b32 %%lo, %%v3w, 0x0f0f0f0f; dp4a.s32.s32 %%dp0, %%lo, %%x3, %%dp0;
    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 32];
    shr.b32 %%hi, %%v0w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x0, %%dp1;
    shr.b32 %%hi, %%v1w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x1, %%dp1;
    shr.b32 %%hi, %%v2w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x2, %%dp1;
    shr.b32 %%hi, %%v3w, 4; and.b32 %%hi, %%hi, 0x0f0f0f0f; dp4a.s32.s32 %%dp1, %%hi, %%x3, %%dp1;

    ld.shared.v2.f32 {%%dx0, %%xs0}, [%%xp0];
    ld.shared.v2.f32 {%%dx1, %%xs1}, [%%xp1];
    cvt.f32.f16 %%dw0, %%hd0; cvt.f32.f16 %%dw1, %%hd1;
`, kReg, kReg, rowReg, pwReg, accReg, splitReg, lbl, lbl, ld, ld, ld)
	emitQ4KScaleDecodeFromRegs(b, "%c", "%s0", "%m0", "%s1", "%m1", lbl+"_SC")
	fmt.Fprintf(b, `    cvt.rn.f32.u32 %%fs0, %%s0; cvt.rn.f32.u32 %%fm0, %%m0;
    cvt.rn.f32.u32 %%fs1, %%s1; cvt.rn.f32.u32 %%fm1, %%m1;
    cvt.rn.f32.s32 %%f0, %%dp0; cvt.rn.f32.s32 %%f1, %%dp1;
    mul.f32 %%tmp, %%fs0, %%dx0; mul.f32 %%subSum, %%tmp, %%f0;
    mul.f32 %%tmp, %%fs1, %%dx1; fma.rn.f32 %%subSum, %%tmp, %%f1, %%subSum;
    mul.f32 %%minSum, %%fm0, %%xs0; fma.rn.f32 %%minSum, %%fm1, %%xs1, %%minSum;
    fma.rn.f32 %s, %%dw0, %%subSum, %s;
    neg.f32 %%dw1, %%dw1;
    fma.rn.f32 %s, %%dw1, %%minSum, %s;
    add.u32 %%idx, %%idx, 64; bra %s_L;
%s_D:
`, accReg, accReg, accReg, accReg, lbl, lbl)
	warpReduceSumF32(b, accReg, "%tmp")
}

// emitQ6KADotSMEMSplit2 computes ONE half of a Q6_KA x SMEM-Q8_1 dot product (stride 64 segments)
// for 2-warp-per-row cooperative Split-K on W2!
func emitQ6KADotSMEMSplit2(b *strings.Builder, pwReg, rowReg, kReg, splitReg, accReg, lbl string, targetSM int) {
	ld := mkLdPrefix(targetSM)
	fmt.Fprintf(b, `    shr.u32 %%nSB, %s, 8; shr.u32 %%nChunks, %s, 6;
    mul.wide.u32 %%off, %s, %%nSB; mul.lo.u64 %%off, %%off, 224; add.u64 %%wrow0, %s, %%off;
    mov.f32 %s, 0f00000000;
    shl.b32 %%u0, %s, 5; add.u32 %%idx, %%lane, %%u0;
%s_L:
    setp.ge.u32 %%p0, %%idx, %%nChunks; @%%p0 bra %s_D;
    shr.u32 %%sb, %%idx, 2;
    shr.u32 %%u0, %%idx, 1; and.b32 %%half, %%u0, 1;
    and.b32 %%seg, %%idx, 1;
    mul.wide.u32 %%off, %%sb, 224; add.u64 %%wp, %%wrow0, %%off;
    mul.wide.u32 %%off, %%sb, 384; add.u64 %%xp0, %%sQ8Base, %%off;
    mul.wide.u32 %%off, %%half, 192; add.u64 %%xp0, %%xp0, %%off;

    shl.b32 %%u0, %%seg, 4;
    mul.wide.u32 %%off, %%half, 64; add.u64 %%qlp, %%wp, %%off; cvt.u64.u32 %%off, %%u0; add.u64 %%qlp, %%qlp, %%off;
    mul.wide.u32 %%off, %%half, 32; add.u64 %%qhp, %%wp, 128; add.u64 %%qhp, %%qhp, %%off; cvt.u64.u32 %%off, %%u0; add.u64 %%qhp, %%qhp, %%off;
    mul.wide.u32 %%off, %%half, 8;  add.u64 %%scp, %%wp, 192; add.u64 %%scp, %%scp, %%off;
    cvt.u64.u32 %%off, %%u0; add.u64 %%xp1, %%xp0, 16; add.u64 %%xp1, %%xp1, %%off;

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0; mov.s32 %%dpG, 0; mov.s32 %%dpU, 0;
    // 16B-aligned Q6_KA (224B) + 48B s_Q8: 3x v4.s32 global loads, 4x v4.s32 SMEM loads, unsigned dp4a.u32.s32 (0 add+xor!)
    %s.v4.s32 {%%w0, %%w1, %%w2, %%w3}, [%%qlp];
    %s.v4.s32 {%%v0w, %%v1w, %%v2w, %%v3w}, [%%qlp + 32];
    %s.v4.s32 {%%qh0, %%qh1, %%qh2, %%qh3}, [%%qhp];
    %s.v2.u32 {%%scW0, %%scW1}, [%%scp];
    %s.b16 %%hd0, [%%wp + 208];

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1];
    and.b32 %%lo, %%w0, 0x0f0f0f0f; and.b32 %%hi, %%qh0, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp0, %%lo, %%x0, %%dp0;
    and.b32 %%lo, %%w1, 0x0f0f0f0f; and.b32 %%hi, %%qh1, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp0, %%lo, %%x1, %%dp0;
    and.b32 %%lo, %%w2, 0x0f0f0f0f; and.b32 %%hi, %%qh2, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp0, %%lo, %%x2, %%dp0;
    and.b32 %%lo, %%w3, 0x0f0f0f0f; and.b32 %%hi, %%qh3, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp0, %%lo, %%x3, %%dp0;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 48];
    and.b32 %%lo, %%v0w, 0x0f0f0f0f; shr.b32 %%hi, %%qh0, 2; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp1, %%lo, %%x0, %%dp1;
    and.b32 %%lo, %%v1w, 0x0f0f0f0f; shr.b32 %%hi, %%qh1, 2; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp1, %%lo, %%x1, %%dp1;
    and.b32 %%lo, %%v2w, 0x0f0f0f0f; shr.b32 %%hi, %%qh2, 2; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp1, %%lo, %%x2, %%dp1;
    and.b32 %%lo, %%v3w, 0x0f0f0f0f; shr.b32 %%hi, %%qh3, 2; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp1, %%lo, %%x3, %%dp1;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 96];
    shr.b32 %%lo, %%w0, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh0, 4; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpG, %%lo, %%x0, %%dpG;
    shr.b32 %%lo, %%w1, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh1, 4; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpG, %%lo, %%x1, %%dpG;
    shr.b32 %%lo, %%w2, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh2, 4; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpG, %%lo, %%x2, %%dpG;
    shr.b32 %%lo, %%w3, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh3, 4; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpG, %%lo, %%x3, %%dpG;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 144];
    shr.b32 %%lo, %%v0w, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh0, 6; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpU, %%lo, %%x0, %%dpU;
    shr.b32 %%lo, %%v1w, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh1, 6; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpU, %%lo, %%x1, %%dpU;
    shr.b32 %%lo, %%v2w, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh2, 6; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpU, %%lo, %%x2, %%dpU;
    shr.b32 %%lo, %%v3w, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh3, 6; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpU, %%lo, %%x3, %%dpU;

    // Extract 4 signed s8 scales from 1x v2.u32 load + apply deferred -32.0 * xs16 bias!
    mov.b32 %%lo, %%scW0; mov.b32 %%hi, %%scW1;
    shl.b32 %%u0, %%seg, 3; add.u32 %%u1, %%u0, 16;
    bfe.s32 %%qsum, %%lo, %%u0, 8; cvt.rn.f32.s32 %%fs0, %%qsum;
    bfe.s32 %%qsum, %%lo, %%u1, 8; cvt.rn.f32.s32 %%fm0, %%qsum;
    bfe.s32 %%qsum, %%hi, %%u0, 8; cvt.rn.f32.s32 %%fs1, %%qsum;
    bfe.s32 %%qsum, %%hi, %%u1, 8; cvt.rn.f32.s32 %%fm1, %%qsum;
    cvt.f32.f16 %%dw0, %%hd0;
    shl.b32 %%u0, %%seg, 2; add.u32 %%u0, %%u0, 8; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%xp0, %%off;
    mov.f32 %%subSum, 0f00000000;
    ld.shared.f32 %%dx0, [%%xp0];      ld.shared.f32 %%xs0, [%%addr];      cvt.rn.f32.s32 %%f0, %%dp0; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC2000000, %%xs0, %%f0; fma.rn.f32 %%subSum, %%fs0, %%f0, %%subSum;
    ld.shared.f32 %%dx0, [%%xp0 + 48]; ld.shared.f32 %%xs0, [%%addr + 48]; cvt.rn.f32.s32 %%f0, %%dp1; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC2000000, %%xs0, %%f0; fma.rn.f32 %%subSum, %%fm0, %%f0, %%subSum;
    ld.shared.f32 %%dx0, [%%xp0 + 96]; ld.shared.f32 %%xs0, [%%addr + 96]; cvt.rn.f32.s32 %%f0, %%dpG; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC2000000, %%xs0, %%f0; fma.rn.f32 %%subSum, %%fs1, %%f0, %%subSum;
    ld.shared.f32 %%dx0, [%%xp0 + 144]; ld.shared.f32 %%xs0, [%%addr + 144]; cvt.rn.f32.s32 %%f0, %%dpU; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC2000000, %%xs0, %%f0; fma.rn.f32 %%subSum, %%fm1, %%f0, %%subSum;
    fma.rn.f32 %s, %%dw0, %%subSum, %s;
    add.u32 %%idx, %%idx, 64; bra %s_L;
%s_D:
`, kReg, kReg, rowReg, pwReg, accReg, splitReg, lbl, lbl, ld, ld, ld, ld, ld, accReg, accReg, lbl, lbl)
	warpReduceSumF32(b, accReg, "%tmp")
}

// emitQ6KADotSMEM computes a single-row Q6_KA x SMEM-Q8_1 dot product across a warp (32 lanes),
// storing the warp-reduced FP32 result in accReg (valid in lane 0).
func emitQ6KADotSMEM(b *strings.Builder, pwReg, rowReg, kReg, accReg, lbl string, targetSM int) {
	ld := mkLdPrefix(targetSM)
	fmt.Fprintf(b, `    shr.u32 %%nSB, %s, 8; shr.u32 %%nChunks, %s, 6;
    mul.wide.u32 %%off, %s, %%nSB; mul.lo.u64 %%off, %%off, 224; add.u64 %%wrow0, %s, %%off;
    mov.f32 %s, 0f00000000;
    mov.u32 %%idx, %%lane;
%s_L:
    setp.ge.u32 %%p0, %%idx, %%nChunks; @%%p0 bra %s_D;
    shr.u32 %%sb, %%idx, 2;
    shr.u32 %%u0, %%idx, 1; and.b32 %%half, %%u0, 1;
    and.b32 %%seg, %%idx, 1;
    mul.wide.u32 %%off, %%sb, 224; add.u64 %%wp, %%wrow0, %%off;
    mul.wide.u32 %%off, %%sb, 384; add.u64 %%xp0, %%sQ8Base, %%off;
    mul.wide.u32 %%off, %%half, 192; add.u64 %%xp0, %%xp0, %%off;

    shl.b32 %%u0, %%seg, 4;
    mul.wide.u32 %%off, %%half, 64; add.u64 %%qlp, %%wp, %%off; cvt.u64.u32 %%off, %%u0; add.u64 %%qlp, %%qlp, %%off;
    mul.wide.u32 %%off, %%half, 32; add.u64 %%qhp, %%wp, 128; add.u64 %%qhp, %%qhp, %%off; cvt.u64.u32 %%off, %%u0; add.u64 %%qhp, %%qhp, %%off;
    mul.wide.u32 %%off, %%half, 8;  add.u64 %%scp, %%wp, 192; add.u64 %%scp, %%scp, %%off;
    cvt.u64.u32 %%off, %%u0; add.u64 %%xp1, %%xp0, 16; add.u64 %%xp1, %%xp1, %%off;

    mov.s32 %%dp0, 0; mov.s32 %%dp1, 0; mov.s32 %%dpG, 0; mov.s32 %%dpU, 0;
    // 16B-aligned Q6_KA (224B) + 48B s_Q8: 3x v4.s32 global loads, 4x v4.s32 SMEM loads, unsigned dp4a.u32.s32 (0 add+xor!)
    %s.v4.s32 {%%w0, %%w1, %%w2, %%w3}, [%%qlp];
    %s.v4.s32 {%%v0w, %%v1w, %%v2w, %%v3w}, [%%qlp + 32];
    %s.v4.s32 {%%qh0, %%qh1, %%qh2, %%qh3}, [%%qhp];
    %s.v2.u32 {%%scW0, %%scW1}, [%%scp];
    %s.b16 %%hd0, [%%wp + 208];

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1];
    and.b32 %%lo, %%w0, 0x0f0f0f0f; and.b32 %%hi, %%qh0, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp0, %%lo, %%x0, %%dp0;
    and.b32 %%lo, %%w1, 0x0f0f0f0f; and.b32 %%hi, %%qh1, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp0, %%lo, %%x1, %%dp0;
    and.b32 %%lo, %%w2, 0x0f0f0f0f; and.b32 %%hi, %%qh2, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp0, %%lo, %%x2, %%dp0;
    and.b32 %%lo, %%w3, 0x0f0f0f0f; and.b32 %%hi, %%qh3, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp0, %%lo, %%x3, %%dp0;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 48];
    and.b32 %%lo, %%v0w, 0x0f0f0f0f; shr.b32 %%hi, %%qh0, 2; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp1, %%lo, %%x0, %%dp1;
    and.b32 %%lo, %%v1w, 0x0f0f0f0f; shr.b32 %%hi, %%qh1, 2; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp1, %%lo, %%x1, %%dp1;
    and.b32 %%lo, %%v2w, 0x0f0f0f0f; shr.b32 %%hi, %%qh2, 2; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp1, %%lo, %%x2, %%dp1;
    and.b32 %%lo, %%v3w, 0x0f0f0f0f; shr.b32 %%hi, %%qh3, 2; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dp1, %%lo, %%x3, %%dp1;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 96];
    shr.b32 %%lo, %%w0, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh0, 4; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpG, %%lo, %%x0, %%dpG;
    shr.b32 %%lo, %%w1, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh1, 4; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpG, %%lo, %%x1, %%dpG;
    shr.b32 %%lo, %%w2, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh2, 4; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpG, %%lo, %%x2, %%dpG;
    shr.b32 %%lo, %%w3, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh3, 4; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpG, %%lo, %%x3, %%dpG;

    ld.shared.v4.s32 {%%x0, %%x1, %%x2, %%x3}, [%%xp1 + 144];
    shr.b32 %%lo, %%v0w, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh0, 6; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpU, %%lo, %%x0, %%dpU;
    shr.b32 %%lo, %%v1w, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh1, 6; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpU, %%lo, %%x1, %%dpU;
    shr.b32 %%lo, %%v2w, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh2, 6; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpU, %%lo, %%x2, %%dpU;
    shr.b32 %%lo, %%v3w, 4; and.b32 %%lo, %%lo, 0x0f0f0f0f; shr.b32 %%hi, %%qh3, 6; and.b32 %%hi, %%hi, 0x03030303; shl.b32 %%hi, %%hi, 4; or.b32 %%lo, %%lo, %%hi; dp4a.u32.s32 %%dpU, %%lo, %%x3, %%dpU;

    // Extract 4 signed s8 scales from 1x v2.u32 load + apply deferred -32.0 * xs16 bias!
    mov.b32 %%lo, %%scW0; mov.b32 %%hi, %%scW1;
    shl.b32 %%u0, %%seg, 3; add.u32 %%u1, %%u0, 16;
    bfe.s32 %%qsum, %%lo, %%u0, 8; cvt.rn.f32.s32 %%fs0, %%qsum;
    bfe.s32 %%qsum, %%lo, %%u1, 8; cvt.rn.f32.s32 %%fm0, %%qsum;
    bfe.s32 %%qsum, %%hi, %%u0, 8; cvt.rn.f32.s32 %%fs1, %%qsum;
    bfe.s32 %%qsum, %%hi, %%u1, 8; cvt.rn.f32.s32 %%fm1, %%qsum;
    cvt.f32.f16 %%dw0, %%hd0;
    shl.b32 %%u0, %%seg, 2; add.u32 %%u0, %%u0, 8; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%xp0, %%off;
    mov.f32 %%subSum, 0f00000000;
    ld.shared.f32 %%dx0, [%%xp0];      ld.shared.f32 %%xs0, [%%addr];      cvt.rn.f32.s32 %%f0, %%dp0; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC2000000, %%xs0, %%f0; fma.rn.f32 %%subSum, %%fs0, %%f0, %%subSum;
    ld.shared.f32 %%dx0, [%%xp0 + 48]; ld.shared.f32 %%xs0, [%%addr + 48]; cvt.rn.f32.s32 %%f0, %%dp1; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC2000000, %%xs0, %%f0; fma.rn.f32 %%subSum, %%fm0, %%f0, %%subSum;
    ld.shared.f32 %%dx0, [%%xp0 + 96]; ld.shared.f32 %%xs0, [%%addr + 96]; cvt.rn.f32.s32 %%f0, %%dpG; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC2000000, %%xs0, %%f0; fma.rn.f32 %%subSum, %%fs1, %%f0, %%subSum;
    ld.shared.f32 %%dx0, [%%xp0 + 144]; ld.shared.f32 %%xs0, [%%addr + 144]; cvt.rn.f32.s32 %%f0, %%dpU; mul.f32 %%f0, %%f0, %%dx0; fma.rn.f32 %%f0, 0fC2000000, %%xs0, %%f0; fma.rn.f32 %%subSum, %%fm1, %%f0, %%subSum;
    fma.rn.f32 %s, %%dw0, %%subSum, %s;
    add.u32 %%idx, %%idx, 32; bra %s_L;
%s_D:
`, kReg, kReg, rowReg, pwReg, accReg, lbl, lbl, ld, ld, ld, ld, ld, accReg, accReg, lbl, lbl)
	warpReduceSumF32(b, accReg, "%tmp")
}

// megakernel_decode_q4_k: Mirage MPK-style Persistent Single-Kernel Decode for Q4_K / Q4_K_M models!
// Replaces all 36 layers (~504 discrete kernel launches) + outputNorm + Q6_KA lmHead + ArgMax
// with ONE persistent 2-CTA/SM cooperative launch (80 CTAs on T4, 116 CTAs on L4)!
// Supports mixed Q4_K / Q6_KA layers via LayerDesc.wMask (at +136: bit 2 = wv Q6_KA, bit 6 = w2 Q6_KA).
// Grid: (SMCount*2, 1, 1), Block: (32, 8, 1)
func emitMegakernelDecodeQ4_K(b *strings.Builder, targetSM int) {
	kvLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry megakernel_decode_q4_k(
    .param .u64 p_layers,    // [nLayers] LayerDesc (144B stride; +136 = u32 wMask)
    .param .u64 p_dX,
    .param .u64 p_dQ,
    .param .u64 p_dK,
    .param .u64 p_dV,
    .param .u64 p_dAttnOut,
    .param .u64 p_dHB,
    .param .u64 p_ropeCos,
    .param .u64 p_ropeSin,
    .param .u64 p_dCtrl,
    .param .u64 p_dBar,
    .param .u64 p_outNorm,
    .param .u64 p_lmHead,    // Q6_KA (0 if external)
    .param .u64 p_dLogits,
    .param .u64 p_dArgMax,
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
    .param .u32 p_vocab,
    .param .u32 p_withArgMax,
    .param .f32 p_eps,
    .param .f32 p_attnScale
)
.maxntid 256, 1, 1
.minnctapersm 2
{
    .shared .align 16 .b8 s_Q8[20480];
    .shared .align 16 .f32 s_ss[16];
    .shared .align 16 .u32 s_idx[16];

    .reg .pred %p<6>, %pScLo, %pWvQ6, %pW2Q6, %pIsKVW;
    .reg .b16 %hd0, %hd1, %hk, %hv;
    .reg .b32 %hq01, %hq23, %hk01, %hk23;
    .reg .u32 %tidx, %wid, %lane, %cta, %nCTAs, %gw, %nWarps, %barGen, %wMask;
    .reg .u32 %nLayers, %layer, %dim, %qDim, %kvDim, %hidden, %nHeads, %nKV, %hd, %rotDim, %maxSeq, %neox, %vocab, %withAM;
    .reg .u32 %pos, %seqLen, %slot, %nBlk, %blk, %nSB, %nChunks, %idx, %sb, %c, %half, %seg, %i, %gRow, %row0, %row1, %totQKV, %qkDim, %bestI, %oI;
    .reg .u32 %scW0, %scW1, %scW2, %sh, %b0, %b1, %b2, %s0, %m0, %s1, %m1;
    .reg .u32 %u0, %u1, %gqa, %kvh, %t, %halfR, %rIdx, %dIdx, %pairId, %splitId, %nPairs;
    .reg .s32 %qi, %qsum, %qtmp, %dp0, %dp1, %dpG, %dpU, %w0, %w1, %w2, %w3, %v0w, %v1w, %v2w, %v3w, %qh0, %qh1, %qh2, %qh3;
    .reg .s32 %x0, %x1, %x2, %x3, %lo, %hi;
    .reg .u64 %pLayers, %ldBase, %pdX, %pdQ, %pdK, %pdV, %pdAttn, %pdHB, %pCos, %pSin, %pCtrl, %pBar, %skipMask;
    .reg .u64 %pOutNorm, %pLMHead, %pdLogits, %pdArgMax, %sIdxBase;
    .reg .u64 %pNorm, %pw, %pw1, %pw3, %pbias, %pout, %pkc, %pvc, %pqNorm, %pkNorm;
    .reg .u64 %sQ8Base, %sSSBase, %sqAddr, %off, %addr, %wrow0, %wrow1, %wp, %wp1, %qsp, %qsp1, %qlp, %qhp, %scp, %xp0, %xp1, %cosP, %sinP;
    .reg .u64 %kvRowStride, %hOff, %kBase, %vBase;
    .reg .f32 %eps, %attnScale, %ss, %invRms, %v, %wv, %amax, %dx, %id, %dw0, %dw1, %dx0, %dx1, %xs0, %xs1;
    .reg .f32 %fs0, %fm0, %fs1, %fm1, %f0, %f1, %subSum, %minSum, %tmp, %bestV, %oV;
    .reg .f32 %acc0, %acc1, %accG, %accU, %cVal, %sVal, %v0, %v1, %e, %sig;
    .reg .f32 %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %k0, %k1, %k2, %k3, %m, %l, %mNew, %eOld, %eNew, %dot;

    ld.param.u64 %pLayers, [p_layers];
    ld.param.u64 %pdX, [p_dX]; ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pdK, [p_dK]; ld.param.u64 %pdV, [p_dV];
    ld.param.u64 %pdAttn, [p_dAttnOut]; ld.param.u64 %pdHB, [p_dHB];
    ld.param.u64 %pCos, [p_ropeCos]; ld.param.u64 %pSin, [p_ropeSin];
    ld.param.u64 %pCtrl, [p_dCtrl]; ld.param.u64 %pBar, [p_dBar];
    ld.param.u64 %pOutNorm, [p_outNorm]; ld.param.u64 %pLMHead, [p_lmHead];
    ld.param.u64 %pdLogits, [p_dLogits]; ld.param.u64 %pdArgMax, [p_dArgMax];
    ld.param.u32 %nLayers, [p_nLayers]; ld.param.u32 %dim, [p_dim]; ld.param.u32 %qDim, [p_qDim];
    ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %hidden, [p_hidden];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rotDim, [p_rotDim]; ld.param.u32 %maxSeq, [p_maxSeq];
    ld.param.u32 %neox, [p_neox]; ld.param.u32 %vocab, [p_vocab]; ld.param.u32 %withAM, [p_withArgMax];
    ld.param.f32 %eps, [p_eps]; ld.param.f32 %attnScale, [p_attnScale];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;
    mov.u32 %cta, %ctaid.x; mov.u32 %nCTAs, %nctaid.x;
    shl.b32 %u0, %cta, 3; add.u32 %gw, %u0, %wid;
    shl.b32 %nWarps, %nCTAs, 3;
    shr.u32 %pairId, %gw, 1;
    and.b32 %splitId, %wid, 1;
    shr.u32 %nPairs, %nWarps, 1;

    mov.u64 %sQ8Base, s_Q8;
    mov.u64 %sSSBase, s_ss;
    mov.u64 %sIdxBase, s_idx;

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

    mov.u32 %layer, 0;
MK4_LAYER:
    setp.ge.u32 %p0, %layer, %nLayers; @%p0 bra MK4_EXIT;
    shr.b64 %off, %skipMask, %layer; and.b64 %off, %off, 1;
    setp.ne.u64 %p0, %off, 0; @%p0 bra MK4_NEXT_L;
    mul.wide.u32 %off, %layer, 144; add.u64 %ldBase, %pLayers, %off;
    ld.global.u32 %wMask, [%ldBase + 136];
    and.b32 %u0, %wMask, 4;  setp.ne.u32 %pWvQ6, %u0, 0;
    and.b32 %u0, %wMask, 64; setp.ne.u32 %pW2Q6, %u0, 0;

    // ---------- PHASE 1: Local SMEM RMSNorm+Q8_1(dX) + Q/K/V ----------
    ld.global.u64 %pNorm, [%ldBase + 0];
`)
	emitCTARMSNormQuantQ8ToSMEM(b, "%pdX", "%pNorm", "%dim", "MK4_RN1", true)
	b.WriteString(`
    mov.u32 %gRow, %gw;
MK4_QKV_L:
    setp.ge.u32 %p0, %gRow, %totQKV; @%p0 bra MK4_QKV_D;
    setp.lt.u32 %p1, %gRow, %qDim; @%p1 bra MK4_SEL_Q;
    setp.lt.u32 %p2, %gRow, %qkDim; @%p2 bra MK4_SEL_K;
    ld.global.u64 %pw, [%ldBase + 24]; ld.global.u64 %pbias, [%ldBase + 56]; mov.u64 %pout, %pdV;
    sub.u32 %row0, %gRow, %qkDim;
    @%pWvQ6 bra MK4_WV_Q6;
    bra MK4_QKV_Q4;
MK4_SEL_K:
    ld.global.u64 %pw, [%ldBase + 16]; ld.global.u64 %pbias, [%ldBase + 48]; mov.u64 %pout, %pdK;
    sub.u32 %row0, %gRow, %qDim; bra MK4_QKV_Q4;
MK4_SEL_Q:
    ld.global.u64 %pw, [%ldBase + 8]; ld.global.u64 %pbias, [%ldBase + 40]; mov.u64 %pout, %pdQ;
    mov.u32 %row0, %gRow;
MK4_QKV_Q4:
`)
	emitQ4KDotSMEM(b, "%pw", "%row0", "%dim", "%acc0", "MK4_QKV4", targetSM)
	b.WriteString("    bra MK4_QKV_ST;\nMK4_WV_Q6:\n")
	emitQ6KADotSMEM(b, "%pw", "%row0", "%dim", "%acc0", "MK4_QKV6", targetSM)
	b.WriteString(`
MK4_QKV_ST:
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MK4_QKV_N;
    setp.ne.u64 %p1, %pbias, 0;
    @%p1 mul.wide.u32 %off, %row0, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %acc0, %acc0, %tmp;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pout, %off; st.global.f32 [%addr], %acc0;
MK4_QKV_N:
    add.u32 %gRow, %gRow, %nWarps; bra MK4_QKV_L;
MK4_QKV_D:
`)
	emitGridBarrier(b, "MK4_BAR1")

	// ---------- FUSED PHASE 2+3: QK-Norm + RoPE + KV-Store + 8-Warp f16x2 FlashDecode (ZERO MK4_BAR2!) ----------
	// Eliminates 36 full-GPU grid barriers on Qwen2.5-3B + zero dQ/dK global write-back!
	b.WriteString(`
    setp.ge.u32 %p0, %cta, %nHeads; @%p0 bra MK4_ATTN_DONE;
    ld.global.u64 %pqNorm, [%ldBase + 72];
    ld.global.u64 %pkNorm, [%ldBase + 80];
    ld.global.u64 %pkc, [%ldBase + 120];
    ld.global.u64 %pvc, [%ldBase + 128];
    div.u32 %kvh, %cta, %gqa;
    rem.u32 %u0, %cta, %gqa;
    setp.eq.u32 %pIsKVW, %u0, 0;

    // Warp 0: Q-Norm + RoPE directly into s_Q8[0..511]
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MK4_CHK_W1;
    mul.wide.u32 %off, %cta, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdQ, %off;
    setp.eq.u64 %p1, %pqNorm, 0; @%p1 bra MK4_Q_COPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
MK4_QN_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK4_QN_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MK4_QN_SS;
MK4_QN_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MK4_QN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK4_Q_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pqNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MK4_QN_WR;
MK4_Q_COPY:
    mov.u32 %i, %lane;
MK4_QC_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK4_Q_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sQ8Base, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MK4_QC_L;
MK4_Q_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MK4_QR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MK4_P2_SYNC;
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
    add.u32 %rIdx, %rIdx, 32; bra MK4_QR_L;

MK4_CHK_W1:
    // Warp 1: K-Norm + RoPE in s_Q8[512..1023] -> f16 K_cur/V_cur in s_Q8[1024/1280] + VRAM KV-Store!
    setp.ne.u32 %p0, %wid, 1; @%p0 bra MK4_P2_SYNC;
    add.u64 %sqAddr, %sQ8Base, 512;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdK, %off;
    setp.eq.u64 %p1, %pkNorm, 0; @%p1 bra MK4_K_COPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
MK4_KN_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK4_KN_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MK4_KN_SS;
MK4_KN_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
MK4_KN_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK4_K_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pkNorm, %off; ld.global.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MK4_KN_WR;
MK4_K_COPY:
    mov.u32 %i, %lane;
MK4_KC_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK4_K_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pout, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sqAddr, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MK4_KC_L;
MK4_K_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MK4_KR_L:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MK4_KV_ST;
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
    add.u32 %rIdx, %rIdx, 32; bra MK4_KR_L;
MK4_KV_ST:
    bar.warp.sync 0xffffffff;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    add.u64 %kBase, %pkc, %off; add.u64 %kBase, %kBase, %hOff;
    add.u64 %vBase, %pvc, %off; add.u64 %vBase, %vBase, %hOff;
    mul.wide.u32 %off, %kvh, %hd; shl.b64 %off, %off, 2; add.u64 %pw, %pdV, %off;
    mov.u32 %i, %lane;
MK4_KVS_L:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MK4_P2_SYNC;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sqAddr, %off; ld.shared.f32 %v0, [%addr]; cvt.rn.f16.f32 %hk, %v0;
    add.u64 %addr, %pw, %off;     ld.global.f32 %v1, [%addr]; cvt.rn.f16.f32 %hv, %v1;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %sQ8Base, 1024; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hk;
    add.u64 %addr, %sQ8Base, 1280; add.u64 %addr, %addr, %off; st.shared.b16 [%addr], %hv;
    @%pIsKVW add.u64 %addr, %kBase, %off; @%pIsKVW st.global.b16 [%addr], %hk;
    @%pIsKVW add.u64 %addr, %vBase, %off; @%pIsKVW st.global.b16 [%addr], %hv;
    add.u32 %i, %i, 32; bra MK4_KVS_L;

MK4_P2_SYNC:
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
MK4_AT_L:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra MK4_AT_MERGE;
    mov.u32 %u0, %t;
    setp.eq.u32 %p3, %u0, %slot;
    cvt.u64.u32 %off, %u0; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    mov.f32 %dot, 0f00000000;
    @!%p2 bra MK4_AT_RED;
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
MK4_AT_RED:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    mul.f32 %dot, %dot, %attnScale;
    max.f32 %mNew, %m, %dot;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %dot, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    fma.rn.f32 %l, %l, %eOld, %eNew;
    mov.f32 %m, %mNew;
    @!%p2 bra MK4_AT_NEXT;
    @%p3 add.u64 %addr, %sQ8Base, 1280; @%p3 add.u64 %addr, %addr, %kBase;
    @%p3 ld.shared.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    @!%p3 add.u64 %addr, %pvc, %kBase;
    @!%p3 ` + kvLd + `.v4.b16 {%hd0, %hd1, %hk, %hv}, [%addr];
    cvt.f32.f16 %k0, %hd0; cvt.f32.f16 %k1, %hd1; cvt.f32.f16 %k2, %hk; cvt.f32.f16 %k3, %hv;
    mul.f32 %o0, %o0, %eOld; fma.rn.f32 %o0, %eNew, %k0, %o0;
    mul.f32 %o1, %o1, %eOld; fma.rn.f32 %o1, %eNew, %k1, %o1;
    mul.f32 %o2, %o2, %eOld; fma.rn.f32 %o2, %eNew, %k2, %o2;
    mul.f32 %o3, %o3, %eOld; fma.rn.f32 %o3, %eNew, %k3, %o3;
MK4_AT_NEXT:
    add.u32 %t, %t, 8; bra MK4_AT_L;

MK4_AT_MERGE:
    mul.wide.u32 %off, %wid, 528; add.u64 %sqAddr, %sQ8Base, 2048; add.u64 %sqAddr, %sqAddr, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sqAddr], %m;
    @%p0 st.shared.f32 [%sqAddr + 4], %l;
    @%p2 mul.wide.u32 %off, %dIdx, 4; @%p2 add.u64 %addr, %sqAddr, 16; @%p2 add.u64 %addr, %addr, %off;
    @%p2 st.shared.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.ne.u32 %p0, %wid, 0; @%p0 bra MK4_ATTN_DONE;
    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.u32 %i, 0;
MK4_ATM_L:
    setp.ge.u32 %p0, %i, 8; @%p0 bra MK4_ATM_WR;
    mul.wide.u32 %off, %i, 528; add.u64 %sqAddr, %sQ8Base, 2048; add.u64 %sqAddr, %sqAddr, %off;
    ld.shared.f32 %v0, [%sqAddr];
    ld.shared.f32 %v1, [%sqAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra MK4_ATM_N;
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
MK4_ATM_N:
    add.u32 %i, %i, 1; bra MK4_ATM_L;
MK4_ATM_WR:
    @!%p2 bra MK4_ATTN_DONE;
    rcp.approx.f32 %tmp, %l;
    mul.f32 %o0, %o0, %tmp; mul.f32 %o1, %o1, %tmp; mul.f32 %o2, %o2, %tmp; mul.f32 %o3, %o3, %tmp;
    mul.wide.u32 %off, %cta, %hd; shl.b64 %off, %off, 2; add.u64 %pout, %pdAttn, %off;
    mul.wide.u32 %off, %dIdx, 4; add.u64 %addr, %pout, %off;
    st.global.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
MK4_ATTN_DONE:
`)
	emitGridBarrier(b, "MK4_BAR3")

	// ---------- PHASE 4: Local SMEM QuantQ8_1(dAttnOut) + 2-Warp-Per-Row Wo (Q4_K) + Residual(dX) ----------
	emitCTAQuantQ8ToSMEM(b, "%pdAttn", "%qDim", "MK4_QO", true)
	b.WriteString(`
    ld.global.u64 %pw, [%ldBase + 32];
    ld.global.u64 %pbias, [%ldBase + 64];
    mov.u32 %row0, %pairId;
MK4_WO_L:
    mul.lo.u32 %u1, %cta, 4; sub.u32 %u0, %row0, %pairId; add.u32 %u0, %u0, %u1;
    setp.ge.u32 %p0, %u0, %dim; @%p0 bra MK4_WO_D;
    setp.lt.u32 %p5, %row0, %dim;
    mov.f32 %acc0, 0f00000000;
    @!%p5 bra MK4_WO_MERGE;
`)
	emitQ4KDotSMEMSplit2(b, "%pw", "%row0", "%qDim", "%splitId", "%acc0", "MK4_WO4", targetSM)
	b.WriteString(`
MK4_WO_MERGE:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sSSBase, %off; @%p0 st.shared.f32 [%addr], %acc0;
    bar.sync 0;
    @!%p5 bra MK4_WO_N;
    setp.ne.u32 %p0, %splitId, 0; @%p0 bra MK4_WO_N;
    setp.ne.u32 %p0, %lane, 0;    @%p0 bra MK4_WO_N;
    add.u32 %u0, %wid, 1; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sSSBase, %off; ld.shared.f32 %tmp, [%addr];
    add.f32 %acc0, %acc0, %tmp;
    setp.ne.u64 %p1, %pbias, 0;
    @%p1 mul.wide.u32 %off, %row0, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.f32 %tmp, [%addr]; @%p1 add.f32 %acc0, %acc0, %tmp;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdX, %off; ld.global.f32 %tmp, [%addr];
    add.f32 %acc0, %acc0, %tmp; st.global.f32 [%addr], %acc0;
MK4_WO_N:
    bar.sync 0;
    add.u32 %row0, %row0, %nPairs; bra MK4_WO_L;
MK4_WO_D:
`)
	emitGridBarrier(b, "MK4_BAR4")

	// ---------- PHASE 5: Local SMEM RMSNorm+Q8_1(dX) + Fused Gate(W1)+Up(W3)+SwiGLU -> dHB ----------
	b.WriteString("    ld.global.u64 %pNorm, [%ldBase + 88];\n")
	emitCTARMSNormQuantQ8ToSMEM(b, "%pdX", "%pNorm", "%dim", "MK4_RN2", true)
	b.WriteString(`
    ld.global.u64 %pw1, [%ldBase + 96];
    ld.global.u64 %pw3, [%ldBase + 104];
    mov.u32 %row0, %gw;
MK4_GU_L:
    setp.ge.u32 %p0, %row0, %hidden; @%p0 bra MK4_GU_D;
`)
	emitQ4KGateUpSMEM(b, "%pw1", "%pw3", "%row0", "%dim", "%accG", "%accU", "MK4_GUD", targetSM)
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MK4_GU_N;
    mul.f32 %e, %accG, 0fBFB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %accG, %accG, %sig; mul.f32 %accG, %accG, %accU;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdHB, %off; st.global.f32 [%addr], %accG;
MK4_GU_N:
    add.u32 %row0, %row0, %nWarps; bra MK4_GU_L;
MK4_GU_D:
`)
	emitGridBarrier(b, "MK4_BAR5")

	// ---------- PHASE 6: Local SMEM QuantQ8_1(dHB) + 2-Warp-Per-Row W2 (Q4_K or Q6_KA) + Residual(dX) ----------
	// 2 warps per row (wid even/odd) cuts the dim=2048 tail-wave loss from 20% -> 8%
	// and merges the 2 partial sums in SMEM s_ss with zero atomics!
	emitCTAQuantQ8ToSMEM(b, "%pdHB", "%hidden", "MK4_Q2", true)
	b.WriteString(`
    ld.global.u64 %pw, [%ldBase + 112];
    mov.u32 %row0, %pairId;
MK4_W2_L:
    // All 8 warps in a CTA must participate in bar.sync 0 equally; check pair 0 of this CTA
    mul.lo.u32 %u1, %cta, 4; sub.u32 %u0, %row0, %pairId; add.u32 %u0, %u0, %u1;
    setp.ge.u32 %p0, %u0, %dim; @%p0 bra MK4_W2_D;
    setp.lt.u32 %p5, %row0, %dim;
    mov.f32 %acc0, 0f00000000;
    @!%p5 bra MK4_W2_MERGE;
    @%pW2Q6 bra MK4_W2_Q6;
`)
	emitQ4KDotSMEMSplit2(b, "%pw", "%row0", "%hidden", "%splitId", "%acc0", "MK4_W2_4", targetSM)
	b.WriteString("    bra MK4_W2_MERGE;\nMK4_W2_Q6:\n")
	emitQ6KADotSMEMSplit2(b, "%pw", "%row0", "%hidden", "%splitId", "%acc0", "MK4_W2_6", targetSM)
	b.WriteString(`
MK4_W2_MERGE:
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sSSBase, %off; @%p0 st.shared.f32 [%addr], %acc0;
    bar.sync 0;
    @!%p5 bra MK4_W2_N;
    setp.ne.u32 %p0, %splitId, 0; @%p0 bra MK4_W2_N;
    setp.ne.u32 %p0, %lane, 0;    @%p0 bra MK4_W2_N;
    add.u32 %u0, %wid, 1; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sSSBase, %off; ld.shared.f32 %tmp, [%addr];
    add.f32 %acc0, %acc0, %tmp;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdX, %off; ld.global.f32 %tmp, [%addr];
    add.f32 %acc0, %acc0, %tmp; st.global.f32 [%addr], %acc0;
MK4_W2_N:
    bar.sync 0;
    add.u32 %row0, %row0, %nPairs; bra MK4_W2_L;
MK4_W2_D:
`)
	emitGridBarrier(b, "MK4_BAR6")
	b.WriteString(`
MK4_NEXT_L:
    add.u32 %layer, %layer, 1;
    bra MK4_LAYER;

MK4_EXIT:
    // ---------- FUSED FINAL OUTPUT NORM + Q6_KA LM-HEAD + ZERO-DRAM-LOGITS ARGMAX ----------
    setp.eq.u64 %p0, %pLMHead, 0; @%p0 bra MK4_RET;
`)
	emitCTARMSNormQuantQ8ToSMEM(b, "%pdX", "%pOutNorm", "%dim", "MK4_RNO", true)
	b.WriteString(`
    mov.f32 %bestV, 0fFF7FFFFF;
    mov.u32 %bestI, 0;
    mov.u32 %row0, %gw;
MK4_LM_L:
    setp.ge.u32 %p0, %row0, %vocab; @%p0 bra MK4_LM_D;
`)
	emitQ6KADotSMEM(b, "%pLMHead", "%row0", "%dim", "%acc0", "MK4_LM6", targetSM)
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0; @!%p0 bra MK4_LM_N;
    setp.ne.u32 %p1, %withAM, 0; @%p1 bra MK4_LM_AM;
    mul.wide.u32 %off, %row0, 4; add.u64 %addr, %pdLogits, %off; st.global.f32 [%addr], %acc0;
    bra MK4_LM_N;
MK4_LM_AM:
    setp.gt.f32 %p2, %acc0, %bestV;
    @%p2 mov.f32 %bestV, %acc0; @%p2 mov.u32 %bestI, %row0;
MK4_LM_N:
    add.u32 %row0, %row0, %nWarps; bra MK4_LM_L;

MK4_LM_D:
    setp.eq.u32 %p0, %withAM, 0; @%p0 bra MK4_RET;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sSSBase, %off;  @%p0 st.shared.f32 [%addr], %bestV;
    @%p0 add.u64 %addr, %sIdxBase, %off; @%p0 st.shared.u32 [%addr], %bestI;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra MK4_LM_BAR;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %sSSBase, %off;  @%p1 ld.shared.f32 %bestV, [%addr];
    @%p1 add.u64 %addr, %sIdxBase, %off; @%p1 ld.shared.u32 %bestI, [%addr];
`)
	for _, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    @%%p1 mov.f32 %%bestV, %%oV; @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %cta, 8;
    @%p0 add.u64 %addr, %pdLogits, %off;
    @%p0 st.global.f32 [%addr], %bestV;
    @%p0 st.global.u32 [%addr + 4], %bestI;
MK4_LM_BAR:
`)
	emitGridBarrier(b, "MK4_BAR7")
	b.WriteString(`
    setp.ne.u32 %p0, %cta, 0; @%p0 bra MK4_RET;
    setp.ne.u32 %p0, %wid, 0; @%p0 bra MK4_RET;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    mov.u32 %i, %lane;
MK4_AM_FIN:
    setp.ge.u32 %p0, %i, %nCTAs; @%p0 bra MK4_AM_RED;
    mul.wide.u32 %off, %i, 8; add.u64 %addr, %pdLogits, %off;
    ld.global.f32 %oV, [%addr]; ld.global.u32 %oI, [%addr + 4];
    setp.gt.f32 %p1, %oV, %bestV;
    @%p1 mov.f32 %bestV, %oV; @%p1 mov.u32 %bestI, %oI;
    add.u32 %i, %i, 32; bra MK4_AM_FIN;
MK4_AM_RED:
`)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    @%%p1 mov.f32 %%bestV, %%oV; @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.u32 [%pdArgMax], %bestI;
MK4_RET:
    ret;
}
`)
}
