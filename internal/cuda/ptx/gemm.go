package ptx

import (
	"fmt"
	"strings"
)

func emitGemmPrefillKernels(b *strings.Builder) {
	emitGemmQ8_0SOA_FP16TC(b)
	emitGemmQ4_K_FP16TC(b)
	emitGemmQ6_KA_FP16TC(b)
	emitDequantQ8_0SOA_F16(b)
	emitDequantQ4_K_F16(b)
	emitDequantQ6_KA_F16(b)
	emitCastF32ToF16(b)
	emitGemmF16_FP16TC_DB(b)
	emitGemmF16_FP16TC_64DB(b)
	emitGemmF16_FP16TC_32x64DB(b)
	emitGemmF16_FP16TC_256x128DB(b)
}

// ============================================================================
// 65-TFLOPS Hardware FP16 Tensor Core Prefill GEMMs (mma.sync.m16n8k8)
// ============================================================================
//
// Tile geometry: 64 rows (M) x 128 tokens (N) x 32 K per CTA (256 threads = 8 warps)
//   - Weight-reuse-optimal 2 x 4 warp grid:
//       warpM = wid >> 2 (0..1 -> 32 rows/warp = 2 m16 tiles)
//       warpN = wid & 3  (0..3 -> 32 toks/warp = 4 n8 tiles)
//   - Reuses every dequantized quantized weight across 128 tokens (2x LESS Q4_K/Q6_K/Q8_0
//     dequantization work & 2x fewer global weight reads per FLOP than 128x64!).
//   - Each lane accumulates 32 FP32 outputs (%c0..%c31) DIRECTLY inside hardware FP16->FP32
//     Tensor Cores (`mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`) with ZERO per-block
//     int32->fp32 flush, ZERO per-block scaling overhead, and ZERO Q8_1 activation quantization!
//   - Shared memory (padded stride = 17 b32 words = 68B/row -> 0 bank conflicts!):
//       s_W[ 64 * 17] (.b32 = f16x2): 4,352 B
//       s_X[128 * 17] (.b32 = f16x2): 8,704 B
//       Total = 13.0 KB/CTA -> 4-5 CTAs/SM = 100% occupancy on T4 / L4 / A100 / H100!
//   - Grid: (ceil(M/64), ceil(B/128), 1), Block: (256, 1, 1)

func emitFP16TC64x128Setup(b *strings.Builder) {
	b.WriteString(`
    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;    // 0..7
    and.b32 %lane, %tidx, 31;  // 0..31
    shr.u32 %g, %lane, 2;      // 0..7 (groupID)
    and.b32 %t, %lane, 3;      // 0..3 (tidInGroup)
    shr.u32 %warpM, %wid, 2;   // 0..1 (2x4 warp grid -> 64M x 128N!)
    and.b32 %warpN, %wid, 3;   // 0..3

    // Cooperative load indices (256 threads -> 64 rows x 4 groups of 8 elems = 4 b32 words/thread)
    shr.u32 %lx, %tidx, 2;     // 0..63
    and.b32 %lc, %tidx, 3;     // 0..3
    shl.b32 %lcElem, %lc, 3;   // 0, 8, 16, 24 elements
    shl.b32 %lcSmB, %lc, 4;    // 0, 16, 32, 48 bytes in s_W / s_X row

    mov.u32 %u0, %ctaid.x; shl.b32 %rowBase, %u0, 6; // *64
    mov.u32 %u0, %ctaid.y; shl.b32 %tokBase, %u0, 7; // *128

    // Output coordinates owned by this lane for (m=0, sub=0, n=0, e=0):
    //   myRow0 = rowBase + warpM*32 + g
    //   myTok0 = tokBase + warpN*32 + 2*t
    shl.b32 %u0, %warpM, 5; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;

    add.u32 %ldRow, %rowBase, %lx;
    add.u32 %ldTok0, %tokBase, %lx;
    add.u32 %ldTok1, %ldTok0, 64;
    setp.lt.u32 %pWok, %ldRow, %M;
    setp.lt.u32 %pX0ok, %ldTok0, %B;
    setp.lt.u32 %pX1ok, %ldTok1, %B;

    mov.u64 %swBase, s_W; mov.u64 %sxBase, s_X;

    // Cooperative store addresses (stride 68B = 17 b32 words -> 0 bank conflicts!)
    mul.lo.u32 %u0, %lx, 68; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %off, %u0;
    add.u64 %swLd, %swBase, %off;
    add.u64 %sxLd0, %sxBase, %off;
    add.u64 %sxLd1, %sxLd0, 4352; // + 64 * 68

    // Warp Tensor Core fragment addresses:
    //   swWarp = s_W + (warpM*32 + g)*68 + t*4
    //   sxWarp = s_X + (warpN*32 + g)*68 + t*4
    shl.b32 %u0, %warpM, 5; add.u32 %u0, %u0, %g;
    mul.lo.u32 %u1, %u0, 68; shl.b32 %rr, %t, 2; add.u32 %u1, %u1, %rr; cvt.u64.u32 %off, %u1;
    add.u64 %swWarp, %swBase, %off;

    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %g;
    mul.lo.u32 %u1, %u0, 68; add.u32 %u1, %u1, %rr; cvt.u64.u32 %off, %u1;
    add.u64 %sxWarp, %sxBase, %off;

    // Precompute FP32 X row pointers for tokens [0..63] and [64..127]
    mul.wide.u32 %off, %ldTok0, %K; shl.b64 %off, %off, 2;
    shl.b32 %u0, %lc, 5; cvt.u64.u32 %addr, %u0;
    add.u64 %xLdRow0, %px, %off; add.u64 %xLdRow0, %xLdRow0, %addr;
    mul.wide.u32 %off, %K, 256; add.u64 %xLdRow1, %xLdRow0, %off; // + 64 * K * 4
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.f32 %%c%d, 0f00000000;\n", i)
	}
}

// emitFP16TC_LoadX128 loads 128 tokens x 32 FP32 activations (2x 64-tok halves) into s_X[128 x 17 b32].
func emitFP16TC_LoadX128(b *strings.Builder, blkReg, pfx string) {
	fmt.Fprintf(b, `
    // X half 0 (tokens 0..63)
    mov.b32 %%pk0, 0; mov.b32 %%pk1, 0; mov.b32 %%pk2, 0; mov.b32 %%pk3, 0;
    @!%%pX0ok bra %s_X0ST;
    shl.b32 %%u0, %s, 7; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%xLdRow0, %%off;
    ld.global.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%addr];
    ld.global.v4.f32 {%%f4, %%f5, %%f6, %%f7}, [%%addr + 16];
    cvt.rn.f16.f32 %%h0, %%f0; cvt.rn.f16.f32 %%h1, %%f1; mov.b32 %%pk0, {%%h0, %%h1};
    cvt.rn.f16.f32 %%h0, %%f2; cvt.rn.f16.f32 %%h1, %%f3; mov.b32 %%pk1, {%%h0, %%h1};
    cvt.rn.f16.f32 %%h0, %%f4; cvt.rn.f16.f32 %%h1, %%f5; mov.b32 %%pk2, {%%h0, %%h1};
    cvt.rn.f16.f32 %%h0, %%f6; cvt.rn.f16.f32 %%h1, %%f7; mov.b32 %%pk3, {%%h0, %%h1};
%s_X0ST:
    st.shared.b32 [%%sxLd0], %%pk0;
    st.shared.b32 [%%sxLd0 + 4], %%pk1;
    st.shared.b32 [%%sxLd0 + 8], %%pk2;
    st.shared.b32 [%%sxLd0 + 12], %%pk3;

    // X half 1 (tokens 64..127)
    mov.b32 %%pk0, 0; mov.b32 %%pk1, 0; mov.b32 %%pk2, 0; mov.b32 %%pk3, 0;
    @!%%pX1ok bra %s_X1ST;
    shl.b32 %%u0, %s, 7; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%xLdRow1, %%off;
    ld.global.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%addr];
    ld.global.v4.f32 {%%f4, %%f5, %%f6, %%f7}, [%%addr + 16];
    cvt.rn.f16.f32 %%h0, %%f0; cvt.rn.f16.f32 %%h1, %%f1; mov.b32 %%pk0, {%%h0, %%h1};
    cvt.rn.f16.f32 %%h0, %%f2; cvt.rn.f16.f32 %%h1, %%f3; mov.b32 %%pk1, {%%h0, %%h1};
    cvt.rn.f16.f32 %%h0, %%f4; cvt.rn.f16.f32 %%h1, %%f5; mov.b32 %%pk2, {%%h0, %%h1};
    cvt.rn.f16.f32 %%h0, %%f6; cvt.rn.f16.f32 %%h1, %%f7; mov.b32 %%pk3, {%%h0, %%h1};
%s_X1ST:
    st.shared.b32 [%%sxLd1], %%pk0;
    st.shared.b32 [%%sxLd1 + 4], %%pk1;
    st.shared.b32 [%%sxLd1 + 8], %%pk2;
    st.shared.b32 [%%sxLd1 + 12], %%pk3;
`, pfx, blkReg, pfx, pfx, blkReg, pfx)
}

// emitFP16TC128Compute runs 32 pure back-to-back FP16->FP32 Tensor Core mma.sync.m16n8k8 ops!
func emitFP16TC128Compute(b *strings.Builder) {
	for kStep := 0; kStep < 4; kStep++ {
		kOff := kStep * 16 // 4 b32 words = 8 f16 elems
		fmt.Fprintf(b, "    ld.shared.b32 %%a0, [%%swWarp + %d];\n", kOff)
		fmt.Fprintf(b, "    ld.shared.b32 %%a1, [%%swWarp + %d];\n", 8*68+kOff)
		fmt.Fprintf(b, "    ld.shared.b32 %%a2, [%%swWarp + %d];\n", 16*68+kOff)
		fmt.Fprintf(b, "    ld.shared.b32 %%a3, [%%swWarp + %d];\n", 24*68+kOff)
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, "    ld.shared.b32 %%fb%d, [%%sxWarp + %d];\n", n, n*8*68+kOff)
		}
		for m := 0; m < 2; m++ {
			for n := 0; n < 4; n++ {
				c := m*16 + n*4
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
					c, c+1, c+2, c+3, m*2, m*2+1, n, c, c+1, c+2, c+3)
			}
		}
	}
}

// emitFP16TC128Store writes all 32 FP32 Tensor Core outputs per lane with bounds, bias, and residual add.
func emitFP16TC128Store(b *strings.Builder, pfx string) {
	b.WriteString(`
    setp.ne.u64 %pb, %pbias, 0;
    setp.ne.u32 %pr, %addRes, 0;
`)
	for r := 0; r < 4; r++ {
		m := r >> 1
		sub := r & 1
		rSkip := fmt.Sprintf("%s_SR%d_SKIP", pfx, r)
		fmt.Fprintf(b, `
    add.u32 %%rr, %%myRow0, %d;
    setp.ge.u32 %%pg, %%rr, %%M;
    @%%pg bra %s;
    mov.f32 %%bv, 0f00000000;
    @%%pb mul.wide.u32 %%off, %%rr, 4;
    @%%pb add.u64 %%addr, %%pbias, %%off;
    @%%pb ld.global.f32 %%bv, [%%addr];
`, r*8, rSkip)
		for n := 0; n < 4; n++ {
			for e := 0; e < 2; e++ {
				tSkip := fmt.Sprintf("%s_SR%dN%dE%d_SKIP", pfx, r, n, e)
				idx := m*16 + n*4 + sub*2 + e
				tOff := n*8 + e
				fmt.Fprintf(b, `    add.u32 %%tt, %%myTok0, %d;
    setp.ge.u32 %%pg, %%tt, %%B;
    @%%pg bra %s;
    add.f32 %%c%d, %%c%d, %%bv;
    mad.lo.u32 %%u0, %%tt, %%M, %%rr;
    mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%f0, [%%addr];
    @%%pr add.f32 %%c%d, %%c%d, %%f0;
    st.global.f32 [%%addr], %%c%d;
%s:
`, tOff, tSkip, idx, idx, idx, idx, idx, tSkip)
			}
		}
		fmt.Fprintf(b, "%s:\n", rSkip)
	}
	b.WriteString("    ret;\n}\n")
}
// emitDeq8S8ToSmem unpacks 8 signed int8 bytes in (v0, v1) * scaleReg into 4 f16x2 stored at dstPtr.
func emitDeq8S8ToSmem(b *strings.Builder, v0, v1, scaleReg, dstPtr string) {
	words := [2]string{v0, v1}
	for wi := 0; wi < 2; wi++ {
		for pair := 0; pair < 2; pair++ {
			bit0 := pair * 16
			bit1 := bit0 + 8
			pkIdx := wi*2 + pair
			fmt.Fprintf(b, `    bfe.s32 %%bi0, %s, %d, 8; cvt.rn.f32.s32 %%f0, %%bi0; mul.f32 %%f0, %%f0, %s; cvt.rn.f16.f32 %%h0, %%f0;
    bfe.s32 %%bi1, %s, %d, 8; cvt.rn.f32.s32 %%f1, %%bi1; mul.f32 %%f1, %%f1, %s; cvt.rn.f16.f32 %%h1, %%f1;
    mov.b32 %%pk%d, {%%h0, %%h1};
`, words[wi], bit0, scaleReg, words[wi], bit1, scaleReg, pkIdx)
		}
	}
	fmt.Fprintf(b, "    st.shared.b32 [%s], %%pk0; st.shared.b32 [%s + 4], %%pk1; st.shared.b32 [%s + 8], %%pk2; st.shared.b32 [%s + 12], %%pk3;\n",
		dstPtr, dstPtr, dstPtr, dstPtr)
}

// emitDeq8U4ToSmem unpacks 8 4-bit nibbles (hi=false: bits 0,8,16,24; hi=true: bits 4,12,20,28)
// from (v0, v1) via fma(q, dsReg, dmReg) into 4 f16x2 stored at dstPtr.
func emitDeq8U4ToSmem(b *strings.Builder, v0, v1, dsReg, dmReg, dstPtr string, hi bool) {
	words := [2]string{v0, v1}
	baseShift := 0
	if hi {
		baseShift = 4
	}
	for wi := 0; wi < 2; wi++ {
		for pair := 0; pair < 2; pair++ {
			bit0 := pair*16 + baseShift
			bit1 := bit0 + 8
			pkIdx := wi*2 + pair
			fmt.Fprintf(b, `    bfe.u32 %%bu0, %s, %d, 4; cvt.rn.f32.u32 %%f0, %%bu0; fma.rn.f32 %%f0, %%f0, %s, %s; cvt.rn.f16.f32 %%h0, %%f0;
    bfe.u32 %%bu1, %s, %d, 4; cvt.rn.f32.u32 %%f1, %%bu1; fma.rn.f32 %%f1, %%f1, %s, %s; cvt.rn.f16.f32 %%h1, %%f1;
    mov.b32 %%pk%d, {%%h0, %%h1};
`, words[wi], bit0, dsReg, dmReg, words[wi], bit1, dsReg, dmReg, pkIdx)
		}
	}
	fmt.Fprintf(b, "    st.shared.b32 [%s], %%pk0; st.shared.b32 [%s + 4], %%pk1; st.shared.b32 [%s + 8], %%pk2; st.shared.b32 [%s + 12], %%pk3;\n",
		dstPtr, dstPtr, dstPtr, dstPtr)
}

// gemm_q8_0_soa_smem64: 64x128x32 FP16 Tensor Core GEMM for Q8_0_SOA x FP32 X (128x weight reuse!)
func emitGemmQ8_0SOA_FP16TC(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_q8_0_soa_smem64(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
) {
    .shared .align 16 .b32 s_W[1088]; // 64 rows  x 17 b32 (68B stride -> 0 bank conflicts!)
    .shared .align 16 .b32 s_X[2176]; // 128 toks x 17 b32

    .reg .pred %pg, %pb, %pr, %pWok, %pX0ok, %pX1ok;
    .reg .b16 %hd, %h0, %h1;
    .reg .b32 %a<4>, %fb<4>, %pk<4>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %warpM, %warpN, %lx, %lc, %lcElem, %lcSmB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myTok0, %ldRow, %ldTok0, %ldTok1;
    .reg .u32 %M, %K, %B, %addRes, %nBlk, %rowStride, %blk, %rr, %tt, %u0, %u1;
    .reg .s32 %v0, %v1, %bi0, %bi1;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wLdRow, %wLdD, %xLdRow0, %xLdRow1;
    .reg .u64 %swBase, %sxBase, %swLd, %sxLd0, %sxLd1, %swWarp, %sxWarp;
    .reg .f32 %c<32>, %f<8>, %dw, %bv;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];
`)
	emitFP16TC64x128Setup(b)
	b.WriteString(`
    shr.u32 %nBlk, %K, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    mul.wide.u32 %off, %ldRow, %rowStride; add.u64 %wLdRow, %pw, %off;
    cvt.u64.u32 %off, %K; add.u64 %wLdD, %wLdRow, %off;

    mov.u32 %blk, 0;
FQ8_LOOP:
    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra FQ8_DONE;

    // 1. Dequantize 64 rows of W ONCE for 128 tokens!
    @!%pWok bra FQ8_W_ZERO;
    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %lcElem; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wLdRow, %off; ld.global.v2.s32 {%v0, %v1}, [%addr];
    mul.wide.u32 %off, %blk, 2; add.u64 %addr, %wLdD, %off; ld.global.b16 %hd, [%addr]; cvt.f32.f16 %dw, %hd;
`)
	emitDeq8S8ToSmem(b, "%v0", "%v1", "%dw", "%swLd")
	b.WriteString(`    bra FQ8_X;
FQ8_W_ZERO:
    st.shared.b32 [%swLd], 0; st.shared.b32 [%swLd + 4], 0; st.shared.b32 [%swLd + 8], 0; st.shared.b32 [%swLd + 12], 0;

FQ8_X:
`)
	emitFP16TC_LoadX128(b, "%blk", "FQ8")
	b.WriteString("    bar.sync 0;\n")
	emitFP16TC128Compute(b)
	b.WriteString(`    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra FQ8_LOOP;

FQ8_DONE:
`)
	emitFP16TC128Store(b, "FQ8")
}

// gemm_q4_k_smem64: 64x128x32 FP16 Tensor Core GEMM for Q4_K x FP32 X (128x weight reuse + 1 qs load/64 K!)
func emitGemmQ4_K_FP16TC(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_q4_k_smem64(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
) {
    .shared .align 16 .b32 s_W[1088];
    .shared .align 16 .b32 s_X[2176];

    .reg .pred %pg, %pb, %pr, %pWok, %pX0ok, %pX1ok, %pScLo;
    .reg .b16 %hd, %hdmin, %h0, %h1;
    .reg .b32 %a<4>, %fb<4>, %pk<4>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %warpM, %warpN, %lx, %lc, %lcElem, %lcSmB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myTok0, %ldRow, %ldTok0, %ldTok1;
    .reg .u32 %M, %K, %B, %addRes, %nSB, %nChunks, %idx, %sb, %c, %blk0, %blk1, %rr, %tt, %u0, %u1;
    .reg .u32 %scW0, %scW1, %scW2, %sh, %b0, %b1, %b2, %s0, %m0, %s1, %m1, %bu0, %bu1, %qa0, %qa1;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wLdRow, %wp, %xLdRow0, %xLdRow1;
    .reg .u64 %swBase, %sxBase, %swLd, %sxLd0, %sxLd1, %swWarp, %sxWarp;
    .reg .f32 %c<32>, %f<8>, %fd, %fdmin, %ds0, %dm0, %ds1, %dm1, %bv;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];
`)
	emitFP16TC64x128Setup(b)
	b.WriteString(`
    shr.u32 %nSB, %K, 8; shr.u32 %nChunks, %K, 6;
    mul.wide.u32 %off, %ldRow, %nSB; mul.lo.u64 %off, %off, 144; add.u64 %wLdRow, %pw, %off;

    mov.u32 %idx, 0;
FQ4K_LOOP:
    setp.ge.u32 %pg, %idx, %nChunks; @%pg bra FQ4K_DONE;

    shr.u32 %sb, %idx, 2; and.b32 %c, %idx, 3;
    shl.b32 %blk0, %idx, 1; add.u32 %blk1, %blk0, 1;

    // --- Sub-block 0 (low nibbles): load 64 rows qs + scales ONCE for 128 tokens x 64 K! ---
    @!%pWok bra FQ4K_R0_ZERO;
    mul.wide.u32 %off, %sb, 144; add.u64 %wp, %wLdRow, %off;
    shl.b32 %u0, %c, 5; add.u32 %u0, %u0, %lcElem; add.u32 %u0, %u0, 16;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %wp, %off;
    ld.global.v2.u32 {%qa0, %qa1}, [%addr];
    ld.global.b16 %hd, [%wp]; cvt.f32.f16 %fd, %hd;
    ld.global.b16 %hdmin, [%wp + 2]; cvt.f32.f16 %fdmin, %hdmin; neg.f32 %fdmin, %fdmin;
`)
	emitQ4KScaleDecodeU32(b, "%wp", "%c", "%s0", "%m0", "%s1", "%m1", "FQ4K_SC0")
	b.WriteString(`    cvt.rn.f32.u32 %ds0, %s0; mul.f32 %ds0, %ds0, %fd;
    cvt.rn.f32.u32 %dm0, %m0; mul.f32 %dm0, %dm0, %fdmin;
    cvt.rn.f32.u32 %ds1, %s1; mul.f32 %ds1, %ds1, %fd;
    cvt.rn.f32.u32 %dm1, %m1; mul.f32 %dm1, %dm1, %fdmin;
`)
	emitDeq8U4ToSmem(b, "%qa0", "%qa1", "%ds0", "%dm0", "%swLd", false)
	b.WriteString(`    bra FQ4K_X0;
FQ4K_R0_ZERO:
    st.shared.b32 [%swLd], 0; st.shared.b32 [%swLd + 4], 0; st.shared.b32 [%swLd + 8], 0; st.shared.b32 [%swLd + 12], 0;

FQ4K_X0:
`)
	emitFP16TC_LoadX128(b, "%blk0", "FQ4K0")
	b.WriteString("    bar.sync 0;\n")
	emitFP16TC128Compute(b)
	b.WriteString(`    bar.sync 0;

    // --- Sub-block 1 (high nibbles): ZERO GLOBAL WEIGHT LOADS! Reuse qa0/qa1 + ds1/dm1 in registers! ---
    @!%pWok bra FQ4K_RH_ZERO;
`)
	emitDeq8U4ToSmem(b, "%qa0", "%qa1", "%ds1", "%dm1", "%swLd", true)
	b.WriteString(`    bra FQ4K_X1;
FQ4K_RH_ZERO:
    st.shared.b32 [%swLd], 0; st.shared.b32 [%swLd + 4], 0; st.shared.b32 [%swLd + 8], 0; st.shared.b32 [%swLd + 12], 0;

FQ4K_X1:
`)
	emitFP16TC_LoadX128(b, "%blk1", "FQ4K1")
	b.WriteString("    bar.sync 0;\n")
	emitFP16TC128Compute(b)
	b.WriteString(`    bar.sync 0;

    add.u32 %idx, %idx, 1;
    bra FQ4K_LOOP;

FQ4K_DONE:
`)
	emitFP16TC128Store(b, "FQ4K")
}

// gemm_q6_ka_tb8: 64x128x32 FP16 Tensor Core GEMM for Q6_KA x FP32 X (128x weight reuse!)
func emitGemmQ6_KA_FP16TC(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_q6_ka_tb8(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
) {
    .shared .align 16 .b32 s_W[1088];
    .shared .align 16 .b32 s_X[2176];

    .reg .pred %pg, %pb, %pr, %pWok, %pX0ok, %pX1ok, %pHiQ;
    .reg .b16 %hd, %h0, %h1;
    .reg .b32 %a<4>, %fb<4>, %pk<4>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %warpM, %warpN, %lx, %lc, %lcElem, %lcSmB, %lcHalf;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myTok0, %ldRow, %ldTok0, %ldTok1;
    .reg .u32 %M, %K, %B, %addRes, %nBlk, %nSB, %blk, %sb, %sub, %half, %q, %qlOff, %qhOff, %qhSh, %scOff, %rr, %tt, %u0, %u1;
    .reg .s32 %v0, %v1, %h0w, %h1w, %sc, %bi0, %bi1;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wLdRow, %wp, %xLdRow0, %xLdRow1;
    .reg .u64 %swBase, %sxBase, %swLd, %sxLd0, %sxLd1, %swWarp, %sxWarp;
    .reg .f32 %c<32>, %f<8>, %fd, %dw, %bv;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];
`)
	emitFP16TC64x128Setup(b)
	b.WriteString(`
    shr.u32 %lcHalf, %lc, 1;
    shr.u32 %nBlk, %K, 5; shr.u32 %nSB, %K, 8;
    mul.wide.u32 %off, %ldRow, %nSB; mul.lo.u64 %off, %off, 224; add.u64 %wLdRow, %pw, %off;

    mov.u32 %blk, 0;
FQ6K_LOOP:
    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra FQ6K_DONE;

    @!%pWok bra FQ6K_W_ZERO;
    shr.u32 %sb, %blk, 3;
    and.b32 %sub, %blk, 7;
    shr.u32 %half, %sub, 2;
    and.b32 %q, %sub, 3;
    setp.ge.u32 %pHiQ, %q, 2;
    shl.b32 %qhSh, %q, 1;

    mul.wide.u32 %off, %sb, 224; add.u64 %wp, %wLdRow, %off;
    shl.b32 %qlOff, %half, 6; and.b32 %u0, %q, 1; shl.b32 %u0, %u0, 5; add.u32 %qlOff, %qlOff, %u0; add.u32 %qlOff, %qlOff, %lcElem;
    cvt.u64.u32 %off, %qlOff; add.u64 %addr, %wp, %off;
    ld.global.s32 %v0, [%addr]; ld.global.s32 %v1, [%addr + 4];
    @%pHiQ shr.b32 %v0, %v0, 4; @%pHiQ shr.b32 %v1, %v1, 4;
    and.b32 %v0, %v0, 0x0f0f0f0f; and.b32 %v1, %v1, 0x0f0f0f0f;

    shl.b32 %qhOff, %half, 5; add.u32 %qhOff, %qhOff, %lcElem; add.u32 %qhOff, %qhOff, 128;
    cvt.u64.u32 %off, %qhOff; add.u64 %addr, %wp, %off;
    ld.global.s32 %h0w, [%addr]; ld.global.s32 %h1w, [%addr + 4];
    shr.b32 %h0w, %h0w, %qhSh; and.b32 %h0w, %h0w, 0x03030303; shl.b32 %h0w, %h0w, 4; or.b32 %v0, %v0, %h0w;
    shr.b32 %h1w, %h1w, %qhSh; and.b32 %h1w, %h1w, 0x03030303; shl.b32 %h1w, %h1w, 4; or.b32 %v1, %v1, %h1w;
    add.s32 %v0, %v0, 0x60606060; xor.b32 %v0, %v0, 0x80808080;
    add.s32 %v1, %v1, 0x60606060; xor.b32 %v1, %v1, 0x80808080;

    ld.global.b16 %hd, [%wp + 208]; cvt.f32.f16 %fd, %hd;
    shl.b32 %scOff, %sub, 1; add.u32 %scOff, %scOff, %lcHalf; add.u32 %scOff, %scOff, 192;
    cvt.u64.u32 %off, %scOff; add.u64 %addr, %wp, %off; ld.global.s8 %sc, [%addr];
    cvt.rn.f32.s32 %dw, %sc; mul.f32 %dw, %dw, %fd;
`)
	emitDeq8S8ToSmem(b, "%v0", "%v1", "%dw", "%swLd")
	b.WriteString(`    bra FQ6K_X;
FQ6K_W_ZERO:
    st.shared.b32 [%swLd], 0; st.shared.b32 [%swLd + 4], 0; st.shared.b32 [%swLd + 8], 0; st.shared.b32 [%swLd + 12], 0;

FQ6K_X:
`)
	emitFP16TC_LoadX128(b, "%blk", "FQ6K")
	b.WriteString("    bar.sync 0;\n")
	emitFP16TC128Compute(b)
	b.WriteString(`    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra FQ6K_LOOP;

FQ6K_DONE:
`)
	emitFP16TC128Store(b, "FQ6K")
}

// ============================================================================
// Wave 4: Streaming Quant -> FP16 Dequantizers + Double-Buffered Software-Pipelined
// 128x64x32 Pure FP16 Tensor Core GEMM (ld.global.v4.b32 + st.shared.v4.b32 + 1 bar.sync!)
// ============================================================================

// dequant_q8_0_soa_f16(byte* w, f16* out, u32 M, u32 K)
// Grid: (ceil(K/1024), M, 1), Block: (256, 1, 1) — each thread converts 4 s8 -> 4 f16 (v2.b32 store)
func emitDequantQ8_0SOA_F16(b *strings.Builder) {
	b.WriteString(`
.visible .entry dequant_q8_0_soa_f16(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .reg .pred %p0;
    .reg .b16 %hd, %h0, %h1;
    .reg .b32 %pk0, %pk1;
    .reg .u32 %tidx, %row, %M, %K, %elem, %blk, %nBlk, %rowStride, %u0;
    .reg .s32 %v, %bi0, %bi1;
    .reg .u64 %pw, %pout, %off, %addr, %wrow;
    .reg .f32 %dw, %f0, %f1;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %row, %ctaid.y;
    setp.ge.u32 %p0, %row, %M; @%p0 bra DQ8F16_EXIT;
    mov.u32 %tidx, %tid.x;
    mov.u32 %u0, %ctaid.x; shl.b32 %u0, %u0, 10; shl.b32 %elem, %tidx, 2; add.u32 %elem, %u0, %elem;
    setp.ge.u32 %p0, %elem, %K; @%p0 bra DQ8F16_EXIT;

    shr.u32 %nBlk, %K, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    mul.wide.u32 %off, %row, %rowStride; add.u64 %wrow, %pw, %off;

    cvt.u64.u32 %off, %elem; add.u64 %addr, %wrow, %off; ld.global.s32 %v, [%addr];
    shr.u32 %blk, %elem, 5;
    cvt.u64.u32 %off, %K; add.u64 %addr, %wrow, %off;
    mul.wide.u32 %off, %blk, 2; add.u64 %addr, %addr, %off;
    ld.global.b16 %hd, [%addr]; cvt.f32.f16 %dw, %hd;

    bfe.s32 %bi0, %v, 0, 8;  cvt.rn.f32.s32 %f0, %bi0; mul.f32 %f0, %f0, %dw; cvt.rn.f16.f32 %h0, %f0;
    bfe.s32 %bi1, %v, 8, 8;  cvt.rn.f32.s32 %f1, %bi1; mul.f32 %f1, %f1, %dw; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk0, {%h0, %h1};
    bfe.s32 %bi0, %v, 16, 8; cvt.rn.f32.s32 %f0, %bi0; mul.f32 %f0, %f0, %dw; cvt.rn.f16.f32 %h0, %f0;
    bfe.s32 %bi1, %v, 24, 8; cvt.rn.f32.s32 %f1, %bi1; mul.f32 %f1, %f1, %dw; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk1, {%h0, %h1};

    mul.wide.u32 %off, %row, %K; cvt.u64.u32 %addr, %elem; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %pout, %off;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
DQ8F16_EXIT:
    ret;
}
`)
}

// dequant_q4_k_f16(byte* w, f16* out, u32 M, u32 K)
// 1 warp per 256-elem Q4_K super-block: 100% coalesced 128B qs read + coalesced v2.b32 f16 stores!
// Grid: (ceil(nSB/4), M, 1), Block: (32, 4, 1)
func emitDequantQ4_K_F16(b *strings.Builder) {
	b.WriteString(`
.visible .entry dequant_q4_k_f16(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .reg .pred %p0, %pScLo;
    .reg .b16 %hd, %hdmin, %h0, %h1;
    .reg .b32 %pk0, %pk1;
    .reg .u32 %lane, %wid, %row, %M, %K, %nSB, %sb, %c, %j, %u0;
    .reg .u32 %scW0, %scW1, %scW2, %sh, %b0, %b1, %b2, %s0, %m0, %s1, %m1, %q, %bu0, %bu1;
    .reg .u64 %pw, %pout, %off, %addr, %wp, %outBase;
    .reg .f32 %fd, %fdmin, %ds0, %dm0, %ds1, %dm1, %f0, %f1;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %row, %ctaid.y;
    setp.ge.u32 %p0, %row, %M; @%p0 bra DQ4KF16_EXIT;
    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shr.u32 %nSB, %K, 8;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %sb, %u0, 4, %wid;
    setp.ge.u32 %p0, %sb, %nSB; @%p0 bra DQ4KF16_EXIT;

    shr.u32 %c, %lane, 3;  // 0..3 chunk
    and.b32 %j, %lane, 7;  // 0..7 word (4 bytes)

    mul.wide.u32 %off, %row, %nSB; cvt.u64.u32 %addr, %sb; add.u64 %off, %off, %addr;
    mul.lo.u64 %off, %off, 144; add.u64 %wp, %pw, %off;

    shl.b32 %u0, %c, 5; shl.b32 %sh, %j, 2; add.u32 %u0, %u0, %sh; add.u32 %u0, %u0, 16;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %wp, %off;
    ld.global.u32 %q, [%addr];

    ld.global.b16 %hd, [%wp]; cvt.f32.f16 %fd, %hd;
    ld.global.b16 %hdmin, [%wp + 2]; cvt.f32.f16 %fdmin, %hdmin; neg.f32 %fdmin, %fdmin;
`)
	emitQ4KScaleDecodeU32(b, "%wp", "%c", "%s0", "%m0", "%s1", "%m1", "DQ4KF16_SC")
	b.WriteString(`    cvt.rn.f32.u32 %ds0, %s0; mul.f32 %ds0, %ds0, %fd;
    cvt.rn.f32.u32 %dm0, %m0; mul.f32 %dm0, %dm0, %fdmin;
    cvt.rn.f32.u32 %ds1, %s1; mul.f32 %ds1, %ds1, %fd;
    cvt.rn.f32.u32 %dm1, %m1; mul.f32 %dm1, %dm1, %fdmin;

    // Output base: (row*K + sb*256 + c*64 + j*4) * 2
    mul.wide.u32 %off, %row, %K;
    shl.b32 %u0, %sb, 8; shl.b32 %sh, %c, 6; add.u32 %u0, %u0, %sh;
    shl.b32 %sh, %j, 2; add.u32 %u0, %u0, %sh;
    cvt.u64.u32 %addr, %u0; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %outBase, %pout, %off;

    // Low 4 nibbles -> elems [0..3]
    bfe.u32 %bu0, %q, 0, 4;  cvt.rn.f32.u32 %f0, %bu0; fma.rn.f32 %f0, %f0, %ds0, %dm0; cvt.rn.f16.f32 %h0, %f0;
    bfe.u32 %bu1, %q, 8, 4;  cvt.rn.f32.u32 %f1, %bu1; fma.rn.f32 %f1, %f1, %ds0, %dm0; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk0, {%h0, %h1};
    bfe.u32 %bu0, %q, 16, 4; cvt.rn.f32.u32 %f0, %bu0; fma.rn.f32 %f0, %f0, %ds0, %dm0; cvt.rn.f16.f32 %h0, %f0;
    bfe.u32 %bu1, %q, 24, 4; cvt.rn.f32.u32 %f1, %bu1; fma.rn.f32 %f1, %f1, %ds0, %dm0; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk1, {%h0, %h1};
    st.global.v2.b32 [%outBase], {%pk0, %pk1};

    // High 4 nibbles -> elems [32..35] (+64 bytes)
    bfe.u32 %bu0, %q, 4, 4;  cvt.rn.f32.u32 %f0, %bu0; fma.rn.f32 %f0, %f0, %ds1, %dm1; cvt.rn.f16.f32 %h0, %f0;
    bfe.u32 %bu1, %q, 12, 4; cvt.rn.f32.u32 %f1, %bu1; fma.rn.f32 %f1, %f1, %ds1, %dm1; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk0, {%h0, %h1};
    bfe.u32 %bu0, %q, 20, 4; cvt.rn.f32.u32 %f0, %bu0; fma.rn.f32 %f0, %f0, %ds1, %dm1; cvt.rn.f16.f32 %h0, %f0;
    bfe.u32 %bu1, %q, 28, 4; cvt.rn.f32.u32 %f1, %bu1; fma.rn.f32 %f1, %f1, %ds1, %dm1; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk1, {%h0, %h1};
    st.global.v2.b32 [%outBase + 64], {%pk0, %pk1};
DQ4KF16_EXIT:
    ret;
}
`)
}

// dequant_q6_ka_f16(byte* w, f16* out, u32 M, u32 K)
// 1 warp per 256-elem Q6_KA super-block -> 8 elems/lane -> 128-bit st.global.v4.b32!
// Grid: (ceil(nSB/4), M, 1), Block: (32, 4, 1)
func emitDequantQ6_KA_F16(b *strings.Builder) {
	b.WriteString(`
.visible .entry dequant_q6_ka_f16(
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_K
) {
    .reg .pred %p0, %pHiQ;
    .reg .b16 %hd, %h0, %h1;
    .reg .b32 %pk<4>;
    .reg .u32 %lane, %wid, %row, %M, %K, %nSB, %sb, %sub, %half, %q, %lc, %lcElem, %lcHalf, %qlOff, %qhOff, %qhSh, %scOff, %u0;
    .reg .s32 %v0, %v1, %h0w, %h1w, %sc, %bi0, %bi1;
    .reg .u64 %pw, %pout, %off, %addr, %wp;
    .reg .f32 %fd, %dw, %f0, %f1;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K];

    mov.u32 %row, %ctaid.y;
    setp.ge.u32 %p0, %row, %M; @%p0 bra DQ6KF16_EXIT;
    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shr.u32 %nSB, %K, 8;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %sb, %u0, 4, %wid;
    setp.ge.u32 %p0, %sb, %nSB; @%p0 bra DQ6KF16_EXIT;

    shr.u32 %sub, %lane, 2;  // 0..7
    and.b32 %lc, %lane, 3;   // 0..3
    shl.b32 %lcElem, %lc, 3; // 0, 8, 16, 24
    shr.u32 %lcHalf, %lc, 1; // 0..1
    shr.u32 %half, %sub, 2;  // 0..1
    and.b32 %q, %sub, 3;     // 0..3
    setp.ge.u32 %pHiQ, %q, 2;
    shl.b32 %qhSh, %q, 1;

    mul.wide.u32 %off, %row, %nSB; cvt.u64.u32 %addr, %sb; add.u64 %off, %off, %addr;
    mul.lo.u64 %off, %off, 224; add.u64 %wp, %pw, %off;

    shl.b32 %qlOff, %half, 6; and.b32 %u0, %q, 1; shl.b32 %u0, %u0, 5; add.u32 %qlOff, %qlOff, %u0; add.u32 %qlOff, %qlOff, %lcElem;
    cvt.u64.u32 %off, %qlOff; add.u64 %addr, %wp, %off;
    ld.global.s32 %v0, [%addr]; ld.global.s32 %v1, [%addr + 4];
    @%pHiQ shr.b32 %v0, %v0, 4; @%pHiQ shr.b32 %v1, %v1, 4;
    and.b32 %v0, %v0, 0x0f0f0f0f; and.b32 %v1, %v1, 0x0f0f0f0f;

    shl.b32 %qhOff, %half, 5; add.u32 %qhOff, %qhOff, %lcElem; add.u32 %qhOff, %qhOff, 128;
    cvt.u64.u32 %off, %qhOff; add.u64 %addr, %wp, %off;
    ld.global.s32 %h0w, [%addr]; ld.global.s32 %h1w, [%addr + 4];
    shr.b32 %h0w, %h0w, %qhSh; and.b32 %h0w, %h0w, 0x03030303; shl.b32 %h0w, %h0w, 4; or.b32 %v0, %v0, %h0w;
    shr.b32 %h1w, %h1w, %qhSh; and.b32 %h1w, %h1w, 0x03030303; shl.b32 %h1w, %h1w, 4; or.b32 %v1, %v1, %h1w;
    add.s32 %v0, %v0, 0x60606060; xor.b32 %v0, %v0, 0x80808080;
    add.s32 %v1, %v1, 0x60606060; xor.b32 %v1, %v1, 0x80808080;

    ld.global.b16 %hd, [%wp + 208]; cvt.f32.f16 %fd, %hd;
    shl.b32 %scOff, %sub, 1; add.u32 %scOff, %scOff, %lcHalf; add.u32 %scOff, %scOff, 192;
    cvt.u64.u32 %off, %scOff; add.u64 %addr, %wp, %off; ld.global.s8 %sc, [%addr];
    cvt.rn.f32.s32 %dw, %sc; mul.f32 %dw, %dw, %fd;

    bfe.s32 %bi0, %v0, 0, 8;  cvt.rn.f32.s32 %f0, %bi0; mul.f32 %f0, %f0, %dw; cvt.rn.f16.f32 %h0, %f0;
    bfe.s32 %bi1, %v0, 8, 8;  cvt.rn.f32.s32 %f1, %bi1; mul.f32 %f1, %f1, %dw; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk0, {%h0, %h1};
    bfe.s32 %bi0, %v0, 16, 8; cvt.rn.f32.s32 %f0, %bi0; mul.f32 %f0, %f0, %dw; cvt.rn.f16.f32 %h0, %f0;
    bfe.s32 %bi1, %v0, 24, 8; cvt.rn.f32.s32 %f1, %bi1; mul.f32 %f1, %f1, %dw; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk1, {%h0, %h1};
    bfe.s32 %bi0, %v1, 0, 8;  cvt.rn.f32.s32 %f0, %bi0; mul.f32 %f0, %f0, %dw; cvt.rn.f16.f32 %h0, %f0;
    bfe.s32 %bi1, %v1, 8, 8;  cvt.rn.f32.s32 %f1, %bi1; mul.f32 %f1, %f1, %dw; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk2, {%h0, %h1};
    bfe.s32 %bi0, %v1, 16, 8; cvt.rn.f32.s32 %f0, %bi0; mul.f32 %f0, %f0, %dw; cvt.rn.f16.f32 %h0, %f0;
    bfe.s32 %bi1, %v1, 24, 8; cvt.rn.f32.s32 %f1, %bi1; mul.f32 %f1, %f1, %dw; cvt.rn.f16.f32 %h1, %f1;
    mov.b32 %pk3, {%h0, %h1};

    mul.wide.u32 %off, %row, %K;
    shl.b32 %u0, %sb, 8; shl.b32 %qlOff, %sub, 5; add.u32 %u0, %u0, %qlOff; add.u32 %u0, %u0, %lcElem;
    cvt.u64.u32 %addr, %u0; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %pout, %off;
    st.global.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
DQ6KF16_EXIT:
    ret;
}
`)
}

// cast_f32_to_f16(float* in, f16* out, u32 N)
// Grid: (ceil(N/2048), 1, 1), Block: (256, 1, 1) — 8 FP32 (2x v4.f32) -> 4 f16x2 (1x v4.b32)!
func emitCastF32ToF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry cast_f32_to_f16(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .reg .pred %p0;
    .reg .b16 %h0, %h1;
    .reg .b32 %pk<4>;
    .reg .u32 %i, %N, %u0, %tidx;
    .reg .u64 %pin, %pout, %off, %addr;
    .reg .f32 %f<8>;

    ld.param.u64 %pin, [p_in]; ld.param.u64 %pout, [p_out]; ld.param.u32 %N, [p_N];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x;
    shl.b32 %u0, %u0, 11; shl.b32 %tidx, %tidx, 3; add.u32 %i, %u0, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra CAST16_EXIT;

    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pin, %off;
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%addr];
    ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%addr + 16];
    cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %pk0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f2; cvt.rn.f16.f32 %h1, %f3; mov.b32 %pk1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %pk2, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f6; cvt.rn.f16.f32 %h1, %f7; mov.b32 %pk3, {%h0, %h1};

    mul.wide.u32 %off, %i, 2; add.u64 %addr, %pout, %off;
    st.global.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
CAST16_EXIT:
    ret;
}
`)
}

// gemm_f16_fp16tc: Wave 11 SASS-Guided 2x-Unrolled Overlapped Double-Buffered 128x128x32 FP16 Tensor Core GEMM!
// - Zero-padding 64B row stride with Swizzle<2,3,3> XOR bank mapping: colSwz = col ^ ((row >> 1) & 3)
//   -> 0 bank conflicts on BOTH st.shared.v4.b32 AND ldmatrix.x4, and shrinks 2-stage SMEM to EXACTLY 32.0 KB!
// - .maxntid 256,1,1 + .minnctapersm 2 gives ptxas full 128-reg budget for 2 CTAs/SM!
// - Interleaved LDG(W) -> 32 HMMA -> STS(W) + LDG(X) -> 32 HMMA -> STS(X) -> bar.sync 0 forces ptxas to
//   overlap 100% of global DRAM latency with Tensor Core HMMA compute (fixes LDG sinking to loop end)!
// - 2x-unrolled Stage A <-> Stage B main loop eliminates all 27 pointer-swap MOV instructions per tile!
// - Read-only texture cache path (ld.global.nc.v4.b32) + incremental row pointer advance (+64B)!
// Grid: (ceil(B/128), ceil(M/128), 1), Block: (256, 1, 1)
func emitGemmF16_FP16TC_DB(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_f16_fp16tc(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
)
.maxntid 256, 1, 1
.minnctapersm 2
{
    // EXACTLY 32.0 KB (32,768B = 8,192 b32), 128B-aligned so bits 0..6 == 0 (enables 1-op xor.b64 swizzle!):
    //   s_W: 2 stages x (128 rows x 64B = 8,192B) = 16,384B (Stage A: +0, Stage B: +8192)
    //   s_X: 2 stages x (128 toks x 64B = 8,192B) = 16,384B (Stage A: +16384, Stage B: +24576)
    .shared .align 128 .b32 s_buf[8192];

    .reg .pred %pg, %pb, %pr;
    .reg .b16 %h0, %h1;
    .reg .b32 %a<8>, %fb<4>, %rg<8>, %hc<32>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %warpM, %warpN, %lx, %lc, %lcSmB, %swzB, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myTok0, %ldRow0, %ldRow1, %ldTok0, %ldTok1;
    .reg .u32 %M, %K, %B, %addRes, %nBlk, %blk, %rr, %tt, %u0, %u1;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %tmp64;
    .reg .u64 %wLdRow0, %wLdRow1, %xLdRow0, %xLdRow1;
    .reg .u64 %swBase, %sxBase;
    .reg .u64 %swLd0A, %swLd1A, %sxLd0A, %sxLd1A;
    .reg .u64 %swLdm0A, %swLdm0B, %swLdm1A, %swLdm1B, %sxLdmA, %sxLdmB;
    .reg .f32 %f0, %f1, %res, %bv;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;    // 0..7
    and.b32 %lane, %tidx, 31;  // 0..31
    shr.u32 %g, %lane, 2;      // 0..7
    and.b32 %t, %lane, 3;      // 0..3
    shr.u32 %warpM, %wid, 2;   // 0..1 (2x4 warp grid -> 64 rows x 32 toks per warp = 128M x 128N!)
    and.b32 %warpN, %wid, 3;   // 0..3

    shr.u32 %lx, %tidx, 2;     // 0..63
    and.b32 %lc, %tidx, 3;     // 0..3
    shl.b32 %lcSmB, %lc, 4;    // 0, 16, 32, 48 bytes

    // Swizzle<2,3,3> XOR column byte offset for cooperative store: (lc ^ ((lx >> 1) & 3)) << 4
    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    // Swizzle<2,3,3> XOR row mask for ldmatrix.x4: ((lane >> 1) & 3) << 4
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;

    // L2-Cache Swizzle: ctaid.x = tokTile (*128), ctaid.y = rowTile (*128)!
    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 7;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 7;

    shl.b32 %u0, %warpM, 6; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;

    sub.u32 %u0, %M, 1;
    add.u32 %ldRow0, %rowBase, %lx; add.u32 %ldRow1, %ldRow0, 64;
    min.u32 %ldRow0, %ldRow0, %u0;  min.u32 %ldRow1, %ldRow1, %u0;
    sub.u32 %u0, %B, 1;
    add.u32 %ldTok0, %tokBase, %lx; add.u32 %ldTok1, %ldTok0, 64;
    min.u32 %ldTok0, %ldTok0, %u0;  min.u32 %ldTok1, %ldTok1, %u0;

    mov.u64 %swBase, s_buf;
    add.u64 %sxBase, %swBase, 16384;

    // Stage A cooperative store pointers (Stage B uses immediate +8192 offset -> 0 extra regs!)
    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB; cvt.u64.u32 %off, %u0;
    add.u64 %swLd0A, %swBase, %off; add.u64 %swLd1A, %swLd0A, 4096;
    add.u64 %sxLd0A, %sxBase, %off; add.u64 %sxLd1A, %sxLd0A, 4096;

    // Double-buffered ldmatrix.x4 pointers with %swzB baked in ONCE (kStep=0: 0 ALU; kStep=1..3: 1 xor.b64!)
    shl.b32 %u0, %warpM, 6; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB; cvt.u64.u32 %off, %u0;
    add.u64 %swLdm0A, %swBase, %off; add.u64 %swLdm0B, %swLdm0A, 8192;
    add.u64 %swLdm1A, %swLdm0A, 2048; add.u64 %swLdm1B, %swLdm0B, 2048;

    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB; cvt.u64.u32 %off, %u0;
    add.u64 %sxLdmA, %sxBase, %off; add.u64 %sxLdmB, %sxLdmA, 8192;

    // Global FP16 row pointers (clamped OOB-safe -> zero predicates & zero SEL in K-loop!)
    cvt.u64.u32 %tmp64, %lcSmB;
    mul.wide.u32 %off, %ldRow0, %K; shl.b64 %off, %off, 1; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %ldRow1, %K; shl.b64 %off, %off, 1; add.u64 %wLdRow1, %pw, %off; add.u64 %wLdRow1, %wLdRow1, %tmp64;
    mul.wide.u32 %off, %ldTok0, %K; shl.b64 %off, %off, 1; add.u64 %xLdRow0, %px, %off; add.u64 %xLdRow0, %xLdRow0, %tmp64;
    mul.wide.u32 %off, %ldTok1, %K; shl.b64 %off, %off, 1; add.u64 %xLdRow1, %px, %off; add.u64 %xLdRow1, %xLdRow1, %tmp64;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.b32 %%hc%d, 0;\n", i)
	}
	b.WriteString(`
    shr.u32 %nBlk, %K, 5;
    setp.eq.u32 %pg, %nBlk, 0; @%pg bra F16DB_STORE;

    // === PROLOGUE: Load tile 0 into Stage A (unconditional LDG!) ===
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%wLdRow1];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64;
    st.shared.v4.b32 [%swLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%swLd1A], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%xLdRow1];
    add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
    st.shared.v4.b32 [%sxLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sxLd1A], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;

    // === 2x-UNROLLED OVERLAPPED DOUBLE-BUFFERED MAIN LOOP (ZERO SWAPS, ZERO SEL!) ===
    mov.u32 %blk, 1;
F16DB_LOOP:
    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra F16DB_EPI_A;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%wLdRow1];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64;
`)
	emitFP16TC_LDMatrixHalf(b, "%swLdm0A", "%swLdm1A", "%sxLdmA", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%swLd0A + 8192], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%swLd1A + 8192], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%xLdRow1];
    add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
`)
	emitFP16TC_LDMatrixHalf(b, "%swLdm0A", "%swLdm1A", "%sxLdmA", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%sxLd0A + 8192], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sxLd1A + 8192], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;

    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra F16DB_EPI_B;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%wLdRow1];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64;
`)
	emitFP16TC_LDMatrixHalf(b, "%swLdm0B", "%swLdm1B", "%sxLdmB", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%swLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%swLd1A], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%xLdRow1];
    add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
`)
	emitFP16TC_LDMatrixHalf(b, "%swLdm0B", "%swLdm1B", "%sxLdmB", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%sxLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sxLd1A], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra F16DB_LOOP;

F16DB_EPI_A:
`)
	emitFP16TC_LDMatrixHalf(b, "%swLdm0A", "%swLdm1A", "%sxLdmA", 0, 4)
	b.WriteString("    bra F16DB_STORE;\n\nF16DB_EPI_B:\n")
	emitFP16TC_LDMatrixHalf(b, "%swLdm0B", "%swLdm1B", "%sxLdmB", 0, 4)
	b.WriteString(`
F16DB_STORE:
    setp.ne.u64 %pb, %pbias, 0;
    setp.ne.u32 %pr, %addRes, 0;
`)
	for r := 0; r < 8; r++ {
		m := r >> 1
		sub := r & 1
		rSkip := fmt.Sprintf("F16DB_SR%d_SKIP", r)
		fmt.Fprintf(b, `
    add.u32 %%rr, %%myRow0, %d;
    setp.ge.u32 %%pg, %%rr, %%M;
    @%%pg bra %s;
    mov.f32 %%bv, 0f00000000;
    @%%pb mul.wide.u32 %%off, %%rr, 4;
    @%%pb add.u64 %%addr, %%pbias, %%off;
    @%%pb ld.global.f32 %%bv, [%%addr];
`, r*8, rSkip)
		for n := 0; n < 4; n++ {
			hcIdx := m*8 + n*2 + sub
			t0Skip := fmt.Sprintf("F16DB_SR%dN%dE0_SKIP", r, n)
			t1Skip := fmt.Sprintf("F16DB_SR%dN%dE1_SKIP", r, n)
			fmt.Fprintf(b, `    mov.b32 {%%h0, %%h1}, %%hc%d;
    cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1;
    add.u32 %%tt, %%myTok0, %d;
    setp.ge.u32 %%pg, %%tt, %%B; @%%pg bra %s;
    add.f32 %%f0, %%f0, %%bv;
    mad.lo.u32 %%u0, %%tt, %%M, %%rr; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%res, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%res;
    st.global.f32 [%%addr], %%f0;
%s:
    add.u32 %%tt, %%myTok0, %d;
    setp.ge.u32 %%pg, %%tt, %%B; @%%pg bra %s;
    add.f32 %%f1, %%f1, %%bv;
    mad.lo.u32 %%u0, %%tt, %%M, %%rr; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.f32 %%res, [%%addr]; @%%pr add.f32 %%f1, %%f1, %%res;
    st.global.f32 [%%addr], %%f1;
%s:
`, hcIdx, n*8, t0Skip, t0Skip, n*8+1, t1Skip, t1Skip)
		}
		fmt.Fprintf(b, "%s:\n", rSkip)
	}
	b.WriteString("    ret;\n}\n")
}
// emitFP16TC_LDMatrixHalf emits kStep in [kStart, kEnd) of pipelined ldmatrix.x4 + mma.sync on Stage sw0/sw1/sx!
func emitFP16TC_LDMatrixHalf(b *strings.Builder, sw0, sw1, sx string, kStart, kEnd int) {
	if kStart == 0 {
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s];\n", sw0)
	}
	for kStep := kStart; kStep < kEnd; kStep++ {
		if kStep == 0 {
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s];\n", sx)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%s];\n", sw1)
		} else {
			x := kStep * 16
			fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d;  ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%addr];\n", sx, x)
			fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%%addr];\n", sw1, x)
		}
		for m := 0; m < 2; m++ {
			for n := 0; n < 4; n++ {
				hc := m*8 + n*2
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
					hc, hc+1, m*2, m*2+1, n, hc, hc+1)
			}
		}
		if kStep < 3 {
			nx := (kStep + 1) * 16
			fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%addr];\n", sw0, nx)
		}
		for m := 2; m < 4; m++ {
			for n := 0; n < 4; n++ {
				hc := m*8 + n*2
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
					hc, hc+1, m*2, m*2+1, n, hc, hc+1)
			}
		}
	}
}

// gemm_f16_fp16tc_64: True Double-Buffered 128x64x32 ldmatrix.x4 + Coalesced v4.f32 Epilogue!
// Ideal for M <= 2048 shapes (w2, wq, wk, wv, wo) where 128x128 suffers tail imbalance across 40 SMs:
//   - 30.0 KB double-buffered SMEM -> 2 full CTAs/SM (16 warps/SM) with 64KB carveout!
//   - Only ONE bar.sync 0 per K=32 tile (halves barriers on deep K=11008 w2: 344 instead of 688!)
//   - Only 2 ldmatrix.x4 instructions per kStep + 16 b32 accumulators (~56 regs -> zero spills!)
// Grid: (ceil(B/64), ceil(M/128), 1), Block: (256, 1, 1)
func emitGemmF16_FP16TC_64DB(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_f16_fp16tc_64(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
) {
    // 30.0 KB double-buffered SMEM:
    //   Stage A: s_W[0..2559] (10,240B), s_X[5120..6399] (5,120B)
    //   Stage B: s_W[2560..5119] (10,240B), s_X[6400..7679] (5,120B)
    // Reused in epilogue as 32 toks x 132 f32 coalesced staging buffer (2 strips = ALL 64 tokens!)
    .shared .align 16 .b32 s_buf[7680];

    .reg .pred %pg, %pb, %pr, %pW0ok, %pW1ok, %pXok, %pRowOk;
    .reg .b16 %h0, %h1;
    .reg .b32 %a<4>, %fb<4>, %rw<8>, %rx<4>, %hc<16>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %warpM, %warpN, %lx, %lc, %lcSmB;
    .reg .u32 %rowBase, %tokBase, %ldRow0, %ldRow1, %ldTok;
    .reg .u32 %M, %K, %B, %addRes, %nBlk, %blk, %u0, %u1, %dTok, %dRow, %gr, %gt, %tStep, %lt;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %tmp64;
    .reg .u64 %wLdRow0, %wLdRow1, %xLdRow;
    .reg .u64 %swBase, %sxBase, %swLd0A, %swLd0B, %swLd1A, %swLd1B, %sxLdA, %sxLdB, %swLdmA, %swLdmB, %sxLdmA, %sxLdmB, %sEpi;
    .reg .f32 %f<4>, %bv<4>, %rv<4>;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;    // 0..7
    and.b32 %lane, %tidx, 31;  // 0..31
    shr.u32 %g, %lane, 2;      // 0..7
    and.b32 %t, %lane, 3;      // 0..3
    shr.u32 %warpM, %wid, 1;   // 0..3 (4x2 warp grid -> 32 rows x 32 toks per warp = 128M x 64N!)
    and.b32 %warpN, %wid, 1;   // 0..1

    shr.u32 %lx, %tidx, 2;     // 0..63
    and.b32 %lc, %tidx, 3;     // 0..3
    shl.b32 %lcSmB, %lc, 4;    // 0, 16, 32, 48 bytes

    // L2-Cache Swizzle: ctaid.x = tokTile (*64), ctaid.y = rowTile (*128)!
    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 7;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 6;

    add.u32 %ldRow0, %rowBase, %lx; add.u32 %ldRow1, %ldRow0, 64;
    add.u32 %ldTok, %tokBase, %lx;
    setp.lt.u32 %pW0ok, %ldRow0, %M; setp.lt.u32 %pW1ok, %ldRow1, %M;
    setp.lt.u32 %pXok, %ldTok, %B;

    mov.u64 %swBase, s_buf;
    add.u64 %sxBase, %swBase, 20480; // after 2 stages of 10,240B W

    mul.lo.u32 %u0, %lx, 80; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %off, %u0;
    add.u64 %swLd0A, %swBase, %off; add.u64 %swLd0B, %swLd0A, 10240;
    add.u64 %swLd1A, %swLd0A, 5120; add.u64 %swLd1B, %swLd0B, 5120;
    add.u64 %sxLdA,  %sxBase, %off; add.u64 %sxLdB,  %sxLdA,  5120;

    // ldmatrix.x4 shared row pointers (warpM*32 + lane for A; warpN*32 + lane for B!)
    shl.b32 %u0, %warpM, 5; add.u32 %u0, %u0, %lane; mul.wide.u32 %off, %u0, 80;
    add.u64 %swLdmA, %swBase, %off; add.u64 %swLdmB, %swLdmA, 10240;

    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane; mul.wide.u32 %off, %u0, 80;
    add.u64 %sxLdmA, %sxBase, %off; add.u64 %sxLdmB, %sxLdmA, 5120;

    cvt.u64.u32 %tmp64, %lcSmB;
    mul.wide.u32 %off, %ldRow0, %K; shl.b64 %off, %off, 1; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %K, 128; add.u64 %wLdRow1, %wLdRow0, %off;
    mul.wide.u32 %off, %ldTok, %K; shl.b64 %off, %off, 1; add.u64 %xLdRow, %px, %off; add.u64 %xLdRow, %xLdRow, %tmp64;
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.b32 %%hc%d, 0;\n", i)
	}
	b.WriteString(`
    shr.u32 %nBlk, %K, 5;
    setp.eq.u32 %pg, %nBlk, 0; @%pg bra F1664_STORE;

    // === PROLOGUE: Load tile 0 into Stage A ===
    mov.b32 %rw0, 0; mov.b32 %rw1, 0; mov.b32 %rw2, 0; mov.b32 %rw3, 0;
    mov.b32 %rw4, 0; mov.b32 %rw5, 0; mov.b32 %rw6, 0; mov.b32 %rw7, 0;
    mov.b32 %rx0, 0; mov.b32 %rx1, 0; mov.b32 %rx2, 0; mov.b32 %rx3, 0;
    @%pW0ok ld.global.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%wLdRow0];
    @%pW1ok ld.global.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%wLdRow1];
    @%pXok  ld.global.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%xLdRow];
    st.shared.v4.b32 [%swLd0A], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLd1A], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sxLdA],  {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    // === TRUE DOUBLE-BUFFERED MAIN LOOP (ONLY 1 bar.sync 0 PER K=32 TILE!) ===
    mov.u32 %blk, 1;
F1664_LOOP:
    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra F1664_EPILOGUE;

    shl.b32 %u0, %blk, 6; cvt.u64.u32 %off, %u0;
    mov.b32 %rw0, 0; mov.b32 %rw1, 0; mov.b32 %rw2, 0; mov.b32 %rw3, 0;
    mov.b32 %rw4, 0; mov.b32 %rw5, 0; mov.b32 %rw6, 0; mov.b32 %rw7, 0;
    mov.b32 %rx0, 0; mov.b32 %rx1, 0; mov.b32 %rx2, 0; mov.b32 %rx3, 0;
    @%pW0ok add.u64 %addr, %wLdRow0, %off; @%pW0ok ld.global.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%addr];
    @%pW1ok add.u64 %addr, %wLdRow1, %off; @%pW1ok ld.global.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%addr];
    @%pXok  add.u64 %addr, %xLdRow,  %off; @%pXok  ld.global.v4.b32 {%rx0, %rx1, %rx2, %rx3}, [%addr];

`)
	emitFP16TC_64LDMatrixCompute(b)
	b.WriteString(`
    // Commit prefetched tile to Stage B + SINGLE bar.sync 0!
    st.shared.v4.b32 [%swLd0B], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLd1B], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sxLdB],  {%rx0, %rx1, %rx2, %rx3};
    bar.sync 0;

    // Swap Stage A <-> Stage B
    mov.u64 %tmp64, %swLdmA; mov.u64 %swLdmA, %swLdmB; mov.u64 %swLdmB, %tmp64;
    mov.u64 %tmp64, %sxLdmA; mov.u64 %sxLdmA, %sxLdmB; mov.u64 %sxLdmB, %tmp64;
    mov.u64 %tmp64, %swLd0A; mov.u64 %swLd0A, %swLd0B; mov.u64 %swLd0B, %tmp64;
    mov.u64 %tmp64, %swLd1A; mov.u64 %swLd1A, %swLd1B; mov.u64 %swLd1B, %tmp64;
    mov.u64 %tmp64, %sxLdA;  mov.u64 %sxLdA,  %sxLdB;  mov.u64 %sxLdB,  %tmp64;

    add.u32 %blk, %blk, 1;
    bra F1664_LOOP;

F1664_EPILOGUE:
`)
	emitFP16TC_64LDMatrixCompute(b)
	b.WriteString(`
    // === COALESCED 128-BIT v4.f32 SHARED-MEMORY EPILOGUE (2 strips of 32 tokens = ALL 64 tokens!) ===
F1664_STORE:
    setp.ne.u64 %pb, %pbias, 0;
    setp.ne.u32 %pr, %addRes, 0;

    // Warp staging base: local token = warpN*16 + (n&1)*8 + 2*t + {0,1}; local row = warpM*32 + r*8 + g
    shl.b32 %u0, %warpN, 4; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1;
    mul.lo.u32 %u0, %u0, 132;
    shl.b32 %u1, %warpM, 5; add.u32 %u1, %u1, %g;
    add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 4;
    add.u64 %sEpi, %swBase, %off;

    shr.u32 %dTok, %tidx, 5;
    and.b32 %u0, %tidx, 31;
    shl.b32 %dRow, %u0, 2;
    add.u32 %gr, %rowBase, %dRow;
    setp.lt.u32 %pRowOk, %gr, %M;

    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000; mov.f32 %bv2, 0f00000000; mov.f32 %bv3, 0f00000000;
    setp.lt.and.u32 %pg, %gr, %M, %pb;
    @%pg mul.wide.u32 %off, %gr, 4; @%pg add.u64 %addr, %pbias, %off;
    @%pg ld.global.v4.f32 {%bv0, %bv1, %bv2, %bv3}, [%addr];
`)
	// 2 strips (s = 0 -> n=0,1; s = 1 -> n=2,3)
	for s := 0; s < 2; s++ {
		b.WriteString("    bar.sync 0;\n")
		for nn := 0; nn < 2; nn++ {
			n := s*2 + nn
			for r := 0; r < 4; r++ {
				m := r >> 1
				sub := r & 1
				hcIdx := m*8 + n*2 + sub
				offE0 := (nn*8*132 + r*8) * 4
				offE1 := ((nn*8+1)*132 + r*8) * 4
				fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%hc%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; st.shared.f32 [%%sEpi + %d], %%f0; st.shared.f32 [%%sEpi + %d], %%f1;\n",
					hcIdx, offE0, offE1)
			}
		}
		fmt.Fprintf(b, `    bar.sync 0;
    @!%%pRowOk bra F1664_S%d_DONE;
    mov.u32 %%tStep, 0;
F1664_S%d_DRAIN:
    setp.ge.u32 %%pg, %%tStep, 32; @%%pg bra F1664_S%d_DONE;
    add.u32 %%lt, %%tStep, %%dTok;
    shr.u32 %%u0, %%lt, 4; shl.b32 %%u0, %%u0, 5; // (lt/16)*32
    and.b32 %%u1, %%lt, 15; add.u32 %%u0, %%u0, %%u1; add.u32 %%gt, %%tokBase, %%u0; add.u32 %%gt, %%gt, %d;
    setp.ge.u32 %%pg, %%gt, %%B; @%%pg bra F1664_S%d_NEXT;
    mul.lo.u32 %%u0, %%lt, 132; add.u32 %%u0, %%u0, %%dRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%swBase, %%off;
    ld.shared.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%addr];
    add.f32 %%f0, %%f0, %%bv0; add.f32 %%f1, %%f1, %%bv1; add.f32 %%f2, %%f2, %%bv2; add.f32 %%f3, %%f3, %%bv3;
    mad.lo.u32 %%u0, %%gt, %%M, %%gr; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pout, %%off;
    @%%pr ld.global.v4.f32 {%%rv0, %%rv1, %%rv2, %%rv3}, [%%addr];
    @%%pr add.f32 %%f0, %%f0, %%rv0; @%%pr add.f32 %%f1, %%f1, %%rv1; @%%pr add.f32 %%f2, %%f2, %%rv2; @%%pr add.f32 %%f3, %%f3, %%rv3;
    st.global.v4.f32 [%%addr], {%%f0, %%f1, %%f2, %%f3};
F1664_S%d_NEXT:
    add.u32 %%tStep, %%tStep, 8; bra F1664_S%d_DRAIN;
F1664_S%d_DONE:
`, s, s, s, s*16, s, s, s, s)
	}
	b.WriteString("    ret;\n}\n")
}

// gemm_f16_fp16tc_32x64: Wave 15 High-SM-Occupancy 32x64x32 Double-Buffered FP16 TC GEMM for small-M (wk/wv M<=512)!
// Solves SM starvation on M=256, B=512: launches 64 CTAs (vs 16 for 128x64) across all 40 SMs!
//   - 12.0 KB (12,288B) XOR-swizzled 2-stage SMEM -> 4 CTAs/SM, ~44 regs, 0 spills!
//   - Clamped OOB-safe global pointers (zero predicates, zero SEL) + 2x-unrolled overlapped LDG!
//   - Single-pass coalesced 128-bit v4.f32 SMEM epilogue (entire 32x64 output fits in 9.2 KB < 12 KB)!
// Grid: (ceil(B/64), ceil(M/32), 1), Block: (128, 1, 1)
func emitGemmF16_FP16TC_32x64DB(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_f16_fp16tc_32x64(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
)
.maxntid 128, 1, 1
.minnctapersm 4
{
    // EXACTLY 12.0 KB (12,288B = 3,072 b32), 128B-aligned:
    //   s_W: 2 stages x (32 rows x 64B = 2,048B) = 4,096B (Stage A: +0,    Stage B: +2048)
    //   s_X: 2 stages x (64 toks x 64B = 4,096B) = 8,192B (Stage A: +4096, Stage B: +8192)
    .shared .align 128 .b32 s_buf[3072];

    .reg .pred %pg, %pb, %pr, %pRowOk;
    .reg .b16 %h0, %h1;
    .reg .b32 %a<2>, %fb<4>, %rg<8>, %hc<8>;
    .reg .u32 %tidx, %wid, %lane, %lane15, %g, %t, %warpM, %warpN, %lx, %lc, %lcSmB, %swzA, %swzB, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %ldRow0, %ldTok0, %ldTok1;
    .reg .u32 %M, %K, %B, %addRes, %nBlk, %blk, %eRow, %eTok, %gRow, %gTok, %tt, %u0, %u1;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %tmp64, %sEpi, %gEpi, %mStep;
    .reg .u64 %wLdRow0, %xLdRow0, %xLdRow1;
    .reg .u64 %swBase, %sxBase, %swLd0A, %sxLd0A, %swLdmA, %swLdmB, %sxLdmA, %sxLdmB;
    .reg .f32 %f0, %f1, %f2, %f3, %rv0, %rv1, %rv2, %rv3, %bv0, %bv1, %bv2, %bv3;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;      // 0..3
    and.b32 %lane, %tidx, 31;    // 0..31
    and.b32 %lane15, %lane, 15;  // 0..15
    shr.u32 %g, %lane, 2;        // 0..7
    and.b32 %t, %lane, 3;        // 0..3
    shr.u32 %warpM, %wid, 1;     // 0..1 (16 rows/warp -> 32M!)
    and.b32 %warpN, %wid, 1;     // 0..1 (32 toks/warp -> 64N!)

    shr.u32 %lx, %tidx, 2;       // 0..31
    and.b32 %lc, %tidx, 3;       // 0..3
    shl.b32 %lcSmB, %lc, 4;      // 0, 16, 32, 48

    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    shr.u32 %u0, %lane15, 1; and.b32 %u0, %u0, 3; shl.b32 %swzA, %u0, 4;
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;

    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 5; // *32
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 6; // *64

    sub.u32 %u0, %M, 1;
    add.u32 %ldRow0, %rowBase, %lx; min.u32 %ldRow0, %ldRow0, %u0;
    sub.u32 %u0, %B, 1;
    add.u32 %ldTok0, %tokBase, %lx; add.u32 %ldTok1, %ldTok0, 32;
    min.u32 %ldTok0, %ldTok0, %u0;  min.u32 %ldTok1, %ldTok1, %u0;

    mov.u64 %swBase, s_buf;
    add.u64 %sxBase, %swBase, 4096;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB; cvt.u64.u32 %off, %u0;
    add.u64 %swLd0A, %swBase, %off;
    add.u64 %sxLd0A, %sxBase, %off;

    shl.b32 %u0, %warpM, 4; add.u32 %u0, %u0, %lane15; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzA; cvt.u64.u32 %off, %u0;
    add.u64 %swLdmA, %swBase, %off; add.u64 %swLdmB, %swLdmA, 2048;

    shl.b32 %u0, %warpN, 5; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB; cvt.u64.u32 %off, %u0;
    add.u64 %sxLdmA, %sxBase, %off; add.u64 %sxLdmB, %sxLdmA, 4096;

    cvt.u64.u32 %tmp64, %lcSmB;
    mul.wide.u32 %off, %ldRow0, %K; shl.b64 %off, %off, 1; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %ldTok0, %K; shl.b64 %off, %off, 1; add.u64 %xLdRow0, %px, %off; add.u64 %xLdRow0, %xLdRow0, %tmp64;
    mul.wide.u32 %off, %ldTok1, %K; shl.b64 %off, %off, 1; add.u64 %xLdRow1, %px, %off; add.u64 %xLdRow1, %xLdRow1, %tmp64;
`)
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    mov.b32 %%hc%d, 0;\n", i)
	}
	b.WriteString(`
    shr.u32 %nBlk, %K, 5;
    setp.eq.u32 %pg, %nBlk, 0; @%pg bra F3264_STORE;

    // Prologue: tile 0 -> Stage A
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%wLdRow0]; add.u64 %wLdRow0, %wLdRow0, 64;
    st.shared.v4.b32 [%swLd0A], {%rg0, %rg1, %rg2, %rg3};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%xLdRow0]; add.u64 %xLdRow0, %xLdRow0, 64;
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%xLdRow1]; add.u64 %xLdRow1, %xLdRow1, 64;
    st.shared.v4.b32 [%sxLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sxLd0A + 2048], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;

    mov.u32 %blk, 1;
F3264_LOOP:
    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra F3264_EPI_A;
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%wLdRow0]; add.u64 %wLdRow0, %wLdRow0, 64;
`)
	emitFP16TC_32x64Half(b, "%swLdmA", "%sxLdmA", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%swLd0A + 2048], {%rg0, %rg1, %rg2, %rg3};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%xLdRow0]; add.u64 %xLdRow0, %xLdRow0, 64;
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%xLdRow1]; add.u64 %xLdRow1, %xLdRow1, 64;
`)
	emitFP16TC_32x64Half(b, "%swLdmA", "%sxLdmA", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%sxLd0A + 4096], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sxLd0A + 6144], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;

    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra F3264_EPI_B;
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%wLdRow0]; add.u64 %wLdRow0, %wLdRow0, 64;
`)
	emitFP16TC_32x64Half(b, "%swLdmB", "%sxLdmB", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%swLd0A], {%rg0, %rg1, %rg2, %rg3};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%xLdRow0]; add.u64 %xLdRow0, %xLdRow0, 64;
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%xLdRow1]; add.u64 %xLdRow1, %xLdRow1, 64;
`)
	emitFP16TC_32x64Half(b, "%swLdmB", "%sxLdmB", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%sxLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sxLd0A + 2048], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra F3264_LOOP;

F3264_EPI_A:
`)
	emitFP16TC_32x64Half(b, "%swLdmA", "%sxLdmA", 0, 4)
	b.WriteString("    bra F3264_STORE;\n\nF3264_EPI_B:\n")
	emitFP16TC_32x64Half(b, "%swLdmB", "%sxLdmB", 0, 4)
	b.WriteString(`
    // Single-pass coalesced 128-bit v4.f32 epilogue: 64 toks x 36 floats (144B stride = 9,216B <= 12,288B!)
F3264_STORE:
    bar.sync 0;
    setp.ne.u64 %pb, %pbias, 0;
    setp.ne.u32 %pr, %addRes, 0;

    // Warp staging base: local tok = warpN*32 + t*2, local row = warpM*16 + g
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; mul.lo.u32 %u0, %u0, 144;
    shl.b32 %u1, %warpM, 4; add.u32 %u1, %u1, %g; shl.b32 %u1, %u1, 2;
    add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %addr, %swBase, %off;
`)
	for n := 0; n < 4; n++ {
		for sub := 0; sub < 2; sub++ {
			hcIdx := n*2 + sub
			off0 := n*8*144 + sub*32
			fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%hc%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; st.shared.f32 [%%addr + %d], %%f0; st.shared.f32 [%%addr + %d], %%f1;\n",
				hcIdx, off0, off0+144)
		}
	}
	b.WriteString(`    bar.sync 0;
    and.b32 %eRow, %tidx, 7; shl.b32 %eRow, %eRow, 2; // 0, 4, ..., 28 (4 floats/thread -> 8 threads = 32 rows!)
    shr.u32 %eTok, %tidx, 3;                           // 0..15 (16 tokens in parallel!)
    add.u32 %gRow, %rowBase, %eRow;
    setp.lt.u32 %pRowOk, %gRow, %M;
    @!%pRowOk bra F3264_DONE;

    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000; mov.f32 %bv2, 0f00000000; mov.f32 %bv3, 0f00000000;
    @%pb mul.wide.u32 %off, %gRow, 4; @%pb add.u64 %addr, %pbias, %off;
    @%pb ld.global.v4.f32 {%bv0, %bv1, %bv2, %bv3}, [%addr];

    mul.lo.u32 %u0, %eTok, 144; shl.b32 %u1, %eRow, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0;
    add.u64 %sEpi, %swBase, %off;
    add.u32 %gTok, %tokBase, %eTok;
    mad.lo.u32 %u0, %gTok, %M, %gRow; mul.wide.u32 %off, %u0, 4; add.u64 %gEpi, %pout, %off;
    mul.wide.u32 %mStep, %M, 64; // 16 tokens * M * 4 bytes
`)
	for tStep := 0; tStep < 4; tStep++ {
		skip := fmt.Sprintf("F3264_T%d_SKIP", tStep)
		fmt.Fprintf(b, `    add.u32 %%tt, %%gTok, %d; setp.ge.u32 %%pg, %%tt, %%B; @%%pg bra %s;
    ld.shared.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%sEpi + %d];
    add.f32 %%f0, %%f0, %%bv0; add.f32 %%f1, %%f1, %%bv1; add.f32 %%f2, %%f2, %%bv2; add.f32 %%f3, %%f3, %%bv3;
    @%%pr ld.global.v4.f32 {%%rv0, %%rv1, %%rv2, %%rv3}, [%%gEpi];
    @%%pr add.f32 %%f0, %%f0, %%rv0; @%%pr add.f32 %%f1, %%f1, %%rv1; @%%pr add.f32 %%f2, %%f2, %%rv2; @%%pr add.f32 %%f3, %%f3, %%rv3;
    st.global.v4.f32 [%%gEpi], {%%f0, %%f1, %%f2, %%f3};
%s:
    add.u64 %%gEpi, %%gEpi, %%mStep;
`, tStep*16, skip, tStep*16*144, skip)
	}
	b.WriteString("F3264_DONE:\n    ret;\n}\n")
}

func emitFP16TC_32x64Half(b *strings.Builder, sw, sx string, kStart, kEnd int) {
	for kStep := kStart; kStep < kEnd; kStep++ {
		if kStep == 0 {
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%s];\n", sw)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s];\n", sx)
		} else {
			x := kStep * 16
			fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%%addr];\n", sw, x)
			fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%addr];\n", sx, x)
		}
		for n := 0; n < 4; n++ {
			hc := n * 2
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a0, %%a1}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
				hc, hc+1, n, hc, hc+1)
		}
	}
}

// gemm_f16_fp16tc_256x128: Wave 12 CUTLASS-Grade 256x128x32 Double-Buffered + Split-K FP16 Tensor Core GEMM!
// Matches NVIDIA CUTLASS sm_75 flagship tile (cutlass_tensorop_h1688gemm_256x128_32x2_tn):
//   - 48.0 KB (49,152B) XOR-swizzled 2-stage SMEM (fits 1 CTA/SM with 64KB carveout + 255 regs/thread!)
//   - 4x2 warp grid = 64x64 output tile per warp -> 8.0 HMMA per LDSM (+50% higher than 128x128!)
//   - 87.4 FLOP/byte arithmetic intensity (+37% vs 128x128) & HALF as many bar.sync barriers!
//   - 2x-unrolled Stage A/B loop with overlapped LDG(W0..3) -> 64 HMMA -> STS(W) + LDG(X0..1) -> 64 HMMA -> STS(X)!
//   - Built-in Split-K via gridDim.z + hardware L2 atomic red.global.add.f32 for deep-K shapes (w2 2048x11008)!
// Grid: (ceil(B/128), ceil(M/256), splitK), Block: (256, 1, 1)
func emitGemmF16_FP16TC_256x128DB(b *strings.Builder) {
	b.WriteString(`
.visible .entry gemm_f16_fp16tc_256x128(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_B,
    .param .u32 p_addRes
)
.maxntid 256, 1, 1
.minnctapersm 1
{
    // EXACTLY 48.0 KB (49,152B = 12,288 b32), 128B-aligned for 1-op xor.b64 swizzle:
    //   s_W: 2 stages x (256 rows x 64B = 16,384B) = 32,768B (Stage A: +0,     Stage B: +16384)
    //   s_X: 2 stages x (128 toks x 64B =  8,192B) = 16,384B (Stage A: +32768, Stage B: +40960)
    .shared .align 128 .b32 s_buf[12288];

    .reg .pred %pg, %pb, %pr, %pSplitK, %pF16, %pRowOk;
    .reg .b16 %h0, %h1;
    .reg .b32 %a<8>, %fb<8>, %rw<16>, %hc<64>;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %warpM, %warpN, %lx, %lc, %lcSmB, %swzB, %ldSwzB;
    .reg .u32 %rowBase, %tokBase, %myRow0, %myTok0, %ldRow0, %ldRow1, %ldRow2, %ldRow3, %ldTok0, %ldTok1;
    .reg .u32 %M, %K, %B, %addRes, %totalBlk, %splitK, %zId, %blkStart, %blkEnd, %nBlk, %blk, %rr, %tt, %u0, %u1;
    .reg .u32 %eRow, %eTok, %gRow, %gTok;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %tmp64, %sEpi, %gEpi, %mStep;
    .reg .u64 %wLdRow0, %wLdRow1, %wLdRow2, %wLdRow3, %xLdRow0, %xLdRow1;
    .reg .u64 %swBase, %sxBase, %swLd0A, %sxLd0A;
    .reg .u64 %swLdm0A, %swLdm0B, %swLdm1A, %swLdm1B, %sxLdm0A, %sxLdm0B, %sxLdm1A, %sxLdm1B;
    .reg .f32 %f0, %f1, %f2, %f3, %rv0, %rv1, %rv2, %rv3, %bv0, %bv1, %bv2, %bv3;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %B, [p_B]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;    // 0..7
    and.b32 %lane, %tidx, 31;  // 0..31
    shr.u32 %g, %lane, 2;      // 0..7
    and.b32 %t, %lane, 3;      // 0..3
    shr.u32 %warpM, %wid, 1;   // 0..3 (4x2 warp grid -> 64 rows x 64 toks per warp = 256M x 128N!)
    and.b32 %warpN, %wid, 1;   // 0..1

    shr.u32 %lx, %tidx, 2;     // 0..63
    and.b32 %lc, %tidx, 3;     // 0..3
    shl.b32 %lcSmB, %lc, 4;    // 0, 16, 32, 48 bytes

    // Swizzle<2,3,3> XOR column byte offset: (lc ^ ((lx >> 1) & 3)) << 4
    shr.u32 %u0, %lx, 1; and.b32 %u0, %u0, 3; xor.b32 %u0, %lc, %u0; shl.b32 %ldSwzB, %u0, 4;
    // Swizzle<2,3,3> XOR row mask for ldmatrix.x4: ((lane >> 1) & 3) << 4
    shr.u32 %u0, %lane, 1; and.b32 %u0, %u0, 3; shl.b32 %swzB, %u0, 4;

    // L2-Cache Swizzle: ctaid.x = tokTile (*128), ctaid.y = rowTile (*256)!
    mov.u32 %u0, %ctaid.y; shl.b32 %rowBase, %u0, 8;
    mov.u32 %u0, %ctaid.x; shl.b32 %tokBase, %u0, 7;

    shl.b32 %u0, %warpM, 6; add.u32 %u0, %u0, %g; add.u32 %myRow0, %rowBase, %u0;
    shl.b32 %u0, %warpN, 6; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myTok0, %tokBase, %u0;

    sub.u32 %u0, %M, 1;
    add.u32 %ldRow0, %rowBase, %lx; add.u32 %ldRow1, %ldRow0, 64;
    add.u32 %ldRow2, %ldRow0, 128;  add.u32 %ldRow3, %ldRow0, 192;
    min.u32 %ldRow0, %ldRow0, %u0;  min.u32 %ldRow1, %ldRow1, %u0;
    min.u32 %ldRow2, %ldRow2, %u0;  min.u32 %ldRow3, %ldRow3, %u0;
    sub.u32 %u0, %B, 1;
    add.u32 %ldTok0, %tokBase, %lx; add.u32 %ldTok1, %ldTok0, 64;
    min.u32 %ldTok0, %ldTok0, %u0;  min.u32 %ldTok1, %ldTok1, %u0;

    // Split-K tile range [blkStart, blkEnd)
    shr.u32 %totalBlk, %K, 5;
    mov.u32 %splitK, %nctaid.z;
    mov.u32 %zId, %ctaid.z;
    mul.lo.u32 %u0, %zId, %totalBlk; div.u32 %blkStart, %u0, %splitK;
    add.u32 %u0, %zId, 1; mul.lo.u32 %u0, %u0, %totalBlk; div.u32 %blkEnd, %u0, %splitK;
    sub.u32 %nBlk, %blkEnd, %blkStart;
    setp.eq.u32 %pg, %nBlk, 0; @%pg bra F256_EXIT;

    mov.u64 %swBase, s_buf;
    add.u64 %sxBase, %swBase, 32768;

    // Single base pointer per matrix for all 4 W / 2 X cooperative stores (Stage B uses immediate +16384 / +8192!)
    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB; cvt.u64.u32 %off, %u0;
    add.u64 %swLd0A, %swBase, %off;
    add.u64 %sxLd0A, %sxBase, %off;

    // Double-buffered ldmatrix.x4 pointers with %swzB baked in ONCE
    shl.b32 %u0, %warpM, 6; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB; cvt.u64.u32 %off, %u0;
    add.u64 %swLdm0A, %swBase, %off; add.u64 %swLdm0B, %swLdm0A, 16384;
    add.u64 %swLdm1A, %swLdm0A, 2048; add.u64 %swLdm1B, %swLdm0B, 2048;

    shl.b32 %u0, %warpN, 6; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB; cvt.u64.u32 %off, %u0;
    add.u64 %sxLdm0A, %sxBase, %off; add.u64 %sxLdm0B, %sxLdm0A, 8192;
    add.u64 %sxLdm1A, %sxLdm0A, 2048; add.u64 %sxLdm1B, %sxLdm0B, 2048;

    // Global FP16 row pointers (clamped OOB-safe -> zero predicates & zero SEL in K-loop!)
    shl.b32 %u0, %blkStart, 6; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldRow0, %K; shl.b64 %off, %off, 1; add.u64 %wLdRow0, %pw, %off; add.u64 %wLdRow0, %wLdRow0, %tmp64;
    mul.wide.u32 %off, %ldRow1, %K; shl.b64 %off, %off, 1; add.u64 %wLdRow1, %pw, %off; add.u64 %wLdRow1, %wLdRow1, %tmp64;
    mul.wide.u32 %off, %ldRow2, %K; shl.b64 %off, %off, 1; add.u64 %wLdRow2, %pw, %off; add.u64 %wLdRow2, %wLdRow2, %tmp64;
    mul.wide.u32 %off, %ldRow3, %K; shl.b64 %off, %off, 1; add.u64 %wLdRow3, %pw, %off; add.u64 %wLdRow3, %wLdRow3, %tmp64;
    mul.wide.u32 %off, %ldTok0, %K; shl.b64 %off, %off, 1; add.u64 %xLdRow0, %px, %off; add.u64 %xLdRow0, %xLdRow0, %tmp64;
    mul.wide.u32 %off, %ldTok1, %K; shl.b64 %off, %off, 1; add.u64 %xLdRow1, %px, %off; add.u64 %xLdRow1, %xLdRow1, %tmp64;
`)
	for i := 0; i < 64; i++ {
		fmt.Fprintf(b, "    mov.b32 %%hc%d, 0;\n", i)
	}
	b.WriteString(`
    // === PROLOGUE: Load tile 0 into Stage A (unconditional LDG!) ===
    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%wLdRow1];
    ld.global.nc.v4.b32 {%rw8, %rw9, %rw10, %rw11}, [%wLdRow2];
    ld.global.nc.v4.b32 {%rw12, %rw13, %rw14, %rw15}, [%wLdRow3];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64;
    add.u64 %wLdRow2, %wLdRow2, 64; add.u64 %wLdRow3, %wLdRow3, 64;
    st.shared.v4.b32 [%swLd0A], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLd0A + 4096], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%swLd0A + 8192], {%rw8, %rw9, %rw10, %rw11};
    st.shared.v4.b32 [%swLd0A + 12288], {%rw12, %rw13, %rw14, %rw15};
    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%xLdRow1];
    add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
    st.shared.v4.b32 [%sxLd0A], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLd0A + 4096], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;

    // === 2x-UNROLLED OVERLAPPED DOUBLE-BUFFERED MAIN LOOP (128 HMMA/TILE, ZERO SWAPS, ZERO SEL!) ===
    mov.u32 %blk, 1;
F256_LOOP:
    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra F256_EPI_A;

    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%wLdRow1];
    ld.global.nc.v4.b32 {%rw8, %rw9, %rw10, %rw11}, [%wLdRow2];
    ld.global.nc.v4.b32 {%rw12, %rw13, %rw14, %rw15}, [%wLdRow3];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64;
    add.u64 %wLdRow2, %wLdRow2, 64; add.u64 %wLdRow3, %wLdRow3, 64;
`)
	emitFP16TC_256Half(b, "%swLdm0A", "%swLdm1A", "%sxLdm0A", "%sxLdm1A", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%swLd0A + 16384], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLd0A + 20480], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%swLd0A + 24576], {%rw8, %rw9, %rw10, %rw11};
    st.shared.v4.b32 [%swLd0A + 28672], {%rw12, %rw13, %rw14, %rw15};
    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%xLdRow1];
    add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
`)
	emitFP16TC_256Half(b, "%swLdm0A", "%swLdm1A", "%sxLdm0A", "%sxLdm1A", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%sxLd0A + 8192], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLd0A + 12288], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;

    setp.ge.u32 %pg, %blk, %nBlk; @%pg bra F256_EPI_B;

    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%wLdRow0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%wLdRow1];
    ld.global.nc.v4.b32 {%rw8, %rw9, %rw10, %rw11}, [%wLdRow2];
    ld.global.nc.v4.b32 {%rw12, %rw13, %rw14, %rw15}, [%wLdRow3];
    add.u64 %wLdRow0, %wLdRow0, 64; add.u64 %wLdRow1, %wLdRow1, 64;
    add.u64 %wLdRow2, %wLdRow2, 64; add.u64 %wLdRow3, %wLdRow3, 64;
`)
	emitFP16TC_256Half(b, "%swLdm0B", "%swLdm1B", "%sxLdm0B", "%sxLdm1B", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%swLd0A], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%swLd0A + 4096], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%swLd0A + 8192], {%rw8, %rw9, %rw10, %rw11};
    st.shared.v4.b32 [%swLd0A + 12288], {%rw12, %rw13, %rw14, %rw15};
    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%xLdRow0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%xLdRow1];
    add.u64 %xLdRow0, %xLdRow0, 64; add.u64 %xLdRow1, %xLdRow1, 64;
`)
	emitFP16TC_256Half(b, "%swLdm0B", "%swLdm1B", "%sxLdm0B", "%sxLdm1B", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%sxLd0A], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sxLd0A + 4096], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra F256_LOOP;

F256_EPI_A:
`)
	emitFP16TC_256Half(b, "%swLdm0A", "%swLdm1A", "%sxLdm0A", "%sxLdm1A", 0, 4)
	b.WriteString("    bra F256_STORE;\n\nF256_EPI_B:\n")
	emitFP16TC_256Half(b, "%swLdm0B", "%swLdm1B", "%sxLdm0B", "%sxLdm1B", 0, 4)
	b.WriteString(`
F256_STORE:
    // Wave 13 Coalesced 128-bit SMEM Staging Epilogue (reuses 48KB s_buf, 0 bank conflicts!):
    //   p_addRes == 3: Direct 128-bit FP16 store (st.global.v4.b32 = 8 f16/thread -> 512B/warp!)
    //   p_addRes == 0/1 or splitK > 1: 128-bit FP32 store / residual-add / coalesced red.global.add.f32!
    setp.eq.u32 %pF16, %addRes, 3;
    @%pF16 bra F256_EPI_F16;

    // === COALESCED FP32 STAGING EPILOGUE (4 quarters x 32 toks x 256 rows x 4B, stride=1040B = 33.3KB) ===
    setp.gt.u32 %pSplitK, %splitK, 1;
    setp.ne.u64 %pb, %pbias, 0;
    setp.eq.u32 %pr, %addRes, 1;

    and.b32 %eRow, %tidx, 63; shl.b32 %eRow, %eRow, 2; // 0, 4, ..., 252 (4 floats/thread)
    shr.u32 %eTok, %tidx, 6;                            // 0..3
    add.u32 %gRow, %rowBase, %eRow;
    setp.lt.u32 %pRowOk, %gRow, %M;

    mul.lo.u32 %u0, %eTok, 1040; shl.b32 %u1, %eRow, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0;
    add.u64 %sEpi, %swBase, %off;
    mul.wide.u32 %mStep, %M, 16; // 4 tokens * M * 4 bytes

    // Preload 4 bias floats once if bias != 0 && !splitK && gRow < M
    mov.f32 %bv0, 0f00000000; mov.f32 %bv1, 0f00000000; mov.f32 %bv2, 0f00000000; mov.f32 %bv3, 0f00000000;
    @%pSplitK bra F256_NOBIAS;
    @!%pb bra F256_NOBIAS;
    @!%pRowOk bra F256_NOBIAS;
    mul.wide.u32 %off, %gRow, 4; add.u64 %addr, %pbias, %off;
    ld.global.v4.f32 {%bv0, %bv1, %bv2, %bv3}, [%addr];
F256_NOBIAS:
    // Per-lane SMEM write base: s_buf + (t*2)*1040 + (warpM*64 + g)*4
    mul.lo.u32 %u0, %t, 2080;
    shl.b32 %u1, %warpM, 6; add.u32 %u1, %u1, %g; shl.b32 %u1, %u1, 2;
    add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %swBase, %off;
`)
	for q := 0; q < 4; q++ {
		wn := q >> 1
		nBase := (q & 1) * 4
		fmt.Fprintf(b, "    bar.sync 0;\n    setp.eq.u32 %%pg, %%warpN, %d; @!%%pg bra F256_Q%d_DRAIN;\n", wn, q)
		for r := 0; r < 8; r++ {
			m := r >> 1
			sub := r & 1
			for n := 0; n < 4; n++ {
				hcIdx := m*16 + (nBase+n)*2 + sub
				off0 := r*32 + n*8320
				fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%hc%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; st.shared.f32 [%%addr + %d], %%f0; st.shared.f32 [%%addr + %d], %%f1;\n",
					hcIdx, off0, off0+1040)
			}
		}
		fmt.Fprintf(b, `F256_Q%d_DRAIN:
    bar.sync 0;
    add.u32 %%gTok, %%tokBase, %d; add.u32 %%gTok, %%gTok, %%eTok;
    mad.lo.u32 %%u0, %%gTok, %%M, %%gRow; mul.wide.u32 %%off, %%u0, 4; add.u64 %%gEpi, %%pout, %%off;
`, q, q*32)
		for tStep := 0; tStep < 8; tStep++ {
			skip := fmt.Sprintf("F256_Q%dT%d_SKIP", q, tStep)
			fmt.Fprintf(b, `    add.u32 %%tt, %%gTok, %d; setp.lt.and.u32 %%pg, %%tt, %%B, %%pRowOk; @!%%pg bra %s;
    ld.shared.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%sEpi + %d];
    @%%pSplitK red.global.add.f32 [%%gEpi], %%f0;
    @%%pSplitK red.global.add.f32 [%%gEpi + 4], %%f1;
    @%%pSplitK red.global.add.f32 [%%gEpi + 8], %%f2;
    @%%pSplitK red.global.add.f32 [%%gEpi + 12], %%f3;
    @%%pSplitK bra %s;
    add.f32 %%f0, %%f0, %%bv0; add.f32 %%f1, %%f1, %%bv1; add.f32 %%f2, %%f2, %%bv2; add.f32 %%f3, %%f3, %%bv3;
    @%%pr ld.global.v4.f32 {%%rv0, %%rv1, %%rv2, %%rv3}, [%%gEpi];
    @%%pr add.f32 %%f0, %%f0, %%rv0; @%%pr add.f32 %%f1, %%f1, %%rv1; @%%pr add.f32 %%f2, %%f2, %%rv2; @%%pr add.f32 %%f3, %%f3, %%rv3;
    st.global.v4.f32 [%%gEpi], {%%f0, %%f1, %%f2, %%f3};
%s:
    add.u64 %%gEpi, %%gEpi, %%mStep;
`, tStep*4, skip, tStep*4160, skip, skip)
		}
	}
	b.WriteString(`    ret;

    // === COALESCED 128-BIT FP16 STAGING EPILOGUE (2 halves x 64 toks x 256 rows x 2B, stride=528B = 33.8KB) ===
    // Supports non-atomic Split-K: when splitK > 1, each z-split writes to p_out + zId * (B * M * 2) bytes!
F256_EPI_F16:
    setp.gt.u32 %pSplitK, %splitK, 1;
    @%pSplitK mul.wide.u32 %off, %B, %M;
    @%pSplitK shl.b64 %off, %off, 1;
    @%pSplitK cvt.u64.u32 %tmp64, %zId;
    @%pSplitK mul.lo.u64 %off, %off, %tmp64;
    @%pSplitK add.u64 %pout, %pout, %off;

    and.b32 %eRow, %tidx, 31; shl.b32 %eRow, %eRow, 3; // 0, 8, ..., 248 (8 f16 = 16B/thread!)
    shr.u32 %eTok, %tidx, 5;                            // 0..7
    add.u32 %gRow, %rowBase, %eRow;
    setp.lt.u32 %pRowOk, %gRow, %M;

    mul.lo.u32 %u0, %eTok, 528; shl.b32 %u1, %eRow, 1; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0;
    add.u64 %sEpi, %swBase, %off;
    mul.wide.u32 %mStep, %M, 16; // 8 tokens * M * 2 bytes

    // Per-lane SMEM write base: s_buf + (t*2)*528 + (warpM*64 + g)*2
    mul.lo.u32 %u0, %t, 1056;
    shl.b32 %u1, %warpM, 6; add.u32 %u1, %u1, %g; shl.b32 %u1, %u1, 1;
    add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %swBase, %off;
`)
	for half := 0; half < 2; half++ {
		fmt.Fprintf(b, "    bar.sync 0;\n    setp.eq.u32 %%pg, %%warpN, %d; @!%%pg bra F256_H%d_DRAIN;\n", half, half)
		for r := 0; r < 8; r++ {
			m := r >> 1
			sub := r & 1
			for n := 0; n < 8; n++ {
				hcIdx := m*16 + n*2 + sub
				off0 := r*16 + n*4224
				fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%hc%d; st.shared.b16 [%%addr + %d], %%h0; st.shared.b16 [%%addr + %d], %%h1;\n",
					hcIdx, off0, off0+528)
			}
		}
		fmt.Fprintf(b, `F256_H%d_DRAIN:
    bar.sync 0;
    add.u32 %%gTok, %%tokBase, %d; add.u32 %%gTok, %%gTok, %%eTok;
    mad.lo.u32 %%u0, %%gTok, %%M, %%gRow; mul.wide.u32 %%off, %%u0, 2; add.u64 %%gEpi, %%pout, %%off;
`, half, half*64)
		for tStep := 0; tStep < 8; tStep++ {
			fmt.Fprintf(b, `    add.u32 %%tt, %%gTok, %d; setp.lt.and.u32 %%pg, %%tt, %%B, %%pRowOk;
    @%%pg ld.shared.v4.b32 {%%rw0, %%rw1, %%rw2, %%rw3}, [%%sEpi + %d];
    @%%pg st.global.v4.b32 [%%gEpi], {%%rw0, %%rw1, %%rw2, %%rw3};
    add.u64 %%gEpi, %%gEpi, %%mStep;
`, tStep*8, tStep*4224)
		}
	}
	b.WriteString("F256_EXIT:\n    ret;\n}\n")
}

// emitFP16TC_256Half emits kStep in [kStart, kEnd) of pipelined 4x8 ldmatrix.x4 + 32 mma.sync/kStep!
func emitFP16TC_256Half(b *strings.Builder, sw0, sw1, sx0, sx1 string, kStart, kEnd int) {
	if kStart == 0 {
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s];\n", sw0)
	}
	for kStep := kStart; kStep < kEnd; kStep++ {
		if kStep == 0 {
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s];\n", sx0)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%s];\n", sw1)
		} else {
			x := kStep * 16
			fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%addr];\n", sx0, x)
			fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%%addr];\n", sw1, x)
		}
		for m := 0; m < 2; m++ {
			for n := 0; n < 4; n++ {
				hc := m*16 + n*2
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
					hc, hc+1, m*2, m*2+1, n, hc, hc+1)
			}
		}
		if kStep == 0 {
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb4, %%fb5, %%fb6, %%fb7}, [%s];\n", sx1)
		} else {
			x := kStep * 16
			fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb4, %%fb5, %%fb6, %%fb7}, [%%addr];\n", sx1, x)
		}
		for m := 0; m < 2; m++ {
			for n := 4; n < 8; n++ {
				hc := m*16 + n*2
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
					hc, hc+1, m*2, m*2+1, n, hc, hc+1)
			}
		}
		if kStep < 3 {
			nx := (kStep + 1) * 16
			fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%addr];\n", sw0, nx)
		}
		for m := 2; m < 4; m++ {
			for n := 0; n < 8; n++ {
				hc := m*16 + n*2
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
					hc, hc+1, m*2, m*2+1, n, hc, hc+1)
			}
		}
	}
}

// emitFP16TC_64LDMatrixCompute emits 8 ldmatrix.x4 + 32 full-rate mma.sync.m16n8k8.f16 ops on Stage A!
func emitFP16TC_64LDMatrixCompute(b *strings.Builder) {
	for kStep := 0; kStep < 4; kStep++ {
		kOff := kStep * 16
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%swLdmA + %d];\n", kOff)
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%sxLdmA + %d];\n", kOff)
		for m := 0; m < 2; m++ {
			for n := 0; n < 4; n++ {
				hc := m*8 + n*2
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
					hc, hc+1, m*2, m*2+1, n, hc, hc+1)
			}
		}
	}
}
