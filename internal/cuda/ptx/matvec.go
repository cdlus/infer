package ptx

import (
	"fmt"
	"strings"
)

func emitMatVecKernels(b *strings.Builder) {
	emitRMSNormQuantQ8_1(b)
	emitQuantQ8_1(b)
	emitMatVecQ8_0SOA_NR2(b)
	emitMatVecQKV_Q8_0SOA(b)
	emitMatVecGateUpSwiGLU_Q8_0SOA(b)
	emitMatVecQ4_0A(b)
	emitMatVecQ4_K_U32(b)
	emitMatVecQKV_Q4_K(b)
	emitMatVecGateUpSwiGLU_Q4_K(b)
	emitMatVecQ6_KA_NR2(b)
	emitMatVecIQ4_NLA(b)
	emitMatVecIQ4_XS(b)
	emitMatVecF16(b)
	emitMatVecBF16(b)
	emitMatVecF32(b)
}

// rmsnorm_quant_q8_1_f32(float* x, float* w, byte* outQ8_1, float* outF32, u32 K, float eps, u32 addOne)
// Grid: (B, 1, 1), Block: (256, 1, 1) — 8 warps/block.
// Computes RMSNorm over K elements for batch row b = blockIdx.x, optionally writes normalized FP32
// to outF32 (when outF32 != 0), AND quantizes every 32-element block into 40-byte aligned Q8_1:
//   [f32 d, f32 s, 32*int8 qs] where s = d * sum(qs).
func emitRMSNormQuantQ8_1(b *strings.Builder) {
	b.WriteString(`
.visible .entry rmsnorm_quant_q8_1_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_q8,
    .param .u64 p_outf,
    .param .u32 p_K,
    .param .f32 p_eps,
    .param .u32 p_addOne
) {
    .shared .align 4 .f32 smem[8];
    .reg .pred %p<6>;
    .reg .u32 %tidx, %wid, %lane, %K, %nBlk, %bidx, %i, %blk, %addOne, %qbyte;
    .reg .s32 %qi, %qsum, %qtmp;
    .reg .u64 %px, %pw, %pq8, %poutf, %off, %addr, %boff, %qaddr, %sbase, %saddr;
    .reg .f32 %eps, %ss, %v, %wv, %invRms, %amax, %d, %id, %fs, %tmp, %one;

    ld.param.u64 %px, [p_x];
    ld.param.u64 %pw, [p_w];
    ld.param.u64 %pq8, [p_q8];
    ld.param.u64 %poutf, [p_outf];
    ld.param.u32 %K, [p_K];
    ld.param.f32 %eps, [p_eps];
    ld.param.u32 %addOne, [p_addOne];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    mov.u32 %bidx, %ctaid.x;

    // Advance x, outF32, and outQ8_1 to batch row bidx
    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %off, %off, 2;
    add.u64 %px, %px, %off;
    setp.ne.u64 %p4, %poutf, 0;
    @%p4 add.u64 %poutf, %poutf, %off;

    shr.u32 %nBlk, %K, 5;
    mul.wide.u32 %boff, %bidx, %nBlk;
    mul.lo.u64 %boff, %boff, 40;
    add.u64 %pq8, %pq8, %boff;

    // Pass 1: sum of squares across 256 threads
    mov.f32 %ss, 0f00000000;
    mov.u32 %i, %tidx;
RQ_SS_LOOP:
    setp.ge.u32 %p0, %i, %K;
    @%p0 bra RQ_SS_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %px, %off;
    ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256;
    bra RQ_SS_LOOP;
RQ_SS_DONE:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %saddr, %sbase, %off;
    @%p0 st.shared.f32 [%saddr], %ss;
    bar.sync 0;

    // Warp 0 reduces 8 warp sums
    setp.eq.u32 %p0, %wid, 0;
    @!%p0 bra RQ_WAIT_RMS;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %ss, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %saddr, %sbase, %off;
    @%p1 ld.shared.f32 %ss, [%saddr];
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 cvt.rn.f32.u32 %tmp, %K;
    @%p1 div.rn.f32 %ss, %ss, %tmp;
    @%p1 add.f32 %ss, %ss, %eps;
    @%p1 rsqrt.approx.f32 %invRms, %ss;
    @%p1 st.shared.f32 [%sbase], %invRms;
RQ_WAIT_RMS:
    bar.sync 0;
    ld.shared.f32 %invRms, [%sbase];
    mov.f32 %one, 0f3F800000;
    setp.ne.u32 %p5, %addOne, 0;

    // Pass 2: each warp quantizes 1 block of 32 elements at a time
    mov.u32 %blk, %wid;
RQ_BLK_LOOP:
    setp.ge.u32 %p0, %blk, %nBlk;
    @%p0 bra RQ_DONE;
    shl.b32 %i, %blk, 5;
    add.u32 %i, %i, %lane;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %px, %off;
    ld.global.f32 %v, [%addr];
    add.u64 %addr, %pw, %off;
    ld.global.f32 %wv, [%addr];
    @%p5 add.f32 %wv, %wv, %one;
    mul.f32 %v, %v, %invRms;
    mul.f32 %v, %v, %wv;
    @%p4 add.u64 %addr, %poutf, %off;
    @%p4 st.global.f32 [%addr], %v;

    abs.f32 %amax, %v;
`)
	warpReduceMaxF32(b, "%amax", "%tmp")
	b.WriteString(`
    // d = amax / 127.0; id = (amax > 0) ? 127.0 / amax : 0
    mul.f32 %d, %amax, 0f3C010204;
    setp.gt.f32 %p1, %amax, 0f00000000;
    mov.f32 %id, 0f00000000;
    @%p1 div.rn.f32 %id, 0f42FE0000, %amax;
    mul.f32 %tmp, %v, %id;
    cvt.rni.s32.f32 %qi, %tmp;
    min.s32 %qi, %qi, 127;
    max.s32 %qi, %qi, -127;

    // Compute Q8_1.s = d * sum(qs)
    mov.s32 %qsum, %qi;
`)
	warpReduceSumS32(b, "%qsum", "%qtmp")
	b.WriteString(`
    mul.wide.u32 %boff, %blk, 40;
    add.u64 %qaddr, %pq8, %boff;
    setp.eq.u32 %p1, %lane, 0;
    @%p1 st.global.f32 [%qaddr], %d;
    @%p1 cvt.rn.f32.s32 %fs, %qsum;
    @%p1 mul.f32 %fs, %fs, %d;
    @%p1 st.global.f32 [%qaddr + 4], %fs;

    // Store int8 byte to qaddr + 8 + lane
    add.u64 %qaddr, %qaddr, 8;
    cvt.u64.u32 %off, %lane;
    add.u64 %qaddr, %qaddr, %off;
    and.b32 %qbyte, %qi, 255;
    st.global.u8 [%qaddr], %qbyte;

    add.u32 %blk, %blk, 8;
    bra RQ_BLK_LOOP;
RQ_DONE:
    ret;
}
`)
}

// quant_q8_1_f32(float* x, byte* outQ8_1, u32 K)
// Grid: (B, 1, 1), Block: (256, 1, 1) — quantizes FP32 [B, K] into 40B/blk Q8_1.
func emitQuantQ8_1(b *strings.Builder) {
	b.WriteString(`
.visible .entry quant_q8_1_f32(
    .param .u64 p_x,
    .param .u64 p_q8,
    .param .u32 p_K
) {
    .reg .pred %p<4>;
    .reg .u32 %tidx, %wid, %lane, %K, %nBlk, %bidx, %i, %blk, %qbyte;
    .reg .s32 %qi, %qsum, %qtmp;
    .reg .u64 %px, %pq8, %off, %addr, %boff, %qaddr;
    .reg .f32 %v, %amax, %d, %id, %fs, %tmp;

    ld.param.u64 %px, [p_x];
    ld.param.u64 %pq8, [p_q8];
    ld.param.u32 %K, [p_K];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    mov.u32 %bidx, %ctaid.x;

    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %off, %off, 2;
    add.u64 %px, %px, %off;

    shr.u32 %nBlk, %K, 5;
    mul.wide.u32 %boff, %bidx, %nBlk;
    mul.lo.u64 %boff, %boff, 40;
    add.u64 %pq8, %pq8, %boff;

    mov.u32 %blk, %wid;
Q8_BLK_LOOP:
    setp.ge.u32 %p0, %blk, %nBlk;
    @%p0 bra Q8_DONE;
    shl.b32 %i, %blk, 5;
    add.u32 %i, %i, %lane;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %px, %off;
    ld.global.f32 %v, [%addr];

    abs.f32 %amax, %v;
`)
	warpReduceMaxF32(b, "%amax", "%tmp")
	b.WriteString(`
    mul.f32 %d, %amax, 0f3C010204;
    setp.gt.f32 %p1, %amax, 0f00000000;
    mov.f32 %id, 0f00000000;
    @%p1 div.rn.f32 %id, 0f42FE0000, %amax;
    mul.f32 %tmp, %v, %id;
    cvt.rni.s32.f32 %qi, %tmp;
    min.s32 %qi, %qi, 127;
    max.s32 %qi, %qi, -127;

    mov.s32 %qsum, %qi;
`)
	warpReduceSumS32(b, "%qsum", "%qtmp")
	b.WriteString(`
    mul.wide.u32 %boff, %blk, 40;
    add.u64 %qaddr, %pq8, %boff;
    setp.eq.u32 %p1, %lane, 0;
    @%p1 st.global.f32 [%qaddr], %d;
    @%p1 cvt.rn.f32.s32 %fs, %qsum;
    @%p1 mul.f32 %fs, %fs, %d;
    @%p1 st.global.f32 [%qaddr + 4], %fs;

    add.u64 %qaddr, %qaddr, 8;
    cvt.u64.u32 %off, %lane;
    add.u64 %qaddr, %qaddr, %off;
    and.b32 %qbyte, %qi, 255;
    st.global.u8 [%qaddr], %qbyte;

    add.u32 %blk, %blk, 8;
    bra Q8_BLK_LOOP;
Q8_DONE:
    ret;
}
`)
}

// emitMatVecEpilogue writes warp-reduced %acc to out[b*M + row] with optional bias and residual add.
func emitMatVecEpilogue(b *strings.Builder, labelPrefix string) {
	warpReduceSumF32(b, "%acc", "%tmp")
	fmt.Fprintf(b, `
    setp.ne.u32 %%p0, %%lane, 0;
    @%%p0 bra %s_EXIT;
    setp.ne.u64 %%p1, %%pbias, 0;
    @%%p1 mul.wide.u32 %%off, %%row, 4;
    @%%p1 add.u64 %%addr, %%pbias, %%off;
    @%%p1 ld.global.f32 %%tmp, [%%addr];
    @%%p1 add.f32 %%acc, %%acc, %%tmp;

    mul.lo.u32 %%u0, %%bidx, %%M;
    add.u32 %%u0, %%u0, %%row;
    mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%addr, %%pout, %%off;
    setp.ne.u32 %%p2, %%addRes, 0;
    @%%p2 ld.global.f32 %%tmp, [%%addr];
    @%%p2 add.f32 %%acc, %%acc, %%tmp;
    st.global.f32 [%%addr], %%acc;
%s_EXIT:
    ret;
}
`, labelPrefix, labelPrefix)
}

// emitMatVecNR2Epilogue reduces %acc0 and %acc1 across 32 lanes and writes row0 and (if %pR1) row1.
func emitMatVecNR2Epilogue(b *strings.Builder, pfx string) {
	warpReduceSumF32(b, "%acc0", "%tmp")
	warpReduceSumF32(b, "%acc1", "%tmp")
	fmt.Fprintf(b, `
    setp.ne.u32 %%p0, %%lane, 0;
    @%%p0 bra %s_EXIT;

    // Row 0 epilogue
    setp.ne.u64 %%p1, %%pbias, 0;
    @%%p1 mul.wide.u32 %%off, %%row0, 4;
    @%%p1 add.u64 %%addr, %%pbias, %%off;
    @%%p1 ld.global.f32 %%tmp, [%%addr];
    @%%p1 add.f32 %%acc0, %%acc0, %%tmp;

    mul.lo.u32 %%u0, %%bidx, %%M;
    add.u32 %%u0, %%u0, %%row0;
    mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%addr, %%pout, %%off;
    setp.ne.u32 %%p2, %%addRes, 0;
    @%%p2 ld.global.f32 %%tmp, [%%addr];
    @%%p2 add.f32 %%acc0, %%acc0, %%tmp;
    st.global.f32 [%%addr], %%acc0;

    // Row 1 epilogue (if row1 < M)
    @!%%pR1 bra %s_EXIT;
    @%%p1 mul.wide.u32 %%off, %%row1, 4;
    @%%p1 add.u64 %%addr, %%pbias, %%off;
    @%%p1 ld.global.f32 %%tmp, [%%addr];
    @%%p1 add.f32 %%acc1, %%acc1, %%tmp;

    mul.lo.u32 %%u0, %%bidx, %%M;
    add.u32 %%u0, %%u0, %%row1;
    mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%addr, %%pout, %%off;
    @%%p2 ld.global.f32 %%tmp, [%%addr];
    @%%p2 add.f32 %%acc1, %%acc1, %%tmp;
    st.global.f32 [%%addr], %%acc1;
%s_EXIT:
    ret;
}
`, pfx, pfx, pfx)
}

// matvec_q8_0_soa_nr2: Zero-pad 16B-aligned SOA Q8_0 ([K*s8 qs | (K/32)*f16 d]) x 40B Q8_1!
// 2 lanes per 32-elem block (ld.global.v4.s32 = 16B/lane = 512 contiguous bytes/warp = 4 L2 cache lines!)
// + 2 rows per warp sharing X in registers (50% fewer X loads, 50% fewer scale loads, 2x ILP!).
// Grid: (ceil(M/8), B, 1), Block: (32, 4, 1)
func emitMatVecQ8_0SOA_NR2(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_q8_0_soa_nr2(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_addRes
) {
    .reg .pred %p<4>, %pR1;
    .reg .b16 %hd0, %hd1;
    .reg .u32 %lane, %wid, %row0, %row1, %bidx, %M, %K, %nBlk, %rowStride, %blk, %halfB, %inOff, %addRes, %u0;
    .reg .s32 %dp0, %dp1, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow0, %wrow1, %wd0, %wd1, %xp, %kOff;
    .reg .f32 %acc0, %acc1, %dw0, %dw1, %dx, %tmp, %fsum;

    ld.param.u64 %pw, [p_w];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x;
    mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x;
    shl.b32 %u0, %u0, 3;
    shl.b32 %row0, %wid, 1;
    add.u32 %row0, %u0, %row0;
    setp.ge.u32 %p0, %row0, %M;
    @%p0 bra MVQ8S_EXIT;

    add.u32 %row1, %row0, 1;
    setp.lt.u32 %pR1, %row1, %M;

    mov.u32 %bidx, %ctaid.y;
    shr.u32 %nBlk, %K, 5;

    mul.lo.u32 %rowStride, %nBlk, 34;
    add.u32 %rowStride, %rowStride, 15;
    and.b32 %rowStride, %rowStride, 0xfffffff0;

    mul.wide.u32 %off, %row0, %rowStride;
    add.u64 %wrow0, %pw, %off;
    cvt.u64.u32 %off, %rowStride;
    add.u64 %wrow1, %wrow0, %off;

    cvt.u64.u32 %kOff, %K;
    add.u64 %wd0, %wrow0, %kOff;
    add.u64 %wd1, %wrow1, %kOff;

    mul.wide.u32 %off, %bidx, %nBlk;
    mul.lo.u64 %off, %off, 40;
    add.u64 %px, %px, %off;

    // 2 lanes per 32-elem block: halfB = lane&1 (0 or 16 bytes), blk = lane>>1 (stride 16)
    and.b32 %halfB, %lane, 1;
    shl.b32 %inOff, %halfB, 4;
    shr.u32 %blk, %lane, 1;

    mov.f32 %acc0, 0f00000000;
    mov.f32 %acc1, 0f00000000;
MVQ8S_LOOP:
    setp.ge.u32 %p0, %blk, %nBlk;
    @%p0 bra MVQ8S_DONE;

    // Load 16B of X once (8-byte aligned v2 x 2)
    mul.wide.u32 %off, %blk, 40;
    add.u64 %xp, %px, %off;
    ld.global.f32 %dx, [%xp];
    add.u32 %u0, %inOff, 8;
    cvt.u64.u32 %off, %u0;
    add.u64 %addr, %xp, %off;
    ld.global.v2.s32 {%x0, %x1}, [%addr];
    ld.global.v2.s32 {%x2, %x3}, [%addr + 8];

    // Weight byte offset: blk*32 + halfB*16 -> 16-byte aligned ld.global.v4.s32 (512B/warp!)
    shl.b32 %u0, %blk, 5;
    add.u32 %u0, %u0, %inOff;
    cvt.u64.u32 %off, %u0;

    // Row 0
    add.u64 %addr, %wrow0, %off;
    ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    mov.s32 %dp0, 0;
    dp4a.s32.s32 %dp0, %w0, %x0, %dp0;
    dp4a.s32.s32 %dp0, %w1, %x1, %dp0;
    dp4a.s32.s32 %dp0, %w2, %x2, %dp0;
    dp4a.s32.s32 %dp0, %w3, %x3, %dp0;

    mul.wide.u32 %addr, %blk, 2;
    add.u64 %addr, %wd0, %addr;
    ld.global.b16 %hd0, [%addr];
    cvt.f32.f16 %dw0, %hd0;
    cvt.rn.f32.s32 %fsum, %dp0;
    mul.f32 %tmp, %dw0, %dx;
    fma.rn.f32 %acc0, %tmp, %fsum, %acc0;

    // Row 1
    @!%pR1 bra MVQ8S_NEXT;
    add.u64 %addr, %wrow1, %off;
    ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    mov.s32 %dp1, 0;
    dp4a.s32.s32 %dp1, %w0, %x0, %dp1;
    dp4a.s32.s32 %dp1, %w1, %x1, %dp1;
    dp4a.s32.s32 %dp1, %w2, %x2, %dp1;
    dp4a.s32.s32 %dp1, %w3, %x3, %dp1;

    mul.wide.u32 %addr, %blk, 2;
    add.u64 %addr, %wd1, %addr;
    ld.global.b16 %hd1, [%addr];
    cvt.f32.f16 %dw1, %hd1;
    cvt.rn.f32.s32 %fsum, %dp1;
    mul.f32 %tmp, %dw1, %dx;
    fma.rn.f32 %acc1, %tmp, %fsum, %acc1;

MVQ8S_NEXT:
    add.u32 %blk, %blk, 16;
    bra MVQ8S_LOOP;
MVQ8S_DONE:
`)
	emitMatVecNR2Epilogue(b, "MVQ8S")
}

// matvec_qkv_q8_0_soa: Single-launch fused concurrent Q+K+V for B=1 decode!
// Grid: (ceil((qDim + 2*kvDim)/4), 1, 1), Block: (32, 4, 1) — eliminates 2 barriers/layer & fills all SMs!
func emitMatVecQKV_Q8_0SOA(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_qkv_q8_0_soa(
    .param .u64 p_wq, .param .u64 p_wk, .param .u64 p_wv,
    .param .u64 p_bq, .param .u64 p_bk, .param .u64 p_bv,
    .param .u64 p_x,
    .param .u64 p_q,  .param .u64 p_k,  .param .u64 p_v,
    .param .u32 p_qDim, .param .u32 p_kvDim, .param .u32 p_K
) {
    .reg .pred %p<4>;
    .reg .b16 %hd;
    .reg .u32 %lane, %wid, %gRow, %row, %qDim, %kvDim, %qkDim, %totDim, %K, %nBlk, %rowStride, %blk, %halfB, %inOff, %u0;
    .reg .s32 %dp, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3;
    .reg .u64 %pw, %pbias, %pout, %px, %off, %addr, %wrow, %wd, %xp, %kOff;
    .reg .f32 %acc, %dw, %dx, %tmp, %fsum;

    ld.param.u32 %qDim, [p_qDim]; ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %K, [p_K];
    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %gRow, %u0, 4, %wid;

    add.u32 %qkDim, %qDim, %kvDim;
    add.u32 %totDim, %qkDim, %kvDim;
    setp.ge.u32 %p0, %gRow, %totDim; @%p0 bra QKVQ8_EXIT;

    // Select Q, K, or V slice
    setp.lt.u32 %p1, %gRow, %qDim;
    @%p1 bra QKVQ8_SEL_Q;
    setp.lt.u32 %p2, %gRow, %qkDim;
    @%p2 bra QKVQ8_SEL_K;
    ld.param.u64 %pw, [p_wv]; ld.param.u64 %pbias, [p_bv]; ld.param.u64 %pout, [p_v];
    sub.u32 %row, %gRow, %qkDim;
    bra QKVQ8_RUN;
QKVQ8_SEL_K:
    ld.param.u64 %pw, [p_wk]; ld.param.u64 %pbias, [p_bk]; ld.param.u64 %pout, [p_k];
    sub.u32 %row, %gRow, %qDim;
    bra QKVQ8_RUN;
QKVQ8_SEL_Q:
    ld.param.u64 %pw, [p_wq]; ld.param.u64 %pbias, [p_bq]; ld.param.u64 %pout, [p_q];
    mov.u32 %row, %gRow;

QKVQ8_RUN:
    ld.param.u64 %px, [p_x];
    shr.u32 %nBlk, %K, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    mul.wide.u32 %off, %row, %rowStride; add.u64 %wrow, %pw, %off;
    cvt.u64.u32 %kOff, %K; add.u64 %wd, %wrow, %kOff;

    and.b32 %halfB, %lane, 1; shl.b32 %inOff, %halfB, 4; shr.u32 %blk, %lane, 1;
    mov.f32 %acc, 0f00000000;
QKVQ8_LOOP:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra QKVQ8_DONE;
    mul.wide.u32 %off, %blk, 40; add.u64 %xp, %px, %off;
    ld.global.f32 %dx, [%xp];
    add.u32 %u0, %inOff, 8; cvt.u64.u32 %off, %u0; add.u64 %addr, %xp, %off;
    ld.global.v2.s32 {%x0, %x1}, [%addr]; ld.global.v2.s32 {%x2, %x3}, [%addr + 8];

    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;
    add.u64 %addr, %wrow, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    mov.s32 %dp, 0;
    dp4a.s32.s32 %dp, %w0, %x0, %dp; dp4a.s32.s32 %dp, %w1, %x1, %dp;
    dp4a.s32.s32 %dp, %w2, %x2, %dp; dp4a.s32.s32 %dp, %w3, %x3, %dp;

    mul.wide.u32 %off, %blk, 2; add.u64 %addr, %wd, %off; ld.global.b16 %hd, [%addr]; cvt.f32.f16 %dw, %hd;
    cvt.rn.f32.s32 %fsum, %dp; mul.f32 %tmp, %dw, %dx; fma.rn.f32 %acc, %tmp, %fsum, %acc;

    add.u32 %blk, %blk, 16; bra QKVQ8_LOOP;
QKVQ8_DONE:
`)
	warpReduceSumF32(b, "%acc", "%tmp")
	b.WriteString(`
    setp.ne.u32 %p0, %lane, 0; @%p0 bra QKVQ8_EXIT;
    setp.ne.u64 %p1, %pbias, 0;
    @%p1 mul.wide.u32 %off, %row, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.f32 %tmp, [%addr];
    @%p1 add.f32 %acc, %acc, %tmp;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pout, %off; st.global.f32 [%addr], %acc;
QKVQ8_EXIT:
    ret;
}
`)
}

// matvec_gate_up_swiglu_q8_0_soa: Fused W1(gate) + W3(up) + SwiGLU/GeGLU in ONE kernel!
// Reads X ONCE, computes gate and up in registers, writes ONLY silu(gate)*up to out[row]!
// Grid: (ceil(hidden/4), 1, 1), Block: (32, 4, 1)
func emitMatVecGateUpSwiGLU_Q8_0SOA(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_gate_up_swiglu_q8_0_soa(
    .param .u64 p_w1, .param .u64 p_w3,
    .param .u64 p_x,  .param .u64 p_out,
    .param .u32 p_M,  .param .u32 p_K, .param .u32 p_useGeGLU
) {
    .reg .pred %p<3>;
    .reg .b16 %hd0, %hd1;
    .reg .u32 %lane, %wid, %row, %M, %K, %useGe, %nBlk, %rowStride, %blk, %halfB, %inOff, %u0;
    .reg .s32 %dp0, %dp1, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3;
    .reg .u64 %pw1, %pw3, %px, %pout, %off, %addr, %wrow1, %wrow3, %wd1, %wd3, %xp, %kOff;
    .reg .f32 %accG, %accU, %dw0, %dw1, %dx, %tmp, %fsum, %e, %g3, %z, %sig;

    ld.param.u64 %pw1, [p_w1]; ld.param.u64 %pw3, [p_w3]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %useGe, [p_useGeGLU];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M; @%p0 bra GUQ8_EXIT;

    shr.u32 %nBlk, %K, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    mul.wide.u32 %off, %row, %rowStride;
    add.u64 %wrow1, %pw1, %off; add.u64 %wrow3, %pw3, %off;
    cvt.u64.u32 %kOff, %K;
    add.u64 %wd1, %wrow1, %kOff; add.u64 %wd3, %wrow3, %kOff;

    and.b32 %halfB, %lane, 1; shl.b32 %inOff, %halfB, 4; shr.u32 %blk, %lane, 1;
    mov.f32 %accG, 0f00000000; mov.f32 %accU, 0f00000000;
GUQ8_LOOP:
    setp.ge.u32 %p0, %blk, %nBlk; @%p0 bra GUQ8_DONE;

    mul.wide.u32 %off, %blk, 40; add.u64 %xp, %px, %off;
    ld.global.f32 %dx, [%xp];
    add.u32 %u0, %inOff, 8; cvt.u64.u32 %off, %u0; add.u64 %addr, %xp, %off;
    ld.global.v2.s32 {%x0, %x1}, [%addr]; ld.global.v2.s32 {%x2, %x3}, [%addr + 8];

    shl.b32 %u0, %blk, 5; add.u32 %u0, %u0, %inOff; cvt.u64.u32 %off, %u0;

    // Gate (W1)
    add.u64 %addr, %wrow1, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    mov.s32 %dp0, 0;
    dp4a.s32.s32 %dp0, %w0, %x0, %dp0; dp4a.s32.s32 %dp0, %w1, %x1, %dp0;
    dp4a.s32.s32 %dp0, %w2, %x2, %dp0; dp4a.s32.s32 %dp0, %w3, %x3, %dp0;
    mul.wide.u32 %addr, %blk, 2; add.u64 %addr, %wd1, %addr; ld.global.b16 %hd0, [%addr]; cvt.f32.f16 %dw0, %hd0;
    cvt.rn.f32.s32 %fsum, %dp0; mul.f32 %tmp, %dw0, %dx; fma.rn.f32 %accG, %tmp, %fsum, %accG;

    // Up (W3) sharing x0..x3 & dx!
    add.u64 %addr, %wrow3, %off; ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%addr];
    mov.s32 %dp1, 0;
    dp4a.s32.s32 %dp1, %w0, %x0, %dp1; dp4a.s32.s32 %dp1, %w1, %x1, %dp1;
    dp4a.s32.s32 %dp1, %w2, %x2, %dp1; dp4a.s32.s32 %dp1, %w3, %x3, %dp1;
    mul.wide.u32 %addr, %blk, 2; add.u64 %addr, %wd3, %addr; ld.global.b16 %hd1, [%addr]; cvt.f32.f16 %dw1, %hd1;
    cvt.rn.f32.s32 %fsum, %dp1; mul.f32 %tmp, %dw1, %dx; fma.rn.f32 %accU, %tmp, %fsum, %accU;

    add.u32 %blk, %blk, 16; bra GUQ8_LOOP;
GUQ8_DONE:
`)
	warpReduceSumF32(b, "%accG", "%tmp")
	warpReduceSumF32(b, "%accU", "%tmp")
	b.WriteString(`
    setp.ne.u32 %p0, %lane, 0; @%p0 bra GUQ8_EXIT;
    setp.ne.u32 %p1, %useGe, 0; @%p1 bra GUQ8_GEGLU;
    // SwiGLU: silu(accG) * accU
    neg.f32 %e, %accG; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e;
    add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %accG, %accG, %sig; mul.f32 %accG, %accG, %accU;
    bra GUQ8_WR;
GUQ8_GEGLU:
    mul.f32 %g3, %accG, %accG; mul.f32 %g3, %g3, %accG;
    fma.rn.f32 %z, %g3, 0f3D372713, %accG; mul.f32 %z, %z, 0f3F4C422A;
    mul.f32 %e, %z, 0fC038AA3B; ex2.approx.f32 %e, %e;
    add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %accG, %accG, %sig; mul.f32 %accG, %accG, %accU;
GUQ8_WR:
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pout, %off; st.global.f32 [%addr], %accG;
GUQ8_EXIT:
    ret;
}
`)
}

// matvec_q4_0a_q8_1: 20B aligned Q4_0A [f16 d, u16 pad, 16*u8 qs] x 40B Q8_1 using hardware dp4a!
func emitMatVecQ4_0A(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_q4_0a_q8_1(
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
    .reg .u32 %lane, %wid, %row, %bidx, %M, %K, %nBlk, %blk, %addRes, %u0;
    .reg .s32 %dp, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3, %lo, %hi;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %xp;
    .reg .f32 %acc, %dw, %dx, %xs, %tmp, %fsum;

    ld.param.u64 %pw, [p_w];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x;
    mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra MVQ4_EXIT;

    mov.u32 %bidx, %ctaid.y;
    shr.u32 %nBlk, %K, 5;

    mul.wide.u32 %off, %row, %nBlk;
    mul.lo.u64 %off, %off, 20;
    add.u64 %wrow, %pw, %off;

    mul.wide.u32 %off, %bidx, %nBlk;
    mul.lo.u64 %off, %off, 40;
    add.u64 %px, %px, %off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %lane;
MVQ4_LOOP:
    setp.ge.u32 %p0, %blk, %nBlk;
    @%p0 bra MVQ4_DONE;

    mul.wide.u32 %off, %blk, 20;
    add.u64 %wp, %wrow, %off;
    mul.wide.u32 %off, %blk, 40;
    add.u64 %xp, %px, %off;

    ld.global.b16 %hd, [%wp];
    cvt.f32.f16 %dw, %hd;
    ld.global.f32 %dx, [%xp];
    ld.global.f32 %xs, [%xp + 4];

    ld.global.s32 %w0, [%wp + 4];
    ld.global.s32 %w1, [%wp + 8];
    ld.global.s32 %w2, [%wp + 12];
    ld.global.s32 %w3, [%wp + 16];
    mov.s32 %dp, 0;

    // Low nibbles -> x[0..15]
    ld.global.v2.s32 {%x0, %x1}, [%xp + 8];
    ld.global.v2.s32 {%x2, %x3}, [%xp + 16];
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x0, %dp;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x1, %dp;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x2, %dp;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp, %lo, %x3, %dp;

    // High nibbles -> x[16..31]
    ld.global.v2.s32 {%x0, %x1}, [%xp + 24];
    ld.global.v2.s32 {%x2, %x3}, [%xp + 32];
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x0, %dp;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x1, %dp;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x2, %dp;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp, %hi, %x3, %dp;

    // sum += dw * (dx * dp - 8.0 * xs)
    cvt.rn.f32.s32 %fsum, %dp;
    mul.f32 %tmp, %dx, %fsum;
    fma.rn.f32 %tmp, %xs, 0fC1000000, %tmp;
    fma.rn.f32 %acc, %dw, %tmp, %acc;

    add.u32 %blk, %blk, 32;
    bra MVQ4_LOOP;
MVQ4_DONE:
`)
	emitMatVecEpilogue(b, "MVQ4")
}

// emitQ4KScaleDecodeFromRegs decodes (s0, m0, s1, m1) for chunk c (0..3) from ALREADY-LOADED
// %scW0, %scW1, %scW2 (loaded in ONE single 128-bit ld.global.v4.u32 alongside d/dmin — zero extra loads!).
func emitQ4KScaleDecodeFromRegs(b *strings.Builder, c, s0, m0, s1, m1, pfx string) {
	fmt.Fprintf(b, `    setp.lt.u32 %%pScLo, %s, 2;
    @%%pScLo bra %s_LO;
    sub.u32 %%sh, %s, 2; shl.b32 %%sh, %%sh, 4; // 0 or 16
    shr.b32 %%b0, %%scW2, %%sh; and.b32 %%b0, %%b0, 255;
    shr.b32 %%b1, %%scW0, %%sh; and.b32 %%b1, %%b1, 255;
    shr.b32 %%b2, %%scW1, %%sh; and.b32 %%b2, %%b2, 255;
    and.b32 %s, %%b0, 15; shr.b32 %%b1, %%b1, 6; shl.b32 %%b1, %%b1, 4; or.b32 %s, %s, %%b1;
    shr.b32 %s, %%b0, 4;  shr.b32 %%b2, %%b2, 6; shl.b32 %%b2, %%b2, 4; or.b32 %s, %s, %%b2;
    add.u32 %%sh, %%sh, 8;
    shr.b32 %%b0, %%scW2, %%sh; and.b32 %%b0, %%b0, 255;
    shr.b32 %%b1, %%scW0, %%sh; and.b32 %%b1, %%b1, 255;
    shr.b32 %%b2, %%scW1, %%sh; and.b32 %%b2, %%b2, 255;
    and.b32 %s, %%b0, 15; shr.b32 %%b1, %%b1, 6; shl.b32 %%b1, %%b1, 4; or.b32 %s, %s, %%b1;
    shr.b32 %s, %%b0, 4;  shr.b32 %%b2, %%b2, 6; shl.b32 %%b2, %%b2, 4; or.b32 %s, %s, %%b2;
    bra %s_DONE;
%s_LO:
    shl.b32 %%sh, %s, 4; // 0 or 16
    shr.b32 %s, %%scW0, %%sh; and.b32 %s, %s, 63;
    shr.b32 %s, %%scW1, %%sh; and.b32 %s, %s, 63;
    add.u32 %%sh, %%sh, 8;
    shr.b32 %s, %%scW0, %%sh; and.b32 %s, %s, 63;
    shr.b32 %s, %%scW1, %%sh; and.b32 %s, %s, 63;
%s_DONE:
`, c, pfx, c,
		s0, s0, s0, m0, m0, m0,
		s1, s1, s1, m1, m1, m1,
		pfx, pfx, c,
		s0, s0, s0, m0, m0, m0,
		s1, s1, s1, m1, m1, m1, pfx)
}

// emitQ4KScaleDecodeU32 decodes (s0, m0, s1, m1) for chunk c (0..3) using ONLY 2-3 aligned u32 loads!
func emitQ4KScaleDecodeU32(b *strings.Builder, wp, c, s0, m0, s1, m1, pfx string) {
	fmt.Fprintf(b, `    ld.global.u32 %%scW0, [%s + 4];
    ld.global.u32 %%scW1, [%s + 8];
    ld.global.u32 %%scW2, [%s + 12];
`, wp, wp, wp)
	emitQ4KScaleDecodeFromRegs(b, c, s0, m0, s1, m1, pfx)
}

// matvec_q4_k_u32: Ultra-lean 100%-occupancy 4-lane/superblock Q4_K with packed u32 scale loads!
// Grid: (ceil(M/4), B, 1), Block: (32, 4, 1)
func emitMatVecQ4_K_U32(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_q4_k_u32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_addRes
) {
    .reg .pred %p<4>, %pScLo;
    .reg .b16 %hd, %hdmin;
    .reg .u32 %lane, %wid, %row, %bidx, %M, %K, %nSB, %nChunks, %idx, %sb, %c, %addRes, %u0;
    .reg .u32 %scW0, %scW1, %scW2, %sh, %b0, %b1, %b2, %s0, %m0, %s1, %m1;
    .reg .s32 %dp0, %dp1, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3, %lo, %hi;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %qsp, %xp0, %xp1;
    .reg .f32 %acc, %d, %dmin, %dx0, %xs0, %dx1, %xs1, %fs0, %fm0, %fs1, %fm1, %f0, %f1, %tmp, %subSum, %minSum;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M; @%p0 bra MVQ4KU_EXIT;

    mov.u32 %bidx, %ctaid.y;
    shr.u32 %nSB, %K, 8; shr.u32 %nChunks, %K, 6;
    mul.wide.u32 %off, %row, %nSB; mul.lo.u64 %off, %off, 144; add.u64 %wrow, %pw, %off;
    mul.wide.u32 %off, %bidx, %nSB; mul.lo.u64 %off, %off, 320; add.u64 %px, %px, %off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %idx, %lane;
MVQ4KU_LOOP:
    setp.ge.u32 %p0, %idx, %nChunks; @%p0 bra MVQ4KU_DONE;

    shr.u32 %sb, %idx, 2; and.b32 %c, %idx, 3;
    mul.wide.u32 %off, %sb, 144; add.u64 %wp, %wrow, %off;
    mul.wide.u32 %off, %idx, 80; add.u64 %xp0, %px, %off; add.u64 %xp1, %xp0, 40;

    shl.b32 %u0, %c, 5; add.u32 %u0, %u0, 16; cvt.u64.u32 %off, %u0; add.u64 %qsp, %wp, %off;

    mov.s32 %dp0, 0; mov.s32 %dp1, 0;
    ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%qsp];
    ld.global.v2.s32 {%x0, %x1}, [%xp0 + 8]; ld.global.v2.s32 {%x2, %x3}, [%xp0 + 16];
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x0, %dp0;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x1, %dp0;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x2, %dp0;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x3, %dp0;
    ld.global.v2.s32 {%x0, %x1}, [%xp1 + 8]; ld.global.v2.s32 {%x2, %x3}, [%xp1 + 16];
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x0, %dp1;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x1, %dp1;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x2, %dp1;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x3, %dp1;

    ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%qsp + 16];
    ld.global.v2.s32 {%x0, %x1}, [%xp0 + 24]; ld.global.v2.s32 {%x2, %x3}, [%xp0 + 32];
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x0, %dp0;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x1, %dp0;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x2, %dp0;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x3, %dp0;
    ld.global.v2.s32 {%x0, %x1}, [%xp1 + 24]; ld.global.v2.s32 {%x2, %x3}, [%xp1 + 32];
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x0, %dp1;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x1, %dp1;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x2, %dp1;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x3, %dp1;

    ld.global.f32 %dx0, [%xp0]; ld.global.f32 %xs0, [%xp0 + 4];
    ld.global.f32 %dx1, [%xp1]; ld.global.f32 %xs1, [%xp1 + 4];
    // Single 128-bit superblock header load (d, dmin, scW0, scW1, scW2) replaces 5 scalar loads!
    ld.global.v4.u32 {%u0, %scW0, %scW1, %scW2}, [%wp];
    mov.b32 {%hd, %hdmin}, %u0;
    cvt.f32.f16 %d, %hd; cvt.f32.f16 %dmin, %hdmin;
`)
	emitQ4KScaleDecodeFromRegs(b, "%c", "%s0", "%m0", "%s1", "%m1", "MVQ4KU_SC")
	b.WriteString(`
    cvt.rn.f32.u32 %fs0, %s0; cvt.rn.f32.u32 %fm0, %m0;
    cvt.rn.f32.u32 %fs1, %s1; cvt.rn.f32.u32 %fm1, %m1;
    cvt.rn.f32.s32 %f0, %dp0; cvt.rn.f32.s32 %f1, %dp1;
    mul.f32 %tmp, %fs0, %dx0; mul.f32 %subSum, %tmp, %f0;
    mul.f32 %tmp, %fs1, %dx1; fma.rn.f32 %subSum, %tmp, %f1, %subSum;
    mul.f32 %minSum, %fm0, %xs0; fma.rn.f32 %minSum, %fm1, %xs1, %minSum;
    fma.rn.f32 %acc, %d, %subSum, %acc;
    neg.f32 %dmin, %dmin;
    fma.rn.f32 %acc, %dmin, %minSum, %acc;

    add.u32 %idx, %idx, 32;
    bra MVQ4KU_LOOP;
MVQ4KU_DONE:
`)
	emitMatVecEpilogue(b, "MVQ4KU")
}

// matvec_qkv_q4_k: Single-launch fused concurrent Q+K+V for Q4_K (fills all 40 SMs even when kvDim=256!)
func emitMatVecQKV_Q4_K(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_qkv_q4_k(
    .param .u64 p_wq, .param .u64 p_wk, .param .u64 p_wv,
    .param .u64 p_bq, .param .u64 p_bk, .param .u64 p_bv,
    .param .u64 p_x,
    .param .u64 p_q,  .param .u64 p_k,  .param .u64 p_v,
    .param .u32 p_qDim, .param .u32 p_kvDim, .param .u32 p_K
) {
    .reg .pred %p<4>, %pScLo;
    .reg .b16 %hd, %hdmin;
    .reg .u32 %lane, %wid, %gRow, %row, %qDim, %kvDim, %qkDim, %totDim, %K, %nSB, %nChunks, %idx, %sb, %c, %u0;
    .reg .u32 %scW0, %scW1, %scW2, %sh, %b0, %b1, %b2, %s0, %m0, %s1, %m1;
    .reg .s32 %dp0, %dp1, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3, %lo, %hi;
    .reg .u64 %pw, %pbias, %pout, %px, %off, %addr, %wrow, %wp, %qsp, %xp0, %xp1;
    .reg .f32 %acc, %d, %dmin, %dx0, %xs0, %dx1, %xs1, %fs0, %fm0, %fs1, %fm1, %f0, %f1, %tmp, %subSum, %minSum;

    ld.param.u32 %qDim, [p_qDim]; ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %K, [p_K];
    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %gRow, %u0, 4, %wid;

    add.u32 %qkDim, %qDim, %kvDim;
    add.u32 %totDim, %qkDim, %kvDim;
    setp.ge.u32 %p0, %gRow, %totDim; @%p0 bra QKVQ4K_EXIT;

    setp.lt.u32 %p1, %gRow, %qDim; @%p1 bra QKVQ4K_SEL_Q;
    setp.lt.u32 %p2, %gRow, %qkDim; @%p2 bra QKVQ4K_SEL_K;
    ld.param.u64 %pw, [p_wv]; ld.param.u64 %pbias, [p_bv]; ld.param.u64 %pout, [p_v];
    sub.u32 %row, %gRow, %qkDim; bra QKVQ4K_RUN;
QKVQ4K_SEL_K:
    ld.param.u64 %pw, [p_wk]; ld.param.u64 %pbias, [p_bk]; ld.param.u64 %pout, [p_k];
    sub.u32 %row, %gRow, %qDim; bra QKVQ4K_RUN;
QKVQ4K_SEL_Q:
    ld.param.u64 %pw, [p_wq]; ld.param.u64 %pbias, [p_bq]; ld.param.u64 %pout, [p_q];
    mov.u32 %row, %gRow;

QKVQ4K_RUN:
    ld.param.u64 %px, [p_x];
    shr.u32 %nSB, %K, 8; shr.u32 %nChunks, %K, 6;
    mul.wide.u32 %off, %row, %nSB; mul.lo.u64 %off, %off, 144; add.u64 %wrow, %pw, %off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %idx, %lane;
QKVQ4K_LOOP:
    setp.ge.u32 %p0, %idx, %nChunks; @%p0 bra QKVQ4K_DONE;

    shr.u32 %sb, %idx, 2; and.b32 %c, %idx, 3;
    mul.wide.u32 %off, %sb, 144; add.u64 %wp, %wrow, %off;
    mul.wide.u32 %off, %idx, 80; add.u64 %xp0, %px, %off; add.u64 %xp1, %xp0, 40;
    shl.b32 %u0, %c, 5; add.u32 %u0, %u0, 16; cvt.u64.u32 %off, %u0; add.u64 %qsp, %wp, %off;

    mov.s32 %dp0, 0; mov.s32 %dp1, 0;
    ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%qsp];
    ld.global.v2.s32 {%x0, %x1}, [%xp0 + 8]; ld.global.v2.s32 {%x2, %x3}, [%xp0 + 16];
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x0, %dp0;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x1, %dp0;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x2, %dp0;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x3, %dp0;
    ld.global.v2.s32 {%x0, %x1}, [%xp1 + 8]; ld.global.v2.s32 {%x2, %x3}, [%xp1 + 16];
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x0, %dp1;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x1, %dp1;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x2, %dp1;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x3, %dp1;

    ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%qsp + 16];
    ld.global.v2.s32 {%x0, %x1}, [%xp0 + 24]; ld.global.v2.s32 {%x2, %x3}, [%xp0 + 32];
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x0, %dp0;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x1, %dp0;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x2, %dp0;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x3, %dp0;
    ld.global.v2.s32 {%x0, %x1}, [%xp1 + 24]; ld.global.v2.s32 {%x2, %x3}, [%xp1 + 32];
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x0, %dp1;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x1, %dp1;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x2, %dp1;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x3, %dp1;

    ld.global.f32 %dx0, [%xp0]; ld.global.f32 %xs0, [%xp0 + 4];
    ld.global.f32 %dx1, [%xp1]; ld.global.f32 %xs1, [%xp1 + 4];
    ld.global.b16 %hd, [%wp]; cvt.f32.f16 %d, %hd;
    ld.global.b16 %hdmin, [%wp + 2]; cvt.f32.f16 %dmin, %hdmin;
`)
	emitQ4KScaleDecodeU32(b, "%wp", "%c", "%s0", "%m0", "%s1", "%m1", "QKVQ4K_SC")
	b.WriteString(`
    cvt.rn.f32.u32 %fs0, %s0; cvt.rn.f32.u32 %fm0, %m0;
    cvt.rn.f32.u32 %fs1, %s1; cvt.rn.f32.u32 %fm1, %m1;
    cvt.rn.f32.s32 %f0, %dp0; cvt.rn.f32.s32 %f1, %dp1;
    mul.f32 %tmp, %fs0, %dx0; mul.f32 %subSum, %tmp, %f0;
    mul.f32 %tmp, %fs1, %dx1; fma.rn.f32 %subSum, %tmp, %f1, %subSum;
    mul.f32 %minSum, %fm0, %xs0; fma.rn.f32 %minSum, %fm1, %xs1, %minSum;
    fma.rn.f32 %acc, %d, %subSum, %acc;
    neg.f32 %dmin, %dmin;
    fma.rn.f32 %acc, %dmin, %minSum, %acc;

    add.u32 %idx, %idx, 32; bra QKVQ4K_LOOP;
QKVQ4K_DONE:
`)
	warpReduceSumF32(b, "%acc", "%tmp")
	b.WriteString(`
    setp.ne.u32 %p0, %lane, 0; @%p0 bra QKVQ4K_EXIT;
    setp.ne.u64 %p1, %pbias, 0;
    @%p1 mul.wide.u32 %off, %row, 4; @%p1 add.u64 %addr, %pbias, %off; @%p1 ld.global.f32 %tmp, [%addr];
    @%p1 add.f32 %acc, %acc, %tmp;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pout, %off; st.global.f32 [%addr], %acc;
QKVQ4K_EXIT:
    ret;
}
`)
}

// matvec_gate_up_swiglu_q4_k: Fused W1(gate) + W3(up) + SwiGLU/GeGLU in ONE kernel!
// Reads X ONCE, eliminates 2 launches/layer and 132 KB/layer intermediate DRAM writes!
// Grid: (ceil(hidden/4), 1, 1), Block: (32, 4, 1)
func emitMatVecGateUpSwiGLU_Q4_K(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_gate_up_swiglu_q4_k(
    .param .u64 p_w1, .param .u64 p_w3,
    .param .u64 p_x,  .param .u64 p_out,
    .param .u32 p_M,  .param .u32 p_K, .param .u32 p_useGeGLU
) {
    .reg .pred %p<4>, %pScLo;
    .reg .b16 %hd, %hdmin;
    .reg .u32 %lane, %wid, %row, %M, %K, %useGe, %nSB, %nChunks, %idx, %sb, %c, %u0;
    .reg .u32 %scW0, %scW1, %scW2, %sh, %b0, %b1, %b2, %s0, %m0, %s1, %m1;
    .reg .s32 %dp0, %dp1, %u_dp0, %u_dp1, %w0, %w1, %w2, %w3, %v0, %v1, %v2, %v3, %x0, %x1, %x2, %x3, %lo, %hi;
    .reg .u64 %pw1, %pw3, %px, %pout, %off, %addr, %wrow1, %wrow3, %wp1, %wp3, %qsp1, %qsp3, %xp0, %xp1;
    .reg .f32 %accG, %accU, %d, %dmin, %dx0, %xs0, %dx1, %xs1, %fs0, %fm0, %fs1, %fm1, %f0, %f1, %tmp, %subSum, %minSum, %e, %g3, %z, %sig;

    ld.param.u64 %pw1, [p_w1]; ld.param.u64 %pw3, [p_w3]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %useGe, [p_useGeGLU];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M; @%p0 bra GUQ4K_EXIT;

    shr.u32 %nSB, %K, 8; shr.u32 %nChunks, %K, 6;
    mul.wide.u32 %off, %row, %nSB; mul.lo.u64 %off, %off, 144;
    add.u64 %wrow1, %pw1, %off; add.u64 %wrow3, %pw3, %off;

    mov.f32 %accG, 0f00000000; mov.f32 %accU, 0f00000000;
    mov.u32 %idx, %lane;
GUQ4K_LOOP:
    setp.ge.u32 %p0, %idx, %nChunks; @%p0 bra GUQ4K_DONE;

    shr.u32 %sb, %idx, 2; and.b32 %c, %idx, 3;
    mul.wide.u32 %off, %sb, 144; add.u64 %wp1, %wrow1, %off; add.u64 %wp3, %wrow3, %off;
    mul.wide.u32 %off, %idx, 80; add.u64 %xp0, %px, %off; add.u64 %xp1, %xp0, 40;
    shl.b32 %u0, %c, 5; add.u32 %u0, %u0, 16; cvt.u64.u32 %off, %u0;
    add.u64 %qsp1, %wp1, %off; add.u64 %qsp3, %wp3, %off;

    mov.s32 %dp0, 0; mov.s32 %dp1, 0;
    mov.s32 %u_dp0, 0; mov.s32 %u_dp1, 0;

    // First 16B of chunk (sharing X across W1 and W3!)
    ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%qsp1];
    ld.global.v4.s32 {%v0, %v1, %v2, %v3}, [%qsp3];
    ld.global.v2.s32 {%x0, %x1}, [%xp0 + 8]; ld.global.v2.s32 {%x2, %x3}, [%xp0 + 16];
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x0, %dp0;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x1, %dp0;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x2, %dp0;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x3, %dp0;
    and.b32 %lo, %v0, 0x0f0f0f0f; dp4a.s32.s32 %u_dp0, %lo, %x0, %u_dp0;
    and.b32 %lo, %v1, 0x0f0f0f0f; dp4a.s32.s32 %u_dp0, %lo, %x1, %u_dp0;
    and.b32 %lo, %v2, 0x0f0f0f0f; dp4a.s32.s32 %u_dp0, %lo, %x2, %u_dp0;
    and.b32 %lo, %v3, 0x0f0f0f0f; dp4a.s32.s32 %u_dp0, %lo, %x3, %u_dp0;

    ld.global.v2.s32 {%x0, %x1}, [%xp1 + 8]; ld.global.v2.s32 {%x2, %x3}, [%xp1 + 16];
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x0, %dp1;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x1, %dp1;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x2, %dp1;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x3, %dp1;
    shr.b32 %hi, %v0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %u_dp1, %hi, %x0, %u_dp1;
    shr.b32 %hi, %v1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %u_dp1, %hi, %x1, %u_dp1;
    shr.b32 %hi, %v2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %u_dp1, %hi, %x2, %u_dp1;
    shr.b32 %hi, %v3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %u_dp1, %hi, %x3, %u_dp1;

    // Next 16B of chunk
    ld.global.v4.s32 {%w0, %w1, %w2, %w3}, [%qsp1 + 16];
    ld.global.v4.s32 {%v0, %v1, %v2, %v3}, [%qsp3 + 16];
    ld.global.v2.s32 {%x0, %x1}, [%xp0 + 24]; ld.global.v2.s32 {%x2, %x3}, [%xp0 + 32];
    and.b32 %lo, %w0, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x0, %dp0;
    and.b32 %lo, %w1, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x1, %dp0;
    and.b32 %lo, %w2, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x2, %dp0;
    and.b32 %lo, %w3, 0x0f0f0f0f; dp4a.s32.s32 %dp0, %lo, %x3, %dp0;
    and.b32 %lo, %v0, 0x0f0f0f0f; dp4a.s32.s32 %u_dp0, %lo, %x0, %u_dp0;
    and.b32 %lo, %v1, 0x0f0f0f0f; dp4a.s32.s32 %u_dp0, %lo, %x1, %u_dp0;
    and.b32 %lo, %v2, 0x0f0f0f0f; dp4a.s32.s32 %u_dp0, %lo, %x2, %u_dp0;
    and.b32 %lo, %v3, 0x0f0f0f0f; dp4a.s32.s32 %u_dp0, %lo, %x3, %u_dp0;

    ld.global.v2.s32 {%x0, %x1}, [%xp1 + 24]; ld.global.v2.s32 {%x2, %x3}, [%xp1 + 32];
    shr.b32 %hi, %w0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x0, %dp1;
    shr.b32 %hi, %w1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x1, %dp1;
    shr.b32 %hi, %w2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x2, %dp1;
    shr.b32 %hi, %w3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %dp1, %hi, %x3, %dp1;
    shr.b32 %hi, %v0, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %u_dp1, %hi, %x0, %u_dp1;
    shr.b32 %hi, %v1, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %u_dp1, %hi, %x1, %u_dp1;
    shr.b32 %hi, %v2, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %u_dp1, %hi, %x2, %u_dp1;
    shr.b32 %hi, %v3, 4; and.b32 %hi, %hi, 0x0f0f0f0f; dp4a.s32.s32 %u_dp1, %hi, %x3, %u_dp1;

    ld.global.f32 %dx0, [%xp0]; ld.global.f32 %xs0, [%xp0 + 4];
    ld.global.f32 %dx1, [%xp1]; ld.global.f32 %xs1, [%xp1 + 4];

    // Accumulate Gate (W1)
    ld.global.b16 %hd, [%wp1]; cvt.f32.f16 %d, %hd;
    ld.global.b16 %hdmin, [%wp1 + 2]; cvt.f32.f16 %dmin, %hdmin;
`)
	emitQ4KScaleDecodeU32(b, "%wp1", "%c", "%s0", "%m0", "%s1", "%m1", "GUQ4K_G")
	b.WriteString(`
    cvt.rn.f32.u32 %fs0, %s0; cvt.rn.f32.u32 %fm0, %m0;
    cvt.rn.f32.u32 %fs1, %s1; cvt.rn.f32.u32 %fm1, %m1;
    cvt.rn.f32.s32 %f0, %dp0; cvt.rn.f32.s32 %f1, %dp1;
    mul.f32 %tmp, %fs0, %dx0; mul.f32 %subSum, %tmp, %f0;
    mul.f32 %tmp, %fs1, %dx1; fma.rn.f32 %subSum, %tmp, %f1, %subSum;
    mul.f32 %minSum, %fm0, %xs0; fma.rn.f32 %minSum, %fm1, %xs1, %minSum;
    fma.rn.f32 %accG, %d, %subSum, %accG;
    neg.f32 %dmin, %dmin;
    fma.rn.f32 %accG, %dmin, %minSum, %accG;

    // Accumulate Up (W3)
    ld.global.b16 %hd, [%wp3]; cvt.f32.f16 %d, %hd;
    ld.global.b16 %hdmin, [%wp3 + 2]; cvt.f32.f16 %dmin, %hdmin;
`)
	emitQ4KScaleDecodeU32(b, "%wp3", "%c", "%s0", "%m0", "%s1", "%m1", "GUQ4K_U")
	b.WriteString(`
    cvt.rn.f32.u32 %fs0, %s0; cvt.rn.f32.u32 %fm0, %m0;
    cvt.rn.f32.u32 %fs1, %s1; cvt.rn.f32.u32 %fm1, %m1;
    cvt.rn.f32.s32 %f0, %u_dp0; cvt.rn.f32.s32 %f1, %u_dp1;
    mul.f32 %tmp, %fs0, %dx0; mul.f32 %subSum, %tmp, %f0;
    mul.f32 %tmp, %fs1, %dx1; fma.rn.f32 %subSum, %tmp, %f1, %subSum;
    mul.f32 %minSum, %fm0, %xs0; fma.rn.f32 %minSum, %fm1, %xs1, %minSum;
    fma.rn.f32 %accU, %d, %subSum, %accU;
    neg.f32 %dmin, %dmin;
    fma.rn.f32 %accU, %dmin, %minSum, %accU;

    add.u32 %idx, %idx, 32; bra GUQ4K_LOOP;
GUQ4K_DONE:
`)
	warpReduceSumF32(b, "%accG", "%tmp")
	warpReduceSumF32(b, "%accU", "%tmp")
	b.WriteString(`
    setp.ne.u32 %p0, %lane, 0; @%p0 bra GUQ4K_EXIT;
    setp.ne.u32 %p1, %useGe, 0; @%p1 bra GUQ4K_GEGLU;
    neg.f32 %e, %accG; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e;
    add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %accG, %accG, %sig; mul.f32 %accG, %accG, %accU;
    bra GUQ4K_WR;
GUQ4K_GEGLU:
    mul.f32 %g3, %accG, %accG; mul.f32 %g3, %g3, %accG;
    fma.rn.f32 %z, %g3, 0f3D372713, %accG; mul.f32 %z, %z, 0f3F4C422A;
    mul.f32 %e, %z, 0fC038AA3B; ex2.approx.f32 %e, %e;
    add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e;
    mul.f32 %accG, %accG, %sig; mul.f32 %accG, %accG, %accU;
GUQ4K_WR:
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pout, %off; st.global.f32 [%addr], %accG;
GUQ4K_EXIT:
    ret;
}
`)
}

// matvec_q6_ka_nr2: Ultra-lean 100%-occupancy 4-lane/superblock Q6_KA (NR=1, rowsPerBlock=4)!
// Uses carry-free signed int8 unpack `(q_u8 + 0x60606060) ^ 0x80808080` -> exact [-32..+31] with
// ZERO sx1..sx4 dp4a ops and half the register pressure of NR=2 (28 regs -> max occupancy on T4!).
// Grid: (ceil(M/4), B, 1), Block: (32, 4, 1)
func emitMatVecQ6_KA_NR2(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_q6_ka_nr2(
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
    .reg .u32 %lane, %wid, %row, %bidx, %M, %K, %nSB, %nSegs, %idx, %sb, %half, %seg, %g, %addRes, %u0;
    .reg .s32 %ql0, %ql1, %ql2, %ql3, %ql4, %ql5, %ql6, %ql7, %qh0, %qh1, %qh2, %qh3, %q1, %q2, %q3, %q4;
    .reg .s32 %xw0, %xw1, %xw2, %xw3, %xw4, %xw5, %xw6, %xw7;
    .reg .s32 %dp1, %dp2, %dp3, %dp4, %sc1, %sc2, %sc3, %sc4;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %qlp, %qhp, %scp, %xhp, %x0p;
    .reg .f32 %acc, %d, %dx0, %dx1, %dx2, %dx3, %subSum, %tmp, %fsc, %fv;

    ld.param.u64 %pw, [p_w]; ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M]; ld.param.u32 %K, [p_K]; ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M; @%p0 bra MVQ6K2_EXIT;

    mov.u32 %bidx, %ctaid.y;
    shr.u32 %nSB, %K, 8;
    shr.u32 %nSegs, %K, 6; // 4 segments of 64 elems per superblock

    mul.wide.u32 %off, %row, %nSB; mul.lo.u64 %off, %off, 224; add.u64 %wrow, %pw, %off;
    mul.wide.u32 %off, %bidx, %nSB; mul.lo.u64 %off, %off, 320; add.u64 %px, %px, %off;

    mov.f32 %acc, 0f00000000;
    mov.u32 %idx, %lane;
MVQ6K2_LOOP:
    setp.ge.u32 %p0, %idx, %nSegs; @%p0 bra MVQ6K2_DONE;

    shr.u32 %sb, %idx, 2;
    shr.u32 %u0, %idx, 1; and.b32 %half, %u0, 1;
    and.b32 %seg, %idx, 1;

    mul.wide.u32 %off, %sb, 224; add.u64 %wp, %wrow, %off;
    mul.wide.u32 %off, %sb, 320; add.u64 %xhp, %px, %off;
    mul.wide.u32 %off, %half, 160; add.u64 %xhp, %xhp, %off;

    shl.b32 %u0, %seg, 4;
    mul.wide.u32 %off, %half, 64; add.u64 %qlp, %wp, %off; cvt.u64.u32 %off, %u0; add.u64 %qlp, %qlp, %off;
    mul.wide.u32 %off, %half, 32; add.u64 %qhp, %wp, 128; add.u64 %qhp, %qhp, %off; cvt.u64.u32 %off, %u0; add.u64 %qhp, %qhp, %off;
    mul.wide.u32 %off, %half, 8;  add.u64 %scp, %wp, 192; add.u64 %scp, %scp, %off;
    cvt.u64.u32 %off, %u0; add.u64 %x0p, %xhp, 8; add.u64 %x0p, %x0p, %off;

    mov.s32 %dp1, 0; mov.s32 %dp2, 0; mov.s32 %dp3, 0; mov.s32 %dp4, 0;

    // 16B-aligned Q6_KA (224B stride): load ALL 48B of segment weights in 3 x 128-bit v4.s32 loads!
    ld.global.v4.s32 {%ql0, %ql1, %ql2, %ql3}, [%qlp];
    ld.global.v4.s32 {%ql4, %ql5, %ql6, %ql7}, [%qlp + 32];
    ld.global.v4.s32 {%qh0, %qh1, %qh2, %qh3}, [%qhp];

    // Words 0..1
    ld.global.v2.s32 {%xw0, %xw4}, [%x0p];
    ld.global.v2.s32 {%xw1, %xw5}, [%x0p + 40];
    ld.global.v2.s32 {%xw2, %xw6}, [%x0p + 80];
    ld.global.v2.s32 {%xw3, %xw7}, [%x0p + 120];
    and.b32 %q1, %ql0, 0x0f0f0f0f; and.b32 %q2, %qh0, 0x03030303; shl.b32 %q2, %q2, 4; or.b32 %q1, %q1, %q2;
    add.s32 %q1, %q1, 0x60606060; xor.b32 %q1, %q1, 0x80808080; dp4a.s32.s32 %dp1, %q1, %xw0, %dp1;
    and.b32 %q2, %ql4, 0x0f0f0f0f; shr.b32 %q3, %qh0, 2; and.b32 %q3, %q3, 0x03030303; shl.b32 %q3, %q3, 4; or.b32 %q2, %q2, %q3;
    add.s32 %q2, %q2, 0x60606060; xor.b32 %q2, %q2, 0x80808080; dp4a.s32.s32 %dp2, %q2, %xw1, %dp2;
    shr.b32 %q3, %ql0, 4; and.b32 %q3, %q3, 0x0f0f0f0f; shr.b32 %q4, %qh0, 4; and.b32 %q4, %q4, 0x03030303; shl.b32 %q4, %q4, 4; or.b32 %q3, %q3, %q4;
    add.s32 %q3, %q3, 0x60606060; xor.b32 %q3, %q3, 0x80808080; dp4a.s32.s32 %dp3, %q3, %xw2, %dp3;
    shr.b32 %q4, %ql4, 4; and.b32 %q4, %q4, 0x0f0f0f0f; shr.b32 %q1, %qh0, 6; and.b32 %q1, %q1, 0x03030303; shl.b32 %q1, %q1, 4; or.b32 %q4, %q4, %q1;
    add.s32 %q4, %q4, 0x60606060; xor.b32 %q4, %q4, 0x80808080; dp4a.s32.s32 %dp4, %q4, %xw3, %dp4;

    and.b32 %q1, %ql1, 0x0f0f0f0f; and.b32 %q2, %qh1, 0x03030303; shl.b32 %q2, %q2, 4; or.b32 %q1, %q1, %q2;
    add.s32 %q1, %q1, 0x60606060; xor.b32 %q1, %q1, 0x80808080; dp4a.s32.s32 %dp1, %q1, %xw4, %dp1;
    and.b32 %q2, %ql5, 0x0f0f0f0f; shr.b32 %q3, %qh1, 2; and.b32 %q3, %q3, 0x03030303; shl.b32 %q3, %q3, 4; or.b32 %q2, %q2, %q3;
    add.s32 %q2, %q2, 0x60606060; xor.b32 %q2, %q2, 0x80808080; dp4a.s32.s32 %dp2, %q2, %xw5, %dp2;
    shr.b32 %q3, %ql1, 4; and.b32 %q3, %q3, 0x0f0f0f0f; shr.b32 %q4, %qh1, 4; and.b32 %q4, %q4, 0x03030303; shl.b32 %q4, %q4, 4; or.b32 %q3, %q3, %q4;
    add.s32 %q3, %q3, 0x60606060; xor.b32 %q3, %q3, 0x80808080; dp4a.s32.s32 %dp3, %q3, %xw6, %dp3;
    shr.b32 %q4, %ql5, 4; and.b32 %q4, %q4, 0x0f0f0f0f; shr.b32 %q1, %qh1, 6; and.b32 %q1, %q1, 0x03030303; shl.b32 %q1, %q1, 4; or.b32 %q4, %q4, %q1;
    add.s32 %q4, %q4, 0x60606060; xor.b32 %q4, %q4, 0x80808080; dp4a.s32.s32 %dp4, %q4, %xw7, %dp4;

    // Words 2..3
    ld.global.v2.s32 {%xw0, %xw4}, [%x0p + 8];
    ld.global.v2.s32 {%xw1, %xw5}, [%x0p + 48];
    ld.global.v2.s32 {%xw2, %xw6}, [%x0p + 88];
    ld.global.v2.s32 {%xw3, %xw7}, [%x0p + 128];
    and.b32 %q1, %ql2, 0x0f0f0f0f; and.b32 %q2, %qh2, 0x03030303; shl.b32 %q2, %q2, 4; or.b32 %q1, %q1, %q2;
    add.s32 %q1, %q1, 0x60606060; xor.b32 %q1, %q1, 0x80808080; dp4a.s32.s32 %dp1, %q1, %xw0, %dp1;
    and.b32 %q2, %ql6, 0x0f0f0f0f; shr.b32 %q3, %qh2, 2; and.b32 %q3, %q3, 0x03030303; shl.b32 %q3, %q3, 4; or.b32 %q2, %q2, %q3;
    add.s32 %q2, %q2, 0x60606060; xor.b32 %q2, %q2, 0x80808080; dp4a.s32.s32 %dp2, %q2, %xw1, %dp2;
    shr.b32 %q3, %ql2, 4; and.b32 %q3, %q3, 0x0f0f0f0f; shr.b32 %q4, %qh2, 4; and.b32 %q4, %q4, 0x03030303; shl.b32 %q4, %q4, 4; or.b32 %q3, %q3, %q4;
    add.s32 %q3, %q3, 0x60606060; xor.b32 %q3, %q3, 0x80808080; dp4a.s32.s32 %dp3, %q3, %xw2, %dp3;
    shr.b32 %q4, %ql6, 4; and.b32 %q4, %q4, 0x0f0f0f0f; shr.b32 %q1, %qh2, 6; and.b32 %q1, %q1, 0x03030303; shl.b32 %q1, %q1, 4; or.b32 %q4, %q4, %q1;
    add.s32 %q4, %q4, 0x60606060; xor.b32 %q4, %q4, 0x80808080; dp4a.s32.s32 %dp4, %q4, %xw3, %dp4;

    and.b32 %q1, %ql3, 0x0f0f0f0f; and.b32 %q2, %qh3, 0x03030303; shl.b32 %q2, %q2, 4; or.b32 %q1, %q1, %q2;
    add.s32 %q1, %q1, 0x60606060; xor.b32 %q1, %q1, 0x80808080; dp4a.s32.s32 %dp1, %q1, %xw4, %dp1;
    and.b32 %q2, %ql7, 0x0f0f0f0f; shr.b32 %q3, %qh3, 2; and.b32 %q3, %q3, 0x03030303; shl.b32 %q3, %q3, 4; or.b32 %q2, %q2, %q3;
    add.s32 %q2, %q2, 0x60606060; xor.b32 %q2, %q2, 0x80808080; dp4a.s32.s32 %dp2, %q2, %xw5, %dp2;
    shr.b32 %q3, %ql3, 4; and.b32 %q3, %q3, 0x0f0f0f0f; shr.b32 %q4, %qh3, 4; and.b32 %q4, %q4, 0x03030303; shl.b32 %q4, %q4, 4; or.b32 %q3, %q3, %q4;
    add.s32 %q3, %q3, 0x60606060; xor.b32 %q3, %q3, 0x80808080; dp4a.s32.s32 %dp3, %q3, %xw6, %dp3;
    shr.b32 %q4, %ql7, 4; and.b32 %q4, %q4, 0x0f0f0f0f; shr.b32 %q1, %qh3, 6; and.b32 %q1, %q1, 0x03030303; shl.b32 %q1, %q1, 4; or.b32 %q4, %q4, %q1;
    add.s32 %q4, %q4, 0x60606060; xor.b32 %q4, %q4, 0x80808080; dp4a.s32.s32 %dp4, %q4, %xw7, %dp4;

MVQ6K2_ACC:
    ld.global.f32 %dx0, [%xhp]; ld.global.f32 %dx1, [%xhp + 40];
    ld.global.f32 %dx2, [%xhp + 80]; ld.global.f32 %dx3, [%xhp + 120];
    cvt.u64.u32 %off, %seg; add.u64 %addr, %scp, %off;
    ld.global.s8 %sc1, [%addr]; ld.global.s8 %sc2, [%addr + 2]; ld.global.s8 %sc3, [%addr + 4]; ld.global.s8 %sc4, [%addr + 6];
    ld.global.b16 %hd, [%wp + 208]; cvt.f32.f16 %d, %hd;
    mov.f32 %subSum, 0f00000000;
    cvt.rn.f32.s32 %fsc, %sc1; mul.f32 %tmp, %fsc, %dx0; cvt.rn.f32.s32 %fv, %dp1; fma.rn.f32 %subSum, %tmp, %fv, %subSum;
    cvt.rn.f32.s32 %fsc, %sc2; mul.f32 %tmp, %fsc, %dx1; cvt.rn.f32.s32 %fv, %dp2; fma.rn.f32 %subSum, %tmp, %fv, %subSum;
    cvt.rn.f32.s32 %fsc, %sc3; mul.f32 %tmp, %fsc, %dx2; cvt.rn.f32.s32 %fv, %dp3; fma.rn.f32 %subSum, %tmp, %fv, %subSum;
    cvt.rn.f32.s32 %fsc, %sc4; mul.f32 %tmp, %fsc, %dx3; cvt.rn.f32.s32 %fv, %dp4; fma.rn.f32 %subSum, %tmp, %fv, %subSum;
    fma.rn.f32 %acc, %d, %subSum, %acc;

    add.u32 %idx, %idx, 32;
    bra MVQ6K2_LOOP;
MVQ6K2_DONE:
`)
	emitMatVecEpilogue(b, "MVQ6K2")
}

// matvec_iq4_nla_q8_1: 20B aligned IQ4_NLA [f16 d, u16 pad, 16*u8 qs] x 40B Q8_1 via c_iq4nl_lut!
func emitMatVecIQ4_NLA(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_iq4_nla_q8_1(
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
    .reg .u32 %lane, %wid, %row, %bidx, %M, %K, %nBlk, %blk, %addRes, %u0, %j, %qb, %lo, %hi;
    .reg .s32 %dp, %wl, %wh, %xl, %xh;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %xp, %lbase, %laddr;
    .reg .f32 %acc, %dw, %dx, %tmp, %fsum;

    ld.param.u64 %pw, [p_w];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x;
    mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra MVIQ4NL_EXIT;

    mov.u32 %bidx, %ctaid.y;
    shr.u32 %nBlk, %K, 5;

    mul.wide.u32 %off, %row, %nBlk;
    mul.lo.u64 %off, %off, 20;
    add.u64 %wrow, %pw, %off;

    mul.wide.u32 %off, %bidx, %nBlk;
    mul.lo.u64 %off, %off, 40;
    add.u64 %px, %px, %off;

    mov.u64 %lbase, c_iq4nl_lut;
    mov.f32 %acc, 0f00000000;
    mov.u32 %blk, %lane;
MVIQ4NL_LOOP:
    setp.ge.u32 %p0, %blk, %nBlk;
    @%p0 bra MVIQ4NL_DONE;

    mul.wide.u32 %off, %blk, 20;
    add.u64 %wp, %wrow, %off;
    mul.wide.u32 %off, %blk, 40;
    add.u64 %xp, %px, %off;

    ld.global.b16 %hd, [%wp];
    cvt.f32.f16 %dw, %hd;
    ld.global.f32 %dx, [%xp];

    mov.s32 %dp, 0;
    mov.u32 %j, 0;
MVIQ4NL_BYTE:
    setp.ge.u32 %p1, %j, 16;
    @%p1 bra MVIQ4NL_BLK_END;

    cvt.u64.u32 %off, %j;
    add.u64 %addr, %wp, 4; add.u64 %addr, %addr, %off;
    ld.global.u8 %qb, [%addr];
    and.b32 %lo, %qb, 15;
    shr.b32 %hi, %qb, 4;

    cvt.u64.u32 %laddr, %lo; add.u64 %laddr, %lbase, %laddr; ld.const.s8 %wl, [%laddr];
    cvt.u64.u32 %laddr, %hi; add.u64 %laddr, %lbase, %laddr; ld.const.s8 %wh, [%laddr];

    add.u64 %addr, %xp, 8; add.u64 %addr, %addr, %off;
    ld.global.s8 %xl, [%addr];
    ld.global.s8 %xh, [%addr + 16];

    mad.lo.s32 %dp, %wl, %xl, %dp;
    mad.lo.s32 %dp, %wh, %xh, %dp;

    add.u32 %j, %j, 1;
    bra MVIQ4NL_BYTE;

MVIQ4NL_BLK_END:
    cvt.rn.f32.s32 %fsum, %dp;
    mul.f32 %tmp, %dw, %dx;
    fma.rn.f32 %acc, %tmp, %fsum, %acc;

    add.u32 %blk, %blk, 32;
    bra MVIQ4NL_LOOP;
MVIQ4NL_DONE:
`)
	emitMatVecEpilogue(b, "MVIQ4NL")
}

// matvec_iq4_xs_q8_1: 136B IQ4_XS super-block (256 elems) [f16 d, u16 scales_h, u8 scales_l[4], u8 qs[128]] x 8*40B Q8_1!
func emitMatVecIQ4_XS(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_iq4_xs_q8_1(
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
    .reg .u32 %lane, %wid, %row, %bidx, %M, %K, %nSB, %sb, %addRes, %u0, %ib, %j, %sh, %sl, %ls, %sh2, %qb, %lo, %hi;
    .reg .s32 %dp, %wl, %wh, %xl, %xh, %lsi;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %xp, %qsp, %xsp, %lbase, %laddr;
    .reg .f32 %acc, %d, %dx, %subSum, %fsc, %fsum, %tmp;

    ld.param.u64 %pw, [p_w];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x;
    mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra MVIQ4XS_EXIT;

    mov.u32 %bidx, %ctaid.y;
    shr.u32 %nSB, %K, 8;

    mul.wide.u32 %off, %row, %nSB;
    mul.lo.u64 %off, %off, 136;
    add.u64 %wrow, %pw, %off;

    mul.wide.u32 %off, %bidx, %nSB;
    mul.lo.u64 %off, %off, 320;
    add.u64 %px, %px, %off;

    mov.u64 %lbase, c_iq4nl_lut;
    mov.f32 %acc, 0f00000000;
    mov.u32 %sb, %lane;
MVIQ4XS_LOOP:
    setp.ge.u32 %p0, %sb, %nSB;
    @%p0 bra MVIQ4XS_DONE;

    mul.wide.u32 %off, %sb, 136;
    add.u64 %wp, %wrow, %off;
    mul.wide.u32 %off, %sb, 320;
    add.u64 %xp, %px, %off;

    ld.global.b16 %hd, [%wp];
    cvt.f32.f16 %d, %hd;
    ld.global.u16 %sh, [%wp + 2];
    mov.f32 %subSum, 0f00000000;

    mov.u32 %ib, 0;
MVIQ4XS_IB:
    setp.ge.u32 %p1, %ib, 8;
    @%p1 bra MVIQ4XS_SB_END;

    shr.u32 %u0, %ib, 1;
    add.u32 %u0, %u0, 4;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %wp, %off;
    ld.global.u8 %sl, [%addr];
    and.b32 %u0, %ib, 1; shl.b32 %u0, %u0, 2;
    shr.b32 %sl, %sl, %u0; and.b32 %ls, %sl, 15;
    shl.b32 %u0, %ib, 1;
    shr.b32 %sh2, %sh, %u0; and.b32 %sh2, %sh2, 3; shl.b32 %sh2, %sh2, 4;
    or.b32 %ls, %ls, %sh2;
    mov.b32 %lsi, %ls;
    sub.s32 %lsi, %lsi, 32;

    shl.b32 %u0, %ib, 4; add.u32 %u0, %u0, 8;
    cvt.u64.u32 %off, %u0; add.u64 %qsp, %wp, %off;
    mul.wide.u32 %off, %ib, 40; add.u64 %xsp, %xp, %off;
    ld.global.f32 %dx, [%xsp];

    mov.s32 %dp, 0;
    mov.u32 %j, 0;
MVIQ4XS_BYTE:
    setp.ge.u32 %p2, %j, 16;
    @%p2 bra MVIQ4XS_IB_END;

    cvt.u64.u32 %off, %j;
    add.u64 %addr, %qsp, %off;
    ld.global.u8 %qb, [%addr];
    and.b32 %lo, %qb, 15;
    shr.b32 %hi, %qb, 4;

    cvt.u64.u32 %laddr, %lo; add.u64 %laddr, %lbase, %laddr; ld.const.s8 %wl, [%laddr];
    cvt.u64.u32 %laddr, %hi; add.u64 %laddr, %lbase, %laddr; ld.const.s8 %wh, [%laddr];

    add.u64 %addr, %xsp, 8; add.u64 %addr, %addr, %off;
    ld.global.s8 %xl, [%addr];
    ld.global.s8 %xh, [%addr + 16];

    mad.lo.s32 %dp, %wl, %xl, %dp;
    mad.lo.s32 %dp, %wh, %xh, %dp;

    add.u32 %j, %j, 1;
    bra MVIQ4XS_BYTE;

MVIQ4XS_IB_END:
    cvt.rn.f32.s32 %fsc, %lsi;
    mul.f32 %tmp, %fsc, %dx;
    cvt.rn.f32.s32 %fsum, %dp;
    fma.rn.f32 %subSum, %tmp, %fsum, %subSum;

    add.u32 %ib, %ib, 1;
    bra MVIQ4XS_IB;

MVIQ4XS_SB_END:
    fma.rn.f32 %acc, %d, %subSum, %acc;
    add.u32 %sb, %sb, 32;
    bra MVIQ4XS_LOOP;
MVIQ4XS_DONE:
`)
	emitMatVecEpilogue(b, "MVIQ4XS")
}

// matvec_f16_f32: FP16 weights x FP32 activations (8-byte aligned v4.b16 loads).
func emitMatVecF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_f16_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_addRes
) {
    .reg .pred %p<4>;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .u32 %lane, %wid, %row, %bidx, %M, %K, %k4, %i, %addRes, %u0;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %xp;
    .reg .f32 %acc, %tmp, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3;

    ld.param.u64 %pw, [p_w];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x;
    mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra MVF16_EXIT;

    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %row, %K;
    shl.b64 %off, %off, 1;
    add.u64 %wrow, %pw, %off;

    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %off, %off, 2;
    add.u64 %px, %px, %off;

    shr.u32 %k4, %K, 2;
    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %lane;
MVF16_LOOP:
    setp.ge.u32 %p0, %i, %k4;
    @%p0 bra MVF16_DONE;

    mul.wide.u32 %off, %i, 8;
    add.u64 %wp, %wrow, %off;
    ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%wp];
    cvt.f32.f16 %w0, %h0;
    cvt.f32.f16 %w1, %h1;
    cvt.f32.f16 %w2, %h2;
    cvt.f32.f16 %w3, %h3;

    mul.wide.u32 %off, %i, 16;
    add.u64 %xp, %px, %off;
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%xp];

    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;
    fma.rn.f32 %acc, %w2, %x2, %acc;
    fma.rn.f32 %acc, %w3, %x3, %acc;

    add.u32 %i, %i, 32;
    bra MVF16_LOOP;
MVF16_DONE:
`)
	emitMatVecEpilogue(b, "MVF16")
}

// matvec_bf16_f32: BF16 weights x FP32 activations (works on sm_75+ via shift-left-16).
func emitMatVecBF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_bf16_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_addRes
) {
    .reg .pred %p<4>;
    .reg .u16 %h0, %h1, %h2, %h3;
    .reg .u32 %lane, %wid, %row, %bidx, %M, %K, %k4, %i, %addRes, %u0, %b0, %b1, %b2, %b3;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %xp;
    .reg .f32 %acc, %tmp, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3;

    ld.param.u64 %pw, [p_w];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x;
    mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra MVBF16_EXIT;

    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %row, %K;
    shl.b64 %off, %off, 1;
    add.u64 %wrow, %pw, %off;

    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %off, %off, 2;
    add.u64 %px, %px, %off;

    shr.u32 %k4, %K, 2;
    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %lane;
MVBF16_LOOP:
    setp.ge.u32 %p0, %i, %k4;
    @%p0 bra MVBF16_DONE;

    mul.wide.u32 %off, %i, 8;
    add.u64 %wp, %wrow, %off;
    ld.global.v4.u16 {%h0, %h1, %h2, %h3}, [%wp];
    cvt.u32.u16 %b0, %h0; shl.b32 %b0, %b0, 16; mov.b32 %w0, %b0;
    cvt.u32.u16 %b1, %h1; shl.b32 %b1, %b1, 16; mov.b32 %w1, %b1;
    cvt.u32.u16 %b2, %h2; shl.b32 %b2, %b2, 16; mov.b32 %w2, %b2;
    cvt.u32.u16 %b3, %h3; shl.b32 %b3, %b3, 16; mov.b32 %w3, %b3;

    mul.wide.u32 %off, %i, 16;
    add.u64 %xp, %px, %off;
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%xp];

    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;
    fma.rn.f32 %acc, %w2, %x2, %acc;
    fma.rn.f32 %acc, %w3, %x3, %acc;

    add.u32 %i, %i, 32;
    bra MVBF16_LOOP;
MVBF16_DONE:
`)
	emitMatVecEpilogue(b, "MVBF16")
}

// matvec_f32_f32: FP32 weights x FP32 activations (128-bit v4.f32 coalesced loads).
func emitMatVecF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry matvec_f32_f32(
    .param .u64 p_w,
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u64 p_bias,
    .param .u32 p_M,
    .param .u32 p_K,
    .param .u32 p_addRes
) {
    .reg .pred %p<4>;
    .reg .u32 %lane, %wid, %row, %bidx, %M, %K, %k4, %i, %addRes, %u0;
    .reg .u64 %pw, %px, %pout, %pbias, %off, %addr, %wrow, %wp, %xp;
    .reg .f32 %acc, %tmp, %w0, %w1, %w2, %w3, %x0, %x1, %x2, %x3;

    ld.param.u64 %pw, [p_w];
    ld.param.u64 %px, [p_x];
    ld.param.u64 %pout, [p_out];
    ld.param.u64 %pbias, [p_bias];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %addRes, [p_addRes];

    mov.u32 %lane, %tid.x;
    mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x;
    mad.lo.u32 %row, %u0, 4, %wid;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra MVF32_EXIT;

    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %row, %K;
    shl.b64 %off, %off, 2;
    add.u64 %wrow, %pw, %off;

    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %off, %off, 2;
    add.u64 %px, %px, %off;

    shr.u32 %k4, %K, 2;
    mov.f32 %acc, 0f00000000;
    mov.u32 %i, %lane;
MVF32_LOOP:
    setp.ge.u32 %p0, %i, %k4;
    @%p0 bra MVF32_DONE;

    mul.wide.u32 %off, %i, 16;
    add.u64 %wp, %wrow, %off;
    add.u64 %xp, %px, %off;
    ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%wp];
    ld.global.v4.f32 {%x0, %x1, %x2, %x3}, [%xp];

    fma.rn.f32 %acc, %w0, %x0, %acc;
    fma.rn.f32 %acc, %w1, %x1, %acc;
    fma.rn.f32 %acc, %w2, %x2, %acc;
    fma.rn.f32 %acc, %w3, %x3, %acc;

    add.u32 %i, %i, 32;
    bra MVF32_LOOP;
MVF32_DONE:
`)
	emitMatVecEpilogue(b, "MVF32")
}
