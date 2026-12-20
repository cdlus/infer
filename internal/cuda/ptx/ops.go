package ptx

import (
	"fmt"
	"strings"
)

func emitOpKernels(b *strings.Builder) {
	emitEmbedKernels(b)
	emitRMSNormF32(b)
	emitRMSNormF16(b)
	emitRMSNormHeadsF32(b)
	emitRoPEF32(b)
	emitSwiGLU(b)
	emitSwiGLUF16(b)
	emitSwiGLUF16IO(b)
	emitSplitKAddF16ToF32(b)
	emitGeGLU(b)
	emitAddInplace(b)
	emitSoftCap(b)
	emitArgMax(b)
	emitArgMaxF16(b)
	emitArgMaxTop2(b)
	emitArgMaxTop2F16(b)
	emitCtrlAdvanceU32(b)
	emitKVStoreF16(b)
	emitKVCompactTreeF16(b)
	emitKVCompactTreeFP8(b)
	emitFusedQKNormRoPEKVStoreF16(b)
	emitKVStoreQ8_0(b)
	emitAttnDecodeF16SplitK(b)
	emitAttnSplitKReduce(b)
	emitAttnSplitKReduceI8(b)
	emitAttnDecode(b, true) // Q8_0 KV
	emitAttnPrefill(b, false)
	emitAttnPrefill(b, true)
}

// emitEmbedKernels generates embed_<dtype>(w, tokPtr, out, dim, scale)
// Grid: (ceil(dim/256), B, 1), Block: (256, 1, 1)
// Reads tok = tokPtr[blockIdx.y] from device memory so single-token decode (B=1)
// reads dCtrl[0] directly inside a captured CUDA Graph!
func emitEmbedKernels(b *strings.Builder) {
	// 1. embed_f32
	b.WriteString(`
.visible .entry embed_f32(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p0;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %tidx;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr;
    .reg .f32 %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EF32_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    mul.wide.u32 %off, %tok, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pw, %off; ld.global.f32 %v, [%addr];
    mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EF32_DONE:
    ret;
}
`)

	// 2. embed_f16
	b.WriteString(`
.visible .entry embed_f16(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p0;
    .reg .b16 %h;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %tidx;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr;
    .reg .f32 %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EF16_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    mul.wide.u32 %off, %tok, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %pw, %off; ld.global.b16 %h, [%addr]; cvt.f32.f16 %v, %h;
    mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EF16_DONE:
    ret;
}
`)

	// 3. embed_bf16
	b.WriteString(`
.visible .entry embed_bf16(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p0;
    .reg .u16 %h;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %b0, %tidx;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr;
    .reg .f32 %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EBF16_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    mul.wide.u32 %off, %tok, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %pw, %off; ld.global.u16 %h, [%addr];
    cvt.u32.u16 %b0, %h; shl.b32 %b0, %b0, 16; mov.b32 %v, %b0;
    mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EBF16_DONE:
    ret;
}
`)

	// 4. embed_q8_0_soa (Zero-pad 16B-aligned SOA Q8_0: [dim*s8 qs | (dim/32)*f16 d])
	b.WriteString(`
.visible .entry embed_q8_0_soa(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p0;
    .reg .b16 %hd;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %nBlk, %blk, %rowStride, %tidx;
    .reg .s32 %qv;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr, %wrow;
    .reg .f32 %d, %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EQ8S_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    shr.u32 %nBlk, %dim, 5;
    mul.lo.u32 %rowStride, %nBlk, 34; add.u32 %rowStride, %rowStride, 15; and.b32 %rowStride, %rowStride, 0xfffffff0;
    mul.wide.u32 %off, %tok, %rowStride; add.u64 %wrow, %pw, %off;
    cvt.u64.u32 %off, %i; add.u64 %addr, %wrow, %off; ld.global.s8 %qv, [%addr];
    shr.u32 %blk, %i, 5; shl.b32 %u0, %blk, 1; add.u32 %u0, %u0, %dim;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %wrow, %off; ld.global.b16 %hd, [%addr]; cvt.f32.f16 %d, %hd;
    cvt.rn.f32.s32 %v, %qv; mul.f32 %v, %v, %d; mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EQ8S_DONE:
    ret;
}
`)

	// 5. embed_q4_0a (20B aligned block: [f16 d, u16 pad, 16*u8 qs])
	b.WriteString(`
.visible .entry embed_q4_0a(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p<2>;
    .reg .b16 %hd;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %nBlk, %blk, %inBlk, %bi, %qb, %nib, %tidx;
    .reg .s32 %qv;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr, %bp;
    .reg .f32 %d, %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EQ4_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    shr.u32 %nBlk, %dim, 5; shr.u32 %blk, %i, 5; and.b32 %inBlk, %i, 31;
    mul.wide.u32 %off, %tok, %nBlk; cvt.u64.u32 %addr, %blk; add.u64 %off, %off, %addr; mul.lo.u64 %off, %off, 20;
    add.u64 %bp, %pw, %off;
    ld.global.b16 %hd, [%bp]; cvt.f32.f16 %d, %hd;
    and.b32 %bi, %inBlk, 15; add.u32 %u0, %bi, 4;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.u8 %qb, [%addr];
    setp.ge.u32 %p1, %inBlk, 16;
    and.b32 %nib, %qb, 15;
    @%p1 shr.b32 %nib, %qb, 4;
    mov.b32 %qv, %nib; sub.s32 %qv, %qv, 8;
    cvt.rn.f32.s32 %v, %qv; mul.f32 %v, %v, %d; mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EQ4_DONE:
    ret;
}
`)

	// 5b. embed_q5_0a (24B aligned block: [f16 d, u16 pad, u32 qh, 16*u8 qs])
	b.WriteString(`
.visible .entry embed_q5_0a(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p<2>;
    .reg .b16 %hd;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %nBlk, %blk, %inBlk, %bi, %qb, %nib, %qh, %hb, %tidx;
    .reg .s32 %qv;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr, %bp;
    .reg .f32 %d, %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EQ5_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    shr.u32 %nBlk, %dim, 5; shr.u32 %blk, %i, 5; and.b32 %inBlk, %i, 31;
    mul.wide.u32 %off, %tok, %nBlk; cvt.u64.u32 %addr, %blk; add.u64 %off, %off, %addr; mul.lo.u64 %off, %off, 24;
    add.u64 %bp, %pw, %off;
    ld.global.b16 %hd, [%bp]; cvt.f32.f16 %d, %hd;
    ld.global.u32 %qh, [%bp + 4];
    and.b32 %bi, %inBlk, 15; add.u32 %u0, %bi, 8;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.u8 %qb, [%addr];
    setp.ge.u32 %p1, %inBlk, 16;
    and.b32 %nib, %qb, 15;
    @%p1 shr.b32 %nib, %qb, 4;
    shr.b32 %hb, %qh, %inBlk; and.b32 %hb, %hb, 1; shl.b32 %hb, %hb, 4;
    or.b32 %nib, %nib, %hb;
    mov.b32 %qv, %nib; sub.s32 %qv, %qv, 16;
    cvt.rn.f32.s32 %v, %qv; mul.f32 %v, %v, %d; mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EQ5_DONE:
    ret;
}
`)

	// 6. embed_q4_k (144B super-block = 256 elems)
	b.WriteString(`
.visible .entry embed_q4_k(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p<3>;
    .reg .b16 %hd, %hdmin;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %nSB, %sb, %inSB, %sub, %c, %inSub, %qb, %nib, %sc, %mn, %b0, %b1, %b2, %tidx;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr, %bp;
    .reg .f32 %d, %dmin, %fsc, %fmn, %fnib, %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EQ4K_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    shr.u32 %nSB, %dim, 8; shr.u32 %sb, %i, 8; and.b32 %inSB, %i, 255;
    mul.wide.u32 %off, %tok, %nSB; cvt.u64.u32 %addr, %sb; add.u64 %off, %off, %addr; mul.lo.u64 %off, %off, 144;
    add.u64 %bp, %pw, %off;
    ld.global.b16 %hd, [%bp]; cvt.f32.f16 %d, %hd;
    ld.global.b16 %hdmin, [%bp + 2]; cvt.f32.f16 %dmin, %hdmin;
    shr.u32 %sub, %inSB, 5; // 0..7
    shr.u32 %c, %sub, 1;    // 0..3
    and.b32 %inSub, %inSB, 31;
    setp.lt.u32 %p1, %sub, 4;
    @%p1 bra EQ4K_SCLO;
    add.u32 %u0, %sub, 8; cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.u8 %b0, [%addr];
    cvt.u64.u32 %off, %sub; add.u64 %addr, %bp, %off; ld.global.u8 %b1, [%addr];
    add.u32 %u0, %sub, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.u8 %b2, [%addr];
    and.b32 %sc, %b0, 15; shr.b32 %b1, %b1, 6; shl.b32 %b1, %b1, 4; or.b32 %sc, %sc, %b1;
    shr.b32 %mn, %b0, 4;  shr.b32 %b2, %b2, 6; shl.b32 %b2, %b2, 4; or.b32 %mn, %mn, %b2;
    bra EQ4K_SCDONE;
EQ4K_SCLO:
    add.u32 %u0, %sub, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.u8 %b0, [%addr];
    and.b32 %sc, %b0, 63;
    ld.global.u8 %b1, [%addr + 4];
    and.b32 %mn, %b1, 63;
EQ4K_SCDONE:
    shl.b32 %u0, %c, 5; add.u32 %u0, %u0, %inSub; add.u32 %u0, %u0, 16;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.u8 %qb, [%addr];
    and.b32 %u0, %sub, 1;
    setp.ne.u32 %p2, %u0, 0;
    and.b32 %nib, %qb, 15;
    @%p2 shr.b32 %nib, %qb, 4;
    cvt.rn.f32.u32 %fsc, %sc; cvt.rn.f32.u32 %fmn, %mn; cvt.rn.f32.u32 %fnib, %nib;
    mul.f32 %v, %d, %fsc; mul.f32 %v, %v, %fnib;
    neg.f32 %dmin, %dmin;
    fma.rn.f32 %v, %dmin, %fmn, %v;
    mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EQ4K_DONE:
    ret;
}
`)

	// 7. embed_q6_ka (212B aligned super-block = 256 elems)
	b.WriteString(`
.visible .entry embed_q6_ka(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p<2>;
    .reg .b16 %hd;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %nSB, %sb, %inSB, %half, %inH, %q, %l, %qlOff, %qhOff, %qb, %hb, %nib, %hi2, %sh, %tidx;
    .reg .s32 %qv, %sc;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr, %bp;
    .reg .f32 %d, %fsc, %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EQ6K_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    shr.u32 %nSB, %dim, 8; shr.u32 %sb, %i, 8; and.b32 %inSB, %i, 255;
    mul.wide.u32 %off, %tok, %nSB; cvt.u64.u32 %addr, %sb; add.u64 %off, %off, %addr; mul.lo.u64 %off, %off, 224;
    add.u64 %bp, %pw, %off;
    ld.global.b16 %hd, [%bp + 208]; cvt.f32.f16 %d, %hd;
    shr.u32 %half, %inSB, 7; and.b32 %inH, %inSB, 127;
    shr.u32 %q, %inH, 5; and.b32 %l, %inH, 31;
    // qlOff = half*64 + (q&1)*32 + l
    shl.b32 %qlOff, %half, 6; and.b32 %u0, %q, 1; shl.b32 %u0, %u0, 5; add.u32 %qlOff, %qlOff, %u0; add.u32 %qlOff, %qlOff, %l;
    cvt.u64.u32 %off, %qlOff; add.u64 %addr, %bp, %off; ld.global.u8 %qb, [%addr];
    setp.ge.u32 %p1, %q, 2;
    and.b32 %nib, %qb, 15;
    @%p1 shr.b32 %nib, %qb, 4;
    // qhOff = 128 + half*32 + l
    shl.b32 %qhOff, %half, 5; add.u32 %qhOff, %qhOff, %l; add.u32 %qhOff, %qhOff, 128;
    cvt.u64.u32 %off, %qhOff; add.u64 %addr, %bp, %off; ld.global.u8 %hb, [%addr];
    shl.b32 %sh, %q, 1; shr.b32 %hi2, %hb, %sh; and.b32 %hi2, %hi2, 3; shl.b32 %hi2, %hi2, 4;
    or.b32 %nib, %nib, %hi2; mov.b32 %qv, %nib; sub.s32 %qv, %qv, 32;
    // scale at 192 + inSB/16
    shr.u32 %u0, %inSB, 4; add.u32 %u0, %u0, 192;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.s8 %sc, [%addr];
    cvt.rn.f32.s32 %fsc, %sc; cvt.rn.f32.s32 %v, %qv;
    mul.f32 %v, %v, %fsc; mul.f32 %v, %v, %d; mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EQ6K_DONE:
    ret;
}
`)

	// 8. embed_iq4_nla (20B aligned block)
	b.WriteString(`
.visible .entry embed_iq4_nla(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p<2>;
    .reg .b16 %hd;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %nBlk, %blk, %inBlk, %bi, %qb, %nib, %tidx;
    .reg .s32 %qv;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr, %bp, %lbase;
    .reg .f32 %d, %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EIQ4NL_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    shr.u32 %nBlk, %dim, 5; shr.u32 %blk, %i, 5; and.b32 %inBlk, %i, 31;
    mul.wide.u32 %off, %tok, %nBlk; cvt.u64.u32 %addr, %blk; add.u64 %off, %off, %addr; mul.lo.u64 %off, %off, 20;
    add.u64 %bp, %pw, %off;
    ld.global.b16 %hd, [%bp]; cvt.f32.f16 %d, %hd;
    and.b32 %bi, %inBlk, 15; add.u32 %u0, %bi, 4;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.u8 %qb, [%addr];
    setp.ge.u32 %p1, %inBlk, 16;
    and.b32 %nib, %qb, 15; @%p1 shr.b32 %nib, %qb, 4;
    mov.u64 %lbase, c_iq4nl_lut; cvt.u64.u32 %off, %nib; add.u64 %addr, %lbase, %off; ld.const.s8 %qv, [%addr];
    cvt.rn.f32.s32 %v, %qv; mul.f32 %v, %v, %d; mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EIQ4NL_DONE:
    ret;
}
`)

	// 9. embed_iq4_xs (136B super-block)
	b.WriteString(`
.visible .entry embed_iq4_xs(
    .param .u64 p_w,
    .param .u64 p_toks,
    .param .u64 p_out,
    .param .u32 p_dim,
    .param .f32 p_scale
) {
    .reg .pred %p<2>;
    .reg .b16 %hd;
    .reg .u32 %i, %bidx, %dim, %tok, %u0, %nSB, %sb, %inSB, %ib, %inB, %sh, %sl, %ls, %sh2, %bi, %qb, %nib, %tidx;
    .reg .s32 %qv, %lsi;
    .reg .u64 %pw, %ptoks, %pout, %off, %addr, %bp, %lbase;
    .reg .f32 %d, %fsc, %v, %scale;
    ld.param.u64 %pw, [p_w]; ld.param.u64 %ptoks, [p_toks]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %dim, [p_dim]; ld.param.f32 %scale, [p_scale];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %dim; @%p0 bra EIQ4XS_DONE;
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, 4; add.u64 %addr, %ptoks, %off; ld.global.u32 %tok, [%addr];
    shr.u32 %nSB, %dim, 8; shr.u32 %sb, %i, 8; and.b32 %inSB, %i, 255;
    mul.wide.u32 %off, %tok, %nSB; cvt.u64.u32 %addr, %sb; add.u64 %off, %off, %addr; mul.lo.u64 %off, %off, 136;
    add.u64 %bp, %pw, %off;
    ld.global.b16 %hd, [%bp]; cvt.f32.f16 %d, %hd;
    ld.global.u16 %sh, [%bp + 2];
    shr.u32 %ib, %inSB, 5; and.b32 %inB, %inSB, 31;
    shr.u32 %u0, %ib, 1; add.u32 %u0, %u0, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.u8 %sl, [%addr];
    and.b32 %u0, %ib, 1; shl.b32 %u0, %u0, 2; shr.b32 %sl, %sl, %u0; and.b32 %ls, %sl, 15;
    shl.b32 %u0, %ib, 1; shr.b32 %sh2, %sh, %u0; and.b32 %sh2, %sh2, 3; shl.b32 %sh2, %sh2, 4;
    or.b32 %ls, %ls, %sh2; mov.b32 %lsi, %ls; sub.s32 %lsi, %lsi, 32;
    shl.b32 %u0, %ib, 4; and.b32 %bi, %inB, 15; add.u32 %u0, %u0, %bi; add.u32 %u0, %u0, 8;
    cvt.u64.u32 %off, %u0; add.u64 %addr, %bp, %off; ld.global.u8 %qb, [%addr];
    setp.ge.u32 %p1, %inB, 16;
    and.b32 %nib, %qb, 15; @%p1 shr.b32 %nib, %qb, 4;
    mov.u64 %lbase, c_iq4nl_lut; cvt.u64.u32 %off, %nib; add.u64 %addr, %lbase, %off; ld.const.s8 %qv, [%addr];
    cvt.rn.f32.s32 %fsc, %lsi; cvt.rn.f32.s32 %v, %qv;
    mul.f32 %v, %v, %fsc; mul.f32 %v, %v, %d; mul.f32 %v, %v, %scale;
    mul.wide.u32 %off, %bidx, %dim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
EIQ4XS_DONE:
    ret;
}
`)
}

// rmsnorm_f32(float* x, float* w, float* out, u32 K, float eps, u32 addOne)
// Grid: (B, 1, 1), Block: (256, 1, 1)
func emitRMSNormF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry rmsnorm_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_K,
    .param .f32 p_eps,
    .param .u32 p_addOne
) {
    .shared .align 4 .f32 smem[8];
    .reg .pred %p<4>;
    .reg .u32 %tidx, %wid, %lane, %K, %bidx, %i, %addOne;
    .reg .u64 %px, %pw, %pout, %off, %addr, %sbase, %saddr;
    .reg .f32 %eps, %ss, %v, %wv, %invRms, %tmp, %one;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %K, [p_K]; ld.param.f32 %eps, [p_eps]; ld.param.u32 %addOne, [p_addOne];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31; mov.u32 %bidx, %ctaid.x;
    mul.wide.u32 %off, %bidx, %K; shl.b64 %off, %off, 2;
    add.u64 %px, %px, %off; add.u64 %pout, %pout, %off;

    mov.f32 %ss, 0f00000000; mov.u32 %i, %tidx;
RN_SS:
    setp.ge.u32 %p0, %i, %K; @%p0 bra RN_SS_END;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %px, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 256; bra RN_SS;
RN_SS_END:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %saddr, %sbase, %off;
    @%p0 st.shared.f32 [%saddr], %ss;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra RN_WAIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %ss, 0f00000000;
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
RN_WAIT:
    bar.sync 0;
    ld.shared.f32 %invRms, [%sbase];
    mov.f32 %one, 0f3F800000;
    setp.ne.u32 %p2, %addOne, 0;

    mov.u32 %i, %tidx;
RN_WR:
    setp.ge.u32 %p0, %i, %K; @%p0 bra RN_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %px, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pw, %off; ld.global.f32 %wv, [%addr];
    @%p2 add.f32 %wv, %wv, %one;
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %pout, %off; st.global.f32 [%addr], %v;
    add.u32 %i, %i, 256; bra RN_WR;
RN_DONE:
    ret;
}
`)
}

// rmsnorm_f16_f32(float* x, float* w, f16* outF16, u32 K, float eps, u32 addOne)
// Grid: (B, 1, 1), Block: (256, 1, 1) -- Wave 10 fused vectorized RMSNorm directly to FP16!
func emitRMSNormF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry rmsnorm_f16_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_out,
    .param .u32 p_K,
    .param .f32 p_eps,
    .param .u32 p_addOne
) {
    .shared .align 4 .f32 smem[8];
    .reg .pred %p<5>;
    .reg .b16 %h<4>;
    .reg .b32 %pk0, %pk1;
    .reg .u32 %tidx, %wid, %lane, %K, %K4, %bidx, %i, %addOne, %u0;
    .reg .u64 %px, %pw, %pout, %off, %addr, %sbase, %saddr;
    .reg .f32 %eps, %ss, %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %invRms, %tmp, %one;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pw, [p_w]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %K, [p_K]; ld.param.f32 %eps, [p_eps]; ld.param.u32 %addOne, [p_addOne];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31; mov.u32 %bidx, %ctaid.x;
    mul.wide.u32 %off, %bidx, %K;
    shl.b64 %addr, %off, 2; add.u64 %px, %px, %addr;
    shl.b64 %addr, %off, 1; add.u64 %pout, %pout, %addr;

    and.b32 %u0, %K, 3; setp.eq.u32 %p3, %u0, 0;
    shr.u32 %K4, %K, 2;
    mov.f32 %ss, 0f00000000;
    @!%p3 bra RN16_SS_SCAL;

    mov.u32 %i, %tidx;
RN16_SS4:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra RN16_SS_END;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %px, %off;
    ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss;
    fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %i, %i, 256; bra RN16_SS4;

RN16_SS_SCAL:
    mov.u32 %i, %tidx;
RN16_SS1:
    setp.ge.u32 %p0, %i, %K; @%p0 bra RN16_SS_END;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %px, %off; ld.global.f32 %v0, [%addr];
    fma.rn.f32 %ss, %v0, %v0, %ss;
    add.u32 %i, %i, 256; bra RN16_SS1;

RN16_SS_END:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    mov.u64 %sbase, smem;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %saddr, %sbase, %off;
    @%p0 st.shared.f32 [%saddr], %ss;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra RN16_WAIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %ss, 0f00000000;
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
RN16_WAIT:
    bar.sync 0;
    ld.shared.f32 %invRms, [%sbase];
    mov.f32 %one, 0f3F800000;
    setp.ne.u32 %p2, %addOne, 0;
    @!%p3 bra RN16_WR_SCAL;

    mov.u32 %i, %tidx;
RN16_WR4:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra RN16_DONE;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %px, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pw, %off; ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    @%p2 add.f32 %w0, %w0, %one; @%p2 add.f32 %w1, %w1, %one;
    @%p2 add.f32 %w2, %w2, %one; @%p2 add.f32 %w3, %w3, %one;
    mul.f32 %v0, %v0, %invRms; mul.f32 %v0, %v0, %w0; cvt.rn.f16.f32 %h0, %v0;
    mul.f32 %v1, %v1, %invRms; mul.f32 %v1, %v1, %w1; cvt.rn.f16.f32 %h1, %v1;
    mul.f32 %v2, %v2, %invRms; mul.f32 %v2, %v2, %w2; cvt.rn.f16.f32 %h2, %v2;
    mul.f32 %v3, %v3, %invRms; mul.f32 %v3, %v3, %w3; cvt.rn.f16.f32 %h3, %v3;
    mov.b32 %pk0, {%h0, %h1}; mov.b32 %pk1, {%h2, %h3};
    mul.wide.u32 %off, %i, 8; add.u64 %addr, %pout, %off;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
    add.u32 %i, %i, 256; bra RN16_WR4;

RN16_WR_SCAL:
    mov.u32 %i, %tidx;
RN16_WR1:
    setp.ge.u32 %p0, %i, %K; @%p0 bra RN16_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %px, %off; ld.global.f32 %v0, [%addr];
    add.u64 %addr, %pw, %off; ld.global.f32 %w0, [%addr];
    @%p2 add.f32 %w0, %w0, %one;
    mul.f32 %v0, %v0, %invRms; mul.f32 %v0, %v0, %w0; cvt.rn.f16.f32 %h0, %v0;
    mul.wide.u32 %off, %i, 2; add.u64 %addr, %pout, %off; st.global.b16 [%addr], %h0;
    add.u32 %i, %i, 256; bra RN16_WR1;

RN16_DONE:
    ret;
}
`)
}

// rmsnorm_heads_f32(float* x, float* w, u32 nHeads, u32 headDim, float eps, u32 addOne)
// Grid: (nHeads, B, 1), Block: (32, 1, 1) — Qwen3 / Gemma-3 per-head QK-Norm in-place.
func emitRMSNormHeadsF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry rmsnorm_heads_f32(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u32 p_nHeads,
    .param .u32 p_headDim,
    .param .f32 p_eps,
    .param .u32 p_addOne
) {
    .reg .pred %p<3>;
    .reg .u32 %lane, %h, %bidx, %nHeads, %hd, %addOne, %i, %u0;
    .reg .u64 %px, %pw, %off, %addr;
    .reg .f32 %eps, %ss, %v, %wv, %invRms, %tmp, %one;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pw, [p_w];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %hd, [p_headDim];
    ld.param.f32 %eps, [p_eps]; ld.param.u32 %addOne, [p_addOne];

    mov.u32 %lane, %tid.x; mov.u32 %h, %ctaid.x; mov.u32 %bidx, %ctaid.y;
    mad.lo.u32 %u0, %bidx, %nHeads, %h;
    mul.wide.u32 %off, %u0, %hd; shl.b64 %off, %off, 2;
    add.u64 %px, %px, %off;

    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
RNH_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra RNH_SS_END;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %px, %off; ld.global.f32 %v, [%addr];
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra RNH_SS;
RNH_SS_END:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd;
    div.rn.f32 %ss, %ss, %tmp;
    add.f32 %ss, %ss, %eps;
    rsqrt.approx.f32 %invRms, %ss;
    mov.f32 %one, 0f3F800000;
    setp.ne.u32 %p1, %addOne, 0;

    mov.u32 %i, %lane;
RNH_WR:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra RNH_DONE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %px, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %pw, %off; ld.global.f32 %wv, [%addr];
    @%p1 add.f32 %wv, %wv, %one;
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %px, %off; st.global.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra RNH_WR;
RNH_DONE:
    ret;
}
`)
}

// rope_f32(float* q, float* k, float* cosTab, float* sinTab, u32* posPtr, u32 startPos,
//          u32 nQHeads, u32 nKVHeads, u32 headDim, u32 ropeDim, u32 neox)
// Grid: (max(nQHeads, nKVHeads), B, 1), Block: (64, 1, 1) — each thread rotates pairs (i, i+half) or (2i, 2i+1).
// If posPtr != 0, pos = posPtr[0] + blockIdx.y (CUDA Graph compatible!). Else pos = startPos + blockIdx.y.
func emitRoPEF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry rope_f32(
    .param .u64 p_q,
    .param .u64 p_k,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u64 p_posPtr,
    .param .u32 p_startPos,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_rdim,
    .param .u32 p_neox
) {
    .reg .pred %p<5>;
    .reg .u32 %tidx, %h, %bidx, %pos, %startPos, %nQ, %nKV, %hd, %rdim, %half, %neox, %i, %i0, %i1, %u0;
    .reg .u64 %pq, %pk, %pcos, %psin, %ppos, %off, %addr, %base, %a0, %a1;
    .reg .f32 %c, %s, %x0, %x1, %y0, %y1, %t0, %t1;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pk, [p_k];
    ld.param.u64 %pcos, [p_cos]; ld.param.u64 %psin, [p_sin];
    ld.param.u64 %ppos, [p_posPtr];
    ld.param.u32 %startPos, [p_startPos];
    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rdim, [p_rdim]; ld.param.u32 %neox, [p_neox];

    mov.u32 %tidx, %tid.x; mov.u32 %h, %ctaid.x; mov.u32 %bidx, %ctaid.y;
    setp.ne.u64 %p0, %ppos, 0;
    mov.u32 %pos, %startPos;
    @%p0 ld.global.u32 %pos, [%ppos];
    add.u32 %pos, %pos, %bidx;

    shr.u32 %half, %rdim, 1;
    // Advance cos/sin to row pos (each row has half floats)
    mul.wide.u32 %off, %pos, %half; shl.b64 %off, %off, 2;
    add.u64 %pcos, %pcos, %off; add.u64 %psin, %psin, %off;

    setp.ne.u32 %p4, %neox, 0;
    mov.u32 %i, %tidx;
ROPE_LOOP:
    setp.ge.u32 %p0, %i, %half; @%p0 bra ROPE_DONE;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pcos, %off; ld.global.f32 %c, [%addr];
    add.u64 %addr, %psin, %off; ld.global.f32 %s, [%addr];

    // Standard interleaved: (2*i, 2*i+1); NeoX split-half: (i, i+half)
    shl.b32 %i0, %i, 1; add.u32 %i1, %i0, 1;
    @%p4 mov.u32 %i0, %i;
    @%p4 add.u32 %i1, %i, %half;

    // Rotate Q if h < nQ
    setp.lt.u32 %p1, %h, %nQ;
    @!%p1 bra ROPE_K;
    mad.lo.u32 %u0, %bidx, %nQ, %h;
    mul.wide.u32 %off, %u0, %hd; shl.b64 %off, %off, 2;
    add.u64 %base, %pq, %off;
    mul.wide.u32 %off, %i0, 4; add.u64 %a0, %base, %off;
    mul.wide.u32 %off, %i1, 4; add.u64 %a1, %base, %off;
    ld.global.f32 %x0, [%a0]; ld.global.f32 %x1, [%a1];
    mul.f32 %t0, %x0, %c; neg.f32 %t1, %s; fma.rn.f32 %y0, %x1, %t1, %t0;
    mul.f32 %t0, %x0, %s; fma.rn.f32 %y1, %x1, %c, %t0;
    st.global.f32 [%a0], %y0; st.global.f32 [%a1], %y1;

ROPE_K:
    // Rotate K if h < nKV
    setp.lt.u32 %p2, %h, %nKV;
    @!%p2 bra ROPE_NEXT;
    mad.lo.u32 %u0, %bidx, %nKV, %h;
    mul.wide.u32 %off, %u0, %hd; shl.b64 %off, %off, 2;
    add.u64 %base, %pk, %off;
    mul.wide.u32 %off, %i0, 4; add.u64 %a0, %base, %off;
    mul.wide.u32 %off, %i1, 4; add.u64 %a1, %base, %off;
    ld.global.f32 %x0, [%a0]; ld.global.f32 %x1, [%a1];
    mul.f32 %t0, %x0, %c; neg.f32 %t1, %s; fma.rn.f32 %y0, %x1, %t1, %t0;
    mul.f32 %t0, %x0, %s; fma.rn.f32 %y1, %x1, %c, %t0;
    st.global.f32 [%a0], %y0; st.global.f32 [%a1], %y1;

ROPE_NEXT:
    add.u32 %i, %i, 64;
    bra ROPE_LOOP;
ROPE_DONE:
    ret;
}
`)
}

// swiglu_f32(float* gate, float* up, u32 N) -> gate[i] = silu(gate[i]) * up[i]
// Grid: (ceil(N/256), 1, 1), Block: (256, 1, 1)
func emitSwiGLU(b *strings.Builder) {
	b.WriteString(`
.visible .entry swiglu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u32 p_N
) {
    .reg .pred %p0;
    .reg .u32 %i, %N, %u0, %tidx;
    .reg .u64 %pg, %pu, %off, %ag, %au;
    .reg .f32 %g, %u, %e, %sig, %one;

    ld.param.u64 %pg, [p_gate]; ld.param.u64 %pu, [p_up]; ld.param.u32 %N, [p_N];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra SWI_DONE;

    mul.wide.u32 %off, %i, 4;
    add.u64 %ag, %pg, %off; add.u64 %au, %pu, %off;
    ld.global.f32 %g, [%ag]; ld.global.f32 %u, [%au];
    // exp(-g) = ex2(-g * log2(e)), log2(e) = 1.44269504 = 0x3FB8AA3B
    neg.f32 %e, %g;
    mul.f32 %e, %e, 0f3FB8AA3B;
    ex2.approx.f32 %e, %e;
    mov.f32 %one, 0f3F800000;
    add.f32 %e, %e, %one;
    rcp.approx.f32 %sig, %e;
    mul.f32 %g, %g, %sig;
    mul.f32 %g, %g, %u;
    st.global.f32 [%ag], %g;
SWI_DONE:
    ret;
}
`)
}

// swiglu_f16_f32(float* gate, float* up, f16* outF16, u32 N)
// Fused vectorized SwiGLU + FP32->FP16 cast (128-bit v4.f32 reads + 64-bit v2.b32 f16 store!)
// Eliminates writing AND re-reading 22MB FP32 dHB on B>=32 prefill!
// Grid: (ceil(N/1024), 1, 1), Block: (256, 1, 1)
func emitSwiGLUF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry swiglu_f16_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .reg .pred %p0;
    .reg .b16 %h0, %h1;
    .reg .b32 %pk0, %pk1;
    .reg .u32 %i, %N, %cta, %tidx;
    .reg .u64 %pg, %pu, %po, %off, %addr;
    .reg .f32 %g<4>, %u<4>, %e, %sig;

    ld.param.u64 %pg, [p_gate]; ld.param.u64 %pu, [p_up]; ld.param.u64 %po, [p_out]; ld.param.u32 %N, [p_N];
    mov.u32 %cta, %ctaid.x; mov.u32 %tidx, %tid.x;
    shl.b32 %cta, %cta, 10; shl.b32 %tidx, %tidx, 2; add.u32 %i, %cta, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra SWI16_DONE;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pg, %off; ld.global.v4.f32 {%g0, %g1, %g2, %g3}, [%addr];
    add.u64 %addr, %pu, %off; ld.global.v4.f32 {%u0, %u1, %u2, %u3}, [%addr];

    neg.f32 %e, %g0; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e; mul.f32 %g0, %g0, %sig; mul.f32 %g0, %g0, %u0;
    neg.f32 %e, %g1; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e; mul.f32 %g1, %g1, %sig; mul.f32 %g1, %g1, %u1;
    cvt.rn.f16.f32 %h0, %g0; cvt.rn.f16.f32 %h1, %g1; mov.b32 %pk0, {%h0, %h1};

    neg.f32 %e, %g2; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e; mul.f32 %g2, %g2, %sig; mul.f32 %g2, %g2, %u2;
    neg.f32 %e, %g3; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e; mul.f32 %g3, %g3, %sig; mul.f32 %g3, %g3, %u3;
    cvt.rn.f16.f32 %h0, %g2; cvt.rn.f16.f32 %h1, %g3; mov.b32 %pk1, {%h0, %h1};

    mul.wide.u32 %off, %i, 2; add.u64 %addr, %po, %off;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
SWI16_DONE:
    ret;
}
`)
}

// swiglu_f16_io(f16* gate, f16* up, f16* outF16, u32 N)
// Wave 13 FP16-in FP16-out vectorized SwiGLU (64-bit v2.b32 loads & stores -> 2x less DRAM read traffic!).
// Grid: (ceil(N/1024), 1, 1), Block: (256, 1, 1)
func emitSwiGLUF16IO(b *strings.Builder) {
	b.WriteString(`
.visible .entry swiglu_f16_io(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .reg .pred %p0;
    .reg .b16 %h0, %h1;
    .reg .b32 %gp0, %gp1, %up0, %up1, %pk0, %pk1;
    .reg .u32 %i, %N, %cta, %tidx;
    .reg .u64 %pg, %pu, %po, %off, %addr;
    .reg .f32 %g<4>, %u<4>, %e, %sig;

    ld.param.u64 %pg, [p_gate]; ld.param.u64 %pu, [p_up]; ld.param.u64 %po, [p_out]; ld.param.u32 %N, [p_N];
    mov.u32 %cta, %ctaid.x; mov.u32 %tidx, %tid.x;
    shl.b32 %cta, %cta, 10; shl.b32 %tidx, %tidx, 2; add.u32 %i, %cta, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra SWI16IO_DONE;

    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %pg, %off; ld.global.v2.b32 {%gp0, %gp1}, [%addr];
    add.u64 %addr, %pu, %off; ld.global.v2.b32 {%up0, %up1}, [%addr];

    mov.b32 {%h0, %h1}, %gp0; cvt.f32.f16 %g0, %h0; cvt.f32.f16 %g1, %h1;
    mov.b32 {%h0, %h1}, %gp1; cvt.f32.f16 %g2, %h0; cvt.f32.f16 %g3, %h1;
    mov.b32 {%h0, %h1}, %up0; cvt.f32.f16 %u0, %h0; cvt.f32.f16 %u1, %h1;
    mov.b32 {%h0, %h1}, %up1; cvt.f32.f16 %u2, %h0; cvt.f32.f16 %u3, %h1;

    neg.f32 %e, %g0; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e; mul.f32 %g0, %g0, %sig; mul.f32 %g0, %g0, %u0;
    neg.f32 %e, %g1; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e; mul.f32 %g1, %g1, %sig; mul.f32 %g1, %g1, %u1;
    cvt.rn.f16.f32 %h0, %g0; cvt.rn.f16.f32 %h1, %g1; mov.b32 %pk0, {%h0, %h1};

    neg.f32 %e, %g2; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e; mul.f32 %g2, %g2, %sig; mul.f32 %g2, %g2, %u2;
    neg.f32 %e, %g3; mul.f32 %e, %e, 0f3FB8AA3B; ex2.approx.f32 %e, %e; add.f32 %e, %e, 0f3F800000; rcp.approx.f32 %sig, %e; mul.f32 %g3, %g3, %sig; mul.f32 %g3, %g3, %u3;
    cvt.rn.f16.f32 %h0, %g2; cvt.rn.f16.f32 %h1, %g3; mov.b32 %pk1, {%h0, %h1};

    add.u64 %addr, %po, %off;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
SWI16IO_DONE:
    ret;
}
`)
}

// splitk_add_f16_to_f32(float* dst, f16* partials, u32 N, u32 splitK)
// Wave 14 non-atomic Split-K epilogue reducer: dst[i] += sum_{s=0..splitK-1} f32(partials[s*N + i])
// Vectorized 4-elem (v2.b32 f16 loads + v4.f32 dst read-modify-write) -> zero atomic contention!
// Grid: (ceil(N/1024), 1, 1), Block: (256, 1, 1)
func emitSplitKAddF16ToF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry splitk_add_f16_to_f32(
    .param .u64 p_dst,
    .param .u64 p_part,
    .param .u32 p_N,
    .param .u32 p_splitK
) {
    .reg .pred %p0;
    .reg .b16 %h0, %h1;
    .reg .b32 %pk0, %pk1;
    .reg .u32 %i, %N, %sk, %s, %cta, %tidx;
    .reg .u64 %pdst, %ppart, %off, %addr, %stride;
    .reg .f32 %a0, %a1, %a2, %a3, %t0, %t1;

    ld.param.u64 %pdst, [p_dst]; ld.param.u64 %ppart, [p_part];
    ld.param.u32 %N, [p_N]; ld.param.u32 %sk, [p_splitK];

    mov.u32 %cta, %ctaid.x; mov.u32 %tidx, %tid.x;
    shl.b32 %cta, %cta, 10; shl.b32 %tidx, %tidx, 2; add.u32 %i, %cta, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra SKA_DONE;

    mul.wide.u32 %off, %i, 4; add.u64 %pdst, %pdst, %off;
    ld.global.v4.f32 {%a0, %a1, %a2, %a3}, [%pdst];

    mul.wide.u32 %off, %i, 2; add.u64 %addr, %ppart, %off;
    mul.wide.u32 %stride, %N, 2;
    mov.u32 %s, 0;
SKA_LOOP:
    setp.ge.u32 %p0, %s, %sk; @%p0 bra SKA_STORE;
    ld.global.v2.b32 {%pk0, %pk1}, [%addr];
    mov.b32 {%h0, %h1}, %pk0; cvt.f32.f16 %t0, %h0; cvt.f32.f16 %t1, %h1; add.f32 %a0, %a0, %t0; add.f32 %a1, %a1, %t1;
    mov.b32 {%h0, %h1}, %pk1; cvt.f32.f16 %t0, %h0; cvt.f32.f16 %t1, %h1; add.f32 %a2, %a2, %t0; add.f32 %a3, %a3, %t1;
    add.u64 %addr, %addr, %stride;
    add.u32 %s, %s, 1;
    bra SKA_LOOP;
SKA_STORE:
    st.global.v4.f32 [%pdst], {%a0, %a1, %a2, %a3};
SKA_DONE:
    ret;
}
`)
}

// geglu_f32(float* gate, float* up, u32 N) -> gate[i] = gelu_tanh(gate[i]) * up[i]
func emitGeGLU(b *strings.Builder) {
	b.WriteString(`
.visible .entry geglu_f32(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u32 p_N
) {
    .reg .pred %p0;
    .reg .u32 %i, %N, %u0, %tidx;
    .reg .u64 %pg, %pu, %off, %ag, %au;
    .reg .f32 %g, %u, %g3, %z, %e, %th, %one;

    ld.param.u64 %pg, [p_gate]; ld.param.u64 %pu, [p_up]; ld.param.u32 %N, [p_N];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra GEG_DONE;

    mul.wide.u32 %off, %i, 4;
    add.u64 %ag, %pg, %off; add.u64 %au, %pu, %off;
    ld.global.f32 %g, [%ag]; ld.global.f32 %u, [%au];
    // z = sqrt(2/pi) * (g + 0.044715 * g^3); sqrt(2/pi)=0.79788456 (0x3F4C422A), 0.044715 (0x3D372713)
    mul.f32 %g3, %g, %g; mul.f32 %g3, %g3, %g;
    fma.rn.f32 %z, %g3, 0f3D372713, %g;
    mul.f32 %z, %z, 0f3F4C422A;
    // tanh(z) = 2 / (1 + exp(-2z)) - 1;  -2*log2(e) = -2.88539008 (0xC038AA3B)
    mul.f32 %e, %z, 0fC038AA3B;
    ex2.approx.f32 %e, %e;
    mov.f32 %one, 0f3F800000;
    add.f32 %e, %e, %one;
    rcp.approx.f32 %th, %e; // 1/(1+exp(-2z)) = 0.5*(1+tanh(z))!
    mul.f32 %g, %g, %th;
    mul.f32 %g, %g, %u;
    st.global.f32 [%ag], %g;
GEG_DONE:
    ret;
}
`)
}

// add_inplace_f32(float* dst, float* src, u32 N) -> dst[i] += src[i]
func emitAddInplace(b *strings.Builder) {
	b.WriteString(`
.visible .entry add_inplace_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_N
) {
    .reg .pred %p0;
    .reg .u32 %i, %N, %u0, %tidx;
    .reg .u64 %pd, %ps, %off, %ad, %as;
    .reg .f32 %a, %b;
    ld.param.u64 %pd, [p_dst]; ld.param.u64 %ps, [p_src]; ld.param.u32 %N, [p_N];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra ADD_DONE;
    mul.wide.u32 %off, %i, 4; add.u64 %ad, %pd, %off; add.u64 %as, %ps, %off;
    ld.global.f32 %a, [%ad]; ld.global.f32 %b, [%as];
    add.f32 %a, %a, %b; st.global.f32 [%ad], %a;
ADD_DONE:
    ret;
}
`)
}

// softcap_f32(float* x, u32 N, float cap) -> x[i] = cap * tanh(x[i] / cap)
func emitSoftCap(b *strings.Builder) {
	b.WriteString(`
.visible .entry softcap_f32(
    .param .u64 p_x,
    .param .u32 p_N,
    .param .f32 p_cap
) {
    .reg .pred %p0;
    .reg .u32 %i, %N, %u0, %tidx;
    .reg .u64 %px, %off, %ax;
    .reg .f32 %v, %cap, %z, %e, %th;
    ld.param.u64 %px, [p_x]; ld.param.u32 %N, [p_N]; ld.param.f32 %cap, [p_cap];
    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra SC_DONE;
    mul.wide.u32 %off, %i, 4; add.u64 %ax, %px, %off;
    ld.global.f32 %v, [%ax];
    div.rn.f32 %z, %v, %cap;
    mul.f32 %e, %z, 0fC038AA3B;
    ex2.approx.f32 %e, %e;
    add.f32 %e, %e, 0f3F800000;
    div.rn.f32 %th, 0f40000000, %e;
    sub.f32 %th, %th, 0f3F800000;
    mul.f32 %v, %cap, %th;
    st.global.f32 [%ax], %v;
SC_DONE:
    ret;
}
`)
}

// argmax_f32(float* logits, u32* outIdx, u32 N)
// Grid: (1, B, 1), Block: (256, 1, 1) — reduces B arbitrary-vocab rows into B uint32 indices on GPU!
func emitArgMax(b *strings.Builder) {
	b.WriteString(`
.visible .entry argmax_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .shared .align 4 .f32 s_val[8];
    .shared .align 4 .u32 s_idx[8];
    .reg .pred %p<4>;
    .reg .u32 %tidx, %wid, %lane, %bidx, %N, %N4, %i, %idx, %bestI, %oI;
    .reg .u64 %px, %pout, %off, %addr, %svBase, %siBase;
    .reg .f32 %bestV, %v, %v0, %v1, %v2, %v3, %oV;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u32 %N, [p_N];
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, %N; shl.b64 %off, %off, 2; add.u64 %px, %px, %off;
    mul.wide.u32 %off, %bidx, 4; add.u64 %pout, %pout, %off;
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;

    mov.f32 %bestV, 0fFF7FFFFF; // -FLT_MAX
    mov.u32 %bestI, 0;
    and.b32 %idx, %N, 3;
    setp.ne.u32 %p0, %idx, 0;
    shr.u32 %N4, %N, 2;
    @%p0 mov.u32 %N4, 0;
    mov.u32 %i, %tidx;
AM_VLOOP:
    setp.ge.u32 %p0, %i, %N4; @%p0 bra AM_TAIL_INIT;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %px, %off;
    ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    shl.b32 %idx, %i, 2;
    setp.gt.f32 %p1, %v0, %bestV; @%p1 mov.f32 %bestV, %v0; @%p1 mov.u32 %bestI, %idx;
    setp.gt.f32 %p1, %v1, %bestV; @%p1 mov.f32 %bestV, %v1; @%p1 add.u32 %bestI, %idx, 1;
    setp.gt.f32 %p1, %v2, %bestV; @%p1 mov.f32 %bestV, %v2; @%p1 add.u32 %bestI, %idx, 2;
    setp.gt.f32 %p1, %v3, %bestV; @%p1 mov.f32 %bestV, %v3; @%p1 add.u32 %bestI, %idx, 3;
    add.u32 %i, %i, 256; bra AM_VLOOP;
AM_TAIL_INIT:
    shl.b32 %i, %N4, 2; add.u32 %i, %i, %tidx;
AM_LOOP:
    setp.ge.u32 %p0, %i, %N; @%p0 bra AM_REDUCE;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %px, %off; ld.global.nc.f32 %v, [%addr];
    setp.gt.f32 %p1, %v, %bestV;
    @%p1 mov.f32 %bestV, %v;
    @%p1 mov.u32 %bestI, %i;
    add.u32 %i, %i, 256; bra AM_LOOP;

AM_REDUCE:
`)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    @%%p1 mov.f32 %%bestV, %%oV;
    @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    mov.u64 %svBase, s_val; mov.u64 %siBase, s_idx;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %svBase, %off; @%p0 st.shared.f32 [%addr], %bestV;
    @%p0 add.u64 %addr, %siBase, %off; @%p0 st.shared.u32 [%addr], %bestI;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra AM_EXIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %svBase, %off; @%p1 ld.shared.f32 %bestV, [%addr];
    @%p1 add.u64 %addr, %siBase, %off; @%p1 ld.shared.u32 %bestI, [%addr];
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
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.u32 [%pout], %bestI;
AM_EXIT:
    ret;
}
`)
}

// argmax_top2_f32(float* logits, u32* outTop2Margin, u32 N)
// Grid: (1, B, 1), Block: (256, 1, 1) — 128-bit vectorized Top-1, Top-2 distinct token IDs
// AND exact log-odds confidence margin (v1 - v2) stored as 3 x u32 [top1, top2, f32bits(margin)]
// per row at outTop2Margin[b*3 + 0..2] for OPT-Tree / DEAGLE dynamic speculative tree drafting!
func emitArgMaxTop2(b *strings.Builder) {
	emitMerge := func(lbl string, cv, ci string) {
		fmt.Fprintf(b, `    setp.eq.u32 %%p0, %s, %%i1; @%%p0 bra %s;
    setp.gt.f32 %%p1, %s, %%v1;
    @%%p1 mov.f32 %%v2, %%v1; @%%p1 mov.u32 %%i2, %%i1;
    @%%p1 mov.f32 %%v1, %s;   @%%p1 mov.u32 %%i1, %s;
    @%%p1 bra %s;
    setp.gt.f32 %%p2, %s, %%v2;
    @%%p2 mov.f32 %%v2, %s;   @%%p2 mov.u32 %%i2, %s;
%s:
`, ci, lbl, cv, cv, ci, lbl, cv, cv, ci, lbl)
	}
	emitScanElem := func(lbl, valReg, idxExpr string) {
		fmt.Fprintf(b, `    setp.gt.f32 %%p1, %s, %%v1;
    @%%p1 mov.f32 %%v2, %%v1; @%%p1 mov.u32 %%i2, %%i1;
    @%%p1 mov.f32 %%v1, %s;   @%%p1 %s;
    @%%p1 bra %s;
    setp.gt.f32 %%p2, %s, %%v2;
    @%%p2 mov.f32 %%v2, %s;   @%%p2 %s;
%s:
`, valReg, valReg, idxExpr, lbl, valReg, valReg, strings.ReplaceAll(idxExpr, "%i1", "%i2"), lbl)
	}
	b.WriteString(`
.visible .entry argmax_top2_f32(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .shared .align 4 .f32 s_v1[8];
    .shared .align 4 .u32 s_i1[8];
    .shared .align 4 .f32 s_v2[8];
    .shared .align 4 .u32 s_i2[8];
    .reg .pred %p<4>;
    .reg .u32 %tidx, %wid, %lane, %bidx, %N, %N4, %i, %idx, %i1, %i2, %oi1, %oi2;
    .reg .u64 %px, %pout, %off, %addr, %sv1B, %si1B, %sv2B, %si2B;
    .reg .f32 %v1, %v2, %ov1, %ov2, %v, %f0, %f1, %f2, %f3;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u32 %N, [p_N];
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, %N; shl.b64 %off, %off, 2; add.u64 %px, %px, %off;
    mul.wide.u32 %off, %bidx, 12; add.u64 %pout, %pout, %off;
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;

    mov.f32 %v1, 0fFF7FFFFF; mov.u32 %i1, 0;
    mov.f32 %v2, 0fFF7FFFFF; mov.u32 %i2, 1;
    and.b32 %idx, %N, 3;
    setp.ne.u32 %p0, %idx, 0;
    shr.u32 %N4, %N, 2;
    @%p0 mov.u32 %N4, 0;
    mov.u32 %i, %tidx;
AMT2_VLOOP:
    setp.ge.u32 %p0, %i, %N4; @%p0 bra AMT2_TINIT;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %px, %off;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr];
    shl.b32 %idx, %i, 2;
`)
	emitScanElem("AMT2_S0", "%f0", "mov.u32 %i1, %idx")
	emitScanElem("AMT2_S1", "%f1", "add.u32 %i1, %idx, 1")
	emitScanElem("AMT2_S2", "%f2", "add.u32 %i1, %idx, 2")
	emitScanElem("AMT2_S3", "%f3", "add.u32 %i1, %idx, 3")
	b.WriteString(`    add.u32 %i, %i, 256; bra AMT2_VLOOP;
AMT2_TINIT:
    shl.b32 %i, %N4, 2; add.u32 %i, %i, %tidx;
AMT2_LOOP:
    setp.ge.u32 %p0, %i, %N; @%p0 bra AMT2_WRED;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %px, %off; ld.global.nc.f32 %v, [%addr];
    setp.gt.f32 %p1, %v, %v1;
    @%p1 mov.f32 %v2, %v1; @%p1 mov.u32 %i2, %i1;
    @%p1 mov.f32 %v1, %v;  @%p1 mov.u32 %i1, %i;
    @%p1 bra AMT2_NEXT;
    setp.gt.f32 %p2, %v, %v2;
    @%p2 mov.f32 %v2, %v;  @%p2 mov.u32 %i2, %i;
AMT2_NEXT:
    add.u32 %i, %i, 256; bra AMT2_LOOP;

AMT2_WRED:
`)
	for idx, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%ov1, %%v1, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oi1, %%i1, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%ov2, %%v2, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oi2, %%i2, %d, 31, 0xffffffff;
`, off, off, off, off)
		emitMerge(fmt.Sprintf("AMT2_W%dA", idx), "%ov1", "%oi1")
		emitMerge(fmt.Sprintf("AMT2_W%dB", idx), "%ov2", "%oi2")
	}
	b.WriteString(`
    mov.u64 %sv1B, s_v1; mov.u64 %si1B, s_i1;
    mov.u64 %sv2B, s_v2; mov.u64 %si2B, s_i2;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sv1B, %off; @%p0 st.shared.f32 [%addr], %v1;
    @%p0 add.u64 %addr, %si1B, %off; @%p0 st.shared.u32 [%addr], %i1;
    @%p0 add.u64 %addr, %sv2B, %off; @%p0 st.shared.f32 [%addr], %v2;
    @%p0 add.u64 %addr, %si2B, %off; @%p0 st.shared.u32 [%addr], %i2;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra AMT2_EXIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %v1, 0fFF7FFFFF; mov.u32 %i1, 0;
    mov.f32 %v2, 0fFF7FFFFF; mov.u32 %i2, 1;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %sv1B, %off; @%p1 ld.shared.f32 %v1, [%addr];
    @%p1 add.u64 %addr, %si1B, %off; @%p1 ld.shared.u32 %i1, [%addr];
    @%p1 add.u64 %addr, %sv2B, %off; @%p1 ld.shared.f32 %v2, [%addr];
    @%p1 add.u64 %addr, %si2B, %off; @%p1 ld.shared.u32 %i2, [%addr];
`)
	for idx, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%ov1, %%v1, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oi1, %%i1, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%ov2, %%v2, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oi2, %%i2, %d, 31, 0xffffffff;
`, off, off, off, off)
		emitMerge(fmt.Sprintf("AMT2_B%dA", idx), "%ov1", "%oi1")
		emitMerge(fmt.Sprintf("AMT2_B%dB", idx), "%ov2", "%oi2")
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 sub.f32 %v, %v1, %v2;
    @%p0 st.global.u32 [%pout], %i1;
    @%p0 st.global.u32 [%pout + 4], %i2;
    @%p0 st.global.f32 [%pout + 8], %v;
AMT2_EXIT:
    ret;
}
`)
}

// argmax_top2_f16(f16* logitsF16, u32* outTop2Margin, u32 N)
// Grid: (1, B, 1), Block: (256, 1, 1) — 128-bit vectorized (8x FP16/load) Top-1, Top-2 distinct IDs
// + exact confidence margin (v1 - v2) into [top1, top2, f32bits(margin)] (halves draft LM-head traffic!).
func emitArgMaxTop2F16(b *strings.Builder) {
	emitMerge := func(lbl string, cv, ci string) {
		fmt.Fprintf(b, `    setp.eq.u32 %%p0, %s, %%i1; @%%p0 bra %s;
    setp.gt.f32 %%p1, %s, %%v1;
    @%%p1 mov.f32 %%v2, %%v1; @%%p1 mov.u32 %%i2, %%i1;
    @%%p1 mov.f32 %%v1, %s;   @%%p1 mov.u32 %%i1, %s;
    @%%p1 bra %s;
    setp.gt.f32 %%p2, %s, %%v2;
    @%%p2 mov.f32 %%v2, %s;   @%%p2 mov.u32 %%i2, %s;
%s:
`, ci, lbl, cv, cv, ci, lbl, cv, cv, ci, lbl)
	}
	b.WriteString(`
.visible .entry argmax_top2_f16(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .shared .align 4 .f32 s_v1[8];
    .shared .align 4 .u32 s_i1[8];
    .shared .align 4 .f32 s_v2[8];
    .shared .align 4 .u32 s_i2[8];
    .reg .pred %p<4>;
    .reg .b16 %h0, %h1;
    .reg .b32 %w0, %w1, %w2, %w3;
    .reg .u32 %tidx, %wid, %lane, %bidx, %N, %N8, %i, %idx, %i1, %i2, %oi1, %oi2;
    .reg .u64 %px, %pout, %off, %addr, %sv1B, %si1B, %sv2B, %si2B;
    .reg .f32 %v1, %v2, %ov1, %ov2, %v;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u32 %N, [p_N];
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, %N; shl.b64 %off, %off, 1; add.u64 %px, %px, %off;
    mul.wide.u32 %off, %bidx, 12; add.u64 %pout, %pout, %off;
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;

    mov.f32 %v1, 0fFF7FFFFF; mov.u32 %i1, 0;
    mov.f32 %v2, 0fFF7FFFFF; mov.u32 %i2, 1;
    and.b32 %idx, %N, 7;
    setp.ne.u32 %p0, %idx, 0;
    shr.u32 %N8, %N, 3;
    @%p0 mov.u32 %N8, 0;
    mov.u32 %i, %tidx;
AMT2H_VLOOP:
    setp.ge.u32 %p0, %i, %N8; @%p0 bra AMT2H_TINIT;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %px, %off;
    ld.global.nc.v4.b32 {%w0, %w1, %w2, %w3}, [%addr];
    shl.b32 %idx, %i, 3;
`)
	wRegs := [4]string{"%w0", "%w1", "%w2", "%w3"}
	for p := 0; p < 4; p++ {
		fmt.Fprintf(b, `    mov.b32 {%%h0, %%h1}, %s;
    cvt.f32.f16 %%v, %%h0;
    setp.gt.f32 %%p1, %%v, %%v1;
    @%%p1 mov.f32 %%v2, %%v1; @%%p1 mov.u32 %%i2, %%i1;
    @%%p1 mov.f32 %%v1, %%v;  @%%p1 add.u32 %%i1, %%idx, %d;
    @%%p1 bra AMT2H_A%d;
    setp.gt.f32 %%p2, %%v, %%v2;
    @%%p2 mov.f32 %%v2, %%v;  @%%p2 add.u32 %%i2, %%idx, %d;
AMT2H_A%d:
    cvt.f32.f16 %%v, %%h1;
    setp.gt.f32 %%p1, %%v, %%v1;
    @%%p1 mov.f32 %%v2, %%v1; @%%p1 mov.u32 %%i2, %%i1;
    @%%p1 mov.f32 %%v1, %%v;  @%%p1 add.u32 %%i1, %%idx, %d;
    @%%p1 bra AMT2H_B%d;
    setp.gt.f32 %%p2, %%v, %%v2;
    @%%p2 mov.f32 %%v2, %%v;  @%%p2 add.u32 %%i2, %%idx, %d;
AMT2H_B%d:
`, wRegs[p], p*2, p, p*2, p, p*2+1, p, p*2+1, p)
	}
	b.WriteString(`    add.u32 %i, %i, 256; bra AMT2H_VLOOP;
AMT2H_TINIT:
    shl.b32 %i, %N8, 3; add.u32 %i, %i, %tidx;
AMT2H_LOOP:
    setp.ge.u32 %p0, %i, %N; @%p0 bra AMT2H_WRED;
    mul.wide.u32 %off, %i, 2; add.u64 %addr, %px, %off; ld.global.nc.b16 %h0, [%addr];
    cvt.f32.f16 %v, %h0;
    setp.gt.f32 %p1, %v, %v1;
    @%p1 mov.f32 %v2, %v1; @%p1 mov.u32 %i2, %i1;
    @%p1 mov.f32 %v1, %v;  @%p1 mov.u32 %i1, %i;
    @%p1 bra AMT2H_NEXT;
    setp.gt.f32 %p2, %v, %v2;
    @%p2 mov.f32 %v2, %v;  @%p2 mov.u32 %i2, %i;
AMT2H_NEXT:
    add.u32 %i, %i, 256; bra AMT2H_LOOP;

AMT2H_WRED:
`)
	for idx, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%ov1, %%v1, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oi1, %%i1, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%ov2, %%v2, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oi2, %%i2, %d, 31, 0xffffffff;
`, off, off, off, off)
		emitMerge(fmt.Sprintf("AMT2H_W%dA", idx), "%ov1", "%oi1")
		emitMerge(fmt.Sprintf("AMT2H_W%dB", idx), "%ov2", "%oi2")
	}
	b.WriteString(`
    mov.u64 %sv1B, s_v1; mov.u64 %si1B, s_i1;
    mov.u64 %sv2B, s_v2; mov.u64 %si2B, s_i2;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sv1B, %off; @%p0 st.shared.f32 [%addr], %v1;
    @%p0 add.u64 %addr, %si1B, %off; @%p0 st.shared.u32 [%addr], %i1;
    @%p0 add.u64 %addr, %sv2B, %off; @%p0 st.shared.f32 [%addr], %v2;
    @%p0 add.u64 %addr, %si2B, %off; @%p0 st.shared.u32 [%addr], %i2;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra AMT2H_EXIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %v1, 0fFF7FFFFF; mov.u32 %i1, 0;
    mov.f32 %v2, 0fFF7FFFFF; mov.u32 %i2, 1;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %sv1B, %off; @%p1 ld.shared.f32 %v1, [%addr];
    @%p1 add.u64 %addr, %si1B, %off; @%p1 ld.shared.u32 %i1, [%addr];
    @%p1 add.u64 %addr, %sv2B, %off; @%p1 ld.shared.f32 %v2, [%addr];
    @%p1 add.u64 %addr, %si2B, %off; @%p1 ld.shared.u32 %i2, [%addr];
`)
	for idx, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%ov1, %%v1, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oi1, %%i1, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%ov2, %%v2, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oi2, %%i2, %d, 31, 0xffffffff;
`, off, off, off, off)
		emitMerge(fmt.Sprintf("AMT2H_B%dA", idx), "%ov1", "%oi1")
		emitMerge(fmt.Sprintf("AMT2H_B%dB", idx), "%ov2", "%oi2")
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 sub.f32 %v, %v1, %v2;
    @%p0 st.global.u32 [%pout], %i1;
    @%p0 st.global.u32 [%pout + 4], %i2;
    @%p0 st.global.f32 [%pout + 8], %v;
AMT2H_EXIT:
    ret;
}
`)
}

// kv_compact_tree_f16(u64* kPtrs, u64* vPtrs, u32* srcSlots, u32 dstBase, u32 count, u32 kvDim, u32 seqCap)
// Compacts accepted token-tree KV slots [srcSlots[0..count-1]] -> [dstBase + 0..count-1] across ALL layers
// in ONE launch (~3 us on L4!). Requires topological order (srcSlots[k] >= dstBase+k) for race-free in-place copy.
// Grid: (nLayers, 1, 1), Block: (256, 1, 1)
func emitKVCompactTreeF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry kv_compact_tree_f16(
    .param .u64 p_kPtrs,
    .param .u64 p_vPtrs,
    .param .u64 p_srcSlots,
    .param .u32 p_dstBase,
    .param .u32 p_count,
    .param .u32 p_kvDim,
    .param .u32 p_seqCap
) {
    .reg .pred %p<3>;
    .reg .b32 %w;
    .reg .u32 %tidx, %layer, %dstBase, %count, %kvDim, %kvDim2, %seqCap, %k, %src, %dst, %i;
    .reg .u64 %pkPtrs, %pvPtrs, %pSrc, %pkc, %pvc, %sOff, %dOff, %off, %addr;

    ld.param.u64 %pkPtrs, [p_kPtrs]; ld.param.u64 %pvPtrs, [p_vPtrs]; ld.param.u64 %pSrc, [p_srcSlots];
    ld.param.u32 %dstBase, [p_dstBase]; ld.param.u32 %count, [p_count];
    ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %seqCap, [p_seqCap];

    mov.u32 %tidx, %tid.x; mov.u32 %layer, %ctaid.x;
    mul.wide.u32 %off, %layer, 8;
    add.u64 %addr, %pkPtrs, %off; ld.global.nc.u64 %pkc, [%addr];
    add.u64 %addr, %pvPtrs, %off; ld.global.nc.u64 %pvc, [%addr];
    shr.u32 %kvDim2, %kvDim, 1; // copy 4 bytes (2 x f16) per iteration

    mov.u32 %k, 0;
KVCT16_K:
    setp.ge.u32 %p0, %k, %count; @%p0 bra KVCT16_EXIT;
    mul.wide.u32 %off, %k, 4; add.u64 %addr, %pSrc, %off; ld.global.nc.u32 %src, [%addr];
    add.u32 %dst, %dstBase, %k;
    rem.u32 %src, %src, %seqCap;
    rem.u32 %dst, %dst, %seqCap;
    setp.eq.u32 %p1, %src, %dst; @%p1 bra KVCT16_NEXT;
    mul.wide.u32 %sOff, %src, %kvDim; shl.b64 %sOff, %sOff, 1;
    mul.wide.u32 %dOff, %dst, %kvDim; shl.b64 %dOff, %dOff, 1;
    mov.u32 %i, %tidx;
KVCT16_I:
    setp.ge.u32 %p2, %i, %kvDim2; @%p2 bra KVCT16_SYNC;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pkc, %sOff; add.u64 %addr, %addr, %off; ld.global.b32 %w, [%addr];
    add.u64 %addr, %pkc, %dOff; add.u64 %addr, %addr, %off; st.global.b32 [%addr], %w;
    add.u64 %addr, %pvc, %sOff; add.u64 %addr, %addr, %off; ld.global.b32 %w, [%addr];
    add.u64 %addr, %pvc, %dOff; add.u64 %addr, %addr, %off; st.global.b32 [%addr], %w;
    add.u32 %i, %i, 256; bra KVCT16_I;
KVCT16_SYNC:
    bar.sync 0;
KVCT16_NEXT:
    add.u32 %k, %k, 1; bra KVCT16_K;
KVCT16_EXIT:
    ret;
}
`)
}

// kv_compact_tree_fp8(u64* kPtrs, u64* vPtrs, u64* ksPtrs, u64* vsPtrs, u32* srcSlots, u32 dstBase, u32 count, u32 kvDim, u32 nKV, u32 seqCap)
// Grid: (nLayers, 1, 1), Block: (256, 1, 1)
func emitKVCompactTreeFP8(b *strings.Builder) {
	b.WriteString(`
.visible .entry kv_compact_tree_fp8(
    .param .u64 p_kPtrs,
    .param .u64 p_vPtrs,
    .param .u64 p_ksPtrs,
    .param .u64 p_vsPtrs,
    .param .u64 p_srcSlots,
    .param .u32 p_dstBase,
    .param .u32 p_count,
    .param .u32 p_kvDim,
    .param .u32 p_nKV,
    .param .u32 p_seqCap
) {
    .reg .pred %p<3>;
    .reg .b32 %w;
    .reg .f32 %sc;
    .reg .u32 %tidx, %layer, %dstBase, %count, %kvDim, %kvDim4, %nKV, %seqCap, %k, %src, %dst, %i;
    .reg .u64 %pkPtrs, %pvPtrs, %pksPtrs, %pvsPtrs, %pSrc, %pkc, %pvc, %pks, %pvs, %sOff, %dOff, %off, %addr;

    ld.param.u64 %pkPtrs, [p_kPtrs]; ld.param.u64 %pvPtrs, [p_vPtrs];
    ld.param.u64 %pksPtrs, [p_ksPtrs]; ld.param.u64 %pvsPtrs, [p_vsPtrs];
    ld.param.u64 %pSrc, [p_srcSlots];
    ld.param.u32 %dstBase, [p_dstBase]; ld.param.u32 %count, [p_count];
    ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %nKV, [p_nKV]; ld.param.u32 %seqCap, [p_seqCap];

    mov.u32 %tidx, %tid.x; mov.u32 %layer, %ctaid.x;
    mul.wide.u32 %off, %layer, 8;
    add.u64 %addr, %pkPtrs, %off;  ld.global.nc.u64 %pkc, [%addr];
    add.u64 %addr, %pvPtrs, %off;  ld.global.nc.u64 %pvc, [%addr];
    add.u64 %addr, %pksPtrs, %off; ld.global.nc.u64 %pks, [%addr];
    add.u64 %addr, %pvsPtrs, %off; ld.global.nc.u64 %pvs, [%addr];
    shr.u32 %kvDim4, %kvDim, 2; // 4 bytes (4 x fp8) per iteration

    mov.u32 %k, 0;
KVCT8_K:
    setp.ge.u32 %p0, %k, %count; @%p0 bra KVCT8_EXIT;
    mul.wide.u32 %off, %k, 4; add.u64 %addr, %pSrc, %off; ld.global.nc.u32 %src, [%addr];
    add.u32 %dst, %dstBase, %k;
    rem.u32 %src, %src, %seqCap;
    rem.u32 %dst, %dst, %seqCap;
    setp.eq.u32 %p1, %src, %dst; @%p1 bra KVCT8_NEXT;
    mul.wide.u32 %sOff, %src, %kvDim;
    mul.wide.u32 %dOff, %dst, %kvDim;
    mov.u32 %i, %tidx;
KVCT8_I:
    setp.ge.u32 %p2, %i, %kvDim4; @%p2 bra KVCT8_SC;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pkc, %sOff; add.u64 %addr, %addr, %off; ld.global.b32 %w, [%addr];
    add.u64 %addr, %pkc, %dOff; add.u64 %addr, %addr, %off; st.global.b32 [%addr], %w;
    add.u64 %addr, %pvc, %sOff; add.u64 %addr, %addr, %off; ld.global.b32 %w, [%addr];
    add.u64 %addr, %pvc, %dOff; add.u64 %addr, %addr, %off; st.global.b32 [%addr], %w;
    add.u32 %i, %i, 256; bra KVCT8_I;
KVCT8_SC:
    setp.lt.u32 %p2, %tidx, %nKV; @!%p2 bra KVCT8_SYNC;
    mul.wide.u32 %sOff, %src, %nKV; cvt.u64.u32 %off, %tidx; add.u64 %sOff, %sOff, %off; shl.b64 %sOff, %sOff, 2;
    mul.wide.u32 %dOff, %dst, %nKV; add.u64 %dOff, %dOff, %off; shl.b64 %dOff, %dOff, 2;
    add.u64 %addr, %pks, %sOff; ld.global.f32 %sc, [%addr];
    add.u64 %addr, %pks, %dOff; st.global.f32 [%addr], %sc;
    add.u64 %addr, %pvs, %sOff; ld.global.f32 %sc, [%addr];
    add.u64 %addr, %pvs, %dOff; st.global.f32 [%addr], %sc;
KVCT8_SYNC:
    bar.sync 0;
KVCT8_NEXT:
    add.u32 %k, %k, 1; bra KVCT8_K;
KVCT8_EXIT:
    ret;
}
`)
}

// argmax_f16(f16* x, u32* outIdx, u32 N)
// Grid: (1, B, 1), Block: (256, 1, 1)
// 128-bit vectorized (8x FP16/load = ld.global.nc.v4.b32) batched greedy ArgMax over FP16 logits!
// Halves LM-Head DRAM write + ArgMax DRAM read traffic (38.9 MB -> 19.4 MB at B=64 Qwen3-4B!).
func emitArgMaxF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry argmax_f16(
    .param .u64 p_x,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .shared .align 4 .f32 s_val[8];
    .shared .align 4 .u32 s_idx[8];
    .reg .pred %p<4>;
    .reg .b16 %h0, %h1;
    .reg .b32 %w0, %w1, %w2, %w3;
    .reg .u32 %tidx, %wid, %lane, %bidx, %N, %N8, %i, %idx, %bestI, %oI;
    .reg .u64 %px, %pout, %off, %addr, %svBase, %siBase;
    .reg .f32 %bestV, %v, %oV;

    ld.param.u64 %px, [p_x]; ld.param.u64 %pout, [p_out]; ld.param.u32 %N, [p_N];
    mov.u32 %bidx, %ctaid.y;
    mul.wide.u32 %off, %bidx, %N; shl.b64 %off, %off, 1; add.u64 %px, %px, %off;
    mul.wide.u32 %off, %bidx, 4; add.u64 %pout, %pout, %off;
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;

    mov.f32 %bestV, 0fFF7FFFFF;
    mov.u32 %bestI, 0;
    // 128-bit vector loads require 16B alignment across all rows (N % 8 == 0); odd N falls back cleanly to scalar FP16.
    and.b32 %idx, %N, 7;
    setp.ne.u32 %p0, %idx, 0;
    shr.u32 %N8, %N, 3;
    @%p0 mov.u32 %N8, 0;
    mov.u32 %i, %tidx;
AM16_VLOOP:
    setp.ge.u32 %p0, %i, %N8; @%p0 bra AM16_TAIL_INIT;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %px, %off;
    ld.global.nc.v4.b32 {%w0, %w1, %w2, %w3}, [%addr];
    shl.b32 %idx, %i, 3;
`)
	wRegs := [4]string{"%w0", "%w1", "%w2", "%w3"}
	for p := 0; p < 4; p++ {
		fmt.Fprintf(b, `    mov.b32 {%%h0, %%h1}, %s;
    cvt.f32.f16 %%v, %%h0; setp.gt.f32 %%p1, %%v, %%bestV; @%%p1 mov.f32 %%bestV, %%v; @%%p1 add.u32 %%bestI, %%idx, %d;
    cvt.f32.f16 %%v, %%h1; setp.gt.f32 %%p1, %%v, %%bestV; @%%p1 mov.f32 %%bestV, %%v; @%%p1 add.u32 %%bestI, %%idx, %d;
`, wRegs[p], p*2, p*2+1)
	}
	b.WriteString(`    add.u32 %i, %i, 256; bra AM16_VLOOP;

AM16_TAIL_INIT:
    shl.b32 %i, %N8, 3; add.u32 %i, %i, %tidx;
AM16_TLOOP:
    setp.ge.u32 %p0, %i, %N; @%p0 bra AM16_REDUCE;
    mul.wide.u32 %off, %i, 2; add.u64 %addr, %px, %off; ld.global.nc.b16 %h0, [%addr];
    cvt.f32.f16 %v, %h0; setp.gt.f32 %p1, %v, %bestV;
    @%p1 mov.f32 %bestV, %v; @%p1 mov.u32 %bestI, %i;
    add.u32 %i, %i, 256; bra AM16_TLOOP;

AM16_REDUCE:
`)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%oV, %%bestV, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%oI, %%bestI, %d, 31, 0xffffffff;
    setp.gt.f32 %%p1, %%oV, %%bestV;
    @%%p1 mov.f32 %%bestV, %%oV;
    @%%p1 mov.u32 %%bestI, %%oI;
`, off, off)
	}
	b.WriteString(`
    mov.u64 %svBase, s_val; mov.u64 %siBase, s_idx;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %svBase, %off; @%p0 st.shared.f32 [%addr], %bestV;
    @%p0 add.u64 %addr, %siBase, %off; @%p0 st.shared.u32 [%addr], %bestI;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra AM16_EXIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %bestV, 0fFF7FFFFF; mov.u32 %bestI, 0;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %addr, %svBase, %off; @%p1 ld.shared.f32 %bestV, [%addr];
    @%p1 add.u64 %addr, %siBase, %off; @%p1 ld.shared.u32 %bestI, [%addr];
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
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.u32 [%pout], %bestI;
AM16_EXIT:
    ret;
}
`)
}

// ctrl_advance_u32(u32* dCtrl, u32* dArgMax, u32* dOutSlot, u32 maxSeq)
// Grid: (1, 1, 1), Block: (1, 1, 1)
// Autonomous GPU burst-decode step transition inside a captured multi-token CUDA Graph:
//   tok = dArgMax[0]
//   dOutSlot[0] = tok
//   newPos = dCtrl[1] + 1
//   newSeqLen = min(newPos + 1, maxSeq)
//   dCtrl[0] = tok; dCtrl[1] = newPos; dCtrl[2] = newSeqLen
func emitCtrlAdvanceU32(b *strings.Builder) {
	b.WriteString(`
.visible .entry ctrl_advance_u32(
    .param .u64 p_ctrl,
    .param .u64 p_argmax,
    .param .u64 p_outSlot,
    .param .u32 p_maxSeq
) {
    .reg .u32 %tok, %pos, %seqLen, %maxSeq;
    .reg .u64 %pCtrl, %pAM, %pOut;
    ld.param.u64 %pCtrl, [p_ctrl];
    ld.param.u64 %pAM, [p_argmax];
    ld.param.u64 %pOut, [p_outSlot];
    ld.param.u32 %maxSeq, [p_maxSeq];

    ld.global.u32 %tok, [%pAM];
    st.global.u32 [%pOut], %tok;
    ld.global.u32 %pos, [%pCtrl + 4];
    add.u32 %pos, %pos, 1;
    add.u32 %seqLen, %pos, 1;
    min.u32 %seqLen, %seqLen, %maxSeq;
    st.global.u32 [%pCtrl], %tok;
    st.global.u32 [%pCtrl + 4], %pos;
    st.global.u32 [%pCtrl + 8], %seqLen;
    ret;
}
`)
}

// kv_store_f16(float* kIn, float* vIn, f16* kCache, f16* vCache, u32* posPtr, u32 startPos, u32 kvDim, u32 maxSeq)
// Grid: (ceil(kvDim/256), B, 1), Block: (256, 1, 1)
// Layout: kCache[slot * kvDim + i] where slot = (pos % maxSeq) so rolling KV works automatically!
func emitKVStoreF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry kv_store_f16(
    .param .u64 p_kin,
    .param .u64 p_vin,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_posPtr,
    .param .u32 p_startPos,
    .param .u32 p_kvDim,
    .param .u32 p_maxSeq
) {
    .reg .pred %p<2>;
    .reg .b16 %hk, %hv;
    .reg .u32 %i, %bidx, %pos, %startPos, %kvDim, %maxSeq, %slot, %u0, %tidx;
    .reg .u64 %pkin, %pvin, %pkc, %pvc, %ppos, %off, %addr;
    .reg .f32 %fk, %fv;

    ld.param.u64 %pkin, [p_kin]; ld.param.u64 %pvin, [p_vin];
    ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
    ld.param.u64 %ppos, [p_posPtr];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %maxSeq, [p_maxSeq];

    mov.u32 %u0, %ctaid.x; mov.u32 %tidx, %tid.x; mad.lo.u32 %i, %u0, 256, %tidx;
    setp.ge.u32 %p0, %i, %kvDim; @%p0 bra KVS16_DONE;
    mov.u32 %bidx, %ctaid.y;

    setp.ne.u64 %p1, %ppos, 0;
    mov.u32 %pos, %startPos;
    @%p1 ld.global.u32 %pos, [%ppos];
    add.u32 %pos, %pos, %bidx;
    rem.u32 %slot, %pos, %maxSeq;

    mul.wide.u32 %off, %bidx, %kvDim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;
    add.u64 %addr, %pkin, %off; ld.global.f32 %fk, [%addr];
    add.u64 %addr, %pvin, %off; ld.global.f32 %fv, [%addr];
    cvt.rn.f16.f32 %hk, %fk;
    cvt.rn.f16.f32 %hv, %fv;

    mul.wide.u32 %off, %slot, %kvDim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 1;
    add.u64 %addr, %pkc, %off; st.global.b16 [%addr], %hk;
    add.u64 %addr, %pvc, %off; st.global.b16 [%addr], %hv;
KVS16_DONE:
    ret;
}
`)
}

// kv_store_q8_0(float* kIn, float* vIn, byte* kCache, byte* vCache, u32* posPtr, u32 startPos, u32 kvDim, u32 maxSeq)
// Stores 36-byte aligned Q8_0 blocks [f32 d, 32*s8 qs] (matching CPU Q8KV format!).
// Grid: (kvDim/32, B, 1), Block: (32, 1, 1) — 1 warp per 32-element block!
func emitKVStoreQ8_0(b *strings.Builder) {
	b.WriteString(`
.visible .entry kv_store_q8_0(
    .param .u64 p_kin,
    .param .u64 p_vin,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_posPtr,
    .param .u32 p_startPos,
    .param .u32 p_kvDim,
    .param .u32 p_maxSeq
) {
    .reg .pred %p<3>;
    .reg .u32 %lane, %blk, %bidx, %nBlk, %pos, %startPos, %kvDim, %maxSeq, %slot, %i, %qb;
    .reg .s32 %qi;
    .reg .u64 %pkin, %pvin, %pkc, %pvc, %ppos, %off, %addr, %caddr;
    .reg .f32 %v, %amax, %d, %id, %tmp;

    ld.param.u64 %pkin, [p_kin]; ld.param.u64 %pvin, [p_vin];
    ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
    ld.param.u64 %ppos, [p_posPtr];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %kvDim, [p_kvDim]; ld.param.u32 %maxSeq, [p_maxSeq];

    mov.u32 %lane, %tid.x; mov.u32 %blk, %ctaid.x; mov.u32 %bidx, %ctaid.y;
    shr.u32 %nBlk, %kvDim, 5;

    setp.ne.u64 %p0, %ppos, 0;
    mov.u32 %pos, %startPos;
    @%p0 ld.global.u32 %pos, [%ppos];
    add.u32 %pos, %pos, %bidx;
    rem.u32 %slot, %pos, %maxSeq;

    shl.b32 %i, %blk, 5; add.u32 %i, %i, %lane;
    mul.wide.u32 %off, %bidx, %kvDim; cvt.u64.u32 %addr, %i; add.u64 %off, %off, %addr; shl.b64 %off, %off, 2;

    // --- Quantize K ---
    add.u64 %addr, %pkin, %off; ld.global.f32 %v, [%addr];
    abs.f32 %amax, %v;
`)
	warpReduceMaxF32(b, "%amax", "%tmp")
	b.WriteString(`
    mul.f32 %d, %amax, 0f3C010204;
    setp.gt.f32 %p1, %amax, 0f00000000; mov.f32 %id, 0f00000000;
    @%p1 div.rn.f32 %id, 0f42FE0000, %amax;
    mul.f32 %tmp, %v, %id; cvt.rni.s32.f32 %qi, %tmp; min.s32 %qi, %qi, 127; max.s32 %qi, %qi, -127;

    mul.wide.u32 %caddr, %slot, %nBlk; cvt.u64.u32 %addr, %blk; add.u64 %caddr, %caddr, %addr; mul.lo.u64 %caddr, %caddr, 36;
    add.u64 %addr, %pkc, %caddr;
    setp.eq.u32 %p2, %lane, 0; @%p2 st.global.f32 [%addr], %d;
    add.u64 %addr, %addr, 4; cvt.u64.u32 %ppos, %lane; add.u64 %addr, %addr, %ppos;
    and.b32 %qb, %qi, 255; st.global.u8 [%addr], %qb;

    // --- Quantize V ---
    add.u64 %addr, %pvin, %off; ld.global.f32 %v, [%addr];
    abs.f32 %amax, %v;
`)
	warpReduceMaxF32(b, "%amax", "%tmp")
	b.WriteString(`
    mul.f32 %d, %amax, 0f3C010204;
    setp.gt.f32 %p1, %amax, 0f00000000; mov.f32 %id, 0f00000000;
    @%p1 div.rn.f32 %id, 0f42FE0000, %amax;
    mul.f32 %tmp, %v, %id; cvt.rni.s32.f32 %qi, %tmp; min.s32 %qi, %qi, 127; max.s32 %qi, %qi, -127;

    add.u64 %addr, %pvc, %caddr;
    @%p2 st.global.f32 [%addr], %d;
    add.u64 %addr, %addr, 4; add.u64 %addr, %addr, %ppos;
    and.b32 %qb, %qi, 255; st.global.u8 [%addr], %qb;
    ret;
}
`)
}

// attn_decode_f16_splitk: Vectorized ld.global.v4.b16 + Split-K (grid = (nQHeads, numSplits, 1), block = (128, 1, 1))!
// Saturates ALL SMs on T4/L4/A100/H100 (e.g. 16 heads x 4 splits = 64 blocks) with register-pinned Q
// and 4x fewer KV loads per token (1 ld.global.v4.b16 per lane covers all 128 dims!).
func emitAttnDecodeF16SplitK(b *strings.Builder) {
	b.WriteString(`
.visible .entry attn_decode_f16_splitk(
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
    .param .f32 p_scale,
    .param .f32 p_softcap
) {
    // 4 warps/block -> s_m[4], s_l[4], s_o[4*256] = 4128 bytes
    .shared .align 4 .f32 s_m[4];
    .shared .align 4 .f32 s_l[4];
    .shared .align 4 .f32 s_o[1024];

    .reg .pred %p<6>, %pD0, %pD1, %pNoCap, %pGT;
    .reg .b16 %h0, %h1, %h2, %h3, %vh0, %vh1, %vh2, %vh3;
    .reg .u32 %tidx, %wid, %lane, %qh, %sp, %nSplits, %kvh, %nQ, %nKV, %hd, %maxSeq, %win, %seqLen, %startPos, %t, %tStride, %slot, %d0, %d1, %gqa, %u0, %d;
    .reg .u64 %pq, %pkc, %pvc, %ppart, %pseq, %off, %addr, %smBase, %slBase, %soBase, %kBase, %vBase, %rowStride, %hOff, %d0Off, %d1Off;
    .reg .f32 %scale, %scaleL2, %softcap, %dot, %tmp, %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7, %k0, %k1, %k2, %k3, %v0, %v1, %v2, %v3;
    .reg .f32 %m, %l, %eOld, %eNew, %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7, %gMax, %gSum, %w;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
    ld.param.u64 %ppart, [p_part]; ld.param.u64 %pseq, [p_seqLenPtr];
    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV]; ld.param.u32 %hd, [p_hd];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win]; ld.param.u32 %nSplits, [p_nSplits];
    ld.param.f32 %scale, [p_scale]; ld.param.f32 %softcap, [p_softcap];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    mov.u32 %qh, %ctaid.x; mov.u32 %sp, %ctaid.y;
    div.u32 %gqa, %nQ, %nKV;
    div.u32 %kvh, %qh, %gqa;

    ld.global.u32 %seqLen, [%pseq];
    mov.u32 %startPos, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p0, %seqLen, %win, %p0;
    @%p0 sub.u32 %startPos, %seqLen, %win;

    // Register-pin Q: each lane holds 4 contiguous dims (d0 = lane*4) and optionally d1 = 128 + lane*4!
    shl.b32 %d0, %lane, 2;
    add.u32 %d1, %d0, 128;
    setp.lt.u32 %pD0, %d0, %hd;
    setp.lt.u32 %pD1, %d1, %hd;

    mul.wide.u32 %off, %qh, %hd; shl.b64 %off, %off, 2; add.u64 %pq, %pq, %off;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.f32 %q4, 0f00000000; mov.f32 %q5, 0f00000000; mov.f32 %q6, 0f00000000; mov.f32 %q7, 0f00000000;
    @%pD0 mul.wide.u32 %off, %d0, 4; @%pD0 add.u64 %addr, %pq, %off; @%pD0 ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    @%pD1 mul.wide.u32 %off, %d1, 4; @%pD1 add.u64 %addr, %pq, %off; @%pD1 ld.global.v4.f32 {%q4, %q5, %q6, %q7}, [%addr];

    mul.wide.u32 %rowStride, %nKV, %hd; shl.b64 %rowStride, %rowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    mul.wide.u32 %d0Off, %d0, 2;
    mul.wide.u32 %d1Off, %d1, 2;

    mov.f32 %m, 0fFF7FFFFF;
    mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %o4, 0f00000000; mov.f32 %o5, 0f00000000; mov.f32 %o6, 0f00000000; mov.f32 %o7, 0f00000000;

    // Interleaved Split-K stride: t = startPos + sp*4 + wid; t += nSplits*4
    setp.le.f32 %pNoCap, %softcap, 0f00000000;
    mul.f32 %scaleL2, %scale, 0f3FB8AA3B; // scale * log2(e) for 1-ex2 online softmax!
    shl.b32 %tStride, %nSplits, 2;
    mad.lo.u32 %u0, %sp, 4, %wid;
    add.u32 %t, %startPos, %u0;
ADSK_TLOOP:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra ADSK_TDONE;

    rem.u32 %slot, %t, %maxSeq;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %rowStride; add.u64 %off, %off, %hOff;
    add.u64 %kBase, %pkc, %off;
    add.u64 %vBase, %pvc, %off;

    // 1. Vectorized Q*K dot product + EARLY V load (overlaps V DRAM latency with dot + shfl + ex2!)
    mov.f32 %dot, 0f00000000;
    @!%pD0 bra ADSK_K_DONE;
    add.u64 %addr, %kBase, %d0Off;
    ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    add.u64 %addr, %vBase, %d0Off;
    ld.global.v4.b16 {%vh0, %vh1, %vh2, %vh3}, [%addr];
    cvt.f32.f16 %k0, %h0; cvt.f32.f16 %k1, %h1; cvt.f32.f16 %k2, %h2; cvt.f32.f16 %k3, %h3;
    fma.rn.f32 %dot, %q0, %k0, %dot;
    fma.rn.f32 %dot, %q1, %k1, %dot;
    fma.rn.f32 %dot, %q2, %k2, %dot;
    fma.rn.f32 %dot, %q3, %k3, %dot;
    @!%pD1 bra ADSK_K_DONE;
    add.u64 %addr, %kBase, %d1Off;
    ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    cvt.f32.f16 %k0, %h0; cvt.f32.f16 %k1, %h1; cvt.f32.f16 %k2, %h2; cvt.f32.f16 %k3, %h3;
    fma.rn.f32 %dot, %q4, %k0, %dot;
    fma.rn.f32 %dot, %q5, %k1, %dot;
    fma.rn.f32 %dot, %q6, %k2, %dot;
    fma.rn.f32 %dot, %q7, %k3, %dot;
ADSK_K_DONE:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`    @%pNoCap mul.f32 %dot, %dot, %scaleL2;
    @%pNoCap bra ADSK_NOCAP;
    mul.f32 %dot, %dot, %scale;
    div.rn.f32 %tmp, %dot, %softcap; mul.f32 %tmp, %tmp, 0fC038AA3B; ex2.approx.f32 %tmp, %tmp;
    add.f32 %tmp, %tmp, 0f3F800000; div.rn.f32 %tmp, 0f40000000, %tmp; sub.f32 %tmp, %tmp, 0f3F800000;
    mul.f32 %dot, %softcap, %tmp;
    mul.f32 %dot, %dot, 0f3FB8AA3B;
ADSK_NOCAP:
    // 2. Warp-uniform 1-ex2 log2-space online softmax + zero-mul V accumulate!
    setp.gt.f32 %pGT, %dot, %m;
    @%pGT bra ADSK_NEWMAX;
    // Common path (~95% of tokens, 0 divergence): dot <= m -> eOld = 1.0, eNew = 2^(dot - m)
    sub.f32 %tmp, %dot, %m;
    ex2.approx.f32 %eNew, %tmp;
    add.f32 %l, %l, %eNew;
    @!%pD0 bra ADSK_V_DONE;
    cvt.f32.f16 %v0, %vh0; cvt.f32.f16 %v1, %vh1; cvt.f32.f16 %v2, %vh2; cvt.f32.f16 %v3, %vh3;
    fma.rn.f32 %o0, %eNew, %v0, %o0;
    fma.rn.f32 %o1, %eNew, %v1, %o1;
    fma.rn.f32 %o2, %eNew, %v2, %o2;
    fma.rn.f32 %o3, %eNew, %v3, %o3;
    @!%pD1 bra ADSK_V_DONE;
    add.u64 %addr, %vBase, %d1Off;
    ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1; cvt.f32.f16 %v2, %h2; cvt.f32.f16 %v3, %h3;
    fma.rn.f32 %o4, %eNew, %v0, %o4;
    fma.rn.f32 %o5, %eNew, %v1, %o5;
    fma.rn.f32 %o6, %eNew, %v2, %o6;
    fma.rn.f32 %o7, %eNew, %v3, %o7;
    bra ADSK_V_DONE;
ADSK_NEWMAX:
    // Rare path (~5% of tokens, 0 divergence): dot > m -> eOld = 2^(m - dot), eNew = 1.0
    sub.f32 %tmp, %m, %dot;
    ex2.approx.f32 %eOld, %tmp;
    mov.f32 %m, %dot;
    fma.rn.f32 %l, %l, %eOld, 0f3F800000;
    @!%pD0 bra ADSK_V_DONE;
    cvt.f32.f16 %v0, %vh0; cvt.f32.f16 %v1, %vh1; cvt.f32.f16 %v2, %vh2; cvt.f32.f16 %v3, %vh3;
    fma.rn.f32 %o0, %o0, %eOld, %v0;
    fma.rn.f32 %o1, %o1, %eOld, %v1;
    fma.rn.f32 %o2, %o2, %eOld, %v2;
    fma.rn.f32 %o3, %o3, %eOld, %v3;
    @!%pD1 bra ADSK_V_DONE;
    add.u64 %addr, %vBase, %d1Off;
    ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1; cvt.f32.f16 %v2, %h2; cvt.f32.f16 %v3, %h3;
    fma.rn.f32 %o4, %o4, %eOld, %v0;
    fma.rn.f32 %o5, %o5, %eOld, %v1;
    fma.rn.f32 %o6, %o6, %eOld, %v2;
    fma.rn.f32 %o7, %o7, %eOld, %v3;
ADSK_V_DONE:
    add.u32 %t, %t, %tStride;
    bra ADSK_TLOOP;

ADSK_TDONE:
    // Convert log2-space max back to ln-space once per warp before standard merge
    setp.gt.f32 %p0, %l, 0f00000000;
    @%p0 mul.f32 %m, %m, 0f3F317218;
    // Merge 4 warps inside this split
    mov.u64 %smBase, s_m; mov.u64 %slBase, s_l; mov.u64 %soBase, s_o;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %smBase, %off; @%p0 st.shared.f32 [%addr], %m;
    @%p0 add.u64 %addr, %slBase, %off; @%p0 st.shared.f32 [%addr], %l;

    @%pD0 mad.lo.u32 %u0, %wid, 256, %d0;
    @%pD0 mul.wide.u32 %off, %u0, 4; @%pD0 add.u64 %addr, %soBase, %off;
    @%pD0 st.shared.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    @%pD1 mad.lo.u32 %u0, %wid, 256, %d1;
    @%pD1 mul.wide.u32 %off, %u0, 4; @%pD1 add.u64 %addr, %soBase, %off;
    @%pD1 st.shared.v4.f32 [%addr], {%o4, %o5, %o6, %o7};
    bar.sync 0;

    // Destination partial slot: part[(qh * nSplits + sp) * (hd + 2)]
    mad.lo.u32 %u0, %qh, %nSplits, %sp;
    add.u32 %d, %hd, 2;
    mul.wide.u32 %off, %u0, %d; shl.b64 %off, %off, 2;
    add.u64 %ppart, %ppart, %off;

    // Compute split max across 4 warps
    mov.f32 %gMax, 0fFF7FFFFF;
    mov.u32 %u0, 0;
ADSK_MMAX:
    setp.ge.u32 %p1, %u0, 4; @%p1 bra ADSK_MMERGE;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %smBase, %off; ld.shared.f32 %tmp, [%addr];
    max.f32 %gMax, %gMax, %tmp;
    add.u32 %u0, %u0, 1; bra ADSK_MMAX;

ADSK_MMERGE:
    mov.u32 %d, %tidx;
ADSK_OUT:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra ADSK_EXIT;
    mov.f32 %gSum, 0f00000000; mov.f32 %dot, 0f00000000;
    mov.u32 %u0, 0;
ADSK_MLOOP:
    setp.ge.u32 %p1, %u0, 4; @%p1 bra ADSK_MWR;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %slBase, %off; ld.shared.f32 %l, [%addr];
    setp.le.f32 %p2, %l, 0f00000000; @%p2 bra ADSK_MNEXT;
    add.u64 %addr, %smBase, %off; ld.shared.f32 %m, [%addr];
    sub.f32 %tmp, %m, %gMax; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %w, %tmp;
    fma.rn.f32 %gSum, %w, %l, %gSum;
    mad.lo.u32 %slot, %u0, 256, %d; mul.wide.u32 %off, %slot, 4; add.u64 %addr, %soBase, %off;
    ld.shared.f32 %v0, [%addr];
    fma.rn.f32 %dot, %w, %v0, %dot;
ADSK_MNEXT:
    add.u32 %u0, %u0, 1; bra ADSK_MLOOP;

ADSK_MWR:
    setp.eq.u32 %p2, %d, 0;
    @%p2 st.global.f32 [%ppart], %gMax;
    @%p2 st.global.f32 [%ppart + 4], %gSum;
    add.u32 %u0, %d, 2; mul.wide.u32 %off, %u0, 4; add.u64 %addr, %ppart, %off;
    st.global.f32 [%addr], %dot;

    add.u32 %d, %d, 128; bra ADSK_OUT;
ADSK_EXIT:
    ret;
}
`)
}

// attn_splitk_reduce(float* part, float* out, u32 hd, u32 nSplits)
// Grid: (nQHeads, 1, 1), Block: (128, 1, 1) — vectorized L2-nc merge of numSplits partial FlashDecoding states!
func emitAttnSplitKReduce(b *strings.Builder) {
	b.WriteString(`
.visible .entry attn_splitk_reduce(
    .param .u64 p_part,
    .param .u64 p_out,
    .param .u32 p_hd,
    .param .u32 p_nSplits
) {
    .reg .pred %p<3>;
    .reg .u32 %tidx, %qh, %hd, %nSplits, %stride, %d, %s, %u0;
    .reg .u64 %ppart, %pout, %hBase, %sBase, %sStep, %dOff, %off, %addr;
    .reg .f32 %gMax, %gSum, %acc, %m, %l, %w, %v, %tmp;

    ld.param.u64 %ppart, [p_part]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %nSplits, [p_nSplits];

    mov.u32 %tidx, %tid.x; mov.u32 %qh, %ctaid.x;
    add.u32 %stride, %hd, 2;
    cvt.u64.u32 %sStep, %stride; shl.b64 %sStep, %sStep, 2;
    mul.lo.u32 %u0, %qh, %nSplits; mul.wide.u32 %off, %u0, %stride; shl.b64 %off, %off, 2;
    add.u64 %hBase, %ppart, %off;

    mul.wide.u32 %off, %qh, %hd; shl.b64 %off, %off, 2;
    add.u64 %pout, %pout, %off;

    // Global max across all splits with l > 0 (coalesced v2.f32 L2-nc load + pointer induction)
    mov.f32 %gMax, 0fFF7FFFFF;
    mov.u32 %s, 0;
    mov.u64 %sBase, %hBase;
ASKR_MAX:
    setp.ge.u32 %p0, %s, %nSplits; @%p0 bra ASKR_DLOOP_INIT;
    ld.global.nc.v2.f32 {%m, %l}, [%sBase];
    setp.gt.f32 %p1, %l, 0f00000000;
    @%p1 max.f32 %gMax, %gMax, %m;
    add.u64 %sBase, %sBase, %sStep;
    add.u32 %s, %s, 1; bra ASKR_MAX;

ASKR_DLOOP_INIT:
    mov.u32 %d, %tidx;
ASKR_DLOOP:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra ASKR_EXIT;
    add.u32 %u0, %d, 2; mul.wide.u32 %dOff, %u0, 4;
    mov.f32 %gSum, 0f00000000; mov.f32 %acc, 0f00000000;
    mov.u32 %s, 0;
    mov.u64 %sBase, %hBase;
ASKR_SLOOP:
    setp.ge.u32 %p1, %s, %nSplits; @%p1 bra ASKR_WR;
    ld.global.nc.v2.f32 {%m, %l}, [%sBase];
    setp.le.f32 %p2, %l, 0f00000000; @%p2 bra ASKR_SNEXT;
    sub.f32 %tmp, %m, %gMax; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %w, %tmp;
    fma.rn.f32 %gSum, %w, %l, %gSum;
    add.u64 %addr, %sBase, %dOff;
    ld.global.nc.f32 %v, [%addr];
    fma.rn.f32 %acc, %w, %v, %acc;
ASKR_SNEXT:
    add.u64 %sBase, %sBase, %sStep;
    add.u32 %s, %s, 1; bra ASKR_SLOOP;

ASKR_WR:
    setp.gt.f32 %p2, %gSum, 0f00000000;
    mov.f32 %tmp, 0f00000000;
    @%p2 div.rn.f32 %tmp, %acc, %gSum;
    mul.wide.u32 %off, %d, 4; add.u64 %addr, %pout, %off;
    st.global.f32 [%addr], %tmp;

    add.u32 %d, %d, 128; bra ASKR_DLOOP;
ASKR_EXIT:
    ret;
}
`)
}

// attn_splitk_reduce_i8(float* part, s8* outI8, float* outScale, u32 nQ, u32 hd, u32 nSplits)
// Producer-Epilogue Fusion (CUTLASS / FlashInfer pattern): merges Split-K FlashDecoding partials
// directly into SMEM s_x[4096], computes per-token absmax, and writes INT8 + scale in ONE launch!
// Eliminates ALL 36 dAttnOut DRAM/L2 write+read round-trips AND all 36 quant_f32_to_i8 launches at B=1!
// Requires nQ * hd <= 4096 && hd <= 128 && hd % 4 == 0.
// Grid: (1, 1, 1), Block: (32, 8, 1) -> 16.0 KB SMEM!
func emitAttnSplitKReduceI8(b *strings.Builder) {
	b.WriteString(`
.visible .entry attn_splitk_reduce_i8(
    .param .u64 p_part,
    .param .u64 p_outI8,
    .param .u64 p_scale,
    .param .u32 p_nQ,
    .param .u32 p_hd,
    .param .u32 p_nSplits
) {
    .shared .align 16 .f32 s_x[4096];
    .shared .align 16 .f32 smem[8];
    .reg .pred %p<4>, %pD;
    .reg .b32 %q<4>, %pk;
    .reg .u32 %lane, %wid, %tidx, %nQ, %hd, %nSplits, %stride, %qh, %dIdx, %s, %K4, %i, %u0;
    .reg .u64 %ppart, %pout, %psc, %hBase, %sBase, %sxBase, %smBase, %off, %addr;
    .reg .f32 %gMax, %gSum, %invS, %m, %l, %w, %tmp, %mx, %scale;
    .reg .f32 %v0, %v1, %v2, %v3, %a0, %a1, %a2, %a3;

    ld.param.u64 %ppart, [p_part]; ld.param.u64 %pout, [p_outI8]; ld.param.u64 %psc, [p_scale];
    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %hd, [p_hd]; ld.param.u32 %nSplits, [p_nSplits];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    shl.b32 %u0, %wid, 5; add.u32 %tidx, %u0, %lane;
    add.u32 %stride, %hd, 2;
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %pD, %dIdx, %hd;
    mov.u64 %sxBase, s_x;
    mov.u64 %smBase, smem;
    mov.f32 %mx, 0f00000000;

    // 1. Each of 8 warps reduces nQ/8 heads directly from L2-hot dAttnPart -> s_x + tracks absmax!
    mov.u32 %qh, %wid;
ASKI8_QH:
    setp.ge.u32 %p0, %qh, %nQ; @%p0 bra ASKI8_REDMAX;
    mul.lo.u32 %u0, %qh, %nSplits; mul.wide.u32 %off, %u0, %stride; shl.b64 %off, %off, 2;
    add.u64 %hBase, %ppart, %off;

    mov.f32 %gMax, 0fFF7FFFFF;
    mov.u32 %s, 0;
ASKI8_MAX:
    setp.ge.u32 %p0, %s, %nSplits; @%p0 bra ASKI8_MERGE;
    mul.wide.u32 %off, %s, %stride; shl.b64 %off, %off, 2; add.u64 %sBase, %hBase, %off;
    ld.global.nc.v2.f32 {%m, %l}, [%sBase];
    setp.gt.f32 %p1, %l, 0f00000000;
    @%p1 max.f32 %gMax, %gMax, %m;
    add.u32 %s, %s, 1; bra ASKI8_MAX;

ASKI8_MERGE:
    mov.f32 %gSum, 0f00000000;
    mov.f32 %a0, 0f00000000; mov.f32 %a1, 0f00000000; mov.f32 %a2, 0f00000000; mov.f32 %a3, 0f00000000;
    mov.u32 %s, 0;
ASKI8_SL:
    setp.ge.u32 %p0, %s, %nSplits; @%p0 bra ASKI8_STH;
    mul.wide.u32 %off, %s, %stride; shl.b64 %off, %off, 2; add.u64 %sBase, %hBase, %off;
    ld.global.nc.v2.f32 {%m, %l}, [%sBase];
    setp.le.f32 %p1, %l, 0f00000000; @%p1 bra ASKI8_SN;
    sub.f32 %tmp, %m, %gMax; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %w, %tmp;
    fma.rn.f32 %gSum, %w, %l, %gSum;
    @!%pD bra ASKI8_SN;
    mul.wide.u32 %off, %dIdx, 4; add.u64 %addr, %sBase, %off;
    ld.global.nc.v2.f32 {%v0, %v1}, [%addr + 8];
    ld.global.nc.v2.f32 {%v2, %v3}, [%addr + 16];
    fma.rn.f32 %a0, %w, %v0, %a0;
    fma.rn.f32 %a1, %w, %v1, %a1;
    fma.rn.f32 %a2, %w, %v2, %a2;
    fma.rn.f32 %a3, %w, %v3, %a3;
ASKI8_SN:
    add.u32 %s, %s, 1; bra ASKI8_SL;

ASKI8_STH:
    @!%pD bra ASKI8_QHN;
    setp.gt.f32 %p1, %gSum, 0f00000000;
    mov.f32 %invS, 0f00000000;
    @%p1 div.rn.f32 %invS, 0f3F800000, %gSum;
    mul.f32 %a0, %a0, %invS; mul.f32 %a1, %a1, %invS;
    mul.f32 %a2, %a2, %invS; mul.f32 %a3, %a3, %invS;
    mad.lo.u32 %u0, %qh, %hd, %dIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sxBase, %off;
    st.shared.v4.f32 [%addr], {%a0, %a1, %a2, %a3};
    abs.f32 %v0, %a0; abs.f32 %v1, %a1; abs.f32 %v2, %a2; abs.f32 %v3, %a3;
    max.f32 %v0, %v0, %v1; max.f32 %v2, %v2, %v3; max.f32 %v0, %v0, %v2; max.f32 %mx, %mx, %v0;
ASKI8_QHN:
    add.u32 %qh, %qh, 8; bra ASKI8_QH;

ASKI8_REDMAX:
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %smBase, %off; @%p0 st.shared.f32 [%addr], %mx;
    bar.sync 0;
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra ASKI8_WAIT;
    setp.lt.u32 %p1, %lane, 8; mov.f32 %mx, 0f00000000;
    @%p1 mul.wide.u32 %off, %lane, 4; @%p1 add.u64 %addr, %smBase, %off; @%p1 ld.shared.f32 %mx, [%addr];
`)
	emitWarpMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p1, %lane, 0; @!%p1 bra ASKI8_WAIT;
    setp.gt.f32 %p2, %mx, 0f00000000;
    mov.f32 %scale, 0f3F800000; mov.f32 %invS, 0f00000000;
    @%p2 div.rn.f32 %scale, %mx, 0f42FE0000;
    @%p2 div.rn.f32 %invS, 0f42FE0000, %mx;
    st.shared.f32 [%smBase], %invS;
    st.global.f32 [%psc], %scale;
ASKI8_WAIT:
    bar.sync 0;
    ld.shared.f32 %invS, [%smBase];
    mul.lo.u32 %K4, %nQ, %hd; shr.u32 %K4, %K4, 2;
    mov.u32 %i, %tidx;
ASKI8_WR:
    setp.ge.u32 %p0, %i, %K4; @%p0 bra ASKI8_EXIT;
    mul.wide.u32 %off, %i, 16; add.u64 %addr, %sxBase, %off;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
`)
	emitPack4F32ToS8(b, "%v0", "%v1", "%v2", "%v3", "%invS", "%pk")
	b.WriteString(`    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pout, %off; st.global.b32 [%addr], %pk;
    add.u32 %i, %i, 256; bra ASKI8_WR;
ASKI8_EXIT:
    ret;
}
`)
}

// emitAttnDecode emits online FlashDecoding (attn_decode_q8_0).
// Grid: (nQHeads, 1, 1), Block: (256, 1, 1) — 8 warps per query head, supports headDim <= 256!
// Reads seqLen from seqLenPtr[0] (CUDA Graph compatible!), supports GQA, sliding window, and softcap.
// Uses ZERO global score scratchpad regardless of sequence length!
func emitAttnDecode(b *strings.Builder, q8KV bool) {
	name := "attn_decode_f16"
	pfx := "ADF16"
	if q8KV {
		name = "attn_decode_q8_0"
		pfx = "ADQ8"
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u64 p_seqLenPtr,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxSeq,
    .param .u32 p_win,
    .param .f32 p_scale,
    .param .f32 p_softcap
) {
    // Shared memory: q[256], warp m[8], warp l[8], warp o[8*256] = 2048+64+8192 = 10304 bytes
    .shared .align 4 .f32 s_q[256];
    .shared .align 4 .f32 s_m[8];
    .shared .align 4 .f32 s_l[8];
    .shared .align 4 .f32 s_o[2048];

    .reg .pred %%p<5>;
    .reg .b16 %%h0;
    .reg .u32 %%tidx, %%wid, %%lane, %%qh, %%kvh, %%nQ, %%nKV, %%hd, %%maxSeq, %%win, %%seqLen, %%startPos, %%t, %%slot, %%d, %%gqa, %%u0, %%blk, %%inB, %%nBlk;
    .reg .s32 %%qi;
    .reg .u64 %%pq, %%pkc, %%pvc, %%pout, %%pseq, %%off, %%addr, %%sqBase, %%smBase, %%slBase, %%soBase, %%kBase, %%vBase, %%rowStride, %%hOff;
    .reg .f32 %%scale, %%softcap, %%dot, %%tmp, %%qv, %%kv, %%vv, %%dk, %%dv, %%m, %%l, %%mNew, %%eOld, %%eNew, %%o0, %%o1, %%o2, %%o3, %%o4, %%o5, %%o6, %%o7, %%gMax, %%gSum, %%w;

    ld.param.u64 %%pq, [p_q]; ld.param.u64 %%pkc, [p_kc]; ld.param.u64 %%pvc, [p_vc];
    ld.param.u64 %%pout, [p_out]; ld.param.u64 %%pseq, [p_seqLenPtr];
    ld.param.u32 %%nQ, [p_nQ]; ld.param.u32 %%nKV, [p_nKV]; ld.param.u32 %%hd, [p_hd];
    ld.param.u32 %%maxSeq, [p_maxSeq]; ld.param.u32 %%win, [p_win];
    ld.param.f32 %%scale, [p_scale]; ld.param.f32 %%softcap, [p_softcap];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%qh, %%ctaid.x;
    div.u32 %%gqa, %%nQ, %%nKV;
    div.u32 %%kvh, %%qh, %%gqa;

    ld.global.u32 %%seqLen, [%%pseq];
    mov.u32 %%startPos, 0;
    setp.gt.u32 %%p0, %%win, 0;
    setp.gt.and.u32 %%p0, %%seqLen, %%win, %%p0;
    @%%p0 sub.u32 %%startPos, %%seqLen, %%win;

    // Load Q[qh, 0..hd-1] into s_q
    mov.u64 %%sqBase, s_q; mov.u64 %%smBase, s_m; mov.u64 %%slBase, s_l; mov.u64 %%soBase, s_o;
    mul.wide.u32 %%off, %%qh, %%hd; shl.b64 %%off, %%off, 2; add.u64 %%pq, %%pq, %%off;
    setp.lt.u32 %%p0, %%tidx, %%hd;
    @%%p0 mul.wide.u32 %%off, %%tidx, 4;
    @%%p0 add.u64 %%addr, %%pq, %%off; @%%p0 ld.global.f32 %%qv, [%%addr];
    @%%p0 add.u64 %%addr, %%sqBase, %%off; @%%p0 st.shared.f32 [%%addr], %%qv;
    bar.sync 0;

    // Precompute KV row stride and head offset
`, name)
	if !q8KV {
		b.WriteString(`    mul.wide.u32 %rowStride, %nKV, %hd; shl.b64 %rowStride, %rowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
`)
	} else {
		b.WriteString(`    shr.u32 %nBlk, %hd, 5;
    mul.wide.u32 %rowStride, %nKV, %nBlk; mul.lo.u64 %rowStride, %rowStride, 36;
    mul.wide.u32 %hOff, %kvh, %nBlk; mul.lo.u64 %hOff, %hOff, 36;
`)
	}
	fmt.Fprintf(b, `
    // Online FlashAttention state per warp: each lane holds up to 8 output dims (lane + k*32, k=0..7)
    mov.f32 %%m, 0fFF7FFFFF; // -FLT_MAX
    mov.f32 %%l, 0f00000000;
    mov.f32 %%o0, 0f00000000; mov.f32 %%o1, 0f00000000; mov.f32 %%o2, 0f00000000; mov.f32 %%o3, 0f00000000;
    mov.f32 %%o4, 0f00000000; mov.f32 %%o5, 0f00000000; mov.f32 %%o6, 0f00000000; mov.f32 %%o7, 0f00000000;

    add.u32 %%t, %%startPos, %%wid;
%s_TLOOP:
    setp.ge.u32 %%p0, %%t, %%seqLen;
    @%%p0 bra %s_TDONE;

    rem.u32 %%slot, %%t, %%maxSeq;
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%rowStride; add.u64 %%off, %%off, %%hOff;
    add.u64 %%kBase, %%pkc, %%off;
    add.u64 %%vBase, %%pvc, %%off;

    // 1. Compute score = dot(q, K[slot]) * scale
    mov.f32 %%dot, 0f00000000;
    mov.u32 %%d, %%lane;
%s_DLOOP:
    setp.ge.u32 %%p1, %%d, %%hd;
    @%%p1 bra %s_DDONE;
    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%sqBase, %%off; ld.shared.f32 %%qv, [%%addr];
`, pfx, pfx, pfx, pfx)
	if !q8KV {
		b.WriteString(`    mul.wide.u32 %off, %d, 2; add.u64 %addr, %kBase, %off; ld.global.b16 %h0, [%addr]; cvt.f32.f16 %kv, %h0;
`)
	} else {
		b.WriteString(`    shr.u32 %blk, %d, 5; and.b32 %inB, %d, 31;
    mul.wide.u32 %off, %blk, 36; add.u64 %addr, %kBase, %off; ld.global.f32 %dk, [%addr];
    add.u32 %u0, %inB, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %addr, %off; ld.global.s8 %qi, [%addr];
    cvt.rn.f32.s32 %kv, %qi; mul.f32 %kv, %kv, %dk;
`)
	}
	fmt.Fprintf(b, `    fma.rn.f32 %%dot, %%qv, %%kv, %%dot;
    add.u32 %%d, %%d, 32;
    bra %s_DLOOP;
%s_DDONE:
`, pfx, pfx)
	warpReduceSumF32(b, "%dot", "%tmp")
	fmt.Fprintf(b, `    mul.f32 %%dot, %%dot, %%scale;
    // Optional Gemma-2/3 attention softcap
    setp.gt.f32 %%p2, %%softcap, 0f00000000;
    @!%%p2 bra %s_NOCAP;
    div.rn.f32 %%tmp, %%dot, %%softcap;
    mul.f32 %%tmp, %%tmp, 0fC038AA3B;
    ex2.approx.f32 %%tmp, %%tmp;
    add.f32 %%tmp, %%tmp, 0f3F800000;
    div.rn.f32 %%tmp, 0f40000000, %%tmp;
    sub.f32 %%tmp, %%tmp, 0f3F800000;
    mul.f32 %%dot, %%softcap, %%tmp;
%s_NOCAP:
    // Online softmax update: mNew = max(m, dot); eOld = exp(m - mNew); eNew = exp(dot - mNew)
    max.f32 %%mNew, %%m, %%dot;
    sub.f32 %%tmp, %%m, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eOld, %%tmp;
    sub.f32 %%tmp, %%dot, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eNew, %%tmp;
    fma.rn.f32 %%l, %%l, %%eOld, %%eNew;
    mov.f32 %%m, %%mNew;

    // 2. Rescale running o_k *= eOld and accumulate += eNew * V[slot, lane + k*32]
`, pfx, pfx)
	for k := 0; k < 8; k++ {
		lbl := fmt.Sprintf("%s_V%d_SKIP", pfx, k)
		fmt.Fprintf(b, "    add.u32 %%d, %%lane, %d;\n", k*32)
		fmt.Fprintf(b, "    setp.ge.u32 %%p1, %%d, %%hd; @%%p1 bra %s;\n", lbl)
		if !q8KV {
			b.WriteString("    mul.wide.u32 %off, %d, 2; add.u64 %addr, %vBase, %off; ld.global.b16 %h0, [%addr]; cvt.f32.f16 %vv, %h0;\n")
		} else {
			b.WriteString(`    shr.u32 %blk, %d, 5; and.b32 %inB, %d, 31;
    mul.wide.u32 %off, %blk, 36; add.u64 %addr, %vBase, %off; ld.global.f32 %dv, [%addr];
    add.u32 %u0, %inB, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %addr, %off; ld.global.s8 %qi, [%addr];
    cvt.rn.f32.s32 %vv, %qi; mul.f32 %vv, %vv, %dv;
`)
		}
		fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, %%eOld;\n", k, k)
		fmt.Fprintf(b, "    fma.rn.f32 %%o%d, %%eNew, %%vv, %%o%d;\n", k, k)
		fmt.Fprintf(b, "%s:\n", lbl)
	}
	fmt.Fprintf(b, `
    add.u32 %%t, %%t, 8;
    bra %s_TLOOP;

%s_TDONE:
    // Store each warp's (m, l, o) to shared memory for final 8-warp log-sum-exp merge
    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 mul.wide.u32 %%off, %%wid, 4;
    @%%p0 add.u64 %%addr, %%smBase, %%off; @%%p0 st.shared.f32 [%%addr], %%m;
    @%%p0 add.u64 %%addr, %%slBase, %%off; @%%p0 st.shared.f32 [%%addr], %%l;

`, pfx, pfx)
	for k := 0; k < 8; k++ {
		lbl := fmt.Sprintf("%s_SO%d_SKIP", pfx, k)
		fmt.Fprintf(b, "    add.u32 %%d, %%lane, %d;\n", k*32)
		fmt.Fprintf(b, "    setp.ge.u32 %%p1, %%d, %%hd; @%%p1 bra %s;\n", lbl)
		fmt.Fprintf(b, "    mad.lo.u32 %%u0, %%wid, 256, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%soBase, %%off;\n")
		fmt.Fprintf(b, "    st.shared.f32 [%%addr], %%o%d;\n", k)
		fmt.Fprintf(b, "%s:\n", lbl)
	}
	fmt.Fprintf(b, `
    bar.sync 0;

    // Final merge across 8 warps: threads 0..hd-1 each compute one output dim!
    setp.ge.u32 %%p0, %%tidx, %%hd;
    @%%p0 bra %s_EXIT;

    // Find global max across the 8 warps
    mov.f32 %%gMax, 0fFF7FFFFF;
    mov.u32 %%u0, 0;
%s_MMAX:
    setp.ge.u32 %%p1, %%u0, 8; @%%p1 bra %s_MMERGE;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%smBase, %%off; ld.shared.f32 %%tmp, [%%addr];
    max.f32 %%gMax, %%gMax, %%tmp;
    add.u32 %%u0, %%u0, 1; bra %s_MMAX;

%s_MMERGE:
    mov.f32 %%gSum, 0f00000000;
    mov.f32 %%dot, 0f00000000;
    mov.u32 %%u0, 0;
%s_MLOOP:
    setp.ge.u32 %%p1, %%u0, 8; @%%p1 bra %s_MWRITE;
    mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%addr, %%slBase, %%off; ld.shared.f32 %%l, [%%addr];
    setp.le.f32 %%p2, %%l, 0f00000000; @%%p2 bra %s_MNEXT;
    add.u64 %%addr, %%smBase, %%off; ld.shared.f32 %%m, [%%addr];
    sub.f32 %%tmp, %%m, %%gMax; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%w, %%tmp;
    fma.rn.f32 %%gSum, %%w, %%l, %%gSum;
    mad.lo.u32 %%d, %%u0, 256, %%tidx; mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%soBase, %%off;
    ld.shared.f32 %%vv, [%%addr];
    fma.rn.f32 %%dot, %%w, %%vv, %%dot;
%s_MNEXT:
    add.u32 %%u0, %%u0, 1; bra %s_MLOOP;

%s_MWRITE:
    setp.gt.f32 %%p2, %%gSum, 0f00000000;
    mov.f32 %%tmp, 0f00000000;
    @%%p2 div.rn.f32 %%tmp, %%dot, %%gSum;
    mul.wide.u32 %%off, %%qh, %%hd; cvt.u64.u32 %%addr, %%tidx; add.u64 %%off, %%off, %%addr; shl.b64 %%off, %%off, 2;
    add.u64 %%addr, %%pout, %%off;
    st.global.f32 [%%addr], %%tmp;
%s_EXIT:
    ret;
}
`, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx)
}

// emitAttnPrefill emits causal online FlashAttention for batched prefill.
// For FP16 KV (!q8KV): 8-warp Shared-Memory FlashAttention-2!
//   - Grid: (nQ, ceil(B/8), 1), Block: (256, 1, 1) = 8 warps (1 warp per query token!)
//   - All 8 warps cooperatively load 16 KV tokens into s_K[16x256] and s_V[16x256] (16 KB SMEM)
//     via 128-bit ld.global.v4.b16, cutting KV global/L2 traffic by 8x and eliminating warp-merge!
func emitAttnPrefill(b *strings.Builder, q8KV bool) {
	if !q8KV {
		b.WriteString(`
.visible .entry attn_prefill_f16(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u32 p_startPos,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxSeq,
    .param .u32 p_win,
    .param .f32 p_scale,
    .param .f32 p_softcap,
    .param .u32 p_B
) {
    // 16 KV tokens x up to 256 f16 dims = 8 KB K + 8 KB V = 16 KB SMEM (4 CTAs/SM!)
    .shared .align 16 .b16 s_K[4096];
    .shared .align 16 .b16 s_V[4096];

    .reg .pred %p<6>, %pTokOk, %pD0, %pD1;
    .reg .b16 %h0, %h1, %h2, %h3;
    .reg .u32 %tidx, %wid, %lane, %qh, %qBase, %bidx, %B, %kvh, %nQ, %nKV, %hd, %maxSeq, %win, %startPos;
    .reg .u32 %qPos, %kvEnd, %kvStart, %minStart, %maxEnd, %tTile, %k, %t, %slot, %d0, %d1, %gqa, %u0;
    .reg .u32 %ldK, %ldD, %ldT, %smStride;
    .reg .u64 %pq, %pkc, %pvc, %pout, %off, %addr, %skBase, %svBase, %kBase, %vBase, %rowStride, %hOff, %d0Off, %d1Off, %smOff;
    .reg .f32 %scale, %softcap, %dot, %tmp, %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7;
    .reg .f32 %k0, %k1, %k2, %k3, %v0, %v1, %v2, %v3, %m, %l, %mNew, %eOld, %eNew, %invL;
    .reg .f32 %o0, %o1, %o2, %o3, %o4, %o5, %o6, %o7;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win];
    ld.param.f32 %scale, [p_scale]; ld.param.f32 %softcap, [p_softcap]; ld.param.u32 %B, [p_B];

    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    mov.u32 %qh, %ctaid.x;
    // Reversed longest-first causal CTA scheduling (eliminates wave tail stalls!)
    mov.u32 %u0, %nctaid.y; sub.u32 %u0, %u0, 1; mov.u32 %t, %ctaid.y; sub.u32 %u0, %u0, %t;
    shl.b32 %qBase, %u0, 3; // *8 query tokens per CTA!
    add.u32 %bidx, %qBase, %wid;
    setp.lt.u32 %pTokOk, %bidx, %B;

    div.u32 %gqa, %nQ, %nKV;
    div.u32 %kvh, %qh, %gqa;

    // Causal KV bounds for this warp's query token
    add.u32 %qPos, %startPos, %bidx;
    add.u32 %kvEnd, %qPos, 1;
    mov.u32 %kvStart, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p0, %kvEnd, %win, %p0;
    @%p0 sub.u32 %kvStart, %kvEnd, %win;

    // CTA-wide KV loop bounds [minStart .. maxEnd)
    add.u32 %u0, %qBase, 8; min.u32 %u0, %u0, %B; add.u32 %maxEnd, %startPos, %u0;
    add.u32 %u0, %startPos, %qBase; add.u32 %u0, %u0, 1;
    mov.u32 %minStart, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p0, %u0, %win, %p0;
    @%p0 sub.u32 %minStart, %u0, %win;

    // Register-cache Q[bidx, qh, 0..hd-1] via 128-bit v4.f32!
    shl.b32 %d0, %lane, 2;
    add.u32 %d1, %d0, 128;
    setp.lt.u32 %pD0, %d0, %hd;
    setp.lt.u32 %pD1, %d1, %hd;
    mul.wide.u32 %d0Off, %d0, 2;
    mul.wide.u32 %d1Off, %d1, 2;

    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.f32 %q4, 0f00000000; mov.f32 %q5, 0f00000000; mov.f32 %q6, 0f00000000; mov.f32 %q7, 0f00000000;
    @!%pTokOk bra APF16_QDONE;
    mad.lo.u32 %u0, %bidx, %nQ, %qh;
    mul.wide.u32 %off, %u0, %hd; shl.b64 %off, %off, 2;
    add.u64 %pq, %pq, %off; add.u64 %pout, %pout, %off;
    @%pD0 mul.wide.u32 %off, %d0, 4; @%pD0 add.u64 %addr, %pq, %off;
    @%pD0 ld.global.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    @%pD1 mul.wide.u32 %off, %d1, 4; @%pD1 add.u64 %addr, %pq, %off;
    @%pD1 ld.global.v4.f32 {%q4, %q5, %q6, %q7}, [%addr];
APF16_QDONE:

    mul.wide.u32 %rowStride, %nKV, %hd; shl.b64 %rowStride, %rowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
    mov.u64 %skBase, s_K; mov.u64 %svBase, s_V;
    shl.b32 %smStride, %hd, 1; // bytes per KV token in SMEM (hd * 2)

    // Cooperative tile loader: 256 threads = 16 KV tokens (ldK = tidx >> 4) x 16 groups of 4 f16 (ldD = (tidx & 15) * 4)
    // Handles hd up to 256 via loop stride 64 (for hd=128: 2 v4.b16 loads/thread per 16 KV tokens!)
    shr.u32 %ldK, %tidx, 4;    // 0..15
    and.b32 %u0, %tidx, 15;
    shl.b32 %ldD, %u0, 2;      // 0, 4, 8, ..., 60

    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;
    mov.f32 %o4, 0f00000000; mov.f32 %o5, 0f00000000; mov.f32 %o6, 0f00000000; mov.f32 %o7, 0f00000000;

    mov.u32 %tTile, %minStart;
APF16_TILE:
    setp.ge.u32 %p0, %tTile, %maxEnd; @%p0 bra APF16_DONE;

    // 1. Cooperatively load 16 KV tokens into s_K and s_V (128-bit v4.b16 -> st.shared.v4.b16!)
    add.u32 %ldT, %tTile, %ldK;
    setp.lt.u32 %p1, %ldT, %maxEnd;
    @!%p1 bra APF16_LD_DONE;
    rem.u32 %slot, %ldT, %maxSeq;
    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %rowStride; add.u64 %off, %off, %hOff;
    add.u64 %kBase, %pkc, %off; add.u64 %vBase, %pvc, %off;

    mov.u32 %u0, %ldD;
APF16_LD_D:
    setp.ge.u32 %p2, %u0, %hd; @%p2 bra APF16_LD_DONE;
    mul.wide.u32 %off, %u0, 2;
    mul.wide.u32 %smOff, %ldK, %smStride; add.u64 %smOff, %smOff, %off;

    add.u64 %addr, %kBase, %off; ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    add.u64 %addr, %skBase, %smOff; st.shared.v4.b16 [%addr], {%h0, %h1, %h2, %h3};

    add.u64 %addr, %vBase, %off; ld.global.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    add.u64 %addr, %svBase, %smOff; st.shared.v4.b16 [%addr], {%h0, %h1, %h2, %h3};

    add.u32 %u0, %u0, 64; bra APF16_LD_D;
APF16_LD_DONE:
    bar.sync 0;

    // 2. All 8 warps independently attend over the 16 SMEM KV tokens (ZERO global traffic!)
    @!%pTokOk bra APF16_TILE_END;
    mov.u32 %k, 0;
APF16_KLOOP:
    setp.ge.u32 %p0, %k, 16; @%p0 bra APF16_TILE_END;
    add.u32 %t, %tTile, %k;
    setp.ge.u32 %p1, %t, %kvEnd; @%p1 bra APF16_TILE_END;
    setp.lt.u32 %p2, %t, %kvStart; @%p2 bra APF16_KNEXT;

    mul.wide.u32 %smOff, %k, %smStride;
    add.u64 %kBase, %skBase, %smOff;
    add.u64 %vBase, %svBase, %smOff;

    mov.f32 %dot, 0f00000000;
    @!%pD0 bra APF16_DOT_DONE;
    add.u64 %addr, %kBase, %d0Off;
    ld.shared.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    cvt.f32.f16 %k0, %h0; cvt.f32.f16 %k1, %h1; cvt.f32.f16 %k2, %h2; cvt.f32.f16 %k3, %h3;
    fma.rn.f32 %dot, %q0, %k0, %dot; fma.rn.f32 %dot, %q1, %k1, %dot;
    fma.rn.f32 %dot, %q2, %k2, %dot; fma.rn.f32 %dot, %q3, %k3, %dot;
    @!%pD1 bra APF16_DOT_DONE;
    add.u64 %addr, %kBase, %d1Off;
    ld.shared.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    cvt.f32.f16 %k0, %h0; cvt.f32.f16 %k1, %h1; cvt.f32.f16 %k2, %h2; cvt.f32.f16 %k3, %h3;
    fma.rn.f32 %dot, %q4, %k0, %dot; fma.rn.f32 %dot, %q5, %k1, %dot;
    fma.rn.f32 %dot, %q6, %k2, %dot; fma.rn.f32 %dot, %q7, %k3, %dot;
APF16_DOT_DONE:
`)
		warpReduceSumF32(b, "%dot", "%tmp")
		b.WriteString(`    mul.f32 %dot, %dot, %scale;
    setp.gt.f32 %p2, %softcap, 0f00000000; @!%p2 bra APF16_NOCAP;
    div.rn.f32 %tmp, %dot, %softcap; mul.f32 %tmp, %tmp, 0fC038AA3B; ex2.approx.f32 %tmp, %tmp;
    add.f32 %tmp, %tmp, 0f3F800000; div.rn.f32 %tmp, 0f40000000, %tmp; sub.f32 %tmp, %tmp, 0f3F800000;
    mul.f32 %dot, %softcap, %tmp;
APF16_NOCAP:
    max.f32 %mNew, %m, %dot;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eOld, %tmp;
    sub.f32 %tmp, %dot, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eNew, %tmp;
    fma.rn.f32 %l, %l, %eOld, %eNew;
    mov.f32 %m, %mNew;

    @!%pD0 bra APF16_KNEXT;
    add.u64 %addr, %vBase, %d0Off;
    ld.shared.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1; cvt.f32.f16 %v2, %h2; cvt.f32.f16 %v3, %h3;
    mul.f32 %o0, %o0, %eOld; fma.rn.f32 %o0, %eNew, %v0, %o0;
    mul.f32 %o1, %o1, %eOld; fma.rn.f32 %o1, %eNew, %v1, %o1;
    mul.f32 %o2, %o2, %eOld; fma.rn.f32 %o2, %eNew, %v2, %o2;
    mul.f32 %o3, %o3, %eOld; fma.rn.f32 %o3, %eNew, %v3, %o3;
    @!%pD1 bra APF16_KNEXT;
    add.u64 %addr, %vBase, %d1Off;
    ld.shared.v4.b16 {%h0, %h1, %h2, %h3}, [%addr];
    cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1; cvt.f32.f16 %v2, %h2; cvt.f32.f16 %v3, %h3;
    mul.f32 %o4, %o4, %eOld; fma.rn.f32 %o4, %eNew, %v0, %o4;
    mul.f32 %o5, %o5, %eOld; fma.rn.f32 %o5, %eNew, %v1, %o5;
    mul.f32 %o6, %o6, %eOld; fma.rn.f32 %o6, %eNew, %v2, %o6;
    mul.f32 %o7, %o7, %eOld; fma.rn.f32 %o7, %eNew, %v3, %o7;

APF16_KNEXT:
    add.u32 %k, %k, 1; bra APF16_KLOOP;

APF16_TILE_END:
    bar.sync 0;
    add.u32 %tTile, %tTile, 16; bra APF16_TILE;

APF16_DONE:
    @!%pTokOk bra APF16_EXIT;
    setp.gt.f32 %p0, %l, 0f00000000;
    mov.f32 %invL, 0f00000000;
    @%p0 div.rn.f32 %invL, 0f3F800000, %l;
    mul.f32 %o0, %o0, %invL; mul.f32 %o1, %o1, %invL; mul.f32 %o2, %o2, %invL; mul.f32 %o3, %o3, %invL;
    mul.f32 %o4, %o4, %invL; mul.f32 %o5, %o5, %invL; mul.f32 %o6, %o6, %invL; mul.f32 %o7, %o7, %invL;
    @%pD0 mul.wide.u32 %off, %d0, 4; @%pD0 add.u64 %addr, %pout, %off;
    @%pD0 st.global.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
    @%pD1 mul.wide.u32 %off, %d1, 4; @%pD1 add.u64 %addr, %pout, %off;
    @%pD1 st.global.v4.f32 [%addr], {%o4, %o5, %o6, %o7};
APF16_EXIT:
    ret;
}
`)
		return
	}
	name := "attn_prefill_q8_0"
	pfx := "APQ8"
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_out,
    .param .u32 p_startPos,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxSeq,
    .param .u32 p_win,
    .param .f32 p_scale,
    .param .f32 p_softcap
) {
    // 4 warps/block -> s_q[256], s_m[4], s_l[4], s_o[1024]
    .shared .align 4 .f32 s_q[256];
    .shared .align 4 .f32 s_m[4];
    .shared .align 4 .f32 s_l[4];
    .shared .align 4 .f32 s_o[1024];

    .reg .pred %%p<5>;
    .reg .b16 %%h0;
    .reg .u32 %%tidx, %%wid, %%lane, %%qh, %%bidx, %%kvh, %%nQ, %%nKV, %%hd, %%maxSeq, %%win, %%startPos, %%qPos, %%kvEnd, %%kvStart, %%t, %%slot, %%d, %%gqa, %%u0, %%blk, %%inB, %%nBlk;
    .reg .s32 %%qi;
    .reg .u64 %%pq, %%pkc, %%pvc, %%pout, %%off, %%addr, %%sqBase, %%smBase, %%slBase, %%soBase, %%kBase, %%vBase, %%rowStride, %%hOff;
    .reg .f32 %%scale, %%softcap, %%dot, %%tmp, %%qv, %%kv, %%vv, %%dk, %%dv, %%m, %%l, %%mNew, %%eOld, %%eNew, %%o0, %%o1, %%o2, %%o3, %%o4, %%o5, %%o6, %%o7, %%gMax, %%gSum, %%w;

    ld.param.u64 %%pq, [p_q]; ld.param.u64 %%pkc, [p_kc]; ld.param.u64 %%pvc, [p_vc]; ld.param.u64 %%pout, [p_out];
    ld.param.u32 %%startPos, [p_startPos]; ld.param.u32 %%nQ, [p_nQ]; ld.param.u32 %%nKV, [p_nKV];
    ld.param.u32 %%hd, [p_hd]; ld.param.u32 %%maxSeq, [p_maxSeq]; ld.param.u32 %%win, [p_win];
    ld.param.f32 %%scale, [p_scale]; ld.param.f32 %%softcap, [p_softcap];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%qh, %%ctaid.x; mov.u32 %%bidx, %%ctaid.y;
    div.u32 %%gqa, %%nQ, %%nKV;
    div.u32 %%kvh, %%qh, %%gqa;

    add.u32 %%qPos, %%startPos, %%bidx;
    add.u32 %%kvEnd, %%qPos, 1;
    mov.u32 %%kvStart, 0;
    setp.gt.u32 %%p0, %%win, 0;
    setp.gt.and.u32 %%p0, %%kvEnd, %%win, %%p0;
    @%%p0 sub.u32 %%kvStart, %%kvEnd, %%win;

    // Load Q[bidx, qh, 0..hd-1] into s_q (loop stride 128 for hd up to 256)
    mov.u64 %%sqBase, s_q; mov.u64 %%smBase, s_m; mov.u64 %%slBase, s_l; mov.u64 %%soBase, s_o;
    mad.lo.u32 %%u0, %%bidx, %%nQ, %%qh;
    mul.wide.u32 %%off, %%u0, %%hd; shl.b64 %%off, %%off, 2;
    add.u64 %%pq, %%pq, %%off; add.u64 %%pout, %%pout, %%off;

    mov.u32 %%d, %%tidx;
%s_LDQ:
    setp.ge.u32 %%p0, %%d, %%hd; @%%p0 bra %s_LDQ_DONE;
    mul.wide.u32 %%off, %%d, 4;
    add.u64 %%addr, %%pq, %%off; ld.global.f32 %%qv, [%%addr];
    add.u64 %%addr, %%sqBase, %%off; st.shared.f32 [%%addr], %%qv;
    add.u32 %%d, %%d, 128; bra %s_LDQ;
%s_LDQ_DONE:
    bar.sync 0;
`, name, pfx, pfx, pfx, pfx)
	if !q8KV {
		b.WriteString(`    mul.wide.u32 %rowStride, %nKV, %hd; shl.b64 %rowStride, %rowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;
`)
	} else {
		b.WriteString(`    shr.u32 %nBlk, %hd, 5;
    mul.wide.u32 %rowStride, %nKV, %nBlk; mul.lo.u64 %rowStride, %rowStride, 36;
    mul.wide.u32 %hOff, %kvh, %nBlk; mul.lo.u64 %hOff, %hOff, 36;
`)
	}
	fmt.Fprintf(b, `
    mov.f32 %%m, 0fFF7FFFFF; mov.f32 %%l, 0f00000000;
    mov.f32 %%o0, 0f00000000; mov.f32 %%o1, 0f00000000; mov.f32 %%o2, 0f00000000; mov.f32 %%o3, 0f00000000;
    mov.f32 %%o4, 0f00000000; mov.f32 %%o5, 0f00000000; mov.f32 %%o6, 0f00000000; mov.f32 %%o7, 0f00000000;

    add.u32 %%t, %%kvStart, %%wid;
%s_TLOOP:
    setp.ge.u32 %%p0, %%t, %%kvEnd; @%%p0 bra %s_TDONE;

    rem.u32 %%slot, %%t, %%maxSeq;
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%rowStride; add.u64 %%off, %%off, %%hOff;
    add.u64 %%kBase, %%pkc, %%off; add.u64 %%vBase, %%pvc, %%off;

    mov.f32 %%dot, 0f00000000;
    mov.u32 %%d, %%lane;
%s_DLOOP:
    setp.ge.u32 %%p1, %%d, %%hd; @%%p1 bra %s_DDONE;
    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%sqBase, %%off; ld.shared.f32 %%qv, [%%addr];
`, pfx, pfx, pfx, pfx)
	if !q8KV {
		b.WriteString("    mul.wide.u32 %off, %d, 2; add.u64 %addr, %kBase, %off; ld.global.b16 %h0, [%addr]; cvt.f32.f16 %kv, %h0;\n")
	} else {
		b.WriteString(`    shr.u32 %blk, %d, 5; and.b32 %inB, %d, 31;
    mul.wide.u32 %off, %blk, 36; add.u64 %addr, %kBase, %off; ld.global.f32 %dk, [%addr];
    add.u32 %u0, %inB, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %addr, %off; ld.global.s8 %qi, [%addr];
    cvt.rn.f32.s32 %kv, %qi; mul.f32 %kv, %kv, %dk;
`)
	}
	fmt.Fprintf(b, `    fma.rn.f32 %%dot, %%qv, %%kv, %%dot;
    add.u32 %%d, %%d, 32; bra %s_DLOOP;
%s_DDONE:
`, pfx, pfx)
	warpReduceSumF32(b, "%dot", "%tmp")
	fmt.Fprintf(b, `    mul.f32 %%dot, %%dot, %%scale;
    setp.gt.f32 %%p2, %%softcap, 0f00000000; @!%%p2 bra %s_NOCAP;
    div.rn.f32 %%tmp, %%dot, %%softcap; mul.f32 %%tmp, %%tmp, 0fC038AA3B; ex2.approx.f32 %%tmp, %%tmp;
    add.f32 %%tmp, %%tmp, 0f3F800000; div.rn.f32 %%tmp, 0f40000000, %%tmp; sub.f32 %%tmp, %%tmp, 0f3F800000;
    mul.f32 %%dot, %%softcap, %%tmp;
%s_NOCAP:
    max.f32 %%mNew, %%m, %%dot;
    sub.f32 %%tmp, %%m, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eOld, %%tmp;
    sub.f32 %%tmp, %%dot, %%mNew; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%eNew, %%tmp;
    fma.rn.f32 %%l, %%l, %%eOld, %%eNew;
    mov.f32 %%m, %%mNew;
`, pfx, pfx)
	for k := 0; k < 8; k++ {
		lbl := fmt.Sprintf("%s_V%d_SKIP", pfx, k)
		fmt.Fprintf(b, "    add.u32 %%d, %%lane, %d;\n", k*32)
		fmt.Fprintf(b, "    setp.ge.u32 %%p1, %%d, %%hd; @%%p1 bra %s;\n", lbl)
		if !q8KV {
			b.WriteString("    mul.wide.u32 %off, %d, 2; add.u64 %addr, %vBase, %off; ld.global.b16 %h0, [%addr]; cvt.f32.f16 %vv, %h0;\n")
		} else {
			b.WriteString(`    shr.u32 %blk, %d, 5; and.b32 %inB, %d, 31;
    mul.wide.u32 %off, %blk, 36; add.u64 %addr, %vBase, %off; ld.global.f32 %dv, [%addr];
    add.u32 %u0, %inB, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %addr, %off; ld.global.s8 %qi, [%addr];
    cvt.rn.f32.s32 %vv, %qi; mul.f32 %vv, %vv, %dv;
`)
		}
		fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, %%eOld;\n", k, k)
		fmt.Fprintf(b, "    fma.rn.f32 %%o%d, %%eNew, %%vv, %%o%d;\n", k, k)
		fmt.Fprintf(b, "%s:\n", lbl)
	}
	fmt.Fprintf(b, `
    add.u32 %%t, %%t, 4;
    bra %s_TLOOP;

%s_TDONE:
    setp.eq.u32 %%p0, %%lane, 0;
    @%%p0 mul.wide.u32 %%off, %%wid, 4;
    @%%p0 add.u64 %%addr, %%smBase, %%off; @%%p0 st.shared.f32 [%%addr], %%m;
    @%%p0 add.u64 %%addr, %%slBase, %%off; @%%p0 st.shared.f32 [%%addr], %%l;
`, pfx, pfx)
	for k := 0; k < 8; k++ {
		lbl := fmt.Sprintf("%s_SO%d_SKIP", pfx, k)
		fmt.Fprintf(b, "    add.u32 %%d, %%lane, %d;\n", k*32)
		fmt.Fprintf(b, "    setp.ge.u32 %%p1, %%d, %%hd; @%%p1 bra %s;\n", lbl)
		fmt.Fprintf(b, "    mad.lo.u32 %%u0, %%wid, 256, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%soBase, %%off;\n")
		fmt.Fprintf(b, "    st.shared.f32 [%%addr], %%o%d;\n", k)
		fmt.Fprintf(b, "%s:\n", lbl)
	}
	fmt.Fprintf(b, `
    bar.sync 0;

    // Merge 4 warps across dims d = tidx, tidx+128
    mov.u32 %%d, %%tidx;
%s_MOUT:
    setp.ge.u32 %%p0, %%d, %%hd; @%%p0 bra %s_EXIT;

    mov.f32 %%gMax, 0fFF7FFFFF;
    mov.u32 %%u0, 0;
%s_MMAX:
    setp.ge.u32 %%p1, %%u0, 4; @%%p1 bra %s_MMERGE;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%smBase, %%off; ld.shared.f32 %%tmp, [%%addr];
    max.f32 %%gMax, %%gMax, %%tmp;
    add.u32 %%u0, %%u0, 1; bra %s_MMAX;

%s_MMERGE:
    mov.f32 %%gSum, 0f00000000; mov.f32 %%dot, 0f00000000;
    mov.u32 %%u0, 0;
%s_MLOOP:
    setp.ge.u32 %%p1, %%u0, 4; @%%p1 bra %s_MWRITE;
    mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%addr, %%slBase, %%off; ld.shared.f32 %%l, [%%addr];
    setp.le.f32 %%p2, %%l, 0f00000000; @%%p2 bra %s_MNEXT;
    add.u64 %%addr, %%smBase, %%off; ld.shared.f32 %%m, [%%addr];
    sub.f32 %%tmp, %%m, %%gMax; mul.f32 %%tmp, %%tmp, 0f3FB8AA3B; ex2.approx.f32 %%w, %%tmp;
    fma.rn.f32 %%gSum, %%w, %%l, %%gSum;
    mad.lo.u32 %%blk, %%u0, 256, %%d; mul.wide.u32 %%off, %%blk, 4; add.u64 %%addr, %%soBase, %%off;
    ld.shared.f32 %%vv, [%%addr];
    fma.rn.f32 %%dot, %%w, %%vv, %%dot;
%s_MNEXT:
    add.u32 %%u0, %%u0, 1; bra %s_MLOOP;

%s_MWRITE:
    setp.gt.f32 %%p2, %%gSum, 0f00000000;
    mov.f32 %%tmp, 0f00000000;
    @%%p2 div.rn.f32 %%tmp, %%dot, %%gSum;
    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%pout, %%off;
    st.global.f32 [%%addr], %%tmp;

    add.u32 %%d, %%d, 128; bra %s_MOUT;
%s_EXIT:
    ret;
}
`, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx, pfx)
}

// fused_qknorm_rope_kvstore_f16: Fuses optional QK-Norm + RoPE + F16 KV-Store for Prefill (B tokens)
// into ONE 100%-occupancy launch (replaces 4 launches + 5 redundant global memory passes per layer!).
// Supports hd <= 128, NeoX or interleaved RoPE, optional qNorm/kNorm, F16 KV cache.
// Grid: (ceil((nHeads + nKV)/4), B, 1), Block: (32, 4, 1) -> 4 warps/CTA = 1 warp per (head, token)!
func emitFusedQKNormRoPEKVStoreF16(b *strings.Builder) {
	b.WriteString(`
.visible .entry fused_qknorm_rope_kvstore_f16(
    .param .u64 p_dQ,
    .param .u64 p_dK,
    .param .u64 p_dV,
    .param .u64 p_qNorm,
    .param .u64 p_kNorm,
    .param .u64 p_ropeCos,
    .param .u64 p_ropeSin,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u32 p_startPos,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_rotDim,
    .param .u32 p_maxSeq,
    .param .u32 p_neox,
    .param .f32 p_eps
) {
    // 4 warps x 128 f32 = 2,048B SMEM (8 CTAs/SM = 100% occupancy, zero CTA bar.sync!)
    .shared .align 16 .f32 s_h[512];
    .reg .pred %p<4>, %pIsKV, %pVec;
    .reg .b16 %hk, %hv, %hk0, %hk1, %hk2, %hk3, %hv0, %hv1, %hv2, %hv3;
    .reg .b32 %pk0, %pk1, %pv0, %pv1;
    .reg .u32 %lane, %wid, %h, %tok, %startPos, %nHeads, %nKV, %totH, %hd, %hd4, %rotDim, %halfR, %maxSeq, %neox;
    .reg .u32 %pos, %slot, %kvh, %i, %rIdx, %u0, %u1;
    .reg .u64 %pdQ, %pdK, %pdV, %pqNorm, %pkNorm, %pCos, %pSin, %pkc, %pvc;
    .reg .u64 %sBase, %pIn, %pNorm, %cosP, %sinP, %kBase, %vBase, %vIn, %off, %addr;
    .reg .f32 %eps, %ss, %invRms, %v, %wv, %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %cVal, %sVal, %e, %tmp;

    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    add.u32 %totH, %nHeads, %nKV;
    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %h, %u0, 2; add.u32 %h, %h, %wid;
    setp.ge.u32 %p0, %h, %totH; @%p0 bra FQKRK_EXIT;

    mov.u32 %tok, %ctaid.y;
    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pdK, [p_dK]; ld.param.u64 %pdV, [p_dV];
    ld.param.u64 %pqNorm, [p_qNorm]; ld.param.u64 %pkNorm, [p_kNorm];
    ld.param.u64 %pCos, [p_ropeCos]; ld.param.u64 %pSin, [p_ropeSin];
    ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %hd, [p_hd];
    ld.param.u32 %rotDim, [p_rotDim]; ld.param.u32 %maxSeq, [p_maxSeq];
    ld.param.u32 %neox, [p_neox]; ld.param.f32 %eps, [p_eps];

    and.b32 %u0, %hd, 3; setp.eq.u32 %pVec, %u0, 0;
    shr.u32 %hd4, %hd, 2;

    mov.u64 %sBase, s_h;
    mul.wide.u32 %off, %wid, 512; add.u64 %sBase, %sBase, %off;

    add.u32 %pos, %startPos, %tok;
    rem.u32 %slot, %pos, %maxSeq;
    shr.u32 %halfR, %rotDim, 1;
    mul.wide.u32 %off, %pos, %halfR; shl.b64 %off, %off, 2;
    add.u64 %cosP, %pCos, %off; add.u64 %sinP, %pSin, %off;

    setp.ge.u32 %pIsKV, %h, %nHeads;
    @%pIsKV bra FQKRK_SEL_K;
    // Q head: pIn = dQ + (tok*nHeads + h) * hd * 4
    mad.lo.u32 %u0, %tok, %nHeads, %h; mul.wide.u32 %off, %u0, %hd; shl.b64 %off, %off, 2;
    add.u64 %pIn, %pdQ, %off;
    mov.u64 %pNorm, %pqNorm;
    bra FQKRK_NORM;
FQKRK_SEL_K:
    // K head: kvh = h - nHeads, pIn = dK + (tok*nKV + kvh) * hd * 4
    sub.u32 %kvh, %h, %nHeads;
    mad.lo.u32 %u0, %tok, %nKV, %kvh; mul.wide.u32 %off, %u0, %hd; shl.b64 %off, %off, 2;
    add.u64 %pIn, %pdK, %off;
    add.u64 %vIn, %pdV, %off;
    mov.u64 %pNorm, %pkNorm;

FQKRK_NORM:
    // 1. Load head into s_h (+ optional RMSNorm in SMEM, 128-bit v4.f32 vectorized when hd%4==0!)
    setp.eq.u64 %p0, %pNorm, 0; @%p0 bra FQKRK_COPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
    @!%pVec bra FQKRK_SS;
FQKRK_SSV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra FQKRK_SSD;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %pIn, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss;
    fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %i, %i, 32; bra FQKRK_SSV;
FQKRK_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FQKRK_SSD;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pIn, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra FQKRK_SS;
FQKRK_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
    @!%pVec bra FQKRK_NW;
FQKRK_NWV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra FQKRK_ROPE;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sBase, %off; ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pNorm, %off; ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    mul.f32 %v0, %v0, %invRms; mul.f32 %v0, %v0, %w0;
    mul.f32 %v1, %v1, %invRms; mul.f32 %v1, %v1, %w1;
    mul.f32 %v2, %v2, %invRms; mul.f32 %v2, %v2, %w2;
    mul.f32 %v3, %v3, %invRms; mul.f32 %v3, %v3, %w3;
    add.u64 %addr, %sBase, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %i, %i, 32; bra FQKRK_NWV;
FQKRK_NW:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FQKRK_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pNorm, %off; ld.global.nc.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FQKRK_NW;

FQKRK_COPY:
    mov.u32 %i, %lane;
    @!%pVec bra FQKRK_CP;
FQKRK_CPV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra FQKRK_ROPE;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %pIn, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %i, %i, 32; bra FQKRK_CPV;
FQKRK_CP:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FQKRK_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pIn, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FQKRK_CP;

FQKRK_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
FQKRK_RL:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra FQKRK_STORE;
    mul.wide.u32 %off, %rIdx, 4;
    add.u64 %addr, %cosP, %off; ld.global.nc.f32 %cVal, [%addr];
    add.u64 %addr, %sinP, %off; ld.global.nc.f32 %sVal, [%addr];
    setp.ne.u32 %p1, %neox, 0;
    shl.b32 %u0, %rIdx, 1; add.u32 %u1, %u0, 1;
    @%p1 mov.u32 %u0, %rIdx; @%p1 add.u32 %u1, %rIdx, %halfR;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBase, %off; ld.shared.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBase, %off; ld.shared.f32 %v1, [%addr];
    mul.f32 %tmp, %v0, %cVal; neg.f32 %e, %sVal; fma.rn.f32 %tmp, %v1, %e, %tmp;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %tmp;
    mul.f32 %tmp, %v0, %sVal; fma.rn.f32 %tmp, %v1, %cVal, %tmp;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %tmp;
    add.u32 %rIdx, %rIdx, 32; bra FQKRK_RL;

FQKRK_STORE:
    bar.warp.sync 0xffffffff;
    @%pIsKV bra FQKRK_ST_KV;
    // Write rotated Q back to dQ once (128-bit vectorized!)
    mov.u32 %i, %lane;
    @!%pVec bra FQKRK_STQ;
FQKRK_STQV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra FQKRK_EXIT;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sBase, %off; ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pIn, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %i, %i, 32; bra FQKRK_STQV;
FQKRK_STQ:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FQKRK_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pIn, %off; st.global.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FQKRK_STQ;

FQKRK_ST_KV:
    // Convert rotated K -> f16 directly into kCache[slot, kvh] AND copy V -> f16 into vCache[slot, kvh]!
    mad.lo.u32 %u0, %slot, %nKV, %kvh; mul.wide.u32 %off, %u0, %hd; shl.b64 %off, %off, 1;
    add.u64 %kBase, %pkc, %off;
    add.u64 %vBase, %pvc, %off;
    mov.u32 %i, %lane;
    @!%pVec bra FQKRK_STKV;
FQKRK_STKVV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra FQKRK_EXIT;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sBase, %off; ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    cvt.rn.f16.f32 %hk0, %v0; cvt.rn.f16.f32 %hk1, %v1; cvt.rn.f16.f32 %hk2, %v2; cvt.rn.f16.f32 %hk3, %v3;
    mov.b32 %pk0, {%hk0, %hk1}; mov.b32 %pk1, {%hk2, %hk3};
    add.u64 %addr, %vIn, %off;   ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    cvt.rn.f16.f32 %hv0, %v0; cvt.rn.f16.f32 %hv1, %v1; cvt.rn.f16.f32 %hv2, %v2; cvt.rn.f16.f32 %hv3, %v3;
    mov.b32 %pv0, {%hv0, %hv1}; mov.b32 %pv1, {%hv2, %hv3};
    mul.wide.u32 %off, %i, 8;
    add.u64 %addr, %kBase, %off; st.global.v2.b32 [%addr], {%pk0, %pk1};
    add.u64 %addr, %vBase, %off; st.global.v2.b32 [%addr], {%pv0, %pv1};
    add.u32 %i, %i, 32; bra FQKRK_STKVV;
FQKRK_STKV:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FQKRK_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v0, [%addr]; cvt.rn.f16.f32 %hk, %v0;
    add.u64 %addr, %vIn, %off;   ld.global.f32 %v1, [%addr]; cvt.rn.f16.f32 %hv, %v1;
    mul.wide.u32 %off, %i, 2;
    add.u64 %addr, %kBase, %off; st.global.b16 [%addr], %hk;
    add.u64 %addr, %vBase, %off; st.global.b16 [%addr], %hv;
    add.u32 %i, %i, 32; bra FQKRK_STKV;

FQKRK_EXIT:
    ret;
}
`)
}
