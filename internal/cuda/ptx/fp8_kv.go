package ptx

import (
	"fmt"
	"strings"
)

// emitFP8KVKernels emits Native OCP FP8 E4M3FN KV Cache kernels (TensorRT-LLM XQA / FlashInfer / vLLM style):
//   - fused_qknorm_rope_kvstore_fp8
//   - fused_qknorm_rope_kvstore_multiseq_fp8
//   - attn_prefill_fp8
//   - attn_decode_fp8_splitk
//   - attn_decode_multiseq_fp8
//
// Layout:
//   - Data buffer (`p_kCache`, `p_vCache`): [maxSlots * nKV * headDim] u8 OCP E4M3FN (128B-aligned per head!)
//   - Scale buffer (`p_kScale`, `p_vScale`): [maxSlots * nKV] f32 per-token-per-head scale = maxAbs / 448.0
//     (carved from the tail of the same VRAM allocation -> 1.031 B/elem vs 2.0 B/elem F16 = 1.94x smaller!).
//
// Hardware codegen:
//   - sm_89+ (Ada Lovelace L4 / RTX 4090 / H100): native hardware `cvt.rn.satfinite.e4m3x2.f32`
//     and `cvt.rn.f16x2.e4m3x2` PTX 8.0 instructions!
//   - sm_75 / sm_80 / sm_86 (T4 / A100 / 3070 Ti): bit-exact branchless E4M3FN <-> F16x2 exponent-shift
//     conversion (zero LUTs, zero branches, exact normals + subnormals + zero!).
func emitFP8KVKernels(b *strings.Builder, targetSM int) {
	emitFusedQKNormRoPEKVFP8(b, targetSM)
	emitFusedQKNormRoPEKVMultiSeqFP8(b, targetSM)
	emitAttnPrefillFP8(b, targetSM)
	emitAttnDecodeFP8SplitK(b, targetSM)
	// attn_decode_fp8_gqa_splitk is emitted via Wave v33 16-lane sub-warp emitLongCtxDecodeGQA in ptx.go
	emitAttnDecodeMultiSeqFP8(b, targetSM)
}

// emitPack2F32ToE4M3 emits conversion of two pre-scaled f32 values (v0, v1 in [-448, 448])
// into a .b16 holding [e4m3(v1) << 8 | e4m3(v0)] (v0 in low byte, v1 in high byte).
// Clobbers: %fp8_f0, %fp8_f1, %fp8_h0, %fp8_h1, %fp8_u0, %fp8_u1, %fp8_u2.
func emitPack2F32ToE4M3(b *strings.Builder, targetSM int, dstB16, v0, v1 string) {
	if targetSM >= 89 {
		// PTX 8.0 native Ada/Hopper FP8: cvt.rn.satfinite.e4m3x2.f32 d, a(hi), b(lo)
		fmt.Fprintf(b, "    cvt.rn.satfinite.e4m3x2.f32 %s, %s, %s;\n", dstB16, v1, v0)
		return
	}
	// Exact branchless OCP E4M3FN encoding via FP16 2^-8 exponent alignment:
	//   1) Clamp to [-448, 448], multiply by 2^-8 (0x3B800000) -> range [-1.75, 1.75]
	//   2) Convert to FP16 -> sign at bit 15, e4 at bits [13:10], m3 at bits [9:7], exact subnormals!
	//   3) Round magnitude +0x0040, clamp <= 0x3F00 (prevents 0x7F NaN), shift >> 7, re-attach sign.
	fmt.Fprintf(b, "    max.f32 %%fp8_f0, %s, 0fC3E00000; min.f32 %%fp8_f0, %%fp8_f0, 0f43E00000;\n", v0)
	fmt.Fprintf(b, "    mul.f32 %%fp8_f0, %%fp8_f0, 0f3B800000; cvt.rn.f16.f32 %%fp8_h0, %%fp8_f0;\n")
	fmt.Fprintf(b, "    cvt.u32.u16 %%fp8_u0, %%fp8_h0;\n")
	fmt.Fprintf(b, "    and.b32 %%fp8_u2, %%fp8_u0, 0x8000; shr.u32 %%fp8_u2, %%fp8_u2, 8;\n")
	fmt.Fprintf(b, "    and.b32 %%fp8_u0, %%fp8_u0, 0x7FFF; add.u32 %%fp8_u0, %%fp8_u0, 0x0040;\n")
	fmt.Fprintf(b, "    min.u32 %%fp8_u0, %%fp8_u0, 0x3F00; shr.u32 %%fp8_u0, %%fp8_u0, 7; or.b32 %%fp8_u0, %%fp8_u0, %%fp8_u2;\n")

	fmt.Fprintf(b, "    max.f32 %%fp8_f1, %s, 0fC3E00000; min.f32 %%fp8_f1, %%fp8_f1, 0f43E00000;\n", v1)
	fmt.Fprintf(b, "    mul.f32 %%fp8_f1, %%fp8_f1, 0f3B800000; cvt.rn.f16.f32 %%fp8_h1, %%fp8_f1;\n")
	fmt.Fprintf(b, "    cvt.u32.u16 %%fp8_u1, %%fp8_h1;\n")
	fmt.Fprintf(b, "    and.b32 %%fp8_u2, %%fp8_u1, 0x8000; shr.u32 %%fp8_u2, %%fp8_u2, 8;\n")
	fmt.Fprintf(b, "    and.b32 %%fp8_u1, %%fp8_u1, 0x7FFF; add.u32 %%fp8_u1, %%fp8_u1, 0x0040;\n")
	fmt.Fprintf(b, "    min.u32 %%fp8_u1, %%fp8_u1, 0x3F00; shr.u32 %%fp8_u1, %%fp8_u1, 7; or.b32 %%fp8_u1, %%fp8_u1, %%fp8_u2;\n")

	fmt.Fprintf(b, "    shl.b32 %%fp8_u1, %%fp8_u1, 8; or.b32 %%fp8_u0, %%fp8_u0, %%fp8_u1;\n")
	fmt.Fprintf(b, "    cvt.u16.u32 %s, %%fp8_u0;\n", dstB16)
}

// emitUnpack4E4M3To2F16x2 unpacks 4 OCP E4M3FN bytes packed in `srcU32` ([b3, b2, b1, b0])
// into two f16x2 registers: `dst01` = (f16(b0), f16(b1)), `dst23` = (f16(b2), f16(b3)).
// On sm_89+: native 2x `cvt.rn.f16x2.e4m3x2`.
// On sm_75/sm_80/sm_86: bit-exact `prmt` + shift + `mul.rn.f16x2` by 256.0 (0x5C005C00).
// Clobbers: %fp8_h0, %fp8_h1, %fp8_u0, %fp8_u1, %fp8_u2.
func emitUnpack4E4M3To2F16x2(b *strings.Builder, targetSM int, dst01, dst23, srcU32 string) {
	if targetSM >= 89 {
		fmt.Fprintf(b, "    mov.b32 {%%fp8_h0, %%fp8_h1}, %s;\n", srcU32)
		fmt.Fprintf(b, "    cvt.rn.f16x2.e4m3x2 %s, %%fp8_h0;\n", dst01)
		fmt.Fprintf(b, "    cvt.rn.f16x2.e4m3x2 %s, %%fp8_h1;\n", dst23)
		return
	}
	// Low pair [b1, b0] -> dst01 (mul.rn.f16x2 requires .b32 register operand for 256.0 = 0x5C005C00!)
	fmt.Fprintf(b, "    prmt.b32 %%fp8_u0, %s, 0, 0x4140;\n", srcU32)
	fmt.Fprintf(b, "    and.b32 %%fp8_u1, %%fp8_u0, 0x00800080; shl.b32 %%fp8_u1, %%fp8_u1, 8;\n")
	fmt.Fprintf(b, "    and.b32 %%fp8_u2, %%fp8_u0, 0x007F007F; shl.b32 %%fp8_u2, %%fp8_u2, 7;\n")
	fmt.Fprintf(b, "    or.b32 %s, %%fp8_u1, %%fp8_u2;\n", dst01)
	fmt.Fprintf(b, "    mov.b32 %%hp23, 0x5C005C00;\n")
	fmt.Fprintf(b, "    mul.rn.f16x2 %s, %s, %%hp23;\n", dst01, dst01)
	// High pair [b3, b2] -> dst23
	fmt.Fprintf(b, "    prmt.b32 %%fp8_u0, %s, 0, 0x4342;\n", srcU32)
	fmt.Fprintf(b, "    and.b32 %%fp8_u1, %%fp8_u0, 0x00800080; shl.b32 %%fp8_u1, %%fp8_u1, 8;\n")
	fmt.Fprintf(b, "    and.b32 %%fp8_u2, %%fp8_u0, 0x007F007F; shl.b32 %%fp8_u2, %%fp8_u2, 7;\n")
	fmt.Fprintf(b, "    or.b32 %s, %%fp8_u1, %%fp8_u2;\n", dst23)
	fmt.Fprintf(b, "    mul.rn.f16x2 %s, %s, %%hp23;\n", dst23, dst23)
}

// fused_qknorm_rope_kvstore_fp8: Single-seq / Prefill B-token QK-Norm + RoPE + FP8 E4M3 KV-Store!
// Grid: (ceil((nHeads+nKV)/4), B, 1), Block: (32, 4, 1)
func emitFusedQKNormRoPEKVFP8(b *strings.Builder, targetSM int) {
	b.WriteString(`
.visible .entry fused_qknorm_rope_kvstore_fp8(
    .param .u64 p_dQ,
    .param .u64 p_dK,
    .param .u64 p_dV,
    .param .u64 p_qNorm,
    .param .u64 p_kNorm,
    .param .u64 p_ropeCos,
    .param .u64 p_ropeSin,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_kScale,
    .param .u64 p_vScale,
    .param .u64 p_dCtrl,
    .param .u32 p_startPos,
    .param .u32 p_useCtrl,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_rotDim,
    .param .u32 p_maxSeq,
    .param .u32 p_neox,
    .param .f32 p_eps
) {
    // 4 warps x 128 f32 = 2,048B SMEM for K/Q + 2,048B for V = 4,096B (zero CTA barriers!)
    .shared .align 16 .f32 s_buf[512];
    .shared .align 16 .f32 s_vbuf[512];
    .reg .pred %p<4>, %pIsK;
    .reg .b16 %fp8_h0, %fp8_h1, %pk0, %pk1, %pv0, %pv1;
    .reg .b32 %kWord, %vWord;
    .reg .u32 %lane, %wid, %hIdx, %bIdx, %nHeads, %nKV, %totH, %hd, %rotDim, %maxSeq, %neox, %startPos, %useCtrl;
    .reg .u32 %pos, %slot, %halfR, %qDim, %kvDim, %kvh, %i, %rIdx, %u0, %u1, %fp8_u0, %fp8_u1, %fp8_u2;
    .reg .u64 %pdQ, %pdK, %pdV, %pNorm, %pCos, %pSin, %pkc, %pvc, %pks, %pvs, %pCtrl;
    .reg .u64 %sBase, %svBase, %pVec, %pVVec, %cosP, %sinP, %off, %addr;
    .reg .f32 %eps, %ss, %invRms, %v, %wv, %v0, %v1, %v2, %v3, %cVal, %sVal, %e, %tmp;
    .reg .f32 %mxK, %mxV, %scK, %scV, %invK, %invV, %fp8_f0, %fp8_f1;

    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pdK, [p_dK]; ld.param.u64 %pdV, [p_dV];
    ld.param.u64 %pCos, [p_ropeCos]; ld.param.u64 %pSin, [p_ropeSin];
    ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u64 %pks, [p_kScale]; ld.param.u64 %pvs, [p_vScale];
    ld.param.u64 %pCtrl, [p_dCtrl];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %useCtrl, [p_useCtrl];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rotDim, [p_rotDim];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %neox, [p_neox];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %hIdx, %u0, 2; add.u32 %hIdx, %hIdx, %wid;
    add.u32 %totH, %nHeads, %nKV;
    setp.ge.u32 %p0, %hIdx, %totH; @%p0 bra FP8QKR_EXIT;

    mov.u32 %bIdx, %ctaid.y;
    setp.ne.u32 %p0, %useCtrl, 0;
    @%p0 ld.global.u32 %startPos, [%pCtrl + 4];
    add.u32 %pos, %startPos, %bIdx;
    rem.u32 %slot, %pos, %maxSeq;

    shr.u32 %halfR, %rotDim, 1;
    mul.wide.u32 %off, %pos, %halfR; shl.b64 %off, %off, 2;
    add.u64 %cosP, %pCos, %off; add.u64 %sinP, %pSin, %off;

    mov.u64 %sBase, s_buf; mul.wide.u32 %off, %wid, 512; add.u64 %sBase, %sBase, %off;
    mov.u64 %svBase, s_vbuf; add.u64 %svBase, %svBase, %off;
    setp.ge.u32 %pIsK, %hIdx, %nHeads;
    mul.lo.u32 %qDim, %nHeads, %hd;
    mul.lo.u32 %kvDim, %nKV, %hd;

    @%pIsK bra FP8QKR_IS_K;
    ld.param.u64 %pNorm, [p_qNorm];
    mad.lo.u32 %u0, %bIdx, %qDim, 0; mad.lo.u32 %u0, %hIdx, %hd, %u0;
    mul.wide.u32 %off, %u0, 4; add.u64 %pVec, %pdQ, %off;
    bra FP8QKR_LOAD;

FP8QKR_IS_K:
    ld.param.u64 %pNorm, [p_kNorm];
    sub.u32 %kvh, %hIdx, %nHeads;
    mad.lo.u32 %u0, %bIdx, %kvDim, 0; mad.lo.u32 %u0, %kvh, %hd, %u0;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %pVec, %pdK, %off; add.u64 %pVVec, %pdV, %off;

FP8QKR_LOAD:
    setp.eq.u64 %p1, %pNorm, 0; @%p1 bra FP8QKR_CPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
FP8QKR_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FP8QKR_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pVec, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra FP8QKR_SS;
FP8QKR_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
FP8QKR_NW:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FP8QKR_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pNorm, %off; ld.global.nc.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FP8QKR_NW;

FP8QKR_CPY:
    mov.u32 %i, %lane;
FP8QKR_CPYL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FP8QKR_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pVec, %off;  ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FP8QKR_CPYL;

FP8QKR_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
FP8QKR_RL:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra FP8QKR_STORE;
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
    add.u32 %rIdx, %rIdx, 32; bra FP8QKR_RL;

FP8QKR_STORE:
    bar.warp.sync 0xffffffff;
    @%pIsK bra FP8QKR_STK;
    mov.u32 %i, %lane;
FP8QKR_STQL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FP8QKR_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pVec, %off;  st.global.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra FP8QKR_STQL;

FP8QKR_STK:
    // Load V into s_vbuf & compute per-head maxAbs for K and V
    mov.f32 %mxK, 0f00000000; mov.f32 %mxV, 0f00000000;
    mov.u32 %i, %lane;
FP8QKR_MX:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FP8QKR_MXD;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v0, [%addr];
    add.u64 %addr, %pVec, %off;  st.global.f32 [%addr], %v0;
    add.u64 %addr, %pVVec, %off; ld.global.f32 %v1, [%addr];
    add.u64 %addr, %svBase, %off; st.shared.f32 [%addr], %v1;
    abs.f32 %v0, %v0; max.f32 %mxK, %mxK, %v0;
    abs.f32 %v1, %v1; max.f32 %mxV, %mxV, %v1;
    add.u32 %i, %i, 32; bra FP8QKR_MX;
FP8QKR_MXD:
`)
	warpReduceMaxF32(b, "%mxK", "%tmp")
	warpReduceMaxF32(b, "%mxV", "%tmp")
	b.WriteString(`
    // scale = maxAbs / 448.0 (min 1e-12 to avoid /0), invScale = 1.0 / scale
    max.f32 %mxK, %mxK, 0f2EDBE6FF; // 1e-10
    max.f32 %mxV, %mxV, 0f2EDBE6FF;
    div.rn.f32 %scK, %mxK, 0f43E00000; // / 448.0
    div.rn.f32 %scV, %mxV, 0f43E00000;
    div.rn.f32 %invK, 0f3F800000, %scK;
    div.rn.f32 %invV, 0f3F800000, %scV;

    // Store per-token-head f32 scales at [slot * nKV + kvh]
    mad.lo.u32 %u0, %slot, %nKV, %kvh;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %u0, 4;
    @%p0 add.u64 %addr, %pks, %off; @%p0 st.global.f32 [%addr], %scK;
    @%p0 add.u64 %addr, %pvs, %off; @%p0 st.global.f32 [%addr], %scV;

    // Quantize 4 elems per lane -> 32-bit coalesced store!
    bar.warp.sync 0xffffffff;
    mul.wide.u32 %off, %slot, %kvDim;
    mul.wide.u32 %addr, %kvh, %hd;
    add.u64 %off, %off, %addr;
    add.u64 %pkc, %pkc, %off;
    add.u64 %pvc, %pvc, %off;

    shl.b32 %i, %lane, 2;
FP8QKR_ST4:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra FP8QKR_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.f32 %v0, %v0, %invK; mul.f32 %v1, %v1, %invK;
    mul.f32 %v2, %v2, %invK; mul.f32 %v3, %v3, %invK;
`)
	emitPack2F32ToE4M3(b, targetSM, "%pk0", "%v0", "%v1")
	emitPack2F32ToE4M3(b, targetSM, "%pk1", "%v2", "%v3")
	b.WriteString(`    mov.b32 %kWord, {%pk0, %pk1};
    cvt.u64.u32 %off, %i; add.u64 %addr, %pkc, %off; st.global.b32 [%addr], %kWord;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %svBase, %off;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.f32 %v0, %v0, %invV; mul.f32 %v1, %v1, %invV;
    mul.f32 %v2, %v2, %invV; mul.f32 %v3, %v3, %invV;
`)
	emitPack2F32ToE4M3(b, targetSM, "%pv0", "%v0", "%v1")
	emitPack2F32ToE4M3(b, targetSM, "%pv1", "%v2", "%v3")
	b.WriteString(`    mov.b32 %vWord, {%pv0, %pv1};
    cvt.u64.u32 %off, %i; add.u64 %addr, %pvc, %off; st.global.b32 [%addr], %vWord;

    add.u32 %i, %i, 128; bra FP8QKR_ST4;
FP8QKR_EXIT:
    ret;
}
`)
}

// fused_qknorm_rope_kvstore_multiseq_fp8: Multi-Seq + PagedKV + Speculative-Verify FP8 E4M3 KV Store!
// Grid: (ceil((nHeads+nKV)/4), B, 1), Block: (32, 4, 1)
func emitFusedQKNormRoPEKVMultiSeqFP8(b *strings.Builder, targetSM int) {
	b.WriteString(`
.visible .entry fused_qknorm_rope_kvstore_multiseq_fp8(
    .param .u64 p_dQ,
    .param .u64 p_dK,
    .param .u64 p_dV,
    .param .u64 p_qNorm,
    .param .u64 p_kNorm,
    .param .u64 p_ropeCos,
    .param .u64 p_ropeSin,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_kScale,
    .param .u64 p_vScale,
    .param .u64 p_dCtrl,
    .param .u64 p_blockTable,
    .param .u64 p_posArr,
    .param .u64 p_slotArr,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_rotDim,
    .param .u32 p_seqCap,
    .param .u32 p_maxBlks,
    .param .u32 p_groupK,
    .param .u32 p_neox,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 s_buf[512];
    .shared .align 16 .f32 s_vbuf[512];
    .reg .pred %p<4>, %pIsK, %pVec4;
    .reg .b16 %fp8_h0, %fp8_h1, %pk0, %pk1, %pv0, %pv1;
    .reg .b32 %kWord, %vWord;
    .reg .u32 %lane, %wid, %hIdx, %bIdx, %streamIdx, %groupK, %nHeads, %nKV, %totH, %hd, %hd4, %rotDim, %seqCap, %maxBlks, %neox;
    .reg .u32 %pos, %kvPos, %slot, %blkIdx, %physBlk, %halfR, %qDim, %kvDim, %kvh, %i, %rIdx, %u0, %u1, %fp8_u0, %fp8_u1, %fp8_u2;
    .reg .u64 %pdQ, %pdK, %pdV, %pNorm, %pCos, %pSin, %pkc, %pvc, %pks, %pvs, %pCtrl, %pBlkTab, %pPosArr, %pSlotArr;
    .reg .u64 %sBase, %svBase, %pVec, %pVVec, %cosP, %sinP, %off, %addr;
    .reg .f32 %eps, %ss, %invRms, %v, %wv, %v0, %v1, %v2, %v3, %w0, %w1, %w2, %w3, %cVal, %sVal, %e, %tmp;
    .reg .f32 %mxK, %mxV, %scK, %scV, %invK, %invV, %fp8_f0, %fp8_f1;

    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pdK, [p_dK]; ld.param.u64 %pdV, [p_dV];
    ld.param.u64 %pCos, [p_ropeCos]; ld.param.u64 %pSin, [p_ropeSin];
    ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u64 %pks, [p_kScale]; ld.param.u64 %pvs, [p_vScale];
    ld.param.u64 %pCtrl, [p_dCtrl]; ld.param.u64 %pBlkTab, [p_blockTable]; ld.param.u64 %pPosArr, [p_posArr]; ld.param.u64 %pSlotArr, [p_slotArr];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %rotDim, [p_rotDim];
    ld.param.u32 %seqCap, [p_seqCap]; ld.param.u32 %maxBlks, [p_maxBlks]; ld.param.u32 %groupK, [p_groupK]; ld.param.u32 %neox, [p_neox];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %u0, %ctaid.x; shl.b32 %hIdx, %u0, 2; add.u32 %hIdx, %hIdx, %wid;
    add.u32 %totH, %nHeads, %nKV;
    setp.ge.u32 %p0, %hIdx, %totH; @%p0 bra MSFP8_EXIT;

    and.b32 %u0, %hd, 3; setp.eq.u32 %pVec4, %u0, 0;
    shr.u32 %hd4, %hd, 2;

    mov.u32 %bIdx, %ctaid.y;
    mov.u32 %streamIdx, %bIdx;
    setp.gt.u32 %p0, %groupK, 1;
    @%p0 div.u32 %streamIdx, %bIdx, %groupK;
    setp.ne.u64 %p0, %pPosArr, 0;
    @!%p0 ld.global.u32 %pos, [%pCtrl + 4];
    @%p0 mul.wide.u32 %off, %bIdx, 4; @%p0 add.u64 %addr, %pPosArr, %off; @%p0 ld.global.u32 %pos, [%addr];

    mov.u32 %kvPos, %pos;
    setp.ne.u64 %p0, %pSlotArr, 0;
    @%p0 mul.wide.u32 %off, %bIdx, 4; @%p0 add.u64 %addr, %pSlotArr, %off; @%p0 ld.global.u32 %kvPos, [%addr];

    setp.ne.u64 %p0, %pBlkTab, 0;
    @%p0 bra MSFP8_PAGED;
    rem.u32 %u0, %kvPos, %seqCap;
    mad.lo.u32 %slot, %streamIdx, %seqCap, %u0;
    bra MSFP8_SLOT_OK;
MSFP8_PAGED:
    shr.u32 %blkIdx, %kvPos, 4;
    mad.lo.u32 %u0, %streamIdx, %maxBlks, %blkIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pBlkTab, %off;
    ld.global.nc.u32 %physBlk, [%addr];
    shl.b32 %u0, %physBlk, 4; and.b32 %u1, %kvPos, 15; or.b32 %slot, %u0, %u1;
MSFP8_SLOT_OK:

    shr.u32 %halfR, %rotDim, 1;
    mul.wide.u32 %off, %pos, %halfR; shl.b64 %off, %off, 2;
    add.u64 %cosP, %pCos, %off; add.u64 %sinP, %pSin, %off;

    mov.u64 %sBase, s_buf; mul.wide.u32 %off, %wid, 512; add.u64 %sBase, %sBase, %off;
    mov.u64 %svBase, s_vbuf; add.u64 %svBase, %svBase, %off;
    setp.ge.u32 %pIsK, %hIdx, %nHeads;
    mul.lo.u32 %qDim, %nHeads, %hd;
    mul.lo.u32 %kvDim, %nKV, %hd;

    @%pIsK bra MSFP8_IS_K;
    ld.param.u64 %pNorm, [p_qNorm];
    mad.lo.u32 %u0, %bIdx, %qDim, 0; mad.lo.u32 %u0, %hIdx, %hd, %u0;
    mul.wide.u32 %off, %u0, 4; add.u64 %pVec, %pdQ, %off;
    bra MSFP8_LOAD;

MSFP8_IS_K:
    ld.param.u64 %pNorm, [p_kNorm];
    sub.u32 %kvh, %hIdx, %nHeads;
    mad.lo.u32 %u0, %bIdx, %kvDim, 0; mad.lo.u32 %u0, %kvh, %hd, %u0;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %pVec, %pdK, %off; add.u64 %pVVec, %pdV, %off;

MSFP8_LOAD:
    setp.eq.u64 %p1, %pNorm, 0; @%p1 bra MSFP8_CPY;
    mov.f32 %ss, 0f00000000; mov.u32 %i, %lane;
    @!%pVec4 bra MSFP8_SS;
MSFP8_SSV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSFP8_SSD;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %pVec, %off; ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    fma.rn.f32 %ss, %v0, %v0, %ss; fma.rn.f32 %ss, %v1, %v1, %ss;
    fma.rn.f32 %ss, %v2, %v2, %ss; fma.rn.f32 %ss, %v3, %v3, %ss;
    add.u32 %i, %i, 32; bra MSFP8_SSV;
MSFP8_SS:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSFP8_SSD;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pVec, %off; ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    fma.rn.f32 %ss, %v, %v, %ss;
    add.u32 %i, %i, 32; bra MSFP8_SS;
MSFP8_SSD:
`)
	warpReduceSumF32(b, "%ss", "%tmp")
	b.WriteString(`
    cvt.rn.f32.u32 %tmp, %hd; div.rn.f32 %ss, %ss, %tmp; add.f32 %ss, %ss, %eps; rsqrt.approx.f32 %invRms, %ss;
    mov.u32 %i, %lane;
    @!%pVec4 bra MSFP8_NW;
MSFP8_NWV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSFP8_ROPE;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sBase, %off; ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pNorm, %off; ld.global.nc.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    mul.f32 %v0, %v0, %invRms; mul.f32 %v0, %v0, %w0;
    mul.f32 %v1, %v1, %invRms; mul.f32 %v1, %v1, %w1;
    mul.f32 %v2, %v2, %invRms; mul.f32 %v2, %v2, %w2;
    mul.f32 %v3, %v3, %invRms; mul.f32 %v3, %v3, %w3;
    add.u64 %addr, %sBase, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %i, %i, 32; bra MSFP8_NWV;
MSFP8_NW:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSFP8_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pNorm, %off; ld.global.nc.f32 %wv, [%addr];
    mul.f32 %v, %v, %invRms; mul.f32 %v, %v, %wv;
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MSFP8_NW;

MSFP8_CPY:
    mov.u32 %i, %lane;
    @!%pVec4 bra MSFP8_CPYL;
MSFP8_CPYV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSFP8_ROPE;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %pVec, %off;  ld.global.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %i, %i, 32; bra MSFP8_CPYV;
MSFP8_CPYL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSFP8_ROPE;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pVec, %off;  ld.global.f32 %v, [%addr];
    add.u64 %addr, %sBase, %off; st.shared.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MSFP8_CPYL;

MSFP8_ROPE:
    bar.warp.sync 0xffffffff;
    mov.u32 %rIdx, %lane;
MSFP8_RL:
    setp.ge.u32 %p0, %rIdx, %halfR; @%p0 bra MSFP8_STORE;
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
    add.u32 %rIdx, %rIdx, 32; bra MSFP8_RL;

MSFP8_STORE:
    bar.warp.sync 0xffffffff;
    @%pIsK bra MSFP8_STK;
    mov.u32 %i, %lane;
    @!%pVec4 bra MSFP8_STQL;
MSFP8_STQV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSFP8_EXIT;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sBase, %off; ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    add.u64 %addr, %pVec, %off;  st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    add.u32 %i, %i, 32; bra MSFP8_STQV;
MSFP8_STQL:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSFP8_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v, [%addr];
    add.u64 %addr, %pVec, %off;  st.global.f32 [%addr], %v;
    add.u32 %i, %i, 32; bra MSFP8_STQL;

MSFP8_STK:
    mov.f32 %mxK, 0f00000000; mov.f32 %mxV, 0f00000000;
    mov.u32 %i, %lane;
    @!%pVec4 bra MSFP8_MX;
MSFP8_MXV:
    setp.ge.u32 %p0, %i, %hd4; @%p0 bra MSFP8_MXD;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %sBase, %off; ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    abs.f32 %v0, %v0; abs.f32 %v1, %v1; abs.f32 %v2, %v2; abs.f32 %v3, %v3;
    max.f32 %v0, %v0, %v1; max.f32 %v2, %v2, %v3; max.f32 %v0, %v0, %v2; max.f32 %mxK, %mxK, %v0;
    add.u64 %addr, %pVVec, %off; ld.global.v4.f32 {%w0, %w1, %w2, %w3}, [%addr];
    add.u64 %addr, %svBase, %off; st.shared.v4.f32 [%addr], {%w0, %w1, %w2, %w3};
    abs.f32 %w0, %w0; abs.f32 %w1, %w1; abs.f32 %w2, %w2; abs.f32 %w3, %w3;
    max.f32 %w0, %w0, %w1; max.f32 %w2, %w2, %w3; max.f32 %w0, %w0, %w2; max.f32 %mxV, %mxV, %w0;
    add.u32 %i, %i, 32; bra MSFP8_MXV;
MSFP8_MX:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSFP8_MXD;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off; ld.shared.f32 %v0, [%addr];
    add.u64 %addr, %pVVec, %off; ld.global.f32 %v1, [%addr];
    add.u64 %addr, %svBase, %off; st.shared.f32 [%addr], %v1;
    abs.f32 %v0, %v0; max.f32 %mxK, %mxK, %v0;
    abs.f32 %v1, %v1; max.f32 %mxV, %mxV, %v1;
    add.u32 %i, %i, 32; bra MSFP8_MX;
MSFP8_MXD:
`)
	warpReduceMaxF32(b, "%mxK", "%tmp")
	warpReduceMaxF32(b, "%mxV", "%tmp")
	b.WriteString(`
    max.f32 %mxK, %mxK, 0f2EDBE6FF;
    max.f32 %mxV, %mxV, 0f2EDBE6FF;
    div.rn.f32 %scK, %mxK, 0f43E00000;
    div.rn.f32 %scV, %mxV, 0f43E00000;
    div.rn.f32 %invK, 0f3F800000, %scK;
    div.rn.f32 %invV, 0f3F800000, %scV;

    mad.lo.u32 %u0, %slot, %nKV, %kvh;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %u0, 4;
    @%p0 add.u64 %addr, %pks, %off; @%p0 st.global.f32 [%addr], %scK;
    @%p0 add.u64 %addr, %pvs, %off; @%p0 st.global.f32 [%addr], %scV;

    bar.warp.sync 0xffffffff;
    mul.wide.u32 %off, %slot, %kvDim;
    mul.wide.u32 %addr, %kvh, %hd;
    add.u64 %off, %off, %addr;
    add.u64 %pkc, %pkc, %off;
    add.u64 %pvc, %pvc, %off;

    shl.b32 %i, %lane, 2;
MSFP8_ST4:
    setp.ge.u32 %p0, %i, %hd; @%p0 bra MSFP8_EXIT;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %sBase, %off;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.f32 %v0, %v0, %invK; mul.f32 %v1, %v1, %invK;
    mul.f32 %v2, %v2, %invK; mul.f32 %v3, %v3, %invK;
`)
	emitPack2F32ToE4M3(b, targetSM, "%pk0", "%v0", "%v1")
	emitPack2F32ToE4M3(b, targetSM, "%pk1", "%v2", "%v3")
	b.WriteString(`    mov.b32 %kWord, {%pk0, %pk1};
    cvt.u64.u32 %off, %i; add.u64 %addr, %pkc, %off; st.global.b32 [%addr], %kWord;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %svBase, %off;
    ld.shared.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    mul.f32 %v0, %v0, %invV; mul.f32 %v1, %v1, %invV;
    mul.f32 %v2, %v2, %invV; mul.f32 %v3, %v3, %invV;
`)
	emitPack2F32ToE4M3(b, targetSM, "%pv0", "%v0", "%v1")
	emitPack2F32ToE4M3(b, targetSM, "%pv1", "%v2", "%v3")
	b.WriteString(`    mov.b32 %vWord, {%pv0, %pv1};
    cvt.u64.u32 %off, %i; add.u64 %addr, %pvc, %off; st.global.b32 [%addr], %vWord;

    add.u32 %i, %i, 128; bra MSFP8_ST4;
MSFP8_EXIT:
    ret;
}
`)
}

// attn_prefill_fp8: Causal FlashAttention Prefill reading FP8 E4M3FN KV cache!
// Grid: (nHeads, B, 1), Block: (32, 4, 1) — 4 warps cooperate over KV tokens with 1-barrier merge!
func emitAttnPrefillFP8(b *strings.Builder, targetSM int) {
	kvLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry attn_prefill_fp8(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_ks,
    .param .u64 p_vs,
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
    // 4 warps x 132 f32 (m, l, pad, pad, o[128]) = 2,112B SMEM (16B-aligned stride 528B for v4.f32!)
    .shared .align 16 .f32 s_red[528];
    .reg .pred %p<5>, %pD, %pCap;
    .reg .b16 %fp8_h0, %fp8_h1, %h0, %h1;
    .reg .b32 %hq01, %hq23, %hk01, %hk23, %hp01, %hp23, %kw, %vw;
    .reg .u32 %lane, %wid, %qh, %bIdx, %startPos, %nQ, %nKV, %hd, %maxSeq, %win, %gqa, %kvh;
    .reg .u32 %kvEnd, %kvStart, %t, %slot, %dIdx, %u0, %wIdx, %fp8_u0, %fp8_u1, %fp8_u2;
    .reg .u64 %pq, %pkc, %pvc, %pks, %pvs, %pout, %kvRowStride, %hOff, %off, %addr, %sBase, %sAddr;
    .reg .f32 %scale, %softcap, %kSc, %vSc, %dot, %m, %l, %mNew, %eO, %eN, %tmp;
    .reg .f32 %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %v0, %v1, %mO, %lO, %invL;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
    ld.param.u64 %pks, [p_ks]; ld.param.u64 %pvs, [p_vs]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win];
    ld.param.f32 %scale, [p_scale]; ld.param.f32 %softcap, [p_softcap];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %qh, %ctaid.x; mov.u32 %bIdx, %ctaid.y;
    div.u32 %gqa, %nQ, %nKV; div.u32 %kvh, %qh, %gqa;

    add.u32 %kvEnd, %startPos, %bIdx; add.u32 %kvEnd, %kvEnd, 1;
    mov.u32 %kvStart, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p1, %kvEnd, %win, %p0;
    @%p1 sub.u32 %kvStart, %kvEnd, %win;
    setp.gt.f32 %pCap, %softcap, 0f00000000;

    // Load Q[bIdx, qh, dIdx..dIdx+3] into registers as f16x2
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %pD, %dIdx, %hd;
    mul.lo.u32 %u0, %nQ, %hd;
    mad.lo.u32 %u0, %bIdx, %u0, 0;
    mad.lo.u32 %u0, %qh, %hd, %u0;
    add.u32 %u0, %u0, %dIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pq, %off;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%pD ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    cvt.rn.f16.f32 %h0, %q0; cvt.rn.f16.f32 %h1, %q1; mov.b32 %hq01, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %q2; cvt.rn.f16.f32 %h1, %q3; mov.b32 %hq23, {%h0, %h1};

    mul.wide.u32 %kvRowStride, %nKV, %hd;
    mul.wide.u32 %hOff, %kvh, %hd;
    cvt.u64.u32 %off, %dIdx; add.u64 %hOff, %hOff, %off;

    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;

    add.u32 %t, %kvStart, %wid;
APFP8_LOOP:
    setp.ge.u32 %p0, %t, %kvEnd; @%p0 bra APFP8_DONE;
    rem.u32 %slot, %t, %maxSeq;
    mad.lo.u32 %u0, %slot, %nKV, %kvh;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pks, %off; ld.global.nc.f32 %kSc, [%addr];
    add.u64 %addr, %pvs, %off; ld.global.nc.f32 %vSc, [%addr];

    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    mov.b32 %kw, 0; mov.b32 %vw, 0;
    @%pD add.u64 %addr, %pkc, %off; @%pD ` + kvLd + `.b32 %kw, [%addr];
    @%pD add.u64 %addr, %pvc, %off; @%pD ` + kvLd + `.b32 %vw, [%addr];
`)
	emitUnpack4E4M3To2F16x2(b, targetSM, "%hk01", "%hk23", "%kw")
	b.WriteString(`
    mul.rn.f16x2 %hp01, %hq01, %hk01;
    fma.rn.f16x2 %hp01, %hq23, %hk23, %hp01;
    mov.b32 {%h0, %h1}, %hp01;
    cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1;
    add.f32 %dot, %v0, %v1;
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    mul.f32 %dot, %dot, %scale;
    mul.f32 %dot, %dot, %kSc;
    @!%pCap bra APFP8_NOCAP;
    div.rn.f32 %tmp, %dot, %softcap;
    mul.f32 %tmp, %tmp, 0f4038AA3B; // 2*log2(e)
    ex2.approx.f32 %v0, %tmp;
    sub.f32 %v1, %v0, 0f3F800000; add.f32 %v0, %v0, 0f3F800000; div.rn.f32 %v1, %v1, %v0;
    mul.f32 %dot, %v1, %softcap;
APFP8_NOCAP:
    max.f32 %mNew, %m, %dot;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eO, %tmp;
    sub.f32 %tmp, %dot, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eN, %tmp;
    fma.rn.f32 %l, %l, %eO, %eN;
    mov.f32 %m, %mNew;
    mul.f32 %eN, %eN, %vSc;
`)
	emitUnpack4E4M3To2F16x2(b, targetSM, "%hk01", "%hk23", "%vw")
	b.WriteString(`
    mov.b32 {%h0, %h1}, %hk01; cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1;
    mul.f32 %o0, %o0, %eO; fma.rn.f32 %o0, %eN, %v0, %o0;
    mul.f32 %o1, %o1, %eO; fma.rn.f32 %o1, %eN, %v1, %o1;
    mov.b32 {%h0, %h1}, %hk23; cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1;
    mul.f32 %o2, %o2, %eO; fma.rn.f32 %o2, %eN, %v0, %o2;
    mul.f32 %o3, %o3, %eO; fma.rn.f32 %o3, %eN, %v1, %o3;

    add.u32 %t, %t, 4; bra APFP8_LOOP;

APFP8_DONE:
    mov.u64 %sBase, s_red;
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sBase, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sAddr], %m;
    @%p0 st.shared.f32 [%sAddr + 4], %l;
    @%pD mul.wide.u32 %off, %dIdx, 4;
    @%pD add.u64 %addr, %sAddr, %off;
    @%pD st.shared.v4.f32 [%addr + 16], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra APFP8_EXIT;
    mov.u32 %wIdx, 1;
APFP8_MRG:
    setp.ge.u32 %p0, %wIdx, 4; @%p0 bra APFP8_ST;
    mul.wide.u32 %off, %wIdx, 528; add.u64 %sAddr, %sBase, %off;
    ld.shared.f32 %mO, [%sAddr]; ld.shared.f32 %lO, [%sAddr + 4];
    setp.eq.f32 %p1, %lO, 0f00000000; @%p1 bra APFP8_MNXT;
    max.f32 %mNew, %m, %mO;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eO, %tmp;
    sub.f32 %tmp, %mO, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eN, %tmp;
    mul.f32 %l, %l, %eO; fma.rn.f32 %l, %lO, %eN, %l; mov.f32 %m, %mNew;
    @%pD mul.wide.u32 %off, %dIdx, 4; @%pD add.u64 %addr, %sAddr, %off;
    @%pD ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%addr + 16];
    mul.f32 %o0, %o0, %eO; fma.rn.f32 %o0, %eN, %q0, %o0;
    mul.f32 %o1, %o1, %eO; fma.rn.f32 %o1, %eN, %q1, %o1;
    mul.f32 %o2, %o2, %eO; fma.rn.f32 %o2, %eN, %q2, %o2;
    mul.f32 %o3, %o3, %eO; fma.rn.f32 %o3, %eN, %q3, %o3;
APFP8_MNXT:
    add.u32 %wIdx, %wIdx, 1; bra APFP8_MRG;

APFP8_ST:
    div.rn.f32 %invL, 0f3F800000, %l;
    mul.f32 %o0, %o0, %invL; mul.f32 %o1, %o1, %invL;
    mul.f32 %o2, %o2, %invL; mul.f32 %o3, %o3, %invL;
    mul.lo.u32 %u0, %nQ, %hd;
    mad.lo.u32 %u0, %bIdx, %u0, 0;
    mad.lo.u32 %u0, %qh, %hd, %u0;
    add.u32 %u0, %u0, %dIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pout, %off;
    @%pD st.global.v4.f32 [%addr], {%o0, %o1, %o2, %o3};
APFP8_EXIT:
    ret;
}
`)
}

// attn_decode_fp8_splitk: Single-seq Split-K FlashDecoding reading FP8 E4M3FN KV cache!
// Outputs partial states to dAttnPart (identical layout to attn_decode_f16_splitk -> reuses attn_splitk_reduce!).
// Grid: (nHeads, numSplits, 1), Block: (32, 4, 1)
func emitAttnDecodeFP8SplitK(b *strings.Builder, targetSM int) {
	kvLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry attn_decode_fp8_splitk(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_ks,
    .param .u64 p_vs,
    .param .u64 p_part,
    .param .u64 p_dCtrl,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxSeq,
    .param .u32 p_win,
    .param .u32 p_numSplits,
    .param .f32 p_scale,
    .param .f32 p_softcap
) {
    .shared .align 16 .f32 s_red[528];
    .reg .pred %p<5>, %pD, %pCap, %pGT;
    .reg .b16 %fp8_h0, %fp8_h1, %h0, %h1;
    .reg .b32 %hq01, %hq23, %hk01, %hk23, %hp01, %hp23, %kw, %vw;
    .reg .u32 %lane, %wid, %qh, %splitIdx, %nQ, %nKV, %hd, %maxSeq, %win, %numSplits, %gqa, %kvh;
    .reg .u32 %seqLen, %kvStart, %kvEnd, %tot, %perS, %tStart, %tEnd, %t, %slot, %dIdx, %u0, %wIdx, %fp8_u0, %fp8_u1, %fp8_u2;
    .reg .u64 %pq, %pkc, %pvc, %pks, %pvs, %pPart, %pCtrl, %kvRowStride, %hOff, %off, %addr, %sBase, %sAddr;
    .reg .f32 %scale, %scaleL2, %softcap, %kSc, %vSc, %dot, %m, %l, %mNew, %eO, %eN, %tmp;
    .reg .f32 %q0, %q1, %q2, %q3, %o0, %o1, %o2, %o3, %v0, %v1, %mO, %lO;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
    ld.param.u64 %pks, [p_ks]; ld.param.u64 %pvs, [p_vs]; ld.param.u64 %pPart, [p_part];
    ld.param.u64 %pCtrl, [p_dCtrl];
    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win];
    ld.param.u32 %numSplits, [p_numSplits];
    ld.param.f32 %scale, [p_scale]; ld.param.f32 %softcap, [p_softcap];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %qh, %ctaid.x; mov.u32 %splitIdx, %ctaid.y;
    div.u32 %gqa, %nQ, %nKV; div.u32 %kvh, %qh, %gqa;

    ld.global.u32 %seqLen, [%pCtrl + 8];
    mov.u32 %kvEnd, %seqLen; mov.u32 %kvStart, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p1, %kvEnd, %win, %p0;
    @%p1 sub.u32 %kvStart, %kvEnd, %win;
    sub.u32 %tot, %kvEnd, %kvStart;
    add.u32 %u0, %tot, %numSplits; sub.u32 %u0, %u0, 1; div.u32 %perS, %u0, %numSplits;
    mad.lo.u32 %tStart, %splitIdx, %perS, %kvStart;
    add.u32 %tEnd, %tStart, %perS; min.u32 %tEnd, %tEnd, %kvEnd;
    setp.gt.f32 %pCap, %softcap, 0f00000000;

    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %pD, %dIdx, %hd;
    mad.lo.u32 %u0, %qh, %hd, %dIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pq, %off;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    @%pD ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    cvt.rn.f16.f32 %h0, %q0; cvt.rn.f16.f32 %h1, %q1; mov.b32 %hq01, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %q2; cvt.rn.f16.f32 %h1, %q3; mov.b32 %hq23, {%h0, %h1};

    mul.wide.u32 %kvRowStride, %nKV, %hd;
    mul.wide.u32 %hOff, %kvh, %hd;
    cvt.u64.u32 %off, %dIdx; add.u64 %hOff, %hOff, %off;

    mov.f32 %m, 0fFF7FFFFF; mov.f32 %l, 0f00000000;
    mov.f32 %o0, 0f00000000; mov.f32 %o1, 0f00000000; mov.f32 %o2, 0f00000000; mov.f32 %o3, 0f00000000;

    mul.f32 %scaleL2, %scale, 0f3FB8AA3B; // scale * log2(e) for 1-ex2 online softmax!
    add.u32 %t, %tStart, %wid;
ADFP8_LOOP:
    setp.ge.u32 %p0, %t, %tEnd; @%p0 bra ADFP8_DONE;
    rem.u32 %slot, %t, %maxSeq;
    mad.lo.u32 %u0, %slot, %nKV, %kvh;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pks, %off; ld.global.nc.f32 %kSc, [%addr];
    add.u64 %addr, %pvs, %off; ld.global.nc.f32 %vSc, [%addr];

    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    mov.b32 %kw, 0; mov.b32 %vw, 0;
    @%pD add.u64 %addr, %pkc, %off; @%pD ` + kvLd + `.b32 %kw, [%addr];
    @%pD add.u64 %addr, %pvc, %off; @%pD ` + kvLd + `.b32 %vw, [%addr];
`)
	emitUnpack4E4M3To2F16x2(b, targetSM, "%hk01", "%hk23", "%kw")
	b.WriteString(`
    mul.rn.f16x2 %hp01, %hq01, %hk01;
    fma.rn.f16x2 %hp01, %hq23, %hk23, %hp01;
    mov.b32 {%h0, %h1}, %hp01;
    cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1;
    add.f32 %dot, %v0, %v1;
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`
    @!%pCap mul.f32 %tmp, %scaleL2, %kSc;
    @!%pCap mul.f32 %dot, %dot, %tmp;
    @!%pCap bra ADFP8_NOCAP;
    mul.f32 %dot, %dot, %scale; mul.f32 %dot, %dot, %kSc;
    div.rn.f32 %tmp, %dot, %softcap; mul.f32 %tmp, %tmp, 0f4038AA3B; ex2.approx.f32 %v0, %tmp;
    sub.f32 %v1, %v0, 0f3F800000; add.f32 %v0, %v0, 0f3F800000; div.rn.f32 %v1, %v1, %v0;
    mul.f32 %dot, %v1, %softcap;
    mul.f32 %dot, %dot, 0f3FB8AA3B;
ADFP8_NOCAP:
    setp.gt.f32 %pGT, %dot, %m;
    @%pGT sub.f32 %tmp, %m, %dot;
    @!%pGT sub.f32 %tmp, %dot, %m;
    ex2.approx.f32 %eN, %tmp;
    @%pGT mov.f32 %m, %dot;
    @%pGT fma.rn.f32 %l, %l, %eN, 0f3F800000;
    @!%pGT add.f32 %l, %l, %eN;
`)
	emitUnpack4E4M3To2F16x2(b, targetSM, "%hk01", "%hk23", "%vw")
	b.WriteString(`
    @%pGT bra ADFP8_VGT;
    mul.f32 %eN, %eN, %vSc;
    mov.b32 {%h0, %h1}, %hk01; cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1;
    fma.rn.f32 %o0, %eN, %v0, %o0; fma.rn.f32 %o1, %eN, %v1, %o1;
    mov.b32 {%h0, %h1}, %hk23; cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1;
    fma.rn.f32 %o2, %eN, %v0, %o2; fma.rn.f32 %o3, %eN, %v1, %o3;
    bra ADFP8_VNXT;
ADFP8_VGT:
    mov.b32 {%h0, %h1}, %hk01; cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1;
    mul.f32 %v0, %v0, %vSc; mul.f32 %v1, %v1, %vSc;
    fma.rn.f32 %o0, %o0, %eN, %v0; fma.rn.f32 %o1, %o1, %eN, %v1;
    mov.b32 {%h0, %h1}, %hk23; cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1;
    mul.f32 %v0, %v0, %vSc; mul.f32 %v1, %v1, %vSc;
    fma.rn.f32 %o2, %o2, %eN, %v0; fma.rn.f32 %o3, %o3, %eN, %v1;
ADFP8_VNXT:
    add.u32 %t, %t, 4; bra ADFP8_LOOP;

ADFP8_DONE:
    setp.gt.f32 %p0, %l, 0f00000000;
    @%p0 mul.f32 %m, %m, 0f3F317218;
    mov.u64 %sBase, s_red;
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sBase, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sAddr], %m; @%p0 st.shared.f32 [%sAddr + 4], %l;
    @%pD mul.wide.u32 %off, %dIdx, 4; @%pD add.u64 %addr, %sAddr, %off;
    @%pD st.shared.v4.f32 [%addr + 16], {%o0, %o1, %o2, %o3};
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra ADFP8_EXIT;
    mov.u32 %wIdx, 1;
ADFP8_MRG:
    setp.ge.u32 %p0, %wIdx, 4; @%p0 bra ADFP8_ST;
    mul.wide.u32 %off, %wIdx, 528; add.u64 %sAddr, %sBase, %off;
    ld.shared.f32 %mO, [%sAddr]; ld.shared.f32 %lO, [%sAddr + 4];
    setp.eq.f32 %p1, %lO, 0f00000000; @%p1 bra ADFP8_MNXT;
    max.f32 %mNew, %m, %mO;
    sub.f32 %tmp, %m, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eO, %tmp;
    sub.f32 %tmp, %mO, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eN, %tmp;
    mul.f32 %l, %l, %eO; fma.rn.f32 %l, %lO, %eN, %l; mov.f32 %m, %mNew;
    @%pD mul.wide.u32 %off, %dIdx, 4; @%pD add.u64 %addr, %sAddr, %off;
    @%pD ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%addr + 16];
    mul.f32 %o0, %o0, %eO; fma.rn.f32 %o0, %eN, %q0, %o0;
    mul.f32 %o1, %o1, %eO; fma.rn.f32 %o1, %eN, %q1, %o1;
    mul.f32 %o2, %o2, %eO; fma.rn.f32 %o2, %eN, %q2, %o2;
    mul.f32 %o3, %o3, %eO; fma.rn.f32 %o3, %eN, %q3, %o3;
ADFP8_MNXT:
    add.u32 %wIdx, %wIdx, 1; bra ADFP8_MRG;

ADFP8_ST:
    // Store partial state [m, l, o[0..hd-1]] to dAttnPart[(qh*numSplits + splitIdx) * (hd+2)]
    // (matches attn_splitk_reduce layout: +0=m, +4=l, +8=o[0..hd-1]; 8-byte aligned -> use v2.f32!)
    mad.lo.u32 %u0, %qh, %numSplits, %splitIdx;
    add.u32 %wIdx, %hd, 2;
    mul.wide.u32 %off, %u0, %wIdx; shl.b64 %off, %off, 2;
    add.u64 %pPart, %pPart, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.f32 [%pPart], %m;
    @%p0 st.global.f32 [%pPart + 4], %l;
    @%pD mul.wide.u32 %off, %dIdx, 4; @%pD add.u64 %addr, %pPart, %off;
    @%pD st.global.v2.f32 [%addr + 8], {%o0, %o1};
    @%pD st.global.v2.f32 [%addr + 16], {%o2, %o3};
ADFP8_EXIT:
    ret;
}
`)
}

// attn_decode_fp8_gqa_splitk: 8-Warp .minnctapersm 2 GQA-Grouped (up to 4 Q-heads/CTA) + Split-K FP8 E4M3FN FlashDecoding!
// Reads every 1-byte FP8 K/V token & per-head scale ONCE for up to 4 Q-heads (8x less KV DRAM than non-GQA F16!)
// with 50% occupancy (2 CTAs/SM via 2*SM splits & 64KB SMEM carveout -> 2.5x+ faster at long context!).
// Grid: (nKV * ceil(gqa/4), nSplits, 1), Block: (32, 8, 1) -> 17.9 KB SMEM!
func emitAttnDecodeFP8GQASplitK(b *strings.Builder, targetSM int) {
	kvLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry attn_decode_fp8_gqa_splitk(
    .param .u64 p_q,
    .param .u64 p_kc,
    .param .u64 p_vc,
    .param .u64 p_ks,
    .param .u64 p_vs,
    .param .u64 p_part,
    .param .u64 p_dCtrl,
    .param .u32 p_nQ,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_maxSeq,
    .param .u32 p_win,
    .param .u32 p_numSplits,
    .param .f32 p_scale
)
.maxntid 32, 8, 1
.minnctapersm 2
{
    .shared .align 16 .b32 s_Q[256];
    .shared .align 16 .b8  s_red[16896];
    .reg .pred %p<4>, %pD, %pNoWrap, %pG1, %pG2, %pG3, %pGT0, %pGT1, %pGT2, %pGT3;
    .reg .b16 %fp8_h0, %fp8_h1, %h0, %h1;
    .reg .b32 %hq01, %hq23, %hk01, %hk23, %hp01, %hp23, %kw, %vw;
    .reg .u32 %lane, %wid, %ctaX, %sp, %numSplits, %nQ, %nKV, %hd, %maxSeq, %win, %kvDim;
    .reg .u32 %seqLen, %kvStart, %tot, %perS, %tStart, %tEnd, %gqa, %gTiles, %kvh, %gTile, %qh0, %gCnt, %gIdx, %slot, %dIdx, %t, %i, %u0, %u1;
    .reg .u32 %fp8_u0, %fp8_u1, %fp8_u2;
    .reg .u64 %pq, %pkc, %pvc, %pks, %pvs, %pPart, %pCtrl, %sQBase, %sRedBase, %sAddr, %kvRowStride, %hOff, %off, %addr;
    .reg .f32 %scale, %kSc, %vSc, %q0, %q1, %q2, %q3, %v0, %v1, %tmp;
    .reg .f32 %m0, %m1, %m2, %m3, %l0, %l1, %l2, %l3, %dot0, %dot1, %dot2, %dot3, %mNew;
    .reg .f32 %eO0, %eN0, %eN1, %eN2, %eN3;
    .reg .f32 %o0_0, %o0_1, %o0_2, %o0_3, %o1_0, %o1_1, %o1_2, %o1_3;
    .reg .f32 %o2_0, %o2_1, %o2_2, %o2_3, %o3_0, %o3_1, %o3_2, %o3_3;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc];
    ld.param.u64 %pks, [p_ks]; ld.param.u64 %pvs, [p_vs];
    ld.param.u64 %pPart, [p_part]; ld.param.u64 %pCtrl, [p_dCtrl];
    ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV]; ld.param.u32 %hd, [p_hd];
    ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win]; ld.param.u32 %numSplits, [p_numSplits];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %ctaX, %ctaid.x; mov.u32 %sp, %ctaid.y;

    div.u32 %gqa, %nQ, %nKV;
    add.u32 %u0, %gqa, 3; shr.u32 %gTiles, %u0, 2;
    div.u32 %kvh, %ctaX, %gTiles;
    rem.u32 %gTile, %ctaX, %gTiles;
    shl.b32 %u0, %gTile, 2;
    mad.lo.u32 %qh0, %kvh, %gqa, %u0;
    sub.u32 %u1, %gqa, %u0;
    min.u32 %gCnt, %u1, 4;
    setp.gt.u32 %pG1, %gCnt, 1;
    setp.gt.u32 %pG2, %gCnt, 2;
    setp.gt.u32 %pG3, %gCnt, 3;

    ld.global.u32 %seqLen, [%pCtrl + 8];
    mov.u32 %kvStart, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p0, %seqLen, %win, %p0;
    @%p0 sub.u32 %kvStart, %seqLen, %win;
    sub.u32 %tot, %seqLen, %kvStart;
    add.u32 %u0, %tot, %numSplits; sub.u32 %u0, %u0, 1; div.u32 %perS, %u0, %numSplits;
    mad.lo.u32 %tStart, %sp, %perS, %kvStart;
    add.u32 %tEnd, %tStart, %perS; min.u32 %tEnd, %tEnd, %seqLen;
    setp.le.u32 %pNoWrap, %seqLen, %maxSeq;

    mul.lo.u32 %kvDim, %nKV, %hd;
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %pD, %dIdx, %hd;

    mov.u64 %sQBase, s_Q;
    setp.lt.and.u32 %p0, %wid, %gCnt, %pD;
    @!%p0 bra FP8GQA_QSYNC;
    add.u32 %u1, %qh0, %wid;
    mad.lo.u32 %u0, %u1, %hd, %dIdx;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pq, %off;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    cvt.rn.f16.f32 %h0, %q0; cvt.rn.f16.f32 %h1, %q1; mov.b32 %hq01, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %q2; cvt.rn.f16.f32 %h1, %q3; mov.b32 %hq23, {%h0, %h1};
    mul.wide.u32 %off, %wid, 256; add.u64 %addr, %sQBase, %off;
    mul.wide.u32 %off, %lane, 8; add.u64 %addr, %addr, %off;
    st.shared.v2.b32 [%addr], {%hq01, %hq23};
FP8GQA_QSYNC:
    bar.sync 0;

    mul.wide.u32 %off, %lane, 8; add.u64 %sQBase, %sQBase, %off;
    mul.wide.u32 %kvRowStride, %nKV, %hd;
    mul.wide.u32 %hOff, %kvh, %hd;
    cvt.u64.u32 %off, %dIdx; add.u64 %hOff, %hOff, %off;

    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %m1, 0fFF7FFFFF; mov.f32 %l1, 0f00000000;
    mov.f32 %m2, 0fFF7FFFFF; mov.f32 %l2, 0f00000000;
    mov.f32 %m3, 0fFF7FFFFF; mov.f32 %l3, 0f00000000;
    mov.f32 %o0_0, 0f00000000; mov.f32 %o0_1, 0f00000000; mov.f32 %o0_2, 0f00000000; mov.f32 %o0_3, 0f00000000;
    mov.f32 %o1_0, 0f00000000; mov.f32 %o1_1, 0f00000000; mov.f32 %o1_2, 0f00000000; mov.f32 %o1_3, 0f00000000;
    mov.f32 %o2_0, 0f00000000; mov.f32 %o2_1, 0f00000000; mov.f32 %o2_2, 0f00000000; mov.f32 %o2_3, 0f00000000;
    mov.f32 %o3_0, 0f00000000; mov.f32 %o3_1, 0f00000000; mov.f32 %o3_2, 0f00000000; mov.f32 %o3_3, 0f00000000;

    mul.f32 %scale, %scale, 0f3FB8AA3B;
    add.u32 %t, %tStart, %wid;
FP8GQA_L:
    setp.ge.u32 %p0, %t, %tEnd; @%p0 bra FP8GQA_M;
    mov.u32 %slot, %t;
    @!%pNoWrap rem.u32 %slot, %t, %maxSeq;
    mad.lo.u32 %u0, %slot, %nKV, %kvh;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pks, %off; ld.global.nc.f32 %kSc, [%addr];
    add.u64 %addr, %pvs, %off; ld.global.nc.f32 %vSc, [%addr];

    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    mov.b32 %kw, 0; mov.b32 %vw, 0;
    @%pD add.u64 %addr, %pkc, %off; @%pD ` + kvLd + `.b32 %kw, [%addr];
    @%pD add.u64 %addr, %pvc, %off; @%pD ` + kvLd + `.b32 %vw, [%addr];
`)
	emitUnpack4E4M3To2F16x2(b, targetSM, "%hk01", "%hk23", "%kw")
	b.WriteString(`
    mul.f32 %tmp, %scale, %kSc;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra FP8GQA_VACC;\n", g)
		}
		qOff := g * 256
		fmt.Fprintf(b, `    mov.f32 %%dot%d, 0f00000000;
    @!%%pD bra FP8GQA_R%d;
    ld.shared.v2.b32 {%%hq01, %%hq23}, [%%sQBase + %d];
    mul.rn.f16x2 %%hp01, %%hq01, %%hk01; fma.rn.f16x2 %%hp01, %%hq23, %%hk23, %%hp01;
    mov.b32 {%%h0, %%h1}, %%hp01; cvt.f32.f16 %%v0, %%h0; cvt.f32.f16 %%v1, %%h1; add.f32 %%dot%d, %%v0, %%v1;
FP8GQA_R%d:
`, g, g, qOff, g, g)
		warpReduceSumF32(b, fmt.Sprintf("%%dot%d", g), "%v0")
		fmt.Fprintf(b, `    mul.f32 %%dot%d, %%dot%d, %%tmp;
    setp.gt.f32 %%pGT%d, %%dot%d, %%m%d;
    @%%pGT%d sub.f32 %%v0, %%m%d, %%dot%d;
    @!%%pGT%d sub.f32 %%v0, %%dot%d, %%m%d;
    ex2.approx.f32 %%eN%d, %%v0;
    @%%pGT%d mov.f32 %%m%d, %%dot%d;
    @%%pGT%d fma.rn.f32 %%l%d, %%l%d, %%eN%d, 0f3F800000;
    @!%%pGT%d add.f32 %%l%d, %%l%d, %%eN%d;
`, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString(`FP8GQA_VACC:
    @!%pD bra FP8GQA_N;
`)
	emitUnpack4E4M3To2F16x2(b, targetSM, "%hk01", "%hk23", "%vw")
	b.WriteString(`
    mov.b32 {%h0, %h1}, %hk01; cvt.f32.f16 %q0, %h0; cvt.f32.f16 %q1, %h1;
    mov.b32 {%h0, %h1}, %hk23; cvt.f32.f16 %q2, %h0; cvt.f32.f16 %q3, %h1;
    mul.f32 %q0, %q0, %vSc; mul.f32 %q1, %q1, %vSc;
    mul.f32 %q2, %q2, %vSc; mul.f32 %q3, %q3, %vSc;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra FP8GQA_N;\n", g)
		}
		fmt.Fprintf(b, `    @%%pGT%d bra FP8GQA_VGT%d;
    fma.rn.f32 %%o%d_0, %%eN%d, %%q0, %%o%d_0; fma.rn.f32 %%o%d_1, %%eN%d, %%q1, %%o%d_1;
    fma.rn.f32 %%o%d_2, %%eN%d, %%q2, %%o%d_2; fma.rn.f32 %%o%d_3, %%eN%d, %%q3, %%o%d_3;
    bra FP8GQA_VD%d;
FP8GQA_VGT%d:
    fma.rn.f32 %%o%d_0, %%o%d_0, %%eN%d, %%q0; fma.rn.f32 %%o%d_1, %%o%d_1, %%eN%d, %%q1;
    fma.rn.f32 %%o%d_2, %%o%d_2, %%eN%d, %%q2; fma.rn.f32 %%o%d_3, %%o%d_3, %%eN%d, %%q3;
FP8GQA_VD%d:
`, g, g,
			g, g, g, g, g, g, g, g, g, g, g, g, g,
			g,
			g, g, g, g, g, g, g, g, g, g, g, g, g)
	}
	b.WriteString(`FP8GQA_N:
    add.u32 %t, %t, 8; bra FP8GQA_L;

FP8GQA_M:
    mov.u64 %sRedBase, s_red;
    mul.wide.u32 %off, %wid, 528; add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %lane, 0;
`)
	for g := 0; g < 4; g++ {
		if g > 0 {
			fmt.Fprintf(b, "    @!%%pG%d bra FP8GQA_MSYNC;\n", g)
		}
		gOff := g * 4224
		fmt.Fprintf(b, `    setp.gt.f32 %%p1, %%l%d, 0f00000000;
    @%%p1 mul.f32 %%m%d, %%m%d, 0f3F317218;
    @%%p0 st.shared.f32 [%%sAddr + %d], %%m%d;
    @%%p0 st.shared.f32 [%%sAddr + %d], %%l%d;
    @%%pD mul.wide.u32 %%off, %%dIdx, 4; @%%pD add.u64 %%addr, %%sAddr, %d; @%%pD add.u64 %%addr, %%addr, %%off;
    @%%pD st.shared.v4.f32 [%%addr], {%%o%d_0, %%o%d_1, %%o%d_2, %%o%d_3};
`, g, g, g, gOff, g, gOff+4, g, gOff+16, g, g, g, g)
	}
	b.WriteString(`FP8GQA_MSYNC:
    bar.sync 0;

    setp.ge.u32 %p0, %wid, %gCnt; @%p0 bra FP8GQA_EXIT;
    mul.wide.u32 %off, %wid, 4224; add.u64 %sRedBase, %sRedBase, %off;
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %q0, 0f00000000; mov.f32 %q1, 0f00000000; mov.f32 %q2, 0f00000000; mov.f32 %q3, 0f00000000;
    mov.u32 %i, 0;
FP8GQA_ML:
    setp.ge.u32 %p0, %i, 8; @%p0 bra FP8GQA_MWR;
    mul.wide.u32 %off, %i, 528; add.u64 %sAddr, %sRedBase, %off;
    ld.shared.f32 %v0, [%sAddr]; ld.shared.f32 %v1, [%sAddr + 4];
    setp.le.f32 %p1, %v1, 0f00000000; @%p1 bra FP8GQA_MN;
    max.f32 %mNew, %m0, %v0;
    sub.f32 %tmp, %m0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eO0, %tmp;
    sub.f32 %tmp, %v0, %mNew; mul.f32 %tmp, %tmp, 0f3FB8AA3B; ex2.approx.f32 %eN0, %tmp;
    mul.f32 %tmp, %v1, %eN0; fma.rn.f32 %l0, %l0, %eO0, %tmp;
    mov.f32 %m0, %mNew;
    @%pD mul.wide.u32 %off, %dIdx, 4; @%pD add.u64 %addr, %sAddr, 16; @%pD add.u64 %addr, %addr, %off;
    @%pD ld.shared.v4.f32 {%o0_0, %o0_1, %o0_2, %o0_3}, [%addr];
    @%pD mul.f32 %q0, %q0, %eO0; @%pD fma.rn.f32 %q0, %eN0, %o0_0, %q0;
    @%pD mul.f32 %q1, %q1, %eO0; @%pD fma.rn.f32 %q1, %eN0, %o0_1, %q1;
    @%pD mul.f32 %q2, %q2, %eO0; @%pD fma.rn.f32 %q2, %eN0, %o0_2, %q2;
    @%pD mul.f32 %q3, %q3, %eO0; @%pD fma.rn.f32 %q3, %eN0, %o0_3, %q3;
FP8GQA_MN:
    add.u32 %i, %i, 1; bra FP8GQA_ML;
FP8GQA_MWR:
    add.u32 %gIdx, %qh0, %wid;
    mad.lo.u32 %u0, %gIdx, %numSplits, %sp;
    add.u32 %u1, %hd, 2;
    mul.wide.u32 %off, %u0, %u1; shl.b64 %off, %off, 2;
    add.u64 %pPart, %pPart, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.global.f32 [%pPart], %m0;
    @%p0 st.global.f32 [%pPart + 4], %l0;
    @%pD mul.wide.u32 %off, %dIdx, 4; @%pD add.u64 %addr, %pPart, %off;
    @%pD st.global.v2.f32 [%addr + 8], {%q0, %q1};
    @%pD st.global.v2.f32 [%addr + 16], {%q2, %q3};
FP8GQA_EXIT:
    ret;
}
`)
}

// attn_decode_multiseq_fp8: GQA-Grouped (up to 4 Q-heads/CTA), 8-Warp FP8 E4M3FN FlashDecode + PagedKV + Cascade Prefix!
// Reads every 1-byte FP8 K & V token ONCE for up to 4 query heads -> 2x less KV bandwidth than F16, zero Hadamard overhead!
// Grid: (nKV * ceil(gqa/4), B, 1), Block: (32, 8, 1)
func emitAttnDecodeMultiSeqFP8(b *strings.Builder, targetSM int) {
	kvLd := mkLdPrefix(targetSM)
	b.WriteString(`
.visible .entry attn_decode_multiseq_fp8(
    .param .u64 p_dQ,
    .param .u64 p_kCache,
    .param .u64 p_vCache,
    .param .u64 p_kScale,
    .param .u64 p_vScale,
    .param .u64 p_dAttnOut,
    .param .u64 p_dCtrl,
    .param .u64 p_blockTable,
    .param .u64 p_seqLens,
    .param .u64 p_treeMask,
    .param .u32 p_nHeads,
    .param .u32 p_nKV,
    .param .u32 p_hd,
    .param .u32 p_seqCap,
    .param .u32 p_maxBlks,
    .param .u32 p_groupK,
    .param .u32 p_sharedPrefix,
    .param .f32 p_attnScale
)
.maxntid 32, 8, 1
.minnctapersm 3
{
    // 1-barrier parallel 4-warp merge: 17.9 KB SMEM! (3 CTAs/SM = 75% occupancy!)
    .shared .align 16 .b32 s_Q[256];
    .shared .align 16 .b8  s_red[16896];
    .reg .pred %p<4>, %pD, %pPaged, %pTree, %pG1, %pG2, %pG3, %pGT0, %pGT1, %pGT2, %pGT3;
    .reg .b16 %fp8_h0, %fp8_h1, %h0, %h1;
    .reg .b32 %hq01, %hq23, %hk01, %hk23, %hp01, %hp23, %kw, %vw;
    .reg .u32 %lane, %wid, %ctaX, %bIdx, %streamIdx, %groupK, %sharedPfx, %nHeads, %nKV, %hd, %seqCap, %maxBlks, %kvDim, %qDim;
    .reg .u32 %seqLen, %treeBase, %treeMask, %gqa, %gTiles, %kvh, %gTile, %qh0, %gCnt, %gIdx, %baseSlot, %slot, %blkIdx, %physBlk, %dIdx, %t, %i, %u0, %u1;
    .reg .u32 %fp8_u0, %fp8_u1, %fp8_u2;
    .reg .u64 %pdQ, %pkc, %pvc, %pks, %pvs, %pdAttn, %pCtrl, %pBlkTab, %pSeqLens, %pTreeMask, %myBlkTab, %sQBase, %sRedBase, %sAddr, %kvRowStride, %hOff, %kOff, %off, %addr;
    .reg .f32 %attnScale, %kSc, %vSc, %q0, %q1, %q2, %q3, %v0, %v1, %tmp;
    .reg .f32 %m0, %m1, %m2, %m3, %l0, %l1, %l2, %l3, %dot0, %dot1, %dot2, %dot3, %mNew;
    .reg .f32 %eO0, %eN0, %eN1, %eN2, %eN3;
    .reg .f32 %o0_0, %o0_1, %o0_2, %o0_3, %o1_0, %o1_1, %o1_2, %o1_3;
    .reg .f32 %o2_0, %o2_1, %o2_2, %o2_3, %o3_0, %o3_1, %o3_2, %o3_3;

    ld.param.u64 %pdQ, [p_dQ]; ld.param.u64 %pkc, [p_kCache]; ld.param.u64 %pvc, [p_vCache];
    ld.param.u64 %pks, [p_kScale]; ld.param.u64 %pvs, [p_vScale];
    ld.param.u64 %pdAttn, [p_dAttnOut]; ld.param.u64 %pCtrl, [p_dCtrl];
    ld.param.u64 %pBlkTab, [p_blockTable]; ld.param.u64 %pSeqLens, [p_seqLens]; ld.param.u64 %pTreeMask, [p_treeMask];
    ld.param.u32 %nHeads, [p_nHeads]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %seqCap, [p_seqCap]; ld.param.u32 %maxBlks, [p_maxBlks]; ld.param.u32 %groupK, [p_groupK];
    ld.param.u32 %sharedPfx, [p_sharedPrefix];
    ld.param.f32 %attnScale, [p_attnScale];

    mov.u32 %lane, %tid.x; mov.u32 %wid, %tid.y;
    mov.u32 %ctaX, %ctaid.x; mov.u32 %bIdx, %ctaid.y;
    mov.u32 %streamIdx, %bIdx;
    setp.gt.u32 %p0, %groupK, 1;
    @%p0 div.u32 %streamIdx, %bIdx, %groupK;

    div.u32 %gqa, %nHeads, %nKV;
    add.u32 %u0, %gqa, 3; shr.u32 %gTiles, %u0, 2;
    div.u32 %kvh, %ctaX, %gTiles;
    rem.u32 %gTile, %ctaX, %gTiles;
    mad.lo.u32 %qh0, %kvh, %gqa, 0;
    shl.b32 %u0, %gTile, 2;
    add.u32 %qh0, %qh0, %u0;
    sub.u32 %gCnt, %gqa, %u0;
    min.u32 %gCnt, %gCnt, 4;

    setp.gt.u32 %pG1, %gCnt, 1;
    setp.gt.u32 %pG2, %gCnt, 2;
    setp.gt.u32 %pG3, %gCnt, 3;

    setp.ne.u64 %p0, %pSeqLens, 0;
    @!%p0 ld.global.u32 %seqLen, [%pCtrl + 8];
    @%p0 mul.wide.u32 %off, %bIdx, 4; @%p0 add.u64 %addr, %pSeqLens, %off; @%p0 ld.global.u32 %seqLen, [%addr];

    mul.lo.u32 %qDim, %nHeads, %hd;
    mul.lo.u32 %kvDim, %nKV, %hd;
    shl.b32 %dIdx, %lane, 2;
    setp.lt.u32 %pD, %dIdx, %hd;

    mov.u64 %sQBase, s_Q;
    mov.u64 %sRedBase, s_red;

    // Warps 0..3 cooperatively load up to 4 Q-heads into s_Q[4 x 256B] as packed f16x2
    setp.lt.u32 %p0, %wid, %gCnt;
    and.pred %p0, %p0, %pD;
    @!%p0 bra MSFP8A_LDQ_DONE;
    add.u32 %u0, %qh0, %wid;
    mad.lo.u32 %u1, %bIdx, %qDim, 0;
    mad.lo.u32 %u1, %u0, %hd, %u1;
    add.u32 %u1, %u1, %dIdx;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %pdQ, %off;
    ld.global.nc.v4.f32 {%q0, %q1, %q2, %q3}, [%addr];
    cvt.rn.f16.f32 %h0, %q0; cvt.rn.f16.f32 %h1, %q1; mov.b32 %hq01, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %q2; cvt.rn.f16.f32 %h1, %q3; mov.b32 %hq23, {%h0, %h1};
    shl.b32 %u0, %wid, 8;
    shl.b32 %u1, %lane, 3;
    add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %sAddr, %sQBase, %off;
    st.shared.v2.b32 [%sAddr], {%hq01, %hq23};
MSFP8A_LDQ_DONE:
    bar.sync 0;

    setp.ne.u64 %pPaged, %pBlkTab, 0;
    mul.lo.u32 %baseSlot, %streamIdx, %seqCap;
    mul.wide.u32 %off, %streamIdx, %maxBlks; shl.b64 %off, %off, 2;
    add.u64 %myBlkTab, %pBlkTab, %off;

    mul.wide.u32 %kvRowStride, %nKV, %hd;
    mul.wide.u32 %hOff, %kvh, %hd;
    cvt.u64.u32 %off, %dIdx; add.u64 %hOff, %hOff, %off;

    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %l0, 0f00000000;
    mov.f32 %m1, 0fFF7FFFFF; mov.f32 %l1, 0f00000000;
    mov.f32 %m2, 0fFF7FFFFF; mov.f32 %l2, 0f00000000;
    mov.f32 %m3, 0fFF7FFFFF; mov.f32 %l3, 0f00000000;
    mov.f32 %o0_0, 0f00000000; mov.f32 %o0_1, 0f00000000; mov.f32 %o0_2, 0f00000000; mov.f32 %o0_3, 0f00000000;
    mov.f32 %o1_0, 0f00000000; mov.f32 %o1_1, 0f00000000; mov.f32 %o1_2, 0f00000000; mov.f32 %o1_3, 0f00000000;
    mov.f32 %o2_0, 0f00000000; mov.f32 %o2_1, 0f00000000; mov.f32 %o2_2, 0f00000000; mov.f32 %o2_3, 0f00000000;
    mov.f32 %o3_0, 0f00000000; mov.f32 %o3_1, 0f00000000; mov.f32 %o3_2, 0f00000000; mov.f32 %o3_3, 0f00000000;

    shl.b32 %u1, %lane, 3;
    cvt.u64.u32 %kOff, %u1;
    add.u64 %sQBase, %sQBase, %kOff;

    setp.ne.u64 %pTree, %pTreeMask, 0;
    mov.u32 %treeBase, 0; mov.u32 %treeMask, 0;
    @%pTree ld.global.u32 %treeBase, [%pCtrl + 12];
    @%pTree mul.wide.u32 %off, %bIdx, 4; @%pTree add.u64 %addr, %pTreeMask, %off; @%pTree ld.global.nc.u32 %treeMask, [%addr];

    mul.f32 %attnScale, %attnScale, 0f3FB8AA3B; // pre-scale by log2(e) for 1-ex2 online softmax!
    mov.u32 %t, %wid;
MSFP8A_LOOP:
    setp.ge.u32 %p0, %t, %seqLen; @%p0 bra MSFP8A_DONE;
    @!%pTree bra MSFP8A_NO_TM;
    setp.lt.u32 %p1, %t, %treeBase; @%p1 bra MSFP8A_NO_TM;
    sub.u32 %u0, %t, %treeBase;
    shr.u32 %u1, %treeMask, %u0;
    and.b32 %u1, %u1, 1;
    setp.eq.u32 %p1, %u1, 0; @%p1 bra MSFP8A_VNXT;
MSFP8A_NO_TM:
    @%pPaged bra MSFP8A_PG;
    setp.lt.u32 %p1, %t, %sharedPfx;
    add.u32 %slot, %baseSlot, %t;
    @%p1 mov.u32 %slot, %t;
    bra MSFP8A_SLOT_OK;
MSFP8A_PG:
    shr.u32 %blkIdx, %t, 4;
    mul.wide.u32 %off, %blkIdx, 4; add.u64 %addr, %myBlkTab, %off;
    ld.global.nc.u32 %physBlk, [%addr];
    shl.b32 %u0, %physBlk, 4; and.b32 %u1, %t, 15; or.b32 %slot, %u0, %u1;
MSFP8A_SLOT_OK:
    mad.lo.u32 %u0, %slot, %nKV, %kvh;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pks, %off; ld.global.nc.f32 %kSc, [%addr];
    add.u64 %addr, %pvs, %off; ld.global.nc.f32 %vSc, [%addr];

    cvt.u64.u32 %off, %slot; mul.lo.u64 %off, %off, %kvRowStride; add.u64 %off, %off, %hOff;
    mov.b32 %kw, 0; mov.b32 %vw, 0;
    @%pD add.u64 %addr, %pkc, %off; @%pD ` + kvLd + `.b32 %kw, [%addr];
    @%pD add.u64 %addr, %pvc, %off; @%pD ` + kvLd + `.b32 %vw, [%addr];
`)
	emitUnpack4E4M3To2F16x2(b, targetSM, "%hk01", "%hk23", "%kw")
	b.WriteString(`
    // Head 0 dot product
    ld.shared.v2.b32 {%hq01, %hq23}, [%sQBase];
    mul.rn.f16x2 %hp01, %hq01, %hk01; fma.rn.f16x2 %hp01, %hq23, %hk23, %hp01;
    mov.b32 {%h0, %h1}, %hp01; cvt.f32.f16 %v0, %h0; cvt.f32.f16 %v1, %h1; add.f32 %dot0, %v0, %v1;
    // Head 1
    mov.f32 %dot1, 0f00000000;
    @%pG1 ld.shared.v2.b32 {%hq01, %hq23}, [%sQBase + 256];
    @%pG1 mul.rn.f16x2 %hp01, %hq01, %hk01; @%pG1 fma.rn.f16x2 %hp01, %hq23, %hk23, %hp01;
    @%pG1 mov.b32 {%h0, %h1}, %hp01; @%pG1 cvt.f32.f16 %v0, %h0; @%pG1 cvt.f32.f16 %v1, %h1; @%pG1 add.f32 %dot1, %v0, %v1;
    // Head 2
    mov.f32 %dot2, 0f00000000;
    @%pG2 ld.shared.v2.b32 {%hq01, %hq23}, [%sQBase + 512];
    @%pG2 mul.rn.f16x2 %hp01, %hq01, %hk01; @%pG2 fma.rn.f16x2 %hp01, %hq23, %hk23, %hp01;
    @%pG2 mov.b32 {%h0, %h1}, %hp01; @%pG2 cvt.f32.f16 %v0, %h0; @%pG2 cvt.f32.f16 %v1, %h1; @%pG2 add.f32 %dot2, %v0, %v1;
    // Head 3
    mov.f32 %dot3, 0f00000000;
    @%pG3 ld.shared.v2.b32 {%hq01, %hq23}, [%sQBase + 768];
    @%pG3 mul.rn.f16x2 %hp01, %hq01, %hk01; @%pG3 fma.rn.f16x2 %hp01, %hq23, %hk23, %hp01;
    @%pG3 mov.b32 {%h0, %h1}, %hp01; @%pG3 cvt.f32.f16 %v0, %h0; @%pG3 cvt.f32.f16 %v1, %h1; @%pG3 add.f32 %dot3, %v0, %v1;
`)
	warpReduceSumF32(b, "%dot0", "%tmp")
	warpReduceSumF32(b, "%dot1", "%tmp")
	warpReduceSumF32(b, "%dot2", "%tmp")
	warpReduceSumF32(b, "%dot3", "%tmp")
	b.WriteString(`
    mul.f32 %tmp, %attnScale, %kSc;
    mul.f32 %dot0, %dot0, %tmp;
    setp.gt.f32 %pGT0, %dot0, %m0;
    @%pGT0 sub.f32 %v0, %m0, %dot0;
    @!%pGT0 sub.f32 %v0, %dot0, %m0;
    ex2.approx.f32 %eN0, %v0;
    @%pGT0 mov.f32 %m0, %dot0;
    @%pGT0 fma.rn.f32 %l0, %l0, %eN0, 0f3F800000;
    @!%pGT0 add.f32 %l0, %l0, %eN0;

    @!%pG1 bra MSFP8A_VUNP;
    mul.f32 %dot1, %dot1, %tmp;
    setp.gt.f32 %pGT1, %dot1, %m1;
    @%pGT1 sub.f32 %v0, %m1, %dot1;
    @!%pGT1 sub.f32 %v0, %dot1, %m1;
    ex2.approx.f32 %eN1, %v0;
    @%pGT1 mov.f32 %m1, %dot1;
    @%pGT1 fma.rn.f32 %l1, %l1, %eN1, 0f3F800000;
    @!%pGT1 add.f32 %l1, %l1, %eN1;

    @!%pG2 bra MSFP8A_VUNP;
    mul.f32 %dot2, %dot2, %tmp;
    setp.gt.f32 %pGT2, %dot2, %m2;
    @%pGT2 sub.f32 %v0, %m2, %dot2;
    @!%pGT2 sub.f32 %v0, %dot2, %m2;
    ex2.approx.f32 %eN2, %v0;
    @%pGT2 mov.f32 %m2, %dot2;
    @%pGT2 fma.rn.f32 %l2, %l2, %eN2, 0f3F800000;
    @!%pGT2 add.f32 %l2, %l2, %eN2;

    @!%pG3 bra MSFP8A_VUNP;
    mul.f32 %dot3, %dot3, %tmp;
    setp.gt.f32 %pGT3, %dot3, %m3;
    @%pGT3 sub.f32 %v0, %m3, %dot3;
    @!%pGT3 sub.f32 %v0, %dot3, %m3;
    ex2.approx.f32 %eN3, %v0;
    @%pGT3 mov.f32 %m3, %dot3;
    @%pGT3 fma.rn.f32 %l3, %l3, %eN3, 0f3F800000;
    @!%pGT3 add.f32 %l3, %l3, %eN3;

MSFP8A_VUNP:
    // Unpack V once, pre-scale by vSc once, and update all 4 heads with ZERO mul.f32!
`)
	emitUnpack4E4M3To2F16x2(b, targetSM, "%hk01", "%hk23", "%vw")
	b.WriteString(`
    mov.b32 {%h0, %h1}, %hk01; cvt.f32.f16 %q0, %h0; cvt.f32.f16 %q1, %h1;
    mov.b32 {%h0, %h1}, %hk23; cvt.f32.f16 %q2, %h0; cvt.f32.f16 %q3, %h1;
    mul.f32 %q0, %q0, %vSc; mul.f32 %q1, %q1, %vSc;
    mul.f32 %q2, %q2, %vSc; mul.f32 %q3, %q3, %vSc;

    @%pGT0 bra MSFP8A_VGT0;
    fma.rn.f32 %o0_0, %eN0, %q0, %o0_0; fma.rn.f32 %o0_1, %eN0, %q1, %o0_1;
    fma.rn.f32 %o0_2, %eN0, %q2, %o0_2; fma.rn.f32 %o0_3, %eN0, %q3, %o0_3;
    bra MSFP8A_VD0;
MSFP8A_VGT0:
    fma.rn.f32 %o0_0, %o0_0, %eN0, %q0; fma.rn.f32 %o0_1, %o0_1, %eN0, %q1;
    fma.rn.f32 %o0_2, %o0_2, %eN0, %q2; fma.rn.f32 %o0_3, %o0_3, %eN0, %q3;
MSFP8A_VD0:

    @!%pG1 bra MSFP8A_VNXT;
    @%pGT1 bra MSFP8A_VGT1;
    fma.rn.f32 %o1_0, %eN1, %q0, %o1_0; fma.rn.f32 %o1_1, %eN1, %q1, %o1_1;
    fma.rn.f32 %o1_2, %eN1, %q2, %o1_2; fma.rn.f32 %o1_3, %eN1, %q3, %o1_3;
    bra MSFP8A_VD1;
MSFP8A_VGT1:
    fma.rn.f32 %o1_0, %o1_0, %eN1, %q0; fma.rn.f32 %o1_1, %o1_1, %eN1, %q1;
    fma.rn.f32 %o1_2, %o1_2, %eN1, %q2; fma.rn.f32 %o1_3, %o1_3, %eN1, %q3;
MSFP8A_VD1:

    @!%pG2 bra MSFP8A_VNXT;
    @%pGT2 bra MSFP8A_VGT2;
    fma.rn.f32 %o2_0, %eN2, %q0, %o2_0; fma.rn.f32 %o2_1, %eN2, %q1, %o2_1;
    fma.rn.f32 %o2_2, %eN2, %q2, %o2_2; fma.rn.f32 %o2_3, %eN2, %q3, %o2_3;
    bra MSFP8A_VD2;
MSFP8A_VGT2:
    fma.rn.f32 %o2_0, %o2_0, %eN2, %q0; fma.rn.f32 %o2_1, %o2_1, %eN2, %q1;
    fma.rn.f32 %o2_2, %o2_2, %eN2, %q2; fma.rn.f32 %o2_3, %o2_3, %eN2, %q3;
MSFP8A_VD2:

    @!%pG3 bra MSFP8A_VNXT;
    @%pGT3 bra MSFP8A_VGT3;
    fma.rn.f32 %o3_0, %eN3, %q0, %o3_0; fma.rn.f32 %o3_1, %eN3, %q1, %o3_1;
    fma.rn.f32 %o3_2, %eN3, %q2, %o3_2; fma.rn.f32 %o3_3, %eN3, %q3, %o3_3;
    bra MSFP8A_VNXT;
MSFP8A_VGT3:
    fma.rn.f32 %o3_0, %o3_0, %eN3, %q0; fma.rn.f32 %o3_1, %o3_1, %eN3, %q1;
    fma.rn.f32 %o3_2, %o3_2, %eN3, %q2; fma.rn.f32 %o3_3, %o3_3, %eN3, %q3;
MSFP8A_VNXT:

    add.u32 %t, %t, 8; bra MSFP8A_LOOP;

MSFP8A_DONE:
    // Convert log2-space maxes back to ln-space once per warp before standard merge
    setp.gt.f32 %p1, %l0, 0f00000000; @%p1 mul.f32 %m0, %m0, 0f3F317218;
    setp.gt.f32 %p1, %l1, 0f00000000; @%p1 mul.f32 %m1, %m1, 0f3F317218;
    setp.gt.f32 %p1, %l2, 0f00000000; @%p1 mul.f32 %m2, %m2, 0f3F317218;
    setp.gt.f32 %p1, %l3, 0f00000000; @%p1 mul.f32 %m3, %m3, 0f3F317218;
    // 1-barrier parallel 4-warp merge: store all 4 heads x 8 warps into s_red[4 x 4224B]!
    mul.wide.u32 %off, %wid, 528;
    add.u64 %sAddr, %sRedBase, %off;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 st.shared.f32 [%sAddr], %m0; @%p0 st.shared.f32 [%sAddr + 4], %l0;
    @%pD mul.wide.u32 %kOff, %dIdx, 4; @%pD add.u64 %addr, %sAddr, %kOff;
    @%pD st.shared.v4.f32 [%addr + 16], {%o0_0, %o0_1, %o0_2, %o0_3};

    @!%pG1 bra MSFP8A_ST_SYNC;
    add.u64 %sAddr, %sAddr, 4224;
    @%p0 st.shared.f32 [%sAddr], %m1; @%p0 st.shared.f32 [%sAddr + 4], %l1;
    @%pD add.u64 %addr, %sAddr, %kOff;
    @%pD st.shared.v4.f32 [%addr + 16], {%o1_0, %o1_1, %o1_2, %o1_3};

    @!%pG2 bra MSFP8A_ST_SYNC;
    add.u64 %sAddr, %sAddr, 4224;
    @%p0 st.shared.f32 [%sAddr], %m2; @%p0 st.shared.f32 [%sAddr + 4], %l2;
    @%pD add.u64 %addr, %sAddr, %kOff;
    @%pD st.shared.v4.f32 [%addr + 16], {%o2_0, %o2_1, %o2_2, %o2_3};

    @!%pG3 bra MSFP8A_ST_SYNC;
    add.u64 %sAddr, %sAddr, 4224;
    @%p0 st.shared.f32 [%sAddr], %m3; @%p0 st.shared.f32 [%sAddr + 4], %l3;
    @%pD add.u64 %addr, %sAddr, %kOff;
    @%pD st.shared.v4.f32 [%addr + 16], {%o3_0, %o3_1, %o3_2, %o3_3};

MSFP8A_ST_SYNC:
    bar.sync 0;

    setp.lt.u32 %p0, %wid, %gCnt;
    @!%p0 bra MSFP8A_EXIT;
    mov.u32 %gIdx, %wid;
    mul.wide.u32 %off, %gIdx, 4224;
    add.u64 %sRedBase, %sRedBase, %off;

    ld.shared.f32 %m0, [%sRedBase];
    ld.shared.f32 %l0, [%sRedBase + 4];
    @%pD mul.wide.u32 %kOff, %dIdx, 4;
    @%pD add.u64 %addr, %sRedBase, %kOff;
    @%pD ld.shared.v4.f32 {%o0_0, %o0_1, %o0_2, %o0_3}, [%addr + 16];

    mov.u32 %i, 1;
MSFP8A_MRG:
    setp.ge.u32 %p0, %i, 8; @%p0 bra MSFP8A_OUT;
    mul.wide.u32 %off, %i, 528; add.u64 %sAddr, %sRedBase, %off;
    ld.shared.f32 %m1, [%sAddr]; ld.shared.f32 %l1, [%sAddr + 4];
    setp.eq.f32 %p1, %l1, 0f00000000; @%p1 bra MSFP8A_MNXT;
    max.f32 %mNew, %m0, %m1;
    sub.f32 %v0, %m0, %mNew; mul.f32 %v0, %v0, 0f3FB8AA3B; ex2.approx.f32 %eO0, %v0;
    sub.f32 %v1, %m1, %mNew; mul.f32 %v1, %v1, 0f3FB8AA3B; ex2.approx.f32 %eN0, %v1;
    mul.f32 %l0, %l0, %eO0; fma.rn.f32 %l0, %l1, %eN0, %l0; mov.f32 %m0, %mNew;
    @%pD add.u64 %addr, %sAddr, %kOff;
    @%pD ld.shared.v4.f32 {%q0, %q1, %q2, %q3}, [%addr + 16];
    mul.f32 %o0_0, %o0_0, %eO0; fma.rn.f32 %o0_0, %eN0, %q0, %o0_0;
    mul.f32 %o0_1, %o0_1, %eO0; fma.rn.f32 %o0_1, %eN0, %q1, %o0_1;
    mul.f32 %o0_2, %o0_2, %eO0; fma.rn.f32 %o0_2, %eN0, %q2, %o0_2;
    mul.f32 %o0_3, %o0_3, %eO0; fma.rn.f32 %o0_3, %eN0, %q3, %o0_3;
MSFP8A_MNXT:
    add.u32 %i, %i, 1; bra MSFP8A_MRG;

MSFP8A_OUT:
    div.rn.f32 %tmp, 0f3F800000, %l0;
    mul.f32 %o0_0, %o0_0, %tmp; mul.f32 %o0_1, %o0_1, %tmp;
    mul.f32 %o0_2, %o0_2, %tmp; mul.f32 %o0_3, %o0_3, %tmp;
    add.u32 %u0, %qh0, %gIdx;
    mad.lo.u32 %u1, %bIdx, %qDim, 0;
    mad.lo.u32 %u1, %u0, %hd, %u1;
    add.u32 %u1, %u1, %dIdx;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %pdAttn, %off;
    @%pD st.global.v4.f32 [%addr], {%o0_0, %o0_1, %o0_2, %o0_3};
MSFP8A_EXIT:
    ret;
}
`)
}
