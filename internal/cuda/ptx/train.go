package ptx

import (
	"fmt"
	"strings"
)

// AllTrainKernelNames lists every PTX .entry kernel synthesized by BuildTrainModule.
var AllTrainKernelNames = []string{
	"train_gemm_f32",
	"train_gemm_f16tc_f32",
	"train_embed_fwd",
	"train_embed_bwd",
	"train_rmsnorm_fwd",
	"train_rmsnorm_bwd",
	"train_add_f32",
	"train_rope_f32",
	"train_attn_causal_fwd",
	"train_attn_causal_bwd",
	"train_swiglu_fwd",
	"train_swiglu_bwd",
	"train_cross_entropy_fwd_bwd",
	"train_grad_norm_sq",
	"train_adamw_step",
	// Training Kernel Lab Round 1-4 Verified Pareto Winners (0 spills across sm_75/80/89):
	"train_gemm_f16tc_tn_128x128",
	"train_gemm_f16tc_nn_128x128",
	"train_gemm_f16tc_nt_128x128",
	"train_gemm_f16tc_tn_128x128_f16",
	"train_gemm_f16tc_nn_128x128_f16",
	"train_gemm_f16tc_nt_128x128_f16a",
	"train_gemm_f16tc_tn_256x128_f16",
	"train_gemm_f16tc_tn_256x128_f32",
	"train_gemm_f16tc_nn_256x128_f16",
	"train_gemm_f16tc_nt_256x128_f32",
	"train_transpose_f16",
	"train_cast_f32_to_f16",
	"train_cast_dual_trans_f16",
	"train_fa2_fwd_hd64",
	"train_fa2_fwd_hd64_f16",
	"train_fa2_bwd_pre",
	"train_fa2_bwd_pre_f16",
	"train_fa2_bwd_pre_f16io",
	"train_fa2_bwd_hd64",
	"train_embed_fwd_f16",
	"train_embed_bwd_f16",
	"train_add_rmsnorm_fwd_f16",
	"train_add_rmsnorm_f16io",
	"train_rmsnorm_apply_f16io",
	"train_rmsnorm_bwd_f16io",
	"train_swiglu_fwd_f16",
	"train_swiglu_bwd_f16",
	"train_swiglu_fwd_f16io",
	"train_swiglu_bwd_f16io",
	"train_rope_f32_to_f16",
	"train_rope_f16io",
	"train_ce_fwd_bwd_f16",
	"train_ce_fwd_bwd_f16_inplace",
	"train_adamw_v4_fp16",
	"train_adamw_v4_fp16_ptr",
	"train_init_weights_f32",
	// Training Engine v6 Research-Paper Kernels (COAT, Adam-mini, Muon, Jetfire INT8, Apple CCE):
	"train_adamw_coat8_ptr",
	"train_adam_mini_ptr",
	"train_muon_nesterov_norm",
	"train_muon_nesterov_coat8_norm",
	"train_muon_norm_to_f16",
	"train_muon_axpby_f16",
	"train_muon_apply_f32",
	"train_gemm_i8tc_tn_128x128_f16",
	"train_quant_f16_to_i8_row",
	"train_quant_f32_to_i8_row",
	"train_quant_f32_to_i8_trans",
	"train_cce_fwd_f16",
}

// BuildTrainModule synthesizes the standalone pure-PTX CUDA training module for from-scratch
// Transformer pretraining (forward, backward, Flash-style causal GQA attention, fused cross-entropy,
// FP32 exact GEMM + FP16 Tensor Core mixed-precision GEMM, and decoupled AdamW).
// Kept modular from BuildModule so inference startup/CUBIN size remains zero-overhead.
func BuildTrainModule(targetSM int) string {
	sm := 75
	ptxVer := "7.8"
	if targetSM >= 89 {
		sm = 89
		ptxVer = "8.1"
	} else if targetSM >= 80 {
		sm = 80
		ptxVer = "7.8"
	}
	var b strings.Builder
	b.Grow(96 * 1024)
	fmt.Fprintf(&b, ".version %s\n.target sm_%d\n.address_size 64\n\n", ptxVer, sm)

	emitTrainGemmF32(&b)
	emitTrainGemmF16TCF32(&b)
	emitTrainEmbedKernels(&b)
	emitTrainRMSNormKernels(&b)
	emitTrainAddKernel(&b)
	emitTrainRoPEKernel(&b)
	emitTrainAttnKernels(&b)
	emitTrainSwiGLUKernels(&b)
	emitTrainCrossEntropyKernel(&b)
	emitTrainOptimizerKernels(&b)
	// Training Kernel Lab Round 1-4 Pareto Winners:
	//   - cuBLAS-beating 256x128x32 (23.8 TFLOPS, 24KB SMEM, 2 CTAs/SM) + 128x128x32 TN/NN/NT GEMMs
	//   - Single-Load ldmatrix.x4 28.9KB FA2 TC Bwd (2.18x faster than PyTorch SDPA, 0 spills!)
	//   - 100% Native FP16-IO Fused Ops + 2-Pass Online-Softmax CE + CUDA-Graphed AdamW!
	EmitTrainLabGemmTN128x128Swz(&b, "train_gemm_f16tc_tn_128x128", false)
	EmitTrainLab3Gemm128x128SwzLayout(&b, "train_gemm_f16tc_nn_128x128", false, true)
	EmitTrainLab3Gemm128x128SwzLayout(&b, "train_gemm_f16tc_nt_128x128", true, true)
	EmitTrainLab4GemmSwz(&b, TrainLab4GemmCfg{Name: "train_gemm_f16tc_tn_128x128_f16", TileM: 128, TileN: 128, OutF16: true, SmemEpi: true, FP16Acc: true, MinCTA: 2})
	EmitTrainLab4GemmSwz(&b, TrainLab4GemmCfg{Name: "train_gemm_f16tc_nn_128x128_f16", TileM: 128, TileN: 128, ColMajorB: true, OutF16: true, SmemEpi: true, FP16Acc: true, MinCTA: 2})
	EmitTrainLab4GemmSwz(&b, TrainLab4GemmCfg{Name: "train_gemm_f16tc_nt_128x128_f16a", TileM: 128, TileN: 128, ColMajorA: true, ColMajorB: true, OutF16: false, FP16Acc: true, MinCTA: 2})
	EmitTrainLab4Gemm256x128(&b, "train_gemm_f16tc_tn_256x128_f16", false, false, false, true)
	EmitTrainLab4Gemm256x128(&b, "train_gemm_f16tc_tn_256x128_f32", false, false, true, true)
	EmitTrainLab4Gemm256x128(&b, "train_gemm_f16tc_nn_256x128_f16", false, true, false, true)
	EmitTrainLab4Gemm256x128(&b, "train_gemm_f16tc_nt_256x128_f32", true, true, true, true)
	EmitTrainLabTransposeF16(&b, "train_transpose_f16")
	EmitTrainLabCastF32ToF16(&b, "train_cast_f32_to_f16")
	EmitTrainLab3CastDualTransF16(&b, "train_cast_dual_trans_f16")
	EmitTrainLabFA2FwdHD64(&b, "train_fa2_fwd_hd64")
	EmitTrainLab3FA2FwdHD64F16(&b, "train_fa2_fwd_hd64_f16")
	EmitTrainLabFA2BwdPre(&b, "train_fa2_bwd_pre")
	EmitTrainLab3FA2BwdPreF16(&b, "train_fa2_bwd_pre_f16")
	EmitTrainLab4FA2BwdPreF16IO(&b, "train_fa2_bwd_pre_f16io")
	EmitTrainLab4FA2BwdHD64V4(&b, "train_fa2_bwd_hd64")
	EmitTrainLab4EmbedF16Kernels(&b, "train_embed_fwd_f16", "train_embed_bwd_f16")
	EmitTrainLab3AddRMSNormFwdF16(&b, "train_add_rmsnorm_fwd_f16")
	EmitTrainLab4AddRMSNormF16IO(&b, "train_add_rmsnorm_f16io")
	EmitTrainLab4RMSNormApplyF16IO(&b, "train_rmsnorm_apply_f16io")
	EmitTrainLab4RMSNormBwdF16IO(&b, "train_rmsnorm_bwd_f16io")
	EmitTrainLab3SwiGLUFwdF16(&b, "train_swiglu_fwd_f16")
	EmitTrainLab3SwiGLUBwdF16(&b, "train_swiglu_bwd_f16")
	EmitTrainLab4SwiGLUFwdF16IO(&b, "train_swiglu_fwd_f16io")
	EmitTrainLab4SwiGLUBwdF16IO(&b, "train_swiglu_bwd_f16io")
	EmitTrainLab4RoPEF32ToF16(&b, "train_rope_f32_to_f16")
	EmitTrainLab4RoPEF16IO(&b, "train_rope_f16io")
	EmitTrainLab4CrossEntropyOnlineF16(&b, "train_ce_fwd_bwd_f16")
	EmitTrainLab4CrossEntropyOnlineF16InPlace(&b, "train_ce_fwd_bwd_f16_inplace")
	EmitTrainLabAdamWV4FP16(&b, "train_adamw_v4_fp16")
	EmitTrainLab4AdamWV4FP16Ptr(&b, "train_adamw_v4_fp16_ptr")
	EmitTrainLab4InitWeightsF32(&b, "train_init_weights_f32")
	// Training Engine v6 Research-Paper Kernels:
	EmitTrainV6AdamWCOAT8Ptr(&b, "train_adamw_coat8_ptr")
	EmitTrainV6AdamMiniPtr(&b, "train_adam_mini_ptr")
	EmitTrainV6MuonKernels(&b)
	EmitTrainV6JetfireINT8Kernels(&b)
	EmitTrainV6CCEFwdF16(&b, "train_cce_fwd_f16")
	// Training Engine v7 Compression & Fast-Decode Architecture Kernels:
	EmitTrainV7Kernels(&b)
	// Training Engine v8 Next-Gen Compression & Ultra-Fast Decode Kernels:
	EmitTrainV8Kernels(&b)
	return b.String()
}

// train_gemm_f32: Exact FP32 tiled 64x64 GEMM (BK=16, 256 threads, 4x4 micro-tile/thread).
// Computes C[M, N] = beta * C[M, N] + op(A)[M, K] @ op(B)[K, N].
//   flags bit 0 (1): transA (A stored as [K, M])
//   flags bit 1 (2): transB (B stored as [N, K])
// Grid: ((N+63)/64, (M+63)/64, 1), Block: (256, 1, 1).
func emitTrainGemmF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_gemm_f32(
    .param .u64 p_A,
    .param .u64 p_B,
    .param .u64 p_C,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .u32 p_flags,
    .param .f32 p_beta
) {
    .shared .align 16 .f32 sA[1088]; // 64 * 17
    .shared .align 16 .f32 sB[1040]; // 16 * 65

    .reg .u64 %pA, %pB, %pC, %off, %addr, %sABase, %sBBase;
    .reg .u32 %M, %N, %K, %flags, %tidx, %tx, %ty, %bm, %bn, %kBase;
    .reg .u32 %s, %idx, %r, %c, %gM, %gN, %gK, %u0, %u1, %kk, %tA, %tB;
    .reg .f32 %beta, %val, %old;
    .reg .f32 %a<4>, %b<4>, %c<16>;
    .reg .pred %p0, %p1, %pTA, %pTB, %pBeta;

    ld.param.u64 %pA, [p_A];
    ld.param.u64 %pB, [p_B];
    ld.param.u64 %pC, [p_C];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %N, [p_N];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %flags, [p_flags];
    ld.param.f32 %beta, [p_beta];

    and.b32 %tA, %flags, 1;
    and.b32 %tB, %flags, 2;
    setp.ne.u32 %pTA, %tA, 0;
    setp.ne.u32 %pTB, %tB, 0;
    setp.ne.f32 %pBeta, %beta, 0f00000000;

    mov.u32 %tidx, %tid.x;
    and.b32 %tx, %tidx, 15;
    shr.u32 %ty, %tidx, 4;
    mov.u32 %u0, %ctaid.x; shl.b32 %bn, %u0, 6;
    mov.u32 %u0, %ctaid.y; shl.b32 %bm, %u0, 6;

    mov.u64 %sABase, sA;
    mov.u64 %sBBase, sB;
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%c%d, 0f00000000;\n", i)
	}
	b.WriteString(`
    mov.u32 %kBase, 0;
TG32_KLOOP:
    setp.ge.u32 %p0, %kBase, %K;
    @%p0 bra TG32_STORE;

    // Cooperative load sA[64][17] (4 elements per thread)
    mov.u32 %s, 0;
TG32_LDA:
    setp.ge.u32 %p0, %s, 4; @%p0 bra TG32_LDB_INIT;
    shl.b32 %u0, %s, 8;
    add.u32 %idx, %tidx, %u0;
    shr.u32 %r, %idx, 4;
    and.b32 %c, %idx, 15;
    add.u32 %gM, %bm, %r;
    add.u32 %gK, %kBase, %c;
    mov.f32 %val, 0f00000000;
    setp.lt.u32 %p0, %gM, %M;
    setp.lt.u32 %p1, %gK, %K;
    and.pred %p0, %p0, %p1;
    @!%p0 bra TG32_STA;
    @%pTA bra TG32_LDA_T;
    mad.lo.u32 %u0, %gM, %K, %gK;
    bra TG32_LDA_GO;
TG32_LDA_T:
    mad.lo.u32 %u0, %gK, %M, %gM;
TG32_LDA_GO:
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pA, %off;
    ld.global.nc.f32 %val, [%addr];
TG32_STA:
    mad.lo.u32 %u0, %r, 17, %c;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %sABase, %off;
    st.shared.f32 [%addr], %val;
    add.u32 %s, %s, 1;
    bra TG32_LDA;

TG32_LDB_INIT:
    // Cooperative load sB[16][65] (4 elements per thread)
    mov.u32 %s, 0;
TG32_LDB:
    setp.ge.u32 %p0, %s, 4; @%p0 bra TG32_COMP_INIT;
    shl.b32 %u0, %s, 8;
    add.u32 %idx, %tidx, %u0;
    shr.u32 %r, %idx, 6;
    and.b32 %c, %idx, 63;
    add.u32 %gK, %kBase, %r;
    add.u32 %gN, %bn, %c;
    mov.f32 %val, 0f00000000;
    setp.lt.u32 %p0, %gK, %K;
    setp.lt.u32 %p1, %gN, %N;
    and.pred %p0, %p0, %p1;
    @!%p0 bra TG32_STB;
    @%pTB bra TG32_LDB_T;
    mad.lo.u32 %u0, %gK, %N, %gN;
    bra TG32_LDB_GO;
TG32_LDB_T:
    mad.lo.u32 %u0, %gN, %K, %gK;
TG32_LDB_GO:
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pB, %off;
    ld.global.nc.f32 %val, [%addr];
TG32_STB:
    mad.lo.u32 %u0, %r, 65, %c;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %sBBase, %off;
    st.shared.f32 [%addr], %val;
    add.u32 %s, %s, 1;
    bra TG32_LDB;

TG32_COMP_INIT:
    bar.sync 0;
    mov.u32 %kk, 0;
TG32_COMP:
    setp.ge.u32 %p0, %kk, 16; @%p0 bra TG32_KNEXT;
    shl.b32 %r, %ty, 2;
    mad.lo.u32 %u0, %r, 17, %kk;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %sABase, %off;
    ld.shared.f32 %a0, [%addr];
    ld.shared.f32 %a1, [%addr + 68];
    ld.shared.f32 %a2, [%addr + 136];
    ld.shared.f32 %a3, [%addr + 204];

    shl.b32 %c, %tx, 2;
    mad.lo.u32 %u0, %kk, 65, %c;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %sBBase, %off;
    ld.shared.f32 %b0, [%addr];
    ld.shared.f32 %b1, [%addr + 4];
    ld.shared.f32 %b2, [%addr + 8];
    ld.shared.f32 %b3, [%addr + 12];
`)
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			fmt.Fprintf(b, "    fma.rn.f32 %%c%d, %%a%d, %%b%d, %%c%d;\n", i*4+j, i, j, i*4+j)
		}
	}
	b.WriteString(`
    add.u32 %kk, %kk, 1;
    bra TG32_COMP;

TG32_KNEXT:
    bar.sync 0;
    add.u32 %kBase, %kBase, 16;
    bra TG32_KLOOP;

TG32_STORE:
`)
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			lbl := fmt.Sprintf("TG32_ST_%d_%d", i, j)
			fmt.Fprintf(b, `    shl.b32 %%r, %%ty, 2; add.u32 %%gM, %%bm, %%r; add.u32 %%gM, %%gM, %d;
    shl.b32 %%c, %%tx, 2; add.u32 %%gN, %%bn, %%c; add.u32 %%gN, %%gN, %d;
    setp.lt.u32 %%p0, %%gM, %%M;
    setp.lt.u32 %%p1, %%gN, %%N;
    and.pred %%p0, %%p0, %%p1;
    @!%%p0 bra %s;
    mad.lo.u32 %%u0, %%gM, %%N, %%gN;
    mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%addr, %%pC, %%off;
    @%%pBeta ld.global.f32 %%old, [%%addr];
    @%%pBeta fma.rn.f32 %%c%d, %%old, %%beta, %%c%d;
    st.global.f32 [%%addr], %%c%d;
%s:
`, i, j, lbl, i*4+j, i*4+j, i*4+j, lbl)
		}
	}
	b.WriteString(`    ret;
}
`)
}

// train_gemm_f16tc_f32: Mixed-Precision FP16 Tensor Core GEMM with FP32 inputs/outputs & FP32 accum!
// Casts FP32 A, B to FP16 on the fly into SMEM, then executes mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32!
// Tile: 64M x 64N, BK=16, 4 warps (128 threads), 5.1 KB SMEM, ~56 regs, 0 spills.
// Grid: ((N+63)/64, (M+63)/64, 1), Block: (128, 1, 1).
func emitTrainGemmF16TCF32(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_gemm_f16tc_f32(
    .param .u64 p_A,
    .param .u64 p_B,
    .param .u64 p_C,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .u32 p_flags,
    .param .f32 p_beta
) {
    .shared .align 16 .b16 sA[1280]; // 64 * 20 f16 (stride 40 bytes)
    .shared .align 16 .b16 sB[1280]; // 64 * 20 f16 (stored as [N=64][K=16], stride 40 bytes)

    .reg .u64 %pA, %pB, %pC, %off, %addr, %sABase, %sBBase, %aBase, %bBase;
    .reg .u32 %M, %N, %K, %flags, %tidx, %wid, %lane, %grp, %tid4;
    .reg .u32 %bm, %bn, %wRow, %wCol, %kBase, %s, %idx, %r, %c, %gM, %gN, %gK, %u0, %tA, %tB;
    .reg .u32 %myRow0, %myCol0, %rr, %cc;
    .reg .b32 %a<4>, %fb<4>;
    .reg .b16 %h0;
    .reg .f32 %beta, %val, %old;
    .reg .f32 %c<32>;
    .reg .pred %p0, %p1, %pTA, %pTB, %pBeta;

    ld.param.u64 %pA, [p_A];
    ld.param.u64 %pB, [p_B];
    ld.param.u64 %pC, [p_C];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %N, [p_N];
    ld.param.u32 %K, [p_K];
    ld.param.u32 %flags, [p_flags];
    ld.param.f32 %beta, [p_beta];

    and.b32 %tA, %flags, 1;
    and.b32 %tB, %flags, 2;
    setp.ne.u32 %pTA, %tA, 0;
    setp.ne.u32 %pTB, %tB, 0;
    setp.ne.f32 %pBeta, %beta, 0f00000000;

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    shr.u32 %grp, %lane, 2;
    and.b32 %tid4, %lane, 3;

    mov.u32 %u0, %ctaid.x; shl.b32 %bn, %u0, 6;
    mov.u32 %u0, %ctaid.y; shl.b32 %bm, %u0, 6;

    shr.u32 %wRow, %wid, 1; shl.b32 %wRow, %wRow, 5; // 0 or 32
    and.b32 %wCol, %wid, 1; shl.b32 %wCol, %wCol, 5; // 0 or 32

    mov.u64 %sABase, sA;
    mov.u64 %sBBase, sB;

    add.u32 %u0, %wRow, %grp;
    mul.lo.u32 %u0, %u0, 40;
    shl.b32 %r, %tid4, 2;
    add.u32 %u0, %u0, %r;
    cvt.u64.u32 %off, %u0;
    add.u64 %aBase, %sABase, %off;

    add.u32 %u0, %wCol, %grp;
    mul.lo.u32 %u0, %u0, 40;
    add.u32 %u0, %u0, %r;
    cvt.u64.u32 %off, %u0;
    add.u64 %bBase, %sBBase, %off;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.f32 %%c%d, 0f00000000;\n", i)
	}
	b.WriteString(`
    mov.u32 %kBase, 0;
TGTC_KLOOP:
    setp.ge.u32 %p0, %kBase, %K;
    @%p0 bra TGTC_STORE;

    // Load sA[64][16] (8 elements per thread, FP32 -> FP16)
    mov.u32 %s, 0;
TGTC_LDA:
    setp.ge.u32 %p0, %s, 8; @%p0 bra TGTC_LDB_INIT;
    shl.b32 %u0, %s, 7;
    add.u32 %idx, %tidx, %u0;
    shr.u32 %r, %idx, 4;
    and.b32 %c, %idx, 15;
    add.u32 %gM, %bm, %r;
    add.u32 %gK, %kBase, %c;
    mov.f32 %val, 0f00000000;
    setp.lt.u32 %p0, %gM, %M;
    setp.lt.u32 %p1, %gK, %K;
    and.pred %p0, %p0, %p1;
    @!%p0 bra TGTC_STA;
    @%pTA bra TGTC_LDA_T;
    mad.lo.u32 %u0, %gM, %K, %gK;
    bra TGTC_LDA_GO;
TGTC_LDA_T:
    mad.lo.u32 %u0, %gK, %M, %gM;
TGTC_LDA_GO:
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pA, %off;
    ld.global.nc.f32 %val, [%addr];
TGTC_STA:
    cvt.rn.f16.f32 %h0, %val;
    mad.lo.u32 %u0, %r, 20, %c;
    mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %sABase, %off;
    st.shared.b16 [%addr], %h0;
    add.u32 %s, %s, 1;
    bra TGTC_LDA;

TGTC_LDB_INIT:
    // Load sB[64][16] stored as [N=64][K=16] (8 elements per thread, FP32 -> FP16)
    mov.u32 %s, 0;
TGTC_LDB:
    setp.ge.u32 %p0, %s, 8; @%p0 bra TGTC_MMA;
    shl.b32 %u0, %s, 7;
    add.u32 %idx, %tidx, %u0;
    shr.u32 %r, %idx, 4; // n in 0..63
    and.b32 %c, %idx, 15; // k in 0..15
    add.u32 %gN, %bn, %r;
    add.u32 %gK, %kBase, %c;
    mov.f32 %val, 0f00000000;
    setp.lt.u32 %p0, %gN, %N;
    setp.lt.u32 %p1, %gK, %K;
    and.pred %p0, %p0, %p1;
    @!%p0 bra TGTC_STB;
    @%pTB bra TGTC_LDB_T;
    mad.lo.u32 %u0, %gK, %N, %gN;
    bra TGTC_LDB_GO;
TGTC_LDB_T:
    mad.lo.u32 %u0, %gN, %K, %gK;
TGTC_LDB_GO:
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pB, %off;
    ld.global.nc.f32 %val, [%addr];
TGTC_STB:
    cvt.rn.f16.f32 %h0, %val;
    mad.lo.u32 %u0, %r, 20, %c;
    mul.wide.u32 %off, %u0, 2;
    add.u64 %addr, %sBBase, %off;
    st.shared.b16 [%addr], %h0;
    add.u32 %s, %s, 1;
    bra TGTC_LDB;

TGTC_MMA:
    bar.sync 0;
`)
	for kStep := 0; kStep < 2; kStep++ {
		kOff := kStep * 16 // 8 f16 elements = 16 bytes
		fmt.Fprintf(b, "    ld.shared.b32 %%a0, [%%aBase + %d];\n", kOff)
		fmt.Fprintf(b, "    ld.shared.b32 %%a1, [%%aBase + %d];\n", 8*40+kOff)
		fmt.Fprintf(b, "    ld.shared.b32 %%a2, [%%aBase + %d];\n", 16*40+kOff)
		fmt.Fprintf(b, "    ld.shared.b32 %%a3, [%%aBase + %d];\n", 24*40+kOff)
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, "    ld.shared.b32 %%fb%d, [%%bBase + %d];\n", n, n*8*40+kOff)
		}
		for m := 0; m < 2; m++ {
			for n := 0; n < 4; n++ {
				c := m*16 + n*4
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
					c, c+1, c+2, c+3, m*2, m*2+1, n, c, c+1, c+2, c+3)
			}
		}
	}
	b.WriteString(`    bar.sync 0;
    add.u32 %kBase, %kBase, 16;
    bra TGTC_KLOOP;

TGTC_STORE:
    add.u32 %myRow0, %bm, %wRow; add.u32 %myRow0, %myRow0, %grp;
    shl.b32 %u0, %tid4, 1;
    add.u32 %myCol0, %bn, %wCol; add.u32 %myCol0, %myCol0, %u0;
`)
	for r := 0; r < 4; r++ {
		m := r >> 1
		sub := r & 1
		rSkip := fmt.Sprintf("TGTC_SR%d_SKIP", r)
		fmt.Fprintf(b, "    add.u32 %%rr, %%myRow0, %d;\n    setp.ge.u32 %%p0, %%rr, %%M;\n    @%%p0 bra %s;\n", r*8, rSkip)
		for n := 0; n < 4; n++ {
			for e := 0; e < 2; e++ {
				idx := m*16 + n*4 + sub*2 + e
				cSkip := fmt.Sprintf("TGTC_S_%d_%d_%d", r, n, e)
				fmt.Fprintf(b, `    add.u32 %%cc, %%myCol0, %d;
    setp.ge.u32 %%p0, %%cc, %%N;
    @%%p0 bra %s;
    mad.lo.u32 %%u0, %%rr, %%N, %%cc;
    mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%addr, %%pC, %%off;
    @%%pBeta ld.global.f32 %%old, [%%addr];
    @%%pBeta fma.rn.f32 %%c%d, %%old, %%beta, %%c%d;
    st.global.f32 [%%addr], %%c%d;
%s:
`, n*8+e, cSkip, idx, idx, idx, cSkip)
			}
		}
		fmt.Fprintf(b, "%s:\n", rSkip)
	}
	b.WriteString(`    ret;
}
`)
}

// train_embed_fwd & train_embed_bwd
func emitTrainEmbedKernels(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_embed_fwd(
    .param .u64 p_emb,
    .param .u64 p_tokens,
    .param .u64 p_out,
    .param .u32 p_M,
    .param .u32 p_D
) {
    .reg .u64 %pEmb, %pTok, %pOut, %off, %addr;
    .reg .u32 %M, %D, %row, %d, %tok, %u0;
    .reg .f32 %v;
    .reg .pred %p0;

    ld.param.u64 %pEmb, [p_emb];
    ld.param.u64 %pTok, [p_tokens];
    ld.param.u64 %pOut, [p_out];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %D, [p_D];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra TEMBF_END;

    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %pTok, %off;
    ld.global.nc.u32 %tok, [%addr];

    mov.u32 %d, %tid.x;
TEMBF_LOOP:
    setp.ge.u32 %p0, %d, %D;
    @%p0 bra TEMBF_END;
    mad.lo.u32 %u0, %tok, %D, %d;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pEmb, %off;
    ld.global.nc.f32 %v, [%addr];

    mad.lo.u32 %u0, %row, %D, %d;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pOut, %off;
    st.global.f32 [%addr], %v;

    add.u32 %d, %d, 256;
    bra TEMBF_LOOP;
TEMBF_END:
    ret;
}

.visible .entry train_embed_bwd(
    .param .u64 p_dOut,
    .param .u64 p_tokens,
    .param .u64 p_dEmb,
    .param .u32 p_M,
    .param .u32 p_D
) {
    .reg .u64 %pDO, %pTok, %pDE, %off, %addr;
    .reg .u32 %M, %D, %row, %d, %tok, %u0;
    .reg .f32 %v, %dummy;
    .reg .pred %p0;

    ld.param.u64 %pDO, [p_dOut];
    ld.param.u64 %pTok, [p_tokens];
    ld.param.u64 %pDE, [p_dEmb];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %D, [p_D];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra TEMBB_END;

    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %pTok, %off;
    ld.global.nc.u32 %tok, [%addr];

    mov.u32 %d, %tid.x;
TEMBB_LOOP:
    setp.ge.u32 %p0, %d, %D;
    @%p0 bra TEMBB_END;
    mad.lo.u32 %u0, %row, %D, %d;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pDO, %off;
    ld.global.nc.f32 %v, [%addr];

    mad.lo.u32 %u0, %tok, %D, %d;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pDE, %off;
    atom.global.add.f32 %dummy, [%addr], %v;

    add.u32 %d, %d, 256;
    bra TEMBB_LOOP;
TEMBB_END:
    ret;
}
`)
}

// train_rmsnorm_fwd & train_rmsnorm_bwd (256 threads = 8 warps per row)
func emitTrainRMSNormKernels(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_rmsnorm_fwd(
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_y,
    .param .u64 p_invRms,
    .param .u32 p_M,
    .param .u32 p_D,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 sRed[8];
    .reg .u64 %pX, %pW, %pY, %pInv, %off, %addr, %sBase, %rowOff;
    .reg .u32 %M, %D, %row, %tidx, %wid, %lane, %d;
    .reg .f32 %eps, %sum, %tmp, %xv, %wv, %inv, %fD;
    .reg .pred %p0;

    ld.param.u64 %pX, [p_x];
    ld.param.u64 %pW, [p_w];
    ld.param.u64 %pY, [p_y];
    ld.param.u64 %pInv, [p_invRms];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %D, [p_D];
    ld.param.f32 %eps, [p_eps];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra TRMSF_END;

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    mov.u64 %sBase, sRed;

    mul.wide.u32 %rowOff, %row, %D;
    shl.b64 %rowOff, %rowOff, 2;
    add.u64 %pX, %pX, %rowOff;
    add.u64 %pY, %pY, %rowOff;

    mov.f32 %sum, 0f00000000;
    mov.u32 %d, %tidx;
TRMSF_SUM:
    setp.ge.u32 %p0, %d, %D; @%p0 bra TRMSF_RED;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %pX, %off;
    ld.global.nc.f32 %xv, [%addr];
    fma.rn.f32 %sum, %xv, %xv, %sum;
    add.u32 %d, %d, 256;
    bra TRMSF_SUM;

TRMSF_RED:
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 st.shared.f32 [%addr], %sum;
    bar.sync 0;

    mov.f32 %sum, 0f00000000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 ld.shared.f32 %sum, [%addr];
    setp.eq.u32 %p0, %wid, 0;
    @!%p0 bra TRMSF_BCAST;
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0;
    @!%p0 bra TRMSF_BCAST;
    cvt.rn.f32.u32 %fD, %D;
    div.rn.f32 %sum, %sum, %fD;
    add.f32 %sum, %sum, %eps;
    rsqrt.approx.f32 %inv, %sum;
    // One Newton-Raphson step for full FP32 precision
    mul.f32 %tmp, %inv, %inv;
    mul.f32 %tmp, %tmp, %sum;
    sub.f32 %tmp, 0f40400000, %tmp; // 3.0 - x*inv^2
    mul.f32 %tmp, %tmp, 0f3f000000; // * 0.5
    mul.f32 %inv, %inv, %tmp;
    st.shared.f32 [%sBase], %inv;
    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %pInv, %off;
    st.global.f32 [%addr], %inv;

TRMSF_BCAST:
    bar.sync 0;
    ld.shared.f32 %inv, [%sBase];

    mov.u32 %d, %tidx;
TRMSF_WR:
    setp.ge.u32 %p0, %d, %D; @%p0 bra TRMSF_END;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %pX, %off; ld.global.nc.f32 %xv, [%addr];
    add.u64 %addr, %pW, %off; ld.global.nc.f32 %wv, [%addr];
    mul.f32 %tmp, %xv, %inv;
    mul.f32 %tmp, %tmp, %wv;
    add.u64 %addr, %pY, %off; st.global.f32 [%addr], %tmp;
    add.u32 %d, %d, 256;
    bra TRMSF_WR;
TRMSF_END:
    ret;
}

.visible .entry train_rmsnorm_bwd(
    .param .u64 p_dY,
    .param .u64 p_x,
    .param .u64 p_w,
    .param .u64 p_invRms,
    .param .u64 p_dX,
    .param .u64 p_dW,
    .param .u32 p_M,
    .param .u32 p_D,
    .param .u32 p_addDX
) {
    .shared .align 16 .f32 sRed[8];
    .reg .u64 %pDY, %pX, %pW, %pInv, %pDX, %pDW, %off, %addr, %sBase, %rowOff;
    .reg .u32 %M, %D, %addDX, %row, %tidx, %wid, %lane, %d;
    .reg .f32 %dot, %tmp, %dyv, %xv, %wv, %inv, %coeff, %fD, %dxv, %old, %dwv, %dummy;
    .reg .pred %p0, %pAdd;

    ld.param.u64 %pDY, [p_dY];
    ld.param.u64 %pX, [p_x];
    ld.param.u64 %pW, [p_w];
    ld.param.u64 %pInv, [p_invRms];
    ld.param.u64 %pDX, [p_dX];
    ld.param.u64 %pDW, [p_dW];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %D, [p_D];
    ld.param.u32 %addDX, [p_addDX];
    setp.ne.u32 %pAdd, %addDX, 0;

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %M;
    @%p0 bra TRMSB_END;

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    mov.u64 %sBase, sRed;

    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %pInv, %off;
    ld.global.nc.f32 %inv, [%addr];

    mul.wide.u32 %rowOff, %row, %D;
    shl.b64 %rowOff, %rowOff, 2;
    add.u64 %pDY, %pDY, %rowOff;
    add.u64 %pX, %pX, %rowOff;
    add.u64 %pDX, %pDX, %rowOff;

    mov.f32 %dot, 0f00000000;
    mov.u32 %d, %tidx;
TRMSB_DOT:
    setp.ge.u32 %p0, %d, %D; @%p0 bra TRMSB_RED;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %pDY, %off; ld.global.nc.f32 %dyv, [%addr];
    add.u64 %addr, %pX, %off;  ld.global.nc.f32 %xv, [%addr];
    add.u64 %addr, %pW, %off;  ld.global.nc.f32 %wv, [%addr];
    mul.f32 %tmp, %dyv, %wv;
    fma.rn.f32 %dot, %tmp, %xv, %dot;
    add.u32 %d, %d, 256;
    bra TRMSB_DOT;

TRMSB_RED:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 st.shared.f32 [%addr], %dot;
    bar.sync 0;

    mov.f32 %dot, 0f00000000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 ld.shared.f32 %dot, [%addr];
    setp.eq.u32 %p0, %wid, 0;
    @!%p0 bra TRMSB_BCAST;
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0;
    @!%p0 bra TRMSB_BCAST;
    cvt.rn.f32.u32 %fD, %D;
    mul.f32 %tmp, %inv, %inv;
    mul.f32 %tmp, %tmp, %inv; // inv^3
    mul.f32 %coeff, %dot, %tmp;
    div.rn.f32 %coeff, %coeff, %fD;
    st.shared.f32 [%sBase], %coeff;

TRMSB_BCAST:
    bar.sync 0;
    ld.shared.f32 %coeff, [%sBase];

    mov.u32 %d, %tidx;
TRMSB_WR:
    setp.ge.u32 %p0, %d, %D; @%p0 bra TRMSB_END;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %pDY, %off; ld.global.nc.f32 %dyv, [%addr];
    add.u64 %addr, %pX, %off;  ld.global.nc.f32 %xv, [%addr];
    add.u64 %addr, %pW, %off;  ld.global.nc.f32 %wv, [%addr];

    mul.f32 %tmp, %dyv, %wv;
    mul.f32 %dxv, %tmp, %inv;
    neg.f32 %tmp, %coeff;
    fma.rn.f32 %dxv, %xv, %tmp, %dxv;

    add.u64 %addr, %pDX, %off;
    @%pAdd ld.global.f32 %old, [%addr];
    @%pAdd add.f32 %dxv, %dxv, %old;
    st.global.f32 [%addr], %dxv;

    mul.f32 %dwv, %dyv, %xv;
    mul.f32 %dwv, %dwv, %inv;
    add.u64 %addr, %pDW, %off;
    atom.global.add.f32 %dummy, [%addr], %dwv;

    add.u32 %d, %d, 256;
    bra TRMSB_WR;
TRMSB_END:
    ret;
}
`)
}

// train_add_f32: dst[i] += src[i]
func emitTrainAddKernel(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_add_f32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_N
) {
    .reg .u64 %pD, %pS, %off, %addr;
    .reg .u32 %N, %i, %u0, %u1, %tidx;
    .reg .f32 %a, %b;
    .reg .pred %p0;

    ld.param.u64 %pD, [p_dst];
    ld.param.u64 %pS, [p_src];
    ld.param.u32 %N, [p_N];

    mov.u32 %u0, %ctaid.x;
    mov.u32 %u1, %ntid.x;
    mov.u32 %tidx, %tid.x;
    mad.lo.u32 %i, %u0, %u1, %tidx;
    setp.ge.u32 %p0, %i, %N;
    @%p0 bra TADD_END;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pD, %off; ld.global.f32 %a, [%addr];
    add.u64 %addr, %pS, %off; ld.global.nc.f32 %b, [%addr];
    add.f32 %a, %a, %b;
    add.u64 %addr, %pD, %off; st.global.f32 [%addr], %a;
TADD_END:
    ret;
}
`)
}

// train_rope_f32: In-place RoPE forward (sign=+1) and backward (sign=-1) for [B*T, nHeads*headDim].
// Grid: (nHeads, B*T, 1), Block: (128, 1, 1).
func emitTrainRoPEKernel(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_rope_f32(
    .param .u64 p_x,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_seqLen,
    .param .u32 p_nHeads,
    .param .u32 p_headDim,
    .param .u32 p_neox,
    .param .f32 p_sign
) {
    .reg .u64 %pX, %pCos, %pSin, %off, %addr, %hBase, %tOff;
    .reg .u32 %seqLen, %nHeads, %hd, %half, %neox, %h, %row, %pos, %i, %u0, %u1;
    .reg .f32 %sign, %cVal, %sVal, %v0, %v1, %y0, %y1, %ns;
    .reg .pred %p0, %pNeoX;

    ld.param.u64 %pX, [p_x];
    ld.param.u64 %pCos, [p_cos];
    ld.param.u64 %pSin, [p_sin];
    ld.param.u32 %seqLen, [p_seqLen];
    ld.param.u32 %nHeads, [p_nHeads];
    ld.param.u32 %hd, [p_headDim];
    ld.param.u32 %neox, [p_neox];
    ld.param.f32 %sign, [p_sign];

    mov.u32 %h, %ctaid.x;
    mov.u32 %row, %ctaid.y;
    shr.u32 %half, %hd, 1;
    setp.ne.u32 %pNeoX, %neox, 0;

    rem.u32 %pos, %row, %seqLen;
    mul.wide.u32 %tOff, %pos, %half;
    shl.b64 %tOff, %tOff, 2;
    add.u64 %pCos, %pCos, %tOff;
    add.u64 %pSin, %pSin, %tOff;

    mul.lo.u32 %u0, %nHeads, %hd;
    mad.lo.u32 %u0, %row, %u0, 0;
    mad.lo.u32 %u0, %h, %hd, %u0;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %hBase, %pX, %off;

    mov.u32 %i, %tid.x;
TROPE_L:
    setp.ge.u32 %p0, %i, %half; @%p0 bra TROPE_END;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pCos, %off; ld.global.nc.f32 %cVal, [%addr];
    add.u64 %addr, %pSin, %off; ld.global.nc.f32 %sVal, [%addr];
    mul.f32 %sVal, %sVal, %sign;

    shl.b32 %u0, %i, 1; add.u32 %u1, %u0, 1;
    @%pNeoX mov.u32 %u0, %i;
    @%pNeoX add.u32 %u1, %i, %half;

    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %hBase, %off; ld.global.f32 %v0, [%addr];
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %hBase, %off; ld.global.f32 %v1, [%addr];

    neg.f32 %ns, %sVal;
    mul.f32 %y0, %v0, %cVal; fma.rn.f32 %y0, %v1, %ns, %y0;
    mul.f32 %y1, %v0, %sVal; fma.rn.f32 %y1, %v1, %cVal, %y1;

    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %hBase, %off; st.global.f32 [%addr], %y0;
    mul.wide.u32 %off, %u1, 4; add.u64 %addr, %hBase, %off; st.global.f32 [%addr], %y1;

    add.u32 %i, %i, 128;
    bra TROPE_L;
TROPE_END:
    ret;
}
`)
}

// train_attn_causal_fwd & train_attn_causal_bwd:
// Memory-O(T) FlashAttention-style causal GQA forward + backward (supports any headDim <= 256!).
// Forward saves O[B, T, nH, hd] and log-sum-exp L[B, T, nH] = m + log(l).
// Backward recomputes P_ij = exp(S_ij - L_i) with zero [T, T] buffer and accumulates dK, dV via atomicAdd.
// Grid: (T, B * nH, 1), Block: (32, 1, 1) (1 warp per (b, h, qPos)).
func emitTrainAttnKernels(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_attn_causal_fwd(
    .param .u64 p_Q,
    .param .u64 p_K,
    .param .u64 p_V,
    .param .u64 p_O,
    .param .u64 p_L,
    .param .u32 p_B,
    .param .u32 p_T,
    .param .u32 p_nH,
    .param .u32 p_nKVH,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .align 16 .f32 sQ[256];
    .shared .align 16 .f32 sO[256];

    .reg .u64 %pQ, %pK, %pV, %pO, %pL, %sQBase, %sOBase, %qPtr, %oPtr, %kPtr, %vPtr, %off, %addr;
    .reg .u32 %B, %T, %nH, %nKVH, %hd, %qPos, %bh, %bIdx, %h, %kvH, %gqa, %lane, %d, %kPos;
    .reg .u32 %qStride, %kvStride, %rowIdx, %u0;
    .reg .f32 %scale, %m, %l, %dot, %tmp, %mNew, %alpha, %pVal, %qv, %kv, %vv, %ov, %invL, %lse;
    .reg .pred %p0;

    ld.param.u64 %pQ, [p_Q];
    ld.param.u64 %pK, [p_K];
    ld.param.u64 %pV, [p_V];
    ld.param.u64 %pO, [p_O];
    ld.param.u64 %pL, [p_L];
    ld.param.u32 %B, [p_B];
    ld.param.u32 %T, [p_T];
    ld.param.u32 %nH, [p_nH];
    ld.param.u32 %nKVH, [p_nKVH];
    ld.param.u32 %hd, [p_hd];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %qPos, %ctaid.x;
    mov.u32 %bh, %ctaid.y;
    mov.u32 %lane, %tid.x;
    div.u32 %bIdx, %bh, %nH;
    rem.u32 %h, %bh, %nH;
    div.u32 %gqa, %nH, %nKVH;
    div.u32 %kvH, %h, %gqa;

    mul.lo.u32 %qStride, %nH, %hd;
    mul.lo.u32 %kvStride, %nKVH, %hd;

    mov.u64 %sQBase, sQ;
    mov.u64 %sOBase, sO;

    // Load Q[bIdx, qPos, h, :] into sQ, zero sO
    mad.lo.u32 %rowIdx, %bIdx, %T, %qPos;
    mul.lo.u32 %u0, %rowIdx, %qStride;
    mad.lo.u32 %u0, %h, %hd, %u0;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %qPtr, %pQ, %off;
    add.u64 %oPtr, %pO, %off;

    mov.u32 %d, %lane;
TAF_LDQ:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra TAF_INIT;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %qPtr, %off; ld.global.nc.f32 %qv, [%addr];
    add.u64 %addr, %sQBase, %off; st.shared.f32 [%addr], %qv;
    add.u64 %addr, %sOBase, %off; st.shared.f32 [%addr], 0f00000000;
    add.u32 %d, %d, 32;
    bra TAF_LDQ;

TAF_INIT:
    bar.warp.sync 0xffffffff;
    mov.f32 %m, 0fff800000; // -Inf
    mov.f32 %l, 0f00000000;

    // Base K/V pointer for batch bIdx, head kvH, kPos=0
    mul.lo.u32 %u0, %bIdx, %T;
    mul.lo.u32 %u0, %u0, %kvStride;
    mad.lo.u32 %u0, %kvH, %hd, %u0;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %kPtr, %pK, %off;
    add.u64 %vPtr, %pV, %off;

    mov.u32 %kPos, 0;
TAF_KLOOP:
    setp.gt.u32 %p0, %kPos, %qPos; @%p0 bra TAF_FIN;

    mov.f32 %dot, 0f00000000;
    mov.u32 %d, %lane;
TAF_DOT:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra TAF_RED;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %sQBase, %off; ld.shared.f32 %qv, [%addr];
    add.u64 %addr, %kPtr, %off;   ld.global.nc.f32 %kv, [%addr];
    fma.rn.f32 %dot, %qv, %kv, %dot;
    add.u32 %d, %d, 32;
    bra TAF_DOT;

TAF_RED:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`    mul.f32 %dot, %dot, %scale;
    max.f32 %mNew, %m, %dot;
    // alpha = exp(m - mNew) = exp2((m - mNew) * log2(e))
    sub.f32 %tmp, %m, %mNew;
    mul.f32 %tmp, %tmp, 0f3fb8aa3b;
    ex2.approx.f32 %alpha, %tmp;
    // pVal = exp(dot - mNew)
    sub.f32 %tmp, %dot, %mNew;
    mul.f32 %tmp, %tmp, 0f3fb8aa3b;
    ex2.approx.f32 %pVal, %tmp;
    fma.rn.f32 %l, %l, %alpha, %pVal;
    mov.f32 %m, %mNew;

    mov.u32 %d, %lane;
TAF_ACC:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra TAF_KNEXT;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %sOBase, %off; ld.shared.f32 %ov, [%addr];
    add.u64 %addr, %vPtr, %off;   ld.global.nc.f32 %vv, [%addr];
    mul.f32 %ov, %ov, %alpha;
    fma.rn.f32 %ov, %pVal, %vv, %ov;
    add.u64 %addr, %sOBase, %off; st.shared.f32 [%addr], %ov;
    add.u32 %d, %d, 32;
    bra TAF_ACC;

TAF_KNEXT:
    mul.wide.u32 %off, %kvStride, 4;
    add.u64 %kPtr, %kPtr, %off;
    add.u64 %vPtr, %vPtr, %off;
    add.u32 %kPos, %kPos, 1;
    bra TAF_KLOOP;

TAF_FIN:
    rcp.rn.f32 %invL, %l;
    mov.u32 %d, %lane;
TAF_STO:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra TAF_STL;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %sOBase, %off; ld.shared.f32 %ov, [%addr];
    mul.f32 %ov, %ov, %invL;
    add.u64 %addr, %oPtr, %off; st.global.f32 [%addr], %ov;
    add.u32 %d, %d, 32;
    bra TAF_STO;

TAF_STL:
    setp.ne.u32 %p0, %lane, 0; @%p0 bra TAF_END;
    // L = m + ln(l) = m + log2(l) * ln(2)
    lg2.approx.f32 %tmp, %l;
    fma.rn.f32 %lse, %tmp, 0f3f317218, %m;
    mad.lo.u32 %u0, %rowIdx, %nH, %h;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pL, %off;
    st.global.f32 [%addr], %lse;
TAF_END:
    ret;
}

.visible .entry train_attn_causal_bwd(
    .param .u64 p_Q,
    .param .u64 p_K,
    .param .u64 p_V,
    .param .u64 p_O,
    .param .u64 p_L,
    .param .u64 p_dO,
    .param .u64 p_dQ,
    .param .u64 p_dK,
    .param .u64 p_dV,
    .param .u32 p_B,
    .param .u32 p_T,
    .param .u32 p_nH,
    .param .u32 p_nKVH,
    .param .u32 p_hd,
    .param .f32 p_scale
) {
    .shared .align 16 .f32 sQ[256];
    .shared .align 16 .f32 sDO[256];
    .shared .align 16 .f32 sDQ[256];

    .reg .u64 %pQ, %pK, %pV, %pO, %pL, %pDO, %pDQ, %pDK, %pDV;
    .reg .u64 %sQBase, %sDOBase, %sDQBase, %qPtr, %oPtr, %doPtr, %dqPtr, %kPtr, %vPtr, %dkPtr, %dvPtr;
    .reg .u64 %off, %addr;
    .reg .u32 %B, %T, %nH, %nKVH, %hd, %qPos, %bh, %bIdx, %h, %kvH, %gqa, %lane, %d, %kPos;
    .reg .u32 %qStride, %kvStride, %rowIdx, %u0;
    .reg .f32 %scale, %Di, %Li, %dot, %dp, %pVal, %ds, %tmp, %qv, %kv, %vv, %ov, %dov, %dqv, %dummy;
    .reg .pred %p0;

    ld.param.u64 %pQ, [p_Q];
    ld.param.u64 %pK, [p_K];
    ld.param.u64 %pV, [p_V];
    ld.param.u64 %pO, [p_O];
    ld.param.u64 %pL, [p_L];
    ld.param.u64 %pDO, [p_dO];
    ld.param.u64 %pDQ, [p_dQ];
    ld.param.u64 %pDK, [p_dK];
    ld.param.u64 %pDV, [p_dV];
    ld.param.u32 %B, [p_B];
    ld.param.u32 %T, [p_T];
    ld.param.u32 %nH, [p_nH];
    ld.param.u32 %nKVH, [p_nKVH];
    ld.param.u32 %hd, [p_hd];
    ld.param.f32 %scale, [p_scale];

    mov.u32 %qPos, %ctaid.x;
    mov.u32 %bh, %ctaid.y;
    mov.u32 %lane, %tid.x;
    div.u32 %bIdx, %bh, %nH;
    rem.u32 %h, %bh, %nH;
    div.u32 %gqa, %nH, %nKVH;
    div.u32 %kvH, %h, %gqa;

    mul.lo.u32 %qStride, %nH, %hd;
    mul.lo.u32 %kvStride, %nKVH, %hd;

    mov.u64 %sQBase, sQ;
    mov.u64 %sDOBase, sDO;
    mov.u64 %sDQBase, sDQ;

    mad.lo.u32 %rowIdx, %bIdx, %T, %qPos;
    mul.lo.u32 %u0, %rowIdx, %qStride;
    mad.lo.u32 %u0, %h, %hd, %u0;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %qPtr, %pQ, %off;
    add.u64 %oPtr, %pO, %off;
    add.u64 %doPtr, %pDO, %off;
    add.u64 %dqPtr, %pDQ, %off;

    // Load Q, dO into SMEM, zero sDQ, and compute Di = sum_d (dO[d] * O[d])
    mov.f32 %Di, 0f00000000;
    mov.u32 %d, %lane;
TAB_LD:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra TAB_RED_D;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %qPtr, %off;  ld.global.nc.f32 %qv, [%addr];
    add.u64 %addr, %doPtr, %off; ld.global.nc.f32 %dov, [%addr];
    add.u64 %addr, %oPtr, %off;  ld.global.nc.f32 %ov, [%addr];
    add.u64 %addr, %sQBase, %off;  st.shared.f32 [%addr], %qv;
    add.u64 %addr, %sDOBase, %off; st.shared.f32 [%addr], %dov;
    add.u64 %addr, %sDQBase, %off; st.shared.f32 [%addr], 0f00000000;
    fma.rn.f32 %Di, %dov, %ov, %Di;
    add.u32 %d, %d, 32;
    bra TAB_LD;

TAB_RED_D:
`)
	warpReduceSumF32(b, "%Di", "%tmp")
	b.WriteString(`    bar.warp.sync 0xffffffff;
    mad.lo.u32 %u0, %rowIdx, %nH, %h;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pL, %off;
    ld.global.nc.f32 %Li, [%addr];

    // Base K, V, dK, dV pointers for batch bIdx, head kvH, kPos=0
    mul.lo.u32 %u0, %bIdx, %T;
    mul.lo.u32 %u0, %u0, %kvStride;
    mad.lo.u32 %u0, %kvH, %hd, %u0;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %kPtr, %pK, %off;
    add.u64 %vPtr, %pV, %off;
    add.u64 %dkPtr, %pDK, %off;
    add.u64 %dvPtr, %pDV, %off;

    mov.u32 %kPos, 0;
TAB_KLOOP:
    setp.gt.u32 %p0, %kPos, %qPos; @%p0 bra TAB_STDQ;

    mov.f32 %dot, 0f00000000;
    mov.f32 %dp, 0f00000000;
    mov.u32 %d, %lane;
TAB_DOTS:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra TAB_REDS;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %sQBase, %off;  ld.shared.f32 %qv, [%addr];
    add.u64 %addr, %sDOBase, %off; ld.shared.f32 %dov, [%addr];
    add.u64 %addr, %kPtr, %off;    ld.global.nc.f32 %kv, [%addr];
    add.u64 %addr, %vPtr, %off;    ld.global.nc.f32 %vv, [%addr];
    fma.rn.f32 %dot, %qv, %kv, %dot;
    fma.rn.f32 %dp, %dov, %vv, %dp;
    add.u32 %d, %d, 32;
    bra TAB_DOTS;

TAB_REDS:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	warpReduceSumF32(b, "%dp", "%tmp")
	b.WriteString(`    mul.f32 %dot, %dot, %scale;
    sub.f32 %tmp, %dot, %Li;
    mul.f32 %tmp, %tmp, 0f3fb8aa3b;
    ex2.approx.f32 %pVal, %tmp;
    sub.f32 %tmp, %dp, %Di;
    mul.f32 %ds, %pVal, %tmp;
    mul.f32 %ds, %ds, %scale;

    mov.u32 %d, %lane;
TAB_UPD:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra TAB_KNEXT;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %sQBase, %off;  ld.shared.f32 %qv, [%addr];
    add.u64 %addr, %sDOBase, %off; ld.shared.f32 %dov, [%addr];
    add.u64 %addr, %sDQBase, %off; ld.shared.f32 %dqv, [%addr];
    add.u64 %addr, %kPtr, %off;    ld.global.nc.f32 %kv, [%addr];

    fma.rn.f32 %dqv, %ds, %kv, %dqv;
    add.u64 %addr, %sDQBase, %off; st.shared.f32 [%addr], %dqv;

    mul.f32 %tmp, %ds, %qv;
    add.u64 %addr, %dkPtr, %off; atom.global.add.f32 %dummy, [%addr], %tmp;

    mul.f32 %tmp, %pVal, %dov;
    add.u64 %addr, %dvPtr, %off; atom.global.add.f32 %dummy, [%addr], %tmp;

    add.u32 %d, %d, 32;
    bra TAB_UPD;

TAB_KNEXT:
    mul.wide.u32 %off, %kvStride, 4;
    add.u64 %kPtr, %kPtr, %off;
    add.u64 %vPtr, %vPtr, %off;
    add.u64 %dkPtr, %dkPtr, %off;
    add.u64 %dvPtr, %dvPtr, %off;
    add.u32 %kPos, %kPos, 1;
    bra TAB_KLOOP;

TAB_STDQ:
    mov.u32 %d, %lane;
TAB_WRQ:
    setp.ge.u32 %p0, %d, %hd; @%p0 bra TAB_END;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %sDQBase, %off; ld.shared.f32 %dqv, [%addr];
    add.u64 %addr, %dqPtr, %off;   st.global.f32 [%addr], %dqv;
    add.u32 %d, %d, 32;
    bra TAB_WRQ;
TAB_END:
    ret;
}
`)
}

// train_swiglu_fwd & train_swiglu_bwd
func emitTrainSwiGLUKernels(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_swiglu_fwd(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .reg .u64 %pG, %pU, %pO, %off, %addr;
    .reg .u32 %N, %i, %u0, %u1, %tidx;
    .reg .f32 %g, %u, %sig, %tmp, %y;
    .reg .pred %p0;

    ld.param.u64 %pG, [p_gate];
    ld.param.u64 %pU, [p_up];
    ld.param.u64 %pO, [p_out];
    ld.param.u32 %N, [p_N];

    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ntid.x; mov.u32 %tidx, %tid.x;
    mad.lo.u32 %i, %u0, %u1, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra TSWF_END;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pG, %off; ld.global.nc.f32 %g, [%addr];
    add.u64 %addr, %pU, %off; ld.global.nc.f32 %u, [%addr];

    mul.f32 %tmp, %g, 0fbfb8aa3b; // -g * log2(e)
    ex2.approx.f32 %tmp, %tmp;
    add.f32 %tmp, %tmp, 0f3f800000;
    rcp.rn.f32 %sig, %tmp;
    mul.f32 %y, %g, %sig;
    mul.f32 %y, %y, %u;

    add.u64 %addr, %pO, %off; st.global.f32 [%addr], %y;
TSWF_END:
    ret;
}

.visible .entry train_swiglu_bwd(
    .param .u64 p_dOut,
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_dGate,
    .param .u64 p_dUp,
    .param .u32 p_N
) {
    .reg .u64 %pDO, %pG, %pU, %pDG, %pDU, %off, %addr;
    .reg .u32 %N, %i, %u0, %u1, %tidx;
    .reg .f32 %do, %g, %u, %sig, %silu, %tmp, %dg, %du;
    .reg .pred %p0;

    ld.param.u64 %pDO, [p_dOut];
    ld.param.u64 %pG, [p_gate];
    ld.param.u64 %pU, [p_up];
    ld.param.u64 %pDG, [p_dGate];
    ld.param.u64 %pDU, [p_dUp];
    ld.param.u32 %N, [p_N];

    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ntid.x; mov.u32 %tidx, %tid.x;
    mad.lo.u32 %i, %u0, %u1, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra TSWB_END;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pDO, %off; ld.global.nc.f32 %do, [%addr];
    add.u64 %addr, %pG, %off;  ld.global.nc.f32 %g, [%addr];
    add.u64 %addr, %pU, %off;  ld.global.nc.f32 %u, [%addr];

    mul.f32 %tmp, %g, 0fbfb8aa3b; // -g * log2(e)
    ex2.approx.f32 %tmp, %tmp;
    add.f32 %tmp, %tmp, 0f3f800000;
    rcp.rn.f32 %sig, %tmp;
    mul.f32 %silu, %g, %sig;

    // dUp = dOut * silu(g)
    mul.f32 %du, %do, %silu;
    // dGate = dOut * u * sig * (1 + g * (1 - sig))
    sub.f32 %tmp, 0f3f800000, %sig;
    fma.rn.f32 %tmp, %g, %tmp, 0f3f800000;
    mul.f32 %tmp, %tmp, %sig;
    mul.f32 %dg, %do, %u;
    mul.f32 %dg, %dg, %tmp;

    add.u64 %addr, %pDG, %off; st.global.f32 [%addr], %dg;
    add.u64 %addr, %pDU, %off; st.global.f32 [%addr], %du;
TSWB_END:
    ret;
}
`)
}

// train_cross_entropy_fwd_bwd: Fused online-softmax Cross-Entropy loss + in-place dLogits!
// Grid: (M, 1, 1), Block: (256, 1, 1).
func emitTrainCrossEntropyKernel(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_cross_entropy_fwd_bwd(
    .param .u64 p_logits,
    .param .u64 p_targets,
    .param .u64 p_dLogits,
    .param .u64 p_loss,
    .param .u32 p_M,
    .param .u32 p_V,
    .param .f32 p_invCount
) {
    .shared .align 16 .f32 sRed[8];
    .reg .u64 %pLog, %pTgt, %pDL, %pLoss, %off, %addr, %sBase, %rowOff;
    .reg .u32 %M, %V, %row, %tidx, %wid, %lane, %v, %tgtU;
    .reg .s32 %tgt;
    .reg .f32 %invCnt, %mx, %sum, %tmp, %lv, %invSum, %prob, %lse, %lossVal, %tgtLogit;
    .reg .pred %p0, %pIgn;

    ld.param.u64 %pLog, [p_logits];
    ld.param.u64 %pTgt, [p_targets];
    ld.param.u64 %pDL, [p_dLogits];
    ld.param.u64 %pLoss, [p_loss];
    ld.param.u32 %M, [p_M];
    ld.param.u32 %V, [p_V];
    ld.param.f32 %invCnt, [p_invCount];

    mov.u32 %row, %ctaid.x;
    setp.ge.u32 %p0, %row, %M; @%p0 bra TCE_END;

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    mov.u64 %sBase, sRed;

    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %pTgt, %off;
    ld.global.nc.s32 %tgt, [%addr];

    mul.wide.u32 %rowOff, %row, %V;
    shl.b64 %rowOff, %rowOff, 2;
    add.u64 %pLog, %pLog, %rowOff;
    add.u64 %pDL, %pDL, %rowOff;

    // Ignored token (target < 0): zero dLogits and loss
    setp.lt.s32 %pIgn, %tgt, 0;
    @!%pIgn bra TCE_PASS1;
    mov.u32 %v, %tidx;
TCE_ZLOOP:
    setp.ge.u32 %p0, %v, %V; @%p0 bra TCE_ZLOSS;
    mul.wide.u32 %off, %v, 4;
    add.u64 %addr, %pDL, %off;
    st.global.f32 [%addr], 0f00000000;
    add.u32 %v, %v, 256;
    bra TCE_ZLOOP;
TCE_ZLOSS:
    setp.eq.u32 %p0, %tidx, 0;
    @%p0 mul.wide.u32 %off, %row, 4;
    @%p0 add.u64 %addr, %pLoss, %off;
    @%p0 st.global.f32 [%addr], 0f00000000;
    bra TCE_END;

TCE_PASS1:
    mov.b32 %tgtU, %tgt;
    // Pass 1: max logit
    mov.f32 %mx, 0fff800000;
    mov.u32 %v, %tidx;
TCE_MAXL:
    setp.ge.u32 %p0, %v, %V; @%p0 bra TCE_MAXRED;
    mul.wide.u32 %off, %v, 4;
    add.u64 %addr, %pLog, %off; ld.global.nc.f32 %lv, [%addr];
    max.f32 %mx, %mx, %lv;
    add.u32 %v, %v, 256;
    bra TCE_MAXL;

TCE_MAXRED:
`)
	warpReduceMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 st.shared.f32 [%addr], %mx;
    bar.sync 0;

    mov.f32 %mx, 0fff800000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 ld.shared.f32 %mx, [%addr];
    setp.eq.u32 %p0, %wid, 0;
    @!%p0 bra TCE_MAXBCAST;
`)
	warpReduceMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0;
    @%p0 st.shared.f32 [%sBase], %mx;
TCE_MAXBCAST:
    bar.sync 0;
    ld.shared.f32 %mx, [%sBase];

    // Pass 2: sum exp(logit - mx)
    mov.f32 %sum, 0f00000000;
    mov.u32 %v, %tidx;
TCE_SUML:
    setp.ge.u32 %p0, %v, %V; @%p0 bra TCE_SUMRED;
    mul.wide.u32 %off, %v, 4;
    add.u64 %addr, %pLog, %off; ld.global.nc.f32 %lv, [%addr];
    sub.f32 %tmp, %lv, %mx;
    mul.f32 %tmp, %tmp, 0f3fb8aa3b;
    ex2.approx.f32 %tmp, %tmp;
    add.f32 %sum, %sum, %tmp;
    add.u32 %v, %v, 256;
    bra TCE_SUML;

TCE_SUMRED:
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 st.shared.f32 [%addr], %sum;
    bar.sync 0;

    mov.f32 %sum, 0f00000000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 ld.shared.f32 %sum, [%addr];
    setp.eq.u32 %p0, %wid, 0;
    @!%p0 bra TCE_SUMBCAST;
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0;
    @!%p0 bra TCE_SUMBCAST;
    st.shared.f32 [%sBase], %sum;
    // Compute NLL loss = mx + ln(sum) - logits[tgt]
    lg2.approx.f32 %tmp, %sum;
    fma.rn.f32 %lse, %tmp, 0f3f317218, %mx;
    mul.wide.u32 %off, %tgtU, 4;
    add.u64 %addr, %pLog, %off; ld.global.nc.f32 %tgtLogit, [%addr];
    sub.f32 %lossVal, %lse, %tgtLogit;
    mul.wide.u32 %off, %row, 4;
    add.u64 %addr, %pLoss, %off; st.global.f32 [%addr], %lossVal;

TCE_SUMBCAST:
    bar.sync 0;
    ld.shared.f32 %sum, [%sBase];
    rcp.rn.f32 %invSum, %sum;

    // Pass 3: dLogits[v] = (softmax[v] - 1_{v==tgt}) * invCount
    mov.u32 %v, %tidx;
TCE_DL:
    setp.ge.u32 %p0, %v, %V; @%p0 bra TCE_END;
    mul.wide.u32 %off, %v, 4;
    add.u64 %addr, %pLog, %off; ld.global.nc.f32 %lv, [%addr];
    sub.f32 %tmp, %lv, %mx;
    mul.f32 %tmp, %tmp, 0f3fb8aa3b;
    ex2.approx.f32 %prob, %tmp;
    mul.f32 %prob, %prob, %invSum;
    setp.eq.u32 %p0, %v, %tgtU;
    @%p0 sub.f32 %prob, %prob, 0f3f800000;
    mul.f32 %prob, %prob, %invCnt;
    add.u64 %addr, %pDL, %off; st.global.f32 [%addr], %prob;
    add.u32 %v, %v, 256;
    bra TCE_DL;
TCE_END:
    ret;
}
`)
}

// train_grad_norm_sq & train_adamw_step
func emitTrainOptimizerKernels(b *strings.Builder) {
	b.WriteString(`
.visible .entry train_grad_norm_sq(
    .param .u64 p_g,
    .param .u64 p_out,
    .param .u32 p_N
) {
    .shared .align 16 .f32 sRed[8];
    .reg .u64 %pG, %pOut, %off, %addr, %sBase;
    .reg .u32 %N, %N4, %tidx, %wid, %lane, %i, %stride, %u0, %u1;
    .reg .f32 %sum, %v0, %v1, %v2, %v3, %tmp;
    .reg .pred %p0;

    ld.param.u64 %pG, [p_g];
    ld.param.u64 %pOut, [p_out];
    ld.param.u32 %N, [p_N];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    mov.u64 %sBase, sRed;

    shr.u32 %N4, %N, 2;
    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ntid.x;
    mad.lo.u32 %i, %u0, %u1, %tidx;
    mov.u32 %u0, %nctaid.x;
    mul.lo.u32 %stride, %u0, %u1;

    mov.f32 %sum, 0f00000000;
TGN_V4:
    setp.ge.u32 %p0, %i, %N4; @%p0 bra TGN_TAIL;
    mul.wide.u32 %off, %i, 16;
    add.u64 %addr, %pG, %off; ld.global.nc.v4.f32 {%v0, %v1, %v2, %v3}, [%addr];
    fma.rn.f32 %sum, %v0, %v0, %sum;
    fma.rn.f32 %sum, %v1, %v1, %sum;
    fma.rn.f32 %sum, %v2, %v2, %sum;
    fma.rn.f32 %sum, %v3, %v3, %sum;
    add.u32 %i, %i, %stride;
    bra TGN_V4;

TGN_TAIL:
    mov.u32 %u0, %ctaid.x; or.b32 %u0, %u0, %tidx;
    setp.ne.u32 %p0, %u0, 0; @%p0 bra TGN_RED;
    shl.b32 %i, %N4, 2;
TGN_TL:
    setp.ge.u32 %p0, %i, %N; @%p0 bra TGN_RED;
    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pG, %off; ld.global.nc.f32 %v0, [%addr];
    fma.rn.f32 %sum, %v0, %v0, %sum;
    add.u32 %i, %i, 1;
    bra TGN_TL;

TGN_RED:
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 st.shared.f32 [%addr], %sum;
    bar.sync 0;

    mov.f32 %sum, 0f00000000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4;
    @%p0 add.u64 %addr, %sBase, %off;
    @%p0 ld.shared.f32 %sum, [%addr];
    setp.eq.u32 %p0, %wid, 0;
    @!%p0 bra TGN_END;
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0;
    @%p0 red.global.add.f32 [%pOut], %sum;
TGN_END:
    ret;
}

.visible .entry train_adamw_step(
    .param .u64 p_w,
    .param .u64 p_g,
    .param .u64 p_m,
    .param .u64 p_v,
    .param .u32 p_N,
    .param .f32 p_lr,
    .param .f32 p_beta1,
    .param .f32 p_beta2,
    .param .f32 p_eps,
    .param .f32 p_wd,
    .param .f32 p_bc1Inv,
    .param .f32 p_bc2Inv,
    .param .f32 p_gScale
) {
    .reg .u64 %pW, %pG, %pM, %pV, %off, %addr;
    .reg .u32 %N, %i, %u0, %u1, %tidx;
    .reg .f32 %lr, %b1, %b2, %eps, %wd, %bc1, %bc2, %gs;
    .reg .f32 %w, %g, %m, %v, %om1, %om2, %mh, %vh, %denom, %step;
    .reg .pred %p0;

    ld.param.u64 %pW, [p_w];
    ld.param.u64 %pG, [p_g];
    ld.param.u64 %pM, [p_m];
    ld.param.u64 %pV, [p_v];
    ld.param.u32 %N, [p_N];
    ld.param.f32 %lr, [p_lr];
    ld.param.f32 %b1, [p_beta1];
    ld.param.f32 %b2, [p_beta2];
    ld.param.f32 %eps, [p_eps];
    ld.param.f32 %wd, [p_wd];
    ld.param.f32 %bc1, [p_bc1Inv];
    ld.param.f32 %bc2, [p_bc2Inv];
    ld.param.f32 %gs, [p_gScale];

    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ntid.x; mov.u32 %tidx, %tid.x;
    mad.lo.u32 %i, %u0, %u1, %tidx;
    setp.ge.u32 %p0, %i, %N; @%p0 bra TAW_END;

    mul.wide.u32 %off, %i, 4;
    add.u64 %addr, %pW, %off; ld.global.f32 %w, [%addr];
    add.u64 %addr, %pG, %off; ld.global.f32 %g, [%addr];
    add.u64 %addr, %pM, %off; ld.global.f32 %m, [%addr];
    add.u64 %addr, %pV, %off; ld.global.f32 %v, [%addr];

    mul.f32 %g, %g, %gs;
    sub.f32 %om1, 0f3f800000, %b1;
    sub.f32 %om2, 0f3f800000, %b2;

    mul.f32 %m, %m, %b1; fma.rn.f32 %m, %om1, %g, %m;
    mul.f32 %v, %v, %b2; mul.f32 %step, %g, %g; fma.rn.f32 %v, %om2, %step, %v;

    add.u64 %addr, %pM, %off; st.global.f32 [%addr], %m;
    add.u64 %addr, %pV, %off; st.global.f32 [%addr], %v;

    mul.f32 %mh, %m, %bc1;
    mul.f32 %vh, %v, %bc2;
    sqrt.rn.f32 %denom, %vh;
    add.f32 %denom, %denom, %eps;
    div.rn.f32 %step, %mh, %denom;

    // Decoupled weight decay: w = w * (1 - lr * wd) - lr * step
    mul.f32 %om1, %lr, %wd;
    sub.f32 %om1, 0f3f800000, %om1;
    mul.f32 %w, %w, %om1;
    neg.f32 %om2, %lr;
    fma.rn.f32 %w, %om2, %step, %w;

    add.u64 %addr, %pW, %off; st.global.f32 [%addr], %w;
TAW_END:
    ret;
}
`)
}
