package ptx

import (
	"fmt"
	"strings"
)

// AllKernelNames lists every PTX .entry kernel synthesized by BuildModule.
var AllKernelNames = []string{
	// Quantization & fused norm+quant
	"rmsnorm_quant_q8_1_f32",
	"quant_q8_1_f32",
	// High-BW Decode MatVec (128-bit v4.s32 Q8_0_SOA, packed u32 Q4_K, 4-lane Q6_KA)
	"matvec_q8_0_soa_nr2",
	"matvec_qkv_q8_0_soa",
	"matvec_gate_up_swiglu_q8_0_soa",
	"matvec_q4_0a_q8_1",
	"matvec_q5_0a_q8_1",
	"matvec_q4_k_u32",
	"matvec_qkv_q4_k",
	"matvec_gate_up_swiglu_q4_k",
	"matvec_q6_ka_nr2",
	"matvec_q4_k_b8",
	"matvec_q6_ka_b8",
	"matvec_q8_0_soa_b8",
	"matvec_iq4_nla_q8_1",
	"matvec_iq4_xs_q8_1",
	"matvec_f16_f32",
	"matvec_bf16_f32",
	"matvec_f32_f32",
	// Shared-Memory FP16 Tensor Core Prefill GEMMs (fused for small B + Wave 4 double-buffered two-stage for B>=32!)
	"gemm_q8_0_soa_smem64",
	"gemm_q4_k_smem64",
	"gemm_q6_ka_tb8",
	"dequant_q8_0_soa_f16",
	"dequant_q4_k_f16",
	"dequant_q6_ka_f16",
	"cast_f32_to_f16",
	"gemm_f16_fp16tc",
	"gemm_f16_fp16tc_64",
	"gemm_f16_fp16tc_32x64",
	"gemm_f16_fp16tc_256x128",
	// Native 130-TOPS sm_75 INT8 Tensor Core Prefill GEMM & Quantizers
	"quant_f32_to_i8",
	"quant_f32_to_i8_b1",
	"rmsnorm_i8_f32",
	"rmsnorm_i8_f32_b1",
	"splitk_add_rmsnorm_i8",
	"swiglu_i8_io",
	"had32_f16_to_i8",
	"dequant_q8_0_soa_to_i8",
	"dequant_q4_k_to_i8",
	"dequant_q6_ka_to_i8",
	"gemm_i8_tc_128x128",
	"gemm_i8_tc_32x32",
	"quant_i8_to_w4g128",
	"gemm_w4a8_tc_64x32",
	"gemm_w4a8_tc_64x16",
	"gemm_w4a8_qkv_64x16",
	"gemm_w4a8_gateup_64x16",
	"gemm_w4a8_tc_64x64",
	"gemm_w4a8_tc_64x64_f16",
	"gemm_w4a8_tc_128x64_f16",
	"gemm_w4a8_flash_ffn_64x64",
	"gemm_w4a8_tc_64x128",
	"gemm_w4a8_tc_64x128_f16",
	"gemm_w4a8_qkv_64x128",
	"gemm_w4a8_gateup_64x128",
	"gemm_w4a8_qkv_64x64",
	"gemm_w4a8_gateup_64x64",
	"gemm_w4a8_tc_64x64_streamk",
	"gemm_w4a8_reg_16x8",
	"gemm_w4a8_qkv_reg_16x8",
	"gemm_w4a8_gateup_reg_16x8",
	"gemm_w4a8_dual_gu_swiglu_16x8",
	"gemm_w4a8_reg_16x16",
	"gemm_w4a8_qkv_reg_16x16",
	"gemm_w4a8_gateup_reg_16x16",
	"gemm_w4a8_dual_gu_swiglu_16x16",
	"had32_quant_f16_to_i8",
	"had32_quant_f16_to_i8_b1",
	"gemm_w4a8_reg_16x32",
	"gemm_w4a8_qkv_reg_16x32",
	"gemm_w4a8_gateup_reg_16x32",
	"gemm_w4a8_dual_gu_swiglu_16x32",
	"gemm_w4a8_dual_gu_swiglu_16x64",
	"matvec_w4a8_dual_gu_swiglu",
	"matvec_w4a8",
	"matvec_w4a8_qkv",
	"gemm_w4a8_reg_16x64",
	"gemm_w4a8_qkv_reg_16x64",
	"gemm_w4a8_gateup_reg_16x64",
	// TEAL (ICLR 2025) + R-Sparse (ICLR 2025) Training-Free Column-Sparse + Low-Rank SVD Decode
	"pack_col_q4_0_f16",
	"compact_teal_f32",
	"matvec_teal_q4_0",
	"matvec_teal_gate_up_q4_0",
	"rsparse_mm_nn_f16",
	"rsparse_mm_tn_f16",
	"rsparse_proj_v_f16",
	"rsparse_add_u_f16",
	"rmsnorm_compact_teal_f32",
	"fused_qk_rope_kv_attn_f16",
	"matvec_teal_qkv_splitk_q4_0",
	"reduce_splitk_qkv_f32",
	"matvec_teal_gate_up_splitk_q4_0",
	"swiglu_splitk_reduce_f32",
	"compact_teal_parallel_f32",
	"pack_col_q4_0_chunk_f16",
	"lmhead_teal_q4_0_argmax",
	// Mirage MPK-style Persistent Single-Kernel Transformer Decode
	"megakernel_decode_q8_0",
	"megakernel_decode_q4_k",
	"megakernel_teal_q4_0",
	// Exact Residual Branch-and-Bound Q4_0_SOA MIPS LM-Head Pruning (100% Exact ArgMax!)
	"quant_f16_to_mips_q4_soa",
	"lmhead_mips_prep",
	"lmhead_mips_scan",
	"lmhead_mips_scan_coarse",
	"lmhead_mips_verify",
	"lmhead_mips_finish",
	"lmhead_w4a8_argmax",
	// Embedding lookup
	"embed_f32",
	"embed_f16",
	"embed_bf16",
	"embed_q8_0_soa",
	"embed_q4_0a",
	"embed_q5_0a",
	"embed_q4_k",
	"embed_q6_ka",
	"embed_iq4_nla",
	"embed_iq4_xs",
	// Normalization, RoPE, activations, residual, argmax
	"rmsnorm_f32",
	"rmsnorm_f16_f32",
	"rmsnorm_heads_f32",
	"rope_f32",
	"swiglu_f32",
	"swiglu_f16_f32",
	"swiglu_f16_io",
	"splitk_add_f16_to_f32",
	"geglu_f32",
	"add_inplace_f32",
	"softcap_f32",
	"argmax_f32",
	"argmax_f16",
	"argmax_top2_f32",
	"argmax_top2_f16",
	"sample_topkp_minp_f32",
	"ctrl_advance_u32",
	// KV Cache store & Split-K Vectorized FlashDecoding / Prefill attention (F16, Q8_0, TurboQuant-4)
	"kv_store_f16",
	"kv_compact_tree_f16",
	"kv_compact_tree_fp8",
	"fused_qknorm_rope_kvstore_f16",
	"kv_store_q8_0",
	"kv_store_turbo4",
	"kv_update_quest_minmax",
	"attn_quest_score_pages",
	"attn_quest_topk",
	"attn_decode_f16_splitk",
	"attn_decode_f16_gqa_splitk",
	"attn_decode_f16_gqa_tc_splitk",
	"attn_splitk_reduce",
	"attn_splitk_reduce_i8",
	"attn_decode_q8_0",
	"attn_decode_turbo4_splitk",
	"attn_decode_turbo4_gqa_tc_splitk",
	"attn_prefill_f16",
	"attn_prefill_f16_tc",
	"attn_prefill_f16_gqa_tc",
	"attn_prefill_q8_0",
	"attn_prefill_turbo4",
	"attn_prefill_turbo4_gqa_tc",
	"fused_qknorm_rope_kvstore_multiseq_f16",
	"attn_decode_multiseq_f16",
	"attn_decode_multiseq_f16_w4",
	"attn_decode_multiseq_f16_tc",
	"attn_ragged_paged_f16_tc",
	"fused_qknorm_rope_kvstore_multiseq_turbo4",
	"attn_decode_multiseq_turbo4",
	// Native OCP FP8 E4M3FN KV Cache (sm_89 hardware cvt.e4m3x2, bit-exact fallback on sm_75/sm_80)
	"fused_qknorm_rope_kvstore_fp8",
	"fused_qknorm_rope_kvstore_multiseq_fp8",
	"attn_prefill_fp8",
	"attn_prefill_fp8_gqa_tc",
	"attn_decode_fp8_splitk",
	"attn_decode_fp8_gqa_splitk",
	"attn_decode_fp8_gqa_tc_splitk",
	"attn_decode_multiseq_fp8",
}

// BuildModule synthesizes the complete PTX module for the target SM architecture.
// Emits native PTX 7.8 (sm_75 / sm_80) or PTX 8.0 (sm_89) with zero nvcc or CUDA SDK dependency:
//   - sm_75 (T4, RTX 20xx): mma.m8n8k16
//   - sm_80+ (A100, RTX 3070 Ti sm_86): mma.m16n8k32 + cp.async.cg + L2::256B prefetch
//   - sm_89+ (L4, RTX 40xx, H100): native sm_89 ISA + mma.m16n8k32 + cp.async.cg + L2::256B prefetch
func BuildModule(targetSM int) string {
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
	b.Grow(256 * 1024)
	fmt.Fprintf(&b, ".version %s\n.target sm_%d\n.address_size 64\n\n", ptxVer, sm)

	// Shared constant IQ4_NL lookup table in constant memory (1-cycle broadcast).
	b.WriteString(".const .align 16 .s8 c_iq4nl_lut[16] = {\n")
	b.WriteString("    -127, -104, -83, -65, -49, -35, -22, -10,\n")
	b.WriteString("       1,   13,  25,  38,  53,  69,  89, 113\n")
	b.WriteString("};\n\n")

	// TurboQuant-4 (ICLR 2026) exact 16-level N(0,1) Lloyd-Max centroids & 15 thresholds in constant memory.
	b.WriteString(".const .align 16 .f32 c_turbo4_lut[16] = {\n")
	b.WriteString("    -2.732596, -2.069016, -1.618049, -1.256235,\n")
	b.WriteString("    -0.942343, -0.656757, -0.388055, -0.128395,\n")
	b.WriteString("     0.128395,  0.388055,  0.656757,  0.942343,\n")
	b.WriteString("     1.256235,  1.618049,  2.069016,  2.732596\n")
	b.WriteString("};\n")
	b.WriteString(".const .align 16 .f32 c_turbo4_thr[16] = {\n")
	b.WriteString("    -2.400806, -1.843533, -1.437142, -1.099289,\n")
	b.WriteString("    -0.799550, -0.522406, -0.258225,  0.000000,\n")
	b.WriteString("     0.258225,  0.522406,  0.799550,  1.099289,\n")
	b.WriteString("     1.437142,  1.843533,  2.400806,  10000.0\n")
	b.WriteString("};\n\n")

	emitMatVecKernels(&b)
	emitMatVecBatchKernels(&b)
	emitTEALKernels(&b)
	emitMegakernelKernels(&b, sm)
	emitLMHeadMIPSKernels(&b, sm)
	emitTurbo4KVKernels(&b)
	emitFP8KVKernels(&b, sm)
	emitGemmPrefillKernels(&b)
	emitGemmI8PrefillKernels(&b, sm)
	emitAdaGemmKernels(&b, sm)
	// Kernel Lab Pareto Winners (Wave v26..v30):
	//   - Fused Dual-GEMM GateUp+In-Register SwiGLU:
	//     * B=1..8 & B=9..16 (coupled KSlices=4 for 100% bit-exact parity; +14.3% on B=16!)
	//     * B=17..32 (+37.5% on B=32!)
	//     * B=33..64 Zero-SMEM KSlices=1 (+26.8% on B=64!)
	//   - Dedicated B=1 Zero-SMEM L2-Direct dp4a W4A8 MatVecs: DualGateUp+SwiGLU, W4xR1 W2/Wo (+3.0% Wo), Fused QKV (+3.7%)
	//   - Zero-SMEM Register-Cached Had32+INT8, RMSNormI8, QuantF32ToI8 (+5%..+15% on B=1 via 32-warp 1024-thread!)
	//   - Persistent 2-Row/Warp dp4a W4A8 LM-Head + In-Register ArgMax (+43% vs MIPS-LM, +11% vs Dense W4A8!)
	EmitLabDualGateUpSwiGLU(&b, sm, LabDualGateUpCfg{Name: "gemm_w4a8_dual_gu_swiglu_16x8", TileN: 8, KSlices: 4, UnsignedNibble: false})
	EmitLabDualGateUpSwiGLU(&b, sm, LabDualGateUpCfg{Name: "gemm_w4a8_dual_gu_swiglu_16x16", TileN: 16, KSlices: 4, UnsignedNibble: true, MinCTA: 2})
	EmitLabDualGateUp32(&b, sm, LabDualGU32Cfg{Name: "gemm_w4a8_dual_gu_swiglu_16x32", KSlices: 2, UnsignedNibble: false, MinCTA: 2})
	EmitLabDualGateUpNS(&b, sm, LabDualGUNSCfg{Name: "gemm_w4a8_dual_gu_swiglu_16x64", NSlices: 4, KSlices: 1, UnsignedNibble: false, MinCTA: 2})
	// Wave v36 (Round 8 Original First-Principles Winners):
	//   - 4-Lane 128-bit L2-Direct 4w .minnctapersm 4 B=1 DualGateUp (+1.36%, 37/38/38 regs, 0 spills, bit-exact)
	//   - 4-Lane 128-bit 2-Stage Software-Pipelined B=1 MatVec W2/Wo (+4.01%, 44/44/46 regs, 0 spills, bit-exact)
	//   - Burst-MLP Cooperative TC_fp8 FlashDecoding (+40.8% on 36L 32K FP8, 223.0 GB/s, 110/110/106 regs, 0 spills!)
	EmitLabR8B1DualGU4(&b, sm, LabR8B1DualGUCfg{Name: "matvec_w4a8_dual_gu_swiglu", NWarps: 4, Pipe: false, SmemX: false, MinCTA: 4})
	EmitLabR8B1MatVec4Pipe(&b, sm, LabR8B1MV4Cfg{Name: "matvec_w4a8", NWarps: 4, MinCTA: 2})
	// Wave v35 (Round 7 Original First-Principles Winners):
	//   - 4-lane 128-bit W4 + 4w x 1r Inline-Sign .minnctapersm 2 B=1 QKV (+3.94% vs v29 QKV, 34 regs, 0 spills!)
	//   - 4-lane 128-bit W4 + SMEM-Pinned-X + 4-Row/Warp Persistent LM-Head (+9.15% vs v29 LM-Head, 90 regs, 0 spills!)
	//   - Ping-Pong Pipelined 24KB SMEM Flash-FFN 64x64 (+10.82% on B=64, +17.41% on B=640 Prefill vs GateUp128+SwiGLU!)
	//   - Zero-SMEM 16-Lane f16x2-Accum F16 FlashDecoding (+28.2% @ 32K, 249.2 GB/s, 95/80/80 regs, 0 spills!)
	//   - Zero-SMEM 8-Lane f16x2-Accum Overlapped-V FP8 FlashDecoding (+33.3% vs v34 TC FP8 @ 32K, 201.2 GB/s, 0 spills!)
	EmitLabZ1eQKV4(&b, sm, LabZ1eQKV4Cfg{Name: "matvec_w4a8_qkv", NWarps: 4, NRowsPerWarp: 1, MinCTA: 2})
	EmitLabHad32QuantSweep(&b, sm, LabNormQuantCfg{Name: "had32_quant_f16_to_i8", NWarps: 16, RegCache: true, MinCTA: 2, MaxK: 16384})
	EmitLabHad32QuantSweep(&b, sm, LabNormQuantCfg{Name: "had32_quant_f16_to_i8_b1", NWarps: 32, RegCache: true, MaxK: 16384})
	EmitLabRMSNormI8(&b, sm, LabNormQuantCfg{Name: "rmsnorm_i8_f32_b1", NWarps: 32, RegCache: true, MaxK: 4096})
	EmitLabQuantF32ToI8(&b, sm, LabNormQuantCfg{Name: "quant_f32_to_i8_b1", NWarps: 32, RegCache: true, MaxK: 4096})
	EmitLabZ1gLM4SMEMX(&b, sm, LabZ1gLM4Cfg{Name: "lmhead_w4a8_argmax", NRowsPerWarp: 4, Unsigned: true, MinCTA: 2})
	EmitLabZ4FlashFFNPipe64x64(&b, sm, LabZ4FlashFFNPipeCfg{Name: "gemm_w4a8_flash_ffn_64x64", MinCTA: 0})
	EmitLabW4TC128x64(&b, sm, LabTC128x64Cfg{Name: "gemm_w4a8_tc_128x64_f16", Mode: 1, MinCTA: 1})
	// Wave v33 & v34 Long-Context Decode Winners (verified on 36-layer rotating 4.6 GB KV):
	//   - 16-lane sub-warp F16 (splits=15 -> 20.1 ms @ 32K) + Overlapped-V TC FP8 (splits=20 -> 15.0 ms @ 32K)
	emitLongCtxDecodeGQA(&b, sm, false)
	emitLongCtxDecodeGQA(&b, sm, true)
	emitTensorCoreDecodeGQAKernels(&b, sm)
	emitStreamKGemmKernels(&b, sm)
	emitAttnPrefillF16TC(&b, sm)
	emitFlashAttn2GQAKernels(&b, sm)
	emitBatchDecodeKernels(&b, sm)
	emitTCDecodeAttnKernels(&b, sm)
	emitSamplingKernels(&b)
	emitOpKernels(&b)
	return b.String()
}

// warpReduceSumF32 emits a 5-step butterfly reduction summing %val across all 32 lanes.
func warpReduceSumF32(b *strings.Builder, val, tmp string) {
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %s, %s, %d, 31, 0xffffffff;\n", tmp, val, off)
		fmt.Fprintf(b, "    add.f32 %s, %s, %s;\n", val, val, tmp)
	}
}

// warpReduceMaxF32 emits a 5-step butterfly max reduction across all 32 lanes.
func warpReduceMaxF32(b *strings.Builder, val, tmp string) {
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %s, %s, %d, 31, 0xffffffff;\n", tmp, val, off)
		fmt.Fprintf(b, "    max.f32 %s, %s, %s;\n", val, val, tmp)
	}
}

// warpReduceSumS32 emits a 5-step butterfly int32 sum reduction across all 32 lanes.
func warpReduceSumS32(b *strings.Builder, val, tmp string) {
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %s, %s, %d, 31, 0xffffffff;\n", tmp, val, off)
		fmt.Fprintf(b, "    add.s32 %s, %s, %s;\n", val, val, tmp)
	}
}
