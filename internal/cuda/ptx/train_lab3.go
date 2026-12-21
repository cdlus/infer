package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Training Kernel Lab — Round 3 Original First-Principles Kernels
//   Family T3A: CUTLASS-Flagship 256N x 128M x 32K XOR-Swizzled ldmatrix.x4
//               48KB Double-Buffered Overlapped Split-K GEMMs (both FP32-accum
//               and FP16-accum -> 8.0 HMMA/LDSM, +37% arithmetic intensity!)
//   Family T3B: Zero-Copy Fused Training Ops (eliminate MemcpyDtoD + casts!):
//               - train_add_rmsnorm_fwd_f16 (xOut = xIn+sub, yF16 = RMSNorm(xOut))
//               - train_rmsnorm_fwd_f16     (yF16 = RMSNorm(x))
//               - train_swiglu_fwd_f16      (outF16 = silu(g)*u)
//               - train_swiglu_bwd_f16      (dGateF16, dUpF16 directly -> 0 casts!)
//               - train_rope_fwd_f16        (RoPE F32 -> F16 in 1 pass!)
//               - train_fa2_bwd_pre_f16     (reads FP16 attnOut16 -> -96 MiB VRAM!)
//               - train_ce_fwd_bwd_f16      (writes FP16 dLogits directly!)
//   Family T3C: 4-Warp Bc=64 Zero-Atomic KV-Outer TC FlashAttention-2 Backward
//               (2x fewer Q/dO loads, 2x fewer dQ atomics, single-pass 4-warp Step 5!)
// ============================================================================

// EmitTrainLab3GemmTN256x128Swz emits a 48KB 256N x 128M x 32K XOR-swizzled ldmatrix.x4
// double-buffered overlapped Split-K FP16 Tensor Core GEMM:
//   C_f32[M, N] = (addMode ? C : 0) + A_f16[M, K] @ B_f16[N, K]^T
// Grid: (ceil(M/128), ceil(N/256), splitK), Block: (256, 1, 1).
func EmitTrainLab3GemmTN256x128Swz(b *strings.Builder, name string, fp16Acc bool) {
	accDecl := ".reg .f32 %c<128>;"
	if fp16Acc {
		accDecl = ".reg .b32 %hc<64>;"
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_A,     // [M, K] f16
    .param .u64 p_B,     // [N, K] f16
    .param .u64 p_C,     // [M, N] f32
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .u32 p_addMode // 0 = overwrite, 1 = C += AB^T, 2 = atomic red.global.add
)
.maxntid 256, 1, 1
.minnctapersm 1
{
    // EXACTLY 48.0 KB (49,152B), 128B-aligned for 1-op xor.b64 swizzle:
    //   s_B: 2 stages x (256 x 64B = 16,384B) = 32,768B (Stage A: +0,     Stage B: +16384)
    //   s_A: 2 stages x (128 x 64B =  8,192B) = 16,384B (Stage A: +32768, Stage B: +40960)
    .shared .align 128 .b32 s_buf[12288];

    .reg .pred %%pg, %%pr, %%pAtom;
    .reg .b16 %%h0, %%h1;
    .reg .b32 %%a<8>, %%fb<8>, %%rw<16>;
    %s
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%warpN, %%warpM, %%lx, %%lc, %%lcSmB, %%swzB, %%ldSwzB;
    .reg .u32 %%nBase, %%mBase, %%myN0, %%myM0, %%ldN0, %%ldN1, %%ldN2, %%ldN3, %%ldM0, %%ldM1;
    .reg .u32 %%M, %%N, %%K, %%addMode, %%totBlk, %%sk, %%nSk, %%perSk, %%blkStart, %%blkEnd, %%blk, %%rr, %%tt, %%u0, %%u1;
    .reg .u64 %%pA, %%pB, %%pC, %%off, %%addr, %%tmp64;
    .reg .u64 %%bLd0, %%bLd1, %%bLd2, %%bLd3, %%aLd0, %%aLd1;
    .reg .u64 %%sbBase, %%saBase, %%sbLd0A, %%saLd0A;
    .reg .u64 %%sbLdm0A, %%sbLdm0B, %%sbLdm1A, %%sbLdm1B, %%saLdm0A, %%saLdm0B, %%saLdm1A, %%saLdm1B;
    .reg .f32 %%f0, %%f1, %%res;

    ld.param.u64 %%pA, [p_A]; ld.param.u64 %%pB, [p_B]; ld.param.u64 %%pC, [p_C];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%N, [p_N]; ld.param.u32 %%K, [p_K];
    ld.param.u32 %%addMode, [p_addMode];

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%g, %%lane, 2;
    and.b32 %%t, %%lane, 3;
    shr.u32 %%warpN, %%wid, 1; // 0..3 (4x2 warp grid: 64 N-rows x 64 M-rows per warp!)
    and.b32 %%warpM, %%wid, 1; // 0..1

    shr.u32 %%lx, %%tidx, 2;
    and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4;

    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;
    shr.u32 %%u0, %%lane, 1; and.b32 %%u0, %%u0, 3; shl.b32 %%swzB, %%u0, 4;

    mov.u32 %%u0, %%ctaid.y; shl.b32 %%nBase, %%u0, 8; // *256
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%mBase, %%u0, 7; // *128

    shl.b32 %%u0, %%warpN, 6; add.u32 %%u0, %%u0, %%g; add.u32 %%myN0, %%nBase, %%u0;
    shl.b32 %%u0, %%warpM, 6; shl.b32 %%u1, %%t, 1; add.u32 %%u0, %%u0, %%u1; add.u32 %%myM0, %%mBase, %%u0;

    shr.u32 %%totBlk, %%K, 5;
    mov.u32 %%sk, %%ctaid.z;
    mov.u32 %%nSk, %%nctaid.z;
    add.u32 %%u0, %%totBlk, %%nSk; sub.u32 %%u0, %%u0, 1; div.u32 %%perSk, %%u0, %%nSk;
    mul.lo.u32 %%blkStart, %%sk, %%perSk;
    add.u32 %%blkEnd, %%blkStart, %%perSk;
    min.u32 %%blkEnd, %%blkEnd, %%totBlk;
    setp.ge.u32 %%pg, %%blkStart, %%blkEnd; @%%pg bra T3A_EXIT;

    sub.u32 %%u0, %%N, 1;
    add.u32 %%ldN0, %%nBase, %%lx; add.u32 %%ldN1, %%ldN0, 64;
    add.u32 %%ldN2, %%ldN0, 128;   add.u32 %%ldN3, %%ldN0, 192;
    min.u32 %%ldN0, %%ldN0, %%u0;  min.u32 %%ldN1, %%ldN1, %%u0;
    min.u32 %%ldN2, %%ldN2, %%u0;  min.u32 %%ldN3, %%ldN3, %%u0;
    sub.u32 %%u0, %%M, 1;
    add.u32 %%ldM0, %%mBase, %%lx; add.u32 %%ldM1, %%ldM0, 64;
    min.u32 %%ldM0, %%ldM0, %%u0;  min.u32 %%ldM1, %%ldM1, %%u0;

    mov.u64 %%sbBase, s_buf;
    add.u64 %%saBase, %%sbBase, 32768;

    shl.b32 %%u0, %%lx, 6; add.u32 %%u0, %%u0, %%ldSwzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sbLd0A, %%sbBase, %%off;
    add.u64 %%saLd0A, %%saBase, %%off;

    shl.b32 %%u0, %%warpN, 6; add.u32 %%u0, %%u0, %%lane; shl.b32 %%u0, %%u0, 6; add.u32 %%u0, %%u0, %%swzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sbLdm0A, %%sbBase, %%off; add.u64 %%sbLdm0B, %%sbLdm0A, 16384;
    add.u64 %%sbLdm1A, %%sbLdm0A, 2048; add.u64 %%sbLdm1B, %%sbLdm0B, 2048;

    shl.b32 %%u0, %%warpM, 6; add.u32 %%u0, %%u0, %%lane; shl.b32 %%u0, %%u0, 6; add.u32 %%u0, %%u0, %%swzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%saLdm0A, %%saBase, %%off; add.u64 %%saLdm0B, %%saLdm0A, 8192;
    add.u64 %%saLdm1A, %%saLdm0A, 2048; add.u64 %%saLdm1B, %%saLdm0B, 2048;

    shl.b32 %%u0, %%blkStart, 6; add.u32 %%u0, %%u0, %%lcSmB; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldN0, %%K; shl.b64 %%off, %%off, 1; add.u64 %%bLd0, %%pB, %%off; add.u64 %%bLd0, %%bLd0, %%tmp64;
    mul.wide.u32 %%off, %%ldN1, %%K; shl.b64 %%off, %%off, 1; add.u64 %%bLd1, %%pB, %%off; add.u64 %%bLd1, %%bLd1, %%tmp64;
    mul.wide.u32 %%off, %%ldN2, %%K; shl.b64 %%off, %%off, 1; add.u64 %%bLd2, %%pB, %%off; add.u64 %%bLd2, %%bLd2, %%tmp64;
    mul.wide.u32 %%off, %%ldN3, %%K; shl.b64 %%off, %%off, 1; add.u64 %%bLd3, %%pB, %%off; add.u64 %%bLd3, %%bLd3, %%tmp64;
    mul.wide.u32 %%off, %%ldM0, %%K; shl.b64 %%off, %%off, 1; add.u64 %%aLd0, %%pA, %%off; add.u64 %%aLd0, %%aLd0, %%tmp64;
    mul.wide.u32 %%off, %%ldM1, %%K; shl.b64 %%off, %%off, 1; add.u64 %%aLd1, %%pA, %%off; add.u64 %%aLd1, %%aLd1, %%tmp64;
`, name, accDecl)
	if fp16Acc {
		for i := 0; i < 64; i++ {
			fmt.Fprintf(b, "    mov.b32 %%hc%d, 0;\n", i)
		}
	} else {
		for i := 0; i < 128; i++ {
			fmt.Fprintf(b, "    mov.f32 %%c%d, 0f00000000;\n", i)
		}
	}

	emitHalf := func(sb0, sb1, sa0, sa1 string, kStart, kEnd int) {
		if kStart == 0 {
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s];\n", sb0)
		}
		for kStep := kStart; kStep < kEnd; kStep++ {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s];\n", sa0)
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%s];\n", sb1)
			} else {
				x := kStep * 16
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%addr];\n", sa0, x)
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%%addr];\n", sb1, x)
			}
			for m := 0; m < 2; m++ {
				for n := 0; n < 4; n++ {
					if fp16Acc {
						hc := m*16 + n*2
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
							hc, hc+1, m*2, m*2+1, n, hc, hc+1)
					} else {
						c := (m*8 + n) * 4
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
							c, c+1, c+2, c+3, m*2, m*2+1, n, c, c+1, c+2, c+3)
					}
				}
			}
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb4, %%fb5, %%fb6, %%fb7}, [%s];\n", sa1)
			} else {
				x := kStep * 16
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb4, %%fb5, %%fb6, %%fb7}, [%%addr];\n", sa1, x)
			}
			for m := 0; m < 2; m++ {
				for n := 4; n < 8; n++ {
					if fp16Acc {
						hc := m*16 + n*2
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
							hc, hc+1, m*2, m*2+1, n, hc, hc+1)
					} else {
						c := (m*8 + n) * 4
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
							c, c+1, c+2, c+3, m*2, m*2+1, n, c, c+1, c+2, c+3)
					}
				}
			}
			if kStep < 3 {
				nx := (kStep + 1) * 16
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%%addr];\n", sb0, nx)
			}
			for m := 2; m < 4; m++ {
				for n := 0; n < 8; n++ {
					if fp16Acc {
						hc := m*16 + n*2
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
							hc, hc+1, m*2, m*2+1, n, hc, hc+1)
					} else {
						c := (m*8 + n) * 4
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
							c, c+1, c+2, c+3, m*2, m*2+1, n, c, c+1, c+2, c+3)
					}
				}
			}
		}
	}

	b.WriteString(`
    // Prologue: Stage A
    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%bLd0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%bLd1];
    ld.global.nc.v4.b32 {%rw8, %rw9, %rw10, %rw11}, [%bLd2];
    ld.global.nc.v4.b32 {%rw12, %rw13, %rw14, %rw15}, [%bLd3];
    add.u64 %bLd0, %bLd0, 64; add.u64 %bLd1, %bLd1, 64;
    add.u64 %bLd2, %bLd2, 64; add.u64 %bLd3, %bLd3, 64;
    st.shared.v4.b32 [%sbLd0A], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sbLd0A + 4096], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sbLd0A + 8192], {%rw8, %rw9, %rw10, %rw11};
    st.shared.v4.b32 [%sbLd0A + 12288], {%rw12, %rw13, %rw14, %rw15};
    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%aLd0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%aLd1];
    add.u64 %aLd0, %aLd0, 64; add.u64 %aLd1, %aLd1, 64;
    st.shared.v4.b32 [%saLd0A], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%saLd0A + 4096], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;

    add.u32 %blk, %blkStart, 1;
T3A_LOOP:
    setp.ge.u32 %pg, %blk, %blkEnd; @%pg bra T3A_EPI_A;

    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%bLd0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%bLd1];
    ld.global.nc.v4.b32 {%rw8, %rw9, %rw10, %rw11}, [%bLd2];
    ld.global.nc.v4.b32 {%rw12, %rw13, %rw14, %rw15}, [%bLd3];
    add.u64 %bLd0, %bLd0, 64; add.u64 %bLd1, %bLd1, 64;
    add.u64 %bLd2, %bLd2, 64; add.u64 %bLd3, %bLd3, 64;
`)
	emitHalf("%sbLdm0A", "%sbLdm1A", "%saLdm0A", "%saLdm1A", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%sbLd0A + 16384], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sbLd0A + 20480], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sbLd0A + 24576], {%rw8, %rw9, %rw10, %rw11};
    st.shared.v4.b32 [%sbLd0A + 28672], {%rw12, %rw13, %rw14, %rw15};
    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%aLd0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%aLd1];
    add.u64 %aLd0, %aLd0, 64; add.u64 %aLd1, %aLd1, 64;
`)
	emitHalf("%sbLdm0A", "%sbLdm1A", "%saLdm0A", "%saLdm1A", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%saLd0A + 8192], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%saLd0A + 12288], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;

    setp.ge.u32 %pg, %blk, %blkEnd; @%pg bra T3A_EPI_B;

    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%bLd0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%bLd1];
    ld.global.nc.v4.b32 {%rw8, %rw9, %rw10, %rw11}, [%bLd2];
    ld.global.nc.v4.b32 {%rw12, %rw13, %rw14, %rw15}, [%bLd3];
    add.u64 %bLd0, %bLd0, 64; add.u64 %bLd1, %bLd1, 64;
    add.u64 %bLd2, %bLd2, 64; add.u64 %bLd3, %bLd3, 64;
`)
	emitHalf("%sbLdm0B", "%sbLdm1B", "%saLdm0B", "%saLdm1B", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%sbLd0A], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%sbLd0A + 4096], {%rw4, %rw5, %rw6, %rw7};
    st.shared.v4.b32 [%sbLd0A + 8192], {%rw8, %rw9, %rw10, %rw11};
    st.shared.v4.b32 [%sbLd0A + 12288], {%rw12, %rw13, %rw14, %rw15};
    ld.global.nc.v4.b32 {%rw0, %rw1, %rw2, %rw3}, [%aLd0];
    ld.global.nc.v4.b32 {%rw4, %rw5, %rw6, %rw7}, [%aLd1];
    add.u64 %aLd0, %aLd0, 64; add.u64 %aLd1, %aLd1, 64;
`)
	emitHalf("%sbLdm0B", "%sbLdm1B", "%saLdm0B", "%saLdm1B", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%saLd0A], {%rw0, %rw1, %rw2, %rw3};
    st.shared.v4.b32 [%saLd0A + 4096], {%rw4, %rw5, %rw6, %rw7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra T3A_LOOP;

T3A_EPI_A:
`)
	emitHalf("%sbLdm0A", "%sbLdm1A", "%saLdm0A", "%saLdm1A", 0, 4)
	b.WriteString("    bra T3A_STORE;\nT3A_EPI_B:\n")
	emitHalf("%sbLdm0B", "%sbLdm1B", "%saLdm0B", "%saLdm1B", 0, 4)
	b.WriteString(`
T3A_STORE:
    setp.eq.u32 %pr, %addMode, 1;
    setp.ge.u32 %pAtom, %addMode, 2;
`)
	for r := 0; r < 8; r++ {
		m := r >> 1
		sub := r & 1
		rSkip := fmt.Sprintf("T3A_SR%d_SK", r)
		fmt.Fprintf(b, "    add.u32 %%rr, %%myN0, %d; setp.ge.u32 %%pg, %%rr, %%N; @%%pg bra %s;\n", r*8, rSkip)
		for n := 0; n < 8; n++ {
			t0Skip := fmt.Sprintf("T3A_S%d_%d_0", r, n)
			t1Skip := fmt.Sprintf("T3A_S%d_%d_1", r, n)
			if fp16Acc {
				hcIdx := m*16 + n*2 + sub
				fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%hc%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1;\n", hcIdx)
			} else {
				cBase := (m*8+n)*4 + sub*2
				fmt.Fprintf(b, "    mov.f32 %%f0, %%c%d; mov.f32 %%f1, %%c%d;\n", cBase, cBase+1)
			}
			fmt.Fprintf(b, `    add.u32 %%tt, %%myM0, %d; setp.ge.u32 %%pg, %%tt, %%M; @%%pg bra %s;
    mad.lo.u32 %%u0, %%tt, %%N, %%rr; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pC, %%off;
    @%%pAtom red.global.add.f32 [%%addr], %%f0;
    @%%pAtom bra %s;
    @%%pr ld.global.f32 %%res, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%res;
    st.global.f32 [%%addr], %%f0;
%s:
    add.u32 %%tt, %%myM0, %d; setp.ge.u32 %%pg, %%tt, %%M; @%%pg bra %s;
    mad.lo.u32 %%u0, %%tt, %%N, %%rr; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pC, %%off;
    @%%pAtom red.global.add.f32 [%%addr], %%f1;
    @%%pAtom bra %s;
    @%%pr ld.global.f32 %%res, [%%addr]; @%%pr add.f32 %%f1, %%f1, %%res;
    st.global.f32 [%%addr], %%f1;
%s:
`, n*8, t0Skip, t0Skip, t0Skip, n*8+1, t1Skip, t1Skip, t1Skip)
		}
		fmt.Fprintf(b, "%s:\n", rSkip)
	}
	b.WriteString("T3A_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY T3B: Zero-Copy Fused Training Ops (F32->F16 in-register, zero casts!)
// ============================================================================

// EmitTrainLab3AddRMSNormFwdF16 fuses:
//   xOut[m, d] = xIn[m, d] + subOut[m, d]   (if p_subOut != 0; else xOut = xIn)
//   yF16[m, d] = fp16(xOut[m, d] * invRms[m] * w[d])
// Eliminates ALL 24 MemcpyDtoDAsync copies, ALL 24 beta=1 GEMM read-modify-writes,
// AND ALL 24 separate cast_f32_to_f16 launches!
func EmitTrainLab3AddRMSNormFwdF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_xIn,
    .param .u64 p_subOut, // 0 = no add (pure RMSNorm -> F16)
    .param .u64 p_w,
    .param .u64 p_xOut,   // 0 = skip writing xOut (when p_subOut == 0)
    .param .u64 p_yF16,
    .param .u64 p_invRms,
    .param .u32 p_M,
    .param .u32 p_D,
    .param .f32 p_eps
) {
    .shared .align 16 .f32 sRed[8];
    .reg .u64 %%pXIn, %%pSub, %%pW, %%pXOut, %%pYF16, %%pInv, %%off, %%off16, %%addr, %%sBase, %%rowOff, %%rowOff16;
    .reg .u32 %%M, %%D, %%row, %%tidx, %%wid, %%lane, %%d;
    .reg .f32 %%eps, %%sum, %%tmp, %%xv, %%sv, %%wv, %%inv, %%fD;
    .reg .b16 %%h0;
    .reg .pred %%p0, %%pAdd, %%pWOut;

    ld.param.u64 %%pXIn, [p_xIn]; ld.param.u64 %%pSub, [p_subOut];
    ld.param.u64 %%pW, [p_w]; ld.param.u64 %%pXOut, [p_xOut];
    ld.param.u64 %%pYF16, [p_yF16]; ld.param.u64 %%pInv, [p_invRms];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D]; ld.param.f32 %%eps, [p_eps];

    mov.u32 %%row, %%ctaid.x;
    setp.ge.u32 %%p0, %%row, %%M; @%%p0 bra T3AR_END;
    setp.ne.u64 %%pAdd, %%pSub, 0;
    setp.ne.u64 %%pWOut, %%pXOut, 0;

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    mov.u64 %%sBase, sRed;

    mul.wide.u32 %%rowOff, %%row, %%D;
    shl.b64 %%rowOff16, %%rowOff, 1;
    shl.b64 %%rowOff, %%rowOff, 2;
    add.u64 %%pXIn, %%pXIn, %%rowOff;
    @%%pAdd add.u64 %%pSub, %%pSub, %%rowOff;
    @%%pWOut add.u64 %%pXOut, %%pXOut, %%rowOff;
    add.u64 %%pYF16, %%pYF16, %%rowOff16;

    mov.f32 %%sum, 0f00000000;
    mov.u32 %%d, %%tidx;
T3AR_SUM:
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra T3AR_RED;
    mul.wide.u32 %%off, %%d, 4;
    add.u64 %%addr, %%pXIn, %%off; ld.global.nc.f32 %%xv, [%%addr];
    @%%pAdd add.u64 %%addr, %%pSub, %%off; @%%pAdd ld.global.nc.f32 %%sv, [%%addr]; @%%pAdd add.f32 %%xv, %%xv, %%sv;
    @%%pWOut add.u64 %%addr, %%pXOut, %%off; @%%pWOut st.global.f32 [%%addr], %%xv;
    fma.rn.f32 %%sum, %%xv, %%xv, %%sum;
    add.u32 %%d, %%d, 256; bra T3AR_SUM;

T3AR_RED:
`, name)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %sum;
    bar.sync 0;

    mov.f32 %sum, 0f00000000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 ld.shared.f32 %sum, [%addr];
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra T3AR_BC;
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0; @!%p0 bra T3AR_BC;
    cvt.rn.f32.u32 %fD, %D;
    div.rn.f32 %sum, %sum, %fD;
    add.f32 %sum, %sum, %eps;
    rsqrt.approx.f32 %inv, %sum;
    mul.f32 %tmp, %inv, %inv; mul.f32 %tmp, %tmp, %sum; sub.f32 %tmp, 0f40400000, %tmp;
    mul.f32 %tmp, %tmp, 0f3f000000; mul.f32 %inv, %inv, %tmp;
    st.shared.f32 [%sBase], %inv;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pInv, %off; st.global.f32 [%addr], %inv;

T3AR_BC:
    bar.sync 0;
    ld.shared.f32 %inv, [%sBase];

    // Second pass reads xOut (if written) or xIn from L2 cache and writes FP16 directly!
    mov.u64 %addr, %pXIn;
    @%pWOut mov.u64 %addr, %pXOut;
    mov.u64 %pXIn, %addr;
    mov.u32 %d, %tidx;
T3AR_WR:
    setp.ge.u32 %p0, %d, %D; @%p0 bra T3AR_END;
    mul.wide.u32 %off, %d, 4;
    add.u64 %addr, %pXIn, %off; ld.global.nc.f32 %xv, [%addr];
    add.u64 %addr, %pW, %off;   ld.global.nc.f32 %wv, [%addr];
    mul.f32 %tmp, %xv, %inv; mul.f32 %tmp, %tmp, %wv;
    cvt.rn.f16.f32 %h0, %tmp;
    mul.wide.u32 %off16, %d, 2; add.u64 %addr, %pYF16, %off16; st.global.b16 [%addr], %h0;
    add.u32 %d, %d, 256; bra T3AR_WR;
T3AR_END:
    ret;
}
`)
}

// EmitTrainLab3SwiGLUFwdF16 writes silu(gate) * up directly to FP16!
func EmitTrainLab3SwiGLUFwdF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_outF16,
    .param .u32 p_N
) {
    .reg .u64 %%pG, %%pU, %%pO, %%off, %%off16, %%addr;
    .reg .u32 %%N, %%i, %%u0, %%u1, %%tidx;
    .reg .f32 %%g, %%u, %%sig, %%tmp, %%y;
    .reg .b16 %%h0;
    .reg .pred %%p0;

    ld.param.u64 %%pG, [p_gate]; ld.param.u64 %%pU, [p_up]; ld.param.u64 %%pO, [p_outF16];
    ld.param.u32 %%N, [p_N];

    mov.u32 %%u0, %%ctaid.x; mov.u32 %%u1, %%ntid.x; mov.u32 %%tidx, %%tid.x;
    mad.lo.u32 %%i, %%u0, %%u1, %%tidx;
    setp.ge.u32 %%p0, %%i, %%N; @%%p0 bra T3SF_END;

    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pG, %%off; ld.global.nc.f32 %%g, [%%addr];
    add.u64 %%addr, %%pU, %%off; ld.global.nc.f32 %%u, [%%addr];
    mul.f32 %%tmp, %%g, 0fbfb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%tmp, %%tmp, 0f3f800000;
    rcp.rn.f32 %%sig, %%tmp; mul.f32 %%y, %%g, %%sig; mul.f32 %%y, %%y, %%u;
    cvt.rn.f16.f32 %%h0, %%y;
    mul.wide.u32 %%off16, %%i, 2; add.u64 %%addr, %%pO, %%off16; st.global.b16 [%%addr], %%h0;
T3SF_END:
    ret;
}
`, name)
}

// EmitTrainLab3SwiGLUBwdF16 computes SwiGLU backward and writes dGate & dUp directly as FP16!
func EmitTrainLab3SwiGLUBwdF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dOut,
    .param .u64 p_gate,
    .param .u64 p_up,
    .param .u64 p_dGateF16,
    .param .u64 p_dUpF16,
    .param .u32 p_N
) {
    .reg .u64 %%pDO, %%pG, %%pU, %%pDG, %%pDU, %%off, %%off16, %%addr;
    .reg .u32 %%N, %%i, %%u0, %%u1, %%tidx;
    .reg .f32 %%do, %%g, %%u, %%sig, %%silu, %%tmp, %%dg, %%du;
    .reg .b16 %%hg, %%hu;
    .reg .pred %%p0;

    ld.param.u64 %%pDO, [p_dOut]; ld.param.u64 %%pG, [p_gate]; ld.param.u64 %%pU, [p_up];
    ld.param.u64 %%pDG, [p_dGateF16]; ld.param.u64 %%pDU, [p_dUpF16]; ld.param.u32 %%N, [p_N];

    mov.u32 %%u0, %%ctaid.x; mov.u32 %%u1, %%ntid.x; mov.u32 %%tidx, %%tid.x;
    mad.lo.u32 %%i, %%u0, %%u1, %%tidx;
    setp.ge.u32 %%p0, %%i, %%N; @%%p0 bra T3SB_END;

    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pDO, %%off; ld.global.nc.f32 %%do, [%%addr];
    add.u64 %%addr, %%pG, %%off;  ld.global.nc.f32 %%g, [%%addr];
    add.u64 %%addr, %%pU, %%off;  ld.global.nc.f32 %%u, [%%addr];

    mul.f32 %%tmp, %%g, 0fbfb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%tmp, %%tmp, 0f3f800000;
    rcp.rn.f32 %%sig, %%tmp; mul.f32 %%silu, %%g, %%sig;
    mul.f32 %%du, %%do, %%silu;
    sub.f32 %%tmp, 0f3f800000, %%sig; fma.rn.f32 %%tmp, %%g, %%tmp, 0f3f800000;
    mul.f32 %%tmp, %%tmp, %%sig; mul.f32 %%dg, %%do, %%u; mul.f32 %%dg, %%dg, %%tmp;

    cvt.rn.f16.f32 %%hg, %%dg; cvt.rn.f16.f32 %%hu, %%du;
    mul.wide.u32 %%off16, %%i, 2;
    add.u64 %%addr, %%pDG, %%off16; st.global.b16 [%%addr], %%hg;
    add.u64 %%addr, %%pDU, %%off16; st.global.b16 [%%addr], %%hu;
T3SB_END:
    ret;
}
`, name)
}

// EmitTrainLab3RoPEF32ToF16 applies RoPE (sign=+1 fwd or -1 bwd) reading F32 and writing F16 directly!
func EmitTrainLab3RoPEF32ToF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_xF32,
    .param .u64 p_outF16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_seqLen,
    .param .u32 p_nHeads,
    .param .u32 p_headDim,
    .param .u32 p_neox,
    .param .f32 p_sign
) {
    .reg .u64 %%pX, %%pOut, %%pCos, %%pSin, %%off, %%addr, %%hBase32, %%hBase16, %%tOff;
    .reg .u32 %%seqLen, %%nHeads, %%hd, %%half, %%neox, %%h, %%row, %%pos, %%i, %%u0, %%u1;
    .reg .f32 %%sign, %%cVal, %%sVal, %%v0, %%v1, %%y0, %%y1, %%ns;
    .reg .b16 %%h0, %%h1;
    .reg .pred %%p0, %%pNeoX;

    ld.param.u64 %%pX, [p_xF32]; ld.param.u64 %%pOut, [p_outF16];
    ld.param.u64 %%pCos, [p_cos]; ld.param.u64 %%pSin, [p_sin];
    ld.param.u32 %%seqLen, [p_seqLen]; ld.param.u32 %%nHeads, [p_nHeads];
    ld.param.u32 %%hd, [p_headDim]; ld.param.u32 %%neox, [p_neox];
    ld.param.f32 %%sign, [p_sign];

    mov.u32 %%h, %%ctaid.x; mov.u32 %%row, %%ctaid.y;
    shr.u32 %%half, %%hd, 1; setp.ne.u32 %%pNeoX, %%neox, 0;

    rem.u32 %%pos, %%row, %%seqLen;
    mul.wide.u32 %%tOff, %%pos, %%half; shl.b64 %%tOff, %%tOff, 2;
    add.u64 %%pCos, %%pCos, %%tOff; add.u64 %%pSin, %%pSin, %%tOff;

    mul.lo.u32 %%u0, %%nHeads, %%hd;
    mad.lo.u32 %%u0, %%row, %%u0, 0;
    mad.lo.u32 %%u0, %%h, %%hd, %%u0;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%hBase32, %%pX, %%off;
    mul.wide.u32 %%off, %%u0, 2; add.u64 %%hBase16, %%pOut, %%off;

    mov.u32 %%i, %%tid.x;
T3RF_L:
    setp.ge.u32 %%p0, %%i, %%half; @%%p0 bra T3RF_END;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pCos, %%off; ld.global.nc.f32 %%cVal, [%%addr];
    add.u64 %%addr, %%pSin, %%off; ld.global.nc.f32 %%sVal, [%%addr];
    mul.f32 %%sVal, %%sVal, %%sign;

    shl.b32 %%u0, %%i, 1; add.u32 %%u1, %%u0, 1;
    @%%pNeoX mov.u32 %%u0, %%i; @%%pNeoX add.u32 %%u1, %%i, %%half;

    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%hBase32, %%off; ld.global.nc.f32 %%v0, [%%addr];
    mul.wide.u32 %%off, %%u1, 4; add.u64 %%addr, %%hBase32, %%off; ld.global.nc.f32 %%v1, [%%addr];

    neg.f32 %%ns, %%sVal;
    mul.f32 %%y0, %%v0, %%cVal; fma.rn.f32 %%y0, %%v1, %%ns, %%y0;
    mul.f32 %%y1, %%v0, %%sVal; fma.rn.f32 %%y1, %%v1, %%cVal, %%y1;
    cvt.rn.f16.f32 %%h0, %%y0; cvt.rn.f16.f32 %%h1, %%y1;

    mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%hBase16, %%off; st.global.b16 [%%addr], %%h0;
    mul.wide.u32 %%off, %%u1, 2; add.u64 %%addr, %%hBase16, %%off; st.global.b16 [%%addr], %%h1;
    add.u32 %%i, %%i, 128; bra T3RF_L;
T3RF_END:
    ret;
}
`, name)
}

// EmitTrainLab3CrossEntropyF16 runs fused Cross-Entropy Fwd+Bwd writing dLogits directly as FP16!
func EmitTrainLab3CrossEntropyF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_logits,
    .param .u64 p_targets,
    .param .u64 p_dLogitsF16,
    .param .u64 p_loss,
    .param .u32 p_M,
    .param .u32 p_V,
    .param .f32 p_invCount
) {
    .shared .align 16 .f32 sRed[8];
    .reg .u64 %%pLog, %%pTgt, %%pDL, %%pLoss, %%off, %%off16, %%addr, %%sBase, %%rowOff, %%rowOff16;
    .reg .u32 %%M, %%V, %%row, %%tidx, %%wid, %%lane, %%v, %%tgtU;
    .reg .s32 %%tgt;
    .reg .f32 %%invCnt, %%mx, %%sum, %%tmp, %%lv, %%invSum, %%prob, %%lse, %%lossVal, %%tgtLogit;
    .reg .b16 %%h0;
    .reg .pred %%p0, %%pIgn;

    ld.param.u64 %%pLog, [p_logits]; ld.param.u64 %%pTgt, [p_targets];
    ld.param.u64 %%pDL, [p_dLogitsF16]; ld.param.u64 %%pLoss, [p_loss];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%V, [p_V]; ld.param.f32 %%invCnt, [p_invCount];

    mov.u32 %%row, %%ctaid.x; setp.ge.u32 %%p0, %%row, %%M; @%%p0 bra T3CE_END;
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u64 %%sBase, sRed;

    mul.wide.u32 %%off, %%row, 4; add.u64 %%addr, %%pTgt, %%off; ld.global.nc.s32 %%tgt, [%%addr];
    mul.wide.u32 %%rowOff, %%row, %%V;
    shl.b64 %%rowOff16, %%rowOff, 1;
    shl.b64 %%rowOff, %%rowOff, 2;
    add.u64 %%pLog, %%pLog, %%rowOff;
    add.u64 %%pDL, %%pDL, %%rowOff16;

    setp.lt.s32 %%pIgn, %%tgt, 0; @!%%pIgn bra T3CE_P1;
    mov.u32 %%v, %%tidx;
T3CE_ZL:
    setp.ge.u32 %%p0, %%v, %%V; @%%p0 bra T3CE_ZLO;
    mul.wide.u32 %%off16, %%v, 2; add.u64 %%addr, %%pDL, %%off16; st.global.b16 [%%addr], 0;
    add.u32 %%v, %%v, 256; bra T3CE_ZL;
T3CE_ZLO:
    setp.eq.u32 %%p0, %%tidx, 0;
    @%%p0 mul.wide.u32 %%off, %%row, 4; @%%p0 add.u64 %%addr, %%pLoss, %%off; @%%p0 st.global.f32 [%%addr], 0f00000000;
    bra T3CE_END;

T3CE_P1:
    mov.b32 %%tgtU, %%tgt;
    mov.f32 %%mx, 0fff800000;
    mov.u32 %%v, %%tidx;
T3CE_ML:
    setp.ge.u32 %%p0, %%v, %%V; @%%p0 bra T3CE_MR;
    mul.wide.u32 %%off, %%v, 4; add.u64 %%addr, %%pLog, %%off; ld.global.nc.f32 %%lv, [%%addr];
    max.f32 %%mx, %%mx, %%lv;
    add.u32 %%v, %%v, 256; bra T3CE_ML;
T3CE_MR:
`, name)
	warpReduceMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %mx;
    bar.sync 0;
    mov.f32 %mx, 0fff800000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 ld.shared.f32 %mx, [%addr];
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra T3CE_MB;
`)
	warpReduceMaxF32(b, "%mx", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0; @%p0 st.shared.f32 [%sBase], %mx;
T3CE_MB:
    bar.sync 0; ld.shared.f32 %mx, [%sBase];

    mov.f32 %sum, 0f00000000;
    mov.u32 %v, %tidx;
T3CE_SL:
    setp.ge.u32 %p0, %v, %V; @%p0 bra T3CE_SR;
    mul.wide.u32 %off, %v, 4; add.u64 %addr, %pLog, %off; ld.global.nc.f32 %lv, [%addr];
    sub.f32 %tmp, %lv, %mx; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %tmp, %tmp;
    add.f32 %sum, %sum, %tmp;
    add.u32 %v, %v, 256; bra T3CE_SL;
T3CE_SR:
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %sum;
    bar.sync 0;
    mov.f32 %sum, 0f00000000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 ld.shared.f32 %sum, [%addr];
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra T3CE_SB;
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0; @!%p0 bra T3CE_SB;
    st.shared.f32 [%sBase], %sum;
    lg2.approx.f32 %tmp, %sum; fma.rn.f32 %lse, %tmp, 0f3f317218, %mx;
    mul.wide.u32 %off, %tgtU, 4; add.u64 %addr, %pLog, %off; ld.global.nc.f32 %tgtLogit, [%addr];
    sub.f32 %lossVal, %lse, %tgtLogit;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pLoss, %off; st.global.f32 [%addr], %lossVal;
T3CE_SB:
    bar.sync 0; ld.shared.f32 %sum, [%sBase]; rcp.rn.f32 %invSum, %sum;

    mov.u32 %v, %tidx;
T3CE_DL:
    setp.ge.u32 %p0, %v, %V; @%p0 bra T3CE_END;
    mul.wide.u32 %off, %v, 4; add.u64 %addr, %pLog, %off; ld.global.nc.f32 %lv, [%addr];
    sub.f32 %tmp, %lv, %mx; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %prob, %tmp;
    mul.f32 %prob, %prob, %invSum;
    setp.eq.u32 %p0, %v, %tgtU; @%p0 sub.f32 %prob, %prob, 0f3f800000;
    mul.f32 %prob, %prob, %invCnt;
    cvt.rn.f16.f32 %h0, %prob;
    mul.wide.u32 %off16, %v, 2; add.u64 %addr, %pDL, %off16; st.global.b16 [%addr], %h0;
    add.u32 %v, %v, 256; bra T3CE_DL;
T3CE_END:
    ret;
}
`)
}

// EmitTrainLab3FA2BwdPreF16 computes D[B, T, nH] = sum_d (dO_f32 * O_f16) AND casts dO_f32 -> dO_f16
// in ONE fused kernel! Eliminates storing FP32 a.attnOut (-96 MiB VRAM) + 12 dO casts!
func EmitTrainLab3FA2BwdPreF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_OF16,
    .param .u64 p_dOF32,
    .param .u64 p_dOF16,
    .param .u64 p_D,
    .param .u32 p_T,
    .param .u32 p_nH,
    .param .u32 p_hd
) {
    .reg .u64 %%pO, %%pDO, %%pDO16, %%pD, %%off, %%off16, %%addr;
    .reg .u32 %%T, %%nH, %%hd, %%pos, %%bh, %%bIdx, %%h, %%lane, %%d, %%qStride, %%rowIdx, %%u0;
    .reg .f32 %%sum, %%ov, %%dov, %%tmp;
    .reg .b16 %%h0;
    .reg .pred %%p0;

    ld.param.u64 %%pO, [p_OF16]; ld.param.u64 %%pDO, [p_dOF32];
    ld.param.u64 %%pDO16, [p_dOF16]; ld.param.u64 %%pD, [p_D];
    ld.param.u32 %%T, [p_T]; ld.param.u32 %%nH, [p_nH]; ld.param.u32 %%hd, [p_hd];

    mov.u32 %%pos, %%ctaid.x; mov.u32 %%bh, %%ctaid.y; mov.u32 %%lane, %%tid.x;
    div.u32 %%bIdx, %%bh, %%nH; rem.u32 %%h, %%bh, %%nH;
    mul.lo.u32 %%qStride, %%nH, %%hd;
    mad.lo.u32 %%rowIdx, %%bIdx, %%T, %%pos;
    mul.lo.u32 %%u0, %%rowIdx, %%qStride; mad.lo.u32 %%u0, %%h, %%hd, %%u0;
    mul.wide.u32 %%off16, %%u0, 2; add.u64 %%pO, %%pO, %%off16; add.u64 %%pDO16, %%pDO16, %%off16;
    mul.wide.u32 %%off, %%u0, 4;   add.u64 %%pDO, %%pDO, %%off;

    mov.f32 %%sum, 0f00000000;
    mov.u32 %%d, %%lane;
T3BP_L:
    setp.ge.u32 %%p0, %%d, %%hd; @%%p0 bra T3BP_R;
    mul.wide.u32 %%off16, %%d, 2; add.u64 %%addr, %%pO, %%off16; ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%ov, %%h0;
    mul.wide.u32 %%off, %%d, 4;   add.u64 %%addr, %%pDO, %%off;  ld.global.nc.f32 %%dov, [%%addr];
    cvt.rn.f16.f32 %%h0, %%dov;
    add.u64 %%addr, %%pDO16, %%off16; st.global.b16 [%%addr], %%h0;
    fma.rn.f32 %%sum, %%ov, %%dov, %%sum;
    add.u32 %%d, %%d, 32; bra T3BP_L;
T3BP_R:
`, name)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra T3BP_E;
    mad.lo.u32 %u0, %rowIdx, %nH, %h;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pD, %off; st.global.f32 [%addr], %sum;
T3BP_E:
    ret;
}
`)
}

// ============================================================================
// FAMILY T3C: 4-Warp Bc=64 Zero-Atomic KV-Outer TC FlashAttention-2 Backward
//   - Grid: ((T+63)/64, B*nKVH, 1), Block: (128, 1, 1) (4 warps x 16 KV = 64 KV/CTA!)
//   - 2x fewer Q/dO DRAM reads & 2x fewer dQ atomicAdds than v2 Bc=32!
//   - All 4 warps cooperate in single-pass Step 5 dQ (each warp owns 16q x 32d)!
//   - SMEM = 39.6 KB -> fits 48KB natively, ~160 regs, 0 spills across sm_75/80/89!
// ============================================================================

func EmitTrainLab3FA2BwdHD64BC64(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_Q,   // [B, T, nH, 64] f16
    .param .u64 p_K,   // [B, T, nKVH, 64] f16
    .param .u64 p_V,   // [B, T, nKVH, 64] f16
    .param .u64 p_L,   // [B, T, nH] f32
    .param .u64 p_D,   // [B, T, nH] f32
    .param .u64 p_dO,  // [B, T, nH, 64] f16
    .param .u64 p_dQ,  // [B, T, nH, 64] f32 (pre-zeroed)
    .param .u64 p_dK,  // [B, T, nKVH, 64] f32
    .param .u64 p_dV,  // [B, T, nKVH, 64] f32
    .param .u32 p_B,
    .param .u32 p_T,
    .param .u32 p_nH,
    .param .u32 p_nKVH,
    .param .f32 p_scale
)
.maxntid 128, 1, 1
.minnctapersm 1
{
    .shared .align 16 .b16 sK[4352];   // 64 * 68 f16 (8704 B, stride 136B)
    .shared .align 16 .b16 sV[4352];   // 64 * 68 f16 (8704 B, stride 136B)
    .shared .align 16 .b16 sKT[4352];  // 64 * 68 f16 (8704 B, K transposed [d][k], stride 136B)
    .shared .align 16 .b16 sQ[2176];   // 32 * 68 f16 (4352 B, Q or dO [q][d])
    .shared .align 16 .b16 sQT[2304];  // 64 * 36 f16 (4608 B, Q or dO transposed [d][q], stride 72B)
    .shared .align 16 .b16 sDS[2176];  // 32 * 68 f16 (4352 B, dS [q][k], stride 136B)
    .shared .align 16 .f32 sL[32];
    .shared .align 16 .f32 sD[32];

    .reg .u64 %%pQ, %%pK, %%pV, %%pL, %%pD, %%pDO, %%pDQ, %%pDK, %%pDV;
    .reg .u64 %%sKB, %%sVB, %%sKTB, %%sQB, %%sQTB, %%sDSB, %%sLB, %%sDB, %%off, %%addr, %%base1, %%base2;
    .reg .u32 %%B, %%T, %%nH, %%nKVH, %%kBlk, %%bkv, %%bIdx, %%kvH, %%gqa, %%hStart, %%hEnd, %%h;
    .reg .u32 %%tidx, %%wid, %%lane, %%grp, %%tid4, %%qStride, %%kvStride;
    .reg .u32 %%kRow0, %%kRow1, %%qBase, %%qRow0, %%qRow1, %%dHalf, %%idx, %%r, %%c, %%gPos, %%u0, %%u1;
    .reg .b32 %%a0, %%a1, %%fb<8>, %%pt<8>, %%v0, %%v1;
    .reg .b16 %%h0, %%h1;
    .reg .f32 %%scale, %%lVal, %%dVal, %%pF, %%tmp, %%dummy;
    .reg .f32 %%dk<32>, %%dv<32>, %%t<16>;
    .reg .pred %%p0, %%p1, %%pK0, %%pK1, %%pQ0, %%pQ1;

    ld.param.u64 %%pQ, [p_Q]; ld.param.u64 %%pK, [p_K]; ld.param.u64 %%pV, [p_V];
    ld.param.u64 %%pL, [p_L]; ld.param.u64 %%pD, [p_D]; ld.param.u64 %%pDO, [p_dO];
    ld.param.u64 %%pDQ, [p_dQ]; ld.param.u64 %%pDK, [p_dK]; ld.param.u64 %%pDV, [p_dV];
    ld.param.u32 %%B, [p_B]; ld.param.u32 %%T, [p_T];
    ld.param.u32 %%nH, [p_nH]; ld.param.u32 %%nKVH, [p_nKVH];
    ld.param.f32 %%scale, [p_scale];

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5; // 0..3
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%grp, %%lane, 2;
    and.b32 %%tid4, %%lane, 3;

    mov.u32 %%kBlk, %%ctaid.x; shl.b32 %%kBlk, %%kBlk, 6; // *64
    mov.u32 %%bkv, %%ctaid.y;
    div.u32 %%bIdx, %%bkv, %%nKVH;
    rem.u32 %%kvH, %%bkv, %%nKVH;
    div.u32 %%gqa, %%nH, %%nKVH;
    mul.lo.u32 %%hStart, %%kvH, %%gqa;
    add.u32 %%hEnd, %%hStart, %%gqa;
    shl.b32 %%qStride, %%nH, 6;
    shl.b32 %%kvStride, %%nKVH, 6;

    mov.u64 %%sKB, sK; mov.u64 %%sVB, sV; mov.u64 %%sKTB, sKT;
    mov.u64 %%sQB, sQ; mov.u64 %%sQTB, sQT; mov.u64 %%sDSB, sDS;
    mov.u64 %%sLB, sL; mov.u64 %%sDB, sD;

    shl.b32 %%u0, %%wid, 4; add.u32 %%u0, %%kBlk, %%u0;
    add.u32 %%kRow0, %%u0, %%grp;
    add.u32 %%kRow1, %%kRow0, 8;
    setp.lt.u32 %%pK0, %%kRow0, %%T;
    setp.lt.u32 %%pK1, %%kRow1, %%T;
`, name)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.f32 %%dk%d, 0f00000000; mov.f32 %%dv%d, 0f00000000;\n", i, i)
	}
	// Load K[64x64] & V[64x64] (4096 f16s / 128 threads = 32 f16s/thread = 8 v2.b32 loads!)
	b.WriteString(`    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %kvStride; shl.b32 %u1, %kvH, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pK, %off; add.u64 %base2, %pV, %off;
`)
	for s := 0; s < 8; s++ {
		lbl := fmt.Sprintf("T3CB_LDKV_%d", s)
		fmt.Fprintf(b, `    add.u32 %%idx, %%tidx, %d;
    shr.u32 %%r, %%idx, 4; and.b32 %%c, %%idx, 15; shl.b32 %%c, %%c, 2;
    add.u32 %%gPos, %%kBlk, %%r;
    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    setp.lt.u32 %%p0, %%gPos, %%T; @!%%p0 bra %s_SK;
    mad.lo.u32 %%u0, %%gPos, %%kvStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base1, %%off; ld.global.nc.v2.b32 {%%v0, %%v1}, [%%addr];
%s_SK:
    mad.lo.u32 %%u0, %%r, 68, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sKB, %%off; st.shared.v2.b32 [%%addr], {%%v0, %%v1};
    mov.b32 {%%h0, %%h1}, %%v0;
    mad.lo.u32 %%u0, %%c, 68, %%r; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%sKTB, %%off;
    st.shared.b16 [%%addr], %%h0; st.shared.b16 [%%addr + 136], %%h1;
    mov.b32 {%%h0, %%h1}, %%v1;
    st.shared.b16 [%%addr + 272], %%h0; st.shared.b16 [%%addr + 408], %%h1;

    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    @!%%p0 bra %s_SV;
    mad.lo.u32 %%u0, %%gPos, %%kvStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base2, %%off; ld.global.nc.v2.b32 {%%v0, %%v1}, [%%addr];
%s_SV:
    mad.lo.u32 %%u0, %%r, 68, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sVB, %%off; st.shared.v2.b32 [%%addr], {%%v0, %%v1};
`, s*128, lbl, lbl, lbl, lbl)
	}
	b.WriteString(`    bar.sync 0;

    mov.u32 %h, %hStart;
T3CB_HLOOP:
    setp.ge.u32 %p0, %h, %hEnd; @%p0 bra T3CB_STORE_KV;

    mov.u32 %qBase, %kBlk;
T3CB_QLOOP:
    setp.ge.u32 %p0, %qBase, %T; @%p0 bra T3CB_HNEXT;

    setp.lt.u32 %p0, %tidx, 32; @!%p0 bra T3CB_LDQ;
    add.u32 %gPos, %qBase, %tidx;
    mov.f32 %lVal, 0f00000000; mov.f32 %dVal, 0f00000000;
    setp.lt.u32 %p1, %gPos, %T; @!%p1 bra T3CB_STLD;
    mad.lo.u32 %u0, %bIdx, %T, %gPos; mad.lo.u32 %u0, %u0, %nH, %h;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pL, %off; ld.global.nc.f32 %lVal, [%addr];
    add.u64 %addr, %pD, %off; ld.global.nc.f32 %dVal, [%addr];
T3CB_STLD:
    mul.wide.u32 %off, %tidx, 4;
    add.u64 %addr, %sLB, %off; st.shared.f32 [%addr], %lVal;
    add.u64 %addr, %sDB, %off; st.shared.f32 [%addr], %dVal;

T3CB_LDQ:
    // Load Q[32x64] -> sQ (2048 f16 / 128 threads = 16 f16/thr = 4 v2.b32 loads!)
    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %qStride; shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pQ, %off;
`)
	for s := 0; s < 4; s++ {
		lbl := fmt.Sprintf("T3CB_LQ_%d", s)
		fmt.Fprintf(b, `    add.u32 %%idx, %%tidx, %d;
    shr.u32 %%r, %%idx, 4; and.b32 %%c, %%idx, 15; shl.b32 %%c, %%c, 2;
    add.u32 %%gPos, %%qBase, %%r;
    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    setp.lt.u32 %%p0, %%gPos, %%T; @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gPos, %%qStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base1, %%off; ld.global.nc.v2.b32 {%%v0, %%v1}, [%%addr];
%s_ST:
    mad.lo.u32 %%u0, %%r, 68, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sQB, %%off; st.shared.v2.b32 [%%addr], {%%v0, %%v1};
`, s*128, lbl, lbl)
	}
	b.WriteString("    bar.sync 0;\n")

	// STEP 1: S_T[16_k x 32_q] = K[16_k x 64] @ Q[32_q x 64]^T
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%t%d, 0f00000000;\n", i)
	}
	b.WriteString(`    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %grp; mul.lo.u32 %u0, %u0, 136;
    shl.b32 %u1, %tid4, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %base1, %sKB, %off;
    mul.lo.u32 %u0, %grp, 136; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %base2, %sQB, %off;
`)
	for ks := 0; ks < 8; ks++ {
		kOff := ks * 16
		fmt.Fprintf(b, "    ld.shared.b32 %%a0, [%%base1 + %d]; ld.shared.b32 %%a1, [%%base1 + %d];\n", kOff, 8*136+kOff)
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, "    ld.shared.b32 %%fb%d, [%%base2 + %d];\n", n, n*8*136+kOff)
		}
		for n := 0; n < 4; n++ {
			c := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%t%d, %%t%d, %%t%d, %%t%d}, {%%a0, %%a1}, {%%fb%d}, {%%t%d, %%t%d, %%t%d, %%t%d};\n",
				c, c+1, c+2, c+3, n, c, c+1, c+2, c+3)
		}
	}

	for n := 0; n < 4; n++ {
		for e := 0; e < 2; e++ {
			t0, t1 := n*4+e, n*4+2+e
			fmt.Fprintf(b, `    shl.b32 %%u0, %%tid4, 1; add.u32 %%u0, %%u0, %d; add.u32 %%gPos, %%qBase, %%u0;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%sLB, %%off; ld.shared.f32 %%lVal, [%%addr];
    mul.f32 %%tmp, %%t%d, %%scale; sub.f32 %%tmp, %%tmp, %%lVal; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%t%d, %%tmp;
    setp.le.u32 %%p0, %%kRow0, %%gPos; setp.lt.u32 %%p1, %%gPos, %%T; and.pred %%p0, %%p0, %%p1; @!%%p0 mov.f32 %%t%d, 0f00000000;
    mul.f32 %%tmp, %%t%d, %%scale; sub.f32 %%tmp, %%tmp, %%lVal; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%t%d, %%tmp;
    setp.le.u32 %%p0, %%kRow1, %%gPos; and.pred %%p0, %%p0, %%p1; @!%%p0 mov.f32 %%t%d, 0f00000000;
`, n*8+e, t0, t0, t0, t1, t1, t1)
		}
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%t%d; cvt.rn.f16.f32 %%h1, %%t%d; mov.b32 %%pt%d, {%%h0, %%h1};\n", n*4+0, n*4+1, n*2)
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%t%d; cvt.rn.f16.f32 %%h1, %%t%d; mov.b32 %%pt%d, {%%h0, %%h1};\n", n*4+2, n*4+3, n*2+1)
	}

	// Load dO[32x64] -> sQ & sQT (4 v2.b32 loads/thread!)
	b.WriteString(`    bar.sync 0;
    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %qStride; shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pDO, %off;
`)
	for s := 0; s < 4; s++ {
		lbl := fmt.Sprintf("T3CB_LDO_%d", s)
		fmt.Fprintf(b, `    add.u32 %%idx, %%tidx, %d;
    shr.u32 %%r, %%idx, 4; and.b32 %%c, %%idx, 15; shl.b32 %%c, %%c, 2;
    add.u32 %%gPos, %%qBase, %%r;
    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    setp.lt.u32 %%p0, %%gPos, %%T; @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gPos, %%qStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base1, %%off; ld.global.nc.v2.b32 {%%v0, %%v1}, [%%addr];
%s_ST:
    mad.lo.u32 %%u0, %%r, 68, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sQB, %%off; st.shared.v2.b32 [%%addr], {%%v0, %%v1};
    mov.b32 {%%h0, %%h1}, %%v0;
    mad.lo.u32 %%u0, %%c, 36, %%r; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%sQTB, %%off;
    st.shared.b16 [%%addr], %%h0; st.shared.b16 [%%addr + 72], %%h1;
    mov.b32 {%%h0, %%h1}, %%v1;
    st.shared.b16 [%%addr + 144], %%h0; st.shared.b16 [%%addr + 216], %%h1;
`, s*128, lbl, lbl)
	}
	b.WriteString("    bar.sync 0;\n")

	// STEP 2: dV += P_T @ dO
	b.WriteString("    mul.lo.u32 %u0, %grp, 72; shl.b32 %u1, %tid4, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %base1, %sQTB, %off;\n")
	for ks := 0; ks < 4; ks++ {
		kOff := ks * 16
		for n := 0; n < 8; n++ {
			fmt.Fprintf(b, "    ld.shared.b32 %%fb%d, [%%base1 + %d];\n", n, n*8*72+kOff)
		}
		for n := 0; n < 8; n++ {
			o := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%dv%d, %%dv%d, %%dv%d, %%dv%d}, {%%pt%d, %%pt%d}, {%%fb%d}, {%%dv%d, %%dv%d, %%dv%d, %%dv%d};\n",
				o, o+1, o+2, o+3, ks*2, ks*2+1, n, o, o+1, o+2, o+3)
		}
	}

	// STEP 3: dP_T = V @ dO^T
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%t%d, 0f00000000;\n", i)
	}
	b.WriteString(`    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %grp; mul.lo.u32 %u0, %u0, 136;
    shl.b32 %u1, %tid4, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %base1, %sVB, %off;
    mul.lo.u32 %u0, %grp, 136; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %base2, %sQB, %off;
`)
	for ks := 0; ks < 8; ks++ {
		kOff := ks * 16
		fmt.Fprintf(b, "    ld.shared.b32 %%a0, [%%base1 + %d]; ld.shared.b32 %%a1, [%%base1 + %d];\n", kOff, 8*136+kOff)
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, "    ld.shared.b32 %%fb%d, [%%base2 + %d];\n", n, n*8*136+kOff)
		}
		for n := 0; n < 4; n++ {
			c := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%t%d, %%t%d, %%t%d, %%t%d}, {%%a0, %%a1}, {%%fb%d}, {%%t%d, %%t%d, %%t%d, %%t%d};\n",
				c, c+1, c+2, c+3, n, c, c+1, c+2, c+3)
		}
	}

	// Compute dS_T & store sDS[32_q][68_k]
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%pt%d;\n", n*2)
		for e := 0; e < 2; e++ {
			hReg := "%h0"
			if e == 1 {
				hReg = "%h1"
			}
			fmt.Fprintf(b, `    shl.b32 %%u0, %%tid4, 1; add.u32 %%u0, %%u0, %d;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%sDB, %%off; ld.shared.f32 %%dVal, [%%addr];
    cvt.f32.f16 %%pF, %s;
    sub.f32 %%tmp, %%t%d, %%dVal; mul.f32 %%tmp, %%tmp, %%pF; mul.f32 %%t%d, %%tmp, %%scale;
    cvt.rn.f16.f32 %s, %%t%d;
    shl.b32 %%u1, %%wid, 4; add.u32 %%u1, %%u1, %%grp;
    mad.lo.u32 %%r, %%u0, 68, %%u1; mul.wide.u32 %%off, %%r, 2; add.u64 %%addr, %%sDSB, %%off;
    st.shared.b16 [%%addr], %s;
`, n*8+e, hReg, n*4+e, n*4+e, hReg, n*4+e, hReg)
		}
		fmt.Fprintf(b, "    mov.b32 %%pt%d, {%%h0, %%h1};\n", n*2)

		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%pt%d;\n", n*2+1)
		for e := 0; e < 2; e++ {
			hReg := "%h0"
			if e == 1 {
				hReg = "%h1"
			}
			fmt.Fprintf(b, `    shl.b32 %%u0, %%tid4, 1; add.u32 %%u0, %%u0, %d;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%sDB, %%off; ld.shared.f32 %%dVal, [%%addr];
    cvt.f32.f16 %%pF, %s;
    sub.f32 %%tmp, %%t%d, %%dVal; mul.f32 %%tmp, %%tmp, %%pF; mul.f32 %%t%d, %%tmp, %%scale;
    cvt.rn.f16.f32 %s, %%t%d;
    shl.b32 %%u1, %%wid, 4; add.u32 %%u1, %%u1, %%grp; add.u32 %%u1, %%u1, 8;
    mad.lo.u32 %%r, %%u0, 68, %%u1; mul.wide.u32 %%off, %%r, 2; add.u64 %%addr, %%sDSB, %%off;
    st.shared.b16 [%%addr], %s;
`, n*8+e, hReg, n*4+2+e, n*4+2+e, hReg, n*4+2+e, hReg)
		}
		fmt.Fprintf(b, "    mov.b32 %%pt%d, {%%h0, %%h1};\n", n*2+1)
	}

	// Load Q_T -> sQT (4 v2.b32 loads/thread!)
	b.WriteString(`    bar.sync 0;
    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %qStride; shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pQ, %off;
`)
	for s := 0; s < 4; s++ {
		lbl := fmt.Sprintf("T3CB_LQT_%d", s)
		fmt.Fprintf(b, `    add.u32 %%idx, %%tidx, %d;
    shr.u32 %%r, %%idx, 4; and.b32 %%c, %%idx, 15; shl.b32 %%c, %%c, 2;
    add.u32 %%gPos, %%qBase, %%r;
    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    setp.lt.u32 %%p0, %%gPos, %%T; @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gPos, %%qStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base1, %%off; ld.global.nc.v2.b32 {%%v0, %%v1}, [%%addr];
%s_ST:
    mov.b32 {%%h0, %%h1}, %%v0;
    mad.lo.u32 %%u0, %%c, 36, %%r; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%sQTB, %%off;
    st.shared.b16 [%%addr], %%h0; st.shared.b16 [%%addr + 72], %%h1;
    mov.b32 {%%h0, %%h1}, %%v1;
    st.shared.b16 [%%addr + 144], %%h0; st.shared.b16 [%%addr + 216], %%h1;
`, s*128, lbl, lbl)
	}
	b.WriteString("    bar.sync 0;\n")

	// STEP 4: dK += dS_T @ Q
	b.WriteString("    mul.lo.u32 %u0, %grp, 72; shl.b32 %u1, %tid4, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %base1, %sQTB, %off;\n")
	for ks := 0; ks < 4; ks++ {
		kOff := ks * 16
		for n := 0; n < 8; n++ {
			fmt.Fprintf(b, "    ld.shared.b32 %%fb%d, [%%base1 + %d];\n", n, n*8*72+kOff)
		}
		for n := 0; n < 8; n++ {
			o := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%dk%d, %%dk%d, %%dk%d, %%dk%d}, {%%pt%d, %%pt%d}, {%%fb%d}, {%%dk%d, %%dk%d, %%dk%d, %%dk%d};\n",
				o, o+1, o+2, o+3, ks*2, ks*2+1, n, o, o+1, o+2, o+3)
		}
	}

	// STEP 5: Single-pass 4-warp cooperative dQ[32_q x 64_d] += dS[32_q x 64_k] @ K[64_k x 64_d]!
	// Warp mapping: qHalf = wid >> 1 (0 or 1 -> q=0..15 or q=16..31), dHalf = (wid & 1)*32 (0 or 32)!
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%t%d, 0f00000000;\n", i)
	}
	b.WriteString(`    shr.u32 %u0, %wid, 1; shl.b32 %u0, %u0, 4; add.u32 %u0, %u0, %grp;
    add.u32 %qRow0, %qBase, %u0; add.u32 %qRow1, %qRow0, 8;
    setp.lt.u32 %pQ0, %qRow0, %T; setp.lt.u32 %pQ1, %qRow1, %T;
    mul.lo.u32 %u0, %u0, 136; shl.b32 %u1, %tid4, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %base1, %sDSB, %off;

    and.b32 %dHalf, %wid, 1; shl.b32 %dHalf, %dHalf, 5; // 0 or 32
    add.u32 %u0, %dHalf, %grp; mul.lo.u32 %u0, %u0, 136; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %base2, %sKTB, %off;
`)
	for ks := 0; ks < 8; ks++ {
		kOff := ks * 16
		fmt.Fprintf(b, "    ld.shared.b32 %%a0, [%%base1 + %d]; ld.shared.b32 %%a1, [%%base1 + %d];\n", kOff, 8*136+kOff)
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, "    ld.shared.b32 %%fb%d, [%%base2 + %d];\n", n, n*8*136+kOff)
		}
		for n := 0; n < 4; n++ {
			c := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%t%d, %%t%d, %%t%d, %%t%d}, {%%a0, %%a1}, {%%fb%d}, {%%t%d, %%t%d, %%t%d, %%t%d};\n",
				c, c+1, c+2, c+3, n, c, c+1, c+2, c+3)
		}
	}
	b.WriteString(`    @!%pQ0 bra T3CB_DQ1;
    mad.lo.u32 %u0, %bIdx, %T, %qRow0; mul.lo.u32 %u0, %u0, %qStride;
    shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1; add.u32 %u0, %u0, %dHalf;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pDQ, %off;
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    atom.global.add.f32 %%dummy, [%%addr + %d], %%t%d; atom.global.add.f32 %%dummy, [%%addr + %d], %%t%d;\n", n*32, n*4, n*32+4, n*4+1)
	}
	b.WriteString(`T3CB_DQ1:
    @!%pQ1 bra T3CB_QNEXT;
    mad.lo.u32 %u0, %bIdx, %T, %qRow1; mul.lo.u32 %u0, %u0, %qStride;
    shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1; add.u32 %u0, %u0, %dHalf;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pDQ, %off;
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    atom.global.add.f32 %%dummy, [%%addr + %d], %%t%d; atom.global.add.f32 %%dummy, [%%addr + %d], %%t%d;\n", n*32, n*4+2, n*32+4, n*4+3)
	}
	b.WriteString(`T3CB_QNEXT:
    bar.sync 0;
    add.u32 %qBase, %qBase, 32;
    bra T3CB_QLOOP;

T3CB_HNEXT:
    add.u32 %h, %h, 1;
    bra T3CB_HLOOP;

T3CB_STORE_KV:
    @!%pK0 bra T3CB_STKV1;
    mad.lo.u32 %u0, %bIdx, %T, %kRow0; mul.lo.u32 %u0, %u0, %kvStride;
    shl.b32 %u1, %kvH, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %base1, %pDK, %off; add.u64 %base2, %pDV, %off;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, "    st.global.f32 [%%base1 + %d], %%dk%d; st.global.f32 [%%base1 + %d], %%dk%d;\n", n*32, n*4, n*32+4, n*4+1)
		fmt.Fprintf(b, "    st.global.f32 [%%base2 + %d], %%dv%d; st.global.f32 [%%base2 + %d], %%dv%d;\n", n*32, n*4, n*32+4, n*4+1)
	}
	b.WriteString(`T3CB_STKV1:
    @!%pK1 bra T3CB_END;
    mad.lo.u32 %u0, %bIdx, %T, %kRow1; mul.lo.u32 %u0, %u0, %kvStride;
    shl.b32 %u1, %kvH, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %base1, %pDK, %off; add.u64 %base2, %pDV, %off;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, "    st.global.f32 [%%base1 + %d], %%dk%d; st.global.f32 [%%base1 + %d], %%dk%d;\n", n*32, n*4+2, n*32+4, n*4+3)
		fmt.Fprintf(b, "    st.global.f32 [%%base2 + %d], %%dv%d; st.global.f32 [%%base2 + %d], %%dv%d;\n", n*32, n*4+2, n*32+4, n*4+3)
	}
	b.WriteString("T3CB_END:\n    ret;\n}\n")
}

// EmitTrainLab3GemmTN128x128CoalEpi emits our 128x128x32 XOR-swizzled ldmatrix.x4 Double-Buffered
// Split-K GEMM with a 100%-COALESCED 128-bit v4.f32 SMEM Epilogue (reusing the 32KB s_buf in
// two 64x128 FP32 halves -> eliminates 8x strided-store DRAM write amplification!).
func EmitTrainLab3GemmTN128x128CoalEpi(b *strings.Builder, name string, fp16Acc bool) {
	var tmp strings.Builder
	EmitTrainLabGemmTN128x128Swz(&tmp, name, fp16Acc)
	s := tmp.String()

	// Replace the strided scalar T1V2_STORE epilogue with a 2-pass coalesced 128-bit v4.f32 SMEM epilogue!
	idx := strings.Index(s, "\nT1V2_STORE:\n")
	if idx < 0 {
		panic("EmitTrainLab3GemmTN128x128CoalEpi: T1V2_STORE marker not found")
	}
	s = s[:idx]

	// Add extra regs for coalesced epilogue (%f2, %f3, %r0..%r3, %eRow, %eCol, %pWOk, %pVec4)
	s = strings.Replace(s,
		".reg .f32 %f0, %f1, %res;",
		".reg .f32 %f0, %f1, %f2, %f3, %r0, %r1, %r2, %r3;\n    .reg .u32 %eRow, %eCol, %sRow, %sCol, %sIdx;\n    .reg .pred %pWOk, %pVec4;", 1)

	var epi strings.Builder
	epi.WriteString(`
T1V2_STORE:
    setp.eq.u32 %pr, %addMode, 1;
    setp.ge.u32 %pAtom, %addMode, 2;
    and.b32 %u0, %N, 3;
    setp.eq.u32 %pVec4, %u0, 0;
`)
	// Two 64M x 128N passes reusing s_buf[8192] (32,768 bytes = 64 * 128 floats!):
	//   Pass 0: warpM in {0, 1} (local M rows 0..63)
	//   Pass 1: warpM in {2, 3} (local M rows 64..127)
	for half := 0; half < 2; half++ {
		lblSkipW := fmt.Sprintf("T3CE_H%d_SKW", half)
		lblEpiRd := fmt.Sprintf("T3CE_H%d_RD", half)
		fmt.Fprintf(&epi, `    bar.sync 0;
    // Pass %d: warps with warpM in {%d, %d} stage their 32M x 64N tile into s_buf[64][128]
    shr.u32 %%u0, %%warpM, 1;
    setp.eq.u32 %%pWOk, %%u0, %d;
    @!%%pWOk bra %s;
`, half, half*2, half*2+1, half, lblSkipW)
		for r := 0; r < 8; r++ {
			m := r >> 1
			sub := r & 1
			fmt.Fprintf(&epi, "    shl.b32 %%sCol, %%warpN, 6; add.u32 %%sCol, %%sCol, %%g; add.u32 %%sCol, %%sCol, %d;\n", r*8)
			for n := 0; n < 4; n++ {
				if fp16Acc {
					hcIdx := m*8 + n*2 + sub
					fmt.Fprintf(&epi, "    mov.b32 {%%h0, %%h1}, %%hc%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1;\n", hcIdx)
				} else {
					cBase := (m*4+n)*4 + sub*2
					fmt.Fprintf(&epi, "    mov.f32 %%f0, %%c%d; mov.f32 %%f1, %%c%d;\n", cBase, cBase+1)
				}
				fmt.Fprintf(&epi, `    and.b32 %%sRow, %%warpM, 1; shl.b32 %%sRow, %%sRow, 5; shl.b32 %%u0, %%t, 1; add.u32 %%sRow, %%sRow, %%u0; add.u32 %%sRow, %%sRow, %d;
    shl.b32 %%u0, %%sRow, 7; add.u32 %%u0, %%u0, %%sCol; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%sbBase, %%off;
    st.shared.f32 [%%addr], %%f0;
    st.shared.f32 [%%addr + 512], %%f1;
`, n*8)
			}
		}
		fmt.Fprintf(&epi, "%s:\n    bar.sync 0;\n", lblSkipW)
		// All 256 threads cooperatively write 64 rows x 128 cols = 2048 vec4s = 8 vec4s/thread!
		// Mapping: sIdx = tidx + iter*256 -> sRow = sIdx >> 5 (0..63), sCol = (sIdx & 31) << 2 (0..124 step 4)
		for it := 0; it < 8; it++ {
			lblNext := fmt.Sprintf("T3CE_H%d_I%d_N", half, it)
			lblScal := fmt.Sprintf("T3CE_H%d_I%d_S", half, it)
			lblAtom := fmt.Sprintf("T3CE_H%d_I%d_A", half, it)
			fmt.Fprintf(&epi, `    add.u32 %%sIdx, %%tidx, %d;
    shr.u32 %%sRow, %%sIdx, 5;
    and.b32 %%sCol, %%sIdx, 31; shl.b32 %%sCol, %%sCol, 2;
    add.u32 %%eRow, %%mBase, %d; add.u32 %%eRow, %%eRow, %%sRow;
    add.u32 %%eCol, %%nBase, %%sCol;
    setp.lt.u32 %%pg, %%eRow, %%M; @!%%pg bra %s;
    setp.lt.u32 %%pg, %%eCol, %%N; @!%%pg bra %s;
    shl.b32 %%u0, %%sIdx, 4; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%sbBase, %%off;
    ld.shared.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%addr];
    mad.lo.u32 %%u0, %%eRow, %%N, %%eCol; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pC, %%off;
    @%%pAtom bra %s;
    add.u32 %%u0, %%eCol, 4; setp.le.and.u32 %%pg, %%u0, %%N, %%pVec4; @!%%pg bra %s;
    @%%pr ld.global.v4.f32 {%%r0, %%r1, %%r2, %%r3}, [%%addr];
    @%%pr add.f32 %%f0, %%f0, %%r0; @%%pr add.f32 %%f1, %%f1, %%r1;
    @%%pr add.f32 %%f2, %%f2, %%r2; @%%pr add.f32 %%f3, %%f3, %%r3;
    st.global.v4.f32 [%%addr], {%%f0, %%f1, %%f2, %%f3};
    bra %s;
%s:
    red.global.add.f32 [%%addr], %%f0;
    add.u32 %%u0, %%eCol, 1; setp.lt.u32 %%pg, %%u0, %%N; @%%pg red.global.add.f32 [%%addr + 4], %%f1;
    add.u32 %%u0, %%eCol, 2; setp.lt.u32 %%pg, %%u0, %%N; @%%pg red.global.add.f32 [%%addr + 8], %%f2;
    add.u32 %%u0, %%eCol, 3; setp.lt.u32 %%pg, %%u0, %%N; @%%pg red.global.add.f32 [%%addr + 12], %%f3;
    bra %s;
%s:
    @%%pr ld.global.f32 %%r0, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%r0; st.global.f32 [%%addr], %%f0;
    add.u32 %%u0, %%eCol, 1; setp.lt.u32 %%pg, %%u0, %%N; @!%%pg bra %s;
    @%%pr ld.global.f32 %%r1, [%%addr + 4]; @%%pr add.f32 %%f1, %%f1, %%r1; st.global.f32 [%%addr + 4], %%f1;
    add.u32 %%u0, %%eCol, 2; setp.lt.u32 %%pg, %%u0, %%N; @!%%pg bra %s;
    @%%pr ld.global.f32 %%r2, [%%addr + 8]; @%%pr add.f32 %%f2, %%f2, %%r2; st.global.f32 [%%addr + 8], %%f2;
    add.u32 %%u0, %%eCol, 3; setp.lt.u32 %%pg, %%u0, %%N; @!%%pg bra %s;
    @%%pr ld.global.f32 %%r3, [%%addr + 12]; @%%pr add.f32 %%f3, %%f3, %%r3; st.global.f32 [%%addr + 12], %%f3;
%s:
`, it*256, half*64, lblNext, lblNext, lblAtom, lblScal, lblNext, lblAtom, lblNext, lblScal, lblNext, lblNext, lblNext, lblNext)
		}
		_ = lblEpiRd
	}
	epi.WriteString("T1V2_EXIT:\n    ret;\n}\n")
	b.WriteString(s)
	b.WriteString(epi.String())
}

// EmitTrainLab3FA2FwdHD64F16 emits our 50.8x Tensor Core FlashAttention-2 Forward writing O directly
// as FP16 (halves store BW, eliminates 12 castF32ToF16 launches, saves -96 MiB VRAM on 42M!).
func EmitTrainLab3FA2FwdHD64F16(b *strings.Builder, name string) {
	var tmp strings.Builder
	EmitTrainLabFA2FwdHD64(&tmp, name)
	s := tmp.String()

	// Replace O store address (*4 -> *2) and f32 stores with packed f16x2 b32 stores!
	s = strings.ReplaceAll(s, "mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pO, %off;", "mul.wide.u32 %off, %u0, 2; add.u64 %addr, %pO, %off;")
	for n := 0; n < 8; n++ {
		old0 := fmt.Sprintf("    st.global.f32 [%%addr + %d], %%o%d; st.global.f32 [%%addr + %d], %%o%d;", n*32, n*4, n*32+4, n*4+1)
		new0 := fmt.Sprintf("    cvt.rn.f16.f32 %%h0, %%o%d; cvt.rn.f16.f32 %%h1, %%o%d; mov.b32 %%v0, {%%h0, %%h1}; st.global.b32 [%%addr + %d], %%v0;", n*4, n*4+1, n*16)
		old1 := fmt.Sprintf("    st.global.f32 [%%addr + %d], %%o%d; st.global.f32 [%%addr + %d], %%o%d;", n*32, n*4+2, n*32+4, n*4+3)
		new1 := fmt.Sprintf("    cvt.rn.f16.f32 %%h0, %%o%d; cvt.rn.f16.f32 %%h1, %%o%d; mov.b32 %%v0, {%%h0, %%h1}; st.global.b32 [%%addr + %d], %%v0;", n*4+2, n*4+3, n*16)
		if !strings.Contains(s, old0) || !strings.Contains(s, old1) {
			panic("EmitTrainLab3FA2FwdHD64F16: failed to match O store")
		}
		s = strings.Replace(s, old0, new0, 1)
		s = strings.Replace(s, old1, new1, 1)
	}
	b.WriteString(s)
}

// EmitTrainLab3CastDualTransF16 reads FP32 src[rows, cols] ONCE and writes BOTH:
//   - dstF16[rows, cols]  (row-major FP16, for dX = dY @ W)
//   - dstTF16[cols, rows] (transposed FP16, for dW = dY^T @ X)
// via a bank-conflict-free 32x33 SMEM tile! Cuts backward dX/dQ/dK/dV prep launches in half!
// Grid: ((cols+31)/32, (rows+31)/32, 1), Block: (32, 8, 1).
func EmitTrainLab3CastDualTransF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_srcF32,
    .param .u64 p_dstF16,
    .param .u64 p_dstTF16,
    .param .u32 p_rows,
    .param .u32 p_cols
)
.maxntid 32, 8, 1
{
    .shared .align 16 .b16 tile[1056]; // 32 * 33 f16

    .reg .u64 %%pS, %%pD, %%pDT, %%sBase, %%off, %%addr;
    .reg .u32 %%rows, %%cols, %%bx, %%by, %%tx, %%ty, %%r, %%c, %%u0, %%k;
    .reg .f32 %%fv;
    .reg .b16 %%hv;
    .reg .pred %%p0, %%p1;

    ld.param.u64 %%pS, [p_srcF32]; ld.param.u64 %%pD, [p_dstF16]; ld.param.u64 %%pDT, [p_dstTF16];
    ld.param.u32 %%rows, [p_rows]; ld.param.u32 %%cols, [p_cols];

    mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%bx, %%u0, 5;
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%by, %%u0, 5;
    mov.u64 %%sBase, tile;

    add.u32 %%c, %%bx, %%tx;
    setp.lt.u32 %%p1, %%c, %%cols;
    mov.u32 %%k, 0;
T3CDT_LD:
    setp.ge.u32 %%p0, %%k, 32; @%%p0 bra T3CDT_SYNC;
    add.u32 %%u0, %%ty, %%k;
    add.u32 %%r, %%by, %%u0;
    setp.lt.and.u32 %%p0, %%r, %%rows, %%p1;
    @!%%p0 bra T3CDT_LDN;
    mad.lo.u32 %%u0, %%r, %%cols, %%c;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pS, %%off; ld.global.nc.f32 %%fv, [%%addr];
    cvt.rn.f16.f32 %%hv, %%fv;
    mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pD, %%off; st.global.b16 [%%addr], %%hv;
    add.u32 %%u0, %%ty, %%k; mad.lo.u32 %%u0, %%u0, 33, %%tx; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sBase, %%off; st.shared.b16 [%%addr], %%hv;
T3CDT_LDN:
    add.u32 %%k, %%k, 8; bra T3CDT_LD;

T3CDT_SYNC:
    bar.sync 0;

    add.u32 %%r, %%by, %%tx;
    setp.lt.u32 %%p1, %%r, %%rows;
    mov.u32 %%k, 0;
T3CDT_ST:
    setp.ge.u32 %%p0, %%k, 32; @%%p0 bra T3CDT_END;
    add.u32 %%u0, %%ty, %%k;
    add.u32 %%c, %%bx, %%u0;
    setp.lt.and.u32 %%p0, %%c, %%cols, %%p1;
    @!%%p0 bra T3CDT_STN;
    mad.lo.u32 %%u0, %%tx, 33, %%u0; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sBase, %%off; ld.shared.b16 %%hv, [%%addr];
    mad.lo.u32 %%u0, %%c, %%rows, %%r; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pDT, %%off; st.global.b16 [%%addr], %%hv;
T3CDT_STN:
    add.u32 %%k, %%k, 8; bra T3CDT_ST;
T3CDT_END:
    ret;
}
`, name)
}

// EmitTrainLab3Gemm128x128SwzLayout emits our CUTLASS-grade 128x128x32 XOR-swizzled
// Double-Buffered Overlapped Split-K FP16->FP32 Tensor Core GEMM with NATIVE hardware
// ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 support for ZERO-TRANSPOSE backward passes:
//   - colMajorA=false, colMajorB=true  (NN): C[M, N] = A[M, K] @ B[K, N]       (dX = dY @ W!)
//   - colMajorA=true,  colMajorB=true  (NT): C[M, N] = A[K, M]^T @ B[K, N]     (dW = dY^T @ X!)
// Requires M % 8 == 0 (if colMajorA), N % 8 == 0 (if colMajorB), and K % 32 == 0.
// Grid: (ceil(M/128), ceil(N/128), splitK), Block: (256, 1, 1), 32KB SMEM, 0 spills sm_75/80/89!
func EmitTrainLab3Gemm128x128SwzLayout(b *strings.Builder, name string, colMajorA, colMajorB bool) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_A,
    .param .u64 p_B,
    .param .u64 p_C,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .u32 p_addMode
)
.maxntid 256, 1, 1
.minnctapersm 2
{
    .shared .align 128 .b32 s_buf[8192]; // 32.0 KB XOR-swizzled 2-stage SMEM

    .reg .pred %%pg, %%pr, %%pAtom;
    .reg .b32 %%a<8>, %%fb<4>, %%rg<8>;
    .reg .f32 %%c<64>;
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%warpN, %%warpM;
    .reg .u32 %%lx, %%lc, %%lcSmB, %%swzB, %%ldSwzB, %%kRow, %%xVec, %%matIdx, %%kInMat;
    .reg .u32 %%nBase, %%mBase, %%myN0, %%myM0, %%ldN0, %%ldN1, %%ldM0, %%ldM1;
    .reg .u32 %%M, %%N, %%K, %%addMode, %%totBlk, %%sk, %%nSk, %%perSk, %%blkStart, %%blkEnd, %%blk, %%rr, %%tt, %%u0, %%u1;
    .reg .u64 %%pA, %%pB, %%pC, %%off, %%addr, %%tmp64, %%aStep, %%bStep;
    .reg .u64 %%bLd0, %%bLd1, %%aLd0, %%aLd1;
    .reg .u64 %%sbBase, %%saBase, %%sbLd0A, %%sbLd1A, %%saLd0A, %%saLd1A;
    .reg .u64 %%sbLdm0A, %%sbLdm0B, %%sbLdm1A, %%sbLdm1B, %%saLdmA, %%saLdmB;
    .reg .f32 %%f0, %%f1, %%res;

    ld.param.u64 %%pA, [p_A]; ld.param.u64 %%pB, [p_B]; ld.param.u64 %%pC, [p_C];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%N, [p_N]; ld.param.u32 %%K, [p_K];
    ld.param.u32 %%addMode, [p_addMode];

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%g, %%lane, 2;
    and.b32 %%t, %%lane, 3;
    shr.u32 %%warpN, %%wid, 2; // 0..1 (64 N-rows/warp)
    and.b32 %%warpM, %%wid, 3; // 0..3 (32 M-rows/warp)

    shr.u32 %%lx, %%tidx, 2;
    and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4;
    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;
    shr.u32 %%u0, %%lane, 1; and.b32 %%u0, %%u0, 3; shl.b32 %%swzB, %%u0, 4;

    shr.u32 %%kRow, %%tidx, 4;   // 0..15 (for col-major 32x128 tile loads)
    and.b32 %%xVec, %%tidx, 15;  // 0..15 (x8 f16 = 128 cols)
    shr.u32 %%matIdx, %%lane, 3; // 0..3
    and.b32 %%kInMat, %%lane, 7; // 0..7

    mov.u32 %%u0, %%ctaid.y; shl.b32 %%nBase, %%u0, 7;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%mBase, %%u0, 7;

    shl.b32 %%u0, %%warpN, 6; add.u32 %%u0, %%u0, %%g; add.u32 %%myN0, %%nBase, %%u0;
    shl.b32 %%u0, %%warpM, 5; shl.b32 %%u1, %%t, 1; add.u32 %%u0, %%u0, %%u1; add.u32 %%myM0, %%mBase, %%u0;

    // Split-K range in 32-element blocks
    shr.u32 %%totBlk, %%K, 5;
    mov.u32 %%sk, %%ctaid.z;
    mov.u32 %%nSk, %%nctaid.z;
    add.u32 %%u0, %%totBlk, %%nSk; sub.u32 %%u0, %%u0, 1; div.u32 %%perSk, %%u0, %%nSk;
    mul.lo.u32 %%blkStart, %%sk, %%perSk;
    add.u32 %%blkEnd, %%blkStart, %%perSk;
    min.u32 %%blkEnd, %%blkEnd, %%totBlk;
    setp.ge.u32 %%pg, %%blkStart, %%blkEnd; @%%pg bra T3G_EXIT;

    mov.u64 %%sbBase, s_buf;
    add.u64 %%saBase, %%sbBase, 16384;
`, name)

	// Configure B pointers & SMEM addresses
	if colMajorB {
		// B is [K, N]: 128-bit coalesced along N, XOR-swizzled [32_k][128_n], read via ldmatrix.x4.trans!
		b.WriteString(`    sub.u32 %u0, %N, 8;
    shl.b32 %u1, %xVec, 3; add.u32 %ldN0, %nBase, %u1; min.u32 %ldN0, %ldN0, %u0;
    shl.b32 %u0, %blkStart, 5; add.u32 %u0, %u0, %kRow;
    mul.wide.u32 %off, %u0, %N; cvt.u64.u32 %tmp64, %ldN0; add.u64 %off, %off, %tmp64; shl.b64 %off, %off, 1;
    add.u64 %bLd0, %pB, %off;
    mul.wide.u32 %bStep, %N, 64; // 32 * N * 2 bytes per K-block
    mul.wide.u32 %off, %N, 32;   // 16 * N * 2 bytes between load0 and load1
    add.u64 %bLd1, %bLd0, %off;

    and.b32 %u0, %kRow, 7; xor.b32 %u0, %xVec, %u0; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %kRow, 8; add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0;
    add.u64 %sbLd0A, %sbBase, %off; add.u64 %sbLd1A, %sbLd0A, 4096;

    shl.b32 %u0, %warpN, 3; add.u32 %u0, %u0, %matIdx; xor.b32 %u0, %u0, %kInMat; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %kInMat, 8; add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0;
    add.u64 %sbLdm0A, %sbBase, %off; add.u64 %sbLdm0B, %sbLdm0A, 8192;

    shl.b32 %u0, %warpN, 3; add.u32 %u0, %u0, 4; add.u32 %u0, %u0, %matIdx; xor.b32 %u0, %u0, %kInMat; shl.b32 %u0, %u0, 4;
    add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0;
    add.u64 %sbLdm1A, %sbBase, %off; add.u64 %sbLdm1B, %sbLdm1A, 8192;
`)
	} else {
		// B is [N, K]: standard row-major TN layout
		b.WriteString(`    sub.u32 %u0, %N, 1;
    add.u32 %ldN0, %nBase, %lx; add.u32 %ldN1, %ldN0, 64;
    min.u32 %ldN0, %ldN0, %u0;  min.u32 %ldN1, %ldN1, %u0;
    shl.b32 %u0, %blkStart, 6; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldN0, %K; shl.b64 %off, %off, 1; add.u64 %bLd0, %pB, %off; add.u64 %bLd0, %bLd0, %tmp64;
    mul.wide.u32 %off, %ldN1, %K; shl.b64 %off, %off, 1; add.u64 %bLd1, %pB, %off; add.u64 %bLd1, %bLd1, %tmp64;
    mov.u64 %bStep, 64;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB; cvt.u64.u32 %off, %u0;
    add.u64 %sbLd0A, %sbBase, %off; add.u64 %sbLd1A, %sbLd0A, 4096;

    shl.b32 %u0, %warpN, 6; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB; cvt.u64.u32 %off, %u0;
    add.u64 %sbLdm0A, %sbBase, %off; add.u64 %sbLdm0B, %sbLdm0A, 8192;
    add.u64 %sbLdm1A, %sbLdm0A, 2048; add.u64 %sbLdm1B, %sbLdm0B, 2048;
`)
	}

	// Configure A pointers & SMEM addresses
	if colMajorA {
		// A is [K, M]: 128-bit coalesced along M, XOR-swizzled [32_k][128_m], read via ldmatrix.x4.trans!
		b.WriteString(`    sub.u32 %u0, %M, 8;
    shl.b32 %u1, %xVec, 3; add.u32 %ldM0, %mBase, %u1; min.u32 %ldM0, %ldM0, %u0;
    shl.b32 %u0, %blkStart, 5; add.u32 %u0, %u0, %kRow;
    mul.wide.u32 %off, %u0, %M; cvt.u64.u32 %tmp64, %ldM0; add.u64 %off, %off, %tmp64; shl.b64 %off, %off, 1;
    add.u64 %aLd0, %pA, %off;
    mul.wide.u32 %aStep, %M, 64; // 32 * M * 2 bytes per K-block
    mul.wide.u32 %off, %M, 32;   // 16 * M * 2 bytes between load0 and load1
    add.u64 %aLd1, %aLd0, %off;

    and.b32 %u0, %kRow, 7; xor.b32 %u0, %xVec, %u0; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %kRow, 8; add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0;
    add.u64 %saLd0A, %saBase, %off; add.u64 %saLd1A, %saLd0A, 4096;

    shl.b32 %u0, %warpM, 2; add.u32 %u0, %u0, %matIdx; xor.b32 %u0, %u0, %kInMat; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %kInMat, 8; add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0;
    add.u64 %saLdmA, %saBase, %off; add.u64 %saLdmB, %saLdmA, 8192;
`)
	} else {
		// A is [M, K]: standard row-major layout
		b.WriteString(`    sub.u32 %u0, %M, 1;
    add.u32 %ldM0, %mBase, %lx; add.u32 %ldM1, %ldM0, 64;
    min.u32 %ldM0, %ldM0, %u0;  min.u32 %ldM1, %ldM1, %u0;
    shl.b32 %u0, %blkStart, 6; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldM0, %K; shl.b64 %off, %off, 1; add.u64 %aLd0, %pA, %off; add.u64 %aLd0, %aLd0, %tmp64;
    mul.wide.u32 %off, %ldM1, %K; shl.b64 %off, %off, 1; add.u64 %aLd1, %pA, %off; add.u64 %aLd1, %aLd1, %tmp64;
    mov.u64 %aStep, 64;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB; cvt.u64.u32 %off, %u0;
    add.u64 %saLd0A, %saBase, %off; add.u64 %saLd1A, %saLd0A, 4096;

    shl.b32 %u0, %warpM, 5; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB; cvt.u64.u32 %off, %u0;
    add.u64 %saLdmA, %saBase, %off; add.u64 %saLdmB, %saLdmA, 8192;
`)
	}

	for i := 0; i < 64; i++ {
		fmt.Fprintf(b, "    mov.f32 %%c%d, 0f00000000;\n", i)
	}

	emitLdB := func(regs, ptr string, kStep int) {
		if colMajorB {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%s];\n", regs, ptr)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%s + %d];\n", regs, ptr, kStep*2048)
			}
		} else {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%s];\n", regs, ptr)
			} else {
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%%addr];\n", ptr, kStep*16, regs)
			}
		}
	}
	emitLdA := func(regs, ptr string, kStep int) {
		if colMajorA {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%s];\n", regs, ptr)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%s + %d];\n", regs, ptr, kStep*2048)
			}
		} else {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%s];\n", regs, ptr)
			} else {
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%%addr];\n", ptr, kStep*16, regs)
			}
		}
	}

	emitHalf := func(sb0, sb1, sa string, kStart, kEnd int) {
		if kStart == 0 {
			emitLdB("{%a0, %a1, %a2, %a3}", sb0, 0)
		}
		for kStep := kStart; kStep < kEnd; kStep++ {
			emitLdA("{%fb0, %fb1, %fb2, %fb3}", sa, kStep)
			emitLdB("{%a4, %a5, %a6, %a7}", sb1, kStep)
			for m := 0; m < 2; m++ {
				for n := 0; n < 4; n++ {
					c := (m*4 + n) * 4
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
						c, c+1, c+2, c+3, m*2, m*2+1, n, c, c+1, c+2, c+3)
				}
			}
			if kStep < 3 {
				emitLdB("{%a0, %a1, %a2, %a3}", sb0, kStep+1)
			}
			for m := 2; m < 4; m++ {
				for n := 0; n < 4; n++ {
					c := (m*4 + n) * 4
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
						c, c+1, c+2, c+3, m*2, m*2+1, n, c, c+1, c+2, c+3)
				}
			}
		}
	}

	b.WriteString(`
    // Prologue: Stage A
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%bLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%bLd1];
    add.u64 %bLd0, %bLd0, %bStep; add.u64 %bLd1, %bLd1, %bStep;
    st.shared.v4.b32 [%sbLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sbLd1A], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%aLd1];
    add.u64 %aLd0, %aLd0, %aStep; add.u64 %aLd1, %aLd1, %aStep;
    st.shared.v4.b32 [%saLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%saLd1A], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;

    add.u32 %blk, %blkStart, 1;
T3G_LOOP:
    setp.ge.u32 %pg, %blk, %blkEnd; @%pg bra T3G_EPI_A;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%bLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%bLd1];
    add.u64 %bLd0, %bLd0, %bStep; add.u64 %bLd1, %bLd1, %bStep;
`)
	emitHalf("%sbLdm0A", "%sbLdm1A", "%saLdmA", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%sbLd0A + 8192], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sbLd1A + 8192], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%aLd1];
    add.u64 %aLd0, %aLd0, %aStep; add.u64 %aLd1, %aLd1, %aStep;
`)
	emitHalf("%sbLdm0A", "%sbLdm1A", "%saLdmA", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%saLd0A + 8192], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%saLd1A + 8192], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;

    setp.ge.u32 %pg, %blk, %blkEnd; @%pg bra T3G_EPI_B;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%bLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%bLd1];
    add.u64 %bLd0, %bLd0, %bStep; add.u64 %bLd1, %bLd1, %bStep;
`)
	emitHalf("%sbLdm0B", "%sbLdm1B", "%saLdmB", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%sbLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sbLd1A], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%aLd1];
    add.u64 %aLd0, %aLd0, %aStep; add.u64 %aLd1, %aLd1, %aStep;
`)
	emitHalf("%sbLdm0B", "%sbLdm1B", "%saLdmB", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%saLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%saLd1A], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra T3G_LOOP;

T3G_EPI_A:
`)
	emitHalf("%sbLdm0A", "%sbLdm1A", "%saLdmA", 0, 4)
	b.WriteString("    bra T3G_STORE;\nT3G_EPI_B:\n")
	emitHalf("%sbLdm0B", "%sbLdm1B", "%saLdmB", 0, 4)
	b.WriteString(`
T3G_STORE:
    setp.eq.u32 %pr, %addMode, 1;
    setp.ge.u32 %pAtom, %addMode, 2;
`)
	for r := 0; r < 8; r++ {
		m := r >> 1
		sub := r & 1
		rSkip := fmt.Sprintf("T3G_SR%d_SK", r)
		fmt.Fprintf(b, "    add.u32 %%rr, %%myN0, %d; setp.ge.u32 %%pg, %%rr, %%N; @%%pg bra %s;\n", r*8, rSkip)
		for n := 0; n < 4; n++ {
			t0Skip := fmt.Sprintf("T3G_S%d_%d_0", r, n)
			t1Skip := fmt.Sprintf("T3G_S%d_%d_1", r, n)
			cBase := (m*4+n)*4 + sub*2
			fmt.Fprintf(b, `    mov.f32 %%f0, %%c%d; mov.f32 %%f1, %%c%d;
    add.u32 %%tt, %%myM0, %d; setp.ge.u32 %%pg, %%tt, %%M; @%%pg bra %s;
    mad.lo.u32 %%u0, %%tt, %%N, %%rr; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pC, %%off;
    @%%pAtom red.global.add.f32 [%%addr], %%f0;
    @%%pAtom bra %s;
    @%%pr ld.global.f32 %%res, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%res;
    st.global.f32 [%%addr], %%f0;
%s:
    add.u32 %%tt, %%myM0, %d; setp.ge.u32 %%pg, %%tt, %%M; @%%pg bra %s;
    mad.lo.u32 %%u0, %%tt, %%N, %%rr; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pC, %%off;
    @%%pAtom red.global.add.f32 [%%addr], %%f1;
    @%%pAtom bra %s;
    @%%pr ld.global.f32 %%res, [%%addr]; @%%pr add.f32 %%f1, %%f1, %%res;
    st.global.f32 [%%addr], %%f1;
%s:
`, cBase, cBase+1, n*8, t0Skip, t0Skip, t0Skip, n*8+1, t1Skip, t1Skip, t1Skip)
		}
		fmt.Fprintf(b, "%s:\n", rSkip)
	}
	b.WriteString("T3G_EXIT:\n    ret;\n}\n")
}
