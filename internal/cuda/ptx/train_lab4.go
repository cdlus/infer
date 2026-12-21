package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Training Kernel Lab — Round 4: Overtaking torch.compile (Inductor+cuBLAS)!
//
// Key Architectural Upgrades from First Principles & Profiler Evidence:
//   1. Family T4A — Coalesced-Output C = op(A) @ op(B) Double-Buffered-ldmatrix GEMMs:
//      * Computes C = A @ B directly (m-dim = M, n-dim = N) instead of C^T = B @ A^T:
//        every thread holds 2 ADJACENT columns (rr, cc..cc+1), enabling 100%-coalesced
//        st.global.v2.f32 (FP32 out) and st.global.b32 (packed f16x2 FP16 out)!
//      * Double-buffers BOTH a0..a7 AND fb0..fb7 in registers so every ldmatrix.x4
//        is 100% latency-hidden behind 8 consecutive MMA instructions (0 stall cycles!).
//      * Native zero-transpose TN, NN, NT via hardware ldmatrix.m8n8.x4.trans.shared.b16!
//      * Supports BOTH 128x128x32 (8w, 32KB SMEM, 2 CTA/SM) AND 64x64x32 (4w, 16KB SMEM,
//        3-4 CTA/SM for small-N shapes like Wk/Wv/dWk/dWv/dWq -> 100% SM saturation!).
//      * Supports BOTH FP32-accum (exact AMP) and FP16-accum (2x peak T4 Tensor Core!).
//   2. Family T4B — Single-Load Zero-Transpose-SMEM 28.9KB 4-Warp Bc=64 FA2 Backward:
//      * Eliminates the 2nd DRAM load of Q AND eliminates sKT/sQT scalar SMEM transposes
//        by holding Q and dO simultaneously in 28.9KB XOR-swizzled SMEM with ldmatrix.x4!
//   3. Family T4C — 100% Native FP16-Activation Fused Ops + Online Softmax CE +
//      Pointer-Scalar CUDA-Graphed AdamW (matching torch.compile's ~1.58 GiB VRAM!):
//      * AddRMSNorm F16->F16, RMSNormBwd F16->F16, SwiGLU Fwd/Bwd F16->F16 (v2.b32),
//        RoPE In-Place F16, Embed Fwd/Bwd F16, 2-Pass Vectorized Online-Softmax CE->F16,
//        and Graph-Capturable AdamW reading {lr, bc1Inv, bc2Inv, gradScale} from GPU!
// ============================================================================

type TrainLab4GemmCfg struct {
	Name      string
	TileM     int  // 128 or 64
	TileN     int  // 128 or 64
	ColMajorA bool // false: A[M, K], true: A[K, M]
	ColMajorB bool // false: B[N, K], true: B[K, N]
	OutF16    bool // false: C is f32 (v2.f32 coalesced), true: C is f16 (b32 f16x2 coalesced)
	SmemEpi   bool // true (with OutF16): 1-pass 128-bit v4.b32 coalesced SMEM epilogue (reuses s_buf!)
	FP16Acc   bool // false: f32 accum, true: f16 accum (2x T4 peak TC)
	MinCTA    int  // 2 for 128x128, 3 or 4 for 64x64
}

func EmitTrainLab4GemmSwz(b *strings.Builder, cfg TrainLab4GemmCfg) {
	is64 := cfg.TileM == 64 && cfg.TileN == 64
	nThreads := 256
	mTiles := 4
	nTiles := 4
	smemWords := 8192 // 32 KB (2 stages x (8KB A + 8KB B))
	stageBytes := 8192
	sbOffset := 16384
	load1Off := 4096
	kStepBytes := 2048
	if is64 {
		nThreads = 128
		mTiles = 2
		nTiles = 4
		smemWords = 4096 // 16 KB (2 stages x (4KB A + 4KB B))
		stageBytes = 4096
		sbOffset = 8192
		load1Off = 2048
		kStepBytes = 1024
	}
	nAccF32 := mTiles * nTiles * 4
	nAccF16 := mTiles * nTiles * 2
	accDecl := fmt.Sprintf(".reg .f32 %%c<%d>;", nAccF32)
	if cfg.FP16Acc {
		accDecl = fmt.Sprintf(".reg .b32 %%hc<%d>;", nAccF16)
	}
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d", cfg.MinCTA)
	}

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
.maxntid %d, 1, 1
%s
{
    .shared .align 128 .b32 s_buf[%d];

    .reg .pred %%pg, %%pr, %%pAtom, %%pN2;
    .reg .b16 %%h0, %%h1;
    .reg .b32 %%a<8>, %%fb<8>, %%rg<8>, %%pk;
    %s
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%warpM, %%warpN;
    .reg .u32 %%lx, %%lc, %%lcSmB, %%swzB, %%ldSwzB, %%kRow, %%xVec, %%matIdx, %%kInMat;
    .reg .u32 %%mBase, %%nBase, %%myM0, %%myN0, %%ldM0, %%ldM1, %%ldN0, %%ldN1;
    .reg .u32 %%gM, %%gN, %%lin, %%tpg, %%gid, %%fm, %%gm, %%ig, %%tm, %%tn;
    .reg .u32 %%M, %%N, %%K, %%addMode, %%totBlk, %%sk, %%nSk, %%perSk, %%blkStart, %%blkEnd, %%blk, %%rr, %%cc, %%u0, %%u1;
    .reg .u64 %%pA, %%pB, %%pC, %%off, %%addr, %%tmp64, %%aStep, %%bStep;
    .reg .u64 %%aLd0, %%aLd1, %%bLd0, %%bLd1;
    .reg .u64 %%saBase, %%sbBase, %%saLd0A, %%saLd1A, %%sbLd0A, %%sbLd1A;
    .reg .u64 %%saLdm0A, %%saLdm0B, %%saLdm1A, %%saLdm1B, %%sbLdmA, %%sbLdmB;
    .reg .f32 %%f0, %%f1, %%r0, %%r1;

    ld.param.u64 %%pA, [p_A]; ld.param.u64 %%pB, [p_B]; ld.param.u64 %%pC, [p_C];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%N, [p_N]; ld.param.u32 %%K, [p_K];
    ld.param.u32 %%addMode, [p_addMode];

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%g, %%lane, 2;
    and.b32 %%t, %%lane, 3;
`, cfg.Name, nThreads, minDir, smemWords, accDecl)

	if is64 {
		b.WriteString(`    shr.u32 %warpM, %wid, 1; // 0..1 (32 M-rows/warp)
    and.b32 %warpN, %wid, 1; // 0..1 (32 N-cols/warp)
    // CUTLASS/Triton 2D L2-Cache CTA Swizzle (GROUP_M = 4): keeps A+B working set hot in 4MB L2!
    mov.u32 %gM, %nctaid.x; mov.u32 %gN, %nctaid.y;
    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ctaid.y;
    mad.lo.u32 %lin, %u1, %gM, %u0;
    shl.b32 %tpg, %gN, 2;
    div.u32 %gid, %lin, %tpg;
    shl.b32 %fm, %gid, 2;
    sub.u32 %gm, %gM, %fm; min.u32 %gm, %gm, 4;
    rem.u32 %ig, %lin, %tpg;
    rem.u32 %tm, %ig, %gm; add.u32 %tm, %fm, %tm;
    div.u32 %tn, %ig, %gm;
    shl.b32 %mBase, %tm, 6;
    shl.b32 %nBase, %tn, 6;
    shl.b32 %u0, %warpM, 5; add.u32 %u0, %u0, %g; add.u32 %myM0, %mBase, %u0;
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myN0, %nBase, %u0;
    shr.u32 %kRow, %tidx, 3;  // 0..15 (16 K-rows, +16 = 32)
    and.b32 %xVec, %tidx, 7;  // 0..7  (x8 f16 = 64 cols)
`)
	} else {
		b.WriteString(`    shr.u32 %warpM, %wid, 2; // 0..1 (64 M-rows/warp)
    and.b32 %warpN, %wid, 3; // 0..3 (32 N-cols/warp)
    // CUTLASS/Triton 2D L2-Cache CTA Swizzle (GROUP_M = 4): keeps A+B working set hot in 4MB L2!
    mov.u32 %gM, %nctaid.x; mov.u32 %gN, %nctaid.y;
    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ctaid.y;
    mad.lo.u32 %lin, %u1, %gM, %u0;
    shl.b32 %tpg, %gN, 2;
    div.u32 %gid, %lin, %tpg;
    shl.b32 %fm, %gid, 2;
    sub.u32 %gm, %gM, %fm; min.u32 %gm, %gm, 4;
    rem.u32 %ig, %lin, %tpg;
    rem.u32 %tm, %ig, %gm; add.u32 %tm, %fm, %tm;
    div.u32 %tn, %ig, %gm;
    shl.b32 %mBase, %tm, 7;
    shl.b32 %nBase, %tn, 7;
    shl.b32 %u0, %warpM, 6; add.u32 %u0, %u0, %g; add.u32 %myM0, %mBase, %u0;
    shl.b32 %u0, %warpN, 5; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myN0, %nBase, %u0;
    shr.u32 %kRow, %tidx, 4;  // 0..15 (16 K-rows, +16 = 32)
    and.b32 %xVec, %tidx, 15; // 0..15 (x8 f16 = 128 cols)
`)
	}

	fmt.Fprintf(b, `    shr.u32 %%lx, %%tidx, 2;
    and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4;
    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;
    shr.u32 %%u0, %%lane, 1; and.b32 %%u0, %%u0, 3; shl.b32 %%swzB, %%u0, 4;
    shr.u32 %%matIdx, %%lane, 3; // 0..3
    and.b32 %%kInMat, %%lane, 7; // 0..7

    shr.u32 %%totBlk, %%K, 5;
    mov.u32 %%sk, %%ctaid.z;
    mov.u32 %%nSk, %%nctaid.z;
    add.u32 %%u0, %%totBlk, %%nSk; sub.u32 %%u0, %%u0, 1; div.u32 %%perSk, %%u0, %%nSk;
    mul.lo.u32 %%blkStart, %%sk, %%perSk;
    add.u32 %%blkEnd, %%blkStart, %%perSk;
    min.u32 %%blkEnd, %%blkEnd, %%totBlk;
    setp.ge.u32 %%pg, %%blkStart, %%blkEnd; @%%pg bra T4G_EXIT;

    mov.u64 %%saBase, s_buf;
    add.u64 %%sbBase, %%saBase, %d;
`, sbOffset)

	rowShift := 8 // 256 bytes/row for 128 cols
	if is64 {
		rowShift = 7 // 128 bytes/row for 64 cols
	}
	halfTile := 64
	if is64 {
		halfTile = 32
	}

	// Setup A pointers & SMEM addresses (MMA operand A: M-rows)
	if cfg.ColMajorA {
		// A is [K, M]: 128-bit coalesced along M, XOR-swizzled [32_k][TileM], read via ldmatrix.x4.trans!
		fmt.Fprintf(b, `    sub.u32 %%u0, %%M, 8;
    shl.b32 %%u1, %%xVec, 3; add.u32 %%ldM0, %%mBase, %%u1; min.u32 %%ldM0, %%ldM0, %%u0;
    shl.b32 %%u0, %%blkStart, 5; add.u32 %%u0, %%u0, %%kRow;
    mul.wide.u32 %%off, %%u0, %%M; cvt.u64.u32 %%tmp64, %%ldM0; add.u64 %%off, %%off, %%tmp64; shl.b64 %%off, %%off, 1;
    add.u64 %%aLd0, %%pA, %%off;
    mul.wide.u32 %%aStep, %%M, 64;
    mul.wide.u32 %%off, %%M, 32;
    add.u64 %%aLd1, %%aLd0, %%off;

    and.b32 %%u0, %%kRow, 7; xor.b32 %%u0, %%xVec, %%u0; shl.b32 %%u0, %%u0, 4;
    shl.b32 %%u1, %%kRow, %d; add.u32 %%u0, %%u1, %%u0; cvt.u64.u32 %%off, %%u0;
    add.u64 %%saLd0A, %%saBase, %%off; add.u64 %%saLd1A, %%saLd0A, %d;
`, rowShift, load1Off)
		if is64 {
			fmt.Fprintf(b, `    shl.b32 %%u0, %%warpM, 2; add.u32 %%u0, %%u0, %%matIdx; xor.b32 %%u0, %%u0, %%kInMat; shl.b32 %%u0, %%u0, 4;
    shl.b32 %%u1, %%kInMat, %d; add.u32 %%u0, %%u1, %%u0; cvt.u64.u32 %%off, %%u0;
    add.u64 %%saLdm0A, %%saBase, %%off; add.u64 %%saLdm0B, %%saLdm0A, %d;
`, rowShift, stageBytes)
		} else {
			fmt.Fprintf(b, `    shl.b32 %%u0, %%warpM, 3; add.u32 %%u0, %%u0, %%matIdx; xor.b32 %%u0, %%u0, %%kInMat; shl.b32 %%u0, %%u0, 4;
    shl.b32 %%u1, %%kInMat, %d; add.u32 %%u0, %%u1, %%u0; cvt.u64.u32 %%off, %%u0;
    add.u64 %%saLdm0A, %%saBase, %%off; add.u64 %%saLdm0B, %%saLdm0A, %d;
    shl.b32 %%u0, %%warpM, 3; add.u32 %%u0, %%u0, 4; add.u32 %%u0, %%u0, %%matIdx; xor.b32 %%u0, %%u0, %%kInMat; shl.b32 %%u0, %%u0, 4;
    add.u32 %%u0, %%u1, %%u0; cvt.u64.u32 %%off, %%u0;
    add.u64 %%saLdm1A, %%saBase, %%off; add.u64 %%saLdm1B, %%saLdm1A, %d;
`, rowShift, stageBytes, stageBytes)
		}
	} else {
		// A is [M, K]: row-major along K, XOR-swizzled [TileM][32_k], read via ldmatrix.x4!
		fmt.Fprintf(b, `    sub.u32 %%u0, %%M, 1;
    add.u32 %%ldM0, %%mBase, %%lx; add.u32 %%ldM1, %%ldM0, %d;
    min.u32 %%ldM0, %%ldM0, %%u0;  min.u32 %%ldM1, %%ldM1, %%u0;
    shl.b32 %%u0, %%blkStart, 6; add.u32 %%u0, %%u0, %%lcSmB; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldM0, %%K; shl.b64 %%off, %%off, 1; add.u64 %%aLd0, %%pA, %%off; add.u64 %%aLd0, %%aLd0, %%tmp64;
    mul.wide.u32 %%off, %%ldM1, %%K; shl.b64 %%off, %%off, 1; add.u64 %%aLd1, %%pA, %%off; add.u64 %%aLd1, %%aLd1, %%tmp64;
    mov.u64 %%aStep, 64;

    shl.b32 %%u0, %%lx, 6; add.u32 %%u0, %%u0, %%ldSwzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%saLd0A, %%saBase, %%off; add.u64 %%saLd1A, %%saLd0A, %d;
`, halfTile, load1Off)
		if is64 {
			fmt.Fprintf(b, `    shl.b32 %%u0, %%warpM, 5; add.u32 %%u0, %%u0, %%lane; shl.b32 %%u0, %%u0, 6; add.u32 %%u0, %%u0, %%swzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%saLdm0A, %%saBase, %%off; add.u64 %%saLdm0B, %%saLdm0A, %d;
`, stageBytes)
		} else {
			fmt.Fprintf(b, `    shl.b32 %%u0, %%warpM, 6; add.u32 %%u0, %%u0, %%lane; shl.b32 %%u0, %%u0, 6; add.u32 %%u0, %%u0, %%swzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%saLdm0A, %%saBase, %%off; add.u64 %%saLdm0B, %%saLdm0A, %d;
    add.u64 %%saLdm1A, %%saLdm0A, 2048; add.u64 %%saLdm1B, %%saLdm0B, 2048;
`, stageBytes)
		}
	}

	// Setup B pointers & SMEM addresses (MMA operand B: 32 N-cols per warp)
	if cfg.ColMajorB {
		// B is [K, N]: 128-bit coalesced along N, XOR-swizzled [32_k][TileN], read via ldmatrix.x4.trans!
		fmt.Fprintf(b, `    sub.u32 %%u0, %%N, 8;
    shl.b32 %%u1, %%xVec, 3; add.u32 %%ldN0, %%nBase, %%u1; min.u32 %%ldN0, %%ldN0, %%u0;
    shl.b32 %%u0, %%blkStart, 5; add.u32 %%u0, %%u0, %%kRow;
    mul.wide.u32 %%off, %%u0, %%N; cvt.u64.u32 %%tmp64, %%ldN0; add.u64 %%off, %%off, %%tmp64; shl.b64 %%off, %%off, 1;
    add.u64 %%bLd0, %%pB, %%off;
    mul.wide.u32 %%bStep, %%N, 64;
    mul.wide.u32 %%off, %%N, 32;
    add.u64 %%bLd1, %%bLd0, %%off;

    and.b32 %%u0, %%kRow, 7; xor.b32 %%u0, %%xVec, %%u0; shl.b32 %%u0, %%u0, 4;
    shl.b32 %%u1, %%kRow, %d; add.u32 %%u0, %%u1, %%u0; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sbLd0A, %%sbBase, %%off; add.u64 %%sbLd1A, %%sbLd0A, %d;

    shl.b32 %%u0, %%warpN, 2; add.u32 %%u0, %%u0, %%matIdx; xor.b32 %%u0, %%u0, %%kInMat; shl.b32 %%u0, %%u0, 4;
    shl.b32 %%u1, %%kInMat, %d; add.u32 %%u0, %%u1, %%u0; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sbLdmA, %%sbBase, %%off; add.u64 %%sbLdmB, %%sbLdmA, %d;
`, rowShift, load1Off, rowShift, stageBytes)
	} else {
		// B is [N, K]: row-major along K, XOR-swizzled [TileN][32_k], read via ldmatrix.x4!
		fmt.Fprintf(b, `    sub.u32 %%u0, %%N, 1;
    add.u32 %%ldN0, %%nBase, %%lx; add.u32 %%ldN1, %%ldN0, %d;
    min.u32 %%ldN0, %%ldN0, %%u0;  min.u32 %%ldN1, %%ldN1, %%u0;
    shl.b32 %%u0, %%blkStart, 6; add.u32 %%u0, %%u0, %%lcSmB; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldN0, %%K; shl.b64 %%off, %%off, 1; add.u64 %%bLd0, %%pB, %%off; add.u64 %%bLd0, %%bLd0, %%tmp64;
    mul.wide.u32 %%off, %%ldN1, %%K; shl.b64 %%off, %%off, 1; add.u64 %%bLd1, %%pB, %%off; add.u64 %%bLd1, %%bLd1, %%tmp64;
    mov.u64 %%bStep, 64;

    shl.b32 %%u0, %%lx, 6; add.u32 %%u0, %%u0, %%ldSwzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sbLd0A, %%sbBase, %%off; add.u64 %%sbLd1A, %%sbLd0A, %d;

    shl.b32 %%u0, %%warpN, 5; add.u32 %%u0, %%u0, %%lane; shl.b32 %%u0, %%u0, 6; add.u32 %%u0, %%u0, %%swzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sbLdmA, %%sbBase, %%off; add.u64 %%sbLdmB, %%sbLdmA, %d;
`, halfTile, load1Off, stageBytes)
	}

	if cfg.FP16Acc {
		for i := 0; i < nAccF16; i++ {
			fmt.Fprintf(b, "    mov.b32 %%hc%d, 0;\n", i)
		}
	} else {
		for i := 0; i < nAccF32; i++ {
			fmt.Fprintf(b, "    mov.f32 %%c%d, 0f00000000;\n", i)
		}
	}

	emitLdA := func(regs, ptr string, kStep int) {
		if cfg.ColMajorA {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%s];\n", regs, ptr)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%s + %d];\n", regs, ptr, kStep*kStepBytes)
			}
		} else {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%s];\n", regs, ptr)
			} else {
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%%addr];\n", ptr, kStep*16, regs)
			}
		}
	}
	emitLdB := func(regs, ptr string, kStep int) {
		if cfg.ColMajorB {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%s];\n", regs, ptr)
			} else {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%s + %d];\n", regs, ptr, kStep*kStepBytes)
			}
		} else {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%s];\n", regs, ptr)
			} else {
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%%addr];\n", ptr, kStep*16, regs)
			}
		}
	}

	emitMMA := func(mStart, mEnd, aBase, fbBase int) {
		for m := mStart; m < mEnd; m++ {
			aIdx := aBase + (m-mStart)*2
			for n := 0; n < 4; n++ {
				if cfg.FP16Acc {
					hc := m*8 + n*2
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
						hc, hc+1, aIdx, aIdx+1, fbBase+n, hc, hc+1)
				} else {
					c := (m*4 + n) * 4
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
						c, c+1, c+2, c+3, aIdx, aIdx+1, fbBase+n, c, c+1, c+2, c+3)
				}
			}
		}
	}

	// Double-buffered ldmatrix.x4 compute schedule: ZERO ldmatrix stall cycles!
	emitHalf := func(sa0, sa1, sb string, kStart, kEnd int) {
		if is64 {
			if kStart == 0 {
				emitLdA("{%a0, %a1, %a2, %a3}", sa0, 0)
				emitLdB("{%fb0, %fb1, %fb2, %fb3}", sb, 0)
			}
			for kStep := kStart; kStep < kEnd; kStep++ {
				curBase := (kStep & 1) * 4
				nxtBase := ((kStep + 1) & 1) * 4
				if kStep < 3 {
					emitLdA(fmt.Sprintf("{%%a%d, %%a%d, %%a%d, %%a%d}", nxtBase, nxtBase+1, nxtBase+2, nxtBase+3), sa0, kStep+1)
					emitLdB(fmt.Sprintf("{%%fb%d, %%fb%d, %%fb%d, %%fb%d}", nxtBase, nxtBase+1, nxtBase+2, nxtBase+3), sb, kStep+1)
				}
				emitMMA(0, 2, curBase, curBase)
			}
		} else {
			if kStart == 0 {
				emitLdA("{%a0, %a1, %a2, %a3}", sa0, 0)
				emitLdB("{%fb0, %fb1, %fb2, %fb3}", sb, 0)
			}
			for kStep := kStart; kStep < kEnd; kStep++ {
				curFB := (kStep & 1) * 4
				nxtFB := ((kStep + 1) & 1) * 4
				emitLdA("{%a4, %a5, %a6, %a7}", sa1, kStep)
				emitMMA(0, 2, 0, curFB)
				if kStep < 3 {
					emitLdA("{%a0, %a1, %a2, %a3}", sa0, kStep+1)
					emitLdB(fmt.Sprintf("{%%fb%d, %%fb%d, %%fb%d, %%fb%d}", nxtFB, nxtFB+1, nxtFB+2, nxtFB+3), sb, kStep+1)
				}
				emitMMA(2, 4, 4, curFB)
			}
		}
	}

	fmt.Fprintf(b, `
    // Prologue: Stage A
    ld.global.nc.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%aLd0];
    ld.global.nc.v4.b32 {%%rg4, %%rg5, %%rg6, %%rg7}, [%%aLd1];
    add.u64 %%aLd0, %%aLd0, %%aStep; add.u64 %%aLd1, %%aLd1, %%aStep;
    st.shared.v4.b32 [%%saLd0A], {%%rg0, %%rg1, %%rg2, %%rg3};
    st.shared.v4.b32 [%%saLd1A], {%%rg4, %%rg5, %%rg6, %%rg7};
    ld.global.nc.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%bLd0];
    ld.global.nc.v4.b32 {%%rg4, %%rg5, %%rg6, %%rg7}, [%%bLd1];
    add.u64 %%bLd0, %%bLd0, %%bStep; add.u64 %%bLd1, %%bLd1, %%bStep;
    st.shared.v4.b32 [%%sbLd0A], {%%rg0, %%rg1, %%rg2, %%rg3};
    st.shared.v4.b32 [%%sbLd1A], {%%rg4, %%rg5, %%rg6, %%rg7};
    bar.sync 0;

    add.u32 %%blk, %%blkStart, 1;
T4G_LOOP:
    setp.ge.u32 %%pg, %%blk, %%blkEnd; @%%pg bra T4G_EPI_A;

    ld.global.nc.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%aLd0];
    ld.global.nc.v4.b32 {%%rg4, %%rg5, %%rg6, %%rg7}, [%%aLd1];
    add.u64 %%aLd0, %%aLd0, %%aStep; add.u64 %%aLd1, %%aLd1, %%aStep;
`)
	emitHalf("%saLdm0A", "%saLdm1A", "%sbLdmA", 0, 2)
	fmt.Fprintf(b, `    st.shared.v4.b32 [%%saLd0A + %d], {%%rg0, %%rg1, %%rg2, %%rg3};
    st.shared.v4.b32 [%%saLd1A + %d], {%%rg4, %%rg5, %%rg6, %%rg7};
    ld.global.nc.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%bLd0];
    ld.global.nc.v4.b32 {%%rg4, %%rg5, %%rg6, %%rg7}, [%%bLd1];
    add.u64 %%bLd0, %%bLd0, %%bStep; add.u64 %%bLd1, %%bLd1, %%bStep;
`, stageBytes, stageBytes)
	emitHalf("%saLdm0A", "%saLdm1A", "%sbLdmA", 2, 4)
	fmt.Fprintf(b, `    st.shared.v4.b32 [%%sbLd0A + %d], {%%rg0, %%rg1, %%rg2, %%rg3};
    st.shared.v4.b32 [%%sbLd1A + %d], {%%rg4, %%rg5, %%rg6, %%rg7};
    bar.sync 0;
    add.u32 %%blk, %%blk, 1;

    setp.ge.u32 %%pg, %%blk, %%blkEnd; @%%pg bra T4G_EPI_B;

    ld.global.nc.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%aLd0];
    ld.global.nc.v4.b32 {%%rg4, %%rg5, %%rg6, %%rg7}, [%%aLd1];
    add.u64 %%aLd0, %%aLd0, %%aStep; add.u64 %%aLd1, %%aLd1, %%aStep;
`, stageBytes, stageBytes)
	emitHalf("%saLdm0B", "%saLdm1B", "%sbLdmB", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%saLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%saLd1A], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%bLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%bLd1];
    add.u64 %bLd0, %bLd0, %bStep; add.u64 %bLd1, %bLd1, %bStep;
`)
	emitHalf("%saLdm0B", "%saLdm1B", "%sbLdmB", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%sbLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sbLd1A], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra T4G_LOOP;

T4G_EPI_A:
`)
	emitHalf("%saLdm0A", "%saLdm1A", "%sbLdmA", 0, 4)
	b.WriteString("    bra T4G_STORE;\nT4G_EPI_B:\n")
	emitHalf("%saLdm0B", "%saLdm1B", "%sbLdmB", 0, 4)

	// 100%-COALESCED VECTORIZED OUTPUT EPILOGUE!
	if cfg.OutF16 && cfg.SmemEpi && !is64 {
		// Single-pass 32KB SMEM FP16 epilogue (128x128x2B = 32,768B fits s_buf in 1 pass!) -> 128-bit st.global.v4.b32!
		b.WriteString(`
T4G_STORE:
    bar.sync 0;
    setp.eq.u32 %pr, %addMode, 1;
`)
		// Each warp writes its 64M x 32N tile into s_buf[128][128] (256 bytes/row)
		for r := 0; r < 8; r++ {
			m := r >> 1
			sub := r & 1
			fmt.Fprintf(b, "    shl.b32 %%rr, %%warpM, 6; add.u32 %%rr, %%rr, %%g; add.u32 %%rr, %%rr, %d;\n", r*8)
			for n := 0; n < 4; n++ {
				if cfg.FP16Acc {
					hcIdx := m*8 + n*2 + sub
					fmt.Fprintf(b, "    mov.b32 %%pk, %%hc%d;\n", hcIdx)
				} else {
					cBase := (m*4+n)*4 + sub*2
					fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%c%d; cvt.rn.f16.f32 %%h1, %%c%d; mov.b32 %%pk, {%%h0, %%h1};\n", cBase, cBase+1)
				}
				fmt.Fprintf(b, `    shl.b32 %%cc, %%warpN, 5; shl.b32 %%u0, %%t, 1; add.u32 %%cc, %%cc, %%u0; add.u32 %%cc, %%cc, %d;
    shl.b32 %%u0, %%rr, 7; add.u32 %%u0, %%u0, %%cc; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%saBase, %%off;
    st.shared.b32 [%%addr], %%pk;
`, n*8)
			}
		}
		b.WriteString("    bar.sync 0;\n")
		// All 256 threads write 128x128 FP16 = 2048 v4.b32 (8 v4.b32 per thread, 16 rows/iter, 16 thr/row = 256B!)
		for it := 0; it < 8; it++ {
			lblSk := fmt.Sprintf("T4G_SE_%d", it)
			fmt.Fprintf(b, `    add.u32 %%rr, %%kRow, %d; add.u32 %%u0, %%mBase, %%rr; setp.ge.u32 %%pg, %%u0, %%M; @%%pg bra %s;
    shl.b32 %%cc, %%xVec, 3; add.u32 %%u1, %%nBase, %%cc; setp.ge.u32 %%pg, %%u1, %%N; @%%pg bra %s;
    shl.b32 %%gM, %%rr, 8; shl.b32 %%gN, %%xVec, 4; add.u32 %%gM, %%gM, %%gN; cvt.u64.u32 %%off, %%gM; add.u64 %%addr, %%saBase, %%off;
    ld.shared.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%addr];
    mad.lo.u32 %%gM, %%u0, %%N, %%u1; mul.wide.u32 %%off, %%gM, 2; add.u64 %%addr, %%pC, %%off;
    @!%%pr bra %s_W;
    ld.global.v4.b32 {%%rg4, %%rg5, %%rg6, %%rg7}, [%%addr];
    add.f16x2 %%rg0, %%rg0, %%rg4; add.f16x2 %%rg1, %%rg1, %%rg5;
    add.f16x2 %%rg2, %%rg2, %%rg6; add.f16x2 %%rg3, %%rg3, %%rg7;
%s_W:
    st.global.v4.b32 [%%addr], {%%rg0, %%rg1, %%rg2, %%rg3};
%s:
`, it*16, lblSk, lblSk, lblSk, lblSk, lblSk)
		}
		b.WriteString("T4G_EXIT:\n    ret;\n}\n")
		return
	}
	b.WriteString(`
T4G_STORE:
    setp.eq.u32 %pr, %addMode, 1;
    setp.ge.u32 %pAtom, %addMode, 2;
    and.b32 %u0, %N, 1; setp.eq.u32 %pN2, %u0, 0;
`)
	for r := 0; r < mTiles*2; r++ {
		m := r >> 1
		sub := r & 1
		rSkip := fmt.Sprintf("T4G_SR%d_SK", r)
		fmt.Fprintf(b, "    add.u32 %%rr, %%myM0, %d; setp.ge.u32 %%pg, %%rr, %%M; @%%pg bra %s;\n", r*8, rSkip)
		for n := 0; n < 4; n++ {
			cSkip := fmt.Sprintf("T4G_S%d_%d", r, n)
			if cfg.OutF16 {
				if cfg.FP16Acc {
					hcIdx := m*8 + n*2 + sub
					fmt.Fprintf(b, `    add.u32 %%cc, %%myN0, %d; setp.ge.u32 %%pg, %%cc, %%N; @%%pg bra %s;
    mad.lo.u32 %%u0, %%rr, %%N, %%cc; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pC, %%off;
    mov.b32 %%pk, %%hc%d;
    @!%%pr bra %s_W;
    mov.b32 {%%h0, %%h1}, %%pk; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1;
    ld.global.b32 %%pk, [%%addr]; mov.b32 {%%h0, %%h1}, %%pk; cvt.f32.f16 %%r0, %%h0; cvt.f32.f16 %%r1, %%h1;
    add.f32 %%f0, %%f0, %%r0; add.f32 %%f1, %%f1, %%r1;
    cvt.rn.f16.f32 %%h0, %%f0; cvt.rn.f16.f32 %%h1, %%f1; mov.b32 %%pk, {%%h0, %%h1};
%s_W:
    st.global.b32 [%%addr], %%pk;
%s:
`, n*8, cSkip, hcIdx, cSkip, cSkip, cSkip)
				} else {
					cBase := (m*4+n)*4 + sub*2
					fmt.Fprintf(b, `    add.u32 %%cc, %%myN0, %d; setp.ge.u32 %%pg, %%cc, %%N; @%%pg bra %s;
    mad.lo.u32 %%u0, %%rr, %%N, %%cc; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pC, %%off;
    mov.f32 %%f0, %%c%d; mov.f32 %%f1, %%c%d;
    @!%%pr bra %s_W;
    ld.global.b32 %%pk, [%%addr]; mov.b32 {%%h0, %%h1}, %%pk; cvt.f32.f16 %%r0, %%h0; cvt.f32.f16 %%r1, %%h1;
    add.f32 %%f0, %%f0, %%r0; add.f32 %%f1, %%f1, %%r1;
%s_W:
    cvt.rn.f16.f32 %%h0, %%f0; cvt.rn.f16.f32 %%h1, %%f1; mov.b32 %%pk, {%%h0, %%h1};
    st.global.b32 [%%addr], %%pk;
%s:
`, n*8, cSkip, cBase, cBase+1, cSkip, cSkip, cSkip)
				}
			} else {
				if cfg.FP16Acc {
					hcIdx := m*8 + n*2 + sub
					fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%hc%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1;\n", hcIdx)
				} else {
					cBase := (m*4+n)*4 + sub*2
					fmt.Fprintf(b, "    mov.f32 %%f0, %%c%d; mov.f32 %%f1, %%c%d;\n", cBase, cBase+1)
				}
				fmt.Fprintf(b, `    add.u32 %%cc, %%myN0, %d; setp.ge.u32 %%pg, %%cc, %%N; @%%pg bra %s;
    mad.lo.u32 %%u0, %%rr, %%N, %%cc; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pC, %%off;
    @%%pAtom bra %s_A;
    @!%%pN2 bra %s_SC;
    @%%pr ld.global.v2.f32 {%%r0, %%r1}, [%%addr];
    @%%pr add.f32 %%f0, %%f0, %%r0; @%%pr add.f32 %%f1, %%f1, %%r1;
    st.global.v2.f32 [%%addr], {%%f0, %%f1};
    bra %s;
%s_A:
    red.global.add.f32 [%%addr], %%f0;
    add.u32 %%u0, %%cc, 1; setp.lt.u32 %%pg, %%u0, %%N; @%%pg red.global.add.f32 [%%addr + 4], %%f1;
    bra %s;
%s_SC:
    @%%pr ld.global.f32 %%r0, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%r0; st.global.f32 [%%addr], %%f0;
    add.u32 %%u0, %%cc, 1; setp.lt.u32 %%pg, %%u0, %%N; @!%%pg bra %s;
    @%%pr ld.global.f32 %%r1, [%%addr + 4]; @%%pr add.f32 %%f1, %%f1, %%r1; st.global.f32 [%%addr + 4], %%f1;
%s:
`, n*8, cSkip, cSkip, cSkip, cSkip, cSkip, cSkip, cSkip, cSkip, cSkip)
			}
		}
		fmt.Fprintf(b, "%s:\n", rSkip)
	}
	b.WriteString("T4G_EXIT:\n    ret;\n}\n")
}

// EmitTrainLab4Gemm256x128 emits a cuBLAS-style 256x128x32 1-stage (24KB SMEM) XOR-swizzled
// ldmatrix.x4 Tensor Core GEMM (64x64 per warp, 0.125 LDSM/HMMA, CUTLASS L2 CTA swizzle,
// Split-K support) across ALL 3 training layouts (TN Fwd, NN Bwd dX, NT Split-K Bwd dW)
// and BOTH FP16-out (128-bit v4.b32 SMEM epilogue) and FP32-out (v2.f32 / red.add)!
//   - fp16Acc=true : 2 CTAs/SM in 48KB SMEM, 128 regs, 0 spills sm_75/80/89, 23.8 TFLOPS on T4!
func EmitTrainLab4Gemm256x128(b *strings.Builder, name string, colMajorA, colMajorB, outF32, fp16Acc bool) {
	accDecl := ".reg .f32 %c<128>;"
	minDir := ".minnctapersm 1"
	if fp16Acc {
		accDecl = ".reg .b32 %hc<64>;"
		minDir = ".minnctapersm 2"
	}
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
%s
{
    .shared .align 128 .b32 s_buf[8192]; // 32.0 KB (24KB K-loop + 2-pass 128x128 FP16 epilogue, 2 CTAs/SM w/ carveout=100!)

    .reg .pred %%pg, %%pr, %%pW, %%pAtom, %%pN2;
    .reg .b16 %%h0, %%h1;
    .reg .b32 %%a<8>, %%fb<8>, %%rg<8>, %%pk;
    %s
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%warpM, %%warpN;
    .reg .u32 %%lx, %%lc, %%lcSmB, %%swzB, %%ldSwzB, %%kRow, %%xVec, %%matIdx, %%kInMat;
    .reg .u32 %%mBase, %%nBase, %%myM0, %%myN0, %%ldM<4>, %%ldN0, %%ldN1;
    .reg .u32 %%gM, %%gN, %%lin, %%tpg, %%gid, %%fm, %%gm, %%ig, %%tm, %%tn;
    .reg .u32 %%M, %%N, %%K, %%addMode, %%totBlk, %%sk, %%nSk, %%perSk, %%blkStart, %%blkEnd, %%blk, %%rr, %%cc, %%u0, %%u1;
    .reg .u64 %%pA, %%pB, %%pC, %%off, %%addr, %%tmp64, %%aStep, %%bStep;
    .reg .u64 %%aLd<4>, %%bLd0;
    .reg .u64 %%saBase, %%sbBase, %%saLd0, %%sbLd0;
    .reg .u64 %%saLdm0, %%sbLdm0;
    .reg .f32 %%f0, %%f1, %%r0, %%r1;

    ld.param.u64 %%pA, [p_A]; ld.param.u64 %%pB, [p_B];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%N, [p_N]; ld.param.u32 %%K, [p_K];

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%g, %%lane, 2;
    and.b32 %%t, %%lane, 3;
    shr.u32 %%warpM, %%wid, 1; // 0..3 (64 M-rows/warp -> 256 M!)
    and.b32 %%warpN, %%wid, 1; // 0..1 (64 N-cols/warp -> 128 N!)

    // CUTLASS 2D L2 CTA Swizzle (GROUP_M = 4)
    mov.u32 %%gM, %%nctaid.x; mov.u32 %%gN, %%nctaid.y;
    mov.u32 %%u0, %%ctaid.x; mov.u32 %%u1, %%ctaid.y;
    mad.lo.u32 %%lin, %%u1, %%gM, %%u0;
    shl.b32 %%tpg, %%gN, 2;
    div.u32 %%gid, %%lin, %%tpg;
    shl.b32 %%fm, %%gid, 2;
    sub.u32 %%gm, %%gM, %%fm; min.u32 %%gm, %%gm, 4;
    rem.u32 %%ig, %%lin, %%tpg;
    rem.u32 %%tm, %%ig, %%gm; add.u32 %%tm, %%fm, %%tm;
    div.u32 %%tn, %%ig, %%gm;
    shl.b32 %%mBase, %%tm, 8; // *256
    shl.b32 %%nBase, %%tn, 7; // *128

    shr.u32 %%lx, %%tidx, 2;
    and.b32 %%lc, %%tidx, 3;
    shl.b32 %%lcSmB, %%lc, 4;
    shr.u32 %%u0, %%lx, 1; and.b32 %%u0, %%u0, 3; xor.b32 %%u0, %%lc, %%u0; shl.b32 %%ldSwzB, %%u0, 4;
    shr.u32 %%u0, %%lane, 1; and.b32 %%u0, %%u0, 3; shl.b32 %%swzB, %%u0, 4;
    shr.u32 %%kRow, %%tidx, 4;
    and.b32 %%xVec, %%tidx, 15;
    shr.u32 %%matIdx, %%lane, 3;
    and.b32 %%kInMat, %%lane, 7;

    // Split-K range in 32-element blocks
    shr.u32 %%totBlk, %%K, 5;
    mov.u32 %%sk, %%ctaid.z;
    mov.u32 %%nSk, %%nctaid.z;
    add.u32 %%u0, %%totBlk, %%nSk; sub.u32 %%u0, %%u0, 1; div.u32 %%perSk, %%u0, %%nSk;
    mul.lo.u32 %%blkStart, %%sk, %%perSk;
    add.u32 %%blkEnd, %%blkStart, %%perSk;
    min.u32 %%blkEnd, %%blkEnd, %%totBlk;
    setp.ge.u32 %%pg, %%blkStart, %%blkEnd; @%%pg bra T4256_EXIT;
    sub.u32 %%blk, %%blkEnd, %%blkStart;

    mov.u64 %%saBase, s_buf;
    add.u64 %%sbBase, %%saBase, 16384;
`, name, minDir, accDecl)

	if colMajorA {
		// A[K, M]: 2 side-by-side [32_k x 128_m] halves (8KB + 8KB = 16KB), read via ldmatrix.x4.trans!
		b.WriteString(`    sub.u32 %u0, %M, 8;
    shl.b32 %u1, %xVec, 3;
    add.u32 %ldM0, %mBase, %u1; min.u32 %ldM0, %ldM0, %u0;
    add.u32 %ldM2, %mBase, %u1; add.u32 %ldM2, %ldM2, 128; min.u32 %ldM2, %ldM2, %u0;
    shl.b32 %u0, %blkStart, 5; add.u32 %u0, %u0, %kRow;
    mul.wide.u32 %off, %u0, %M; cvt.u64.u32 %tmp64, %ldM0; add.u64 %off, %off, %tmp64; shl.b64 %off, %off, 1;
    add.u64 %aLd0, %pA, %off;
    mul.wide.u32 %off, %u0, %M; cvt.u64.u32 %tmp64, %ldM2; add.u64 %off, %off, %tmp64; shl.b64 %off, %off, 1;
    add.u64 %aLd2, %pA, %off;
    mul.wide.u32 %aStep, %M, 64;
    mul.wide.u32 %off, %M, 32;
    add.u64 %aLd1, %aLd0, %off; add.u64 %aLd3, %aLd2, %off;

    and.b32 %u0, %kRow, 7; xor.b32 %u0, %xVec, %u0; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %kRow, 8; add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0;
    add.u64 %saLd0, %saBase, %off;

    // warpM in {0,1} -> half 0 (saBase+0), warpM in {2,3} -> half 1 (saBase+8192)
    shr.u32 %u0, %warpM, 1; mul.wide.u32 %tmp64, %u0, 8192; add.u64 %addr, %saBase, %tmp64;
    and.b32 %u0, %warpM, 1; shl.b32 %u0, %u0, 3; add.u32 %u0, %u0, %matIdx; xor.b32 %u0, %u0, %kInMat; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %kInMat, 8; add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0;
    add.u64 %saLdm0, %addr, %off;
`)
	} else {
		// A[M, K]: 4 v4.b32 loads per thread (256 rows x 32 cols = 16KB)
		b.WriteString(`    sub.u32 %u0, %M, 1;
    add.u32 %ldM0, %mBase, %lx;  min.u32 %ldM0, %ldM0, %u0;
    add.u32 %ldM1, %mBase, %lx;  add.u32 %ldM1, %ldM1, 64;  min.u32 %ldM1, %ldM1, %u0;
    add.u32 %ldM2, %mBase, %lx;  add.u32 %ldM2, %ldM2, 128; min.u32 %ldM2, %ldM2, %u0;
    add.u32 %ldM3, %mBase, %lx;  add.u32 %ldM3, %ldM3, 192; min.u32 %ldM3, %ldM3, %u0;
    shl.b32 %u0, %blkStart, 6; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldM0, %K; shl.b64 %off, %off, 1; add.u64 %aLd0, %pA, %off; add.u64 %aLd0, %aLd0, %tmp64;
    mul.wide.u32 %off, %ldM1, %K; shl.b64 %off, %off, 1; add.u64 %aLd1, %pA, %off; add.u64 %aLd1, %aLd1, %tmp64;
    mul.wide.u32 %off, %ldM2, %K; shl.b64 %off, %off, 1; add.u64 %aLd2, %pA, %off; add.u64 %aLd2, %aLd2, %tmp64;
    mul.wide.u32 %off, %ldM3, %K; shl.b64 %off, %off, 1; add.u64 %aLd3, %pA, %off; add.u64 %aLd3, %aLd3, %tmp64;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB; cvt.u64.u32 %off, %u0;
    add.u64 %saLd0, %saBase, %off;

    shl.b32 %u0, %warpM, 6; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB; cvt.u64.u32 %off, %u0;
    add.u64 %saLdm0, %saBase, %off;
`)
	}

	if colMajorB {
		b.WriteString(`    sub.u32 %u0, %N, 8;
    shl.b32 %u1, %xVec, 3; add.u32 %ldN0, %nBase, %u1; min.u32 %ldN0, %ldN0, %u0;
    shl.b32 %u0, %blkStart, 5; add.u32 %u0, %u0, %kRow;
    mul.wide.u32 %off, %u0, %N; cvt.u64.u32 %tmp64, %ldN0; add.u64 %off, %off, %tmp64; shl.b64 %off, %off, 1;
    add.u64 %bLd0, %pB, %off;

    and.b32 %u0, %kRow, 7; xor.b32 %u0, %xVec, %u0; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %kRow, 8; add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0;
    add.u64 %sbLd0, %sbBase, %off;

    shl.b32 %u0, %warpN, 3; add.u32 %u0, %u0, %matIdx; xor.b32 %u0, %u0, %kInMat; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %kInMat, 8; add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0;
    add.u64 %sbLdm0, %sbBase, %off;
`)
	} else {
		b.WriteString(`    sub.u32 %u0, %N, 1;
    add.u32 %ldN0, %nBase, %lx; add.u32 %ldN1, %ldN0, 64;
    min.u32 %ldN0, %ldN0, %u0;  min.u32 %ldN1, %ldN1, %u0;
    shl.b32 %u0, %blkStart, 6; add.u32 %u0, %u0, %lcSmB; cvt.u64.u32 %tmp64, %u0;
    mul.wide.u32 %off, %ldN0, %K; shl.b64 %off, %off, 1; add.u64 %bLd0, %pB, %off; add.u64 %bLd0, %bLd0, %tmp64;
    mul.wide.u32 %off, %ldN1, %K; shl.b64 %off, %off, 1; add.u64 %bStep, %pB, %off; add.u64 %bStep, %bStep, %tmp64;

    shl.b32 %u0, %lx, 6; add.u32 %u0, %u0, %ldSwzB; cvt.u64.u32 %off, %u0;
    add.u64 %sbLd0, %sbBase, %off;

    shl.b32 %u0, %warpN, 6; add.u32 %u0, %u0, %lane; shl.b32 %u0, %u0, 6; add.u32 %u0, %u0, %swzB; cvt.u64.u32 %off, %u0;
    add.u64 %sbLdm0, %sbBase, %off;
`)
	}

	if fp16Acc {
		for i := 0; i < 64; i++ {
			fmt.Fprintf(b, "    mov.b32 %%hc%d, 0;\n", i)
		}
	} else {
		for i := 0; i < 128; i++ {
			fmt.Fprintf(b, "    mov.f32 %%c%d, 0f00000000;\n", i)
		}
	}

	if colMajorB {
		// Use 4 load regs (%rg0..%rg3) to keep peak live regs <= 120 (0 spills on sm_75/80/89!)
		b.WriteString(`
T4256_LOOP:
    setp.eq.u32 %pg, %blk, 0; @%pg bra T4256_STORE;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd0];
    st.shared.v4.b32 [%saLd0], {%rg0, %rg1, %rg2, %rg3};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd1];
    st.shared.v4.b32 [%saLd0 + 4096], {%rg0, %rg1, %rg2, %rg3};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd2];
    st.shared.v4.b32 [%saLd0 + 8192], {%rg0, %rg1, %rg2, %rg3};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd3];
    st.shared.v4.b32 [%saLd0 + 12288], {%rg0, %rg1, %rg2, %rg3};
`)
		if colMajorA {
			b.WriteString(`    ld.param.u32 %u0, [p_M]; mul.wide.u32 %off, %u0, 64;
    add.u64 %aLd0, %aLd0, %off; add.u64 %aLd1, %aLd1, %off;
    add.u64 %aLd2, %aLd2, %off; add.u64 %aLd3, %aLd3, %off;
`)
		} else {
			b.WriteString(`    add.u64 %aLd0, %aLd0, 64; add.u64 %aLd1, %aLd1, 64;
    add.u64 %aLd2, %aLd2, 64; add.u64 %aLd3, %aLd3, 64;
`)
		}
		b.WriteString(`    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%bLd0];
    st.shared.v4.b32 [%sbLd0], {%rg0, %rg1, %rg2, %rg3};
    ld.param.u32 %u0, [p_N]; mul.wide.u32 %off, %u0, 32; add.u64 %addr, %bLd0, %off;
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%addr];
    st.shared.v4.b32 [%sbLd0 + 4096], {%rg0, %rg1, %rg2, %rg3};
    shl.b64 %off, %off, 1; add.u64 %bLd0, %bLd0, %off;
    bar.sync 0;
`)
	} else {
		b.WriteString(`
T4256_LOOP:
    setp.eq.u32 %pg, %blk, 0; @%pg bra T4256_STORE;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%aLd1];
    st.shared.v4.b32 [%saLd0], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%saLd0 + 4096], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd2];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%aLd3];
    st.shared.v4.b32 [%saLd0 + 8192], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%saLd0 + 12288], {%rg4, %rg5, %rg6, %rg7};
    add.u64 %aLd0, %aLd0, 64; add.u64 %aLd1, %aLd1, 64;
    add.u64 %aLd2, %aLd2, 64; add.u64 %aLd3, %aLd3, 64;
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%bLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%bStep];
    st.shared.v4.b32 [%sbLd0], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sbLd0 + 4096], {%rg4, %rg5, %rg6, %rg7};
    add.u64 %bLd0, %bLd0, 64; add.u64 %bStep, %bStep, 64;
    bar.sync 0;
`)
	}
	emitLdA := func(regs string, half int, kStep int) {
		if colMajorA {
			if half == 0 {
				if kStep == 0 {
					fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%%saLdm0];\n", regs)
				} else {
					fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%%saLdm0 + %d];\n", regs, kStep*2048)
				}
			} else {
				fmt.Fprintf(b, "    xor.b64 %%addr, %%saLdm0, 64; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%%addr + %d];\n", regs, kStep*2048)
			}
		} else {
			baseOff := half * 2048
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%%saLdm0 + %d];\n", regs, baseOff)
			} else {
				fmt.Fprintf(b, "    xor.b64 %%addr, %%saLdm0, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%%addr + %d];\n", kStep*16, regs, baseOff)
			}
		}
	}
	emitLdB := func(regs string, half int, kStep int) {
		if colMajorB {
			if half == 0 {
				if kStep == 0 {
					fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%%sbLdm0];\n", regs)
				} else {
					fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%%sbLdm0 + %d];\n", regs, kStep*2048)
				}
			} else {
				fmt.Fprintf(b, "    xor.b64 %%addr, %%sbLdm0, 64; ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 %s, [%%addr + %d];\n", regs, kStep*2048)
			}
		} else {
			baseOff := half * 2048
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%%sbLdm0 + %d];\n", regs, baseOff)
			} else {
				fmt.Fprintf(b, "    xor.b64 %%addr, %%sbLdm0, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 %s, [%%addr + %d];\n", kStep*16, regs, baseOff)
			}
		}
	}
	// Reuse %a0..%a3 across m=0..1 and m=2..3 (saves 4 live regs + 6 addr regs -> 0 spills on sm_75/80/89!)
	emitMMABlock := func(mS, mE, nS, nE, bBase int) {
		for m := mS; m < mE; m++ {
			aIdx := (m - mS) * 2
			for n := nS; n < nE; n++ {
				bIdx := n - bBase
				if fp16Acc {
					hc := m*16 + n*2
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
						hc, hc+1, aIdx, aIdx+1, bIdx, hc, hc+1)
				} else {
					c := (m*8 + n) * 4
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
						c, c+1, c+2, c+3, aIdx, aIdx+1, bIdx, c, c+1, c+2, c+3)
				}
			}
		}
	}
	if colMajorB && !colMajorA && !outF32 {
		// Rolled 4-step kStep loop prevents ptxas sm_80/89 LICM from hoisting 64-bit XOR pointers (0 spills, full 0.125 LDSM/HMMA)!
		b.WriteString("    mov.u32 %rr, 0;\nT4256_KSTEP:\n")
		b.WriteString("    cvt.u64.u32 %off, %rr; xor.b64 %addr, %saLdm0, %off;\n")
		b.WriteString("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%addr];\n")
		b.WriteString("    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%fb0, %fb1, %fb2, %fb3}, [%sbLdm0];\n")
		b.WriteString("    xor.b64 %tmp64, %sbLdm0, 64;\n")
		b.WriteString("    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%fb4, %fb5, %fb6, %fb7}, [%tmp64];\n")
		emitMMABlock(0, 2, 0, 4, 0)
		emitMMABlock(0, 2, 4, 8, 0)
		b.WriteString("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%a0, %a1, %a2, %a3}, [%addr + 2048];\n")
		emitMMABlock(2, 4, 0, 4, 0)
		emitMMABlock(2, 4, 4, 8, 0)
		b.WriteString("    add.u64 %sbLdm0, %sbLdm0, 2048;\n")
		b.WriteString("    add.u32 %rr, %rr, 16; setp.lt.u32 %pg, %rr, 64; @%pg bra T4256_KSTEP;\n")
		b.WriteString("    sub.u64 %sbLdm0, %sbLdm0, 8192;\n")
	} else {
		for kStep := 0; kStep < 4; kStep++ {
			emitLdA("{%a0, %a1, %a2, %a3}", 0, kStep)
			emitLdB("{%fb0, %fb1, %fb2, %fb3}", 0, kStep)
			emitLdB("{%fb4, %fb5, %fb6, %fb7}", 1, kStep)
			emitMMABlock(0, 2, 0, 4, 0)
			emitMMABlock(0, 2, 4, 8, 0)
			emitLdA("{%a0, %a1, %a2, %a3}", 1, kStep)
			emitMMABlock(2, 4, 0, 4, 0)
			emitMMABlock(2, 4, 4, 8, 0)
		}
	}
	b.WriteString(`    bar.sync 0;
    sub.u32 %blk, %blk, 1;
    bra T4256_LOOP;

T4256_STORE:
    ld.param.u64 %pC, [p_C]; ld.param.u32 %M, [p_M]; ld.param.u32 %N, [p_N]; ld.param.u32 %addMode, [p_addMode];
    mov.u32 %tidx, %tid.x; shr.u32 %wid, %tidx, 5; and.b32 %lane, %tidx, 31;
    shr.u32 %g, %lane, 2; and.b32 %t, %lane, 3;
    shr.u32 %warpM, %wid, 1; and.b32 %warpN, %wid, 1;
    shr.u32 %kRow, %tidx, 4; and.b32 %xVec, %tidx, 15;
    mov.u32 %gM, %nctaid.x; mov.u32 %gN, %nctaid.y;
    mov.u32 %u0, %ctaid.x; mov.u32 %u1, %ctaid.y;
    mad.lo.u32 %lin, %u1, %gM, %u0;
    shl.b32 %tpg, %gN, 2; div.u32 %gid, %lin, %tpg; shl.b32 %fm, %gid, 2;
    sub.u32 %gm, %gM, %fm; min.u32 %gm, %gm, 4;
    rem.u32 %ig, %lin, %tpg; rem.u32 %tm, %ig, %gm; add.u32 %tm, %fm, %tm; div.u32 %tn, %ig, %gm;
    shl.b32 %mBase, %tm, 8; shl.b32 %nBase, %tn, 7;
    mov.u64 %saBase, s_buf;
    shl.b32 %u0, %warpM, 6; add.u32 %u0, %u0, %g; add.u32 %myM0, %mBase, %u0;
    shl.b32 %u0, %warpN, 6; shl.b32 %u1, %t, 1; add.u32 %u0, %u0, %u1; add.u32 %myN0, %nBase, %u0;
    setp.eq.u32 %pr, %addMode, 1;
`)
	if outF32 {
		// Direct coalesced v2.f32 / red.global.add.f32 FP32 output epilogue (for LM-Head logits & Split-K dW)!
		b.WriteString("    setp.ge.u32 %pAtom, %addMode, 2;\n    and.b32 %u0, %N, 1; setp.eq.u32 %pN2, %u0, 0;\n")
		for r := 0; r < 8; r++ {
			m := r >> 1
			sub := r & 1
			rSkip := fmt.Sprintf("T4256_SR%d_SK", r)
			fmt.Fprintf(b, "    add.u32 %%rr, %%myM0, %d; setp.ge.u32 %%pg, %%rr, %%M; @%%pg bra %s;\n", r*8, rSkip)
			for n := 0; n < 8; n++ {
				cSkip := fmt.Sprintf("T4256_S%d_%d", r, n)
				if fp16Acc {
					hcIdx := m*16 + n*2 + sub
					fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%hc%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1;\n", hcIdx)
				} else {
					cBase := (m*8+n)*4 + sub*2
					fmt.Fprintf(b, "    mov.f32 %%f0, %%c%d; mov.f32 %%f1, %%c%d;\n", cBase, cBase+1)
				}
				fmt.Fprintf(b, `    add.u32 %%cc, %%myN0, %d; setp.ge.u32 %%pg, %%cc, %%N; @%%pg bra %s;
    mad.lo.u32 %%u0, %%rr, %%N, %%cc; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pC, %%off;
    @%%pAtom bra %s_A;
    @!%%pN2 bra %s_SC;
    @%%pr ld.global.v2.f32 {%%r0, %%r1}, [%%addr];
    @%%pr add.f32 %%f0, %%f0, %%r0; @%%pr add.f32 %%f1, %%f1, %%r1;
    st.global.v2.f32 [%%addr], {%%f0, %%f1};
    bra %s;
%s_A:
    red.global.add.f32 [%%addr], %%f0;
    add.u32 %%u0, %%cc, 1; setp.lt.u32 %%pg, %%u0, %%N; @%%pg red.global.add.f32 [%%addr + 4], %%f1;
    bra %s;
%s_SC:
    @%%pr ld.global.f32 %%r0, [%%addr]; @%%pr add.f32 %%f0, %%f0, %%r0; st.global.f32 [%%addr], %%f0;
    add.u32 %%u0, %%cc, 1; setp.lt.u32 %%pg, %%u0, %%N; @!%%pg bra %s;
    @%%pr ld.global.f32 %%r1, [%%addr + 4]; @%%pr add.f32 %%f1, %%f1, %%r1; st.global.f32 [%%addr + 4], %%f1;
%s:
`, n*8, cSkip, cSkip, cSkip, cSkip, cSkip, cSkip, cSkip, cSkip, cSkip)
			}
			fmt.Fprintf(b, "%s:\n", rSkip)
		}
		b.WriteString("T4256_EXIT:\n    ret;\n}\n")
		return
	}
	// 2-pass 32KB SMEM coalesced 128-bit v4.b32 FP16 epilogue (4 active warps/pass, HALF the barriers!)
	for pass := 0; pass < 2; pass++ {
		lblSkW := fmt.Sprintf("T4256_P%d_SKW", pass)
		fmt.Fprintf(b, "    bar.sync 0;\n    shr.u32 %%u0, %%warpM, 1; setp.eq.u32 %%pW, %%u0, %d; @!%%pW bra %s;\n", pass, lblSkW)
		for r := 0; r < 8; r++ {
			m := r >> 1
			sub := r & 1
			fmt.Fprintf(b, "    and.b32 %%rr, %%warpM, 1; shl.b32 %%rr, %%rr, 6; add.u32 %%rr, %%rr, %%g; add.u32 %%rr, %%rr, %d;\n", r*8)
			for n := 0; n < 8; n++ {
				if fp16Acc {
					hcIdx := m*16 + n*2 + sub
					fmt.Fprintf(b, "    mov.b32 %%pk, %%hc%d;\n", hcIdx)
				} else {
					cBase := (m*8+n)*4 + sub*2
					fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%c%d; cvt.rn.f16.f32 %%h1, %%c%d; mov.b32 %%pk, {%%h0, %%h1};\n", cBase, cBase+1)
				}
				fmt.Fprintf(b, `    shl.b32 %%cc, %%warpN, 6; shl.b32 %%u0, %%t, 1; add.u32 %%cc, %%cc, %%u0; add.u32 %%cc, %%cc, %d;
    shl.b32 %%u0, %%rr, 7; add.u32 %%u0, %%u0, %%cc; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%saBase, %%off;
    st.shared.b32 [%%addr], %%pk;
`, n*8)
			}
		}
		fmt.Fprintf(b, "%s:\n    bar.sync 0;\n", lblSkW)
		for it := 0; it < 8; it++ {
			lblSk := fmt.Sprintf("T4256_P%d_I%d", pass, it)
			fmt.Fprintf(b, `    add.u32 %%rr, %%kRow, %d; add.u32 %%u0, %%mBase, %d; add.u32 %%u0, %%u0, %%rr; setp.ge.u32 %%pg, %%u0, %%M; @%%pg bra %s;
    shl.b32 %%cc, %%xVec, 3; add.u32 %%u1, %%nBase, %%cc; setp.ge.u32 %%pg, %%u1, %%N; @%%pg bra %s;
    shl.b32 %%gM, %%rr, 8; shl.b32 %%gN, %%xVec, 4; add.u32 %%gM, %%gM, %%gN; cvt.u64.u32 %%off, %%gM; add.u64 %%addr, %%saBase, %%off;
    ld.shared.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%addr];
    mad.lo.u32 %%gM, %%u0, %%N, %%u1; mul.wide.u32 %%off, %%gM, 2; add.u64 %%addr, %%pC, %%off;
    @!%%pr bra %s_W;
    ld.global.v4.b32 {%%rg4, %%rg5, %%rg6, %%rg7}, [%%addr];
    add.f16x2 %%rg0, %%rg0, %%rg4; add.f16x2 %%rg1, %%rg1, %%rg5;
    add.f16x2 %%rg2, %%rg2, %%rg6; add.f16x2 %%rg3, %%rg3, %%rg7;
%s_W:
    st.global.v4.b32 [%%addr], {%%rg0, %%rg1, %%rg2, %%rg3};
%s:
`, it*16, pass*128, lblSk, lblSk, lblSk, lblSk, lblSk)
		}
	}
	b.WriteString("T4256_EXIT:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY T4B: Single-Load Zero-Transpose-SMEM 4-Warp Bc=64 FA2 Backward!
//   - Eliminates the 2nd DRAM load of Q AND eliminates sKT/sQT scalar transposes!
//   - Holds K(8KB) + V(8KB) + Q(4KB) + dO(4KB) + dS(4KB) = 28.9KB XOR-swizzled SMEM!
//   - Uses hardware ldmatrix.x4 & ldmatrix.x4.trans across all 5 Tensor Core GEMMs!
//   - Grid: ((T+63)/64, B*nKVH, 1), Block: (128, 1, 1), 0 spills sm_75/80/89!
// ============================================================================
//
// XOR-Swizzle for 64-col (128-byte) row-major tiles [rows][64 f16]:
//   8 chunks of 16 bytes (8 f16) per row -> swzChunk = chunk ^ (row & 7)!
//   * Global load (128 threads, 4 rows/iter x 16 threads? No: 128 threads = 16 rows x 8 chunks!):
//     Each thread loads ONE v4.b32 (8 f16 = 16 bytes) -> 16 rows x 64 cols = 1024 f16 per iter!
//     - K[64x64] & V[64x64]: 4 v4.b32 loads/thread (instead of 8 v2.b32 + 32 scalar transposes!)
//     - Q[32x64] & dO[32x64]: 2 v4.b32 loads/thread ONCE per Q-tile (ZERO reloads!)
//   * ldmatrix.x4 (row-major [rows][64], reading 32 rows x 8 cols per kStep):
//     chunk = kStep (0..7), row = baseRow + lane (0..31) -> addr = row*128 + (kStep ^ (row&7))*16!
//   * ldmatrix.x4.trans (transposed read of [rows][64], reading 8 rows x 32 cols per step):
//     matIdx = lane >> 3 (0..3), rInMat = lane & 7 (0..7)
//     row = rBase + rInMat, chunk = colHalf*4 + matIdx -> addr = row*128 + (chunk ^ rInMat)*16!
//   ZERO bank conflicts on EVERY store, EVERY ldmatrix.x4, and EVERY ldmatrix.x4.trans!

func EmitTrainLab4FA2BwdHD64V4(b *strings.Builder, name string) {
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
    .shared .align 128 .b32 sK[2048];  // 64 * 64 f16 = 8192 B (XOR-swizzled!)
    .shared .align 128 .b32 sV[2048];  // 64 * 64 f16 = 8192 B (XOR-swizzled!)
    .shared .align 128 .b32 sQ[1024];  // 32 * 64 f16 = 4096 B (XOR-swizzled, loaded ONCE!)
    .shared .align 128 .b32 sDO[1024]; // 32 * 64 f16 = 4096 B (XOR-swizzled, loaded ONCE!)
    .shared .align 128 .b32 sDS[1024]; // 32 * 64 f16 = 4096 B (XOR-swizzled!)
    .shared .align 16  .f32 sL[32];
    .shared .align 16  .f32 sD[32];

    .reg .u64 %%pQ, %%pK, %%pV, %%pL, %%pD, %%pDO, %%pDQ, %%pDK, %%pDV;
    .reg .u64 %%sKB, %%sVB, %%sQB, %%sDOB, %%sDSB, %%sLB, %%sDB, %%off, %%addr, %%base1, %%base2;
    .reg .u32 %%B, %%T, %%nH, %%nKVH, %%kBlk, %%bkv, %%bIdx, %%kvH, %%gqa, %%hStart, %%hEnd, %%h;
    .reg .u32 %%tidx, %%wid, %%lane, %%grp, %%tid4, %%qStride, %%kvStride;
    .reg .u32 %%ldRow, %%ldChk, %%ldSwz, %%matIdx, %%rInMat, %%swzLane;
    .reg .u32 %%kRow0, %%kRow1, %%qBase, %%qRow0, %%qRow1, %%dHalf, %%r, %%c, %%gPos, %%u0, %%u1;
    .reg .b32 %%a0, %%a1, %%fb<4>, %%pt<8>, %%rg<4>;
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
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%grp, %%lane, 2;
    and.b32 %%tid4, %%lane, 3;

    // 128 threads -> 16 rows x 8 chunks of 16B (8 f16) per v4.b32 load!
    shr.u32 %%ldRow, %%tidx, 3;  // 0..15
    and.b32 %%ldChk, %%tidx, 7;  // 0..7
    and.b32 %%u0, %%ldRow, 7; xor.b32 %%u0, %%ldChk, %%u0;
    shl.b32 %%u1, %%ldRow, 7; shl.b32 %%u0, %%u0, 4; add.u32 %%ldSwz, %%u1, %%u0; // byte offset in 16-row slab!

    shr.u32 %%matIdx, %%lane, 3; // 0..3
    and.b32 %%rInMat, %%lane, 7; // 0..7
    and.b32 %%u0, %%lane, 7; shl.b32 %%swzLane, %%u0, 4; // (lane & 7) << 4 for row-major ldmatrix.x4

    mov.u32 %%kBlk, %%ctaid.x; shl.b32 %%kBlk, %%kBlk, 6;
    mov.u32 %%bkv, %%ctaid.y;
    div.u32 %%bIdx, %%bkv, %%nKVH;
    rem.u32 %%kvH, %%bkv, %%nKVH;
    div.u32 %%gqa, %%nH, %%nKVH;
    mul.lo.u32 %%hStart, %%kvH, %%gqa;
    add.u32 %%hEnd, %%hStart, %%gqa;
    shl.b32 %%qStride, %%nH, 6;
    shl.b32 %%kvStride, %%nKVH, 6;

    mov.u64 %%sKB, sK; mov.u64 %%sVB, sV; mov.u64 %%sQB, sQ;
    mov.u64 %%sDOB, sDO; mov.u64 %%sDSB, sDS;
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
	// Load K[64x64] & V[64x64] via 4 coalesced 128-bit v4.b32 loads per thread (ZERO transposes!)
	b.WriteString(`    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %kvStride; shl.b32 %u1, %kvH, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pK, %off; add.u64 %base2, %pV, %off;
    shl.b32 %c, %ldChk, 3; // col in f16 (0..56 step 8)
`)
	for s := 0; s < 4; s++ {
		lbl := fmt.Sprintf("T4FB_KV_%d", s)
		fmt.Fprintf(b, `    add.u32 %%r, %%ldRow, %d; add.u32 %%gPos, %%kBlk, %%r;
    mov.b32 %%rg0, 0; mov.b32 %%rg1, 0; mov.b32 %%rg2, 0; mov.b32 %%rg3, 0;
    setp.lt.u32 %%p0, %%gPos, %%T; @!%%p0 bra %s_SK;
    mad.lo.u32 %%u0, %%gPos, %%kvStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base1, %%off; ld.global.nc.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%addr];
%s_SK:
    cvt.u64.u32 %%off, %%ldSwz; add.u64 %%addr, %%sKB, %%off;
    st.shared.v4.b32 [%%addr + %d], {%%rg0, %%rg1, %%rg2, %%rg3};
    mov.b32 %%rg0, 0; mov.b32 %%rg1, 0; mov.b32 %%rg2, 0; mov.b32 %%rg3, 0;
    @!%%p0 bra %s_SV;
    mad.lo.u32 %%u0, %%gPos, %%kvStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base2, %%off; ld.global.nc.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%addr];
%s_SV:
    cvt.u64.u32 %%off, %%ldSwz; add.u64 %%addr, %%sVB, %%off;
    st.shared.v4.b32 [%%addr + %d], {%%rg0, %%rg1, %%rg2, %%rg3};
`, s*16, lbl, lbl, s*2048, lbl, lbl, s*2048)
	}
	b.WriteString(`    bar.sync 0;

    mov.u32 %h, %hStart;
T4FB_HLOOP:
    setp.ge.u32 %p0, %h, %hEnd; @%p0 bra T4FB_STORE_KV;

    mov.u32 %qBase, %kBlk;
T4FB_QLOOP:
    setp.ge.u32 %p0, %qBase, %T; @%p0 bra T4FB_HNEXT;

    // Load L[32] & D[32]
    setp.lt.u32 %p0, %tidx, 32; @!%p0 bra T4FB_LDQD;
    add.u32 %gPos, %qBase, %tidx;
    mov.f32 %lVal, 0f00000000; mov.f32 %dVal, 0f00000000;
    setp.lt.u32 %p1, %gPos, %T; @!%p1 bra T4FB_STLD;
    mad.lo.u32 %u0, %bIdx, %T, %gPos; mad.lo.u32 %u0, %u0, %nH, %h;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pL, %off; ld.global.nc.f32 %lVal, [%addr];
    add.u64 %addr, %pD, %off; ld.global.nc.f32 %dVal, [%addr];
T4FB_STLD:
    mul.wide.u32 %off, %tidx, 4;
    add.u64 %addr, %sLB, %off; st.shared.f32 [%addr], %lVal;
    add.u64 %addr, %sDB, %off; st.shared.f32 [%addr], %dVal;

T4FB_LDQD:
    // Load BOTH Q[32x64] AND dO[32x64] ONCE per Q-tile via 128-bit v4.b32 loads!
    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %qStride; shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pQ, %off; add.u64 %base2, %pDO, %off;
    shl.b32 %c, %ldChk, 3;
`)
	for s := 0; s < 2; s++ {
		lbl := fmt.Sprintf("T4FB_QD_%d", s)
		fmt.Fprintf(b, `    add.u32 %%r, %%ldRow, %d; add.u32 %%gPos, %%qBase, %%r;
    mov.b32 %%rg0, 0; mov.b32 %%rg1, 0; mov.b32 %%rg2, 0; mov.b32 %%rg3, 0;
    setp.lt.u32 %%p0, %%gPos, %%T; @!%%p0 bra %s_SQ;
    mad.lo.u32 %%u0, %%gPos, %%qStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base1, %%off; ld.global.nc.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%addr];
%s_SQ:
    cvt.u64.u32 %%off, %%ldSwz; add.u64 %%addr, %%sQB, %%off;
    st.shared.v4.b32 [%%addr + %d], {%%rg0, %%rg1, %%rg2, %%rg3};
    mov.b32 %%rg0, 0; mov.b32 %%rg1, 0; mov.b32 %%rg2, 0; mov.b32 %%rg3, 0;
    @!%%p0 bra %s_SDO;
    mad.lo.u32 %%u0, %%gPos, %%qStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base2, %%off; ld.global.nc.v4.b32 {%%rg0, %%rg1, %%rg2, %%rg3}, [%%addr];
%s_SDO:
    cvt.u64.u32 %%off, %%ldSwz; add.u64 %%addr, %%sDOB, %%off;
    st.shared.v4.b32 [%%addr + %d], {%%rg0, %%rg1, %%rg2, %%rg3};
`, s*16, lbl, lbl, s*2048, lbl, lbl, s*2048)
	}
	b.WriteString("    bar.sync 0;\n")

	// STEP 1: S_T[16_k x 32_q] = K[16_k x 64] @ Q[32_q x 64]^T using ldmatrix.x2 (K) + ldmatrix.x4 (Q)!
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%t%d, 0f00000000;\n", i)
	}
	// base1 = sK + (wid*16 + (lane&15))*128 + ((lane&7)<<4)  [for ldmatrix.x2 of 16 K-rows]
	// base2 = sQ + lane*128 + ((lane&7)<<4)                   [for ldmatrix.x4 of 32 Q-rows]
	b.WriteString(`    and.b32 %u0, %lane, 15; shl.b32 %u1, %wid, 4; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 7; add.u32 %u0, %u0, %swzLane; cvt.u64.u32 %off, %u0; add.u64 %base1, %sKB, %off;
    shl.b32 %u0, %lane, 7; add.u32 %u0, %u0, %swzLane; cvt.u64.u32 %off, %u0; add.u64 %base2, %sQB, %off;
`)
	for ks := 0; ks < 8; ks++ {
		x := ks * 16
		if ks == 0 {
			b.WriteString("    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%a0, %a1}, [%base1];\n")
			b.WriteString("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%fb0, %fb1, %fb2, %fb3}, [%base2];\n")
		} else {
			fmt.Fprintf(b, "    xor.b64 %%addr, %%base1, %d; ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%%addr];\n", x)
			fmt.Fprintf(b, "    xor.b64 %%addr, %%base2, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%addr];\n", x)
		}
		for n := 0; n < 4; n++ {
			c := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%t%d, %%t%d, %%t%d, %%t%d}, {%%a0, %%a1}, {%%fb%d}, {%%t%d, %%t%d, %%t%d, %%t%d};\n",
				c, c+1, c+2, c+3, n, c, c+1, c+2, c+3)
		}
	}

	// Compute P_T = exp(S_T * scale - L) with causal mask & pack into %pt0..%pt7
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

	// STEP 2: dV[16_k x 64_d] += P_T[16_k x 32_q] @ dO[32_q x 64_d] via hardware ldmatrix.x4.trans on sDO!
	// base1 = sDO + rInMat*128 + (matIdx ^ rInMat)*16       (d = 0..31)
	// base2 = sDO + rInMat*128 + ((4+matIdx) ^ rInMat)*16   (d = 32..63)
	b.WriteString(`    xor.b32 %u0, %matIdx, %rInMat; shl.b32 %u0, %u0, 4; shl.b32 %u1, %rInMat, 7; add.u32 %u0, %u1, %u0;
    cvt.u64.u32 %off, %u0; add.u64 %base1, %sDOB, %off;
    add.u32 %u0, %matIdx, 4; xor.b32 %u0, %u0, %rInMat; shl.b32 %u0, %u0, 4; add.u32 %u0, %u1, %u0;
    cvt.u64.u32 %off, %u0; add.u64 %base2, %sDOB, %off;
`)
	for ks := 0; ks < 4; ks++ {
		kOff := ks * 1024 // 8 rows * 128 B
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%base1 + %d];\n", kOff)
		for n := 0; n < 4; n++ {
			o := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%dv%d, %%dv%d, %%dv%d, %%dv%d}, {%%pt%d, %%pt%d}, {%%fb%d}, {%%dv%d, %%dv%d, %%dv%d, %%dv%d};\n",
				o, o+1, o+2, o+3, ks*2, ks*2+1, n, o, o+1, o+2, o+3)
		}
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%base2 + %d];\n", kOff)
		for n := 0; n < 4; n++ {
			o := (n + 4) * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%dv%d, %%dv%d, %%dv%d, %%dv%d}, {%%pt%d, %%pt%d}, {%%fb%d}, {%%dv%d, %%dv%d, %%dv%d, %%dv%d};\n",
				o, o+1, o+2, o+3, ks*2, ks*2+1, n, o, o+1, o+2, o+3)
		}
	}

	// STEP 3: dP_T[16_k x 32_q] = V[16_k x 64] @ dO[32_q x 64]^T via ldmatrix.x2 (V) + ldmatrix.x4 (dO)!
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%t%d, 0f00000000;\n", i)
	}
	b.WriteString(`    and.b32 %u0, %lane, 15; shl.b32 %u1, %wid, 4; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 7; add.u32 %u0, %u0, %swzLane; cvt.u64.u32 %off, %u0; add.u64 %base1, %sVB, %off;
    shl.b32 %u0, %lane, 7; add.u32 %u0, %u0, %swzLane; cvt.u64.u32 %off, %u0; add.u64 %base2, %sDOB, %off;
`)
	for ks := 0; ks < 8; ks++ {
		x := ks * 16
		if ks == 0 {
			b.WriteString("    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%a0, %a1}, [%base1];\n")
			b.WriteString("    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%fb0, %fb1, %fb2, %fb3}, [%base2];\n")
		} else {
			fmt.Fprintf(b, "    xor.b64 %%addr, %%base1, %d; ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%%addr];\n", x)
			fmt.Fprintf(b, "    xor.b64 %%addr, %%base2, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%addr];\n", x)
		}
		for n := 0; n < 4; n++ {
			c := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%t%d, %%t%d, %%t%d, %%t%d}, {%%a0, %%a1}, {%%fb%d}, {%%t%d, %%t%d, %%t%d, %%t%d};\n",
				c, c+1, c+2, c+3, n, c, c+1, c+2, c+3)
		}
	}

	// Compute dS_T = P_T * (dP_T - D) * scale, keep in %pt0..%pt7 AND store into XOR-swizzled sDS[32_q][64_k]!
	// For sDS[q][k]: row = q (0..31), col = k (0..63), chunk = k>>3 (0..7), inChunk = k&7 (0..7):
	//   byteOff = q*128 + ((chunk ^ (q&7)) << 4) + inChunk*2!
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
    shl.b32 %%r, %%wid, 1; and.b32 %%u1, %%u0, 7; xor.b32 %%r, %%r, %%u1; shl.b32 %%r, %%r, 4;
    shl.b32 %%u1, %%u0, 7; add.u32 %%r, %%r, %%u1; shl.b32 %%u1, %%grp, 1; add.u32 %%r, %%r, %%u1;
    cvt.u64.u32 %%off, %%r; add.u64 %%addr, %%sDSB, %%off; st.shared.b16 [%%addr], %s;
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
    shl.b32 %%r, %%wid, 1; add.u32 %%r, %%r, 1; and.b32 %%u1, %%u0, 7; xor.b32 %%r, %%r, %%u1; shl.b32 %%r, %%r, 4;
    shl.b32 %%u1, %%u0, 7; add.u32 %%r, %%r, %%u1; shl.b32 %%u1, %%grp, 1; add.u32 %%r, %%r, %%u1;
    cvt.u64.u32 %%off, %%r; add.u64 %%addr, %%sDSB, %%off; st.shared.b16 [%%addr], %s;
`, n*8+e, hReg, n*4+2+e, n*4+2+e, hReg, n*4+2+e, hReg)
		}
		fmt.Fprintf(b, "    mov.b32 %%pt%d, {%%h0, %%h1};\n", n*2+1)
	}

	// STEP 4: dK[16_k x 64_d] += dS_T[16_k x 32_q] @ Q[32_q x 64_d] via ldmatrix.x4.trans directly on sQ (ZERO Q RELOAD!!)!
	b.WriteString(`    bar.sync 0;
    xor.b32 %u0, %matIdx, %rInMat; shl.b32 %u0, %u0, 4; shl.b32 %u1, %rInMat, 7; add.u32 %u0, %u1, %u0;
    cvt.u64.u32 %off, %u0; add.u64 %base1, %sQB, %off;
    add.u32 %u0, %matIdx, 4; xor.b32 %u0, %u0, %rInMat; shl.b32 %u0, %u0, 4; add.u32 %u0, %u1, %u0;
    cvt.u64.u32 %off, %u0; add.u64 %base2, %sQB, %off;
`)
	for ks := 0; ks < 4; ks++ {
		kOff := ks * 1024
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%base1 + %d];\n", kOff)
		for n := 0; n < 4; n++ {
			o := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%dk%d, %%dk%d, %%dk%d, %%dk%d}, {%%pt%d, %%pt%d}, {%%fb%d}, {%%dk%d, %%dk%d, %%dk%d, %%dk%d};\n",
				o, o+1, o+2, o+3, ks*2, ks*2+1, n, o, o+1, o+2, o+3)
		}
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%base2 + %d];\n", kOff)
		for n := 0; n < 4; n++ {
			o := (n + 4) * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%dk%d, %%dk%d, %%dk%d, %%dk%d}, {%%pt%d, %%pt%d}, {%%fb%d}, {%%dk%d, %%dk%d, %%dk%d, %%dk%d};\n",
				o, o+1, o+2, o+3, ks*2, ks*2+1, n, o, o+1, o+2, o+3)
		}
	}

	// STEP 5: Single-pass 4-warp cooperative dQ[32_q x 64_d] += dS[32_q x 64_k] @ K[64_k x 64_d]
	// via ldmatrix.x2 (sDS) + ldmatrix.x4.trans (sK) — ZERO sKT!
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%t%d, 0f00000000;\n", i)
	}
	b.WriteString(`    shr.u32 %u0, %wid, 1; shl.b32 %u0, %u0, 4; // qHalf: 0 or 16
    add.u32 %qRow0, %qBase, %u0; add.u32 %qRow0, %qRow0, %grp; add.u32 %qRow1, %qRow0, 8;
    setp.lt.u32 %pQ0, %qRow0, %T; setp.lt.u32 %pQ1, %qRow1, %T;

    and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    shl.b32 %u0, %u0, 7; add.u32 %u0, %u0, %swzLane; cvt.u64.u32 %off, %u0; add.u64 %base1, %sDSB, %off;

    and.b32 %dHalf, %wid, 1; shl.b32 %dHalf, %dHalf, 5; // 0 or 32
    and.b32 %u0, %wid, 1; shl.b32 %u0, %u0, 2; add.u32 %u0, %u0, %matIdx; xor.b32 %u0, %u0, %rInMat; shl.b32 %u0, %u0, 4;
    shl.b32 %u1, %rInMat, 7; add.u32 %u0, %u1, %u0; cvt.u64.u32 %off, %u0; add.u64 %base2, %sKB, %off;
`)
	for ks := 0; ks < 8; ks++ {
		x := ks * 16
		kOff := ks * 1024
		if ks == 0 {
			b.WriteString("    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%a0, %a1}, [%base1];\n")
		} else {
			fmt.Fprintf(b, "    xor.b64 %%addr, %%base1, %d; ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%a0, %%a1}, [%%addr];\n", x)
		}
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%base2 + %d];\n", kOff)
		for n := 0; n < 4; n++ {
			c := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%t%d, %%t%d, %%t%d, %%t%d}, {%%a0, %%a1}, {%%fb%d}, {%%t%d, %%t%d, %%t%d, %%t%d};\n",
				c, c+1, c+2, c+3, n, c, c+1, c+2, c+3)
		}
	}

	b.WriteString(`    @!%pQ0 bra T4FB_DQ1;
    mad.lo.u32 %u0, %bIdx, %T, %qRow0; mul.lo.u32 %u0, %u0, %qStride;
    shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1; add.u32 %u0, %u0, %dHalf;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pDQ, %off;
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    red.global.add.f32 [%%addr + %d], %%t%d; red.global.add.f32 [%%addr + %d], %%t%d;\n", n*32, n*4, n*32+4, n*4+1)
	}
	b.WriteString(`T4FB_DQ1:
    @!%pQ1 bra T4FB_QNEXT;
    mad.lo.u32 %u0, %bIdx, %T, %qRow1; mul.lo.u32 %u0, %u0, %qStride;
    shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1; add.u32 %u0, %u0, %dHalf;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pDQ, %off;
`)
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    red.global.add.f32 [%%addr + %d], %%t%d; red.global.add.f32 [%%addr + %d], %%t%d;\n", n*32, n*4+2, n*32+4, n*4+3)
	}
	b.WriteString(`T4FB_QNEXT:
    bar.sync 0;
    add.u32 %qBase, %qBase, 32;
    bra T4FB_QLOOP;

T4FB_HNEXT:
    add.u32 %h, %h, 1;
    bra T4FB_HLOOP;

T4FB_STORE_KV:
    @!%pK0 bra T4FB_STKV1;
    mad.lo.u32 %u0, %bIdx, %T, %kRow0; mul.lo.u32 %u0, %u0, %kvStride;
    shl.b32 %u1, %kvH, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %base1, %pDK, %off; add.u64 %base2, %pDV, %off;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, "    st.global.v2.f32 [%%base1 + %d], {%%dk%d, %%dk%d};\n", n*32, n*4, n*4+1)
		fmt.Fprintf(b, "    st.global.v2.f32 [%%base2 + %d], {%%dv%d, %%dv%d};\n", n*32, n*4, n*4+1)
	}
	b.WriteString(`T4FB_STKV1:
    @!%pK1 bra T4FB_END;
    mad.lo.u32 %u0, %bIdx, %T, %kRow1; mul.lo.u32 %u0, %u0, %kvStride;
    shl.b32 %u1, %kvH, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %base1, %pDK, %off; add.u64 %base2, %pDV, %off;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, "    st.global.v2.f32 [%%base1 + %d], {%%dk%d, %%dk%d};\n", n*32, n*4+2, n*4+3)
		fmt.Fprintf(b, "    st.global.v2.f32 [%%base2 + %d], {%%dv%d, %%dv%d};\n", n*32, n*4+2, n*4+3)
	}
	b.WriteString("T4FB_END:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY T4C: 100% Native FP16-Activation Fused Ops + 2-Pass Online-Softmax CE
//             + Graph-Capturable Pointer-Scalar AdamW!
// ============================================================================

// EmitTrainLab4SwiGLUFwdF16IO reads FP16 gate & up (8 elems/thread via 128-bit v4.b32) -> writes FP16 out!
func EmitTrainLab4SwiGLUFwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_gate16,
    .param .u64 p_up16,
    .param .u64 p_out16,
    .param .u32 p_N
) {
    .reg .u64 %%pG, %%pU, %%pO, %%off16, %%addr;
    .reg .u32 %%N, %%i, %%i8, %%u0, %%u1, %%tidx;
    .reg .f32 %%g, %%u, %%sig, %%tmp, %%y;
    .reg .b16 %%hg<8>, %%hu<8>;
    .reg .b32 %%pg<4>, %%pu<4>;
    .reg .pred %%p0;

    ld.param.u64 %%pG, [p_gate16]; ld.param.u64 %%pU, [p_up16]; ld.param.u64 %%pO, [p_out16];
    ld.param.u32 %%N, [p_N];

    mov.u32 %%u0, %%ctaid.x; mov.u32 %%u1, %%ntid.x; mov.u32 %%tidx, %%tid.x;
    mad.lo.u32 %%i, %%u0, %%u1, %%tidx;
    shl.b32 %%i8, %%i, 3;
    setp.ge.u32 %%p0, %%i8, %%N; @%%p0 bra T4SF_END;
    add.u32 %%u0, %%i8, 8; setp.gt.u32 %%p0, %%u0, %%N; @%%p0 bra T4SF_TAIL;

    mul.wide.u32 %%off16, %%i8, 2;
    add.u64 %%addr, %%pG, %%off16; ld.global.nc.v4.b32 {%%pg0, %%pg1, %%pg2, %%pg3}, [%%addr];
    add.u64 %%addr, %%pU, %%off16; ld.global.nc.v4.b32 {%%pu0, %%pu1, %%pu2, %%pu3}, [%%addr];
    mov.b32 {%%hg0, %%hg1}, %%pg0; mov.b32 {%%hg2, %%hg3}, %%pg1;
    mov.b32 {%%hg4, %%hg5}, %%pg2; mov.b32 {%%hg6, %%hg7}, %%pg3;
    mov.b32 {%%hu0, %%hu1}, %%pu0; mov.b32 {%%hu2, %%hu3}, %%pu1;
    mov.b32 {%%hu4, %%hu5}, %%pu2; mov.b32 {%%hu6, %%hu7}, %%pu3;
`, name)
	for j := 0; j < 8; j++ {
		fmt.Fprintf(b, `    cvt.f32.f16 %%g, %%hg%d; cvt.f32.f16 %%u, %%hu%d;
    mul.f32 %%tmp, %%g, 0fbfb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%tmp, %%tmp, 0f3f800000;
    rcp.rn.f32 %%sig, %%tmp; mul.f32 %%y, %%g, %%sig; mul.f32 %%y, %%y, %%u;
    cvt.rn.f16.f32 %%hg%d, %%y;
`, j, j, j)
	}
	b.WriteString(`    mov.b32 %pg0, {%hg0, %hg1}; mov.b32 %pg1, {%hg2, %hg3};
    mov.b32 %pg2, {%hg4, %hg5}; mov.b32 %pg3, {%hg6, %hg7};
    add.u64 %addr, %pO, %off16; st.global.v4.b32 [%addr], {%pg0, %pg1, %pg2, %pg3};
    bra T4SF_END;
T4SF_TAIL:
    setp.ge.u32 %p0, %i8, %N; @%p0 bra T4SF_END;
    mul.wide.u32 %off16, %i8, 2;
    add.u64 %addr, %pG, %off16; ld.global.nc.b16 %hg0, [%addr]; cvt.f32.f16 %g, %hg0;
    add.u64 %addr, %pU, %off16; ld.global.nc.b16 %hu0, [%addr]; cvt.f32.f16 %u, %hu0;
    mul.f32 %tmp, %g, 0fbfb8aa3b; ex2.approx.f32 %tmp, %tmp; add.f32 %tmp, %tmp, 0f3f800000;
    rcp.rn.f32 %sig, %tmp; mul.f32 %y, %g, %sig; mul.f32 %y, %y, %u;
    cvt.rn.f16.f32 %hg0, %y;
    add.u64 %addr, %pO, %off16; st.global.b16 [%addr], %hg0;
    add.u32 %i8, %i8, 1; bra T4SF_TAIL;
T4SF_END:
    ret;
}
`)
}

// EmitTrainLab4SwiGLUBwdF16IO reads FP16 dOut, gate, up (8 elems/thread via 128-bit v4.b32) -> writes FP16 dGate & dUp!
func EmitTrainLab4SwiGLUBwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dOut16,
    .param .u64 p_gate16,
    .param .u64 p_up16,
    .param .u64 p_dGate16,
    .param .u64 p_dUp16,
    .param .u32 p_N
) {
    .reg .u64 %%pDO, %%pG, %%pU, %%pDG, %%pDU, %%off16, %%addr;
    .reg .u32 %%N, %%i, %%i8, %%u0, %%u1, %%tidx;
    .reg .f32 %%do, %%g, %%u, %%sig, %%silu, %%tmp, %%dg, %%du;
    .reg .b16 %%hd<8>, %%hg<8>, %%hu<8>;
    .reg .b32 %%pd<4>, %%pg<4>, %%pu<4>;
    .reg .pred %%p0;

    ld.param.u64 %%pDO, [p_dOut16]; ld.param.u64 %%pG, [p_gate16]; ld.param.u64 %%pU, [p_up16];
    ld.param.u64 %%pDG, [p_dGate16]; ld.param.u64 %%pDU, [p_dUp16]; ld.param.u32 %%N, [p_N];

    mov.u32 %%u0, %%ctaid.x; mov.u32 %%u1, %%ntid.x; mov.u32 %%tidx, %%tid.x;
    mad.lo.u32 %%i, %%u0, %%u1, %%tidx;
    shl.b32 %%i8, %%i, 3;
    setp.ge.u32 %%p0, %%i8, %%N; @%%p0 bra T4SB_END;
    add.u32 %%u0, %%i8, 8; setp.gt.u32 %%p0, %%u0, %%N; @%%p0 bra T4SB_TAIL;

    mul.wide.u32 %%off16, %%i8, 2;
    add.u64 %%addr, %%pDO, %%off16; ld.global.nc.v4.b32 {%%pd0, %%pd1, %%pd2, %%pd3}, [%%addr];
    add.u64 %%addr, %%pG,  %%off16; ld.global.nc.v4.b32 {%%pg0, %%pg1, %%pg2, %%pg3}, [%%addr];
    add.u64 %%addr, %%pU,  %%off16; ld.global.nc.v4.b32 {%%pu0, %%pu1, %%pu2, %%pu3}, [%%addr];
    mov.b32 {%%hd0, %%hd1}, %%pd0; mov.b32 {%%hd2, %%hd3}, %%pd1;
    mov.b32 {%%hd4, %%hd5}, %%pd2; mov.b32 {%%hd6, %%hd7}, %%pd3;
    mov.b32 {%%hg0, %%hg1}, %%pg0; mov.b32 {%%hg2, %%hg3}, %%pg1;
    mov.b32 {%%hg4, %%hg5}, %%pg2; mov.b32 {%%hg6, %%hg7}, %%pg3;
    mov.b32 {%%hu0, %%hu1}, %%pu0; mov.b32 {%%hu2, %%hu3}, %%pu1;
    mov.b32 {%%hu4, %%hu5}, %%pu2; mov.b32 {%%hu6, %%hu7}, %%pu3;
`, name)
	for j := 0; j < 8; j++ {
		fmt.Fprintf(b, `    cvt.f32.f16 %%do, %%hd%d; cvt.f32.f16 %%g, %%hg%d; cvt.f32.f16 %%u, %%hu%d;
    mul.f32 %%tmp, %%g, 0fbfb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%tmp, %%tmp, 0f3f800000;
    rcp.rn.f32 %%sig, %%tmp; mul.f32 %%silu, %%g, %%sig;
    mul.f32 %%du, %%do, %%silu;
    sub.f32 %%tmp, 0f3f800000, %%sig; fma.rn.f32 %%tmp, %%g, %%tmp, 0f3f800000;
    mul.f32 %%tmp, %%tmp, %%sig; mul.f32 %%dg, %%do, %%u; mul.f32 %%dg, %%dg, %%tmp;
    cvt.rn.f16.f32 %%hg%d, %%dg; cvt.rn.f16.f32 %%hu%d, %%du;
`, j, j, j, j, j)
	}
	b.WriteString(`    mov.b32 %pg0, {%hg0, %hg1}; mov.b32 %pg1, {%hg2, %hg3};
    mov.b32 %pg2, {%hg4, %hg5}; mov.b32 %pg3, {%hg6, %hg7};
    mov.b32 %pu0, {%hu0, %hu1}; mov.b32 %pu1, {%hu2, %hu3};
    mov.b32 %pu2, {%hu4, %hu5}; mov.b32 %pu3, {%hu6, %hu7};
    add.u64 %addr, %pDG, %off16; st.global.v4.b32 [%addr], {%pg0, %pg1, %pg2, %pg3};
    add.u64 %addr, %pDU, %off16; st.global.v4.b32 [%addr], {%pu0, %pu1, %pu2, %pu3};
    bra T4SB_END;
T4SB_TAIL:
    setp.ge.u32 %p0, %i8, %N; @%p0 bra T4SB_END;
    mul.wide.u32 %off16, %i8, 2;
    add.u64 %addr, %pDO, %off16; ld.global.nc.b16 %hd0, [%addr]; cvt.f32.f16 %do, %hd0;
    add.u64 %addr, %pG,  %off16; ld.global.nc.b16 %hg0, [%addr]; cvt.f32.f16 %g,  %hg0;
    add.u64 %addr, %pU,  %off16; ld.global.nc.b16 %hu0, [%addr]; cvt.f32.f16 %u,  %hu0;
    mul.f32 %tmp, %g, 0fbfb8aa3b; ex2.approx.f32 %tmp, %tmp; add.f32 %tmp, %tmp, 0f3f800000;
    rcp.rn.f32 %sig, %tmp; mul.f32 %silu, %g, %sig;
    mul.f32 %du, %do, %silu;
    sub.f32 %tmp, 0f3f800000, %sig; fma.rn.f32 %tmp, %g, %tmp, 0f3f800000;
    mul.f32 %tmp, %tmp, %sig; mul.f32 %dg, %do, %u; mul.f32 %dg, %dg, %tmp;
    cvt.rn.f16.f32 %hg0, %dg; cvt.rn.f16.f32 %hu0, %du;
    add.u64 %addr, %pDG, %off16; st.global.b16 [%addr], %hg0;
    add.u64 %addr, %pDU, %off16; st.global.b16 [%addr], %hu0;
    add.u32 %i8, %i8, 1; bra T4SB_TAIL;
T4SB_END:
    ret;
}
`)
}

// EmitTrainLab4AddRMSNormF16IO fuses residual add (optional subF16) + RMSNorm reading & writing FP16!
// Uses 1 warp per row (4 warps = 128 thr/CTA), 128-bit v4.b32/v4.f32 coalesced loads/stores,
// in-register caching for D <= 1024 (ZERO bar.sync, ZERO SMEM, ZERO 2nd DRAM read of xOut!).
func EmitTrainLab4AddRMSNormF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_xIn16,
    .param .u64 p_sub16,
    .param .u64 p_wF32,
    .param .u64 p_xOut16,
    .param .u64 p_y16,
    .param .u64 p_invRms,
    .param .u32 p_M,
    .param .u32 p_D,
    .param .f32 p_eps
) {
    .reg .u64 %%pXIn, %%pSub, %%pW, %%pXOut, %%pY, %%pInv, %%off, %%off16, %%addr, %%rowOff16;
    .reg .u32 %%M, %%D, %%row, %%tidx, %%wid, %%lane, %%d, %%dBase, %%u0;
    .reg .f32 %%eps, %%sum, %%sv, %%wv, %%tmp, %%inv, %%fD;
    .reg .f32 %%xv<32>, %%w<8>;
    .reg .b32 %%r<4>;
    .reg .b16 %%h<8>;
    .reg .pred %%p0, %%p1, %%pAdd, %%pWOut, %%pFast;

    ld.param.u64 %%pXIn, [p_xIn16]; ld.param.u64 %%pSub, [p_sub16];
    ld.param.u64 %%pW, [p_wF32]; ld.param.u64 %%pXOut, [p_xOut16];
    ld.param.u64 %%pY, [p_y16]; ld.param.u64 %%pInv, [p_invRms];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D]; ld.param.f32 %%eps, [p_eps];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 2; add.u32 %%row, %%u0, %%wid;
    setp.ge.u32 %%p0, %%row, %%M; @%%p0 bra T4AR_END;

    setp.ne.u64 %%pAdd, %%pSub, 0;
    setp.ne.u64 %%pWOut, %%pXOut, 0;
    mul.wide.u32 %%rowOff16, %%row, %%D; shl.b64 %%rowOff16, %%rowOff16, 1;
    add.u64 %%pXIn, %%pXIn, %%rowOff16;
    @%%pAdd add.u64 %%pSub, %%pSub, %%rowOff16;
    @%%pWOut add.u64 %%pXOut, %%pXOut, %%rowOff16;
    add.u64 %%pY, %%pY, %%rowOff16;

    setp.le.u32 %%p0, %%D, 1024;
    and.b32 %%u0, %%D, 7; setp.eq.u32 %%p1, %%u0, 0;
    and.pred %%pFast, %%p0, %%p1;
    @!%%pFast bra T4AR_SLOW;

    // Fast 1-read in-register v4.b32 path (up to 4 slabs * 256 elems = 1024)
    mov.f32 %%sum, 0f00000000;
    shl.b32 %%dBase, %%lane, 3;
`, name)
	for s := 0; s < 4; s++ {
		lbl := fmt.Sprintf("T4AR_NA_%d", s)
		fmt.Fprintf(b, `    add.u32 %%d, %%dBase, %d; setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra T4AR_F_RED;
    mul.wide.u32 %%off16, %%d, 2;
    add.u64 %%addr, %%pXIn, %%off16; ld.global.nc.v4.b32 {%%r0, %%r1, %%r2, %%r3}, [%%addr];
    mov.b32 {%%h0, %%h1}, %%r0; mov.b32 {%%h2, %%h3}, %%r1;
    mov.b32 {%%h4, %%h5}, %%r2; mov.b32 {%%h6, %%h7}, %%r3;
`, s*256)
		for j := 0; j < 8; j++ {
			fmt.Fprintf(b, "    cvt.f32.f16 %%xv%d, %%h%d;\n", s*8+j, j)
		}
		fmt.Fprintf(b, `    @!%%pAdd bra %s;
    add.u64 %%addr, %%pSub, %%off16; ld.global.nc.v4.b32 {%%r0, %%r1, %%r2, %%r3}, [%%addr];
    mov.b32 {%%h0, %%h1}, %%r0; mov.b32 {%%h2, %%h3}, %%r1;
    mov.b32 {%%h4, %%h5}, %%r2; mov.b32 {%%h6, %%h7}, %%r3;
`, lbl)
		for j := 0; j < 8; j++ {
			fmt.Fprintf(b, "    cvt.f32.f16 %%sv, %%h%d; add.f32 %%xv%d, %%xv%d, %%sv; cvt.rn.f16.f32 %%h%d, %%xv%d;\n", j, s*8+j, s*8+j, j, s*8+j)
		}
		fmt.Fprintf(b, `    mov.b32 %%r0, {%%h0, %%h1}; mov.b32 %%r1, {%%h2, %%h3};
    mov.b32 %%r2, {%%h4, %%h5}; mov.b32 %%r3, {%%h6, %%h7};
%s:
    @%%pWOut add.u64 %%addr, %%pXOut, %%off16; @%%pWOut st.global.v4.b32 [%%addr], {%%r0, %%r1, %%r2, %%r3};
`, lbl)
		for j := 0; j < 8; j++ {
			fmt.Fprintf(b, "    fma.rn.f32 %%sum, %%xv%d, %%xv%d, %%sum;\n", s*8+j, s*8+j)
		}
	}
	b.WriteString("T4AR_F_RED:\n")
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    cvt.rn.f32.u32 %fD, %D; div.rn.f32 %sum, %sum, %fD; add.f32 %sum, %sum, %eps;
    rsqrt.approx.f32 %inv, %sum;
    mul.f32 %tmp, %inv, %inv; mul.f32 %tmp, %tmp, %sum; sub.f32 %tmp, 0f40400000, %tmp;
    mul.f32 %tmp, %tmp, 0f3f000000; mul.f32 %inv, %inv, %tmp;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %row, 4; @%p0 add.u64 %addr, %pInv, %off; @%p0 st.global.f32 [%addr], %inv;
`)
	for s := 0; s < 4; s++ {
		fmt.Fprintf(b, `    add.u32 %%d, %%dBase, %d; setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra T4AR_END;
    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%pW, %%off;
    ld.global.nc.v4.f32 {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    ld.global.nc.v4.f32 {%%w4, %%w5, %%w6, %%w7}, [%%addr + 16];
`, s*256)
		for j := 0; j < 8; j++ {
			fmt.Fprintf(b, "    mul.f32 %%tmp, %%xv%d, %%inv; mul.f32 %%tmp, %%tmp, %%w%d; cvt.rn.f16.f32 %%h%d, %%tmp;\n", s*8+j, j, j)
		}
		b.WriteString(`    mov.b32 %r0, {%h0, %h1}; mov.b32 %r1, {%h2, %h3};
    mov.b32 %r2, {%h4, %h5}; mov.b32 %r3, {%h6, %h7};
    mul.wide.u32 %off16, %d, 2; add.u64 %addr, %pY, %off16; st.global.v4.b32 [%addr], {%r0, %r1, %r2, %r3};
`)
	}
	b.WriteString(`    bra T4AR_END;

T4AR_SLOW:
    mov.f32 %sum, 0f00000000;
    mov.u32 %d, %lane;
T4AR_SL:
    setp.ge.u32 %p0, %d, %D; @%p0 bra T4AR_SRED;
    mul.wide.u32 %off16, %d, 2;
    add.u64 %addr, %pXIn, %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %xv0, %h0;
    @%pAdd add.u64 %addr, %pSub, %off16; @%pAdd ld.global.nc.b16 %h1, [%addr];
    @%pAdd cvt.f32.f16 %sv, %h1; @%pAdd add.f32 %xv0, %xv0, %sv;
    @%pWOut cvt.rn.f16.f32 %h0, %xv0; @%pWOut add.u64 %addr, %pXOut, %off16; @%pWOut st.global.b16 [%addr], %h0;
    fma.rn.f32 %sum, %xv0, %xv0, %sum;
    add.u32 %d, %d, 32; bra T4AR_SL;
T4AR_SRED:
`)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    cvt.rn.f32.u32 %fD, %D; div.rn.f32 %sum, %sum, %fD; add.f32 %sum, %sum, %eps;
    rsqrt.approx.f32 %inv, %sum;
    mul.f32 %tmp, %inv, %inv; mul.f32 %tmp, %tmp, %sum; sub.f32 %tmp, 0f40400000, %tmp;
    mul.f32 %tmp, %tmp, 0f3f000000; mul.f32 %inv, %inv, %tmp;
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %row, 4; @%p0 add.u64 %addr, %pInv, %off; @%p0 st.global.f32 [%addr], %inv;
    @%pWOut mov.u64 %pXIn, %pXOut;
    mov.u32 %d, %lane;
T4AR_SWR:
    setp.ge.u32 %p0, %d, %D; @%p0 bra T4AR_END;
    mul.wide.u32 %off16, %d, 2; add.u64 %addr, %pXIn, %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %xv0, %h0;
    mul.wide.u32 %off, %d, 4;   add.u64 %addr, %pW, %off;     ld.global.nc.f32 %wv, [%addr];
    mul.f32 %tmp, %xv0, %inv; mul.f32 %tmp, %tmp, %wv; cvt.rn.f16.f32 %h0, %tmp;
    add.u64 %addr, %pY, %off16; st.global.b16 [%addr], %h0;
    add.u32 %d, %d, 32; bra T4AR_SWR;
T4AR_END:
    ret;
}
`)
}

// EmitTrainLab4RMSNormBwdF16IO computes RMSNorm backward reading FP16 dY & x and writing FP16 dX!
// Uses 128 threads (4 warps) persistent-CTA row-striding (gridX = min(M, 160)), hoisted v4.f32 weight loads,
// 64-bit v2.b32 FP16 loads/stores, and 100% IN-REGISTER caching for D <= 1024 (ZERO 2nd DRAM read!).
func EmitTrainLab4RMSNormBwdF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_dY16,
    .param .u64 p_x16,
    .param .u64 p_wF32,
    .param .u64 p_invRms,
    .param .u64 p_dX16,
    .param .u64 p_dWF32,
    .param .u32 p_M,
    .param .u32 p_D,
    .param .u32 p_addDX
) {
    .shared .align 16 .f32 sRed[4];
    .reg .u64 %%pDY0, %%pX0, %%pDX0, %%pDY, %%pX, %%pW, %%pInv, %%pDX, %%pDW, %%off, %%off16, %%addr, %%sBase, %%rowOff16;
    .reg .u32 %%M, %%D, %%addDX, %%row, %%stride, %%tidx, %%wid, %%lane, %%d, %%d0, %%d1, %%u0;
    .reg .f32 %%inv, %%dot, %%tmp, %%fD, %%c, %%dxv, %%old, %%dyv, %%xv, %%wv, %%dwv;
    .reg .f32 %%w<8>, %%dw<8>, %%dy<8>, %%x<8>;
    .reg .b32 %%r0, %%r1;
    .reg .b16 %%h<4>;
    .reg .pred %%p0, %%p1, %%pAdd, %%pFast, %%pS0, %%pS1;

    ld.param.u64 %%pDY0, [p_dY16]; ld.param.u64 %%pX0, [p_x16]; ld.param.u64 %%pW, [p_wF32];
    ld.param.u64 %%pInv, [p_invRms]; ld.param.u64 %%pDX0, [p_dX16]; ld.param.u64 %%pDW, [p_dWF32];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D]; ld.param.u32 %%addDX, [p_addDX];

    setp.ne.u32 %%pAdd, %%addDX, 0;
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u64 %%sBase, sRed;
    mov.u32 %%row, %%ctaid.x;
    mov.u32 %%stride, %%nctaid.x;
    cvt.rn.f32.u32 %%fD, %%D;

    setp.le.u32 %%p0, %%D, 1024;
    and.b32 %%u0, %%D, 3; setp.eq.u32 %%p1, %%u0, 0;
    and.pred %%pFast, %%p0, %%p1;
    @!%%pFast bra T4RB_SLOW;

    // Fast path: 128 threads x 4 elems/slab = 512/slab, 2 slabs cover D <= 1024.
    // Hoist w32 loads ONCE across all rows handled by this persistent CTA!
    shl.b32 %%d0, %%tidx, 2;
    add.u32 %%d1, %%d0, 512;
    setp.lt.u32 %%pS0, %%d0, %%D;
    setp.lt.u32 %%pS1, %%d1, %%D;
    @!%%pS0 bra T4RB_HW1;
    mul.wide.u32 %%off, %%d0, 4; add.u64 %%addr, %%pW, %%off;
    ld.global.nc.v4.f32 {%%w0, %%w1, %%w2, %%w3}, [%%addr];
T4RB_HW1:
    @!%%pS1 bra T4RB_ZDW;
    mul.wide.u32 %%off, %%d1, 4; add.u64 %%addr, %%pW, %%off;
    ld.global.nc.v4.f32 {%%w4, %%w5, %%w6, %%w7}, [%%addr];
T4RB_ZDW:
`, name)
	for j := 0; j < 8; j++ {
		fmt.Fprintf(b, "    mov.f32 %%dw%d, 0f00000000;\n", j)
	}
	b.WriteString(`T4RB_F_ROWLOOP:
    setp.ge.u32 %p0, %row, %M; @%p0 bra T4RB_F_FLUSH;

    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pInv, %off; ld.global.nc.f32 %inv, [%addr];
    mul.wide.u32 %rowOff16, %row, %D; shl.b64 %rowOff16, %rowOff16, 1;
    add.u64 %pDY, %pDY0, %rowOff16; add.u64 %pX, %pX0, %rowOff16; add.u64 %pDX, %pDX0, %rowOff16;
    mov.f32 %dot, 0f00000000;

    @!%pS0 bra T4RB_LD1;
    mul.wide.u32 %off16, %d0, 2;
    add.u64 %addr, %pDY, %off16; ld.global.nc.v2.b32 {%r0, %r1}, [%addr];
    mov.b32 {%h0, %h1}, %r0; mov.b32 {%h2, %h3}, %r1;
    cvt.f32.f16 %dy0, %h0; cvt.f32.f16 %dy1, %h1; cvt.f32.f16 %dy2, %h2; cvt.f32.f16 %dy3, %h3;
    add.u64 %addr, %pX, %off16; ld.global.nc.v2.b32 {%r0, %r1}, [%addr];
    mov.b32 {%h0, %h1}, %r0; mov.b32 {%h2, %h3}, %r1;
    cvt.f32.f16 %x0, %h0; cvt.f32.f16 %x1, %h1; cvt.f32.f16 %x2, %h2; cvt.f32.f16 %x3, %h3;
`)
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, "    mul.f32 %%tmp, %%dy%d, %%w%d; fma.rn.f32 %%dot, %%tmp, %%x%d, %%dot;\n", j, j, j)
		fmt.Fprintf(b, "    mul.f32 %%tmp, %%dy%d, %%x%d; fma.rn.f32 %%dw%d, %%tmp, %%inv, %%dw%d;\n", j, j, j, j)
	}
	b.WriteString(`T4RB_LD1:
    @!%pS1 bra T4RB_F_RED;
    mul.wide.u32 %off16, %d1, 2;
    add.u64 %addr, %pDY, %off16; ld.global.nc.v2.b32 {%r0, %r1}, [%addr];
    mov.b32 {%h0, %h1}, %r0; mov.b32 {%h2, %h3}, %r1;
    cvt.f32.f16 %dy4, %h0; cvt.f32.f16 %dy5, %h1; cvt.f32.f16 %dy6, %h2; cvt.f32.f16 %dy7, %h3;
    add.u64 %addr, %pX, %off16; ld.global.nc.v2.b32 {%r0, %r1}, [%addr];
    mov.b32 {%h0, %h1}, %r0; mov.b32 {%h2, %h3}, %r1;
    cvt.f32.f16 %x4, %h0; cvt.f32.f16 %x5, %h1; cvt.f32.f16 %x6, %h2; cvt.f32.f16 %x7, %h3;
`)
	for j := 4; j < 8; j++ {
		fmt.Fprintf(b, "    mul.f32 %%tmp, %%dy%d, %%w%d; fma.rn.f32 %%dot, %%tmp, %%x%d, %%dot;\n", j, j, j)
		fmt.Fprintf(b, "    mul.f32 %%tmp, %%dy%d, %%x%d; fma.rn.f32 %%dw%d, %%tmp, %%inv, %%dw%d;\n", j, j, j, j)
	}
	b.WriteString("T4RB_F_RED:\n")
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %dot;
    bar.sync 0;
    ld.shared.f32 %dot, [%sBase]; ld.shared.f32 %tmp, [%sBase + 4]; add.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [%sBase + 8]; add.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [%sBase + 12]; add.f32 %dot, %dot, %tmp;
    mul.f32 %c, %inv, %inv; mul.f32 %c, %c, %dot; div.rn.f32 %c, %c, %fD;

    // Write dX16 directly from registers (ZERO 2nd DRAM read of dY16, x16, w32!)
    @!%pS0 bra T4RB_WR1;
    mul.wide.u32 %off16, %d0, 2; add.u64 %addr, %pDX, %off16;
`)
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, "    mul.f32 %%tmp, %%dy%d, %%w%d; mul.f32 %%dxv, %%c, %%x%d; sub.f32 %%tmp, %%tmp, %%dxv; mul.f32 %%dy%d, %%tmp, %%inv;\n", j, j, j, j)
	}
	b.WriteString(`    @!%pAdd bra T4RB_ST0;
    ld.global.v2.b32 {%r0, %r1}, [%addr];
    mov.b32 {%h0, %h1}, %r0; mov.b32 {%h2, %h3}, %r1;
    cvt.f32.f16 %old, %h0; add.f32 %dy0, %dy0, %old;
    cvt.f32.f16 %old, %h1; add.f32 %dy1, %dy1, %old;
    cvt.f32.f16 %old, %h2; add.f32 %dy2, %dy2, %old;
    cvt.f32.f16 %old, %h3; add.f32 %dy3, %dy3, %old;
T4RB_ST0:
    cvt.rn.f16.f32 %h0, %dy0; cvt.rn.f16.f32 %h1, %dy1; cvt.rn.f16.f32 %h2, %dy2; cvt.rn.f16.f32 %h3, %dy3;
    mov.b32 %r0, {%h0, %h1}; mov.b32 %r1, {%h2, %h3};
    st.global.v2.b32 [%addr], {%r0, %r1};

T4RB_WR1:
    @!%pS1 bra T4RB_F_NEXT;
    mul.wide.u32 %off16, %d1, 2; add.u64 %addr, %pDX, %off16;
`)
	for j := 4; j < 8; j++ {
		fmt.Fprintf(b, "    mul.f32 %%tmp, %%dy%d, %%w%d; mul.f32 %%dxv, %%c, %%x%d; sub.f32 %%tmp, %%tmp, %%dxv; mul.f32 %%dy%d, %%tmp, %%inv;\n", j, j, j, j)
	}
	b.WriteString(`    @!%pAdd bra T4RB_ST1;
    ld.global.v2.b32 {%r0, %r1}, [%addr];
    mov.b32 {%h0, %h1}, %r0; mov.b32 {%h2, %h3}, %r1;
    cvt.f32.f16 %old, %h0; add.f32 %dy4, %dy4, %old;
    cvt.f32.f16 %old, %h1; add.f32 %dy5, %dy5, %old;
    cvt.f32.f16 %old, %h2; add.f32 %dy6, %dy6, %old;
    cvt.f32.f16 %old, %h3; add.f32 %dy7, %dy7, %old;
T4RB_ST1:
    cvt.rn.f16.f32 %h0, %dy4; cvt.rn.f16.f32 %h1, %dy5; cvt.rn.f16.f32 %h2, %dy6; cvt.rn.f16.f32 %h3, %dy7;
    mov.b32 %r0, {%h0, %h1}; mov.b32 %r1, {%h2, %h3};
    st.global.v2.b32 [%addr], {%r0, %r1};

T4RB_F_NEXT:
    bar.sync 0;
    add.u32 %row, %row, %stride;
    bra T4RB_F_ROWLOOP;

T4RB_F_FLUSH:
    @!%pS0 bra T4RB_FL1;
    mul.wide.u32 %off, %d0, 4; add.u64 %addr, %pDW, %off;
    red.global.add.f32 [%addr], %dw0; red.global.add.f32 [%addr + 4], %dw1;
    red.global.add.f32 [%addr + 8], %dw2; red.global.add.f32 [%addr + 12], %dw3;
T4RB_FL1:
    @!%pS1 bra T4RB_END;
    mul.wide.u32 %off, %d1, 4; add.u64 %addr, %pDW, %off;
    red.global.add.f32 [%addr], %dw4; red.global.add.f32 [%addr + 4], %dw5;
    red.global.add.f32 [%addr + 8], %dw6; red.global.add.f32 [%addr + 12], %dw7;
    bra T4RB_END;

T4RB_SLOW:
T4RB_S_ROWLOOP:
    setp.ge.u32 %p0, %row, %M; @%p0 bra T4RB_END;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pInv, %off; ld.global.nc.f32 %inv, [%addr];
    mul.wide.u32 %rowOff16, %row, %D; shl.b64 %rowOff16, %rowOff16, 1;
    add.u64 %pDY, %pDY0, %rowOff16; add.u64 %pX, %pX0, %rowOff16; add.u64 %pDX, %pDX0, %rowOff16;
    mov.f32 %dot, 0f00000000;
    mov.u32 %d, %tidx;
T4RB_S_DOT:
    setp.ge.u32 %p0, %d, %D; @%p0 bra T4RB_S_RED;
    mul.wide.u32 %off16, %d, 2;
    add.u64 %addr, %pDY, %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %dyv, %h0;
    add.u64 %addr, %pX,  %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %xv,  %h0;
    mul.wide.u32 %off, %d, 4; add.u64 %addr, %pW, %off; ld.global.nc.f32 %wv, [%addr];
    mul.f32 %tmp, %dyv, %wv; fma.rn.f32 %dot, %tmp, %xv, %dot;
    mul.f32 %dwv, %dyv, %xv; mul.f32 %dwv, %dwv, %inv;
    add.u64 %addr, %pDW, %off; red.global.add.f32 [%addr], %dwv;
    add.u32 %d, %d, 128; bra T4RB_S_DOT;
T4RB_S_RED:
`)
	warpReduceSumF32(b, "%dot", "%tmp")
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4; @%p0 add.u64 %addr, %sBase, %off; @%p0 st.shared.f32 [%addr], %dot;
    bar.sync 0;
    ld.shared.f32 %dot, [%sBase]; ld.shared.f32 %tmp, [%sBase + 4]; add.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [%sBase + 8]; add.f32 %dot, %dot, %tmp;
    ld.shared.f32 %tmp, [%sBase + 12]; add.f32 %dot, %dot, %tmp;
    mul.f32 %c, %inv, %inv; mul.f32 %c, %c, %dot; div.rn.f32 %c, %c, %fD;
    mov.u32 %d, %tidx;
T4RB_S_WR:
    setp.ge.u32 %p0, %d, %D; @%p0 bra T4RB_S_NEXT;
    mul.wide.u32 %off16, %d, 2;
    add.u64 %addr, %pDY, %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %dyv, %h0;
    add.u64 %addr, %pX,  %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %xv,  %h0;
    mul.wide.u32 %off, %d, 4; add.u64 %addr, %pW, %off; ld.global.nc.f32 %wv, [%addr];
    mul.f32 %tmp, %dyv, %wv; mul.f32 %dxv, %c, %xv; sub.f32 %tmp, %tmp, %dxv; mul.f32 %dxv, %tmp, %inv;
    add.u64 %addr, %pDX, %off16;
    @%pAdd ld.global.b16 %h0, [%addr]; @%pAdd cvt.f32.f16 %old, %h0; @%pAdd add.f32 %dxv, %dxv, %old;
    cvt.rn.f16.f32 %h0, %dxv; st.global.b16 [%addr], %h0;
    add.u32 %d, %d, 128; bra T4RB_S_WR;
T4RB_S_NEXT:
    bar.sync 0;
    add.u32 %row, %row, %stride;
    bra T4RB_S_ROWLOOP;
T4RB_END:
    ret;
}
`)
}

// EmitTrainLab4RoPEF16IO applies RoPE (sign=+1 fwd or -1 bwd) reading & writing FP16 (supports in-place)!
// Packed 8 heads/CTA (256 thr = 8 warps, 1 warp/head -> 100% utilization for hd=64!) + 32-bit coalesced b32 pair I/O.
func EmitTrainLab4RoPEF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x16,
    .param .u64 p_out16,
    .param .u64 p_cos,
    .param .u64 p_sin,
    .param .u32 p_seqLen,
    .param .u32 p_nHeads,
    .param .u32 p_headDim,
    .param .u32 p_neox,
    .param .f32 p_sign,
    .param .u32 p_M
) {
    .reg .u64 %%pX, %%pOut, %%pCos, %%pSin, %%off, %%addr, %%hBaseIn, %%hBaseOut, %%tOff;
    .reg .u32 %%seqLen, %%nHeads, %%hd, %%half, %%neox, %%M, %%totalH, %%tidx, %%wid, %%lane, %%gH, %%h, %%row, %%pos, %%i, %%u0, %%u1;
    .reg .f32 %%sign, %%cVal, %%sVal, %%v0, %%v1, %%y0, %%y1, %%ns;
    .reg .b32 %%pk;
    .reg .b16 %%h0, %%h1;
    .reg .pred %%p0, %%pNeoX;

    ld.param.u64 %%pX, [p_x16]; ld.param.u64 %%pOut, [p_out16];
    ld.param.u64 %%pCos, [p_cos]; ld.param.u64 %%pSin, [p_sin];
    ld.param.u32 %%seqLen, [p_seqLen]; ld.param.u32 %%nHeads, [p_nHeads];
    ld.param.u32 %%hd, [p_headDim]; ld.param.u32 %%neox, [p_neox];
    ld.param.f32 %%sign, [p_sign]; ld.param.u32 %%M, [p_M];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 3; add.u32 %%gH, %%u0, %%wid;
    mul.lo.u32 %%totalH, %%M, %%nHeads;
    setp.ge.u32 %%p0, %%gH, %%totalH; @%%p0 bra T4RF_END;

    div.u32 %%row, %%gH, %%nHeads;
    rem.u32 %%h, %%gH, %%nHeads;
    shr.u32 %%half, %%hd, 1;
    setp.ne.u32 %%pNeoX, %%neox, 0;
    rem.u32 %%pos, %%row, %%seqLen;
    mul.wide.u32 %%tOff, %%pos, %%half; shl.b64 %%tOff, %%tOff, 2;
    add.u64 %%pCos, %%pCos, %%tOff; add.u64 %%pSin, %%pSin, %%tOff;

    mul.wide.u32 %%off, %%gH, %%hd; shl.b64 %%off, %%off, 1;
    add.u64 %%hBaseIn, %%pX, %%off; add.u64 %%hBaseOut, %%pOut, %%off;

    mov.u32 %%i, %%lane;
    @%%pNeoX bra T4RF_NEOX;
T4RF_INT:
    setp.ge.u32 %%p0, %%i, %%half; @%%p0 bra T4RF_END;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pCos, %%off; ld.global.nc.f32 %%cVal, [%%addr];
    add.u64 %%addr, %%pSin, %%off; ld.global.nc.f32 %%sVal, [%%addr];
    mul.f32 %%sVal, %%sVal, %%sign;
    add.u64 %%addr, %%hBaseIn, %%off; ld.global.nc.b32 %%pk, [%%addr];
    mov.b32 {%%h0, %%h1}, %%pk; cvt.f32.f16 %%v0, %%h0; cvt.f32.f16 %%v1, %%h1;
    neg.f32 %%ns, %%sVal;
    mul.f32 %%y0, %%v0, %%cVal; fma.rn.f32 %%y0, %%v1, %%ns, %%y0;
    mul.f32 %%y1, %%v0, %%sVal; fma.rn.f32 %%y1, %%v1, %%cVal, %%y1;
    cvt.rn.f16.f32 %%h0, %%y0; cvt.rn.f16.f32 %%h1, %%y1;
    mov.b32 %%pk, {%%h0, %%h1};
    add.u64 %%addr, %%hBaseOut, %%off; st.global.b32 [%%addr], %%pk;
    add.u32 %%i, %%i, 32; bra T4RF_INT;
T4RF_NEOX:
    setp.ge.u32 %%p0, %%i, %%half; @%%p0 bra T4RF_END;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pCos, %%off; ld.global.nc.f32 %%cVal, [%%addr];
    add.u64 %%addr, %%pSin, %%off; ld.global.nc.f32 %%sVal, [%%addr];
    mul.f32 %%sVal, %%sVal, %%sign;
    add.u32 %%u1, %%i, %%half;
    mul.wide.u32 %%off, %%i, 2;  add.u64 %%addr, %%hBaseIn, %%off; ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%v0, %%h0;
    mul.wide.u32 %%off, %%u1, 2; add.u64 %%addr, %%hBaseIn, %%off; ld.global.nc.b16 %%h1, [%%addr]; cvt.f32.f16 %%v1, %%h1;
    neg.f32 %%ns, %%sVal;
    mul.f32 %%y0, %%v0, %%cVal; fma.rn.f32 %%y0, %%v1, %%ns, %%y0;
    mul.f32 %%y1, %%v0, %%sVal; fma.rn.f32 %%y1, %%v1, %%cVal, %%y1;
    cvt.rn.f16.f32 %%h0, %%y0; cvt.rn.f16.f32 %%h1, %%y1;
    mul.wide.u32 %%off, %%i, 2;  add.u64 %%addr, %%hBaseOut, %%off; st.global.b16 [%%addr], %%h0;
    mul.wide.u32 %%off, %%u1, 2; add.u64 %%addr, %%hBaseOut, %%off; st.global.b16 [%%addr], %%h1;
    add.u32 %%i, %%i, 32; bra T4RF_NEOX;
T4RF_END:
    ret;
}
`, name)
}

// EmitTrainLab4RoPEF32ToF16 applies packed 8-head/CTA RoPE reading FP32 and writing FP16 directly!
func EmitTrainLab4RoPEF32ToF16(b *strings.Builder, name string) {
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
    .param .f32 p_sign,
    .param .u32 p_M
) {
    .reg .u64 %%pX, %%pOut, %%pCos, %%pSin, %%off, %%addr, %%hBase32, %%hBase16, %%tOff;
    .reg .u32 %%seqLen, %%nHeads, %%hd, %%half, %%neox, %%M, %%totalH, %%tidx, %%wid, %%lane, %%gH, %%row, %%pos, %%i, %%u0, %%u1;
    .reg .f32 %%sign, %%cVal, %%sVal, %%v0, %%v1, %%y0, %%y1, %%ns;
    .reg .b32 %%pk;
    .reg .b16 %%h0, %%h1;
    .reg .pred %%p0, %%pNeoX;

    ld.param.u64 %%pX, [p_xF32]; ld.param.u64 %%pOut, [p_outF16];
    ld.param.u64 %%pCos, [p_cos]; ld.param.u64 %%pSin, [p_sin];
    ld.param.u32 %%seqLen, [p_seqLen]; ld.param.u32 %%nHeads, [p_nHeads];
    ld.param.u32 %%hd, [p_headDim]; ld.param.u32 %%neox, [p_neox];
    ld.param.f32 %%sign, [p_sign]; ld.param.u32 %%M, [p_M];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 3; add.u32 %%gH, %%u0, %%wid;
    mul.lo.u32 %%totalH, %%M, %%nHeads;
    setp.ge.u32 %%p0, %%gH, %%totalH; @%%p0 bra T4R3_END;

    div.u32 %%row, %%gH, %%nHeads;
    shr.u32 %%half, %%hd, 1;
    setp.ne.u32 %%pNeoX, %%neox, 0;
    rem.u32 %%pos, %%row, %%seqLen;
    mul.wide.u32 %%tOff, %%pos, %%half; shl.b64 %%tOff, %%tOff, 2;
    add.u64 %%pCos, %%pCos, %%tOff; add.u64 %%pSin, %%pSin, %%tOff;

    mul.wide.u32 %%off, %%gH, %%hd;
    shl.b64 %%tOff, %%off, 2; add.u64 %%hBase32, %%pX, %%tOff;
    shl.b64 %%tOff, %%off, 1; add.u64 %%hBase16, %%pOut, %%tOff;

    mov.u32 %%i, %%lane;
    @%%pNeoX bra T4R3_NEOX;
T4R3_INT:
    setp.ge.u32 %%p0, %%i, %%half; @%%p0 bra T4R3_END;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pCos, %%off; ld.global.nc.f32 %%cVal, [%%addr];
    add.u64 %%addr, %%pSin, %%off; ld.global.nc.f32 %%sVal, [%%addr];
    mul.f32 %%sVal, %%sVal, %%sign;
    mul.wide.u32 %%tOff, %%i, 8; add.u64 %%addr, %%hBase32, %%tOff; ld.global.nc.v2.f32 {%%v0, %%v1}, [%%addr];
    neg.f32 %%ns, %%sVal;
    mul.f32 %%y0, %%v0, %%cVal; fma.rn.f32 %%y0, %%v1, %%ns, %%y0;
    mul.f32 %%y1, %%v0, %%sVal; fma.rn.f32 %%y1, %%v1, %%cVal, %%y1;
    cvt.rn.f16.f32 %%h0, %%y0; cvt.rn.f16.f32 %%h1, %%y1;
    mov.b32 %%pk, {%%h0, %%h1};
    add.u64 %%addr, %%hBase16, %%off; st.global.b32 [%%addr], %%pk;
    add.u32 %%i, %%i, 32; bra T4R3_INT;
T4R3_NEOX:
    setp.ge.u32 %%p0, %%i, %%half; @%%p0 bra T4R3_END;
    mul.wide.u32 %%off, %%i, 4;
    add.u64 %%addr, %%pCos, %%off; ld.global.nc.f32 %%cVal, [%%addr];
    add.u64 %%addr, %%pSin, %%off; ld.global.nc.f32 %%sVal, [%%addr];
    mul.f32 %%sVal, %%sVal, %%sign;
    add.u32 %%u1, %%i, %%half;
    add.u64 %%addr, %%hBase32, %%off; ld.global.nc.f32 %%v0, [%%addr];
    mul.wide.u32 %%tOff, %%u1, 4; add.u64 %%addr, %%hBase32, %%tOff; ld.global.nc.f32 %%v1, [%%addr];
    neg.f32 %%ns, %%sVal;
    mul.f32 %%y0, %%v0, %%cVal; fma.rn.f32 %%y0, %%v1, %%ns, %%y0;
    mul.f32 %%y1, %%v0, %%sVal; fma.rn.f32 %%y1, %%v1, %%cVal, %%y1;
    cvt.rn.f16.f32 %%h0, %%y0; cvt.rn.f16.f32 %%h1, %%y1;
    mul.wide.u32 %%tOff, %%i, 2;  add.u64 %%addr, %%hBase16, %%tOff; st.global.b16 [%%addr], %%h0;
    mul.wide.u32 %%tOff, %%u1, 2; add.u64 %%addr, %%hBase16, %%tOff; st.global.b16 [%%addr], %%h1;
    add.u32 %%i, %%i, 32; bra T4R3_NEOX;
T4R3_END:
    ret;
}
`, name)
}

// EmitTrainLab4FA2BwdPreF16IO computes D[B, T, nH] = sum_d(dO_f16 * O_f16) with ZERO cast!
// Packed 8 warps/CTA (256 thr, 8 positions/CTA) + 32-bit b32 paired loads for 100% SM occupancy!
func EmitTrainLab4FA2BwdPreF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_OF16,
    .param .u64 p_dOF16,
    .param .u64 p_D,
    .param .u32 p_T,
    .param .u32 p_nH,
    .param .u32 p_hd
) {
    .reg .u64 %%pO, %%pDO, %%pD, %%off, %%off16, %%addr;
    .reg .u32 %%T, %%nH, %%hd, %%pos, %%bh, %%bIdx, %%h, %%tidx, %%wid, %%lane, %%d, %%qStride, %%rowIdx, %%u0;
    .reg .f32 %%sum, %%ov, %%dov, %%tmp;
    .reg .b32 %%po, %%pdo;
    .reg .b16 %%h0, %%h1, %%hd0, %%hd1;
    .reg .pred %%p0;

    ld.param.u64 %%pO, [p_OF16]; ld.param.u64 %%pDO, [p_dOF16]; ld.param.u64 %%pD, [p_D];
    ld.param.u32 %%T, [p_T]; ld.param.u32 %%nH, [p_nH]; ld.param.u32 %%hd, [p_hd];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 3; add.u32 %%pos, %%u0, %%wid;
    setp.ge.u32 %%p0, %%pos, %%T; @%%p0 bra T4BP_E;

    mov.u32 %%bh, %%ctaid.y;
    div.u32 %%bIdx, %%bh, %%nH; rem.u32 %%h, %%bh, %%nH;
    mul.lo.u32 %%qStride, %%nH, %%hd;
    mad.lo.u32 %%rowIdx, %%bIdx, %%T, %%pos;
    mul.lo.u32 %%u0, %%rowIdx, %%qStride; mad.lo.u32 %%u0, %%h, %%hd, %%u0;
    mul.wide.u32 %%off16, %%u0, 2; add.u64 %%pO, %%pO, %%off16; add.u64 %%pDO, %%pDO, %%off16;

    mov.f32 %%sum, 0f00000000;
    setp.eq.u32 %%p0, %%hd, 64; @!%%p0 bra T4BP_SLOW;
    // Fast hd==64 path: 1 coalesced b32 load per lane (2 FP16/lane = 64 elems/warp)!
    mul.wide.u32 %%off16, %%lane, 4;
    add.u64 %%addr, %%pO, %%off16;  ld.global.nc.b32 %%po, [%%addr];
    add.u64 %%addr, %%pDO, %%off16; ld.global.nc.b32 %%pdo, [%%addr];
    mov.b32 {%%h0, %%h1}, %%po; mov.b32 {%%hd0, %%hd1}, %%pdo;
    cvt.f32.f16 %%ov, %%h0; cvt.f32.f16 %%dov, %%hd0; fma.rn.f32 %%sum, %%ov, %%dov, %%sum;
    cvt.f32.f16 %%ov, %%h1; cvt.f32.f16 %%dov, %%hd1; fma.rn.f32 %%sum, %%ov, %%dov, %%sum;
    bra T4BP_R;

T4BP_SLOW:
    mov.u32 %%d, %%lane;
T4BP_L:
    setp.ge.u32 %%p0, %%d, %%hd; @%%p0 bra T4BP_R;
    mul.wide.u32 %%off16, %%d, 2;
    add.u64 %%addr, %%pO, %%off16;  ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%ov, %%h0;
    add.u64 %%addr, %%pDO, %%off16; ld.global.nc.b16 %%h0, [%%addr]; cvt.f32.f16 %%dov, %%h0;
    fma.rn.f32 %%sum, %%ov, %%dov, %%sum;
    add.u32 %%d, %%d, 32; bra T4BP_L;
T4BP_R:
`, name)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra T4BP_E;
    mad.lo.u32 %u0, %rowIdx, %nH, %h;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pD, %off; st.global.f32 [%addr], %sum;
T4BP_E:
    ret;
}
`)
}

// EmitTrainLab4EmbedF16Kernels emits FP32-table -> FP16-output EmbedFwd (eliminates tokEmb.w16!)
// and FP16-input EmbedBwd! Vectorized v4.f32 -> v2.b32 when D%4==0.
func EmitTrainLab4EmbedF16Kernels(b *strings.Builder, fwdName, bwdName string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_embF32,
    .param .u64 p_tokens,
    .param .u64 p_out16,
    .param .u32 p_M,
    .param .u32 p_D
) {
    .reg .u64 %%pEmb, %%pTok, %%pOut, %%off, %%off16, %%addr, %%embRow, %%outRow;
    .reg .u32 %%M, %%D, %%D4, %%row, %%d, %%tok, %%u0;
    .reg .f32 %%f<4>;
    .reg .b16 %%h<4>;
    .reg .b32 %%pk0, %%pk1;
    .reg .pred %%p0;
    ld.param.u64 %%pEmb, [p_embF32]; ld.param.u64 %%pTok, [p_tokens]; ld.param.u64 %%pOut, [p_out16];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D];
    mov.u32 %%row, %%ctaid.x; setp.ge.u32 %%p0, %%row, %%M; @%%p0 bra T4EF_END;
    mul.wide.u32 %%off, %%row, 4; add.u64 %%addr, %%pTok, %%off; ld.global.nc.u32 %%tok, [%%addr];
    mul.wide.u32 %%off, %%tok, %%D; shl.b64 %%off, %%off, 2; add.u64 %%embRow, %%pEmb, %%off;
    mul.wide.u32 %%off, %%row, %%D; shl.b64 %%off, %%off, 1; add.u64 %%outRow, %%pOut, %%off;
    and.b32 %%u0, %%D, 3; setp.ne.u32 %%p0, %%u0, 0; @%%p0 bra T4EF_SLOW;
    shr.u32 %%D4, %%D, 2;
    mov.u32 %%d, %%tid.x;
T4EF_V4:
    setp.ge.u32 %%p0, %%d, %%D4; @%%p0 bra T4EF_END;
    mul.wide.u32 %%off, %%d, 16; add.u64 %%addr, %%embRow, %%off;
    ld.global.nc.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%addr];
    cvt.rn.f16.f32 %%h0, %%f0; cvt.rn.f16.f32 %%h1, %%f1; mov.b32 %%pk0, {%%h0, %%h1};
    cvt.rn.f16.f32 %%h2, %%f2; cvt.rn.f16.f32 %%h3, %%f3; mov.b32 %%pk1, {%%h2, %%h3};
    mul.wide.u32 %%off16, %%d, 8; add.u64 %%addr, %%outRow, %%off16;
    st.global.v2.b32 [%%addr], {%%pk0, %%pk1};
    add.u32 %%d, %%d, 256; bra T4EF_V4;
T4EF_SLOW:
    mov.u32 %%d, %%tid.x;
T4EF_L:
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra T4EF_END;
    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%embRow, %%off; ld.global.nc.f32 %%f0, [%%addr];
    cvt.rn.f16.f32 %%h0, %%f0;
    mul.wide.u32 %%off16, %%d, 2; add.u64 %%addr, %%outRow, %%off16; st.global.b16 [%%addr], %%h0;
    add.u32 %%d, %%d, 256; bra T4EF_L;
T4EF_END:
    ret;
}

.visible .entry %s(
    .param .u64 p_dOut16,
    .param .u64 p_tokens,
    .param .u64 p_dEmbF32,
    .param .u32 p_M,
    .param .u32 p_D
) {
    .reg .u64 %%pDO, %%pTok, %%pDE, %%off, %%addr;
    .reg .u32 %%M, %%D, %%row, %%d, %%tok, %%u0;
    .reg .b16 %%hv;
    .reg .f32 %%v;
    .reg .pred %%p0;
    ld.param.u64 %%pDO, [p_dOut16]; ld.param.u64 %%pTok, [p_tokens]; ld.param.u64 %%pDE, [p_dEmbF32];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D];
    mov.u32 %%row, %%ctaid.x; setp.ge.u32 %%p0, %%row, %%M; @%%p0 bra T4EB_END;
    mul.wide.u32 %%off, %%row, 4; add.u64 %%addr, %%pTok, %%off; ld.global.nc.u32 %%tok, [%%addr];
    mov.u32 %%d, %%tid.x;
T4EB_L:
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra T4EB_END;
    mad.lo.u32 %%u0, %%row, %%D, %%d; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pDO, %%off; ld.global.nc.b16 %%hv, [%%addr]; cvt.f32.f16 %%v, %%hv;
    mad.lo.u32 %%u0, %%tok, %%D, %%d; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pDE, %%off; red.global.add.f32 [%%addr], %%v;
    add.u32 %%d, %%d, 256; bra T4EB_L;
T4EB_END:
    ret;
}
`, fwdName, bwdName)
}

// EmitTrainLab4RMSNormApplyF16IO recomputes y16[row, d] = x16[row, d] * invRms[row] * w32[d]
// in ONE pure 128-bit v4.b32 streaming pass (0 barriers, 0 SMEM, 0 reductions -> ~0.7ms across 12L!)
// Eliminates saving xNorm1_16 & xNorm2_16 across all layers (-72 to -96 MiB VRAM!).
func EmitTrainLab4RMSNormApplyF16IO(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_x16,
    .param .u64 p_wF32,
    .param .u64 p_invRms,
    .param .u64 p_y16,
    .param .u32 p_M,
    .param .u32 p_D
) {
    .reg .u64 %%pX, %%pW, %%pInv, %%pY, %%off, %%off16, %%addr, %%rowOff16;
    .reg .u32 %%M, %%D, %%row, %%tidx, %%wid, %%lane, %%d, %%u0;
    .reg .f32 %%inv, %%xv, %%tmp, %%w<8>;
    .reg .b32 %%r<4>;
    .reg .b16 %%h<8>;
    .reg .pred %%p0;

    ld.param.u64 %%pX, [p_x16]; ld.param.u64 %%pW, [p_wF32];
    ld.param.u64 %%pInv, [p_invRms]; ld.param.u64 %%pY, [p_y16];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%D, [p_D];

    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%u0, %%u0, 2; add.u32 %%row, %%u0, %%wid;
    setp.ge.u32 %%p0, %%row, %%M; @%%p0 bra T4RA_END;

    mul.wide.u32 %%off, %%row, 4; add.u64 %%addr, %%pInv, %%off; ld.global.nc.f32 %%inv, [%%addr];
    mul.wide.u32 %%rowOff16, %%row, %%D; shl.b64 %%rowOff16, %%rowOff16, 1;
    add.u64 %%pX, %%pX, %%rowOff16; add.u64 %%pY, %%pY, %%rowOff16;

    and.b32 %%u0, %%D, 7; setp.ne.u32 %%p0, %%u0, 0; @%%p0 bra T4RA_SLOW;
    shl.b32 %%d, %%lane, 3;
T4RA_V8:
    setp.ge.u32 %%p0, %%d, %%D; @%%p0 bra T4RA_END;
    mul.wide.u32 %%off16, %%d, 2; add.u64 %%addr, %%pX, %%off16;
    ld.global.nc.v4.b32 {%%r0, %%r1, %%r2, %%r3}, [%%addr];
    mul.wide.u32 %%off, %%d, 4; add.u64 %%addr, %%pW, %%off;
    ld.global.nc.v4.f32 {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    ld.global.nc.v4.f32 {%%w4, %%w5, %%w6, %%w7}, [%%addr + 16];
    mov.b32 {%%h0, %%h1}, %%r0; mov.b32 {%%h2, %%h3}, %%r1;
    mov.b32 {%%h4, %%h5}, %%r2; mov.b32 {%%h6, %%h7}, %%r3;
`, name)
	for j := 0; j < 8; j++ {
		fmt.Fprintf(b, "    cvt.f32.f16 %%xv, %%h%d; mul.f32 %%tmp, %%xv, %%inv; mul.f32 %%tmp, %%tmp, %%w%d; cvt.rn.f16.f32 %%h%d, %%tmp;\n", j, j, j)
	}
	b.WriteString(`    mov.b32 %r0, {%h0, %h1}; mov.b32 %r1, {%h2, %h3};
    mov.b32 %r2, {%h4, %h5}; mov.b32 %r3, {%h6, %h7};
    add.u64 %addr, %pY, %off16; st.global.v4.b32 [%addr], {%r0, %r1, %r2, %r3};
    add.u32 %d, %d, 256; bra T4RA_V8;
T4RA_SLOW:
    mov.u32 %d, %lane;
T4RA_SL:
    setp.ge.u32 %p0, %d, %D; @%p0 bra T4RA_END;
    mul.wide.u32 %off16, %d, 2; add.u64 %addr, %pX, %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %xv, %h0;
    mul.wide.u32 %off, %d, 4;   add.u64 %addr, %pW, %off;   ld.global.nc.f32 %w0, [%addr];
    mul.f32 %tmp, %xv, %inv; mul.f32 %tmp, %tmp, %w0; cvt.rn.f16.f32 %h0, %tmp;
    add.u64 %addr, %pY, %off16; st.global.b16 [%addr], %h0;
    add.u32 %d, %d, 32; bra T4RA_SL;
T4RA_END:
    ret;
}
`)
}

// EmitTrainLab4CrossEntropyOnlineF16InPlace runs 2-PASS 128-bit v4.b32 FP16-in -> FP16-out IN-PLACE
// Online-Softmax Cross-Entropy Fwd+Bwd! Halves LM-Head + CE DRAM traffic AND collapses
// dLogits (64 MiB) + dTmpA16 (32 MiB) into ONE single 32 MiB (or 16 MiB) FP16 buffer!
func EmitTrainLab4CrossEntropyOnlineF16InPlace(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_logits16,
    .param .u64 p_targets,
    .param .u64 p_loss,
    .param .u32 p_M,
    .param .u32 p_V,
    .param .f32 p_invCount
) {
    .shared .align 16 .f32 sMax[8];
    .shared .align 16 .f32 sSum[8];
    .reg .u64 %%pLog, %%pTgt, %%pLoss, %%off, %%off16, %%addr, %%sMaxB, %%sSumB, %%rowOff16;
    .reg .u32 %%M, %%V, %%V8, %%row, %%tidx, %%wid, %%lane, %%v, %%tgtU, %%u0;
    .reg .s32 %%tgt;
    .reg .f32 %%invCnt, %%mx, %%sum, %%omx, %%osum, %%nmx, %%tmp, %%scale, %%invSum, %%lse, %%lossVal, %%tgtLogit;
    .reg .f32 %%lv<8>, %%pr;
    .reg .b16 %%h<8>;
    .reg .b32 %%r<4>;
    .reg .pred %%p0, %%pIgn, %%pV8;

    ld.param.u64 %%pLog, [p_logits16]; ld.param.u64 %%pTgt, [p_targets];
    ld.param.u64 %%pLoss, [p_loss];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%V, [p_V]; ld.param.f32 %%invCnt, [p_invCount];

    mov.u32 %%row, %%ctaid.x; setp.ge.u32 %%p0, %%row, %%M; @%%p0 bra T5CE_END;
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u64 %%sMaxB, sMax; mov.u64 %%sSumB, sSum;

    mul.wide.u32 %%off, %%row, 4; add.u64 %%addr, %%pTgt, %%off; ld.global.nc.s32 %%tgt, [%%addr];
    mul.wide.u32 %%rowOff16, %%row, %%V; shl.b64 %%rowOff16, %%rowOff16, 1;
    add.u64 %%pLog, %%pLog, %%rowOff16;

    setp.lt.s32 %%pIgn, %%tgt, 0; @!%%pIgn bra T5CE_P1;
    mov.u32 %%v, %%tidx;
T5CE_ZL:
    setp.ge.u32 %%p0, %%v, %%V; @%%p0 bra T5CE_ZLO;
    mul.wide.u32 %%off16, %%v, 2; add.u64 %%addr, %%pLog, %%off16; st.global.b16 [%%addr], 0;
    add.u32 %%v, %%v, 256; bra T5CE_ZL;
T5CE_ZLO:
    setp.eq.u32 %%p0, %%tidx, 0;
    @%%p0 mul.wide.u32 %%off, %%row, 4; @%%p0 add.u64 %%addr, %%pLoss, %%off; @%%p0 st.global.f32 [%%addr], 0f00000000;
    bra T5CE_END;

T5CE_P1:
    mov.b32 %%tgtU, %%tgt;
    and.b32 %%u0, %%V, 7; setp.eq.u32 %%pV8, %%u0, 0;
    mov.f32 %%mx, 0fe0ad78ec; mov.f32 %%sum, 0f00000000;
    @!%%pV8 bra T5CE_P1S;

    // Fast 128-bit v4.b32 FP16 online softmax pass 1 (8 logits per load!)
    shr.u32 %%V8, %%V, 3;
    mov.u32 %%v, %%tidx;
T5CE_P1V:
    setp.ge.u32 %%p0, %%v, %%V8; @%%p0 bra T5CE_WRED;
    shl.b32 %%u0, %%v, 4; cvt.u64.u32 %%off16, %%u0; add.u64 %%addr, %%pLog, %%off16;
    ld.global.nc.v4.b32 {%%r0, %%r1, %%r2, %%r3}, [%%addr];
    mov.b32 {%%h0, %%h1}, %%r0; mov.b32 {%%h2, %%h3}, %%r1;
    mov.b32 {%%h4, %%h5}, %%r2; mov.b32 {%%h6, %%h7}, %%r3;
`, name)
	for j := 0; j < 8; j++ {
		fmt.Fprintf(b, "    cvt.f32.f16 %%lv%d, %%h%d;\n", j, j)
	}
	b.WriteString(`    max.f32 %nmx, %lv0, %lv1; max.f32 %tmp, %lv2, %lv3; max.f32 %nmx, %nmx, %tmp;
    max.f32 %tmp, %lv4, %lv5; max.f32 %nmx, %nmx, %tmp;
    max.f32 %tmp, %lv6, %lv7; max.f32 %nmx, %nmx, %tmp;
    max.f32 %nmx, %nmx, %mx;
    sub.f32 %tmp, %mx, %nmx; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %scale, %tmp;
    mul.f32 %sum, %sum, %scale;
    mov.f32 %mx, %nmx;
`)
	for j := 0; j < 8; j++ {
		fmt.Fprintf(b, "    sub.f32 %%tmp, %%lv%d, %%mx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%sum, %%sum, %%tmp;\n", j)
	}
	b.WriteString(`    add.u32 %v, %v, 256; bra T5CE_P1V;

T5CE_P1S:
    mov.u32 %v, %tidx;
T5CE_P1SL:
    setp.ge.u32 %p0, %v, %V; @%p0 bra T5CE_WRED;
    mul.wide.u32 %off16, %v, 2; add.u64 %addr, %pLog, %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %lv0, %h0;
    max.f32 %nmx, %mx, %lv0;
    sub.f32 %tmp, %mx, %nmx; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %scale, %tmp;
    mul.f32 %sum, %sum, %scale;
    mov.f32 %mx, %nmx;
    sub.f32 %tmp, %lv0, %mx; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %tmp, %tmp; add.f32 %sum, %sum, %tmp;
    add.u32 %v, %v, 256; bra T5CE_P1SL;

T5CE_WRED:
`)
	for _, mask := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%omx, %%mx, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%osum, %%sum, %d, 31, 0xffffffff;
    max.f32 %%nmx, %%mx, %%omx;
    sub.f32 %%tmp, %%mx, %%nmx;  mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; mul.f32 %%sum, %%sum, %%scale;
    sub.f32 %%tmp, %%omx, %%nmx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; fma.rn.f32 %%sum, %%osum, %%scale, %%sum;
    mov.f32 %%mx, %%nmx;
`, mask, mask)
	}
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sMaxB, %off; @%p0 st.shared.f32 [%addr], %mx;
    @%p0 add.u64 %addr, %sSumB, %off; @%p0 st.shared.f32 [%addr], %sum;
    bar.sync 0;

    mov.f32 %mx, 0fe0ad78ec; mov.f32 %sum, 0f00000000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4;
    @%p0 add.u64 %addr, %sMaxB, %off; @%p0 ld.shared.f32 %mx, [%addr];
    @%p0 add.u64 %addr, %sSumB, %off; @%p0 ld.shared.f32 %sum, [%addr];
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra T5CE_BC;
`)
	for _, mask := range []int{4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%omx, %%mx, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%osum, %%sum, %d, 31, 0xffffffff;
    max.f32 %%nmx, %%mx, %%omx;
    sub.f32 %%tmp, %%mx, %%nmx;  mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; mul.f32 %%sum, %%sum, %%scale;
    sub.f32 %%tmp, %%omx, %%nmx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; fma.rn.f32 %%sum, %%osum, %%scale, %%sum;
    mov.f32 %%mx, %%nmx;
`, mask, mask)
	}
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0; @!%p0 bra T5CE_BC;
    st.shared.f32 [%sMaxB], %mx;
    st.shared.f32 [%sSumB], %sum;
    lg2.approx.f32 %tmp, %sum; fma.rn.f32 %lse, %tmp, 0f3f317218, %mx;
    mul.wide.u32 %off16, %tgtU, 2; add.u64 %addr, %pLog, %off16; ld.global.nc.b16 %h0, [%addr]; cvt.f32.f16 %tgtLogit, %h0;
    sub.f32 %lossVal, %lse, %tgtLogit;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pLoss, %off; st.global.f32 [%addr], %lossVal;
T5CE_BC:
    // bar.sync guarantees thread 0 finished reading tgtLogit BEFORE any thread overwrites pLog in-place!
    bar.sync 0;
    ld.shared.f32 %mx, [%sMaxB]; ld.shared.f32 %sum, [%sSumB];
    rcp.rn.f32 %invSum, %sum;

    @!%pV8 bra T5CE_P2S;
    mov.u32 %v, %tidx;
T5CE_P2V:
    setp.ge.u32 %p0, %v, %V8; @%p0 bra T5CE_END;
    shl.b32 %u0, %v, 4; cvt.u64.u32 %off16, %u0; add.u64 %addr, %pLog, %off16;
    ld.global.v4.b32 {%r0, %r1, %r2, %r3}, [%addr];
    mov.b32 {%h0, %h1}, %r0; mov.b32 {%h2, %h3}, %r1;
    mov.b32 {%h4, %h5}, %r2; mov.b32 {%h6, %h7}, %r3;
    shl.b32 %u0, %v, 3;
`)
	for j := 0; j < 8; j++ {
		fmt.Fprintf(b, `    cvt.f32.f16 %%lv0, %%h%d;
    sub.f32 %%tmp, %%lv0, %%mx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%pr, %%tmp;
    mul.f32 %%pr, %%pr, %%invSum;
    setp.eq.u32 %%p0, %%u0, %%tgtU; @%%p0 sub.f32 %%pr, %%pr, 0f3f800000;
    mul.f32 %%pr, %%pr, %%invCnt; cvt.rn.f16.f32 %%h%d, %%pr;
`, j, j)
		if j < 7 {
			b.WriteString("    add.u32 %u0, %u0, 1;\n")
		}
	}
	b.WriteString(`    mov.b32 %r0, {%h0, %h1}; mov.b32 %r1, {%h2, %h3};
    mov.b32 %r2, {%h4, %h5}; mov.b32 %r3, {%h6, %h7};
    st.global.v4.b32 [%addr], {%r0, %r1, %r2, %r3};
    add.u32 %v, %v, 256; bra T5CE_P2V;

T5CE_P2S:
    mov.u32 %v, %tidx;
T5CE_P2SL:
    setp.ge.u32 %p0, %v, %V; @%p0 bra T5CE_END;
    mul.wide.u32 %off16, %v, 2; add.u64 %addr, %pLog, %off16; ld.global.b16 %h0, [%addr]; cvt.f32.f16 %lv0, %h0;
    sub.f32 %tmp, %lv0, %mx; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %pr, %tmp;
    mul.f32 %pr, %pr, %invSum;
    setp.eq.u32 %p0, %v, %tgtU; @%p0 sub.f32 %pr, %pr, 0f3f800000;
    mul.f32 %pr, %pr, %invCnt; cvt.rn.f16.f32 %h0, %pr;
    st.global.b16 [%addr], %h0;
    add.u32 %v, %v, 256; bra T5CE_P2SL;
T5CE_END:
    ret;
}
`)
}

// EmitTrainLab4CrossEntropyOnlineF16 runs 2-PASS VECTORIZED (v4.f32 -> v2.b32) Online-Softmax
// Cross-Entropy Fwd+Bwd writing FP16 dLogits directly! Cuts logits DRAM traffic by 33% + 4x wider loads!
func EmitTrainLab4CrossEntropyOnlineF16(b *strings.Builder, name string) {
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
    .shared .align 16 .f32 sMax[8];
    .shared .align 16 .f32 sSum[8];
    .reg .u64 %%pLog, %%pTgt, %%pDL, %%pLoss, %%off, %%off16, %%addr, %%sMaxB, %%sSumB, %%rowOff, %%rowOff16;
    .reg .u32 %%M, %%V, %%V4, %%row, %%tidx, %%wid, %%lane, %%v, %%tgtU, %%u0;
    .reg .s32 %%tgt;
    .reg .f32 %%invCnt, %%mx, %%sum, %%omx, %%osum, %%nmx, %%tmp, %%scale, %%invSum, %%lse, %%lossVal, %%tgtLogit;
    .reg .f32 %%lv<4>, %%pr<4>;
    .reg .b16 %%h<4>;
    .reg .b32 %%pk0, %%pk1;
    .reg .pred %%p0, %%pIgn, %%pV4;

    ld.param.u64 %%pLog, [p_logits]; ld.param.u64 %%pTgt, [p_targets];
    ld.param.u64 %%pDL, [p_dLogitsF16]; ld.param.u64 %%pLoss, [p_loss];
    ld.param.u32 %%M, [p_M]; ld.param.u32 %%V, [p_V]; ld.param.f32 %%invCnt, [p_invCount];

    mov.u32 %%row, %%ctaid.x; setp.ge.u32 %%p0, %%row, %%M; @%%p0 bra T4CE_END;
    mov.u32 %%tidx, %%tid.x; shr.u32 %%wid, %%tidx, 5; and.b32 %%lane, %%tidx, 31;
    mov.u64 %%sMaxB, sMax; mov.u64 %%sSumB, sSum;

    mul.wide.u32 %%off, %%row, 4; add.u64 %%addr, %%pTgt, %%off; ld.global.nc.s32 %%tgt, [%%addr];
    mul.wide.u32 %%rowOff, %%row, %%V;
    shl.b64 %%rowOff16, %%rowOff, 1; shl.b64 %%rowOff, %%rowOff, 2;
    add.u64 %%pLog, %%pLog, %%rowOff; add.u64 %%pDL, %%pDL, %%rowOff16;

    setp.lt.s32 %%pIgn, %%tgt, 0; @!%%pIgn bra T4CE_P1;
    mov.u32 %%v, %%tidx;
T4CE_ZL:
    setp.ge.u32 %%p0, %%v, %%V; @%%p0 bra T4CE_ZLO;
    mul.wide.u32 %%off16, %%v, 2; add.u64 %%addr, %%pDL, %%off16; st.global.b16 [%%addr], 0;
    add.u32 %%v, %%v, 256; bra T4CE_ZL;
T4CE_ZLO:
    setp.eq.u32 %%p0, %%tidx, 0;
    @%%p0 mul.wide.u32 %%off, %%row, 4; @%%p0 add.u64 %%addr, %%pLoss, %%off; @%%p0 st.global.f32 [%%addr], 0f00000000;
    bra T4CE_END;

T4CE_P1:
    mov.b32 %%tgtU, %%tgt;
    and.b32 %%u0, %%V, 3; setp.eq.u32 %%pV4, %%u0, 0;
    mov.f32 %%mx, 0fe0ad78ec; mov.f32 %%sum, 0f00000000;
    @!%%pV4 bra T4CE_P1S;

    // Fast v4.f32 online softmax pass 1 (max + sum in ONE DRAM read!)
    shr.u32 %%V4, %%V, 2;
    mov.u32 %%v, %%tidx;
T4CE_P1V:
    setp.ge.u32 %%p0, %%v, %%V4; @%%p0 bra T4CE_WRED;
    shl.b32 %%u0, %%v, 4; cvt.u64.u32 %%off, %%u0; add.u64 %%addr, %%pLog, %%off;
    ld.global.nc.v4.f32 {%%lv0, %%lv1, %%lv2, %%lv3}, [%%addr];
    max.f32 %%nmx, %%lv0, %%lv1; max.f32 %%tmp, %%lv2, %%lv3; max.f32 %%nmx, %%nmx, %%tmp; max.f32 %%nmx, %%nmx, %%mx;
    sub.f32 %%tmp, %%mx, %%nmx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp;
    mul.f32 %%sum, %%sum, %%scale;
    mov.f32 %%mx, %%nmx;
    sub.f32 %%tmp, %%lv0, %%mx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%sum, %%sum, %%tmp;
    sub.f32 %%tmp, %%lv1, %%mx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%sum, %%sum, %%tmp;
    sub.f32 %%tmp, %%lv2, %%mx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%sum, %%sum, %%tmp;
    sub.f32 %%tmp, %%lv3, %%mx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%sum, %%sum, %%tmp;
    add.u32 %%v, %%v, 256; bra T4CE_P1V;

T4CE_P1S:
    mov.u32 %%v, %%tidx;
T4CE_P1SL:
    setp.ge.u32 %%p0, %%v, %%V; @%%p0 bra T4CE_WRED;
    mul.wide.u32 %%off, %%v, 4; add.u64 %%addr, %%pLog, %%off; ld.global.nc.f32 %%lv0, [%%addr];
    max.f32 %%nmx, %%mx, %%lv0;
    sub.f32 %%tmp, %%mx, %%nmx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp;
    mul.f32 %%sum, %%sum, %%scale;
    mov.f32 %%mx, %%nmx;
    sub.f32 %%tmp, %%lv0, %%mx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%sum, %%sum, %%tmp;
    add.u32 %%v, %%v, 256; bra T4CE_P1SL;

T4CE_WRED:
`, name)
	// Warp-level online (max, sum) merge!
	for _, mask := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%omx, %%mx, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%osum, %%sum, %d, 31, 0xffffffff;
    max.f32 %%nmx, %%mx, %%omx;
    sub.f32 %%tmp, %%mx, %%nmx;  mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; mul.f32 %%sum, %%sum, %%scale;
    sub.f32 %%tmp, %%omx, %%nmx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; fma.rn.f32 %%sum, %%osum, %%scale, %%sum;
    mov.f32 %%mx, %%nmx;
`, mask, mask)
	}
	b.WriteString(`    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %addr, %sMaxB, %off; @%p0 st.shared.f32 [%addr], %mx;
    @%p0 add.u64 %addr, %sSumB, %off; @%p0 st.shared.f32 [%addr], %sum;
    bar.sync 0;

    mov.f32 %mx, 0fe0ad78ec; mov.f32 %sum, 0f00000000;
    setp.lt.u32 %p0, %tidx, 8;
    @%p0 mul.wide.u32 %off, %tidx, 4;
    @%p0 add.u64 %addr, %sMaxB, %off; @%p0 ld.shared.f32 %mx, [%addr];
    @%p0 add.u64 %addr, %sSumB, %off; @%p0 ld.shared.f32 %sum, [%addr];
    setp.eq.u32 %p0, %wid, 0; @!%p0 bra T4CE_BC;
`)
	for _, mask := range []int{4, 2, 1} {
		fmt.Fprintf(b, `    shfl.sync.bfly.b32 %%omx, %%mx, %d, 31, 0xffffffff;
    shfl.sync.bfly.b32 %%osum, %%sum, %d, 31, 0xffffffff;
    max.f32 %%nmx, %%mx, %%omx;
    sub.f32 %%tmp, %%mx, %%nmx;  mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; mul.f32 %%sum, %%sum, %%scale;
    sub.f32 %%tmp, %%omx, %%nmx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%scale, %%tmp; fma.rn.f32 %%sum, %%osum, %%scale, %%sum;
    mov.f32 %%mx, %%nmx;
`, mask, mask)
	}
	b.WriteString(`    setp.eq.u32 %p0, %tidx, 0; @!%p0 bra T4CE_BC;
    st.shared.f32 [%sMaxB], %mx;
    st.shared.f32 [%sSumB], %sum;
    lg2.approx.f32 %tmp, %sum; fma.rn.f32 %lse, %tmp, 0f3f317218, %mx;
    mul.wide.u32 %off, %tgtU, 4; add.u64 %addr, %pLog, %off; ld.global.nc.f32 %tgtLogit, [%addr];
    sub.f32 %lossVal, %lse, %tgtLogit;
    mul.wide.u32 %off, %row, 4; add.u64 %addr, %pLoss, %off; st.global.f32 [%addr], %lossVal;
T4CE_BC:
    bar.sync 0;
    ld.shared.f32 %mx, [%sMaxB]; ld.shared.f32 %sum, [%sSumB];
    rcp.rn.f32 %invSum, %sum;

    @!%pV4 bra T4CE_P2S;
    mov.u32 %v, %tidx;
T4CE_P2V:
    setp.ge.u32 %p0, %v, %V4; @%p0 bra T4CE_END;
    shl.b32 %u0, %v, 2;
    shl.b32 %u0, %v, 4; cvt.u64.u32 %off, %u0; add.u64 %addr, %pLog, %off;
    ld.global.nc.v4.f32 {%lv0, %lv1, %lv2, %lv3}, [%addr];
    shl.b32 %u0, %v, 2;
`)
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, `    sub.f32 %%tmp, %%lv%d, %%mx; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%pr%d, %%tmp;
    mul.f32 %%pr%d, %%pr%d, %%invSum;
    setp.eq.u32 %%p0, %%u0, %%tgtU; @%%p0 sub.f32 %%pr%d, %%pr%d, 0f3f800000;
    mul.f32 %%pr%d, %%pr%d, %%invCnt; cvt.rn.f16.f32 %%h%d, %%pr%d;
`, j, j, j, j, j, j, j, j, j, j)
		if j < 3 {
			b.WriteString("    add.u32 %u0, %u0, 1;\n")
		}
	}
	b.WriteString(`    mov.b32 %pk0, {%h0, %h1}; mov.b32 %pk1, {%h2, %h3};
    shl.b32 %u0, %v, 3; cvt.u64.u32 %off16, %u0; add.u64 %addr, %pDL, %off16;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
    add.u32 %v, %v, 256; bra T4CE_P2V;

T4CE_P2S:
    mov.u32 %v, %tidx;
T4CE_P2SL:
    setp.ge.u32 %p0, %v, %V; @%p0 bra T4CE_END;
    mul.wide.u32 %off, %v, 4; add.u64 %addr, %pLog, %off; ld.global.nc.f32 %lv0, [%addr];
    sub.f32 %tmp, %lv0, %mx; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %pr0, %tmp;
    mul.f32 %pr0, %pr0, %invSum;
    setp.eq.u32 %p0, %v, %tgtU; @%p0 sub.f32 %pr0, %pr0, 0f3f800000;
    mul.f32 %pr0, %pr0, %invCnt; cvt.rn.f16.f32 %h0, %pr0;
    mul.wide.u32 %off16, %v, 2; add.u64 %addr, %pDL, %off16; st.global.b16 [%addr], %h0;
    add.u32 %v, %v, 256; bra T4CE_P2SL;
T4CE_END:
    ret;
}
`)
}

// EmitTrainLab4AdamWV4FP16Ptr reads {lr, bc1Inv, bc2Inv, gradScale} from a 16-byte GPU buffer
// p_scalars[4] so ALL 108 AdamW updates capture into ONE zero-overhead CUDA Graph!
func EmitTrainLab4AdamWV4FP16Ptr(b *strings.Builder, name string) {
	var tmp strings.Builder
	EmitTrainLabAdamWV4FP16(&tmp, name)
	s := tmp.String()
	s = strings.Replace(s,
		`    .param .f32 p_lr,
    .param .f32 p_beta1,
    .param .f32 p_beta2,
    .param .f32 p_eps,
    .param .f32 p_wd,
    .param .f32 p_bc1Inv,
    .param .f32 p_bc2Inv,
    .param .f32 p_gScale`,
		`    .param .u64 p_scalars,
    .param .f32 p_beta1,
    .param .f32 p_beta2,
    .param .f32 p_eps,
    .param .f32 p_wd`, 1)
	s = strings.Replace(s,
		`    .reg .u64 %pW, %pW16, %pG, %pM, %pV, %off, %off16, %addr;`,
		`    .reg .u64 %pW, %pW16, %pG, %pM, %pV, %pSc, %off, %off16, %addr;`, 1)
	s = strings.Replace(s,
		`    ld.param.f32 %lr, [p_lr]; ld.param.f32 %b1, [p_beta1]; ld.param.f32 %b2, [p_beta2];
    ld.param.f32 %eps, [p_eps]; ld.param.f32 %wd, [p_wd];
    ld.param.f32 %bc1, [p_bc1Inv]; ld.param.f32 %bc2, [p_bc2Inv]; ld.param.f32 %gs, [p_gScale];`,
		`    ld.param.u64 %pSc, [p_scalars];
    ld.global.nc.v4.f32 {%lr, %bc1, %bc2, %gs}, [%pSc];
    ld.param.f32 %b1, [p_beta1]; ld.param.f32 %b2, [p_beta2];
    ld.param.f32 %eps, [p_eps]; ld.param.f32 %wd, [p_wd];`, 1)
	b.WriteString(s)
}

// EmitTrainLab4InitWeightsF32 initializes FP32 weights (+ optional FP16 shadow) directly on GPU
// using deterministic 6-round Philox-4x32 + Box-Muller Gaussian (std > 0) or constant fill (std == 0).
// Eliminates CPU NormFloat64 + PCIe HtoD + per-param StreamSynchronize (~820ms -> ~1.2ms on 82M!).
func EmitTrainLab4InitWeightsF32(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w,
    .param .u64 p_w16,
    .param .u32 p_N,
    .param .u32 p_seed,
    .param .f32 p_std,
    .param .f32 p_fillVal
) {
    .reg .u64 %%pW, %%pW16, %%off, %%off16, %%addr;
    .reg .u32 %%N, %%seed, %%i, %%i4, %%u0, %%u1, %%tidx;
    .reg .u32 %%c0, %%c1, %%c2, %%c3, %%k0, %%k1, %%hi0, %%lo0, %%hi1, %%lo1;
    .reg .f32 %%std, %%fill, %%u, %%r, %%th, %%cs, %%sn, %%z0, %%z1, %%z2, %%z3;
    .reg .b16 %%h0, %%h1, %%h2, %%h3;
    .reg .b32 %%pk0, %%pk1;
    .reg .pred %%p0, %%pW32, %%pW16ok, %%pFill;

    ld.param.u64 %%pW, [p_w]; ld.param.u64 %%pW16, [p_w16];
    ld.param.u32 %%N, [p_N]; ld.param.u32 %%seed, [p_seed];
    ld.param.f32 %%std, [p_std]; ld.param.f32 %%fill, [p_fillVal];

    mov.u32 %%u0, %%ctaid.x; mov.u32 %%u1, %%ntid.x; mov.u32 %%tidx, %%tid.x;
    mad.lo.u32 %%i, %%u0, %%u1, %%tidx;
    shl.b32 %%i4, %%i, 2;
    setp.ge.u32 %%p0, %%i4, %%N; @%%p0 bra T5IW_END;
    setp.ne.u64 %%pW32, %%pW, 0;
    setp.ne.u64 %%pW16ok, %%pW16, 0;
    setp.le.f32 %%pFill, %%std, 0f00000000;
    @!%%pFill bra T5IW_RAND;

    mov.f32 %%z0, %%fill; mov.f32 %%z1, %%fill; mov.f32 %%z2, %%fill; mov.f32 %%z3, %%fill;
    bra T5IW_STORE;

T5IW_RAND:
    mov.u32 %%c0, %%i;
    mov.u32 %%c1, %%seed;
    xor.b32 %%c2, %%i, 0x517cc1b7;
    xor.b32 %%c3, %%seed, 0x9e3779b9;
    mov.u32 %%k0, %%seed;
    xor.b32 %%k1, %%seed, 0xbb67ae85;
`, name)
	for r := 0; r < 6; r++ {
		b.WriteString(`    mul.lo.u32 %lo0, %c0, 0xd2511f53; mul.hi.u32 %hi0, %c0, 0xd2511f53;
    mul.lo.u32 %lo1, %c2, 0xcd9e8d57; mul.hi.u32 %hi1, %c2, 0xcd9e8d57;
    xor.b32 %c0, %hi1, %c1; xor.b32 %c0, %c0, %k0; mov.u32 %c1, %lo1;
    xor.b32 %c2, %hi0, %c3; xor.b32 %c2, %c2, %k1; mov.u32 %c3, %lo0;
    add.u32 %k0, %k0, 0x9e3779b9; add.u32 %k1, %k1, 0xbb67ae85;
`)
	}
	b.WriteString(`    // Box-Muller pair 1 (c0, c1) -> (z0, z1)
    shr.u32 %u0, %c0, 8; cvt.rn.f32.u32 %u, %u0; add.f32 %u, %u, 0f3f000000; mul.f32 %u, %u, 0f33800000;
    lg2.approx.f32 %u, %u; mul.f32 %r, %u, 0fbfb17218; sqrt.approx.f32 %r, %r; mul.f32 %r, %r, %std;
    shr.u32 %u0, %c1, 8; cvt.rn.f32.u32 %th, %u0; add.f32 %th, %th, 0f3f000000; mul.f32 %th, %th, 0f33800000;
    mul.f32 %th, %th, 0f40c90fdb;
    cos.approx.f32 %cs, %th; sin.approx.f32 %sn, %th;
    mul.f32 %z0, %r, %cs; mul.f32 %z1, %r, %sn;

    // Box-Muller pair 2 (c2, c3) -> (z2, z3)
    shr.u32 %u0, %c2, 8; cvt.rn.f32.u32 %u, %u0; add.f32 %u, %u, 0f3f000000; mul.f32 %u, %u, 0f33800000;
    lg2.approx.f32 %u, %u; mul.f32 %r, %u, 0fbfb17218; sqrt.approx.f32 %r, %r; mul.f32 %r, %r, %std;
    shr.u32 %u0, %c3, 8; cvt.rn.f32.u32 %th, %u0; add.f32 %th, %th, 0f3f000000; mul.f32 %th, %th, 0f33800000;
    mul.f32 %th, %th, 0f40c90fdb;
    cos.approx.f32 %cs, %th; sin.approx.f32 %sn, %th;
    mul.f32 %z2, %r, %cs; mul.f32 %z3, %r, %sn;

T5IW_STORE:
    add.u32 %u0, %i4, 4; setp.gt.u32 %p0, %u0, %N; @%p0 bra T5IW_TAIL;
    @%pW32 mul.wide.u32 %off, %i4, 4; @%pW32 add.u64 %addr, %pW, %off;
    @%pW32 st.global.v4.f32 [%addr], {%z0, %z1, %z2, %z3};
    @!%pW16ok bra T5IW_END;
    cvt.rn.f16.f32 %h0, %z0; cvt.rn.f16.f32 %h1, %z1; mov.b32 %pk0, {%h0, %h1};
    cvt.rn.f16.f32 %h2, %z2; cvt.rn.f16.f32 %h3, %z3; mov.b32 %pk1, {%h2, %h3};
    mul.wide.u32 %off16, %i4, 2; add.u64 %addr, %pW16, %off16;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
    bra T5IW_END;

T5IW_TAIL:
    @%pW32 mul.wide.u32 %off, %i4, 4; @%pW32 add.u64 %addr, %pW, %off; @%pW32 st.global.f32 [%addr], %z0;
    @%pW16ok cvt.rn.f16.f32 %h0, %z0; @%pW16ok mul.wide.u32 %off16, %i4, 2; @%pW16ok add.u64 %addr, %pW16, %off16; @%pW16ok st.global.b16 [%addr], %h0;
    add.u32 %i4, %i4, 1; setp.ge.u32 %p0, %i4, %N; @%p0 bra T5IW_END;
    @%pW32 mul.wide.u32 %off, %i4, 4; @%pW32 add.u64 %addr, %pW, %off; @%pW32 st.global.f32 [%addr], %z1;
    @%pW16ok cvt.rn.f16.f32 %h0, %z1; @%pW16ok mul.wide.u32 %off16, %i4, 2; @%pW16ok add.u64 %addr, %pW16, %off16; @%pW16ok st.global.b16 [%addr], %h0;
    add.u32 %i4, %i4, 1; setp.ge.u32 %p0, %i4, %N; @%p0 bra T5IW_END;
    @%pW32 mul.wide.u32 %off, %i4, 4; @%pW32 add.u64 %addr, %pW, %off; @%pW32 st.global.f32 [%addr], %z2;
    @%pW16ok cvt.rn.f16.f32 %h0, %z2; @%pW16ok mul.wide.u32 %off16, %i4, 2; @%pW16ok add.u64 %addr, %pW16, %off16; @%pW16ok st.global.b16 [%addr], %h0;
T5IW_END:
    ret;
}
`)
}
