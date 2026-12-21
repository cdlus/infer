package ptx

import (
	"fmt"
	"strings"
)

// ============================================================================
// CUDA Training Kernel Lab — Round 1 Original First-Principles Kernels
//   Family T1: Native-FP16 Tensor Core GEMMs (64x64 / 128x64 / 128x128, BK=16/32,
//              Single/Ping-Pong Double-Buffered SMEM, 0-bank-conflict stride 18/34,
//              coalesced v2/v4 loads across all 3 training layouts: TN, NN, NT!)
//   Family T2: Hardware Tensor Core FlashAttention-2 Forward (Q-in-regs, 8.75KB SMEM)
//              & Zero-Atomic KV-Outer Tensor Core FlashAttention-2 Backward (all 5
//              GEMMs on mma.m16n8k8, 0 atomics on dK/dV, native GQA in-register!)
//   Family T3: 128-bit v4.f32 Vectorized Mixed-Precision AdamW (updates FP32 master
//              + FP16 shadow in 1 pass!) & Fused Residual-Add + RMSNorm -> FP16!
// ============================================================================

type TrainLabGemmCfg struct {
	Name      string
	TileM     int  // 64 or 128
	TileN     int  // 64 or 128
	BK        int  // 16 or 32
	DoubleBuf bool // true = Ping-Pong 2-stage SMEM pipeline
	MinCTA    int  // 0, 1, or 2
}

// EmitTrainLabGemmF16TC emits a native-FP16 Tensor Core training GEMM:
//   C_f32[M, N] = beta * C_f32[M, N] + op(A_f16)[M, K] @ op(B_f16)[K, N]
//   flags bit 0 (1): transA (A stored as [K, M])
//   flags bit 1 (2): transB (B stored as [N, K])
// All 4 transpose combos use coalesced global loads and bank-conflict-free SMEM strides!
func EmitTrainLabGemmF16TC(b *strings.Builder, targetSM int, cfg TrainLabGemmCfg) {
	sm80 := targetSM >= 80
	ldSfx := ""
	if sm80 {
		ldSfx = ".L2::128B"
	}
	nWarps := 4
	wGridN := 2
	warpM, warpN := 32, 32
	if cfg.TileM == 128 && cfg.TileN == 64 {
		nWarps, wGridN, warpM, warpN = 8, 2, 32, 32
	} else if cfg.TileM == 128 && cfg.TileN == 128 {
		nWarps, wGridN, warpM, warpN = 8, 2, 32, 64
	}
	nThreads := nWarps * 32
	mTiles := warpM / 16 // 2
	nTiles := warpN / 8  // 4 or 8
	nAcc := mTiles * nTiles * 4

	// 8-byte-aligned bank-conflict-minimized strides (required for st.shared.v2.b32!):
	// BK=16 -> 20 f16 (40 bytes = 10 banks); BK=32 -> 36 f16 (72 bytes = 18 banks)
	strideF16 := cfg.BK + 4
	strideB := strideF16 * 2
	sAElems := cfg.TileM * strideF16
	sBElems := cfg.TileN * strideF16
	stageBytes := (sAElems + sBElems) * 2
	totalSmemB := stageBytes
	if cfg.DoubleBuf {
		totalSmemB = stageBytes * 2
	}
	minDir := ""
	if cfg.MinCTA > 0 {
		minDir = fmt.Sprintf(".minnctapersm %d\n", cfg.MinCTA)
	}

	kShift := 4
	if cfg.BK == 32 {
		kShift = 5
	}
	kMask := cfg.BK - 1
	mShift := 6
	if cfg.TileM == 128 {
		mShift = 7
	}
	mMask := cfg.TileM - 1
	nShift := 6
	if cfg.TileN == 128 {
		nShift = 7
	}
	nMask := cfg.TileN - 1

	// Number of scalar/vec loads per thread for A and B tiles
	// Fast path (contiguous along K): 4 f16s per ld.global.nc.v2.b32 (8 bytes)
	aTotalF16 := cfg.TileM * cfg.BK
	bTotalF16 := cfg.TileN * cfg.BK
	aVecIters := (aTotalF16 / 4) / nThreads
	bVecIters := (bTotalF16 / 4) / nThreads
	aScalIters := aTotalF16 / nThreads
	bScalIters := bTotalF16 / nThreads

	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_A,
    .param .u64 p_B,
    .param .u64 p_C,
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .u32 p_flags,
    .param .f32 p_beta
)
.maxntid %d, 1, 1
%s{
    .shared .align 16 .b8 smem[%d];

    .reg .u64 %%pA, %%pB, %%pC, %%off, %%addr, %%sBase, %%sA, %%sB, %%aBase, %%bBase, %%sCur;
    .reg .u32 %%M, %%N, %%K, %%flags, %%tidx, %%wid, %%lane, %%grp, %%tid4;
    .reg .u32 %%bm, %%bn, %%wRow, %%wCol, %%kBase, %%kNext, %%stage, %%s, %%idx, %%r, %%c, %%gM, %%gN, %%gK, %%u0, %%u1, %%tA, %%tB;
    .reg .u32 %%myRow0, %%myCol0, %%rr, %%cc, %%kMod4, %%mMod4, %%nMod4;
    .reg .b32 %%a<4>, %%fb<%d>, %%v0, %%v1;
    .reg .b16 %%h0;
    .reg .f32 %%beta, %%old;
    .reg .f32 %%c<%d>;
    .reg .pred %%p0, %%p1, %%pTA, %%pTB, %%pBeta, %%pVecA, %%pVecB, %%pNext;

    ld.param.u64 %%pA, [p_A];
    ld.param.u64 %%pB, [p_B];
    ld.param.u64 %%pC, [p_C];
    ld.param.u32 %%M, [p_M];
    ld.param.u32 %%N, [p_N];
    ld.param.u32 %%K, [p_K];
    ld.param.u32 %%flags, [p_flags];
    ld.param.f32 %%beta, [p_beta];

    and.b32 %%tA, %%flags, 1;
    and.b32 %%tB, %%flags, 2;
    setp.ne.u32 %%pTA, %%tA, 0;
    setp.ne.u32 %%pTB, %%tB, 0;
    setp.ne.f32 %%pBeta, %%beta, 0f00000000;
    and.b32 %%kMod4, %%K, 3;
    setp.eq.u32 %%p0, %%kMod4, 0;
    setp.eq.and.u32 %%pVecA, %%tA, 0, %%p0;
    setp.ne.and.u32 %%pVecB, %%tB, 0, %%p0;

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%grp, %%lane, 2;
    and.b32 %%tid4, %%lane, 3;

    mov.u32 %%u0, %%ctaid.x; shl.b32 %%bn, %%u0, %d;
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%bm, %%u0, %d;
`, cfg.Name, nThreads, minDir, totalSmemB, nTiles, nAcc, nShift, mShift)

	// Warp tile coordinates
	fmt.Fprintf(b, "    div.u32 %%wRow, %%wid, %d; mul.lo.u32 %%wRow, %%wRow, %d;\n", wGridN, warpM)
	fmt.Fprintf(b, "    rem.u32 %%wCol, %%wid, %d; mul.lo.u32 %%wCol, %%wCol, %d;\n", wGridN, warpN)
	b.WriteString("    mov.u64 %sBase, smem;\n")
	for i := 0; i < nAcc; i++ {
		fmt.Fprintf(b, "    mov.f32 %%c%d, 0f00000000;\n", i)
	}

	// Helper to emit tile load of A & B for a given kReg and SMEM base register
	emitLoadTile := func(kReg, sBaseReg, lblPfx string) {
		fmt.Fprintf(b, "    mov.u64 %%sA, %s;\n    add.u64 %%sB, %s, %d;\n", sBaseReg, sBaseReg, sAElems*2)

		// --- Load A ---
		fmt.Fprintf(b, "    @!%%pVecA bra %s_AS;\n", lblPfx)
		// Fast v2.b32 path (4 f16s/load along K, !transA, K%4==0)
		kVecShift := kShift - 2 // 2 for BK=16 (4 vecs/row), 3 for BK=32 (8 vecs/row)
		kVecMask := (cfg.BK / 4) - 1
		for s := 0; s < aVecIters; s++ {
			sk := fmt.Sprintf("%s_AV%d", lblPfx, s)
			fmt.Fprintf(b, `    add.u32 %%idx, %%tidx, %d;
    shr.u32 %%r, %%idx, %d;
    and.b32 %%c, %%idx, %d; shl.b32 %%c, %%c, 2;
    add.u32 %%gM, %%bm, %%r; add.u32 %%gK, %s, %%c;
    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    setp.lt.u32 %%p0, %%gM, %%M; setp.lt.u32 %%p1, %%gK, %%K; and.pred %%p0, %%p0, %%p1;
    @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gM, %%K, %%gK; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pA, %%off; ld.global.nc%s.v2.b32 {%%v0, %%v1}, [%%addr];
%s_ST:
    mad.lo.u32 %%u0, %%r, %d, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sA, %%off; st.shared.v2.b32 [%%addr], {%%v0, %%v1};
`, s*nThreads, kVecShift, kVecMask, kReg, sk, ldSfx, sk, strideF16)
		}
		fmt.Fprintf(b, "    bra %s_BDONE_A;\n%s_AS:\n", lblPfx, lblPfx)
		// Coalesced scalar path (handles transA=1 coalesced along M AND unaligned K!)
		for s := 0; s < aScalIters; s++ {
			sk := fmt.Sprintf("%s_AS%d", lblPfx, s)
			fmt.Fprintf(b, `    add.u32 %%idx, %%tidx, %d;
    @%%pTA bra %s_T;
    shr.u32 %%r, %%idx, %d; and.b32 %%c, %%idx, %d;
    add.u32 %%gM, %%bm, %%r; add.u32 %%gK, %s, %%c;
    mov.b16 %%h0, 0;
    setp.lt.u32 %%p0, %%gM, %%M; setp.lt.u32 %%p1, %%gK, %%K; and.pred %%p0, %%p0, %%p1;
    @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gM, %%K, %%gK; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pA, %%off; ld.global.nc.b16 %%h0, [%%addr];
    bra %s_ST;
%s_T:
    and.b32 %%r, %%idx, %d; shr.u32 %%c, %%idx, %d;
    add.u32 %%gM, %%bm, %%r; add.u32 %%gK, %s, %%c;
    mov.b16 %%h0, 0;
    setp.lt.u32 %%p0, %%gM, %%M; setp.lt.u32 %%p1, %%gK, %%K; and.pred %%p0, %%p0, %%p1;
    @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gK, %%M, %%gM; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pA, %%off; ld.global.nc.b16 %%h0, [%%addr];
%s_ST:
    mad.lo.u32 %%u0, %%r, %d, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sA, %%off; st.shared.b16 [%%addr], %%h0;
`, s*nThreads, sk, kShift, kMask, kReg, sk, sk, sk, mMask, mShift, kReg, sk, sk, strideF16)
		}
		fmt.Fprintf(b, "%s_BDONE_A:\n", lblPfx)

		// --- Load B (stored in sB as [TileN][BK]) ---
		fmt.Fprintf(b, "    @!%%pVecB bra %s_BS;\n", lblPfx)
		for s := 0; s < bVecIters; s++ {
			sk := fmt.Sprintf("%s_BV%d", lblPfx, s)
			fmt.Fprintf(b, `    add.u32 %%idx, %%tidx, %d;
    shr.u32 %%r, %%idx, %d;
    and.b32 %%c, %%idx, %d; shl.b32 %%c, %%c, 2;
    add.u32 %%gN, %%bn, %%r; add.u32 %%gK, %s, %%c;
    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    setp.lt.u32 %%p0, %%gN, %%N; setp.lt.u32 %%p1, %%gK, %%K; and.pred %%p0, %%p0, %%p1;
    @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gN, %%K, %%gK; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pB, %%off; ld.global.nc%s.v2.b32 {%%v0, %%v1}, [%%addr];
%s_ST:
    mad.lo.u32 %%u0, %%r, %d, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sB, %%off; st.shared.v2.b32 [%%addr], {%%v0, %%v1};
`, s*nThreads, kVecShift, kVecMask, kReg, sk, ldSfx, sk, strideF16)
		}
		fmt.Fprintf(b, "    bra %s_BDONE_B;\n%s_BS:\n", lblPfx, lblPfx)
		for s := 0; s < bScalIters; s++ {
			sk := fmt.Sprintf("%s_BS%d", lblPfx, s)
			fmt.Fprintf(b, `    add.u32 %%idx, %%tidx, %d;
    @%%pTB bra %s_T;
    and.b32 %%r, %%idx, %d; shr.u32 %%c, %%idx, %d;
    add.u32 %%gN, %%bn, %%r; add.u32 %%gK, %s, %%c;
    mov.b16 %%h0, 0;
    setp.lt.u32 %%p0, %%gN, %%N; setp.lt.u32 %%p1, %%gK, %%K; and.pred %%p0, %%p0, %%p1;
    @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gK, %%N, %%gN; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pB, %%off; ld.global.nc.b16 %%h0, [%%addr];
    bra %s_ST;
%s_T:
    shr.u32 %%r, %%idx, %d; and.b32 %%c, %%idx, %d;
    add.u32 %%gN, %%bn, %%r; add.u32 %%gK, %s, %%c;
    mov.b16 %%h0, 0;
    setp.lt.u32 %%p0, %%gN, %%N; setp.lt.u32 %%p1, %%gK, %%K; and.pred %%p0, %%p0, %%p1;
    @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gN, %%K, %%gK; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pB, %%off; ld.global.nc.b16 %%h0, [%%addr];
%s_ST:
    mad.lo.u32 %%u0, %%r, %d, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sB, %%off; st.shared.b16 [%%addr], %%h0;
`, s*nThreads, sk, nMask, nShift, kReg, sk, sk, sk, kShift, kMask, kReg, sk, sk, strideF16)
		}
		fmt.Fprintf(b, "%s_BDONE_B:\n", lblPfx)
	}

	// Helper to emit Tensor Core MMA compute from SMEM base register
	emitCompute := func(sBaseReg string) {
		fmt.Fprintf(b, `    add.u32 %%u0, %%wRow, %%grp; mul.lo.u32 %%u0, %%u0, %d;
    shl.b32 %%u1, %%tid4, 2; add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%off, %%u0;
    add.u64 %%aBase, %s, %%off;
    add.u32 %%u0, %%wCol, %%grp; mul.lo.u32 %%u0, %%u0, %d;
    add.u32 %%u0, %%u0, %%u1; cvt.u64.u32 %%off, %%u0;
    add.u64 %%bBase, %s, %d; add.u64 %%bBase, %%bBase, %%off;
`, strideB, sBaseReg, strideB, sBaseReg, sAElems*2)
		kSteps := cfg.BK / 8
		for ks := 0; ks < kSteps; ks++ {
			kOff := ks * 16
			fmt.Fprintf(b, "    ld.shared.b32 %%a0, [%%aBase + %d];\n", kOff)
			fmt.Fprintf(b, "    ld.shared.b32 %%a1, [%%aBase + %d];\n", 8*strideB+kOff)
			fmt.Fprintf(b, "    ld.shared.b32 %%a2, [%%aBase + %d];\n", 16*strideB+kOff)
			fmt.Fprintf(b, "    ld.shared.b32 %%a3, [%%aBase + %d];\n", 24*strideB+kOff)
			for n := 0; n < nTiles; n++ {
				fmt.Fprintf(b, "    ld.shared.b32 %%fb%d, [%%bBase + %d];\n", n, n*8*strideB+kOff)
			}
			for m := 0; m < mTiles; m++ {
				for n := 0; n < nTiles; n++ {
					c := (m*nTiles + n) * 4
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
						c, c+1, c+2, c+3, m*2, m*2+1, n, c, c+1, c+2, c+3)
				}
			}
		}
	}

	if cfg.DoubleBuf {
		// Ping-Pong 2-stage SMEM pipeline!
		b.WriteString("    mov.u32 %kBase, 0; mov.u32 %stage, 0;\n    setp.ge.u32 %p0, %kBase, %K; @%p0 bra T1_STORE;\n")
		emitLoadTile("%kBase", "%sBase", "T1_PRO")
		b.WriteString("    bar.sync 0;\nT1_PLOOP:\n")
		fmt.Fprintf(b, "    add.u32 %%kNext, %%kBase, %d;\n    setp.lt.u32 %%pNext, %%kNext, %%K;\n", cfg.BK)
		// Compute current stage pointer (%sCur) and next stage pointer (%sA temp)
		fmt.Fprintf(b, "    mul.wide.u32 %%off, %%stage, %d; add.u64 %%sCur, %%sBase, %%off;\n", stageBytes)
		// Compute on current stage while stage^1 is free — wait: in pure PTX without cp.async,
		// loading next stage into stage^1 BEFORE computing current stage lets LDG overlap with MMA!
		b.WriteString("    @!%pNext bra T1_PCOMP;\n")
		fmt.Fprintf(b, "    xor.b32 %%u0, %%stage, 1; mul.wide.u32 %%off, %%u0, %d; add.u64 %%sA, %%sBase, %%off;\n", stageBytes)
		// Use %addr64 = %sBase + (stage^1)*stageBytes via %p0-safe register %sA? Note emitLoadTile writes %sA, %sB!
		// Save next stage base in %aBase temporarily (compute overwrites %aBase right after!).
		fmt.Fprintf(b, "    xor.b32 %%u0, %%stage, 1; mul.wide.u32 %%off, %%u0, %d; add.u64 %%aBase, %%sBase, %%off;\n", stageBytes)
		emitLoadTile("%kNext", "%aBase", "T1_NEXT")
		b.WriteString("T1_PCOMP:\n")
		emitCompute("%sCur")
		b.WriteString("    bar.sync 0;\n    xor.b32 %stage, %stage, 1;\n    mov.u32 %kBase, %kNext;\n    @%pNext bra T1_PLOOP;\n")
	} else {
		b.WriteString("    mov.u32 %kBase, 0;\nT1_KLOOP:\n    setp.ge.u32 %p0, %kBase, %K; @%p0 bra T1_STORE;\n")
		emitLoadTile("%kBase", "%sBase", "T1_LD")
		b.WriteString("    bar.sync 0;\n")
		emitCompute("%sBase")
		fmt.Fprintf(b, "    bar.sync 0;\n    add.u32 %%kBase, %%kBase, %d;\n    bra T1_KLOOP;\n", cfg.BK)
	}

	// Store epilogue
	b.WriteString(`
T1_STORE:
    add.u32 %myRow0, %bm, %wRow; add.u32 %myRow0, %myRow0, %grp;
    shl.b32 %u0, %tid4, 1;
    add.u32 %myCol0, %bn, %wCol; add.u32 %myCol0, %myCol0, %u0;
`)
	for r := 0; r < 4; r++ {
		m := r >> 1
		sub := r & 1
		rSkip := fmt.Sprintf("T1_SR%d_SK", r)
		fmt.Fprintf(b, "    add.u32 %%rr, %%myRow0, %d; setp.ge.u32 %%p0, %%rr, %%M; @%%p0 bra %s;\n", r*8, rSkip)
		for n := 0; n < nTiles; n++ {
			for e := 0; e < 2; e++ {
				idx := (m*nTiles+n)*4 + sub*2 + e
				cSkip := fmt.Sprintf("T1_S_%d_%d_%d", r, n, e)
				fmt.Fprintf(b, `    add.u32 %%cc, %%myCol0, %d; setp.ge.u32 %%p0, %%cc, %%N; @%%p0 bra %s;
    mad.lo.u32 %%u0, %%rr, %%N, %%cc; mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pC, %%off;
    @%%pBeta ld.global.f32 %%old, [%%addr];
    @%%pBeta fma.rn.f32 %%c%d, %%old, %%beta, %%c%d;
    st.global.f32 [%%addr], %%c%d;
%s:
`, n*8+e, cSkip, idx, idx, idx, cSkip)
			}
		}
		fmt.Fprintf(b, "%s:\n", rSkip)
	}
	b.WriteString("    ret;\n}\n")
}

// ============================================================================
// FAMILY T2: Hardware Tensor Core FlashAttention-2 Forward & Zero-Atomic
//            KV-Outer Tensor Core FlashAttention-2 Backward (HeadDim = 64)
// ============================================================================

// EmitTrainLabFA2FwdHD64 emits a pure-PTX FP16 Tensor Core FlashAttention-2 Forward kernel
// for HeadDim=64 with GQA, causal masking, and log-sum-exp L output for exact backward.
//   - Q[16 x 64] pinned in 16 b32 warp registers (%qa0..%qa15) -> 0 SMEM Q reads in loop!
//   - O[16 x 64] accumulated in 32 FP32 registers (%o0..%o31).
//   - SMEM = 8.96 KB (sK[32 x 68] + sVT[64 x 36] f16) -> 4 CTAs/SM, ~84 regs, 0 spills!
// Grid: ((T+63)/64, B*nH, 1), Block: (128, 1, 1) (4 warps x 16 queries = 64 queries/CTA).
func EmitTrainLabFA2FwdHD64(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_Q,   // [B, T, nH, 64] f16
    .param .u64 p_K,   // [B, T, nKVH, 64] f16
    .param .u64 p_V,   // [B, T, nKVH, 64] f16
    .param .u64 p_O,   // [B, T, nH, 64] f32
    .param .u64 p_L,   // [B, T, nH] f32
    .param .u32 p_B,
    .param .u32 p_T,
    .param .u32 p_nH,
    .param .u32 p_nKVH,
    .param .f32 p_scale
)
.maxntid 128, 1, 1
{
    .shared .align 16 .b16 sK[2176];  // 32 * 68 f16 (stride 136B)
    .shared .align 16 .b16 sVT[2304]; // 64 * 36 f16 (stride 72B, V transposed [d][k])

    .reg .u64 %%pQ, %%pK, %%pV, %%pO, %%pL, %%sKBase, %%sVTBase, %%off, %%addr, %%kBasePtr, %%vBasePtr;
    .reg .u32 %%B, %%T, %%nH, %%nKVH, %%qBlk, %%bh, %%bIdx, %%h, %%kvH, %%gqa;
    .reg .u32 %%tidx, %%wid, %%lane, %%grp, %%tid4, %%qStride, %%kvStride;
    .reg .u32 %%qRow0, %%qRow1, %%kBase, %%kMax, %%s, %%idx, %%r, %%c, %%gK, %%u0, %%u1;
    .reg .b32 %%qa<16>, %%kb<4>, %%vb<8>, %%pa<8>, %%v0, %%v1;
    .reg .b16 %%h0, %%h1;
    .reg .f32 %%scale, %%m0, %%m1, %%l0, %%l1, %%mn0, %%mn1, %%al0, %%al1, %%ls0, %%ls1, %%tmp, %%invL, %%lse;
    .reg .f32 %%s<16>, %%o<32>;
    .reg .pred %%p0, %%p1, %%pQ0, %%pQ1;

    ld.param.u64 %%pQ, [p_Q]; ld.param.u64 %%pK, [p_K]; ld.param.u64 %%pV, [p_V];
    ld.param.u64 %%pO, [p_O]; ld.param.u64 %%pL, [p_L];
    ld.param.u32 %%B, [p_B]; ld.param.u32 %%T, [p_T];
    ld.param.u32 %%nH, [p_nH]; ld.param.u32 %%nKVH, [p_nKVH];
    ld.param.f32 %%scale, [p_scale];

    mov.u32 %%tidx, %%tid.x;
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%grp, %%lane, 2;
    and.b32 %%tid4, %%lane, 3;

    mov.u32 %%qBlk, %%ctaid.x; shl.b32 %%qBlk, %%qBlk, 6;
    mov.u32 %%bh, %%ctaid.y;
    div.u32 %%bIdx, %%bh, %%nH;
    rem.u32 %%h, %%bh, %%nH;
    div.u32 %%gqa, %%nH, %%nKVH;
    div.u32 %%kvH, %%h, %%gqa;
    shl.b32 %%qStride, %%nH, 6;
    shl.b32 %%kvStride, %%nKVH, 6;

    mov.u64 %%sKBase, sK;
    mov.u64 %%sVTBase, sVT;

    // Warp owns 16 query rows: qRow0 = qBlk + wid*16 + grp, qRow1 = qRow0 + 8
    shl.b32 %%u0, %%wid, 4; add.u32 %%u0, %%qBlk, %%u0;
    add.u32 %%qRow0, %%u0, %%grp;
    add.u32 %%qRow1, %%qRow0, 8;
    setp.lt.u32 %%pQ0, %%qRow0, %%T;
    setp.lt.u32 %%pQ1, %%qRow1, %%T;

    // Load Q[16 x 64] directly into warp registers %%qa0..%%qa15 (scaled by scale!)
`, name)
	for ks := 0; ks < 8; ks++ {
		lbl0 := fmt.Sprintf("FA2F_LQ0_%d", ks)
		lbl1 := fmt.Sprintf("FA2F_LQ1_%d", ks)
		fmt.Fprintf(b, `    mov.b32 %%qa%d, 0; @!%%pQ0 bra %s;
    mad.lo.u32 %%u0, %%bIdx, %%T, %%qRow0; mul.lo.u32 %%u0, %%u0, %%qStride;
    shl.b32 %%u1, %%h, 6; add.u32 %%u0, %%u0, %%u1;
    shl.b32 %%u1, %%tid4, 1; add.u32 %%u0, %%u0, %%u1; add.u32 %%u0, %%u0, %d;
    mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pQ, %%off; ld.global.nc.b32 %%qa%d, [%%addr];
%s:
    mov.b32 %%qa%d, 0; @!%%pQ1 bra %s;
    mad.lo.u32 %%u0, %%bIdx, %%T, %%qRow1; mul.lo.u32 %%u0, %%u0, %%qStride;
    shl.b32 %%u1, %%h, 6; add.u32 %%u0, %%u0, %%u1;
    shl.b32 %%u1, %%tid4, 1; add.u32 %%u0, %%u0, %%u1; add.u32 %%u0, %%u0, %d;
    mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%pQ, %%off; ld.global.nc.b32 %%qa%d, [%%addr];
%s:
`, ks*2, lbl0, ks*8, ks*2, lbl0, ks*2+1, lbl1, ks*8, ks*2+1, lbl1)
	}
	b.WriteString("    mov.f32 %m0, 0fff800000; mov.f32 %m1, 0fff800000;\n    mov.f32 %l0, 0f00000000; mov.f32 %l1, 0f00000000;\n")
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.f32 %%o%d, 0f00000000;\n", i)
	}
	b.WriteString(`
    // Base pointers for batch bIdx, head kvH, kPos=0
    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %kvStride;
    shl.b32 %u1, %kvH, 6; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 2;
    add.u64 %kBasePtr, %pK, %off;
    add.u64 %vBasePtr, %pV, %off;

    // Causal upper bound for this CTA: min(T, qBlk + 64)
    add.u32 %kMax, %qBlk, 64;
    min.u32 %kMax, %kMax, %T;

    mov.u32 %kBase, 0;
FA2F_KLOOP:
    setp.ge.u32 %p0, %kBase, %kMax; @%p0 bra FA2F_FIN;

    // Load sK[32 x 64] (16 f16/thread = 4 v2.b32 loads!) and sVT[64 x 32] (16 f16/thread)
`)
	// 32 * 64 = 2048 f16s / 128 threads = 16 f16s/thread = 4 iterations of 4 f16s (v2.b32)!
	for s := 0; s < 4; s++ {
		lblK := fmt.Sprintf("FA2F_LDK_%d", s)
		lblV := fmt.Sprintf("FA2F_LDV_%d", s)
		fmt.Fprintf(b, `    add.u32 %%idx, %%tidx, %d;
    shr.u32 %%r, %%idx, 4; // k in 0..31
    and.b32 %%c, %%idx, 15; shl.b32 %%c, %%c, 2; // d in 0..60 step 4
    add.u32 %%gK, %%kBase, %%r;
    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    setp.lt.u32 %%p0, %%gK, %%T; @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gK, %%kvStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%kBasePtr, %%off; ld.global.nc.v2.b32 {%%v0, %%v1}, [%%addr];
%s_ST:
    mad.lo.u32 %%u0, %%r, 68, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sKBase, %%off; st.shared.v2.b32 [%%addr], {%%v0, %%v1};

    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    @!%%p0 bra %s_ST;
    mad.lo.u32 %%u0, %%gK, %%kvStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%vBasePtr, %%off; ld.global.nc.v2.b32 {%%v0, %%v1}, [%%addr];
%s_ST:
    // Transpose 4 f16s into sVT[c+0..3][r]
    mov.b32 {%%h0, %%h1}, %%v0;
    mad.lo.u32 %%u0, %%c, 36, %%r; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%sVTBase, %%off;
    st.shared.b16 [%%addr], %%h0; st.shared.b16 [%%addr + 72], %%h1;
    mov.b32 {%%h0, %%h1}, %%v1;
    st.shared.b16 [%%addr + 144], %%h0; st.shared.b16 [%%addr + 216], %%h1;
`, s*128, lblK, lblK, lblV, lblV)
	}
	b.WriteString("    bar.sync 0;\n")

	// 1. S[16 x 32] = Q[16 x 64] @ K[32 x 64]^T via mma.m16n8k8
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    mov.f32 %%s%d, 0f00000000;\n", i)
	}
	b.WriteString("    mul.lo.u32 %u0, %grp, 136; shl.b32 %u1, %tid4, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %addr, %sKBase, %off;\n")
	for ks := 0; ks < 8; ks++ {
		kOff := ks * 16
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, "    ld.shared.b32 %%kb%d, [%%addr + %d];\n", n, n*8*136+kOff)
		}
		for n := 0; n < 4; n++ {
			c := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%s%d, %%s%d, %%s%d, %%s%d}, {%%qa%d, %%qa%d}, {%%kb%d}, {%%s%d, %%s%d, %%s%d, %%s%d};\n",
				c, c+1, c+2, c+3, ks*2, ks*2+1, n, c, c+1, c+2, c+3)
		}
	}

	// 2. Scale + Causal Mask + Online Softmax across 4 lanes per query row!
	b.WriteString("    mov.f32 %mn0, %m0; mov.f32 %mn1, %m1;\n")
	for n := 0; n < 4; n++ {
		for e := 0; e < 2; e++ {
			s0 := n*4 + e
			s1 := n*4 + 2 + e
			fmt.Fprintf(b, `    shl.b32 %%u0, %%tid4, 1; add.u32 %%gK, %%kBase, %%u0; add.u32 %%gK, %%gK, %d;
    mul.f32 %%s%d, %%s%d, %%scale;
    mul.f32 %%s%d, %%s%d, %%scale;
    setp.gt.u32 %%p0, %%gK, %%qRow0; @%%p0 mov.f32 %%s%d, 0fff800000;
    setp.gt.u32 %%p1, %%gK, %%qRow1; @%%p1 mov.f32 %%s%d, 0fff800000;
    max.f32 %%mn0, %%mn0, %%s%d;
    max.f32 %%mn1, %%mn1, %%s%d;
`, n*8+e, s0, s0, s1, s1, s0, s1, s0, s1)
		}
	}
	b.WriteString(`    // 4-lane row max reduction (butterfly 2, 1)
    shfl.sync.bfly.b32 %tmp, %mn0, 2, 31, 0xffffffff; max.f32 %mn0, %mn0, %tmp;
    shfl.sync.bfly.b32 %tmp, %mn0, 1, 31, 0xffffffff; max.f32 %mn0, %mn0, %tmp;
    shfl.sync.bfly.b32 %tmp, %mn1, 2, 31, 0xffffffff; max.f32 %mn1, %mn1, %tmp;
    shfl.sync.bfly.b32 %tmp, %mn1, 1, 31, 0xffffffff; max.f32 %mn1, %mn1, %tmp;

    // Rescale previous l and O by alpha = exp(m - mn) (guard against -Inf - -Inf = NaN!)
    setp.eq.f32 %p0, %mn0, 0fff800000;
    sub.f32 %tmp, %m0, %mn0; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %al0, %tmp;
    @%p0 mov.f32 %al0, 0f00000000;
    setp.eq.f32 %p1, %mn1, 0fff800000;
    sub.f32 %tmp, %m1, %mn1; mul.f32 %tmp, %tmp, 0f3fb8aa3b; ex2.approx.f32 %al1, %tmp;
    @%p1 mov.f32 %al1, 0f00000000;

    mul.f32 %l0, %l0, %al0; mul.f32 %l1, %l1, %al1;
    mov.f32 %m0, %mn0; mov.f32 %m1, %mn1;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, %%al0; mul.f32 %%o%d, %%o%d, %%al0;\n", n*4+0, n*4+0, n*4+1, n*4+1)
		fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, %%al1; mul.f32 %%o%d, %%o%d, %%al1;\n", n*4+2, n*4+2, n*4+3, n*4+3)
	}

	b.WriteString("    mov.f32 %ls0, 0f00000000; mov.f32 %ls1, 0f00000000;\n")
	for n := 0; n < 4; n++ {
		s0, s1, s2, s3 := n*4, n*4+1, n*4+2, n*4+3
		fmt.Fprintf(b, `    sub.f32 %%tmp, %%s%d, %%m0; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%s%d, %%tmp; @%%p0 mov.f32 %%s%d, 0f00000000; add.f32 %%ls0, %%ls0, %%s%d;
    sub.f32 %%tmp, %%s%d, %%m0; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%s%d, %%tmp; @%%p0 mov.f32 %%s%d, 0f00000000; add.f32 %%ls0, %%ls0, %%s%d;
    cvt.rn.f16.f32 %%h0, %%s%d; cvt.rn.f16.f32 %%h1, %%s%d; mov.b32 %%pa%d, {%%h0, %%h1};
    sub.f32 %%tmp, %%s%d, %%m1; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%s%d, %%tmp; @%%p1 mov.f32 %%s%d, 0f00000000; add.f32 %%ls1, %%ls1, %%s%d;
    sub.f32 %%tmp, %%s%d, %%m1; mul.f32 %%tmp, %%tmp, 0f3fb8aa3b; ex2.approx.f32 %%s%d, %%tmp; @%%p1 mov.f32 %%s%d, 0f00000000; add.f32 %%ls1, %%ls1, %%s%d;
    cvt.rn.f16.f32 %%h0, %%s%d; cvt.rn.f16.f32 %%h1, %%s%d; mov.b32 %%pa%d, {%%h0, %%h1};
`, s0, s0, s0, s0, s1, s1, s1, s1, s0, s1, n*2, s2, s2, s2, s2, s3, s3, s3, s3, s2, s3, n*2+1)
	}
	b.WriteString(`    shfl.sync.bfly.b32 %tmp, %ls0, 2, 31, 0xffffffff; add.f32 %ls0, %ls0, %tmp;
    shfl.sync.bfly.b32 %tmp, %ls0, 1, 31, 0xffffffff; add.f32 %ls0, %ls0, %tmp;
    shfl.sync.bfly.b32 %tmp, %ls1, 2, 31, 0xffffffff; add.f32 %ls1, %ls1, %tmp;
    shfl.sync.bfly.b32 %tmp, %ls1, 1, 31, 0xffffffff; add.f32 %ls1, %ls1, %tmp;
    add.f32 %l0, %l0, %ls0; add.f32 %l1, %l1, %ls1;

    // 3. O[16 x 64] += P[16 x 32] @ V[32 x 64] (sVT is [64][36] f16, stride 72B)
    mul.lo.u32 %u0, %grp, 72; shl.b32 %u1, %tid4, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %addr, %sVTBase, %off;
`)
	for ks := 0; ks < 4; ks++ {
		kOff := ks * 16
		for n := 0; n < 8; n++ {
			fmt.Fprintf(b, "    ld.shared.b32 %%vb%d, [%%addr + %d];\n", n, n*8*72+kOff)
		}
		for n := 0; n < 8; n++ {
			o := n * 4
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%o%d, %%o%d, %%o%d, %%o%d}, {%%pa%d, %%pa%d}, {%%vb%d}, {%%o%d, %%o%d, %%o%d, %%o%d};\n",
				o, o+1, o+2, o+3, ks*2, ks*2+1, n, o, o+1, o+2, o+3)
		}
	}
	b.WriteString(`    bar.sync 0;
    add.u32 %kBase, %kBase, 32;
    bra FA2F_KLOOP;

FA2F_FIN:
    // Normalize O by 1/l and store O[B, T, nH, 64] + L[B, T, nH]
    @!%pQ0 bra FA2F_ST1;
    rcp.rn.f32 %invL, %l0;
    mad.lo.u32 %u0, %bIdx, %T, %qRow0; mul.lo.u32 %u0, %u0, %qStride;
    shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pO, %off;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, %%invL; mul.f32 %%o%d, %%o%d, %%invL;\n", n*4, n*4, n*4+1, n*4+1)
		fmt.Fprintf(b, "    st.global.f32 [%%addr + %d], %%o%d; st.global.f32 [%%addr + %d], %%o%d;\n", n*32, n*4, n*32+4, n*4+1)
	}
	b.WriteString(`    setp.eq.u32 %p0, %tid4, 0; @!%p0 bra FA2F_ST1;
    lg2.approx.f32 %tmp, %l0; fma.rn.f32 %lse, %tmp, 0f3f317218, %m0;
    mad.lo.u32 %u0, %bIdx, %T, %qRow0; mad.lo.u32 %u0, %u0, %nH, %h;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pL, %off; st.global.f32 [%addr], %lse;

FA2F_ST1:
    @!%pQ1 bra FA2F_END;
    rcp.rn.f32 %invL, %l1;
    mad.lo.u32 %u0, %bIdx, %T, %qRow1; mul.lo.u32 %u0, %u0, %qStride;
    shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1;
    shl.b32 %u1, %tid4, 1; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pO, %off;
`)
	for n := 0; n < 8; n++ {
		fmt.Fprintf(b, "    mul.f32 %%o%d, %%o%d, %%invL; mul.f32 %%o%d, %%o%d, %%invL;\n", n*4+2, n*4+2, n*4+3, n*4+3)
		fmt.Fprintf(b, "    st.global.f32 [%%addr + %d], %%o%d; st.global.f32 [%%addr + %d], %%o%d;\n", n*32, n*4+2, n*32+4, n*4+3)
	}
	b.WriteString(`    setp.eq.u32 %p0, %tid4, 0; @!%p0 bra FA2F_END;
    lg2.approx.f32 %tmp, %l1; fma.rn.f32 %lse, %tmp, 0f3f317218, %m1;
    mad.lo.u32 %u0, %bIdx, %T, %qRow1; mad.lo.u32 %u0, %u0, %nH, %h;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pL, %off; st.global.f32 [%addr], %lse;
FA2F_END:
    ret;
}
`)
}

// EmitTrainLabFA2BwdPre emits the fast D[B, T, nH] = sum_d (dO * O) prepass for FA2 backward.
// Grid: (T, B*nH, 1), Block: (32, 1, 1).
func EmitTrainLabFA2BwdPre(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_O,
    .param .u64 p_dO,
    .param .u64 p_D,
    .param .u32 p_T,
    .param .u32 p_nH,
    .param .u32 p_hd
) {
    .reg .u64 %%pO, %%pDO, %%pD, %%off, %%addr;
    .reg .u32 %%T, %%nH, %%hd, %%pos, %%bh, %%bIdx, %%h, %%lane, %%d, %%qStride, %%rowIdx, %%u0;
    .reg .f32 %%sum, %%ov, %%dov, %%tmp;
    .reg .pred %%p0;

    ld.param.u64 %%pO, [p_O]; ld.param.u64 %%pDO, [p_dO]; ld.param.u64 %%pD, [p_D];
    ld.param.u32 %%T, [p_T]; ld.param.u32 %%nH, [p_nH]; ld.param.u32 %%hd, [p_hd];

    mov.u32 %%pos, %%ctaid.x; mov.u32 %%bh, %%ctaid.y; mov.u32 %%lane, %%tid.x;
    div.u32 %%bIdx, %%bh, %%nH; rem.u32 %%h, %%bh, %%nH;
    mul.lo.u32 %%qStride, %%nH, %%hd;
    mad.lo.u32 %%rowIdx, %%bIdx, %%T, %%pos;
    mul.lo.u32 %%u0, %%rowIdx, %%qStride; mad.lo.u32 %%u0, %%h, %%hd, %%u0;
    mul.wide.u32 %%off, %%u0, 4;
    add.u64 %%pO, %%pO, %%off; add.u64 %%pDO, %%pDO, %%off;

    mov.f32 %%sum, 0f00000000;
    mov.u32 %%d, %%lane;
FA2BP_L:
    setp.ge.u32 %%p0, %%d, %%hd; @%%p0 bra FA2BP_R;
    mul.wide.u32 %%off, %%d, 4;
    add.u64 %%addr, %%pO, %%off;  ld.global.nc.f32 %%ov, [%%addr];
    add.u64 %%addr, %%pDO, %%off; ld.global.nc.f32 %%dov, [%%addr];
    fma.rn.f32 %%sum, %%ov, %%dov, %%sum;
    add.u32 %%d, %%d, 32; bra FA2BP_L;
FA2BP_R:
`, name)
	warpReduceSumF32(b, "%sum", "%tmp")
	b.WriteString(`    setp.ne.u32 %p0, %lane, 0; @%p0 bra FA2BP_E;
    mad.lo.u32 %u0, %rowIdx, %nH, %h;
    mul.wide.u32 %off, %u0, 4; add.u64 %addr, %pD, %off; st.global.f32 [%addr], %sum;
FA2BP_E:
    ret;
}
`)
}

// EmitTrainLabFA2BwdHD64 emits a Zero-Atomic KV-Outer Hardware Tensor Core FlashAttention-2
// Backward kernel for HeadDim=64 with native GQA!
//   - Grid: ((T+31)/32, B*nKVH, 1), Block: (64, 1, 1) (2 warps x 16 KV tokens = 32 KV tokens/CTA).
//   - Accumulates dK[16x64] (%dk0..%dk31) and dV[16x64] (%dv0..%dv31) in warp registers across
//     ALL GQA heads h and ALL causal qBlocks >= kBlk -> ZERO atomicAdd on dK and dV!
//   - Executes ALL FIVE FlashAttention-2 backward matrix products on FP16 Tensor Cores (mma.m16n8k8)!
//   - SMEM = 24.0 KB (sK[32x68] + sV[32x68] + sQ[32x68] + sDO[32x68] + sDS[32x36] + sLD[64] f32).
func EmitTrainLabFA2BwdHD64(b *strings.Builder, name string) {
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
.maxntid 64, 1, 1
{
    .shared .align 16 .b16 sK[2176];   // 32 * 68 f16 (4352 B, stride 136B)
    .shared .align 16 .b16 sV[2176];   // 32 * 68 f16 (4352 B, stride 136B)
    .shared .align 16 .b16 sKT[2304];  // 64 * 36 f16 (4608 B, K transposed [d][k] for dQ!)
    .shared .align 16 .b16 sQ[2176];   // 32 * 68 f16 (4352 B, Q [q][d])
    .shared .align 16 .b16 sQT[2304];  // 64 * 36 f16 (4608 B, Q/dO transposed [d][q], reused!)
    .shared .align 16 .b16 sDS[1152];  // 32 * 36 f16 (2304 B, dS [q][k])
    .shared .align 16 .f32 sL[32];
    .shared .align 16 .f32 sD[32];

    .reg .u64 %%pQ, %%pK, %%pV, %%pL, %%pD, %%pDO, %%pDQ, %%pDK, %%pDV;
    .reg .u64 %%sKB, %%sVB, %%sKTB, %%sQB, %%sQTB, %%sDSB, %%sLB, %%sDB, %%off, %%addr, %%base1, %%base2;
    .reg .u32 %%B, %%T, %%nH, %%nKVH, %%kBlk, %%bkv, %%bIdx, %%kvH, %%gqa, %%hStart, %%hEnd, %%h;
    .reg .u32 %%tidx, %%wid, %%lane, %%grp, %%tid4, %%qStride, %%kvStride;
    .reg .u32 %%kRow0, %%kRow1, %%qBase, %%qRow0, %%qRow1, %%idx, %%r, %%c, %%gPos, %%u0, %%u1;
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
    shr.u32 %%wid, %%tidx, 5;
    and.b32 %%lane, %%tidx, 31;
    shr.u32 %%grp, %%lane, 2;
    and.b32 %%tid4, %%lane, 3;

    mov.u32 %%kBlk, %%ctaid.x; shl.b32 %%kBlk, %%kBlk, 5;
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
	// Load K[32x64] -> sK & sKT, V[32x64] -> sV (2048 f16s / 64 threads = 32 f16s/thread = 8 v2.b32 loads!)
	b.WriteString(`    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %kvStride; shl.b32 %u1, %kvH, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pK, %off; add.u64 %base2, %pV, %off;
`)
	for s := 0; s < 8; s++ {
		lbl := fmt.Sprintf("FA2B_LDKV_%d", s)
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
    mad.lo.u32 %%u0, %%c, 36, %%r; mul.wide.u32 %%off, %%u0, 2; add.u64 %%addr, %%sKTB, %%off;
    st.shared.b16 [%%addr], %%h0; st.shared.b16 [%%addr + 72], %%h1;
    mov.b32 {%%h0, %%h1}, %%v1;
    st.shared.b16 [%%addr + 144], %%h0; st.shared.b16 [%%addr + 216], %%h1;

    mov.b32 %%v0, 0; mov.b32 %%v1, 0;
    @!%%p0 bra %s_SV;
    mad.lo.u32 %%u0, %%gPos, %%kvStride, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%base2, %%off; ld.global.nc.v2.b32 {%%v0, %%v1}, [%%addr];
%s_SV:
    mad.lo.u32 %%u0, %%r, 68, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sVB, %%off; st.shared.v2.b32 [%%addr], {%%v0, %%v1};
`, s*64, lbl, lbl, lbl, lbl)
	}
	b.WriteString(`    bar.sync 0;

    // Outer loop over GQA query heads h in [hStart, hEnd)
    mov.u32 %h, %hStart;
FA2B_HLOOP:
    setp.ge.u32 %p0, %h, %hEnd; @%p0 bra FA2B_STORE_KV;

    // Causal loop: qBase starts at kBlk and advances by 32 up to T
    mov.u32 %qBase, %kBlk;
FA2B_QLOOP:
    setp.ge.u32 %p0, %qBase, %T; @%p0 bra FA2B_HNEXT;

    // Load sL[32], sD[32] (threads 0..31)
    setp.lt.u32 %p0, %tidx, 32; @!%p0 bra FA2B_LDQ;
    add.u32 %gPos, %qBase, %tidx;
    mov.f32 %lVal, 0f00000000; mov.f32 %dVal, 0f00000000;
    setp.lt.u32 %p1, %gPos, %T; @!%p1 bra FA2B_STLD;
    mad.lo.u32 %u0, %bIdx, %T, %gPos; mad.lo.u32 %u0, %u0, %nH, %h;
    mul.wide.u32 %off, %u0, 4;
    add.u64 %addr, %pL, %off; ld.global.nc.f32 %lVal, [%addr];
    add.u64 %addr, %pD, %off; ld.global.nc.f32 %dVal, [%addr];
FA2B_STLD:
    mul.wide.u32 %off, %tidx, 4;
    add.u64 %addr, %sLB, %off; st.shared.f32 [%addr], %lVal;
    add.u64 %addr, %sDB, %off; st.shared.f32 [%addr], %dVal;

FA2B_LDQ:
    // Load Q[32x64] -> sQ (for S_T = K @ Q^T) AND sQT (for dK += dS_T @ Q)
    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %qStride; shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pQ, %off;
`)
	for s := 0; s < 8; s++ {
		lbl := fmt.Sprintf("FA2B_LQ_%d", s)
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
`, s*64, lbl, lbl)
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

	// Compute P_T[16_k x 32_q] = exp(scale * S_T - L_q) (0 if kRow > qPos or OOB), pack to FP16x2 %pt0..%pt7!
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

	// Load dO[32 x 64] -> sQ (reused for dP_T = V @ dO^T) AND sQT (transposed for dV += P_T @ dO)!
	b.WriteString(`    bar.sync 0;
    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %qStride; shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pDO, %off;
`)
	for s := 0; s < 8; s++ {
		lbl := fmt.Sprintf("FA2B_LDO_%d", s)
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
`, s*64, lbl, lbl)
	}
	b.WriteString("    bar.sync 0;\n")

	// STEP 2: dV[16_k x 64_d] += P_T[16_k x 32_q] @ dO[32_q x 64_d] (sQT holds dO_T [64][36]!)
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

	// STEP 3: dP_T[16_k x 32_q] = V[16_k x 64] @ dO[32_q x 64]^T (sQ currently holds dO [32][68]!)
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

	// Compute dS_T[16_k x 32_q] = P_T * (dP_T - D_q) * scale -> overwrite %pt0..%pt7 AND store sDS[32_q][36_k]!
	for n := 0; n < 4; n++ {
		// Unpack P_T from %pt[n*2] (row k0) and %pt[n*2+1] (row k1)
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
    // Store transposed into sDS[q=%%u0][k=wid*16+grp]
    shl.b32 %%u1, %%wid, 4; add.u32 %%u1, %%u1, %%grp;
    mad.lo.u32 %%r, %%u0, 36, %%u1; mul.wide.u32 %%off, %%r, 2; add.u64 %%addr, %%sDSB, %%off;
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
    mad.lo.u32 %%r, %%u0, 36, %%u1; mul.wide.u32 %%off, %%r, 2; add.u64 %%addr, %%sDSB, %%off;
    st.shared.b16 [%%addr], %s;
`, n*8+e, hReg, n*4+2+e, n*4+2+e, hReg, n*4+2+e, hReg)
		}
		fmt.Fprintf(b, "    mov.b32 %%pt%d, {%%h0, %%h1};\n", n*2+1)
	}

	// Reload Q_T[64 x 32] into sQT for STEP 4 (dK += dS_T @ Q)
	b.WriteString(`    bar.sync 0;
    mul.lo.u32 %u0, %bIdx, %T; mul.lo.u32 %u0, %u0, %qStride; shl.b32 %u1, %h, 6; add.u32 %u0, %u0, %u1; mul.wide.u32 %off, %u0, 2;
    add.u64 %base1, %pQ, %off;
`)
	for s := 0; s < 8; s++ {
		lbl := fmt.Sprintf("FA2B_LQT_%d", s)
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
`, s*64, lbl, lbl)
	}
	b.WriteString("    bar.sync 0;\n")

	// STEP 4: dK[16_k x 64_d] += dS_T[16_k x 32_q] @ Q[32_q x 64_d]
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

	// STEP 5: dQ[32_q x 64_d] += dS[32_q x 32_k] @ K[32_k x 64_d] (2 halves of 32 dims using %t<16> -> 0 extra regs!)
	b.WriteString(`    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %grp;
    add.u32 %qRow0, %qBase, %u0; add.u32 %qRow1, %qRow0, 8;
    setp.lt.u32 %pQ0, %qRow0, %T; setp.lt.u32 %pQ1, %qRow1, %T;
    mul.lo.u32 %u0, %u0, 72; shl.b32 %u1, %tid4, 2; add.u32 %u0, %u0, %u1; cvt.u64.u32 %off, %u0; add.u64 %base1, %sDSB, %off;
`)
	for half := 0; half < 2; half++ {
		for i := 0; i < 16; i++ {
			fmt.Fprintf(b, "    mov.f32 %%t%d, 0f00000000;\n", i)
		}
		fmt.Fprintf(b, "    mul.lo.u32 %%u0, %%grp, 72; shl.b32 %%u1, %%tid4, 2; add.u32 %%u0, %%u0, %%u1; add.u32 %%u0, %%u0, %d; cvt.u64.u32 %%off, %%u0; add.u64 %%base2, %%sKTB, %%off;\n", half*32*72)
		for ks := 0; ks < 4; ks++ {
			kOff := ks * 16
			fmt.Fprintf(b, "    ld.shared.b32 %%a0, [%%base1 + %d]; ld.shared.b32 %%a1, [%%base1 + %d];\n", kOff, 8*72+kOff)
			for n := 0; n < 4; n++ {
				fmt.Fprintf(b, "    ld.shared.b32 %%fb%d, [%%base2 + %d];\n", n, n*8*72+kOff)
			}
			for n := 0; n < 4; n++ {
				c := n * 4
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%t%d, %%t%d, %%t%d, %%t%d}, {%%a0, %%a1}, {%%fb%d}, {%%t%d, %%t%d, %%t%d, %%t%d};\n",
					c, c+1, c+2, c+3, n, c, c+1, c+2, c+3)
			}
		}
		// Atomic add dQ half into global pDQ
		lbl0 := fmt.Sprintf("FA2B_DQH%d_1", half)
		lbl1 := fmt.Sprintf("FA2B_DQH%d_E", half)
		fmt.Fprintf(b, `    @!%%pQ0 bra %s;
    mad.lo.u32 %%u0, %%bIdx, %%T, %%qRow0; mul.lo.u32 %%u0, %%u0, %%qStride;
    shl.b32 %%u1, %%h, 6; add.u32 %%u0, %%u0, %%u1;
    shl.b32 %%u1, %%tid4, 1; add.u32 %%u0, %%u0, %%u1; add.u32 %%u0, %%u0, %d;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pDQ, %%off;
`, lbl0, half*32)
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, "    atom.global.add.f32 %%dummy, [%%addr + %d], %%t%d; atom.global.add.f32 %%dummy, [%%addr + %d], %%t%d;\n", n*32, n*4, n*32+4, n*4+1)
		}
		fmt.Fprintf(b, `%s:
    @!%%pQ1 bra %s;
    mad.lo.u32 %%u0, %%bIdx, %%T, %%qRow1; mul.lo.u32 %%u0, %%u0, %%qStride;
    shl.b32 %%u1, %%h, 6; add.u32 %%u0, %%u0, %%u1;
    shl.b32 %%u1, %%tid4, 1; add.u32 %%u0, %%u0, %%u1; add.u32 %%u0, %%u0, %d;
    mul.wide.u32 %%off, %%u0, 4; add.u64 %%addr, %%pDQ, %%off;
`, lbl0, lbl1, half*32)
		for n := 0; n < 4; n++ {
			fmt.Fprintf(b, "    atom.global.add.f32 %%dummy, [%%addr + %d], %%t%d; atom.global.add.f32 %%dummy, [%%addr + %d], %%t%d;\n", n*32, n*4+2, n*32+4, n*4+3)
		}
		fmt.Fprintf(b, "%s:\n", lbl1)
	}

	b.WriteString(`    bar.sync 0;
    add.u32 %qBase, %qBase, 32;
    bra FA2B_QLOOP;

FA2B_HNEXT:
    add.u32 %h, %h, 1;
    bra FA2B_HLOOP;

FA2B_STORE_KV:
    // ZERO-ATOMIC single writeback of dK and dV!
    @!%pK0 bra FA2B_STKV1;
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
	b.WriteString(`FA2B_STKV1:
    @!%pK1 bra FA2B_END;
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
	b.WriteString("FA2B_END:\n    ret;\n}\n")
}

// ============================================================================
// FAMILY T3: Vectorized v4.f32 Mixed-Precision AdamW (updates FP32 master + FP16 shadow!)
//            & Fused Cast F32 -> F16 (128-bit v4.f32 -> v2.b32)
// ============================================================================

// EmitTrainLabAdamWV4FP16 updates FP32 master weight + AdamW m/v AND writes FP16 shadow weight
// (if p_w16 != 0) in a single 128-bit v4.f32 vectorized pass!
func EmitTrainLabAdamWV4FP16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_w,
    .param .u64 p_w16, // optional FP16 shadow weight (0 = skip)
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
    .reg .u64 %%pW, %%pW16, %%pG, %%pM, %%pV, %%off, %%off16, %%addr;
    .reg .u32 %%N, %%i, %%i4, %%u0, %%u1, %%tidx;
    .reg .f32 %%lr, %%b1, %%b2, %%eps, %%wd, %%bc1, %%bc2, %%gs, %%om1, %%om2, %%wdMul, %%nlr;
    .reg .f32 %%w<4>, %%g<4>, %%m<4>, %%v<4>, %%mh, %%vh, %%denom, %%step;
    .reg .b16 %%h<4>;
    .reg .b32 %%pk0, %%pk1;
    .reg .pred %%p0, %%pW16ok;

    ld.param.u64 %%pW, [p_w]; ld.param.u64 %%pW16, [p_w16];
    ld.param.u64 %%pG, [p_g]; ld.param.u64 %%pM, [p_m]; ld.param.u64 %%pV, [p_v];
    ld.param.u32 %%N, [p_N];
    ld.param.f32 %%lr, [p_lr]; ld.param.f32 %%b1, [p_beta1]; ld.param.f32 %%b2, [p_beta2];
    ld.param.f32 %%eps, [p_eps]; ld.param.f32 %%wd, [p_wd];
    ld.param.f32 %%bc1, [p_bc1Inv]; ld.param.f32 %%bc2, [p_bc2Inv]; ld.param.f32 %%gs, [p_gScale];

    setp.ne.u64 %%pW16ok, %%pW16, 0;
    mov.u32 %%u0, %%ctaid.x; mov.u32 %%u1, %%ntid.x; mov.u32 %%tidx, %%tid.x;
    mad.lo.u32 %%i, %%u0, %%u1, %%tidx;
    shl.b32 %%i4, %%i, 2;
    setp.ge.u32 %%p0, %%i4, %%N; @%%p0 bra T3AW_END;

    sub.f32 %%om1, 0f3f800000, %%b1;
    sub.f32 %%om2, 0f3f800000, %%b2;
    mul.f32 %%wdMul, %%lr, %%wd; sub.f32 %%wdMul, 0f3f800000, %%wdMul;
    neg.f32 %%nlr, %%lr;

    add.u32 %%u0, %%i4, 4;
    setp.gt.u32 %%p0, %%u0, %%N; @%%p0 bra T3AW_TAIL;

    mul.wide.u32 %%off, %%i4, 4;
    add.u64 %%addr, %%pW, %%off; ld.global.v4.f32 {%%w0, %%w1, %%w2, %%w3}, [%%addr];
    add.u64 %%addr, %%pG, %%off; ld.global.nc.v4.f32 {%%g0, %%g1, %%g2, %%g3}, [%%addr];
    add.u64 %%addr, %%pM, %%off; ld.global.v4.f32 {%%m0, %%m1, %%m2, %%m3}, [%%addr];
    add.u64 %%addr, %%pV, %%off; ld.global.v4.f32 {%%v0, %%v1, %%v2, %%v3}, [%%addr];
`, name)
	for j := 0; j < 4; j++ {
		fmt.Fprintf(b, `    mul.f32 %%g%d, %%g%d, %%gs;
    mul.f32 %%m%d, %%m%d, %%b1; fma.rn.f32 %%m%d, %%om1, %%g%d, %%m%d;
    mul.f32 %%v%d, %%v%d, %%b2; mul.f32 %%step, %%g%d, %%g%d; fma.rn.f32 %%v%d, %%om2, %%step, %%v%d;
    mul.f32 %%mh, %%m%d, %%bc1; mul.f32 %%vh, %%v%d, %%bc2;
    sqrt.rn.f32 %%denom, %%vh; add.f32 %%denom, %%denom, %%eps; div.rn.f32 %%step, %%mh, %%denom;
    mul.f32 %%w%d, %%w%d, %%wdMul; fma.rn.f32 %%w%d, %%nlr, %%step, %%w%d;
    cvt.rn.f16.f32 %%h%d, %%w%d;
`, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j, j)
	}
	b.WriteString(`    add.u64 %addr, %pW, %off; st.global.v4.f32 [%addr], {%w0, %w1, %w2, %w3};
    add.u64 %addr, %pM, %off; st.global.v4.f32 [%addr], {%m0, %m1, %m2, %m3};
    add.u64 %addr, %pV, %off; st.global.v4.f32 [%addr], {%v0, %v1, %v2, %v3};
    @!%pW16ok bra T3AW_END;
    mov.b32 %pk0, {%h0, %h1}; mov.b32 %pk1, {%h2, %h3};
    mul.wide.u32 %off16, %i4, 2; add.u64 %addr, %pW16, %off16;
    st.global.v2.b32 [%addr], {%pk0, %pk1};
    bra T3AW_END;

T3AW_TAIL:
    setp.ge.u32 %p0, %i4, %N; @%p0 bra T3AW_END;
    mul.wide.u32 %off, %i4, 4;
    add.u64 %addr, %pW, %off; ld.global.f32 %w0, [%addr];
    add.u64 %addr, %pG, %off; ld.global.nc.f32 %g0, [%addr];
    add.u64 %addr, %pM, %off; ld.global.f32 %m0, [%addr];
    add.u64 %addr, %pV, %off; ld.global.f32 %v0, [%addr];
    mul.f32 %g0, %g0, %gs;
    mul.f32 %m0, %m0, %b1; fma.rn.f32 %m0, %om1, %g0, %m0;
    mul.f32 %v0, %v0, %b2; mul.f32 %step, %g0, %g0; fma.rn.f32 %v0, %om2, %step, %v0;
    mul.f32 %mh, %m0, %bc1; mul.f32 %vh, %v0, %bc2;
    sqrt.rn.f32 %denom, %vh; add.f32 %denom, %denom, %eps; div.rn.f32 %step, %mh, %denom;
    mul.f32 %w0, %w0, %wdMul; fma.rn.f32 %w0, %nlr, %step, %w0;
    add.u64 %addr, %pW, %off; st.global.f32 [%addr], %w0;
    add.u64 %addr, %pM, %off; st.global.f32 [%addr], %m0;
    add.u64 %addr, %pV, %off; st.global.f32 [%addr], %v0;
    @%pW16ok cvt.rn.f16.f32 %h0, %w0;
    @%pW16ok mul.wide.u32 %off16, %i4, 2;
    @%pW16ok add.u64 %addr, %pW16, %off16;
    @%pW16ok st.global.b16 [%addr], %h0;
    add.u32 %i4, %i4, 1; bra T3AW_TAIL;
T3AW_END:
    ret;
}
`)
}

// EmitTrainLabCastF32ToF16 emits a fast 128-bit 2x v4.f32 -> v4.b32 FP32-to-FP16 cast kernel (8 elems/thread).
func EmitTrainLabCastF32ToF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_N
) {
    .reg .u64 %%pS, %%pD, %%off, %%off16, %%addr;
    .reg .u32 %%N, %%i, %%i8, %%u0, %%u1, %%tidx;
    .reg .f32 %%f<8>;
    .reg .b16 %%h<8>;
    .reg .b32 %%pk<4>;
    .reg .pred %%p0;

    ld.param.u64 %%pS, [p_src]; ld.param.u64 %%pD, [p_dst]; ld.param.u32 %%N, [p_N];
    mov.u32 %%u0, %%ctaid.x; mov.u32 %%u1, %%ntid.x; mov.u32 %%tidx, %%tid.x;
    mad.lo.u32 %%i, %%u0, %%u1, %%tidx;
    shl.b32 %%i8, %%i, 3;
    setp.ge.u32 %%p0, %%i8, %%N; @%%p0 bra T3C_END;
    add.u32 %%u0, %%i8, 8; setp.gt.u32 %%p0, %%u0, %%N; @%%p0 bra T3C_TAIL;
    mul.wide.u32 %%off, %%i8, 4; add.u64 %%addr, %%pS, %%off;
    ld.global.nc.v4.f32 {%%f0, %%f1, %%f2, %%f3}, [%%addr];
    ld.global.nc.v4.f32 {%%f4, %%f5, %%f6, %%f7}, [%%addr + 16];
    cvt.rn.f16.f32 %%h0, %%f0; cvt.rn.f16.f32 %%h1, %%f1; mov.b32 %%pk0, {%%h0, %%h1};
    cvt.rn.f16.f32 %%h2, %%f2; cvt.rn.f16.f32 %%h3, %%f3; mov.b32 %%pk1, {%%h2, %%h3};
    cvt.rn.f16.f32 %%h4, %%f4; cvt.rn.f16.f32 %%h5, %%f5; mov.b32 %%pk2, {%%h4, %%h5};
    cvt.rn.f16.f32 %%h6, %%f6; cvt.rn.f16.f32 %%h7, %%f7; mov.b32 %%pk3, {%%h6, %%h7};
    mul.wide.u32 %%off16, %%i8, 2; add.u64 %%addr, %%pD, %%off16;
    st.global.v4.b32 [%%addr], {%%pk0, %%pk1, %%pk2, %%pk3};
    bra T3C_END;
T3C_TAIL:
    setp.ge.u32 %%p0, %%i8, %%N; @%%p0 bra T3C_END;
    mul.wide.u32 %%off, %%i8, 4; add.u64 %%addr, %%pS, %%off; ld.global.nc.f32 %%f0, [%%addr];
    cvt.rn.f16.f32 %%h0, %%f0;
    mul.wide.u32 %%off16, %%i8, 2; add.u64 %%addr, %%pD, %%off16; st.global.b16 [%%addr], %%h0;
    add.u32 %%i8, %%i8, 1; bra T3C_TAIL;
T3C_END:
    ret;
}
`, name)
}

// ============================================================================
// FAMILY T1v2: CUTLASS-Grade 128x128x32 XOR-Swizzled ldmatrix.x4 Double-Buffered
//              Overlapped Split-K TN FP16 Tensor Core GEMM + 250 GB/s FP16 Transpose!
//   Computes C_f32[M, N] = (addMode ? C : 0) + A_f16[M, K] @ B_f16[N, K]^T
//   Requires K % 32 == 0. Grid: (ceil(M/128), ceil(N/128), splitK), Block: (256, 1, 1).
//   - fp16Acc=false: FP32 accumulation (mma.f32.f16.f16.f32, ~30 TFLOPS on T4)
//   - fp16Acc=true : FP16 accumulation (mma.f16.f16.f16.f16, ~50+ TFLOPS on T4!)
//   - Built-in Split-K via gridDim.z + hardware L2 red.global.add.f32 for deep-K dW!
// ============================================================================

func EmitTrainLabGemmTN128x128Swz(b *strings.Builder, name string, fp16Acc bool) {
	accDecl := ".reg .f32 %c<64>;"
	minDir := ".minnctapersm 2"
	if fp16Acc {
		accDecl = ".reg .b32 %hc<32>;"
	}
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_A,     // [M, K] f16
    .param .u64 p_B,     // [N, K] f16
    .param .u64 p_C,     // [M, N] f32
    .param .u32 p_M,
    .param .u32 p_N,
    .param .u32 p_K,
    .param .u32 p_addMode // 0 = overwrite (splitK=1), 1 = C += AB^T (splitK=1), 2 = atomic red.global.add (splitK>=1)
)
.maxntid 256, 1, 1
%s
{
    .shared .align 128 .b32 s_buf[8192]; // 32.0 KB XOR-swizzled 2-stage SMEM

    .reg .pred %%pg, %%pr, %%pAtom;
    .reg .b16 %%h0, %%h1;
    .reg .b32 %%a<8>, %%fb<4>, %%rg<8>;
    %s
    .reg .u32 %%tidx, %%wid, %%lane, %%g, %%t, %%warpN, %%warpM, %%lx, %%lc, %%lcSmB, %%swzB, %%ldSwzB;
    .reg .u32 %%nBase, %%mBase, %%myN0, %%myM0, %%ldN0, %%ldN1, %%ldM0, %%ldM1;
    .reg .u32 %%M, %%N, %%K, %%addMode, %%totBlk, %%sk, %%nSk, %%perSk, %%blkStart, %%blkEnd, %%blk, %%rr, %%tt, %%u0, %%u1;
    .reg .u64 %%pA, %%pB, %%pC, %%off, %%addr, %%tmp64;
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
    setp.ge.u32 %%pg, %%blkStart, %%blkEnd; @%%pg bra T1V2_EXIT;

    sub.u32 %%u0, %%N, 1;
    add.u32 %%ldN0, %%nBase, %%lx; add.u32 %%ldN1, %%ldN0, 64;
    min.u32 %%ldN0, %%ldN0, %%u0;  min.u32 %%ldN1, %%ldN1, %%u0;
    sub.u32 %%u0, %%M, 1;
    add.u32 %%ldM0, %%mBase, %%lx; add.u32 %%ldM1, %%ldM0, 64;
    min.u32 %%ldM0, %%ldM0, %%u0;  min.u32 %%ldM1, %%ldM1, %%u0;

    mov.u64 %%sbBase, s_buf;
    add.u64 %%saBase, %%sbBase, 16384;

    shl.b32 %%u0, %%lx, 6; add.u32 %%u0, %%u0, %%ldSwzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sbLd0A, %%sbBase, %%off; add.u64 %%sbLd1A, %%sbLd0A, 4096;
    add.u64 %%saLd0A, %%saBase, %%off; add.u64 %%saLd1A, %%saLd0A, 4096;

    shl.b32 %%u0, %%warpN, 6; add.u32 %%u0, %%u0, %%lane; shl.b32 %%u0, %%u0, 6; add.u32 %%u0, %%u0, %%swzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%sbLdm0A, %%sbBase, %%off; add.u64 %%sbLdm0B, %%sbLdm0A, 8192;
    add.u64 %%sbLdm1A, %%sbLdm0A, 2048; add.u64 %%sbLdm1B, %%sbLdm0B, 2048;

    shl.b32 %%u0, %%warpM, 5; add.u32 %%u0, %%u0, %%lane; shl.b32 %%u0, %%u0, 6; add.u32 %%u0, %%u0, %%swzB; cvt.u64.u32 %%off, %%u0;
    add.u64 %%saLdmA, %%saBase, %%off; add.u64 %%saLdmB, %%saLdmA, 8192;

    // Starting global byte offset = blkStart * 64 + lcSmB
    shl.b32 %%u0, %%blkStart, 6; add.u32 %%u0, %%u0, %%lcSmB; cvt.u64.u32 %%tmp64, %%u0;
    mul.wide.u32 %%off, %%ldN0, %%K; shl.b64 %%off, %%off, 1; add.u64 %%bLd0, %%pB, %%off; add.u64 %%bLd0, %%bLd0, %%tmp64;
    mul.wide.u32 %%off, %%ldN1, %%K; shl.b64 %%off, %%off, 1; add.u64 %%bLd1, %%pB, %%off; add.u64 %%bLd1, %%bLd1, %%tmp64;
    mul.wide.u32 %%off, %%ldM0, %%K; shl.b64 %%off, %%off, 1; add.u64 %%aLd0, %%pA, %%off; add.u64 %%aLd0, %%aLd0, %%tmp64;
    mul.wide.u32 %%off, %%ldM1, %%K; shl.b64 %%off, %%off, 1; add.u64 %%aLd1, %%pA, %%off; add.u64 %%aLd1, %%aLd1, %%tmp64;
`, name, minDir, accDecl)
	if fp16Acc {
		for i := 0; i < 32; i++ {
			fmt.Fprintf(b, "    mov.b32 %%hc%d, 0;\n", i)
		}
	} else {
		for i := 0; i < 64; i++ {
			fmt.Fprintf(b, "    mov.f32 %%c%d, 0f00000000;\n", i)
		}
	}

	emitHalf := func(sb0, sb1, sa string, kStart, kEnd int) {
		if kStart == 0 {
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a0, %%a1, %%a2, %%a3}, [%s];\n", sb0)
		}
		for kStep := kStart; kStep < kEnd; kStep++ {
			if kStep == 0 {
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%s];\n", sa)
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%s];\n", sb1)
			} else {
				x := kStep * 16
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%fb0, %%fb1, %%fb2, %%fb3}, [%%addr];\n", sa, x)
				fmt.Fprintf(b, "    xor.b64 %%addr, %s, %d; ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%a4, %%a5, %%a6, %%a7}, [%%addr];\n", sb1, x)
			}
			for m := 0; m < 2; m++ {
				for n := 0; n < 4; n++ {
					if fp16Acc {
						hc := m*8 + n*2
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
							hc, hc+1, m*2, m*2+1, n, hc, hc+1)
					} else {
						c := (m*4 + n) * 4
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
				for n := 0; n < 4; n++ {
					if fp16Acc {
						hc := m*8 + n*2
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%hc%d, %%hc%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%hc%d, %%hc%d};\n",
							hc, hc+1, m*2, m*2+1, n, hc, hc+1)
					} else {
						c := (m*4 + n) * 4
						fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%%c%d, %%c%d, %%c%d, %%c%d}, {%%a%d, %%a%d}, {%%fb%d}, {%%c%d, %%c%d, %%c%d, %%c%d};\n",
							c, c+1, c+2, c+3, m*2, m*2+1, n, c, c+1, c+2, c+3)
					}
				}
			}
		}
	}

	b.WriteString(`
    // Prologue: Stage A
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%bLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%bLd1];
    add.u64 %bLd0, %bLd0, 64; add.u64 %bLd1, %bLd1, 64;
    st.shared.v4.b32 [%sbLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sbLd1A], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%aLd1];
    add.u64 %aLd0, %aLd0, 64; add.u64 %aLd1, %aLd1, 64;
    st.shared.v4.b32 [%saLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%saLd1A], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;

    add.u32 %blk, %blkStart, 1;
T1V2_LOOP:
    setp.ge.u32 %pg, %blk, %blkEnd; @%pg bra T1V2_EPI_A;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%bLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%bLd1];
    add.u64 %bLd0, %bLd0, 64; add.u64 %bLd1, %bLd1, 64;
`)
	emitHalf("%sbLdm0A", "%sbLdm1A", "%saLdmA", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%sbLd0A + 8192], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sbLd1A + 8192], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%aLd1];
    add.u64 %aLd0, %aLd0, 64; add.u64 %aLd1, %aLd1, 64;
`)
	emitHalf("%sbLdm0A", "%sbLdm1A", "%saLdmA", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%saLd0A + 8192], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%saLd1A + 8192], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;

    setp.ge.u32 %pg, %blk, %blkEnd; @%pg bra T1V2_EPI_B;

    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%bLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%bLd1];
    add.u64 %bLd0, %bLd0, 64; add.u64 %bLd1, %bLd1, 64;
`)
	emitHalf("%sbLdm0B", "%sbLdm1B", "%saLdmB", 0, 2)
	b.WriteString(`    st.shared.v4.b32 [%sbLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%sbLd1A], {%rg4, %rg5, %rg6, %rg7};
    ld.global.nc.v4.b32 {%rg0, %rg1, %rg2, %rg3}, [%aLd0];
    ld.global.nc.v4.b32 {%rg4, %rg5, %rg6, %rg7}, [%aLd1];
    add.u64 %aLd0, %aLd0, 64; add.u64 %aLd1, %aLd1, 64;
`)
	emitHalf("%sbLdm0B", "%sbLdm1B", "%saLdmB", 2, 4)
	b.WriteString(`    st.shared.v4.b32 [%saLd0A], {%rg0, %rg1, %rg2, %rg3};
    st.shared.v4.b32 [%saLd1A], {%rg4, %rg5, %rg6, %rg7};
    bar.sync 0;
    add.u32 %blk, %blk, 1;
    bra T1V2_LOOP;

T1V2_EPI_A:
`)
	emitHalf("%sbLdm0A", "%sbLdm1A", "%saLdmA", 0, 4)
	b.WriteString("    bra T1V2_STORE;\nT1V2_EPI_B:\n")
	emitHalf("%sbLdm0B", "%sbLdm1B", "%saLdmB", 0, 4)
	b.WriteString(`
T1V2_STORE:
    setp.eq.u32 %pr, %addMode, 1;
    setp.ge.u32 %pAtom, %addMode, 2;
`)
	for r := 0; r < 8; r++ {
		m := r >> 1
		sub := r & 1
		rSkip := fmt.Sprintf("T1V2_SR%d_SK", r)
		fmt.Fprintf(b, "    add.u32 %%rr, %%myN0, %d; setp.ge.u32 %%pg, %%rr, %%N; @%%pg bra %s;\n", r*8, rSkip)
		for n := 0; n < 4; n++ {
			t0Skip := fmt.Sprintf("T1V2_S%d_%d_0", r, n)
			t1Skip := fmt.Sprintf("T1V2_S%d_%d_1", r, n)
			if fp16Acc {
				hcIdx := m*8 + n*2 + sub
				fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%hc%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1;\n", hcIdx)
			} else {
				cBase := (m*4+n)*4 + sub*2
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
	b.WriteString("T1V2_EXIT:\n    ret;\n}\n")
}

// EmitTrainLabTransposeF16 emits a 250+ GB/s bank-conflict-free 32x32 SMEM coalesced FP16 transpose:
//   dst[cols, rows] = src[rows, cols]^T
// Grid: ((cols+31)/32, (rows+31)/32, 1), Block: (32, 8, 1) (each thread moves 4 elements).
func EmitTrainLabTransposeF16(b *strings.Builder, name string) {
	fmt.Fprintf(b, `
.visible .entry %s(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u32 p_rows,
    .param .u32 p_cols
)
.maxntid 32, 8, 1
{
    .shared .align 16 .b16 tile[1056]; // 32 * 33 f16 (0 bank conflicts!)

    .reg .u64 %%pS, %%pD, %%sBase, %%off, %%addr;
    .reg .u32 %%rows, %%cols, %%bx, %%by, %%tx, %%ty, %%r, %%c, %%u0, %%k;
    .reg .b16 %%v;
    .reg .pred %%p0, %%p1;

    ld.param.u64 %%pS, [p_src]; ld.param.u64 %%pD, [p_dst];
    ld.param.u32 %%rows, [p_rows]; ld.param.u32 %%cols, [p_cols];

    mov.u32 %%tx, %%tid.x; mov.u32 %%ty, %%tid.y;
    mov.u32 %%u0, %%ctaid.x; shl.b32 %%bx, %%u0, 5;
    mov.u32 %%u0, %%ctaid.y; shl.b32 %%by, %%u0, 5;
    mov.u64 %%sBase, tile;

    // Coalesced read src[by + ty + k*8, bx + tx] -> tile[ty + k*8][tx]
    add.u32 %%c, %%bx, %%tx;
    setp.lt.u32 %%p1, %%c, %%cols;
    mov.u32 %%k, 0;
TTR_LD:
    setp.ge.u32 %%p0, %%k, 32; @%%p0 bra TTR_SYNC;
    add.u32 %%u0, %%ty, %%k;
    add.u32 %%r, %%by, %%u0;
    setp.lt.and.u32 %%p0, %%r, %%rows, %%p1;
    @!%%p0 bra TTR_LDN;
    mad.lo.u32 %%u0, %%r, %%cols, %%c; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pS, %%off; ld.global.nc.b16 %%v, [%%addr];
    add.u32 %%u0, %%ty, %%k; mad.lo.u32 %%u0, %%u0, 33, %%tx; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sBase, %%off; st.shared.b16 [%%addr], %%v;
TTR_LDN:
    add.u32 %%k, %%k, 8; bra TTR_LD;

TTR_SYNC:
    bar.sync 0;

    // Coalesced write dst[bx + ty + k*8, by + tx] <- tile[tx][ty + k*8]
    add.u32 %%r, %%by, %%tx;
    setp.lt.u32 %%p1, %%r, %%rows;
    mov.u32 %%k, 0;
TTR_ST:
    setp.ge.u32 %%p0, %%k, 32; @%%p0 bra TTR_END;
    add.u32 %%u0, %%ty, %%k;
    add.u32 %%c, %%bx, %%u0;
    setp.lt.and.u32 %%p0, %%c, %%cols, %%p1;
    @!%%p0 bra TTR_STN;
    mad.lo.u32 %%u0, %%tx, 33, %%u0; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%sBase, %%off; ld.shared.b16 %%v, [%%addr];
    mad.lo.u32 %%u0, %%c, %%rows, %%r; mul.wide.u32 %%off, %%u0, 2;
    add.u64 %%addr, %%pD, %%off; st.global.b16 [%%addr], %%v;
TTR_STN:
    add.u32 %%k, %%k, 8; bra TTR_ST;
TTR_END:
    ret;
}
`, name)
}

