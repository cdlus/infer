package ptx

import (
	"fmt"
	"strings"
)

// emitSamplingKernels emits FlashInfer-style sorting-free GPU Dual-Pivot Rejection Sampling
// (`sample_topkp_minp_f32`).
//
// Eliminates the full-vocabulary D2H PCIe logits transfer (608 KB at B=1, 39 MB/step at B=64
// on Qwen3 151,936 vocab!) and CPU sorting for non-greedy generation (temp > 0, top_k, top_p, min_p).
//
// Algorithm:
//   - Grid: (B, 1, 1), Block: (256, 1, 1) — 1 CTA per sequence, returns 4 bytes (uint32 token ID) per seq!
//   - Fast-path: temp <= 0 || topK == 1 -> single-pass exact argmax.
//   - Pass 1: Coalesced scan for block-wide (maxLogit, argmaxIdx).
//   - Pass 2: Full softmax sum + min_p lower-bound logit filter + exact parallel weighted reservoir
//             sampling (merges 256 thread reservoirs in an 8-step tree with exact prob wB/(wA+wB)).
//             If topK == 0 && topP >= 1.0 -> returns immediately in 2 passes!
//   - Pass 3+ (Dual-Pivot Rejection Loop, max 16 rounds):
//             Simultaneously evaluates candidate pivot `candLogit` AND midpoint pivot
//             `midL = 0.5*(lowL + highL)` in a single coalesced pass, computing exact rank
//             (`cntAbove`), cumulative mass (`sumAbove`), AND pre-drawing the next exact weighted
//             reservoir sample strictly above each pivot.
//             - Peaked distributions accept on round 1 (100% exact distribution, zero sort).
//             - Flat/adversarial distributions halve [lowL, highL] every round -> O(log V) convergence.
func emitSamplingKernels(b *strings.Builder) {
	b.WriteString(`
.visible .entry sample_topkp_minp_f32(
    .param .u64 p_logits,
    .param .u64 p_outToks,
    .param .u32 p_V,
    .param .f32 p_temp,
    .param .u32 p_topK,
    .param .f32 p_topP,
    .param .f32 p_minP,
    .param .u64 p_seed
) {
    // SMEM layout (8 warps):
    //   s_f0[8]  (0..31):    primary f32 (maxLogit / fullSum / sumCand)
    //   s_f1[8]  (32..63):   secondary f32 (sumMid / candLogit)
    //   s_f2[8]  (64..95):   reservoir A weight sum
    //   s_f3[8]  (96..127):  reservoir A logit
    //   s_f4[8]  (128..159): reservoir B weight sum
    //   s_f5[8]  (160..191): reservoir B logit
    //   s_u0[8]  (192..223): primary u32 (argmaxIdx / cntCand)
    //   s_u1[8]  (224..255): secondary u32 (cntMid)
    //   s_u2[8]  (256..287): reservoir A idx
    //   s_u3[8]  (288..319): reservoir B idx
    //   s_bc[16] (320..383): broadcast scalars across CTA
    .shared .align 16 .b32 s_mem[96];

    .reg .pred %p<12>, %pTopK, %pTopP, %pGreedy, %pCand, %pMid;
    .reg .u32 %tidx, %wid, %lane, %bIdx, %V, %topK, %i, %rng, %round;
    .reg .u32 %bestIdx, %candIdx, %cIdx, %mIdx, %cntC, %cntM, %oIdx, %u0, %u1, %done;
    .reg .u64 %pLog, %pOut, %seed, %off, %addr, %sBase, %sAddr;
    .reg .f32 %temp, %invTemp, %topP, %minP, %maxL, %lowL, %highL, %midL, %candL, %totalSum, %pLim;
    .reg .f32 %x, %d, %w, %fullSum, %cSum, %cL, %mSum, %mL, %oSum, %oL, %uRand, %tmp, %tmp2;

    ld.param.u64 %pLog, [p_logits];
    ld.param.u64 %pOut, [p_outToks];
    ld.param.u32 %V, [p_V];
    ld.param.f32 %temp, [p_temp];
    ld.param.u32 %topK, [p_topK];
    ld.param.f32 %topP, [p_topP];
    ld.param.f32 %minP, [p_minP];
    ld.param.u64 %seed, [p_seed];

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    mov.u32 %bIdx, %ctaid.x;
    mov.u64 %sBase, s_mem;

    // Offset logits pointer to sequence bIdx: pLog + bIdx * V * 4
    mul.wide.u32 %off, %bIdx, %V;
    shl.b64 %off, %off, 2;
    add.u64 %pLog, %pLog, %off;

    // Per-thread xorshift32/SplitMix seed (unique per sequence & thread)
    cvt.u32.u64 %u0, %seed;
    shr.u64 %off, %seed, 32;
    cvt.u32.u64 %u1, %off;
    xor.b32 %rng, %u0, %u1;
    mad.lo.u32 %u0, %bIdx, 2654435761, %tidx;
    mad.lo.u32 %rng, %u0, 2246822519, %rng;
    xor.b32 %rng, %rng, 0x9E3779B9;
    setp.eq.u32 %p0, %rng, 0;
    @%p0 mov.u32 %rng, 0x6C8E9CF5;

    // =========================================================================
    // PASS 1: Coalesced scan for exact block-wide (maxLogit, argmaxIdx)
    // =========================================================================
    mov.f32 %maxL, 0fFF7FFFFF;
    mov.u32 %bestIdx, 0;
    mov.u32 %i, %tidx;
SMP_P1:
    setp.ge.u32 %p0, %i, %V; @%p0 bra SMP_P1_DONE;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pLog, %off;
    ld.global.nc.f32 %x, [%addr];
    setp.gt.f32 %p1, %x, %maxL;
    @%p1 mov.f32 %maxL, %x;
    @%p1 mov.u32 %bestIdx, %i;
    add.u32 %i, %i, 256;
    bra SMP_P1;
SMP_P1_DONE:
`)
	// Warp-reduce (maxL, bestIdx)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%tmp, %%maxL, %d, 31, 0xffffffff;\n", off)
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%oIdx, %%bestIdx, %d, 31, 0xffffffff;\n", off)
		b.WriteString("    setp.gt.f32 %p0, %tmp, %maxL;\n")
		b.WriteString("    setp.eq.f32 %p1, %tmp, %maxL;\n")
		b.WriteString("    setp.lt.and.u32 %p1, %oIdx, %bestIdx, %p1;\n")
		b.WriteString("    or.pred %p0, %p0, %p1;\n")
		b.WriteString("    @%p0 mov.f32 %maxL, %tmp;\n")
		b.WriteString("    @%p0 mov.u32 %bestIdx, %oIdx;\n")
	}
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %sAddr, %sBase, %off;
    @%p0 st.shared.f32 [%sAddr], %maxL;
    @%p0 st.shared.u32 [%sAddr + 192], %bestIdx;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra SMP_P1_WAIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %maxL, 0fFF7FFFFF; mov.u32 %bestIdx, 0;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %sAddr, %sBase, %off;
    @%p1 ld.shared.f32 %maxL, [%sAddr];
    @%p1 ld.shared.u32 %bestIdx, [%sAddr + 192];
`)
	for _, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%tmp, %%maxL, %d, 31, 0xffffffff;\n", off)
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%oIdx, %%bestIdx, %d, 31, 0xffffffff;\n", off)
		b.WriteString("    setp.gt.f32 %p0, %tmp, %maxL;\n")
		b.WriteString("    setp.eq.f32 %p1, %tmp, %maxL;\n")
		b.WriteString("    setp.lt.and.u32 %p1, %oIdx, %bestIdx, %p1;\n")
		b.WriteString("    or.pred %p0, %p0, %p1;\n")
		b.WriteString("    @%p0 mov.f32 %maxL, %tmp;\n")
		b.WriteString("    @%p0 mov.u32 %bestIdx, %oIdx;\n")
	}
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 st.shared.f32 [%sBase + 320], %maxL;
    @%p1 st.shared.u32 [%sBase + 324], %bestIdx;
SMP_P1_WAIT:
    bar.sync 0;
    ld.shared.f32 %maxL, [%sBase + 320];
    ld.shared.u32 %bestIdx, [%sBase + 324];

    // Greedy fast-path: temp <= 0.0 || topK == 1
    setp.le.f32 %p0, %temp, 0f00000000;
    setp.eq.u32 %p1, %topK, 1;
    or.pred %pGreedy, %p0, %p1;
    @!%pGreedy bra SMP_STOCH;
    setp.eq.u32 %p0, %tidx, 0;
    @%p0 mul.wide.u32 %off, %bIdx, 4;
    @%p0 add.u64 %addr, %pOut, %off;
    @%p0 st.global.u32 [%addr], %bestIdx;
    ret;

SMP_STOCH:
    div.rn.f32 %invTemp, 0f3F800000, %temp;
    // lowL = (minP > 0) ? (maxL + temp * ln(minP)) : -1e30
    // ln(minP) = lg2(minP) * ln(2)  (ln(2) = 0x3F317218)
    mov.f32 %lowL, 0fF1A00000; // -1.58e30
    setp.gt.f32 %p0, %minP, 0f00000000;
    @%p0 lg2.approx.f32 %tmp, %minP;
    @%p0 mul.f32 %tmp, %tmp, 0f3F317218;
    @%p0 fma.rn.f32 %lowL, %temp, %tmp, %maxL;
    mov.f32 %highL, %maxL;

    // =========================================================================
    // PASS 2: Full softmax denominator + exact parallel weighted reservoir draw
    // =========================================================================
    mov.f32 %fullSum, 0f00000000;
    mov.f32 %cSum, 0f00000000;
    mov.u32 %cIdx, %bestIdx;
    mov.f32 %cL, %maxL;
    mov.u32 %cntC, 0;
    mov.u32 %i, %tidx;
SMP_P2:
    setp.ge.u32 %p0, %i, %V; @%p0 bra SMP_P2_DONE;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pLog, %off;
    ld.global.nc.f32 %x, [%addr];
    sub.f32 %d, %x, %maxL;
    mul.f32 %d, %d, %invTemp;
    setp.lt.f32 %p1, %d, 0fC1A00000; // < -20.0 -> exp < 2e-9, skip ex2!
    @%p1 bra SMP_P2_NEXT;
    mul.f32 %tmp, %d, 0f3FB8AA3B;    // * log2(e)
    ex2.approx.f32 %w, %tmp;
    add.f32 %fullSum, %fullSum, %w;
    setp.lt.f32 %p2, %x, %lowL;
    @%p2 bra SMP_P2_NEXT;
    add.u32 %cntC, %cntC, 1;
    add.f32 %cSum, %cSum, %w;
    // xorshift32 -> uRand in [0, 1)
    shl.b32 %u0, %rng, 13; xor.b32 %rng, %rng, %u0;
    shr.u32 %u0, %rng, 17; xor.b32 %rng, %rng, %u0;
    shl.b32 %u0, %rng, 5;  xor.b32 %rng, %rng, %u0;
    shr.u32 %u0, %rng, 8;
    cvt.rn.f32.u32 %uRand, %u0;
    mul.f32 %uRand, %uRand, 0f33800000; // * 2^-24 -> [0, 1)
    mul.f32 %tmp2, %uRand, %cSum;
    setp.lt.f32 %p3, %tmp2, %w;
    @%p3 mov.u32 %cIdx, %i;
    @%p3 mov.f32 %cL, %x;
SMP_P2_NEXT:
    add.u32 %i, %i, 256;
    bra SMP_P2;
SMP_P2_DONE:
`)
	// Warp-reduce fullSum, cntC, and exact weighted reservoir (cSum, cIdx, cL)
	warpReduceSumF32(b, "%fullSum", "%tmp")
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%u0, %%cntC, %d, 31, 0xffffffff;\n", off)
		b.WriteString("    add.u32 %cntC, %cntC, %u0;\n")
	}
	emitWarpMergeReservoir(b, "%cSum", "%cIdx", "%cL", "%oSum", "%oIdx", "%oL", "%rng")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %sAddr, %sBase, %off;
    @%p0 st.shared.f32 [%sAddr], %fullSum;
    @%p0 st.shared.u32 [%sAddr + 192], %cntC;
    @%p0 st.shared.f32 [%sAddr + 64], %cSum;
    @%p0 st.shared.f32 [%sAddr + 96], %cL;
    @%p0 st.shared.u32 [%sAddr + 256], %cIdx;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra SMP_P2_WAIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.f32 %fullSum, 0f00000000; mov.u32 %cntC, 0;
    mov.f32 %cSum, 0f00000000; mov.f32 %cL, %maxL; mov.u32 %cIdx, %bestIdx;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %sAddr, %sBase, %off;
    @%p1 ld.shared.f32 %fullSum, [%sAddr];
    @%p1 ld.shared.u32 %cntC, [%sAddr + 192];
    @%p1 ld.shared.f32 %cSum, [%sAddr + 64];
    @%p1 ld.shared.f32 %cL, [%sAddr + 96];
    @%p1 ld.shared.u32 %cIdx, [%sAddr + 256];
`)
	for _, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%tmp, %%fullSum, %d, 31, 0xffffffff;\n", off)
		b.WriteString("    add.f32 %fullSum, %fullSum, %tmp;\n")
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%u0, %%cntC, %d, 31, 0xffffffff;\n", off)
		b.WriteString("    add.u32 %cntC, %cntC, %u0;\n")
	}
	emitWarpMergeReservoir8(b, "%cSum", "%cIdx", "%cL", "%oSum", "%oIdx", "%oL", "%rng")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0;
    @%p1 st.shared.f32 [%sBase + 328], %fullSum;
    @%p1 st.shared.u32 [%sBase + 332], %cntC;
    @%p1 st.shared.u32 [%sBase + 336], %cIdx;
    @%p1 st.shared.f32 [%sBase + 340], %cL;
SMP_P2_WAIT:
    bar.sync 0;
    ld.shared.f32 %totalSum, [%sBase + 328];
    ld.shared.u32 %cntC, [%sBase + 332];
    ld.shared.u32 %candIdx, [%sBase + 336];
    ld.shared.f32 %candL, [%sBase + 340];

    // If <= 1 surviving token -> return bestIdx
    setp.le.u32 %p0, %cntC, 1;
    @%p0 mov.u32 %candIdx, %bestIdx;
    @%p0 bra SMP_WRITE;

    // If neither topK nor topP is active -> Pass 2 reservoir sample is ALREADY exact!
    setp.gt.u32 %pTopK, %topK, 0;
    setp.lt.u32 %p0, %topK, %V;
    and.pred %pTopK, %pTopK, %p0;
    setp.lt.f32 %pTopP, %topP, 0f3F800000;
    or.pred %p0, %pTopK, %pTopP;
    @!%p0 bra SMP_WRITE;

    // pLim = topP * totalSum
    mul.f32 %pLim, %topP, %totalSum;

    // =========================================================================
    // PASS 3+: Dual-Pivot Rejection Sampling Loop (converges in 1-6 rounds!)
    // Evaluates BOTH candL and midL = 0.5*(lowL+highL) in ONE coalesced pass,
    // simultaneously drawing the next exact weighted reservoir above each pivot.
    // =========================================================================
    mov.u32 %round, 0;
SMP_LOOP:
    setp.ge.u32 %p0, %round, 16;
    @%p0 mov.u32 %candIdx, %bestIdx;
    @%p0 bra SMP_WRITE;

    add.f32 %midL, %lowL, %highL;
    mul.f32 %midL, %midL, 0f3F000000; // 0.5 * (lowL + highL)

    mov.u32 %cntC, 0; mov.f32 %cSum, 0f00000000; mov.u32 %cIdx, %bestIdx; mov.f32 %cL, %maxL;
    mov.u32 %cntM, 0; mov.f32 %mSum, 0f00000000; mov.u32 %mIdx, %bestIdx; mov.f32 %mL, %maxL;
    mov.u32 %i, %tidx;
SMP_SCAN:
    setp.ge.u32 %p0, %i, %V; @%p0 bra SMP_SCAN_DONE;
    mul.wide.u32 %off, %i, 4; add.u64 %addr, %pLog, %off;
    ld.global.nc.f32 %x, [%addr];
    // Skip everything below min(candL, midL) - HUGE branch/ex2 savings!
    min.f32 %tmp, %candL, %midL;
    setp.lt.f32 %p0, %x, %tmp;
    @%p0 bra SMP_SCAN_NEXT;

    // Is i strictly ahead of cand (x > candL || (x == candL && i < candIdx))?
    setp.gt.f32 %p1, %x, %candL;
    setp.eq.f32 %p2, %x, %candL;
    setp.lt.and.u32 %p2, %i, %candIdx, %p2;
    or.pred %pCand, %p1, %p2;

    // Is x > midL?
    setp.gt.f32 %pMid, %x, %midL;
    or.pred %p3, %pCand, %pMid;
    @!%p3 bra SMP_SCAN_NEXT;

    sub.f32 %d, %x, %maxL;
    mul.f32 %d, %d, %invTemp;
    mul.f32 %tmp, %d, 0f3FB8AA3B;
    ex2.approx.f32 %w, %tmp;

    // Advance xorshift32 once
    shl.b32 %u0, %rng, 13; xor.b32 %rng, %rng, %u0;
    shr.u32 %u0, %rng, 17; xor.b32 %rng, %rng, %u0;
    shl.b32 %u0, %rng, 5;  xor.b32 %rng, %rng, %u0;
    shr.u32 %u0, %rng, 8;
    cvt.rn.f32.u32 %uRand, %u0;
    mul.f32 %uRand, %uRand, 0f33800000;

    @!%pCand bra SMP_CHK_MID;
    add.u32 %cntC, %cntC, 1;
    add.f32 %cSum, %cSum, %w;
    mul.f32 %tmp2, %uRand, %cSum;
    setp.lt.f32 %p4, %tmp2, %w;
    @%p4 mov.u32 %cIdx, %i;
    @%p4 mov.f32 %cL, %x;

SMP_CHK_MID:
    @!%pMid bra SMP_SCAN_NEXT;
    add.u32 %cntM, %cntM, 1;
    add.f32 %mSum, %mSum, %w;
    mul.f32 %tmp2, %uRand, %mSum;
    setp.lt.f32 %p4, %tmp2, %w;
    @%p4 mov.u32 %mIdx, %i;
    @%p4 mov.f32 %mL, %x;

SMP_SCAN_NEXT:
    add.u32 %i, %i, 256;
    bra SMP_SCAN;
SMP_SCAN_DONE:
`)
	// Warp-reduce cntC, cntM, and both reservoirs (cSum/cIdx/cL and mSum/mIdx/mL)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%u0, %%cntC, %d, 31, 0xffffffff;\n", off)
		b.WriteString("    add.u32 %cntC, %cntC, %u0;\n")
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%u0, %%cntM, %d, 31, 0xffffffff;\n", off)
		b.WriteString("    add.u32 %cntM, %cntM, %u0;\n")
	}
	emitWarpMergeReservoir(b, "%cSum", "%cIdx", "%cL", "%oSum", "%oIdx", "%oL", "%rng")
	emitWarpMergeReservoir(b, "%mSum", "%mIdx", "%mL", "%oSum", "%oIdx", "%oL", "%rng")
	b.WriteString(`
    setp.eq.u32 %p0, %lane, 0;
    @%p0 mul.wide.u32 %off, %wid, 4;
    @%p0 add.u64 %sAddr, %sBase, %off;
    @%p0 st.shared.u32 [%sAddr + 192], %cntC;
    @%p0 st.shared.u32 [%sAddr + 224], %cntM;
    @%p0 st.shared.f32 [%sAddr + 64], %cSum;
    @%p0 st.shared.f32 [%sAddr + 96], %cL;
    @%p0 st.shared.u32 [%sAddr + 256], %cIdx;
    @%p0 st.shared.f32 [%sAddr + 128], %mSum;
    @%p0 st.shared.f32 [%sAddr + 160], %mL;
    @%p0 st.shared.u32 [%sAddr + 288], %mIdx;
    bar.sync 0;

    setp.eq.u32 %p0, %wid, 0; @!%p0 bra SMP_LOOP_WAIT;
    setp.lt.u32 %p1, %lane, 8;
    mov.u32 %cntC, 0; mov.u32 %cntM, 0;
    mov.f32 %cSum, 0f00000000; mov.f32 %cL, %maxL; mov.u32 %cIdx, %bestIdx;
    mov.f32 %mSum, 0f00000000; mov.f32 %mL, %maxL; mov.u32 %mIdx, %bestIdx;
    @%p1 mul.wide.u32 %off, %lane, 4;
    @%p1 add.u64 %sAddr, %sBase, %off;
    @%p1 ld.shared.u32 %cntC, [%sAddr + 192];
    @%p1 ld.shared.u32 %cntM, [%sAddr + 224];
    @%p1 ld.shared.f32 %cSum, [%sAddr + 64];
    @%p1 ld.shared.f32 %cL, [%sAddr + 96];
    @%p1 ld.shared.u32 %cIdx, [%sAddr + 256];
    @%p1 ld.shared.f32 %mSum, [%sAddr + 128];
    @%p1 ld.shared.f32 %mL, [%sAddr + 160];
    @%p1 ld.shared.u32 %mIdx, [%sAddr + 288];
`)
	for _, off := range []int{4, 2, 1} {
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%u0, %%cntC, %d, 31, 0xffffffff;\n", off)
		b.WriteString("    add.u32 %cntC, %cntC, %u0;\n")
		fmt.Fprintf(b, "    shfl.sync.bfly.b32 %%u0, %%cntM, %d, 31, 0xffffffff;\n", off)
		b.WriteString("    add.u32 %cntM, %cntM, %u0;\n")
	}
	emitWarpMergeReservoir8(b, "%cSum", "%cIdx", "%cL", "%oSum", "%oIdx", "%oL", "%rng")
	emitWarpMergeReservoir8(b, "%mSum", "%mIdx", "%mL", "%oSum", "%oIdx", "%oL", "%rng")
	b.WriteString(`
    setp.eq.u32 %p1, %lane, 0; @!%p1 bra SMP_LOOP_WAIT;

    // Check if cand is ACCEPTED: (!pTopK || cntC < topK) && (!pTopP || cSum < pLim)
    setp.lt.u32 %p2, %cntC, %topK;
    not.pred %p3, %pTopK;
    or.pred %p2, %p2, %p3;
    setp.lt.f32 %p4, %cSum, %pLim;
    not.pred %p5, %pTopP;
    or.pred %p4, %p4, %p5;
    and.pred %p6, %p2, %p4;
    @%p6 mov.u32 %done, 1;
    @%p6 bra SMP_DECIDE_ST;

    // Candidate rejected! Apply Dual-Pivot update:
    // Check if midL is ALSO outside nucleus: (pTopK && cntM >= topK) || (pTopP && mSum >= pLim)
    mov.u32 %done, 0;
    setp.ge.and.u32 %p7, %cntM, %topK, %pTopK;
    setp.ge.and.f32 %p8, %mSum, %pLim, %pTopP;
    or.pred %p9, %p7, %p8; // p9 = midOut

    // If midOut && midL > candL && mSum > 0 -> jump straight to midL & adopt mRes!
    setp.gt.and.f32 %p10, %midL, %candL, %p9;
    setp.gt.and.f32 %p10, %mSum, 0f00000000, %p10;
    @%p10 mov.f32 %lowL, %midL;
    @%p10 mov.u32 %candIdx, %mIdx;
    @%p10 mov.f32 %candL, %mL;
    @%p10 bra SMP_DECIDE_ST;

    // Otherwise: if !midOut, tighten highL = min(highL, midL); raise lowL = max(lowL, candL); adopt cRes
    @!%p9 min.f32 %highL, %highL, %midL;
    max.f32 %lowL, %lowL, %candL;
    setp.gt.f32 %p11, %cSum, 0f00000000;
    @%p11 mov.u32 %candIdx, %cIdx;
    @%p11 mov.f32 %candL, %cL;
    @!%p11 mov.u32 %candIdx, %bestIdx;
    @!%p11 mov.u32 %done, 1;

SMP_DECIDE_ST:
    st.shared.u32 [%sBase + 344], %done;
    st.shared.u32 [%sBase + 336], %candIdx;
    st.shared.f32 [%sBase + 340], %candL;
    st.shared.f32 [%sBase + 348], %lowL;
    st.shared.f32 [%sBase + 352], %highL;

SMP_LOOP_WAIT:
    bar.sync 0;
    ld.shared.u32 %done, [%sBase + 344];
    ld.shared.u32 %candIdx, [%sBase + 336];
    ld.shared.f32 %candL, [%sBase + 340];
    ld.shared.f32 %lowL, [%sBase + 348];
    ld.shared.f32 %highL, [%sBase + 352];
    setp.ne.u32 %p0, %done, 0;
    @%p0 bra SMP_WRITE;
    add.u32 %round, %round, 1;
    bra SMP_LOOP;

SMP_WRITE:
    setp.eq.u32 %p0, %tidx, 0;
    @%p0 mul.wide.u32 %off, %bIdx, 4;
    @%p0 add.u64 %addr, %pOut, %off;
    @%p0 st.global.u32 [%addr], %candIdx;
    ret;
}
`)
}

// emitWarpMergeReservoir merges 32 lanes' weighted reservoirs (sum, idx, logit) into lane 0
// with exact probability sumB / (sumA + sumB) at every tree level.
func emitWarpMergeReservoir(b *strings.Builder, sum, idx, lgt, oSum, oIdx, oLgt, rng string) {
	for _, off := range []int{16, 8, 4, 2, 1} {
		emitReservoirStep(b, off, sum, idx, lgt, oSum, oIdx, oLgt, rng)
	}
}

// emitWarpMergeReservoir8 merges lanes 0..7's weighted reservoirs into lane 0.
func emitWarpMergeReservoir8(b *strings.Builder, sum, idx, lgt, oSum, oIdx, oLgt, rng string) {
	for _, off := range []int{4, 2, 1} {
		emitReservoirStep(b, off, sum, idx, lgt, oSum, oIdx, oLgt, rng)
	}
}

func emitReservoirStep(b *strings.Builder, off int, sum, idx, lgt, oSum, oIdx, oLgt, rng string) {
	fmt.Fprintf(b, "    shfl.sync.down.b32 %s, %s, %d, 31, 0xffffffff;\n", oSum, sum, off)
	fmt.Fprintf(b, "    shfl.sync.down.b32 %s, %s, %d, 31, 0xffffffff;\n", oIdx, idx, off)
	fmt.Fprintf(b, "    shfl.sync.down.b32 %s, %s, %d, 31, 0xffffffff;\n", oLgt, lgt, off)
	fmt.Fprintf(b, "    add.f32 %%tmp, %s, %s;\n", sum, oSum)
	fmt.Fprintf(b, "    setp.gt.f32 %%p0, %s, 0f00000000;\n", oSum)
	fmt.Fprintf(b, "    shl.b32 %%u0, %s, 13; xor.b32 %s, %s, %%u0;\n", rng, rng, rng)
	fmt.Fprintf(b, "    shr.u32 %%u0, %s, 17; xor.b32 %s, %s, %%u0;\n", rng, rng, rng)
	fmt.Fprintf(b, "    shl.b32 %%u0, %s, 5;  xor.b32 %s, %s, %%u0;\n", rng, rng, rng)
	fmt.Fprintf(b, "    shr.u32 %%u0, %s, 8; cvt.rn.f32.u32 %%uRand, %%u0; mul.f32 %%uRand, %%uRand, 0f33800000;\n", rng)
	fmt.Fprintf(b, "    mul.f32 %%tmp2, %%uRand, %%tmp;\n")
	fmt.Fprintf(b, "    setp.lt.and.f32 %%p0, %%tmp2, %s, %%p0;\n", oSum)
	fmt.Fprintf(b, "    @%%p0 mov.u32 %s, %s;\n", idx, oIdx)
	fmt.Fprintf(b, "    @%%p0 mov.f32 %s, %s;\n", lgt, oLgt)
	fmt.Fprintf(b, "    mov.f32 %s, %%tmp;\n", sum)
}
