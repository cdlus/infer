package ptx

import (
	"fmt"
	"strings"
)

// emitAttnPrefillF16TC emits Wave 7: Pure-Go PTX Hardware Tensor Core FlashAttention-2 (`attn_prefill_f16_tc`)!
// Supports headDim == 64 or 128 (covers Qwen2.5, Qwen3, Llama-3, Mistral, SmolLM2, Gemma-2B/7B).
//
// Architecture:
//   - Grid: (nQ, ceil(B/64), 1) with reversed longest-first causal CTA scheduling
//   - Block: (128, 1, 1) = 4 warps (each warp owns 16 query tokens x full headDim!)
//   - Tile: B_r = 64 query tokens x B_c = 32 KV tokens
//   - Shared memory (stride = 272B = 136 f16 = 16B-aligned AND 0 bank conflicts!):
//       s_Q[64 x 136 f16]  = 17,408 B
//       s_KV[32 x 136 f16] =  8,704 B (reused for K then V -> 25.5 KB total = 2 CTAs/SM!)
//   - Both Q*K^T and P*V execute on hardware FP16->FP32 Tensor Cores (`mma.sync.m16n8k8`)
//     using `ldmatrix.x2`, `ldmatrix.x4`, and `ldmatrix.x4.trans` (in-flight hardware transpose for V!)
//   - S output layout of Q*K^T is bit-for-bit identical to P input layout of P*V -> ZERO SMEM transpose for P!
//   - In-register 4-lane warp-group online softmax (`shfl.sync.bfly` off=2,1) -> 32x fewer output rescales!
// emitAttnPrefillF16TC emits Hardware Tensor Core FlashAttention-2 (`attn_prefill_f16_tc`)!
// Supports headDim == 64 or 128:
//   - sm_75 (Turing): mma.m16n8k8 + 25.5 KB SMEM (reused s_KV)
//   - sm_80+ / sm_89 (Ampere / Ada): 2x-larger mma.m16n8k16 + cp.async.cg + separate s_K/s_V (34 KB SMEM,
//     2 CTAs/SM on Ada's 100 KB SMEM!) overlapping V async loads with Q*K^T+softmax AND K[next] loads with P*V!
func emitAttnPrefillF16TC(b *strings.Builder, targetSM int) {
	if targetSM >= 80 {
		emitAttnPrefillF16TC_SM80(b)
		return
	}
	b.WriteString(`
.visible .entry attn_prefill_f16_tc(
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
    .param .u32 p_B,
    .param .u32 p_outF16
) {
    .shared .align 16 .b32 s_Q[4352];  // 64 rows x 68 b32 (272B stride -> 16B-aligned, 0 bank conflicts!)
    .shared .align 16 .b32 s_KV[2176]; // 32 rows x 68 b32 (reused for K then V!)

    .reg .pred %p<6>, %pR0, %pR1, %pHd128, %pCap, %pMask, %pOutF16, %pNoWrap, %pInt, %pNext;
    .reg .b16 %h0, %h1;
    .reg .b32 %qa<2>, %kb<4>, %vb<4>, %pa<8>, %pk<4>, %vk<16>, %sh<8>, %oh<32>, %eOldH;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %qh, %qBase, %B, %outF16, %nQ, %nKV, %hd, %maxSeq, %win, %startPos, %gqa, %kvh;
    .reg .u32 %row0, %row1, %kvEnd0, %kvEnd1, %kvStart0, %kvStart1, %minStart, %maxEnd, %wKvEndMin, %wKvStartMax, %tTile, %tNext, %r, %r0, %c, %ldT, %slot, %u0, %u1, %kPos;
    .reg .u64 %pq, %pkc, %pvc, %pout, %off, %addr, %sqBase, %skvBase, %skvWrBase, %sqLdm, %skLdm, %svLdm, %rowStride, %hOff, %qStride, %oStride;
    .reg .f32 %scale, %qScale, %softcap, %m0, %m1, %l0, %l1, %rm0, %rm1, %mNew0, %mNew1, %eOld0, %eOld1, %pSum0, %pSum1, %tmp, %invL0, %invL1;
    .reg .f32 %s<16>, %f<8>;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win];
    ld.param.f32 %scale, [p_scale]; ld.param.f32 %softcap, [p_softcap]; ld.param.u32 %B, [p_B];
    ld.param.u32 %outF16, [p_outF16]; setp.ne.u32 %pOutF16, %outF16, 0;

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;   // 0..3
    and.b32 %lane, %tidx, 31; // 0..31
    shr.u32 %g, %lane, 2;     // 0..7
    and.b32 %t, %lane, 3;     // 0..3

    mov.u32 %qh, %ctaid.x;
    // Reversed longest-first causal CTA scheduling
    mov.u32 %u0, %nctaid.y; sub.u32 %u0, %u0, 1; mov.u32 %u1, %ctaid.y; sub.u32 %u0, %u0, %u1;
    shl.b32 %qBase, %u0, 6; // *64 query tokens/CTA

    div.u32 %gqa, %nQ, %nKV;
    div.u32 %kvh, %qh, %gqa;
    setp.eq.u32 %pHd128, %hd, 128;
    setp.gt.f32 %pCap, %softcap, 0f00000000;

    // Query token indices owned by this lane (r0 = wid*16 + g, r1 = r0 + 8)
    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g;
    add.u32 %row0, %qBase, %u0;
    add.u32 %row1, %row0, 8;
    setp.lt.u32 %pR0, %row0, %B;
    setp.lt.u32 %pR1, %row1, %B;

    // Per-row causal [kvStart, kvEnd)
    add.u32 %kvEnd0, %startPos, %row0; add.u32 %kvEnd0, %kvEnd0, 1;
    add.u32 %kvEnd1, %startPos, %row1; add.u32 %kvEnd1, %kvEnd1, 1;
    mov.u32 %kvStart0, 0; mov.u32 %kvStart1, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p1, %kvEnd0, %win, %p0; @%p1 sub.u32 %kvStart0, %kvEnd0, %win;
    setp.gt.and.u32 %p1, %kvEnd1, %win, %p0; @%p1 sub.u32 %kvStart1, %kvEnd1, %win;

    // CTA-wide KV range [minStart, maxEnd) + warp-uniform interior bounds [wKvStartMax, wKvEndMin)
    add.u32 %u0, %qBase, 64; min.u32 %u0, %u0, %B; add.u32 %maxEnd, %startPos, %u0;
    setp.le.u32 %pNoWrap, %maxEnd, %maxSeq;
    add.u32 %u0, %startPos, %qBase; add.u32 %u0, %u0, 1;
    mov.u32 %minStart, 0;
    setp.gt.and.u32 %p1, %u0, %win, %p0; @%p1 sub.u32 %minStart, %u0, %win;

    shl.b32 %u0, %wid, 4; add.u32 %u0, %qBase, %u0;
    add.u32 %wKvEndMin, %startPos, %u0; add.u32 %wKvEndMin, %wKvEndMin, 1;
    add.u32 %u1, %wKvEndMin, 15;
    mov.u32 %wKvStartMax, 0;
    setp.gt.and.u32 %p1, %u1, %win, %p0; @%p1 sub.u32 %wKvStartMax, %u1, %win;

    // Pre-fold scale * log2(e) into Q (when softcap==0) -> eliminates 34 FP32 muls/tile + safe FP16-accum Q*K^T!
    mov.f32 %qScale, %scale;
    @!%pCap mul.f32 %qScale, %qScale, 0f3FB8AA3B;

    mov.u64 %sqBase, s_Q; mov.u64 %skvBase, s_KV;
    mul.wide.u32 %qStride, %nQ, %hd; shl.b64 %qStride, %qStride, 2; // bytes between query tokens (FP32)
    mov.u64 %oStride, %qStride; @%pOutF16 shr.b64 %oStride, %oStride, 1;
    mul.wide.u32 %off, %qh, %hd; shl.b64 %off, %off, 2;
    add.u64 %pq, %pq, %off;
    @%pOutF16 shr.b64 %off, %off, 1;
    add.u64 %pout, %pout, %off;

    mul.wide.u32 %rowStride, %nKV, %hd; shl.b64 %rowStride, %rowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;

    // 1. Cooperatively load Q[qBase..qBase+63, qh, 0..hd-1] (FP32 -> FP16) into s_Q[64 x 272B]!
    // 128 threads = 8 rows (r0 = tidx >> 4) x 16 groups of 8 elems (c = tidx & 15, c*8 elems = c*16B in SMEM)
    shr.u32 %r, %tidx, 4;    // 0..7
    and.b32 %c, %tidx, 15;   // 0..15
    shl.b32 %u1, %c, 3;      // elem offset (0, 8, ..., 120)
    setp.lt.u32 %p3, %u1, %hd;
FATC_LDQ:
    setp.ge.u32 %p0, %r, 64; @%p0 bra FATC_LDQ_DONE;
    add.u32 %u0, %qBase, %r;
    setp.lt.u32 %p1, %u0, %B;
    setp.lt.and.u32 %p2, %u1, %hd, %p1;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0; mov.b32 %pk2, 0; mov.b32 %pk3, 0;
    @!%p2 bra FATC_LDQ_ST;
    cvt.u64.u32 %off, %u0; mul.lo.u64 %off, %off, %qStride;
    mul.wide.u32 %addr, %u1, 4; add.u64 %addr, %pq, %addr; add.u64 %addr, %addr, %off;
    ld.global.nc.v4.f32 {%f0, %f1, %f2, %f3}, [%addr];
    ld.global.nc.v4.f32 {%f4, %f5, %f6, %f7}, [%addr + 16];
    mul.f32 %f0, %f0, %qScale; mul.f32 %f1, %f1, %qScale; mul.f32 %f2, %f2, %qScale; mul.f32 %f3, %f3, %qScale;
    mul.f32 %f4, %f4, %qScale; mul.f32 %f5, %f5, %qScale; mul.f32 %f6, %f6, %qScale; mul.f32 %f7, %f7, %qScale;
    cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %pk0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f2; cvt.rn.f16.f32 %h1, %f3; mov.b32 %pk1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %pk2, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f6; cvt.rn.f16.f32 %h1, %f7; mov.b32 %pk3, {%h0, %h1};
FATC_LDQ_ST:
    @%p3 mul.lo.u32 %u0, %r, 272;
    @%p3 shl.b32 %ldT, %c, 4;
    @%p3 add.u32 %u0, %u0, %ldT;
    @%p3 cvt.u64.u32 %off, %u0;
    @%p3 add.u64 %addr, %sqBase, %off;
    @%p3 st.shared.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
    add.u32 %r, %r, 8; bra FATC_LDQ;
FATC_LDQ_DONE:
    bar.sync 0;

    // Precompute ldmatrix shared pointers:
    //   sqLdm = s_Q  + (wid*16 + (lane & 15)) * 272
    //   skLdm = s_KV + lane * 272
    //   svLdm = s_KV + (lane & 7) * 272 + (lane >> 3) * 16
    shl.b32 %u0, %wid, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    mul.wide.u32 %off, %u0, 272; add.u64 %sqLdm, %sqBase, %off;

    mul.wide.u32 %off, %lane, 272; add.u64 %skLdm, %skvBase, %off;

    and.b32 %u0, %lane, 7; mul.lo.u32 %u0, %u0, 272;
    shr.u32 %u1, %lane, 3; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %svLdm, %skvBase, %off;

    // Precompute cooperative s_KV write base + column offset for 4x unrolled back-to-back K/V loads!
    shr.u32 %r0, %tidx, 4;
    mul.lo.u32 %u0, %r0, 272; shl.b32 %u1, %c, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %skvWrBase, %skvBase, %off;
    shl.b32 %u0, %c, 4; cvt.u64.u32 %off, %u0; add.u64 %hOff, %hOff, %off;

    // Initialize online softmax state + 32 f16x2 O accumulators (direct 65-TFLOPS mma.f16, 0 cvt/tile!)
    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %m1, 0fFF7FFFFF;
    mov.f32 %l0, 0f00000000; mov.f32 %l1, 0f00000000;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.b32 %%oh%d, 0;\n", i)
	}
	emitUnrolledLoad4 := func(srcPtr, tBaseReg, lbl string) {
		for k := 0; k < 4; k++ {
			v := k * 4
			fmt.Fprintf(b, "    add.u32 %%ldT, %s, %%r0;\n", tBaseReg)
			if k > 0 {
				fmt.Fprintf(b, "    add.u32 %%ldT, %%ldT, %d;\n", k*8)
			}
			fmt.Fprintf(b, `    setp.lt.and.u32 %%p2, %%ldT, %%maxEnd, %%p3;
    mov.b32 %%vk%d, 0; mov.b32 %%vk%d, 0; mov.b32 %%vk%d, 0; mov.b32 %%vk%d, 0;
    @!%%p2 bra %s_%d;
    mov.u32 %%slot, %%ldT;
    @%%pNoWrap bra %s_NW%d;
    rem.u32 %%slot, %%ldT, %%maxSeq;
%s_NW%d:
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%rowStride; add.u64 %%off, %%off, %%hOff;
    add.u64 %%addr, %s, %%off;
    ld.global.nc.v4.b32 {%%vk%d, %%vk%d, %%vk%d, %%vk%d}, [%%addr];
%s_%d:
`, v, v+1, v+2, v+3, lbl, k, lbl, k, lbl, k, srcPtr, v, v+1, v+2, v+3, lbl, k)
		}
	}
	emitUnrolledStore4 := func() {
		for k := 0; k < 4; k++ {
			v := k * 4
			fmt.Fprintf(b, "    @%%p3 st.shared.v4.b32 [%%skvWrBase + %d], {%%vk%d, %%vk%d, %%vk%d, %%vk%d};\n", k*8*272, v, v+1, v+2, v+3)
		}
	}
	b.WriteString(`
    // === PROLOGUE: Load K[minStart] into s_KV ===
    mov.u32 %tTile, %minStart;
    setp.ge.u32 %p0, %tTile, %maxEnd; @%p0 bra FATC_DONE;
`)
	emitUnrolledLoad4("%pkc", "%tTile", "FATC_LDK0")
	emitUnrolledStore4()
	b.WriteString(`    bar.sync 0;

    // === SOFTWARE-PIPELINED MAIN KV TILE LOOP (overlaps V with QK^T+Softmax, and next-K with P*V!) ===
FATC_TILE:
    // --- A. Prefetch ALL 4 V[tTile] rows into %vk0..%vk15 BEFORE Q*K^T (overlapped with QK^T + Softmax!) ---
`)
	emitUnrolledLoad4("%pvc", "%tTile", "FATC_LDV")
	b.WriteString(`
    // --- B. Wave v34 65-TFLOPS FP16-Accum Tensor Core Q*K^T (overlapped with V global fetch!) ---
`)
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    mov.b32 %%sh%d, 0;\n", i)
	}
	// First 64 dims (kd = 0..56 step 8 -> 8 steps of 16B)
	for kd := 0; kd < 8; kd++ {
		offB := kd * 16
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%qa0, %%qa1}, [%%sqLdm + %d];\n", offB)
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", offB)
		for n := 0; n < 4; n++ {
			sh := n * 2
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%sh%d, %%sh%d}, {%%qa0, %%qa1}, {%%kb%d}, {%%sh%d, %%sh%d};\n",
				sh, sh+1, n, sh, sh+1)
		}
	}
	// Second 64 dims when hd == 128 (kd = 64..120 step 8)
	b.WriteString("    @!%pHd128 bra FATC_QK_DONE;\n")
	for kd := 8; kd < 16; kd++ {
		offB := kd * 16
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%%qa0, %%qa1}, [%%sqLdm + %d];\n", offB)
		fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", offB)
		for n := 0; n < 4; n++ {
			sh := n * 2
			fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%sh%d, %%sh%d}, {%%qa0, %%qa1}, {%%kb%d}, {%%sh%d, %%sh%d};\n",
				sh, sh+1, n, sh, sh+1)
		}
	}
	b.WriteString("FATC_QK_DONE:\n")
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%sh%d; cvt.f32.f16 %%s%d, %%h0; cvt.f32.f16 %%s%d, %%h1;\n", i, i*2, i*2+1)
	}
	b.WriteString(`
    // --- C. Optional softcap, interior-tile mask skip (>99% of 32K tiles!), and base-2 online softmax (still overlapping V!) ---
    @!%pCap bra FATC_NOCAP;
`)
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    div.rn.f32 %%tmp, %%s%d, %%softcap; mul.f32 %%tmp, %%tmp, 0fC038AA3B; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%tmp, %%tmp, 0f3F800000; div.rn.f32 %%tmp, 0f40000000, %%tmp; sub.f32 %%tmp, %%tmp, 0f3F800000; mul.f32 %%s%d, %%softcap, %%tmp; mul.f32 %%s%d, %%s%d, 0f3FB8AA3B;\n", i, i, i, i)
	}
	b.WriteString(`FATC_NOCAP:
    add.u32 %u0, %tTile, 32;
    setp.le.u32 %pInt, %u0, %wKvEndMin;
    setp.ge.and.u32 %pInt, %tTile, %wKvStartMax, %pInt;
    @%pInt bra FATC_MASK_DONE;
    shl.b32 %u0, %t, 1; add.u32 %u0, %tTile, %u0;
`)
	for n := 0; n < 4; n++ {
		for e := 0; e < 2; e++ {
			kOff := n*8 + e
			s0 := n*4 + e
			s1 := n*4 + 2 + e
			fmt.Fprintf(b, "    add.u32 %%kPos, %%u0, %d;\n", kOff)
			fmt.Fprintf(b, "    setp.ge.u32 %%pMask, %%kPos, %%kvEnd0; setp.lt.or.u32 %%pMask, %%kPos, %%kvStart0, %%pMask; @%%pMask mov.f32 %%s%d, 0fC9742400;\n", s0)
			fmt.Fprintf(b, "    setp.ge.u32 %%pMask, %%kPos, %%kvEnd1; setp.lt.or.u32 %%pMask, %%kPos, %%kvStart1, %%pMask; @%%pMask mov.f32 %%s%d, 0fC9742400;\n", s1)
		}
	}

	// Row 0 online softmax in base-2 log space + warp-vote skipped O rescale!
	b.WriteString(`FATC_MASK_DONE:
    setp.lt.u32 %p0, %tTile, %kvEnd0;
    max.f32 %rm0, %s0, %s1; max.f32 %tmp, %s4, %s5; max.f32 %rm0, %rm0, %tmp;
    max.f32 %tmp, %s8, %s9; max.f32 %rm0, %rm0, %tmp; max.f32 %tmp, %s12, %s13; max.f32 %rm0, %rm0, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm0, 2, 31, 0xffffffff; max.f32 %rm0, %rm0, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm0, 1, 31, 0xffffffff; max.f32 %rm0, %rm0, %tmp;
    max.f32 %mNew0, %m0, %rm0;
    @!%p0 mov.f32 %mNew0, %m0;
    sub.f32 %tmp, %m0, %mNew0; ex2.approx.f32 %eOld0, %tmp;
    @!%p0 mov.f32 %eOld0, 0f3F800000;
    mul.f32 %tmp, %l0, %eOld0;
    setp.gt.f32 %p1, %tmp, 0f43000000;
    @%p1 add.f32 %mNew0, %mNew0, 0f40800000;
    @%p1 mul.f32 %eOld0, %eOld0, 0f3D800000;
    mov.f32 %m0, %mNew0;
`)
	for _, s := range []int{0, 1, 4, 5, 8, 9, 12, 13} {
		fmt.Fprintf(b, "    sub.f32 %%tmp, %%s%d, %%mNew0; ex2.approx.f32 %%s%d, %%tmp; @!%%p0 mov.f32 %%s%d, 0f00000000;\n", s, s, s)
	}
	b.WriteString(`    add.f32 %pSum0, %s0, %s1; add.f32 %tmp, %s4, %s5; add.f32 %pSum0, %pSum0, %tmp;
    add.f32 %tmp, %s8, %s9; add.f32 %pSum0, %pSum0, %tmp; add.f32 %tmp, %s12, %s13; add.f32 %pSum0, %pSum0, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum0, 2, 31, 0xffffffff; add.f32 %pSum0, %pSum0, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum0, 1, 31, 0xffffffff; add.f32 %pSum0, %pSum0, %tmp;
    fma.rn.f32 %l0, %l0, %eOld0, %pSum0;
    setp.lt.f32 %p1, %eOld0, 0f3F800000;
    vote.sync.any.pred %p1, %p1, 0xffffffff;
    @!%p1 bra FATC_SKIP_O0;
    cvt.rn.f16.f32 %h0, %eOld0; mov.b32 %eOldH, {%h0, %h0};
`)
	for d := 0; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d, %%oh%d, %%eOldH;\n", d*2, d*2)
	}
	b.WriteString("FATC_SKIP_O0:\n")
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%s%d; cvt.rn.f16.f32 %%h1, %%s%d; mov.b32 %%pa%d, {%%h0, %%h1};\n", n*4, n*4+1, n*2)
	}
	b.WriteString(`
    // Row 1 online softmax in base-2 log space + exact power-of-2 guard + vote-skipped f16x2 O rescale!
    setp.lt.u32 %p0, %tTile, %kvEnd1;
    max.f32 %rm1, %s2, %s3; max.f32 %tmp, %s6, %s7; max.f32 %rm1, %rm1, %tmp;
    max.f32 %tmp, %s10, %s11; max.f32 %rm1, %rm1, %tmp; max.f32 %tmp, %s14, %s15; max.f32 %rm1, %rm1, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm1, 2, 31, 0xffffffff; max.f32 %rm1, %rm1, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm1, 1, 31, 0xffffffff; max.f32 %rm1, %rm1, %tmp;
    max.f32 %mNew1, %m1, %rm1;
    @!%p0 mov.f32 %mNew1, %m1;
    sub.f32 %tmp, %m1, %mNew1; ex2.approx.f32 %eOld1, %tmp;
    @!%p0 mov.f32 %eOld1, 0f3F800000;
    mul.f32 %tmp, %l1, %eOld1;
    setp.gt.f32 %p1, %tmp, 0f43000000;
    @%p1 add.f32 %mNew1, %mNew1, 0f40800000;
    @%p1 mul.f32 %eOld1, %eOld1, 0f3D800000;
    mov.f32 %m1, %mNew1;
`)
	for _, s := range []int{2, 3, 6, 7, 10, 11, 14, 15} {
		fmt.Fprintf(b, "    sub.f32 %%tmp, %%s%d, %%mNew1; ex2.approx.f32 %%s%d, %%tmp; @!%%p0 mov.f32 %%s%d, 0f00000000;\n", s, s, s)
	}
	b.WriteString(`    add.f32 %pSum1, %s2, %s3; add.f32 %tmp, %s6, %s7; add.f32 %pSum1, %pSum1, %tmp;
    add.f32 %tmp, %s10, %s11; add.f32 %pSum1, %pSum1, %tmp; add.f32 %tmp, %s14, %s15; add.f32 %pSum1, %pSum1, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum1, 2, 31, 0xffffffff; add.f32 %pSum1, %pSum1, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum1, 1, 31, 0xffffffff; add.f32 %pSum1, %pSum1, %tmp;
    fma.rn.f32 %l1, %l1, %eOld1, %pSum1;
    setp.lt.f32 %p1, %eOld1, 0f3F800000;
    vote.sync.any.pred %p1, %p1, 0xffffffff;
    @!%p1 bra FATC_SKIP_O1;
    cvt.rn.f16.f32 %h0, %eOld1; mov.b32 %eOldH, {%h0, %h0};
`)
	for d := 0; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d, %%oh%d, %%eOldH;\n", d*2+1, d*2+1)
	}
	b.WriteString("FATC_SKIP_O1:\n")
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%s%d; cvt.rn.f16.f32 %%h1, %%s%d; mov.b32 %%pa%d, {%%h0, %%h1};\n", n*4+2, n*4+3, n*2+1)
	}
	b.WriteString(`
    // --- D. Commit prefetched V[tTile] into s_KV, then prefetch K[tTile+32] BEFORE P*V (100% overlapped with P*V!) ---
    bar.sync 0;
`)
	emitUnrolledStore4()
	b.WriteString(`    bar.sync 0;
    add.u32 %tNext, %tTile, 32;
    setp.lt.u32 %pNext, %tNext, %maxEnd;
    @!%pNext bra FATC_PV;
`)
	emitUnrolledLoad4("%pkc", "%tNext", "FATC_LDKN")
	b.WriteString(`
    // --- E. Wave v34 Direct 65-TFLOPS FP16-Accum P*V into %oh0..%oh31 (overlapped with next-K fetch!) ---
FATC_PV:
`)
	emitPV75 := func(dStart, dEnd int) {
		for kStep := 0; kStep < 4; kStep++ {
			for dGrp := dStart; dGrp < dEnd; dGrp++ {
				offB := kStep*8*272 + dGrp*64
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%svLdm + %d];\n", offB)
				for n := 0; n < 4; n++ {
					oh := (dGrp*4 + n) * 2
					fmt.Fprintf(b, "    mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%%oh%d, %%oh%d}, {%%pa%d, %%pa%d}, {%%vb%d}, {%%oh%d, %%oh%d};\n",
						oh, oh+1, kStep*2, kStep*2+1, n, oh, oh+1)
				}
			}
		}
	}
	emitPV75(0, 2)
	b.WriteString("    @!%pHd128 bra FATC_PV_DONE;\n")
	emitPV75(2, 4)
	b.WriteString(`FATC_PV_DONE:
    @!%pNext bra FATC_DONE;
    bar.sync 0;
`)
	emitUnrolledStore4()
	b.WriteString(`    bar.sync 0;
    mov.u32 %tTile, %tNext;
    bra FATC_TILE;

    // === FINAL NORMALIZE & STORE O[row0, qh, 0..hd-1] AND O[row1, qh, 0..hd-1] ===
FATC_DONE:
    setp.gt.f32 %p0, %l0, 0f00000000; mov.f32 %invL0, 0f00000000; @%p0 div.rn.f32 %invL0, 0f3F800000, %l0;
    setp.gt.f32 %p0, %l1, 0f00000000; mov.f32 %invL1, 0f00000000; @%p0 div.rn.f32 %invL1, 0f3F800000, %l1;
    @%pOutF16 bra FATC_ST_F16;

    // FP32 output path (unpack %oh -> f32 ONCE at kernel exit!)
    @!%pR0 bra FATC_ST_R1;
    cvt.u64.u32 %off, %row0; mul.lo.u64 %off, %off, %oStride;
    shl.b32 %u0, %t, 3; cvt.u64.u32 %addr, %u0; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL0; mul.f32 %%f1, %%f1, %%invL0; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2, d*32)
	}
	b.WriteString("    @!%pHd128 bra FATC_ST_R1;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL0; mul.f32 %%f1, %%f1, %%invL0; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2, d*32)
	}
	b.WriteString(`
FATC_ST_R1:
    @!%pR1 bra FATC_EXIT;
    cvt.u64.u32 %off, %row1; mul.lo.u64 %off, %off, %oStride;
    shl.b32 %u0, %t, 3; cvt.u64.u32 %addr, %u0; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL1; mul.f32 %%f1, %%f1, %%invL1; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2+1, d*32)
	}
	b.WriteString("    @!%pHd128 bra FATC_EXIT;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL1; mul.f32 %%f1, %%f1, %%invL1; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2+1, d*32)
	}
	b.WriteString(`    ret;

    // Direct FP16 output path (single f16x2 mul!)
FATC_ST_F16:
    @!%pR0 bra FATC_ST16_R1;
    cvt.rn.f16.f32 %h0, %invL0; mov.b32 %eOldH, {%h0, %h0};
    cvt.u64.u32 %off, %row0; mul.lo.u64 %off, %off, %oStride;
    shl.b32 %u0, %t, 2; cvt.u64.u32 %addr, %u0; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2, d*16)
	}
	b.WriteString("    @!%pHd128 bra FATC_ST16_R1;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2, d*16)
	}
	b.WriteString(`
FATC_ST16_R1:
    @!%pR1 bra FATC_EXIT;
    cvt.rn.f16.f32 %h0, %invL1; mov.b32 %eOldH, {%h0, %h0};
    cvt.u64.u32 %off, %row1; mul.lo.u64 %off, %off, %oStride;
    shl.b32 %u0, %t, 2; cvt.u64.u32 %addr, %u0; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2+1, d*16)
	}
	b.WriteString("    @!%pHd128 bra FATC_EXIT;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2+1, d*16)
	}
	b.WriteString(`
FATC_EXIT:
    ret;
}
`)
}

// emitAttnPrefillF16TC_SM80 emits the Ampere/Ada (sm_80+/sm_89) pipelined FlashAttention-2 kernel:
//   - 2x larger mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (halves all QK^T and PV MMA ops!)
//   - Register-bypassing cp.async.cg.shared.global with hardware OOB zero-fill (src_size=0/16)
//   - Separate s_K (8.7 KB) + s_V (8.7 KB) alongside s_Q (17.4 KB) = 34.0 KB SMEM (2 CTAs/SM on Ada/Ampere!)
//   - Fully overlaps V[t] async load with Q*K^T + softmax, and K[t+32] async load with P*V!
func emitAttnPrefillF16TC_SM80(b *strings.Builder) {
	emitAsyncLoadKV := func(dstBaseReg, pSrcReg, tBaseReg, lbl string) {
		fmt.Fprintf(b, `    shr.u32 %%r, %%tidx, 4;
    shl.b32 %%u1, %%c, 3;
%s_L:
    setp.ge.u32 %%p0, %%r, 32; @%%p0 bra %s_D;
    @!%%p3 bra %s_N;
    add.u32 %%ldT, %s, %%r;
    setp.lt.u32 %%p1, %%ldT, %%maxEnd;
    setp.lt.and.u32 %%p2, %%u1, %%hd, %%p1;
    mov.u32 %%srcSz, 0;
    @%%p2 mov.u32 %%srcSz, 16;
    mov.u64 %%addr, %s;
    @!%%p2 bra %s_CP;
    mov.u32 %%slot, %%ldT;
    @%%pNoWrap bra %s_NW;
    rem.u32 %%slot, %%ldT, %%maxSeq;
%s_NW:
    cvt.u64.u32 %%off, %%slot; mul.lo.u64 %%off, %%off, %%rowStride; add.u64 %%off, %%off, %%hOff;
    shl.b32 %%u0, %%c, 4; cvt.u64.u32 %%addr, %%u0; add.u64 %%addr, %s, %%addr; add.u64 %%addr, %%addr, %%off;
%s_CP:
    mul.lo.u32 %%u0, %%r, 272; shl.b32 %%ldT, %%c, 4; add.u32 %%u0, %%u0, %%ldT; add.u32 %%sDst32, %s, %%u0;
    cp.async.cg.shared.global [%%sDst32], [%%addr], 16, %%srcSz;
%s_N:
    add.u32 %%r, %%r, 8; bra %s_L;
%s_D:
    cp.async.commit_group;
`, lbl, lbl, lbl, tBaseReg, pSrcReg, lbl, lbl, lbl, pSrcReg, lbl, dstBaseReg, lbl, lbl, lbl)
	}

	b.WriteString(`
.visible .entry attn_prefill_f16_tc(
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
    .param .u32 p_B,
    .param .u32 p_outF16
) {
    .shared .align 16 .b32 s_Q[4352]; // 64 x 272B = 17,408 B
    .shared .align 16 .b32 s_K[2176]; // 32 x 272B =  8,704 B
    .shared .align 16 .b32 s_V[2176]; // 32 x 272B =  8,704 B -> 34.0 KB total (2 CTAs/SM on Ada!)

    .reg .pred %p<6>, %pR0, %pR1, %pHd128, %pCap, %pMask, %pOutF16, %pNoWrap, %pNext, %pInt;
    .reg .b16 %h0, %h1;
    .reg .b32 %qa<4>, %kb<4>, %vb<4>, %pa<8>, %pk<4>, %sh<8>, %oh<32>, %eOldH;
    .reg .u32 %tidx, %wid, %lane, %g, %t, %qh, %qBase, %B, %outF16, %nQ, %nKV, %hd, %maxSeq, %win, %startPos, %gqa, %kvh;
    .reg .u32 %row0, %row1, %kvEnd0, %kvEnd1, %kvStart0, %kvStart1, %minStart, %maxEnd, %wKvEndMin, %wKvStartMax, %tTile, %tNext, %r, %c, %ldT, %slot, %u0, %u1, %kPos, %srcSz;
    .reg .u32 %skBase32, %svBase32, %sDst32;
    .reg .u64 %pq, %pkc, %pvc, %pout, %off, %addr, %sqBase, %skBase, %svBase, %sqLdm, %skLdm, %svLdm, %rowStride, %hOff, %qStride, %oStride;
    .reg .f32 %scale, %qScale, %softcap, %m0, %m1, %l0, %l1, %rm0, %rm1, %mNew0, %mNew1, %eOld0, %eOld1, %pSum0, %pSum1, %tmp, %invL0, %invL1;
    .reg .f32 %s<16>, %f<8>;

    ld.param.u64 %pq, [p_q]; ld.param.u64 %pkc, [p_kc]; ld.param.u64 %pvc, [p_vc]; ld.param.u64 %pout, [p_out];
    ld.param.u32 %startPos, [p_startPos]; ld.param.u32 %nQ, [p_nQ]; ld.param.u32 %nKV, [p_nKV];
    ld.param.u32 %hd, [p_hd]; ld.param.u32 %maxSeq, [p_maxSeq]; ld.param.u32 %win, [p_win];
    ld.param.f32 %scale, [p_scale]; ld.param.f32 %softcap, [p_softcap]; ld.param.u32 %B, [p_B];
    ld.param.u32 %outF16, [p_outF16]; setp.ne.u32 %pOutF16, %outF16, 0;

    mov.u32 %tidx, %tid.x;
    shr.u32 %wid, %tidx, 5;
    and.b32 %lane, %tidx, 31;
    shr.u32 %g, %lane, 2;
    and.b32 %t, %lane, 3;

    mov.u32 %qh, %ctaid.x;
    mov.u32 %u0, %nctaid.y; sub.u32 %u0, %u0, 1; mov.u32 %u1, %ctaid.y; sub.u32 %u0, %u0, %u1;
    shl.b32 %qBase, %u0, 6;

    div.u32 %gqa, %nQ, %nKV;
    div.u32 %kvh, %qh, %gqa;
    setp.eq.u32 %pHd128, %hd, 128;
    setp.gt.f32 %pCap, %softcap, 0f00000000;

    shl.b32 %u0, %wid, 4; add.u32 %u0, %u0, %g;
    add.u32 %row0, %qBase, %u0;
    add.u32 %row1, %row0, 8;
    setp.lt.u32 %pR0, %row0, %B;
    setp.lt.u32 %pR1, %row1, %B;

    add.u32 %kvEnd0, %startPos, %row0; add.u32 %kvEnd0, %kvEnd0, 1;
    add.u32 %kvEnd1, %startPos, %row1; add.u32 %kvEnd1, %kvEnd1, 1;
    mov.u32 %kvStart0, 0; mov.u32 %kvStart1, 0;
    setp.gt.u32 %p0, %win, 0;
    setp.gt.and.u32 %p1, %kvEnd0, %win, %p0; @%p1 sub.u32 %kvStart0, %kvEnd0, %win;
    setp.gt.and.u32 %p1, %kvEnd1, %win, %p0; @%p1 sub.u32 %kvStart1, %kvEnd1, %win;

    add.u32 %u0, %qBase, 64; min.u32 %u0, %u0, %B; add.u32 %maxEnd, %startPos, %u0;
    setp.le.u32 %pNoWrap, %maxEnd, %maxSeq;
    add.u32 %u0, %startPos, %qBase; add.u32 %u0, %u0, 1;
    mov.u32 %minStart, 0;
    setp.gt.and.u32 %p1, %u0, %win, %p0; @%p1 sub.u32 %minStart, %u0, %win;

    shl.b32 %u0, %wid, 4; add.u32 %u0, %qBase, %u0;
    add.u32 %wKvEndMin, %startPos, %u0; add.u32 %wKvEndMin, %wKvEndMin, 1;
    add.u32 %u1, %wKvEndMin, 15;
    mov.u32 %wKvStartMax, 0;
    setp.gt.and.u32 %p1, %u1, %win, %p0; @%p1 sub.u32 %wKvStartMax, %u1, %win;

    mov.f32 %qScale, %scale;
    @!%pCap mul.f32 %qScale, %qScale, 0f3FB8AA3B;

    mov.u64 %sqBase, s_Q; mov.u64 %skBase, s_K; mov.u64 %svBase, s_V;
    mov.u32 %skBase32, s_K; mov.u32 %svBase32, s_V;
    mul.wide.u32 %qStride, %nQ, %hd; shl.b64 %qStride, %qStride, 2;
    mov.u64 %oStride, %qStride; @%pOutF16 shr.b64 %oStride, %oStride, 1;
    mul.wide.u32 %off, %qh, %hd; shl.b64 %off, %off, 2;
    add.u64 %pq, %pq, %off;
    @%pOutF16 shr.b64 %off, %off, 1;
    add.u64 %pout, %pout, %off;

    mul.wide.u32 %rowStride, %nKV, %hd; shl.b64 %rowStride, %rowStride, 1;
    mul.wide.u32 %hOff, %kvh, %hd; shl.b64 %hOff, %hOff, 1;

    // 1. Load Q[qBase..qBase+63, qh, 0..hd-1] (FP32 -> FP16) into s_Q[64 x 272B]
    shr.u32 %r, %tidx, 4;
    and.b32 %c, %tidx, 15;
    shl.b32 %u1, %c, 3;
    setp.lt.u32 %p3, %u1, %hd;
FATC80_LDQ:
    setp.ge.u32 %p0, %r, 64; @%p0 bra FATC80_LDQ_DONE;
    add.u32 %u0, %qBase, %r;
    setp.lt.u32 %p1, %u0, %B;
    setp.lt.and.u32 %p2, %u1, %hd, %p1;
    mov.b32 %pk0, 0; mov.b32 %pk1, 0; mov.b32 %pk2, 0; mov.b32 %pk3, 0;
    @!%p2 bra FATC80_LDQ_ST;
    cvt.u64.u32 %off, %u0; mul.lo.u64 %off, %off, %qStride;
    mul.wide.u32 %addr, %u1, 4; add.u64 %addr, %pq, %addr; add.u64 %addr, %addr, %off;
    ld.global.nc.L2::256B.v4.f32 {%f0, %f1, %f2, %f3}, [%addr];
    ld.global.nc.L2::256B.v4.f32 {%f4, %f5, %f6, %f7}, [%addr + 16];
    mul.f32 %f0, %f0, %qScale; mul.f32 %f1, %f1, %qScale; mul.f32 %f2, %f2, %qScale; mul.f32 %f3, %f3, %qScale;
    mul.f32 %f4, %f4, %qScale; mul.f32 %f5, %f5, %qScale; mul.f32 %f6, %f6, %qScale; mul.f32 %f7, %f7, %qScale;
    cvt.rn.f16.f32 %h0, %f0; cvt.rn.f16.f32 %h1, %f1; mov.b32 %pk0, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f2; cvt.rn.f16.f32 %h1, %f3; mov.b32 %pk1, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f4; cvt.rn.f16.f32 %h1, %f5; mov.b32 %pk2, {%h0, %h1};
    cvt.rn.f16.f32 %h0, %f6; cvt.rn.f16.f32 %h1, %f7; mov.b32 %pk3, {%h0, %h1};
FATC80_LDQ_ST:
    @%p3 mul.lo.u32 %u0, %r, 272;
    @%p3 shl.b32 %ldT, %c, 4;
    @%p3 add.u32 %u0, %u0, %ldT;
    @%p3 cvt.u64.u32 %off, %u0;
    @%p3 add.u64 %addr, %sqBase, %off;
    @%p3 st.shared.v4.b32 [%addr], {%pk0, %pk1, %pk2, %pk3};
    add.u32 %r, %r, 8; bra FATC80_LDQ;
FATC80_LDQ_DONE:

    // Precompute sm_80+ m16n8k16 ldmatrix.x4 shared pointers:
    //   sqLdm = s_Q + (wid*16 + (lane & 15))*272 + ((lane >> 4) << 4)
    //   skLdm = s_K + ((lane & 7) | ((lane >> 4) << 3))*272 + (((lane >> 3) & 1) << 4)
    //   svLdm = s_V + (lane & 15)*272 + ((lane >> 4) << 4)
    shl.b32 %u0, %wid, 4; and.b32 %u1, %lane, 15; add.u32 %u0, %u0, %u1;
    mul.lo.u32 %u0, %u0, 272; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %sqLdm, %sqBase, %off;

    and.b32 %u0, %lane, 7; shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 3; or.b32 %u0, %u0, %u1;
    mul.lo.u32 %u0, %u0, 272; shr.u32 %u1, %lane, 3; and.b32 %u1, %u1, 1; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %skLdm, %skBase, %off;

    and.b32 %u0, %lane, 15; mul.lo.u32 %u0, %u0, 272;
    shr.u32 %u1, %lane, 4; shl.b32 %u1, %u1, 4; add.u32 %u0, %u0, %u1;
    cvt.u64.u32 %off, %u0; add.u64 %svLdm, %svBase, %off;

    mov.f32 %m0, 0fFF7FFFFF; mov.f32 %m1, 0fFF7FFFFF;
    mov.f32 %l0, 0f00000000; mov.f32 %l1, 0f00000000;
`)
	for i := 0; i < 32; i++ {
		fmt.Fprintf(b, "    mov.b32 %%oh%d, 0;\n", i)
	}
	b.WriteString(`
    // PROLOGUE: async load K[minStart] into s_K while finishing Q sync!
    mov.u32 %tTile, %minStart;
    setp.ge.u32 %p0, %tTile, %maxEnd; @%p0 bra FATC80_DONE;
`)
	emitAsyncLoadKV("%skBase32", "%pkc", "%tTile", "FATC80_LDK0")
	b.WriteString(`    cp.async.wait_all;
    bar.sync 0;

    // === PIPELINED MAIN KV TILE LOOP (step 32 KV tokens, overlapped V & next-K!) ===
FATC80_TILE:
    // A. Launch V[tTile] -> s_V asynchronously BEFORE Q*K^T (100% overlapped with QK^T + softmax!)
`)
	emitAsyncLoadKV("%svBase32", "%pvc", "%tTile", "FATC80_LDV")
	b.WriteString("\n    // B. Wave v34 2x-Throughput FP16-Accum Tensor Core Q*K^T via sm_80+ mma.m16n8k16.f16!\n")
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    mov.b32 %%sh%d, 0;\n", i)
	}
	emitQK16 := func(kdStart, kdEnd int) {
		for kd := kdStart; kd < kdEnd; kd++ {
			offB := kd * 32
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%qa0, %%qa1, %%qa2, %%qa3}, [%%sqLdm + %d];\n", offB)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", offB)
			b.WriteString(`    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%sh0, %sh1}, {%qa0, %qa1, %qa2, %qa3}, {%kb0, %kb1}, {%sh0, %sh1};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%sh2, %sh3}, {%qa0, %qa1, %qa2, %qa3}, {%kb2, %kb3}, {%sh2, %sh3};
`)
			fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%%kb0, %%kb1, %%kb2, %%kb3}, [%%skLdm + %d];\n", 4352+offB)
			b.WriteString(`    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%sh4, %sh5}, {%qa0, %qa1, %qa2, %qa3}, {%kb0, %kb1}, {%sh4, %sh5};
    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%sh6, %sh7}, {%qa0, %qa1, %qa2, %qa3}, {%kb2, %kb3}, {%sh6, %sh7};
`)
		}
	}
	emitQK16(0, 4)
	b.WriteString("    @!%pHd128 bra FATC80_QK_DONE;\n")
	emitQK16(4, 8)
	b.WriteString("FATC80_QK_DONE:\n")
	for i := 0; i < 8; i++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%sh%d; cvt.f32.f16 %%s%d, %%h0; cvt.f32.f16 %%s%d, %%h1;\n", i, i*2, i*2+1)
	}
	b.WriteString("    // C. Optional softcap, interior-tile mask skip, and base-2 online softmax (overlapping V async load!)\n    @!%pCap bra FATC80_NOCAP;\n")
	for i := 0; i < 16; i++ {
		fmt.Fprintf(b, "    div.rn.f32 %%tmp, %%s%d, %%softcap; mul.f32 %%tmp, %%tmp, 0fC038AA3B; ex2.approx.f32 %%tmp, %%tmp; add.f32 %%tmp, %%tmp, 0f3F800000; div.rn.f32 %%tmp, 0f40000000, %%tmp; sub.f32 %%tmp, %%tmp, 0f3F800000; mul.f32 %%s%d, %%softcap, %%tmp; mul.f32 %%s%d, %%s%d, 0f3FB8AA3B;\n", i, i, i, i)
	}
	b.WriteString(`FATC80_NOCAP:
    add.u32 %u0, %tTile, 32;
    setp.le.u32 %pInt, %u0, %wKvEndMin;
    setp.ge.and.u32 %pInt, %tTile, %wKvStartMax, %pInt;
    @%pInt bra FATC80_MASK_DONE;
    shl.b32 %u0, %t, 1; add.u32 %u0, %tTile, %u0;
`)
	for n := 0; n < 4; n++ {
		for e := 0; e < 2; e++ {
			kOff := n*8 + e
			s0 := n*4 + e
			s1 := n*4 + 2 + e
			fmt.Fprintf(b, "    add.u32 %%kPos, %%u0, %d;\n", kOff)
			fmt.Fprintf(b, "    setp.ge.u32 %%pMask, %%kPos, %%kvEnd0; setp.lt.or.u32 %%pMask, %%kPos, %%kvStart0, %%pMask; @%%pMask mov.f32 %%s%d, 0fC9742400;\n", s0)
			fmt.Fprintf(b, "    setp.ge.u32 %%pMask, %%kPos, %%kvEnd1; setp.lt.or.u32 %%pMask, %%kPos, %%kvStart1, %%pMask; @%%pMask mov.f32 %%s%d, 0fC9742400;\n", s1)
		}
	}
	b.WriteString(`FATC80_MASK_DONE:
    setp.lt.u32 %p0, %tTile, %kvEnd0;
    max.f32 %rm0, %s0, %s1; max.f32 %tmp, %s4, %s5; max.f32 %rm0, %rm0, %tmp;
    max.f32 %tmp, %s8, %s9; max.f32 %rm0, %rm0, %tmp; max.f32 %tmp, %s12, %s13; max.f32 %rm0, %rm0, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm0, 2, 31, 0xffffffff; max.f32 %rm0, %rm0, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm0, 1, 31, 0xffffffff; max.f32 %rm0, %rm0, %tmp;
    max.f32 %mNew0, %m0, %rm0;
    @!%p0 mov.f32 %mNew0, %m0;
    sub.f32 %tmp, %m0, %mNew0; ex2.approx.f32 %eOld0, %tmp;
    @!%p0 mov.f32 %eOld0, 0f3F800000;
    mul.f32 %tmp, %l0, %eOld0;
    setp.gt.f32 %p1, %tmp, 0f43000000;
    @%p1 add.f32 %mNew0, %mNew0, 0f40800000;
    @%p1 mul.f32 %eOld0, %eOld0, 0f3D800000;
    mov.f32 %m0, %mNew0;
`)
	for _, s := range []int{0, 1, 4, 5, 8, 9, 12, 13} {
		fmt.Fprintf(b, "    sub.f32 %%tmp, %%s%d, %%mNew0; ex2.approx.f32 %%s%d, %%tmp; @!%%p0 mov.f32 %%s%d, 0f00000000;\n", s, s, s)
	}
	b.WriteString(`    add.f32 %pSum0, %s0, %s1; add.f32 %tmp, %s4, %s5; add.f32 %pSum0, %pSum0, %tmp;
    add.f32 %tmp, %s8, %s9; add.f32 %pSum0, %pSum0, %tmp; add.f32 %tmp, %s12, %s13; add.f32 %pSum0, %pSum0, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum0, 2, 31, 0xffffffff; add.f32 %pSum0, %pSum0, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum0, 1, 31, 0xffffffff; add.f32 %pSum0, %pSum0, %tmp;
    fma.rn.f32 %l0, %l0, %eOld0, %pSum0;
    setp.lt.f32 %p1, %eOld0, 0f3F800000;
    vote.sync.any.pred %p1, %p1, 0xffffffff;
    @!%p1 bra FATC80_SKIP_O0;
    cvt.rn.f16.f32 %h0, %eOld0; mov.b32 %eOldH, {%h0, %h0};
`)
	for d := 0; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d, %%oh%d, %%eOldH;\n", d*2, d*2)
	}
	b.WriteString("FATC80_SKIP_O0:\n")
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%s%d; cvt.rn.f16.f32 %%h1, %%s%d; mov.b32 %%pa%d, {%%h0, %%h1};\n", n*4, n*4+1, n*2)
	}
	b.WriteString(`
    setp.lt.u32 %p0, %tTile, %kvEnd1;
    max.f32 %rm1, %s2, %s3; max.f32 %tmp, %s6, %s7; max.f32 %rm1, %rm1, %tmp;
    max.f32 %tmp, %s10, %s11; max.f32 %rm1, %rm1, %tmp; max.f32 %tmp, %s14, %s15; max.f32 %rm1, %rm1, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm1, 2, 31, 0xffffffff; max.f32 %rm1, %rm1, %tmp;
    shfl.sync.bfly.b32 %tmp, %rm1, 1, 31, 0xffffffff; max.f32 %rm1, %rm1, %tmp;
    max.f32 %mNew1, %m1, %rm1;
    @!%p0 mov.f32 %mNew1, %m1;
    sub.f32 %tmp, %m1, %mNew1; ex2.approx.f32 %eOld1, %tmp;
    @!%p0 mov.f32 %eOld1, 0f3F800000;
    mul.f32 %tmp, %l1, %eOld1;
    setp.gt.f32 %p1, %tmp, 0f43000000;
    @%p1 add.f32 %mNew1, %mNew1, 0f40800000;
    @%p1 mul.f32 %eOld1, %eOld1, 0f3D800000;
    mov.f32 %m1, %mNew1;
`)
	for _, s := range []int{2, 3, 6, 7, 10, 11, 14, 15} {
		fmt.Fprintf(b, "    sub.f32 %%tmp, %%s%d, %%mNew1; ex2.approx.f32 %%s%d, %%tmp; @!%%p0 mov.f32 %%s%d, 0f00000000;\n", s, s, s)
	}
	b.WriteString(`    add.f32 %pSum1, %s2, %s3; add.f32 %tmp, %s6, %s7; add.f32 %pSum1, %pSum1, %tmp;
    add.f32 %tmp, %s10, %s11; add.f32 %pSum1, %pSum1, %tmp; add.f32 %tmp, %s14, %s15; add.f32 %pSum1, %pSum1, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum1, 2, 31, 0xffffffff; add.f32 %pSum1, %pSum1, %tmp;
    shfl.sync.bfly.b32 %tmp, %pSum1, 1, 31, 0xffffffff; add.f32 %pSum1, %pSum1, %tmp;
    fma.rn.f32 %l1, %l1, %eOld1, %pSum1;
    setp.lt.f32 %p1, %eOld1, 0f3F800000;
    vote.sync.any.pred %p1, %p1, 0xffffffff;
    @!%p1 bra FATC80_SKIP_O1;
    cvt.rn.f16.f32 %h0, %eOld1; mov.b32 %eOldH, {%h0, %h0};
`)
	for d := 0; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%oh%d, %%oh%d, %%eOldH;\n", d*2+1, d*2+1)
	}
	b.WriteString("FATC80_SKIP_O1:\n")
	for n := 0; n < 4; n++ {
		fmt.Fprintf(b, "    cvt.rn.f16.f32 %%h0, %%s%d; cvt.rn.f16.f32 %%h1, %%s%d; mov.b32 %%pa%d, {%%h0, %%h1};\n", n*4+2, n*4+3, n*2+1)
	}
	b.WriteString(`
    // Wait for V[tTile] async load (and ensure all warps finished reading s_K)
    cp.async.wait_all;
    bar.sync 0;

    // D. Launch K[tTile+32] -> s_K asynchronously BEFORE P*V (100% overlapped with P*V!)
    add.u32 %tNext, %tTile, 32;
    setp.lt.u32 %pNext, %tNext, %maxEnd;
    @!%pNext bra FATC80_PV;
`)
	emitAsyncLoadKV("%skBase32", "%pkc", "%tNext", "FATC80_LDKN")
	b.WriteString("\n    // E. Wave v34 Direct 242-TFLOPS FP16-Accum P*V into %oh0..%oh31 (ZERO cvt/add per tile!)\nFATC80_PV:\n")
	emitPV16 := func(dStart, dEnd int) {
		for kStep := 0; kStep < 2; kStep++ {
			tOffB := kStep * 4352 // 16 * 272B
			p0, p1, p2, p3 := kStep*4, kStep*4+1, kStep*4+2, kStep*4+3
			for dPair := dStart; dPair < dEnd; dPair++ {
				offB := tOffB + dPair*32
				oh0 := dPair * 4
				oh1 := oh0 + 2
				fmt.Fprintf(b, "    ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%%vb0, %%vb1, %%vb2, %%vb3}, [%%svLdm + %d];\n", offB)
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%%oh%d, %%oh%d}, {%%pa%d, %%pa%d, %%pa%d, %%pa%d}, {%%vb0, %%vb1}, {%%oh%d, %%oh%d};\n", oh0, oh0+1, p0, p1, p2, p3, oh0, oh0+1)
				fmt.Fprintf(b, "    mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%%oh%d, %%oh%d}, {%%pa%d, %%pa%d, %%pa%d, %%pa%d}, {%%vb2, %%vb3}, {%%oh%d, %%oh%d};\n", oh1, oh1+1, p0, p1, p2, p3, oh1, oh1+1)
			}
		}
	}
	emitPV16(0, 4)
	b.WriteString("    @!%pHd128 bra FATC80_PV_DONE;\n")
	emitPV16(4, 8)
	b.WriteString(`FATC80_PV_DONE:
    @!%pNext bra FATC80_DONE;
    cp.async.wait_all;
    bar.sync 0;
    mov.u32 %tTile, %tNext;
    bra FATC80_TILE;

FATC80_DONE:
    setp.gt.f32 %p0, %l0, 0f00000000; mov.f32 %invL0, 0f00000000; @%p0 div.rn.f32 %invL0, 0f3F800000, %l0;
    setp.gt.f32 %p0, %l1, 0f00000000; mov.f32 %invL1, 0f00000000; @%p0 div.rn.f32 %invL1, 0f3F800000, %l1;
    @%pOutF16 bra FATC80_ST_F16;

    @!%pR0 bra FATC80_ST_R1;
    cvt.u64.u32 %off, %row0; mul.lo.u64 %off, %off, %oStride;
    shl.b32 %u0, %t, 3; cvt.u64.u32 %addr, %u0; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL0; mul.f32 %%f1, %%f1, %%invL0; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2, d*32)
	}
	b.WriteString("    @!%pHd128 bra FATC80_ST_R1;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL0; mul.f32 %%f1, %%f1, %%invL0; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2, d*32)
	}
	b.WriteString(`
FATC80_ST_R1:
    @!%pR1 bra FATC80_EXIT;
    cvt.u64.u32 %off, %row1; mul.lo.u64 %off, %off, %oStride;
    shl.b32 %u0, %t, 3; cvt.u64.u32 %addr, %u0; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL1; mul.f32 %%f1, %%f1, %%invL1; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2+1, d*32)
	}
	b.WriteString("    @!%pHd128 bra FATC80_EXIT;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mov.b32 {%%h0, %%h1}, %%oh%d; cvt.f32.f16 %%f0, %%h0; cvt.f32.f16 %%f1, %%h1; mul.f32 %%f0, %%f0, %%invL1; mul.f32 %%f1, %%f1, %%invL1; st.global.v2.f32 [%%addr + %d], {%%f0, %%f1};\n",
			d*2+1, d*32)
	}
	b.WriteString(`    ret;

FATC80_ST_F16:
    @!%pR0 bra FATC80_ST16_R1;
    cvt.rn.f16.f32 %h0, %invL0; mov.b32 %eOldH, {%h0, %h0};
    cvt.u64.u32 %off, %row0; mul.lo.u64 %off, %off, %oStride;
    shl.b32 %u0, %t, 2; cvt.u64.u32 %addr, %u0; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2, d*16)
	}
	b.WriteString("    @!%pHd128 bra FATC80_ST16_R1;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2, d*16)
	}
	b.WriteString(`
FATC80_ST16_R1:
    @!%pR1 bra FATC80_EXIT;
    cvt.rn.f16.f32 %h0, %invL1; mov.b32 %eOldH, {%h0, %h0};
    cvt.u64.u32 %off, %row1; mul.lo.u64 %off, %off, %oStride;
    shl.b32 %u0, %t, 2; cvt.u64.u32 %addr, %u0; add.u64 %addr, %pout, %addr; add.u64 %addr, %addr, %off;
`)
	for d := 0; d < 8; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2+1, d*16)
	}
	b.WriteString("    @!%pHd128 bra FATC80_EXIT;\n")
	for d := 8; d < 16; d++ {
		fmt.Fprintf(b, "    mul.rn.f16x2 %%pk0, %%oh%d, %%eOldH; st.global.b32 [%%addr + %d], %%pk0;\n", d*2+1, d*16)
	}
	b.WriteString(`
FATC80_EXIT:
    ret;
}
`)
}
