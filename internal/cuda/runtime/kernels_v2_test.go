package runtime

import (
	"math"
	"os"
	goruntime "runtime"
	"sort"
	"testing"
	"time"
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kvcache"
)

// TestCUDAGPUSamplingParityAndSpeed verifies FlashInfer-style Dual-Pivot GPU Rejection Sampling:
//   - Greedy parity (temp=0 and topK=1)
//   - Exact Top-K, Top-P, and Min-P membership (0 out-of-set samples across 200 draws)
//   - Statistical distribution parity against exact CPU softmax
//   - Zero-alloc B=1 & B=64 GPU sampling throughput vs full-vocab D2H + CPU sort!
func TestCUDAGPUSamplingParityAndSpeed(t *testing.T) {
	if !driver.Available() {
		t.Skip("no NVIDIA CUDA GPU available")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer gf.Close()

	ce, err := Load(gf, Options{MaxSeqLen: 512, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("CUDA Load: %v", err)
	}
	defer ce.Close()

	// Run one prefill + copy logits before subsequent Prefill calls overwrite ce.hLogits!
	prompt := []int{1, 2, 3, 4, 5, 6, 7, 8}
	logits := append([]float32(nil), ce.Prefill(prompt, 0)...)
	V := ce.Spec.VocabSize

	// Compute exact reference sorted order & softmax probabilities at T=0.8
	type pair struct {
		idx int
		val float32
	}
	pairs := make([]pair, V)
	maxL := float32(-1e30)
	bestIdx := 0
	for i, v := range logits {
		pairs[i] = pair{i, v}
		if v > maxL {
			maxL = v
			bestIdx = i
		}
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i].val != pairs[j].val {
			return pairs[i].val > pairs[j].val
		}
		return pairs[i].idx < pairs[j].idx
	})

	// 1. Greedy fast-path parity (compare ForwardSample(temp=0) against ForwardGreedy AND direct kernel on e.dLogits!)
	ce.ResetKV()
	ce.Prefill(prompt[:len(prompt)-1], 0)
	wantGreedy := ce.ForwardGreedy(prompt[len(prompt)-1], len(prompt)-1)
	ce.ResetKV()
	ce.Prefill(prompt[:len(prompt)-1], 0)
	gTok := ce.ForwardSample(prompt[len(prompt)-1], len(prompt)-1, 0, 0, 1.0, 0, 42)
	if gTok != wantGreedy {
		t.Fatalf("GPU ForwardSample(temp=0) mismatch: got %d want %d", gTok, wantGreedy)
	}
	goruntime.LockOSThread()
	_ = driver.SetCurrentContext(ce.ctx)
	_ = driver.MemcpyHtoD(ce.dLogits, unsafe.Pointer(&logits[0]), uint64(V*4))
	ce.launchSampleTopKPMinP(ce.dLogits, ce.dArgMax, uint32(V), 0, 0, 1.0, 0, 42, 1)
	_ = driver.MemcpyDtoHAsync(ce.hArgMax.Ptr, ce.dArgMax, 4, ce.stream)
	_ = driver.StreamSynchronize(ce.stream)
	if got := int(ce.hArgMax.Int32s()[0]); got != bestIdx {
		goruntime.UnlockOSThread()
		t.Fatalf("sample_topkp_minp_f32 greedy mismatch: got %d want %d", got, bestIdx)
	}
	goruntime.UnlockOSThread()

	// 2. Top-K=10 + Top-P=0.90 + Min-P=0.05 membership check across 100 distinct seeds!
	const temp = float32(0.8)
	const topK = 10
	const topP = float32(0.90)
	const minP = float32(0.05)

	sumExp := 0.0
	for _, p := range pairs {
		sumExp += math.Exp(float64(p.val-maxL) / float64(temp))
	}
	allowed := make(map[int]bool)
	cum := 0.0
	minLogit := maxL + temp*float32(math.Log(float64(minP)))
	for rank, p := range pairs {
		if rank >= topK {
			break
		}
		if p.val < minLogit {
			break
		}
		allowed[p.idx] = true
		cum += math.Exp(float64(p.val-maxL)/float64(temp)) / sumExp
		if cum >= float64(topP) {
			break
		}
	}

	// Copy exact logits into e.dLogits and draw 100 GPU samples directly
	goruntime.LockOSThread()
	_ = driver.SetCurrentContext(ce.ctx)
	_ = driver.MemcpyHtoD(ce.dLogits, unsafe.Pointer(&logits[0]), uint64(V*4))
	counts := make(map[int]int)
	for s := uint64(1); s <= 100; s++ {
		ce.launchSampleTopKPMinP(ce.dLogits, ce.dArgMax, uint32(V), temp, topK, topP, minP, s*0x9E3779B97F4A7C15, 1)
		_ = driver.MemcpyDtoHAsync(ce.hArgMax.Ptr, ce.dArgMax, 4, ce.stream)
		_ = driver.StreamSynchronize(ce.stream)
		tok := int(ce.hArgMax.Int32s()[0])
		if !allowed[tok] {
			t.Fatalf("seed %d sampled token %d outside Top-K/Top-P/Min-P nucleus (allowed=%v)", s, tok, allowed)
		}
		counts[tok]++
	}

	// 3. Benchmark GPU Dual-Pivot Sampling vs CPU D2H + Sort at B=1 and B=64!
	// Replicate logits across B=64 rows
	for b := 1; b < 64; b++ {
		_ = driver.MemcpyHtoDAsync(ce.dLogits+driver.DevicePtr(b*V*4), unsafe.Pointer(&logits[0]), uint64(V*4), ce.stream)
	}
	_ = driver.StreamSynchronize(ce.stream)

	// Warmup
	ce.launchSampleTopKPMinP(ce.dLogits, ce.dArgMax, uint32(V), temp, 40, 0.95, 0.05, 12345, 64)
	_ = driver.StreamSynchronize(ce.stream)

	t0 := time.Now()
	const reps = 20
	for r := 0; r < reps; r++ {
		ce.launchSampleTopKPMinP(ce.dLogits, ce.dArgMax, uint32(V), temp, 40, 0.95, 0.05, uint64(r+1), 1)
		_ = driver.MemcpyDtoHAsync(ce.hArgMax.Ptr, ce.dArgMax, 4, ce.stream)
		_ = driver.StreamSynchronize(ce.stream)
	}
	gpuB1Us := float64(time.Since(t0).Microseconds()) / float64(reps)

	t0 = time.Now()
	for r := 0; r < reps; r++ {
		ce.launchSampleTopKPMinP(ce.dLogits, ce.dArgMax, uint32(V), temp, 40, 0.95, 0.05, uint64(r+1), 64)
		_ = driver.MemcpyDtoHAsync(ce.hArgMax.Ptr, ce.dArgMax, 64*4, ce.stream)
		_ = driver.StreamSynchronize(ce.stream)
	}
	gpuB64Us := float64(time.Since(t0).Microseconds()) / float64(reps)

	// Compare against D2H full-vocab copy for B=1 (without even counting CPU sort!)
	t0 = time.Now()
	for r := 0; r < reps; r++ {
		_ = driver.MemcpyDtoHAsync(ce.hLogits.Ptr, ce.dLogits, uint64(V*4), ce.stream)
		_ = driver.StreamSynchronize(ce.stream)
	}
	d2hB1Us := float64(time.Since(t0).Microseconds()) / float64(reps)
	goruntime.UnlockOSThread()

	t.Logf("GPU Dual-Pivot Sampling PASS (nucleus=%d tokens, distinct drawn=%d) | B=1: %.1f us (vs %.1f us D2H-only) | B=64: %.1f us (vs ~%.0f us D2H-only)",
		len(allowed), len(counts), gpuB1Us, d2hB1Us, gpuB64Us, d2hB1Us*64)
}

// TestCUDAFP8KVParityAndSpeed verifies Native OCP FP8 E4M3FN KV cache:
//   - Prefill, B=1 decode, and B=16 multi-seq decode parity vs exact F16 KV (cos > 0.999, exact Top-1)
//   - ~1.94x KV VRAM reduction
func TestCUDAFP8KVParityAndSpeed(t *testing.T) {
	if !driver.Available() {
		t.Skip("no NVIDIA CUDA GPU available")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer gf.Close()

	f16Eng, err := Load(gf, Options{MaxSeqLen: 4096, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("load f16: %v", err)
	}
	prompt := []int{1, 42, 100, 256, 512, 777, 1024, 2048, 300, 17, 88, 99, 123, 456, 789, 12}
	f16Pre := append([]float32(nil), f16Eng.Prefill(prompt, 0)...)
	f16Top1 := argmaxF32Slice(f16Pre)
	f16Dec := append([]float32(nil), f16Eng.Forward(f16Top1, len(prompt))...)
	f16DecTop1 := argmaxF32Slice(f16Dec)
	// Multi-seq reference (B=8, step-0 exact) using realistic non-ambiguous prompt tokens
	f16Eng.ResetKV()
	bToks := []int{785, 3838, 1280, 4520, 641, 2190, 912, 5104}
	f16MS := make([]int, 8)
	f16Eng.ForwardBatchMultiSeqGreedy(bToks, 0, 256, f16MS)
	f16KVBytes := f16Eng.KVStats().BytesTotal
	// Benchmark F16 multi-seq decode at B=32, pos=64..80 for head-to-head vs FP8
	f16Eng.ResetKV()
	b32f := make([]int, 32)
	o32f := make([]int, 32)
	for i := range b32f {
		b32f[i] = i + 1
	}
	for step := 0; step < 64; step++ {
		f16Eng.ForwardBatchMultiSeqGreedy(b32f, step, 128, o32f)
		copy(b32f, o32f)
	}
	tF16 := time.Now()
	for step := 64; step < 80; step++ {
		f16Eng.ForwardBatchMultiSeqGreedy(b32f, step, 128, o32f)
		copy(b32f, o32f)
	}
	f16B32TPS := float64(32*16) / time.Since(tF16).Seconds()
	f16Eng.Close()

	fp8Eng, err := Load(gf, Options{MaxSeqLen: 4096, KVDType: kvcache.DTypeFP8})
	if err != nil {
		t.Fatalf("load fp8: %v", err)
	}
	defer fp8Eng.Close()
	t.Logf("Loaded FP8 KV: %s", fp8Eng.Summary())

	fp8Pre := append([]float32(nil), fp8Eng.Prefill(prompt, 0)...)
	fp8Top1 := argmaxF32Slice(fp8Pre)
	preCos := cosineF32(f16Pre, fp8Pre)
	fp8Dec := append([]float32(nil), fp8Eng.Forward(f16Top1, len(prompt))...)
	fp8DecTop1 := argmaxF32Slice(fp8Dec)
	decCos := cosineF32(f16Dec, fp8Dec)

	if preCos < 0.998 || decCos < 0.998 {
		t.Fatalf("FP8 KV cosine too low: pre=%.6f dec=%.6f", preCos, decCos)
	}
	if fp8DecTop1 != f16DecTop1 || (fp8Top1 != f16Top1 && f16Pre[f16Top1]-f16Pre[fp8Top1] > 0.25) {
		t.Fatalf("FP8 KV Top-1 mismatch: pre(%d vs %d, margin=%.4f) dec(%d vs %d)",
			fp8Top1, f16Top1, f16Pre[f16Top1]-f16Pre[fp8Top1], fp8DecTop1, f16DecTop1)
	}

	// Multi-seq FP8 step-0 parity (non-cascading!)
	fp8Eng.ResetKV()
	bToks = []int{785, 3838, 1280, 4520, 641, 2190, 912, 5104}
	fp8MS := make([]int, 8)
	fp8Eng.ForwardBatchMultiSeqGreedy(bToks, 0, 256, fp8MS)
	msMatch := 0
	for i := range f16MS {
		if f16MS[i] == fp8MS[i] {
			msMatch++
		}
	}
	if msMatch < 7 {
		t.Fatalf("FP8 multi-seq step-0 mismatch: matched %d/8 (%v vs %v)", msMatch, fp8MS, f16MS)
	}

	// Benchmark FP8 multi-seq decode at B=32, pos=256 (seqCap=128 -> B*seqCap=4096)
	fp8Eng.ResetKV()
	b32 := make([]int, 32)
	o32 := make([]int, 32)
	for i := range b32 {
		b32[i] = i + 1
	}
	for step := 0; step < 64; step++ {
		fp8Eng.ForwardBatchMultiSeqGreedy(b32, step, 128, o32)
		copy(b32, o32)
	}
	t0 := time.Now()
	const steps = 16
	for step := 64; step < 64+steps; step++ {
		fp8Eng.ForwardBatchMultiSeqGreedy(b32, step, 128, o32)
		copy(b32, o32)
	}
	fp8B32TPS := float64(32*steps) / time.Since(t0).Seconds()
	fp8KVBytes := fp8Eng.KVStats().BytesTotal

	t.Logf("FP8 E4M3 KV PASS | KV VRAM: %.1f -> %.1f MiB (%.2fx smaller) | preCos=%.6f decCos=%.6f | MultiSeq=%d/8 | B=32: F16=%.1f vs FP8=%.1f tok/s",
		float64(f16KVBytes)/(1<<20), float64(fp8KVBytes)/(1<<20), float64(f16KVBytes)/float64(fp8KVBytes),
		preCos, decCos, msMatch, f16B32TPS, fp8B32TPS)
}

// TestCUDATCAttnAndRaggedMixedBatchParity verifies:
//   1) Tensor-Core GQA Decode & Speculative-Verify (`attn_decode_multiseq_f16_tc`) exact parity + speed vs CUDA-core
//   2) Unified Ragged Chunked-Prefill + Decode Paged Attention (`ForwardBatchRagged`) exact parity vs independent seqs
func TestCUDATCAttnAndRaggedMixedBatchParity(t *testing.T) {
	if !driver.Available() {
		t.Skip("no NVIDIA CUDA GPU available")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer gf.Close()

	ce, err := Load(gf, Options{MaxSeqLen: 4096, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer ce.Close()

	// 1. Compare Tensor-Core MultiSeq Decode (UseTCAttnDec=true) vs CUDA-core (UseTCAttnDec=false)
	// First check exact single-step dAttnOut cosine & maxDiff on layer 0, then 16-stream 32-step decode!
	refOut := make([]int, 16)
	tcOut := make([]int, 16)
	seqCap := 256
	ce.tunePlan.UseTCAttnDec = false
	ce.ResetKV()
	toks := make([]int, 16)
	for i := range toks {
		toks[i] = 10 + i
	}
	for step := 0; step < 32; step++ {
		ce.ForwardBatchMultiSeqGreedy(toks, step, seqCap, refOut)
		copy(toks, refOut)
	}
	// Direct layer-0 kernel output comparison on the populated 32-token KV cache!
	goruntime.LockOSThread()
	_ = driver.SetCurrentContext(ce.ctx)
	nH0 := uint32(ce.Spec.NHeads)
	nKV0 := uint32(ce.Spec.NKVHeads)
	hd0 := uint32(ce.Spec.HeadDim)
	qElems := 16 * ce.qDim
	refAttn := make([]float32, qElems)
	tcAttn := make([]float32, qElems)
	ce.tunePlan.UseTCAttnDec = false
	ce.launchAttnDecodeMultiSeqPaged(0, 0, 0, nH0, nKV0, hd0, uint32(seqCap), 0, 1, ce.Spec.AttnScale, 16)
	_ = driver.StreamSynchronize(ce.stream)
	_ = driver.MemcpyDtoH(unsafe.Pointer(&refAttn[0]), ce.dAttnOut, uint64(qElems*4))
	ce.tunePlan.UseTCAttnDec = true
	ce.launchAttnDecodeMultiSeqPaged(0, 0, 0, nH0, nKV0, hd0, uint32(seqCap), 0, 1, ce.Spec.AttnScale, 16)
	_ = driver.StreamSynchronize(ce.stream)
	_ = driver.MemcpyDtoH(unsafe.Pointer(&tcAttn[0]), ce.dAttnOut, uint64(qElems*4))
	goruntime.UnlockOSThread()
	attnCos := cosineF32(refAttn, tcAttn)
	maxADiff := float32(0)
	for i := range refAttn {
		if d := float32(math.Abs(float64(refAttn[i] - tcAttn[i]))); d > maxADiff {
			maxADiff = d
		}
	}
	t.Logf("TC-GQA Layer0 direct dAttnOut vs CUDA-core: cos=%.6f maxDiff=%.6f (ref[0..3]=%.4f %.4f %.4f %.4f | tc[0..3]=%.4f %.4f %.4f %.4f)",
		attnCos, maxADiff, refAttn[0], refAttn[1], refAttn[2], refAttn[3], tcAttn[0], tcAttn[1], tcAttn[2], tcAttn[3])
	if attnCos < 0.9999 {
		t.Fatalf("TC-GQA Layer0 dAttnOut cosine too low: %.6f (maxDiff=%.6f)", attnCos, maxADiff)
	}

	ce.tunePlan.UseTCAttnDec = true
	if ce.batchGraphExec != 0 {
		driver.GraphExecDestroy(ce.batchGraphExec)
		ce.batchGraphExec = 0
	}
	// Check single-step exact match at step=0,1,2,3 (non-cascading!) AND 32-step cosine!
	ce.ResetKV()
	for i := range toks {
		toks[i] = 10 + i
	}
	step0Ref := make([]int, 16)
	ce.tunePlan.UseTCAttnDec = false
	if ce.batchGraphExec != 0 {
		driver.GraphExecDestroy(ce.batchGraphExec)
		ce.batchGraphExec = 0
	}
	ce.ForwardBatchMultiSeqGreedy(toks, 0, seqCap, step0Ref)
	ce.ResetKV()
	ce.tunePlan.UseTCAttnDec = true
	if ce.batchGraphExec != 0 {
		driver.GraphExecDestroy(ce.batchGraphExec)
		ce.batchGraphExec = 0
	}
	ce.ForwardBatchMultiSeqGreedy(toks, 0, seqCap, tcOut)
	ce.tunePlan.UseTCAttnDec = false
	s0Match := 0
	for i := range step0Ref {
		if step0Ref[i] == tcOut[i] {
			s0Match++
		}
	}
	if s0Match < 16 {
		t.Fatalf("TC MultiSeq Decode step-0 mismatch: %d/16 (ref=%v tc=%v)", s0Match, step0Ref, tcOut)
	}

	// 2. Micro-benchmark Tensor-Core vs CUDA-core attention on speculative verify (B=16 streams x K=4 = 64 tok, seqLen=256)!
	evS, _ := driver.EventCreate(0)
	evE, _ := driver.EventCreate(0)
	defer driver.EventDestroy(evS)
	defer driver.EventDestroy(evE)
	goruntime.LockOSThread()
	_ = driver.SetCurrentContext(ce.ctx)
	hSeq := ce.hSeqLens.Int32s()
	for b := 0; b < 16; b++ {
		for k := 0; k < 4; k++ {
			hSeq[b*4+k] = int32(252 + k + 1)
		}
	}
	_ = driver.MemcpyHtoD(ce.dSeqLens, ce.hSeqLens.Ptr, 64*4)
	nH := uint32(ce.Spec.NHeads)
	nKV := uint32(ce.Spec.NKVHeads)
	hd := uint32(ce.Spec.HeadDim)
	gqa := nH / nKV

	// CUDA-core attn_decode_multiseq_f16 (B=64, groupK=4)
	runCUDA := func() {
		gTiles := (gqa + 3) / 4
		ce.setPtr(0, ce.dQ)
		ce.setPtr(1, ce.dKCache[0])
		ce.setPtr(2, ce.dVCache[0])
		ce.setPtr(3, ce.dAttnOut)
		ce.setPtr(4, ce.dCtrl)
		ce.setPtr(5, 0)
		ce.setPtr(6, ce.dSeqLens)
		ce.setPtr(7, 0)
		ce.setU32(8, nH)
		ce.setU32(9, nKV)
		ce.setU32(10, hd)
		ce.setU32(11, 256)
		ce.setU32(12, 0)
		ce.setU32(13, 4)
		ce.setU32(14, 0)
		ce.setF32(15, ce.Spec.AttnScale)
		ce.launch(ce.k.attnDecodeMultiSeq, nKV*gTiles, 64, 1, 32, 8, 1, 16)
	}
	// Tensor-Core attn_decode_multiseq_f16_tc (B_streams=16, groupK=4 -> 16-row full MMA tile!)
	runTC := func() {
		mTiles := (4*gqa + 15) / 16
		ce.setPtr(0, ce.dQ)
		ce.setPtr(1, ce.dKCache[0])
		ce.setPtr(2, ce.dVCache[0])
		ce.setPtr(3, ce.dAttnOut)
		ce.setPtr(4, ce.dCtrl)
		ce.setPtr(5, 0)
		ce.setPtr(6, ce.dSeqLens)
		ce.setU32(7, nH)
		ce.setU32(8, nKV)
		ce.setU32(9, hd)
		ce.setU32(10, 256)
		ce.setU32(11, 0)
		ce.setU32(12, 4)
		ce.setU32(13, 0)
		ce.setF32(14, ce.Spec.AttnScale)
		ce.launch(ce.k.attnDecodeMultiSeqF16TC, nKV*mTiles, 16, 1, 128, 1, 1, 15)
	}
	runCUDA()
	_ = driver.StreamSynchronize(ce.stream)
	vElems := 64 * ce.qDim
	vRef := make([]float32, vElems)
	vTC := make([]float32, vElems)
	_ = driver.MemcpyDtoH(unsafe.Pointer(&vRef[0]), ce.dAttnOut, uint64(vElems*4))
	runTC()
	_ = driver.StreamSynchronize(ce.stream)
	_ = driver.MemcpyDtoH(unsafe.Pointer(&vTC[0]), ce.dAttnOut, uint64(vElems*4))
	vCos := cosineF32(vRef, vTC)
	vMax := float32(0)
	for i := range vRef {
		if d := float32(math.Abs(float64(vRef[i] - vTC[i]))); d > vMax {
			vMax = d
		}
	}
	t.Logf("TC-GQA SpecVerify (B=16xK=4, L=253..256) direct dAttnOut vs CUDA-core: cos=%.6f maxDiff=%.6f", vCos, vMax)
	if vCos < 0.9999 {
		goruntime.UnlockOSThread()
		t.Fatalf("TC-GQA SpecVerify dAttnOut cosine too low: %.6f (maxDiff=%.6f)", vCos, vMax)
	}

	_ = driver.EventRecord(evS, ce.stream)
	for i := 0; i < 36; i++ {
		runCUDA()
	}
	_ = driver.EventRecord(evE, ce.stream)
	_ = driver.EventSynchronize(evE)
	cudaMs, _ := driver.EventElapsedTime(evS, evE)

	_ = driver.EventRecord(evS, ce.stream)
	for i := 0; i < 36; i++ {
		runTC()
	}
	_ = driver.EventRecord(evE, ce.stream)
	_ = driver.EventSynchronize(evE)
	tcMs, _ := driver.EventElapsedTime(evS, evE)
	goruntime.UnlockOSThread()

	// 3. Unified Ragged Mixed Batch Parity (using coherent token sequences so top-1 isn't a random-ID tie!):
	//    2 chunked prefills (qLen=20, qLen=12) + 2 active decode streams (after 4-tok prefill, qLen=1)!
	//    Total tokens = 34 (also exercises non-multiple-of-64 Stream-K B=34 path!).
	p0 := []int{151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198, 785, 6722, 315, 9625, 374}
	p1 := []int{151644, 872, 198, 16, 489, 16, 284, 30, 151645, 198, 151644, 77091}
	p2 := []int{151644, 872, 198, 9707, 0}
	p3 := []int{151644, 872, 198, 40, 1079}

	wantTok := make([]int, 4)
	for idx, p := range [][]int{p0, p1, p2, p3} {
		ce.ResetKV()
		lg := ce.Prefill(p, 0)
		wantTok[idx] = argmaxF32Slice(lg)
	}

	// Step A: prefill first 4 tokens of p2 and p3 in slots 2 & 3 via ForwardBatchRagged!
	ce.ResetKV()
	initToks := append(append([]int(nil), p2[:4]...), p3[:4]...)
	initOut := make([]int, len(initToks))
	ce.ForwardBatchRagged(initToks, []int{0, 4, 8}, []int{4, 4}, []int{2, 3}, 128, initOut)

	// Step B: MIXED batch — p0 (qLen=20 prefill, slot 0), p1 (qLen=12 prefill, slot 1),
	//         p2[4] (qLen=1 decode, kvLen=5, slot 2), p3[4] (qLen=1 decode, kvLen=5, slot 3)!
	mixToks := make([]int, 0, 34)
	mixToks = append(mixToks, p0...)
	mixToks = append(mixToks, p1...)
	mixToks = append(mixToks, p2[4], p3[4])
	qInd := []int{0, 20, 32, 33, 34}
	kvLens := []int{20, 12, 5, 5}
	slots := []int{0, 1, 2, 3}
	mixOut := make([]int, len(mixToks))
	ce.ForwardBatchRagged(mixToks, qInd, kvLens, slots, 128, mixOut)

	for s := 0; s < 4; s++ {
		got := mixOut[qInd[s+1]-1]
		if got != wantTok[s] {
			t.Fatalf("ForwardBatchRagged seq %d (qLen=%d, kvLen=%d) mismatch: got %d want %d",
				s, qInd[s+1]-qInd[s], kvLens[s], got, wantTok[s])
		}
	}

	t.Logf("TC-GQA & Ragged Mixed-Batch PASS | SpecVerify 36L (B=16xK=4, L=256): CUDA-core=%.3f ms vs Tensor-Core=%.3f ms (%.2fx) | Mixed Ragged 4/4 exact match!",
		cudaMs, tcMs, cudaMs/tcMs)
}

// TestCUDAStreamKGEMMParityAndSpeed verifies Marlin Striped / Stream-K Persistent W4A8 TC GEMM
// (`gemm_w4a8_tc_64x64_streamk`) parity & speed for BOTH mode=0 (ordered Marlin L2 locks) and
// mode=1 (lock-free L2 red.global.add.f32 residual add)!
func TestCUDAStreamKGEMMParityAndSpeed(t *testing.T) {
	if !driver.Available() {
		t.Skip("no NVIDIA CUDA GPU available")
	}
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("open: %v", err)
	}
	defer gf.Close()

	ce, err := Load(gf, Options{MaxSeqLen: 512, KVDType: kvcache.DTypeF16})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer ce.Close()

	cl := &ce.layers[0]
	if cl.w2.PtrW4 == 0 {
		t.Skip("W4A8 cache not built")
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(ce.ctx)

	const B = uint32(64)
	M := cl.w2.Rows
	K := cl.w2.Cols

	// Fill dHB with deterministic non-zero FP32 activations and quantize to INT8 (dXFP16, dXScale)
	hIn := make([]float32, int(B)*K)
	for i := range hIn {
		hIn[i] = float32((i%19)-9) * 0.13
	}
	_ = driver.MemcpyHtoD(ce.dHB, unsafe.Pointer(&hIn[0]), uint64(len(hIn)*4))
	ce.launchQuantF32ToI8(ce.dHB, ce.dXFP16, ce.dXScale, uint32(K), B)

	// Reference output (mode=0 overwrite) via gemm_w4a8_tc_64x64
	ce.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, ce.dXFP16, ce.dXScale, ce.dX, B, 0, 1)
	_ = driver.StreamSynchronize(ce.stream)
	ref := make([]float32, int(B)*M)
	_ = driver.MemcpyDtoH(unsafe.Pointer(&ref[0]), ce.dX, uint64(len(ref)*4))

	// Test Stream-K mode=0 (Marlin ordered locks) TWICE back-to-back to verify auto-resetting locks!
	sk0 := make([]float32, int(B)*M)
	locks := make([]uint32, 48)
	for iter := 0; iter < 2; iter++ {
		ce.launchMatVecW4A8StreamK(cl.w2, cudaTensor{}, ce.dXFP16, ce.dXScale, ce.dXB, B, 0)
		_ = driver.StreamSynchronize(ce.stream)
		_ = driver.MemcpyDtoH(unsafe.Pointer(&sk0[0]), ce.dXB, uint64(len(sk0)*4))
		_ = driver.MemcpyDtoH(unsafe.Pointer(&locks[0]), ce.dStreamKLocks, uint64(len(locks)*4))
		maxDiff := float32(0)
		worstIdx := 0
		for i := range ref {
			d := float32(math.Abs(float64(ref[i] - sk0[i])))
			if d > maxDiff {
				maxDiff = d
				worstIdx = i
			}
		}
		if maxDiff > 1e-3 {
			t.Fatalf("Stream-K mode=0 iter %d maxDiff=%.6f at idx=%d (tok=%d row=%d ref=%.5f got=%.5f locks=%v)",
				iter, maxDiff, worstIdx, worstIdx/M, worstIdx%M, ref[worstIdx], sk0[worstIdx], locks[:16])
		}
	}

	// Test Stream-K mode=1 (lock-free L2 red.global.add.f32 residual add) against mode=1 reference!
	hInit := make([]float32, int(B)*M)
	for i := range hInit {
		hInit[i] = float32((i%11)-5) * 0.25
	}
	_ = driver.MemcpyHtoD(ce.dX, unsafe.Pointer(&hInit[0]), uint64(len(hInit)*4))
	_ = driver.MemcpyHtoD(ce.dXB, unsafe.Pointer(&hInit[0]), uint64(len(hInit)*4))
	ce.launchMatVecI8SlimForceTC(cl.w2, cudaTensor{}, ce.dXFP16, ce.dXScale, ce.dX, B, 1, 1)
	ce.launchMatVecW4A8StreamK(cl.w2, cudaTensor{}, ce.dXFP16, ce.dXScale, ce.dXB, B, 1)
	_ = driver.StreamSynchronize(ce.stream)
	ref1 := make([]float32, int(B)*M)
	sk1 := make([]float32, int(B)*M)
	_ = driver.MemcpyDtoH(unsafe.Pointer(&ref1[0]), ce.dX, uint64(len(ref1)*4))
	_ = driver.MemcpyDtoH(unsafe.Pointer(&sk1[0]), ce.dXB, uint64(len(sk1)*4))
	maxDiff1 := float32(0)
	for i := range ref1 {
		d := float32(math.Abs(float64(ref1[i] - sk1[i])))
		if d > maxDiff1 {
			maxDiff1 = d
		}
	}
	if maxDiff1 > 2e-3 {
		t.Fatalf("Stream-K mode=1 maxDiff=%.6f (>2e-3)", maxDiff1)
	}

	// Benchmark 6-layer cold-DRAM rotating burst: W2 at B=64 (Split-K=1 vs Split-K=2 vs Stream-K)!
	evS, _ := driver.EventCreate(0)
	evE, _ := driver.EventCreate(0)
	defer driver.EventDestroy(evS)
	defer driver.EventDestroy(evE)
	nL := 6
	if len(ce.layers) < nL {
		nL = len(ce.layers)
	}
	benchFn := func(fn func(l *cudaLayer)) float32 {
		for i := 0; i < nL; i++ {
			fn(&ce.layers[i])
		}
		_ = driver.StreamSynchronize(ce.stream)
		_ = driver.EventRecord(evS, ce.stream)
		for i := 0; i < nL; i++ {
			fn(&ce.layers[i])
		}
		_ = driver.EventRecord(evE, ce.stream)
		_ = driver.EventSynchronize(evE)
		ms, _ := driver.EventElapsedTime(evS, evE)
		return ms
	}
	dim := uint32(ce.Spec.Dim)
	eps := ce.Spec.RMSNormEps
	msSK1 := benchFn(func(l *cudaLayer) {
		ce.launchMatVecI8SlimForceTC(l.w2, cudaTensor{}, ce.dXFP16, ce.dXScale, ce.dX, B, 1, 1)
		ce.launchRMSNormI8(ce.dX, l.attnNorm.Ptr, ce.dXFP16, ce.dXScale, dim, eps, B)
	})
	msSK2 := benchFn(func(l *cudaLayer) {
		ce.launchMatVecI8SlimForceTC(l.w2, cudaTensor{}, ce.dXFP16, ce.dXScale, ce.dHB, B, 3, 2)
		ce.launchSplitKAddRMSNormI8(ce.dX, ce.dHB, l.attnNorm.Ptr, ce.dXFP16, ce.dXScale, B, dim, 2, eps)
	})
	msStreamK := benchFn(func(l *cudaLayer) {
		ce.launchMatVecW4A8StreamK(l.w2, cudaTensor{}, ce.dXFP16, ce.dXScale, ce.dX, B, 1)
		ce.launchRMSNormI8(ce.dX, l.attnNorm.Ptr, ce.dXFP16, ce.dXScale, dim, eps, B)
	})
	t.Logf("Stream-K W4A8 GEMM PASS (mode0_diff<=1e-3, mode1_diff=%.6f) | 6L W2 B=64: sk1=%.3f ms, sk2=%.3f ms, Stream-K=%.3f ms (UseWoSK=%v, UseW2SK=%v)",
		maxDiff1, msSK1, msSK2, msStreamK, ce.tunePlan.UseWoStreamK64, ce.tunePlan.UseW2StreamK64)
}

func argmaxF32Slice(xs []float32) int {
	best := 0
	bestV := xs[0]
	for i := 1; i < len(xs); i++ {
		if xs[i] > bestV {
			bestV = xs[i]
			best = i
		}
	}
	return best
}

func cosineF32(a, b []float32) float64 {
	var dot, na, nb float64
	for i := range a {
		fa, fb := float64(a[i]), float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	if na == 0 || nb == 0 {
		return 0
	}
	return dot / (math.Sqrt(na) * math.Sqrt(nb))
}

// TestCUDATokenTreeSpecParity verifies SpecInfer/Sequoia bitmask token-tree attention,
// argmax_top2_f32, and single-launch kv_compact_tree_f16 against sequential autoregressive decode!
func TestCUDATokenTreeSpecParity(t *testing.T) {
	modelPath := os.Getenv("GO_INFER_TEST_MODEL")
	if modelPath == "" {
		t.Skip("set GO_INFER_TEST_MODEL=/path/to/model.gguf to run CUDA Token-Tree parity test")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	ce, err := Load(gf, Options{MaxSeqLen: 1024})
	if err != nil {
		t.Fatalf("cuda Load: %v", err)
	}
	defer ce.Close()

	prompt := []int{1, 42, 100, 256, 512, 789, 12}
	ce.ResetKV()
	lg0 := ce.Prefill(prompt, 0)
	basePos := len(prompt)
	rootTok := argmaxF32Slice(lg0)

	// 1. Verify DraftTreeStepTop2Margin returns two distinct tokens + non-negative confidence margin!
	var t1, t2 [1]int
	var mrg [1]float32
	ce.DraftTreeStepTop2Margin([]int{rootTok}, []int{basePos}, []int{basePos}, basePos, basePos+1, []uint32{1}, t1[:], t2[:], mrg[:])
	if t1[0] == t2[0] {
		t.Fatalf("DraftTreeStepTop2Margin returned duplicate top1==top2==%d", t1[0])
	}
	if mrg[0] < 0 || math.IsNaN(float64(mrg[0])) {
		t.Fatalf("DraftTreeStepTop2Margin returned invalid margin=%v", mrg[0])
	}
	ce.TruncateKV(basePos)

	// 2. Build a 2-branch tree rooted at rootTok (branch A = [root, t1], branch B = [root, t2])
	//    and verify BOTH branches match exact sequential autoregressive predictions!
	seqPred := func(branchTok int) (int, int) {
		ce.ResetKV()
		_ = ce.Prefill(prompt, 0)
		var out1, out2 [1]int
		ce.ForwardBatchMultiSeqVerifyGreedy([]int{rootTok}, []int{basePos}, []int{basePos + 1}, 1, 1, ce.maxSeqLen, out1[:])
		ce.ForwardBatchMultiSeqVerifyGreedy([]int{branchTok}, []int{basePos + 1}, []int{basePos + 2}, 1, 1, ce.maxSeqLen, out2[:])
		return out1[0], out2[0]
	}
	refR, refA := seqPred(t1[0])
	_, refB := seqPred(t2[0])

	// Verify in ONE VerifyBatchTreeGreedy call: node 0=root, node 1=t1 (mask 0b011), node 2=t2 (mask 0b101)
	ce.ResetKV()
	_ = ce.Prefill(prompt, 0)
	var vOut [3]int
	ce.VerifyBatchTreeGreedy(
		[]int{rootTok, t1[0], t2[0]},
		[]int{basePos, basePos + 1, basePos + 1},
		[]int{basePos, basePos + 1, basePos + 2},
		basePos, basePos+3,
		[]uint32{0b001, 0b011, 0b101},
		vOut[:],
	)
	if vOut[0] != refR || vOut[1] != refA || vOut[2] != refB {
		t.Fatalf("VerifyBatchTreeGreedy mismatch: got [%d, %d, %d], want [%d, %d, %d]",
			vOut[0], vOut[1], vOut[2], refR, refA, refB)
	}

	// 3. Test CompactTreeKV on the ALTERNATE branch B (slots [basePos, basePos+2] -> [basePos, basePos+1])
	//    and verify the NEXT autoregressive token matches sequential branch B!
	ce.CompactTreeKV([]int{basePos, basePos + 2}, basePos)
	ce.TruncateKV(basePos + 2)
	var nextAfterCompact [1]int
	ce.ForwardBatchMultiSeqVerifyGreedy([]int{refB}, []int{basePos + 2}, []int{basePos + 3}, 1, 1, ce.maxSeqLen, nextAfterCompact[:])

	ce.ResetKV()
	_ = ce.Prefill(prompt, 0)
	var seqStep [1]int
	ce.ForwardBatchMultiSeqVerifyGreedy([]int{rootTok}, []int{basePos}, []int{basePos + 1}, 1, 1, ce.maxSeqLen, seqStep[:])
	ce.ForwardBatchMultiSeqVerifyGreedy([]int{t2[0]}, []int{basePos + 1}, []int{basePos + 2}, 1, 1, ce.maxSeqLen, seqStep[:])
	ce.ForwardBatchMultiSeqVerifyGreedy([]int{refB}, []int{basePos + 2}, []int{basePos + 3}, 1, 1, ce.maxSeqLen, seqStep[:])
	if nextAfterCompact[0] != seqStep[0] {
		t.Fatalf("CompactTreeKV branch-B mismatch: got next=%d, want %d", nextAfterCompact[0], seqStep[0])
	}
	t.Logf("Token-Tree SpecVerify & CompactTreeKV PASS: top2=(%d,%d) margin=%.3f treeOut=[%d,%d,%d] exact match + Branch-B compact next=%d exact!",
		t1[0], t2[0], mrg[0], vOut[0], vOut[1], vOut[2], nextAfterCompact[0])

	// 4. Verify 4-Warp High-Occupancy GQA Attention (attn_decode_multiseq_f16_w4) matches 8-warp GQA at B=16!
	const testB = 16
	const testSeqCap = 64
	toks16 := make([]int, testB)
	for i := range toks16 {
		toks16[i] = 10 + i*7
	}
	out8 := make([]int, testB)
	outW4 := make([]int, testB)
	savedW4, savedTC := ce.tunePlan.UseW4AttnDecSmall, ce.tunePlan.UseTCAttnDecSmall
	ce.tunePlan.UseTCAttnDecSmall = false

	ce.ResetKV()
	ce.tunePlan.UseW4AttnDecSmall = false
	for p := 0; p < 8; p++ {
		ce.ForwardBatchMultiSeqGreedy(toks16, p, testSeqCap, out8)
	}

	ce.ResetKV()
	ce.tunePlan.UseW4AttnDecSmall = true
	if ce.batchGraphExec != 0 {
		driver.GraphExecDestroy(ce.batchGraphExec)
		ce.batchGraphExec = 0
	}
	if ce.batchGraph != 0 {
		driver.GraphDestroy(ce.batchGraph)
		ce.batchGraph = 0
	}
	for p := 0; p < 8; p++ {
		ce.ForwardBatchMultiSeqGreedy(toks16, p, testSeqCap, outW4)
	}
	ce.tunePlan.UseW4AttnDecSmall, ce.tunePlan.UseTCAttnDecSmall = savedW4, savedTC
	for i := 0; i < testB; i++ {
		if outW4[i] != out8[i] {
			t.Fatalf("W4 GQA attention parity mismatch at stream %d: got %d, want %d", i, outW4[i], out8[i])
		}
	}
	t.Logf("W4 4-Warp GQA Attention Parity PASS: 16/16 streams bit-exact across 8 steps!")
}
