package kernel

// ScoresQ8KV computes dst[i] = dot(qHead, K[i]) * scale for count strided Q8_0 KV vectors (0 allocs).
// On ARM64 with FEAT_DotProd, quantizes qHead once on stack and runs a single register-pinned SDOT sweep.
func ScoresQ8KV(qHead []float32, kBase []byte, kStride, headDim, count int, scale float32, dst []float32) {
	if count <= 0 {
		return
	}
	if scoresQ8KVFast(qHead, kBase, kStride, headDim, count, scale, dst) {
		return
	}
	headBytes := (headDim / 32) * 36
	off := 0
	for i := 0; i < count; i++ {
		dst[i] = DotF32Q8KV(qHead, kBase[off:off+headBytes]) * scale
		off += kStride
	}
}

// WeightedSumQ8KV accumulates outHead += sum_i probs[i] * dequant(V[i]) over count strided Q8_0 KV vectors (0 allocs).
func WeightedSumQ8KV(probs []float32, vBase []byte, vStride, headDim, count int, outHead []float32) {
	if count <= 0 {
		return
	}
	if weightedSumQ8KVFast(probs, vBase, vStride, headDim, count, outHead) {
		return
	}
	headBytes := (headDim / 32) * 36
	off := 0
	for i := 0; i < count; i++ {
		if a := probs[i]; a != 0 {
			AxpyQ8KV(outHead, vBase[off:off+headBytes], a)
		}
		off += vStride
	}
}

// ScoresF16KV computes dst[i] = dot(qHead, K[i]) * scale for count strided F16 KV vectors (0 allocs).
// On ARM64 with FEAT_FHM, converts qHead to FP16 once and runs hardware FMLAL/FMLAL2 into FP32.
func ScoresF16KV(qHead []float32, kBase []uint16, kStrideElems, headDim, count int, scale float32, dst []float32) {
	if count <= 0 {
		return
	}
	if scoresF16KVFast(qHead, kBase, kStrideElems, headDim, count, scale, dst) {
		return
	}
	off := 0
	for i := 0; i < count; i++ {
		dst[i] = DotF16F32(qHead, kBase[off:off+headDim]) * scale
		off += kStrideElems
	}
}

// WeightedSumF16KV accumulates outHead += sum_i probs[i] * float32(V[i]) over count strided F16 KV vectors (0 allocs).
func WeightedSumF16KV(probs []float32, vBase []uint16, vStrideElems, headDim, count int, outHead []float32) {
	if count <= 0 {
		return
	}
	if weightedSumF16KVFast(probs, vBase, vStrideElems, headDim, count, outHead) {
		return
	}
	off := 0
	for i := 0; i < count; i++ {
		if a := probs[i]; a != 0 {
			AxpyF16(outHead, vBase[off:off+headDim], a)
		}
		off += vStrideElems
	}
}

// ScoresTurbo4KV computes dst[i] = dot(qRot, dequant(K[i])) * scale over count strided TurboQuant-4 KV vectors (0 allocs).
// On ARM64 with FEAT_FHM, hoists the FP16 Lloyd-Max LUT once and executes TBL2 + FMLAL/FMLAL2 directly into FP32.
func ScoresTurbo4KV(qRot []float32, kBase []byte, kStride, headDim, count int, scale float32, dst []float32) {
	if count <= 0 {
		return
	}
	if scoresTurbo4KVFast(qRot, kBase, kStride, headDim, count, scale, dst) {
		return
	}
	headBytes := (headDim / 32) * Turbo4BlockBytes
	off := 0
	for i := 0; i < count; i++ {
		dst[i] = DotF32Turbo4Rotated(qRot, kBase[off:off+headBytes]) * scale
		off += kStride
	}
}

// WeightedSumTurbo4KV accumulates outRot += sum_i probs[i] * dequant(V[i]) directly in rotated space (0 allocs).
func WeightedSumTurbo4KV(probs []float32, vBase []byte, vStride, headDim, count int, outRot []float32) {
	if count <= 0 {
		return
	}
	if weightedSumTurbo4KVFast(probs, vBase, vStride, headDim, count, outRot) {
		return
	}
	headBytes := (headDim / 32) * Turbo4BlockBytes
	off := 0
	for i := 0; i < count; i++ {
		if a := probs[i]; a != 0 {
			AxpyTurbo4Rotated(outRot, vBase[off:off+headBytes], a)
		}
		off += vStride
	}
}

// ScoresTurbo4_4Q computes scaled dot products for 4 rotated query heads against count TurboQuant-4 keys
// in a single NEON pass (unpacking each 20B K block via TBL2 ONCE across all 4 queries, 0 allocs!).
func ScoresTurbo4_4Q(q0, q1, q2, q3 []float32, kBase []byte, kStride, headDim, count int, scale float32, dst0, dst1, dst2, dst3 []float32) {
	if count <= 0 {
		return
	}
	if scoresTurbo4_4QFast(q0, q1, q2, q3, &kBase[0], uintptr(kStride), dst0, dst1, dst2, dst3, scale, headDim, count) {
		return
	}
	ScoresTurbo4KV(q0, kBase, kStride, headDim, count, scale, dst0)
	ScoresTurbo4KV(q1, kBase, kStride, headDim, count, scale, dst1)
	ScoresTurbo4KV(q2, kBase, kStride, headDim, count, scale, dst2)
	ScoresTurbo4KV(q3, kBase, kStride, headDim, count, scale, dst3)
}

// UpdateMinMaxF32 updates dstMin[i] = min(dstMin[i], src[i]) and dstMax[i] = max(dstMax[i], src[i])
// in-place (0 allocs, 16-wide NEON on ARM64).
func UpdateMinMaxF32(dstMin, dstMax, src []float32) {
	if updateMinMaxF32Fast(dstMin, dstMax, src) {
		return
	}
	for i, v := range src {
		if v < dstMin[i] {
			dstMin[i] = v
		}
		if v > dstMax[i] {
			dstMax[i] = v
		}
	}
}

// QuestPageScoresF32 computes exact Quest (ICML 2024) page upper-bound scores
// dst[p] = scale * sum_i max(q[i]*kMin[p,i], q[i]*kMax[p,i]) over nPages strided pages (0 allocs).
func QuestPageScoresF32(q, kMinBase, kMaxBase []float32, pageStrideElems, headDim, nPages int, scale float32, dst []float32) {
	if nPages <= 0 || headDim <= 0 {
		return
	}
	if questPageScoresF32Fast(q, kMinBase, kMaxBase, pageStrideElems, headDim, nPages, scale, dst) {
		return
	}
	off := 0
	for p := 0; p < nPages; p++ {
		kMin := kMinBase[off : off+headDim]
		kMax := kMaxBase[off : off+headDim]
		var sum float32
		for i := 0; i < headDim; i++ {
			a := q[i] * kMin[i]
			b := q[i] * kMax[i]
			if b > a {
				a = b
			}
			sum += a
		}
		dst[p] = sum * scale
		off += pageStrideElems
	}
}

// ScoresQ8KVPreQuant evaluates Q8_0 KV keys using an already-quantized Q vector (hoisted once across sparse pages, 0 allocs).
func ScoresQ8KVPreQuant(qHead []float32, qQ8 []byte, kBase []byte, kStride, headDim, count int, scale float32, dst []float32) {
	if count <= 0 {
		return
	}
	if len(qQ8) > 0 && scoresQ8KVPreQuantFast(qQ8, kBase, kStride, headDim, count, scale, dst) {
		return
	}
	headBytes := (headDim / 32) * 36
	off := 0
	for i := 0; i < count; i++ {
		dst[i] = DotF32Q8KV(qHead, kBase[off:off+headBytes]) * scale
		off += kStride
	}
}

// ScoresF16KVPreConv evaluates F16 KV keys using an already-FP16-converted Q vector (hoisted once across sparse pages, 0 allocs).
func ScoresF16KVPreConv(qHead []float32, qF16 []uint16, kBase []uint16, kStrideElems, headDim, count int, scale float32, dst []float32) {
	if count <= 0 {
		return
	}
	if len(qF16) > 0 && scoresF16KVPreConvFast(qF16, kBase, kStrideElems, headDim, count, scale, dst) {
		return
	}
	off := 0
	for i := 0; i < count; i++ {
		dst[i] = DotF16F32(qHead, kBase[off:off+headDim]) * scale
		off += kStrideElems
	}
}

// WeightedSumTurbo4_4Q accumulates weighted TurboQuant-4 V vectors into 4 rotated output heads in one NEON pass
// (unpacking each active 20B V block ONCE and skipping positions with max(p0..p3) < 1e-7, 0 allocs!).
func WeightedSumTurbo4_4Q(vBase []byte, vStride, headDim, count int, p0, p1, p2, p3, out0, out1, out2, out3 []float32) {
	if count <= 0 {
		return
	}
	if weightedSumTurbo4_4QFast(&vBase[0], uintptr(vStride), p0, p1, p2, p3, out0, out1, out2, out3, headDim, count) {
		return
	}
	WeightedSumTurbo4KV(p0, vBase, vStride, headDim, count, out0)
	WeightedSumTurbo4KV(p1, vBase, vStride, headDim, count, out1)
	WeightedSumTurbo4KV(p2, vBase, vStride, headDim, count, out2)
	WeightedSumTurbo4KV(p3, vBase, vStride, headDim, count, out3)
}
