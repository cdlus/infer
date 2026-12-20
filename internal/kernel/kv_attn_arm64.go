//go:build arm64

package kernel

import "unsafe"

//go:noescape
func scoresQ8KVSDOTAsm(qQ8, kBase *byte, kStride uintptr, nBlocks, count int, dst *float32, scale float32)

//go:noescape
func weightedSumQ8KVAsm(probs *float32, vBase *byte, vStride uintptr, nBlocks, count int, out *float32)

//go:noescape
func scoresF16FHMAsm(qF16, kBase *uint16, kStrideBytes uintptr, headDim, count int, dst *float32, scale float32)

//go:noescape
func weightedSumF16Asm(probs *float32, vBase *uint16, vStrideBytes uintptr, headDim, count int, out *float32)

//go:noescape
func scoresTurbo4Asm(qRot *float32, kBase *byte, kStride uintptr, lutF16 *uint16, nBlk, count int, dst *float32, scale float32)

//go:noescape
func weightedSumTurbo4Asm(probs *float32, vBase *byte, vStride uintptr, lutF16 *uint16, nBlk, count int, outRot *float32)

//go:noescape
func scoresQ8KV_4QSDOTAsm(args *Attn4QArgs)

//go:noescape
func scoresTurbo4_4QAsm(args *Attn4QArgs, lutF16 *uint16)

//go:noescape
func weightedSumTurbo4_4QAsm(args *Attn4QArgs, lutF16 *uint16)

//go:noescape
func updateMinMaxF32Asm(dstMin, dstMax, src *float32, n int)

//go:noescape
func questPageScoresF32Asm(q, kMinBase, kMaxBase *float32, pageStrideBytes uintptr, headDim, nPages int, scale float32, dst *float32)

func updateMinMaxF32Fast(dstMin, dstMax, src []float32) bool {
	n := len(src)
	if !ActiveFeatures.HasNEON || n < 4 || n%4 != 0 {
		return false
	}
	updateMinMaxF32Asm(&dstMin[0], &dstMax[0], &src[0], n)
	return true
}

func questPageScoresF32Fast(q []float32, kMinBase, kMaxBase []float32, pageStrideElems, headDim, nPages int, scale float32, dst []float32) bool {
	if !ActiveFeatures.HasNEON || nPages <= 0 || headDim < 4 || headDim%4 != 0 {
		return false
	}
	questPageScoresF32Asm(&q[0], &kMinBase[0], &kMaxBase[0], uintptr(pageStrideElems*4), headDim, nPages, scale, &dst[0])
	return true
}

func scoresQ8KVPreQuantFast(qQ8 []byte, kBase []byte, kStride, headDim, count int, scale float32, dst []float32) bool {
	if !ActiveFeatures.HasARM64DP || headDim <= 0 || headDim%32 != 0 || count <= 0 {
		return false
	}
	scoresQ8KVSDOTAsm(&qQ8[0], &kBase[0], uintptr(kStride), headDim/32, count, &dst[0], scale)
	return true
}

func scoresF16KVPreConvFast(qF16 []uint16, kBase []uint16, kStrideElems, headDim, count int, scale float32, dst []float32) bool {
	if !ActiveFeatures.HasARM64FHM || headDim <= 0 || headDim%8 != 0 || count <= 0 {
		return false
	}
	scoresF16FHMAsm(&qF16[0], &kBase[0], uintptr(kStrideElems*2), headDim, count, &dst[0], scale)
	return true
}

func scoresQ8KV_4QSDOTFast(q0, q1, q2, q3 []float32, kBase *byte, kStrideBytes uintptr, dst0, dst1, dst2, dst3 []float32, scale float32, headDim, count int) bool {
	if !ActiveFeatures.HasARM64DP || count < 64 || headDim <= 0 || headDim%32 != 0 || headDim > 256 {
		return false
	}
	nBlocks := headDim / 32
	nb := nBlocks * 36
	var b0, b1, b2, b3 [8 * 36]byte // stack-allocated, strictly 0 heap allocs!
	QuantizeQ8KVRow(q0[:headDim], b0[:nb])
	QuantizeQ8KVRow(q1[:headDim], b1[:nb])
	QuantizeQ8KVRow(q2[:headDim], b2[:nb])
	QuantizeQ8KVRow(q3[:headDim], b3[:nb])
	args := Attn4QArgs{
		Q0: (*float32)(unsafe.Pointer(&b0[0])),
		Q1: (*float32)(unsafe.Pointer(&b1[0])),
		Q2: (*float32)(unsafe.Pointer(&b2[0])),
		Q3: (*float32)(unsafe.Pointer(&b3[0])),
		KVBase:   kBase,
		KVStride: kStrideBytes,
		S0:       &dst0[0], S1: &dst1[0], S2: &dst2[0], S3: &dst3[0],
		HeadDim: headDim, Count: count, Scale: scale,
	}
	scoresQ8KV_4QSDOTAsm(&args)
	return true
}

func scoresTurbo4_4QFast(q0, q1, q2, q3 []float32, kBase *byte, kStrideBytes uintptr, dst0, dst1, dst2, dst3 []float32, scale float32, headDim, count int) bool {
	if !ActiveFeatures.HasNEON || count <= 0 || headDim <= 0 || headDim%32 != 0 {
		return false
	}
	args := Attn4QArgs{
		Q0: &q0[0], Q1: &q1[0], Q2: &q2[0], Q3: &q3[0],
		KVBase:   kBase,
		KVStride: kStrideBytes,
		S0:       &dst0[0], S1: &dst1[0], S2: &dst2[0], S3: &dst3[0],
		HeadDim: headDim, Count: count, Scale: scale,
	}
	scoresTurbo4_4QAsm(&args, &turbo4CentroidsF16[0])
	return true
}

func weightedSumTurbo4_4QFast(vBase *byte, vStrideBytes uintptr, p0, p1, p2, p3, out0, out1, out2, out3 []float32, headDim, count int) bool {
	if !ActiveFeatures.HasNEON || count <= 0 || headDim <= 0 || headDim%32 != 0 {
		return false
	}
	args := Attn4QArgs{
		Q0: &out0[0], Q1: &out1[0], Q2: &out2[0], Q3: &out3[0],
		KVBase:   vBase,
		KVStride: vStrideBytes,
		S0:       &p0[0], S1: &p1[0], S2: &p2[0], S3: &p3[0],
		HeadDim: headDim, Count: count,
	}
	weightedSumTurbo4_4QAsm(&args, &turbo4CentroidsF16[0])
	return true
}

func scoresQ8KVFast(qHead []float32, kBase []byte, kStride, headDim, count int, scale float32, dst []float32) bool {
	// Quantizing Q to Q8_0 only pays off when amortized over >=64 KV positions;
	// matching ScoresQ8KV_4Q's threshold keeps short contexts (<64) 100% bit-exact between 1Q and 4Q.
	if !ActiveFeatures.HasARM64DP || headDim <= 0 || headDim%32 != 0 || headDim > 256 || count < 64 {
		return false
	}
	nBlocks := headDim / 32
	var qQ8Buf [8 * 36]byte // up to headDim=256, strictly stack-allocated (0 heap allocs!)
	qQ8 := qQ8Buf[:nBlocks*36]
	QuantizeQ8KVRow(qHead[:headDim], qQ8)
	scoresQ8KVSDOTAsm(&qQ8[0], &kBase[0], uintptr(kStride), nBlocks, count, &dst[0], scale)
	return true
}

func weightedSumQ8KVFast(probs []float32, vBase []byte, vStride, headDim, count int, outHead []float32) bool {
	if !ActiveFeatures.HasNEON || headDim <= 0 || headDim%32 != 0 || count <= 0 {
		return false
	}
	weightedSumQ8KVAsm(&probs[0], &vBase[0], uintptr(vStride), headDim/32, count, &outHead[0])
	return true
}

func scoresF16KVFast(qHead []float32, kBase []uint16, kStrideElems, headDim, count int, scale float32, dst []float32) bool {
	// Converting Q to FP16 only pays off when amortized over >=32 KV positions;
	// for tiny contexts (<32) exact FP32 Q x F16 K avoids Q-conversion overhead and matches 4Q prefill.
	if !ActiveFeatures.HasARM64FHM || headDim <= 0 || headDim%8 != 0 || headDim > 256 || count < 32 {
		return false
	}
	var qF16Buf [256]uint16 // strictly stack-allocated (0 heap allocs!)
	qF16 := qF16Buf[:headDim]
	F32ToF16Slice(qHead[:headDim], qF16)
	scoresF16FHMAsm(&qF16[0], &kBase[0], uintptr(kStrideElems*2), headDim, count, &dst[0], scale)
	return true
}

func weightedSumF16KVFast(probs []float32, vBase []uint16, vStrideElems, headDim, count int, outHead []float32) bool {
	if !ActiveFeatures.HasNEON || headDim <= 0 || headDim%8 != 0 || count <= 0 {
		return false
	}
	weightedSumF16Asm(&probs[0], &vBase[0], uintptr(vStrideElems*2), headDim, count, &outHead[0])
	return true
}

func scoresTurbo4KVFast(qRot []float32, kBase []byte, kStride, headDim, count int, scale float32, dst []float32) bool {
	if !ActiveFeatures.HasNEON || headDim <= 0 || headDim%32 != 0 || count <= 0 {
		return false
	}
	scoresTurbo4Asm(&qRot[0], &kBase[0], uintptr(kStride), &turbo4CentroidsF16[0], headDim/32, count, &dst[0], scale)
	return true
}

func weightedSumTurbo4KVFast(probs []float32, vBase []byte, vStride, headDim, count int, outRot []float32) bool {
	if !ActiveFeatures.HasNEON || headDim <= 0 || headDim%32 != 0 || count <= 0 {
		return false
	}
	weightedSumTurbo4Asm(&probs[0], &vBase[0], uintptr(vStride), &turbo4CentroidsF16[0], headDim/32, count, &outRot[0])
	return true
}
