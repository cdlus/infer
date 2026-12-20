package kernel

import (
	"encoding/binary"
	"math"
	"unsafe"
)

// DotF32 computes the dot product of a[0:n] and b[0:n] using the fastest available SIMD/ASM path.
// Performs 0 heap allocations.
func DotF32(a, b []float32) float32 {
	n := len(a)
	if n == 0 {
		return 0
	}
	if ActiveFeatures.HasNEON || ActiveFeatures.HasAVX2 {
		return dotF32Fast(&a[0], &b[0], n)
	}
	return DotF32Scalar(a, b)
}

// DotF32Scalar is the pure-Go 4-way unrolled scalar dot product.
func DotF32Scalar(a, b []float32) float32 {
	n := len(a)
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	sum := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

// SumSqF32 computes sum_i x[i]*x[i] using the fastest available SIMD/ASM path.
func SumSqF32(x []float32) float32 {
	n := len(x)
	if n == 0 {
		return 0
	}
	if ActiveFeatures.HasNEON || ActiveFeatures.HasAVX2 {
		return sumSqF32Fast(&x[0], n)
	}
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += x[i] * x[i]
		s1 += x[i+1] * x[i+1]
		s2 += x[i+2] * x[i+2]
		s3 += x[i+3] * x[i+3]
	}
	sum := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		sum += x[i] * x[i]
	}
	return sum
}

// AxpyF32 computes y[i] += a * x[i] in-place.
func AxpyF32(y, x []float32, a float32) {
	n := len(y)
	if n == 0 {
		return
	}
	if ActiveFeatures.HasNEON || ActiveFeatures.HasAVX2 {
		axpyF32Fast(&y[0], &x[0], a, n)
		return
	}
	for i := 0; i < n; i++ {
		y[i] += a * x[i]
	}
}

// AddF32 computes dst[i] = a[i] + b[i].
func AddF32(dst, a, b []float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	if ActiveFeatures.HasNEON || ActiveFeatures.HasAVX2 {
		addF32Fast(&dst[0], &a[0], &b[0], n)
		return
	}
	for i := 0; i < n; i++ {
		dst[i] = a[i] + b[i]
	}
}

// AddInPlaceF32 computes dst[i] += src[i].
func AddInPlaceF32(dst, src []float32) {
	AddF32(dst, dst, src)
}

// ArgMaxF32 returns the lowest index of the maximum float32 element in x (0 allocs).
func ArgMaxF32(x []float32) int {
	n := len(x)
	if n == 0 {
		return 0
	}
	if idx, ok := argMaxF32Fast(x); ok {
		return idx
	}
	bestID := 0
	bestVal := x[0]
	for i := 1; i < n; i++ {
		if x[i] > bestVal {
			bestVal = x[i]
			bestID = i
		}
	}
	return bestID
}

// ScaleF32 computes dst[i] = x[i] * s.
func ScaleF32(dst, x []float32, s float32) {
	n := len(dst)
	if n == 0 {
		return
	}
	for i := 0; i < n; i++ {
		dst[i] = x[i] * s
	}
}

// RMSNormF32 computes dst[i] = x[i] * rsqrt(mean(x^2) + eps) * weight[i].
// Uses SIMD sum-of-squares + SIMD scale-multiply. 0 heap allocations.
func RMSNormF32(dst, x, weight []float32, eps float32) {
	n := len(x)
	if n == 0 {
		return
	}
	ss := SumSqF32(x)
	inv := float32(1.0 / math.Sqrt(float64(ss)/float64(n)+float64(eps)))
	if ActiveFeatures.HasNEON || ActiveFeatures.HasAVX2 {
		mulScaleF32Fast(&dst[0], &x[0], &weight[0], inv, n)
		return
	}
	for i := 0; i < n; i++ {
		dst[i] = x[i] * inv * weight[i]
	}
}

// SoftmaxF32 computes numerically stable softmax in-place over x[0:n].
// 0 heap allocations.
func SoftmaxF32(x []float32) {
	n := len(x)
	if n == 0 {
		return
	}
	if n >= 4 && ActiveFeatures.HasNEON {
		softmaxF32Asm(&x[0], n)
		return
	}
	maxVal := x[0]
	for i := 1; i < n; i++ {
		if x[i] > maxVal {
			maxVal = x[i]
		}
	}
	var sum float32
	for i := 0; i < n; i++ {
		e := FastExpF32(x[i] - maxVal)
		x[i] = e
		sum += e
	}
	inv := 1.0 / sum
	for i := 0; i < n; i++ {
		x[i] *= inv
	}
}

// FastExpF32 computes exp(x) accurate to ~1e-6 over [-87, 88] with zero allocations.
// Uses Cody-Waite range reduction + degree-5 minimax polynomial.
//
//go:inline
func FastExpF32(x float32) float32 {
	if x < -87.33654 {
		return 0
	}
	if x > 88.37626 {
		return math.MaxFloat32
	}
	const (
		invLn2 = 1.4426950408889634
		ln2Hi  = 0.693145751953125
		ln2Lo  = 1.428606765330187e-6
	)
	kf := float32(math.Floor(float64(x*invLn2 + 0.5)))
	k := int32(kf)
	r := (x - kf*ln2Hi) - kf*ln2Lo

	// Degree-5 Taylor/minimax polynomial on [-ln2/2, ln2/2]
	p := float32(1.0/120.0)*r + float32(1.0/24.0)
	p = p*r + float32(1.0/6.0)
	p = p*r + 0.5
	p = p*r + 1.0
	p = p*r + 1.0

	pow2 := math.Float32frombits(uint32(k+127) << 23)
	return p * pow2
}

// SiLUF32 computes dst[i] = x[i] / (1 + exp(-x[i])).
func SiLUF32(dst, x []float32) {
	for i := range x {
		v := x[i]
		dst[i] = v / (1.0 + FastExpF32(-v))
	}
}

// SwiGLUF32 computes dst[i] = silu(gate[i]) * up[i] in a single fused pass.
func SwiGLUF32(dst, gate, up []float32) {
	if swigluF32Fast(dst, gate, up) {
		return
	}
	for i := range gate {
		g := gate[i]
		dst[i] = (g / (1.0 + FastExpF32(-g))) * up[i]
	}
}

// FastTanhF32 computes tanh(x) with zero allocations.
//
//go:inline
func FastTanhF32(x float32) float32 {
	if x > 10.0 {
		return 1.0
	}
	if x < -10.0 {
		return -1.0
	}
	e := FastExpF32(-2.0 * x)
	return (1.0 - e) / (1.0 + e)
}

// GeLUTanhF32 computes Gemma's tanh-approximated GeLU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))).
//
//go:inline
func GeLUTanhF32(x float32) float32 {
	const sqrt2OverPi = 0.7978845608028654
	inner := sqrt2OverPi * (x + 0.044715*x*x*x)
	return 0.5 * x * (1.0 + FastTanhF32(inner))
}

// GeLUGLUF32 computes dst[i] = gelu_tanh(gate[i]) * up[i] in a single zero-alloc pass (Gemma 1/2/3).
func GeLUGLUF32(dst, gate, up []float32) {
	if geluGLUF32Fast(dst, gate, up) {
		return
	}
	for i := range gate {
		dst[i] = GeLUTanhF32(gate[i]) * up[i]
	}
}

// SigmoidF32 computes 1 / (1 + exp(-x)) with zero allocations.
//
//go:inline
func SigmoidF32(x float32) float32 {
	return 1.0 / (1.0 + FastExpF32(-x))
}

// SoftCapF32 applies Gemma-2 soft-capping in-place: x[i] = cap * tanh(x[i] / cap). Zero allocations.
func SoftCapF32(x []float32, cap float32) {
	if cap <= 0 {
		return
	}
	invCap := 1.0 / cap
	for i := range x {
		x[i] = cap * FastTanhF32(x[i]*invCap)
	}
}

// RMSNormHeadsF32 applies per-head RMSNorm in-place across nHeads vectors of length headDim (Qwen3 / Gemma 3 QK-Norm).
// Zero allocations.
func RMSNormHeadsF32(vec []float32, nHeads, headDim int, weight []float32, eps float32) {
	for h := 0; h < nHeads; h++ {
		hv := vec[h*headDim : (h+1)*headDim]
		RMSNormF32(hv, hv, weight, eps)
	}
}

// ShortConvStepF32 executes one causal token step of Liquid AI's gated ShortConv block (LFM2 / LFM3):
//   bcx[0:dim] = B, bcx[dim:2*dim] = C, bcx[2*dim:3*dim] = x
//   bx = B * x; y[c] = sum_{k=0..lCache-2} state[k*dim+c]*weight[c*lCache+k] + bx[c]*weight[c*lCache+lCache-1]
//   shifts FIFO conv state in-place, and writes out[c] = C[c] * y[c]. Strictly 0 allocations!
func ShortConvStepF32(out, bcx, state, weight []float32, dim, lCache int) {
	dConv := lCache - 1
	bSlice := bcx[0:dim]
	cSlice := bcx[dim : 2*dim]
	xSlice := bcx[2*dim : 3*dim]
	for c := 0; c < dim; c++ {
		bx := bSlice[c] * xSlice[c]
		wBase := c * lCache
		var acc float32
		for k := 0; k < dConv; k++ {
			acc += state[k*dim+c] * weight[wBase+k]
		}
		acc += bx * weight[wBase+dConv]
		for k := 0; k < dConv-1; k++ {
			state[k*dim+c] = state[(k+1)*dim+c]
		}
		if dConv > 0 {
			state[(dConv-1)*dim+c] = bx
		}
		out[c] = cSlice[c] * acc
	}
}

// ApplyHeadGateF32 applies LFM3's learned per-head sigmoid attention output gate in-place:
//   xb2[h*headDim + d] *= sigmoid(gateLogits[h]). Strictly 0 allocations!
func ApplyHeadGateF32(xb2, gateLogits []float32, nHeads, headDim int) {
	for h := 0; h < nHeads; h++ {
		g := SigmoidF32(gateLogits[h])
		hv := xb2[h*headDim : (h+1)*headDim]
		for d := 0; d < headDim; d++ {
			hv[d] *= g
		}
	}
}

// MoETopKRoute computes softmax over router logits (in-place), selects top-K experts (descending),
// optionally renormalizes their weights to sum to 1, and scales by `scale`. Strictly 0 allocations!
func MoETopKRoute(logits []float32, topK int, renorm bool, scale float32, outIdx []int, outWeight []float32) {
	n := len(logits)
	if topK > n {
		topK = n
	}
	// Softmax over router logits
	SoftmaxF32(logits)

	// Zero-alloc O(E * K) top-K selection (E is typically 8..128, K is 2..8)
	var sumW float32
	for k := 0; k < topK; k++ {
		bestIdx := -1
		bestVal := float32(-1.0)
		for e := 0; e < n; e++ {
			v := logits[e]
			if v > bestVal {
				// Skip already selected experts
				used := false
				for p := 0; p < k; p++ {
					if outIdx[p] == e {
						used = true
						break
					}
				}
				if !used {
					bestVal = v
					bestIdx = e
				}
			}
		}
		if bestIdx < 0 {
			bestIdx = 0
			bestVal = 0
		}
		outIdx[k] = bestIdx
		outWeight[k] = bestVal
		sumW += bestVal
	}
	if renorm && sumW > 0 {
		inv := scale / sumW
		for k := 0; k < topK; k++ {
			outWeight[k] *= inv
		}
	} else if scale != 1.0 {
		for k := 0; k < topK; k++ {
			outWeight[k] *= scale
		}
	}
}

// RoPEF32 applies Rotary Positional Embedding in-place to a slice of `nHeads` heads,
// each of dimension `headDim` (Llama / NeoX split-half or interleaved).
// `cosTable` and `sinTable` hold precomputed cos/sin for `pos`, length `rotDim/2`.
// Zero allocations, zero trig calls at runtime!
func RoPEF32(vec []float32, nHeads, headDim, rotDim int, cosRow, sinRow []float32, neoXStyle bool) {
	if ropeF32Fast(vec, nHeads, headDim, rotDim, cosRow, sinRow, neoXStyle) {
		return
	}
	half := rotDim / 2
	if neoXStyle {
		// Llama / SmolLM2 / Qwen2 NeoX style: pairs (i, i + half)
		for h := 0; h < nHeads; h++ {
			hv := vec[h*headDim : h*headDim+rotDim]
			for i := 0; i < half; i++ {
				x0 := hv[i]
				x1 := hv[i+half]
				c := cosRow[i]
				s := sinRow[i]
				hv[i] = x0*c - x1*s
				hv[i+half] = x0*s + x1*c
			}
		}
	} else {
		// Interleaved pairs (2i, 2i+1)
		for h := 0; h < nHeads; h++ {
			hv := vec[h*headDim : h*headDim+rotDim]
			for i := 0; i < half; i++ {
				x0 := hv[2*i]
				x1 := hv[2*i+1]
				c := cosRow[i]
				s := sinRow[i]
				hv[2*i] = x0*c - x1*s
				hv[2*i+1] = x0*s + x1*c
			}
		}
	}
}

// GemmTileF32_4x4 computes C[0:4, 0:4] += A[0:4, 0:K] * B[0:4, 0:K]^T using a register-blocked 4x4 micro-kernel.
// Row strides are in float32 elements. Used for fast batched prompt prefill.
func GemmTileF32_4x4(a []float32, lda int, b []float32, ldb int, c []float32, ldc int, k int) {
	if ActiveFeatures.HasNEON {
		gemmTileF32_4x4Fast(&a[0], uintptr(lda*4), &b[0], uintptr(ldb*4), &c[0], uintptr(ldc*4), k)
		return
	}
	for m := 0; m < 4; m++ {
		am := a[m*lda : m*lda+k]
		cm := c[m*ldc:]
		for n := 0; n < 4; n++ {
			bn := b[n*ldb : n*ldb+k]
			var sum float32
			for p := 0; p < k; p++ {
				sum += am[p] * bn[p]
			}
			cm[n] += sum
		}
	}
}

// DotF32Q8KV computes the FP32 dot product between q[0:nBlk*32] and 36-byte aligned
// Q8_0 KV blocks [f32 d | 32 int8]. Uses ARM64 NEON SIMD with 0 allocations.
func DotF32Q8KV(q []float32, kb []byte) float32 {
	nBlk := len(q) / 32
	if nBlk == 0 {
		return 0
	}
	if ActiveFeatures.HasNEON || (ActiveFeatures.HasAVX2 && ActiveFeatures.HasFMA) {
		return dotF32Q8KVFast(&q[0], &kb[0], nBlk)
	}
	return DotF32Q8KVScalar(q, kb)
}

// DotF32Q8KVScalar is the scalar reference for DotF32Q8KV.
func DotF32Q8KVScalar(q []float32, kb []byte) float32 {
	nBlk := len(q) / 32
	var total float32
	for b := 0; b < nBlk; b++ {
		blk := kb[b*36 : (b+1)*36]
		d := math.Float32frombits(binary.LittleEndian.Uint32(blk[0:4]))
		qs := blk[4:36]
		qh := q[b*32 : (b+1)*32]
		var s0, s1, s2, s3 float32
		for i := 0; i < 32; i += 4 {
			s0 += qh[i] * float32(int8(qs[i]))
			s1 += qh[i+1] * float32(int8(qs[i+1]))
			s2 += qh[i+2] * float32(int8(qs[i+2]))
			s3 += qh[i+3] * float32(int8(qs[i+3]))
		}
		total += d * ((s0 + s1) + (s2 + s3))
	}
	return total
}

// AxpyQ8KV computes out[i] += weight * dequant(vb[i]) for 36-byte Q8_0 KV blocks.
// Uses ARM64 NEON SIMD with 0 allocations.
func AxpyQ8KV(out []float32, vb []byte, weight float32) {
	nBlk := len(out) / 32
	if nBlk == 0 {
		return
	}
	if ActiveFeatures.HasNEON || (ActiveFeatures.HasAVX2 && ActiveFeatures.HasFMA) {
		axpyQ8KVFast(&out[0], &vb[0], weight, nBlk)
		return
	}
	AxpyQ8KVScalar(out, vb, weight)
}

// AxpyQ8KVScalar is the scalar reference for AxpyQ8KV.
func AxpyQ8KVScalar(out []float32, vb []byte, weight float32) {
	nBlk := len(out) / 32
	for b := 0; b < nBlk; b++ {
		blk := vb[b*36 : (b+1)*36]
		wd := weight * math.Float32frombits(binary.LittleEndian.Uint32(blk[0:4]))
		qs := blk[4:36]
		oh := out[b*32 : (b+1)*32]
		for i := 0; i < 32; i++ {
			oh[i] += wd * float32(int8(qs[i]))
		}
	}
}

// DotF16F32 computes the FP32 dot product between q[0:n] and FP16 kh[0:n].
// Uses ARM64 NEON FCVTL/FCVTL2 + VFMLA when available (0 allocations).
func DotF16F32(q []float32, kh []uint16) float32 {
	n := len(q)
	if n == 0 {
		return 0
	}
	if ActiveFeatures.HasNEON && n >= 8 {
		n8 := n &^ 7
		sum := dotF16Asm((*byte)(unsafe.Pointer(&kh[0])), &q[0], n8)
		for i := n8; i < n; i++ {
			sum += q[i] * F16ToF32(kh[i])
		}
		return sum
	}
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+3 < n; i += 4 {
		s0 += q[i] * F16ToF32(kh[i])
		s1 += q[i+1] * F16ToF32(kh[i+1])
		s2 += q[i+2] * F16ToF32(kh[i+2])
		s3 += q[i+3] * F16ToF32(kh[i+3])
	}
	sum := (s0 + s1) + (s2 + s3)
	for ; i < n; i++ {
		sum += q[i] * F16ToF32(kh[i])
	}
	return sum
}

// AxpyF16 computes out[i] += weight * float32(fp16(vh[i])) using ARM64 NEON FCVTL/FCVTL2 + VFMLA (0 allocs).
func AxpyF16(out []float32, vh []uint16, weight float32) {
	n := len(out)
	if n == 0 {
		return
	}
	if ActiveFeatures.HasNEON && n >= 8 {
		n8 := n &^ 7
		axpyF16Fast(&out[0], (*byte)(unsafe.Pointer(&vh[0])), weight, n8)
		for i := n8; i < n; i++ {
			out[i] += weight * F16ToF32(vh[i])
		}
		return
	}
	for i := 0; i < n; i++ {
		out[i] += weight * F16ToF32(vh[i])
	}
}
