//go:build goexperiment.simd

package kernel

import (
	"simd"
	"unsafe"

	"github.com/cdlus/infer/internal/gguf"
)

func init() {
	ActiveFeatures.HasGo127SIMD = true

	// Register Go 1.27 portable vector-size-agnostic SIMD micro-kernels!
	// When compiled with GOEXPERIMENT=simd, these automatically map to NEON (arm64)
	// or AVX/AVX2/AVX-512 (amd64) and compete directly inside the Hardware & Model Shape Prober.
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "f32_go127simd_nr1", WeightType: gguf.TypeF32, InputMode: InputF32, Backend: BackendGoSIMD, NR: 1, KAlign: 4,
		Fn: matVecF32GoSIMDNR1Tile,
	})
	RegisterMicroKernel(MicroKernelDescriptor{
		Name: "f32_go127simd_nr4", WeightType: gguf.TypeF32, InputMode: InputF32, Backend: BackendGoSIMD, NR: 4, KAlign: 4,
		Fn: matVecF32GoSIMDNR4Tile,
	})
}

func dotF32GoSIMD(a, b []float32) float32 {
	n := len(a)
	var acc0, acc1 simd.Float32s
	vl := acc0.Len()
	i := 0
	for ; i+2*vl <= n; i += 2 * vl {
		va0 := simd.LoadFloat32s(a[i:])
		vb0 := simd.LoadFloat32s(b[i:])
		va1 := simd.LoadFloat32s(a[i+vl:])
		vb1 := simd.LoadFloat32s(b[i+vl:])
		acc0 = va0.MulAdd(vb0, acc0)
		acc1 = va1.MulAdd(vb1, acc1)
	}
	acc0 = acc0.Add(acc1)
	for ; i+vl <= n; i += vl {
		va := simd.LoadFloat32s(a[i:])
		vb := simd.LoadFloat32s(b[i:])
		acc0 = va.MulAdd(vb, acc0)
	}
	var tmp [16]float32
	acc0.Store(tmp[:vl])
	var sum float32
	for j := 0; j < vl; j++ {
		sum += tmp[j]
	}
	for ; i < n; i++ {
		sum += a[i] * b[i]
	}
	return sum
}

func matVecF32GoSIMDNR1Tile(wRow0 []byte, wRowBytes int, xF32 []float32, xQuant []byte, k int, out []float32, nr int) {
	_ = xQuant
	for r := 0; r < nr; r++ {
		w := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[r*wRowBytes])), k)
		out[r] = dotF32GoSIMD(w, xF32[:k])
	}
}

func matVecF32GoSIMDNR4Tile(wRow0 []byte, wRowBytes int, xF32 []float32, xQuant []byte, k int, out []float32, nr int) {
	_ = xQuant
	if nr < 4 {
		matVecF32GoSIMDNR1Tile(wRow0, wRowBytes, xF32, nil, k, out, nr)
		return
	}
	r := 0
	var zero simd.Float32s
	vl := zero.Len()
	var tmp [16]float32
	for ; r+4 <= nr; r += 4 {
		w0 := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[r*wRowBytes])), k)
		w1 := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[(r+1)*wRowBytes])), k)
		w2 := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[(r+2)*wRowBytes])), k)
		w3 := unsafe.Slice((*float32)(unsafe.Pointer(&wRow0[(r+3)*wRowBytes])), k)
		var a0, a1, a2, a3 simd.Float32s
		i := 0
		for ; i+vl <= k; i += vl {
			vx := simd.LoadFloat32s(xF32[i:])
			a0 = simd.LoadFloat32s(w0[i:]).MulAdd(vx, a0)
			a1 = simd.LoadFloat32s(w1[i:]).MulAdd(vx, a1)
			a2 = simd.LoadFloat32s(w2[i:]).MulAdd(vx, a2)
			a3 = simd.LoadFloat32s(w3[i:]).MulAdd(vx, a3)
		}
		var s0, s1, s2, s3 float32
		a0.Store(tmp[:vl])
		for j := 0; j < vl; j++ {
			s0 += tmp[j]
		}
		a1.Store(tmp[:vl])
		for j := 0; j < vl; j++ {
			s1 += tmp[j]
		}
		a2.Store(tmp[:vl])
		for j := 0; j < vl; j++ {
			s2 += tmp[j]
		}
		a3.Store(tmp[:vl])
		for j := 0; j < vl; j++ {
			s3 += tmp[j]
		}
		for ; i < k; i++ {
			xv := xF32[i]
			s0 += w0[i] * xv
			s1 += w1[i] * xv
			s2 += w2[i] * xv
			s3 += w3[i] * xv
		}
		out[r+0] = s0
		out[r+1] = s1
		out[r+2] = s2
		out[r+3] = s3
	}
	if r < nr {
		matVecF32GoSIMDNR1Tile(wRow0[r*wRowBytes:], wRowBytes, xF32, nil, k, out[r:], nr-r)
	}
}
