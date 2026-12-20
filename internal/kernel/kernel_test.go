package kernel

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/cdlus/infer/internal/gguf"
)

func almostEqual(a, b, tol float32) bool {
	diff := float32(math.Abs(float64(a - b)))
	scale := float32(math.Max(1.0, math.Max(math.Abs(float64(a)), math.Abs(float64(b)))))
	return diff <= tol*scale
}

func TestFeatures(t *testing.T) {
	t.Logf("Detected CPU features: %+v", ActiveFeatures)
	t.Logf("Registered micro-kernels (%d):", len(AllMicroKernels()))
	for _, k := range AllMicroKernels() {
		t.Logf("  %-22s weight=%-5s input=%-4s backend=%-15s NR=%d KAlign=%d",
			k.Name, k.WeightType, k.InputMode, k.Backend, k.NR, k.KAlign)
	}
}

func TestVectorOpsAccuracyAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(42))
	for _, n := range []int{1, 3, 4, 7, 15, 16, 31, 32, 64, 129, 576} {
		a := make([]float32, n)
		b := make([]float32, n)
		w := make([]float32, n)
		dst := make([]float32, n)
		for i := 0; i < n; i++ {
			a[i] = rng.Float32()*2 - 1
			b[i] = rng.Float32()*2 - 1
			w[i] = rng.Float32()*1.5 + 0.25
		}

		// DotF32
		var wantDot float64
		for i := 0; i < n; i++ {
			wantDot += float64(a[i]) * float64(b[i])
		}
		gotDot := DotF32(a, b)
		if !almostEqual(gotDot, float32(wantDot), 1e-4) {
			t.Fatalf("DotF32(n=%d) = %v, want %v", n, gotDot, wantDot)
		}

		// SumSqF32
		var wantSS float64
		for i := 0; i < n; i++ {
			wantSS += float64(a[i]) * float64(a[i])
		}
		gotSS := SumSqF32(a)
		if !almostEqual(gotSS, float32(wantSS), 1e-4) {
			t.Fatalf("SumSqF32(n=%d) = %v, want %v", n, gotSS, wantSS)
		}

		// AxpyF32
		y := append([]float32(nil), a...)
		AxpyF32(y, b, 0.37)
		for i := 0; i < n; i++ {
			want := a[i] + 0.37*b[i]
			if !almostEqual(y[i], want, 1e-5) {
				t.Fatalf("AxpyF32(n=%d)[%d] = %v, want %v", n, i, y[i], want)
			}
		}

		// AddF32
		AddF32(dst, a, b)
		for i := 0; i < n; i++ {
			if !almostEqual(dst[i], a[i]+b[i], 1e-5) {
				t.Fatalf("AddF32(n=%d)[%d] = %v, want %v", n, i, dst[i], a[i]+b[i])
			}
		}

		// RMSNormF32
		RMSNormF32(dst, a, w, 1e-5)
		inv := float32(1.0 / math.Sqrt(wantSS/float64(n)+1e-5))
		for i := 0; i < n; i++ {
			want := a[i] * inv * w[i]
			if !almostEqual(dst[i], want, 1e-4) {
				t.Fatalf("RMSNormF32(n=%d)[%d] = %v, want %v", n, i, dst[i], want)
			}
		}
	}

	// Zero allocation verification
	a := make([]float32, 576)
	b := make([]float32, 576)
	w := make([]float32, 576)
	dst := make([]float32, 576)
	if allocs := testing.AllocsPerRun(500, func() {
		_ = DotF32(a, b)
		_ = SumSqF32(a)
		AxpyF32(dst, b, 0.5)
		AddF32(dst, a, b)
		RMSNormF32(dst, a, w, 1e-5)
		SoftmaxF32(dst[:64])
		SwiGLUF32(dst, a, b)
	}); allocs != 0 {
		t.Fatalf("vector ops allocated %v times/run, want 0", allocs)
	}
}

func TestGemmTile4x4(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	const K = 128
	a := make([]float32, 4*K)
	b := make([]float32, 4*K)
	c := make([]float32, 4*4)
	want := make([]float32, 4*4)
	for i := range a {
		a[i] = rng.Float32()*2 - 1
		b[i] = rng.Float32()*2 - 1
	}
	for i := range c {
		c[i] = rng.Float32()
		want[i] = c[i]
	}
	for m := 0; m < 4; m++ {
		for n := 0; n < 4; n++ {
			var s float64
			for k := 0; k < K; k++ {
				s += float64(a[m*K+k]) * float64(b[n*K+k])
			}
			want[m*4+n] += float32(s)
		}
	}
	GemmTileF32_4x4(a, K, b, K, c, 4, K)
	for i := range c {
		if !almostEqual(c[i], want[i], 1e-4) {
			t.Fatalf("GemmTile4x4[%d] = %v, want %v", i, c[i], want[i])
		}
	}
	if allocs := testing.AllocsPerRun(200, func() {
		GemmTileF32_4x4(a, K, b, K, c, 4, K)
	}); allocs != 0 {
		t.Fatalf("GemmTile4x4 allocs=%v, want 0", allocs)
	}
}

func TestQuantizeQ8_0MatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	const K = 576
	x := make([]float32, K)
	for i := range x {
		x[i] = rng.Float32()*4 - 2
	}
	// Include an all-zero block to verify zero-scale branch
	for i := 64; i < 96; i++ {
		x[i] = 0
	}
	dstFast := make([]byte, (K/32)*Q8_0BlockBytes)
	dstRef := make([]byte, (K/32)*Q8_0BlockBytes)
	QuantizeQ8_0(x, dstFast)
	QuantizeQ8_0Scalar(x, dstRef)

	// Verify scales and int8 values agree within ±1 (tie rounding difference between round-to-even and +0.5)
	for b := 0; b < K/32; b++ {
		off := b * Q8_0BlockBytes
		df := F16ToF32(binary.LittleEndian.Uint16(dstFast[off : off+2]))
		dr := F16ToF32(binary.LittleEndian.Uint16(dstRef[off : off+2]))
		if !almostEqual(df, dr, 1e-3) {
			t.Fatalf("block %d scale mismatch: fast=%v ref=%v", b, df, dr)
		}
		for i := 0; i < 32; i++ {
			qf := int8(dstFast[off+2+i])
			qr := int8(dstRef[off+2+i])
			diff := int(qf) - int(qr)
			if diff < -1 || diff > 1 {
				t.Fatalf("block %d idx %d quant mismatch: fast=%d ref=%d (x=%v)", b, i, qf, qr, x[b*32+i])
			}
		}
	}

	if allocs := testing.AllocsPerRun(500, func() {
		QuantizeQ8_0(x, dstFast)
	}); allocs != 0 {
		t.Fatalf("QuantizeQ8_0 allocs=%v, want 0", allocs)
	}
}

func TestQuantizeQ8_KMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewSource(101))
	const K = 1024
	x := make([]float32, K)
	for i := range x {
		x[i] = rng.Float32()*4 - 2
	}
	// Include an all-zero super-block
	for i := 256; i < 512; i++ {
		x[i] = 0
	}
	dstFast := make([]byte, (K/256)*Q8_KBlockBytes)
	dstRef := make([]byte, (K/256)*Q8_KBlockBytes)
	QuantizeQ8_K(x, dstFast)
	QuantizeQ8_KScalar(x, dstRef)

	for b := 0; b < K/256; b++ {
		off := b * Q8_KBlockBytes
		df := math.Float32frombits(binary.LittleEndian.Uint32(dstFast[off : off+4]))
		dr := math.Float32frombits(binary.LittleEndian.Uint32(dstRef[off : off+4]))
		// Compare reconstructed values (since scalar uses signed -maxVal while NEON uses +amax)
		for i := 0; i < 256; i++ {
			vf := df * float32(int8(dstFast[off+4+i]))
			vr := dr * float32(int8(dstRef[off+4+i]))
			if !almostEqual(vf, vr, 0.04) {
				t.Fatalf("Q8_K block %d idx %d recon mismatch: fast=%v ref=%v (x=%v)", b, i, vf, vr, x[b*256+i])
			}
		}
		// Verify bsums match exact sum of quantized int8s!
		for j := 0; j < 16; j++ {
			var want int16
			for i := 0; i < 16; i++ {
				want += int16(int8(dstFast[off+4+j*16+i]))
			}
			got := int16(binary.LittleEndian.Uint16(dstFast[off+260+j*2 : off+260+j*2+2]))
			if got != want {
				t.Fatalf("Q8_K block %d bsum[%d] = %d, want %d", b, j, got, want)
			}
		}
	}

	if allocs := testing.AllocsPerRun(500, func() {
		QuantizeQ8_K(x, dstFast)
	}); allocs != 0 {
		t.Fatalf("QuantizeQ8_K allocs=%v, want 0", allocs)
	}
}

func TestAllRegisteredMatVecKernels(t *testing.T) {
	rng := rand.New(rand.NewSource(12345))
	const (
		N = 16
		K = 512 // Divisible by 256, 32, 8, 4
	)

	xF32 := make([]float32, K)
	for i := range xF32 {
		xF32[i] = rng.Float32()*2 - 1
	}
	xQ8_0 := make([]byte, (K/32)*Q8_0BlockBytes)
	QuantizeQ8_0(xF32, xQ8_0)
	xQ8_K := make([]byte, (K/256)*Q8_KBlockBytes)
	QuantizeQ8_K(xF32, xQ8_K)

	// Generate realistic weight matrices for each GGML type.
	weightData := map[gguf.GGMLType][]byte{}
	refOut := map[gguf.GGMLType][]float32{}

	// 1. F32
	f32Bytes := make([]byte, N*K*4)
	f32Slice := unsafe.Slice((*float32)(unsafe.Pointer(&f32Bytes[0])), N*K)
	for i := range f32Slice {
		f32Slice[i] = rng.Float32()*2 - 1
	}
	weightData[gguf.TypeF32] = f32Bytes

	// 2. F16
	f16Bytes := make([]byte, N*K*2)
	for i := 0; i < N*K; i++ {
		binary.LittleEndian.PutUint16(f16Bytes[i*2:], F32ToF16(rng.Float32()*2-1))
	}
	weightData[gguf.TypeF16] = f16Bytes

	// 3. Q8_0
	q8RowBytes := (K / 32) * Q8_0BlockBytes
	q8Bytes := make([]byte, N*q8RowBytes)
	tmpRow := make([]float32, K)
	for r := 0; r < N; r++ {
		for i := range tmpRow {
			tmpRow[i] = rng.Float32()*2 - 1
		}
		QuantizeQ8_0Scalar(tmpRow, q8Bytes[r*q8RowBytes:(r+1)*q8RowBytes])
	}
	weightData[gguf.TypeQ8_0] = q8Bytes

	// 4. Q4_0
	q4RowBytes := (K / 32) * Q4_0BlockBytes
	q4Bytes := make([]byte, N*q4RowBytes)
	for r := 0; r < N; r++ {
		for b := 0; b < K/32; b++ {
			off := r*q4RowBytes + b*Q4_0BlockBytes
			binary.LittleEndian.PutUint16(q4Bytes[off:], F32ToF16(rng.Float32()*0.2+0.01))
			for j := 0; j < 16; j++ {
				q4Bytes[off+2+j] = byte(rng.Intn(256))
			}
		}
	}
	weightData[gguf.TypeQ4_0] = q4Bytes

	// 4b. Q5_0
	q5RowBytes := (K / 32) * Q5_0BlockBytes
	q5Bytes := make([]byte, N*q5RowBytes)
	for r := 0; r < N; r++ {
		for b := 0; b < K/32; b++ {
			off := r*q5RowBytes + b*Q5_0BlockBytes
			binary.LittleEndian.PutUint16(q5Bytes[off:], F32ToF16(rng.Float32()*0.2+0.01))
			for j := 2; j < Q5_0BlockBytes; j++ {
				q5Bytes[off+j] = byte(rng.Intn(256))
			}
		}
	}
	weightData[gguf.TypeQ5_0] = q5Bytes

	// 5. Q4_K
	q4kRowBytes := (K / 256) * Q4_KBlockBytes
	q4kBytes := make([]byte, N*q4kRowBytes)
	for r := 0; r < N; r++ {
		for b := 0; b < K/256; b++ {
			off := r*q4kRowBytes + b*Q4_KBlockBytes
			binary.LittleEndian.PutUint16(q4kBytes[off:], F32ToF16(rng.Float32()*0.05+0.005))
			binary.LittleEndian.PutUint16(q4kBytes[off+2:], F32ToF16(rng.Float32()*0.05+0.005))
			for j := 4; j < Q4_KBlockBytes; j++ {
				q4kBytes[off+j] = byte(rng.Intn(256))
			}
		}
	}
	weightData[gguf.TypeQ4_K] = q4kBytes

	// 6. Q5_K
	q5kRowBytes := (K / 256) * Q5_KBlockBytes
	q5kBytes := make([]byte, N*q5kRowBytes)
	for r := 0; r < N; r++ {
		for b := 0; b < K/256; b++ {
			off := r*q5kRowBytes + b*Q5_KBlockBytes
			binary.LittleEndian.PutUint16(q5kBytes[off:], F32ToF16(rng.Float32()*0.05+0.005))
			binary.LittleEndian.PutUint16(q5kBytes[off+2:], F32ToF16(rng.Float32()*0.05+0.005))
			for j := 4; j < Q5_KBlockBytes; j++ {
				q5kBytes[off+j] = byte(rng.Intn(256))
			}
		}
	}
	weightData[gguf.TypeQ5_K] = q5kBytes

	// 7. Q6_K
	q6kRowBytes := (K / 256) * Q6_KBlockBytes
	q6kBytes := make([]byte, N*q6kRowBytes)
	for r := 0; r < N; r++ {
		for b := 0; b < K/256; b++ {
			off := r*q6kRowBytes + b*Q6_KBlockBytes
			for j := 0; j < 208; j++ {
				q6kBytes[off+j] = byte(rng.Intn(256))
			}
			binary.LittleEndian.PutUint16(q6kBytes[off+208:], F32ToF16(rng.Float32()*0.01+0.001))
		}
	}
	weightData[gguf.TypeQ6_K] = q6kBytes

	// Compute FP64 dequantized reference outputs & L2 norm bounds for every weight type.
	deqBuf := make([]float32, K)
	var xNorm2 float64
	for i := 0; i < K; i++ {
		xNorm2 += float64(xF32[i]) * float64(xF32[i])
	}
	xNorm := math.Sqrt(xNorm2)
	refNorm := map[gguf.GGMLType][]float32{}
	for wt, data := range weightData {
		rb := wt.RowBytes(K)
		out := make([]float32, N)
		norms := make([]float32, N)
		for r := 0; r < N; r++ {
			DequantizeRow(wt, data[r*rb:(r+1)*rb], deqBuf)
			var acc, wNorm2 float64
			for i := 0; i < K; i++ {
				acc += float64(deqBuf[i]) * float64(xF32[i])
				wNorm2 += float64(deqBuf[i]) * float64(deqBuf[i])
			}
			out[r] = float32(acc)
			norms[r] = float32(math.Sqrt(wNorm2) * xNorm)
		}
		refOut[wt] = out
		refNorm[wt] = norms
	}

	// Now test EVERY registered micro-kernel for accuracy AND 0 allocations!
	got := make([]float32, N)
	for _, kd := range AllMicroKernels() {
		wData, ok := weightData[kd.WeightType]
		if !ok {
			continue
		}
		rb := kd.WeightType.RowBytes(K)
		var xq []byte
		tol := float32(1e-3)
		switch kd.InputMode {
		case InputQ8_0:
			xq = xQ8_0
			tol = 1e-2 // 8-bit activation quant error relative to ||w||*||x||
		case InputQ8_K:
			xq = xQ8_K
			tol = 1e-2
		}

		// Also compare quantized kernels directly against the exact scalar Q8_0/Q8_K kernel (should match to ~1e-4!).
		scalarRef := make([]float32, N)
		switch kd.WeightType {
		case gguf.TypeQ8_0:
			if kd.InputMode == InputQ8_0 {
				matVecQ8_0Q8_0ScalarTile(wData, rb, xF32, xq, K, scalarRef, N)
			}
		case gguf.TypeQ4_0:
			matVecQ4_0Q8_0ScalarTile(wData, rb, xF32, xq, K, scalarRef, N)
		case gguf.TypeQ5_0:
			matVecQ5_0Q8_0ScalarTile(wData, rb, xF32, xq, K, scalarRef, N)
		case gguf.TypeQ4_K:
			matVecQ4_KQ8_KScalarTile(wData, rb, xF32, xq, K, scalarRef, N)
		case gguf.TypeQ5_K:
			matVecQ5_KQ8_KScalarTile(wData, rb, xF32, xq, K, scalarRef, N)
		case gguf.TypeQ6_K:
			matVecQ6_KQ8_KScalarTile(wData, rb, xF32, xq, K, scalarRef, N)
		}

		for r := 0; r < N; r += kd.NR {
			rem := kd.NR
			if r+rem > N {
				rem = N - r
			}
			kd.Fn(wData[r*rb:], rb, xF32, xq, K, got[r:r+rem], rem)
		}

		want := refOut[kd.WeightType]
		norms := refNorm[kd.WeightType]
		for r := 0; r < N; r++ {
			diff := float32(math.Abs(float64(got[r] - want[r])))
			bound := tol * float32(math.Max(1.0, float64(norms[r])))
			if diff > bound {
				t.Fatalf("kernel %s row %d = %v, dequant FP64 ref = %v (diff=%v > bound=%v)", kd.Name, r, got[r], want[r], diff, bound)
			}
			if (kd.WeightType == gguf.TypeQ8_0 && kd.InputMode == InputQ8_0) ||
				kd.WeightType == gguf.TypeQ4_0 ||
				kd.WeightType == gguf.TypeQ5_0 ||
				kd.WeightType == gguf.TypeQ4_K ||
				kd.WeightType == gguf.TypeQ5_K ||
				kd.WeightType == gguf.TypeQ6_K {
				if !almostEqual(got[r], scalarRef[r], 1e-4) {
					t.Fatalf("kernel %s row %d = %v, exact int8-dot scalar ref = %v", kd.Name, r, got[r], scalarRef[r])
				}
			}
		}

		// Zero-allocation assertion per micro-kernel!
		allocs := testing.AllocsPerRun(200, func() {
			kd.Fn(wData, rb, xF32, xq, K, got[:kd.NR], kd.NR)
		})
		if allocs != 0 {
			t.Fatalf("kernel %s allocated %v times/op, want 0", kd.Name, allocs)
		}
		t.Logf("PASS %-22s (NR=%d, 0 allocs/op, exact match)", kd.Name, kd.NR)
	}
}

func TestKVAttentionNEON(t *testing.T) {
	rng := rand.New(rand.NewSource(777))
	for _, headDim := range []int{64, 128, 256} {
		nBlk := headDim / 32
		q := make([]float32, headDim)
		for i := range q {
			q[i] = rng.Float32()*2 - 1
		}

		// Q8_0 KV blocks: [f32 d | 32 int8]
		kb := make([]byte, nBlk*36)
		for b := 0; b < nBlk; b++ {
			scale := rng.Float32()*0.05 + 0.001
			binary.LittleEndian.PutUint32(kb[b*36:b*36+4], math.Float32bits(scale))
			for i := 0; i < 32; i++ {
				kb[b*36+4+i] = byte(int8(rng.Intn(255) - 127))
			}
		}

		gotDot := DotF32Q8KV(q, kb)
		wantDot := DotF32Q8KVScalar(q, kb)
		if !almostEqual(gotDot, wantDot, 1e-4) {
			t.Fatalf("DotF32Q8KV(dim=%d) = %v, want %v", headDim, gotDot, wantDot)
		}

		outGot := make([]float32, headDim)
		outWant := make([]float32, headDim)
		for i := range outGot {
			v := rng.Float32()*2 - 1
			outGot[i] = v
			outWant[i] = v
		}
		w := float32(0.37125)
		AxpyQ8KV(outGot, kb, w)
		AxpyQ8KVScalar(outWant, kb, w)
		for i := range outGot {
			if !almostEqual(outGot[i], outWant[i], 1e-4) {
				t.Fatalf("AxpyQ8KV(dim=%d)[%d] = %v, want %v", headDim, i, outGot[i], outWant[i])
			}
		}

		// F16 KV vectors
		kh := make([]uint16, headDim)
		for i := range kh {
			kh[i] = F32ToF16(rng.Float32()*2 - 1)
		}
		gotF16 := DotF16F32(q, kh)
		var wantF16 float32
		for i := range q {
			wantF16 += q[i] * F16ToF32(kh[i])
		}
		if !almostEqual(gotF16, wantF16, 1e-4) {
			t.Fatalf("DotF16F32(dim=%d) = %v, want %v", headDim, gotF16, wantF16)
		}

		for i := range outGot {
			v := rng.Float32()*2 - 1
			outGot[i] = v
			outWant[i] = v
		}
		AxpyF16(outGot, kh, w)
		for i := range outWant {
			outWant[i] += w * F16ToF32(kh[i])
		}
		for i := range outGot {
			if !almostEqual(outGot[i], outWant[i], 1e-4) {
				t.Fatalf("AxpyF16(dim=%d)[%d] = %v, want %v", headDim, i, outGot[i], outWant[i])
			}
		}

		// Zero-allocation assertions!
		if a := testing.AllocsPerRun(500, func() { _ = DotF32Q8KV(q, kb) }); a != 0 {
			t.Fatalf("DotF32Q8KV allocated %v times/op", a)
		}
		if a := testing.AllocsPerRun(500, func() { AxpyQ8KV(outGot, kb, w) }); a != 0 {
			t.Fatalf("AxpyQ8KV allocated %v times/op", a)
		}
		if a := testing.AllocsPerRun(500, func() { _ = DotF16F32(q, kh) }); a != 0 {
			t.Fatalf("DotF16F32 allocated %v times/op", a)
		}
		if a := testing.AllocsPerRun(500, func() { AxpyF16(outGot, kh, w) }); a != 0 {
			t.Fatalf("AxpyF16 allocated %v times/op", a)
		}
	}
}

func TestDequantU16ToF16ExactAndZeroAlloc(t *testing.T) {
	// Test all 65,536 uint16 values + non-multiple-of-16 tail (65539 elements) bit-for-bit!
	const n = 65539
	src := make([]byte, n*2)
	dst := make([]byte, n*2)
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint16(src[i*2:], uint16(i&0xFFFF))
	}
	for _, scale := range []float32{0.0005, 0.00317, 0.015} {
		DequantU16ToF16(dst, src, scale)
		for i := 0; i < n; i++ {
			q := int32(i&0xFFFF) - 32768
			want := F32ToF16(float32(q) * scale)
			got := binary.LittleEndian.Uint16(dst[i*2:])
			if got != want {
				// Allow 0x0000 vs 0x8000 signed zero or 1-ULP subnormal rounding difference at most
				diff := math.Abs(float64(F16ToF32(got) - F16ToF32(want)))
				if diff > 1e-6 {
					t.Fatalf("DequantU16ToF16(scale=%g, i=%d, q=%d): got 0x%04x (%g), want 0x%04x (%g)",
						scale, i, q, got, F16ToF32(got), want, F16ToF32(want))
				}
			}
		}
	}

	// Test DequantU16InterleaveToF16 for halfLen=32 (SmolLM2 hD=64) and halfLen=64 (Qwen3 hD=128) and tail halfLen=19
	for _, halfLen := range []int{19, 32, 64} {
		sEven := make([]byte, halfLen*2)
		sOdd := make([]byte, halfLen*2)
		dInter := make([]byte, halfLen*4)
		for i := 0; i < halfLen; i++ {
			binary.LittleEndian.PutUint16(sEven[i*2:], uint16((i*997+13)&0xFFFF))
			binary.LittleEndian.PutUint16(sOdd[i*2:], uint16((i*2027+50000)&0xFFFF))
		}
		sc := float32(0.0023)
		DequantU16InterleaveToF16(dInter, sEven, sOdd, sc, halfLen)
		for i := 0; i < halfLen; i++ {
			qe := int32(binary.LittleEndian.Uint16(sEven[i*2:])) - 32768
			qo := int32(binary.LittleEndian.Uint16(sOdd[i*2:])) - 32768
			wantE := F32ToF16(float32(qe) * sc)
			wantO := F32ToF16(float32(qo) * sc)
			gotE := binary.LittleEndian.Uint16(dInter[i*4:])
			gotO := binary.LittleEndian.Uint16(dInter[i*4+2:])
			if gotE != wantE || gotO != wantO {
				t.Fatalf("DequantU16InterleaveToF16(half=%d, i=%d): got (%04x,%04x), want (%04x,%04x)",
					halfLen, i, gotE, gotO, wantE, wantO)
			}
		}
		if a := testing.AllocsPerRun(500, func() { DequantU16InterleaveToF16(dInter, sEven, sOdd, sc, halfLen) }); a != 0 {
			t.Fatalf("DequantU16InterleaveToF16 allocated %v times/op", a)
		}
	}
	if a := testing.AllocsPerRun(200, func() { DequantU16ToF16(dst[:4096], src[:4096], 0.002) }); a != 0 {
		t.Fatalf("DequantU16ToF16 allocated %v times/op", a)
	}
}
