package kernel

import (
	"math"
	"math/rand"
	"testing"
)

func TestTurboQuantOrthogonalityAccuracyAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(2026))
	const headDim = 128

	// 1. Verify exact orthogonality of FWHT32: IFWHT32(FWHT32(x)) == x AND <Rq, Rk> == <q, k>
	q := make([]float32, headDim)
	k := make([]float32, headDim)
	for i := range q {
		q[i] = float32(rng.NormFloat64())
		k[i] = float32(rng.NormFloat64())
	}
	// Inject extreme 40x LLM attention key outlier channels (realistic Llama/Qwen K-cache outliers!)
	k[7] = 42.5
	k[41] = -38.0
	k[99] = 35.2

	qRot := make([]float32, headDim)
	kRot := make([]float32, headDim)
	Turbo4ForwardRotate(qRot, q)
	Turbo4ForwardRotate(kRot, k)

	dotOrig := DotF32Scalar(q, k)
	dotRot := DotF32Scalar(qRot, kRot)
	if math.Abs(float64(dotOrig-dotRot)) > 1e-3 {
		t.Fatalf("FWHT32 dot preservation failed: orig=%v rot=%v", dotOrig, dotRot)
	}

	kRec := make([]float32, headDim)
	copy(kRec, kRot)
	Turbo4InverseRotate(kRec)
	for i := range k {
		if math.Abs(float64(kRec[i]-k[i])) > 1e-4 {
			t.Fatalf("FWHT32 inverse failed at %d: got=%v want=%v", i, kRec[i], k[i])
		}
	}

	// 2. Compare TurboQuant 4-bit (FWHT + Lloyd-Max) vs Naive Uniform 4-bit on outlier-heavy vectors!
	// Measure relative dot-product error across 200 random queries against outlier-heavy keys!
	kb := make([]byte, (headDim/32)*Turbo4BlockBytes)
	QuantizeTurbo4Row(k, kb)

	// Naive uniform symmetric Q4 per-32 block for direct apples-to-apples comparison
	kNaive := make([]float32, headDim)
	for b := 0; b < headDim/32; b++ {
		seg := k[b*32 : (b+1)*32]
		var amax float32
		for _, v := range seg {
			if a := float32(math.Abs(float64(v))); a > amax {
				amax = a
			}
		}
		sc := amax / 7.0
		for i, v := range seg {
			q4 := math.Round(float64(v / sc))
			if q4 > 7 {
				q4 = 7
			} else if q4 < -7 {
				q4 = -7
			}
			kNaive[b*32+i] = float32(q4) * sc
		}
	}

	var errTurboSq, errNaiveSq, refSq float64
	for trial := 0; trial < 200; trial++ {
		for i := range q {
			q[i] = float32(rng.NormFloat64())
		}
		Turbo4ForwardRotate(qRot, q)
		ref := float64(DotF32Scalar(q, k))
		gotTurbo := float64(DotF32Turbo4Rotated(qRot, kb))
		gotNaive := float64(DotF32Scalar(q, kNaive))
		errTurboSq += (gotTurbo - ref) * (gotTurbo - ref)
		errNaiveSq += (gotNaive - ref) * (gotNaive - ref)
		refSq += ref * ref
	}
	relTurbo := math.Sqrt(errTurboSq / refSq)
	relNaive := math.Sqrt(errNaiveSq / refSq)
	t.Logf("Outlier-Heavy Attention Dot Relative RMSE (4-bit, 0.625 B/elem): TurboQuant=%.4f vs NaiveQ4=%.4f (%.2fx lower error!)",
		relTurbo, relNaive, relNaive/relTurbo)
	if relTurbo >= relNaive {
		t.Fatalf("expected TurboQuant (%.4f) to beat naive uniform Q4 (%.4f)", relTurbo, relNaive)
	}

	// 3. Verify V-accumulation linearity: IFWHT32(AxpyTurbo4Rotated(vb, w)) ~= w * k
	outRot := make([]float32, headDim)
	AxpyTurbo4Rotated(outRot, kb, 0.75)
	Turbo4InverseRotate(outRot)
	var vNum, vDen float64
	for i := range k {
		want := 0.75 * float64(k[i])
		diff := float64(outRot[i]) - want
		vNum += diff * diff
		vDen += want * want
	}
	vRelErr := math.Sqrt(vNum / vDen)
	t.Logf("TurboQuant 4-bit Value Reconstruction Relative RMSE: %.4f", vRelErr)
	if vRelErr > 0.12 {
		t.Fatalf("TurboQuant V reconstruction error too high: %.4f", vRelErr)
	}

	// 4. Zero-allocation verification!
	if a := testing.AllocsPerRun(500, func() { QuantizeTurbo4Row(k, kb) }); a != 0 {
		t.Fatalf("QuantizeTurbo4Row allocated %v times/op", a)
	}
	if a := testing.AllocsPerRun(500, func() { _ = DotF32Turbo4Rotated(qRot, kb) }); a != 0 {
		t.Fatalf("DotF32Turbo4Rotated allocated %v times/op", a)
	}
	if a := testing.AllocsPerRun(500, func() { AxpyTurbo4Rotated(outRot, kb, 0.5) }); a != 0 {
		t.Fatalf("AxpyTurbo4Rotated allocated %v times/op", a)
	}
	if a := testing.AllocsPerRun(500, func() { Turbo4ForwardRotate(qRot, q); Turbo4InverseRotate(outRot) }); a != 0 {
		t.Fatalf("Turbo4 FWHT/IFWHT allocated %v times/op", a)
	}
}

func TestTurboQuantNEONParity(t *testing.T) {
	rng := rand.New(rand.NewSource(777))
	const headDim = 128

	// Scalar reference implementations mirroring turboquant.go
	scalarQuant := func(src []float32, dst []byte) {
		nBlk := len(src) / 32
		for b := 0; b < nBlk; b++ {
			var tmp [32]float32
			s := src[b*32 : (b+1)*32]
			for i := 0; i < 32; i++ {
				if (Turbo4SignMask>>uint(i))&1 != 0 {
					tmp[i] = s[i]
				} else {
					tmp[i] = -s[i]
				}
			}
			fwht32InPlace(&tmp)
			var sumSq float32
			for i := 0; i < 32; i++ {
				v := tmp[i] * Turbo4InvSqrt32
				tmp[i] = v
				sumSq += v * v
			}
			sigma := float32(math.Sqrt(float64(sumSq) * (1.0 / 32.0)))
			var invSigma float32
			if sigma > 1e-12 {
				invSigma = 1.0 / sigma
			}
			out := dst[b*Turbo4BlockBytes : (b+1)*Turbo4BlockBytes]
			sb := math.Float32bits(sigma)
			out[0], out[1], out[2], out[3] = byte(sb), byte(sb>>8), byte(sb>>16), byte(sb>>24)
			for g := 0; g < 4; g++ {
				base := g * 8
				var w uint32
				for c := 0; c < 8; c++ {
					w |= turbo4QuantIndex(tmp[base+c]*invSigma) << uint(c*4)
				}
				out[4+g*4+0] = byte(w)
				out[4+g*4+1] = byte(w >> 8)
				out[4+g*4+2] = byte(w >> 16)
				out[4+g*4+3] = byte(w >> 24)
			}
		}
	}
	scalarDot := func(qRot []float32, kb []byte) float32 {
		nBlk := len(qRot) / 32
		var total float32
		for b := 0; b < nBlk; b++ {
			blk := kb[b*Turbo4BlockBytes : (b+1)*Turbo4BlockBytes]
			sb := uint32(blk[0]) | uint32(blk[1])<<8 | uint32(blk[2])<<16 | uint32(blk[3])<<24
			sigma := math.Float32frombits(sb)
			qh := qRot[b*32 : (b+1)*32]
			var s float32
			for g := 0; g < 4; g++ {
				off := 4 + g*4
				w := uint32(blk[off]) | uint32(blk[off+1])<<8 | uint32(blk[off+2])<<16 | uint32(blk[off+3])<<24
				for c := 0; c < 8; c++ {
					s += qh[g*8+c] * Turbo4Centroids[(w>>uint(c*4))&0xF]
				}
			}
			total += sigma * s
		}
		return total
	}
	scalarAxpy := func(out []float32, vb []byte, weight float32) {
		nBlk := len(out) / 32
		for b := 0; b < nBlk; b++ {
			blk := vb[b*Turbo4BlockBytes : (b+1)*Turbo4BlockBytes]
			sb := uint32(blk[0]) | uint32(blk[1])<<8 | uint32(blk[2])<<16 | uint32(blk[3])<<24
			ws := weight * math.Float32frombits(sb)
			oh := out[b*32 : (b+1)*32]
			for g := 0; g < 4; g++ {
				off := 4 + g*4
				w := uint32(blk[off]) | uint32(blk[off+1])<<8 | uint32(blk[off+2])<<16 | uint32(blk[off+3])<<24
				for c := 0; c < 8; c++ {
					oh[g*8+c] += ws * Turbo4Centroids[(w>>uint(c*4))&0xF]
				}
			}
		}
	}

	// Test 1: Random + outlier vector parity
	x := make([]float32, headDim)
	q := make([]float32, headDim)
	for i := range x {
		x[i] = float32(rng.NormFloat64()) * 3.0
		q[i] = float32(rng.NormFloat64())
	}
	x[13], x[77] = 51.2, -44.8

	gotB := make([]byte, (headDim/32)*Turbo4BlockBytes)
	wantB := make([]byte, (headDim/32)*Turbo4BlockBytes)
	QuantizeTurbo4Row(x, gotB)
	scalarQuant(x, wantB)

	mismatches := 0
	for b := 0; b < headDim/32; b++ {
		off := b * Turbo4BlockBytes
		sGot := math.Float32frombits(uint32(gotB[off]) | uint32(gotB[off+1])<<8 | uint32(gotB[off+2])<<16 | uint32(gotB[off+3])<<24)
		sWant := math.Float32frombits(uint32(wantB[off]) | uint32(wantB[off+1])<<8 | uint32(wantB[off+2])<<16 | uint32(wantB[off+3])<<24)
		if math.Abs(float64(sGot-sWant)) > 1e-4*math.Abs(float64(sWant))+1e-6 {
			t.Fatalf("block %d sigma mismatch: got=%v want=%v", b, sGot, sWant)
		}
		for i := 4; i < Turbo4BlockBytes; i++ {
			if gotB[off+i] != wantB[off+i] {
				mismatches++
			}
		}
	}
	if mismatches > 2 {
		t.Fatalf("QuantizeTurbo4Row nibble byte mismatches too high: %d / %d", mismatches, (headDim/32)*16)
	}

	// Test 2: Zero-vector edge case (must not produce NaN/Inf!)
	zeros := make([]float32, headDim)
	zeroGot := make([]byte, (headDim/32)*Turbo4BlockBytes)
	zeroWant := make([]byte, (headDim/32)*Turbo4BlockBytes)
	QuantizeTurbo4Row(zeros, zeroGot)
	scalarQuant(zeros, zeroWant)
	for i := range zeroGot {
		if zeroGot[i] != zeroWant[i] {
			t.Fatalf("zero vector byte %d mismatch: got=0x%02x want=0x%02x", i, zeroGot[i], zeroWant[i])
		}
	}

	// Test 3: DotF32Turbo4Rotated parity (FP16 centroid LUT allows ~1e-3 relative tolerance)
	qRot := make([]float32, headDim)
	Turbo4ForwardRotate(qRot, q)
	gotDot := DotF32Turbo4Rotated(qRot, wantB)
	wantDot := scalarDot(qRot, wantB)
	if math.Abs(float64(gotDot-wantDot)) > 1e-2*math.Abs(float64(wantDot))+1e-3 {
		t.Fatalf("DotF32Turbo4Rotated mismatch: got=%v want=%v", gotDot, wantDot)
	}

	// Test 4: AxpyTurbo4Rotated parity
	gotOut := make([]float32, headDim)
	wantOut := make([]float32, headDim)
	AxpyTurbo4Rotated(gotOut, wantB, 0.375)
	scalarAxpy(wantOut, wantB, 0.375)
	for i := range gotOut {
		if math.Abs(float64(gotOut[i]-wantOut[i])) > 1e-2*math.Abs(float64(wantOut[i]))+1e-3 {
			t.Fatalf("AxpyTurbo4Rotated[%d] mismatch: got=%v want=%v", i, gotOut[i], wantOut[i])
		}
	}
	t.Logf("NEON vs Scalar parity OK: Quantize byte diffs=%d, Dot got=%.5f want=%.5f", mismatches, gotDot, wantDot)
}

func BenchmarkTurboQuant(b *testing.B) {
	const headDim = 128
	x := make([]float32, headDim)
	qRot := make([]float32, headDim)
	outRot := make([]float32, headDim)
	buf := make([]byte, (headDim/32)*Turbo4BlockBytes)
	for i := range x {
		x[i] = float32(i%17-8) * 0.25
		qRot[i] = float32(i%13-6) * 0.1
	}
	QuantizeTurbo4Row(x, buf)

	b.Run("QuantizeRow128", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			QuantizeTurbo4Row(x, buf)
		}
	})
	b.Run("DotRotated128", func(b *testing.B) {
		var sink float32
		for i := 0; i < b.N; i++ {
			sink += DotF32Turbo4Rotated(qRot, buf)
		}
		if sink == 123456789 {
			b.Fatal(sink)
		}
	})
	b.Run("AxpyRotated128", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			AxpyTurbo4Rotated(outRot, buf, 0.01)
		}
	})
	b.Run("ForwardRotate128", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			Turbo4ForwardRotate(qRot, x)
		}
	})
}
