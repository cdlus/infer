package kernel

import (
	"math"
	"math/rand"
	"testing"
)

func TestFusedKVAttentionParityAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(202612))

	for _, headDim := range []int{64, 128} {
		const (
			nKV   = 4
			count = 64
			kvH   = 2
		)
		scale := float32(1.0 / math.Sqrt(float64(headDim)))

		q := make([]float32, headDim)
		for i := range q {
			q[i] = float32(rng.NormFloat64())
		}
		probs := make([]float32, count)
		var pSum float32
		for i := range probs {
			if i%5 == 0 {
				probs[i] = 0 // exercise exact zero-prob skip!
			} else {
				probs[i] = float32(rng.Float64())
				pSum += probs[i]
			}
		}
		for i := range probs {
			probs[i] /= pSum
		}

		// 1. Q8_0 KV Cache (SDOT Scores + Strided WeightedSum)
		q8HeadB := (headDim / 32) * 36
		q8Stride := nKV * q8HeadB
		kQ8 := make([]byte, count*q8Stride)
		vQ8 := make([]byte, count*q8Stride)
		tmp := make([]float32, headDim)
		for pos := 0; pos < count; pos++ {
			off := pos*q8Stride + kvH*q8HeadB
			for i := range tmp {
				tmp[i] = float32(rng.NormFloat64())
			}
			QuantizeQ8KVRow(tmp, kQ8[off:off+q8HeadB])
			for i := range tmp {
				tmp[i] = float32(rng.NormFloat64())
			}
			QuantizeQ8KVRow(tmp, vQ8[off:off+q8HeadB])
		}

		gotS := make([]float32, count)
		wantS := make([]float32, count)
		ScoresQ8KV(q, kQ8[kvH*q8HeadB:], q8Stride, headDim, count, scale, gotS)
		for pos := 0; pos < count; pos++ {
			off := pos*q8Stride + kvH*q8HeadB
			wantS[pos] = DotF32Q8KV(q, kQ8[off:off+q8HeadB]) * scale
		}
		var maxDiff float64
		for i := range gotS {
			d := math.Abs(float64(gotS[i] - wantS[i]))
			if math.IsNaN(d) || d > maxDiff {
				maxDiff = d
			}
		}
		// Q8_0 query quantization introduces tiny ~0.02 max score diff vs F32 query
		if !(maxDiff <= 0.05) {
			t.Fatalf("headDim=%d ScoresQ8KV SDOT maxDiff=%.5f too high (got[0]=%v want[0]=%v)", headDim, maxDiff, gotS[0], wantS[0])
		}

		gotV := make([]float32, headDim)
		wantV := make([]float32, headDim)
		WeightedSumQ8KV(probs, vQ8[kvH*q8HeadB:], q8Stride, headDim, count, gotV)
		for pos := 0; pos < count; pos++ {
			if probs[pos] != 0 {
				off := pos*q8Stride + kvH*q8HeadB
				AxpyQ8KV(wantV, vQ8[off:off+q8HeadB], probs[pos])
			}
		}
		for i := range gotV {
			if d := math.Abs(float64(gotV[i] - wantV[i])); d > 1e-4 {
				t.Fatalf("headDim=%d WeightedSumQ8KV[%d] mismatch: got=%v want=%v", headDim, i, gotV[i], wantV[i])
			}
		}

		// 2. F16 KV Cache (FEAT_FHM FMLAL/FMLAL2 Scores + Strided WeightedSum)
		f16Stride := nKV * headDim
		kF16 := make([]uint16, count*f16Stride)
		vF16 := make([]uint16, count*f16Stride)
		for pos := 0; pos < count; pos++ {
			off := pos*f16Stride + kvH*headDim
			for i := range tmp {
				tmp[i] = float32(rng.NormFloat64())
			}
			F32ToF16Slice(tmp, kF16[off:off+headDim])
			for i := range tmp {
				tmp[i] = float32(rng.NormFloat64())
			}
			F32ToF16Slice(tmp, vF16[off:off+headDim])
		}
		ScoresF16KV(q, kF16[kvH*headDim:], f16Stride, headDim, count, scale, gotS)
		for pos := 0; pos < count; pos++ {
			off := pos*f16Stride + kvH*headDim
			wantS[pos] = DotF16F32(q, kF16[off:off+headDim]) * scale
		}
		maxDiff = 0
		for i := range gotS {
			d := math.Abs(float64(gotS[i] - wantS[i]))
			if math.IsNaN(d) || d > maxDiff {
				maxDiff = d
			}
		}
		if !(maxDiff <= 0.01) {
			t.Fatalf("headDim=%d ScoresF16KV FHM maxDiff=%.5f too high (got[0]=%v want[0]=%v)", headDim, maxDiff, gotS[0], wantS[0])
		}

		clear(gotV)
		clear(wantV)
		WeightedSumF16KV(probs, vF16[kvH*headDim:], f16Stride, headDim, count, gotV)
		for pos := 0; pos < count; pos++ {
			if probs[pos] != 0 {
				off := pos*f16Stride + kvH*headDim
				AxpyF16(wantV, vF16[off:off+headDim], probs[pos])
			}
		}
		for i := range gotV {
			if d := math.Abs(float64(gotV[i] - wantV[i])); d > 1e-4 {
				t.Fatalf("headDim=%d WeightedSumF16KV[%d] mismatch: got=%v want=%v", headDim, i, gotV[i], wantV[i])
			}
		}

		// 3. TurboQuant-4 KV Cache (TBL2 + FEAT_FHM FMLAL/FMLAL2 Scores + Strided WeightedSum)
		t4HeadB := (headDim / 32) * Turbo4BlockBytes
		t4Stride := nKV * t4HeadB
		kT4 := make([]byte, count*t4Stride)
		vT4 := make([]byte, count*t4Stride)
		for pos := 0; pos < count; pos++ {
			off := pos*t4Stride + kvH*t4HeadB
			for i := range tmp {
				tmp[i] = float32(rng.NormFloat64())
			}
			QuantizeTurbo4Row(tmp, kT4[off:off+t4HeadB])
			for i := range tmp {
				tmp[i] = float32(rng.NormFloat64())
			}
			QuantizeTurbo4Row(tmp, vT4[off:off+t4HeadB])
		}
		qRot := make([]float32, headDim)
		Turbo4ForwardRotate(qRot, q)
		ScoresTurbo4KV(qRot, kT4[kvH*t4HeadB:], t4Stride, headDim, count, scale, gotS)
		for pos := 0; pos < count; pos++ {
			off := pos*t4Stride + kvH*t4HeadB
			wantS[pos] = DotF32Turbo4Rotated(qRot, kT4[off:off+t4HeadB]) * scale
		}
		maxDiff = 0
		for i := range gotS {
			d := math.Abs(float64(gotS[i] - wantS[i]))
			if math.IsNaN(d) || d > maxDiff {
				maxDiff = d
			}
		}
		if !(maxDiff <= 0.01) {
			t.Fatalf("headDim=%d ScoresTurbo4KV FHM maxDiff=%.5f too high (got[0]=%v want[0]=%v)", headDim, maxDiff, gotS[0], wantS[0])
		}

		clear(gotV)
		clear(wantV)
		WeightedSumTurbo4KV(probs, vT4[kvH*t4HeadB:], t4Stride, headDim, count, gotV)
		for pos := 0; pos < count; pos++ {
			if probs[pos] != 0 {
				off := pos*t4Stride + kvH*t4HeadB
				AxpyTurbo4Rotated(wantV, vT4[off:off+t4HeadB], probs[pos])
			}
		}
		for i := range gotV {
			if d := math.Abs(float64(gotV[i] - wantV[i])); d > 1e-4 {
				t.Fatalf("headDim=%d WeightedSumTurbo4KV[%d] mismatch: got=%v want=%v", headDim, i, gotV[i], wantV[i])
			}
		}

		// 4. Zero-alloc proof across all 6 fused kernels!
		if a := testing.AllocsPerRun(200, func() { ScoresQ8KV(q, kQ8[kvH*q8HeadB:], q8Stride, headDim, count, scale, gotS) }); a != 0 {
			t.Fatalf("ScoresQ8KV allocated %v", a)
		}
		if a := testing.AllocsPerRun(200, func() { WeightedSumQ8KV(probs, vQ8[kvH*q8HeadB:], q8Stride, headDim, count, gotV) }); a != 0 {
			t.Fatalf("WeightedSumQ8KV allocated %v", a)
		}
		if a := testing.AllocsPerRun(200, func() { ScoresF16KV(q, kF16[kvH*headDim:], f16Stride, headDim, count, scale, gotS) }); a != 0 {
			t.Fatalf("ScoresF16KV allocated %v", a)
		}
		if a := testing.AllocsPerRun(200, func() { WeightedSumF16KV(probs, vF16[kvH*headDim:], f16Stride, headDim, count, gotV) }); a != 0 {
			t.Fatalf("WeightedSumF16KV allocated %v", a)
		}
		if a := testing.AllocsPerRun(200, func() { ScoresTurbo4KV(qRot, kT4[kvH*t4HeadB:], t4Stride, headDim, count, scale, gotS) }); a != 0 {
			t.Fatalf("ScoresTurbo4KV allocated %v", a)
		}
		if a := testing.AllocsPerRun(200, func() { WeightedSumTurbo4KV(probs, vT4[kvH*t4HeadB:], t4Stride, headDim, count, gotV) }); a != 0 {
			t.Fatalf("WeightedSumTurbo4KV allocated %v", a)
		}
	}
}

func BenchmarkFusedKVAttention4K(b *testing.B) {
	const (
		headDim = 128
		nKV     = 8
		seqLen  = 4096
	)
	q := make([]float32, headDim)
	qRot := make([]float32, headDim)
	dst := make([]float32, seqLen)
	probs := make([]float32, seqLen)
	out := make([]float32, headDim)
	for i := range q {
		q[i] = float32(i%11-5) * 0.1
	}
	Turbo4ForwardRotate(qRot, q)
	// Realistic long-context sparse softmax: ~5% non-zero weights
	for i := range probs {
		if i%20 == 0 {
			probs[i] = 0.005
		}
	}

	q8HeadB := (headDim / 32) * 36
	q8Stride := nKV * q8HeadB
	kQ8 := make([]byte, seqLen*q8Stride)
	t4HeadB := (headDim / 32) * Turbo4BlockBytes
	t4Stride := nKV * t4HeadB
	kT4 := make([]byte, seqLen*t4Stride)
	f16Stride := nKV * headDim
	kF16 := make([]uint16, seqLen*f16Stride)

	b.Run("ScoresQ8_SDOT_4K", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			ScoresQ8KV(q, kQ8, q8Stride, headDim, seqLen, 0.088, dst)
		}
	})
	b.Run("ScoresQ8_OldLoop_4K", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			off := 0
			for t := 0; t < seqLen; t++ {
				dst[t] = DotF32Q8KV(q, kQ8[off:off+q8HeadB]) * 0.088
				off += q8Stride
			}
		}
	})
	b.Run("ScoresF16_FHM_4K", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			ScoresF16KV(q, kF16, f16Stride, headDim, seqLen, 0.088, dst)
		}
	})
	b.Run("ScoresF16_OldLoop_4K", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			off := 0
			for t := 0; t < seqLen; t++ {
				dst[t] = DotF16F32(q, kF16[off:off+headDim]) * 0.088
				off += f16Stride
			}
		}
	})
	b.Run("ScoresTurbo4_FHM_4K", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			ScoresTurbo4KV(qRot, kT4, t4Stride, headDim, seqLen, 0.088, dst)
		}
	})
	b.Run("ScoresTurbo4_OldLoop_4K", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			off := 0
			for t := 0; t < seqLen; t++ {
				dst[t] = DotF32Turbo4Rotated(qRot, kT4[off:off+t4HeadB]) * 0.088
				off += t4Stride
			}
		}
	})
	b.Run("WeightedSumQ8_4K", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			WeightedSumQ8KV(probs, kQ8, q8Stride, headDim, seqLen, out)
		}
	})
	b.Run("WeightedSumTurbo4_4K", func(b *testing.B) {
		for i := 0; i < b.N; i++ {
			WeightedSumTurbo4KV(probs, kT4, t4Stride, headDim, seqLen, out)
		}
	})
}
