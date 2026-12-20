package kernel

import (
	"math"
	"math/rand"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
)

func TestTMAC2BitAnd4BitParityAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(202625))
	const (
		M = 128
		K = 512
	)
	w := make([]float32, M*K)
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * 0.5
	}
	x := make([]float32, K)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}

	lut := make([]int8, (K/4)*16)
	sx := BuildTMACLUT(x, lut)

	// Exact scalar reference for 2-bit & 4-bit T-MAC
	p2, sc2 := PackTMAC2Bit(w, M, K)
	got2 := make([]float32, M)
	MatVecTMAC2Bit(p2, sc2, lut, sx, M, K, got2)

	// Reference using pure Go scalar loop
	ref2 := make([]float32, M)
	nTiles := M / 32
	nGroups := K / 4
	for tile := 0; tile < nTiles; tile++ {
		var acc0, acc1 [32]int32
		tb := tile * nGroups * 32
		for g := 0; g < nGroups; g++ {
			l := lut[g*16 : g*16+16]
			for i := 0; i < 16; i++ {
				b0 := p2[tb+g*32+i]
				b1 := p2[tb+g*32+16+i]
				acc0[i] += int32(l[b0&0xF])
				acc0[16+i] += int32(l[b0>>4])
				acc1[i] += int32(l[b1&0xF])
				acc1[16+i] += int32(l[b1>>4])
			}
		}
		for i := 0; i < 32; i++ {
			ref2[tile*32+i] = float32(acc0[i]+2*acc1[i]) * sc2[tile*32+i] * sx
		}
	}
	for i := 0; i < M; i++ {
		if d := math.Abs(float64(got2[i] - ref2[i])); d > 1e-4 {
			t.Fatalf("TMAC2Bit row %d mismatch: got=%v want=%v diff=%v", i, got2[i], ref2[i], d)
		}
	}

	p4, sc4 := PackTMAC4Bit(w, M, K)
	got4 := make([]float32, M)
	MatVecTMAC4Bit(p4, sc4, lut, sx, M, K, got4)

	ref4 := make([]float32, M)
	for tile := 0; tile < nTiles; tile++ {
		var a0, a1, a2, a3 [32]int32
		tb := tile * nGroups * 64
		for g := 0; g < nGroups; g++ {
			l := lut[g*16 : g*16+16]
			gb := tb + g*64
			for i := 0; i < 16; i++ {
				b0, b1, b2, b3 := p4[gb+i], p4[gb+16+i], p4[gb+32+i], p4[gb+48+i]
				a0[i] += int32(l[b0&0xF])
				a0[16+i] += int32(l[b0>>4])
				a1[i] += int32(l[b1&0xF])
				a1[16+i] += int32(l[b1>>4])
				a2[i] += int32(l[b2&0xF])
				a2[16+i] += int32(l[b2>>4])
				a3[i] += int32(l[b3&0xF])
				a3[16+i] += int32(l[b3>>4])
			}
		}
		for i := 0; i < 32; i++ {
			ref4[tile*32+i] = float32(a0[i]+2*a1[i]+4*a2[i]+8*a3[i]) * sc4[tile*32+i] * sx
		}
	}
	for i := 0; i < M; i++ {
		if d := math.Abs(float64(got4[i] - ref4[i])); d > 1e-3 {
			t.Fatalf("TMAC4Bit row %d mismatch: got=%v want=%v diff=%v", i, got4[i], ref4[i], d)
		}
	}

	// Verify FP32 cosine similarity of 4-bit & 2-bit T-MAC vs exact FP32 W*x
	exact := make([]float32, M)
	for r := 0; r < M; r++ {
		var s float32
		for k := 0; k < K; k++ {
			s += w[r*K+k] * x[k]
		}
		exact[r] = s
	}
	cosSim := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		return dot / (math.Sqrt(na) * math.Sqrt(nb))
	}
	t.Logf("T-MAC Cosine vs Exact FP32: 4-bit=%.5f | 2-bit=%.5f", cosSim(exact, got4), cosSim(exact, got2))

	// Zero-allocation proof!
	if a := testing.AllocsPerRun(50, func() {
		sx = BuildTMACLUT(x, lut)
		MatVecTMAC2Bit(p2, sc2, lut, sx, M, K, got2)
	}); a != 0 {
		t.Fatalf("TMAC2Bit allocated %v/op, want 0", a)
	}
	if a := testing.AllocsPerRun(50, func() {
		sx = BuildTMACLUT(x, lut)
		MatVecTMAC4Bit(p4, sc4, lut, sx, M, K, got4)
	}); a != 0 {
		t.Fatalf("TMAC4Bit allocated %v/op, want 0", a)
	}
}

// BenchmarkTMACvsSDOTARM64 compares EuroSys 2025 T-MAC (2-bit & 4-bit NEON TBL)
// against our fastest Q4_0 & Q8_0 SDOT kernels on a realistic 2048x2048 LLM projection!
func BenchmarkTMACvsSDOTARM64(b *testing.B) {
	const (
		M = 2048
		K = 2048
	)
	rng := rand.New(rand.NewSource(42))
	w := make([]float32, M*K)
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * 0.5
	}
	x := make([]float32, K)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	out := make([]float32, M)
	lut := make([]int8, (K/4)*16)

	p2, sc2 := PackTMAC2Bit(w, M, K)
	p4, sc4 := PackTMAC4Bit(w, M, K)

	// Also build Q4_0 and Q8_0 matrices of the exact same 2048x2048 shape for apples-to-apples comparison!
	q4RB := gguf.TypeQ4_0.RowBytes(K)
	wQ4 := make([]byte, M*q4RB)
	q8RB := gguf.TypeQ8_0.RowBytes(K)
	wQ8 := make([]byte, M*q8RB)
	for r := 0; r < M; r++ {
		QuantizeQ8_0(w[r*K:(r+1)*K], wQ8[r*q8RB:(r+1)*q8RB])
	}
	xQ8 := make([]byte, (K/32)*Q8_0BlockBytes)
	QuantizeQ8_0(x, xQ8)

	b.Run("TMAC_2Bit_TBL", func(b *testing.B) {
		b.SetBytes(int64(len(p2)))
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			sx := BuildTMACLUT(x, lut)
			MatVecTMAC2Bit(p2, sc2, lut, sx, M, K, out)
		}
	})
	b.Run("TMAC_4Bit_TBL", func(b *testing.B) {
		b.SetBytes(int64(len(p4)))
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			sx := BuildTMACLUT(x, lut)
			MatVecTMAC4Bit(p4, sc4, lut, sx, M, K, out)
		}
	})
	q4Tile := DefaultKernelFor(gguf.TypeQ4_0, K)
	q8Tile := DefaultKernelFor(gguf.TypeQ8_0, K)
	b.Run("Q4_0_"+q4Tile.Name, func(b *testing.B) {
		b.SetBytes(int64(len(wQ4)))
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			QuantizeQ8_0(x, xQ8)
			for r := 0; r < M; r += q4Tile.NR {
				q4Tile.Fn(wQ4[r*q4RB:], q4RB, x, xQ8, K, out[r:], q4Tile.NR)
			}
		}
	})
	b.Run("Q8_0_"+q8Tile.Name, func(b *testing.B) {
		b.SetBytes(int64(len(wQ8)))
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			QuantizeQ8_0(x, xQ8)
			for r := 0; r < M; r += q8Tile.NR {
				q8Tile.Fn(wQ8[r*q8RB:], q8RB, x, xQ8, K, out[r:], q8Tile.NR)
			}
		}
	})
}
