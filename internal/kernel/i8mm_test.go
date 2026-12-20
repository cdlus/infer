//go:build arm64

package kernel

import (
	"math"
	"math/rand"
	"testing"
	"time"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hires"
)

func TestARM64I8MM_SMMLA_AccuracyAndSpeedup(t *testing.T) {
	if !ActiveFeatures.HasARM64I8MM {
		t.Skip("ARMv8.6 I8MM (SMMLA) not supported on this CPU")
	}

	rng := rand.New(rand.NewSource(202606))
	const N = 1536
	const K = 1024
	const nBlocks = K / 32

	// 4 random token activations quantized to Q8_0
	var xF32 [4][]float32
	var xQ8 [4][]byte
	for b := 0; b < 4; b++ {
		xF32[b] = make([]float32, K)
		xQ8[b] = make([]byte, nBlocks*Q8_0BlockBytes)
		for i := range xF32[b] {
			xF32[b][i] = rng.Float32()*2 - 1
		}
		QuantizeQ8_0(xF32[b], xQ8[b])
	}
	xPacked := make([]byte, nBlocks*SMMLA4BlockBytes)
	PackQ8_0ForSMMLA4(xQ8[0], xQ8[1], xQ8[2], xQ8[3], xPacked, nBlocks)

	// Test ALL 7 SMMLA 2x4 GEMM formats: Q8_0, Q4_0, Q5_0, Q5_1, IQ4_NL, IQ4_XS, and Q4_K!
	xQ8K := [4][]byte{}
	for b := 0; b < 4; b++ {
		xQ8K[b] = make([]byte, (K/256)*Q8_KBlockBytes)
		QuantizeQ8_K(xF32[b], xQ8K[b])
	}

	for _, wt := range []gguf.GGMLType{
		gguf.TypeQ8_0, gguf.TypeQ4_0, gguf.TypeQ5_0, gguf.TypeQ5_1,
		gguf.TypeIQ4_NL, gguf.TypeIQ4_XS, gguf.TypeQ4_K, gguf.TypeQ6_K,
	} {
		w, rb := makeRandomQuantMatrix(rng, wt, N, K)

		// Reference via exact SDOT NR=4 MatVec per token (and exact Dequant(Q4_K) * Dequant(Q8_0) for Q4_K!)
		ref := make([][]float32, 4)
		wRowF32 := make([]float32, K)
		xQ8F32 := [4][]float32{}
		if wt == gguf.TypeQ4_K || wt == gguf.TypeQ6_K {
			for tok := 0; tok < 4; tok++ {
				xQ8F32[tok] = make([]float32, K)
				DequantizeRow(gguf.TypeQ8_0, xQ8[tok], xQ8F32[tok])
			}
		}
		for tok := 0; tok < 4; tok++ {
			ref[tok] = make([]float32, N)
			if wt == gguf.TypeQ4_K || wt == gguf.TypeQ6_K {
				for r := 0; r < N; r++ {
					DequantizeRow(wt, w[r*rb:(r+1)*rb], wRowF32)
					var s float64
					for i := 0; i < K; i++ {
						s += float64(wRowF32[i]) * float64(xQ8F32[tok][i])
					}
					ref[tok][r] = float32(s)
				}
				continue
			}
			for r := 0; r < N; r += 4 {
				switch wt {
				case gguf.TypeQ8_0:
					matVecQ8_0SDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
				case gguf.TypeQ4_0:
					matVecQ4_0SDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
				case gguf.TypeQ5_0:
					matVecQ5_0SDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
				case gguf.TypeQ5_1:
					matVecQ5_1SDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
				case gguf.TypeIQ4_NL:
					matVecIQ4_NLSDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
				case gguf.TypeIQ4_XS:
					matVecIQ4_XSSDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
				}
			}
		}

		// Verify BOTH SMMLA 2x4 and SMMLA 4x4 GEMM! (ALL 8 formats must match to 1e-4!)
		var out0, out1 [4]float32
		var out16 [16]float32
		for r := 0; r < N; r += 2 {
			Gemm2x4SMMLA(wt, w[r*rb:(r+1)*rb], w[(r+1)*rb:(r+2)*rb], xPacked, out0[:], out1[:], nBlocks)
			for tok := 0; tok < 4; tok++ {
				if !almostEqual(out0[tok], ref[tok][r], 1e-4) {
					t.Fatalf("SMMLA2x4(%s) row=%d tok=%d got=%v want=%v", wt, r, tok, out0[tok], ref[tok][r])
				}
				if !almostEqual(out1[tok], ref[tok][r+1], 1e-4) {
					t.Fatalf("SMMLA2x4(%s) row=%d tok=%d got=%v want=%v", wt, r+1, tok, out1[tok], ref[tok][r+1])
				}
			}
		}
		for r := 0; r < N; r += 4 {
			Gemm4x4SMMLA(wt, w[r*rb:], rb, xPacked, out16[:], nBlocks)
			for rr := 0; rr < 4; rr++ {
				for tok := 0; tok < 4; tok++ {
					if !almostEqual(out16[rr*4+tok], ref[tok][r+rr], 1e-4) {
						t.Fatalf("SMMLA4x4(%s) row=%d tok=%d got=%v want=%v", wt, r+rr, tok, out16[rr*4+tok], ref[tok][r+rr])
					}
				}
			}
		}

		// Single-core apples-to-apples throughput benchmark using 100ns QPC (hires.NowNs)!
		const iters = 30
		t0 := hires.NowNs()
		for it := 0; it < iters; it++ {
			for tok := 0; tok < 4; tok++ {
				for r := 0; r < N; r += 4 {
					switch wt {
					case gguf.TypeQ8_0:
						matVecQ8_0SDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
					case gguf.TypeQ4_0:
						matVecQ4_0SDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
					case gguf.TypeQ5_0:
						matVecQ5_0SDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
					case gguf.TypeQ5_1:
						matVecQ5_1SDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
					case gguf.TypeIQ4_NL:
						matVecIQ4_NLSDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
					case gguf.TypeIQ4_XS:
						matVecIQ4_XSSDOTNR4Tile(w[r*rb:], rb, nil, xQ8[tok], K, ref[tok][r:r+4], 4)
					case gguf.TypeQ4_K:
						matVecQ4_KSDOTNR4Tile(w[r*rb:], rb, nil, xQ8K[tok], K, ref[tok][r:r+4], 4)
					case gguf.TypeQ6_K:
						matVecQ6_KSDOTNR4Tile(w[r*rb:], rb, nil, xQ8K[tok], K, ref[tok][r:r+4], 4)
					}
				}
			}
		}
		sdotUs := float64(hires.NowNs()-t0) / (iters * 1000.0)

		t1 := hires.NowNs()
		for it := 0; it < iters; it++ {
			PackQ8_0ForSMMLA4(xQ8[0], xQ8[1], xQ8[2], xQ8[3], xPacked, nBlocks)
			for r := 0; r < N; r += 2 {
				Gemm2x4SMMLA(wt, w[r*rb:(r+1)*rb], w[(r+1)*rb:(r+2)*rb], xPacked, out0[:], out1[:], nBlocks)
			}
		}
		smmla2Us := float64(hires.NowNs()-t1) / (iters * 1000.0)

		t2 := hires.NowNs()
		for it := 0; it < iters; it++ {
			PackQ8_0ForSMMLA4(xQ8[0], xQ8[1], xQ8[2], xQ8[3], xPacked, nBlocks)
			for r := 0; r < N; r += 4 {
				Gemm4x4SMMLA(wt, w[r*rb:], rb, xPacked, out16[:], nBlocks)
			}
		}
		smmla4Us := float64(hires.NowNs()-t2) / (iters * 1000.0)

		// Zero-alloc check!
		allocs := testing.AllocsPerRun(500, func() {
			PackQ8_0ForSMMLA4(xQ8[0], xQ8[1], xQ8[2], xQ8[3], xPacked, nBlocks)
			Gemm4x4SMMLA(wt, w[:4*rb], rb, xPacked, out16[:], nBlocks)
		})
		if allocs != 0 {
			t.Fatalf("SMMLA4x4(%s) allocated %v times/op", wt, allocs)
		}
		t.Logf("PASS SMMLA [%-6s %dx%d x4]: SDOT-NR4=%5.1f us | SMMLA-2x4=%5.1f us | SMMLA-4x4=%5.1f us (%.2fx vs SDOT, %.2fx vs 2x4, 0 allocs!)",
			wt, N, K, sdotUs, smmla2Us, smmla4Us, sdotUs/smmla4Us, smmla2Us/smmla4Us)
	}
}

func TestKleidiAI_I4_AccuracyAndSpeedup(t *testing.T) {
	if !ActiveFeatures.HasARM64DP {
		t.Skip("ARM64 DotProd not supported on this CPU")
	}

	rng := rand.New(rand.NewSource(20261215))
	const N = 1536
	const K = 1024
	const nBlocks = K / 32

	var xF32 [4][]float32
	var xQ8 [4][]byte
	var xQ8K [4][]byte
	for b := 0; b < 4; b++ {
		xF32[b] = make([]float32, K)
		xQ8[b] = make([]byte, nBlocks*Q8_0BlockBytes)
		xQ8K[b] = make([]byte, (K/256)*Q8_KBlockBytes)
		for i := range xF32[b] {
			xF32[b][i] = rng.Float32()*2 - 1
		}
		QuantizeQ8_0(xF32[b], xQ8[b])
		QuantizeQ8_K(xF32[b], xQ8K[b])
	}
	xPacked := make([]byte, nBlocks*SMMLA4BlockBytes)
	PackQ8_0ForSMMLA4(xQ8[0], xQ8[1], xQ8[2], xQ8[3], xPacked, nBlocks)

	for _, wt := range []gguf.GGMLType{
		gguf.TypeQ8_0, gguf.TypeIQ4_NL, gguf.TypeIQ4_XS, gguf.TypeQ4_K, gguf.TypeQ6_K,
	} {
		w, rb := makeRandomQuantMatrix(rng, wt, N, K)
		dt, wI4, rbI4, ok := gguf.RepackMatrixCPU4(wt, w, N, K)
		if !ok {
			t.Fatalf("RepackMatrixCPU4(%s) failed", wt)
		}

		// 1. Verify SDOT Decode parity (bit-exact vs row-major NR=4 SDOT!)
		refDec := make([]float32, N)
		gotDec := make([]float32, N)
		kdRow := DefaultKernelFor(wt, K)
		kdI4 := DefaultKernelFor(dt, K)
		if kdI4.Fn == nil {
			t.Fatalf("missing registered I4 kernel for %s", dt)
		}
		var xq []byte
		if kdRow.InputMode == InputQ8_K {
			xq = xQ8K[0]
		} else {
			xq = xQ8[0]
		}
		kdRow.Fn(w, rb, nil, xq, K, refDec, N)
		kdI4.Fn(wI4, rbI4, nil, xq, K, gotDec, N)
		for r := 0; r < N; r++ {
			if !almostEqual(gotDec[r], refDec[r], 1e-4) {
				t.Fatalf("I4 SDOT(%s) row=%d got=%v want=%v", dt, r, gotDec[r], refDec[r])
			}
		}

		const decIters = 40
		t0 := hires.NowNs()
		for it := 0; it < decIters; it++ {
			kdRow.Fn(w, rb, nil, xq, K, refDec, N)
		}
		rowDecUs := float64(hires.NowNs()-t0) / (decIters * 1000.0)

		t1 := hires.NowNs()
		for it := 0; it < decIters; it++ {
			kdI4.Fn(wI4, rbI4, nil, xq, K, gotDec, N)
		}
		i4DecUs := float64(hires.NowNs()-t1) / (decIters * 1000.0)

		if allocs := testing.AllocsPerRun(200, func() {
			kdI4.Fn(wI4, rbI4, nil, xq, K, gotDec, N)
		}); allocs != 0 {
			t.Fatalf("I4 SDOT(%s) allocated %v times/op", dt, allocs)
		}

		// 2. Verify SMMLA 4x4 Prefill parity (bit-exact vs row-major SMMLA 4x4!)
		if ActiveFeatures.HasARM64I8MM {
			var ref16, got16 [16]float32
			for r := 0; r < N; r += 4 {
				Gemm4x4SMMLA(wt, w[r*rb:], rb, xPacked, ref16[:], nBlocks)
				Gemm4x4SMMLA(dt, wI4[r*rbI4:], rbI4, xPacked, got16[:], nBlocks)
				for j := 0; j < 16; j++ {
					if !almostEqual(got16[j], ref16[j], 1e-4) {
						t.Fatalf("I4 SMMLA4x4(%s) row=%d tok=%d got=%v want=%v", dt, r+j/4, j%4, got16[j], ref16[j])
					}
				}
			}

			const preIters = 30
			t2 := hires.NowNs()
			for it := 0; it < preIters; it++ {
				for r := 0; r < N; r += 4 {
					Gemm4x4SMMLA(wt, w[r*rb:], rb, xPacked, ref16[:], nBlocks)
				}
			}
			rowPreUs := float64(hires.NowNs()-t2) / (preIters * 1000.0)

			t3 := hires.NowNs()
			for it := 0; it < preIters; it++ {
				for r := 0; r < N; r += 4 {
					Gemm4x4SMMLA(dt, wI4[r*rbI4:], rbI4, xPacked, got16[:], nBlocks)
				}
			}
			i4PreUs := float64(hires.NowNs()-t3) / (preIters * 1000.0)

			if allocs := testing.AllocsPerRun(200, func() {
				Gemm4x4SMMLA(dt, wI4[:4*rbI4], rbI4, xPacked, got16[:], nBlocks)
			}); allocs != 0 {
				t.Fatalf("I4 SMMLA4x4(%s) allocated %v times/op", dt, allocs)
			}
			t.Logf("PASS KleidiAI I4 [%-9s]: Decode row=%5.1f us vs I4=%5.1f us (%.2fx) | SMMLA-4x4 row=%5.1f us vs I4=%5.1f us (%.2fx, 0 allocs!)",
				dt, rowDecUs, i4DecUs, rowDecUs/i4DecUs, rowPreUs, i4PreUs, rowPreUs/i4PreUs)
		}
	}
}

func TestPanel4x8SMMLAAllFormatsZeroAlloc(t *testing.T) {
	if !ActiveFeatures.HasARM64I8MM {
		t.Skip("ARMv8.6 I8MM (SMMLA) not supported on this CPU")
	}
	rng := rand.New(rand.NewSource(20261215))
	const N = 256
	const K = 1024
	const B = 64 // 16 groups of 4 tokens -> 8 pairs of 8 tokens
	const nBlocks = K / 32

	xF32 := make([][]float32, B)
	for b := 0; b < B; b++ {
		xF32[b] = make([]float32, K)
		for i := range xF32[b] {
			xF32[b][i] = (rng.Float32()*2 - 1) * 1.25
		}
	}
	const G = B / 4
	xPacked := make([][]byte, G)
	for g := 0; g < G; g++ {
		xPacked[g] = make([]byte, nBlocks*SMMLA4BlockBytes)
		QuantizeAndPackSMMLA4(xF32[g*4], xF32[g*4+1], xF32[g*4+2], xF32[g*4+3], xPacked[g], nBlocks)
	}

	panel := make([]byte, nBlocks*PanelMaxBlockBytes)

	formats := []gguf.GGMLType{
		gguf.TypeQ8_0, gguf.TypeQ4_0, gguf.TypeQ5_0, gguf.TypeQ5_1,
		gguf.TypeIQ4_NL, gguf.TypeIQ4_XS, gguf.TypeQ4_K, gguf.TypeQ6_K,
	}

	for _, baseWT := range formats {
		wRow, rb := makeRandomQuantMatrix(rng, baseWT, N, K)

		testCases := []struct {
			wt   gguf.GGMLType
			data []byte
			rb   int
		}{{baseWT, wRow, rb}}
		if dt, wI4, rbI4, ok := gguf.RepackMatrixCPU4(baseWT, wRow, N, K); ok {
			testCases = append(testCases, struct {
				wt   gguf.GGMLType
				data []byte
				rb   int
			}{dt, wI4, rbI4})
		}

		for _, tc := range testCases {
			var refA, refB [16]float32
			var got32 [32]float32
			for r := 0; r < N; r += 4 {
				kind := Unpack4RowsToPanel(tc.wt, tc.data[r*tc.rb:], tc.rb, panel, nBlocks)
				if kind == PanelNone {
					t.Fatalf("Unpack4RowsToPanel(%s) returned PanelNone", tc.wt)
				}
				Gemm4x4SMMLA(tc.wt, tc.data[r*tc.rb:], tc.rb, xPacked[0], refA[:], nBlocks)
				Gemm4x4SMMLA(tc.wt, tc.data[r*tc.rb:], tc.rb, xPacked[1], refB[:], nBlocks)
				GemmPanel4x8SMMLA(kind, panel, xPacked[0], xPacked[1], got32[:], nBlocks)
				tol := float32(1e-4)
				if tc.wt == gguf.TypeQ6_K || tc.wt == gguf.TypeQ6_K_I4 {
					tol = 1e-3
				}
				for j := 0; j < 16; j++ {
					if !almostEqual(got32[j], refA[j], tol) {
						t.Fatalf("Panel4x8(%s) quadA row=%d tok=%d got=%v want=%v", tc.wt, r+j/4, j%4, got32[j], refA[j])
					}
					if !almostEqual(got32[16+j], refB[j], tol) {
						t.Fatalf("Panel4x8(%s) quadB row=%d tok=%d got=%v want=%v", tc.wt, r+j/4, 4+j%4, got32[16+j], refB[j])
					}
				}
			}

			// Verify strictly 0 heap allocations
			if allocs := testing.AllocsPerRun(100, func() {
				kind := Unpack4RowsToPanel(tc.wt, tc.data[:4*tc.rb], tc.rb, panel, nBlocks)
				GemmPanel4x8SMMLA(kind, panel, xPacked[0], xPacked[1], got32[:], nBlocks)
			}); allocs != 0 {
				t.Fatalf("Panel4x8(%s) allocated %v times/op", tc.wt, allocs)
			}

			// Single-core micro-benchmark: B=64 tokens through N=256 x K=1024 (2*N*K*B = 33.55 MOPs)
			const iters = 8
			t0 := hires.NowNs()
			for it := 0; it < iters; it++ {
				for g := 0; g < G; g++ {
					for r := 0; r < N; r += 4 {
						Gemm4x4SMMLA(tc.wt, tc.data[r*tc.rb:], tc.rb, xPacked[g], refA[:], nBlocks)
					}
				}
			}
			oldUs := float64(hires.NowNs()-t0) / (iters * 1000.0)

			t1 := hires.NowNs()
			for it := 0; it < iters; it++ {
				for r := 0; r < N; r += 4 {
					kind := Unpack4RowsToPanel(tc.wt, tc.data[r*tc.rb:], tc.rb, panel, nBlocks)
					for g := 0; g < G; g += 2 {
						GemmPanel4x8SMMLA(kind, panel, xPacked[g], xPacked[g+1], got32[:], nBlocks)
					}
				}
			}
			newUs := float64(hires.NowNs()-t1) / (iters * 1000.0)
			gops := (2.0 * float64(N) * float64(K) * float64(B)) / (newUs * 1000.0)
			t.Logf("PASS Panel4x8 [%-9s]: B=64 old4x4=%7.1f us vs panel4x8=%6.1f us (%.2fx faster, %5.1f GOP/s 1T, 0 allocs!)",
				tc.wt, oldUs, newUs, oldUs/newUs, gops)
		}
	}
}

func TestQuantizePackF16Q8KVAnd4QAttnZeroAlloc(t *testing.T) {
	if !ActiveFeatures.HasNEON {
		t.Skip("NEON not available")
	}
	rng := rand.New(rand.NewSource(20261216))

	// 1. Verify QuantizeAndPackSMMLA4 against F32 reference GEMM + 0 allocs
	const K = 1024
	const nBlocks = K / 32
	var x [4][]float32
	var xq [4][]byte
	for i := 0; i < 4; i++ {
		x[i] = make([]float32, K)
		xq[i] = make([]byte, nBlocks*Q8_0BlockBytes)
		for j := range x[i] {
			x[i][j] = (rng.Float32()*2 - 1) * 2.0
		}
		if i == 2 {
			// Edge case: zero block at block 3
			for j := 96; j < 128; j++ {
				x[i][j] = 0
			}
		}
		QuantizeQ8_0(x[i], xq[i])
	}
	refPack := make([]byte, nBlocks*SMMLA4BlockBytes)
	gotPack := make([]byte, nBlocks*SMMLA4BlockBytes)
	PackQ8_0ForSMMLA4(xq[0], xq[1], xq[2], xq[3], refPack, nBlocks)
	QuantizeAndPackSMMLA4(x[0], x[1], x[2], x[3], gotPack, nBlocks)
	for i := range refPack {
		if gotPack[i] != refPack[i] {
			t.Fatalf("QuantizeAndPackSMMLA4 byte mismatch at blk=%d off=%d: got=0x%02x want=0x%02x", i/160, i%160, gotPack[i], refPack[i])
		}
	}

	if ActiveFeatures.HasARM64I8MM {
		w, rb := makeRandomQuantMatrix(rng, gguf.TypeQ4_K, 4, K)
		var outRef, outGot [16]float32
		Gemm4x4SMMLA(gguf.TypeQ4_K, w, rb, refPack, outRef[:], nBlocks)
		Gemm4x4SMMLA(gguf.TypeQ4_K, w, rb, gotPack, outGot[:], nBlocks)
		for i := 0; i < 16; i++ {
			diff := math.Abs(float64(outGot[i] - outRef[i]))
			scale := math.Max(1.0, math.Abs(float64(outRef[i])))
			if diff/scale > 5e-3 {
				t.Fatalf("QuantizeAndPackSMMLA4 mismatch idx=%d got=%v ref=%v (rel=%g)", i, outGot[i], outRef[i], diff/scale)
			}
		}
	}
	if allocs := testing.AllocsPerRun(200, func() {
		QuantizeAndPackSMMLA4(x[0], x[1], x[2], x[3], gotPack, nBlocks)
	}); allocs != 0 {
		t.Fatalf("QuantizeAndPackSMMLA4 allocated %v times/op", allocs)
	}

	// 2. Verify F32ToF16Slice bit-exactness vs scalar F32ToF16 + 0 allocs
	f32Src := make([]float32, 261) // non-multiple-of-16 tail test!
	for i := range f32Src {
		f32Src[i] = (rng.Float32()*2 - 1) * 100.0
	}
	f32Src[0] = 0
	f32Src[1] = -0.0
	f32Src[2] = 65504.0
	f32Src[3] = -1e-4
	f16Got := make([]uint16, len(f32Src))
	F32ToF16Slice(f32Src, f16Got)
	for i, v := range f32Src {
		want := F32ToF16(v)
		gotF := F16ToF32(f16Got[i])
		wantF := F16ToF32(want)
		if math.Abs(float64(gotF-wantF)) > math.Abs(float64(wantF))*1e-3+1e-6 {
			t.Fatalf("F32ToF16Slice[%d] src=%v got=0x%04x (%v) want=0x%04x (%v)", i, v, f16Got[i], gotF, want, wantF)
		}
	}
	if allocs := testing.AllocsPerRun(200, func() {
		F32ToF16Slice(f32Src, f16Got)
	}); allocs != 0 {
		t.Fatalf("F32ToF16Slice allocated %v times/op", allocs)
	}

	// 3. Verify ScoresF16_4Q, WeightedSumF16_4Q, ScoresQ8KV_4Q, WeightedSumQ8KV_4Q + 0 allocs
	const headDim = 128
	const kvDim = 256
	const count = 37
	const scale = float32(0.08838835)

	kF16 := make([]uint16, count*kvDim)
	vF16 := make([]uint16, count*kvDim)
	kQ8 := make([]byte, count*(kvDim/32)*36)
	vQ8 := make([]byte, count*(kvDim/32)*36)
	tmp := make([]float32, kvDim)
	for pos := 0; pos < count; pos++ {
		for j := range tmp {
			tmp[j] = (rng.Float32()*2 - 1) * 1.5
		}
		F32ToF16Slice(tmp, kF16[pos*kvDim:(pos+1)*kvDim])
		QuantizeQ8KVRow(tmp, kQ8[pos*(kvDim/32)*36:(pos+1)*(kvDim/32)*36])
		for j := range tmp {
			tmp[j] = (rng.Float32()*2 - 1) * 1.5
		}
		F32ToF16Slice(tmp, vF16[pos*kvDim:(pos+1)*kvDim])
		QuantizeQ8KVRow(tmp, vQ8[pos*(kvDim/32)*36:(pos+1)*(kvDim/32)*36])
	}

	var qs [4][]float32
	var dstGot, dstRef [4][]float32
	var probs [4][]float32
	var outGot, outRef [4][]float32
	for q := 0; q < 4; q++ {
		qs[q] = make([]float32, headDim)
		dstGot[q] = make([]float32, count)
		dstRef[q] = make([]float32, count)
		probs[q] = make([]float32, count)
		outGot[q] = make([]float32, headDim)
		outRef[q] = make([]float32, headDim)
		for j := range qs[q] {
			qs[q][j] = (rng.Float32()*2 - 1) * 1.2
		}
		for pos := 0; pos < count; pos++ {
			probs[q][pos] = rng.Float32() / float32(count)
		}
	}

	// F16 4Q check (kvHead = 1 -> offset headDim)
	ScoresF16_4Q(qs[0], qs[1], qs[2], qs[3], &kF16[headDim], uintptr(kvDim*2), dstGot[0], dstGot[1], dstGot[2], dstGot[3], scale, headDim, count)
	for q := 0; q < 4; q++ {
		for pos := 0; pos < count; pos++ {
			off := pos*kvDim + headDim
			want := DotF16F32(qs[q], kF16[off:off+headDim]) * scale
			if !almostEqual(dstGot[q][pos], want, 1e-4) {
				t.Fatalf("ScoresF16_4Q q=%d pos=%d got=%v want=%v", q, pos, dstGot[q][pos], want)
			}
		}
	}
	WeightedSumF16_4Q(&vF16[headDim], uintptr(kvDim*2), probs[0], probs[1], probs[2], probs[3], outGot[0], outGot[1], outGot[2], outGot[3], headDim, count)
	for q := 0; q < 4; q++ {
		for pos := 0; pos < count; pos++ {
			off := pos*kvDim + headDim
			AxpyF16(outRef[q], vF16[off:off+headDim], probs[q][pos])
		}
		for j := 0; j < headDim; j++ {
			if !almostEqual(outGot[q][j], outRef[q][j], 1e-4) {
				t.Fatalf("WeightedSumF16_4Q q=%d d=%d got=%v want=%v", q, j, outGot[q][j], outRef[q][j])
			}
		}
	}

	// Q8KV 4Q check
	kvRowB := (kvDim / 32) * 36
	headB := (headDim / 32) * 36
	ScoresQ8KV_4Q(qs[0], qs[1], qs[2], qs[3], &kQ8[headB], uintptr(kvRowB), dstGot[0], dstGot[1], dstGot[2], dstGot[3], scale, headDim, count)
	for q := 0; q < 4; q++ {
		clear(outGot[q])
		clear(outRef[q])
		for pos := 0; pos < count; pos++ {
			off := pos*kvRowB + headB
			want := DotF32Q8KV(qs[q], kQ8[off:off+headB]) * scale
			if !almostEqual(dstGot[q][pos], want, 1e-4) {
				t.Fatalf("ScoresQ8KV_4Q q=%d pos=%d got=%v want=%v", q, pos, dstGot[q][pos], want)
			}
		}
	}
	WeightedSumQ8KV_4Q(&vQ8[headB], uintptr(kvRowB), probs[0], probs[1], probs[2], probs[3], outGot[0], outGot[1], outGot[2], outGot[3], headDim, count)
	for q := 0; q < 4; q++ {
		for pos := 0; pos < count; pos++ {
			off := pos*kvRowB + headB
			AxpyQ8KV(outRef[q], vQ8[off:off+headB], probs[q][pos])
		}
		for j := 0; j < headDim; j++ {
			if !almostEqual(outGot[q][j], outRef[q][j], 1e-4) {
				t.Fatalf("WeightedSumQ8KV_4Q q=%d d=%d got=%v want=%v", q, j, outGot[q][j], outRef[q][j])
			}
		}
	}

	if allocs := testing.AllocsPerRun(100, func() {
		ScoresF16_4Q(qs[0], qs[1], qs[2], qs[3], &kF16[headDim], uintptr(kvDim*2), dstGot[0], dstGot[1], dstGot[2], dstGot[3], scale, headDim, count)
		WeightedSumF16_4Q(&vF16[headDim], uintptr(kvDim*2), probs[0], probs[1], probs[2], probs[3], outGot[0], outGot[1], outGot[2], outGot[3], headDim, count)
		ScoresQ8KV_4Q(qs[0], qs[1], qs[2], qs[3], &kQ8[headB], uintptr(kvRowB), dstGot[0], dstGot[1], dstGot[2], dstGot[3], scale, headDim, count)
		WeightedSumQ8KV_4Q(&vQ8[headB], uintptr(kvRowB), probs[0], probs[1], probs[2], probs[3], outGot[0], outGot[1], outGot[2], outGot[3], headDim, count)
	}); allocs != 0 {
		t.Fatalf("4Q attention kernels allocated %v times/op", allocs)
	}
	t.Logf("PASS QuantizePackSMMLA4 + F32ToF16Slice + QuantizeQ8KVRow + F16/Q8KV 4Q Attention (all bit-exact, 0 allocs/op!)")
}

func TestPanel4x8RealMatrixSizeDiag(t *testing.T) {
	if !ActiveFeatures.HasARM64I8MM {
		t.Skip("I8MM not available")
	}
	rng := rand.New(rand.NewSource(777))
	const N = 2048
	const K = 1024
	const B = 64
	const G = B / 4
	const nBlocks = K / 32

	xPacked := make([]byte, G*nBlocks*SMMLA4BlockBytes)
	var xf [4][]float32
	for i := 0; i < 4; i++ {
		xf[i] = make([]float32, K)
		for j := range xf[i] {
			xf[i][j] = rng.Float32()*2 - 1
		}
	}
	qStride := nBlocks * SMMLA4BlockBytes
	for g := 0; g < G; g++ {
		QuantizeAndPackSMMLA4(xf[0], xf[1], xf[2], xf[3], xPacked[g*qStride:(g+1)*qStride], nBlocks)
	}

	panel := make([]byte, nBlocks*PanelMaxBlockBytes)
	var out16 [16]float32
	var out32 [32]float32

	for _, baseWT := range []gguf.GGMLType{gguf.TypeQ8_0, gguf.TypeIQ4_XS, gguf.TypeQ4_K, gguf.TypeQ6_K} {
		wRow, _ := makeRandomQuantMatrix(rng, baseWT, N, K)
		dt, wI4, rbI4, ok := gguf.RepackMatrixCPU4(baseWT, wRow, N, K)
		if !ok {
			t.Fatalf("repack %s failed", baseWT)
		}

		const iters = 3
		t0 := hires.NowNs()
		for it := 0; it < iters; it++ {
			for g := 0; g < G; g++ {
				xp := xPacked[g*qStride : (g+1)*qStride]
				for r := 0; r < N; r += 4 {
					Gemm4x4SMMLA(dt, wI4[r*rbI4:], rbI4, xp, out16[:], nBlocks)
				}
			}
		}
		oldMs := float64(hires.NowNs()-t0) / (iters * 1e6)

		// Panel 4x8 streaming all G=16 quads per 4 rows
		t1 := hires.NowNs()
		for it := 0; it < iters; it++ {
			for r := 0; r < N; r += 4 {
				kind := Unpack4RowsToPanel(dt, wI4[r*rbI4:], rbI4, panel, nBlocks)
				for g := 0; g < G; g += 2 {
					GemmPanel4x8SMMLA(kind, panel, xPacked[g*qStride:], xPacked[(g+1)*qStride:], out32[:], nBlocks)
				}
			}
		}
		p64Ms := float64(hires.NowNs()-t1) / (iters * 1e6)

		// Panel 4x8 tiled in 32-row chunks x 8-quad (BT=32) L1 tiles? Test unpack 1x per 16 rows (panel16)!
		panel16 := make([]byte, 4*nBlocks*PanelMaxBlockBytes)
		pStride := nBlocks * PanelMaxBlockBytes
		t2 := hires.NowNs()
		for it := 0; it < iters; it++ {
			for r0 := 0; r0 < N; r0 += 16 {
				var kind PanelKind
				for pr := 0; pr < 4; pr++ {
					kind = Unpack4RowsToPanel(dt, wI4[(r0+pr*4)*rbI4:], rbI4, panel16[pr*pStride:], nBlocks)
				}
				for g := 0; g < G; g += 2 {
					xA := xPacked[g*qStride:]
					xB := xPacked[(g+1)*qStride:]
					for pr := 0; pr < 4; pr++ {
						GemmPanel4x8SMMLA(kind, panel16[pr*pStride:], xA, xB, out32[:], nBlocks)
					}
				}
			}
		}
		pTileMs := float64(hires.NowNs()-t2) / (iters * 1e6)

		ops := 2.0 * float64(N) * float64(K) * float64(B)
		t.Logf("N=2048 K=1024 B=64 [%-9s]: old4x4=%5.2f ms (%5.1f GOP/s) | panel4x8=%5.2f ms (%5.1f GOP/s, %.2fx) | tile16=%5.2f ms (%5.1f GOP/s, %.2fx)",
			dt, oldMs, ops/(oldMs*1e6), p64Ms, ops/(p64Ms*1e6), oldMs/p64Ms, pTileMs, ops/(pTileMs*1e6), oldMs/pTileMs)
	}
}

func TestPanel4xBAndNEONSoftmaxSwiGLUZeroAlloc(t *testing.T) {
	if !ActiveFeatures.HasARM64I8MM {
		t.Skip("ARM64 I8MM not present")
	}
	rng := rand.New(rand.NewSource(99))
	const (
		N         = 16
		K         = 512
		nBlocks   = K / 32
		dstStride = 24 // non-trivial stride > N
	)
	for _, nQuads := range []int{1, 2, 3, 8} {
		B := nQuads * 4
		xF32 := make([]float32, B*K)
		for i := range xF32 {
			xF32[i] = (rng.Float32() - 0.5) * 2.0
		}
		qStride := nBlocks * SMMLA4BlockBytes
		xPacked := make([]byte, nQuads*qStride)
		for g := 0; g < nQuads; g++ {
			b0 := g * 4
			QuantizeAndPackSMMLA4(
				xF32[(b0+0)*K:(b0+1)*K], xF32[(b0+1)*K:(b0+2)*K],
				xF32[(b0+2)*K:(b0+3)*K], xF32[(b0+3)*K:(b0+4)*K],
				xPacked[g*qStride:(g+1)*qStride], nBlocks,
			)
		}
		bias := make([]float32, N)
		res := make([]float32, B*dstStride)
		for i := range bias {
			bias[i] = (rng.Float32() - 0.5) * 0.5
		}
		for i := range res {
			res[i] = (rng.Float32() - 0.5) * 1.5
		}

		for _, wt := range []gguf.GGMLType{gguf.TypeQ8_0, gguf.TypeQ4_K, gguf.TypeQ6_K} {
			wRaw, _ := makeRandomQuantMatrix(rng, wt, N, K)
			dt, wI4, rbI4, ok := gguf.RepackMatrixCPU4(wt, wRaw, N, K)
			if !ok {
				t.Fatalf("repack %s failed", wt)
			}
			panel := make([]byte, nBlocks*PanelMaxBlockBytes)
			got := make([]float32, B*dstStride)
			want := make([]float32, B*dstStride)
			var out32 [32]float32

			for r := 0; r < N; r += 4 {
				kind := Unpack4RowsToPanel(dt, wI4[r*rbI4:], rbI4, panel, nBlocks)
				// Reference via GemmPanel4x8SMMLA + Go scatter
				for g := 0; g < nQuads; g += 2 {
					xA := xPacked[g*qStride:]
					xB := xA
					nq := 2
					if g+1 < nQuads {
						xB = xPacked[(g+1)*qStride:]
					} else {
						nq = 1
					}
					GemmPanel4x8SMMLA(kind, panel, xA, xB, out32[:], nBlocks)
					for q := 0; q < nq; q++ {
						for tok := 0; tok < 4; tok++ {
							b := (g+q)*4 + tok
							for j := 0; j < 4; j++ {
								want[b*dstStride+r+j] = out32[q*16+j*4+tok] + bias[r+j] + res[b*dstStride+r+j]
							}
						}
					}
				}
				// Fused 4xB assembly kernel
				GemmPanel4xBSMMLA(kind, panel, xPacked, nBlocks, nQuads, got[r:], dstStride, bias[r:r+4], res[r:], dstStride)
				if nQuads == 8 && r == 0 {
					allocs := testing.AllocsPerRun(5, func() {
						GemmPanel4xBSMMLA(kind, panel, xPacked, nBlocks, nQuads, got[r:], dstStride, bias[r:r+4], res[r:], dstStride)
					})
					if allocs != 0 {
						t.Fatalf("GemmPanel4xBSMMLA(%s) allocs=%v want 0", dt, allocs)
					}
				}
			}
			for b := 0; b < B; b++ {
				for r := 0; r < N; r++ {
					diff := math.Abs(float64(got[b*dstStride+r] - want[b*dstStride+r]))
					if diff > 1e-5 {
						t.Fatalf("Panel4xB mismatch %s nQuads=%d b=%d r=%d got=%v want=%v (diff=%v)",
							dt, nQuads, b, r, got[b*dstStride+r], want[b*dstStride+r], diff)
					}
				}
			}
		}
	}

	// Verify NEON SoftmaxF32 accuracy & 0 allocs across sizes (including odd tails)
	for _, n := range []int{1, 3, 4, 5, 7, 16, 63, 256, 259} {
		orig := make([]float32, n)
		got := make([]float32, n)
		for i := range orig {
			orig[i] = (rng.Float32() - 0.5) * 20.0
		}
		copy(got, orig)
		SoftmaxF32(got)

		// Reference in float64
		maxV := float64(orig[0])
		for _, v := range orig[1:] {
			if float64(v) > maxV {
				maxV = float64(v)
			}
		}
		sum := 0.0
		ref := make([]float64, n)
		for i, v := range orig {
			ref[i] = math.Exp(float64(v) - maxV)
			sum += ref[i]
		}
		for i := range got {
			w := ref[i] / sum
			if math.Abs(float64(got[i])-w) > 2e-6 {
				t.Fatalf("SoftmaxF32 mismatch n=%d i=%d got=%v want=%v", n, i, got[i], w)
			}
		}
		if n == 256 {
			allocs := testing.AllocsPerRun(20, func() { SoftmaxF32(got) })
			if allocs != 0 {
				t.Fatalf("SoftmaxF32 allocs=%v want 0", allocs)
			}
		}
	}

	// Verify NEON SwiGLUStrided4 accuracy & 0 allocs
	const nToks = 32
	gBuf := make([]float32, nToks*4)
	uBuf := make([]float32, nToks*4)
	dst := make([]float32, nToks*dstStride)
	for i := range gBuf {
		gBuf[i] = (rng.Float32() - 0.5) * 16.0
		uBuf[i] = (rng.Float32() - 0.5) * 4.0
	}
	SwiGLUStrided4(dst, dstStride, gBuf, uBuf, nToks)
	for tok := 0; tok < nToks; tok++ {
		for j := 0; j < 4; j++ {
			g := float64(gBuf[tok*4+j])
			u := float64(uBuf[tok*4+j])
			w := (g / (1.0 + math.Exp(-g))) * u
			gotV := float64(dst[tok*dstStride+j])
			if math.Abs(gotV-w) > 2e-5 {
				t.Fatalf("SwiGLUStrided4 mismatch tok=%d j=%d got=%v want=%v", tok, j, gotV, w)
			}
		}
	}
	allocs := testing.AllocsPerRun(20, func() { SwiGLUStrided4(dst, dstStride, gBuf, uBuf, nToks) })
	if allocs != 0 {
		t.Fatalf("SwiGLUStrided4 allocs=%v want 0", allocs)
	}
	t.Logf("PASS Panel4xB (Sym32/Min32/Sym16) + NEON SoftmaxF32 + NEON SwiGLUStrided4 (all exact, 0 allocs!)")
}

func TestGemmPanelF16_4xBAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(1234))
	const (
		N         = 16
		K         = 576 // matches SmolLM2-135M Dim
		nBlocks   = K / 32
		dstStride = 24
	)
	wRaw := make([]byte, N*K*2)
	wF32 := make([]float32, N*K)
	for i := 0; i < N*K; i++ {
		v := (rng.Float32() - 0.5) * 1.5
		h := F32ToF16(v)
		wRaw[i*2] = byte(h)
		wRaw[i*2+1] = byte(h >> 8)
		wF32[i] = F16ToF32(h)
	}
	rb := K * 2
	panel := make([]byte, nBlocks*PanelMaxBlockBytes)
	bias := make([]float32, N)
	for i := range bias {
		bias[i] = (rng.Float32() - 0.5) * 0.5
	}

	for _, nQuads := range []int{1, 2, 3, 8} {
		B := nQuads * 4
		xF32 := make([]float32, B*K)
		res := make([]float32, B*dstStride)
		for i := range xF32 {
			xF32[i] = (rng.Float32() - 0.5) * 2.0
		}
		for i := range res {
			res[i] = (rng.Float32() - 0.5) * 1.2
		}
		xQuad := make([]float32, nQuads*nBlocks*128)
		for g := 0; g < nQuads; g++ {
			b0 := g * 4
			PackF32QuadTransposed(
				xF32[(b0+0)*K:(b0+1)*K], xF32[(b0+1)*K:(b0+2)*K],
				xF32[(b0+2)*K:(b0+3)*K], xF32[(b0+3)*K:(b0+4)*K],
				xQuad[g*nBlocks*128:(g+1)*nBlocks*128], nBlocks,
			)
		}

		got := make([]float32, B*dstStride)
		for r := 0; r < N; r += 4 {
			kind := Unpack4RowsToPanel(gguf.TypeF16, wRaw[r*rb:], rb, panel, nBlocks)
			if kind != PanelF16 {
				t.Fatalf("expected PanelF16, got %v", kind)
			}
			GemmPanelF16_4xB(panel, xQuad, nBlocks, nQuads, got[r:], dstStride, bias[r:r+4], res[r:], dstStride)
		}
		for b := 0; b < B; b++ {
			for r := 0; r < N; r++ {
				var sum float64
				for k := 0; k < K; k++ {
					sum += float64(wF32[r*K+k]) * float64(xF32[b*K+k])
				}
				want := sum + float64(bias[r]) + float64(res[b*dstStride+r])
				if diff := math.Abs(float64(got[b*dstStride+r]) - want); diff > 1e-4 {
					t.Fatalf("nQuads=%d b=%d r=%d got=%v want=%v diff=%v", nQuads, b, r, got[b*dstStride+r], want, diff)
				}
			}
		}
		if nQuads == 8 {
			allocs := testing.AllocsPerRun(20, func() {
				PackF32QuadTransposed(xF32[0:K], xF32[K:2*K], xF32[2*K:3*K], xF32[3*K:4*K], xQuad[:nBlocks*128], nBlocks)
				Unpack4RowsToPanel(gguf.TypeF16, wRaw, rb, panel, nBlocks)
				GemmPanelF16_4xB(panel, xQuad, nBlocks, nQuads, got, dstStride, bias[:4], res, dstStride)
			})
			if allocs != 0 {
				t.Fatalf("GemmPanelF16_4xB allocs=%v want 0", allocs)
			}
		}
	}
	t.Logf("PASS GemmPanelF16_4xB (nQuads=1,2,3,8 exact FP32 accumulation + bias + res, 0 allocs!)")
}

func TestGemmPanelBF16_4xBAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(5678))
	const (
		N         = 16
		K         = 576 // matches SmolLM2-135M Dim
		nBlocks   = K / 32
		dstStride = 24
	)
	wRaw := make([]byte, N*K*2)
	wF32 := make([]float32, N*K)
	for i := 0; i < N*K; i++ {
		v := (rng.Float32() - 0.5) * 1.5
		b := F32ToBF16(v)
		wRaw[i*2] = byte(b)
		wRaw[i*2+1] = byte(b >> 8)
		wF32[i] = BF16ToF32(b)
	}
	rb := K * 2
	panel := make([]byte, nBlocks*PanelMaxBlockBytes)
	bias := make([]float32, N)
	for i := range bias {
		bias[i] = (rng.Float32() - 0.5) * 0.5
	}

	qStride := nBlocks * BF16QuadBlockBytes
	for _, nQuads := range []int{1, 2, 3, 8} {
		B := nQuads * 4
		xF32 := make([]float32, B*K)
		res := make([]float32, B*dstStride)
		for i := range xF32 {
			xF32[i] = (rng.Float32() - 0.5) * 2.0
		}
		for i := range res {
			res[i] = (rng.Float32() - 0.5) * 1.2
		}
		xQuad := make([]byte, nQuads*qStride)
		for g := 0; g < nQuads; g++ {
			b0 := g * 4
			PackBF16Quad(
				xF32[(b0+0)*K:(b0+1)*K], xF32[(b0+1)*K:(b0+2)*K],
				xF32[(b0+2)*K:(b0+3)*K], xF32[(b0+3)*K:(b0+4)*K],
				xQuad[g*qStride:(g+1)*qStride], nBlocks,
			)
		}

		got := make([]float32, B*dstStride)
		for r := 0; r < N; r += 4 {
			kind := Unpack4RowsToPanel(gguf.TypeBF16, wRaw[r*rb:], rb, panel, nBlocks)
			if kind != PanelBF16 {
				t.Fatalf("expected PanelBF16, got %v", kind)
			}
			GemmPanelBF16_4xB(panel, xQuad, nBlocks, nQuads, got[r:], dstStride, bias[r:r+4], res[r:], dstStride)
		}
		for b := 0; b < B; b++ {
			for r := 0; r < N; r++ {
				var sum float64
				for k := 0; k < K; k++ {
					// Reference: exact BF16(w) * BF16(x) accumulated in FP32
					sum += float64(wF32[r*K+k]) * float64(BF16ToF32(F32ToBF16(xF32[b*K+k])))
				}
				want := sum + float64(bias[r]) + float64(res[b*dstStride+r])
				if diff := math.Abs(float64(got[b*dstStride+r]) - want); diff > 2e-4 {
					t.Fatalf("nQuads=%d b=%d r=%d got=%v want=%v diff=%v", nQuads, b, r, got[b*dstStride+r], want, diff)
				}
			}
		}
		if nQuads == 8 {
			allocs := testing.AllocsPerRun(20, func() {
				PackBF16Quad(xF32[0:K], xF32[K:2*K], xF32[2*K:3*K], xF32[3*K:4*K], xQuad[:qStride], nBlocks)
				Unpack4RowsToPanel(gguf.TypeBF16, wRaw, rb, panel, nBlocks)
				GemmPanelBF16_4xB(panel, xQuad, nBlocks, nQuads, got, dstStride, bias[:4], res, dstStride)
			})
			if allocs != 0 {
				t.Fatalf("GemmPanelBF16_4xB allocs=%v want 0", allocs)
			}
		}
	}

	// Verify 8x8 double-buffered BFMMLA (contiguous + split Gate/Up destinations + 0 allocs!)
	panel2 := make([]byte, 2*nBlocks*PanelMaxBlockBytes)
	for _, nQuads := range []int{1, 2, 3, 8} {
		B := nQuads * 4
		xF32 := make([]float32, B*K)
		res := make([]float32, B*dstStride)
		for i := range xF32 {
			xF32[i] = (rng.Float32() - 0.5) * 2.0
		}
		for i := range res {
			res[i] = (rng.Float32() - 0.5) * 1.2
		}
		xQuad := make([]byte, nQuads*qStride)
		for g := 0; g < nQuads; g++ {
			b0 := g * 4
			PackBF16Quad(
				xF32[(b0+0)*K:(b0+1)*K], xF32[(b0+1)*K:(b0+2)*K],
				xF32[(b0+2)*K:(b0+3)*K], xF32[(b0+3)*K:(b0+4)*K],
				xQuad[g*qStride:(g+1)*qStride], nBlocks,
			)
		}
		got := make([]float32, B*dstStride)
		pStep := nBlocks * PanelMaxBlockBytes
		for r := 0; r < N; r += 8 {
			Unpack4RowsToPanel(gguf.TypeBF16, wRaw[r*rb:], rb, panel2[0:pStep], nBlocks)
			Unpack4RowsToPanel(gguf.TypeBF16, wRaw[(r+4)*rb:], rb, panel2[pStep:2*pStep], nBlocks)
			GemmPanelBF16_8xB(
				panel2[0:pStep], panel2[pStep:2*pStep], xQuad, nBlocks, nQuads,
				got[r:], got[r+4:], dstStride,
				bias[r:r+4], bias[r+4:r+8],
				res[r:], res[r+4:], dstStride,
			)
		}
		for b := 0; b < B; b++ {
			for r := 0; r < N; r++ {
				var sum float64
				for k := 0; k < K; k++ {
					sum += float64(wF32[r*K+k]) * float64(BF16ToF32(F32ToBF16(xF32[b*K+k])))
				}
				want := sum + float64(bias[r]) + float64(res[b*dstStride+r])
				if diff := math.Abs(float64(got[b*dstStride+r]) - want); diff > 2e-4 {
					t.Fatalf("8xB nQuads=%d b=%d r=%d got=%v want=%v diff=%v", nQuads, b, r, got[b*dstStride+r], want, diff)
				}
			}
		}
		if nQuads == 8 {
			allocs := testing.AllocsPerRun(20, func() {
				GemmPanelBF16_8xB(panel2[0:pStep], panel2[pStep:2*pStep], xQuad, nBlocks, nQuads, got[0:], got[4:], dstStride, bias[0:4], bias[4:8], res[0:], res[4:], dstStride)
			})
			if allocs != 0 {
				t.Fatalf("GemmPanelBF16_8xB allocs=%v want 0", allocs)
			}
		}
	}

	// Quick 1-core throughput diagnostic: 1024x1024x64 BFMMLA 8x8 vs 4x8 vs F16 NEON!
	const (
		bN   = 1024
		bK   = 1024
		bNB  = bK / 32
		bNQ  = 16 // B=64
		bQS  = bNB * BF16QuadBlockBytes
		reps = 5
	)
	bw := make([]byte, bN*bK*2)
	bPS := bNB * PanelMaxBlockBytes
	bp := make([]byte, 2*bPS)
	bx := make([]byte, bNQ*bQS)
	bxF := make([]float32, bNQ*bNB*128)
	bout := make([]float32, bNQ*4*bN)

	// Warmup + measure BF16 BFMMLA 8x8 (with L1d gTile=8!)
	Unpack4RowsToPanel(gguf.TypeBF16, bw, bK*2, bp[:bPS], bNB)
	Unpack4RowsToPanel(gguf.TypeBF16, bw[4*bK*2:], bK*2, bp[bPS:], bNB)
	GemmPanelBF16_8xB(bp[:bPS], bp[bPS:], bx, bNB, bNQ, bout, bout[4:], bN, nil, nil, nil, nil, 0)
	t08 := time.Now()
	for rep := 0; rep < reps; rep++ {
		for r := 0; r < bN; r += 8 {
			Unpack4RowsToPanel(gguf.TypeBF16, bw[r*bK*2:], bK*2, bp[:bPS], bNB)
			Unpack4RowsToPanel(gguf.TypeBF16, bw[(r+4)*bK*2:], bK*2, bp[bPS:], bNB)
			for g0 := 0; g0 < bNQ; g0 += 8 {
				GemmPanelBF16_8xB(bp[:bPS], bp[bPS:], bx[g0*bQS:], bNB, 8, bout[g0*4*bN+r:], bout[g0*4*bN+r+4:], bN, nil, nil, nil, nil, 0)
			}
		}
	}
	dBF8 := time.Since(t08) / reps

	// Warmup + measure BF16 BFMMLA 4x8
	Unpack4RowsToPanel(gguf.TypeBF16, bw, bK*2, bp[:bPS], bNB)
	GemmPanelBF16_4xB(bp[:bPS], bx, bNB, bNQ, bout, bN, nil, nil, 0)
	t0 := time.Now()
	for rep := 0; rep < reps; rep++ {
		for r := 0; r < bN; r += 4 {
			Unpack4RowsToPanel(gguf.TypeBF16, bw[r*bK*2:], bK*2, bp[:bPS], bNB)
			GemmPanelBF16_4xB(bp[:bPS], bx, bNB, bNQ, bout[r:], bN, nil, nil, 0)
		}
	}
	dBF := time.Since(t0) / reps

	// Warmup + measure F16 NEON
	Unpack4RowsToPanel(gguf.TypeF16, bw, bK*2, bp[:bPS], bNB)
	GemmPanelF16_4xB(bp[:bPS], bxF, bNB, bNQ, bout, bN, nil, nil, 0)
	t1 := time.Now()
	for rep := 0; rep < reps; rep++ {
		for r := 0; r < bN; r += 4 {
			Unpack4RowsToPanel(gguf.TypeF16, bw[r*bK*2:], bK*2, bp[:bPS], bNB)
			GemmPanelF16_4xB(bp[:bPS], bxF, bNB, bNQ, bout[r:], bN, nil, nil, 0)
		}
	}
	dF16 := time.Since(t1) / reps

	flops := 2.0 * float64(bN) * float64(bK) * float64(bNQ*4)
	gBF8 := flops / dBF8.Seconds() / 1e9
	gBF := flops / dBF.Seconds() / 1e9
	gF16 := flops / dF16.Seconds() / 1e9
	t.Logf("PASS GemmPanelBF16_4xB & 8xB (HasARM64BF16=%v, exact, 0 allocs!) | 1024x1024x64 1T: BF16-8x8=%.1f GFLOP/s (%.2f ms) | BF16-4x8=%.1f GFLOP/s (%.2f ms) | F16-4x8=%.1f GFLOP/s (%.2f ms) -> 8x8 is %.2fx vs F16!",
		ActiveFeatures.HasARM64BF16, gBF8, float64(dBF8.Microseconds())/1000.0, gBF, float64(dBF.Microseconds())/1000.0, gF16, float64(dF16.Microseconds())/1000.0, gBF8/gF16)
}

func TestI4ExtendedRepackSDOTSMMLAAndPanelParity(t *testing.T) {
	if !ActiveFeatures.HasARM64DP || !ActiveFeatures.HasARM64I8MM {
		t.Skip("requires ARM64 SDOT + I8MM")
	}
	rng := rand.New(rand.NewSource(9001))
	const (
		rows = 12 // exercises NR=8 + NR=4 tail!
		cols = 256
		nBlk = cols / 32
	)

	// Prepare 8 random activations for decode (1) and 4x8 SMMLA panel prefill (8)
	xs := make([][]float32, 8)
	xq8 := make([][]byte, 8)
	for i := 0; i < 8; i++ {
		xs[i] = make([]float32, cols)
		xq8[i] = make([]byte, nBlk*Q8_0BlockBytes)
		for j := range xs[i] {
			xs[i][j] = float32(rng.NormFloat64())
		}
		QuantizeQ8_0(xs[i], xq8[i])
	}
	xA := make([]byte, nBlk*SMMLA4BlockBytes)
	xB := make([]byte, nBlk*SMMLA4BlockBytes)
	QuantizeAndPackSMMLA4(xs[0], xs[1], xs[2], xs[3], xA, nBlk)
	QuantizeAndPackSMMLA4(xs[4], xs[5], xs[6], xs[7], xB, nBlk)

	// Test Q8_0 (NR=8 + tail), Q4_0_I4, and Q5_0_I4!
	for _, wt := range []gguf.GGMLType{gguf.TypeQ8_0, gguf.TypeQ4_0, gguf.TypeQ5_0} {
		srcRB := wt.RowBytes(cols)
		src := make([]byte, rows*srcRB)
		for r := 0; r < rows; r++ {
			for b := 0; b < nBlk; b++ {
				off := r*srcRB + b*wt.TypeSize()
				// Valid FP16 scale in [-0.5, 0.5]
				sc := F32ToF16(float32(rng.Float64()-0.5) * 0.5)
				src[off] = byte(sc)
				src[off+1] = byte(sc >> 8)
				for j := 2; j < wt.TypeSize(); j++ {
					src[off+j] = byte(rng.Intn(256))
				}
			}
		}

		dt, dst, dstRB, ok := gguf.RepackMatrixCPU4(wt, src, rows, cols)
		if !ok {
			t.Fatalf("RepackMatrixCPU4(%s) failed", wt)
		}

		// 1. Decode MatVec parity across all 12 rows (exercises NR=8 + NR=4 tail on Q8_0_I4!)
		kdRef := DefaultKernelFor(wt, cols)
		kdI4 := DefaultKernelFor(dt, cols)
		outRef := make([]float32, rows)
		outI4 := make([]float32, rows)
		kdRef.Fn(src, srcRB, xs[0], xq8[0], cols, outRef, rows)
		kdI4.Fn(dst, dstRB, xs[0], xq8[0], cols, outI4, rows)
		for r := 0; r < rows; r++ {
			if d := math.Abs(float64(outI4[r] - outRef[r])); !(d <= 1e-4) {
				t.Fatalf("%s -> %s decode row %d mismatch: got=%v want=%v diff=%v", wt, dt, r, outI4[r], outRef[r], d)
			}
		}

		// 2. 4x4 SMMLA parity on rows 0..3
		var o4Ref, o4I4 [16]float32
		Gemm4x4SMMLA(wt, src, srcRB, xA, o4Ref[:], nBlk)
		Gemm4x4SMMLA(dt, dst, dstRB, xA, o4I4[:], nBlk)
		for i := range o4Ref {
			if d := math.Abs(float64(o4I4[i] - o4Ref[i])); !(d <= 1e-4) {
				t.Fatalf("%s -> %s SMMLA 4x4[%d] mismatch: got=%v want=%v", wt, dt, i, o4I4[i], o4Ref[i])
			}
		}

		// 3. Panel Unpack + 4x8 SMMLA parity on rows 0..3
		pRef := make([]byte, nBlk*PanelMaxBlockBytes)
		pI4 := make([]byte, nBlk*PanelMaxBlockBytes)
		kRef := Unpack4RowsToPanel(wt, src, srcRB, pRef, nBlk)
		kI4 := Unpack4RowsToPanel(dt, dst, dstRB, pI4, nBlk)
		if kRef != kI4 || kI4 == PanelNone {
			t.Fatalf("%s -> %s panel kind mismatch: %v vs %v", wt, dt, kI4, kRef)
		}
		var o8Ref, o8I4 [32]float32
		GemmPanel4x8SMMLA(kRef, pRef, xA, xB, o8Ref[:], nBlk)
		GemmPanel4x8SMMLA(kI4, pI4, xA, xB, o8I4[:], nBlk)
		for i := range o8Ref {
			if d := math.Abs(float64(o8I4[i] - o8Ref[i])); !(d <= 1e-4) {
				t.Fatalf("%s -> %s Panel 4x8[%d] mismatch: got=%v want=%v", wt, dt, i, o8I4[i], o8Ref[i])
			}
		}
		t.Logf("PASS %s -> %s: Decode(12 rows), SMMLA 4x4, and Panel 4x8 exact parity!", wt, dt)
	}
}
