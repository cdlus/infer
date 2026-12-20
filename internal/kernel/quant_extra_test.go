package kernel

import (
	"encoding/binary"
	"math"
	"math/rand"
	"strings"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
)

func makeRandomQuantMatrix(rng *rand.Rand, wt gguf.GGMLType, n, k int) ([]byte, int) {
	bs := wt.BlockSize()
	ts := wt.TypeSize()
	rowBytes := (k / bs) * ts
	raw := make([]byte, n*rowBytes)
	for i := range raw {
		raw[i] = byte(rng.Intn(256))
	}
	// Sanitize fp16 scale headers so no NaN/Inf/huge exponents distort tolerances.
	for r := 0; r < n; r++ {
		row := raw[r*rowBytes : (r+1)*rowBytes]
		nb := k / bs
		for b := 0; b < nb; b++ {
			blk := row[b*ts : (b+1)*ts]
			d := F32ToF16(float32(rng.NormFloat64() * 0.05))
			dmin := F32ToF16(float32(rng.Float64() * 0.03))
			switch wt {
			case gguf.TypeBF16:
				// Fill each BF16 with clean small float
				for i := 0; i < k; i++ {
					v := float32(rng.NormFloat64() * 0.5)
					binary.LittleEndian.PutUint16(row[i*2:i*2+2], uint16(math.Float32bits(v)>>16))
				}
			case gguf.TypeQ4_1, gguf.TypeQ5_1, gguf.TypeQ4_K, gguf.TypeQ5_K:
				binary.LittleEndian.PutUint16(blk[0:2], d)
				binary.LittleEndian.PutUint16(blk[2:4], dmin)
			case gguf.TypeQ2_K:
				binary.LittleEndian.PutUint16(blk[80:82], d)
				binary.LittleEndian.PutUint16(blk[82:84], dmin)
			case gguf.TypeQ3_K:
				binary.LittleEndian.PutUint16(blk[108:110], d)
			case gguf.TypeQ6_K:
				binary.LittleEndian.PutUint16(blk[208:210], d)
			case gguf.TypeQ8_0, gguf.TypeQ4_0, gguf.TypeQ5_0, gguf.TypeIQ4_NL, gguf.TypeIQ4_XS:
				binary.LittleEndian.PutUint16(blk[0:2], d)
			}
		}
	}
	return raw, rowBytes
}

func TestExtraQuantFormatsCPU(t *testing.T) {
	rng := rand.New(rand.NewSource(1337))
	types := []struct {
		wt gguf.GGMLType
		k  int
	}{
		{gguf.TypeBF16, 256},
		{gguf.TypeQ4_1, 288},
		{gguf.TypeQ5_1, 288},
		{gguf.TypeQ2_K, 256},
		{gguf.TypeQ3_K, 256},
		{gguf.TypeQ5_K, 256},
		{gguf.TypeIQ4_NL, 288},
		{gguf.TypeIQ4_XS, 256},
	}

	const N = 11
	for _, tc := range types {
		t.Run(tc.wt.String(), func(t *testing.T) {
			raw, rowBytes := makeRandomQuantMatrix(rng, tc.wt, N, tc.k)
			x := make([]float32, tc.k)
			for i := range x {
				x[i] = float32(rng.NormFloat64() * 0.5)
			}

			// Test ALL registered micro-kernels (scalar + ARM64 VTBL/SDOT NR1 & NR4!)
			var candBuf [16]MicroKernelDescriptor
			cands := CandidatesFor(tc.wt, tc.k, candBuf[:0])
			if len(cands) == 0 {
				t.Fatalf("no registered CPU micro-kernel for %s", tc.wt)
			}
			rowF32 := make([]float32, tc.k)
			ref := make([]float32, N)
			norms := make([]float32, N)
			var xNorm2 float64
			for i := 0; i < tc.k; i++ {
				xNorm2 += float64(x[i]) * float64(x[i])
			}
			xNorm := math.Sqrt(xNorm2)
			for r := 0; r < N; r++ {
				DequantizeRow(tc.wt, raw[r*rowBytes:(r+1)*rowBytes], rowF32)
				var s, wNorm2 float64
				for i := 0; i < tc.k; i++ {
					s += float64(rowF32[i]) * float64(x[i])
					wNorm2 += float64(rowF32[i]) * float64(rowF32[i])
				}
				ref[r] = float32(s)
				norms[r] = float32(math.Sqrt(wNorm2) * xNorm)
			}

			// Verify strict 0 runtime heap allocations for DequantizeRow!
			allocsDeq := testing.AllocsPerRun(50, func() {
				DequantizeRow(tc.wt, raw[:rowBytes], rowF32)
			})
			if allocsDeq != 0 {
				t.Fatalf("DequantizeRow(%s) allocated %v times", tc.wt, allocsDeq)
			}

			out := make([]float32, N)
			for _, mk := range cands {
				var xQ []byte
				if mk.InputMode == InputQ8_K {
					xQ = make([]byte, (tc.k/256)*Q8_KBlockBytes)
					QuantizeQ8_K(x, xQ)
				} else if mk.InputMode == InputQ8_0 {
					xQ = make([]byte, (tc.k/32)*Q8_0BlockBytes)
					QuantizeQ8_0(x, xQ)
				}

				// Execute across full N=11 rows (covers both NR=4 full tiles AND odd tail rows!)
				mk.Fn(raw, rowBytes, x, xQ, tc.k, out, N)
				isBFDOT := strings.Contains(mk.Name, "bfdot")
				for r := 0; r < N; r++ {
					tol := float32(1e-3)
					want := ref[r]
					if isBFDOT {
						// Hardware BFDOT rounds x to BF16 before dot product (exact parity with PyTorch/vLLM BF16 GEMM).
						DequantizeRow(tc.wt, raw[r*rowBytes:(r+1)*rowBytes], rowF32)
						var sBF float64
						for i := 0; i < tc.k; i++ {
							sBF += float64(rowF32[i]) * float64(BF16ToF32(F32ToBF16(x[i])))
						}
						want = float32(sBF)
						tol = 2e-4
					} else if mk.InputMode != InputF32 {
						tol = 1.5e-2 * float32(math.Max(1.0, float64(norms[r])))
					}
					diff := float32(math.Abs(float64(out[r] - want)))
					if diff > tol {
						t.Fatalf("kernel %s row %d mismatch: got=%v want=%v diff=%v tol=%v", mk.Name, r, out[r], want, diff, tol)
					}
				}
				allocsMV := testing.AllocsPerRun(100, func() {
					mk.Fn(raw, rowBytes, x, xQ, tc.k, out, N)
				})
				if allocsMV != 0 {
					t.Fatalf("MatVec(%s/%s) allocated %v times", tc.wt, mk.Name, allocsMV)
				}
				t.Logf("PASS %-22s (NR=%d, 0 allocs/op)", mk.Name, mk.NR)
			}
		})
	}
}
