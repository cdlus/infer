//go:build arm64

package kernel

import (
	"math"
	"math/rand"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
)

func TestQ8_0_I8DecodePanelSMMLAParityAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(202608))
	const (
		rows    = 16
		cols    = 256
		nBlocks = cols / 32
	)
	srcRB := gguf.TypeQ8_0.RowBytes(cols)
	wRaw := make([]byte, rows*srcRB)
	for r := 0; r < rows; r++ {
		f := make([]float32, cols)
		for i := range f {
			f[i] = float32(rng.NormFloat64()) * 0.5
		}
		QuantizeQ8_0(f, wRaw[r*srcRB:(r+1)*srcRB])
	}
	wI8 := make([]byte, rows*srcRB)
	if !gguf.RepackMatrixCPUTypeInto(nil, gguf.TypeQ8_0, gguf.TypeQ8_0_I8, wRaw, wI8, rows, cols, nil, false) {
		t.Fatal("RepackMatrixCPUTypeInto(TypeQ8_0_I8) failed")
	}

	// 1. Decode MatVec parity vs Q8_0 scalar/SDOT + 0 allocs
	xF32 := make([]float32, cols)
	for i := range xF32 {
		xF32[i] = float32(rng.NormFloat64())
	}
	xQ8 := make([]byte, nBlocks*Q8_0BlockBytes)
	QuantizeQ8_0(xF32, xQ8)

	outRef := make([]float32, rows)
	outI8 := make([]float32, rows)
	matVecQ8_0Q8_0ScalarTile(wRaw, srcRB, xF32, xQ8, cols, outRef, rows)
	matVecQ8_0_I8SDOTTile(wI8, srcRB, xF32, xQ8, cols, outI8, rows)
	for r := 0; r < rows; r++ {
		if d := math.Abs(float64(outI8[r] - outRef[r])); !(d <= 1e-4) {
			t.Fatalf("Q8_0_I8 decode row %d mismatch: got=%v want=%v diff=%v", r, outI8[r], outRef[r], d)
		}
	}
	if a := testing.AllocsPerRun(200, func() { matVecQ8_0_I8SDOTTile(wI8, srcRB, xF32, xQ8, cols, outI8, rows) }); a != 0 {
		t.Fatalf("matVecQ8_0_I8SDOTTile allocated %v", a)
	}

	// 2. Unpack4RowsToPanelAt parity (both half=0 and half=1 across all 16 rows) + 0 allocs
	panGot := make([]byte, nBlocks*PanelMaxBlockBytes)
	panWant := make([]byte, nBlocks*PanelMaxBlockBytes)
	for r := 0; r < rows; r += 4 {
		kG := Unpack4RowsToPanelAt(gguf.TypeQ8_0_I8, wI8, r, srcRB, panGot, nBlocks)
		kW := Unpack4RowsToPanel(gguf.TypeQ8_0, wRaw[r*srcRB:], srcRB, panWant, nBlocks)
		if kG != PanelSym32 || kW != PanelSym32 {
			t.Fatalf("row %d panel kind mismatch: got=%v want=%v", r, kG, kW)
		}
		for i := 0; i < nBlocks*144; i++ {
			if panGot[i] != panWant[i] {
				t.Fatalf("row %d Unpack4RowsToPanelAt(Q8_0_I8) byte[%d] mismatch: got=0x%02x want=0x%02x", r, i, panGot[i], panWant[i])
			}
		}
	}
	if a := testing.AllocsPerRun(200, func() { Unpack4RowsToPanelAt(gguf.TypeQ8_0_I8, wI8, 4, srcRB, panGot, nBlocks) }); a != 0 {
		t.Fatalf("Unpack4RowsToPanelAt(Q8_0_I8) allocated %v", a)
	}

	// 3. Gemm4x4SMMLAAt parity (both half=0 and half=1) + 0 allocs
	if ActiveFeatures.HasARM64I8MM {
		var xs [4][]float32
		for j := 0; j < 4; j++ {
			xs[j] = make([]float32, cols)
			for i := range xs[j] {
				xs[j][i] = float32(rng.NormFloat64())
			}
		}
		xSMMLA := make([]byte, nBlocks*SMMLA4BlockBytes)
		QuantizeAndPackSMMLA4(xs[0], xs[1], xs[2], xs[3], xSMMLA, nBlocks)
		var got16, want16 [16]float32
		for r := 0; r < rows; r += 4 {
			Gemm4x4SMMLAAt(gguf.TypeQ8_0_I8, wI8, r, srcRB, xSMMLA, got16[:], nBlocks)
			Gemm4x4SMMLA(gguf.TypeQ8_0, wRaw[r*srcRB:], srcRB, xSMMLA, want16[:], nBlocks)
			for i := 0; i < 16; i++ {
				if d := math.Abs(float64(got16[i] - want16[i])); !(d <= 1e-4) {
					t.Fatalf("row %d Gemm4x4SMMLAAt(Q8_0_I8)[%d] mismatch: got=%v want=%v diff=%v", r, i, got16[i], want16[i], d)
				}
			}
		}
		if a := testing.AllocsPerRun(200, func() { Gemm4x4SMMLAAt(gguf.TypeQ8_0_I8, wI8, 4, srcRB, xSMMLA, got16[:], nBlocks) }); a != 0 {
			t.Fatalf("Gemm4x4SMMLAAt(Q8_0_I8) allocated %v", a)
		}

		// 4. Single-stream 8x4 SMMLA (GemmQ8_0_I8_8x4SMMLA) & 8-row Panel Unpack (Unpack8RowsQ8_0_I8ToPanels)
		var got32 [32]float32
		pan0 := make([]byte, nBlocks*PanelMaxBlockBytes)
		pan1 := make([]byte, nBlocks*PanelMaxBlockBytes)
		for r := 0; r < rows; r += 8 {
			GemmQ8_0_I8_8x4SMMLA(wI8, r, srcRB, xSMMLA, got32[:], nBlocks)
			Gemm4x4SMMLA(gguf.TypeQ8_0, wRaw[r*srcRB:], srcRB, xSMMLA, want16[:], nBlocks)
			for i := 0; i < 16; i++ {
				if d := math.Abs(float64(got32[i] - want16[i])); !(d <= 1e-4) {
					t.Fatalf("row %d GemmQ8_0_I8_8x4SMMLA[%d] mismatch: got=%v want=%v diff=%v", r, i, got32[i], want16[i], d)
				}
			}
			Gemm4x4SMMLA(gguf.TypeQ8_0, wRaw[(r+4)*srcRB:], srcRB, xSMMLA, want16[:], nBlocks)
			for i := 0; i < 16; i++ {
				if d := math.Abs(float64(got32[16+i] - want16[i])); !(d <= 1e-4) {
					t.Fatalf("row %d GemmQ8_0_I8_8x4SMMLA[%d] mismatch: got=%v want=%v diff=%v", r+4, i, got32[16+i], want16[i], d)
				}
			}
			Unpack8RowsQ8_0_I8ToPanels(wI8, r, srcRB, pan0, pan1, nBlocks)
			Unpack4RowsToPanel(gguf.TypeQ8_0, wRaw[r*srcRB:], srcRB, panWant, nBlocks)
			for i := 0; i < nBlocks*144; i++ {
				if pan0[i] != panWant[i] {
					t.Fatalf("row %d Unpack8RowsQ8_0_I8ToPanels pan0[%d] mismatch", r, i)
				}
			}
			Unpack4RowsToPanel(gguf.TypeQ8_0, wRaw[(r+4)*srcRB:], srcRB, panWant, nBlocks)
			for i := 0; i < nBlocks*144; i++ {
				if pan1[i] != panWant[i] {
					t.Fatalf("row %d Unpack8RowsQ8_0_I8ToPanels pan1[%d] mismatch", r+4, i)
				}
			}
		}
		if a := testing.AllocsPerRun(200, func() { GemmQ8_0_I8_8x4SMMLA(wI8, 0, srcRB, xSMMLA, got32[:], nBlocks) }); a != 0 {
			t.Fatalf("GemmQ8_0_I8_8x4SMMLA allocated %v", a)
		}
		if a := testing.AllocsPerRun(200, func() { Unpack8RowsQ8_0_I8ToPanels(wI8, 0, srcRB, pan0, pan1, nBlocks) }); a != 0 {
			t.Fatalf("Unpack8RowsQ8_0_I8ToPanels allocated %v", a)
		}
	}
	t.Log("PASS Q8_0_I8 single-stream Decode, Panel Unpack (4 & 8), and SMMLA (4x4 & 8x4) parity + 0 allocs/op!")
}
