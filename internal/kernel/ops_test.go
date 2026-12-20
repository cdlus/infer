package kernel

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
)

func TestExtendedARM64OpsParityAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(202699))

	// 1. Interleaved RoPE (FEAT_FCMA FCMLA #0/#90) & NeoX RoPE (NEON) parity
	for _, neoX := range []bool{false, true} {
		const (
			nHeads  = 16
			headDim = 128
			rotDim  = 128
			half    = rotDim / 2
		)
		got := make([]float32, nHeads*headDim)
		want := make([]float32, nHeads*headDim)
		cosRow := make([]float32, half)
		sinRow := make([]float32, half)
		for i := range got {
			got[i] = float32(rng.NormFloat64())
		}
		copy(want, got)
		for i := 0; i < half; i++ {
			ang := float64(i)*0.17 + 1.3
			cosRow[i] = float32(math.Cos(ang))
			sinRow[i] = float32(math.Sin(ang))
		}

		RoPEF32(got, nHeads, headDim, rotDim, cosRow, sinRow, neoX)
		// Exact scalar reference
		for h := 0; h < nHeads; h++ {
			hv := want[h*headDim : h*headDim+rotDim]
			if neoX {
				for i := 0; i < half; i++ {
					x0, x1 := hv[i], hv[i+half]
					hv[i] = x0*cosRow[i] - x1*sinRow[i]
					hv[i+half] = x0*sinRow[i] + x1*cosRow[i]
				}
			} else {
				for i := 0; i < half; i++ {
					x0, x1 := hv[2*i], hv[2*i+1]
					hv[2*i] = x0*cosRow[i] - x1*sinRow[i]
					hv[2*i+1] = x0*sinRow[i] + x1*cosRow[i]
				}
			}
		}
		for i := range got {
			if d := math.Abs(float64(got[i] - want[i])); !(d <= 1e-5) {
				t.Fatalf("RoPEF32(neoX=%v)[%d] mismatch: got=%v want=%v diff=%v", neoX, i, got[i], want[i], d)
			}
		}
		if a := testing.AllocsPerRun(200, func() { RoPEF32(got, nHeads, headDim, rotDim, cosRow, sinRow, neoX) }); a != 0 {
			t.Fatalf("RoPEF32(neoX=%v) allocated %v", neoX, a)
		}
	}

	// 2. Contiguous NEON SwiGLUF32 parity (including non-multiple-of-4 tail)
	const swN = 1027
	gate := make([]float32, swN)
	up := make([]float32, swN)
	gotSw := make([]float32, swN)
	for i := range gate {
		gate[i] = float32(rng.NormFloat64()) * 4.0
		up[i] = float32(rng.NormFloat64())
	}
	SwiGLUF32(gotSw, gate, up)
	for i := 0; i < swN; i++ {
		g := gate[i]
		want := (g / (1.0 + float32(math.Exp(float64(-g))))) * up[i]
		if d := math.Abs(float64(gotSw[i] - want)); !(d <= 1e-4*math.Abs(float64(want))+1e-5) {
			t.Fatalf("SwiGLUF32[%d] mismatch: g=%v got=%v want=%v", i, g, gotSw[i], want)
		}
	}
	if a := testing.AllocsPerRun(200, func() { SwiGLUF32(gotSw, gate, up) }); a != 0 {
		t.Fatalf("SwiGLUF32 allocated %v", a)
	}

	// 3. NEON + SDOT PackQ8_0ForSMMLA4 bit-exact parity vs scalar
	const nBlk = 8
	var q8 [4][]byte
	for tIdx := 0; tIdx < 4; tIdx++ {
		f := make([]float32, nBlk*32)
		q8[tIdx] = make([]byte, nBlk*Q8_0BlockBytes)
		for i := range f {
			f[i] = float32(rng.NormFloat64()) * 2.0
		}
		QuantizeQ8_0(f, q8[tIdx])
	}
	gotP := make([]byte, nBlk*SMMLA4BlockBytes)
	wantP := make([]byte, nBlk*SMMLA4BlockBytes)
	PackQ8_0ForSMMLA4(q8[0], q8[1], q8[2], q8[3], gotP, nBlk)
	// Scalar reference
	for b := 0; b < nBlk; b++ {
		off := b * Q8_0BlockBytes
		dOff := b * SMMLA4BlockBytes
		var ds [4]float32
		for ti := 0; ti < 4; ti++ {
			ds[ti] = F16ToF32(binary.LittleEndian.Uint16(q8[ti][off : off+2]))
			binary.LittleEndian.PutUint32(wantP[dOff+ti*4:dOff+(ti+1)*4], math.Float32bits(ds[ti]))
			var s int32
			for i := 0; i < 32; i++ {
				s += int32(int8(q8[ti][off+2+i]))
			}
			binary.LittleEndian.PutUint32(wantP[dOff+16+ti*4:dOff+16+(ti+1)*4], math.Float32bits(ds[ti]*float32(s)))
		}
		for c := 0; c < 4; c++ {
			s := c * 8
			copy(wantP[dOff+32+c*16:dOff+32+c*16+8], q8[0][off+2+s:off+2+s+8])
			copy(wantP[dOff+32+c*16+8:dOff+32+c*16+16], q8[1][off+2+s:off+2+s+8])
			copy(wantP[dOff+96+c*16:dOff+96+c*16+8], q8[2][off+2+s:off+2+s+8])
			copy(wantP[dOff+96+c*16+8:dOff+96+c*16+16], q8[3][off+2+s:off+2+s+8])
		}
	}
	for i := range gotP {
		if gotP[i] != wantP[i] {
			t.Fatalf("PackQ8_0ForSMMLA4 byte[%d] mismatch: got=0x%02x want=0x%02x", i, gotP[i], wantP[i])
		}
	}
	if a := testing.AllocsPerRun(200, func() { PackQ8_0ForSMMLA4(q8[0], q8[1], q8[2], q8[3], gotP, nBlk) }); a != 0 {
		t.Fatalf("PackQ8_0ForSMMLA4 allocated %v", a)
	}

	// 4. NEON Unpack4RowsToPanel(TypeQ8_0) bit-exact parity vs unpack4RowsToPanelGo
	q8RB := gguf.TypeQ8_0.RowBytes(nBlk * 32)
	wQ8 := make([]byte, 4*q8RB)
	for r := 0; r < 4; r++ {
		copy(wQ8[r*q8RB:(r+1)*q8RB], q8[r])
	}
	panGot := make([]byte, nBlk*PanelMaxBlockBytes)
	panWant := make([]byte, nBlk*PanelMaxBlockBytes)
	kGot := Unpack4RowsToPanel(gguf.TypeQ8_0, wQ8, q8RB, panGot, nBlk)
	kWant := unpack4RowsToPanelGo(gguf.TypeQ8_0, wQ8, q8RB, panWant, nBlk)
	if kGot != kWant {
		t.Fatalf("Unpack4RowsToPanel(Q8_0) kind mismatch: %v vs %v", kGot, kWant)
	}
	for i := 0; i < nBlk*144; i++ {
		if panGot[i] != panWant[i] {
			t.Fatalf("Unpack4RowsToPanel(Q8_0) byte[%d] mismatch: got=0x%02x want=0x%02x", i, panGot[i], panWant[i])
		}
	}

	// 5. FEAT_FHM f16_fhm_nr4 MatVec parity vs f16_neon_nr4
	if ActiveFeatures.HasARM64FHM {
		const (
			rows = 12
			cols = 512
		)
		wF16 := make([]byte, rows*cols*2)
		xF32 := make([]float32, cols)
		for i := range xF32 {
			xF32[i] = float32(rng.NormFloat64()) * 0.5
		}
		tmpF16 := make([]uint16, cols)
		for r := 0; r < rows; r++ {
			tmp := make([]float32, cols)
			for i := range tmp {
				tmp[i] = float32(rng.NormFloat64()) * 0.5
			}
			F32ToF16Slice(tmp, tmpF16)
			for i, h := range tmpF16 {
				wF16[(r*cols+i)*2] = byte(h)
				wF16[(r*cols+i)*2+1] = byte(h >> 8)
			}
		}
		var kdNeon, kdFHM MicroKernelDescriptor
		for _, kd := range AllMicroKernels() {
			if kd.Name == "f16_neon_nr4" {
				kdNeon = kd
			}
			if kd.Name == "f16_fhm_nr4" {
				kdFHM = kd
			}
		}
		if kdFHM.Fn == nil {
			t.Fatal("f16_fhm_nr4 not registered despite HasARM64FHM=true")
		}
		outNeon := make([]float32, rows)
		outFHM := make([]float32, rows)
		kdNeon.Fn(wF16, cols*2, xF32, nil, cols, outNeon, rows)
		kdFHM.Fn(wF16, cols*2, xF32, nil, cols, outFHM, rows)
		for r := 0; r < rows; r++ {
			if d := math.Abs(float64(outFHM[r] - outNeon[r])); !(d <= 1e-2) {
				t.Fatalf("f16_fhm_nr4 row %d mismatch: got=%v want=%v diff=%v", r, outFHM[r], outNeon[r], d)
			}
		}
		if a := testing.AllocsPerRun(200, func() { kdFHM.Fn(wF16, cols*2, xF32, nil, cols, outFHM, rows) }); a != 0 {
			t.Fatalf("f16_fhm_nr4 allocated %v", a)
		}
	}
	t.Logf("PASS: FCMA RoPE, NEON NeoX RoPE, NEON SwiGLU, NEON+SDOT PackQ8_0ForSMMLA4, NEON UnpackQ8_0, and FHM F16 MatVec (0 allocs!)")
}

func TestRMSNormQuantQ8_0ParityAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(4242))
	const dim = 1024
	x := make([]float32, dim)
	w := make([]float32, dim)
	for i := range x {
		x[i] = float32(rng.NormFloat64()) * 2.5
		w[i] = 0.5 + float32(rng.Float64())
	}
	const eps float32 = 1e-6

	got := make([]byte, (dim/32)*Q8_0BlockBytes)
	want := make([]byte, (dim/32)*Q8_0BlockBytes)
	tmp := make([]float32, dim)

	RMSNormQuantQ8_0(got, tmp, x, w, eps)
	RMSNormF32(tmp, x, w, eps)
	QuantizeQ8_0(tmp, want)

	// Compare exact byte-for-byte parity against RMSNormF32 + QuantizeQ8_0!
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("RMSNormQuantQ8_0 byte[%d] mismatch: got=0x%02x want=0x%02x", i, got[i], want[i])
		}
	}
	if a := testing.AllocsPerRun(200, func() { RMSNormQuantQ8_0(got, tmp, x, w, eps) }); a != 0 {
		t.Fatalf("RMSNormQuantQ8_0 allocated %v", a)
	}
	t.Log("PASS RMSNormQuantQ8_0 bit-exact fused NEON parity and 0 allocs/op!")
}

func TestArgMaxF32ParityAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(999))
	for _, n := range []int{1, 15, 16, 17, 1023, 151936} {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.NormFloat64()) * 5.0
		}
		// Test tie-breaking: place identical max at two positions, expect the lower index
		if n > 20 {
			x[n-3] = 42.5
			x[19] = 42.5
		}
		want := 0
		best := x[0]
		for i := 1; i < n; i++ {
			if x[i] > best {
				best = x[i]
				want = i
			}
		}
		got := ArgMaxF32(x)
		if got != want {
			t.Fatalf("ArgMaxF32(n=%d): got=%d (%.4f) want=%d (%.4f)", n, got, x[got], want, x[want])
		}
	}
	big := make([]float32, 151936)
	for i := range big {
		big[i] = float32(rng.NormFloat64())
	}
	if a := testing.AllocsPerRun(100, func() { _ = ArgMaxF32(big) }); a != 0 {
		t.Fatalf("ArgMaxF32 allocated %v", a)
	}
	t.Log("PASS ArgMaxF32 NEON parity + tie-breaking + 0 allocs/op!")
}

func Test4QAttentionAndGeLUGLUParityAndZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(20261216))

	// 1. NEON GeLUGLUF32 parity + 0 allocs
	const gN = 1027
	gate := make([]float32, gN)
	up := make([]float32, gN)
	gotG := make([]float32, gN)
	for i := range gate {
		gate[i] = float32(rng.NormFloat64()) * 4.5
		up[i] = float32(rng.NormFloat64()) * 1.5
	}
	GeLUGLUF32(gotG, gate, up)
	for i := 0; i < gN; i++ {
		want := GeLUTanhF32(gate[i]) * up[i]
		if d := math.Abs(float64(gotG[i] - want)); !(d <= 1e-4*math.Abs(float64(want))+1e-4) {
			t.Fatalf("GeLUGLUF32[%d] mismatch: g=%v got=%v want=%v diff=%v", i, gate[i], gotG[i], want, d)
		}
	}
	if a := testing.AllocsPerRun(200, func() { GeLUGLUF32(gotG, gate, up) }); a != 0 {
		t.Fatalf("GeLUGLUF32 allocated %v", a)
	}

	// 2. ScoresQ8KV_4Q (count=128 -> SDOT path) + WeightedSumQ8KV_4Q (sparse p < 1e-7!)
	const (
		headDim = 128
		kvHeads = 2
		kvDim   = kvHeads * headDim
		count   = 128
		scale   = float32(0.08838835)
	)
	var qs [4][]float32
	var qr [4][]float32
	var probs [4][]float32
	for q := 0; q < 4; q++ {
		qs[q] = make([]float32, headDim)
		qr[q] = make([]float32, headDim)
		probs[q] = make([]float32, count)
		for i := range qs[q] {
			qs[q][i] = float32(rng.NormFloat64()) * 0.5
		}
		Turbo4ForwardRotate(qr[q], qs[q])
		// Sparse realistic softmax probabilities (~85% below 1e-7!)
		var sum float32
		for p := 0; p < count; p++ {
			if p%8 == 0 {
				probs[q][p] = float32(rng.Float64())
			} else {
				probs[q][p] = 1e-9
			}
			sum += probs[q][p]
		}
		for p := 0; p < count; p++ {
			probs[q][p] /= sum
		}
	}

	q8RowB := (kvDim / 32) * 36
	q8HeadB := (headDim / 32) * 36
	kQ8 := make([]byte, count*q8RowB)
	vQ8 := make([]byte, count*q8RowB)
	t4RowB := (kvDim / 32) * Turbo4BlockBytes
	t4HeadB := (headDim / 32) * Turbo4BlockBytes
	kT4 := make([]byte, count*t4RowB)
	vT4 := make([]byte, count*t4RowB)
	tmpRow := make([]float32, kvDim)
	for pos := 0; pos < count; pos++ {
		for i := range tmpRow {
			tmpRow[i] = float32(rng.NormFloat64()) * 0.6
		}
		QuantizeQ8KVRow(tmpRow, kQ8[pos*q8RowB:(pos+1)*q8RowB])
		QuantizeTurbo4Row(tmpRow, kT4[pos*t4RowB:(pos+1)*t4RowB])
		for i := range tmpRow {
			tmpRow[i] = float32(rng.NormFloat64()) * 0.6
		}
		QuantizeQ8KVRow(tmpRow, vQ8[pos*q8RowB:(pos+1)*q8RowB])
		QuantizeTurbo4Row(tmpRow, vT4[pos*t4RowB:(pos+1)*t4RowB])
	}

	var sGot, sRef [4][]float32
	var oGot, oRef [4][]float32
	for q := 0; q < 4; q++ {
		sGot[q] = make([]float32, count)
		sRef[q] = make([]float32, count)
		oGot[q] = make([]float32, headDim)
		oRef[q] = make([]float32, headDim)
	}

	// Verify ScoresQ8KV_4Q (SDOT) vs FP32 DotF32Q8KV
	ScoresQ8KV_4Q(qs[0], qs[1], qs[2], qs[3], &kQ8[q8HeadB], uintptr(q8RowB), sGot[0], sGot[1], sGot[2], sGot[3], scale, headDim, count)
	for q := 0; q < 4; q++ {
		for pos := 0; pos < count; pos++ {
			off := pos*q8RowB + q8HeadB
			want := DotF32Q8KV(qs[q], kQ8[off:off+q8HeadB]) * scale
			if d := math.Abs(float64(sGot[q][pos] - want)); !(d <= 0.03) {
				t.Fatalf("ScoresQ8KV_4Q(SDOT) q=%d pos=%d mismatch: got=%v want=%v diff=%v", q, pos, sGot[q][pos], want, d)
			}
		}
	}

	// Verify WeightedSumQ8KV_4Q (sparse skip) vs scalar AxpyQ8KV
	WeightedSumQ8KV_4Q(&vQ8[q8HeadB], uintptr(q8RowB), probs[0], probs[1], probs[2], probs[3], oGot[0], oGot[1], oGot[2], oGot[3], headDim, count)
	for q := 0; q < 4; q++ {
		for pos := 0; pos < count; pos++ {
			off := pos*q8RowB + q8HeadB
			AxpyQ8KV(oRef[q], vQ8[off:off+q8HeadB], probs[q][pos])
		}
		for i := 0; i < headDim; i++ {
			if d := math.Abs(float64(oGot[q][i] - oRef[q][i])); !(d <= 1e-4) {
				t.Fatalf("WeightedSumQ8KV_4Q(sparse) q=%d d=%d mismatch: got=%v want=%v diff=%v", q, i, oGot[q][i], oRef[q][i], d)
			}
		}
	}

	// Verify ScoresTurbo4_4Q vs ScoresTurbo4KV
	ScoresTurbo4_4Q(qr[0], qr[1], qr[2], qr[3], kT4[t4HeadB:], t4RowB, headDim, count, scale, sGot[0], sGot[1], sGot[2], sGot[3])
	for q := 0; q < 4; q++ {
		ScoresTurbo4KV(qr[q], kT4[t4HeadB:], t4RowB, headDim, count, scale, sRef[q])
		for pos := 0; pos < count; pos++ {
			if d := math.Abs(float64(sGot[q][pos] - sRef[q][pos])); !(d <= 1e-4) {
				t.Fatalf("ScoresTurbo4_4Q q=%d pos=%d mismatch: got=%v want=%v diff=%v", q, pos, sGot[q][pos], sRef[q][pos], d)
			}
		}
	}

	// Verify WeightedSumTurbo4_4Q (sparse skip) vs WeightedSumTurbo4KV
	for q := 0; q < 4; q++ {
		clear(oGot[q])
		clear(oRef[q])
		WeightedSumTurbo4KV(probs[q], vT4[t4HeadB:], t4RowB, headDim, count, oRef[q])
	}
	WeightedSumTurbo4_4Q(vT4[t4HeadB:], t4RowB, headDim, count, probs[0], probs[1], probs[2], probs[3], oGot[0], oGot[1], oGot[2], oGot[3])
	for q := 0; q < 4; q++ {
		for i := 0; i < headDim; i++ {
			if d := math.Abs(float64(oGot[q][i] - oRef[q][i])); !(d <= 1e-4) {
				t.Fatalf("WeightedSumTurbo4_4Q q=%d d=%d mismatch: got=%v want=%v diff=%v", q, i, oGot[q][i], oRef[q][i], d)
			}
		}
	}

	if a := testing.AllocsPerRun(50, func() {
		ScoresQ8KV_4Q(qs[0], qs[1], qs[2], qs[3], &kQ8[q8HeadB], uintptr(q8RowB), sGot[0], sGot[1], sGot[2], sGot[3], scale, headDim, count)
		WeightedSumQ8KV_4Q(&vQ8[q8HeadB], uintptr(q8RowB), probs[0], probs[1], probs[2], probs[3], oGot[0], oGot[1], oGot[2], oGot[3], headDim, count)
		ScoresTurbo4_4Q(qr[0], qr[1], qr[2], qr[3], kT4[t4HeadB:], t4RowB, headDim, count, scale, sGot[0], sGot[1], sGot[2], sGot[3])
		WeightedSumTurbo4_4Q(vT4[t4HeadB:], t4RowB, headDim, count, probs[0], probs[1], probs[2], probs[3], oGot[0], oGot[1], oGot[2], oGot[3])
	}); a != 0 {
		t.Fatalf("4Q Q8-SDOT / Turbo4 attention allocated %v times/op", a)
	}
	t.Log("PASS GeLUGLUF32 NEON + ScoresQ8KV_4Q(SDOT) + Sparse WeightedSum + ScoresTurbo4_4Q + WeightedSumTurbo4_4Q (0 allocs/op!)")
}
