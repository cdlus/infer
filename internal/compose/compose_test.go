package compose

import (
	"math"
	"math/rand"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/pool"
)

func almostEq(a, b, tol float32) bool {
	d := float32(math.Abs(float64(a - b)))
	s := float32(math.Max(1.0, math.Max(math.Abs(float64(a)), math.Abs(float64(b)))))
	return d <= tol*s
}

func makeQ8Matrix(rng *rand.Rand, rows, cols int) MatrixView {
	rb := gguf.TypeQ8_0.RowBytes(cols)
	data := make([]byte, rows*rb)
	rowF32 := make([]float32, cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			rowF32[c] = rng.Float32()*0.5 - 0.25
		}
		kernel.QuantizeQ8_0(rowF32, data[r*rb:(r+1)*rb])
	}
	return MatrixView{Data: data, Rows: rows, Cols: cols, RowBytes: rb, Type: gguf.TypeQ8_0}
}

func TestVerticalAndHorizontalCompositionZeroAlloc(t *testing.T) {
	rng := rand.New(rand.NewSource(777))
	p := pool.New(4)
	defer p.Close()

	const (
		K      = 256
		NQ     = 128
		NK     = 64
		NV     = 64
		Hidden = 192
	)
	x := make([]float32, K)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	xQ8 := make([]byte, (K/32)*kernel.Q8_0BlockBytes)
	kernel.QuantizeQ8_0(x, xQ8)

	// 1. Test Vertical Composition: MatVec + Bias + Residual
	wRes := makeQ8Matrix(rng, NQ, K)
	bias := make([]float32, NQ)
	res := make([]float32, NQ)
	for i := 0; i < NQ; i++ {
		bias[i] = rng.Float32() - 0.5
		res[i] = rng.Float32() - 0.5
	}
	kd := kernel.DefaultKernelFor(gguf.TypeQ8_0, K)

	outComposed := make([]float32, NQ)
	opVert := MatVecOp{
		Weight:   wRes,
		Bias:     bias,
		Epilogue: EpiAddBias | EpiAddResidual,
		Recipe:   Recipe{Kernel: kd, BlockN: 32, NumThreads: 4},
	}
	opVert.Execute(p, x, xQ8, outComposed, res)

	// Reference naive execution
	outNaive := make([]float32, NQ)
	opNaive := MatVecOp{
		Weight: wRes,
		Recipe: Recipe{Kernel: kd, BlockN: 32, NumThreads: 1},
	}
	opNaive.Execute(p, x, xQ8, outNaive, nil)
	for i := 0; i < NQ; i++ {
		want := outNaive[i] + bias[i] + res[i]
		if !almostEq(outComposed[i], want, 1e-4) {
			t.Fatalf("vertical composed[%d]=%v want %v", i, outComposed[i], want)
		}
	}

	// 2. Test Horizontal Q+K+V Composition
	wQ := makeQ8Matrix(rng, NQ, K)
	wK := makeQ8Matrix(rng, NK, K)
	wV := makeQ8Matrix(rng, NV, K)
	outQ, outK, outV := make([]float32, NQ), make([]float32, NK), make([]float32, NV)
	refQ, refK, refV := make([]float32, NQ), make([]float32, NK), make([]float32, NV)

	qkv := HorizontalQKVOp{
		Projs: [3]SubProjection{
			{Weight: wQ, Kernel: kd},
			{Weight: wK, Kernel: kd},
			{Weight: wV, Kernel: kd},
		},
		NumThreads: 4,
		BlockN:     32,
	}
	qkv.Execute(p, x, xQ8, nil, outQ, outK, outV)

	(&MatVecOp{Weight: wQ, Recipe: Recipe{Kernel: kd, NumThreads: 1}}).Execute(p, x, xQ8, refQ, nil)
	(&MatVecOp{Weight: wK, Recipe: Recipe{Kernel: kd, NumThreads: 1}}).Execute(p, x, xQ8, refK, nil)
	(&MatVecOp{Weight: wV, Recipe: Recipe{Kernel: kd, NumThreads: 1}}).Execute(p, x, xQ8, refV, nil)
	for i := range outQ {
		if !almostEq(outQ[i], refQ[i], 1e-4) {
			t.Fatalf("QKV Q[%d]=%v want %v", i, outQ[i], refQ[i])
		}
	}
	for i := range outK {
		if !almostEq(outK[i], refK[i], 1e-4) {
			t.Fatalf("QKV K[%d]=%v want %v", i, outK[i], refK[i])
		}
	}
	for i := range outV {
		if !almostEq(outV[i], refV[i], 1e-4) {
			t.Fatalf("QKV V[%d]=%v want %v", i, outV[i], refV[i])
		}
	}

	// 3. Test Horizontal+Vertical Fused Gate+Up+SwiGLU
	wGate := makeQ8Matrix(rng, Hidden, K)
	wUp := makeQ8Matrix(rng, Hidden, K)
	outSwi := make([]float32, Hidden)
	refGate, refUp, refSwi := make([]float32, Hidden), make([]float32, Hidden), make([]float32, Hidden)

	swi := FusedSwiGLUOp{
		Gate:       SubProjection{Weight: wGate, Kernel: kd},
		Up:         SubProjection{Weight: wUp, Kernel: kd},
		NumThreads: 4,
		BlockN:     32,
	}
	swi.Execute(p, x, xQ8, nil, outSwi)

	(&MatVecOp{Weight: wGate, Recipe: Recipe{Kernel: kd, NumThreads: 1}}).Execute(p, x, xQ8, refGate, nil)
	(&MatVecOp{Weight: wUp, Recipe: Recipe{Kernel: kd, NumThreads: 1}}).Execute(p, x, xQ8, refUp, nil)
	kernel.SwiGLUF32(refSwi, refGate, refUp)
	for i := range outSwi {
		if !almostEq(outSwi[i], refSwi[i], 1e-4) {
			t.Fatalf("FusedSwiGLU[%d]=%v want %v", i, outSwi[i], refSwi[i])
		}
	}

	// 4. Strictly 0 allocations across ALL composed operators!
	if allocs := testing.AllocsPerRun(200, func() {
		opVert.Execute(p, x, xQ8, outComposed, res)
		qkv.Execute(p, x, xQ8, nil, outQ, outK, outV)
		swi.Execute(p, x, xQ8, nil, outSwi)
	}); allocs != 0 {
		t.Fatalf("composed ops allocated %v times/op, want 0", allocs)
	}
}
