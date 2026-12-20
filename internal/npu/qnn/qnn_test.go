package qnn

import (
	"encoding/binary"
	"math"
	"testing"
)

func float32ToFP16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := bits & 0x7FFFFF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

func fp16BitsToFloat32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1F)
	mant := uint32(h & 0x3FF)
	if exp == 0 {
		return math.Float32frombits(sign)
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7F800000 | (mant << 13))
	}
	return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

func TestSessionAndPlatformInfo(t *testing.T) {
	if !Available() {
		t.Skip("QNN HTP NPU unavailable on this host")
	}
	sess, err := Open(PowerBurst)
	if err != nil {
		t.Fatalf("Open(PowerBurst): %v", err)
	}
	defer sess.Close()

	info := sess.PlatformInfo()
	t.Logf("NPU: %s | Provider=%s | Build=%s | Core=%s | VTCM=%d MiB | SignedPD=%v | DLBC=%v | Cores=%d",
		info.ArchString(), info.ProviderName, info.BuildID, info.CoreAPI, info.VTCMSizeMB, info.SignedPD, info.DLBC, info.NumCores)
	if info.VTCMSizeMB == 0 {
		t.Errorf("expected non-zero VTCM size")
	}
	for _, pm := range []PowerMode{PowerBalanced, PowerSaver, PowerBurst} {
		if err := sess.SetPowerMode(pm); err != nil {
			t.Errorf("SetPowerMode(%s): %v", pm, err)
		}
	}
}

func TestMatMulFP16ExactAndZeroAlloc(t *testing.T) {
	if !Available() {
		t.Skip("QNN HTP NPU unavailable on this host")
	}
	sess, err := Open(PowerBurst)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer sess.Close()

	ctx, err := sess.NewContext()
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	g, err := ctx.NewGraph("test_mm_fp16", GraphConfig{
		Precision: PrecisionFloat16,
		OptLevel:  2.0,
	})
	if err != nil {
		t.Fatalf("NewGraph: %v", err)
	}

	const M, K, N = 32, 64, 32
	aF32 := make([]float32, M*K)
	bF32 := make([]float32, K*N)
	bBytes := make([]byte, K*N*2)
	for i := range aF32 {
		aF32[i] = float32((i%7)-3) * 0.25
	}
	for i := range bF32 {
		bF32[i] = float32(((i*3)%5)-2) * 0.25
		binary.LittleEndian.PutUint16(bBytes[i*2:], float32ToFP16Bits(bF32[i]))
	}

	tA, err := g.AddTensor("A", TensorAppWrite, DataTypeFloat16, QuantNone(), []uint32{M, K}, nil)
	if err != nil {
		t.Fatalf("AddTensor A: %v", err)
	}
	tB, err := g.AddTensor("B", TensorStatic, DataTypeFloat16, QuantNone(), []uint32{K, N}, bBytes)
	if err != nil {
		t.Fatalf("AddTensor B: %v", err)
	}
	tC, err := g.AddTensor("C", TensorAppRead, DataTypeFloat16, QuantNone(), []uint32{M, N}, nil)
	if err != nil {
		t.Fatalf("AddTensor C: %v", err)
	}
	if err := g.AddNode("mm", "MatMul", nil, []Tensor{tA, tB}, []Tensor{tC}); err != nil {
		t.Fatalf("AddNode MatMul: %v", err)
	}
	if err := g.Finalize(); err != nil {
		t.Fatalf("Finalize: %v", err)
	}

	plan := NewExecPlan(g, []TensorMeta{tA.Meta()}, []TensorMeta{tC.Meta()})
	inBuf := plan.InputBuf(0)
	for i, v := range aF32 {
		binary.LittleEndian.PutUint16(inBuf[i*2:], float32ToFP16Bits(v))
	}

	if err := plan.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}

	outBuf := plan.OutputBuf(0)
	maxDiff := 0.0
	for r := 0; r < M; r++ {
		for c := 0; c < N; c++ {
			var ref float64
			for k := 0; k < K; k++ {
				ref += float64(aF32[r*K+k]) * float64(bF32[k*N+c])
			}
			got := float64(fp16BitsToFloat32(binary.LittleEndian.Uint16(outBuf[(r*N+c)*2:])))
			if d := math.Abs(got - ref); d > maxDiff {
				maxDiff = d
			}
		}
	}
	t.Logf("FP16 MatMul verified on Hexagon NPU: maxDiff=%.6f", maxDiff)
	if maxDiff > 0.05 {
		t.Fatalf("FP16 MatMul maxDiff too high: %f", maxDiff)
	}

	// Prove strictly 0 Go heap allocations per NPU GraphExecute!
	allocs := testing.AllocsPerRun(10, func() {
		if err := plan.Run(); err != nil {
			t.Fatalf("Run in alloc check: %v", err)
		}
	})
	t.Logf("ExecPlan.Run allocs/op = %.1f", allocs)
	if allocs != 0 {
		t.Fatalf("expected 0 allocs/op on ExecPlan.Run, got %.1f", allocs)
	}
}

func TestConv1x1A16W8AndContextBinaryCache(t *testing.T) {
	if !Available() {
		t.Skip("QNN HTP NPU unavailable on this host")
	}
	sess, err := Open(PowerBurst)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer sess.Close()

	const M, K, N = 16, 64, 64
	wI8 := make([]byte, K*N)
	scales := make([]float32, N)
	for c := 0; c < N; c++ {
		scales[c] = 1.0 / 64.0
	}
	for k := 0; k < K; k++ {
		for c := 0; c < N; c++ {
			v := int8(((k*7 + c*3) % 15) - 7)
			wI8[k*N+c] = byte(v)
		}
	}

	var bin []byte
	var inMeta, outMeta TensorMeta

	// 1. Build, finalize, and serialize to context binary
	{
		ctx, err := sess.NewContext()
		if err != nil {
			t.Fatalf("NewContext: %v", err)
		}
		g, err := ctx.NewGraph("cached_a16w8", GraphConfig{
			Precision: PrecisionFloat16,
			OptLevel:  2.0,
		})
		if err != nil {
			ctx.Close()
			t.Fatalf("NewGraph: %v", err)
		}
		qIn := QuantSymmetricU16(8.0)
		qOut := QuantSymmetricU16(32.0)
		tIn, err := g.AddTensor("in", TensorAppWrite, DataTypeFloat16, QuantNone(), []uint32{1, 1, M, K}, nil)
		if err != nil {
			ctx.Close()
			t.Fatalf("in: %v", err)
		}
		tQ, err := g.AddTensor("in_q", TensorNative, DataTypeUFixed16, qIn, []uint32{1, 1, M, K}, nil)
		if err != nil {
			ctx.Close()
			t.Fatalf("in_q: %v", err)
		}
		tW, err := g.AddTensor("w", TensorStatic, DataTypeSFixed8, QuantAxisS8(3, scales), []uint32{1, 1, K, N}, wI8)
		if err != nil {
			ctx.Close()
			t.Fatalf("w: %v", err)
		}
		tYq, err := g.AddTensor("out_q", TensorNative, DataTypeUFixed16, qOut, []uint32{1, 1, M, N}, nil)
		if err != nil {
			ctx.Close()
			t.Fatalf("out_q: %v", err)
		}
		tOut, err := g.AddTensor("out", TensorAppRead, DataTypeFloat16, QuantNone(), []uint32{1, 1, M, N}, nil)
		if err != nil {
			ctx.Close()
			t.Fatalf("out: %v", err)
		}
		if err := g.AddNode("q", "Quantize", nil, []Tensor{tIn}, []Tensor{tQ}); err != nil {
			ctx.Close()
			t.Fatalf("Quantize: %v", err)
		}
		if err := g.AddNode("c", "Conv2d", []ParamDesc{
			ParamU32Tensor("stride", []uint32{2}, []uint32{1, 1}),
			ParamU32Tensor("pad_amount", []uint32{2, 2}, []uint32{0, 0, 0, 0}),
		}, []Tensor{tQ, tW}, []Tensor{tYq}); err != nil {
			ctx.Close()
			t.Fatalf("Conv2d: %v", err)
		}
		if err := g.AddNode("dq", "Dequantize", nil, []Tensor{tYq}, []Tensor{tOut}); err != nil {
			ctx.Close()
			t.Fatalf("Dequantize: %v", err)
		}
		if err := g.Finalize(); err != nil {
			ctx.Close()
			t.Fatalf("Finalize: %v", err)
		}
		bin, err = ctx.GetBinary()
		inMeta = tIn.Meta()
		outMeta = tOut.Meta()
		ctx.Close()
		if err != nil {
			t.Fatalf("GetBinary: %v", err)
		}
		t.Logf("Serialized A16W8 Conv1x1 QNN context binary: %d bytes", len(bin))
	}

	// 2. Reload from binary and execute with 0 allocs!
	ctx2, err := sess.LoadContextBinary(bin)
	if err != nil {
		t.Fatalf("LoadContextBinary: %v", err)
	}
	defer ctx2.Close()
	g2, err := ctx2.RetrieveGraph("cached_a16w8")
	if err != nil {
		t.Fatalf("RetrieveGraph: %v", err)
	}

	plan := NewExecPlan(g2, []TensorMeta{inMeta}, []TensorMeta{outMeta})
	aF32 := make([]float32, M*K)
	inBuf := plan.InputBuf(0)
	for i := range aF32 {
		aF32[i] = float32((i%9)-4) * 0.25
		binary.LittleEndian.PutUint16(inBuf[i*2:], float32ToFP16Bits(aF32[i]))
	}
	if err := plan.Run(); err != nil {
		t.Fatalf("reloaded Run: %v", err)
	}

	outBuf := plan.OutputBuf(0)
	maxDiff := 0.0
	for r := 0; r < M; r++ {
		for c := 0; c < N; c++ {
			var ref float64
			for k := 0; k < K; k++ {
				ref += float64(aF32[r*K+k]) * float64(int8(wI8[k*N+c])) * float64(scales[c])
			}
			got := float64(fp16BitsToFloat32(binary.LittleEndian.Uint16(outBuf[(r*N+c)*2:])))
			if d := math.Abs(got - ref); d > maxDiff {
				maxDiff = d
			}
		}
	}
	t.Logf("Reloaded A16W8 Conv1x1 verified on Hexagon NPU: maxDiff=%.6f", maxDiff)
	if maxDiff > 0.05 {
		t.Fatalf("A16W8 Conv1x1 maxDiff too high: %f", maxDiff)
	}

	allocs := testing.AllocsPerRun(10, func() {
		_ = plan.Run()
	})
	if allocs != 0 {
		t.Fatalf("expected 0 allocs/op on reloaded ExecPlan.Run, got %.1f", allocs)
	}
}

func TestZeroCopyRPCMemAndMultiTensor(t *testing.T) {
	if !Available() || !RPCMemAvailable() {
		t.Skip("QNN or RPCMem unavailable on this host")
	}
	sess, err := Open(PowerBurst)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer sess.Close()

	ctx, err := sess.NewContext()
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	g, err := ctx.NewGraph("zc_multi", GraphConfig{Precision: PrecisionFloat16, OptLevel: 2.0})
	if err != nil {
		t.Fatalf("NewGraph: %v", err)
	}

	// Register 64 inputs + 61 outputs = 125 tensors (matching a full 30-layer Decode shard!)
	const nIn = 64
	inMetas := make([]TensorMeta, nIn)
	outMetas := make([]TensorMeta, 0, 61)
	var sumT Tensor
	for i := 0; i < nIn; i++ {
		ti, err := g.AddTensor(
			"in_"+string(rune('a'+(i/26)))+string(rune('a'+(i%26))),
			TensorAppWrite, DataTypeFloat16, QuantNone(), []uint32{1, 1, 8, 64}, nil,
		)
		if err != nil {
			t.Fatalf("AddTensor in %d: %v", i, err)
		}
		inMetas[i] = ti.Meta()
		if i == 0 {
			sumT = ti
		} else {
			var nxt Tensor
			if i == nIn-1 {
				nxt, err = g.AddTensor("out_sum", TensorAppRead, DataTypeFloat16, QuantNone(), []uint32{1, 1, 8, 64}, nil)
				outMetas = append(outMetas, nxt.Meta())
			} else if i <= 60 {
				nxt, err = g.AddTensor("out_"+string(rune('a'+(i/26)))+string(rune('a'+(i%26))), TensorAppRead, DataTypeFloat16, QuantNone(), []uint32{1, 1, 8, 64}, nil)
				outMetas = append(outMetas, nxt.Meta())
			} else {
				nxt, err = g.AddTensor("nat_"+string(rune('a'+(i/26)))+string(rune('a'+(i%26))), TensorNative, DataTypeFloat16, QuantNone(), []uint32{1, 1, 8, 64}, nil)
			}
			if err != nil {
				t.Fatalf("AddTensor mid %d: %v", i, err)
			}
			if err := g.AddNode("add_"+string(rune('a'+(i/26)))+string(rune('a'+(i%26))), "ElementWiseAdd", nil, []Tensor{sumT, ti}, []Tensor{nxt}); err != nil {
				t.Fatalf("AddNode %d: %v", i, err)
			}
			sumT = nxt
		}
	}
	if err := g.Finalize(); err != nil {
		t.Fatalf("Finalize: %v", err)
	}

	plan := NewExecPlan(g, inMetas, outMetas)
	if !plan.EnableZeroCopy() {
		t.Fatalf("EnableZeroCopy returned false for 125-tensor graph!")
	}
	if !plan.IsZeroCopy() {
		t.Fatalf("IsZeroCopy should be true")
	}

	// Fill all 64 inputs with 0.25 -> final sum should be 64 * 0.25 = 16.0!
	f16Qtr := float32ToFP16Bits(0.25)
	for i := 0; i < nIn; i++ {
		buf := plan.InputBuf(i)
		for off := 0; off < len(buf); off += 2 {
			binary.LittleEndian.PutUint16(buf[off:], f16Qtr)
		}
	}
	if err := plan.Run(); err != nil {
		t.Fatalf("ZeroCopy Run 1: %v", err)
	}
	lastOut := plan.OutputBuf(len(outMetas) - 1)
	got1 := fp16BitsToFloat32(binary.LittleEndian.Uint16(lastOut[0:]))
	if math.Abs(float64(got1-16.0)) > 0.05 {
		t.Fatalf("ZeroCopy Run 1: got %.3f, want 16.0", got1)
	}

	// Modify input[0] element 0 directly from CPU (+4.0 -> 4.25) -> final sum = 20.0!
	binary.LittleEndian.PutUint16(plan.InputBuf(0)[0:], float32ToFP16Bits(4.25))
	if err := plan.Run(); err != nil {
		t.Fatalf("ZeroCopy Run 2: %v", err)
	}
	got2 := fp16BitsToFloat32(binary.LittleEndian.Uint16(lastOut[0:]))
	if math.Abs(float64(got2-20.0)) > 0.05 {
		t.Fatalf("ZeroCopy live CPU-write coherence failed: got %.3f, want 20.0", got2)
	}

	allocs := testing.AllocsPerRun(10, func() {
		if err := plan.Run(); err != nil {
			t.Fatalf("ZeroCopy Run alloc check: %v", err)
		}
	})
	t.Logf("ZeroCopy 125-tensor plan verified! run1=%.2f run2=%.2f allocs/op=%.1f", got1, got2, allocs)
	if allocs != 0 {
		t.Fatalf("expected 0 allocs/op on ZeroCopy Run, got %.1f", allocs)
	}
}

func TestGraphConfigHTPFlags(t *testing.T) {
	if !Available() {
		t.Skip("QNN HTP NPU not available on this host")
	}
	sess, err := Open(PowerBurst)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer sess.Close()

	ctx, err := sess.NewContext()
	if err != nil {
		t.Fatalf("NewContext: %v", err)
	}
	defer ctx.Close()

	g, err := ctx.NewGraph("htp_flags_test", GraphConfig{
		Precision:         PrecisionFloat16,
		OptLevel:          2.0,
		EnableDLBC:        true,
		NumHVXThreads:     4,
		WeightsPacking:    true,
		AssumeSameQuant:   true,
		ShareIOBuffer:     true,
		AdvancedActFusion: true,
	})
	if err != nil {
		t.Fatalf("NewGraph with HTP flags: %v", err)
	}
	inT, err := g.AddTensor("in", TensorAppWrite, DataTypeFloat16, QuantNone(), []uint32{1, 1, 1, 16}, nil)
	if err != nil {
		t.Fatalf("AddTensor in: %v", err)
	}
	outT, err := g.AddTensor("out", TensorAppRead, DataTypeFloat16, QuantNone(), []uint32{1, 1, 1, 16}, nil)
	if err != nil {
		t.Fatalf("AddTensor out: %v", err)
	}
	if err := g.AddNode("add", "ElementWiseAdd", nil, []Tensor{inT, inT}, []Tensor{outT}); err != nil {
		t.Fatalf("AddNode: %v", err)
	}
	if err := g.Finalize(); err != nil {
		t.Fatalf("Finalize: %v", err)
	}
	plan := NewExecPlan(g, []TensorMeta{inT.Meta()}, []TensorMeta{outT.Meta()})
	plan.EnableZeroCopy()
	defer plan.Close()
	binary.LittleEndian.PutUint16(plan.InputBuf(0)[0:], float32ToFP16Bits(3.5))
	if err := plan.Run(); err != nil {
		t.Fatalf("Run: %v", err)
	}
	got := fp16BitsToFloat32(binary.LittleEndian.Uint16(plan.OutputBuf(0)[0:]))
	if math.Abs(float64(got-7.0)) > 0.01 {
		t.Fatalf("got %.3f, want 7.0", got)
	}
}
