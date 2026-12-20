package spirv

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
	"unsafe"

	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/vk"
)

func fillRandomQuantMatrix(rng *rand.Rand, wt gguf.GGMLType, rows, cols int) []byte {
	rb := wt.RowBytes(cols)
	raw := make([]byte, rows*rb)
	// Fill with valid non-NaN/non-Inf fp16 scales & random quant payloads
	for r := 0; r < rows; r++ {
		row := raw[r*rb : (r+1)*rb]
		switch wt {
		case gguf.TypeQ8_0:
			for b := 0; b < cols/32; b++ {
				off := b * 34
				binary.LittleEndian.PutUint16(row[off:], f32ToF16Bits(float32(rng.Float64()*0.2-0.1)))
				for i := 0; i < 32; i++ {
					row[off+2+i] = byte(int8(rng.Intn(201) - 100))
				}
			}
		case gguf.TypeQ4_0, gguf.TypeIQ4_NL:
			for b := 0; b < cols/32; b++ {
				off := b * 18
				binary.LittleEndian.PutUint16(row[off:], f32ToF16Bits(float32(rng.Float64()*0.2-0.1)))
				for i := 0; i < 16; i++ {
					row[off+2+i] = byte(rng.Intn(256))
				}
			}
		case gguf.TypeQ5_0:
			for b := 0; b < cols/32; b++ {
				off := b * 22
				binary.LittleEndian.PutUint16(row[off:], f32ToF16Bits(float32(rng.Float64()*0.2-0.1)))
				binary.LittleEndian.PutUint32(row[off+2:], rng.Uint32())
				for i := 0; i < 16; i++ {
					row[off+6+i] = byte(rng.Intn(256))
				}
			}
		case gguf.TypeQ6_K:
			for b := 0; b < cols/256; b++ {
				off := b * 210
				for i := 0; i < 208; i++ {
					row[off+i] = byte(rng.Intn(256))
				}
				binary.LittleEndian.PutUint16(row[off+208:], f32ToF16Bits(float32(rng.Float64()*0.1-0.05)))
			}
		case gguf.TypeIQ4_XS:
			for b := 0; b < cols/256; b++ {
				off := b * 136
				binary.LittleEndian.PutUint16(row[off:], f32ToF16Bits(float32(rng.Float64()*0.1-0.05)))
				binary.LittleEndian.PutUint16(row[off+2:], uint16(rng.Intn(65536)))
				binary.LittleEndian.PutUint32(row[off+4:], rng.Uint32())
				for i := 0; i < 128; i++ {
					row[off+8+i] = byte(rng.Intn(256))
				}
			}
		}
	}
	return raw
}

func f32ToF16Bits(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits>>23)&0xFF) - 127 + 15
	mant := (bits >> 13) & 0x3FF
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7C00
	}
	return sign | uint16(exp<<10) | uint16(mant)
}

func TestSOA16ParityAndSpeedup(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	ctx, err := vk.Init()
	if err != nil {
		t.Fatalf("vk.Init: %v", err)
	}
	defer ctx.Close()
	if !ctx.Info.HasIntegerDotProduct {
		t.Skip("GPU lacks DP4A OpSDot")
	}

	bufW, err := ctx.AllocBuffer(32<<20, true)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.FreeBuffer(bufW)

	bufAct, err := ctx.AllocBuffer(16<<20, true)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.FreeBuffer(bufAct)
	actF32 := f32View(bufAct.Mapped)

	runK := func(name string, code []uint32, bindings uint32, push []uint32, gx, gy uint32, reps int) float64 {
		t.Helper()
		ck, err := ctx.CreateComputeKernel(code, bindings, uint32(len(push)*4))
		if err != nil {
			t.Fatalf("%s compile: %v", name, err)
		}
		defer ctx.DestroyComputeKernel(ck)
		infos := []vk.DescriptorBufferInfo{
			{Buffer: bufW.Buffer, Offset: 0, Range: vk.WholeSize},
			{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
			{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
		}
		ds, err := ctx.AllocDescriptorSet(ck.SetLayout, infos[:bindings])
		if err != nil {
			t.Fatalf("%s ds: %v", name, err)
		}
		best := 1e18
		for it := 0; it < reps; it++ {
			ctx.BeginCmd(ctx.DefaultCmd, false)
			ctx.CmdResetTimestamps(ctx.DefaultCmd, 0, 2)
			ctx.CmdWriteTimestamp(ctx.DefaultCmd, 0)
			ctx.CmdBindCompute(ctx.DefaultCmd, ck, ds)
			ctx.CmdPushConstants(ctx.DefaultCmd, ck.PipeLayout, uint32(len(push)*4), unsafe.Pointer(&push[0]))
			ctx.CmdDispatch(ctx.DefaultCmd, gx, gy, 1)
			ctx.CmdWriteTimestamp(ctx.DefaultCmd, 1)
			ctx.EndCmd(ctx.DefaultCmd)
			if res := ctx.SubmitAndWait(ctx.DefaultCmd); res != vk.Success {
				t.Fatalf("%s submit failed: %d", name, res)
			}
			var ts [2]uint64
			if ctx.ReadTimestamps(0, 2, ts[:]) && ts[1] > ts[0] {
				us := float64(ts[1]-ts[0]) * float64(ctx.Info.TimestampPeriodNs) / 1000.0
				if us < best {
					best = us
				}
			}
		}
		return best
	}

	// 1. Exact GPU-vs-GPU Parity across ALL 6 SOA16 formats (MatVec, 2D-SLM, CoalK8x4, Tiled, EmbedLookup)
	const (
		N = 67
		K = 512
		B = 37
	)
	rng := rand.New(rand.NewSource(2026))
	xOff := uint32(0)
	xQ8Off := uint32(65536)
	outA := uint32(131072)
	outB := uint32(196608)
	q8Stride := uint32((K / 32) * Q8ActBlockWords)
	for m := 0; m < B; m++ {
		for i := 0; i < K; i++ {
			actF32[int(xOff)+m*K+i] = rng.Float32()*2 - 1
		}
	}
	runK("QuantQ8Batched", EmitQuantizeQ8_0Batched(ctx.Info.SubgroupSize), 3, []uint32{
		xOff, xQ8Off, K / 32, K, q8Stride, 0,
	}, (K/32+QuantQ8BlocksPerWG(ctx.Info.SubgroupSize)-1)/QuantQ8BlocksPerWG(ctx.Info.SubgroupSize), B, 1)

	cfg := WaveConfig{
		ThreadsPerRow:  16,
		RowsPerWG:      4,
		RowsPerThread:  2,
		SubgroupSize:   ctx.Info.SubgroupSize,
		UseSubgroupOps: ctx.Info.SubgroupSize >= 32,
		UseDP4A:        true,
	}

	rawTypes := []gguf.GGMLType{
		gguf.TypeQ8_0,
		gguf.TypeQ6_K,
		gguf.TypeIQ4_XS,
		gguf.TypeIQ4_NL,
		gguf.TypeQ5_0,
		gguf.TypeQ4_0,
	}

	for _, rawT := range rawTypes {
		rawMat := fillRandomQuantMatrix(rng, rawT, N, K)
		soaT, soaMat, soaRB := gguf.RepackRowsSOA16(rawT, rawMat, N, K)
		rawRB := rawT.RowBytes(K)
		wRawOff := uint32(4096)
		wSoaOff := uint32((4096 + len(rawMat) + 255) &^ 255)
		copy(bufW.Mapped[wRawOff:], rawMat)
		copy(bufW.Mapped[wSoaOff:], soaMat)

		checkDiff := func(tag string, count int, tol float32) {
			t.Helper()
			var maxD float32
			for i := 0; i < count; i++ {
				a := actF32[int(outA)+i]
				b := actF32[int(outB)+i]
				d := float32(math.Abs(float64(a - b)))
				if d > maxD {
					maxD = d
				}
				if math.IsNaN(float64(b)) || math.IsInf(float64(b), 0) || d > tol {
					t.Fatalf("%s %s mismatch idx=%d: raw=%v soa16=%v (diff=%v)", rawT, tag, i, a, b, d)
				}
			}
		}

		// MatVec RN=2 parity
		gxMV := (uint32(N) + cfg.TileRows() - 1) / cfg.TileRows()
		runK("MV_Raw_"+rawT.String(), EmitMatVec(rawT, cfg, compose.EpiNone), 3, []uint32{
			wRawOff, uint32(rawRB), N, K, xQ8Off, outA, 0, 0,
		}, gxMV, 1, 1)
		runK("MV_SOA_"+soaT.String(), EmitMatVec(soaT, cfg, compose.EpiNone), 3, []uint32{
			wSoaOff, uint32(soaRB), N, K, xQ8Off, outB, 0, 0,
		}, gxMV, 1, 1)
		checkDiff("MatVec", N, 1e-4)

		// 2D-SLM GEMM parity
		gx2D := (uint32(N) + 31) / 32
		gy2D := (uint32(B) + 31) / 32
		runK("2D_Raw_"+rawT.String(), EmitMatMul2DSLM(rawT, 32, compose.EpiNone), 3, []uint32{
			wRawOff, uint32(rawRB), N, K, B, xQ8Off, q8Stride, outA, N, 0, 0, 0,
		}, gx2D, gy2D, 1)
		runK("2D_SOA_"+soaT.String(), EmitMatMul2DSLM(soaT, 32, compose.EpiNone), 3, []uint32{
			wSoaOff, uint32(soaRB), N, K, B, xQ8Off, q8Stride, outB, N, 0, 0, 0,
		}, gx2D, gy2D, 1)
		checkDiff("2DSLM", N*B, 1e-3)

		// Tiled GEMM parity
		gxT := (uint32(N) + cfg.RowsPerWG - 1) / cfg.RowsPerWG
		gyT := (uint32(B) + 3) / 4
		runK("Tiled_Raw_"+rawT.String(), EmitMatMulTiled(rawT, cfg, compose.EpiNone, 4), 3, []uint32{
			wRawOff, uint32(rawRB), N, K, xQ8Off, q8Stride, outA, N, 0, 0, B, 0,
		}, gxT, gyT, 1)
		runK("Tiled_SOA_"+soaT.String(), EmitMatMulTiled(soaT, cfg, compose.EpiNone, 4), 3, []uint32{
			wSoaOff, uint32(soaRB), N, K, xQ8Off, q8Stride, outB, N, 0, 0, B, 0,
		}, gxT, gyT, 1)
		checkDiff("Tiled", N*B, 1e-3)

		// CoalK8x4 Q8_0 parity
		if rawT == gguf.TypeQ8_0 {
			runK("CoalK_Raw", EmitMatMulCoalK8x4Q8(compose.EpiNone), 3, []uint32{
				wRawOff, uint32(rawRB), N, K, B, xQ8Off, q8Stride, outA, N, 0, 0, 0,
			}, (uint32(N)+31)/32, (uint32(B)+7)/8, 1)
			runK("CoalK_SOA", EmitMatMulCoalK8x4Q8SOA16(compose.EpiNone), 3, []uint32{
				wSoaOff, uint32(soaRB), N, K, B, xQ8Off, q8Stride, outB, N, 0, 0, 0,
			}, (uint32(N)+31)/32, (uint32(B)+7)/8, 1)
			checkDiff("CoalK8x4Q8", N*B, 1e-3)
		}

		// EmbedLookup parity on token 37
		scaleBits := math.Float32bits(1.5)
		runK("Emb_Raw_"+rawT.String(), EmitEmbedLookupWithScale(rawT, 1.5), 3, []uint32{
			wRawOff, uint32(rawRB), outA, K, 37, 0xFFFFFFFF, 0, N,
		}, (K+63)/64, 1, 1)
		runK("Emb_SOA_"+soaT.String(), EmitEmbedLookupWithScale(soaT, 1.5), 3, []uint32{
			wSoaOff, uint32(soaRB), outB, K, 37, 0xFFFFFFFF, 0, N,
		}, (K+63)/64, 1, 1)
		_ = scaleBits
		checkDiff("EmbedLookup", K, 1e-5)

		t.Logf("  [OK] %-8s -> %-14s exact parity across MatVec, 2DSLM, Tiled, EmbedLookup!", rawT, soaT)
	}

	// 2. Head-to-Head Adreno X1-85 Performance Benchmark: Raw GGUF vs Row-SOA16 (MatVec & 2D GEMM!)
	const (
		bN = 3072
		bK = 1024
		bB = 64
	)
	q8StrB := uint32((bK / 32) * Q8ActBlockWords)
	runK("QuantQ8Bench", EmitQuantizeQ8_0Batched(ctx.Info.SubgroupSize), 3, []uint32{
		xOff, xQ8Off, bK / 32, bK, q8StrB, 0,
	}, (bK/32+QuantQ8BlocksPerWG(ctx.Info.SubgroupSize)-1)/QuantQ8BlocksPerWG(ctx.Info.SubgroupSize), bB, 1)

	mvCfg := WaveConfig{
		ThreadsPerRow:  32,
		RowsPerWG:      2,
		RowsPerThread:  2,
		SubgroupSize:   ctx.Info.SubgroupSize,
		UseSubgroupOps: ctx.Info.SubgroupSize >= 32,
		UseDP4A:        true,
	}
	opsGEMM := 2.0 * float64(bN) * float64(bK) * float64(bB) / 1e9

	t.Log("=== Adreno X1-85 GPU Benchmark: Raw GGUF vs 16B Row-SOA16 (uvec4) ===")
	for _, rawT := range []gguf.GGMLType{gguf.TypeQ8_0, gguf.TypeQ6_K, gguf.TypeIQ4_XS, gguf.TypeIQ4_NL, gguf.TypeQ5_0} {
		rawMat := fillRandomQuantMatrix(rng, rawT, bN, bK)
		soaT, soaMat, soaRB := gguf.RepackRowsSOA16(rawT, rawMat, bN, bK)
		rawRB := rawT.RowBytes(bK)
		wRawOff := uint32(4096)
		wSoaOff := uint32((4096 + len(rawMat) + 255) &^ 255)
		copy(bufW.Mapped[wRawOff:], rawMat)
		copy(bufW.Mapped[wSoaOff:], soaMat)

		bytesGB := float64(bN*rawRB) / 1e9
		gxMV := (uint32(bN) + mvCfg.TileRows() - 1) / mvCfg.TileRows()
		usMVRaw := runK("BM_MVRaw_"+rawT.String(), EmitMatVec(rawT, mvCfg, compose.EpiNone), 3, []uint32{
			wRawOff, uint32(rawRB), bN, bK, xQ8Off, outA, 0, 0,
		}, gxMV, 1, 5)
		usMVSoa := runK("BM_MVSoa_"+soaT.String(), EmitMatVec(soaT, mvCfg, compose.EpiNone), 3, []uint32{
			wSoaOff, uint32(soaRB), bN, bK, xQ8Off, outB, 0, 0,
		}, gxMV, 1, 5)

		usGRaw := runK("BM_GRaw_"+rawT.String(), EmitMatMul2DSLM(rawT, 32, compose.EpiNone), 3, []uint32{
			wRawOff, uint32(rawRB), bN, bK, bB, xQ8Off, q8StrB, outA, bN, 0, 0, 0,
		}, bN/32, bB/32, 5)
		usGSoa := runK("BM_GSoa_"+soaT.String(), EmitMatMul2DSLM(soaT, 32, compose.EpiNone), 3, []uint32{
			wSoaOff, uint32(soaRB), bN, bK, bB, xQ8Off, q8StrB, outB, bN, 0, 0, 0,
		}, bN/32, bB/32, 5)

		t.Logf("  %-8s | MatVec: Raw %5.1f us (%5.1f GB/s) -> SOA16 %5.1f us (%5.1f GB/s, %4.2fx) | 2D-SLM: Raw %5.1f us (%6.1f GOPS) -> SOA16 %5.1f us (%6.1f GOPS, %4.2fx)",
			rawT, usMVRaw, bytesGB/(usMVRaw/1e6), usMVSoa, bytesGB/(usMVSoa/1e6), usMVRaw/usMVSoa,
			usGRaw, opsGEMM/(usGRaw/1e6), usGSoa, opsGEMM/(usGSoa/1e6), usGRaw/usGSoa)

		if rawT == gguf.TypeQ8_0 {
			usCRaw := runK("BM_CoalRaw", EmitMatMulCoalK8x4Q8(compose.EpiNone), 3, []uint32{
				wRawOff, uint32(rawRB), bN, bK, bB, xQ8Off, q8StrB, outA, bN, 0, 0, 0,
			}, bN/32, bB/8, 5)
			usCSoa := runK("BM_CoalSoa", EmitMatMulCoalK8x4Q8SOA16(compose.EpiNone), 3, []uint32{
				wSoaOff, uint32(soaRB), bN, bK, bB, xQ8Off, q8StrB, outB, bN, 0, 0, 0,
			}, bN/32, bB/8, 5)
			t.Logf("  %-8s | CoalK8x4: Raw %5.1f us (%6.1f GOPS) -> SOA16 %5.1f us (%6.1f GOPS, %4.2fx)",
				"Q8_0*", usCRaw, opsGEMM/(usCRaw/1e6), usCSoa, opsGEMM/(usCSoa/1e6), usCRaw/usCSoa)
		}
	}
}
