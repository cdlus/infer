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
	"github.com/cdlus/infer/internal/kernel"
)

func makeCleanQuantMatrixGPU(rng *rand.Rand, wt gguf.GGMLType, n, k int) ([]byte, int) {
	bs := wt.BlockSize()
	ts := wt.TypeSize()
	rowBytes := (k / bs) * ts
	raw := make([]byte, n*rowBytes)
	for i := range raw {
		raw[i] = byte(rng.Intn(256))
	}
	for r := 0; r < n; r++ {
		row := raw[r*rowBytes : (r+1)*rowBytes]
		if wt == gguf.TypeBF16 {
			for i := 0; i < k; i++ {
				v := float32(rng.NormFloat64() * 0.5)
				binary.LittleEndian.PutUint16(row[i*2:i*2+2], uint16(math.Float32bits(v)>>16))
			}
			continue
		}
		nb := k / bs
		for b := 0; b < nb; b++ {
			blk := row[b*ts : (b+1)*ts]
			d := kernel.F32ToF16(float32(rng.NormFloat64() * 0.04))
			dmin := kernel.F32ToF16(float32(rng.Float64() * 0.03))
			switch wt {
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
			case gguf.TypeIQ4_NL, gguf.TypeIQ4_XS:
				binary.LittleEndian.PutUint16(blk[0:2], d)
			}
		}
	}
	return raw, rowBytes
}

func TestExtraQuantFormatsGPU(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	ctx, err := vk.Init()
	if err != nil {
		t.Fatalf("vk.Init: %v", err)
	}
	defer ctx.Close()

	rng := rand.New(rand.NewSource(2026))
	// K=288 for 32-elem types gives odd rowBytes for IQ4_NL (9*18=162, mod 4 == 2),
	// K=256 for 256-elem types gives odd rowBytes for Q3_K (110, mod 4 == 2) & Q6_K (210, mod 4 == 2).
	// This specifically tests both even & odd 2-byte block alignment on Adreno hardware!
	cases := []struct {
		wt gguf.GGMLType
		k  int
	}{
		{gguf.TypeBF16, 256},
		{gguf.TypeQ4_1, 288},
		{gguf.TypeQ5_1, 288},
		{gguf.TypeQ2_K, 256},
		{gguf.TypeQ3_K, 256},
		{gguf.TypeQ4_K, 256},
		{gguf.TypeQ5_K, 256},
		{gguf.TypeQ6_K, 256},
		{gguf.TypeIQ4_NL, 288},
		{gguf.TypeIQ4_XS, 256},
	}

	const N = 19
	const actF32Off = 0
	const outOff = 1024
	const xQ8WordOff = 2048

	bufW, err := ctx.AllocBuffer(1<<20, true)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.FreeBuffer(bufW)

	bufAct, err := ctx.AllocBuffer(1<<20, true)
	if err != nil {
		t.Fatal(err)
	}
	defer ctx.FreeBuffer(bufAct)
	actF32 := f32View(bufAct.Mapped)

	infos := []vk.DescriptorBufferInfo{
		{Buffer: bufW.Buffer, Offset: 0, Range: vk.WholeSize},
		{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
		{Buffer: bufAct.Buffer, Offset: 0, Range: vk.WholeSize},
	}

	qCK, err := ctx.CreateComputeKernel(EmitQuantizeQ8_0(ctx.Info.SubgroupSize), 3, 16)
	if err != nil {
		t.Fatalf("QuantizeQ8_0 compile: %v", err)
	}
	defer ctx.DestroyComputeKernel(qCK)
	qDS, err := ctx.AllocDescriptorSet(qCK.SetLayout, infos[:3])
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range cases {
		raw, rowBytes := makeCleanQuantMatrixGPU(rng, tc.wt, N, tc.k)
		clear(bufW.Mapped[:len(raw)+64])
		copy(bufW.Mapped, raw)

		x := make([]float32, tc.k)
		for i := range x {
			x[i] = float32(rng.NormFloat64() * 0.5)
		}
		// Also compute exact reference for GPU Q8_0-quantized activations (float32 block scale d = amax/127)
		// so we prove bit-exactness of all DP4A integer unpacking & dot products independent of Q8 rounding!
		xQ8Deq := make([]float32, tc.k)
		for blk := 0; blk < tc.k/32; blk++ {
			var amax float32
			for i := 0; i < 32; i++ {
				v := float32(math.Abs(float64(x[blk*32+i])))
				if v > amax {
					amax = v
				}
			}
			d := amax / 127.0
			var invD float32
			if amax > 0 {
				invD = 127.0 / amax
			}
			for i := 0; i < 32; i++ {
				sc := x[blk*32+i] * invD
				if sc > 0 {
					sc += 0.5
				} else {
					sc -= 0.5
				}
				if sc > 127 {
					sc = 127
				} else if sc < -127 {
					sc = -127
				}
				xQ8Deq[blk*32+i] = d * float32(int32(sc))
			}
		}

		refOut := make([]float32, N)
		refOutQ8 := make([]float32, N)
		rowF32 := make([]float32, tc.k)
		for r := 0; r < N; r++ {
			kernel.DequantizeRow(tc.wt, raw[r*rowBytes:(r+1)*rowBytes], rowF32)
			var s, sQ8 float32
			for i := 0; i < tc.k; i++ {
				s += rowF32[i] * x[i]
				sQ8 += rowF32[i] * xQ8Deq[i]
			}
			refOut[r] = s
			refOutQ8[r] = sQ8
		}
		copy(actF32[actF32Off:], x)

		// 1. F32 MatVec path
		t.Run(tc.wt.String()+"_F32", func(t *testing.T) {
			cfg := WaveConfig{ThreadsPerRow: 16, RowsPerWG: 4, SubgroupSize: ctx.Info.SubgroupSize, UseSubgroupOps: ctx.Info.SubgroupSize >= 16, UseDP4A: false}
			ck, err := ctx.CreateComputeKernel(EmitMatVec(tc.wt, cfg, compose.EpiNone), 2, 32)
			if err != nil {
				t.Fatalf("compile: %v", err)
			}
			defer ctx.DestroyComputeKernel(ck)
			ds, err := ctx.AllocDescriptorSet(ck.SetLayout, infos[:2])
			if err != nil {
				t.Fatal(err)
			}
			pc := [8]uint32{0, uint32(rowBytes), N, uint32(tc.k), actF32Off, outOff, 0, 0}
			ctx.BeginCmd(ctx.DefaultCmd, false)
			ctx.CmdBindCompute(ctx.DefaultCmd, ck, ds)
			ctx.CmdPushConstants(ctx.DefaultCmd, ck.PipeLayout, 32, unsafe.Pointer(&pc[0]))
			ctx.CmdDispatch(ctx.DefaultCmd, (N+cfg.RowsPerWG-1)/cfg.RowsPerWG, 1, 1)
			ctx.EndCmd(ctx.DefaultCmd)
			if res := ctx.SubmitAndWait(ctx.DefaultCmd); res != vk.Success {
				t.Fatalf("submit failed: %d", res)
			}
			for r := 0; r < N; r++ {
				got := actF32[outOff+r]
				diff := float32(math.Abs(float64(got - refOut[r])))
				tol := float32(1e-3) * float32(math.Max(1.0, math.Abs(float64(refOut[r]))))
				if diff > tol {
					t.Fatalf("row %d F32 mismatch: got=%v want=%v diff=%v", r, got, refOut[r], diff)
				}
			}
		})

		// 2. DP4A OpSDot MatVec path
		if SupportsDP4A(tc.wt) && ctx.Info.HasIntegerDotProduct {
			t.Run(tc.wt.String()+"_DP4A", func(t *testing.T) {
				cfg := WaveConfig{ThreadsPerRow: 16, RowsPerWG: 4, SubgroupSize: ctx.Info.SubgroupSize, UseSubgroupOps: ctx.Info.SubgroupSize >= 16, UseDP4A: true}
				ck, err := ctx.CreateComputeKernel(EmitMatVec(tc.wt, cfg, compose.EpiNone), 3, 32)
				if err != nil {
					t.Fatalf("compile: %v", err)
				}
				defer ctx.DestroyComputeKernel(ck)
				ds, err := ctx.AllocDescriptorSet(ck.SetLayout, infos[:3])
				if err != nil {
					t.Fatal(err)
				}

				nBlks := uint32(tc.k / 32)
				bpg := QuantQ8BlocksPerWG(ctx.Info.SubgroupSize)
				qPC := [4]uint32{actF32Off, xQ8WordOff, nBlks, 0}
				mPC := [8]uint32{0, uint32(rowBytes), N, uint32(tc.k), xQ8WordOff, outOff, 0, 0}

				ctx.BeginCmd(ctx.DefaultCmd, false)
				ctx.CmdBindCompute(ctx.DefaultCmd, qCK, qDS)
				ctx.CmdPushConstants(ctx.DefaultCmd, qCK.PipeLayout, 16, unsafe.Pointer(&qPC[0]))
				ctx.CmdDispatch(ctx.DefaultCmd, (nBlks+bpg-1)/bpg, 1, 1)
				ctx.CmdComputeBarrier(ctx.DefaultCmd)
				ctx.CmdBindCompute(ctx.DefaultCmd, ck, ds)
				ctx.CmdPushConstants(ctx.DefaultCmd, ck.PipeLayout, 32, unsafe.Pointer(&mPC[0]))
				ctx.CmdDispatch(ctx.DefaultCmd, (N+cfg.RowsPerWG-1)/cfg.RowsPerWG, 1, 1)
				ctx.EndCmd(ctx.DefaultCmd)
				if res := ctx.SubmitAndWait(ctx.DefaultCmd); res != vk.Success {
					t.Fatalf("submit failed: %d", res)
				}
				for r := 0; r < N; r++ {
					got := actF32[outOff+r]
					diff := float32(math.Abs(float64(got - refOutQ8[r])))
					tol := float32(1e-3) * float32(math.Max(1.0, math.Abs(float64(refOutQ8[r]))))
					if diff > tol {
						t.Fatalf("row %d DP4A mismatch vs exact Q8-act ref: got=%v want=%v diff=%v tol=%v (f32Ref=%v)", r, got, refOutQ8[r], diff, tol, refOut[r])
					}
				}
			})
		}

		// 3. EmbedLookup single-element dequantization (odd row index r=7!)
		t.Run(tc.wt.String()+"_Embed", func(t *testing.T) {
			ck, err := ctx.CreateComputeKernel(EmitEmbedLookup(tc.wt), 3, 24)
			if err != nil {
				t.Fatalf("embed compile: %v", err)
			}
			defer ctx.DestroyComputeKernel(ck)
			ds, err := ctx.AllocDescriptorSet(ck.SetLayout, infos[:3])
			if err != nil {
				t.Fatal(err)
			}
			const tokID = 7
			pc := [6]uint32{0, uint32(rowBytes), outOff, uint32(tc.k), tokID, 0xFFFFFFFF}
			ctx.BeginCmd(ctx.DefaultCmd, false)
			ctx.CmdBindCompute(ctx.DefaultCmd, ck, ds)
			ctx.CmdPushConstants(ctx.DefaultCmd, ck.PipeLayout, 24, unsafe.Pointer(&pc[0]))
			ctx.CmdDispatch(ctx.DefaultCmd, (uint32(tc.k)+63)/64, 1, 1)
			ctx.EndCmd(ctx.DefaultCmd)
			if res := ctx.SubmitAndWait(ctx.DefaultCmd); res != vk.Success {
				t.Fatalf("embed submit failed: %d", res)
			}
			kernel.DequantizeRow(tc.wt, raw[tokID*rowBytes:(tokID+1)*rowBytes], rowF32)
			for i := 0; i < tc.k; i++ {
				got := actF32[outOff+i]
				if float32(math.Abs(float64(got-rowF32[i]))) > 1e-4 {
					t.Fatalf("embed[%d] mismatch: got=%v want=%v", i, got, rowF32[i])
				}
			}
		})
	}
}
