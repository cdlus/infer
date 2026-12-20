package opencl

import (
	"fmt"
	"strings"

	"github.com/cdlus/infer/internal/hires"
)

// BenchmarkReport captures live hardware measurements on the built-in Qualcomm Adreno OpenCL 3.0 driver.
type BenchmarkReport struct {
	Info                DeviceInfo
	Contiguous256MiBOK  bool
	QCOMMLInterfaceAddr uintptr
	PeakFP16GFLOPS      float64
	PeakFP32GFLOPS      float64
	PeakDot8GOPS        float64
	StreamBWGBs         float64
	MatVecQ8SOAGBs      float64
	MatVecQ8SOAUs       float64
	GEMMFP16GFLOPS      float64
	GEMMQ8SOAGOPS       float64
	RecordableReplayOK  bool
	DirectBatchUs       float64
	RecordedReplayUs    float64
}

const adrenoBenchKernelSrc = `
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable

// 1a. Peak FP16 half4 hardware MAD (2x-rate Adreno half ALUs)
__kernel void peak_fp16(__global float* out, uint iters) {
    uint gid = get_global_id(0);
    half4 a0 = (half4)((half)(gid & 7) * (half)0.01h, (half)0.1h, (half)0.2h, (half)0.3h);
    half4 a1 = a0 + (half4)(0.05h);
    half4 a2 = a0 + (half4)(0.10h);
    half4 a3 = a0 + (half4)(0.15h);
    half4 cA = (half4)(0.999h, 0.998h, 0.997h, 0.996h);
    half4 cB = (half4)(0.001h, 0.002h, 0.003h, 0.004h);
    for (uint i = 0; i < iters; i++) {
        for (int r = 0; r < 4; r++) {
            a0 = mad(a0, cA, cB);
            a1 = mad(a1, cA, cB);
            a2 = mad(a2, cA, cB);
            a3 = mad(a3, cA, cB);
        }
    }
    half4 s = (a0 + a1) + (a2 + a3);
    out[gid & 1023] = (float)(s.x + s.y + s.z + s.w);
}

// 1b. Peak FP32 float4 hardware MAD
__kernel void peak_fp32(__global float* out, uint iters) {
    uint gid = get_global_id(0);
    float4 a0 = (float4)((float)(gid & 7) * 0.01f, 0.1f, 0.2f, 0.3f);
    float4 a1 = a0 + (float4)(0.05f);
    float4 a2 = a0 + (float4)(0.10f);
    float4 a3 = a0 + (float4)(0.15f);
    float4 cA = (float4)(0.999f, 0.998f, 0.997f, 0.996f);
    float4 cB = (float4)(0.001f, 0.002f, 0.003f, 0.004f);
    for (uint i = 0; i < iters; i++) {
        for (int r = 0; r < 4; r++) {
            a0 = mad(a0, cA, cB);
            a1 = mad(a1, cA, cB);
            a2 = mad(a2, cA, cB);
            a3 = mad(a3, cA, cB);
        }
    }
    float4 s = (a0 + a1) + (a2 + a3);
    out[gid & 1023] = s.x + s.y + s.z + s.w;
}

// 2. Peak OpenCL 3.0 u8x4 dot_acc_sat
__kernel void peak_dot8(__global uint* out, uint iters) {
    uint gid = get_global_id(0);
    uint a0 = gid | 0x01020304u;
    uint a1 = a0 + 1u, a2 = a0 + 2u, a3 = a0 + 3u;
    uint a4 = a0 + 4u, a5 = a0 + 5u, a6 = a0 + 6u, a7 = a0 + 7u;
    uchar4 v = (uchar4)(1, 2, 3, 4);
    for (uint i = 0; i < iters; i++) {
        for (int r = 0; r < 4; r++) {
            a0 = dot_acc_sat(as_uchar4(a1 ^ 0x05060708u), v, a0);
            a1 = dot_acc_sat(as_uchar4(a2 ^ 0x05060708u), v, a1);
            a2 = dot_acc_sat(as_uchar4(a3 ^ 0x05060708u), v, a2);
            a3 = dot_acc_sat(as_uchar4(a4 ^ 0x05060708u), v, a3);
            a4 = dot_acc_sat(as_uchar4(a5 ^ 0x05060708u), v, a4);
            a5 = dot_acc_sat(as_uchar4(a6 ^ 0x05060708u), v, a5);
            a6 = dot_acc_sat(as_uchar4(a7 ^ 0x05060708u), v, a6);
            a7 = dot_acc_sat(as_uchar4(a0 ^ 0x05060708u), v, a7);
        }
    }
    out[gid & 1023] = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
}

// 3. Coalesced 128-bit uint4 LPDDR5X Streaming Bandwidth (32 MiB)
__kernel void bw_stream_u4(__global const uint4* W, __global uint* out, uint nVec4) {
    uint gid = get_global_id(0);
    uint stride = get_global_size(0);
    uint4 acc = (uint4)(0);
    for (uint i = gid; i < nVec4; i += stride) {
        acc ^= W[i];
    }
    if (gid < 1024) out[gid] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}

// 4. Subgroup-Coalesced 128-bit uint4 Q8_0_SOA16 MatVec (RN=2 rows/thread, WG=64 = 1 Wave64, 32 lanes/row!)
//    Directly apples-to-apples with our Vulkan SPIR-V Q8_0_SOA16 MatVec!
__kernel void matvec_q8_soa16(__global const uint4* W, __global const uint* Xq, __global const float* Xs,
                              __global float* Y, uint N, uint nBlks, uint rowVec4Stride) {
    uint lid = get_local_id(0);
    uint lane = lid & 31u;
    uint halfW = lid >> 5;
    uint row0 = (get_group_id(0) * 4u) + halfW * 2u;
    uint row1 = row0 + 1u;
    if (row0 >= N) return;

    uint base0 = row0 * rowVec4Stride;
    uint base1 = (row1 < N ? row1 : row0) * rowVec4Stride;
    __global const ushort* dPtr0 = (__global const ushort*)(W + base0 + nBlks * 2u);
    __global const ushort* dPtr1 = (__global const ushort*)(W + base1 + nBlks * 2u);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint blk = lane; blk < nBlks; blk += 32u) {
        float dx = Xs[blk];
        uint4 x0 = vload4(0, Xq + blk * 8u);
        uint4 x1 = vload4(0, Xq + blk * 8u + 4u);

        uint4 w0a = W[base0 + blk * 2u];
        uint4 w0b = W[base0 + blk * 2u + 1u];
        float dw0 = (float)as_half(dPtr0[blk]);
        int i0 = dot_acc_sat(as_char4(w0a.x), as_char4(x0.x), 0);
        i0 = dot_acc_sat(as_char4(w0a.y), as_char4(x0.y), i0);
        i0 = dot_acc_sat(as_char4(w0a.z), as_char4(x0.z), i0);
        i0 = dot_acc_sat(as_char4(w0a.w), as_char4(x0.w), i0);
        i0 = dot_acc_sat(as_char4(w0b.x), as_char4(x1.x), i0);
        i0 = dot_acc_sat(as_char4(w0b.y), as_char4(x1.y), i0);
        i0 = dot_acc_sat(as_char4(w0b.z), as_char4(x1.z), i0);
        i0 = dot_acc_sat(as_char4(w0b.w), as_char4(x1.w), i0);
        sum0 = mad(dw0 * dx, (float)i0, sum0);

        uint4 w1a = W[base1 + blk * 2u];
        uint4 w1b = W[base1 + blk * 2u + 1u];
        float dw1 = (float)as_half(dPtr1[blk]);
        int i1 = dot_acc_sat(as_char4(w1a.x), as_char4(x0.x), 0);
        i1 = dot_acc_sat(as_char4(w1a.y), as_char4(x0.y), i1);
        i1 = dot_acc_sat(as_char4(w1a.z), as_char4(x0.z), i1);
        i1 = dot_acc_sat(as_char4(w1a.w), as_char4(x0.w), i1);
        i1 = dot_acc_sat(as_char4(w1b.x), as_char4(x1.x), i1);
        i1 = dot_acc_sat(as_char4(w1b.y), as_char4(x1.y), i1);
        i1 = dot_acc_sat(as_char4(w1b.z), as_char4(x1.z), i1);
        i1 = dot_acc_sat(as_char4(w1b.w), as_char4(x1.w), i1);
        sum1 = mad(dw1 * dx, (float)i1, sum1);
    }
    // 32-lane butterfly reduction within each half of Wave64 (0 SLM barriers!)
    for (uint m = 16u; m >= 1u; m >>= 1) {
        sum0 += sub_group_shuffle_xor(sum0, m);
        sum1 += sub_group_shuffle_xor(sum1, m);
    }
    if (lane == 0u) {
        Y[row0] = sum0;
        if (row1 < N) Y[row1] = sum1;
    }
}

// 5. FP16 2D SLM-Blocked GEMM (3072 x 1024, B=64, WG=8x8, tile 32x32, half4 hardware MAD)
__kernel void gemm_fp16_slm(__global const half4* W, __global const half4* X, __global float* Y,
                            uint N, uint K4, uint B) {
    __local half4 sX[32][4];
    __local half4 sW[32][4];
    uint tx = get_local_id(0);
    uint ty = get_local_id(1);
    uint tid = ty * 8u + tx;
    uint nBase = get_group_id(0) * 32u;
    uint mBase = get_group_id(1) * 32u;

    half4 acc[4][4];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = (half4)(0.0h);

    uint rowL = tid >> 1;
    uint halfL = tid & 1u;
    for (uint kb = 0; kb < K4; kb += 4u) {
        sX[rowL][halfL*2u + 0u] = X[(mBase + rowL) * K4 + kb + halfL*2u + 0u];
        sX[rowL][halfL*2u + 1u] = X[(mBase + rowL) * K4 + kb + halfL*2u + 1u];
        sW[rowL][halfL*2u + 0u] = W[(nBase + rowL) * K4 + kb + halfL*2u + 0u];
        sW[rowL][halfL*2u + 1u] = W[(nBase + rowL) * K4 + kb + halfL*2u + 1u];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int k = 0; k < 4; k++) {
            half4 x0 = sX[tx +  0u][k], x1 = sX[tx +  8u][k], x2 = sX[tx + 16u][k], x3 = sX[tx + 24u][k];
            half4 w0 = sW[ty +  0u][k], w1 = sW[ty +  8u][k], w2 = sW[ty + 16u][k], w3 = sW[ty + 24u][k];
            acc[0][0] = mad(w0, x0, acc[0][0]); acc[0][1] = mad(w1, x0, acc[0][1]); acc[0][2] = mad(w2, x0, acc[0][2]); acc[0][3] = mad(w3, x0, acc[0][3]);
            acc[1][0] = mad(w0, x1, acc[1][0]); acc[1][1] = mad(w1, x1, acc[1][1]); acc[1][2] = mad(w2, x1, acc[1][2]); acc[1][3] = mad(w3, x1, acc[1][3]);
            acc[2][0] = mad(w0, x2, acc[2][0]); acc[2][1] = mad(w1, x2, acc[2][1]); acc[2][2] = mad(w2, x2, acc[2][2]); acc[2][3] = mad(w3, x2, acc[2][3]);
            acc[3][0] = mad(w0, x3, acc[3][0]); acc[3][1] = mad(w1, x3, acc[3][1]); acc[3][2] = mad(w2, x3, acc[3][2]); acc[3][3] = mad(w3, x3, acc[3][3]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            half4 v = acc[i][j];
            Y[(mBase + tx + (uint)i*8u) * N + (nBase + ty + (uint)j*8u)] = (float)(v.x + v.y + v.z + v.w);
        }
    }
}

// 6. Coalesced-K 128-bit uint4 Q8_0_SOA16 2D GEMM (WG=8x8, BM=8, BN=32, 0 SLM, 0 barriers!)
//    Directly apples-to-apples with our Vulkan CoalK8x4Q8SOA16 champion!
__kernel void gemm_q8_soa16(__global const uint4* W, __global const uint4* Xq, __global const float* Xs,
                            __global float* Y, uint N, uint nBlks, uint rowVec4Stride, uint B) {
    uint lane = get_local_id(0); // 0..7 along K
    uint rInWG = get_local_id(1); // 0..7 rows
    uint baseRow = get_group_id(0) * 32u + rInWG * 4u;
    uint baseTok = get_group_id(1) * 8u;
    if (baseRow >= N || baseTok >= B) return;

    float acc[8][4];
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    for (uint kb = lane; kb < nBlks; kb += 8u) {
        uint4 wa[4], wb[4];
        float dw[4];
        for (int j = 0; j < 4; j++) {
            uint r = baseRow + (uint)j;
            uint rBase = r * rowVec4Stride;
            wa[j] = W[rBase + kb * 2u];
            wb[j] = W[rBase + kb * 2u + 1u];
            __global const ushort* dp = (__global const ushort*)(W + rBase + nBlks * 2u);
            dw[j] = (float)as_half(dp[kb]);
        }
        for (int i = 0; i < 8; i++) {
            uint tok = baseTok + (uint)i;
            float dx = Xs[tok * nBlks + kb];
            uint4 xa = Xq[(tok * nBlks + kb) * 2u];
            uint4 xb = Xq[(tok * nBlks + kb) * 2u + 1u];
            for (int j = 0; j < 4; j++) {
                int s = dot_acc_sat(as_char4(wa[j].x), as_char4(xa.x), 0);
                s = dot_acc_sat(as_char4(wa[j].y), as_char4(xa.y), s);
                s = dot_acc_sat(as_char4(wa[j].z), as_char4(xa.z), s);
                s = dot_acc_sat(as_char4(wa[j].w), as_char4(xa.w), s);
                s = dot_acc_sat(as_char4(wb[j].x), as_char4(xb.x), s);
                s = dot_acc_sat(as_char4(wb[j].y), as_char4(xb.y), s);
                s = dot_acc_sat(as_char4(wb[j].z), as_char4(xb.z), s);
                s = dot_acc_sat(as_char4(wb[j].w), as_char4(xb.w), s);
                acc[i][j] = mad(dw[j] * dx, (float)s, acc[i][j]);
            }
        }
    }
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 4; j++) {
            float v = acc[i][j];
            v += sub_group_shuffle_xor(v, 4u);
            v += sub_group_shuffle_xor(v, 2u);
            v += sub_group_shuffle_xor(v, 1u);
            if (lane == 0u) {
                Y[(baseTok + (uint)i) * N + (baseRow + (uint)j)] = v;
            }
        }
    }
}
`

// RunBenchmarkSuite runs the complete Qualcomm Adreno OpenCL 3.0 + cl_qcom_ml_ops +
// cl_qcom_recordable_queues + >128 MiB contiguous buffer benchmark suite on the active GPU.
func (c *Context) RunBenchmarkSuite() (*BenchmarkReport, error) {
	rep := &BenchmarkReport{Info: c.Info}

	// 1. Verify multi-128MiB contiguous unified GPU buffer (breaks past Vulkan's 128 MiB SSBO cap!)
	if bigBuf, err := c.AllocBuffer(256<<20, false); err == nil {
		rep.Contiguous256MiBOK = true
		c.FreeBuffer(bigBuf)
	}

	// 2. Verify live Qualcomm cl_qcom_ml_ops interface vtable retrieval!
	if c.Info.HasQCOMMLOps {
		if addr, err := c.ProbeQCOMMLInterface(5, 0); err == nil && addr != 0 {
			rep.QCOMMLInterfaceAddr = addr
		} else if addr, err := c.ProbeQCOMMLInterface(3, 0); err == nil && addr != 0 {
			rep.QCOMMLInterfaceAddr = addr
		}
	}

	bufW, err := c.AllocBuffer(32<<20, false)
	if err != nil {
		return nil, err
	}
	defer c.FreeBuffer(bufW)
	bufX, err := c.AllocBuffer(8<<20, false)
	if err != nil {
		return nil, err
	}
	defer c.FreeBuffer(bufX)
	bufY, err := c.AllocBuffer(8<<20, false)
	if err != nil {
		return nil, err
	}
	defer c.FreeBuffer(bufY)

	prog, err := c.BuildProgram(adrenoBenchKernelSrc, "-cl-std=CL3.0 -cl-mad-enable -cl-fast-relaxed-math")
	if err != nil {
		return nil, err
	}
	defer c.ReleaseProgram(prog)

	benchKernel := func(name string, gws, lws []uintptr, bind func(*Kernel) error) (float64, error) {
		k, err := c.CreateKernel(prog, name)
		if err != nil {
			return 0, err
		}
		defer c.ReleaseKernel(k)
		if err := bind(k); err != nil {
			return 0, err
		}
		// 2 warmups + best of 5 hardware-profiled runs
		for i := 0; i < 2; i++ {
			if _, err := c.EnqueueProfiled(k, gws, lws); err != nil {
				return 0, err
			}
		}
		best := 1e18
		for i := 0; i < 5; i++ {
			us, err := c.EnqueueProfiled(k, gws, lws)
			if err != nil {
				return 0, err
			}
			if us > 0 && us < best {
				best = us
			}
		}
		return best, nil
	}

	// Peak FP16 & FP32 MAD
	if us, err := benchKernel("peak_fp16", []uintptr{65536}, []uintptr{256}, func(k *Kernel) error {
		_ = c.SetArgBuf(k, 0, bufY)
		return c.SetArgU32(k, 1, 1024)
	}); err == nil && us > 0 {
		ops := 65536.0 * 1024.0 * 16.0 * 8.0 / 1e9
		rep.PeakFP16GFLOPS = ops / (us / 1e6)
	}
	if us, err := benchKernel("peak_fp32", []uintptr{65536}, []uintptr{256}, func(k *Kernel) error {
		_ = c.SetArgBuf(k, 0, bufY)
		return c.SetArgU32(k, 1, 1024)
	}); err == nil && us > 0 {
		ops := 65536.0 * 1024.0 * 16.0 * 8.0 / 1e9
		rep.PeakFP32GFLOPS = ops / (us / 1e6)
	}
	if us, err := benchKernel("peak_dot8", []uintptr{65536}, []uintptr{256}, func(k *Kernel) error {
		_ = c.SetArgBuf(k, 0, bufY)
		return c.SetArgU32(k, 1, 1024)
	}); err == nil && us > 0 {
		ops := 65536.0 * 1024.0 * 32.0 * 8.0 / 1e9
		rep.PeakDot8GOPS = ops / (us / 1e6)
	}
	if us, err := benchKernel("bw_stream_u4", []uintptr{65536}, []uintptr{256}, func(k *Kernel) error {
		_ = c.SetArgBuf(k, 0, bufW)
		_ = c.SetArgBuf(k, 1, bufY)
		return c.SetArgU32(k, 2, (32<<20)/16)
	}); err == nil && us > 0 {
		rep.StreamBWGBs = (float64(32<<20) / 1e9) / (us / 1e6)
	}

	// Subgroup-Coalesced 128-bit Q8_0_SOA16 MatVec (3072 x 1024 -> matches Vulkan soa16_test!)
	{
		const (
			mvN     = uint32(3072)
			mvNBlks = uint32(32)   // K = 1024
			mvVec4S = uint32(68)   // 32*34 = 1088 B = 68 uvec4s
		)
		bytesGB := float64(mvN*mvNBlks*34) / 1e9
		kMV, err := c.CreateKernel(prog, "matvec_q8_soa16")
		if err == nil {
			defer c.ReleaseKernel(kMV)
			_ = c.SetArgBuf(kMV, 0, bufW)
			_ = c.SetArgBuf(kMV, 1, bufX)
			_ = c.SetArgBuf(kMV, 2, bufX)
			_ = c.SetArgBuf(kMV, 3, bufY)
			_ = c.SetArgU32(kMV, 4, mvN)
			_ = c.SetArgU32(kMV, 5, mvNBlks)
			_ = c.SetArgU32(kMV, 6, mvVec4S)
			gws := []uintptr{uintptr((mvN / 4) * 64)}
			lws := []uintptr{64}
			for i := 0; i < 2; i++ {
				_, _ = c.EnqueueProfiled(kMV, gws, lws)
			}
			best := 1e18
			for i := 0; i < 5; i++ {
				if us, e := c.EnqueueProfiled(kMV, gws, lws); e == nil && us > 0 && us < best {
					best = us
				}
			}
			if best < 1e17 {
				rep.MatVecQ8SOAUs = best
				rep.MatVecQ8SOAGBs = bytesGB / (best / 1e6)
			}

			// Test cl_qcom_recordable_queues (Adreno GPU-side command replay vs 32 host enqueues!)
			const nReps = 32
			t0 := hires.NowNs()
			if err := c.EnqueueBatch(kMV, gws, lws, nReps); err == nil {
				rep.DirectBatchUs = float64(hires.NowNs()-t0) / 1000.0
			}
			if rec, err := c.RecordKernelBatch(kMV, gws, lws, nReps); err == nil {
				defer c.ReleaseRecording(rec)
				_ = c.ReplayRecording(rec) // warmup
				t1 := hires.NowNs()
				if err := c.ReplayRecording(rec); err == nil {
					rep.RecordedReplayUs = float64(hires.NowNs()-t1) / 1000.0
					rep.RecordableReplayOK = true
				}
			}
		}
	}

	// 2D GEMMs (3072 x 1024, B = 64 -> apples-to-apples with Vulkan CoalK8x4Q8SOA16!)
	{
		const (
			N  = uint32(3072)
			K  = uint32(1024)
			B  = uint32(64)
			K4 = K / 4
		)
		ops := 2.0 * float64(N) * float64(K) * float64(B) / 1e9
		if us, err := benchKernel("gemm_fp16_slm", []uintptr{uintptr(N / 4), uintptr(B / 4)}, []uintptr{8, 8}, func(k *Kernel) error {
			_ = c.SetArgBuf(k, 0, bufW)
			_ = c.SetArgBuf(k, 1, bufX)
			_ = c.SetArgBuf(k, 2, bufY)
			_ = c.SetArgU32(k, 3, N)
			_ = c.SetArgU32(k, 4, K4)
			return c.SetArgU32(k, 5, B)
		}); err == nil && us > 0 {
			rep.GEMMFP16GFLOPS = ops / (us / 1e6)
		}
		if us, err := benchKernel("gemm_q8_soa16", []uintptr{uintptr((N / 32) * 8), uintptr((B / 8) * 8)}, []uintptr{8, 8}, func(k *Kernel) error {
			_ = c.SetArgBuf(k, 0, bufW)
			_ = c.SetArgBuf(k, 1, bufX)
			_ = c.SetArgBuf(k, 2, bufX)
			_ = c.SetArgBuf(k, 3, bufY)
			_ = c.SetArgU32(k, 4, N)
			_ = c.SetArgU32(k, 5, K/32)
			_ = c.SetArgU32(k, 6, 68)
			return c.SetArgU32(k, 7, B)
		}); err == nil && us > 0 {
			rep.GEMMQ8SOAGOPS = ops / (us / 1e6)
		}
	}

	return rep, nil
}

// String formats a concise summary of the Qualcomm Adreno OpenCL / ML Ops probe & benchmarks.
func (r *BenchmarkReport) String() string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "=== Qualcomm Built-In Adreno OpenCL 3.0 / ML Ops Probe ===\n")
	fmt.Fprintf(&sb, "  Platform / Device   : %s | %s (%d CUs, %.2f GiB global, %d KiB local)\n",
		r.Info.PlatformName, r.Info.DeviceName, r.Info.ComputeUnits,
		float64(r.Info.GlobalMemBytes)/(1<<30), r.Info.LocalMemBytes>>10)
	fmt.Fprintf(&sb, "  Driver / OpenCL     : %s | %s\n", r.Info.DriverVersion, r.Info.OpenCLVersion)
	fmt.Fprintf(&sb, "  >128 MiB Buffer Cap : 256 MiB contiguous alloc OK=%v (MaxAlloc=%.2f GiB)\n",
		r.Contiguous256MiBOK, float64(r.Info.MaxAllocBytes)/(1<<30))
	fmt.Fprintf(&sb, "  Qualcomm Extensions : cl_qcom_ml_ops=%v (%s, iface=0x%x) | recordable_queues=%v | onchip_gmem=%v | dot8=%v | bf16=%v\n",
		r.Info.HasQCOMMLOps, strings.Join(r.Info.QCOMMLOpsVersions, ","), r.QCOMMLInterfaceAddr,
		r.Info.HasQCOMRecordableQueues, r.Info.HasQCOMOnchipGlobalMem, r.Info.HasQCOMDotProduct8, r.Info.HasQCOMBF16)
	fmt.Fprintf(&sb, "  Peak Compute        : FP16 MAD=%.1f GFLOPS | FP32 MAD=%.1f GFLOPS | u8x4 dot_acc_sat=%.1f GOPS\n",
		r.PeakFP16GFLOPS, r.PeakFP32GFLOPS, r.PeakDot8GOPS)
	fmt.Fprintf(&sb, "  Memory / MatVec     : Stream u4=%.1f GB/s | Q8_0_SOA16 MatVec=%.1f us (%.1f GB/s)\n",
		r.StreamBWGBs, r.MatVecQ8SOAUs, r.MatVecQ8SOAGBs)
	fmt.Fprintf(&sb, "  2D GEMM (3072x1024) : FP16 SLM=%.1f GFLOPS | Q8_0_SOA16 CoalK=%.1f GOPS\n",
		r.GEMMFP16GFLOPS, r.GEMMQ8SOAGOPS)
	if r.RecordableReplayOK {
		fmt.Fprintf(&sb, "  Recordable Queue    : 32x MatVec Direct=%.1f us vs Recorded Replay=%.1f us (%.2fx)\n",
			r.DirectBatchUs, r.RecordedReplayUs, r.DirectBatchUs/r.RecordedReplayUs)
	}
	return sb.String()
}
