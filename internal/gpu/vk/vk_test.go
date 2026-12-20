package vk

import (
	"testing"
	"unsafe"
)

func TestInitGPUAndZeroCopyUnifiedBuffer(t *testing.T) {
	if !Available() {
		t.Skip("Vulkan compute not available on this host")
	}
	ctx, err := Init()
	if err != nil {
		t.Fatalf("vk.Init: %v", err)
	}
	defer ctx.Close()

	t.Logf("Selected GPU: %s (Vendor=0x%X, API=%d.%d.%d, QueueFamily=%d)",
		ctx.Info.Name, ctx.Info.VendorID,
		(ctx.Info.APIVersion>>22)&0x7F, (ctx.Info.APIVersion>>12)&0x3FF, ctx.Info.APIVersion&0xFFF,
		ctx.QueueFamily)
	t.Logf("  SubgroupSize=%d (Arith=%v Shuffle=%v) | MaxWGInvoc=%d | SharedMem=%d B | PushConst=%d B",
		ctx.Info.SubgroupSize, ctx.Info.SubgroupArithmetic, ctx.Info.SubgroupShuffle,
		ctx.Info.MaxWorkGroupInvoc, ctx.Info.MaxSharedMemBytes, ctx.Info.MaxPushConstantBytes)
	t.Logf("  Features: IntDotProd(DP4A)=%v Float16=%v Int8=%v | UnifiedMem=%v | LocalHeap=%.2f GiB | TimestampPeriod=%.2f ns",
		ctx.Info.HasIntegerDotProduct, ctx.Info.HasFloat16, ctx.Info.HasInt8,
		ctx.Info.UnifiedMemory, float64(ctx.Info.DeviceLocalHeapBytes)/(1024*1024*1024), ctx.Info.TimestampPeriodNs)

	// Allocate a unified host-visible device-local GPU buffer and verify zero-alloc command submission!
	buf, err := ctx.AllocBuffer(4096, true)
	if err != nil {
		t.Fatalf("AllocBuffer: %v", err)
	}
	defer ctx.FreeBuffer(buf)

	f32 := unsafe.Slice((*float32)(unsafe.Pointer(&buf.Mapped[0])), 1024)
	f32[0] = 42.5
	if f32[0] != 42.5 {
		t.Fatalf("mapped buffer write failed")
	}

	// Verify command recording + timestamp query + SubmitAndWait performs 0 heap allocations!
	var ts [2]uint64
	allocs := testing.AllocsPerRun(50, func() {
		ctx.BeginCmd(ctx.DefaultCmd, false)
		ctx.CmdResetTimestamps(ctx.DefaultCmd, 0, 2)
		ctx.CmdWriteTimestamp(ctx.DefaultCmd, 0)
		ctx.CmdComputeBarrier(ctx.DefaultCmd)
		ctx.CmdWriteTimestamp(ctx.DefaultCmd, 1)
		ctx.EndCmd(ctx.DefaultCmd)
		if res := ctx.SubmitAndWait(ctx.DefaultCmd); res != Success {
			t.Fatalf("SubmitAndWait failed: %d", res)
		}
		ctx.ReadTimestamps(0, 2, ts[:])
	})
	if allocs != 0 {
		t.Fatalf("GPU submit allocated %v times/op, want 0", allocs)
	}
	t.Logf("PASS: GPU command submission + hardware timestamps = 0 allocs/op! (delta=%d ticks = %.1f ns)",
		ts[1]-ts[0], float64(ts[1]-ts[0])*float64(ctx.Info.TimestampPeriodNs))
}
