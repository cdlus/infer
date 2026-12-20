//go:build !windows

package vk

import (
	"fmt"
	"unsafe"
)

// Available reports whether Vulkan compute is available on this platform.
// Pure-Go dynamic loading is currently implemented for Windows (vulkan-1.dll);
// non-Windows hosts automatically fall back to the CPU backend.
func Available() bool {
	return false
}

type GPUInfo struct {
	Name                  string
	VendorID              uint32
	DeviceType            uint32
	APIVersion            uint32
	SubgroupSize          uint32
	SubgroupArithmetic    bool
	SubgroupShuffle       bool
	MaxWorkGroupInvoc     uint32
	MaxSharedMemBytes     uint32
	MaxPushConstantBytes  uint32
	MaxStorageBufferRange uint32
	MinStorageBufAlign    uint64
	TimestampPeriodNs     float32
	HasIntegerDotProduct  bool
	HasFloat16            bool
	HasInt8               bool
	UnifiedMemory         bool
	DeviceLocalHeapBytes  uint64
}

type BufferAlloc struct {
	Buffer  Buffer
	Memory  DeviceMemory
	Size    uint64
	Mapped  []byte
	HostPtr uintptr
	IsLocal bool
}

type ComputeKernel struct {
	Module       ShaderModule
	SetLayout    DescriptorSetLayout
	PipeLayout   PipelineLayout
	Pipeline     Pipeline
	PushBytes    uint32
	BindingCount uint32
}

// Context stub for non-Windows builds so the package compiles cleanly on Linux/macOS.
type Context struct {
	Info        GPUInfo
	QueueFamily uint32
	DefaultCmd  CommandBuffer
	QueryPool   QueryPool
}

func Init() (*Context, error) {
	return nil, fmt.Errorf("vk: pure-Go Vulkan compute driver requires Windows (vulkan-1.dll)")
}

func (c *Context) Close() {}
func (c *Context) AllocBuffer(size uint64, hostVisible bool) (*BufferAlloc, error) {
	return nil, fmt.Errorf("vk: unsupported platform")
}
func (c *Context) FreeBuffer(b *BufferAlloc) {}
func (c *Context) CreateComputeKernel(spirvCode []uint32, bindingCount, pushConstantBytes uint32) (*ComputeKernel, error) {
	return nil, fmt.Errorf("vk: unsupported platform")
}
func (c *Context) DestroyComputeKernel(k *ComputeKernel) {}
func (c *Context) AllocDescriptorSet(layout DescriptorSetLayout, buffers []DescriptorBufferInfo) (DescriptorSet, error) {
	return 0, fmt.Errorf("vk: unsupported platform")
}
func (c *Context) ResetDescriptorPool() {}
func (c *Context) AllocCommandBuffer() (CommandBuffer, error) {
	return 0, fmt.Errorf("vk: unsupported platform")
}
func (c *Context) BeginCmd(cb CommandBuffer, reusable bool) {}
func (c *Context) EndCmd(cb CommandBuffer)                  {}
func (c *Context) CmdBindCompute(cb CommandBuffer, k *ComputeKernel, ds DescriptorSet) {
}
func (c *Context) CmdPushConstants(cb CommandBuffer, layout PipelineLayout, size uint32, data unsafe.Pointer) {
}
func (c *Context) CmdDispatch(cb CommandBuffer, gx, gy, gz uint32)                    {}
func (c *Context) CmdComputeBarrier(cb CommandBuffer)                                 {}
func (c *Context) CmdCopyBuffer(cb CommandBuffer, src, dst Buffer, region *BufferCopy) {}
func (c *Context) CmdResetTimestamps(cb CommandBuffer, first, count uint32)           {}
func (c *Context) CmdWriteTimestamp(cb CommandBuffer, query uint32)                   {}
func (c *Context) ReadTimestamps(first, count uint32, dst []uint64) bool              { return false }
func (c *Context) SubmitAndWait(cb CommandBuffer) Result                              { return 0 }
