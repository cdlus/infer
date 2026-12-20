package driver

import (
	"fmt"
	"unsafe"
)

// Result represents a CUDA Driver API CUresult status code.
type Result int32

const (
	Success                  Result = 0
	ErrInvalidValue          Result = 1
	ErrOutOfMemory           Result = 2
	ErrNotInitialized        Result = 3
	ErrDeinitialized         Result = 4
	ErrNoDevice              Result = 100
	ErrInvalidDevice         Result = 101
	ErrInvalidImage          Result = 200
	ErrInvalidContext        Result = 201
	ErrInvalidPTX            Result = 218
	ErrUnsupportedPTXVersion Result = 222
	ErrNotFound              Result = 500
	ErrNotReady              Result = 600
	ErrIllegalAddress        Result = 700
	ErrLaunchOutOfResources  Result = 701
	ErrLaunchTimeout         Result = 702
	ErrLaunchFailed          Result = 719
	ErrStreamCaptureInvalid  Result = 900
)

func (r Result) Error() string {
	switch r {
	case Success:
		return "CUDA_SUCCESS"
	case ErrInvalidValue:
		return "CUDA_ERROR_INVALID_VALUE"
	case ErrOutOfMemory:
		return "CUDA_ERROR_OUT_OF_MEMORY"
	case ErrNotInitialized:
		return "CUDA_ERROR_NOT_INITIALIZED"
	case ErrNoDevice:
		return "CUDA_ERROR_NO_DEVICE"
	case ErrInvalidDevice:
		return "CUDA_ERROR_INVALID_DEVICE"
	case ErrInvalidImage:
		return "CUDA_ERROR_INVALID_IMAGE"
	case ErrInvalidContext:
		return "CUDA_ERROR_INVALID_CONTEXT"
	case ErrInvalidPTX:
		return "CUDA_ERROR_INVALID_PTX"
	case ErrUnsupportedPTXVersion:
		return "CUDA_ERROR_UNSUPPORTED_PTX_VERSION"
	case ErrNotFound:
		return "CUDA_ERROR_NOT_FOUND"
	case ErrIllegalAddress:
		return "CUDA_ERROR_ILLEGAL_ADDRESS"
	case ErrLaunchOutOfResources:
		return "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES"
	case ErrLaunchFailed:
		return "CUDA_ERROR_LAUNCH_FAILED"
	default:
		return fmt.Sprintf("CUDA_ERROR_%d", int32(r))
	}
}

// Opaque CUDA Driver API handles.
type (
	Device    int32
	Context   uintptr
	Module    uintptr
	Function  uintptr
	Stream    uintptr
	Event     uintptr
	DevicePtr      uint64
	Graph          uintptr
	GraphExec      uintptr
	MemAllocHandle uint64
)

// CUdevice_attribute constants (stable across CUDA 10–13).
const (
	AttrMaxThreadsPerBlock       = 1
	AttrMaxSharedMemoryPerBlock  = 8
	AttrWarpSize                 = 10
	AttrMultiProcessorCount      = 16
	AttrMemoryClockRateKHz       = 36
	AttrGlobalMemoryBusWidthBits = 37
	AttrL2CacheSize              = 38
	AttrComputeCapabilityMajor   = 75
	AttrComputeCapabilityMinor   = 76
	AttrMaxSharedMemPerBlockOpt  = 97
	AttrVirtualMemoryManagement  = 102
)

// CUjit_option constants for cuModuleLoadDataEx.
const (
	JitInfoLogBuffer         = 3
	JitInfoLogBufferSizeB    = 4
	JitErrorLogBuffer        = 5
	JitErrorLogBufferSizeB   = 6
	JitOptimizationLevel     = 7
)

// StreamCaptureMode constants for cuStreamBeginCapture.
const (
	StreamCaptureModeGlobal      = 0
	StreamCaptureModeThreadLocal = 1
	StreamCaptureModeRelaxed     = 2
)

// StreamFlags for cuStreamCreate.
const (
	StreamDefault     = 0
	StreamNonBlocking = 1
)

// CUfunction_attribute constants for cuFuncSetAttribute.
const (
	FuncAttrMaxDynamicSharedSizeBytes     = 8
	FuncAttrPreferredSharedMemoryCarveout = 9
)

// DeviceInfo describes an NVIDIA CUDA GPU discovered via the Driver API.
type DeviceInfo struct {
	Index               int
	Handle              Device
	Name                string
	SMMajor             int
	SMMinor             int
	TotalVRAM           uint64
	MultiProcessorCount int
	WarpSize            int
	MaxThreadsPerBlock  int
	SharedMemPerBlock   int
	L2CacheBytes        int
	MemClockKHz         int
	MemBusWidthBits     int
	PeakBWGBs           float64
}

// SMVersion returns the two-digit SM target integer (e.g. 75 for T4, 80 for A100, 89 for L4, 90 for H100).
func (d DeviceInfo) SMVersion() int {
	return d.SMMajor*10 + d.SMMinor
}

// Summary returns a concise one-line description of the GPU.
func (d DeviceInfo) Summary() string {
	return fmt.Sprintf("%s (sm_%d%d, %.1f GiB VRAM, %d SMs, %.0f GB/s, L2 %.1f MiB)",
		d.Name, d.SMMajor, d.SMMinor,
		float64(d.TotalVRAM)/(1024*1024*1024),
		d.MultiProcessorCount, d.PeakBWGBs,
		float64(d.L2CacheBytes)/(1024*1024))
}

// PinnedBuf represents page-locked host memory for zero-copy async DMA transfers.
type PinnedBuf struct {
	Ptr  unsafe.Pointer
	Size int
}

// Bytes returns a Go byte slice backed by the pinned host allocation.
func (p PinnedBuf) Bytes() []byte {
	if p.Ptr == nil || p.Size <= 0 {
		return nil
	}
	return unsafe.Slice((*byte)(p.Ptr), p.Size)
}

// Int32s returns a Go int32 slice backed by the pinned host allocation.
func (p PinnedBuf) Int32s() []int32 {
	if p.Ptr == nil || p.Size < 4 {
		return nil
	}
	return unsafe.Slice((*int32)(p.Ptr), p.Size/4)
}

// Float32s returns a Go float32 slice backed by the pinned host allocation.
func (p PinnedBuf) Float32s() []float32 {
	if p.Ptr == nil || p.Size < 4 {
		return nil
	}
	return unsafe.Slice((*float32)(p.Ptr), p.Size/4)
}

// KernelArgs holds up to 32 scalar/device-pointer kernel arguments as raw little-endian
// 64-bit slots (zero Go pointers, 100% cgo-safe and zero-allocation).
type KernelArgs struct {
	Vals  [32]uint64
	Count uint32
}

