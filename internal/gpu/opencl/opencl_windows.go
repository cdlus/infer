//go:build windows

package opencl

import (
	"fmt"
	"strings"
	"syscall"
	"unsafe"
)

const (
	clDeviceTypeGPU          = 1 << 2
	clMemReadWrite           = 1 << 0
	clMemWriteOnly           = 1 << 1
	clMemReadOnly            = 1 << 2
	clMemAllocHostPtr        = 1 << 4
	clQueueProfilingEnable   = 1 << 1
	clMapRead                = 1 << 0
	clMapWrite               = 1 << 1
	clPlatformName           = 0x0902
	clPlatformVendor         = 0x0903
	clPlatformVersion        = 0x0901
	clDeviceName             = 0x102B
	clDeviceVendor           = 0x102C
	clDriverVersion          = 0x102D
	clDeviceVersion          = 0x102F
	clDeviceExtensions       = 0x1030
	clDeviceMaxComputeUnits  = 0x1002
	clDeviceMaxMemAllocSize  = 0x1010
	clDeviceGlobalMemSize    = 0x101F
	clDeviceLocalMemSize     = 0x1023
	clDeviceMaxWGSize        = 0x1004
	clProgramBuildLog        = 0x1183
	clProfilingCommandStart  = 0x1282
	clProfilingCommandEnd    = 0x1283
	clQueueRecordableQCOM    = 0x40C6 // cl_qcom_recordable_queues
)

// DeviceInfo describes the discovered OpenCL GPU and its Qualcomm Adreno ML extensions.
type DeviceInfo struct {
	PlatformName            string
	PlatformVersion         string
	DeviceName              string
	DeviceVendor            string
	DriverVersion           string
	OpenCLVersion           string
	ComputeUnits            uint32
	GlobalMemBytes          uint64
	MaxAllocBytes           uint64
	LocalMemBytes           uint64
	MaxWorkGroupSize        uint64
	Extensions              string
	HasFP16                 bool
	HasSubgroups            bool
	HasIntDotProduct        bool
	HasQCOMMLOps            bool
	QCOMMLOpsVersions       []string
	HasQCOMDotProduct8      bool
	HasQCOMBF16             bool
	HasQCOMOnchipGlobalMem  bool
	HasQCOMRecordableQueues bool
}

// Buffer wraps an OpenCL GPU memory allocation (supports multi-GiB contiguous unified buffers!).
type Buffer struct {
	Handle uintptr
	Size   uint64
	Mapped []byte // Optional persistent host-mapped zero-copy view (CL_MEM_ALLOC_HOST_PTR)
}

// Kernel wraps a compiled OpenCL kernel handle.
type Kernel struct {
	Handle uintptr
	Name   string
}

// Program wraps a compiled OpenCL program handle.
type Program struct {
	Handle uintptr
}

// Recording wraps a cl_qcom_recordable_queues replayable GPU command recording!
type Recording struct {
	Handle uintptr
}

// Context is a 100% pure-Go (CGO_ENABLED=0) OpenCL 3.0 + Qualcomm Adreno extension runtime
// powered directly by the built-in Windows OpenCL.dll driver.
type Context struct {
	Info DeviceInfo

	dll *syscall.DLL

	pGetPlatformIDs          uintptr
	pGetPlatformInfo         uintptr
	pGetDeviceIDs            uintptr
	pGetDeviceInfo           uintptr
	pCreateContext           uintptr
	pReleaseContext          uintptr
	pCreateCommandQueue      uintptr
	pCreateCommandQueueProps uintptr
	pReleaseCommandQueue     uintptr
	pCreateBuffer            uintptr
	pReleaseMemObject        uintptr
	pEnqueueMapBuffer        uintptr
	pEnqueueUnmapMemObject   uintptr
	pEnqueueWriteBuffer      uintptr
	pEnqueueReadBuffer       uintptr
	pCreateProgramWithSource uintptr
	pBuildProgram            uintptr
	pGetProgramBuildInfo     uintptr
	pReleaseProgram          uintptr
	pCreateKernel            uintptr
	pReleaseKernel           uintptr
	pSetKernelArg            uintptr
	pEnqueueNDRangeKernel    uintptr
	pFinish                  uintptr
	pFlush                   uintptr
	pGetEventProfilingInfo   uintptr
	pReleaseEvent            uintptr
	pGetExtFnForPlatform     uintptr

	// Qualcomm proprietary Adreno extension entry points
	pQueryMLVersionsQCOM     uintptr
	pGetMLInterfaceQCOM      uintptr
	pNewRecordingQCOM        uintptr
	pEndRecordingQCOM        uintptr
	pReleaseRecordingQCOM    uintptr
	pEnqueueRecordingQCOM    uintptr

	platform  uintptr
	device    uintptr
	ctx       uintptr
	queue     uintptr
	recQueue  uintptr // Optional cl_qcom_recordable_queues command queue
}

// Available reports whether Windows' built-in OpenCL.dll exposes a GPU device.
func Available() bool {
	dll, err := syscall.LoadDLL("OpenCL.dll")
	if err != nil {
		return false
	}
	defer dll.Release()
	pPlat, err := dll.FindProc("clGetPlatformIDs")
	if err != nil {
		return false
	}
	pDev, err := dll.FindProc("clGetDeviceIDs")
	if err != nil {
		return false
	}
	var nPlat uint32
	r, _, _ := pPlat.Call(0, 0, uintptr(unsafe.Pointer(&nPlat)))
	if int32(r) != 0 || nPlat == 0 {
		return false
	}
	plats := make([]uintptr, nPlat)
	pPlat.Call(uintptr(nPlat), uintptr(unsafe.Pointer(&plats[0])), 0)
	for _, pl := range plats {
		var nDev uint32
		r2, _, _ := pDev.Call(pl, clDeviceTypeGPU, 0, 0, uintptr(unsafe.Pointer(&nDev)))
		if int32(r2) == 0 && nDev > 0 {
			return true
		}
	}
	return false
}

// Init initializes the native OpenCL 3.0 GPU context (preferring Qualcomm Snapdragon Adreno)
// and probes all built-in Qualcomm ML / recordable-queue / on-chip-GMEM extensions.
func Init() (*Context, error) {
	dll, err := syscall.LoadDLL("OpenCL.dll")
	if err != nil {
		return nil, fmt.Errorf("opencl: load OpenCL.dll: %w", err)
	}
	mustProc := func(name string) (uintptr, error) {
		p, e := dll.FindProc(name)
		if e != nil {
			return 0, fmt.Errorf("opencl: missing proc %s: %w", name, e)
		}
		return p.Addr(), nil
	}
	optProc := func(name string) uintptr {
		if p, e := dll.FindProc(name); e == nil {
			return p.Addr()
		}
		return 0
	}

	c := &Context{dll: dll}
	var e error
	if c.pGetPlatformIDs, e = mustProc("clGetPlatformIDs"); e != nil {
		return nil, e
	}
	if c.pGetPlatformInfo, e = mustProc("clGetPlatformInfo"); e != nil {
		return nil, e
	}
	if c.pGetDeviceIDs, e = mustProc("clGetDeviceIDs"); e != nil {
		return nil, e
	}
	if c.pGetDeviceInfo, e = mustProc("clGetDeviceInfo"); e != nil {
		return nil, e
	}
	if c.pCreateContext, e = mustProc("clCreateContext"); e != nil {
		return nil, e
	}
	if c.pReleaseContext, e = mustProc("clReleaseContext"); e != nil {
		return nil, e
	}
	if c.pCreateCommandQueue, e = mustProc("clCreateCommandQueue"); e != nil {
		return nil, e
	}
	c.pCreateCommandQueueProps = optProc("clCreateCommandQueueWithProperties")
	if c.pReleaseCommandQueue, e = mustProc("clReleaseCommandQueue"); e != nil {
		return nil, e
	}
	if c.pCreateBuffer, e = mustProc("clCreateBuffer"); e != nil {
		return nil, e
	}
	if c.pReleaseMemObject, e = mustProc("clReleaseMemObject"); e != nil {
		return nil, e
	}
	if c.pEnqueueMapBuffer, e = mustProc("clEnqueueMapBuffer"); e != nil {
		return nil, e
	}
	if c.pEnqueueUnmapMemObject, e = mustProc("clEnqueueUnmapMemObject"); e != nil {
		return nil, e
	}
	if c.pEnqueueWriteBuffer, e = mustProc("clEnqueueWriteBuffer"); e != nil {
		return nil, e
	}
	if c.pEnqueueReadBuffer, e = mustProc("clEnqueueReadBuffer"); e != nil {
		return nil, e
	}
	if c.pCreateProgramWithSource, e = mustProc("clCreateProgramWithSource"); e != nil {
		return nil, e
	}
	if c.pBuildProgram, e = mustProc("clBuildProgram"); e != nil {
		return nil, e
	}
	if c.pGetProgramBuildInfo, e = mustProc("clGetProgramBuildInfo"); e != nil {
		return nil, e
	}
	if c.pReleaseProgram, e = mustProc("clReleaseProgram"); e != nil {
		return nil, e
	}
	if c.pCreateKernel, e = mustProc("clCreateKernel"); e != nil {
		return nil, e
	}
	if c.pReleaseKernel, e = mustProc("clReleaseKernel"); e != nil {
		return nil, e
	}
	if c.pSetKernelArg, e = mustProc("clSetKernelArg"); e != nil {
		return nil, e
	}
	if c.pEnqueueNDRangeKernel, e = mustProc("clEnqueueNDRangeKernel"); e != nil {
		return nil, e
	}
	if c.pFinish, e = mustProc("clFinish"); e != nil {
		return nil, e
	}
	if c.pFlush, e = mustProc("clFlush"); e != nil {
		return nil, e
	}
	if c.pGetEventProfilingInfo, e = mustProc("clGetEventProfilingInfo"); e != nil {
		return nil, e
	}
	if c.pReleaseEvent, e = mustProc("clReleaseEvent"); e != nil {
		return nil, e
	}
	c.pGetExtFnForPlatform = optProc("clGetExtensionFunctionAddressForPlatform")

	var nPlat uint32
	r, _, _ := syscall.SyscallN(c.pGetPlatformIDs, 0, 0, uintptr(unsafe.Pointer(&nPlat)))
	if int32(r) != 0 || nPlat == 0 {
		return nil, fmt.Errorf("opencl: no platforms found (%d)", int32(r))
	}
	plats := make([]uintptr, nPlat)
	syscall.SyscallN(c.pGetPlatformIDs, uintptr(nPlat), uintptr(unsafe.Pointer(&plats[0])), 0)

	// Prefer Qualcomm Snapdragon Adreno platform if present; otherwise pick first GPU platform
	for _, pl := range plats {
		var dev uintptr
		var nDev uint32
		r2, _, _ := syscall.SyscallN(c.pGetDeviceIDs, pl, clDeviceTypeGPU, 1, uintptr(unsafe.Pointer(&dev)), uintptr(unsafe.Pointer(&nDev)))
		if int32(r2) != 0 || nDev == 0 {
			continue
		}
		pName := c.platformString(pl, clPlatformName)
		if c.device == 0 || strings.Contains(strings.ToLower(pName), "qualcomm") || strings.Contains(strings.ToLower(pName), "snapdragon") {
			c.platform = pl
			c.device = dev
			if strings.Contains(strings.ToLower(pName), "qualcomm") {
				break
			}
		}
	}
	if c.device == 0 {
		return nil, fmt.Errorf("opencl: no GPU device found")
	}

	c.Info.PlatformName = c.platformString(c.platform, clPlatformName)
	c.Info.PlatformVersion = c.platformString(c.platform, clPlatformVersion)
	c.Info.DeviceName = c.deviceString(c.device, clDeviceName)
	c.Info.DeviceVendor = c.deviceString(c.device, clDeviceVendor)
	c.Info.DriverVersion = c.deviceString(c.device, clDriverVersion)
	c.Info.OpenCLVersion = c.deviceString(c.device, clDeviceVersion)
	c.Info.Extensions = c.deviceString(c.device, clDeviceExtensions)
	c.Info.ComputeUnits = c.deviceU32(c.device, clDeviceMaxComputeUnits)
	c.Info.GlobalMemBytes = c.deviceU64(c.device, clDeviceGlobalMemSize)
	c.Info.MaxAllocBytes = c.deviceU64(c.device, clDeviceMaxMemAllocSize)
	c.Info.LocalMemBytes = c.deviceU64(c.device, clDeviceLocalMemSize)
	c.Info.MaxWorkGroupSize = c.deviceU64(c.device, clDeviceMaxWGSize)

	ext := c.Info.Extensions
	c.Info.HasFP16 = strings.Contains(ext, "cl_khr_fp16")
	c.Info.HasSubgroups = strings.Contains(ext, "cl_khr_subgroups")
	c.Info.HasIntDotProduct = strings.Contains(ext, "cl_khr_integer_dot_product")
	c.Info.HasQCOMMLOps = strings.Contains(ext, "cl_qcom_ml_ops")
	c.Info.HasQCOMDotProduct8 = strings.Contains(ext, "cl_qcom_dot_product8")
	c.Info.HasQCOMBF16 = strings.Contains(ext, "cl_qcom_bfloat16_product")
	c.Info.HasQCOMOnchipGlobalMem = strings.Contains(ext, "cl_qcom_onchip_global_memory")
	c.Info.HasQCOMRecordableQueues = strings.Contains(ext, "cl_qcom_recordable_queues")

	// Resolve Qualcomm extension entry points directly from OpenCL.dll
	if c.pGetExtFnForPlatform != 0 {
		c.pQueryMLVersionsQCOM = c.extAddr("clQueryMLInterfaceVersionsQCOM")
		c.pGetMLInterfaceQCOM = c.extAddr("clGetMLInterfaceQCOM")
		c.pNewRecordingQCOM = c.extAddr("clNewRecordingQCOM")
		c.pEndRecordingQCOM = c.extAddr("clEndRecordingQCOM")
		c.pReleaseRecordingQCOM = c.extAddr("clReleaseRecordingQCOM")
		c.pEnqueueRecordingQCOM = c.extAddr("clEnqueueRecordingQCOM")
	}

	if c.pQueryMLVersionsQCOM != 0 {
		var nVer uint32
		rv, _, _ := syscall.SyscallN(c.pQueryMLVersionsQCOM, 0, 0, 0, uintptr(unsafe.Pointer(&nVer)))
		if int32(rv) == 0 && nVer > 0 && nVer < 64 {
			maj := make([]int32, nVer)
			min := make([]int32, nVer)
			syscall.SyscallN(c.pQueryMLVersionsQCOM, uintptr(unsafe.Pointer(&maj[0])), uintptr(unsafe.Pointer(&min[0])), uintptr(nVer), 0)
			for i := uint32(0); i < nVer; i++ {
				c.Info.QCOMMLOpsVersions = append(c.Info.QCOMMLOpsVersions, fmt.Sprintf("v%d.%d", maj[i], min[i]))
			}
		}
	}

	var errCode int32
	c.ctx, _, _ = syscall.SyscallN(c.pCreateContext, 0, 1, uintptr(unsafe.Pointer(&c.device)), 0, 0, uintptr(unsafe.Pointer(&errCode)))
	if errCode != 0 || c.ctx == 0 {
		return nil, fmt.Errorf("opencl: clCreateContext failed: %d", errCode)
	}
	c.queue, _, _ = syscall.SyscallN(c.pCreateCommandQueue, c.ctx, c.device, clQueueProfilingEnable, uintptr(unsafe.Pointer(&errCode)))
	if errCode != 0 || c.queue == 0 {
		c.Close()
		return nil, fmt.Errorf("opencl: clCreateCommandQueue failed: %d", errCode)
	}

	// Optional Qualcomm recordable command queue (cl_qcom_recordable_queues -> GPU-side replay!)
	if c.Info.HasQCOMRecordableQueues && c.pCreateCommandQueueProps != 0 && c.pNewRecordingQCOM != 0 {
		for _, flag := range []uintptr{1 << 30, 1 << 31} {
			props := [3]uintptr{0x1093 /* CL_QUEUE_PROPERTIES */, flag, 0}
			rq, _, _ := syscall.SyscallN(c.pCreateCommandQueueProps, c.ctx, c.device, uintptr(unsafe.Pointer(&props[0])), uintptr(unsafe.Pointer(&errCode)))
			if errCode == 0 && rq != 0 {
				c.recQueue = rq
				break
			}
		}
	}
	return c, nil
}

// ProbeQCOMMLInterface verifies that Qualcomm's cl_qcom_ml_ops live vtable is retrievable
// for a given (major, minor) API version (e.g. v5.0 or v3.0) and reports the non-nil interface pointer.
func (c *Context) ProbeQCOMMLInterface(major, minor int32) (uintptr, error) {
	if c.pGetMLInterfaceQCOM == 0 {
		return 0, fmt.Errorf("opencl: clGetMLInterfaceQCOM unavailable")
	}
	var iface uintptr
	// cl_int clGetMLInterfaceQCOM(void* pInterface, cl_int majorVersion, cl_int minorVersion)
	r, _, _ := syscall.SyscallN(c.pGetMLInterfaceQCOM, uintptr(unsafe.Pointer(&iface)), uintptr(major), uintptr(minor))
	if int32(r) != 0 {
		return 0, fmt.Errorf("opencl: clGetMLInterfaceQCOM(v%d.%d) failed: %d", major, minor, int32(r))
	}
	return iface, nil
}

func (c *Context) extAddr(name string) uintptr {
	cs := append([]byte(name), 0)
	addr, _, _ := syscall.SyscallN(c.pGetExtFnForPlatform, c.platform, uintptr(unsafe.Pointer(&cs[0])))
	return addr
}

func (c *Context) platformString(pl uintptr, param uint32) string {
	var sz uintptr
	syscall.SyscallN(c.pGetPlatformInfo, pl, uintptr(param), 0, 0, uintptr(unsafe.Pointer(&sz)))
	if sz == 0 {
		return ""
	}
	buf := make([]byte, sz)
	syscall.SyscallN(c.pGetPlatformInfo, pl, uintptr(param), sz, uintptr(unsafe.Pointer(&buf[0])), 0)
	return strings.TrimRight(string(buf), "\x00 ")
}

func (c *Context) deviceString(dev uintptr, param uint32) string {
	var sz uintptr
	syscall.SyscallN(c.pGetDeviceInfo, dev, uintptr(param), 0, 0, uintptr(unsafe.Pointer(&sz)))
	if sz == 0 {
		return ""
	}
	buf := make([]byte, sz)
	syscall.SyscallN(c.pGetDeviceInfo, dev, uintptr(param), sz, uintptr(unsafe.Pointer(&buf[0])), 0)
	return strings.TrimRight(string(buf), "\x00 ")
}

func (c *Context) deviceU32(dev uintptr, param uint32) uint32 {
	var v uint32
	syscall.SyscallN(c.pGetDeviceInfo, dev, uintptr(param), 4, uintptr(unsafe.Pointer(&v)), 0)
	return v
}

func (c *Context) deviceU64(dev uintptr, param uint32) uint64 {
	var v uint64
	syscall.SyscallN(c.pGetDeviceInfo, dev, uintptr(param), 8, uintptr(unsafe.Pointer(&v)), 0)
	return v
}

// AllocBuffer allocates a contiguous GPU buffer of `bytes` (up to Multi-GiB on Adreno OpenCL!).
// When hostVisible is true, allocates with CL_MEM_ALLOC_HOST_PTR for zero-copy unified memory access.
func (c *Context) AllocBuffer(bytes uint64, hostVisible bool) (*Buffer, error) {
	flags := uintptr(clMemReadWrite)
	if hostVisible {
		flags |= clMemAllocHostPtr
	}
	var errCode int32
	h, _, _ := syscall.SyscallN(c.pCreateBuffer, c.ctx, flags, uintptr(bytes), 0, uintptr(unsafe.Pointer(&errCode)))
	if errCode != 0 || h == 0 {
		return nil, fmt.Errorf("opencl: clCreateBuffer(%.1f MiB): %d", float64(bytes)/(1<<20), errCode)
	}
	return &Buffer{Handle: h, Size: bytes}, nil
}

// WriteBuffer copies `src` into GPU buffer `b` at byte offset `off`.
func (c *Context) WriteBuffer(b *Buffer, off uint64, src []byte) error {
	if len(src) == 0 {
		return nil
	}
	r, _, _ := syscall.SyscallN(c.pEnqueueWriteBuffer, c.queue, b.Handle, 1 /* blocking */, uintptr(off), uintptr(len(src)), uintptr(unsafe.Pointer(&src[0])), 0, 0, 0)
	if int32(r) != 0 {
		return fmt.Errorf("opencl: clEnqueueWriteBuffer: %d", int32(r))
	}
	return nil
}

// ReadBuffer copies GPU buffer `b` from byte offset `off` into `dst`.
func (c *Context) ReadBuffer(b *Buffer, off uint64, dst []byte) error {
	if len(dst) == 0 {
		return nil
	}
	r, _, _ := syscall.SyscallN(c.pEnqueueReadBuffer, c.queue, b.Handle, 1 /* blocking */, uintptr(off), uintptr(len(dst)), uintptr(unsafe.Pointer(&dst[0])), 0, 0, 0)
	if int32(r) != 0 {
		return fmt.Errorf("opencl: clEnqueueReadBuffer: %d", int32(r))
	}
	return nil
}

// FreeBuffer releases an OpenCL buffer handle.
func (c *Context) FreeBuffer(b *Buffer) {
	if b != nil && b.Handle != 0 {
		syscall.SyscallN(c.pReleaseMemObject, b.Handle)
		b.Handle = 0
	}
}

// BuildProgram compiles OpenCL C source directly on the built-in GPU driver compiler.
func (c *Context) BuildProgram(src string, buildOpts string) (*Program, error) {
	srcBytes := append([]byte(src), 0)
	srcPtr := uintptr(unsafe.Pointer(&srcBytes[0]))
	srcLen := uintptr(len(src))
	var errCode int32
	prog, _, _ := syscall.SyscallN(c.pCreateProgramWithSource, c.ctx, 1, uintptr(unsafe.Pointer(&srcPtr)), uintptr(unsafe.Pointer(&srcLen)), uintptr(unsafe.Pointer(&errCode)))
	if errCode != 0 || prog == 0 {
		return nil, fmt.Errorf("opencl: clCreateProgramWithSource: %d", errCode)
	}
	optBytes := append([]byte(buildOpts), 0)
	rc, _, _ := syscall.SyscallN(c.pBuildProgram, prog, 1, uintptr(unsafe.Pointer(&c.device)), uintptr(unsafe.Pointer(&optBytes[0])), 0, 0)
	if int32(rc) != 0 {
		var logSz uintptr
		syscall.SyscallN(c.pGetProgramBuildInfo, prog, c.device, clProgramBuildLog, 0, 0, uintptr(unsafe.Pointer(&logSz)))
		logBuf := make([]byte, logSz)
		if logSz > 0 {
			syscall.SyscallN(c.pGetProgramBuildInfo, prog, c.device, clProgramBuildLog, logSz, uintptr(unsafe.Pointer(&logBuf[0])), 0)
		}
		syscall.SyscallN(c.pReleaseProgram, prog)
		return nil, fmt.Errorf("opencl: build failed (%d):\n%s", int32(rc), string(logBuf))
	}
	return &Program{Handle: prog}, nil
}

// ReleaseProgram frees a compiled OpenCL program.
func (c *Context) ReleaseProgram(p *Program) {
	if p != nil && p.Handle != 0 {
		syscall.SyscallN(c.pReleaseProgram, p.Handle)
		p.Handle = 0
	}
}

// CreateKernel creates a kernel object from a compiled OpenCL program.
func (c *Context) CreateKernel(p *Program, name string) (*Kernel, error) {
	cs := append([]byte(name), 0)
	var errCode int32
	k, _, _ := syscall.SyscallN(c.pCreateKernel, p.Handle, uintptr(unsafe.Pointer(&cs[0])), uintptr(unsafe.Pointer(&errCode)))
	if errCode != 0 || k == 0 {
		return nil, fmt.Errorf("opencl: clCreateKernel(%s): %d", name, errCode)
	}
	return &Kernel{Handle: k, Name: name}, nil
}

// ReleaseKernel frees an OpenCL kernel handle.
func (c *Context) ReleaseKernel(k *Kernel) {
	if k != nil && k.Handle != 0 {
		syscall.SyscallN(c.pReleaseKernel, k.Handle)
		k.Handle = 0
	}
}

// SetArgBuf binds a GPU buffer handle to kernel argument `idx` (0 heap allocations!).
func (c *Context) SetArgBuf(k *Kernel, idx uint32, b *Buffer) error {
	h := b.Handle
	r, _, _ := syscall.SyscallN(c.pSetKernelArg, k.Handle, uintptr(idx), unsafe.Sizeof(h), uintptr(unsafe.Pointer(&h)))
	if int32(r) != 0 {
		return fmt.Errorf("opencl: SetArgBuf(%s, %d): %d", k.Name, idx, int32(r))
	}
	return nil
}

// SetArgU32 binds a uint32 scalar to kernel argument `idx` (0 heap allocations!).
func (c *Context) SetArgU32(k *Kernel, idx uint32, v uint32) error {
	r, _, _ := syscall.SyscallN(c.pSetKernelArg, k.Handle, uintptr(idx), 4, uintptr(unsafe.Pointer(&v)))
	if int32(r) != 0 {
		return fmt.Errorf("opencl: SetArgU32(%s, %d): %d", k.Name, idx, int32(r))
	}
	return nil
}

// SetArgF32 binds a float32 scalar to kernel argument `idx` (0 heap allocations!).
func (c *Context) SetArgF32(k *Kernel, idx uint32, v float32) error {
	r, _, _ := syscall.SyscallN(c.pSetKernelArg, k.Handle, uintptr(idx), 4, uintptr(unsafe.Pointer(&v)))
	if int32(r) != 0 {
		return fmt.Errorf("opencl: SetArgF32(%s, %d): %d", k.Name, idx, int32(r))
	}
	return nil
}

// EnqueueProfiled dispatches a kernel on the GPU, waits for completion, and returns exact GPU microseconds.
func (c *Context) EnqueueProfiled(k *Kernel, gws, lws []uintptr) (float64, error) {
	var ev uintptr
	var lwsPtr uintptr
	if len(lws) > 0 {
		lwsPtr = uintptr(unsafe.Pointer(&lws[0]))
	}
	r, _, _ := syscall.SyscallN(c.pEnqueueNDRangeKernel, c.queue, k.Handle, uintptr(len(gws)), 0, uintptr(unsafe.Pointer(&gws[0])), lwsPtr, 0, 0, uintptr(unsafe.Pointer(&ev)))
	if int32(r) != 0 {
		return 0, fmt.Errorf("opencl: enqueue %s: %d", k.Name, int32(r))
	}
	syscall.SyscallN(c.pFinish, c.queue)
	var t0, t1 uint64
	if ev != 0 {
		syscall.SyscallN(c.pGetEventProfilingInfo, ev, clProfilingCommandStart, 8, uintptr(unsafe.Pointer(&t0)), 0)
		syscall.SyscallN(c.pGetEventProfilingInfo, ev, clProfilingCommandEnd, 8, uintptr(unsafe.Pointer(&t1)), 0)
		syscall.SyscallN(c.pReleaseEvent, ev)
	}
	if t1 > t0 {
		return float64(t1-t0) / 1000.0, nil
	}
	return 0, nil
}

// EnqueueBatch submits `count` kernel dispatches back-to-back and waits once (0 intermediate host syncs!).
func (c *Context) EnqueueBatch(k *Kernel, gws, lws []uintptr, count int) error {
	var lwsPtr uintptr
	if len(lws) > 0 {
		lwsPtr = uintptr(unsafe.Pointer(&lws[0]))
	}
	for i := 0; i < count; i++ {
		r, _, _ := syscall.SyscallN(c.pEnqueueNDRangeKernel, c.queue, k.Handle, uintptr(len(gws)), 0, uintptr(unsafe.Pointer(&gws[0])), lwsPtr, 0, 0, 0)
		if int32(r) != 0 {
			return fmt.Errorf("opencl: batch enqueue %s: %d", k.Name, int32(r))
		}
	}
	syscall.SyscallN(c.pFinish, c.queue)
	return nil
}

// RecordKernelBatch records `count` kernel dispatches into a Qualcomm cl_qcom_recordable_queues
// GPU recording so subsequent replays execute with a single driver call (Adreno CUDA-Graph equivalent!).
func (c *Context) RecordKernelBatch(k *Kernel, gws, lws []uintptr, count int) (*Recording, error) {
	if c.recQueue == 0 || c.pNewRecordingQCOM == 0 || c.pEndRecordingQCOM == 0 || c.pEnqueueRecordingQCOM == 0 {
		return nil, fmt.Errorf("opencl: cl_qcom_recordable_queues unavailable")
	}
	var errCode int32
	rec, _, _ := syscall.SyscallN(c.pNewRecordingQCOM, c.recQueue, uintptr(unsafe.Pointer(&errCode)))
	if errCode != 0 || rec == 0 {
		return nil, fmt.Errorf("opencl: clNewRecordingQCOM: %d", errCode)
	}
	var lwsPtr uintptr
	if len(lws) > 0 {
		lwsPtr = uintptr(unsafe.Pointer(&lws[0]))
	}
	for i := 0; i < count; i++ {
		r, _, _ := syscall.SyscallN(c.pEnqueueNDRangeKernel, c.recQueue, k.Handle, uintptr(len(gws)), 0, uintptr(unsafe.Pointer(&gws[0])), lwsPtr, 0, 0, 0)
		if int32(r) != 0 {
			syscall.SyscallN(c.pEndRecordingQCOM, rec)
			syscall.SyscallN(c.pReleaseRecordingQCOM, rec)
			return nil, fmt.Errorf("opencl: record enqueue %s: %d", k.Name, int32(r))
		}
	}
	rc, _, _ := syscall.SyscallN(c.pEndRecordingQCOM, rec)
	if int32(rc) != 0 {
		syscall.SyscallN(c.pReleaseRecordingQCOM, rec)
		return nil, fmt.Errorf("opencl: clEndRecordingQCOM: %d", int32(rc))
	}
	return &Recording{Handle: rec}, nil
}

// ReplayRecording replays a cl_qcom_recordable_queues GPU recording in ONE submit and waits.
func (c *Context) ReplayRecording(rec *Recording) error {
	if rec == nil || rec.Handle == 0 || c.pEnqueueRecordingQCOM == 0 {
		return fmt.Errorf("opencl: invalid recording")
	}
	// clEnqueueRecordingQCOM(queue, recording, num_args, arg_array, num_svm_args, svm_arg_array,
	//   num_global_offsets, offset_array, num_global_workgroups, wg_array, num_local_workgroups, lwg_array,
	//   num_events_in_wait_list, event_wait_list, event)
	r, _, _ := syscall.SyscallN(c.pEnqueueRecordingQCOM, c.queue, rec.Handle,
		0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
	if int32(r) != 0 {
		return fmt.Errorf("opencl: clEnqueueRecordingQCOM: %d", int32(r))
	}
	syscall.SyscallN(c.pFinish, c.queue)
	return nil
}

// ReleaseRecording releases a cl_qcom_recordable_queues recording handle.
func (c *Context) ReleaseRecording(rec *Recording) {
	if rec != nil && rec.Handle != 0 && c.pReleaseRecordingQCOM != 0 {
		syscall.SyscallN(c.pReleaseRecordingQCOM, rec.Handle)
		rec.Handle = 0
	}
}

// Close releases all OpenCL handles and the OpenCL.dll module.
func (c *Context) Close() {
	if c.recQueue != 0 {
		syscall.SyscallN(c.pReleaseCommandQueue, c.recQueue)
		c.recQueue = 0
	}
	if c.queue != 0 {
		syscall.SyscallN(c.pReleaseCommandQueue, c.queue)
		c.queue = 0
	}
	if c.ctx != 0 {
		syscall.SyscallN(c.pReleaseContext, c.ctx)
		c.ctx = 0
	}
	if c.dll != nil {
		c.dll.Release()
		c.dll = nil
	}
}
