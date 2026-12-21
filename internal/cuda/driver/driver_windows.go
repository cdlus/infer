//go:build windows

package driver

import (
	"fmt"
	"strings"
	"sync"
	"syscall"
	"unsafe"
)

var (
	winInitOnce sync.Once
	winInitErr  error
	winLoaded   bool

	nvcuda                      *syscall.LazyDLL
	pCuInit                     *syscall.LazyProc
	pCuDeviceGetCount           *syscall.LazyProc
	pCuDeviceGet                *syscall.LazyProc
	pCuDeviceGetName            *syscall.LazyProc
	pCuDeviceTotalMem           *syscall.LazyProc
	pCuDeviceGetAttribute       *syscall.LazyProc
	pCuPrimaryCtxRetain         *syscall.LazyProc
	pCuPrimaryCtxRelease        *syscall.LazyProc
	pCuCtxSetCurrent            *syscall.LazyProc
	pCuCtxSynchronize           *syscall.LazyProc
	pCuMemAlloc                 *syscall.LazyProc
	pCuMemFree                  *syscall.LazyProc
	pCuMemGetInfo               *syscall.LazyProc
	pCuMemAllocHost             *syscall.LazyProc
	pCuMemFreeHost              *syscall.LazyProc
	pCuMemcpyHtoD               *syscall.LazyProc
	pCuMemcpyDtoH               *syscall.LazyProc
	pCuMemcpyHtoDAsync          *syscall.LazyProc
	pCuMemcpyDtoHAsync          *syscall.LazyProc
	pCuMemcpyDtoDAsync          *syscall.LazyProc
	pCuMemsetD32Async           *syscall.LazyProc
	pCuMemsetD8Async            *syscall.LazyProc
	pCuModuleLoadDataEx         *syscall.LazyProc
	pCuModuleUnload             *syscall.LazyProc
	pCuModuleGetFunction        *syscall.LazyProc
	pCuFuncSetAttribute         *syscall.LazyProc
	pCuStreamCreate             *syscall.LazyProc
	pCuStreamDestroy            *syscall.LazyProc
	pCuStreamSynchronize        *syscall.LazyProc
	pCuEventCreate              *syscall.LazyProc
	pCuEventDestroy             *syscall.LazyProc
	pCuEventRecord              *syscall.LazyProc
	pCuEventSynchronize         *syscall.LazyProc
	pCuEventElapsedTime         *syscall.LazyProc
	pCuLaunchKernel             *syscall.LazyProc
	pCuStreamBeginCapture       *syscall.LazyProc
	pCuStreamEndCapture         *syscall.LazyProc
	pCuGraphInstantiateFlags    *syscall.LazyProc
	pCuGraphLaunch              *syscall.LazyProc
	pCuGraphExecDestroy         *syscall.LazyProc
	pCuGraphDestroy             *syscall.LazyProc
	pCuDriverGetVersion         *syscall.LazyProc
	pCuLinkCreate               *syscall.LazyProc
	pCuLinkAddData              *syscall.LazyProc
	pCuLinkComplete             *syscall.LazyProc
	pCuLinkDestroy              *syscall.LazyProc
	pCuMemGetAllocGranularity   *syscall.LazyProc
	pCuMemAddressReserve        *syscall.LazyProc
	pCuMemAddressFree           *syscall.LazyProc
	pCuMemCreate                *syscall.LazyProc
	pCuMemRelease               *syscall.LazyProc
	pCuMemMap                   *syscall.LazyProc
	pCuMemUnmap                 *syscall.LazyProc
	pCuMemSetAccess             *syscall.LazyProc
)

// Init dynamically loads nvcuda.dll (pure Go, CGO_ENABLED=0) and initializes CUDA.
func Init() error {
	winInitOnce.Do(func() {
		nvcuda = syscall.NewLazyDLL("nvcuda.dll")
		if err := nvcuda.Load(); err != nil {
			winInitErr = fmt.Errorf("cuda: nvcuda.dll not found: %w", err)
			return
		}
		pCuInit = nvcuda.NewProc("cuInit")
		pCuDeviceGetCount = nvcuda.NewProc("cuDeviceGetCount")
		pCuDeviceGet = nvcuda.NewProc("cuDeviceGet")
		pCuDeviceGetName = nvcuda.NewProc("cuDeviceGetName")
		pCuDeviceTotalMem = nvcuda.NewProc("cuDeviceTotalMem_v2")
		pCuDeviceGetAttribute = nvcuda.NewProc("cuDeviceGetAttribute")
		pCuPrimaryCtxRetain = nvcuda.NewProc("cuDevicePrimaryCtxRetain")
		pCuPrimaryCtxRelease = nvcuda.NewProc("cuDevicePrimaryCtxRelease_v2")
		pCuCtxSetCurrent = nvcuda.NewProc("cuCtxSetCurrent")
		pCuCtxSynchronize = nvcuda.NewProc("cuCtxSynchronize")
		pCuMemAlloc = nvcuda.NewProc("cuMemAlloc_v2")
		pCuMemFree = nvcuda.NewProc("cuMemFree_v2")
		pCuMemGetInfo = nvcuda.NewProc("cuMemGetInfo_v2")
		pCuMemAllocHost = nvcuda.NewProc("cuMemAllocHost_v2")
		pCuMemFreeHost = nvcuda.NewProc("cuMemFreeHost")
		pCuMemcpyHtoD = nvcuda.NewProc("cuMemcpyHtoD_v2")
		pCuMemcpyDtoH = nvcuda.NewProc("cuMemcpyDtoH_v2")
		pCuMemcpyHtoDAsync = nvcuda.NewProc("cuMemcpyHtoDAsync_v2")
		pCuMemcpyDtoHAsync = nvcuda.NewProc("cuMemcpyDtoHAsync_v2")
		pCuMemcpyDtoDAsync = nvcuda.NewProc("cuMemcpyDtoDAsync_v2")
		pCuMemsetD32Async = nvcuda.NewProc("cuMemsetD32Async")
		pCuMemsetD8Async = nvcuda.NewProc("cuMemsetD8Async")
		pCuModuleLoadDataEx = nvcuda.NewProc("cuModuleLoadDataEx")
		pCuModuleUnload = nvcuda.NewProc("cuModuleUnload")
		pCuModuleGetFunction = nvcuda.NewProc("cuModuleGetFunction")
		pCuFuncSetAttribute = nvcuda.NewProc("cuFuncSetAttribute")
		pCuStreamCreate = nvcuda.NewProc("cuStreamCreate")
		pCuStreamDestroy = nvcuda.NewProc("cuStreamDestroy_v2")
		pCuStreamSynchronize = nvcuda.NewProc("cuStreamSynchronize")
		pCuEventCreate = nvcuda.NewProc("cuEventCreate")
		pCuEventDestroy = nvcuda.NewProc("cuEventDestroy_v2")
		pCuEventRecord = nvcuda.NewProc("cuEventRecord")
		pCuEventSynchronize = nvcuda.NewProc("cuEventSynchronize")
		pCuEventElapsedTime = nvcuda.NewProc("cuEventElapsedTime")
		pCuLaunchKernel = nvcuda.NewProc("cuLaunchKernel")
		pCuStreamBeginCapture = nvcuda.NewProc("cuStreamBeginCapture_v2")
		pCuStreamEndCapture = nvcuda.NewProc("cuStreamEndCapture")
		pCuGraphInstantiateFlags = nvcuda.NewProc("cuGraphInstantiateWithFlags")
		pCuGraphLaunch = nvcuda.NewProc("cuGraphLaunch")
		pCuGraphExecDestroy = nvcuda.NewProc("cuGraphExecDestroy")
		pCuGraphDestroy = nvcuda.NewProc("cuGraphDestroy")
		pCuDriverGetVersion = nvcuda.NewProc("cuDriverGetVersion")
		pCuLinkCreate = nvcuda.NewProc("cuLinkCreate_v2")
		pCuLinkAddData = nvcuda.NewProc("cuLinkAddData_v2")
		pCuLinkComplete = nvcuda.NewProc("cuLinkComplete")
		pCuLinkDestroy = nvcuda.NewProc("cuLinkDestroy")
		pCuMemGetAllocGranularity = nvcuda.NewProc("cuMemGetAllocationGranularity")
		pCuMemAddressReserve = nvcuda.NewProc("cuMemAddressReserve")
		pCuMemAddressFree = nvcuda.NewProc("cuMemAddressFree")
		pCuMemCreate = nvcuda.NewProc("cuMemCreate")
		pCuMemRelease = nvcuda.NewProc("cuMemRelease")
		pCuMemMap = nvcuda.NewProc("cuMemMap")
		pCuMemUnmap = nvcuda.NewProc("cuMemUnmap")
		pCuMemSetAccess = nvcuda.NewProc("cuMemSetAccess")

		r, _, _ := pCuInit.Call(0)
		if res := Result(r); res != Success {
			winInitErr = fmt.Errorf("cuda: cuInit failed: %w", res)
			return
		}
		var count int32
		r, _, _ = pCuDeviceGetCount.Call(uintptr(unsafe.Pointer(&count)))
		if res := Result(r); res != Success || count <= 0 {
			winInitErr = fmt.Errorf("cuda: no NVIDIA GPU found (count=%d, err=%v)", count, res)
			return
		}
		winLoaded = true
	})
	return winInitErr
}

// Available returns true if nvcuda.dll is present and at least one NVIDIA GPU exists.
func Available() bool {
	return Init() == nil && winLoaded
}

// SupportsGraphs reports whether CUDA Graphs symbols are present in nvcuda.dll.
func SupportsGraphs() bool {
	if !Available() {
		return false
	}
	return pCuStreamBeginCapture.Find() == nil &&
		pCuStreamEndCapture.Find() == nil &&
		pCuGraphInstantiateFlags.Find() == nil &&
		pCuGraphLaunch.Find() == nil
}

// DeviceCount returns the number of available CUDA GPUs.
func DeviceCount() (int, error) {
	if err := Init(); err != nil {
		return 0, err
	}
	var count int32
	r, _, _ := pCuDeviceGetCount.Call(uintptr(unsafe.Pointer(&count)))
	if res := Result(r); res != Success {
		return 0, res
	}
	return int(count), nil
}

// GetDeviceInfo queries hardware characteristics for GPU index idx.
func GetDeviceInfo(idx int) (DeviceInfo, error) {
	if err := Init(); err != nil {
		return DeviceInfo{}, err
	}
	var dev int32
	r, _, _ := pCuDeviceGet.Call(uintptr(unsafe.Pointer(&dev)), uintptr(idx))
	if res := Result(r); res != Success {
		return DeviceInfo{}, res
	}
	var nameBuf [256]byte
	r, _, _ = pCuDeviceGetName.Call(uintptr(unsafe.Pointer(&nameBuf[0])), 256, uintptr(dev))
	if res := Result(r); res != Success {
		return DeviceInfo{}, res
	}
	nameLen := 0
	for nameLen < len(nameBuf) && nameBuf[nameLen] != 0 {
		nameLen++
	}
	var totalMem uintptr
	_, _, _ = pCuDeviceTotalMem.Call(uintptr(unsafe.Pointer(&totalMem)), uintptr(dev))

	getAttr := func(attr int) int {
		var v int32
		rr, _, _ := pCuDeviceGetAttribute.Call(uintptr(unsafe.Pointer(&v)), uintptr(attr), uintptr(dev))
		if Result(rr) == Success {
			return int(v)
		}
		return 0
	}
	memKHz := getAttr(AttrMemoryClockRateKHz)
	busBits := getAttr(AttrGlobalMemoryBusWidthBits)
	peakBW := 2.0 * float64(memKHz) * 1e3 * (float64(busBits) / 8.0) / 1e9

	return DeviceInfo{
		Index:               idx,
		Handle:              Device(dev),
		Name:                strings.TrimSpace(string(nameBuf[:nameLen])),
		SMMajor:             getAttr(AttrComputeCapabilityMajor),
		SMMinor:             getAttr(AttrComputeCapabilityMinor),
		TotalVRAM:           uint64(totalMem),
		MultiProcessorCount: getAttr(AttrMultiProcessorCount),
		WarpSize:            getAttr(AttrWarpSize),
		MaxThreadsPerBlock:  getAttr(AttrMaxThreadsPerBlock),
		SharedMemPerBlock:   getAttr(AttrMaxSharedMemoryPerBlock),
		L2CacheBytes:        getAttr(AttrL2CacheSize),
		MemClockKHz:         memKHz,
		MemBusWidthBits:     busBits,
		PeakBWGBs:           peakBW,
	}, nil
}

func RetainPrimaryContext(dev Device) (Context, error) {
	var ctx uintptr
	r, _, _ := pCuPrimaryCtxRetain.Call(uintptr(unsafe.Pointer(&ctx)), uintptr(dev))
	if res := Result(r); res != Success {
		return 0, res
	}
	r, _, _ = pCuCtxSetCurrent.Call(ctx)
	if res := Result(r); res != Success {
		return 0, res
	}
	return Context(ctx), nil
}

func SetCurrentContext(ctx Context) error {
	r, _, _ := pCuCtxSetCurrent.Call(uintptr(ctx))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func ReleasePrimaryContext(dev Device) {
	_, _, _ = pCuPrimaryCtxRelease.Call(uintptr(dev))
}

func CtxSynchronize() error {
	r, _, _ := pCuCtxSynchronize.Call()
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

// MemGetInfo returns (free, total) device VRAM in bytes for the current CUDA context.
func MemGetInfo() (uint64, uint64, error) {
	if pCuMemGetInfo == nil || pCuMemGetInfo.Find() != nil {
		return 0, 0, fmt.Errorf("cuda MemGetInfo: symbol unavailable")
	}
	var freeB, totalB uint64
	r, _, _ := pCuMemGetInfo.Call(uintptr(unsafe.Pointer(&freeB)), uintptr(unsafe.Pointer(&totalB)))
	if res := Result(r); res != Success {
		return 0, 0, fmt.Errorf("cuda MemGetInfo: %w", res)
	}
	return freeB, totalB, nil
}

func MemAlloc(n uint64) (DevicePtr, error) {
	if n == 0 {
		return 0, nil
	}
	var ptr uint64
	r, _, _ := pCuMemAlloc.Call(uintptr(unsafe.Pointer(&ptr)), uintptr(n))
	if res := Result(r); res != Success {
		return 0, fmt.Errorf("cuda MemAlloc(%d bytes): %w", n, res)
	}
	return DevicePtr(ptr), nil
}

func MemFree(ptr DevicePtr) {
	if ptr != 0 {
		_, _, _ = pCuMemFree.Call(uintptr(ptr))
	}
}

func MemAllocHost(n int) (PinnedBuf, error) {
	var p unsafe.Pointer
	r, _, _ := pCuMemAllocHost.Call(uintptr(unsafe.Pointer(&p)), uintptr(n))
	if res := Result(r); res != Success {
		return PinnedBuf{}, res
	}
	return PinnedBuf{Ptr: p, Size: n}, nil
}

func MemFreeHost(buf PinnedBuf) {
	if buf.Ptr != nil {
		_, _, _ = pCuMemFreeHost.Call(uintptr(buf.Ptr))
	}
}

func MemcpyHtoD(dst DevicePtr, src unsafe.Pointer, n uint64) error {
	if n == 0 {
		return nil
	}
	r, _, _ := pCuMemcpyHtoD.Call(uintptr(dst), uintptr(src), uintptr(n))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func MemcpyDtoH(dst unsafe.Pointer, src DevicePtr, n uint64) error {
	if n == 0 {
		return nil
	}
	r, _, _ := pCuMemcpyDtoH.Call(uintptr(dst), uintptr(src), uintptr(n))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func MemcpyHtoDAsync(dst DevicePtr, src unsafe.Pointer, n uint64, s Stream) error {
	if n == 0 {
		return nil
	}
	r, _, _ := pCuMemcpyHtoDAsync.Call(uintptr(dst), uintptr(src), uintptr(n), uintptr(s))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func MemcpyDtoHAsync(dst unsafe.Pointer, src DevicePtr, n uint64, s Stream) error {
	if n == 0 {
		return nil
	}
	r, _, _ := pCuMemcpyDtoHAsync.Call(uintptr(dst), uintptr(src), uintptr(n), uintptr(s))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func MemcpyDtoDAsync(dst, src DevicePtr, n uint64, s Stream) error {
	if n == 0 {
		return nil
	}
	r, _, _ := pCuMemcpyDtoDAsync.Call(uintptr(dst), uintptr(src), uintptr(n), uintptr(s))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func MemsetD32Async(dst DevicePtr, val uint32, count uint64, s Stream) error {
	if count == 0 {
		return nil
	}
	r, _, _ := pCuMemsetD32Async.Call(uintptr(dst), uintptr(val), uintptr(count), uintptr(s))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func MemsetD8Async(dst DevicePtr, val byte, count uint64, s Stream) error {
	if count == 0 {
		return nil
	}
	r, _, _ := pCuMemsetD8Async.Call(uintptr(dst), uintptr(val), uintptr(count), uintptr(s))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func LoadModulePTX(ptx string) (Module, string, error) {
	ptxBytes := make([]byte, len(ptx)+1)
	copy(ptxBytes, ptx)

	const logSize = 16384
	errLog := make([]byte, logSize)
	infoLog := make([]byte, logSize)

	opts := [5]int32{
		JitErrorLogBuffer,
		JitErrorLogBufferSizeB,
		JitInfoLogBuffer,
		JitInfoLogBufferSizeB,
		JitOptimizationLevel,
	}
	vals := [5]uintptr{
		uintptr(unsafe.Pointer(&errLog[0])),
		uintptr(logSize),
		uintptr(unsafe.Pointer(&infoLog[0])),
		uintptr(logSize),
		4,
	}
	var mod uintptr
	r, _, _ := pCuModuleLoadDataEx.Call(
		uintptr(unsafe.Pointer(&mod)),
		uintptr(unsafe.Pointer(&ptxBytes[0])),
		5,
		uintptr(unsafe.Pointer(&opts[0])),
		uintptr(unsafe.Pointer(&vals[0])),
	)
	errStr := cBytesToString(errLog)
	infoStr := cBytesToString(infoLog)
	if res := Result(r); res != Success {
		return 0, infoStr, fmt.Errorf("cuda cuModuleLoadDataEx failed (%w): %s", res, errStr)
	}
	return Module(mod), infoStr, nil
}

func cBytesToString(b []byte) string {
	for i, c := range b {
		if c == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

func UnloadModule(m Module) {
	if m != 0 {
		_, _, _ = pCuModuleUnload.Call(uintptr(m))
	}
}

func GetFunction(m Module, name string) (Function, error) {
	nameBytes := make([]byte, len(name)+1)
	copy(nameBytes, name)
	var fn uintptr
	r, _, _ := pCuModuleGetFunction.Call(uintptr(unsafe.Pointer(&fn)), uintptr(m), uintptr(unsafe.Pointer(&nameBytes[0])))
	if res := Result(r); res != Success {
		return 0, fmt.Errorf("cuda GetFunction(%q): %w", name, res)
	}
	return Function(fn), nil
}

func StreamCreate(flags uint32) (Stream, error) {
	var s uintptr
	r, _, _ := pCuStreamCreate.Call(uintptr(unsafe.Pointer(&s)), uintptr(flags))
	if res := Result(r); res != Success {
		return 0, res
	}
	return Stream(s), nil
}

func StreamDestroy(s Stream) {
	if s != 0 {
		_, _, _ = pCuStreamDestroy.Call(uintptr(s))
	}
}

func StreamSynchronize(s Stream) error {
	r, _, _ := pCuStreamSynchronize.Call(uintptr(s))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func FuncSetAttribute(fn Function, attr, val int) error {
	if pCuFuncSetAttribute == nil || pCuFuncSetAttribute.Find() != nil {
		return nil
	}
	r, _, _ := pCuFuncSetAttribute.Call(uintptr(fn), uintptr(attr), uintptr(val))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func LaunchKernel(fn Function, gx, gy, gz, bx, by, bz, smem uint32, s Stream, args *KernelArgs) error {
	var params [32]uintptr
	n := args.Count
	if n > 32 {
		n = 32
	}
	for i := uint32(0); i < n; i++ {
		params[i] = uintptr(unsafe.Pointer(&args.Vals[i]))
	}
	r, _, _ := pCuLaunchKernel.Call(
		uintptr(fn),
		uintptr(gx), uintptr(gy), uintptr(gz),
		uintptr(bx), uintptr(by), uintptr(bz),
		uintptr(smem), uintptr(s),
		uintptr(unsafe.Pointer(&params[0])),
		0,
	)
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func StreamBeginCapture(s Stream, mode int) error {
	r, _, _ := pCuStreamBeginCapture.Call(uintptr(s), uintptr(mode))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func StreamEndCapture(s Stream) (Graph, error) {
	var g uintptr
	r, _, _ := pCuStreamEndCapture.Call(uintptr(s), uintptr(unsafe.Pointer(&g)))
	if res := Result(r); res != Success {
		return 0, res
	}
	return Graph(g), nil
}

func GraphInstantiate(g Graph) (GraphExec, error) {
	var exec uintptr
	r, _, _ := pCuGraphInstantiateFlags.Call(uintptr(unsafe.Pointer(&exec)), uintptr(g), 0)
	if res := Result(r); res != Success {
		return 0, res
	}
	return GraphExec(exec), nil
}

func GraphLaunch(exec GraphExec, s Stream) error {
	r, _, _ := pCuGraphLaunch.Call(uintptr(exec), uintptr(s))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func GraphExecDestroy(exec GraphExec) {
	if exec != 0 {
		_, _, _ = pCuGraphExecDestroy.Call(uintptr(exec))
	}
}

func GraphDestroy(g Graph) {
	if g != 0 {
		_, _, _ = pCuGraphDestroy.Call(uintptr(g))
	}
}

func EventCreate(flags uint32) (Event, error) {
	var e uintptr
	r, _, _ := pCuEventCreate.Call(uintptr(unsafe.Pointer(&e)), uintptr(flags))
	if res := Result(r); res != Success {
		return 0, res
	}
	return Event(e), nil
}

func EventDestroy(e Event) {
	if e != 0 {
		_, _, _ = pCuEventDestroy.Call(uintptr(e))
	}
}

func EventRecord(e Event, s Stream) error {
	r, _, _ := pCuEventRecord.Call(uintptr(e), uintptr(s))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func EventSynchronize(e Event) error {
	r, _, _ := pCuEventSynchronize.Call(uintptr(e))
	if res := Result(r); res != Success {
		return res
	}
	return nil
}

func EventElapsedTime(start, end Event) (float32, error) {
	var ms float32
	r, _, _ := pCuEventElapsedTime.Call(uintptr(unsafe.Pointer(&ms)), uintptr(start), uintptr(end))
	if res := Result(r); res != Success {
		return 0, res
	}
	return ms, nil
}

func DriverVersion() int {
	if err := Init(); err != nil || pCuDriverGetVersion.Find() != nil {
		return 0
	}
	var v int32
	_, _, _ = pCuDriverGetVersion.Call(uintptr(unsafe.Pointer(&v)))
	return int(v)
}

func SupportsLinkCUBIN() bool {
	return winLoaded &&
		pCuLinkCreate.Find() == nil && pCuLinkAddData.Find() == nil &&
		pCuLinkComplete.Find() == nil && pCuLinkDestroy.Find() == nil
}

func CompilePTXToCUBIN(ptx string) ([]byte, string, error) {
	if !SupportsLinkCUBIN() {
		return nil, "", fmt.Errorf("cuda: cuLink API unavailable")
	}
	ptxBytes := make([]byte, len(ptx)+1)
	copy(ptxBytes, ptx)
	const logSize = 16384
	errLog := make([]byte, logSize)
	opts := [3]int32{JitErrorLogBuffer, JitErrorLogBufferSizeB, JitOptimizationLevel}
	vals := [3]uintptr{uintptr(unsafe.Pointer(&errLog[0])), uintptr(logSize), 4}
	var st uintptr
	r, _, _ := pCuLinkCreate.Call(3, uintptr(unsafe.Pointer(&opts[0])), uintptr(unsafe.Pointer(&vals[0])), uintptr(unsafe.Pointer(&st)))
	if res := Result(r); res != Success {
		return nil, cBytesToString(errLog), fmt.Errorf("cuda cuLinkCreate failed: %w", res)
	}
	defer pCuLinkDestroy.Call(st)
	name := append([]byte("infer_mod.ptx"), 0)
	r, _, _ = pCuLinkAddData.Call(st, 1, uintptr(unsafe.Pointer(&ptxBytes[0])), uintptr(len(ptxBytes)), uintptr(unsafe.Pointer(&name[0])), 0, 0, 0)
	if res := Result(r); res != Success {
		return nil, cBytesToString(errLog), fmt.Errorf("cuda cuLinkAddData failed (%w): %s", res, cBytesToString(errLog))
	}
	var outPtr unsafe.Pointer
	var outLen uintptr
	r, _, _ = pCuLinkComplete.Call(st, uintptr(unsafe.Pointer(&outPtr)), uintptr(unsafe.Pointer(&outLen)))
	if res := Result(r); res != Success {
		return nil, cBytesToString(errLog), fmt.Errorf("cuda cuLinkComplete failed (%w): %s", res, cBytesToString(errLog))
	}
	cubin := make([]byte, int(outLen))
	if outLen > 0 {
		copy(cubin, unsafe.Slice((*byte)(outPtr), int(outLen)))
	}
	return cubin, cBytesToString(errLog), nil
}

func LoadModuleCUBIN(cubin []byte) (Module, error) {
	if len(cubin) == 0 {
		return 0, ErrInvalidImage
	}
	var mod uintptr
	r, _, _ := pCuModuleLoadDataEx.Call(uintptr(unsafe.Pointer(&mod)), uintptr(unsafe.Pointer(&cubin[0])), 0, 0, 0)
	if res := Result(r); res != Success {
		return 0, res
	}
	return Module(mod), nil
}

type winMemLocation struct {
	Type int32
	ID   int32
}

type winMemAllocProp struct {
	Type                 int32
	RequestedHandleTypes int32
	Location             winMemLocation
	Win32HandleMetaData  uintptr
	AllocFlags           [8]byte
}

type winMemAccessDesc struct {
	Location winMemLocation
	Flags    int32
}

func SupportsVMM(dev Device) bool {
	if !winLoaded ||
		pCuMemGetAllocGranularity.Find() != nil || pCuMemAddressReserve.Find() != nil ||
		pCuMemAddressFree.Find() != nil || pCuMemCreate.Find() != nil ||
		pCuMemRelease.Find() != nil || pCuMemMap.Find() != nil ||
		pCuMemUnmap.Find() != nil || pCuMemSetAccess.Find() != nil {
		return false
	}
	var v int32
	r, _, _ := pCuDeviceGetAttribute.Call(uintptr(unsafe.Pointer(&v)), uintptr(AttrVirtualMemoryManagement), uintptr(dev))
	return Result(r) == Success && v != 0
}

func VMMGranularity(dev Device) (uint64, error) {
	prop := winMemAllocProp{Type: 1, Location: winMemLocation{Type: 1, ID: int32(dev)}}
	var g uintptr
	r, _, _ := pCuMemGetAllocGranularity.Call(uintptr(unsafe.Pointer(&g)), uintptr(unsafe.Pointer(&prop)), 0)
	if res := Result(r); res != Success {
		return 0, res
	}
	return uint64(g), nil
}

func VMMAddressReserve(size, align uint64) (DevicePtr, error) {
	var p uint64
	r, _, _ := pCuMemAddressReserve.Call(uintptr(unsafe.Pointer(&p)), uintptr(size), uintptr(align), 0, 0)
	if res := Result(r); res != Success {
		return 0, res
	}
	return DevicePtr(p), nil
}

func VMMAddressFree(ptr DevicePtr, size uint64) {
	if ptr != 0 && size > 0 {
		_, _, _ = pCuMemAddressFree.Call(uintptr(ptr), uintptr(size))
	}
}

func VMMCreatePhysical(dev Device, size uint64) (MemAllocHandle, error) {
	prop := winMemAllocProp{Type: 1, Location: winMemLocation{Type: 1, ID: int32(dev)}}
	var h uint64
	r, _, _ := pCuMemCreate.Call(uintptr(unsafe.Pointer(&h)), uintptr(size), uintptr(unsafe.Pointer(&prop)), 0)
	if res := Result(r); res != Success {
		return 0, res
	}
	return MemAllocHandle(h), nil
}

func VMMReleasePhysical(h MemAllocHandle) {
	if h != 0 {
		_, _, _ = pCuMemRelease.Call(uintptr(h))
	}
}

func VMMMapAndAllow(dev Device, ptr DevicePtr, size uint64, h MemAllocHandle) error {
	r, _, _ := pCuMemMap.Call(uintptr(ptr), uintptr(size), 0, uintptr(h), 0)
	if res := Result(r); res != Success {
		return res
	}
	desc := winMemAccessDesc{Location: winMemLocation{Type: 1, ID: int32(dev)}, Flags: 3}
	r, _, _ = pCuMemSetAccess.Call(uintptr(ptr), uintptr(size), uintptr(unsafe.Pointer(&desc)), 1)
	if res := Result(r); res != Success {
		_, _, _ = pCuMemUnmap.Call(uintptr(ptr), uintptr(size))
		return res
	}
	return nil
}

func VMMUnmap(ptr DevicePtr, size uint64) {
	if ptr != 0 && size > 0 {
		_, _, _ = pCuMemUnmap.Call(uintptr(ptr), uintptr(size))
	}
}
