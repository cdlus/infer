//go:build linux && cgo

package driver

/*
#cgo LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdint.h>
#include <stddef.h>

typedef int32_t CUresult;
typedef int32_t CUdevice;
typedef void*   CUcontext;
typedef void*   CUmodule;
typedef void*   CUfunction;
typedef void*   CUstream;
typedef void*   CUevent;
typedef void*   CUgraph;
typedef void*   CUgraphExec;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(uint32_t);
typedef CUresult (*fn_cuDeviceGetCount)(int*);
typedef CUresult (*fn_cuDeviceGet)(CUdevice*, int);
typedef CUresult (*fn_cuDeviceGetName)(char*, int, CUdevice);
typedef CUresult (*fn_cuDeviceTotalMem_v2)(size_t*, CUdevice);
typedef CUresult (*fn_cuDeviceGetAttribute)(int*, int, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
typedef CUresult (*fn_cuDevicePrimaryCtxRelease)(CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuCtxSynchronize)(void);
typedef CUresult (*fn_cuMemAlloc_v2)(CUdeviceptr*, size_t);
typedef CUresult (*fn_cuMemFree_v2)(CUdeviceptr);
typedef CUresult (*fn_cuMemAllocHost_v2)(void**, size_t);
typedef CUresult (*fn_cuMemFreeHost)(void*);
typedef CUresult (*fn_cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t);
typedef CUresult (*fn_cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemcpyHtoDAsync_v2)(CUdeviceptr, const void*, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoHAsync_v2)(void*, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuMemcpyDtoDAsync_v2)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
typedef CUresult (*fn_cuMemsetD32Async)(CUdeviceptr, uint32_t, size_t, CUstream);
typedef CUresult (*fn_cuMemsetD8Async)(CUdeviceptr, uint8_t, size_t, CUstream);
typedef CUresult (*fn_cuModuleLoadDataEx)(CUmodule*, const void*, uint32_t, int*, void**);
typedef CUresult (*fn_cuModuleUnload)(CUmodule);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
typedef CUresult (*fn_cuFuncSetAttribute)(CUfunction, int, int);
typedef CUresult (*fn_cuStreamCreate)(CUstream*, uint32_t);
typedef CUresult (*fn_cuStreamDestroy_v2)(CUstream);
typedef CUresult (*fn_cuStreamSynchronize)(CUstream);
typedef CUresult (*fn_cuEventCreate)(CUevent*, uint32_t);
typedef CUresult (*fn_cuEventDestroy_v2)(CUevent);
typedef CUresult (*fn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*fn_cuEventSynchronize)(CUevent);
typedef CUresult (*fn_cuEventElapsedTime)(float*, CUevent, CUevent);
typedef CUresult (*fn_cuLaunchKernel)(CUfunction,
    uint32_t, uint32_t, uint32_t,
    uint32_t, uint32_t, uint32_t,
    uint32_t, CUstream, void**, void**);
typedef CUresult (*fn_cuStreamBeginCapture_v2)(CUstream, int);
typedef CUresult (*fn_cuStreamEndCapture)(CUstream, CUgraph*);
typedef CUresult (*fn_cuGraphInstantiateWithFlags)(CUgraphExec*, CUgraph, uint64_t);
typedef CUresult (*fn_cuGraphInstantiate_v2)(CUgraphExec*, CUgraph, void*, char*, size_t);
typedef CUresult (*fn_cuGraphLaunch)(CUgraphExec, CUstream);
typedef CUresult (*fn_cuGraphExecDestroy)(CUgraphExec);
typedef CUresult (*fn_cuGraphDestroy)(CUgraph);

static void*                       g_lib = NULL;
static fn_cuInit                   p_cuInit = NULL;
static fn_cuDeviceGetCount         p_cuDeviceGetCount = NULL;
static fn_cuDeviceGet              p_cuDeviceGet = NULL;
static fn_cuDeviceGetName          p_cuDeviceGetName = NULL;
static fn_cuDeviceTotalMem_v2      p_cuDeviceTotalMem = NULL;
static fn_cuDeviceGetAttribute     p_cuDeviceGetAttribute = NULL;
static fn_cuDevicePrimaryCtxRetain p_cuPrimaryCtxRetain = NULL;
static fn_cuDevicePrimaryCtxRelease p_cuPrimaryCtxRelease = NULL;
static fn_cuCtxSetCurrent          p_cuCtxSetCurrent = NULL;
static fn_cuCtxSynchronize         p_cuCtxSynchronize = NULL;
static fn_cuMemAlloc_v2            p_cuMemAlloc = NULL;
static fn_cuMemFree_v2             p_cuMemFree = NULL;
static fn_cuMemAllocHost_v2        p_cuMemAllocHost = NULL;
static fn_cuMemFreeHost            p_cuMemFreeHost = NULL;
static fn_cuMemcpyHtoD_v2          p_cuMemcpyHtoD = NULL;
static fn_cuMemcpyDtoH_v2          p_cuMemcpyDtoH = NULL;
static fn_cuMemcpyHtoDAsync_v2     p_cuMemcpyHtoDAsync = NULL;
static fn_cuMemcpyDtoHAsync_v2     p_cuMemcpyDtoHAsync = NULL;
static fn_cuMemcpyDtoDAsync_v2     p_cuMemcpyDtoDAsync = NULL;
static fn_cuMemsetD32Async         p_cuMemsetD32Async = NULL;
static fn_cuMemsetD8Async          p_cuMemsetD8Async = NULL;
static fn_cuModuleLoadDataEx       p_cuModuleLoadDataEx = NULL;
static fn_cuModuleUnload           p_cuModuleUnload = NULL;
static fn_cuModuleGetFunction      p_cuModuleGetFunction = NULL;
static fn_cuFuncSetAttribute       p_cuFuncSetAttribute = NULL;
static fn_cuStreamCreate           p_cuStreamCreate = NULL;
static fn_cuStreamDestroy_v2       p_cuStreamDestroy = NULL;
static fn_cuStreamSynchronize      p_cuStreamSynchronize = NULL;
static fn_cuEventCreate            p_cuEventCreate = NULL;
static fn_cuEventDestroy_v2        p_cuEventDestroy = NULL;
static fn_cuEventRecord            p_cuEventRecord = NULL;
static fn_cuEventSynchronize       p_cuEventSynchronize = NULL;
static fn_cuEventElapsedTime       p_cuEventElapsedTime = NULL;
static fn_cuLaunchKernel           p_cuLaunchKernel = NULL;
static fn_cuStreamBeginCapture_v2  p_cuStreamBeginCapture = NULL;
static fn_cuStreamEndCapture       p_cuStreamEndCapture = NULL;
static fn_cuGraphInstantiateWithFlags p_cuGraphInstantiateFlags = NULL;
static fn_cuGraphInstantiate_v2    p_cuGraphInstantiateV2 = NULL;
static fn_cuGraphLaunch            p_cuGraphLaunch = NULL;
static fn_cuGraphExecDestroy       p_cuGraphExecDestroy = NULL;
static fn_cuGraphDestroy           p_cuGraphDestroy = NULL;

static int cuda_load_lib(void) {
    if (g_lib != NULL) return 1;
    g_lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_lib) g_lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (!g_lib) return 0;

    p_cuInit = (fn_cuInit)dlsym(g_lib, "cuInit");
    p_cuDeviceGetCount = (fn_cuDeviceGetCount)dlsym(g_lib, "cuDeviceGetCount");
    p_cuDeviceGet = (fn_cuDeviceGet)dlsym(g_lib, "cuDeviceGet");
    p_cuDeviceGetName = (fn_cuDeviceGetName)dlsym(g_lib, "cuDeviceGetName");
    p_cuDeviceTotalMem = (fn_cuDeviceTotalMem_v2)dlsym(g_lib, "cuDeviceTotalMem_v2");
    if (!p_cuDeviceTotalMem) p_cuDeviceTotalMem = (fn_cuDeviceTotalMem_v2)dlsym(g_lib, "cuDeviceTotalMem");
    p_cuDeviceGetAttribute = (fn_cuDeviceGetAttribute)dlsym(g_lib, "cuDeviceGetAttribute");
    p_cuPrimaryCtxRetain = (fn_cuDevicePrimaryCtxRetain)dlsym(g_lib, "cuDevicePrimaryCtxRetain");
    p_cuPrimaryCtxRelease = (fn_cuDevicePrimaryCtxRelease)dlsym(g_lib, "cuDevicePrimaryCtxRelease_v2");
    if (!p_cuPrimaryCtxRelease) p_cuPrimaryCtxRelease = (fn_cuDevicePrimaryCtxRelease)dlsym(g_lib, "cuDevicePrimaryCtxRelease");
    p_cuCtxSetCurrent = (fn_cuCtxSetCurrent)dlsym(g_lib, "cuCtxSetCurrent");
    p_cuCtxSynchronize = (fn_cuCtxSynchronize)dlsym(g_lib, "cuCtxSynchronize");
    p_cuMemAlloc = (fn_cuMemAlloc_v2)dlsym(g_lib, "cuMemAlloc_v2");
    p_cuMemFree = (fn_cuMemFree_v2)dlsym(g_lib, "cuMemFree_v2");
    p_cuMemAllocHost = (fn_cuMemAllocHost_v2)dlsym(g_lib, "cuMemAllocHost_v2");
    p_cuMemFreeHost = (fn_cuMemFreeHost)dlsym(g_lib, "cuMemFreeHost");
    p_cuMemcpyHtoD = (fn_cuMemcpyHtoD_v2)dlsym(g_lib, "cuMemcpyHtoD_v2");
    p_cuMemcpyDtoH = (fn_cuMemcpyDtoH_v2)dlsym(g_lib, "cuMemcpyDtoH_v2");
    p_cuMemcpyHtoDAsync = (fn_cuMemcpyHtoDAsync_v2)dlsym(g_lib, "cuMemcpyHtoDAsync_v2");
    p_cuMemcpyDtoHAsync = (fn_cuMemcpyDtoHAsync_v2)dlsym(g_lib, "cuMemcpyDtoHAsync_v2");
    p_cuMemcpyDtoDAsync = (fn_cuMemcpyDtoDAsync_v2)dlsym(g_lib, "cuMemcpyDtoDAsync_v2");
    p_cuMemsetD32Async = (fn_cuMemsetD32Async)dlsym(g_lib, "cuMemsetD32Async");
    p_cuMemsetD8Async = (fn_cuMemsetD8Async)dlsym(g_lib, "cuMemsetD8Async");
    p_cuModuleLoadDataEx = (fn_cuModuleLoadDataEx)dlsym(g_lib, "cuModuleLoadDataEx");
    p_cuModuleUnload = (fn_cuModuleUnload)dlsym(g_lib, "cuModuleUnload");
    p_cuModuleGetFunction = (fn_cuModuleGetFunction)dlsym(g_lib, "cuModuleGetFunction");
    p_cuFuncSetAttribute = (fn_cuFuncSetAttribute)dlsym(g_lib, "cuFuncSetAttribute");
    p_cuStreamCreate = (fn_cuStreamCreate)dlsym(g_lib, "cuStreamCreate");
    p_cuStreamDestroy = (fn_cuStreamDestroy_v2)dlsym(g_lib, "cuStreamDestroy_v2");
    p_cuStreamSynchronize = (fn_cuStreamSynchronize)dlsym(g_lib, "cuStreamSynchronize");
    p_cuEventCreate = (fn_cuEventCreate)dlsym(g_lib, "cuEventCreate");
    p_cuEventDestroy = (fn_cuEventDestroy_v2)dlsym(g_lib, "cuEventDestroy_v2");
    if (!p_cuEventDestroy) p_cuEventDestroy = (fn_cuEventDestroy_v2)dlsym(g_lib, "cuEventDestroy");
    p_cuEventRecord = (fn_cuEventRecord)dlsym(g_lib, "cuEventRecord");
    p_cuEventSynchronize = (fn_cuEventSynchronize)dlsym(g_lib, "cuEventSynchronize");
    p_cuEventElapsedTime = (fn_cuEventElapsedTime)dlsym(g_lib, "cuEventElapsedTime");
    p_cuLaunchKernel = (fn_cuLaunchKernel)dlsym(g_lib, "cuLaunchKernel");
    p_cuStreamBeginCapture = (fn_cuStreamBeginCapture_v2)dlsym(g_lib, "cuStreamBeginCapture_v2");
    if (!p_cuStreamBeginCapture) p_cuStreamBeginCapture = (fn_cuStreamBeginCapture_v2)dlsym(g_lib, "cuStreamBeginCapture");
    p_cuStreamEndCapture = (fn_cuStreamEndCapture)dlsym(g_lib, "cuStreamEndCapture");
    p_cuGraphInstantiateFlags = (fn_cuGraphInstantiateWithFlags)dlsym(g_lib, "cuGraphInstantiateWithFlags");
    p_cuGraphInstantiateV2 = (fn_cuGraphInstantiate_v2)dlsym(g_lib, "cuGraphInstantiate_v2");
    p_cuGraphLaunch = (fn_cuGraphLaunch)dlsym(g_lib, "cuGraphLaunch");
    p_cuGraphExecDestroy = (fn_cuGraphExecDestroy)dlsym(g_lib, "cuGraphExecDestroy");
    p_cuGraphDestroy = (fn_cuGraphDestroy)dlsym(g_lib, "cuGraphDestroy");

    if (!p_cuInit || !p_cuDeviceGetCount || !p_cuLaunchKernel || !p_cuModuleLoadDataEx) {
        dlclose(g_lib);
        g_lib = NULL;
        return 0;
    }
    return 1;
}

static CUresult w_cuInit(uint32_t flags) { return p_cuInit(flags); }
static CUresult w_cuDeviceGetCount(int* c) { return p_cuDeviceGetCount(c); }
static CUresult w_cuDeviceGet(CUdevice* d, int idx) { return p_cuDeviceGet(d, idx); }
static CUresult w_cuDeviceGetName(char* name, int len, CUdevice d) { return p_cuDeviceGetName(name, len, d); }
static CUresult w_cuDeviceTotalMem(size_t* b, CUdevice d) { return p_cuDeviceTotalMem(b, d); }
static CUresult w_cuDeviceGetAttribute(int* v, int attr, CUdevice d) { return p_cuDeviceGetAttribute(v, attr, d); }
static CUresult w_cuPrimaryCtxRetain(CUcontext* ctx, CUdevice d) { return p_cuPrimaryCtxRetain(ctx, d); }
static CUresult w_cuPrimaryCtxRelease(CUdevice d) { return p_cuPrimaryCtxRelease(d); }
static CUresult w_cuCtxSetCurrent(uintptr_t ctx) { return p_cuCtxSetCurrent((CUcontext)ctx); }
static CUresult w_cuCtxSynchronize(void) { return p_cuCtxSynchronize(); }
static CUresult w_cuFuncSetAttribute(uintptr_t fn, int attr, int val) {
    if (!p_cuFuncSetAttribute) return 0;
    return p_cuFuncSetAttribute((CUfunction)fn, attr, val);
}
static CUresult w_cuMemAlloc(CUdeviceptr* p, size_t n) { return p_cuMemAlloc(p, n); }
static CUresult w_cuMemFree(CUdeviceptr p) { return p_cuMemFree(p); }
static CUresult w_cuMemAllocHost(void** p, size_t n) { return p_cuMemAllocHost(p, n); }
static CUresult w_cuMemFreeHost(void* p) { return p_cuMemFreeHost(p); }
static CUresult w_cuMemcpyHtoD(CUdeviceptr dst, const void* src, size_t n) { return p_cuMemcpyHtoD(dst, src, n); }
static CUresult w_cuMemcpyDtoH(void* dst, CUdeviceptr src, size_t n) { return p_cuMemcpyDtoH(dst, src, n); }
static CUresult w_cuMemcpyHtoDAsync(CUdeviceptr dst, const void* src, size_t n, uintptr_t s) { return p_cuMemcpyHtoDAsync(dst, src, n, (CUstream)s); }
static CUresult w_cuMemcpyDtoHAsync(void* dst, CUdeviceptr src, size_t n, uintptr_t s) { return p_cuMemcpyDtoHAsync(dst, src, n, (CUstream)s); }
static CUresult w_cuMemcpyDtoDAsync(CUdeviceptr dst, CUdeviceptr src, size_t n, uintptr_t s) { return p_cuMemcpyDtoDAsync(dst, src, n, (CUstream)s); }
static CUresult w_cuMemsetD32Async(CUdeviceptr dst, uint32_t v, size_t n, uintptr_t s) { return p_cuMemsetD32Async(dst, v, n, (CUstream)s); }
static CUresult w_cuMemsetD8Async(CUdeviceptr dst, uint8_t v, size_t n, uintptr_t s) { return p_cuMemsetD8Async(dst, v, n, (CUstream)s); }
static CUresult w_cuModuleLoadPTX(CUmodule* m, const void* img, char* errLog, size_t errCap, char* infoLog, size_t infoCap) {
    int opts[5] = { 5, 6, 3, 4, 7 }; // ErrorLog, ErrorLogSize, InfoLog, InfoLogSize, OptLevel
    void* vals[5] = { (void*)errLog, (void*)(uintptr_t)errCap, (void*)infoLog, (void*)(uintptr_t)infoCap, (void*)(uintptr_t)4 };
    return p_cuModuleLoadDataEx(m, img, 5, opts, vals);
}
static CUresult w_cuModuleUnload(uintptr_t m) { return p_cuModuleUnload((CUmodule)m); }
static CUresult w_cuModuleGetFunction(CUfunction* f, uintptr_t m, const char* name) { return p_cuModuleGetFunction(f, (CUmodule)m, name); }
static CUresult w_cuStreamCreate(CUstream* s, uint32_t flags) { return p_cuStreamCreate(s, flags); }
static CUresult w_cuStreamDestroy(uintptr_t s) { return p_cuStreamDestroy((CUstream)s); }
static CUresult w_cuStreamSynchronize(uintptr_t s) { return p_cuStreamSynchronize((CUstream)s); }
static CUresult w_cuEventCreate(CUevent* e, uint32_t flags) { return p_cuEventCreate ? p_cuEventCreate(e, flags) : 500; }
static CUresult w_cuEventDestroy(uintptr_t e) { return p_cuEventDestroy ? p_cuEventDestroy((CUevent)e) : 0; }
static CUresult w_cuEventRecord(uintptr_t e, uintptr_t s) { return p_cuEventRecord ? p_cuEventRecord((CUevent)e, (CUstream)s) : 500; }
static CUresult w_cuEventSynchronize(uintptr_t e) { return p_cuEventSynchronize ? p_cuEventSynchronize((CUevent)e) : 500; }
static CUresult w_cuEventElapsedTime(float* ms, uintptr_t a, uintptr_t b) { return p_cuEventElapsedTime ? p_cuEventElapsedTime(ms, (CUevent)a, (CUevent)b) : 500; }
static CUresult w_cuLaunchKernelArgs(uintptr_t f,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t bx, uint32_t by, uint32_t bz,
    uint32_t smem, uintptr_t s, uint64_t* argVals, uint32_t nArgs) {
    void* params[32];
    if (nArgs > 32) nArgs = 32;
    for (uint32_t i = 0; i < nArgs; i++) {
        params[i] = (void*)&argVals[i];
    }
    return p_cuLaunchKernel((CUfunction)f, gx, gy, gz, bx, by, bz, smem, (CUstream)s, params, NULL);
}
static int w_hasGraphs(void) {
    return p_cuStreamBeginCapture && p_cuStreamEndCapture &&
           (p_cuGraphInstantiateFlags || p_cuGraphInstantiateV2) &&
           p_cuGraphLaunch && p_cuGraphExecDestroy && p_cuGraphDestroy;
}
static CUresult w_cuStreamBeginCapture(uintptr_t s, int mode) { return p_cuStreamBeginCapture((CUstream)s, mode); }
static CUresult w_cuStreamEndCapture(uintptr_t s, CUgraph* g) { return p_cuStreamEndCapture((CUstream)s, g); }
static CUresult w_cuGraphInstantiate(CUgraphExec* e, uintptr_t g) {
    if (p_cuGraphInstantiateFlags) return p_cuGraphInstantiateFlags(e, (CUgraph)g, 0);
    return p_cuGraphInstantiateV2(e, (CUgraph)g, NULL, NULL, 0);
}
static CUresult w_cuGraphLaunch(uintptr_t e, uintptr_t s) { return p_cuGraphLaunch((CUgraphExec)e, (CUstream)s); }
static CUresult w_cuGraphExecDestroy(uintptr_t e) { return p_cuGraphExecDestroy((CUgraphExec)e); }
static CUresult w_cuGraphDestroy(uintptr_t g) { return p_cuGraphDestroy((CUgraph)g); }
*/
import "C"

import (
	"fmt"
	"strings"
	"sync"
	"unsafe"
)

var (
	initOnce   sync.Once
	initErr    error
	cudaLoaded bool
)

// Init dynamically loads libcuda.so.1 and initializes the CUDA Driver API.
func Init() error {
	initOnce.Do(func() {
		if C.cuda_load_lib() == 0 {
			initErr = fmt.Errorf("cuda: libcuda.so.1 not found")
			return
		}
		if r := Result(C.w_cuInit(0)); r != Success {
			initErr = fmt.Errorf("cuda: cuInit failed: %w", r)
			return
		}
		var count C.int
		if r := Result(C.w_cuDeviceGetCount(&count)); r != Success || count <= 0 {
			initErr = fmt.Errorf("cuda: no NVIDIA GPU found (count=%d, err=%v)", int(count), r)
			return
		}
		cudaLoaded = true
	})
	return initErr
}

// Available returns true if libcuda.so.1 is loaded and at least one CUDA GPU exists.
func Available() bool {
	return Init() == nil && cudaLoaded
}

// SupportsGraphs reports whether the driver supports CUDA Graphs.
func SupportsGraphs() bool {
	if !Available() {
		return false
	}
	return C.w_hasGraphs() != 0
}

// DeviceCount returns the number of available CUDA GPUs.
func DeviceCount() (int, error) {
	if err := Init(); err != nil {
		return 0, err
	}
	var count C.int
	if r := Result(C.w_cuDeviceGetCount(&count)); r != Success {
		return 0, r
	}
	return int(count), nil
}

// GetDeviceInfo queries hardware characteristics for GPU index idx.
func GetDeviceInfo(idx int) (DeviceInfo, error) {
	if err := Init(); err != nil {
		return DeviceInfo{}, err
	}
	var dev C.CUdevice
	if r := Result(C.w_cuDeviceGet(&dev, C.int(idx))); r != Success {
		return DeviceInfo{}, r
	}
	var nameBuf [256]byte
	if r := Result(C.w_cuDeviceGetName((*C.char)(unsafe.Pointer(&nameBuf[0])), 256, dev)); r != Success {
		return DeviceInfo{}, r
	}
	nameLen := 0
	for nameLen < len(nameBuf) && nameBuf[nameLen] != 0 {
		nameLen++
	}
	var totalMem C.size_t
	_ = C.w_cuDeviceTotalMem(&totalMem, dev)

	getAttr := func(attr int) int {
		var v C.int
		if Result(C.w_cuDeviceGetAttribute(&v, C.int(attr), dev)) == Success {
			return int(v)
		}
		return 0
	}
	memKHz := getAttr(AttrMemoryClockRateKHz)
	busBits := getAttr(AttrGlobalMemoryBusWidthBits)
	// DDR peak bandwidth: 2 * clock(Hz) * (busBits/8) / 1e9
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

// RetainPrimaryContext retains and binds the primary CUDA context for dev.
func RetainPrimaryContext(dev Device) (Context, error) {
	var ctx C.CUcontext
	if r := Result(C.w_cuPrimaryCtxRetain(&ctx, C.CUdevice(dev))); r != Success {
		return 0, r
	}
	if r := Result(C.w_cuCtxSetCurrent(C.uintptr_t(uintptr(ctx)))); r != Success {
		return 0, r
	}
	return Context(uintptr(ctx)), nil
}

// SetCurrentContext binds ctx to the calling OS thread.
func SetCurrentContext(ctx Context) error {
	if r := Result(C.w_cuCtxSetCurrent(C.uintptr_t(ctx))); r != Success {
		return r
	}
	return nil
}

// ReleasePrimaryContext decrements the primary context refcount for dev.
func ReleasePrimaryContext(dev Device) {
	_ = C.w_cuPrimaryCtxRelease(C.CUdevice(dev))
}

// CtxSynchronize blocks until all work in the current context completes.
func CtxSynchronize() error {
	if r := Result(C.w_cuCtxSynchronize()); r != Success {
		return r
	}
	return nil
}

// MemAlloc allocates n bytes of device VRAM.
func MemAlloc(n uint64) (DevicePtr, error) {
	if n == 0 {
		return 0, nil
	}
	var ptr C.CUdeviceptr
	if r := Result(C.w_cuMemAlloc(&ptr, C.size_t(n))); r != Success {
		return 0, fmt.Errorf("cuda MemAlloc(%d bytes): %w", n, r)
	}
	return DevicePtr(ptr), nil
}

// MemFree frees device VRAM allocated via MemAlloc.
func MemFree(ptr DevicePtr) {
	if ptr != 0 {
		_ = C.w_cuMemFree(C.CUdeviceptr(ptr))
	}
}

// MemAllocHost allocates page-locked host memory for fast async DMA.
func MemAllocHost(n int) (PinnedBuf, error) {
	var p unsafe.Pointer
	if r := Result(C.w_cuMemAllocHost(&p, C.size_t(n))); r != Success {
		return PinnedBuf{}, r
	}
	return PinnedBuf{Ptr: p, Size: n}, nil
}

// MemFreeHost frees pinned host memory.
func MemFreeHost(buf PinnedBuf) {
	if buf.Ptr != nil {
		_ = C.w_cuMemFreeHost(buf.Ptr)
	}
}

// MemcpyHtoD synchronously copies n bytes from host src to device dst.
func MemcpyHtoD(dst DevicePtr, src unsafe.Pointer, n uint64) error {
	if n == 0 {
		return nil
	}
	if r := Result(C.w_cuMemcpyHtoD(C.CUdeviceptr(dst), src, C.size_t(n))); r != Success {
		return r
	}
	return nil
}

// MemcpyDtoH synchronously copies n bytes from device src to host dst.
func MemcpyDtoH(dst unsafe.Pointer, src DevicePtr, n uint64) error {
	if n == 0 {
		return nil
	}
	if r := Result(C.w_cuMemcpyDtoH(dst, C.CUdeviceptr(src), C.size_t(n))); r != Success {
		return r
	}
	return nil
}

// MemcpyHtoDAsync asynchronously copies n bytes from host src to device dst on stream s.
func MemcpyHtoDAsync(dst DevicePtr, src unsafe.Pointer, n uint64, s Stream) error {
	if n == 0 {
		return nil
	}
	if r := Result(C.w_cuMemcpyHtoDAsync(C.CUdeviceptr(dst), src, C.size_t(n), C.uintptr_t(s))); r != Success {
		return r
	}
	return nil
}

// MemcpyDtoHAsync asynchronously copies n bytes from device src to host dst on stream s.
func MemcpyDtoHAsync(dst unsafe.Pointer, src DevicePtr, n uint64, s Stream) error {
	if n == 0 {
		return nil
	}
	if r := Result(C.w_cuMemcpyDtoHAsync(dst, C.CUdeviceptr(src), C.size_t(n), C.uintptr_t(s))); r != Success {
		return r
	}
	return nil
}

// MemcpyDtoDAsync asynchronously copies n bytes between device pointers on stream s.
func MemcpyDtoDAsync(dst, src DevicePtr, n uint64, s Stream) error {
	if n == 0 {
		return nil
	}
	if r := Result(C.w_cuMemcpyDtoDAsync(C.CUdeviceptr(dst), C.CUdeviceptr(src), C.size_t(n), C.uintptr_t(s))); r != Success {
		return r
	}
	return nil
}

// MemsetD32Async sets count uint32 values to val on stream s.
func MemsetD32Async(dst DevicePtr, val uint32, count uint64, s Stream) error {
	if count == 0 {
		return nil
	}
	if r := Result(C.w_cuMemsetD32Async(C.CUdeviceptr(dst), C.uint32_t(val), C.size_t(count), C.uintptr_t(s))); r != Success {
		return r
	}
	return nil
}

// MemsetD8Async sets count bytes to val on stream s.
func MemsetD8Async(dst DevicePtr, val byte, count uint64, s Stream) error {
	if count == 0 {
		return nil
	}
	if r := Result(C.w_cuMemsetD8Async(C.CUdeviceptr(dst), C.uint8_t(val), C.size_t(count), C.uintptr_t(s))); r != Success {
		return r
	}
	return nil
}

// LoadModulePTX JIT-compiles a plain-text PTX string via cuModuleLoadDataEx (zero nvcc needed).
func LoadModulePTX(ptx string) (Module, string, error) {
	ptxBytes := make([]byte, len(ptx)+1)
	copy(ptxBytes, ptx)

	const logSize = 16384
	errLog := make([]byte, logSize)
	infoLog := make([]byte, logSize)

	var mod C.CUmodule
	r := Result(C.w_cuModuleLoadPTX(
		&mod,
		unsafe.Pointer(&ptxBytes[0]),
		(*C.char)(unsafe.Pointer(&errLog[0])), C.size_t(logSize),
		(*C.char)(unsafe.Pointer(&infoLog[0])), C.size_t(logSize),
	))
	errStr := cBytesToString(errLog)
	infoStr := cBytesToString(infoLog)
	if r != Success {
		return 0, infoStr, fmt.Errorf("cuda cuModuleLoadDataEx failed (%w): %s", r, errStr)
	}
	return Module(uintptr(mod)), infoStr, nil
}

func cBytesToString(b []byte) string {
	for i, c := range b {
		if c == 0 {
			return string(b[:i])
		}
	}
	return string(b)
}

// UnloadModule unloads a loaded CUDA module.
func UnloadModule(m Module) {
	if m != 0 {
		_ = C.w_cuModuleUnload(C.uintptr_t(m))
	}
}

// GetFunction resolves a kernel entry point by name from a loaded module.
func GetFunction(m Module, name string) (Function, error) {
	nameBytes := make([]byte, len(name)+1)
	copy(nameBytes, name)
	var fn C.CUfunction
	if r := Result(C.w_cuModuleGetFunction(&fn, C.uintptr_t(m), (*C.char)(unsafe.Pointer(&nameBytes[0])))); r != Success {
		return 0, fmt.Errorf("cuda GetFunction(%q): %w", name, r)
	}
	return Function(uintptr(fn)), nil
}

// StreamCreate creates a CUDA stream.
func StreamCreate(flags uint32) (Stream, error) {
	var s C.CUstream
	if r := Result(C.w_cuStreamCreate(&s, C.uint32_t(flags))); r != Success {
		return 0, r
	}
	return Stream(uintptr(s)), nil
}

// StreamDestroy destroys a CUDA stream.
func StreamDestroy(s Stream) {
	if s != 0 {
		_ = C.w_cuStreamDestroy(C.uintptr_t(s))
	}
}

// StreamSynchronize waits until all commands enqueued on s finish.
func StreamSynchronize(s Stream) error {
	if r := Result(C.w_cuStreamSynchronize(C.uintptr_t(s))); r != Success {
		return r
	}
	return nil
}

// FuncSetAttribute configures kernel attributes such as preferred shared-memory carveout (64KB on sm_75+).
func FuncSetAttribute(fn Function, attr, val int) error {
	if r := Result(C.w_cuFuncSetAttribute(C.uintptr_t(fn), C.int(attr), C.int(val))); r != Success {
		return r
	}
	return nil
}

// LaunchKernel dispatches a CUDA kernel on stream s using scalar KernelArgs (0 allocs, 100% cgo-safe).
func LaunchKernel(fn Function, gx, gy, gz, bx, by, bz, smem uint32, s Stream, args *KernelArgs) error {
	r := Result(C.w_cuLaunchKernelArgs(
		C.uintptr_t(fn),
		C.uint32_t(gx), C.uint32_t(gy), C.uint32_t(gz),
		C.uint32_t(bx), C.uint32_t(by), C.uint32_t(bz),
		C.uint32_t(smem), C.uintptr_t(s),
		(*C.uint64_t)(unsafe.Pointer(&args.Vals[0])),
		C.uint32_t(args.Count),
	))
	if r != Success {
		return r
	}
	return nil
}

// StreamBeginCapture begins recording a CUDA Graph on stream s.
func StreamBeginCapture(s Stream, mode int) error {
	if r := Result(C.w_cuStreamBeginCapture(C.uintptr_t(s), C.int(mode))); r != Success {
		return r
	}
	return nil
}

// StreamEndCapture ends recording on stream s and returns the captured CUgraph.
func StreamEndCapture(s Stream) (Graph, error) {
	var g C.CUgraph
	if r := Result(C.w_cuStreamEndCapture(C.uintptr_t(s), &g)); r != Success {
		return 0, r
	}
	return Graph(uintptr(g)), nil
}

// GraphInstantiate compiles a captured CUgraph into an executable CUgraphExec.
func GraphInstantiate(g Graph) (GraphExec, error) {
	var exec C.CUgraphExec
	if r := Result(C.w_cuGraphInstantiate(&exec, C.uintptr_t(g))); r != Success {
		return 0, r
	}
	return GraphExec(uintptr(exec)), nil
}

// GraphLaunch replays an entire captured CUDA Graph in a single driver call.
func GraphLaunch(exec GraphExec, s Stream) error {
	if r := Result(C.w_cuGraphLaunch(C.uintptr_t(exec), C.uintptr_t(s))); r != Success {
		return r
	}
	return nil
}

// GraphExecDestroy destroys an instantiated CUDA Graph executable.
func GraphExecDestroy(exec GraphExec) {
	if exec != 0 {
		_ = C.w_cuGraphExecDestroy(C.uintptr_t(exec))
	}
}

// GraphDestroy destroys a CUDA Graph definition.
func GraphDestroy(g Graph) {
	if g != 0 {
		_ = C.w_cuGraphDestroy(C.uintptr_t(g))
	}
}

// EventCreate creates a GPU hardware timing event.
func EventCreate(flags uint32) (Event, error) {
	var e C.CUevent
	if r := Result(C.w_cuEventCreate(&e, C.uint32_t(flags))); r != Success {
		return 0, r
	}
	return Event(uintptr(e)), nil
}

// EventDestroy destroys a CUDA Event.
func EventDestroy(e Event) {
	if e != 0 {
		_ = C.w_cuEventDestroy(C.uintptr_t(e))
	}
}

// EventRecord records an event on stream s.
func EventRecord(e Event, s Stream) error {
	if r := Result(C.w_cuEventRecord(C.uintptr_t(e), C.uintptr_t(s))); r != Success {
		return r
	}
	return nil
}

// EventSynchronize waits until event e completes on GPU.
func EventSynchronize(e Event) error {
	if r := Result(C.w_cuEventSynchronize(C.uintptr_t(e))); r != Success {
		return r
	}
	return nil
}

// EventElapsedTime returns elapsed GPU hardware time in milliseconds between start and end.
func EventElapsedTime(start, end Event) (float32, error) {
	var ms C.float
	if r := Result(C.w_cuEventElapsedTime(&ms, C.uintptr_t(start), C.uintptr_t(end))); r != Success {
		return 0, r
	}
	return float32(ms), nil
}
