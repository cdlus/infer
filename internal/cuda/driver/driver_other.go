//go:build !windows && !(linux && cgo)

package driver

import (
	"fmt"
	"unsafe"
)

var errUnsupported = fmt.Errorf("cuda: requires Windows (nvcuda.dll) or Linux with CGO_ENABLED=1 (libcuda.so.1)")

func Init() error                                                           { return errUnsupported }
func Available() bool                                                       { return false }
func SupportsGraphs() bool                                                  { return false }
func DeviceCount() (int, error)                                             { return 0, errUnsupported }
func GetDeviceInfo(idx int) (DeviceInfo, error)                             { return DeviceInfo{}, errUnsupported }
func RetainPrimaryContext(dev Device) (Context, error)                      { return 0, errUnsupported }
func SetCurrentContext(ctx Context) error                                   { return errUnsupported }
func ReleasePrimaryContext(dev Device)                                      {}
func CtxSynchronize() error                                                 { return errUnsupported }
func MemGetInfo() (uint64, uint64, error)                                   { return 0, 0, errUnsupported }
func MemAlloc(n uint64) (DevicePtr, error)                                  { return 0, errUnsupported }
func MemFree(ptr DevicePtr)                                                 {}
func MemAllocHost(n int) (PinnedBuf, error)                                 { return PinnedBuf{}, errUnsupported }
func MemFreeHost(buf PinnedBuf)                                             {}
func MemcpyHtoD(dst DevicePtr, src unsafe.Pointer, n uint64) error          { return errUnsupported }
func MemcpyDtoH(dst unsafe.Pointer, src DevicePtr, n uint64) error          { return errUnsupported }
func MemcpyHtoDAsync(dst DevicePtr, src unsafe.Pointer, n uint64, s Stream) error {
	return errUnsupported
}
func MemcpyDtoHAsync(dst unsafe.Pointer, src DevicePtr, n uint64, s Stream) error {
	return errUnsupported
}
func MemcpyDtoDAsync(dst, src DevicePtr, n uint64, s Stream) error          { return errUnsupported }
func MemsetD32Async(dst DevicePtr, val uint32, count uint64, s Stream) error { return errUnsupported }
func MemsetD8Async(dst DevicePtr, val byte, count uint64, s Stream) error   { return errUnsupported }
func LoadModulePTX(ptx string) (Module, string, error)                      { return 0, "", errUnsupported }
func UnloadModule(m Module)                                                 {}
func GetFunction(m Module, name string) (Function, error)                   { return 0, errUnsupported }
func StreamCreate(flags uint32) (Stream, error)                             { return 0, errUnsupported }
func StreamDestroy(s Stream)                                                {}
func StreamSynchronize(s Stream) error                                      { return errUnsupported }
func FuncSetAttribute(fn Function, attr, val int) error                     { return errUnsupported }
func LaunchKernel(fn Function, gx, gy, gz, bx, by, bz, smem uint32, s Stream, args *KernelArgs) error {
	return errUnsupported
}
func StreamBeginCapture(s Stream, mode int) error  { return errUnsupported }
func StreamEndCapture(s Stream) (Graph, error)     { return 0, errUnsupported }
func GraphInstantiate(g Graph) (GraphExec, error)  { return 0, errUnsupported }
func GraphLaunch(exec GraphExec, s Stream) error   { return errUnsupported }
func GraphExecDestroy(exec GraphExec)              {}
func GraphDestroy(g Graph)                         {}
func EventCreate(flags uint32) (Event, error)      { return 0, errUnsupported }
func EventDestroy(e Event)                         {}
func EventRecord(e Event, s Stream) error          { return errUnsupported }
func EventSynchronize(e Event) error               { return errUnsupported }
func EventElapsedTime(start, end Event) (float32, error) {
	return 0, errUnsupported
}
func DriverVersion() int                                              { return 0 }
func SupportsLinkCUBIN() bool                                         { return false }
func CompilePTXToCUBIN(ptx string) ([]byte, string, error)            { return nil, "", errUnsupported }
func LoadModuleCUBIN(cubin []byte) (Module, error)                    { return 0, errUnsupported }
func SupportsVMM(dev Device) bool                                     { return false }
func VMMGranularity(dev Device) (uint64, error)                       { return 0, errUnsupported }
func VMMAddressReserve(size, align uint64) (DevicePtr, error)         { return 0, errUnsupported }
func VMMAddressFree(ptr DevicePtr, size uint64)                       {}
func VMMCreatePhysical(dev Device, size uint64) (MemAllocHandle, error) { return 0, errUnsupported }
func VMMReleasePhysical(h MemAllocHandle)                             {}
func VMMMapAndAllow(dev Device, ptr DevicePtr, size uint64, h MemAllocHandle) error {
	return errUnsupported
}
func VMMUnmap(ptr DevicePtr, size uint64) {}
