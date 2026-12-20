//go:build !windows

package opencl

import "fmt"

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

type Buffer struct {
	Handle uintptr
	Size   uint64
	Mapped []byte
}

type Kernel struct {
	Handle uintptr
	Name   string
}

type Program struct {
	Handle uintptr
}

type Recording struct {
	Handle uintptr
}

type Context struct {
	Info DeviceInfo
}

func Available() bool { return false }

func Init() (*Context, error) {
	return nil, fmt.Errorf("opencl: native OpenCL backend currently implemented for Windows ARM64/x64")
}

func (c *Context) ProbeQCOMMLInterface(major, minor int32) (uintptr, error) {
	return 0, fmt.Errorf("opencl: unsupported platform")
}
func (c *Context) AllocBuffer(bytes uint64, hostVisible bool) (*Buffer, error) {
	return nil, fmt.Errorf("opencl: unsupported platform")
}
func (c *Context) WriteBuffer(b *Buffer, off uint64, src []byte) error { return nil }
func (c *Context) ReadBuffer(b *Buffer, off uint64, dst []byte) error  { return nil }
func (c *Context) FreeBuffer(b *Buffer)                                {}
func (c *Context) BuildProgram(src string, buildOpts string) (*Program, error) {
	return nil, fmt.Errorf("opencl: unsupported platform")
}
func (c *Context) ReleaseProgram(p *Program)                           {}
func (c *Context) CreateKernel(p *Program, name string) (*Kernel, error) {
	return nil, fmt.Errorf("opencl: unsupported platform")
}
func (c *Context) ReleaseKernel(k *Kernel)                                              {}
func (c *Context) SetArgBuf(k *Kernel, idx uint32, b *Buffer) error                     { return nil }
func (c *Context) SetArgU32(k *Kernel, idx uint32, v uint32) error                      { return nil }
func (c *Context) SetArgF32(k *Kernel, idx uint32, v float32) error                     { return nil }
func (c *Context) EnqueueProfiled(k *Kernel, gws, lws []uintptr) (float64, error)       { return 0, nil }
func (c *Context) EnqueueBatch(k *Kernel, gws, lws []uintptr, count int) error          { return nil }
func (c *Context) RecordKernelBatch(k *Kernel, gws, lws []uintptr, count int) (*Recording, error) {
	return nil, fmt.Errorf("opencl: unsupported platform")
}
func (c *Context) ReplayRecording(rec *Recording) error { return nil }
func (c *Context) ReleaseRecording(rec *Recording)      {}
func (c *Context) Close()                               {}
