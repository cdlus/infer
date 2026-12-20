//go:build windows

package hires

import (
	"syscall"
	"unsafe"
)

var (
	modKernel32              = syscall.NewLazyDLL("kernel32.dll")
	procQueryPerformanceFreq = modKernel32.NewProc("QueryPerformanceFrequency")
	procQueryPerformanceCtr  = modKernel32.NewProc("QueryPerformanceCounter")
	qpcFreq                  int64
	qpcAddr                  uintptr
)

func init() {
	var f int64
	procQueryPerformanceFreq.Call(uintptr(unsafe.Pointer(&f)))
	if f <= 0 {
		f = 10_000_000
	}
	qpcFreq = f
	qpcAddr = procQueryPerformanceCtr.Addr()
}

// NowNs returns a high-resolution (~100ns) monotonic timestamp in nanoseconds on Windows
// using QueryPerformanceCounter, eliminating Windows's 0.5ms system-clock tick quantization
// during micro-kernel and shape probing. Performs strictly 0 heap allocations.
func NowNs() int64 {
	var c int64
	syscall.SyscallN(qpcAddr, uintptr(unsafe.Pointer(&c)))
	// Split quotient + remainder to prevent int64 overflow for multi-year uptimes.
	sec := c / qpcFreq
	rem := c % qpcFreq
	return sec*1_000_000_000 + (rem*1_000_000_000)/qpcFreq
}
