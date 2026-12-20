//go:build windows

package pool

import "syscall"

var (
	kernel32DLL        = syscall.NewLazyDLL("kernel32.dll")
	procSwitchToThread = kernel32DLL.NewProc("SwitchToThread")
	switchToThreadAddr uintptr
)

func init() {
	if err := procSwitchToThread.Find(); err == nil {
		switchToThreadAddr = procSwitchToThread.Addr()
	}
}

// osYield yields the current OS thread timeslice to any other ready OS thread on
// the same or parked CPU core via kernel32!SwitchToThread (0 Go heap allocations).
// Prevents 15ms-62ms Windows timer-quantum spin-convoy stalls when numWorkers
// exceeds active unparked cores (e.g. Windows battery core parking or background load).
func osYield() {
	if switchToThreadAddr != 0 {
		_, _, _ = syscall.SyscallN(switchToThreadAddr)
	}
}
