//go:build !arm64 && !amd64

package pool

import "runtime"

func cpuPause() {
	runtime.Gosched()
}
