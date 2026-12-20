//go:build !windows

package pool

import "runtime"

func osYield() {
	runtime.Gosched()
}
