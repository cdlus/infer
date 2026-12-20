//go:build !windows

package hires

import "time"

var startTime = time.Now()

// NowNs returns a monotonic timestamp in nanoseconds.
func NowNs() int64 {
	return time.Since(startTime).Nanoseconds()
}
