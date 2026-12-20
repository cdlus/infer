//go:build arm64 && !windows

package kernel

import (
	"os"
	"runtime"
	"strings"
)

func detectARM64Features() (hasNEON, hasDP, hasI8MM, hasBF16, hasFP16, hasFHM, hasFCMA bool) {
	// NEON is mandatory on all AArch64 CPUs.
	hasNEON = true
	if runtime.GOOS == "linux" {
		if data, err := os.ReadFile("/proc/cpuinfo"); err == nil {
			for _, line := range strings.Split(string(data), "\n") {
				if !strings.HasPrefix(line, "Features") {
					continue
				}
				if idx := strings.IndexByte(line, ':'); idx >= 0 {
					for _, feat := range strings.Fields(line[idx+1:]) {
						switch feat {
						case "asimddp":
							hasDP = true
						case "i8mm":
							hasI8MM = true
						case "bf16":
							hasBF16 = true
						case "asimdhp":
							hasFP16 = true
						case "asimdfhm":
							hasFHM = true
						case "fcma":
							hasFCMA = true
						}
					}
					return hasNEON, hasDP, hasI8MM, hasBF16, hasFP16, hasFHM, hasFCMA
				}
			}
		}
	}
	// Conservative fallback for non-Linux Unix targets.
	return true, true, false, false, false, false, false
}
