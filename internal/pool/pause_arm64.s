//go:build arm64

#include "textflag.h"

// func cpuPause()
// Executes a single ARM64 ISB (0xD5033FDF, ~20-30 ns on Qualcomm Oryon).
// On modern ARM64 cores (including Oryon), YIELD is a 1-cycle NOP; a single ISB cleanly
// throttles spin-wait load-queue traffic while minimizing barrier wakeup latency (~4x faster
// than 4x ISB across 140+ Transformer barriers/token).
TEXT ·cpuPause(SB), NOSPLIT, $0-0
	WORD $0xD5033FDF
	RET
