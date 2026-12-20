//go:build !goexperiment.simd

package kernel

// Built without GOEXPERIMENT=simd; Go 1.27 portable SIMD kernels are omitted
// while hand-tuned Go Assembly (ARM64 NEON/SDOT, AMD64 AVX2/FMA) remains active.
