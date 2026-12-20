// Package backend defines the canonical zero-allocation inference interfaces shared
// across CPU, Vulkan GPU, Qualcomm Hexagon NPU, Hybrid engines, the HTTP server,
// and the public infer library.
package backend

import (
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/kvcache"
)

// Backend is the unified zero-allocation inference interface natively implemented
// by CPU (engine.Engine), Vulkan GPU (gpu/runtime.Engine), Hexagon NPU
// (npu/runtime.Engine), and Disaggregated Hybrid (hybrid.Engine).
type Backend interface {
	Forward(token int, pos int) []float32
	Prefill(tokens []int, startPos int) []float32
	PrefillWithPrefixCache(promptTokens []int) (logits []float32, reused int, computed int)
	ResetKV()
	KVStats() kvcache.Stats
	GetSampler() *engine.Sampler
	GetMaxSeqLen() int
}

// RollingKVBackend is optionally implemented by backends that perform automatic
// StreamingLLM rolling attention-sink eviction past MaxSeqLen without hard cutoffs.
type RollingKVBackend interface {
	SupportsRollingKV() bool
}

// GreedyBackend is optionally implemented by backends that fuse LM-Head projection
// with parallel L1/subgroup ArgMax, eliminating full-vocab logits DRAM writes (0 allocs).
type GreedyBackend interface {
	ForwardGreedy(token int, pos int) int
}

// GreedyBurstBackend is optionally implemented by GPU backends that execute autonomous
// multi-token greedy decode bursts (e.g. 8 tokens per single CUDA Graph launch) with
// zero intermediate host synchronization or logit readbacks (0 allocs/op).
type GreedyBurstBackend interface {
	DecodeGreedyBurst(startTok int, startPos int, maxSteps int, stopFn func(int) bool, outBuf []int) (int, int)
}

// SpeculativeStats reports cumulative lossless multi-token speculative verification metrics.
type SpeculativeStats = engine.SpeculativeStats

// SpeculativeBackend is optionally implemented by accelerators that support streaming
// multi-token lossless speculative verification (e.g. Hexagon NPU AR-8 Split-KV).
type SpeculativeBackend interface {
	DecodeSpeculativeStream(
		history []int, histLen int, startPos int, maxSteps int, maxDraft int,
		sample engine.SampleParams, onToken func(tok int) bool,
	) (int, int, SpeculativeStats)
}
