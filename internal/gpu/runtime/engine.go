package runtime

import (
	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/gpuprobe"
	"github.com/cdlus/infer/internal/gpu/spirv"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/patch"
	"github.com/cdlus/infer/internal/suffix"
)

const (
	// MaxPrefillBatch is the pre-allocated chunk size for Tiled GPU GEMM Prefill (0 runtime allocs!).
	MaxPrefillBatch = 64
	// DecodeBurstSize is the number of autonomous greedy decode steps fused into ONE Vulkan submit
	// (eliminates 87.5% of WDDM fence waits and 99.99% of CPU logit readback bandwidth!).
	DecodeBurstSize = 8
	// SplitKThreshold is the context length at which decode automatically switches to pre-recorded
	// Split-K FlashDecoding (decodeSplitCmd) to saturate GPU CUs across long contexts!
	SplitKThreshold = 512
	// SplitKNumSplits is the number of parallel KV splits in Split-K FlashDecoding.
	SplitKNumSplits = 4
)

// Options configures the GPU-resident Transformer runtime.
type Options struct {
	MaxSeqLen    int                       // Maximum KV cache context length (0 = model default capped at 4096)
	KVDType      kvcache.DType             // kvcache.DTypeF16 (50% VRAM), kvcache.DTypeQ8_0 (28% VRAM!), or kvcache.DTypeF32
	SinkTokens   int                       // Attention-sink tokens kept during sliding-window eviction (default 4)
	Seed         uint64                    // RNG seed for sampler
	GPUProfile   *gpuprobe.GPUProfile      // Optional pre-probed GPU hardware profile (skips re-probing)
	ModelProfile *gpuprobe.GPUModelProfile // Optional pre-probed GPU model profile (skips live kernel tournament)
	CacheDir     string                    // Optional disk cache directory for GPU HW & Model profiles (sub-ms cold load!)
	Patch        *patch.ModelPatch         // Optional composable model patch (nil = patch.Default() with 16B SOA16)
}

// StageBreakdown reports hardware-timestamped GPU microseconds per transformer stage for 1 token.
type StageBreakdown struct {
	EmbedUs     float64
	NormQuantUs float64
	QKVUs       float64
	RoPEKVUs    float64
	FlashGQAUs  float64
	AttnOUs     float64
	SwiGLUUs    float64
	FFNDownUs   float64
	LMHeadUs    float64
	TotalGPUUs  float64
	TotalWallUs float64
}

type weightWindow struct {
	Offset uint64 // Aligned to MinStorageBufAlign (<= MaxStorageBufferRange per window)
	Range  uint64
}

type tensorShard struct {
	WinIdx   int
	ByteOff  uint32 // Byte offset relative to weightWins[WinIdx].Offset
	RowStart uint32 // First global row index
	Rows     uint32 // Number of rows in this shard
	RowBytes uint32
}

type gpuTensor struct {
	WinIdx      int    // Index into Engine.weightWins
	ByteOff     uint32 // Byte offset relative to weightWins[WinIdx].Offset
	RowBytes    uint32
	ExpertBytes uint32 // Stride per expert for 3D stacked / contiguous MoE weights
	N           int
	K           int
	Type        gguf.GGMLType
	Present     bool
}

type gpuPipeline struct {
	kernel   *vk.ComputeKernel
	ds       vk.DescriptorSet   // Window 0 descriptor set (used by act-only kernels)
	dsByWin  []vk.DescriptorSet // Per-window descriptor sets (pre-warmed at load time -> 0 runtime allocs!)
	bindings uint32
	cfg      spirv.WaveConfig
	useDP4A  bool
	bm       int          // Tile height (BM) for Tiled / 2D GPU GEMM pipelines
	tileN    uint32       // Tile width (BN) for 2D GPU GEMM pipelines
	is2D     bool         // True when pipeline uses 2D GEMM push-constant layout
	small2D  *gpuPipeline // Optional tileM=8 partner pipeline for fast small-batch (B<=8) speculative verify!
}

type layerStep struct {
	layerIdx int
	kvIdx    int
}

type kvPipeSet struct {
	ropeKV         *gpuPipeline
	flashAttn      *gpuPipeline
	flashAttnQuant *gpuPipeline
	flashAttnSplit *gpuPipeline
}

type gpuLayer struct {
	winIdx        int // Dominant weight window index for this layer
	isConv        bool
	convLayerIdx  int
	kvLayerIdx    int
	kvDType       kvcache.DType
	kvPipes       *kvPipeSet
	useSWARoPE    bool
	attnNorm      gpuTensor
	ffnNorm       gpuTensor
	qNorm         gpuTensor
	kNorm         gpuTensor
	postAttnNorm  gpuTensor
	postFFNNorm   gpuTensor
	slidingWindow uint32

	// Tri-Hybrid ShortConv tensors (Liquid AI LFM2 / LFM3)
	convIn  gpuTensor
	convW   gpuTensor
	convOut gpuTensor

	q, k, v             gpuTensor
	qBias, kBias, vBias gpuTensor
	attnGate            gpuTensor
	attnO               gpuTensor

	// Dense FFN tensors
	ffnGate, ffnUp, ffnDown gpuTensor

	// Sparse MoE tensors (Mixtral, Qwen2/3-MoE, DeepSeek-MoE, OLMoE)
	isMoE          bool
	moeRouter      gpuTensor
	moeGate, moeUp gpuTensor // Base of stacked 3D / contiguous experts (stride = ExpertBytes)
	moeDown        gpuTensor
	hasSharedExp   bool
	shGate, shUp   gpuTensor
	shDown         gpuTensor
	shGateInp      gpuTensor // Optional Qwen2-MoE scalar gate

	// ShortConv decode & prefill pipelines
	convInPipe         *gpuPipeline
	convInNeedQ8       bool
	convOutPipe        *gpuPipeline
	convOutNeedQ8      bool
	convInTiledPipe    *gpuPipeline
	convInTiledNeedQ8  bool
	convOutTiledPipe   *gpuPipeline
	convOutTiledNeedQ8 bool

	// Decode pipelines
	useFusedQKV         bool
	qkvPipe             *gpuPipeline
	qPipe, kPipe, vPipe *gpuPipeline
	qkvNeedQ8           bool
	attnGatePipe        *gpuPipeline
	attnGateNeedQ8      bool

	attnOPipe   *gpuPipeline
	attnONeedQ8 bool

	useFusedSwiGLU   bool
	swigluQuantOut   bool
	swigluPipe       *gpuPipeline
	gatePipe, upPipe *gpuPipeline
	ffnNeedQ8        bool

	ffnDownPipe   *gpuPipeline
	ffnDownNeedQ8 bool

	// MoE decode pipelines
	moeRouterPipe   *gpuPipeline
	moeRouterNeedQ8 bool
	moeGateUpPipe   *gpuPipeline
	moeNeedQ8       bool
	moeDownPipe     *gpuPipeline
	moeDownNeedQ8   bool
	shGateUpPipe    *gpuPipeline
	shNeedQ8        bool
	shDownPipe      *gpuPipeline
	shDownNeedQ8    bool

	// Tiled GPU GEMM Prefill pipelines
	qTiledPipe, kTiledPipe, vTiledPipe *gpuPipeline
	attnGateTiledPipe                  *gpuPipeline
	qkvTiledNeedQ8                     bool
	attnOTiledPipe                     *gpuPipeline
	attnOTiledNeedQ8                   bool
	ffnGateUpTiledPipe                 *gpuPipeline
	ffnGate2DPipe, ffnUp2DPipe         *gpuPipeline
	ffnTiledNeedQ8                     bool
	ffnDownTiledPipe                   *gpuPipeline
	ffnDownTiledNeedQ8                 bool
	moeRouterTiledPipe                 *gpuPipeline
	moeRouterTiledNeedQ8               bool
}

type pipeCacheKey struct {
	op  uint8
	t0  gguf.GGMLType
	t1  gguf.GGMLType
	t2  gguf.GGMLType
	epi compose.EpilogueFlags
	act spirv.ActivationKind
	bm  uint8
	cfg spirv.WaveConfig
}

const (
	opMatVec         uint8 = 1
	opQKV            uint8 = 2
	opSwiGLU         uint8 = 3
	opSwiGLUQuant    uint8 = 4
	opMatMulTiled    uint8 = 5
	opGateUpActTiled uint8 = 6
	opMoEGateUpAct   uint8 = 7
	opMoEDownAccum   uint8 = 8
	opMatMul2D       uint8 = 9
	opMatMulCoalK8x4 uint8 = 10
)

// Engine is a 100% pure-Go, zero-allocation GPU-resident Transformer runtime driven by
// empirically co-designed SPIR-V 1.3/1.6 compute pipelines over Vulkan Compute.
type Engine struct {
	Ctx          *vk.Context
	GPUProfile   *gpuprobe.GPUProfile
	ModelProfile *gpuprobe.GPUModelProfile
	Patch        *patch.ModelPatch
	Sampler      *engine.Sampler
	CPU          ArenaRef
	Spec         gguf.ArchSpec

	// Model hyperparameters
	Arch         string
	Dim          int
	HiddenDim    int
	MaxHiddenDim int
	NLayers      int
	NHeads       int
	NKVHeads     int
	HeadDim      int
	RotDim       int
	KVDim        int
	KVRowWords   uint32
	VocabSize    int
	MaxSeqLen    int
	RMSNormEps   float32
	RopeFreqBase float32
	RopeNeoX     bool
	ActKind      spirv.ActivationKind
	KVDType      kvcache.DType
	SinkTokens   int

	// Unified GPU buffers (2 persistent arenas: multi-window weights + activations/KV)
	bufW                 *vk.BufferAlloc
	weightWins           []weightWindow // <= MaxStorageBufferRange aligned SSBO views over bufW!
	bufAct               *vk.BufferAlloc
	bufActRange          uint64
	kvLayers             int // Number of attention layers occupying KV cache (<= NLayers on hybrid LFM3!)
	convStateFloats      int // Total floats in recurrent ShortConv state buffer per sequence
	convBatchCap         int // Number of concurrent ShortConv sequence states allocated (1..16)
	logitsBatchCap       int // Number of concurrent vocab logit vectors allocated (1..8)
	actF32               []float32
	actU32               []uint32
	logits               []float32        // Single-token logits view (slot 0)
	logitsAll            []float32        // Multi-token logits slab [logitsBatchCap * VocabSize]
	decodeCmd            vk.CommandBuffer // Pre-recorded reusable decode command buffer (short/med context)
	decodeSplitCmd       vk.CommandBuffer // Pre-recorded reusable Split-K FlashDecoding CB (seqLen >= 512)
	decodeArgMaxCmd      vk.CommandBuffer // Pre-recorded 1-step decode + GPU Subgroup ArgMax (4-byte readback!)
	decodeArgMaxSplitCmd vk.CommandBuffer // Pre-recorded 1-step Split-K decode + GPU Subgroup ArgMax
	decodeBurstCmd       vk.CommandBuffer // Pre-recorded 8-step autonomous GPU decode burst!
	decodeBurstSplitCmd  vk.CommandBuffer // Pre-recorded 8-step autonomous Split-K GPU decode burst!
	draftBurstCmd        vk.CommandBuffer // Pre-recorded K-step autonomous GPU self-draft burst (LayerSkip or Shallow-Loop)!
	draftBurstK          int
	draftMode            string // "skip" or "loop"
	fullSchedule         []layerStep
	draftLoopSchedule    []layerStep
	draftSkipSchedule    []layerStep
	suffixSpec           *suffix.DualSpeculator // Zero-alloc Per-Request + Global SuffixDecoding trie!

	// Single-token decode offsets inside bufAct (float32 elements or uint32 words)
	dynOff          uint32 // [0]=token, [1]=pos, [2]=seqLen
	xOff            uint32
	xbOff           uint32
	xb2Off          uint32
	xb3Off          uint32 // PostNorm / MoE shared scratch
	qOff            uint32
	kOff            uint32
	vOff            uint32
	hbOff           uint32
	hb2Off          uint32
	bcxOff          uint32 // [3*Dim] ShortConv in_proj output
	convStateOff    uint32 // [NumConvLayers * (lCache-1) * Dim]
	attnGateOff     uint32 // [NHeads] LFM3 headwise gate logits
	splitScratchOff uint32 // O(1) Split-K FlashDecoding scratch [nHeads * SplitKNumSplits * (headDim+2)]
	logitsOff       uint32
	argmaxValOff    uint32 // [ArgMaxNumGroups] f32 Stage-1 partial max values
	argmaxIdxOff    uint32 // [ArgMaxNumGroups] u32 Stage-1 partial max indices
	gpuOutToksOff   uint32 // [MaxPrefillBatch] u32 GPU-resident ArgMax winning token IDs!
	xQ8WordOff      uint32
	hbQ8WordOff     uint32
	moeLogitsOff    uint32 // [MaxPrefillBatch * ExpertCount]
	moeIdxOff       uint32 // [MaxPrefillBatch * ExpertUsedCount]
	moeWeightOff    uint32 // [MaxPrefillBatch * ExpertUsedCount]
	ropeCosOff      uint32
	ropeSinOff      uint32
	ropeCosSWAOff   uint32
	ropeSinSWAOff   uint32
	kCacheOff       uint32
	vCacheOff       uint32

	// Pre-allocated Tiled GPU GEMM Prefill slab inside bufAct (MaxPrefillBatch = 64 tokens, 0 runtime allocs!)
	bTokIDsOff   uint32
	bXOff        uint32
	bXbOff       uint32
	bXb2Off      uint32
	bXb3Off      uint32
	bQOff        uint32
	bKOff        uint32
	bVOff        uint32
	bHbOff       uint32
	bBcxOff      uint32
	bAttnGateOff uint32
	bQ8Off       uint32
	bHbQ8Off     uint32
	bQ8Stride    uint32 // words per token for dim/qDim Q8_0 activations
	bHbQ8Strd    uint32 // words per token for hiddenDim Q8_0 activations

	// Weight metadata (supports row-sharded >128 MiB Embed & LMHead across SSBO windows!)
	embShards    []tensorShard
	embType      gguf.GGMLType
	outputNorm   gpuTensor
	lmHeadShards []tensorShard
	lmHeadType   gguf.GGMLType
	layers       []gpuLayer

	// Cached compiled GPU pipelines (compiled ONCE at load time; 0 runtime shader compiles!)
	allPipes                 []*gpuPipeline
	pipeCache                map[pipeCacheKey]*gpuPipeline
	embedPipe                *gpuPipeline
	embedBatchedPipe         *gpuPipeline
	rmsNormPipe              *gpuPipeline
	rmsNormQuantPipe         *gpuPipeline
	rmsNormQuantBatchedPipe  *gpuPipeline
	quantQ8Pipe              *gpuPipeline
	quantQ8BatchedPipe       *gpuPipeline
	postNormResPipe          *gpuPipeline
	softCapLogitsPipe        *gpuPipeline
	moeTopKRouterPipe        *gpuPipeline
	shExpGateAccumPipe       *gpuPipeline
	shortConvStepPipe        *gpuPipeline
	shortConvBatchedPipe     *gpuPipeline
	applyHeadGatePipe        *gpuPipeline
	ropeKVPipe               *gpuPipeline
	flashAttnPipe            *gpuPipeline
	flashAttnQuantPipe       *gpuPipeline
	flashAttnSplitPipe       *gpuPipeline
	flashAttnReducePipe      *gpuPipeline
	flashAttnReduceQuantPipe *gpuPipeline
	kvDefaultPipes           *kvPipeSet
	kvF16Pipes               *kvPipeSet
	skipMask                 []bool    // Pre-allocated layer-skip mask for LayerSkip self-speculation (0 runtime allocs!)
	convSnapBuf              []float32 // Pre-allocated ShortConv state snapshot for lossless rollback (0 runtime allocs!)
	mulPipe                  *gpuPipeline
	lmHeadPipe               *gpuPipeline
	lmHead2DPipe             *gpuPipeline
	argMaxStage1Pipe         *gpuPipeline
	argMaxStage2Pipe         *gpuPipeline
	lmNeedQ8                 bool
	quantBPG                 uint32

	// Zero-allocation KV cache state (prefix reuse + sliding-window attention sinks)
	kvTokens   []int
	kvSeqLen   int
	kvTotalPos int
	kvStats    kvcache.Stats

	// Pre-allocated push-constant staging arrays (guarantee 0 heap escapes on Forward/Prefill!)
	push3  [3]uint32
	push4  [4]uint32
	push5  [5]uint32
	push6  [6]uint32
	push7  [7]uint32
	push8  [8]uint32
	push10 [10]uint32
	push12 [12]uint32
	push14 [14]uint32
	push18 [18]uint32
	push20 [20]uint32
	tsBuf  [32]uint64

	// Constant bitfields
	epsBits          uint32
	scaleBits        uint32
	softCapBits      uint32
	finalSoftCapBits uint32
	embedScaleBits   uint32
	moeScaleBits     uint32
}

// ArenaRef holds the tiny CPU arena used only for Sampler scratch and KV token history.
type ArenaRef struct {
	Arena *arena.Arena
}

// Close releases all GPU pipelines, buffers, and the Vulkan compute context.
func (e *Engine) Close() {
	if e.Ctx == nil {
		return
	}
	for _, p := range e.allPipes {
		if p != nil && p.kernel != nil {
			e.Ctx.DestroyComputeKernel(p.kernel)
		}
	}
	e.allPipes = nil
	if e.bufAct != nil {
		e.Ctx.FreeBuffer(e.bufAct)
		e.bufAct = nil
	}
	if e.bufW != nil {
		e.Ctx.FreeBuffer(e.bufW)
		e.bufW = nil
	}
	e.Ctx.Close()
	e.Ctx = nil
}

// CompiledPipelineCount returns the number of distinct SPIR-V compute pipelines synthesized for this model.
func (e *Engine) CompiledPipelineCount() int {
	return len(e.allPipes)
}

// ResetKV resets logical KV cache & recurrent conv state without releasing GPU memory (0 allocs).
func (e *Engine) ResetKV() {
	e.kvSeqLen = 0
	e.kvTotalPos = 0
	e.kvStats.SeqLen = 0
	e.kvStats.BytesUsed = 0
	if e.convStateFloats > 0 {
		clear(e.actF32[e.convStateOff : e.convStateOff+uint32(e.convBatchCap*e.convStateFloats)])
	}
}

// KVStats returns current GPU KV cache usage, prefix reuse, and eviction statistics.
func (e *Engine) KVStats() kvcache.Stats {
	return e.kvStats
}

// GetSampler returns the GPU engine's zero-allocation token sampler.
func (e *Engine) GetSampler() *engine.Sampler { return e.Sampler }

// GetMaxSeqLen returns the GPU engine's maximum KV sequence capacity.
func (e *Engine) GetMaxSeqLen() int { return e.MaxSeqLen }
