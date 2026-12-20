package runtime

import (
	"fmt"
	goruntime "runtime"
	"unsafe"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/backend"
	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kvcache"
)

const (
	// MaxPrefillBatch is the pre-allocated chunk size for Tensor Core Prefill (0 runtime allocs).
	// 640 = 10x64 = 5x128 -> exact 320 CTAs = 4.00 waves on 40-SM T4 (0% tail-wave waste vs 20% at 512!).
	MaxPrefillBatch = 640
	// MaxSpecVerify is the maximum parallel token batch for zero-alloc batched speculative verification.
	MaxSpecVerify = 16
	// MaxBatchDecode is the maximum concurrent independent decode streams supported on GPU (0 allocs).
	MaxBatchDecode = 64
	// AttnSplitK is the number of KV splits for Split-K FlashDecoding (32 splits = 256 CTAs for GQA Turbo4 on 40 SMs!).
	AttnSplitK = 32
	// QuestPageSize is the page granularity in tokens for Quest (ICML 2024) sparse KV attention.
	QuestPageSize = 32
	// DecodeBurstSize is the number of autonomous greedy tokens executed per single CUDA Graph launch.
	DecodeBurstSize = 8
)

// Compile-time interface assertions.
var (
	_ backend.Backend            = (*Engine)(nil)
	_ backend.GreedyBackend      = (*Engine)(nil)
	_ backend.GreedyBurstBackend = (*Engine)(nil)
	_ backend.RollingKVBackend   = (*Engine)(nil)
)

// Options configures the native NVIDIA CUDA inference runtime.
type Options struct {
	DeviceIndex   int           // CUDA GPU ordinal (default 0)
	MaxSeqLen      int           // Maximum KV cache context length (0 = model default capped at 4096; up to 131072)
	KVDType        kvcache.DType // kvcache.DTypeF16 (default), kvcache.DTypeQ8_0, or kvcache.DTypeTurbo4
	KVSparseBudget int           // Optional Quest (ICML 2024) page-sparse KV active token budget (e.g. 2048; 0 = exact full)
	Seed          uint64        // RNG seed for sampler
	DisableGraphs bool          // Disable CUDA Graph capture (for debugging/nsys per-kernel profiling)
	DisableMIPS   bool          // Disable Exact Q4_0_SOA MIPS LM-Head pruning (for A/B exact parity tests)
	ForceMIPS     bool          // Force Exact Q4_0_SOA MIPS LM-Head even when W4LM-ArgMax is faster (for parity tests)
	TEAL          float32       // Optional TEAL (ICLR 2025) training-free activation-sparsity RMS threshold (0 = exact dense; e.g. 0.45)
	TEALMode      string        // TEAL execution path: "auto" (default empirical GPU benchmark), "fused", or "mpk"
	RSparseRank   int           // Optional R-Sparse (ICLR 2025) low-rank SVD residual rank on top of TEAL (0 = off; e.g. 32)
}

// cudaDType identifies the VRAM weight representation for a tensor.
type cudaDType uint8

const (
	dtF32 cudaDType = iota
	dtF16
	dtBF16
	dtQ8_0SOA // Zero-pad 16B-aligned SOA Q8_0: [K*s8 qs | (K/32)*f16 d] per row
	dtQ4_0A   // 20B/blk aligned Q4_0: [f16 d, u16 pad, 16*u8]
	dtQ5_0A   // 24B/blk aligned Q5_0: [f16 d, u16 pad, u32 qh, 16*u8]
	dtQ4_K    // 144B/superblock native Q4_K
	dtQ6_KA  // 212B/superblock aligned Q6_K: [128B ql, 64B qh, 16*s8 sc, f16 d, u16 pad]
	dtIQ4NLA // 20B/blk aligned IQ4_NL: [f16 d, u16 pad, 16*u8]
	dtIQ4XS  // 136B/superblock native IQ4_XS
)

func (d cudaDType) isQuant() bool {
	return d >= dtQ8_0SOA
}

// usesFP16TC reports whether batched prefill (B > 1) uses the 128x64 FP16 Tensor Core GEMM
// reading FP32 activations directly (no Q8_1 quantization required during prefill).
func (d cudaDType) usesFP16TC() bool {
	return d == dtQ8_0SOA || d == dtQ4_K || d == dtQ6_KA
}

type vmmKVMapping struct {
	ptr    driver.DevicePtr
	size   uint64
	handle driver.MemAllocHandle
}

type cudaTensor struct {
	Ptr     driver.DevicePtr
	PtrI8   driver.DevicePtr // Optional offline per-row INT8 prefill cache (0 if not cached)
	ScaleI8 driver.DevicePtr // [Rows] f32 per-row INT8 scales
	PtrW4   driver.DevicePtr // Optional offline 4-bit group-128 W4A8 batched-decode cache (0 if not cached)
	ScaleW4 driver.DevicePtr // [Rows, Cols/128] f16 group-128 W4 scales
	PtrColQ driver.DevicePtr // Optional TEAL column-packed Q4_0 nibbles [Cols, Rows/2]
	PtrColD driver.DevicePtr // Optional TEAL column-packed Q4_0 f16 scales [Cols, Rows/32]
	PtrRSU  driver.DevicePtr // Optional R-Sparse rank-R left factor U_T [R, Rows] f16 (coalesced along Rows!)
	PtrRSV  driver.DevicePtr // Optional R-Sparse rank-R right factor V_T [R, Cols] f16 (coalesced along Cols!)
	Rows    int
	Cols    int
	DType   cudaDType
	Bytes   uint64
	Present bool
}

type cudaLayer struct {
	attnNorm     cudaTensor
	ffnNorm      cudaTensor
	qNorm        cudaTensor
	kNorm        cudaTensor
	postAttnNorm cudaTensor
	postFFNNorm  cudaTensor

	wq, wk, wv, wo cudaTensor
	bq, bk, bv, bo cudaTensor

	w1, w2, w3 cudaTensor // gate, down, up

	isSWA         bool
	slidingWindow uint32
	anyAttnQuant       bool
	anyAttnFloat       bool
	anyFFNQuant        bool
	anyFFNFloat        bool
	prefillAttnNeedsQ8 bool
	prefillFFNNeedsQ8  bool
	canFuseQKV         bool
	canFuseQK          bool
	canFuseGateUp      bool
}

type cudaKernels struct {
	rmsNormQuantQ8_1 driver.Function
	quantQ8_1        driver.Function

	matvecQ8_0SOA   driver.Function
	matvecQKVQ8_0   driver.Function
	matvecGateUpQ8  driver.Function
	matvecQ4_0A     driver.Function
	matvecQ5_0A     driver.Function
	matvecQ4_K      driver.Function
	matvecQKVQ4_K   driver.Function
	matvecGateUpQ4K driver.Function
	matvecQ6_KA     driver.Function
	matvecQ4_KB8    driver.Function
	matvecQ6_KAB8   driver.Function
	matvecQ8_0SOAB8 driver.Function
	matvecIQ4_NLA   driver.Function
	matvecIQ4_XS    driver.Function
	matvecF16       driver.Function
	matvecBF16      driver.Function
	matvecF32       driver.Function

	gemmQ8_0SOA    driver.Function
	gemmQ4_K       driver.Function
	gemmQ6_KA      driver.Function
	dequantQ8_0SOA driver.Function
	dequantQ4_K    driver.Function
	dequantQ6_KA   driver.Function
	castF32ToF16   driver.Function
	gemmF16TC      driver.Function
	gemmF16TC64    driver.Function
	gemmF16TC32x64 driver.Function
	gemmF16TC256   driver.Function

	quantF32ToI8      driver.Function
	quantF32ToI8B1    driver.Function
	rmsNormI8         driver.Function
	rmsNormI8B1       driver.Function
	splitKAddRMSNormI8 driver.Function
	swigluI8IO        driver.Function
	had32F16ToI8    driver.Function
	dequantQ8ToI8   driver.Function
	dequantQ4KToI8  driver.Function
	dequantQ6KAToI8 driver.Function
	gemmI8TC        driver.Function
	gemmI8TC32      driver.Function
	quantI8ToW4     driver.Function
	gemmW4A8TC      driver.Function
	gemmW4A8TC16    driver.Function
	gemmW4A8QKV16    driver.Function
	gemmW4A8GateUp16   driver.Function
	gemmW4A8TC64        driver.Function
	gemmW4A8TC64F16     driver.Function
	gemmW4A8TC128x64F16 driver.Function
	gemmW4A8FlashFFN64  driver.Function
	gemmW4A8TC128       driver.Function
	gemmW4A8TC128F16    driver.Function
	gemmW4A8QKV128      driver.Function
	gemmW4A8GateUp128   driver.Function
	gemmW4A8QKV64       driver.Function
	gemmW4A8GateUp64    driver.Function
	gemmW4A8Reg8        driver.Function
	gemmW4A8QKVReg8     driver.Function
	gemmW4A8GateUpReg8  driver.Function
	gemmW4A8DualGU8     driver.Function
	gemmW4A8Reg16       driver.Function
	gemmW4A8QKVReg16    driver.Function
	gemmW4A8GateUpReg16 driver.Function
	gemmW4A8DualGU16    driver.Function
	had32QuantF16ToI8   driver.Function
	had32QuantF16ToI8B1 driver.Function
	gemmW4A8Reg32       driver.Function
	gemmW4A8QKVReg32    driver.Function
	gemmW4A8GateUpReg32 driver.Function
	gemmW4A8DualGU32    driver.Function
	gemmW4A8DualGU64    driver.Function
	matvecW4A8DualGU    driver.Function
	matvecW4A8          driver.Function
	matvecW4A8QKV       driver.Function
	gemmW4A8Reg64       driver.Function
	gemmW4A8QKVReg64    driver.Function
	gemmW4A8GateUpReg64 driver.Function
	gemmW4A8TC64StreamK driver.Function

	packColQ4_0      driver.Function
	compactTEAL      driver.Function
	matvecTEALQ4_0   driver.Function
	matvecTEALGateUp driver.Function
	rsparseMMNN      driver.Function
	rsparseMMTN      driver.Function
	rsparseProjV     driver.Function
	rsparseAddU      driver.Function
	rmsNormCompactTEAL    driver.Function
	fusedQKRoPEKVAttn     driver.Function
	matvecTEALQKVSplit    driver.Function
	reduceSplitKQKV       driver.Function
	matvecTEALGateUpSplit driver.Function
	swigluSplitKReduce    driver.Function
	compactTEALParallel   driver.Function
	packColQ4_0Chunk      driver.Function
	lmHeadTEALArgMax      driver.Function
	megakernelQ8_0   driver.Function
	megakernelQ4_K   driver.Function
	megakernelW4G128 driver.Function
	megakernelTEAL   driver.Function
	quantF16ToMIPSQ4 driver.Function
	lmHeadMIPSPrep       driver.Function
	lmHeadMIPSScan       driver.Function
	lmHeadMIPSScanCoarse driver.Function
	lmHeadMIPSVerify     driver.Function
	lmHeadMIPSFinish     driver.Function
	lmHeadW4ArgMax       driver.Function

	embedF32     driver.Function
	embedF16     driver.Function
	embedBF16    driver.Function
	embedQ8_0SOA driver.Function
	embedQ4_0A   driver.Function
	embedQ5_0A   driver.Function
	embedQ4_K    driver.Function
	embedQ6_KA   driver.Function
	embedIQ4_NLA driver.Function
	embedIQ4_XS  driver.Function

	rmsNorm      driver.Function
	rmsNormF16   driver.Function
	rmsNormHeads driver.Function
	rope         driver.Function
	swiglu       driver.Function
	swigluF16    driver.Function
	swigluF16IO      driver.Function
	splitKAddF16ToF32 driver.Function
	geglu        driver.Function
	addInplace   driver.Function
	softcap      driver.Function
	argmax        driver.Function
	argmaxF16     driver.Function
	argmaxTop2    driver.Function
	argmaxTop2F16 driver.Function
	sampleTopKP   driver.Function
	ctrlAdvance  driver.Function

	kvStoreF16                      driver.Function
	kvCompactTreeF16                driver.Function
	kvCompactTreeFP8                driver.Function
	fusedQKNormRoPEKVF16       driver.Function
	fusedQKNormRoPEKVMultiSeq       driver.Function
	fusedQKNormRoPEKVMultiSeqTurbo4 driver.Function
	fusedQKNormRoPEKVFP8            driver.Function
	fusedQKNormRoPEKVMultiSeqFP8    driver.Function
	kvStoreQ8_0                     driver.Function
	kvStoreTurbo4                   driver.Function
	kvUpdateQuest                   driver.Function
	attnQuestScore                  driver.Function
	attnQuestTopK                   driver.Function
	attnDecodeF16SplitK             driver.Function
	attnDecodeF16GQASplitK          driver.Function
	attnDecodeF16GQATCSplitK        driver.Function
	attnDecodeMultiSeq              driver.Function
	attnDecodeMultiSeqW4            driver.Function
	attnDecodeMultiSeqF16TC         driver.Function
	attnRaggedPagedF16TC            driver.Function
	attnDecodeMultiSeqTurbo4        driver.Function
	attnDecodeMultiSeqFP8           driver.Function
	attnDecodeFP8SplitK             driver.Function
	attnDecodeFP8GQASplitK          driver.Function
	attnDecodeFP8GQATCSplitK        driver.Function
	attnSplitKReduce      driver.Function
	attnSplitKReduceI8    driver.Function
	attnDecodeQ8_0        driver.Function
	attnDecodeTurbo4Split driver.Function
	attnDecodeTurbo4GQATCSplitK driver.Function
	attnPrefillF16        driver.Function
	attnPrefillF16TC      driver.Function
	attnPrefillF16GQATC   driver.Function
	attnPrefillQ8         driver.Function
	attnPrefillTurbo4     driver.Function
	attnPrefillTurbo4GQATC driver.Function
	attnPrefillFP8        driver.Function
	attnPrefillFP8GQATC   driver.Function
}

// Engine is a zero-allocation NVIDIA CUDA Transformer inference runtime
// backed by direct libcuda/nvcuda Driver API, in-process PTX synthesis, and CUDA Graphs.
type Engine struct {
	Info          driver.DeviceInfo
	Spec          gguf.ArchSpec
	ctx           driver.Context
	stream        driver.Stream
	mod           driver.Module
	k             cudaKernels
	disableGraphs bool
	useGraphs     bool

	// Model geometry
	maxSeqLen int
	kvDType   kvcache.DType
	qDim      int
	kvDim     int
	q8RowB    int // bytes per K-dim Q8_1 vector (max(dim, qDim, hiddenDim))

	// Weights in VRAM
	tokEmb     cudaTensor
	outputNorm cudaTensor
	lmHead     cudaTensor
	layers     []cudaLayer
	allocs     []driver.DevicePtr // All VRAM allocations tracked for clean Close()
	totalVRAM  uint64

	// Precomputed RoPE cos/sin tables in VRAM
	dRopeCos    driver.DevicePtr
	dRopeSin    driver.DevicePtr
	dRopeCosSWA driver.DevicePtr
	dRopeSinSWA driver.DevicePtr

	// Pre-allocated activation & KV cache VRAM buffers (sized for MaxPrefillBatch)
	dX       driver.DevicePtr // [MaxPrefillBatch, dim] f32
	dXB      driver.DevicePtr // [MaxPrefillBatch, dim] f32
	dXB2     driver.DevicePtr // [MaxPrefillBatch, dim] f32
	dQ       driver.DevicePtr // [MaxPrefillBatch, qDim] f32
	dK       driver.DevicePtr // [MaxPrefillBatch, kvDim] f32
	dV       driver.DevicePtr // [MaxPrefillBatch, kvDim] f32
	dAttnOut  driver.DevicePtr // [MaxPrefillBatch, qDim] f32
	dAttnPart driver.DevicePtr // [nHeads * AttnSplitK * (headDim+2)] f32 partial Split-K states
	dHB      driver.DevicePtr // [MaxPrefillBatch, hiddenDim] f32
	dHB2     driver.DevicePtr // [MaxPrefillBatch, hiddenDim] f32
	dQ8           driver.DevicePtr // [MaxPrefillBatch, maxK/32 * 40] Q8_1 scratch
	dWFP16        driver.DevicePtr // [maxWFP16Elems] f16/i8 scratch for two-stage Tensor Core prefill
	dXFP16        driver.DevicePtr // [MaxPrefillBatch * maxK] f16/i8 activation scratch for prefill
	dWScale       driver.DevicePtr // [maxK] f32 per-row INT8 weight scales
	dXScale       driver.DevicePtr // [MaxPrefillBatch] f32 per-token INT8 activation scales
	maxWFP16Elems int
	useI8Prefill  bool
	useTEAL       bool
	tealTauW2     float32
	tealTauFFN    float32
	tealTauAttn   float32
	tealTauLM     float32
	dLMColQ       driver.DevicePtr // [K * (vPad/2)] u8 column-major Q4_0 LM-Head for TEAL-Sparse ArgMax
	dLMColD       driver.DevicePtr // [K * (vPad/32)] f16 column-major scales for TEAL-Sparse ArgMax
	lmVPad        int              // padded vocab size (multiple of 256) for TEAL-Sparse LM-Head
	dActiveIdx    driver.DevicePtr // [maxK] u32 active column indices for TEAL sparse decode
	dActiveVal    driver.DevicePtr // [maxK] f32 active column values for TEAL sparse decode
	dActiveCnt    driver.DevicePtr // [1] u32 active column count in VRAM (CUDA-Graph compatible!)
	dDropped      driver.DevicePtr // [maxK] f32 dropped activations for R-Sparse low-rank SVD residual
	dRSZ1         driver.DevicePtr // [64] f32 R-Sparse intermediate z = V^T * x_dropped
	dRSZ3         driver.DevicePtr // [64] f32 R-Sparse intermediate z3 for fused Gate+Up
	rsparseRank   int              // Active R-Sparse rank (0 = disabled; e.g. 32)
	dLayerDesc        driver.DevicePtr // [nLayers * 144] u64 layer pointer table for persistent megakernel
	dTEALLayerDesc    driver.DevicePtr // [nLayers * 304] u64 layer pointer table for persistent TEAL megakernel
	dTEALPart         driver.DevicePtr // [16 * max(totQKV, dim)] f32 atomic-free Split-K L2 buffer
	dTEALAux          driver.DevicePtr // [4] u32: [f32 dSS, u32 dCnt, pad, pad]
	dLayerRMS         driver.DevicePtr // [nLayers * 4] f32: per-layer [woPrevSS, woCurSS, w2PrevSS, w2CurSS] EMA
	zeroLayerRMS      []byte           // Pre-allocated zero buffer for 0-alloc ResetKV()
	dBar              driver.DevicePtr // [2] u32 sense-reversing grid barrier [arrive, gen]
	useMegakernel     bool
	useTEALMegakernel bool
	tealMPKReady      bool
	tealModeTag       string
	megakernelMode    uint8 // 1 = Q8_0_SOA, 2 = Q4_K/Q6_KA, 3 = W4G128
	tunePlan          CUDATunePlan
	dLMCoarse      driver.DevicePtr // [V * q4Stride] u8 Q4_0_SOA coarse proxy for Exact MIPS LM-Head
	dLMErrNorm     driver.DevicePtr // [V] f32 exact per-row Cauchy-Schwarz residual L2 norms
	dMipsState     driver.DevicePtr // [4] u32: [f32 xNorm, s32 bestOrdered, u32 ringPtr, pad]
	dMipsHot       driver.DevicePtr // [128] u32 GPU hot-token ring for instant lower-bound seeding
	useMIPSLM       bool
	disableMIPS     bool
	forceMIPS       bool
	mipsExactMode   uint32 // 0 = Q8_0_SOA, 1 = Q6_KA
	mipsCoarseBytes uint64
	mipsErrBytes    uint64
	cubinFromCache  bool
	draftVocabLimit int    // VocabTrim (arXiv 2025): optional draft-only LM-head vocab cap (0 = full vocab)
	dLogits       driver.DevicePtr // [MaxBatchDecode * vocabSize] f32
	dArgMax    driver.DevicePtr // [MaxBatchDecode] u32
	dBurstToks driver.DevicePtr // [DecodeBurstSize] u32 autonomous burst output tokens
	dCtrl      driver.DevicePtr // [6] u32: [tok, pos, seqLen, pad, skipMaskLo, skipMaskHi]
	dToks    driver.DevicePtr // [MaxPrefillBatch] u32 for batched prefill
	dPosArr       driver.DevicePtr // [MaxBatchDecode] u32 per-token positions for EQSPEC batched verify
	dSlotArr      driver.DevicePtr // [MaxBatchDecode] u32 per-token KV slots for SpecInfer/Sequoia tree verify
	dSeqLens      driver.DevicePtr // [MaxBatchDecode] u32 per-token causal seqLens for EQSPEC batched verify
	dTreeMask     driver.DevicePtr // [MaxBatchDecode] u32 per-node ancestor bitmask for tree attention
	dKCachePtrs   driver.DevicePtr // [nLayers] u64 device pointers for single-launch kv_compact_tree
	dVCachePtrs   driver.DevicePtr // [nLayers] u64
	dKScalePtrs   driver.DevicePtr // [nLayers] u64
	dVScalePtrs   driver.DevicePtr // [nLayers] u64
	dStreamKLocks driver.DevicePtr // [4096] u32 auto-resetting Marlin Stream-K L2 reduction locks
	dRaggedMeta   driver.DevicePtr // [MaxPrefillBatch*4] u32 ragged batch metadata (qIndptr, kvLens, seqSlots, tileMap)

	dKCache          []driver.DevicePtr // [nLayers] KV K cache
	dVCache          []driver.DevicePtr // [nLayers] KV V cache
	dKScale          []driver.DevicePtr // [nLayers] FP8 E4M3 per-token-head K scale views
	dVScale          []driver.DevicePtr // [nLayers] FP8 E4M3 per-token-head V scale views
	layerKVDType     []kvcache.DType    // [nLayers] per-layer KV dtype (Turbo4 keeps edge layers 0 & N-1 in exact F16!)
	kvVMM            bool               // True when KV cache uses CUDA VMM grow-on-demand zero-copy virtual memory
	kvVMMGran        uint64             // Physical VMM allocation granularity (typically 2 MiB)
	kvVMMReserved    []uint64           // [nLayers] reserved VA size per K and V tensor
	kvVMMCommitted   []uint64           // [nLayers] currently committed physical bytes per K and V tensor
	kvScaleVMMReserved  []uint64        // [nLayers] reserved VA size for VMM-backed FP8 K/V scales (> gran only)
	kvScaleVMMCommitted []uint64        // [nLayers] committed physical bytes for VMM-backed FP8 K/V scales
	kvVMMHandles     []vmmKVMapping     // All mapped physical VMM chunks for clean Close()
	kvCommittedSlots int                // Minimum committed token slots across all layers (O(1) hot-path check!)
	dQuestMin        []driver.DevicePtr // [nLayers] Quest per-32-token page minK [maxPages, kvDim] f16
	dQuestMax        []driver.DevicePtr // [nLayers] Quest per-32-token page maxK [maxPages, kvDim] f16
	dQuestScores     driver.DevicePtr   // [nKV * maxPages] f32 scratch page scores
	dQuestPages      driver.DevicePtr   // [nKV * budgetPages] u32 selected page indices
	dQuestActive     driver.DevicePtr   // [1] u32 active sparse token count (0 = exact full)
	questBudgetPages int
	questMaxPages    int

	// Pinned host buffers for zero-alloc async DMA
	hCtrl   driver.PinnedBuf // 24 bytes ([6]uint32)
	hArgMax    driver.PinnedBuf // MaxBatchDecode * 4 bytes
	hBurstToks driver.PinnedBuf // DecodeBurstSize * 4 bytes
	hToks      driver.PinnedBuf // MaxPrefillBatch * 4 bytes
	hPosArr     driver.PinnedBuf // MaxBatchDecode * 4 bytes
	hSlotArr    driver.PinnedBuf // MaxBatchDecode * 4 bytes
	hSeqLens    driver.PinnedBuf // MaxBatchDecode * 4 bytes
	hTreeMask   driver.PinnedBuf // MaxBatchDecode * 4 bytes
	hRaggedMeta driver.PinnedBuf // MaxPrefillBatch * 4 * 4 bytes
	hLogits driver.PinnedBuf // vocabSize * 4 bytes
	logits  []float32        // Direct view over hLogits.Float32s()

	// CUDA Graph executables (captured once on first decode step!)
	decodeGraph     driver.Graph
	decodeGraphExec driver.GraphExec
	greedyGraph     driver.Graph
	greedyGraphExec driver.GraphExec
	burstGraph      driver.Graph
	burstGraphExec  driver.GraphExec
	draftGraphs      [DecodeBurstSize + 1]driver.Graph
	draftGraphExecs  [DecodeBurstSize + 1]driver.GraphExec
	batchGraph        driver.Graph
	batchGraphExec    driver.GraphExec
	batchGraphB       int
	batchGraphSeqCap  int
	batchGraphWantF32 bool
	verifyGraphs         [2]driver.Graph
	verifyGraphExecs     [2]driver.GraphExec
	verifyGraphB         [2]int
	verifyGraphK         [2]int
	verifyGraphSeqCap    [2]int
	specVerifyGraphs     [MaxSpecVerify + 1]driver.Graph
	specVerifyGraphExecs [MaxSpecVerify + 1]driver.GraphExec
	treeVerifyGraphs     [MaxSpecVerify + 1]driver.Graph
	treeVerifyGraphExecs [MaxSpecVerify + 1]driver.GraphExec
	treeTop2Graphs       [MaxSpecVerify + 1]driver.Graph
	treeTop2GraphExecs   [MaxSpecVerify + 1]driver.GraphExec
	swiftDraftGraph      driver.Graph
	swiftDraftGraphExec  driver.GraphExec
	swiftDraftMask       uint64
	swiftDraftK          int

	// Pre-allocated zero-alloc, cgo-safe scalar kernel argument buffer
	kargs driver.KernelArgs

	// KV & Prefix cache tracking
	seqLen       int
	prefixTokens []int
	prefixHits   int
	prefixMisses int
	samplerArena *arena.Arena
	sampler      *engine.Sampler
}

// Summary returns a concise description of the CUDA engine configuration.
func (e *Engine) Summary() string {
	graphMode := "eager"
	if e.useGraphs {
		graphMode = "CUDA-Graphs"
	}
	tealTag := ""
	if e.useTEAL {
		modeStr := ""
		if e.tealModeTag != "" {
			modeStr = ", " + e.tealModeTag
		}
		if e.rsparseRank > 0 {
			tealTag = fmt.Sprintf(" | TEAL(tau=%.2f%s)+RSparse(r=%d)", e.tealTauW2, modeStr, e.rsparseRank)
		} else {
			tealTag = fmt.Sprintf(" | TEAL(tau=%.2f%s)", e.tealTauW2, modeStr)
		}
	} else if e.useB1W4A8Graph() {
		tealTag = " | B1-W4A8Graph"
	} else if e.useMegakernel {
		if e.megakernelMode == 3 {
			tealTag = " | Megakernel-W4G128"
		} else {
			tealTag = " | Megakernel-MPK"
		}
	}
	if !e.disableMIPS && e.tunePlan.UseFusedW4LMHead && e.lmHead.PtrW4 != 0 && e.Spec.Dim <= 4096 && e.Spec.Dim%128 == 0 && e.Spec.FinalSoftCap == 0 {
		tealTag += " | W4LM-ArgMax"
	} else if e.useMIPSLM {
		tealTag += " | MIPS-LM"
	}
	if e.draftVocabLimit > 0 && e.draftVocabLimit < e.Spec.VocabSize {
		tealTag += fmt.Sprintf(" | VocabTrim(%d)", e.draftVocabLimit)
	}
	if e.questBudgetPages > 0 {
		tealTag += fmt.Sprintf(" | Quest(%d)", e.questBudgetPages*QuestPageSize)
	}
	if e.tunePlan.Version > 0 {
		if e.tunePlan.FromCache {
			tealTag += fmt.Sprintf(" | AutoTune(cached,ctas=%d)", e.tunePlan.W4CTAsPerSM)
		} else if e.tunePlan.TuneTimeMs > 0 {
			tealTag += fmt.Sprintf(" | AutoTune(%.0fms,ctas=%d)", e.tunePlan.TuneTimeMs, e.tunePlan.W4CTAsPerSM)
		}
	}
	if e.cubinFromCache {
		tealTag += " | CUBIN-Cache"
	}
	kvTag := fmt.Sprintf("KV=%s maxSeq=%d", e.kvDType, e.maxSeqLen)
	if e.kvVMM {
		kvTag = fmt.Sprintf("KV=%s maxSeq=%d(VMM:%d)", e.kvDType, e.maxSeqLen, e.kvCommittedSlots)
	}
	return fmt.Sprintf("CUDA %s | VRAM used %.1f MiB | %s | %s%s",
		e.Info.Summary(), float64(e.totalVRAM)/(1024*1024), kvTag, graphMode, tealTag)
}

// SetDraftVocabTrim enables VocabTrim (arXiv 2025) draft-only LM-head vocabulary pruning
// (aligned down to a multiple of 64; 0 restores full vocab). Because the target verifier always
// scores the full vocabulary, speculative output remains 100% mathematically lossless while cutting
// draft LM-head DRAM traffic by up to 4.6x on large-vocab models (e.g., 151K -> 32K)!
func (e *Engine) SetDraftVocabTrim(limit int) {
	if limit <= 0 || limit >= e.Spec.VocabSize {
		limit = 0
	} else {
		limit = (limit / 64) * 64
		if limit < 1024 {
			limit = 1024
		}
		if limit >= e.Spec.VocabSize {
			limit = 0
		}
	}
	if e.draftVocabLimit == limit {
		return
	}
	e.draftVocabLimit = limit
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = driver.StreamSynchronize(e.stream)
	if e.greedyGraphExec != 0 {
		driver.GraphExecDestroy(e.greedyGraphExec)
		e.greedyGraphExec = 0
	}
	if e.greedyGraph != 0 {
		driver.GraphDestroy(e.greedyGraph)
		e.greedyGraph = 0
	}
	if e.burstGraphExec != 0 {
		driver.GraphExecDestroy(e.burstGraphExec)
		e.burstGraphExec = 0
	}
	if e.burstGraph != 0 {
		driver.GraphDestroy(e.burstGraph)
		e.burstGraph = 0
	}
	for i := range e.draftGraphExecs {
		if e.draftGraphExecs[i] != 0 {
			driver.GraphExecDestroy(e.draftGraphExecs[i])
			e.draftGraphExecs[i] = 0
		}
		if e.draftGraphs[i] != 0 {
			driver.GraphDestroy(e.draftGraphs[i])
			e.draftGraphs[i] = 0
		}
	}
	for i := range e.specVerifyGraphExecs {
		if e.specVerifyGraphExecs[i] != 0 {
			driver.GraphExecDestroy(e.specVerifyGraphExecs[i])
			e.specVerifyGraphExecs[i] = 0
		}
		if e.specVerifyGraphs[i] != 0 {
			driver.GraphDestroy(e.specVerifyGraphs[i])
			e.specVerifyGraphs[i] = 0
		}
	}
	for i := range e.treeVerifyGraphExecs {
		if e.treeVerifyGraphExecs[i] != 0 {
			driver.GraphExecDestroy(e.treeVerifyGraphExecs[i])
			e.treeVerifyGraphExecs[i] = 0
		}
		if e.treeVerifyGraphs[i] != 0 {
			driver.GraphDestroy(e.treeVerifyGraphs[i])
			e.treeVerifyGraphs[i] = 0
		}
	}
	for i := range e.treeTop2GraphExecs {
		if e.treeTop2GraphExecs[i] != 0 {
			driver.GraphExecDestroy(e.treeTop2GraphExecs[i])
			e.treeTop2GraphExecs[i] = 0
		}
		if e.treeTop2Graphs[i] != 0 {
			driver.GraphDestroy(e.treeTop2Graphs[i])
			e.treeTop2Graphs[i] = 0
		}
	}
	if e.swiftDraftGraphExec != 0 {
		driver.GraphExecDestroy(e.swiftDraftGraphExec)
		e.swiftDraftGraphExec = 0
	}
	if e.swiftDraftGraph != 0 {
		driver.GraphDestroy(e.swiftDraftGraph)
		e.swiftDraftGraph = 0
	}
	e.swiftDraftMask = 0
	e.swiftDraftK = 0
}

// Close frees all GPU VRAM, pinned host memory, CUDA Graphs, module, and stream.
func (e *Engine) Close() {
	if e == nil {
		return
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(e.ctx)
	_ = driver.StreamSynchronize(e.stream)

	if e.decodeGraphExec != 0 {
		driver.GraphExecDestroy(e.decodeGraphExec)
		e.decodeGraphExec = 0
	}
	if e.decodeGraph != 0 {
		driver.GraphDestroy(e.decodeGraph)
		e.decodeGraph = 0
	}
	if e.greedyGraphExec != 0 {
		driver.GraphExecDestroy(e.greedyGraphExec)
		e.greedyGraphExec = 0
	}
	if e.greedyGraph != 0 {
		driver.GraphDestroy(e.greedyGraph)
		e.greedyGraph = 0
	}
	if e.burstGraphExec != 0 {
		driver.GraphExecDestroy(e.burstGraphExec)
		e.burstGraphExec = 0
	}
	if e.burstGraph != 0 {
		driver.GraphDestroy(e.burstGraph)
		e.burstGraph = 0
	}
	for i := range e.draftGraphExecs {
		if e.draftGraphExecs[i] != 0 {
			driver.GraphExecDestroy(e.draftGraphExecs[i])
			e.draftGraphExecs[i] = 0
		}
		if e.draftGraphs[i] != 0 {
			driver.GraphDestroy(e.draftGraphs[i])
			e.draftGraphs[i] = 0
		}
	}
	if e.batchGraphExec != 0 {
		driver.GraphExecDestroy(e.batchGraphExec)
		e.batchGraphExec = 0
	}
	if e.batchGraph != 0 {
		driver.GraphDestroy(e.batchGraph)
		e.batchGraph = 0
	}
	for i := range e.verifyGraphs {
		if e.verifyGraphExecs[i] != 0 {
			driver.GraphExecDestroy(e.verifyGraphExecs[i])
			e.verifyGraphExecs[i] = 0
		}
		if e.verifyGraphs[i] != 0 {
			driver.GraphDestroy(e.verifyGraphs[i])
			e.verifyGraphs[i] = 0
		}
	}
	for i := range e.specVerifyGraphs {
		if e.specVerifyGraphExecs[i] != 0 {
			driver.GraphExecDestroy(e.specVerifyGraphExecs[i])
			e.specVerifyGraphExecs[i] = 0
		}
		if e.specVerifyGraphs[i] != 0 {
			driver.GraphDestroy(e.specVerifyGraphs[i])
			e.specVerifyGraphs[i] = 0
		}
	}
	for i := range e.treeVerifyGraphs {
		if e.treeVerifyGraphExecs[i] != 0 {
			driver.GraphExecDestroy(e.treeVerifyGraphExecs[i])
			e.treeVerifyGraphExecs[i] = 0
		}
		if e.treeVerifyGraphs[i] != 0 {
			driver.GraphDestroy(e.treeVerifyGraphs[i])
			e.treeVerifyGraphs[i] = 0
		}
	}
	for i := range e.treeTop2Graphs {
		if e.treeTop2GraphExecs[i] != 0 {
			driver.GraphExecDestroy(e.treeTop2GraphExecs[i])
			e.treeTop2GraphExecs[i] = 0
		}
		if e.treeTop2Graphs[i] != 0 {
			driver.GraphDestroy(e.treeTop2Graphs[i])
			e.treeTop2Graphs[i] = 0
		}
	}
	if e.swiftDraftGraphExec != 0 {
		driver.GraphExecDestroy(e.swiftDraftGraphExec)
		e.swiftDraftGraphExec = 0
	}
	if e.swiftDraftGraph != 0 {
		driver.GraphDestroy(e.swiftDraftGraph)
		e.swiftDraftGraph = 0
	}
	for _, m := range e.kvVMMHandles {
		driver.VMMUnmap(m.ptr, m.size)
		driver.VMMReleasePhysical(m.handle)
	}
	e.kvVMMHandles = nil
	if e.kvVMM {
		for l := range e.kvVMMReserved {
			if l < len(e.dKCache) && e.dKCache[l] != 0 {
				driver.VMMAddressFree(e.dKCache[l], e.kvVMMReserved[l])
			}
			if l < len(e.dVCache) && e.dVCache[l] != 0 {
				driver.VMMAddressFree(e.dVCache[l], e.kvVMMReserved[l])
			}
			if l < len(e.kvScaleVMMReserved) && e.kvScaleVMMReserved[l] > 0 {
				if l < len(e.dKScale) && e.dKScale[l] != 0 {
					driver.VMMAddressFree(e.dKScale[l], e.kvScaleVMMReserved[l])
				}
				if l < len(e.dVScale) && e.dVScale[l] != 0 {
					driver.VMMAddressFree(e.dVScale[l], e.kvScaleVMMReserved[l])
				}
			}
		}
		e.kvVMMReserved = nil
		e.kvVMMCommitted = nil
		e.kvScaleVMMReserved = nil
		e.kvScaleVMMCommitted = nil
		e.kvVMM = false
	}
	for _, p := range e.allocs {
		driver.MemFree(p)
	}
	e.allocs = nil
	driver.MemFreeHost(e.hCtrl)
	driver.MemFreeHost(e.hArgMax)
	driver.MemFreeHost(e.hBurstToks)
	driver.MemFreeHost(e.hToks)
	driver.MemFreeHost(e.hPosArr)
	driver.MemFreeHost(e.hSlotArr)
	driver.MemFreeHost(e.hSeqLens)
	driver.MemFreeHost(e.hTreeMask)
	driver.MemFreeHost(e.hRaggedMeta)
	driver.MemFreeHost(e.hLogits)
	driver.UnloadModule(e.mod)
	driver.StreamDestroy(e.stream)
	driver.ReleasePrimaryContext(e.Info.Handle)
}

// ResetKV clears the KV sequence position, prefix cache history, and TEAL layer RMS EMA (0 allocs).
func (e *Engine) ResetKV() {
	e.seqLen = 0
	e.prefixTokens = e.prefixTokens[:0]
	if e.dLayerRMS != 0 && len(e.zeroLayerRMS) > 0 {
		goruntime.LockOSThread()
		defer goruntime.UnlockOSThread()
		_ = driver.SetCurrentContext(e.ctx)
		_ = driver.MemcpyHtoD(e.dLayerRMS, unsafe.Pointer(&e.zeroLayerRMS[0]), uint64(len(e.zeroLayerRMS)))
	}
}

// KVStats reports current KV cache occupancy and prefix-reuse hit rate.
func (e *Engine) KVStats() kvcache.Stats {
	var bytesTotal, bytesUsed int
	for l := range e.layers {
		rb := e.kvDType.RowBytes(e.kvDim)
		if l < len(e.layerKVDType) {
			rb = e.layerKVDType[l].RowBytes(e.kvDim)
		}
		bytesTotal += e.maxSeqLen * rb * 2
		bytesUsed += e.seqLen * rb * 2
	}
	return kvcache.Stats{
		SeqLen:       e.seqLen,
		MaxSeqLen:    e.maxSeqLen,
		BytesUsed:    bytesUsed,
		BytesTotal:   bytesTotal,
		PrefixHits:   e.prefixHits,
		PrefixTokens: len(e.prefixTokens),
	}
}

// GetSampler returns the engine's zero-alloc sampler.
func (e *Engine) GetSampler() *engine.Sampler {
	return e.sampler
}

// GetMaxSeqLen returns the configured KV cache capacity.
func (e *Engine) GetMaxSeqLen() int {
	return e.maxSeqLen
}

// SupportsRollingKV reports true — CUDA KV store/attn kernels wrap slots modulo maxSeqLen automatically.
func (e *Engine) SupportsRollingKV() bool {
	return true
}

// IsTEAL reports whether TEAL column-sparse activation pruning is active on this engine.
func (e *Engine) IsTEAL() bool {
	return e.useTEAL
}

// MaxMultiSeqBatch reports the maximum concurrent independent decode streams supported on GPU.
func (e *Engine) MaxMultiSeqBatch() int {
	return MaxBatchDecode
}
