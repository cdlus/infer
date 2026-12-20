// Package runtime implements an end-to-end, zero-allocation GGUF LLM inference
// engine executing compiled multi-layer Transformer graphs natively on the
// Qualcomm Hexagon NPU via pure-Go QNN HTP (CGO_ENABLED=0).
package runtime

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/npu/npuprobe"
	"github.com/cdlus/infer/internal/npu/qnn"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/suffix"
)

// Options configures the Qualcomm Hexagon NPU LLM inference engine.
type Options struct {
	MaxSeqLen    int
	SinkTokens   int                  // Attention-sink tokens preserved on StreamingLLM rolling eviction (default 4; <0 disables)
	PrefillBatch int                  // Cold NPU prefill batch size (0 = auto 256, pastKV=0)
	PowerMode    qnn.PowerMode        // PowerBurst, PowerBalanced, or PowerSaver
	Precision    Precision            // PrecAuto (SmartHyb A16W8), PrecFP16, PrecW8, or PrecW4
	CacheDir     string               // Directory for compiled QNN HTP context binaries & NPU probe JSON
	Seed         uint64               // PRNG seed for sampler
	Threads      int                  // CPU threads for final LMHead projection (0 = auto)
	SharedPool   *pool.Pool           // Optional caller-owned CPU worker pool (prevents 2x thread contention in Hybrid mode!)
	QuickProbe   bool                 // Faster NPU hardware probe when uncached
	PrefillOnly  bool                 // Build/load only cold prefill graphs (used by Hybrid NPU-Prefill + CPU-Decode)
	NPUProfile   *npuprobe.NPUProfile // Optional pre-probed NPU hardware profile
}

// Engine executes full-model GGUF Transformer inference on the Qualcomm Hexagon NPU
// with strictly 0 Go heap allocations in the Forward, Prefill, Verify, and KVHandoff hot paths.
type Engine struct {
	Session    *qnn.Session
	NPUProfile *npuprobe.NPUProfile
	Spec       gguf.ArchSpec
	Sampler    *engine.Sampler

	MaxSeqLen    int
	SinkTokens   int // Attention-sink tokens preserved on StreamingLLM rolling eviction
	PrefillBatch int // Cold prefill batch size (pastKV == 0)
	WarmBatch    int // Lazy warm chunk prefill batch size (pastKV > 0)
	WarmPast     int
	DecodePast   int
	VerifyBatch  int // Multi-token speculative verify batch size (AR-8)
	PrefillPrec  Precision
	DecodePrec   Precision
	PrefillOnly  bool
	ZeroCopy     bool

	// Lazy warm/verify-shard build context
	gf       *gguf.File
	cal      *ModelCalib
	cacheDir string

	prefillShards []*compiledShard // Cold B=256 (pastKV=0) — 1-call max-speed prefill
	warmShards    []*compiledShard // Lazily loaded B=128 (pastKV=MaxSeqLen-128) for multi-chunk / multi-turn
	decodeShards  []*compiledShard // Decode B=1 (pastKV=MaxSeqLen, No-Concat Split-KV)
	verifyShards  []*compiledShard // Lazily loaded AR-8 verify (B=8, pastKV=MaxSeqLen, No-Concat Split-KV)

	// Zero-copy mmap'd embedding & LMHead tensors (CPU executes only 1-vector embed + final LMHead)
	embTI         *gguf.TensorInfo
	embRowBytes   int
	lmTI          *gguf.TensorInfo
	lmKernel      kernel.MicroKernelDescriptor
	lmPool        *pool.Pool
	ownsLMPool    bool
	lmThreads     int
	kvThreads     int
	lmTask        lmHeadTask
	lmBatchTask   lmHeadBatchArgmaxTask
	kvExpTask     kvExportTask
	kvStoreTask   kvStoreTask
	kvRestoreTask kvRestoreTask
	kvShiftTask   kvShiftTask

	// Preallocated 0-alloc host scratch & RoPE lookup tables
	xF32       []float32 // [Dim]
	xQuant     []byte    // Quantized activation scratch for LMHead
	logits     []float32 // [VocabSize]
	ropeFreq   []float64 // [HeadDim/2] per-channel RoPE angular frequencies for exact R(-drop) shift
	ropeCosF16 []byte    // [MaxSeqLen * (HeadDim/2) * 2]
	ropeSinF16 []byte    // [MaxSeqLen * (HeadDim/2) * 2]
	ropeCosU16 []byte    // [MaxSeqLen * (HeadDim/2) * 2] (QuantSymmetricU16(1.05))
	ropeSinU16 []byte    // [MaxSeqLen * (HeadDim/2) * 2]

	// Direct zero-intermediate-copy Hybrid KV export tracking (PrefillOnly cold prompts)
	directPrefillValid bool
	directPrefillN     int

	// Row-major KV mirror [layer][pos][kvHead][headDim] (FP16 or U16 depending on kvIsU16)
	kvIsU16        bool
	kvScaleK       []float32 // [NLayers] scale for U16 -> F32 when kvIsU16
	kvScaleV       []float32 // [NLayers]
	kvInvK         []float32 // [NLayers] 1/scale for F32 -> U16 import
	kvInvV         []float32 // [NLayers]
	kvRowK         [][]byte  // [NLayers][MaxSeqLen * kvDim * 2]
	kvRowV         [][]byte
	kvRowB         int // kvDim * 2
	kvTokens       []int
	kvSeqLen       int
	kvEvictedTotal int // Cumulative evicted tokens since ResetKV (maps logical pos -> physical slot)
	kvStats        kvcache.Stats
	kvF32Tmp       []float32 // [kvDim] scratch for KV conversion
	kvSlots        []kvConvSlot
	kvSlotClock    uint64

	// Preallocated zero-alloc SuffixDecoding speculator (Snowflake NeurIPS 2025/2026)
	suffixSpec *suffix.DualSpeculator

	// Load / cache diagnostics
	PrefillCompileMs float64
	DecodeCompileMs  float64
	VerifyCompileMs  float64
	PrefillCached    bool
	DecodeCached     bool
	TotalBinaryBytes int
}

const fp16NegInf uint16 = 0xE4E2 // -10000.0 in IEEE FP16 (exp(-10000)==0 without FP16 -Inf overflow)

// Load initializes the Qualcomm Hexagon NPU session, probes hardware shape (or loads
// cached profile), calibrates activations when needed, compiles/loads cached QNN HTP
// Transformer graphs with zero-copy rpcmem, and preallocates all buffers for 0-alloc execution.
func Load(gf *gguf.File, opts Options) (*Engine, error) {
	if !qnn.Available() {
		return nil, fmt.Errorf("npu/runtime: Qualcomm QNN HTP NPU is unavailable on this host")
	}
	spec, err := gguf.ParseArchSpec(gf)
	if err != nil {
		return nil, err
	}
	if spec.NumConvLayers > 0 {
		return nil, fmt.Errorf("npu/runtime: architecture %q with ShortConv layers is not yet supported on NPU", spec.Arch)
	}
	if spec.IsMoE() {
		return nil, fmt.Errorf("npu/runtime: sparse MoE architecture %q is not yet supported on NPU", spec.Arch)
	}
	if spec.RotDim != spec.HeadDim {
		return nil, fmt.Errorf("npu/runtime: partial RoPE (rotDim=%d != headDim=%d) is not yet supported on NPU", spec.RotDim, spec.HeadDim)
	}

	if opts.PowerMode == "" {
		opts.PowerMode = qnn.PowerBurst
	}
	if opts.Precision == "" {
		opts.Precision = PrecAuto
	}

	sess, err := qnn.Open(opts.PowerMode)
	if err != nil {
		return nil, err
	}

	// 1. Hardware Shape Probe (cached to disk when CacheDir is provided)
	npuProf := opts.NPUProfile
	if npuProf == nil && opts.CacheDir != "" {
		info := sess.PlatformInfo()
		profPath := filepath.Join(opts.CacheDir, fmt.Sprintf("npu_hw_v%d_%s.json", info.HexagonArch, opts.PowerMode))
		if cached, cerr := npuprobe.LoadJSON(profPath); cerr == nil && cached.Platform.BuildID == info.BuildID {
			npuProf = cached
		}
	}
	if npuProf == nil {
		npuProf, err = npuprobe.Probe(sess, npuprobe.Options{Quick: opts.QuickProbe})
		if err != nil {
			sess.Close()
			return nil, fmt.Errorf("npu/runtime: hardware probe: %w", err)
		}
		if opts.CacheDir != "" {
			_ = os.MkdirAll(opts.CacheDir, 0o755)
			info := sess.PlatformInfo()
			profPath := filepath.Join(opts.CacheDir, fmt.Sprintf("npu_hw_v%d_%s.json", info.HexagonArch, opts.PowerMode))
			_ = npuProf.SaveJSON(profPath)
		}
	}

	// 2. Resolve Prefill & Decode precisions (unified precision keeps KV mirror & handoff seamless)
	graphPrec := opts.Precision
	if graphPrec == PrecAuto {
		if npuProf.BestPrefillPrecision == "w8" || npuProf.PeakA16W8ConvTOPS > npuProf.PeakFP16TOPS || (npuProf.UseConv1x1ForQuant && npuProf.BestDecodePrecision == "w8") {
			graphPrec = PrecW8
		} else {
			graphPrec = PrecFP16
		}
	}
	kvIsU16 := (graphPrec == PrecW8 || graphPrec == PrecW4)

	// 3. Resolve NPU sequence capacity & cold prefill batch size
	kvDim := spec.NKVHeads * spec.HeadDim
	kvInputBPE := 2
	if kvIsU16 {
		kvInputBPE = 1 // SmartHyb uses INT8 (UFIXED_POINT_8) KV inputs -> 2x larger capacity & 2x faster KV reads!
	}
	kvBytesPerTok := spec.NLayers * kvDim * kvInputBPE * 2
	maxSeq := opts.MaxSeqLen
	if maxSeq <= 0 {
		maxSeq = 512
	}
	if spec.ContextLen > 0 && maxSeq > spec.ContextLen {
		maxSeq = spec.ContextLen
	}
	const maxKVIOBytes = 256 << 20
	if kvBytesPerTok > 0 {
		maxReasonable := maxKVIOBytes / kvBytesPerTok
		if maxReasonable < 512 {
			maxReasonable = 512
		}
		maxReasonable = (maxReasonable / 128) * 128
		if maxSeq > maxReasonable {
			maxSeq = maxReasonable
		}
	}
	if maxSeq < 128 {
		maxSeq = 128
	}
	sinkTokens := opts.SinkTokens
	if sinkTokens == 0 && maxSeq >= 16 {
		sinkTokens = 4
	}
	if sinkTokens < 0 {
		sinkTokens = 0
	}
	if sinkTokens >= maxSeq/4 {
		sinkTokens = maxSeq / 4
	}

	coldBatch := opts.PrefillBatch
	if coldBatch <= 0 {
		coldBatch = 256
	}
	if coldBatch > maxSeq {
		coldBatch = maxSeq
	}
	warmBatch := 128
	if warmBatch > maxSeq/2 {
		warmBatch = maxSeq / 2
	}
	// Cap warmBatch so attention scores [nHeads, warmBatch, maxSeq] (x3 for scores/masked/probs)
	// stay strictly inside on-chip VTCM (zero DDR spill!).
	vtcmBytes := int(npuProf.Platform.VTCMSizeMB) << 20
	if vtcmBytes <= 0 {
		vtcmBytes = 8 << 20
	}
	maxScoreBytes := vtcmBytes / 4 // 2 MiB per score tensor on 8 MiB VTCM
	if denom := spec.NHeads * maxSeq * 2; denom > 0 {
		for warmBatch > 16 && warmBatch*denom > maxScoreBytes {
			warmBatch /= 2
		}
	}
	if warmBatch < 16 {
		warmBatch = 16
	}
	warmPast := maxSeq - warmBatch
	decodePast := maxSeq

	// 4. Calibrate per-layer activation dynamic ranges when using SmartHyb quantized graphs
	var cal *ModelCalib
	if kvIsU16 {
		cal, err = loadOrCalibrateModel(gf, spec, opts.CacheDir)
		if err != nil {
			sess.Close()
			return nil, fmt.Errorf("npu/runtime: activation calibration: %w", err)
		}
	}

	// 5. Build or load Cold Prefill shard(s) (B=coldBatch, pastKV=0 — 1-call max-speed prefill!)
	pStep := shardLayersFor(spec, graphPrec)
	var prefillShards []*compiledShard
	var prefillMs float64
	prefillCached := true
	allZC := true
	totalBin := 0

	for sIdx, startL := 0, 0; startL < spec.NLayers; sIdx, startL = sIdx+1, startL+pStep {
		endL := startL + pStep
		if endL > spec.NLayers {
			endL = spec.NLayers
		}
		gName := fmt.Sprintf("prefill_cold_s%d", sIdx)
		sh, err := loadOrBuildShard(sess, gf, spec, cal, opts.CacheDir, gName, startL, endL, endL == spec.NLayers, coldBatch, 0, graphPrec)
		if err != nil {
			for _, prev := range prefillShards {
				prev.close()
			}
			sess.Close()
			return nil, fmt.Errorf("npu/runtime: build cold prefill shard %d [%d..%d): %w", sIdx, startL, endL, err)
		}
		initColdCausalMask(sh)
		prefillShards = append(prefillShards, sh)
		prefillMs += sh.compileMs
		if !sh.fromCache {
			prefillCached = false
		}
		if !sh.zeroCopy {
			allZC = false
		}
		totalBin += sh.binarySize
	}

	// 6. Build or load Decode shard(s) (unless PrefillOnly for Hybrid mode)
	var decodeShards []*compiledShard
	var decodeMs float64
	decodeCached := true
	if !opts.PrefillOnly {
		dStep := shardLayersFor(spec, graphPrec)
		for sIdx, startL := 0, 0; startL < spec.NLayers; sIdx, startL = sIdx+1, startL+dStep {
			endL := startL + dStep
			if endL > spec.NLayers {
				endL = spec.NLayers
			}
			gName := fmt.Sprintf("decode_s%d", sIdx)
			sh, err := loadOrBuildShard(sess, gf, spec, cal, opts.CacheDir, gName, startL, endL, endL == spec.NLayers, 1, decodePast, graphPrec)
			if err != nil {
				for _, prev := range prefillShards {
					prev.close()
				}
				for _, prev := range decodeShards {
					prev.close()
				}
				sess.Close()
				return nil, fmt.Errorf("npu/runtime: build decode shard %d [%d..%d): %w", sIdx, startL, endL, err)
			}
			decodeShards = append(decodeShards, sh)
			decodeMs += sh.compileMs
			if !sh.fromCache {
				decodeCached = false
			}
			if !sh.zeroCopy {
				allZC = false
			}
			totalBin += sh.binarySize
		}
	}

	// 7. Embedding & LMHead setup (zero-copy mmap'd GGUF weights + fastest CPU micro-kernel)
	embTI, ok := gf.Tensors["token_embd.weight"]
	if !ok {
		for _, s := range prefillShards {
			s.close()
		}
		for _, s := range decodeShards {
			s.close()
		}
		sess.Close()
		return nil, fmt.Errorf("npu/runtime: missing token_embd.weight")
	}
	lmTI := gf.Tensors["output.weight"]
	if lmTI == nil {
		lmTI = embTI
	}
	lmKern := kernel.DefaultKernelFor(lmTI.Type, spec.Dim)
	if lmKern.Fn == nil {
		for _, s := range prefillShards {
			s.close()
		}
		for _, s := range decodeShards {
			s.close()
		}
		sess.Close()
		return nil, fmt.Errorf("npu/runtime: no CPU LMHead micro-kernel for %s (K=%d)", lmTI.Type, spec.Dim)
	}
	// Choose NPU host-CPU thread counts carefully so spinning LMHead workers never
	// starve Qualcomm FastRPC or wake parked CPU clusters during QnnGraph_execute:
	//   - Small LMHead (<=64 MiB, e.g. SmolLM2): 4T fits inside 1 always-active Oryon cluster
	//     (0 parked-cluster wakeups, 0 FastRPC starvation, 0 allocs!).
	//   - Large LMHead (>64 MiB, e.g. Qwen3-0.6B 160 MiB): 6T maximizes LPDDR5X bandwidth.
	//   - One-shot parallel KV scatter/export uses up to 8T.
	lmWeightBytes := lmTI.Rows() * lmTI.Type.RowBytes(spec.Dim)
	lmThreads := opts.Threads
	kvThreads := opts.Threads
	if lmThreads <= 0 {
		avail := runtime.GOMAXPROCS(0)
		if opts.SharedPool != nil && opts.SharedPool.MaxWorkers() > 0 {
			avail = opts.SharedPool.MaxWorkers()
		}
		if lmWeightBytes > 64<<20 {
			lmThreads = 6
		} else {
			lmThreads = 4
		}
		if lmThreads > avail {
			lmThreads = avail
		}
		if lmThreads < 1 {
			lmThreads = 1
		}
		kvThreads = 8
		if kvThreads > avail {
			kvThreads = avail
		}
		if kvThreads < 1 {
			kvThreads = 1
		}
	}
	lmPool := opts.SharedPool
	ownsLMPool := false
	if lmPool == nil {
		poolCap := lmThreads
		if kvThreads > poolCap {
			poolCap = kvThreads
		}
		lmPool = pool.New(poolCap)
		// Keep active LMHead workers warm across NPU decode steps (3-18 ms) with 0 channel wakes
		// and 0 heap allocs, then park cleanly to 0% CPU when idle.
		lmPool.SetIdleTimeout(25 * time.Millisecond)
		ownsLMPool = true
	}
	if lmThreads > lmPool.MaxWorkers() {
		lmThreads = lmPool.MaxWorkers()
	}
	if kvThreads > lmPool.MaxWorkers() {
		kvThreads = lmPool.MaxWorkers()
	}

	var xQuant []byte
	switch lmKern.InputMode {
	case kernel.InputQ8_0:
		xQuant = make([]byte, (spec.Dim/kernel.Q8_0BlockElems)*kernel.Q8_0BlockBytes)
	case kernel.InputQ8_K:
		xQuant = make([]byte, (spec.Dim/kernel.Q8_KBlockElems)*kernel.Q8_KBlockBytes)
	}

	// 8. Precompute RoPE angular frequencies + FP16 & U16 cos/sin lookup tables (0 trig ops at runtime!)
	half := spec.HeadDim / 2
	ropeFreq := make([]float64, half)
	for i := 0; i < half; i++ {
		freq := 1.0 / math.Pow(float64(spec.RopeFreqBase), float64(2*i)/float64(spec.RotDim))
		if len(spec.RopeFreqFactors) > i && spec.RopeFreqFactors[i] != 0 {
			freq /= float64(spec.RopeFreqFactors[i])
		}
		ropeFreq[i] = freq
	}
	ropeCosF16 := make([]byte, maxSeq*half*2)
	ropeSinF16 := make([]byte, maxSeq*half*2)
	ropeCosU16 := make([]byte, maxSeq*half*2)
	ropeSinU16 := make([]byte, maxSeq*half*2)
	qpCos := qnn.QuantSymmetricU16(quantCosMaxAbs)
	invCos := 1.0 / float64(qpCos.Scale)
	for pos := 0; pos < maxSeq; pos++ {
		off := pos * half * 2
		for i := 0; i < half; i++ {
			ang := float64(pos) * ropeFreq[i]
			cf := float32(math.Cos(ang))
			sf := float32(math.Sin(ang))
			binary.LittleEndian.PutUint16(ropeCosF16[off+i*2:], kernel.F32ToF16(cf))
			binary.LittleEndian.PutUint16(ropeSinF16[off+i*2:], kernel.F32ToF16(sf))

			qc := int32(math.Round(float64(cf)*invCos)) - qpCos.Offset
			if qc < 0 {
				qc = 0
			} else if qc > 65535 {
				qc = 65535
			}
			qs := int32(math.Round(float64(sf)*invCos)) - qpCos.Offset
			if qs < 0 {
				qs = 0
			} else if qs > 65535 {
				qs = 65535
			}
			binary.LittleEndian.PutUint16(ropeCosU16[off+i*2:], uint16(qc))
			binary.LittleEndian.PutUint16(ropeSinU16[off+i*2:], uint16(qs))
		}
	}

	// 9. Preallocate row-major KV mirror buffers & record exact per-layer U16 scales from shard metadata
	kvRowB := kvDim * 2
	kvRowK := make([][]byte, spec.NLayers)
	kvRowV := make([][]byte, spec.NLayers)
	kvScaleK := make([]float32, spec.NLayers)
	kvScaleV := make([]float32, spec.NLayers)
	kvInvK := make([]float32, spec.NLayers)
	kvInvV := make([]float32, spec.NLayers)
	for l := 0; l < spec.NLayers; l++ {
		kvRowK[l] = make([]byte, maxSeq*kvRowB)
		kvRowV[l] = make([]byte, maxSeq*kvRowB)
	}
	if kvIsU16 {
		for _, sh := range prefillShards {
			nLocal := sh.meta.EndLayer - sh.meta.StartLayer
			for localL := 0; localL < nLocal; localL++ {
				l := sh.meta.StartLayer + localL
				sk := sh.meta.Outputs[1+2*localL].Scale
				sv := sh.meta.Outputs[2+2*localL].Scale
				if sk <= 0 {
					sk = 1e-6
				}
				if sv <= 0 {
					sv = 1e-6
				}
				kvScaleK[l] = sk
				kvScaleV[l] = sv
				kvInvK[l] = 1.0 / sk
				kvInvV[l] = 1.0 / sv
			}
		}
	}

	samplerArena := arena.New(spec.VocabSize*16 + 16384)
	e := &Engine{
		Session:          sess,
		NPUProfile:       npuProf,
		Spec:             spec,
		Sampler:          engine.NewSampler(samplerArena, spec.VocabSize, opts.Seed),
		MaxSeqLen:        maxSeq,
		SinkTokens:       sinkTokens,
		PrefillBatch:     coldBatch,
		WarmBatch:        warmBatch,
		WarmPast:         warmPast,
		DecodePast:       decodePast,
		VerifyBatch:      npuVerifyBatch,
		PrefillPrec:      graphPrec,
		DecodePrec:       graphPrec,
		PrefillOnly:      opts.PrefillOnly,
		ZeroCopy:         allZC,
		gf:               gf,
		cal:              cal,
		cacheDir:         opts.CacheDir,
		prefillShards:    prefillShards,
		decodeShards:     decodeShards,
		embTI:            embTI,
		embRowBytes:      embTI.Type.RowBytes(spec.Dim),
		lmTI:             lmTI,
		lmKernel:         lmKern,
		lmPool:           lmPool,
		ownsLMPool:       ownsLMPool,
		lmThreads:        lmThreads,
		kvThreads:        kvThreads,
		xF32:             make([]float32, spec.Dim),
		xQuant:           xQuant,
		logits:           make([]float32, spec.VocabSize),
		ropeFreq:         ropeFreq,
		ropeCosF16:       ropeCosF16,
		ropeSinF16:       ropeSinF16,
		ropeCosU16:       ropeCosU16,
		ropeSinU16:       ropeSinU16,
		kvIsU16:          kvIsU16,
		kvScaleK:         kvScaleK,
		kvScaleV:         kvScaleV,
		kvInvK:           kvInvK,
		kvInvV:           kvInvV,
		kvRowK:           kvRowK,
		kvRowV:           kvRowV,
		kvRowB:           kvRowB,
		kvTokens:         make([]int, maxSeq),
		kvF32Tmp:         make([]float32, kvDim),
		PrefillCompileMs: prefillMs,
		DecodeCompileMs:  decodeMs,
		PrefillCached:    prefillCached,
		DecodeCached:     decodeCached,
		TotalBinaryBytes: totalBin,
		kvStats: kvcache.Stats{
			MaxSeqLen:  maxSeq,
			BytesTotal: spec.NLayers * maxSeq * kvRowB * 2,
		},
	}
	e.lmTask = lmHeadTask{
		wData:     lmTI.Data,
		wRowBytes: lmTI.Type.RowBytes(spec.Dim),
		wRows:     lmTI.Rows(),
		dim:       spec.Dim,
		fn:        lmKern.Fn,
		nr:        lmKern.NR,
		xF32:      e.xF32,
		xQuant:    e.xQuant,
		out:       e.logits,
	}
	useSMMLA := kernel.CanSMMLA4Shape(lmTI.Type, spec.Dim) && lmKern.InputMode == kernel.InputQ8_0
	nBlks := spec.Dim / kernel.Q8_0BlockElems
	e.lmBatchTask = lmHeadBatchArgmaxTask{
		wData:     lmTI.Data,
		wType:     lmTI.Type,
		wRowBytes: lmTI.Type.RowBytes(spec.Dim),
		wRows:     lmTI.Rows(),
		dim:       spec.Dim,
		nBlocks:   nBlks,
		useSMMLA:  useSMMLA,
		fn:        lmKern.Fn,
		nr:        lmKern.NR,
	}
	for i := 0; i < npuVerifyBatch; i++ {
		e.lmBatchTask.xF32[i] = make([]float32, spec.Dim)
		if len(xQuant) > 0 {
			e.lmBatchTask.xQuant[i] = make([]byte, len(xQuant))
		}
	}
	if useSMMLA {
		packBytes := nBlks * kernel.SMMLA4BlockBytes
		e.lmBatchTask.xPacked0 = make([]byte, packBytes)
		e.lmBatchTask.xPacked1 = make([]byte, packBytes)
	}
	return e, nil
}

func shardLayersFor(spec gguf.ArchSpec, prec Precision) int {
	bpe := 2
	if prec == PrecW8 || prec == PrecW4 {
		bpe = 1
	}
	qDim := spec.NHeads * spec.HeadDim
	kvDim := spec.NKVHeads * spec.HeadDim
	layerParams := spec.Dim*qDim + 2*spec.Dim*kvDim + qDim*spec.Dim + 3*spec.Dim*spec.HiddenDim
	layerBytes := layerParams * bpe
	const maxShardBytes = 240 << 20
	if layerBytes <= 0 {
		return spec.NLayers
	}
	perShard := maxShardBytes / layerBytes
	if perShard < 1 {
		perShard = 1
	}
	if perShard > spec.NLayers {
		perShard = spec.NLayers
	}
	return perShard
}

// initColdCausalMask populates the constant lower-triangular causal mask [B, B] ONCE at load.
func initColdCausalMask(sh *compiledShard) {
	B := sh.meta.BatchSize
	maskBuf := sh.plan.InputBuf(3)
	var allow, block uint16
	if sh.meta.QuantizedBody {
		allow = 65535
		block = 0
	} else {
		allow = 0
		block = fp16NegInf
	}
	for q := 0; q < B; q++ {
		rowOff := q * B * 2
		for j := 0; j < B; j++ {
			if j <= q {
				binary.LittleEndian.PutUint16(maskBuf[rowOff+j*2:], allow)
			} else {
				binary.LittleEndian.PutUint16(maskBuf[rowOff+j*2:], block)
			}
		}
	}
}

// PrepareWarmPrefill pre-loads or compiles the warm multi-turn prefill shards (B=128)
// at startup (e.g. in -serve mode) so long or multi-turn prompts never suffer a lazy
// mid-chat compile or disk-load stall.
func (e *Engine) PrepareWarmPrefill() error {
	return e.ensureWarmPrefillShards()
}

// ensureWarmPrefillShards lazily builds/loads the warm chunk prefill graph (B=WarmBatch,
// pastKV=WarmPast) on first multi-turn or >PrefillBatch prompt, avoiding startup overhead
// when prompts fit inside the fast cold prefill window.
func (e *Engine) ensureWarmPrefillShards() error {
	e.flushDirectPrefillKV()
	if len(e.warmShards) > 0 {
		return nil
	}
	step := shardLayersFor(e.Spec, e.PrefillPrec)
	for sIdx, startL := 0, 0; startL < e.Spec.NLayers; sIdx, startL = sIdx+1, startL+step {
		endL := startL + step
		if endL > e.Spec.NLayers {
			endL = e.Spec.NLayers
		}
		gName := fmt.Sprintf("prefill_warm_s%d", sIdx)
		sh, err := loadOrBuildShard(e.Session, e.gf, e.Spec, e.cal, e.cacheDir, gName, startL, endL, endL == e.Spec.NLayers, e.WarmBatch, e.WarmPast, e.PrefillPrec)
		if err != nil {
			for _, prev := range e.warmShards {
				prev.close()
			}
			e.warmShards = nil
			return err
		}
		e.warmShards = append(e.warmShards, sh)
	}
	// Backfill any already-computed KV positions into the freshly loaded warm shards!
	if e.kvSeqLen > 0 {
		n := e.kvSeqLen
		if n > e.WarmPast {
			n = e.WarmPast
		}
		for l := 0; l < e.Spec.NLayers; l++ {
			e.scatterToShards(e.warmShards, e.WarmPast, l, 0, n, e.kvRowK[l][:n*e.kvRowB], e.kvRowV[l][:n*e.kvRowB])
		}
	}
	return nil
}

// ensureVerifyShards lazily builds/loads the AR-8 multi-token speculative verification
// graph (B=8, pastKV=DecodePast, No-Concat Split-KV) on first speculative decode request.
func (e *Engine) ensureVerifyShards() error {
	e.flushDirectPrefillKV()
	if len(e.verifyShards) > 0 {
		return nil
	}
	step := shardLayersFor(e.Spec, e.DecodePrec)
	var vMs float64
	for sIdx, startL := 0, 0; startL < e.Spec.NLayers; sIdx, startL = sIdx+1, startL+step {
		endL := startL + step
		if endL > e.Spec.NLayers {
			endL = e.Spec.NLayers
		}
		gName := fmt.Sprintf("verify_ar%d_s%d", e.VerifyBatch, sIdx)
		sh, err := loadOrBuildShard(e.Session, e.gf, e.Spec, e.cal, e.cacheDir, gName, startL, endL, endL == e.Spec.NLayers, e.VerifyBatch, e.DecodePast, e.DecodePrec)
		if err != nil {
			for _, prev := range e.verifyShards {
				prev.close()
			}
			e.verifyShards = nil
			return err
		}
		vMs += sh.compileMs
		e.verifyShards = append(e.verifyShards, sh)
	}
	e.VerifyCompileMs = vMs
	if e.kvSeqLen > 0 {
		n := e.kvSeqLen
		if n > e.DecodePast {
			n = e.DecodePast
		}
		for l := 0; l < e.Spec.NLayers; l++ {
			e.scatterToShards(e.verifyShards, e.DecodePast, l, 0, n, e.kvRowK[l][:n*e.kvRowB], e.kvRowV[l][:n*e.kvRowB])
		}
	}
	return nil
}

// Summary formats a concise load & graph summary for stderr reporting.
func (e *Engine) Summary() string {
	pSrc := "compiled"
	if e.PrefillCached {
		pSrc = "cached"
	}
	zcTag := "RAW"
	if e.ZeroCopy {
		zcTag = "ZC-RPCMem"
	}
	kvTag := "FP16-KV"
	if e.kvIsU16 {
		kvTag = "INT8-KV"
	}
	if e.PrefillOnly {
		return fmt.Sprintf("NPU Prefill-Only Ready: %d shard(s) [%s, B=%d cold, %s, %s %.0f ms] | bin=%.1f MiB | maxSeq=%d | power=%s",
			len(e.prefillShards), strings.ToUpper(string(e.PrefillPrec)), e.PrefillBatch, zcTag, pSrc, e.PrefillCompileMs,
			float64(e.TotalBinaryBytes)/(1<<20), e.MaxSeqLen, e.Session.PowerMode())
	}
	dSrc := "compiled"
	if e.DecodeCached {
		dSrc = "cached"
	}
	return fmt.Sprintf("NPU Runtime Ready: Prefill=%s(%d shard, B=%d cold, %s %.0f ms) | Decode=%s(%d shard, KV=%d Split-KV %s, sinks=%d rolling, %s %.0f ms) | %s | bin=%.1f MiB | power=%s",
		strings.ToUpper(string(e.PrefillPrec)), len(e.prefillShards), e.PrefillBatch, pSrc, e.PrefillCompileMs,
		strings.ToUpper(string(e.DecodePrec)), len(e.decodeShards), e.DecodePast, kvTag, e.SinkTokens, dSrc, e.DecodeCompileMs,
		zcTag, float64(e.TotalBinaryBytes)/(1<<20), e.Session.PowerMode())
}

// SetPowerMode switches Hexagon HTP power voting dynamically (burst / balanced / saver).
func (e *Engine) SetPowerMode(mode qnn.PowerMode) error {
	if e.Session == nil {
		return fmt.Errorf("npu/runtime: engine closed")
	}
	return e.Session.SetPowerMode(mode)
}

// GetSampler returns the engine's zero-alloc sampler.
func (e *Engine) GetSampler() *engine.Sampler { return e.Sampler }

// GetMaxSeqLen returns the engine's maximum KV sequence capacity.
func (e *Engine) GetMaxSeqLen() int { return e.MaxSeqLen }

// SupportsRollingKV reports whether this NPU engine performs automatic StreamingLLM
// rolling sink-window eviction past MaxSeqLen (unlimited conversation length at O(1) VTCM).
func (e *Engine) SupportsRollingKV() bool {
	return !e.PrefillOnly && len(e.decodeShards) > 0 && e.SinkTokens > 0
}

// KVStats returns current KV cache statistics.
func (e *Engine) KVStats() kvcache.Stats { return e.kvStats }

// Close frees all zero-copy memory handles, QNN graphs, contexts, power votes, Hexagon session, and CPU LMHead pool.
func (e *Engine) Close() {
	for _, s := range e.prefillShards {
		s.close()
	}
	e.prefillShards = nil
	for _, s := range e.warmShards {
		s.close()
	}
	e.warmShards = nil
	for _, s := range e.decodeShards {
		s.close()
	}
	e.decodeShards = nil
	for _, s := range e.verifyShards {
		s.close()
	}
	e.verifyShards = nil
	if e.Session != nil {
		e.Session.Close()
		e.Session = nil
	}
	if e.lmPool != nil && e.ownsLMPool {
		e.lmPool.Close()
	}
	e.lmPool = nil
}
