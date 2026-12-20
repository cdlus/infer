package engine

import (
	"fmt"
	"math"
	"unsafe"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/suffix"
)

// Options configures optional CPU engine features (KV precision, attention sinks, RNG seed).
type Options struct {
	Seed        uint64
	KVDType     kvcache.DType
	SinkTokens  int
	QuestBudget int // Optional Quest (ICML 2024) + TidalDecode (ICLR 2025) sparse KV budget in tokens (0 = exact full attention)
}

// Engine executes a compiled Co-Design ExecutionPlan with strictly 0 runtime heap allocations.
// Every activation tensor, quantized scratch buffer, RoPE lookup table, and KV cache slice
// is carved once from a single 64-byte-aligned Arena at NewEngine time.
type Engine struct {
	Plan    *planner.ExecutionPlan
	Pool    *pool.Pool
	Arena   *arena.Arena
	Sampler *Sampler
	KV      *kvcache.Cache

	// Pre-allocated activation buffers (inside Arena)
	x      []float32 // [Dim] residual stream
	xb     []float32 // [Dim] normalized activation
	xb2    []float32 // [qDim] attention output before W_o
	xb3    []float32 // [Dim] scratch for PostNorm / MoE expert output
	q      []float32 // [NHeads * HeadDim]
	k      []float32 // [NKVHeads * HeadDim] (temp when F16/Q8_0 KV cache)
	v      []float32 // [NKVHeads * HeadDim]
	att    []float32 // [NHeads * MaxSeqLen]
	hb     []float32 // [maxHidden] FFN hidden (post-SwiGLU/GeGLU)
	hb2    []float32 // [maxHidden] secondary FFN buffer (only used if SwiGLU unfused)
	logits []float32 // [VocabSize]

	// Pre-allocated Sparse MoE routing scratch (0 runtime allocs!)
	moeLogits []float32
	moeTopIdx []int
	moeTopW   []float32

	// Pre-allocated Tri-Hybrid ShortConv & HeadGate scratch (LFM2 / LFM3, 0 runtime allocs!)
	bcx       []float32 // [3 * Dim]
	convState []float32 // [NumConvLayers * (ShortConvLCache-1) * Dim]
	attnGate  []float32 // [NHeads]

	// Pre-allocated dynamic activation quantization scratch buffers (inside Arena)
	xQ8_0 []byte
	xQ8_K []byte

	// Precomputed RoPE tables [MaxSeqLen * (RotDim/2)] (0 trig calls at runtime!)
	ropeCos    []float32
	ropeSin    []float32
	ropeCosSWA []float32
	ropeSinSWA []float32

	// Contiguous KV cache geometry
	kvDim int

	// Runtime parameters for zero-alloc multi-head attention dispatch
	attnLayer   int
	attnKVLayer int
	attnPos     int
	attnScale   float32
	attnQ       []float32
	attnOut     []float32
	attnOutQ8_0 []byte // optional: quantize per-head attention output to Q8_0 in parallel inside attnHeadsWorker!

	// Pre-allocated B=4 Batched Prefill scratch buffers (carved from Arena, 0 runtime allocs!)
	bx      [4][]float32
	bxb     [4][]float32
	bxb2    [4][]float32
	bxb3    [4][]float32
	bq      [4][]float32
	bk      [4][]float32
	bv      [4][]float32
	bhb          [4][]float32
	bhb2         [4][]float32
	bbcx         [4][]float32
	battnGate    [4][]float32
	bxQ8_0       [4][]byte
	bxQ8_K       [4][]byte
	bxSMMLA      []byte
	b4Task       batch4Task
	b4SingleTile [pool.WorkerScratchSize]float32

	// Pre-allocated B<=128 Tiled Multi-Token SMMLA Prefill scratch (carved from Arena, 0 runtime allocs!)
	pbMax       int
	pbDimStride int
	pbQStride   int
	pbKVStride  int
	pbHidStride int
	pbBCXStride int
	pbXB2Stride int
	pbPanelStep int
	pbX         []float32
	pbXB        []float32
	pbXB2       []float32
	pbBufA      []float32
	pbAttnGate      []float32
	pbSMMLA         []byte
	pbF32Quad       []float32
	pbBF16Quad      []byte
	hasF16Weights   bool
	hasBF16Weights  bool
	hasQuantWeights bool
	pbWPanels       []byte
	pbWorkerAtt     []float32
	pbTask          prefillTask
	pgTask          pagedBatchTask

	// Pre-allocated / lazily-initialized CPU SMMLA Speculative Decoding state (0 allocs on hot paths!)
	suffixSpec          *suffix.DualSpeculator
	specTask            specVerifyTask
	specLogits          [][]float32
	specLogitsFlat      []float32
	specRecycleEMA      float32
	specRecycleCooldown int
	specRecycleMisses   int

	// Pre-allocated TidalDecode per-head selected page cache (carved from Arena, 0 allocs!)
	tidalPages    []int32 // [NHeads * questMaxPages]
	tidalCount    []int   // [NHeads]
	tidalMaxPages int

	// Exact 4-Bit Coarse-to-Fine Residual Branch-and-Bound MIPS LM-Head (100% bit-exact, 0 allocs!)
	mipsLM *exactMIPSLMHead
}

// New creates a zero-allocation CPU inference Engine (defaults to F32 KV cache + 4 attention sinks).
func New(plan *planner.ExecutionPlan, p *pool.Pool, seed uint64) (*Engine, error) {
	return NewWithOptions(plan, p, Options{Seed: seed, KVDType: kvcache.DTypeF32, SinkTokens: 4})
}

// NewWithOptions creates a zero-allocation CPU inference Engine with configurable KV cache dtype & sinks.
func NewWithOptions(plan *planner.ExecutionPlan, p *pool.Pool, opts Options) (*Engine, error) {
	if plan == nil {
		return nil, fmt.Errorf("engine: nil execution plan")
	}
	dim := plan.Dim
	hidden := plan.HiddenDim
	if plan.Spec.ExpertHiddenDim > hidden {
		hidden = plan.Spec.ExpertHiddenDim
	}
	if plan.Spec.SharedExpertHiddenDim > hidden {
		hidden = plan.Spec.SharedExpertHiddenDim
	}
	qDim := plan.NHeads * plan.HeadDim
	kvDim := plan.NKVHeads * plan.HeadDim
	maxSeq := plan.MaxSeqLen
	rotHalf := plan.RotDim / 2
	maxK := dim
	if hidden > maxK {
		maxK = hidden
	}
	if qDim > maxK {
		maxK = qDim
	}
	nExp := plan.Spec.ExpertCount
	nTopK := plan.Spec.ExpertUsedCount
	kvLayers := plan.Spec.NumAttnLayers
	if kvLayers <= 0 {
		kvLayers = plan.NLayers
	}
	numConv := plan.Spec.NumConvLayers
	dConv := 0
	if numConv > 0 && plan.Spec.ShortConvLCache > 1 {
		dConv = plan.Spec.ShortConvLCache - 1
	}
	convStateFloats := numConv * dConv * dim
	bcxFloats := 0
	if numConv > 0 {
		bcxFloats = 3 * dim
	}
	gateFloats := 0
	if plan.Spec.HasAttnGate {
		gateFloats = plan.NHeads
	}
	swaRopeFloats := 0
	if plan.Spec.RopeFreqBaseSWA > 0 {
		swaRopeFloats = maxSeq * rotHalf * 2
	}

	kvCfg := kvcache.Config{
		NLayers:     kvLayers,
		MaxSeqLen:   maxSeq,
		NKVHeads:    plan.NKVHeads,
		HeadDim:     plan.HeadDim,
		DType:       opts.KVDType,
		SinkTokens:  opts.SinkTokens,
		QuestBudget: opts.QuestBudget,
	}

	// Calculate exact arena capacity needed (with generous 64B alignment headroom).
	maxWorkers := 1
	if p != nil && p.MaxWorkers() > 1 {
		maxWorkers = p.MaxWorkers()
	}
	pbMax := prefillBatchMax
	if maxSeq < pbMax {
		pbMax = (maxSeq / 4) * 4
	}
	if pbMax < 4 {
		pbMax = 4
	}
	pbDimStride := padStride(dim)
	pbQStride := padStride(qDim)
	pbKVStride := padStride(kvDim)
	pbHidStride := padStride(hidden)
	pbBCXStride := 0
	if bcxFloats > 0 {
		pbBCXStride = padStride(bcxFloats)
	}
	pbXB2Stride := pbQStride
	if pbDimStride > pbXB2Stride {
		pbXB2Stride = pbDimStride
	}
	pbBufAStride := pbHidStride
	if qkvS := pbQStride + 2*pbKVStride; qkvS > pbBufAStride {
		pbBufAStride = qkvS
	}
	if pbBCXStride > pbBufAStride {
		pbBufAStride = pbBCXStride
	}
	pbGateStride := 0
	if gateFloats > 0 {
		pbGateStride = plan.NHeads
	}
	q80Bytes := ((maxK + 31) / 32) * kernel.Q8_0BlockBytes
	q8kBytes := ((maxK + 255) / 256) * kernel.Q8_KBlockBytes
	smmlaBytes := ((maxK + 31) / 32) * kernel.SMMLA4BlockBytes
	pbPanelStep := ((maxK + 31) / 32) * kernel.PanelMaxBlockBytes
	pbSMMLABytes := (pbMax / 4) * smmlaBytes
	hasF16Weights, hasBF16Weights, hasQuantWeights := scanLayerWeightKinds(plan)
	pbF32QuadFloats := 0
	if hasF16Weights {
		pbF32QuadFloats = (pbMax / 4) * ((maxK + 31) / 32) * 128
	}
	pbBF16QuadBytes := 0
	if hasBF16Weights {
		pbBF16QuadBytes = (pbMax / 4) * ((maxK + 31) / 32) * kernel.BF16QuadBlockBytes
	}
	pbWPanelBytes := maxWorkers * prefillMaxPanels * pbPanelStep
	pbFloats := pbMax*(pbDimStride*2+pbXB2Stride+pbBufAStride+pbGateStride) + maxWorkers*4*maxSeq + pbF32QuadFloats
	batch4Floats := 4 * (dim*3 + qDim*2 + kvDim*2 + hidden*2 + bcxFloats + gateFloats)
	totalFloats := dim*4 + qDim + kvDim*2 + plan.NHeads*maxSeq + hidden*2 + plan.VocabSize +
		maxSeq*rotHalf*2 + swaRopeFloats + nExp + nTopK + bcxFloats + convStateFloats + gateFloats + batch4Floats + pbFloats
	samplerBytes := plan.VocabSize * int(unsafe.Sizeof(probIdx{}))
	tidalMaxPages := 0
	tidalBytes := 0
	if opts.QuestBudget > 0 {
		tidalMaxPages = (maxSeq + kvcache.QuestPageSize - 1) / kvcache.QuestPageSize
		tidalBytes = plan.NHeads*tidalMaxPages*4 + plan.NHeads*8 + 256
	}
	arenaBytes := totalFloats*4 + q80Bytes*5 + q8kBytes*5 + smmlaBytes + pbSMMLABytes + pbBF16QuadBytes + pbWPanelBytes + samplerBytes + tidalBytes + kvcache.RequiredBytes(kvCfg) + (256 << 10)

	a := arena.New(arenaBytes)

	attnScale := plan.Spec.AttnScale
	if attnScale == 0 {
		attnScale = float32(1.0 / math.Sqrt(float64(plan.HeadDim)))
	}

	var moeLogits, moeTopW []float32
	var moeTopIdx []int
	if nExp > 0 {
		moeLogits = a.AllocFloat32(nExp)
		moeTopW = a.AllocFloat32(nTopK)
		moeTopIdx = make([]int, nTopK)
	}
	var bcx, convState, attnGate, ropeCosSWA, ropeSinSWA []float32
	if bcxFloats > 0 {
		bcx = a.AllocFloat32(bcxFloats)
		convState = a.AllocFloat32(convStateFloats)
	}
	if gateFloats > 0 {
		attnGate = a.AllocFloat32(gateFloats)
	}
	if swaRopeFloats > 0 {
		ropeCosSWA = a.AllocFloat32(maxSeq * rotHalf)
		ropeSinSWA = a.AllocFloat32(maxSeq * rotHalf)
	}

	e := &Engine{
		Plan:       plan,
		Pool:       p,
		Arena:      a,
		Sampler:    NewSampler(a, plan.VocabSize, opts.Seed),
		KV:         kvcache.New(a, kvCfg),
		x:          a.AllocFloat32(dim),
		xb:         a.AllocFloat32(dim),
		xb2:        a.AllocFloat32(qDim),
		xb3:        a.AllocFloat32(dim),
		q:          a.AllocFloat32(qDim),
		k:          a.AllocFloat32(kvDim),
		v:          a.AllocFloat32(kvDim),
		att:        a.AllocFloat32(plan.NHeads * maxSeq),
		hb:         a.AllocFloat32(hidden),
		hb2:        a.AllocFloat32(hidden),
		logits:     a.AllocFloat32(plan.VocabSize),
		moeLogits:  moeLogits,
		moeTopIdx:  moeTopIdx,
		moeTopW:    moeTopW,
		bcx:        bcx,
		convState:  convState,
		attnGate:   attnGate,
		xQ8_0:      a.AllocBytes(q80Bytes, 64),
		xQ8_K:      a.AllocBytes(q8kBytes, 64),
		bxSMMLA:    a.AllocBytes(smmlaBytes, 64),
		ropeCos:    a.AllocFloat32(maxSeq * rotHalf),
		ropeSin:    a.AllocFloat32(maxSeq * rotHalf),
		ropeCosSWA:  ropeCosSWA,
		ropeSinSWA:  ropeSinSWA,
		kvDim:       kvDim,
		attnScale:   attnScale,
		pbMax:       pbMax,
		pbDimStride: pbDimStride,
		pbQStride:   pbQStride,
		pbKVStride:  pbKVStride,
		pbHidStride: pbHidStride,
		pbBCXStride: pbBCXStride,
		pbXB2Stride: pbXB2Stride,
		pbPanelStep: pbPanelStep,
		pbX:         a.AllocFloat32(pbMax * pbDimStride),
		pbXB:        a.AllocFloat32(pbMax * pbDimStride),
		pbXB2:       a.AllocFloat32(pbMax * pbXB2Stride),
		pbBufA:      a.AllocFloat32(pbMax * pbBufAStride),
		pbSMMLA:         a.AllocBytes(pbSMMLABytes, 64),
		hasF16Weights:   hasF16Weights,
		hasBF16Weights:  hasBF16Weights,
		hasQuantWeights: hasQuantWeights,
		pbWPanels:       a.AllocBytes(pbWPanelBytes, 64),
		pbWorkerAtt:     a.AllocFloat32(maxWorkers * 4 * maxSeq),
	}
	if pbF32QuadFloats > 0 {
		e.pbF32Quad = a.AllocFloat32(pbF32QuadFloats)
	}
	if pbBF16QuadBytes > 0 {
		e.pbBF16Quad = a.AllocBytes(pbBF16QuadBytes, 64)
	}
	if pbGateStride > 0 {
		e.pbAttnGate = a.AllocFloat32(pbMax * pbGateStride)
	}
	if tidalMaxPages > 0 {
		e.tidalMaxPages = tidalMaxPages
		e.tidalPages = arena.AllocSlice[int32](a, plan.NHeads*tidalMaxPages)
		e.tidalCount = arena.AllocSlice[int](a, plan.NHeads)
	}
	for b := 0; b < 4; b++ {
		e.bx[b] = a.AllocFloat32(dim)
		e.bxb[b] = a.AllocFloat32(dim)
		e.bxb2[b] = a.AllocFloat32(qDim)
		e.bxb3[b] = a.AllocFloat32(dim)
		e.bq[b] = a.AllocFloat32(qDim)
		e.bk[b] = a.AllocFloat32(kvDim)
		e.bv[b] = a.AllocFloat32(kvDim)
		e.bhb[b] = a.AllocFloat32(hidden)
		e.bhb2[b] = a.AllocFloat32(hidden)
		if bcxFloats > 0 {
			e.bbcx[b] = a.AllocFloat32(bcxFloats)
		}
		if gateFloats > 0 {
			e.battnGate[b] = a.AllocFloat32(gateFloats)
		}
		e.bxQ8_0[b] = a.AllocBytes(q80Bytes, 64)
		e.bxQ8_K[b] = a.AllocBytes(q8kBytes, 64)
	}

	// Wire exact StreamingLLM R(-drop) RoPE parameters into the KV cache for coherent rolling eviction.
	e.KV.SetRoPE(plan.RopeFreqBase, plan.RotDim, plan.RopeNeoX, plan.Spec.RopeFreqFactors)

	// Precompute RoPE cos/sin table once at init (with optional rope_freqs.weight partial-RoPE divisors!).
	base := float64(plan.RopeFreqBase)
	rotDimF := float64(plan.RotDim)
	factors := plan.Spec.RopeFreqFactors
	for pos := 0; pos < maxSeq; pos++ {
		off := pos * rotHalf
		for i := 0; i < rotHalf; i++ {
			freq := 1.0 / math.Pow(base, float64(2*i)/rotDimF)
			if i < len(factors) && factors[i] != 0 {
				freq /= float64(factors[i])
			}
			val := float64(pos) * freq
			e.ropeCos[off+i] = float32(math.Cos(val))
			e.ropeSin[off+i] = float32(math.Sin(val))
		}
	}
	if ropeCosSWA != nil {
		baseSWA := float64(plan.Spec.RopeFreqBaseSWA)
		for pos := 0; pos < maxSeq; pos++ {
			off := pos * rotHalf
			for i := 0; i < rotHalf; i++ {
				freq := 1.0 / math.Pow(baseSWA, float64(2*i)/rotDimF)
				val := float64(pos) * freq
				e.ropeCosSWA[off+i] = float32(math.Cos(val))
				e.ropeSinSWA[off+i] = float32(math.Sin(val))
			}
		}
	}

	e.mipsLM = newExactMIPSLMHead(plan, p)
	return e, nil
}

// ResetKV resets logical KV cache & recurrent conv state without releasing arena memory (0 allocs).
func (e *Engine) ResetKV() {
	e.KV.Reset()
	if len(e.convState) > 0 {
		clear(e.convState)
	}
}

// KVStats returns current KV cache statistics.
func (e *Engine) KVStats() kvcache.Stats {
	return e.KV.Stats()
}

// GetSampler returns the engine's zero-allocation token sampler.
func (e *Engine) GetSampler() *Sampler { return e.Sampler }

// GetMaxSeqLen returns the engine's maximum KV sequence capacity.
func (e *Engine) GetMaxSeqLen() int { return e.Plan.MaxSeqLen }

// PrefillWithPrefixCache reuses any matching KV-cache prefix from prior prompts and only evaluates
// the remaining suffix tokens. Strictly 0 heap allocations!
func (e *Engine) PrefillWithPrefixCache(promptTokens []int) (logits []float32, reused int, computed int) {
	if e.Plan.Spec.NumConvLayers > 0 {
		e.ResetKV()
		logits = e.Prefill(promptTokens, 0)
		return logits, 0, len(promptTokens)
	}
	reused = e.KV.MatchPrefix(promptTokens)
	suffix := promptTokens[reused:]
	computed = len(suffix)
	if computed > 0 {
		logits = e.Prefill(suffix, reused)
	} else {
		logits = e.logits
	}
	return logits, reused, computed
}

// Forward runs a full Transformer forward pass for `token` at sequence position `pos`
// and returns the output logits slice (backed by the Arena).
// Strictly 0 heap allocations!
func (e *Engine) Forward(token int, pos int) []float32 {
	e.forwardInternal(token, pos, true)
	return e.logits
}

// Prefill processes a slice of prompt tokens starting at `startPos`, skipping the expensive
// LM-head projection on all tokens except the last one. Uses 4-token ARMv8.6 I8MM (SMMLA)
// Batched GEMM whenever possible (4x less DRAM weight bandwidth!). Strictly 0 heap allocations!
func (e *Engine) Prefill(tokens []int, startPos int) []float32 {
	n := len(tokens)
	i := 0
	if e.canBatchPrefillLarge() {
		maxSeq := e.KV.Cfg.MaxSeqLen
		for i+4 <= n && startPos+i+4 <= maxSeq {
			rem := n - i
			if avail := maxSeq - (startPos + i); avail < rem {
				rem = avail
			}
			chunk := rem
			if chunk > e.pbMax {
				chunk = e.pbMax
			}
			chunk = (chunk / 4) * 4
			if chunk < 4 {
				break
			}
			computeLogits := (i + chunk == n)
			e.forwardBatchLarge(tokens[i:i+chunk], startPos+i, computeLogits)
			i += chunk
		}
	} else if e.canBatchPrefill4() {
		maxSeq := e.KV.Cfg.MaxSeqLen
		for i+4 <= n && startPos+i+4 <= maxSeq {
			computeLogits := (i + 4 == n)
			e.forwardBatch4(tokens[i:i+4], startPos+i, computeLogits)
			i += 4
		}
	}
	for ; i < n; i++ {
		computeLogits := (i == n-1)
		e.forwardInternal(tokens[i], startPos+i, computeLogits)
	}
	return e.logits
}

func (e *Engine) forwardInternal(token int, pos int, computeLogits bool) {
	plan := e.Plan
	if token < 0 || token >= plan.VocabSize {
		token = 0
	}
	if pos < 0 {
		pos = 0
	}
	slot := e.KV.PrepareSlot(token, pos)
	isF32KV := e.KV.Cfg.DType == kvcache.DTypeF32

	// 1. Token Embedding Lookup (zero-alloc dequant directly into residual stream e.x)
	emb := &plan.TokenEmbd
	rowOff := token * emb.RowBytes
	kernel.DequantizeRow(emb.Type, emb.Data[rowOff:rowOff+emb.RowBytes], e.x)
	if plan.Spec.EmbedScale != 0 && plan.Spec.EmbedScale != 1.0 {
		kernel.ScaleF32(e.x, e.x, plan.Spec.EmbedScale)
	}

	rotHalf := plan.RotDim / 2
	cosRowGlobal := e.ropeCos[slot*rotHalf : (slot+1)*rotHalf]
	sinRowGlobal := e.ropeSin[slot*rotHalf : (slot+1)*rotHalf]
	var cosRowSWA, sinRowSWA []float32
	if e.ropeCosSWA != nil {
		cosRowSWA = e.ropeCosSWA[slot*rotHalf : (slot+1)*rotHalf]
		sinRowSWA = e.ropeSinSWA[slot*rotHalf : (slot+1)*rotHalf]
	}
	lCache := plan.Spec.ShortConvLCache
	dConv := lCache - 1
	if len(e.tidalCount) > 0 {
		clear(e.tidalCount)
	}

	// 2. Transformer / Tri-Hybrid Layers (executing the Co-Design Compiled Plan)
	for l := 0; l < plan.NLayers; l++ {
		lp := &plan.Layers[l]

		// --- Mixer Sub-Block (ShortConv OR GQA Attention) ---
		if lp.IsConv {
			kernel.RMSNormF32(e.xb, e.x, lp.AttnNorm, plan.RMSNormEps)
			var q80, q8k []byte
			if lp.ShortConvInNeedQ8_0 {
				q80 = e.xQ8_0
				kernel.QuantizeQ8_0(e.xb, q80)
			}
			if lp.ShortConvInNeedQ8_K {
				q8k = e.xQ8_K
				kernel.QuantizeQ8_K(e.xb, q8k)
			}
			lp.ShortConvInOp.Execute(e.Pool, e.xb, selectQuant(lp.ShortConvInOp.Recipe.Kernel.InputMode, q80, q8k), e.bcx, nil)
			stBase := lp.ConvLayerIdx * dConv * plan.Dim
			stSlice := e.convState[stBase : stBase+dConv*plan.Dim]
			convOut := e.xb2[:plan.Dim]
			kernel.ShortConvStepF32(convOut, e.bcx, stSlice, lp.ShortConvW, plan.Dim, lCache)

			q80, q8k = nil, nil
			if lp.ShortConvOutNeedQ8_0 {
				q80 = e.xQ8_0
				kernel.QuantizeQ8_0(convOut, q80)
			}
			if lp.ShortConvOutNeedQ8_K {
				q8k = e.xQ8_K
				kernel.QuantizeQ8_K(convOut, q8k)
			}
			if lp.PostAttnNorm != nil {
				lp.ShortConvOutOp.Execute(e.Pool, convOut, selectQuant(lp.ShortConvOutOp.Recipe.Kernel.InputMode, q80, q8k), e.xb3, nil)
				kernel.RMSNormF32(e.xb3, e.xb3, lp.PostAttnNorm, plan.RMSNormEps)
				kernel.AddInPlaceF32(e.x, e.xb3)
			} else {
				lp.ShortConvOutOp.Execute(e.Pool, convOut, selectQuant(lp.ShortConvOutOp.Recipe.Kernel.InputMode, q80, q8k), e.x, e.x)
			}
		} else {
			// 2a. Pre-Attention RMSNorm + Quantize (fused single-pass NEON when only Q8_0 is consumed!)
			var q80 []byte
			var q8k []byte
			if lp.QKVNeedQ8_0 && !lp.QKVNeedQ8_K && !lp.QKVNeedF32 {
				q80 = e.xQ8_0
				kernel.RMSNormQuantQ8_0(q80, e.xb, e.x, lp.AttnNorm, plan.RMSNormEps)
			} else {
				kernel.RMSNormF32(e.xb, e.x, lp.AttnNorm, plan.RMSNormEps)
				if lp.QKVNeedQ8_0 {
					q80 = e.xQ8_0
					kernel.QuantizeQ8_0(e.xb, q80)
				}
				if lp.QKVNeedQ8_K {
					q8k = e.xQ8_K
					kernel.QuantizeQ8_K(e.xb, q8k)
				}
			}

			kvL := lp.KVLayerIdx
			// Write K and V directly into F32 KV cache slot (zero copy!) or temp buffers for F16/Q8_0 conversion.
			kDest := e.k
			vDest := e.v
			if isF32KV {
				kDest = e.KV.KeySliceF32(kvL, slot)
				vDest = e.KV.ValSliceF32(kvL, slot)
			}

			// 2b. Q, K, V Projection (Horizontally Composed OR Individual) + Optional LFM3 AttnGate
			if lp.UseFusedQKV {
				lp.QKV.Execute(e.Pool, e.xb, q80, q8k, e.q, kDest, vDest)
			} else {
				lp.QOp.Execute(e.Pool, e.xb, selectQuant(lp.QOp.Recipe.Kernel.InputMode, q80, q8k), e.q, nil)
				lp.KOp.Execute(e.Pool, e.xb, selectQuant(lp.KOp.Recipe.Kernel.InputMode, q80, q8k), kDest, nil)
				lp.VOp.Execute(e.Pool, e.xb, selectQuant(lp.VOp.Recipe.Kernel.InputMode, q80, q8k), vDest, nil)
			}
			if lp.HasAttnGate {
				lp.AttnGateOp.Execute(e.Pool, e.xb, selectQuant(lp.AttnGateOp.Recipe.Kernel.InputMode, q80, q8k), e.attnGate, nil)
			}

			// 2c. Optional Per-Head QK-Norm (Qwen3 / Gemma 3 / LFM3) + In-place RoPE on Q and K + KV Store
			cosRow, sinRow := cosRowGlobal, sinRowGlobal
			if lp.UseSWARoPE && cosRowSWA != nil {
				cosRow, sinRow = cosRowSWA, sinRowSWA
			}
			if lp.QNorm != nil {
				kernel.RMSNormHeadsF32(e.q, plan.NHeads, plan.HeadDim, lp.QNorm, plan.RMSNormEps)
			}
			if lp.KNorm != nil {
				kernel.RMSNormHeadsF32(kDest, plan.NKVHeads, plan.HeadDim, lp.KNorm, plan.RMSNormEps)
			}
			kernel.RoPEF32(e.q, plan.NHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
			kernel.RoPEF32(kDest, plan.NKVHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
			if !isF32KV {
				e.KV.StoreKV(kvL, slot, kDest, vDest)
			} else if e.KV.QuestEnabled() {
				e.KV.UpdateQuestBounds(kvL, slot, kDest)
			}

			// 2d. Multi-Head Grouped-Query Attention (parallelized across heads + parallel Q8_0 quant in L1!)
			e.attnLayer = l
			e.attnKVLayer = kvL
			e.attnPos = slot
			e.attnQ = e.q
			e.attnOut = e.xb2
			parallelAttnQ8 := lp.AttnONeedQ8_0 && !lp.AttnONeedQ8_K && !lp.HasAttnGate && plan.HeadDim%32 == 0
			if parallelAttnQ8 {
				e.attnOutQ8_0 = e.xQ8_0
			} else {
				e.attnOutQ8_0 = nil
			}
			attnT := plan.AttnThreads
			if slot >= 32 && plan.LongAttnThreads > attnT {
				attnT = plan.LongAttnThreads
			}
			if attnT <= 1 || e.Pool == nil || slot < 4 {
				attnHeadsRange(e, 0, plan.NHeads)
			} else if slot >= 256 && plan.NHeads >= attnT {
				e.Pool.ParallelForDynamic(attnT, plan.NHeads, 1, attnHeadsDynamicWorker, unsafe.Pointer(e))
			} else {
				e.Pool.Run(attnT, attnHeadsWorker, unsafe.Pointer(e))
			}
			if lp.HasAttnGate {
				kernel.ApplyHeadGateF32(e.xb2, e.attnGate, plan.NHeads, plan.HeadDim)
			}

			// 2e. Attention Output Projection (+ optional Gemma 2/3 / LFM3 PostAttnNorm) + Residual Add
			q80, q8k = nil, nil
			if lp.AttnONeedQ8_0 {
				q80 = e.xQ8_0
				if !parallelAttnQ8 {
					kernel.QuantizeQ8_0(e.xb2, q80)
				}
			}
			if lp.AttnONeedQ8_K {
				q8k = e.xQ8_K
				kernel.QuantizeQ8_K(e.xb2, q8k)
			}
			if lp.PostAttnNorm != nil {
				lp.AttnOOp.Execute(e.Pool, e.xb2, selectQuant(lp.AttnOOp.Recipe.Kernel.InputMode, q80, q8k), e.xb3, nil)
				kernel.RMSNormF32(e.xb3, e.xb3, lp.PostAttnNorm, plan.RMSNormEps)
				kernel.AddInPlaceF32(e.x, e.xb3)
			} else {
				lp.AttnOOp.Execute(e.Pool, e.xb2, selectQuant(lp.AttnOOp.Recipe.Kernel.InputMode, q80, q8k), e.x, e.x)
			}
		}

		// --- FFN Sub-Block (Sparse MoE OR Dense SwiGLU/GeGLU) ---
		var q80, q8k []byte

		if lp.IsMoE {
			kernel.RMSNormF32(e.xb, e.x, lp.FFNNorm, plan.RMSNormEps)
			q80, q8k = nil, nil
			if lp.RouterNeedQ8_0 || lp.MoENeedQ8_0 || lp.SharedNeedQ8_0 {
				q80 = e.xQ8_0
				kernel.QuantizeQ8_0(e.xb, q80)
			}
			if lp.RouterNeedQ8_K || lp.MoENeedQ8_K || lp.SharedNeedQ8_K {
				q8k = e.xQ8_K
				kernel.QuantizeQ8_K(e.xb, q8k)
			}
			// Route token to Top-K active experts (0 allocs!)
			lp.RouterOp.Execute(e.Pool, e.xb, selectQuant(lp.RouterOp.Recipe.Kernel.InputMode, q80, q8k), e.moeLogits, nil)
			kernel.MoETopKRoute(e.moeLogits, plan.Spec.ExpertUsedCount, plan.Spec.MoENormWeights, plan.Spec.MoEWeightScale, e.moeTopIdx, e.moeTopW)

			// Evaluate Top-K routed experts
			for k := 0; k < plan.Spec.ExpertUsedCount; k++ {
				exp := &lp.Experts[e.moeTopIdx[k]]
				w := e.moeTopW[k]
				expH := e.hb[:exp.SwiGLU.Gate.Weight.Rows]
				exp.SwiGLU.Execute(e.Pool, e.xb, q80, q8k, expH)
				var dQ80, dQ8K []byte
				if lp.MoEDownNeedQ8_0 {
					dQ80 = e.xQ8_0
					kernel.QuantizeQ8_0(expH, dQ80)
				}
				if lp.MoEDownNeedQ8_K {
					dQ8K = e.xQ8_K
					kernel.QuantizeQ8_K(expH, dQ8K)
				}
				exp.DownOp.Execute(e.Pool, expH, selectQuant(exp.DownOp.Recipe.Kernel.InputMode, dQ80, dQ8K), e.xb3, nil)
				kernel.AxpyF32(e.x, e.xb3, w)
			}

			// Optional Shared Expert (Qwen2-MoE / DeepSeek-MoE)
			if lp.HasSharedExpert {
				// Re-quantize e.xb if expert down pass overwrote e.xQ8_*
				if lp.SharedNeedQ8_0 && lp.MoEDownNeedQ8_0 {
					q80 = e.xQ8_0
					kernel.QuantizeQ8_0(e.xb, q80)
				}
				if lp.SharedNeedQ8_K && lp.MoEDownNeedQ8_K {
					q8k = e.xQ8_K
					kernel.QuantizeQ8_K(e.xb, q8k)
				}
				shH := e.hb[:lp.SharedExpert.SwiGLU.Gate.Weight.Rows]
				lp.SharedExpert.SwiGLU.Execute(e.Pool, e.xb, q80, q8k, shH)
				var sQ80, sQ8K []byte
				if lp.SharedDownQ8_0 {
					sQ80 = e.xQ8_0
					kernel.QuantizeQ8_0(shH, sQ80)
				}
				if lp.SharedDownQ8_K {
					sQ8K = e.xQ8_K
					kernel.QuantizeQ8_K(shH, sQ8K)
				}
				lp.SharedExpert.DownOp.Execute(e.Pool, shH, selectQuant(lp.SharedExpert.DownOp.Recipe.Kernel.InputMode, sQ80, sQ8K), e.xb3, nil)
				shScale := float32(1.0)
				if lp.SharedGateWeight != nil {
					shScale = kernel.SigmoidF32(kernel.DotF32(lp.SharedGateWeight, e.xb))
				}
				kernel.AxpyF32(e.x, e.xb3, shScale)
			}
		} else {
			// 2f. Pre-FFN RMSNorm + Quantize (fused single-pass NEON when only Q8_0 is consumed!)
			q80, q8k = nil, nil
			if lp.FFNNeedQ8_0 && !lp.FFNNeedQ8_K && !lp.FFNNeedF32 {
				q80 = e.xQ8_0
				kernel.RMSNormQuantQ8_0(q80, e.xb, e.x, lp.FFNNorm, plan.RMSNormEps)
			} else {
				kernel.RMSNormF32(e.xb, e.x, lp.FFNNorm, plan.RMSNormEps)
				if lp.FFNNeedQ8_0 {
					q80 = e.xQ8_0
					kernel.QuantizeQ8_0(e.xb, q80)
				}
				if lp.FFNNeedQ8_K {
					q8k = e.xQ8_K
					kernel.QuantizeQ8_K(e.xb, q8k)
				}
			}

			// 2g. Gate + Up + SwiGLU/GeGLU (+ parallel in-L1 Q8_0 quant for FFNDown!)
			// Use a separate q8 buffer only if input q80 aliases e.xQ8_0: FusedSwiGLU reads xQ8_0
			// across all workers concurrently, so only overwrite e.xQ8_0 when FFN doesn't read it,
			// OR quantize into e.bxQ8_0[0] (pre-allocated in Arena!) and pass that to FFNDown!
			parallelSwiQ8 := lp.UseFusedSwiGLU && lp.FFNDownNeedQ8_0 && !lp.FFNDownNeedQ8_K && plan.HiddenDim%32 == 0
			if lp.UseFusedSwiGLU {
				if parallelSwiQ8 {
					lp.SwiGLU.ExecuteQuantQ8(e.Pool, e.xb, q80, q8k, e.hb, e.bxQ8_0[0])
				} else {
					lp.SwiGLU.Execute(e.Pool, e.xb, q80, q8k, e.hb)
				}
			} else {
				lp.GateOp.Execute(e.Pool, e.xb, selectQuant(lp.GateOp.Recipe.Kernel.InputMode, q80, q8k), e.hb, nil)
				lp.UpOp.Execute(e.Pool, e.xb, selectQuant(lp.UpOp.Recipe.Kernel.InputMode, q80, q8k), e.hb2, nil)
				if plan.Spec.UseGeGLU {
					kernel.GeLUGLUF32(e.hb, e.hb, e.hb2)
				} else {
					kernel.SwiGLUF32(e.hb, e.hb, e.hb2)
				}
			}

			// 2h. FFN Down Projection (+ optional Gemma 2/3 PostFFNNorm) + Residual Add
			q80, q8k = nil, nil
			if lp.FFNDownNeedQ8_0 {
				if parallelSwiQ8 {
					q80 = e.bxQ8_0[0]
				} else {
					q80 = e.xQ8_0
					kernel.QuantizeQ8_0(e.hb, q80)
				}
			}
			if lp.FFNDownNeedQ8_K {
				q8k = e.xQ8_K
				kernel.QuantizeQ8_K(e.hb, q8k)
			}
			if lp.PostFFNNorm != nil {
				lp.FFNDownOp.Execute(e.Pool, e.hb, selectQuant(lp.FFNDownOp.Recipe.Kernel.InputMode, q80, q8k), e.xb3, nil)
				kernel.RMSNormF32(e.xb3, e.xb3, lp.PostFFNNorm, plan.RMSNormEps)
				kernel.AddInPlaceF32(e.x, e.xb3)
			} else {
				lp.FFNDownOp.Execute(e.Pool, e.hb, selectQuant(lp.FFNDownOp.Recipe.Kernel.InputMode, q80, q8k), e.x, e.x)
			}
		}
	}

	if !computeLogits {
		return
	}

	// 3. Final RMSNorm + LM Head Logit Projection (+ optional Gemma 2 Final Logit Soft-Cap)
	var q80, q8k []byte
	if plan.LMNeedQ8_0 && !plan.LMNeedQ8_K && !plan.LMNeedF32 {
		q80 = e.xQ8_0
		kernel.RMSNormQuantQ8_0(q80, e.xb, e.x, plan.OutputNorm, plan.RMSNormEps)
	} else {
		kernel.RMSNormF32(e.xb, e.x, plan.OutputNorm, plan.RMSNormEps)
		if plan.LMNeedQ8_0 {
			q80 = e.xQ8_0
			kernel.QuantizeQ8_0(e.xb, q80)
		}
		if plan.LMNeedQ8_K {
			q8k = e.xQ8_K
			kernel.QuantizeQ8_K(e.xb, q8k)
		}
	}
	plan.LMHeadOp.Execute(e.Pool, e.xb, selectQuant(plan.LMHeadOp.Recipe.Kernel.InputMode, q80, q8k), e.logits, nil)
	if plan.Spec.FinalSoftCap > 0 {
		kernel.SoftCapF32(e.logits, plan.Spec.FinalSoftCap)
	}
}

func attnHeadsDynamicWorker(_ int, hStart, hEnd int, arg unsafe.Pointer) {
	attnHeadsRange((*Engine)(arg), hStart, hEnd)
}

func attnHeadsWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	nHeads := e.Plan.NHeads
	hStart := (workerID * nHeads) / numWorkers
	hEnd := ((workerID + 1) * nHeads) / numWorkers
	attnHeadsRange(e, hStart, hEnd)
}

func attnHeadsRange(e *Engine, hStart, hEnd int) {
	plan := e.Plan
	nHeads := plan.NHeads
	headDim := plan.HeadDim
	kvMul := nHeads / plan.NKVHeads
	seqLen := e.attnPos + 1
	layer := e.attnLayer
	kvLayer := e.attnKVLayer
	scale := e.attnScale
	kv := e.KV
	softCap := plan.Spec.AttnSoftCap
	tStart := 0
	if win := plan.Layers[layer].SlidingWindow; win > 0 && seqLen > win {
		tStart = seqLen - win
	}

	useQuest := tStart == 0 && kv.QuestActive(kvLayer, seqLen) && len(e.tidalPages) > 0
	isAnchor := useQuest && kv.IsQuestAnchor(kvLayer)
	maxPages := e.tidalMaxPages

	for h := hStart; h < hEnd; h++ {
		qHead := e.attnQ[h*headDim : (h+1)*headDim]
		attHead := e.att[h*plan.MaxSeqLen+tStart : h*plan.MaxSeqLen+seqLen]
		kvh := h / kvMul
		outHead := e.attnOut[h*headDim : (h+1)*headDim]

		if useQuest {
			pBuf := e.tidalPages[h*maxPages : (h+1)*maxPages]
			if isAnchor || e.tidalCount[h] == 0 {
				e.tidalCount[h] = kv.SelectQuestPages(kvLayer, kvh, seqLen, qHead, scale, attHead, pBuf)
			}
			sel := pBuf[:e.tidalCount[h]]
			totalToks := kv.ComputeScoresPages(kvLayer, kvh, sel, seqLen, qHead, scale, softCap, attHead)
			kernel.SoftmaxF32(attHead[:totalToks])
			kv.WeightedSumVPages(kvLayer, kvh, sel, seqLen, attHead[:totalToks], outHead)
		} else {
			// Compute attention scores Q * K^T * scale (+ optional Gemma 2 Soft-Cap) over F32, F16, Q8_0, or Turbo4 KV cache
			kv.ComputeScores(kvLayer, kvh, tStart, seqLen, qHead, scale, softCap, attHead)

			// Softmax over [tStart..seqLen-1]
			kernel.SoftmaxF32(attHead)

			// Weighted sum of V vectors directly into e.attnOut[h*headDim : (h+1)*headDim]
			clear(outHead)
			kv.WeightedSumV(kvLayer, kvh, tStart, seqLen, attHead, outHead)
		}
		if e.attnOutQ8_0 != nil {
			qOff := (h * headDim / 32) * kernel.Q8_0BlockBytes
			kernel.QuantizeQ8_0(outHead, e.attnOutQ8_0[qOff:qOff+(headDim/32)*kernel.Q8_0BlockBytes])
		}
	}
}

// ConvStateSlice returns the flat ShortConv recurrent state buffer (0 allocs, used for GPU <-> CPU handoff).
func (e *Engine) ConvStateSlice() []float32 { return e.convState }

// RollbackKV truncates the CPU KV cache back to `newLen` tokens in O(1) with 0 allocs.
func (e *Engine) RollbackKV(newLen int) { e.KV.Truncate(newLen) }

// ForwardGreedy runs a single CPU token forward pass and computes argmax directly inside
// parallel L1 LM-Head tiles (zero 608 KiB vocab logits DRAM write/scan, 0 allocs!).
// Uses exact 4-bit coarse-to-fine residual branch-and-bound MIPS when beneficial (100% bit-exact!).
func (e *Engine) ForwardGreedy(token, pos int) int {
	e.forwardInternal(token, pos, false)
	plan := e.Plan
	var q80, q8k []byte
	if e.mipsLM != nil {
		if e.mipsLM.sameQ8In {
			q80 = e.xQ8_0
			kernel.RMSNormQuantQ8_0(q80, e.xb, e.x, plan.OutputNorm, plan.RMSNormEps)
		} else {
			kernel.RMSNormF32(e.xb, e.x, plan.OutputNorm, plan.RMSNormEps)
			q80 = e.xQ8_0
			kernel.QuantizeQ8_0(e.xb, q80)
			if e.mipsLM.exactKD.InputMode == kernel.InputQ8_K {
				q8k = e.xQ8_K
				kernel.QuantizeQ8_K(e.xb, q8k)
			}
		}
		return e.mipsLM.ExecuteArgMax(e.Pool, plan.LMHeadOp.Recipe.NumThreads, e.xb, q80, q8k)
	}
	if plan.LMNeedQ8_0 && !plan.LMNeedQ8_K && !plan.LMNeedF32 {
		q80 = e.xQ8_0
		kernel.RMSNormQuantQ8_0(q80, e.xb, e.x, plan.OutputNorm, plan.RMSNormEps)
	} else {
		kernel.RMSNormF32(e.xb, e.x, plan.OutputNorm, plan.RMSNormEps)
		if plan.LMNeedQ8_0 {
			q80 = e.xQ8_0
			kernel.QuantizeQ8_0(e.xb, q80)
		}
		if plan.LMNeedQ8_K {
			q8k = e.xQ8_K
			kernel.QuantizeQ8_K(e.xb, q8k)
		}
	}
	return plan.LMHeadOp.ExecuteArgMax(e.Pool, e.xb, selectQuant(plan.LMHeadOp.Recipe.Kernel.InputMode, q80, q8k))
}

func selectQuant(mode kernel.InputQuantMode, q80, q8k []byte) []byte {
	switch mode {
	case kernel.InputQ8_0:
		return q80
	case kernel.InputQ8_K:
		return q8k
	default:
		return nil
	}
}
