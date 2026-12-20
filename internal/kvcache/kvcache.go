package kvcache

import (
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/kernel"
)

// DType selects the storage precision of the KV cache.
type DType uint8

const (
	DTypeF32 DType = iota
	DTypeF16
	DTypeQ8_0   // 36-byte (9 uint32 word) aligned block per 32 elems: f32 scale + 32 int8s (1.125 B/elem, 72% smaller than F32!)
	DTypeTurbo4 // TurboQuant (ICLR 2026): 20-byte (5 u32 word) FWHT32 Hadamard-rotated 4-bit Lloyd-Max block (0.625 B/elem, 84% smaller than F32!)
	DTypeFP8    // Native OCP FP8 E4M3FN KV cache: 1 B/elem + per-token-head f32 scale (~1.03 B/elem, 2x smaller than F16, near-lossless!)
)

// Q8KVBlockWords is the uint32 word count per 32 elements in DTypeQ8_0 KV cache (1 f32 scale + 8 packed int8x4 words).
const Q8KVBlockWords = 9
const Q8KVBlockBytes = Q8KVBlockWords * 4

// Turbo4KVBlockWords is the uint32 word count per 32 elements in DTypeTurbo4 KV cache (1 f32 sigma + 4 packed 4-bit Lloyd-Max words).
const Turbo4KVBlockWords = kernel.Turbo4BlockWords
const Turbo4KVBlockBytes = kernel.Turbo4BlockBytes

func (d DType) String() string {
	switch d {
	case DTypeF32:
		return "f32"
	case DTypeF16:
		return "f16"
	case DTypeQ8_0:
		return "q8_0"
	case DTypeTurbo4:
		return "turbo4"
	case DTypeFP8:
		return "fp8"
	default:
		return "unknown"
	}
}

// ElemBytes returns nominal bytes/element for F32/F16 (use RowBytes for exact byte count including Q8_0/Turbo4!).
func (d DType) ElemBytes() int {
	switch d {
	case DTypeF16:
		return 2
	case DTypeQ8_0, DTypeTurbo4, DTypeFP8:
		return 1
	default:
		return 4
	}
}

// RowBytes returns the exact byte stride for one token's K (or V) vector of length kvDim.
func (d DType) RowBytes(kvDim int) int {
	switch d {
	case DTypeF16:
		return kvDim * 2
	case DTypeQ8_0:
		return ((kvDim + 31) / 32) * Q8KVBlockBytes
	case DTypeTurbo4:
		return ((kvDim + 31) / 32) * Turbo4KVBlockBytes
	case DTypeFP8:
		return kvDim
	default:
		return kvDim * 4
	}
}

// RowWords returns the exact uint32 word stride for one token's K (or V) vector of length kvDim.
func (d DType) RowWords(kvDim int) int {
	return d.RowBytes(kvDim) / 4
}

// Config specifies KV cache geometry, precision, and sliding-window eviction behavior.
type Config struct {
	NLayers     int
	MaxSeqLen   int
	NKVHeads    int
	HeadDim     int
	DType       DType
	SinkTokens  int // Number of initial attention-sink tokens kept on sliding-window wrap (default 4)
	QuestBudget int // Optional Quest (ICML 2024) + TidalDecode (ICLR 2025) active KV token budget (0 = full exact attention)
}

// Stats tracks KV cache usage and prefix-reuse hit rates with 0 allocations.
type Stats struct {
	SeqLen       int
	MaxSeqLen    int
	BytesUsed    int
	BytesTotal   int
	PrefixHits   int
	PrefixTokens int
	Evictions    int
}

// Cache manages a zero-allocation, arena-backed KV cache supporting:
//   - F32, F16 (50% memory), or Q8_0 (28% memory, aligned 9-word blocks) storage
//   - Prompt Prefix Reuse (O(L) token-ID prefix matching avoids re-computing shared system/chat prefixes)
//   - Sliding-Window Attention-Sink Eviction (keeps first SinkTokens + recent window past MaxSeqLen)
type Cache struct {
	Cfg          Config
	KVDim        int
	SeqLen       int
	TotalPos     int // Monotonic logical position (can exceed MaxSeqLen with sliding window)
	EvictedTotal int // Cumulative tokens evicted since Reset/Truncate(0)
	rowBytes     int

	// Optional RoPE metadata for exact StreamingLLM R(-drop) key re-rotation on eviction
	ropeFreq []float64
	rotDim   int
	ropeNeoX bool

	// Pre-allocated token history for prefix matching (0 runtime allocs)
	tokens []int

	// Backing buffers carved from Arena (only one pair allocated depending on DType)
	kF32 []float32
	vF32 []float32
	kF16 []uint16
	vF16 []uint16
	kQ8  []byte // [NLayers * MaxSeqLen * rowBytes]
	vQ8  []byte

	// TurboQuant-4 precision guards (0 runtime allocs):
	//   - Exact FP16 attention-sink slots [0..SinkTokens) across all layers (protects high-norm sinks)
	//   - Exact Q8_0 edge layers (Layer 0 & Layer NLayers-1, protects extreme outlier layers like Qwen3 L0 k_rot=493)
	kSinkF16 []uint16 // [NLayers * SinkTokens * KVDim]
	vSinkF16 []uint16
	kEdgeQ8  []byte // [edgeLayers * MaxSeqLen * q8RowBytes]
	vEdgeQ8  []byte
	q8RowB   int

	// Quest (ICML 2024) + TidalDecode (ICLR 2025) page-level [kMin, kMax] bounds (anchor layers only, 0 allocs!)
	questKMin       []float32 // [questNumAnchors * questMaxPages * KVDim]
	questKMax       []float32 // [questNumAnchors * questMaxPages * KVDim]
	questMaxPages   int
	questNumAnchors int
	questAnchorMap  [256]int16

	stats Stats
}

func turbo4SinkCount(cfg Config) int {
	s := cfg.SinkTokens
	if s < 0 {
		return 0
	}
	if s == 0 && cfg.MaxSeqLen >= 16 {
		s = 4
	}
	if s >= cfg.MaxSeqLen/2 {
		s = cfg.MaxSeqLen / 4
	}
	return s
}

func turbo4EdgeLayers(nLayers int) int {
	if nLayers >= 2 {
		return 2
	}
	if nLayers == 1 {
		return 1
	}
	return 0
}

func (c *Cache) turbo4EdgeSlot(layer int) int {
	if len(c.kEdgeQ8) == 0 {
		return -1
	}
	if layer == 0 {
		return 0
	}
	if c.Cfg.NLayers >= 2 && layer == c.Cfg.NLayers-1 {
		return 1
	}
	return -1
}

// RequiredBytes computes exact arena bytes needed for a KV cache with cfg.
func RequiredBytes(cfg Config) int {
	kvDim := cfg.NKVHeads * cfg.HeadDim
	rb := cfg.DType.RowBytes(kvDim)
	total := cfg.NLayers*cfg.MaxSeqLen*rb*2 + cfg.MaxSeqLen*8 + 4096
	if cfg.DType == DTypeTurbo4 {
		sinks := turbo4SinkCount(cfg)
		if sinks > 0 {
			total += cfg.NLayers*sinks*kvDim*2*2 + 256
		}
		if el := turbo4EdgeLayers(cfg.NLayers); el > 0 {
			q8rb := DTypeQ8_0.RowBytes(kvDim)
			total += el*cfg.MaxSeqLen*q8rb*2 + 256
		}
	}
	total += questRequiredBytes(cfg)
	return total
}

// New carves a zero-allocation KV Cache out of the given Arena.
func New(a *arena.Arena, cfg Config) *Cache {
	if cfg.SinkTokens < 0 {
		cfg.SinkTokens = 0
	}
	if cfg.SinkTokens == 0 && cfg.MaxSeqLen >= 16 {
		cfg.SinkTokens = 4 // StreamingLLM attention sinks
	}
	if cfg.SinkTokens >= cfg.MaxSeqLen/2 {
		cfg.SinkTokens = cfg.MaxSeqLen / 4
	}
	kvDim := cfg.NKVHeads * cfg.HeadDim
	elems := cfg.NLayers * cfg.MaxSeqLen * kvDim
	rb := cfg.DType.RowBytes(kvDim)

	c := &Cache{
		Cfg:      cfg,
		KVDim:    kvDim,
		rowBytes: rb,
		tokens:   arena.AllocSlice[int](a, cfg.MaxSeqLen),
	}
	extraBytes := 0
	switch cfg.DType {
	case DTypeF16:
		c.kF16 = a.AllocUint16(elems)
		c.vF16 = a.AllocUint16(elems)
	case DTypeQ8_0:
		total := cfg.NLayers * cfg.MaxSeqLen * rb
		c.kQ8 = a.AllocBytes(total, 64)
		c.vQ8 = a.AllocBytes(total, 64)
	case DTypeTurbo4:
		total := cfg.NLayers * cfg.MaxSeqLen * rb
		c.kQ8 = a.AllocBytes(total, 64)
		c.vQ8 = a.AllocBytes(total, 64)
		if cfg.SinkTokens > 0 {
			sinkElems := cfg.NLayers * cfg.SinkTokens * kvDim
			c.kSinkF16 = a.AllocUint16(sinkElems)
			c.vSinkF16 = a.AllocUint16(sinkElems)
			extraBytes += sinkElems * 4
		}
		if el := turbo4EdgeLayers(cfg.NLayers); el > 0 {
			c.q8RowB = DTypeQ8_0.RowBytes(kvDim)
			edgeBytes := el * cfg.MaxSeqLen * c.q8RowB
			c.kEdgeQ8 = a.AllocBytes(edgeBytes, 64)
			c.vEdgeQ8 = a.AllocBytes(edgeBytes, 64)
			extraBytes += edgeBytes * 2
		}
	default:
		c.kF32 = a.AllocFloat32(elems)
		c.vF32 = a.AllocFloat32(elems)
	}
	c.questAnchorMap, c.questNumAnchors = buildQuestAnchorMap(cfg.NLayers, cfg.QuestBudget > 0)
	if c.questNumAnchors > 0 {
		c.questMaxPages = (cfg.MaxSeqLen + QuestPageSize - 1) / QuestPageSize
		qElems := c.questNumAnchors * c.questMaxPages * kvDim
		c.questKMin = a.AllocFloat32(qElems)
		c.questKMax = a.AllocFloat32(qElems)
		extraBytes += qElems * 8
	}
	c.stats.MaxSeqLen = cfg.MaxSeqLen
	c.stats.BytesTotal = cfg.NLayers*cfg.MaxSeqLen*rb*2 + extraBytes
	return c
}

// SetRoPE configures the model's RoPE angular frequencies so StreamingLLM sliding-window
// eviction applies exact R(-drop) inverse rotation to shifted keys (zero RoPE discontinuity!).
func (c *Cache) SetRoPE(freqBase float32, rotDim int, neoX bool, factors []float32) {
	if rotDim <= 0 || rotDim > c.Cfg.HeadDim {
		rotDim = c.Cfg.HeadDim
	}
	half := rotDim / 2
	if half <= 0 || freqBase <= 0 {
		return
	}
	freqs := make([]float64, half)
	base := float64(freqBase)
	rotF := float64(rotDim)
	for i := 0; i < half; i++ {
		f := 1.0 / math.Pow(base, float64(2*i)/rotF)
		if i < len(factors) && factors[i] != 0 {
			f /= float64(factors[i])
		}
		freqs[i] = f
	}
	c.ropeFreq = freqs
	c.rotDim = rotDim
	c.ropeNeoX = neoX
}

// Reset clears logical sequence length without releasing backing memory (0 allocs).
func (c *Cache) Reset() {
	c.SeqLen = 0
	c.TotalPos = 0
	c.EvictedTotal = 0
	c.stats.SeqLen = 0
	c.stats.BytesUsed = 0
}

// Truncate rewinds the KV cache to keep only the first newLen cached tokens (0 allocs).
func (c *Cache) Truncate(newLen int) {
	if newLen <= 0 {
		newLen = 0
		c.EvictedTotal = 0
	}
	if newLen < c.SeqLen {
		c.SeqLen = newLen
		c.TotalPos = newLen
		c.stats.SeqLen = newLen
		c.stats.BytesUsed = c.Cfg.NLayers * newLen * c.rowBytes * 2
		// Keep partial tail page's Quest bounds exact after rollback/truncation (0 allocs).
		if c.QuestEnabled() && newLen > 0 && newLen%QuestPageSize != 0 {
			c.RebuildQuestPage(newLen/QuestPageSize, newLen)
		}
	}
}

// MatchPrefix compares promptTokens against the cached token sequence and returns
// the length of the longest common prefix that can be reused without re-computing prefill.
// Always leaves at least 1 token to evaluate so fresh output logits are produced.
// Performs 0 heap allocations.
func (c *Cache) MatchPrefix(promptTokens []int) int {
	maxMatch := c.SeqLen
	if len(promptTokens)-1 < maxMatch {
		maxMatch = len(promptTokens) - 1
	}
	if maxMatch <= 0 {
		return 0
	}
	matched := 0
	for matched < maxMatch && c.tokens[matched] == promptTokens[matched] {
		matched++
	}
	if matched > 0 {
		c.stats.PrefixHits++
		c.stats.PrefixTokens += matched
	}
	c.Truncate(matched)
	return matched
}

// PrepareSlot records token at cache slot pos and updates logical sequence tracking.
// Handles both physical slot positions (c.SeqLen) and monotonic logical positions (pos++ past MaxSeqLen).
// If slot reaches MaxSeqLen, performs StreamingLLM sliding-window eviction preserving SinkTokens.
// Returns the physical slot index where the new token's K/V should be stored.
func (c *Cache) PrepareSlot(token int, pos int) int {
	if pos < 0 {
		pos = 0
	}
	if c.EvictedTotal > 0 && (pos == c.SeqLen+c.EvictedTotal || pos >= c.Cfg.MaxSeqLen) {
		if pos >= c.EvictedTotal {
			pos -= c.EvictedTotal
		}
	}
	if pos >= c.Cfg.MaxSeqLen {
		c.evictWindow()
		pos = c.SeqLen
	}
	c.tokens[pos] = token
	if pos+1 > c.SeqLen {
		c.SeqLen = pos + 1
	}
	c.TotalPos++
	c.stats.SeqLen = c.SeqLen
	c.stats.BytesUsed = c.Cfg.NLayers * c.SeqLen * c.rowBytes * 2
	return pos
}

func (c *Cache) rotateKeyVecNeg(kVec []float32, cosD, sinNegD []float32) {
	kernel.RoPEF32(kVec, c.Cfg.NKVHeads, c.Cfg.HeadDim, len(cosD)*2, cosD, sinNegD, c.ropeNeoX)
}

func dequantQ8KVRow(src []byte, dst []float32) {
	nBlk := len(dst) / 32
	for b := 0; b < nBlk; b++ {
		blk := src[b*Q8KVBlockBytes : (b+1)*Q8KVBlockBytes]
		sc := math.Float32frombits(binary.LittleEndian.Uint32(blk[0:4]))
		d := dst[b*32 : (b+1)*32]
		for i := 0; i < 32; i++ {
			d[i] = float32(int8(blk[4+i])) * sc
		}
	}
}

// evictWindow shifts out the oldest ~25% of the non-sink window while keeping SinkTokens intact,
// and applies exact StreamingLLM R(-drop) inverse RoPE rotation to shifted keys when RoPE metadata is set.
func (c *Cache) evictWindow() {
	sink := c.Cfg.SinkTokens
	drop := (c.SeqLen - sink) / 4
	if drop < 1 {
		drop = 1
	}
	keep := c.SeqLen - sink - drop
	if keep < 0 {
		keep = 0
	}

	copy(c.tokens[sink:sink+keep], c.tokens[sink+drop:sink+drop+keep])

	var cosBuf [256]float32
	var sinBuf [256]float32
	doRoPE := len(c.ropeFreq) > 0 && keep > 0
	var cosD, sinD []float32
	if doRoPE {
		half := len(c.ropeFreq)
		cosD = cosBuf[:half]
		sinD = sinBuf[:half]
		dF := float64(drop)
		for j := 0; j < half; j++ {
			ang := dF * c.ropeFreq[j]
			cosD[j] = float32(math.Cos(ang))
			sinD[j] = float32(-math.Sin(ang)) // negative angle for R(-drop) via kernel.RoPEF32!
		}
	}
	var kTmpBuf [4096]float32

	switch c.Cfg.DType {
	case DTypeF16:
		layerStride := c.Cfg.MaxSeqLen * c.KVDim
		dstOff := sink * c.KVDim
		srcOff := (sink + drop) * c.KVDim
		count := keep * c.KVDim
		for l := 0; l < c.Cfg.NLayers; l++ {
			base := l * layerStride
			copy(c.kF16[base+dstOff:base+dstOff+count], c.kF16[base+srcOff:base+srcOff+count])
			copy(c.vF16[base+dstOff:base+dstOff+count], c.vF16[base+srcOff:base+srcOff+count])
			if doRoPE && c.KVDim <= len(kTmpBuf) {
				kTmp := kTmpBuf[:c.KVDim]
				for i := 0; i < keep; i++ {
					rowOff := base + (sink+i)*c.KVDim
					row := c.kF16[rowOff : rowOff+c.KVDim]
					for d := 0; d < c.KVDim; d++ {
						kTmp[d] = kernel.F16ToF32(row[d])
					}
					c.rotateKeyVecNeg(kTmp, cosD, sinD)
					kernel.F32ToF16Slice(kTmp, row)
				}
			}
		}
	case DTypeQ8_0, DTypeTurbo4:
		layerStride := c.Cfg.MaxSeqLen * c.rowBytes
		dstOff := sink * c.rowBytes
		srcOff := (sink + drop) * c.rowBytes
		count := keep * c.rowBytes
		for l := 0; l < c.Cfg.NLayers; l++ {
			base := l * layerStride
			copy(c.kQ8[base+dstOff:base+dstOff+count], c.kQ8[base+srcOff:base+srcOff+count])
			copy(c.vQ8[base+dstOff:base+dstOff+count], c.vQ8[base+srcOff:base+srcOff+count])
			if doRoPE && c.Cfg.DType == DTypeQ8_0 && c.KVDim <= len(kTmpBuf) {
				kTmp := kTmpBuf[:c.KVDim]
				for i := 0; i < keep; i++ {
					rowOff := base + (sink+i)*c.rowBytes
					row := c.kQ8[rowOff : rowOff+c.rowBytes]
					dequantQ8KVRow(row, kTmp)
					c.rotateKeyVecNeg(kTmp, cosD, sinD)
					kernel.QuantizeQ8KVRow(kTmp, row)
				}
			}
		}
		if len(c.kEdgeQ8) > 0 {
			el := turbo4EdgeLayers(c.Cfg.NLayers)
			eStride := c.Cfg.MaxSeqLen * c.q8RowB
			eDst := sink * c.q8RowB
			eSrc := (sink + drop) * c.q8RowB
			eCnt := keep * c.q8RowB
			for e := 0; e < el; e++ {
				base := e * eStride
				copy(c.kEdgeQ8[base+eDst:base+eDst+eCnt], c.kEdgeQ8[base+eSrc:base+eSrc+eCnt])
				copy(c.vEdgeQ8[base+eDst:base+eDst+eCnt], c.vEdgeQ8[base+eSrc:base+eSrc+eCnt])
				if doRoPE && c.KVDim <= len(kTmpBuf) {
					kTmp := kTmpBuf[:c.KVDim]
					for i := 0; i < keep; i++ {
						rowOff := base + (sink+i)*c.q8RowB
						row := c.kEdgeQ8[rowOff : rowOff+c.q8RowB]
						dequantQ8KVRow(row, kTmp)
						c.rotateKeyVecNeg(kTmp, cosD, sinD)
						kernel.QuantizeQ8KVRow(kTmp, row)
					}
				}
			}
		}
	default:
		layerStride := c.Cfg.MaxSeqLen * c.KVDim
		dstOff := sink * c.KVDim
		srcOff := (sink + drop) * c.KVDim
		count := keep * c.KVDim
		for l := 0; l < c.Cfg.NLayers; l++ {
			base := l * layerStride
			copy(c.kF32[base+dstOff:base+dstOff+count], c.kF32[base+srcOff:base+srcOff+count])
			copy(c.vF32[base+dstOff:base+dstOff+count], c.vF32[base+srcOff:base+srcOff+count])
			if doRoPE {
				for i := 0; i < keep; i++ {
					rowOff := base + (sink+i)*c.KVDim
					c.rotateKeyVecNeg(c.kF32[rowOff:rowOff+c.KVDim], cosD, sinD)
				}
			}
		}
	}

	c.SeqLen = sink + keep
	c.EvictedTotal += drop
	c.stats.Evictions++
	c.stats.SeqLen = c.SeqLen
	if c.QuestEnabled() && c.SeqLen > 0 {
		c.RebuildQuestBounds(sink, c.SeqLen)
	}
}

// KeySliceF32 returns the direct F32 slice for (layer, pos) when DType == DTypeF32.
func (c *Cache) KeySliceF32(layer, pos int) []float32 {
	off := (layer*c.Cfg.MaxSeqLen + pos) * c.KVDim
	return c.kF32[off : off+c.KVDim]
}

// ValSliceF32 returns the direct F32 slice for (layer, pos) when DType == DTypeF32.
func (c *Cache) ValSliceF32(layer, pos int) []float32 {
	off := (layer*c.Cfg.MaxSeqLen + pos) * c.KVDim
	return c.vF32[off : off+c.KVDim]
}

// StoreKV writes F32 K and V vectors into (layer, pos), quantizing to FP16 or Q8_0 as configured.
// Performs 0 heap allocations.
func (c *Cache) StoreKV(layer, pos int, kVec, vVec []float32) {
	switch c.Cfg.DType {
	case DTypeF16:
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.KVDim
		kernel.F32ToF16Slice(kVec[:c.KVDim], c.kF16[off:off+c.KVDim])
		kernel.F32ToF16Slice(vVec[:c.KVDim], c.vF16[off:off+c.KVDim])
	case DTypeQ8_0:
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.rowBytes
		kernel.QuantizeQ8KVRow(kVec[:c.KVDim], c.kQ8[off:off+c.rowBytes])
		kernel.QuantizeQ8KVRow(vVec[:c.KVDim], c.vQ8[off:off+c.rowBytes])
	case DTypeTurbo4:
		if pos < c.Cfg.SinkTokens && len(c.kSinkF16) > 0 {
			sOff := (layer*c.Cfg.SinkTokens + pos) * c.KVDim
			kernel.F32ToF16Slice(kVec[:c.KVDim], c.kSinkF16[sOff:sOff+c.KVDim])
			kernel.F32ToF16Slice(vVec[:c.KVDim], c.vSinkF16[sOff:sOff+c.KVDim])
		}
		if edge := c.turbo4EdgeSlot(layer); edge >= 0 {
			eOff := (edge*c.Cfg.MaxSeqLen + pos) * c.q8RowB
			kernel.QuantizeQ8KVRow(kVec[:c.KVDim], c.kEdgeQ8[eOff:eOff+c.q8RowB])
			kernel.QuantizeQ8KVRow(vVec[:c.KVDim], c.vEdgeQ8[eOff:eOff+c.q8RowB])
		}
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.rowBytes
		kernel.QuantizeTurbo4Row(kVec, c.kQ8[off:off+c.rowBytes])
		kernel.QuantizeTurbo4Row(vVec, c.vQ8[off:off+c.rowBytes])
	default:
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.KVDim
		copy(c.kF32[off:off+c.KVDim], kVec)
		copy(c.vF32[off:off+c.KVDim], vVec)
	}
	if c.QuestEnabled() {
		c.UpdateQuestBounds(layer, pos, kVec)
	}
}

// StoreKVNoQuest writes K and V vectors into (layer, pos) without updating Quest page bounds
// (used by parallel multi-token prefill workers; caller updates Quest bounds sequentially after!).
func (c *Cache) StoreKVNoQuest(layer, pos int, kVec, vVec []float32) {
	switch c.Cfg.DType {
	case DTypeF16:
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.KVDim
		kernel.F32ToF16Slice(kVec[:c.KVDim], c.kF16[off:off+c.KVDim])
		kernel.F32ToF16Slice(vVec[:c.KVDim], c.vF16[off:off+c.KVDim])
	case DTypeQ8_0:
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.rowBytes
		kernel.QuantizeQ8KVRow(kVec[:c.KVDim], c.kQ8[off:off+c.rowBytes])
		kernel.QuantizeQ8KVRow(vVec[:c.KVDim], c.vQ8[off:off+c.rowBytes])
	case DTypeTurbo4:
		if pos < c.Cfg.SinkTokens && len(c.kSinkF16) > 0 {
			sOff := (layer*c.Cfg.SinkTokens + pos) * c.KVDim
			kernel.F32ToF16Slice(kVec[:c.KVDim], c.kSinkF16[sOff:sOff+c.KVDim])
			kernel.F32ToF16Slice(vVec[:c.KVDim], c.vSinkF16[sOff:sOff+c.KVDim])
		}
		if edge := c.turbo4EdgeSlot(layer); edge >= 0 {
			eOff := (edge*c.Cfg.MaxSeqLen + pos) * c.q8RowB
			kernel.QuantizeQ8KVRow(kVec[:c.KVDim], c.kEdgeQ8[eOff:eOff+c.q8RowB])
			kernel.QuantizeQ8KVRow(vVec[:c.KVDim], c.vEdgeQ8[eOff:eOff+c.q8RowB])
		}
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.rowBytes
		kernel.QuantizeTurbo4Row(kVec, c.kQ8[off:off+c.rowBytes])
		kernel.QuantizeTurbo4Row(vVec, c.vQ8[off:off+c.rowBytes])
	default:
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.KVDim
		copy(c.kF32[off:off+c.KVDim], kVec)
		copy(c.vF32[off:off+c.KVDim], vVec)
	}
}

// DotKey computes dot(qHead, K[layer, pos, kvHead]) directly over F32, F16, or Q8_0 KV cache (0 allocs).
func (c *Cache) DotKey(layer, pos, kvHead int, qHead []float32) float32 {
	headDim := c.Cfg.HeadDim
	switch c.Cfg.DType {
	case DTypeF16:
		off := (layer*c.Cfg.MaxSeqLen+pos)*c.KVDim + kvHead*headDim
		return kernel.DotF16F32(qHead, c.kF16[off:off+headDim])
	case DTypeQ8_0:
		headBytes := (headDim / 32) * Q8KVBlockBytes
		off := (layer*c.Cfg.MaxSeqLen+pos)*c.rowBytes + kvHead*headBytes
		return kernel.DotF32Q8KV(qHead, c.kQ8[off:off+headBytes])
	case DTypeTurbo4:
		if pos < c.Cfg.SinkTokens && len(c.kSinkF16) > 0 {
			sOff := (layer*c.Cfg.SinkTokens+pos)*c.KVDim + kvHead*headDim
			return kernel.DotF16F32(qHead, c.kSinkF16[sOff:sOff+headDim])
		}
		if edge := c.turbo4EdgeSlot(layer); edge >= 0 {
			headBytes := (headDim / 32) * Q8KVBlockBytes
			eOff := (edge*c.Cfg.MaxSeqLen+pos)*c.q8RowB + kvHead*headBytes
			return kernel.DotF32Q8KV(qHead, c.kEdgeQ8[eOff:eOff+headBytes])
		}
		var qRotBuf [256]float32
		qRot := qRotBuf[:headDim]
		kernel.Turbo4ForwardRotate(qRot, qHead)
		headBytes := (headDim / 32) * Turbo4KVBlockBytes
		off := (layer*c.Cfg.MaxSeqLen+pos)*c.rowBytes + kvHead*headBytes
		return kernel.DotF32Turbo4Rotated(qRot, c.kQ8[off:off+headBytes])
	default:
		off := (layer*c.Cfg.MaxSeqLen+pos)*c.KVDim + kvHead*headDim
		return kernel.DotF32(qHead, c.kF32[off:off+headDim])
	}
}

// AxpyVal computes outHead += weight * V[layer, pos, kvHead] directly over F32, F16, or Q8_0 KV cache (0 allocs).
func (c *Cache) AxpyVal(layer, pos, kvHead int, weight float32, outHead []float32) {
	headDim := c.Cfg.HeadDim
	switch c.Cfg.DType {
	case DTypeF16:
		off := (layer*c.Cfg.MaxSeqLen+pos)*c.KVDim + kvHead*headDim
		kernel.AxpyF16(outHead, c.vF16[off:off+headDim], weight)
	case DTypeQ8_0:
		headBytes := (headDim / 32) * Q8KVBlockBytes
		off := (layer*c.Cfg.MaxSeqLen+pos)*c.rowBytes + kvHead*headBytes
		kernel.AxpyQ8KV(outHead, c.vQ8[off:off+headBytes], weight)
	case DTypeTurbo4:
		if pos < c.Cfg.SinkTokens && len(c.vSinkF16) > 0 {
			sOff := (layer*c.Cfg.SinkTokens+pos)*c.KVDim + kvHead*headDim
			kernel.AxpyF16(outHead, c.vSinkF16[sOff:sOff+headDim], weight)
			return
		}
		if edge := c.turbo4EdgeSlot(layer); edge >= 0 {
			headBytes := (headDim / 32) * Q8KVBlockBytes
			eOff := (edge*c.Cfg.MaxSeqLen+pos)*c.q8RowB + kvHead*headBytes
			kernel.AxpyQ8KV(outHead, c.vEdgeQ8[eOff:eOff+headBytes], weight)
			return
		}
		var vRotBuf [256]float32
		vRot := vRotBuf[:headDim]
		headBytes := (headDim / 32) * Turbo4KVBlockBytes
		off := (layer*c.Cfg.MaxSeqLen+pos)*c.rowBytes + kvHead*headBytes
		kernel.AxpyTurbo4Rotated(vRot, c.vQ8[off:off+headBytes], weight)
		kernel.Turbo4InverseRotate(vRot)
		kernel.AddInPlaceF32(outHead, vRot)
	default:
		off := (layer*c.Cfg.MaxSeqLen+pos)*c.KVDim + kvHead*headDim
		kernel.AxpyF32(outHead, c.vF32[off:off+headDim], weight)
	}
}

// ComputeScores computes attention scores dst[t-tStart] = Q*K[t]^T * scale (+ optional softCap)
// for t in [tStart, seqLen), hoisting dtype dispatch and stride math outside the token loop (0 allocs).
func (c *Cache) ComputeScores(layer, kvHead, tStart, seqLen int, qHead []float32, scale, softCap float32, dst []float32) {
	headDim := c.Cfg.HeadDim
	count := seqLen - tStart
	if count <= 0 {
		return
	}
	switch c.Cfg.DType {
	case DTypeF16:
		stride := c.KVDim
		off := (layer*c.Cfg.MaxSeqLen+tStart)*stride + kvHead*headDim
		kernel.ScoresF16KV(qHead, c.kF16[off:], stride, headDim, count, scale, dst)
		if softCap > 0 {
			kernel.SoftCapF32(dst[:count], softCap)
		}
	case DTypeQ8_0:
		headBytes := (headDim / 32) * Q8KVBlockBytes
		stride := c.rowBytes
		off := (layer*c.Cfg.MaxSeqLen+tStart)*stride + kvHead*headBytes
		kernel.ScoresQ8KV(qHead, c.kQ8[off:], stride, headDim, count, scale, dst)
		if softCap > 0 {
			kernel.SoftCapF32(dst[:count], softCap)
		}
	case DTypeTurbo4:
		sinks := c.Cfg.SinkTokens
		if len(c.kSinkF16) == 0 {
			sinks = 0
		}
		// Exact FP16 scores for attention sinks [tStart .. min(seqLen, sinks))
		iStart := 0
		if tStart < sinks {
			sinkEnd := sinks
			if seqLen < sinkEnd {
				sinkEnd = seqLen
			}
			kSink := c.kSinkF16
			for pos := tStart; pos < sinkEnd; pos++ {
				sOff := (layer*sinks+pos)*c.KVDim + kvHead*headDim
				sc := kernel.DotF16F32(qHead, kSink[sOff:sOff+headDim]) * scale
				if softCap > 0 {
					sc = softCap * kernel.FastTanhF32(sc/softCap)
				}
				dst[pos-tStart] = sc
			}
			iStart = sinkEnd - tStart
		}
		if iStart >= count {
			return
		}
		rem := count - iStart
		if edge := c.turbo4EdgeSlot(layer); edge >= 0 {
			headBytes := (headDim / 32) * Q8KVBlockBytes
			stride := c.q8RowB
			off := (edge*c.Cfg.MaxSeqLen+tStart+iStart)*stride + kvHead*headBytes
			kernel.ScoresQ8KV(qHead, c.kEdgeQ8[off:], stride, headDim, rem, scale, dst[iStart:])
			if softCap > 0 {
				kernel.SoftCapF32(dst[iStart:count], softCap)
			}
			return
		}
		// Rotate Q ONCE via FWHT32, then evaluate remaining keys directly in rotated space (0 allocs!)
		var qRotBuf [256]float32
		qRot := qRotBuf[:headDim]
		kernel.Turbo4ForwardRotate(qRot, qHead)
		headBytes := (headDim / 32) * Turbo4KVBlockBytes
		stride := c.rowBytes
		off := (layer*c.Cfg.MaxSeqLen+tStart+iStart)*stride + kvHead*headBytes
		kernel.ScoresTurbo4KV(qRot, c.kQ8[off:], stride, headDim, rem, scale, dst[iStart:])
		if softCap > 0 {
			kernel.SoftCapF32(dst[iStart:count], softCap)
		}
	default:
		stride := c.KVDim
		off := (layer*c.Cfg.MaxSeqLen+tStart)*stride + kvHead*headDim
		kF32 := c.kF32
		if softCap > 0 {
			invCap := 1.0 / softCap
			for i := 0; i < count; i++ {
				sc := kernel.DotF32(qHead, kF32[off:off+headDim]) * scale
				dst[i] = softCap * kernel.FastTanhF32(sc*invCap)
				off += stride
			}
		} else {
			for i := 0; i < count; i++ {
				dst[i] = kernel.DotF32(qHead, kF32[off:off+headDim]) * scale
				off += stride
			}
		}
	}
}

// WeightedSumV accumulates outHead += sum_{t=tStart}^{seqLen-1} probs[t-tStart] * V[layer, t, kvHead]
// with hoisted dtype dispatch and pointer-strided NEON accumulation (0 allocs).
func (c *Cache) WeightedSumV(layer, kvHead, tStart, seqLen int, probs []float32, outHead []float32) {
	headDim := c.Cfg.HeadDim
	count := seqLen - tStart
	if count <= 0 {
		return
	}
	switch c.Cfg.DType {
	case DTypeF16:
		stride := c.KVDim
		off := (layer*c.Cfg.MaxSeqLen+tStart)*stride + kvHead*headDim
		kernel.WeightedSumF16KV(probs, c.vF16[off:], stride, headDim, count, outHead)
	case DTypeQ8_0:
		headBytes := (headDim / 32) * Q8KVBlockBytes
		stride := c.rowBytes
		off := (layer*c.Cfg.MaxSeqLen+tStart)*stride + kvHead*headBytes
		kernel.WeightedSumQ8KV(probs, c.vQ8[off:], stride, headDim, count, outHead)
	case DTypeTurbo4:
		sinks := c.Cfg.SinkTokens
		if len(c.vSinkF16) == 0 {
			sinks = 0
		}
		iStart := 0
		sinkEnd := 0
		if tStart < sinks {
			sinkEnd = sinks
			if seqLen < sinkEnd {
				sinkEnd = seqLen
			}
			iStart = sinkEnd - tStart
		}
		if edge := c.turbo4EdgeSlot(layer); edge >= 0 {
			if iStart < count {
				headBytes := (headDim / 32) * Q8KVBlockBytes
				stride := c.q8RowB
				off := (edge*c.Cfg.MaxSeqLen+tStart+iStart)*stride + kvHead*headBytes
				kernel.WeightedSumQ8KV(probs[iStart:], c.vEdgeQ8[off:], stride, headDim, count-iStart, outHead)
			}
		} else if iStart < count {
			// Accumulate non-sink V directly in Hadamard-rotated space, then apply IFWHT32 ONCE (0 allocs!)
			headBytes := (headDim / 32) * Turbo4KVBlockBytes
			stride := c.rowBytes
			off := (layer*c.Cfg.MaxSeqLen+tStart+iStart)*stride + kvHead*headBytes
			kernel.WeightedSumTurbo4KV(probs[iStart:], c.vQ8[off:], stride, headDim, count-iStart, outHead)
			kernel.Turbo4InverseRotate(outHead)
		}
		// Add exact FP16 attention-sink values in unrotated space (0 allocs!)
		if tStart < sinkEnd {
			vSink := c.vSinkF16
			for pos := tStart; pos < sinkEnd; pos++ {
				a := probs[pos-tStart]
				if a != 0 {
					sOff := (layer*sinks+pos)*c.KVDim + kvHead*headDim
					kernel.AxpyF16(outHead, vSink[sOff:sOff+headDim], a)
				}
			}
		}
	default:
		stride := c.KVDim
		off := (layer*c.Cfg.MaxSeqLen+tStart)*stride + kvHead*headDim
		vF32 := c.vF32
		for i := 0; i < count; i++ {
			a := probs[i]
			if a != 0 {
				kernel.AxpyF32(outHead, vF32[off:off+headDim], a)
			}
			off += stride
		}
	}
}

// ComputeScores4Q computes attention scores for 4 consecutive queries against keys [tStart, tStart+count)
// in one NEON pass (loads each K[t] vector ONCE across all 4 queries, 0 allocs!).
func (c *Cache) ComputeScores4Q(layer, kvHead, tStart, count int, q0, q1, q2, q3 []float32, scale, softCap float32, dst0, dst1, dst2, dst3 []float32) {
	if count <= 0 {
		return
	}
	headDim := c.Cfg.HeadDim
	if c.Cfg.DType == DTypeF16 && headDim%8 == 0 && kernel.ActiveFeatures.HasNEON {
		off := (layer*c.Cfg.MaxSeqLen+tStart)*c.KVDim + kvHead*headDim
		kernel.ScoresF16_4Q(q0, q1, q2, q3, &c.kF16[off], uintptr(c.KVDim*2), dst0, dst1, dst2, dst3, scale, headDim, count)
		if softCap > 0 {
			invCap := 1.0 / softCap
			for i := 0; i < count; i++ {
				dst0[i] = softCap * kernel.FastTanhF32(dst0[i]*invCap)
				dst1[i] = softCap * kernel.FastTanhF32(dst1[i]*invCap)
				dst2[i] = softCap * kernel.FastTanhF32(dst2[i]*invCap)
				dst3[i] = softCap * kernel.FastTanhF32(dst3[i]*invCap)
			}
		}
		return
	}
	if c.Cfg.DType == DTypeQ8_0 && headDim%32 == 0 && kernel.ActiveFeatures.HasNEON {
		headBytes := (headDim / 32) * Q8KVBlockBytes
		off := (layer*c.Cfg.MaxSeqLen+tStart)*c.rowBytes + kvHead*headBytes
		kernel.ScoresQ8KV_4Q(q0, q1, q2, q3, &c.kQ8[off], uintptr(c.rowBytes), dst0, dst1, dst2, dst3, scale, headDim, count)
		if softCap > 0 {
			invCap := 1.0 / softCap
			for i := 0; i < count; i++ {
				dst0[i] = softCap * kernel.FastTanhF32(dst0[i]*invCap)
				dst1[i] = softCap * kernel.FastTanhF32(dst1[i]*invCap)
				dst2[i] = softCap * kernel.FastTanhF32(dst2[i]*invCap)
				dst3[i] = softCap * kernel.FastTanhF32(dst3[i]*invCap)
			}
		}
		return
	}
	if c.Cfg.DType == DTypeTurbo4 && headDim%32 == 0 && headDim <= 256 && kernel.ActiveFeatures.HasNEON {
		sinks := c.Cfg.SinkTokens
		if len(c.kSinkF16) == 0 {
			sinks = 0
		}
		iStart := 0
		if tStart < sinks {
			sinkEnd := sinks
			if tStart+count < sinkEnd {
				sinkEnd = tStart + count
			}
			sinkCnt := sinkEnd - tStart
			sOff := (layer*sinks+tStart)*c.KVDim + kvHead*headDim
			kernel.ScoresF16_4Q(q0, q1, q2, q3, &c.kSinkF16[sOff], uintptr(c.KVDim*2), dst0, dst1, dst2, dst3, scale, headDim, sinkCnt)
			iStart = sinkCnt
		}
		if iStart < count {
			rem := count - iStart
			if edge := c.turbo4EdgeSlot(layer); edge >= 0 {
				headBytes := (headDim / 32) * Q8KVBlockBytes
				stride := c.q8RowB
				off := (edge*c.Cfg.MaxSeqLen+tStart+iStart)*stride + kvHead*headBytes
				kernel.ScoresQ8KV_4Q(q0, q1, q2, q3, &c.kEdgeQ8[off], uintptr(stride),
					dst0[iStart:], dst1[iStart:], dst2[iStart:], dst3[iStart:], scale, headDim, rem)
			} else {
				var r0, r1, r2, r3 [256]float32
				qr0, qr1, qr2, qr3 := r0[:headDim], r1[:headDim], r2[:headDim], r3[:headDim]
				kernel.Turbo4ForwardRotate(qr0, q0)
				kernel.Turbo4ForwardRotate(qr1, q1)
				kernel.Turbo4ForwardRotate(qr2, q2)
				kernel.Turbo4ForwardRotate(qr3, q3)
				headBytes := (headDim / 32) * Turbo4KVBlockBytes
				stride := c.rowBytes
				off := (layer*c.Cfg.MaxSeqLen+tStart+iStart)*stride + kvHead*headBytes
				kernel.ScoresTurbo4_4Q(qr0, qr1, qr2, qr3, c.kQ8[off:], stride, headDim, rem, scale,
					dst0[iStart:], dst1[iStart:], dst2[iStart:], dst3[iStart:])
			}
		}
		if softCap > 0 {
			kernel.SoftCapF32(dst0[:count], softCap)
			kernel.SoftCapF32(dst1[:count], softCap)
			kernel.SoftCapF32(dst2[:count], softCap)
			kernel.SoftCapF32(dst3[:count], softCap)
		}
		return
	}
	seqEnd := tStart + count
	c.ComputeScores(layer, kvHead, tStart, seqEnd, q0, scale, softCap, dst0)
	c.ComputeScores(layer, kvHead, tStart, seqEnd, q1, scale, softCap, dst1)
	c.ComputeScores(layer, kvHead, tStart, seqEnd, q2, scale, softCap, dst2)
	c.ComputeScores(layer, kvHead, tStart, seqEnd, q3, scale, softCap, dst3)
}

// WeightedSumV4Q accumulates weighted V[tStart..tStart+count) into 4 output head buffers in one NEON pass (0 allocs!).
func (c *Cache) WeightedSumV4Q(layer, kvHead, tStart, count int, p0, p1, p2, p3, out0, out1, out2, out3 []float32) {
	if count <= 0 {
		return
	}
	headDim := c.Cfg.HeadDim
	if c.Cfg.DType == DTypeF16 && headDim%8 == 0 && kernel.ActiveFeatures.HasNEON {
		off := (layer*c.Cfg.MaxSeqLen+tStart)*c.KVDim + kvHead*headDim
		kernel.WeightedSumF16_4Q(&c.vF16[off], uintptr(c.KVDim*2), p0, p1, p2, p3, out0, out1, out2, out3, headDim, count)
		return
	}
	if c.Cfg.DType == DTypeQ8_0 && headDim%32 == 0 && kernel.ActiveFeatures.HasNEON {
		headBytes := (headDim / 32) * Q8KVBlockBytes
		off := (layer*c.Cfg.MaxSeqLen+tStart)*c.rowBytes + kvHead*headBytes
		kernel.WeightedSumQ8KV_4Q(&c.vQ8[off], uintptr(c.rowBytes), p0, p1, p2, p3, out0, out1, out2, out3, headDim, count)
		return
	}
	if c.Cfg.DType == DTypeTurbo4 && headDim%32 == 0 && kernel.ActiveFeatures.HasNEON {
		sinks := c.Cfg.SinkTokens
		if len(c.vSinkF16) == 0 {
			sinks = 0
		}
		iStart := 0
		sinkEnd := 0
		if tStart < sinks {
			sinkEnd = sinks
			if tStart+count < sinkEnd {
				sinkEnd = tStart + count
			}
			iStart = sinkEnd - tStart
		}
		if iStart < count {
			rem := count - iStart
			if edge := c.turbo4EdgeSlot(layer); edge >= 0 {
				headBytes := (headDim / 32) * Q8KVBlockBytes
				stride := c.q8RowB
				off := (edge*c.Cfg.MaxSeqLen+tStart+iStart)*stride + kvHead*headBytes
				kernel.WeightedSumQ8KV_4Q(&c.vEdgeQ8[off], uintptr(stride),
					p0[iStart:], p1[iStart:], p2[iStart:], p3[iStart:], out0, out1, out2, out3, headDim, rem)
			} else {
				headBytes := (headDim / 32) * Turbo4KVBlockBytes
				stride := c.rowBytes
				off := (layer*c.Cfg.MaxSeqLen+tStart+iStart)*stride + kvHead*headBytes
				kernel.WeightedSumTurbo4_4Q(c.vQ8[off:], stride, headDim, rem,
					p0[iStart:], p1[iStart:], p2[iStart:], p3[iStart:], out0, out1, out2, out3)
				kernel.Turbo4InverseRotate(out0)
				kernel.Turbo4InverseRotate(out1)
				kernel.Turbo4InverseRotate(out2)
				kernel.Turbo4InverseRotate(out3)
			}
		}
		if tStart < sinkEnd {
			sOff := (layer*sinks+tStart)*c.KVDim + kvHead*headDim
			kernel.WeightedSumF16_4Q(&c.vSinkF16[sOff], uintptr(c.KVDim*2), p0, p1, p2, p3, out0, out1, out2, out3, headDim, sinkEnd-tStart)
		}
		return
	}
	seqEnd := tStart + count
	c.WeightedSumV(layer, kvHead, tStart, seqEnd, p0, out0)
	c.WeightedSumV(layer, kvHead, tStart, seqEnd, p1, out1)
	c.WeightedSumV(layer, kvHead, tStart, seqEnd, p2, out2)
	c.WeightedSumV(layer, kvHead, tStart, seqEnd, p3, out3)
}

// RawLayerBytes returns zero-alloc raw byte views of K and V for layer `layer` over
// token positions [startPos .. startPos+count). Used for bit-exact GPU <-> CPU unified-memory
// KV handoff (GPU bufAct and CPU kvcache share identical F32, F16, and Q8_0 block layouts!).
func (c *Cache) RawLayerBytes(layer, startPos, count int) (kBytes, vBytes []byte) {
	if count <= 0 || layer < 0 || layer >= c.Cfg.NLayers || startPos < 0 || startPos+count > c.Cfg.MaxSeqLen {
		return nil, nil
	}
	nBytes := count * c.rowBytes
	switch c.Cfg.DType {
	case DTypeQ8_0, DTypeTurbo4:
		off := (layer*c.Cfg.MaxSeqLen + startPos) * c.rowBytes
		return c.kQ8[off : off+nBytes], c.vQ8[off : off+nBytes]
	case DTypeF16:
		off := (layer*c.Cfg.MaxSeqLen + startPos) * c.KVDim
		kb := unsafe.Slice((*byte)(unsafe.Pointer(&c.kF16[off])), nBytes)
		vb := unsafe.Slice((*byte)(unsafe.Pointer(&c.vF16[off])), nBytes)
		return kb, vb
	default:
		off := (layer*c.Cfg.MaxSeqLen + startPos) * c.KVDim
		kb := unsafe.Slice((*byte)(unsafe.Pointer(&c.kF32[off])), nBytes)
		vb := unsafe.Slice((*byte)(unsafe.Pointer(&c.vF32[off])), nBytes)
		return kb, vb
	}
}

// SyncMeta updates logical token history and length metadata after a direct raw KV import (0 allocs).
func (c *Cache) SyncMeta(tokens []int, seqLen int) {
	if seqLen < 0 {
		seqLen = 0
	}
	if seqLen > c.Cfg.MaxSeqLen {
		seqLen = c.Cfg.MaxSeqLen
	}
	nTok := len(tokens)
	if nTok > seqLen {
		nTok = seqLen
	}
	for i := 0; i < nTok; i++ {
		c.tokens[i] = tokens[i]
	}
	c.SeqLen = seqLen
	c.TotalPos = seqLen
	c.stats.SeqLen = seqLen
	c.stats.BytesUsed = c.Cfg.NLayers * seqLen * c.rowBytes * 2
	if c.QuestEnabled() && seqLen > 0 {
		c.RebuildQuestBounds(0, seqLen)
	}
}

// Snapshot holds a compact [0..SeqLen) copy of one conversation's KV state across all layers
// (including TurboQuant-4 FP16 sink and Q8_0 edge-layer sidecars) for multi-conversation LRU caching.
type Snapshot struct {
	Tokens  []int
	SeqLen  int
	RowK    [][]byte
	RowV    [][]byte
	SinkK   []uint16
	SinkV   []uint16
	EdgeK   []byte
	EdgeV   []byte
	LastUse uint64
}

// ByteSize returns the exact heap byte footprint currently held by s.
func (s *Snapshot) ByteSize() int {
	n := len(s.Tokens) * 8
	for i := range s.RowK {
		n += len(s.RowK[i]) + len(s.RowV[i])
	}
	n += (len(s.SinkK) + len(s.SinkV)) * 2
	n += len(s.EdgeK) + len(s.EdgeV)
	return n
}

// SaveSnapshot copies [0..c.SeqLen) into dst (reusing dst's backing slices where large enough).
func (c *Cache) SaveSnapshot(dst *Snapshot) {
	n := c.SeqLen
	if n <= 0 {
		dst.SeqLen = 0
		return
	}
	if cap(dst.Tokens) < n {
		dst.Tokens = make([]int, n)
	} else {
		dst.Tokens = dst.Tokens[:n]
	}
	copy(dst.Tokens, c.tokens[:n])

	nLayers := c.Cfg.NLayers
	nBytes := n * c.rowBytes
	if len(dst.RowK) != nLayers {
		dst.RowK = make([][]byte, nLayers)
		dst.RowV = make([][]byte, nLayers)
	}
	for l := 0; l < nLayers; l++ {
		srcK, srcV := c.RawLayerBytes(l, 0, n)
		if cap(dst.RowK[l]) < nBytes {
			dst.RowK[l] = make([]byte, nBytes)
			dst.RowV[l] = make([]byte, nBytes)
		} else {
			dst.RowK[l] = dst.RowK[l][:nBytes]
			dst.RowV[l] = dst.RowV[l][:nBytes]
		}
		copy(dst.RowK[l], srcK)
		copy(dst.RowV[l], srcV)
	}

	if len(c.kSinkF16) > 0 {
		if cap(dst.SinkK) < len(c.kSinkF16) {
			dst.SinkK = make([]uint16, len(c.kSinkF16))
			dst.SinkV = make([]uint16, len(c.vSinkF16))
		} else {
			dst.SinkK = dst.SinkK[:len(c.kSinkF16)]
			dst.SinkV = dst.SinkV[:len(c.vSinkF16)]
		}
		copy(dst.SinkK, c.kSinkF16)
		copy(dst.SinkV, c.vSinkF16)
	} else {
		dst.SinkK, dst.SinkV = nil, nil
	}

	if len(c.kEdgeQ8) > 0 {
		el := turbo4EdgeLayers(nLayers)
		eLayerBytes := n * c.q8RowB
		eTotal := el * eLayerBytes
		if cap(dst.EdgeK) < eTotal {
			dst.EdgeK = make([]byte, eTotal)
			dst.EdgeV = make([]byte, eTotal)
		} else {
			dst.EdgeK = dst.EdgeK[:eTotal]
			dst.EdgeV = dst.EdgeV[:eTotal]
		}
		eStride := c.Cfg.MaxSeqLen * c.q8RowB
		for e := 0; e < el; e++ {
			copy(dst.EdgeK[e*eLayerBytes:(e+1)*eLayerBytes], c.kEdgeQ8[e*eStride:e*eStride+eLayerBytes])
			copy(dst.EdgeV[e*eLayerBytes:(e+1)*eLayerBytes], c.vEdgeQ8[e*eStride:e*eStride+eLayerBytes])
		}
	} else {
		dst.EdgeK, dst.EdgeV = nil, nil
	}
	dst.SeqLen = n
}

// RestoreSnapshot restores [0..count) from src back into c with 0 heap allocations.
func (c *Cache) RestoreSnapshot(src *Snapshot, count int) {
	if count <= 0 || src == nil || count > src.SeqLen || count > c.Cfg.MaxSeqLen {
		return
	}
	copy(c.tokens[:count], src.Tokens[:count])
	nLayers := c.Cfg.NLayers
	nBytes := count * c.rowBytes
	for l := 0; l < nLayers; l++ {
		dstK, dstV := c.RawLayerBytes(l, 0, count)
		copy(dstK, src.RowK[l][:nBytes])
		copy(dstV, src.RowV[l][:nBytes])
	}
	if len(c.kSinkF16) > 0 && len(src.SinkK) == len(c.kSinkF16) {
		copy(c.kSinkF16, src.SinkK)
		copy(c.vSinkF16, src.SinkV)
	}
	if len(c.kEdgeQ8) > 0 && len(src.EdgeK) > 0 {
		el := turbo4EdgeLayers(nLayers)
		srcLayerBytes := src.SeqLen * c.q8RowB
		copyBytes := count * c.q8RowB
		eStride := c.Cfg.MaxSeqLen * c.q8RowB
		for e := 0; e < el; e++ {
			copy(c.kEdgeQ8[e*eStride:e*eStride+copyBytes], src.EdgeK[e*srcLayerBytes:e*srcLayerBytes+copyBytes])
			copy(c.vEdgeQ8[e*eStride:e*eStride+copyBytes], src.EdgeV[e*srcLayerBytes:e*srcLayerBytes+copyBytes])
		}
	}
	c.SeqLen = count
	c.TotalPos = count
	c.EvictedTotal = 0
	c.stats.SeqLen = count
	c.stats.BytesUsed = nLayers * count * c.rowBytes * 2
	if c.QuestEnabled() && count > 0 {
		c.RebuildQuestBounds(0, count)
	}
}

// RecordPrefixHit increments prefix-cache telemetry when an external multi-conversation
// slot cache restores matched tokens.
func (c *Cache) RecordPrefixHit(matched int) {
	if matched > 0 {
		c.stats.PrefixHits++
		c.stats.PrefixTokens += matched
	}
}

// RowBytes returns the exact byte stride per token row in this cache.
func (c *Cache) RowBytes() int { return c.rowBytes }

// Tokens returns the cached token IDs slice up to SeqLen (0 allocs).
func (c *Cache) Tokens() []int { return c.tokens[:c.SeqLen] }

// Stats returns a value snapshot of cache statistics.
func (c *Cache) Stats() Stats {
	return c.stats
}

// Summary formats a concise diagnostic line for KV cache state.
func (c *Cache) Summary() string {
	return fmt.Sprintf("KV Cache: dtype=%s seq=%d/%d used=%.2f/%.2f MiB sinks=%d prefixHits=%d (%d tok) evictions=%d",
		c.Cfg.DType, c.stats.SeqLen, c.stats.MaxSeqLen,
		float64(c.stats.BytesUsed)/(1024*1024), float64(c.stats.BytesTotal)/(1024*1024),
		c.Cfg.SinkTokens, c.stats.PrefixHits, c.stats.PrefixTokens, c.stats.Evictions)
}
