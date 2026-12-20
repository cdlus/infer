package kvcache

import (
	"encoding/binary"
	"math"

	"github.com/cdlus/infer/internal/kernel"
)

// =========================================================================
// Quest (ICML 2024) + TidalDecode (ICLR 2025) Zero-Allocation Sparse KV Attention
//
// Eliminates the 4K-32K long-context memory-bandwidth cliff WITHOUT evicting
// any KV entries:
//   1. Page-level [kMin, kMax] FP32 bounding boxes (QuestPageSize = 16 tokens)
//      stored ONLY for TidalDecode anchor layers (~18% of layers -> tiny RAM!).
//   2. NEON QuestPageScoresF32 computes exact upper bounds:
//        s_hat(p) = scale * sum_i max(q_i * kMin_{p,i}, q_i * kMax_{p,i})
//      over 16x fewer vectors than full K scan.
//   3. TidalDecode position-persistent reuse: Layer 0 runs exact full attention;
//      anchor layers {1, 7, 13, 19, 25, ...} select top-K pages per head (plus
//      sink page 0 and 64-token local window); intermediate layers reuse the
//      preceding anchor's selected pages with ZERO page-scoring overhead!
//   4. Works natively across ALL 4 KV dtypes (F32, F16, Q8_0, TurboQuant-4)
//      with strictly 0 heap allocations!
// =========================================================================

const (
	// QuestPageSize is the number of consecutive tokens per Quest bounding page.
	QuestPageSize = 16
	// QuestSinkPages is the number of initial pages always attended (covers attention sinks).
	QuestSinkPages = 1
	// QuestLocalPages is the number of most-recent pages always attended (64 local tokens).
	QuestLocalPages = 4
	// QuestAnchorStride is the layer cadence between TidalDecode anchor refreshes.
	QuestAnchorStride = 6
	// questMaxStackHeap caps stack-allocated top-K page selection (4096 tokens = 256 pages).
	questMaxStackHeap = 256
)

const (
	questLayerFull  = -2 // Exact full attention (Layer 0)
	questLayerReuse = -1 // TidalDecode: reuse previous anchor's selected pages
)

func buildQuestAnchorMap(nLayers int, enabled bool) (anchorMap [256]int16, numAnchors int) {
	for i := range anchorMap {
		anchorMap[i] = questLayerFull
	}
	if !enabled || nLayers <= 1 {
		return anchorMap, 0
	}
	// Layer 0 always uses exact full attention (diffuse positional/lexical mixing).
	// Anchor layers start at Layer 1 and refresh every QuestAnchorStride layers.
	for l := 1; l < nLayers && l < len(anchorMap); l++ {
		if (l-1)%QuestAnchorStride == 0 {
			anchorMap[l] = int16(numAnchors)
			numAnchors++
		} else {
			anchorMap[l] = questLayerReuse
		}
	}
	return anchorMap, numAnchors
}

func questRequiredBytes(cfg Config) int {
	if cfg.QuestBudget <= 0 || cfg.NLayers <= 1 {
		return 0
	}
	_, numAnchors := buildQuestAnchorMap(cfg.NLayers, true)
	if numAnchors <= 0 {
		return 0
	}
	maxPages := (cfg.MaxSeqLen + QuestPageSize - 1) / QuestPageSize
	kvDim := cfg.NKVHeads * cfg.HeadDim
	// FP32 kMin + kMax for anchor layers only
	return numAnchors*maxPages*kvDim*2*4 + 256
}

// QuestEnabled reports whether Quest + TidalDecode sparse KV attention is configured on this cache.
func (c *Cache) QuestEnabled() bool {
	return c != nil && c.Cfg.QuestBudget > 0 && c.questNumAnchors > 0
}

// QuestMaxPages returns the maximum number of 16-token pages for this cache's MaxSeqLen.
func (c *Cache) QuestMaxPages() int {
	if c == nil {
		return 0
	}
	if c.questMaxPages > 0 {
		return c.questMaxPages
	}
	return (c.Cfg.MaxSeqLen + QuestPageSize - 1) / QuestPageSize
}

// QuestAnchorIdx returns the anchor buffer slot (>=0) for anchor layers,
// -1 for TidalDecode reuse layers, or -2 for exact full-attention layers (Layer 0).
func (c *Cache) QuestAnchorIdx(layer int) int {
	if !c.QuestEnabled() || layer < 0 || layer >= len(c.questAnchorMap) {
		return questLayerFull
	}
	return int(c.questAnchorMap[layer])
}

// IsQuestAnchor reports whether `layer` computes fresh Quest page scores & updates TidalDecode selection.
func (c *Cache) IsQuestAnchor(layer int) bool {
	return c.QuestAnchorIdx(layer) >= 0
}

// QuestActive reports whether Quest + TidalDecode sparse attention should execute at (layer, seqLen).
func (c *Cache) QuestActive(layer, seqLen int) bool {
	if !c.QuestEnabled() || layer <= 0 {
		return false
	}
	if seqLen <= c.Cfg.QuestBudget || seqLen < (QuestSinkPages+QuestLocalPages+2)*QuestPageSize {
		return false
	}
	return c.QuestAnchorIdx(layer) != questLayerFull
}

// UpdateQuestBounds incrementally updates the [kMin, kMax] FP32 bounding box for (layer, pos)
// when `layer` is a TidalDecode anchor layer (O(KVDim) NEON, strictly 0 allocs!).
func (c *Cache) UpdateQuestBounds(layer, pos int, kVec []float32) {
	aIdx := c.QuestAnchorIdx(layer)
	if aIdx < 0 || pos < 0 || pos >= c.Cfg.MaxSeqLen {
		return
	}
	page := pos / QuestPageSize
	off := (aIdx*c.questMaxPages + page) * c.KVDim
	dstMin := c.questKMin[off : off+c.KVDim]
	dstMax := c.questKMax[off : off+c.KVDim]
	if pos%QuestPageSize == 0 {
		copy(dstMin, kVec[:c.KVDim])
		copy(dstMax, kVec[:c.KVDim])
	} else {
		kernel.UpdateMinMaxF32(dstMin, dstMax, kVec[:c.KVDim])
	}
}

// dequantKeyRow decodes stored key K[layer, pos] into dst[:c.KVDim] (0 allocs, used only on
// rare Truncate/Evict/SyncMeta/RestoreSnapshot page-bound rebuilds).
func (c *Cache) dequantKeyRow(layer, pos int, dst []float32) {
	kvDim := c.KVDim
	switch c.Cfg.DType {
	case DTypeF16:
		off := (layer*c.Cfg.MaxSeqLen + pos) * kvDim
		row := c.kF16[off : off+kvDim]
		for i := 0; i < kvDim; i++ {
			dst[i] = kernel.F16ToF32(row[i])
		}
	case DTypeQ8_0:
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.rowBytes
		dequantQ8KVRow(c.kQ8[off:off+c.rowBytes], dst[:kvDim])
	case DTypeTurbo4:
		if pos < c.Cfg.SinkTokens && len(c.kSinkF16) > 0 {
			sOff := (layer*c.Cfg.SinkTokens + pos) * kvDim
			row := c.kSinkF16[sOff : sOff+kvDim]
			for i := 0; i < kvDim; i++ {
				dst[i] = kernel.F16ToF32(row[i])
			}
			return
		}
		if edge := c.turbo4EdgeSlot(layer); edge >= 0 {
			eOff := (edge*c.Cfg.MaxSeqLen + pos) * c.q8RowB
			dequantQ8KVRow(c.kEdgeQ8[eOff:eOff+c.q8RowB], dst[:kvDim])
			return
		}
		off := (layer*c.Cfg.MaxSeqLen + pos) * c.rowBytes
		dequantTurbo4KVRow(c.kQ8[off:off+c.rowBytes], dst[:kvDim], c.Cfg.HeadDim)
	default:
		off := (layer*c.Cfg.MaxSeqLen + pos) * kvDim
		copy(dst[:kvDim], c.kF32[off:off+kvDim])
	}
}

func dequantTurbo4KVRow(src []byte, dst []float32, headDim int) {
	nBlk := len(dst) / 32
	for b := 0; b < nBlk; b++ {
		blk := src[b*Turbo4KVBlockBytes : (b+1)*Turbo4KVBlockBytes]
		sigma := math.Float32frombits(binary.LittleEndian.Uint32(blk[0:4]))
		d := dst[b*32 : (b+1)*32]
		for i := 0; i < 16; i++ {
			packed := blk[4+i]
			d[2*i] = kernel.Turbo4Centroids[packed&0x0F] * sigma
			d[2*i+1] = kernel.Turbo4Centroids[packed>>4] * sigma
		}
	}
	for off := 0; off < len(dst); off += headDim {
		kernel.Turbo4InverseRotate(dst[off : off+headDim])
	}
}

// RebuildQuestPage recomputes exact [kMin, kMax] bounds for a single page across all anchor layers (0 allocs).
func (c *Cache) RebuildQuestPage(page, seqLen int) {
	if !c.QuestEnabled() || page < 0 || page >= c.questMaxPages {
		return
	}
	pStart := page * QuestPageSize
	pEnd := pStart + QuestPageSize
	if pEnd > seqLen {
		pEnd = seqLen
	}
	if pStart >= pEnd {
		return
	}
	var kTmpBuf [4096]float32
	if c.KVDim > len(kTmpBuf) {
		return
	}
	kTmp := kTmpBuf[:c.KVDim]
	for l := 1; l < c.Cfg.NLayers; l++ {
		aIdx := c.QuestAnchorIdx(l)
		if aIdx < 0 {
			continue
		}
		off := (aIdx*c.questMaxPages + page) * c.KVDim
		dstMin := c.questKMin[off : off+c.KVDim]
		dstMax := c.questKMax[off : off+c.KVDim]
		c.dequantKeyRow(l, pStart, kTmp)
		copy(dstMin, kTmp)
		copy(dstMax, kTmp)
		for pos := pStart + 1; pos < pEnd; pos++ {
			c.dequantKeyRow(l, pos, kTmp)
			kernel.UpdateMinMaxF32(dstMin, dstMax, kTmp)
		}
	}
}

// RebuildQuestBounds recomputes [kMin, kMax] across anchor layers for positions [startPos, endPos) (0 allocs).
func (c *Cache) RebuildQuestBounds(startPos, endPos int) {
	if !c.QuestEnabled() || endPos <= startPos {
		return
	}
	if startPos < 0 {
		startPos = 0
	}
	if endPos > c.Cfg.MaxSeqLen {
		endPos = c.Cfg.MaxSeqLen
	}
	p0 := startPos / QuestPageSize
	p1 := (endPos - 1) / QuestPageSize
	for p := p0; p <= p1; p++ {
		c.RebuildQuestPage(p, endPos)
	}
}

type questPageHeapItem struct {
	score float32
	page  int32
}

// SelectQuestPages selects up to budgetPages page indices for (layer, kvHead) using
// NEON Quest upper-bound scoring, always keeping sink page 0 and the last QuestLocalPages
// recent pages, and sorting selected page IDs ascending for sequential DRAM streaming!
// Strictly 0 heap allocations!
func (c *Cache) SelectQuestPages(
	layer, kvHead, seqLen int, qHead []float32, scale float32,
	scoreScratch []float32, outPages []int32,
) int {
	nPages := (seqLen + QuestPageSize - 1) / QuestPageSize
	budgetPages := (c.Cfg.QuestBudget + QuestPageSize - 1) / QuestPageSize
	minPages := QuestSinkPages + QuestLocalPages + 2
	if budgetPages < minPages {
		budgetPages = minPages
	}
	if nPages <= budgetPages {
		for p := 0; p < nPages; p++ {
			outPages[p] = int32(p)
		}
		return nPages
	}

	aIdx := c.QuestAnchorIdx(layer)
	if aIdx < 0 {
		for p := 0; p < nPages; p++ {
			outPages[p] = int32(p)
		}
		return nPages
	}

	localStart := nPages - QuestLocalPages
	midStart := QuestSinkPages
	midCount := localStart - midStart
	kMid := budgetPages - QuestSinkPages - QuestLocalPages
	if kMid > questMaxStackHeap {
		kMid = questMaxStackHeap
	}
	if kMid > midCount {
		kMid = midCount
	}

	// Score all middle candidate pages [midStart .. localStart) via NEON QuestPageScoresF32!
	headDim := c.Cfg.HeadDim
	baseOff := (aIdx*c.questMaxPages+midStart)*c.KVDim + kvHead*headDim
	kernel.QuestPageScoresF32(
		qHead,
		c.questKMin[baseOff:], c.questKMax[baseOff:],
		c.KVDim, headDim, midCount, scale, scoreScratch[:midCount],
	)

	// Stack-allocated min-heap of size kMid (0 allocs!)
	var heap [questMaxStackHeap]questPageHeapItem
	hSize := 0
	for i := 0; i < midCount; i++ {
		sc := scoreScratch[i]
		pg := int32(midStart + i)
		if hSize < kMid {
			heap[hSize] = questPageHeapItem{score: sc, page: pg}
			// Sift up
			cur := hSize
			hSize++
			for cur > 0 {
				par := (cur - 1) / 2
				if heap[par].score <= heap[cur].score {
					break
				}
				heap[par], heap[cur] = heap[cur], heap[par]
				cur = par
			}
		} else if sc > heap[0].score {
			heap[0] = questPageHeapItem{score: sc, page: pg}
			// Sift down
			cur := 0
			for {
				l := 2*cur + 1
				if l >= hSize {
					break
				}
				smallest := l
				r := l + 1
				if r < hSize && heap[r].score < heap[l].score {
					smallest = r
				}
				if heap[cur].score <= heap[smallest].score {
					break
				}
				heap[cur], heap[smallest] = heap[smallest], heap[cur]
				cur = smallest
			}
		}
	}

	// Assemble sorted page list: [0..QuestSinkPages) + sorted top-kMid + [localStart..nPages)
	nSel := 0
	for p := 0; p < QuestSinkPages; p++ {
		outPages[nSel] = int32(p)
		nSel++
	}
	midOutStart := nSel
	for i := 0; i < hSize; i++ {
		outPages[nSel] = heap[i].page
		nSel++
	}
	// Insertion sort middle pages ascending for sequential hardware prefetching!
	for i := midOutStart + 1; i < nSel; i++ {
		v := outPages[i]
		j := i - 1
		for j >= midOutStart && outPages[j] > v {
			outPages[j+1] = outPages[j]
			j--
		}
		outPages[j+1] = v
	}
	for p := localStart; p < nPages; p++ {
		outPages[nSel] = int32(p)
		nSel++
	}
	return nSel
}

// ComputeScoresPages computes exact attention scores ONLY over the selected 16-token pages,
// hoisting Q quantization / FP16 conversion / TurboQuant-4 FWHT32 ONCE across all pages (0 allocs!).
// Returns the total number of token scores written contiguously into dst[:totalToks].
func (c *Cache) ComputeScoresPages(
	layer, kvHead int, pages []int32, seqLen int,
	qHead []float32, scale, softCap float32, dst []float32,
) int {
	headDim := c.Cfg.HeadDim
	outPos := 0

	switch c.Cfg.DType {
	case DTypeQ8_0:
		headBytes := (headDim / 32) * Q8KVBlockBytes
		stride := c.rowBytes
		layerBase := layer * c.Cfg.MaxSeqLen * stride
		var qQ8Buf [8 * 36]byte
		var qQ8 []byte
		if headDim <= 256 && headDim%32 == 0 {
			qQ8 = qQ8Buf[:(headDim/32)*36]
			kernel.QuantizeQ8KVRow(qHead[:headDim], qQ8)
		}
		for _, pg := range pages {
			pStart := int(pg) * QuestPageSize
			if pStart >= seqLen {
				continue
			}
			pEnd := pStart + QuestPageSize
			if pEnd > seqLen {
				pEnd = seqLen
			}
			cnt := pEnd - pStart
			off := layerBase + pStart*stride + kvHead*headBytes
			kernel.ScoresQ8KVPreQuant(qHead, qQ8, c.kQ8[off:], stride, headDim, cnt, scale, dst[outPos:])
			outPos += cnt
		}

	case DTypeF16:
		stride := c.KVDim
		layerBase := layer * c.Cfg.MaxSeqLen * stride
		var qF16Buf [256]uint16
		var qF16 []uint16
		if headDim <= 256 && headDim%8 == 0 {
			qF16 = qF16Buf[:headDim]
			kernel.F32ToF16Slice(qHead[:headDim], qF16)
		}
		for _, pg := range pages {
			pStart := int(pg) * QuestPageSize
			if pStart >= seqLen {
				continue
			}
			pEnd := pStart + QuestPageSize
			if pEnd > seqLen {
				pEnd = seqLen
			}
			cnt := pEnd - pStart
			off := layerBase + pStart*stride + kvHead*headDim
			kernel.ScoresF16KVPreConv(qHead, qF16, c.kF16[off:], stride, headDim, cnt, scale, dst[outPos:])
			outPos += cnt
		}

	case DTypeTurbo4:
		sinks := c.Cfg.SinkTokens
		if len(c.kSinkF16) == 0 {
			sinks = 0
		}
		edge := c.turbo4EdgeSlot(layer)
		var qQ8Buf [8 * 36]byte
		var qQ8 []byte
		var qRotBuf [256]float32
		var qRot []float32
		if edge >= 0 {
			if headDim <= 256 && headDim%32 == 0 {
				qQ8 = qQ8Buf[:(headDim/32)*36]
				kernel.QuantizeQ8KVRow(qHead[:headDim], qQ8)
			}
		} else {
			qRot = qRotBuf[:headDim]
			kernel.Turbo4ForwardRotate(qRot, qHead)
		}
		for _, pg := range pages {
			pStart := int(pg) * QuestPageSize
			if pStart >= seqLen {
				continue
			}
			pEnd := pStart + QuestPageSize
			if pEnd > seqLen {
				pEnd = seqLen
			}
			cur := pStart
			if cur < sinks {
				sEnd := sinks
				if pEnd < sEnd {
					sEnd = pEnd
				}
				for pos := cur; pos < sEnd; pos++ {
					sOff := (layer*sinks+pos)*c.KVDim + kvHead*headDim
					dst[outPos] = kernel.DotF16F32(qHead, c.kSinkF16[sOff:sOff+headDim]) * scale
					outPos++
				}
				cur = sEnd
			}
			if cur >= pEnd {
				continue
			}
			cnt := pEnd - cur
			if edge >= 0 {
				headBytes := (headDim / 32) * Q8KVBlockBytes
				off := (edge*c.Cfg.MaxSeqLen+cur)*c.q8RowB + kvHead*headBytes
				kernel.ScoresQ8KVPreQuant(qHead, qQ8, c.kEdgeQ8[off:], c.q8RowB, headDim, cnt, scale, dst[outPos:])
			} else {
				headBytes := (headDim / 32) * Turbo4KVBlockBytes
				off := (layer*c.Cfg.MaxSeqLen+cur)*c.rowBytes + kvHead*headBytes
				kernel.ScoresTurbo4KV(qRot, c.kQ8[off:], c.rowBytes, headDim, cnt, scale, dst[outPos:])
			}
			outPos += cnt
		}

	default:
		stride := c.KVDim
		layerBase := layer * c.Cfg.MaxSeqLen * stride
		kF32 := c.kF32
		for _, pg := range pages {
			pStart := int(pg) * QuestPageSize
			if pStart >= seqLen {
				continue
			}
			pEnd := pStart + QuestPageSize
			if pEnd > seqLen {
				pEnd = seqLen
			}
			off := layerBase + pStart*stride + kvHead*headDim
			for pos := pStart; pos < pEnd; pos++ {
				dst[outPos] = kernel.DotF32(qHead, kF32[off:off+headDim]) * scale
				outPos++
				off += stride
			}
		}
	}

	if softCap > 0 && outPos > 0 {
		kernel.SoftCapF32(dst[:outPos], softCap)
	}
	return outPos
}

// WeightedSumVPages accumulates V ONLY across the selected 16-token pages (0 allocs!).
// For TurboQuant-4, accumulates all non-sink pages in Hadamard-rotated space, applies IFWHT32
// ONCE, and then adds exact FP16 sink values in unrotated space!
func (c *Cache) WeightedSumVPages(
	layer, kvHead int, pages []int32, seqLen int,
	probs []float32, outHead []float32,
) {
	headDim := c.Cfg.HeadDim
	clear(outHead)
	inPos := 0

	switch c.Cfg.DType {
	case DTypeQ8_0:
		headBytes := (headDim / 32) * Q8KVBlockBytes
		stride := c.rowBytes
		layerBase := layer * c.Cfg.MaxSeqLen * stride
		for _, pg := range pages {
			pStart := int(pg) * QuestPageSize
			if pStart >= seqLen {
				continue
			}
			pEnd := pStart + QuestPageSize
			if pEnd > seqLen {
				pEnd = seqLen
			}
			cnt := pEnd - pStart
			off := layerBase + pStart*stride + kvHead*headBytes
			kernel.WeightedSumQ8KV(probs[inPos:], c.vQ8[off:], stride, headDim, cnt, outHead)
			inPos += cnt
		}

	case DTypeF16:
		stride := c.KVDim
		layerBase := layer * c.Cfg.MaxSeqLen * stride
		for _, pg := range pages {
			pStart := int(pg) * QuestPageSize
			if pStart >= seqLen {
				continue
			}
			pEnd := pStart + QuestPageSize
			if pEnd > seqLen {
				pEnd = seqLen
			}
			cnt := pEnd - pStart
			off := layerBase + pStart*stride + kvHead*headDim
			kernel.WeightedSumF16KV(probs[inPos:], c.vF16[off:], stride, headDim, cnt, outHead)
			inPos += cnt
		}

	case DTypeTurbo4:
		sinks := c.Cfg.SinkTokens
		if len(c.vSinkF16) == 0 {
			sinks = 0
		}
		edge := c.turbo4EdgeSlot(layer)
		// First pass: accumulate all non-sink pages (in rotated space if non-edge!)
		var sinkProbs [16]float32
		sinkCount := 0
		hasRotated := false
		for _, pg := range pages {
			pStart := int(pg) * QuestPageSize
			if pStart >= seqLen {
				continue
			}
			pEnd := pStart + QuestPageSize
			if pEnd > seqLen {
				pEnd = seqLen
			}
			cur := pStart
			if cur < sinks {
				sEnd := sinks
				if pEnd < sEnd {
					sEnd = pEnd
				}
				for pos := cur; pos < sEnd; pos++ {
					if pos < len(sinkProbs) {
						sinkProbs[pos] = probs[inPos]
						if pos+1 > sinkCount {
							sinkCount = pos + 1
						}
					}
					inPos++
				}
				cur = sEnd
			}
			if cur >= pEnd {
				continue
			}
			cnt := pEnd - cur
			if edge >= 0 {
				headBytes := (headDim / 32) * Q8KVBlockBytes
				off := (edge*c.Cfg.MaxSeqLen+cur)*c.q8RowB + kvHead*headBytes
				kernel.WeightedSumQ8KV(probs[inPos:], c.vEdgeQ8[off:], c.q8RowB, headDim, cnt, outHead)
			} else {
				headBytes := (headDim / 32) * Turbo4KVBlockBytes
				off := (layer*c.Cfg.MaxSeqLen+cur)*c.rowBytes + kvHead*headBytes
				kernel.WeightedSumTurbo4KV(probs[inPos:], c.vQ8[off:], c.rowBytes, headDim, cnt, outHead)
				hasRotated = true
			}
			inPos += cnt
		}
		if hasRotated {
			kernel.Turbo4InverseRotate(outHead)
		}
		for pos := 0; pos < sinkCount; pos++ {
			a := sinkProbs[pos]
			if a != 0 {
				sOff := (layer*sinks+pos)*c.KVDim + kvHead*headDim
				kernel.AxpyF16(outHead, c.vSinkF16[sOff:sOff+headDim], a)
			}
		}

	default:
		stride := c.KVDim
		layerBase := layer * c.Cfg.MaxSeqLen * stride
		vF32 := c.vF32
		for _, pg := range pages {
			pStart := int(pg) * QuestPageSize
			if pStart >= seqLen {
				continue
			}
			pEnd := pStart + QuestPageSize
			if pEnd > seqLen {
				pEnd = seqLen
			}
			off := layerBase + pStart*stride + kvHead*headDim
			for pos := pStart; pos < pEnd; pos++ {
				if a := probs[inPos]; a != 0 {
					kernel.AxpyF32(outHead, vF32[off:off+headDim], a)
				}
				inPos++
				off += stride
			}
		}
	}
}
