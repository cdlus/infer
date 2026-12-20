package kvcache

import (
	"fmt"

	"github.com/cdlus/infer/internal/arena"
	"github.com/cdlus/infer/internal/kernel"
)

// PageBlockSize is the fixed number of tokens stored in each physical KV page.
// 16 tokens x 64-128 headDim x 2B (F16) = 2-4 KiB per head-block -> streams contiguously from L1d!
const PageBlockSize = 16

// PagedConfig configures a zero-allocation, arena-backed PagedAttention KV block pool.
type PagedConfig struct {
	NLayers   int
	NumBlocks int // Total physical KV blocks (capacity = NumBlocks * PageBlockSize tokens)
	NKVHeads  int
	HeadDim   int
	DType     DType // DTypeF16 (recommended) or DTypeF32
}

// PagedStats tracks live physical KV block utilization with 0 allocations.
type PagedStats struct {
	TotalBlocks int
	UsedBlocks  int
	FreeBlocks  int
	SharedRefs  int // Total active reference-counted block mappings across all sequences + Radix cache
	BytesTotal  int
}

// PagedPool manages fixed-size physical KV pages carved once from a 64B-aligned Arena.
// Physical layout is HEAD-FIRST inside each block:
//
//	[blockID][layer][kvHead][slotInBlock (0..15)][headDim]
//
// so all 16 tokens for any (layer, kvHead) within a page are 100% contiguous in L1 cache!
// Reference counting enables zero-copy Copy-On-Write prefix sharing across concurrent sequences
// and RadixAttention prefix-tree caching with strictly 0 runtime heap allocations.
type PagedPool struct {
	Cfg   PagedConfig
	Arena *arena.Arena

	headBlockElems  int // PageBlockSize * HeadDim
	layerBlockElems int // NKVHeads * PageBlockSize * HeadDim
	blockElems      int // NLayers * NKVHeads * PageBlockSize * HeadDim

	// Backing KV tensors (only one precision pair allocated)
	kF16 []uint16
	vF16 []uint16
	kF32 []float32
	vF32 []float32

	// Pre-allocated O(1) free-list stack & reference counts (0 runtime allocs)
	refCount []int32
	freeList []int32
	freeTop  int
}

// PagedRequiredBytes returns the exact arena byte capacity needed for a PagedPool.
func PagedRequiredBytes(cfg PagedConfig) int {
	dt := cfg.DType
	if dt != DTypeF32 {
		dt = DTypeF16
	}
	blockElems := cfg.NLayers * cfg.NKVHeads * PageBlockSize * cfg.HeadDim
	kvBytes := cfg.NumBlocks * blockElems * dt.ElemBytes() * 2
	metaBytes := cfg.NumBlocks*8 + 4096
	return kvBytes + metaBytes
}

// NewPagedPool allocates a self-contained, zero-allocation PagedPool from a single Arena.
func NewPagedPool(cfg PagedConfig) (*PagedPool, error) {
	if cfg.NLayers <= 0 || cfg.NumBlocks <= 0 || cfg.NKVHeads <= 0 || cfg.HeadDim <= 0 {
		return nil, fmt.Errorf("kvcache: invalid PagedConfig %+v", cfg)
	}
	if cfg.DType != DTypeF32 {
		cfg.DType = DTypeF16
	}
	a := arena.New(PagedRequiredBytes(cfg))
	headBlockElems := PageBlockSize * cfg.HeadDim
	layerBlockElems := cfg.NKVHeads * headBlockElems
	blockElems := cfg.NLayers * layerBlockElems
	totalElems := cfg.NumBlocks * blockElems

	p := &PagedPool{
		Cfg:             cfg,
		Arena:           a,
		headBlockElems:  headBlockElems,
		layerBlockElems: layerBlockElems,
		blockElems:      blockElems,
		refCount:        arena.AllocSlice[int32](a, cfg.NumBlocks),
		freeList:        arena.AllocSlice[int32](a, cfg.NumBlocks),
		freeTop:         cfg.NumBlocks,
	}
	// Push blocks in reverse so block 0 is allocated first.
	for i := 0; i < cfg.NumBlocks; i++ {
		p.freeList[i] = int32(cfg.NumBlocks - 1 - i)
	}
	if cfg.DType == DTypeF32 {
		p.kF32 = a.AllocFloat32(totalElems)
		p.vF32 = a.AllocFloat32(totalElems)
	} else {
		p.kF16 = a.AllocUint16(totalElems)
		p.vF16 = a.AllocUint16(totalElems)
	}
	return p, nil
}

// FreeBlocks returns the number of unallocated physical KV blocks immediately available.
func (p *PagedPool) FreeBlocks() int { return p.freeTop }

// TotalBlocks returns the total number of physical KV blocks in the pool.
func (p *PagedPool) TotalBlocks() int { return p.Cfg.NumBlocks }

// Stats returns a zero-allocation snapshot of pool utilization.
func (p *PagedPool) Stats() PagedStats {
	refs := 0
	for _, r := range p.refCount {
		refs += int(r)
	}
	return PagedStats{
		TotalBlocks: p.Cfg.NumBlocks,
		UsedBlocks:  p.Cfg.NumBlocks - p.freeTop,
		FreeBlocks:  p.freeTop,
		SharedRefs:  refs,
		BytesTotal:  p.Arena.Capacity(),
	}
}

// AllocBlock pops a free physical block from the stack with RefCount=1 (O(1), 0 allocs).
func (p *PagedPool) AllocBlock() (int32, bool) {
	if p.freeTop <= 0 {
		return -1, false
	}
	p.freeTop--
	id := p.freeList[p.freeTop]
	p.refCount[id] = 1
	return id, true
}

// IncRef increments the reference count of an already-allocated physical block (0 allocs).
func (p *PagedPool) IncRef(blockID int32) {
	if blockID < 0 || int(blockID) >= p.Cfg.NumBlocks {
		return
	}
	p.refCount[blockID]++
}

// DecRef decrements the reference count of blockID, returning it to the free list when it reaches 0 (0 allocs).
func (p *PagedPool) DecRef(blockID int32) {
	if blockID < 0 || int(blockID) >= p.Cfg.NumBlocks {
		return
	}
	if p.refCount[blockID] <= 0 {
		return
	}
	p.refCount[blockID]--
	if p.refCount[blockID] == 0 {
		p.freeList[p.freeTop] = blockID
		p.freeTop++
	}
}

// RefCount returns the current reference count of a physical block.
func (p *PagedPool) RefCount(blockID int32) int32 {
	if blockID < 0 || int(blockID) >= p.Cfg.NumBlocks {
		return 0
	}
	return p.refCount[blockID]
}

// CloneBlock performs Copy-On-Write duplication of srcID into a newly allocated physical block (0 allocs).
func (p *PagedPool) CloneBlock(srcID int32) (int32, bool) {
	dstID, ok := p.AllocBlock()
	if !ok {
		return -1, false
	}
	srcOff := int(srcID) * p.blockElems
	dstOff := int(dstID) * p.blockElems
	if p.Cfg.DType == DTypeF32 {
		copy(p.kF32[dstOff:dstOff+p.blockElems], p.kF32[srcOff:srcOff+p.blockElems])
		copy(p.vF32[dstOff:dstOff+p.blockElems], p.vF32[srcOff:srcOff+p.blockElems])
	} else {
		copy(p.kF16[dstOff:dstOff+p.blockElems], p.kF16[srcOff:srcOff+p.blockElems])
		copy(p.vF16[dstOff:dstOff+p.blockElems], p.vF16[srcOff:srcOff+p.blockElems])
	}
	return dstID, true
}

// StoreToken writes one token's K and V vectors (each length NKVHeads*HeadDim) into
// (blockID, slotInBlock) for the given KV layer using head-first contiguous block layout (0 allocs).
func (p *PagedPool) StoreToken(blockID int32, slotInBlock, layer int, k, v []float32) {
	nKV := p.Cfg.NKVHeads
	hd := p.Cfg.HeadDim
	base := int(blockID)*p.blockElems + layer*p.layerBlockElems + slotInBlock*hd
	if p.Cfg.DType == DTypeF32 {
		for h := 0; h < nKV; h++ {
			off := base + h*p.headBlockElems
			hOff := h * hd
			copy(p.kF32[off:off+hd], k[hOff:hOff+hd])
			copy(p.vF32[off:off+hd], v[hOff:hOff+hd])
		}
		return
	}
	for h := 0; h < nKV; h++ {
		off := base + h*p.headBlockElems
		hOff := h * hd
		kernel.F32ToF16Slice(k[hOff:hOff+hd], p.kF16[off:off+hd])
		kernel.F32ToF16Slice(v[hOff:hOff+hd], p.vF16[off:off+hd])
	}
}

// KeyHeadBlockF16 returns the contiguous [PageBlockSize * HeadDim] FP16 K slice for (blockID, layer, kvHead).
func (p *PagedPool) KeyHeadBlockF16(blockID int32, layer, kvHead int) []uint16 {
	off := int(blockID)*p.blockElems + layer*p.layerBlockElems + kvHead*p.headBlockElems
	return p.kF16[off : off+p.headBlockElems]
}

// ValHeadBlockF16 returns the contiguous [PageBlockSize * HeadDim] FP16 V slice for (blockID, layer, kvHead).
func (p *PagedPool) ValHeadBlockF16(blockID int32, layer, kvHead int) []uint16 {
	off := int(blockID)*p.blockElems + layer*p.layerBlockElems + kvHead*p.headBlockElems
	return p.vF16[off : off+p.headBlockElems]
}

// KeyHeadBlockF32 returns the contiguous [PageBlockSize * HeadDim] FP32 K slice for (blockID, layer, kvHead).
func (p *PagedPool) KeyHeadBlockF32(blockID int32, layer, kvHead int) []float32 {
	off := int(blockID)*p.blockElems + layer*p.layerBlockElems + kvHead*p.headBlockElems
	return p.kF32[off : off+p.headBlockElems]
}

// ValHeadBlockF32 returns the contiguous [PageBlockSize * HeadDim] FP32 V slice for (blockID, layer, kvHead).
func (p *PagedPool) ValHeadBlockF32(blockID int32, layer, kvHead int) []float32 {
	off := int(blockID)*p.blockElems + layer*p.layerBlockElems + kvHead*p.headBlockElems
	return p.vF32[off : off+p.headBlockElems]
}

// AttentionHeadPaged computes single-head GQA attention for query qHead across a sequence's
// logical-to-physical blockTable up to seqLen tokens (inclusive of the current token at seqLen-1).
// Exploits head-first contiguous 16-token blocks for sequential L1 cache streaming! Strictly 0 allocs.
func (p *PagedPool) AttentionHeadPaged(
	layer, kvHead int,
	blockTable []int32,
	seqLen int,
	qHead []float32,
	scale float32,
	softCap float32,
	slidingWindow int,
	scores []float32,
	outHead []float32,
) {
	hd := p.Cfg.HeadDim
	startPos := 0
	if slidingWindow > 0 && seqLen > slidingWindow {
		startPos = seqLen - slidingWindow
	}
	nAttn := seqLen - startPos
	if nAttn <= 0 {
		for i := range outHead[:hd] {
			outHead[i] = 0
		}
		return
	}

	att := scores[:nAttn]
	startBlk := startPos / PageBlockSize
	endBlk := (seqLen - 1) / PageBlockSize

	if p.Cfg.DType == DTypeF32 {
		idx := 0
		for b := startBlk; b <= endBlk; b++ {
			blkID := blockTable[b]
			kBlk := p.KeyHeadBlockF32(blkID, layer, kvHead)
			lo := 0
			if b == startBlk {
				lo = startPos % PageBlockSize
			}
			hi := PageBlockSize
			if b == endBlk {
				hi = ((seqLen - 1) % PageBlockSize) + 1
			}
			for t := lo; t < hi; t++ {
				s := kernel.DotF32(qHead, kBlk[t*hd:(t+1)*hd]) * scale
				if softCap > 0 {
					s = softCap * kernel.FastTanhF32(s/softCap)
				}
				att[idx] = s
				idx++
			}
		}
		kernel.SoftmaxF32(att)
		for i := range outHead[:hd] {
			outHead[i] = 0
		}
		idx = 0
		for b := startBlk; b <= endBlk; b++ {
			blkID := blockTable[b]
			vBlk := p.ValHeadBlockF32(blkID, layer, kvHead)
			lo := 0
			if b == startBlk {
				lo = startPos % PageBlockSize
			}
			hi := PageBlockSize
			if b == endBlk {
				hi = ((seqLen - 1) % PageBlockSize) + 1
			}
			for t := lo; t < hi; t++ {
				w := att[idx]
				idx++
				if w > 1e-9 {
					kernel.AxpyF32(outHead, vBlk[t*hd:(t+1)*hd], w)
				}
			}
		}
		return
	}

	// DTypeF16 fast path: contiguous 16-token head-first blocks!
	idx := 0
	for b := startBlk; b <= endBlk; b++ {
		blkID := blockTable[b]
		kBlk := p.KeyHeadBlockF16(blkID, layer, kvHead)
		lo := 0
		if b == startBlk {
			lo = startPos % PageBlockSize
		}
		hi := PageBlockSize
		if b == endBlk {
			hi = ((seqLen - 1) % PageBlockSize) + 1
		}
		for t := lo; t < hi; t++ {
			s := kernel.DotF16F32(qHead, kBlk[t*hd:(t+1)*hd]) * scale
			if softCap > 0 {
				s = softCap * kernel.FastTanhF32(s/softCap)
			}
			att[idx] = s
			idx++
		}
	}
	kernel.SoftmaxF32(att)
	for i := range outHead[:hd] {
		outHead[i] = 0
	}
	idx = 0
	for b := startBlk; b <= endBlk; b++ {
		blkID := blockTable[b]
		vBlk := p.ValHeadBlockF16(blkID, layer, kvHead)
		lo := 0
		if b == startBlk {
			lo = startPos % PageBlockSize
		}
		hi := PageBlockSize
		if b == endBlk {
			hi = ((seqLen - 1) % PageBlockSize) + 1
		}
		for t := lo; t < hi; t++ {
			w := att[idx]
			idx++
			if w > 1e-9 {
				kernel.AxpyF16(outHead, vBlk[t*hd:(t+1)*hd], w)
			}
		}
	}
}
