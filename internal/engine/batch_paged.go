package engine

import (
	"unsafe"

	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
)

// PagedTokenInput describes a single token inside a continuous-batching step (either a
// chunked-prefill token or a decode token from any active sequence).
type PagedTokenInput struct {
	TokenID    int       // Input token ID
	Pos        int       // Logical position within its sequence (RoPE pos; causal attend len = Pos+1)
	BlockTable []int32   // Sequence's logical-to-physical KV page table
	WriteBlock int32     // Physical blockID = BlockTable[Pos / PageBlockSize]
	WriteSlot  int       // Slot inside block = Pos % PageBlockSize
	WantLogits bool      // If true, compute and write final vocab logits into OutLogits
	OutLogits  []float32 // Caller-owned [VocabSize] buffer when WantLogits == true
}

// pagedBatchTask holds pre-allocated zero-escape dispatch state for ForwardBatchPaged (0 allocs).
type pagedBatchTask struct {
	pool     *kvcache.PagedPool
	reqs     []PagedTokenInput
	nActive  int // actual active tokens in this chunk (<= pbMax)
	B        int // padded to multiple of 4 (G*4)
	G        int
	layer    int
	kvLayer  int
	qBuf     []float32
	kBuf     []float32
	vBuf     []float32
	lmCount  int
	lmG      int
	lmIdx    [prefillBatchMax]int
	lmOut    [prefillBatchMax][]float32
	singleBT []int32
	singleSL int
}

// CanPagedBatch reports whether this engine supports multi-token 4xB panel GEMMs in ForwardBatchPaged.
func (e *Engine) CanPagedBatch() bool {
	return e.Plan.Spec.NumConvLayers == 0 && e.canBatchPrefillLarge()
}

// ForwardBatchPaged executes a continuous-batching step of N tokens (arbitrary mix of chunked
// prefill tokens and multi-sequence decode tokens) against a shared PagedPool!
//
//   - N == 1: executes the lowest-latency B=1 MatVec path with PagedKV attention.
//   - N >= 2: runs ALL linear projections (QKV, AttnO, Fused Gate+Up+SwiGLU, FFNDown, AND batched
//     LMHead!) via L1-tiled 4xB SMMLA / F16 panel GEMMs — reading model weights ONCE for all N
//     tokens simultaneously!
//   - Strictly 0 runtime heap allocations!
func (e *Engine) ForwardBatchPaged(pool *kvcache.PagedPool, reqs []PagedTokenInput) {
	n := len(reqs)
	if n == 0 || pool == nil {
		return
	}
	if n == 1 || !e.CanPagedBatch() {
		for i := 0; i < n; i++ {
			e.forwardSinglePaged(pool, &reqs[i])
		}
		return
	}
	// Process in chunks of up to e.pbMax tokens (typically 256)
	for off := 0; off < n; off += e.pbMax {
		end := off + e.pbMax
		if end > n {
			end = n
		}
		e.forwardBatchPagedChunk(pool, reqs[off:end])
	}
}

// forwardSinglePaged executes a single token at B=1 speed using PagedPool KV storage (0 allocs).
func (e *Engine) forwardSinglePaged(pool *kvcache.PagedPool, req *PagedTokenInput) {
	plan := e.Plan
	tok := req.TokenID
	if tok < 0 || tok >= plan.VocabSize {
		tok = 0
	}
	pos := req.Pos
	if pos < 0 {
		pos = 0
	}
	if pos >= plan.MaxSeqLen {
		pos = plan.MaxSeqLen - 1
	}

	// 1. Token Embedding
	emb := &plan.TokenEmbd
	rowOff := tok * emb.RowBytes
	kernel.DequantizeRow(emb.Type, emb.Data[rowOff:rowOff+emb.RowBytes], e.x)
	if plan.Spec.EmbedScale != 0 && plan.Spec.EmbedScale != 1.0 {
		kernel.ScaleF32(e.x, e.x, plan.Spec.EmbedScale)
	}

	rotHalf := plan.RotDim / 2
	cosRowGlobal := e.ropeCos[pos*rotHalf : (pos+1)*rotHalf]
	sinRowGlobal := e.ropeSin[pos*rotHalf : (pos+1)*rotHalf]
	var cosRowSWA, sinRowSWA []float32
	if e.ropeCosSWA != nil {
		cosRowSWA = e.ropeCosSWA[pos*rotHalf : (pos+1)*rotHalf]
		sinRowSWA = e.ropeSinSWA[pos*rotHalf : (pos+1)*rotHalf]
	}

	pt := &e.pgTask
	pt.pool = pool
	pt.singleBT = req.BlockTable
	pt.singleSL = req.Pos + 1

	for l := 0; l < plan.NLayers; l++ {
		lp := &plan.Layers[l]
		kernel.RMSNormF32(e.xb, e.x, lp.AttnNorm, plan.RMSNormEps)

		var q80, q8k []byte
		if lp.QKVNeedQ8_0 {
			q80 = e.xQ8_0
			kernel.QuantizeQ8_0(e.xb, q80)
		}
		if lp.QKVNeedQ8_K {
			q8k = e.xQ8_K
			kernel.QuantizeQ8_K(e.xb, q8k)
		}
		kvL := lp.KVLayerIdx
		if lp.UseFusedQKV {
			lp.QKV.Execute(e.Pool, e.xb, q80, q8k, e.q, e.k, e.v)
		} else {
			lp.QOp.Execute(e.Pool, e.xb, selectQuant(lp.QOp.Recipe.Kernel.InputMode, q80, q8k), e.q, nil)
			lp.KOp.Execute(e.Pool, e.xb, selectQuant(lp.KOp.Recipe.Kernel.InputMode, q80, q8k), e.k, nil)
			lp.VOp.Execute(e.Pool, e.xb, selectQuant(lp.VOp.Recipe.Kernel.InputMode, q80, q8k), e.v, nil)
		}
		if lp.HasAttnGate {
			lp.AttnGateOp.Execute(e.Pool, e.xb, selectQuant(lp.AttnGateOp.Recipe.Kernel.InputMode, q80, q8k), e.attnGate, nil)
		}

		cosRow, sinRow := cosRowGlobal, sinRowGlobal
		if lp.UseSWARoPE && cosRowSWA != nil {
			cosRow, sinRow = cosRowSWA, sinRowSWA
		}
		if lp.QNorm != nil {
			kernel.RMSNormHeadsF32(e.q, plan.NHeads, plan.HeadDim, lp.QNorm, plan.RMSNormEps)
		}
		if lp.KNorm != nil {
			kernel.RMSNormHeadsF32(e.k, plan.NKVHeads, plan.HeadDim, lp.KNorm, plan.RMSNormEps)
		}
		kernel.RoPEF32(e.q, plan.NHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
		kernel.RoPEF32(e.k, plan.NKVHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
		pool.StoreToken(req.WriteBlock, req.WriteSlot, kvL, e.k, e.v)

		// Parallel multi-head Paged GQA attention
		e.attnLayer = l
		e.attnKVLayer = kvL
		if plan.AttnThreads <= 1 || e.Pool == nil || pt.singleSL < 4 {
			singlePagedAttnWorker(0, 1, unsafe.Pointer(e))
		} else {
			e.Pool.Run(plan.AttnThreads, singlePagedAttnWorker, unsafe.Pointer(e))
		}
		if lp.HasAttnGate {
			kernel.ApplyHeadGateF32(e.xb2, e.attnGate, plan.NHeads, plan.HeadDim)
		}

		q80, q8k = nil, nil
		if lp.AttnONeedQ8_0 {
			q80 = e.xQ8_0
			kernel.QuantizeQ8_0(e.xb2, q80)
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

		// FFN Sub-Block
		kernel.RMSNormF32(e.xb, e.x, lp.FFNNorm, plan.RMSNormEps)
		q80, q8k = nil, nil
		if lp.FFNNeedQ8_0 {
			q80 = e.xQ8_0
			kernel.QuantizeQ8_0(e.xb, q80)
		}
		if lp.FFNNeedQ8_K {
			q8k = e.xQ8_K
			kernel.QuantizeQ8_K(e.xb, q8k)
		}
		if lp.UseFusedSwiGLU {
			lp.SwiGLU.Execute(e.Pool, e.xb, q80, q8k, e.hb)
		} else {
			lp.GateOp.Execute(e.Pool, e.xb, selectQuant(lp.GateOp.Recipe.Kernel.InputMode, q80, q8k), e.hb, nil)
			lp.UpOp.Execute(e.Pool, e.xb, selectQuant(lp.UpOp.Recipe.Kernel.InputMode, q80, q8k), e.hb2, nil)
			if plan.Spec.UseGeGLU {
				kernel.GeLUGLUF32(e.hb, e.hb, e.hb2)
			} else {
				kernel.SwiGLUF32(e.hb, e.hb, e.hb2)
			}
		}
		q80, q8k = nil, nil
		if lp.FFNDownNeedQ8_0 {
			q80 = e.xQ8_0
			kernel.QuantizeQ8_0(e.hb, q80)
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

	if !req.WantLogits || len(req.OutLogits) < plan.VocabSize {
		return
	}
	kernel.RMSNormF32(e.xb, e.x, plan.OutputNorm, plan.RMSNormEps)
	var q80, q8k []byte
	if plan.LMNeedQ8_0 {
		q80 = e.xQ8_0
		kernel.QuantizeQ8_0(e.xb, q80)
	}
	if plan.LMNeedQ8_K {
		q8k = e.xQ8_K
		kernel.QuantizeQ8_K(e.xb, q8k)
	}
	plan.LMHeadOp.Execute(e.Pool, e.xb, selectQuant(plan.LMHeadOp.Recipe.Kernel.InputMode, q80, q8k), req.OutLogits[:plan.VocabSize], nil)
	if plan.Spec.FinalSoftCap > 0 {
		kernel.SoftCapF32(req.OutLogits[:plan.VocabSize], plan.Spec.FinalSoftCap)
	}
}

func singlePagedAttnWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	plan := e.Plan
	pt := &e.pgTask
	lp := &plan.Layers[e.attnLayer]
	nHeads := plan.NHeads
	headDim := plan.HeadDim
	kvMul := nHeads / plan.NKVHeads
	maxSeq := plan.MaxSeqLen

	hStart := (workerID * nHeads) / numWorkers
	hEnd := ((workerID + 1) * nHeads) / numWorkers
	for h := hStart; h < hEnd; h++ {
		kvH := h / kvMul
		qHead := e.q[h*headDim : (h+1)*headDim]
		outHead := e.xb2[h*headDim : (h+1)*headDim]
		scores := e.att[h*maxSeq : (h+1)*maxSeq]
		pt.pool.AttentionHeadPaged(e.attnKVLayer, kvH, pt.singleBT, pt.singleSL, qHead, e.attnScale, plan.Spec.AttnSoftCap, lp.SlidingWindow, scores, outHead)
	}
}

// =========================================================================
// Multi-Sequence Batched Paged Forward (4xB SMMLA / F16 Panel GEMM + Batched LMHead!)
// =========================================================================

func pbPagedEmbedWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	pt := &e.pgTask
	plan := e.Plan
	emb := &plan.TokenEmbd
	dim := plan.Dim
	stride := e.pbDimStride
	scale := plan.Spec.EmbedScale
	doScale := scale != 0 && scale != 1.0

	bStart := (workerID * pt.B) / numWorkers
	bEnd := ((workerID + 1) * pt.B) / numWorkers
	for b := bStart; b < bEnd; b++ {
		tok := 0
		if b < pt.nActive {
			tok = pt.reqs[b].TokenID
			if tok < 0 || tok >= plan.VocabSize {
				tok = 0
			}
		}
		dst := e.pbX[b*stride : b*stride+dim]
		rowOff := tok * emb.RowBytes
		kernel.DequantizeRow(emb.Type, emb.Data[rowOff:rowOff+emb.RowBytes], dst)
		if doScale {
			kernel.ScaleF32(dst, dst, scale)
		}
	}
}

func pbPagedRoPEStoreWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	pt := &e.pgTask
	t := &e.pbTask
	plan := e.Plan
	lp := t.lp
	rotHalf := t.rotHalf
	kvL := pt.kvLayer
	qDim := t.qDim
	kvDim := t.kvDim

	bStart := (workerID * pt.nActive) / numWorkers
	bEnd := ((workerID + 1) * pt.nActive) / numWorkers
	for b := bStart; b < bEnd; b++ {
		req := &pt.reqs[b]
		pos := req.Pos
		if pos < 0 {
			pos = 0
		}
		if pos >= plan.MaxSeqLen {
			pos = plan.MaxSeqLen - 1
		}
		cosRow := e.ropeCos[pos*rotHalf : (pos+1)*rotHalf]
		sinRow := e.ropeSin[pos*rotHalf : (pos+1)*rotHalf]
		if lp.UseSWARoPE && e.ropeCosSWA != nil {
			cosRow = e.ropeCosSWA[pos*rotHalf : (pos+1)*rotHalf]
			sinRow = e.ropeSinSWA[pos*rotHalf : (pos+1)*rotHalf]
		}
		qVec := pt.qBuf[b*e.pbQStride : b*e.pbQStride+qDim]
		kVec := pt.kBuf[b*e.pbKVStride : b*e.pbKVStride+kvDim]
		vVec := pt.vBuf[b*e.pbKVStride : b*e.pbKVStride+kvDim]
		if lp.QNorm != nil {
			kernel.RMSNormHeadsF32(qVec, plan.NHeads, plan.HeadDim, lp.QNorm, plan.RMSNormEps)
		}
		if lp.KNorm != nil {
			kernel.RMSNormHeadsF32(kVec, plan.NKVHeads, plan.HeadDim, lp.KNorm, plan.RMSNormEps)
		}
		kernel.RoPEF32(qVec, plan.NHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
		kernel.RoPEF32(kVec, plan.NKVHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
		pt.pool.StoreToken(req.WriteBlock, req.WriteSlot, kvL, kVec, vVec)
	}
}

// pbPagedAttnRangeWorker dynamically distributes (token, head) attention tasks across ALL cores!
func pbPagedAttnRangeWorker(workerID, start, end int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	pt := &e.pgTask
	plan := e.Plan
	lp := &plan.Layers[pt.layer]
	nHeads := plan.NHeads
	headDim := plan.HeadDim
	kvMul := nHeads / plan.NKVHeads
	kvL := pt.kvLayer
	scale := e.attnScale
	softCap := plan.Spec.AttnSoftCap
	win := lp.SlidingWindow
	maxSeq := plan.MaxSeqLen
	hasGate := lp.HasAttnGate

	scores := e.pbWorkerAtt[workerID*4*maxSeq : workerID*4*maxSeq+maxSeq]
	for idx := start; idx < end; idx++ {
		b := idx / nHeads
		h := idx % nHeads
		kvH := h / kvMul
		req := &pt.reqs[b]
		qHead := pt.qBuf[b*e.pbQStride+h*headDim : b*e.pbQStride+(h+1)*headDim]
		outHead := e.pbXB2[b*e.pbXB2Stride+h*headDim : b*e.pbXB2Stride+(h+1)*headDim]
		pt.pool.AttentionHeadPaged(kvL, kvH, req.BlockTable, req.Pos+1, qHead, scale, softCap, win, scores, outHead)
		if hasGate {
			g := kernel.SigmoidF32(e.pbAttnGate[b*nHeads+h])
			kernel.ScaleF32(outHead, outHead, g)
		}
	}
}

// pbPagedLMNormPackWorker normalizes final hidden states for all WantLogits tokens and packs quads
// so LMHead reads its huge vocab weight matrix ONCE across all concurrent decode streams!
func pbPagedLMNormPackWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	pt := &e.pgTask
	plan := e.Plan
	dim := plan.Dim
	dimS := e.pbDimStride
	eps := plan.RMSNormEps
	nBlocks := dim / 32
	qStride := nBlocks * kernel.SMMLA4BlockBytes
	f32QStride := nBlocks * 128
	bf16QStride := nBlocks * kernel.BF16QuadBlockBytes

	gStart := (workerID * pt.lmG) / numWorkers
	gEnd := ((workerID + 1) * pt.lmG) / numWorkers
	for g := gStart; g < gEnd; g++ {
		b0 := g * 4
		for j := 0; j < 4; j++ {
			li := b0 + j
			srcIdx := pt.lmIdx[0]
			if li < pt.lmCount {
				srcIdx = pt.lmIdx[li]
			}
			srcX := e.pbX[srcIdx*dimS : srcIdx*dimS+dim]
			dstXB := e.pbXB[li*dimS : li*dimS+dim]
			kernel.RMSNormF32(dstXB, srcX, plan.OutputNorm, eps)
		}
		p0 := e.pbXB[(b0+0)*dimS : (b0+0)*dimS+dim]
		p1 := e.pbXB[(b0+1)*dimS : (b0+1)*dimS+dim]
		p2 := e.pbXB[(b0+2)*dimS : (b0+2)*dimS+dim]
		p3 := e.pbXB[(b0+3)*dimS : (b0+3)*dimS+dim]
		if e.hasQuantWeights {
			kernel.QuantizeAndPackSMMLA4(p0, p1, p2, p3, e.pbSMMLA[g*qStride:(g+1)*qStride], nBlocks)
		}
		if e.hasF16Weights {
			kernel.PackF32QuadTransposed(p0, p1, p2, p3, e.pbF32Quad[g*f32QStride:(g+1)*f32QStride], nBlocks)
		}
		if e.hasBF16Weights {
			kernel.PackBF16Quad(p0, p1, p2, p3, e.pbBF16Quad[g*bf16QStride:(g+1)*bf16QStride], nBlocks)
		}
	}
}

// pbPagedLMHeadRangeWorker computes 4-row vocab strips across ALL WantLogits sequences in ONE
// DRAM pass over LMHead weights (cuts Qwen3-0.6B's 158 MiB LMHead bandwidth by 8x at B=8!).
func pbPagedLMHeadRangeWorker(workerID, startStrip, endStrip int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	pt := &e.pgTask
	w := e.Plan.LMHeadOp.Weight
	bias := e.Plan.LMHeadOp.Bias
	start, end := startStrip*4, endStrip*4
	if start >= end {
		return
	}
	nBlocks := w.Cols / 32
	G := pt.lmG
	lmCount := pt.lmCount
	rb := w.RowBytes
	qStride := nBlocks * kernel.SMMLA4BlockBytes
	f32QStride := nBlocks * 128
	bf16QStride := nBlocks * kernel.BF16QuadBlockBytes
	isF16 := w.Type == gguf.TypeF16
	isBF16 := w.Type == gguf.TypeBF16
	wStep := prefillMaxPanels * e.pbPanelStep
	panels := e.pbWPanels[workerID*wStep : (workerID+1)*wStep]
	hasBias := bias != nil

	maxP, gTile := panelTileForK(nBlocks)
	if isF16 {
		maxP, gTile = 2, 4
	} else if isBF16 {
		if nBlocks <= 40 {
			maxP, gTile = 4, 8
		} else {
			maxP, gTile = 2, 4
		}
	}
	if maxP > prefillMaxPanels {
		maxP = prefillMaxPanels
	}
	if gTile > 8 {
		gTile = 8
	}
	var tmp [32 * 4]float32
	var tmp2 [32 * 4]float32

	for r0 := start; r0 < end; {
		np := (end - r0) / 4
		if np <= 0 {
			break
		}
		if np > maxP {
			np = maxP
		}
		var kind kernel.PanelKind
		for p := 0; p < np; p++ {
			rr := r0 + p*4
			kind = kernel.Unpack4RowsToPanelAt(w.Type, w.Data, rr, rb, panels[p*e.pbPanelStep:], nBlocks)
		}
		for g0 := 0; g0 < G; g0 += gTile {
			nq := gTile
			if g0+nq > G {
				nq = G - g0
			}
			b0 := g0 * 4
			nToks := nq * 4
			if b0+nToks > lmCount {
				nToks = lmCount - b0
			}
			if nToks <= 0 {
				break
			}
			for p := 0; p < np; {
				r := r0 + p*4
				if kind == kernel.PanelBF16 && p+1 < np {
					var b0Slice, b1Slice []float32
					if hasBias {
						b0Slice = bias[r : r+4]
						b1Slice = bias[r+4 : r+8]
					}
					kernel.GemmPanelBF16_8xB(
						panels[p*e.pbPanelStep:], panels[(p+1)*e.pbPanelStep:],
						e.pbBF16Quad[g0*bf16QStride:], nBlocks, nq,
						tmp[:], tmp2[:], 4, b0Slice, b1Slice, nil, nil, 0,
					)
					for tok := 0; tok < nToks; tok++ {
						dst := pt.lmOut[b0+tok][r : r+8]
						s0 := tmp[tok*4:]
						s1 := tmp2[tok*4:]
						dst[0], dst[1], dst[2], dst[3] = s0[0], s0[1], s0[2], s0[3]
						dst[4], dst[5], dst[6], dst[7] = s1[0], s1[1], s1[2], s1[3]
					}
					p += 2
					continue
				}
				var bSlice []float32
				if hasBias {
					bSlice = bias[r : r+4]
				}
				switch kind {
				case kernel.PanelF16:
					kernel.GemmPanelF16_4xB(panels[p*e.pbPanelStep:], e.pbF32Quad[g0*f32QStride:], nBlocks, nq, tmp[:], 4, bSlice, nil, 0)
				case kernel.PanelBF16:
					kernel.GemmPanelBF16_4xB(panels[p*e.pbPanelStep:], e.pbBF16Quad[g0*bf16QStride:], nBlocks, nq, tmp[:], 4, bSlice, nil, 0)
				default:
					kernel.GemmPanel4xBSMMLA(kind, panels[p*e.pbPanelStep:], e.pbSMMLA[g0*qStride:], nBlocks, nq, tmp[:], 4, bSlice, nil, 0)
				}
				for tok := 0; tok < nToks; tok++ {
					dst := pt.lmOut[b0+tok][r : r+4]
					src := tmp[tok*4:]
					dst[0] = src[0]
					dst[1] = src[1]
					dst[2] = src[2]
					dst[3] = src[3]
				}
				p++
			}
		}
		r0 += np * 4
	}
}

func (e *Engine) forwardBatchPagedChunk(pool *kvcache.PagedPool, reqs []PagedTokenInput) {
	plan := e.Plan
	nActive := len(reqs)
	B := ((nActive + 3) / 4) * 4
	G := B / 4
	maxT := 1
	gemmT := 1
	if e.Pool != nil {
		poolMax := e.Pool.MaxWorkers()
		maxT = poolMax
		if plan.Hardware != nil && plan.Hardware.OptL2Threads > 0 && plan.Hardware.OptL2Threads < maxT {
			maxT = plan.Hardware.OptL2Threads
		}
		gemmT = maxT
		if B >= 8 && poolMax >= 12 {
			maxUnparked := poolMax - 1
			if plan.Hardware != nil && plan.Hardware.MaxLowLatencyThreads > 0 && plan.Hardware.MaxLowLatencyThreads < maxUnparked {
				maxUnparked = plan.Hardware.MaxLowLatencyThreads
			}
			if maxUnparked > gemmT {
				gemmT = maxUnparked
			}
		}
	}

	pt := &e.pgTask
	pt.pool = pool
	pt.reqs = reqs
	pt.nActive = nActive
	pt.B = B
	pt.G = G

	t := &e.pbTask
	t.B = B
	t.G = G
	t.isF32KV = false // PagedPool always writes via pbPagedRoPEStoreWorker
	t.useGeGLU = plan.Spec.UseGeGLU
	t.rotHalf = plan.RotDim / 2
	t.dim = plan.Dim
	t.qDim = plan.NHeads * plan.HeadDim
	t.kvDim = e.kvDim
	t.hidden = plan.HiddenDim
	t.panelStep = e.pbPanelStep

	qBuf := e.pbBufA[:B*e.pbQStride]
	kOff := B * e.pbQStride
	kBuf := e.pbBufA[kOff : kOff+B*e.pbKVStride]
	vOff := kOff + B*e.pbKVStride
	vBuf := e.pbBufA[vOff : vOff+B*e.pbKVStride]
	pt.qBuf, pt.kBuf, pt.vBuf = qBuf, kBuf, vBuf

	// 1. Parallel Token Embeddings
	e.runPB(minInt(maxT, B), pbPagedEmbedWorker)

	// 2. Transformer Layers
	for l := 0; l < plan.NLayers; l++ {
		lp := &plan.Layers[l]
		pt.layer = l
		pt.kvLayer = lp.KVLayerIdx
		t.layer = l
		t.kvLayer = lp.KVLayerIdx
		t.lp = lp

		// 2a. Pre-Attn RMSNorm + Pack (SMMLA and/or F32Quad)
		t.doPostNorm = false
		t.doPreNorm = true
		t.normW = lp.AttnNorm
		t.packSrc = e.pbXB
		t.packStride = e.pbDimStride
		t.packCols = plan.Dim
		e.runPB(minInt(maxT, G), pbNormPackWorker)

		// 2b. Fused Q + K + V (+ optional AttnGate) Panel GEMM across ALL B tokens!
		var qProj, kProj, vProj compose.SubProjection
		if lp.UseFusedQKV {
			qProj, kProj, vProj = lp.QKV.Projs[0], lp.QKV.Projs[1], lp.QKV.Projs[2]
		} else {
			qProj = compose.SubProjection{Weight: lp.QOp.Weight, Bias: lp.QOp.Bias, Kernel: lp.QOp.Recipe.Kernel}
			kProj = compose.SubProjection{Weight: lp.KOp.Weight, Bias: lp.KOp.Bias, Kernel: lp.KOp.Recipe.Kernel}
			vProj = compose.SubProjection{Weight: lp.VOp.Weight, Bias: lp.VOp.Bias, Kernel: lp.VOp.Recipe.Kernel}
		}
		t.w0, t.b0 = qProj.Weight, qProj.Bias
		t.w1, t.b1 = kProj.Weight, kProj.Bias
		t.w2, t.b2 = vProj.Weight, vProj.Bias
		t.out0, t.out0Stride = qBuf, e.pbQStride
		t.out1, t.out1Stride = kBuf, e.pbKVStride
		t.out2, t.out2Stride = vBuf, e.pbKVStride
		t.hasAttnGate = lp.HasAttnGate
		qkvStrips := (t.w0.Rows + t.w1.Rows + t.w2.Rows) / 4
		scalarAG := false
		if lp.HasAttnGate {
			t.agW = lp.AttnGateOp.Weight
			t.agB = lp.AttnGateOp.Bias
			t.agKD = lp.AttnGateOp.Recipe.Kernel
			if canPanelMat(t.agW) {
				qkvStrips += t.agW.Rows / 4
			} else {
				scalarAG = true
			}
		}
		qkvChunk := 4
		if qkvStrips < gemmT*6 {
			qkvChunk = 2
		}
		e.runPBDyn(gemmT, qkvStrips, qkvChunk, pbQKVRangeWorker)
		if scalarAG {
			e.runPB(minInt(maxT, B), pbAttnGateScalarWorker)
		}

		// 2c. Parallel Per-Token QK-Norm + RoPE + PagedPool.StoreToken
		e.runPB(minInt(maxT, nActive), pbPagedRoPEStoreWorker)

		// 2d. Dynamically Load-Balanced Paged GQA Attention across all (activeToken, head) pairs!
		totalAttn := nActive * plan.NHeads
		if e.Pool != nil && gemmT > 1 && totalAttn > 1 {
			chunk := 2
			if totalAttn < gemmT*2 {
				chunk = 1
			}
			e.Pool.ParallelForDynamic(gemmT, totalAttn, chunk, pbPagedAttnRangeWorker, unsafe.Pointer(e))
		} else {
			pbPagedAttnRangeWorker(0, 0, totalAttn, unsafe.Pointer(e))
		}

		// 2e. Pack Attn Output + AttnO GEMM (+ fused residual add)
		t.doPostNorm = false
		t.doPreNorm = false
		t.packSrc = e.pbXB2
		t.packStride = e.pbXB2Stride
		t.packCols = t.qDim
		e.runPB(minInt(maxT, G), pbNormPackWorker)

		t.w0 = lp.AttnOOp.Weight
		t.b0 = lp.AttnOOp.Bias
		if lp.PostAttnNorm != nil {
			t.out0 = e.pbXB
			t.out0Stride = e.pbDimStride
			t.hasRes = false
		} else {
			t.out0 = e.pbX
			t.out0Stride = e.pbDimStride
			t.hasRes = true
			t.res = e.pbX
			t.resStride = e.pbDimStride
		}
		oStrips := t.w0.Rows / 4
		oChunk := 4
		if oStrips < gemmT*6 {
			oChunk = 2
		}
		e.runPBDyn(gemmT, oStrips, oChunk, pbMatMulRangeWorker)

		// 2f. (Optional PostAttnNorm + ResidualAdd) + Pre-FFN RMSNorm + Pack
		t.doPostNorm = lp.PostAttnNorm != nil
		t.postNormW = lp.PostAttnNorm
		t.doPreNorm = true
		t.normW = lp.FFNNorm
		t.packSrc = e.pbXB
		t.packStride = e.pbDimStride
		t.packCols = plan.Dim
		e.runPB(minInt(maxT, G), pbNormPackWorker)

		// 2g. Fused Gate + Up + SwiGLU/GeGLU
		var gateProj, upProj compose.SubProjection
		if lp.UseFusedSwiGLU {
			gateProj, upProj = lp.SwiGLU.Gate, lp.SwiGLU.Up
		} else {
			gateProj = compose.SubProjection{Weight: lp.GateOp.Weight, Bias: lp.GateOp.Bias}
			upProj = compose.SubProjection{Weight: lp.UpOp.Weight, Bias: lp.UpOp.Bias}
		}
		t.w0, t.b0 = gateProj.Weight, gateProj.Bias
		t.w1, t.b1 = upProj.Weight, upProj.Bias
		t.out0 = e.pbBufA
		t.out0Stride = e.pbHidStride
		guStrips := t.w0.Rows / 4
		guChunk := 4
		if guStrips < gemmT*6 {
			guChunk = 2
		}
		e.runPBDyn(gemmT, guStrips, guChunk, pbFusedGateUpGLURangeWorker)

		// 2h. Pack FFN hidden + FFN Down GEMM (+ optional PostFFNNorm + Residual Add)
		t.doPostNorm = false
		t.doPreNorm = false
		t.packSrc = e.pbBufA
		t.packStride = e.pbHidStride
		t.packCols = plan.HiddenDim
		e.runPB(minInt(maxT, G), pbNormPackWorker)

		t.w0 = lp.FFNDownOp.Weight
		t.b0 = lp.FFNDownOp.Bias
		dStrips := t.w0.Rows / 4
		dChunk := 4
		if dStrips < gemmT*6 {
			dChunk = 2
		}
		if lp.PostFFNNorm != nil {
			t.out0 = e.pbXB
			t.out0Stride = e.pbDimStride
			t.hasRes = false
			e.runPBDyn(gemmT, dStrips, dChunk, pbMatMulRangeWorker)
			t.postNormW = lp.PostFFNNorm
			e.runPB(minInt(maxT, B), pbPostNormAddWorker)
		} else {
			t.out0 = e.pbX
			t.out0Stride = e.pbDimStride
			t.hasRes = true
			t.res = e.pbX
			t.resStride = e.pbDimStride
			e.runPBDyn(gemmT, dStrips, dChunk, pbMatMulRangeWorker)
		}
	}

	// 3. Collect tokens needing output logits (decode tokens + final prompt tokens)
	lmCount := 0
	for b := 0; b < nActive; b++ {
		if reqs[b].WantLogits && len(reqs[b].OutLogits) >= plan.VocabSize {
			pt.lmIdx[lmCount] = b
			pt.lmOut[lmCount] = reqs[b].OutLogits[:plan.VocabSize]
			lmCount++
		}
	}
	if lmCount == 0 {
		return
	}

	if lmCount >= 2 && canPanelMat(plan.LMHeadOp.Weight) {
		// Batched LMHead GEMM: reads vocab weights ONCE across all lmCount concurrent sequences!
		pt.lmCount = lmCount
		pt.lmG = (lmCount + 3) / 4
		e.runPB(minInt(maxT, pt.lmG), pbPagedLMNormPackWorker)

		lmStrips := plan.LMHeadOp.Weight.Rows / 4
		lmChunk := 16
		if lmStrips < gemmT*16 {
			lmChunk = 4
		}
		e.runPBDyn(gemmT, lmStrips, lmChunk, pbPagedLMHeadRangeWorker)

		if plan.Spec.FinalSoftCap > 0 {
			for i := 0; i < lmCount; i++ {
				kernel.SoftCapF32(pt.lmOut[i], plan.Spec.FinalSoftCap)
			}
		}
		return
	}

	// Single logit-producing token (or non-panel LMHead fallback)
	for i := 0; i < lmCount; i++ {
		b := pt.lmIdx[i]
		lastX := e.pbX[b*e.pbDimStride : b*e.pbDimStride+plan.Dim]
		kernel.RMSNormF32(e.xb, lastX, plan.OutputNorm, plan.RMSNormEps)
		var q80, q8k []byte
		if plan.LMNeedQ8_0 {
			q80 = e.xQ8_0
			kernel.QuantizeQ8_0(e.xb, q80)
		}
		if plan.LMNeedQ8_K {
			q8k = e.xQ8_K
			kernel.QuantizeQ8_K(e.xb, q8k)
		}
		plan.LMHeadOp.Execute(e.Pool, e.xb, selectQuant(plan.LMHeadOp.Recipe.Kernel.InputMode, q80, q8k), pt.lmOut[i], nil)
		if plan.Spec.FinalSoftCap > 0 {
			kernel.SoftCapF32(pt.lmOut[i], plan.Spec.FinalSoftCap)
		}
	}
}
