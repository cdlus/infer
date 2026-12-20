package engine

import (
	"unsafe"

	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/planner"
)

const (
	prefillBatchMax  = 256
	prefillMaxPanels = 4 // Up to 4 panels (16 rows) L1d-blocked across B_tile activation chunks!
)

// padStride adds 16 floats (+64B = 1 cache line) to large power-of-2 row strides
// so consecutive token rows never alias onto the same L1d cache sets.
func padStride(n int) int {
	if n >= 512 && (n&(n-1)) == 0 {
		return n + 16
	}
	return n
}

// prefillTask holds zero-allocation dispatch parameters for B<=128 tiled CPU prefill.
type prefillTask struct {
	B         int
	G         int // B / 4
	layer     int
	kvLayer   int
	lp        *planner.LayerPlan
	slots     [prefillBatchMax]int
	tokens    []int
	isF32KV   bool
	useGeGLU  bool
	rotHalf   int
	dim       int
	qDim      int
	kvDim     int
	hidden    int
	kBlks     int
	panelStep int // maxKBlks * kernel.PanelMaxBlockBytes

	// Generic single- or multi-projection GEMM parameters
	w0, w1, w2    compose.MatrixView
	b0, b1, b2    []float32
	k0, k1, k2    kernel.MicroKernelDescriptor
	out0          []float32
	out0Stride    int
	out1          []float32
	out1Stride    int
	out2          []float32
	out2Stride    int
	hasRes        bool
	res           []float32
	resStride     int
	xF32          []float32
	xF32Stride    int
	nProjs        int
	hasAttnGate   bool
	agW           compose.MatrixView
	agB           []float32
	agKD          kernel.MicroKernelDescriptor

	// Norm / Pack stage parameters
	normW      []float32
	postNormW  []float32
	packSrc    []float32
	packStride int
	packCols   int
	doPostNorm bool
	doPreNorm  bool

	// ShortConv stage parameters
	convState []float32
	lCache    int
}

func scanLayerWeightKinds(plan *planner.ExecutionPlan) (hasF16, hasBF16, hasQuant bool) {
	check := func(t gguf.GGMLType) {
		switch t {
		case gguf.TypeF16:
			hasF16 = true
		case gguf.TypeBF16:
			hasBF16 = true
		case gguf.TypeF32:
			// F32 weights do not use quantized SMMLA packing.
		default:
			hasQuant = true
		}
	}
	for l := 0; l < plan.NLayers; l++ {
		lp := &plan.Layers[l]
		if lp.IsConv {
			check(lp.ShortConvInOp.Weight.Type)
			check(lp.ShortConvOutOp.Weight.Type)
		} else {
			if lp.UseFusedQKV {
				for i := 0; i < 3; i++ {
					check(lp.QKV.Projs[i].Weight.Type)
				}
			} else {
				check(lp.QOp.Weight.Type)
				check(lp.KOp.Weight.Type)
				check(lp.VOp.Weight.Type)
			}
			check(lp.AttnOOp.Weight.Type)
		}
		if lp.UseFusedSwiGLU {
			check(lp.SwiGLU.Gate.Weight.Type)
			check(lp.SwiGLU.Up.Weight.Type)
		} else {
			check(lp.GateOp.Weight.Type)
			check(lp.UpOp.Weight.Type)
		}
		check(lp.FFNDownOp.Weight.Type)
	}
	check(plan.LMHeadOp.Weight.Type)
	return hasF16, hasBF16, hasQuant
}

func (e *Engine) canBatchPrefillLarge() bool {
	if e.Plan.Spec.ExpertCount > 0 || e.pbMax < 4 {
		return false
	}
	for l := 0; l < e.Plan.NLayers; l++ {
		lp := &e.Plan.Layers[l]
		if lp.IsConv {
			if !canPanelMat(lp.ShortConvInOp.Weight) || !canPanelMat(lp.ShortConvOutOp.Weight) {
				return false
			}
		} else {
			var qW, kW, vW compose.MatrixView
			if lp.UseFusedQKV {
				qW, kW, vW = lp.QKV.Projs[0].Weight, lp.QKV.Projs[1].Weight, lp.QKV.Projs[2].Weight
			} else {
				qW, kW, vW = lp.QOp.Weight, lp.KOp.Weight, lp.VOp.Weight
			}
			if !canPanelMat(qW) || !canPanelMat(kW) || !canPanelMat(vW) || !canPanelMat(lp.AttnOOp.Weight) {
				return false
			}
		}
		var gW, uW compose.MatrixView
		if lp.UseFusedSwiGLU {
			gW, uW = lp.SwiGLU.Gate.Weight, lp.SwiGLU.Up.Weight
		} else {
			gW, uW = lp.GateOp.Weight, lp.UpOp.Weight
		}
		if !canPanelMat(gW) || !canPanelMat(uW) || !canPanelMat(lp.FFNDownOp.Weight) {
			return false
		}
	}
	return true
}

func canPanelMat(w compose.MatrixView) bool {
	if w.Rows%4 != 0 {
		return false
	}
	if w.Type == gguf.TypeF16 || w.Type == gguf.TypeBF16 {
		return w.Cols%32 == 0
	}
	return kernel.CanSMMLA4Shape(w.Type, w.Cols) && kernel.WeightPanelKind(w.Type) != kernel.PanelNone
}

// =========================================================================
// Worker Callbacks (Top-level funcs -> strictly 0 closure allocations!)
// =========================================================================

func pbEmbedWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	plan := e.Plan
	emb := &plan.TokenEmbd
	dim := plan.Dim
	stride := e.pbDimStride
	scale := plan.Spec.EmbedScale
	doScale := scale != 0 && scale != 1.0

	bStart := (workerID * t.B) / numWorkers
	bEnd := ((workerID + 1) * t.B) / numWorkers
	for b := bStart; b < bEnd; b++ {
		tok := t.tokens[b]
		if tok < 0 || tok >= plan.VocabSize {
			tok = 0
		}
		dst := e.pbX[b*stride : b*stride+dim]
		rowOff := tok * emb.RowBytes
		kernel.DequantizeRow(emb.Type, emb.Data[rowOff:rowOff+emb.RowBytes], dst)
		if doScale {
			kernel.ScaleF32(dst, dst, scale)
		}
	}
}

// pbNormPackWorker handles optional PostNorm+ResidualAdd, optional PreNorm, and QuantizeAndPackSMMLA4
// in a single L1-resident pass across token quads g = 0..G-1!
func pbNormPackWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	eps := e.Plan.RMSNormEps
	G := t.G
	gStart := (workerID * G) / numWorkers
	gEnd := ((workerID + 1) * G) / numWorkers
	if gStart >= gEnd {
		return
	}

	dim := t.dim
	dimS := e.pbDimStride
	nBlocks := t.packCols / 32
	qStride := nBlocks * kernel.SMMLA4BlockBytes
	f32QStride := nBlocks * 128
	bf16QStride := nBlocks * kernel.BF16QuadBlockBytes
	src := t.packSrc
	srcS := t.packStride
	doQuant := e.hasQuantWeights
	doF16 := e.hasF16Weights
	doBF16 := e.hasBF16Weights

	for g := gStart; g < gEnd; g++ {
		b0 := g * 4
		if t.doPostNorm {
			for j := 0; j < 4; j++ {
				b := b0 + j
				xbRow := e.pbXB[b*dimS : b*dimS+dim]
				xRow := e.pbX[b*dimS : b*dimS+dim]
				kernel.RMSNormF32(xbRow, xbRow, t.postNormW, eps)
				kernel.AddInPlaceF32(xRow, xbRow)
			}
		}
		if t.doPreNorm {
			for j := 0; j < 4; j++ {
				b := b0 + j
				xRow := e.pbX[b*dimS : b*dimS+dim]
				xbRow := e.pbXB[b*dimS : b*dimS+dim]
				kernel.RMSNormF32(xbRow, xRow, t.normW, eps)
			}
		}
		if nBlocks > 0 {
			p0 := src[(b0+0)*srcS : (b0+0)*srcS+t.packCols]
			p1 := src[(b0+1)*srcS : (b0+1)*srcS+t.packCols]
			p2 := src[(b0+2)*srcS : (b0+2)*srcS+t.packCols]
			p3 := src[(b0+3)*srcS : (b0+3)*srcS+t.packCols]
			if doQuant {
				kernel.QuantizeAndPackSMMLA4(p0, p1, p2, p3, e.pbSMMLA[g*qStride:(g+1)*qStride], nBlocks)
			}
			if doF16 {
				kernel.PackF32QuadTransposed(p0, p1, p2, p3, e.pbF32Quad[g*f32QStride:(g+1)*f32QStride], nBlocks)
			}
			if doBF16 {
				kernel.PackBF16Quad(p0, p1, p2, p3, e.pbBF16Quad[g*bf16QStride:(g+1)*bf16QStride], nBlocks)
			}
		}
	}
}

// panelTileForK chooses (numPanels, gTileQuads) so unpacked weight panel(s) + active X tile
// fit cleanly inside Oryon's L1d cache (96-128 KiB), cutting L2 xSMMLA traffic 2x-4x!
func panelTileForK(nBlocks int) (maxP, gTile int) {
	switch {
	case nBlocks <= 40: // K <= 1280: 4 panels (<=24 KiB) + 8 quads (32 toks <= 50 KiB) = 74 KiB L1d!
		return 4, 8
	case nBlocks <= 96: // K <= 3072: 2 panels (<=29 KiB) + 4 quads (16 toks <= 60 KiB) = 89 KiB L1d!
		return 2, 4
	default: // Large K (e.g. LFM3 8192): 1 panel + 4 quads
		return 1, 4
	}
}

// runPanelMatMulRange executes fused multi-quad 4xB SMMLA GEMM with L1d (N-panel x B-tile) blocking
// on rows [start, end) of weight w across ALL B tokens (G = B/4 packed activation quads).
// Uses direct NEON transpose+strided stores (0 Go scatter loop, 0 allocs!).
func runPanelMatMulRange(
	w compose.MatrixView,
	bias []float32,
	xSMMLA []byte,
	xF32Quad []float32,
	xBF16Quad []byte,
	nBlocks int,
	G int,
	panelsBuf []byte,
	panelStep int,
	out []float32,
	outStride int,
	hasRes bool,
	res []float32,
	resStride int,
	start, end int,
) {
	if start >= end {
		return
	}
	rb := w.RowBytes
	hasBias := bias != nil

	// Fast zero-unpack path for B==4 (G==1) quantized weights: call GemmQ8_0_I8_8x4SMMLA / Gemm4x4SMMLAAt DIRECTLY!
	// Eliminates 100% of panel unpack staging AND double-reads on Q8_0_I8 for 4-token speculative verification!
	if G == 1 && w.Type != gguf.TypeF16 && w.Type != gguf.TypeBF16 && kernel.CanSMMLA4Shape(w.Type, w.Cols) {
		r := start
		if w.Type == gguf.TypeQ8_0_I8 {
			var o32 [32]float32
			for ; r+8 <= end && (r&7) == 0; r += 8 {
				kernel.GemmQ8_0_I8_8x4SMMLA(w.Data, r, rb, xSMMLA, o32[:], nBlocks)
				if hasBias {
					for rr := 0; rr < 8; rr++ {
						bv := bias[r+rr]
						base := rr * 4
						o32[base+0] += bv
						o32[base+1] += bv
						o32[base+2] += bv
						o32[base+3] += bv
					}
				}
				if hasRes {
					for tok := 0; tok < 4; tok++ {
						dst := out[tok*outStride+r:]
						rs := res[tok*resStride+r:]
						dst[0] = o32[0+tok] + rs[0]
						dst[1] = o32[4+tok] + rs[1]
						dst[2] = o32[8+tok] + rs[2]
						dst[3] = o32[12+tok] + rs[3]
						dst[4] = o32[16+tok] + rs[4]
						dst[5] = o32[20+tok] + rs[5]
						dst[6] = o32[24+tok] + rs[6]
						dst[7] = o32[28+tok] + rs[7]
					}
				} else {
					for tok := 0; tok < 4; tok++ {
						dst := out[tok*outStride+r:]
						dst[0] = o32[0+tok]
						dst[1] = o32[4+tok]
						dst[2] = o32[8+tok]
						dst[3] = o32[12+tok]
						dst[4] = o32[16+tok]
						dst[5] = o32[20+tok]
						dst[6] = o32[24+tok]
						dst[7] = o32[28+tok]
					}
				}
			}
		}
		var o16 [16]float32
		for ; r+4 <= end; r += 4 {
			kernel.Gemm4x4SMMLAAt(w.Type, w.Data, r, rb, xSMMLA, o16[:], nBlocks)
			if hasBias {
				b0, b1, b2, b3 := bias[r], bias[r+1], bias[r+2], bias[r+3]
				for tok := 0; tok < 4; tok++ {
					o16[0+tok] += b0
					o16[4+tok] += b1
					o16[8+tok] += b2
					o16[12+tok] += b3
				}
			}
			if hasRes {
				for tok := 0; tok < 4; tok++ {
					dst := out[tok*outStride+r:]
					rs := res[tok*resStride+r:]
					dst[0] = o16[0+tok] + rs[0]
					dst[1] = o16[4+tok] + rs[1]
					dst[2] = o16[8+tok] + rs[2]
					dst[3] = o16[12+tok] + rs[3]
				}
			} else {
				for tok := 0; tok < 4; tok++ {
					dst := out[tok*outStride+r:]
					dst[0] = o16[0+tok]
					dst[1] = o16[4+tok]
					dst[2] = o16[8+tok]
					dst[3] = o16[12+tok]
				}
			}
		}
		return
	}

	qStride := nBlocks * kernel.SMMLA4BlockBytes
	f32QStride := nBlocks * 128
	bf16QStride := nBlocks * kernel.BF16QuadBlockBytes
	isF16 := w.Type == gguf.TypeF16
	isBF16 := w.Type == gguf.TypeBF16
	maxP, gTile := panelTileForK(nBlocks)
	if isF16 {
		if nBlocks <= 24 {
			maxP, gTile = 2, 4 // 2 F16 panels (<=12 KiB) + 4 F32 quads (<=48 KiB) = 60 KiB L1d!
		} else {
			maxP, gTile = 1, 2
		}
	} else if isBF16 {
		switch {
		case nBlocks <= 40:
			maxP, gTile = 4, 8 // 4 BF16 panels (<=40 KiB) + 8 BF16 quads (<=80 KiB) -> Oryon 128 KiB L1d!
		default:
			maxP, gTile = 2, 2 // Large K (e.g. Qwen3 K=3072): 2 panels (48 KiB) + 2 quads (48 KiB) = 96 KiB L1d + 8x8 BFMMLA!
		}
	}
	if maxP > prefillMaxPanels {
		maxP = prefillMaxPanels
	}

	for r0 := start; r0 < end; {
		np := (end - r0) / 4
		if np <= 0 {
			break
		}
		if np > maxP {
			np = maxP
		}
		var kind kernel.PanelKind
		for p := 0; p < np; {
			rr := r0 + p*4
			if w.Type == gguf.TypeQ8_0_I8 && p+1 < np && (rr&7) == 0 {
				kind = kernel.Unpack8RowsQ8_0_I8ToPanels(w.Data, rr, rb, panelsBuf[p*panelStep:], panelsBuf[(p+1)*panelStep:], nBlocks)
				p += 2
				continue
			}
			kind = kernel.Unpack4RowsToPanelAt(w.Type, w.Data, rr, rb, panelsBuf[p*panelStep:], nBlocks)
			p++
		}
		for g0 := 0; g0 < G; g0 += gTile {
			nq := gTile
			if g0+nq > G {
				nq = G - g0
			}
			b0 := g0 * 4
			for p := 0; p < np; {
				r := r0 + p*4
				if kind == kernel.PanelBF16 && p+1 < np {
					var b0Slice, b1Slice, r0Slice, r1Slice []float32
					if hasBias {
						b0Slice = bias[r : r+4]
						b1Slice = bias[r+4 : r+8]
					}
					if hasRes {
						r0Slice = res[b0*resStride+r:]
						r1Slice = res[b0*resStride+r+4:]
					}
					kernel.GemmPanelBF16_8xB(
						panelsBuf[p*panelStep:], panelsBuf[(p+1)*panelStep:],
						xBF16Quad[g0*bf16QStride:], nBlocks, nq,
						out[b0*outStride+r:], out[b0*outStride+r+4:], outStride,
						b0Slice, b1Slice, r0Slice, r1Slice, resStride,
					)
					p += 2
					continue
				}
				var bSlice, rSlice []float32
				if hasBias {
					bSlice = bias[r : r+4]
				}
				if hasRes {
					rSlice = res[b0*resStride+r:]
				}
				switch kind {
				case kernel.PanelF16:
					kernel.GemmPanelF16_4xB(
						panelsBuf[p*panelStep:], xF32Quad[g0*f32QStride:], nBlocks, nq,
						out[b0*outStride+r:], outStride, bSlice, rSlice, resStride,
					)
				case kernel.PanelBF16:
					kernel.GemmPanelBF16_4xB(
						panelsBuf[p*panelStep:], xBF16Quad[g0*bf16QStride:], nBlocks, nq,
						out[b0*outStride+r:], outStride, bSlice, rSlice, resStride,
					)
				default:
					kernel.GemmPanel4xBSMMLA(
						kind, panelsBuf[p*panelStep:], xSMMLA[g0*qStride:], nBlocks, nq,
						out[b0*outStride+r:], outStride, bSlice, rSlice, resStride,
					)
				}
				p++
			}
		}
		r0 += np * 4
	}
}

// runPanelMatMulRangeKV is identical to runPanelMatMulRange when writing directly into F32 KV cache slots.
func runPanelMatMulRangeKV(
	w compose.MatrixView,
	bias []float32,
	xSMMLA []byte,
	xF32Quad []float32,
	xBF16Quad []byte,
	nBlocks int,
	G int,
	panelsBuf []byte,
	panelStep int,
	kv *kvcache.Cache,
	kvLayer int,
	slots *[prefillBatchMax]int,
	isVal bool,
	start, end int,
) {
	if start >= end {
		return
	}
	rb := w.RowBytes
	qStride := nBlocks * kernel.SMMLA4BlockBytes
	f32QStride := nBlocks * 128
	bf16QStride := nBlocks * kernel.BF16QuadBlockBytes
	isF16 := w.Type == gguf.TypeF16
	isBF16 := w.Type == gguf.TypeBF16
	maxP, gTile := panelTileForK(nBlocks)
	if isF16 {
		if nBlocks <= 24 {
			maxP, gTile = 2, 4
		} else {
			maxP, gTile = 1, 2
		}
	} else if isBF16 {
		switch {
		case nBlocks <= 40:
			maxP, gTile = 4, 8
		default:
			maxP, gTile = 2, 2
		}
	}
	if maxP > prefillMaxPanels {
		maxP = prefillMaxPanels
	}
	if gTile > 8 {
		gTile = 8
	}
	var tmp [32 * 4]float32 // holds up to 8 quads (32 tokens) x 4 rows on stack!
	var tmp2 [32 * 4]float32
	hasBias := bias != nil

	for r0 := start; r0 < end; {
		np := (end - r0) / 4
		if np <= 0 {
			break
		}
		if np > maxP {
			np = maxP
		}
		var kind kernel.PanelKind
		for p := 0; p < np; {
			rr := r0 + p*4
			if w.Type == gguf.TypeQ8_0_I8 && p+1 < np && (rr&7) == 0 {
				kind = kernel.Unpack8RowsQ8_0_I8ToPanels(w.Data, rr, rb, panelsBuf[p*panelStep:], panelsBuf[(p+1)*panelStep:], nBlocks)
				p += 2
				continue
			}
			kind = kernel.Unpack4RowsToPanelAt(w.Type, w.Data, rr, rb, panelsBuf[p*panelStep:], nBlocks)
			p++
		}
		for g0 := 0; g0 < G; g0 += gTile {
			nq := gTile
			if g0+nq > G {
				nq = G - g0
			}
			b0 := g0 * 4
			nToks := nq * 4
			for p := 0; p < np; {
				r := r0 + p*4
				if kind == kernel.PanelBF16 && p+1 < np {
					var b0Slice, b1Slice []float32
					if hasBias {
						b0Slice = bias[r : r+4]
						b1Slice = bias[r+4 : r+8]
					}
					kernel.GemmPanelBF16_8xB(
						panelsBuf[p*panelStep:], panelsBuf[(p+1)*panelStep:],
						xBF16Quad[g0*bf16QStride:], nBlocks, nq,
						tmp[:], tmp2[:], 4, b0Slice, b1Slice, nil, nil, 0,
					)
					for tok := 0; tok < nToks; tok++ {
						sl := slots[b0+tok]
						var dst []float32
						if isVal {
							dst = kv.ValSliceF32(kvLayer, sl)[r:]
						} else {
							dst = kv.KeySliceF32(kvLayer, sl)[r:]
						}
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
					kernel.GemmPanelF16_4xB(panelsBuf[p*panelStep:], xF32Quad[g0*f32QStride:], nBlocks, nq, tmp[:], 4, bSlice, nil, 0)
				case kernel.PanelBF16:
					kernel.GemmPanelBF16_4xB(panelsBuf[p*panelStep:], xBF16Quad[g0*bf16QStride:], nBlocks, nq, tmp[:], 4, bSlice, nil, 0)
				default:
					kernel.GemmPanel4xBSMMLA(kind, panelsBuf[p*panelStep:], xSMMLA[g0*qStride:], nBlocks, nq, tmp[:], 4, bSlice, nil, 0)
				}
				for tok := 0; tok < nToks; tok++ {
					sl := slots[b0+tok]
					var dst []float32
					if isVal {
						dst = kv.ValSliceF32(kvLayer, sl)[r:]
					} else {
						dst = kv.KeySliceF32(kvLayer, sl)[r:]
					}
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

// pbMatMulRangeWorker dynamically steals 4-row strip chunks [startStrip, endStrip) across all cores!
func pbMatMulRangeWorker(workerID, startStrip, endStrip int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	wStep := prefillMaxPanels * t.panelStep
	panels := e.pbWPanels[workerID*wStep : (workerID+1)*wStep]
	nBlocks := t.w0.Cols / 32
	runPanelMatMulRange(t.w0, t.b0, e.pbSMMLA, e.pbF32Quad, e.pbBF16Quad, nBlocks, t.G, panels, t.panelStep, t.out0, t.out0Stride, t.hasRes, t.res, t.resStride, startStrip*4, endStrip*4)
}

// pbQKVRangeWorker dynamically steals 4-row strips across Q + K + V (+ optional panel-capable AttnGate)
// in ONE single ParallelForDynamic dispatch (eliminates all barrier load skew across 12 cores!).
func pbQKVRangeWorker(workerID, startStrip, endStrip int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	wStep := prefillMaxPanels * t.panelStep
	panels := e.pbWPanels[workerID*wStep : (workerID+1)*wStep]
	nBlocks := t.w0.Cols / 32

	nQ := t.w0.Rows / 4
	nK := t.w1.Rows / 4
	nV := t.w2.Rows / 4
	offK := nQ
	offV := offK + nK
	offAG := offV + nV

	cur := startStrip
	for cur < endStrip {
		switch {
		case cur < offK:
			eStrip := endStrip
			if eStrip > offK {
				eStrip = offK
			}
			runPanelMatMulRange(t.w0, t.b0, e.pbSMMLA, e.pbF32Quad, e.pbBF16Quad, nBlocks, t.G, panels, t.panelStep, t.out0, t.out0Stride, false, nil, 0, cur*4, eStrip*4)
			cur = eStrip
		case cur < offV:
			eStrip := endStrip
			if eStrip > offV {
				eStrip = offV
			}
			r0, r1 := (cur-offK)*4, (eStrip-offK)*4
			if t.isF32KV {
				runPanelMatMulRangeKV(t.w1, t.b1, e.pbSMMLA, e.pbF32Quad, e.pbBF16Quad, nBlocks, t.G, panels, t.panelStep, e.KV, t.kvLayer, &t.slots, false, r0, r1)
			} else {
				runPanelMatMulRange(t.w1, t.b1, e.pbSMMLA, e.pbF32Quad, e.pbBF16Quad, nBlocks, t.G, panels, t.panelStep, t.out1, t.out1Stride, false, nil, 0, r0, r1)
			}
			cur = eStrip
		case cur < offAG:
			eStrip := endStrip
			if eStrip > offAG {
				eStrip = offAG
			}
			r0, r1 := (cur-offV)*4, (eStrip-offV)*4
			if t.isF32KV {
				runPanelMatMulRangeKV(t.w2, t.b2, e.pbSMMLA, e.pbF32Quad, e.pbBF16Quad, nBlocks, t.G, panels, t.panelStep, e.KV, t.kvLayer, &t.slots, true, r0, r1)
			} else {
				runPanelMatMulRange(t.w2, t.b2, e.pbSMMLA, e.pbF32Quad, e.pbBF16Quad, nBlocks, t.G, panels, t.panelStep, t.out2, t.out2Stride, false, nil, 0, r0, r1)
			}
			cur = eStrip
		default:
			r0, r1 := (cur-offAG)*4, (endStrip-offAG)*4
			runPanelMatMulRange(t.agW, t.agB, e.pbSMMLA, e.pbF32Quad, e.pbBF16Quad, t.agW.Cols/32, t.G, panels, t.panelStep, e.pbAttnGate, t.agW.Rows, false, nil, 0, r0, r1)
			cur = endStrip
		}
	}
}

func pbAttnGateScalarWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	nAG := t.agW.Rows
	bStart := (workerID * t.B) / numWorkers
	bEnd := ((workerID + 1) * t.B) / numWorkers
	if bStart >= bEnd {
		return
	}
	var tile []float32
	if e.Pool != nil {
		tile = e.Pool.Scratch(workerID).A[:]
	} else {
		tile = e.b4SingleTile[:]
	}
	cols := t.agW.Cols
	rb := t.agW.RowBytes
	for b := bStart; b < bEnd; b++ {
		xbRow := e.pbXB[b*e.pbDimStride : b*e.pbDimStride+cols]
		dst := e.pbAttnGate[b*nAG : (b+1)*nAG]
		for r := 0; r < nAG; r += len(tile) {
			nr := len(tile)
			if r+nr > nAG {
				nr = nAG - r
			}
			t.agKD.Fn(t.agW.Data[r*rb:], rb, xbRow, nil, cols, tile[:nr], nr)
			if t.agB != nil {
				for j := 0; j < nr; j++ {
					dst[r+j] = tile[j] + t.agB[r+j]
				}
			} else {
				copy(dst[r:r+nr], tile[:nr])
			}
		}
	}
}

// pbRoPEStoreKVWorker runs QK-Norm, RoPE, and NEON StoreKV across all B tokens in parallel!
func pbRoPEStoreKVWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	plan := e.Plan
	lp := t.lp
	rotHalf := t.rotHalf
	kvL := t.kvLayer
	qDim := t.qDim
	kvDim := t.kvDim

	bStart := (workerID * t.B) / numWorkers
	bEnd := ((workerID + 1) * t.B) / numWorkers

	for b := bStart; b < bEnd; b++ {
		sl := t.slots[b]
		cosRow := e.ropeCos[sl*rotHalf : (sl+1)*rotHalf]
		sinRow := e.ropeSin[sl*rotHalf : (sl+1)*rotHalf]
		if lp.UseSWARoPE && e.ropeCosSWA != nil {
			cosRow = e.ropeCosSWA[sl*rotHalf : (sl+1)*rotHalf]
			sinRow = e.ropeSinSWA[sl*rotHalf : (sl+1)*rotHalf]
		}
		qVec := t.out0[b*t.out0Stride : b*t.out0Stride+qDim]
		var kVec, vVec []float32
		if t.isF32KV {
			kVec = e.KV.KeySliceF32(kvL, sl)
			vVec = e.KV.ValSliceF32(kvL, sl)
		} else {
			kVec = t.out1[b*t.out1Stride : b*t.out1Stride+kvDim]
			vVec = t.out2[b*t.out2Stride : b*t.out2Stride+kvDim]
		}
		if lp.QNorm != nil {
			kernel.RMSNormHeadsF32(qVec, plan.NHeads, plan.HeadDim, lp.QNorm, plan.RMSNormEps)
		}
		if lp.KNorm != nil {
			kernel.RMSNormHeadsF32(kVec, plan.NKVHeads, plan.HeadDim, lp.KNorm, plan.RMSNormEps)
		}
		kernel.RoPEF32(qVec, plan.NHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
		kernel.RoPEF32(kVec, plan.NKVHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
		if !t.isF32KV {
			e.KV.StoreKVNoQuest(kvL, sl, kVec, vVec)
		}
	}
}

// pbAttnRangeWorker executes batched 4Q causal GQA attention across dynamically balanced (head, quad) tasks!
func pbAttnRangeWorker(workerID, start, end int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	plan := e.Plan
	lp := t.lp
	headDim := plan.HeadDim
	kvMul := plan.NHeads / plan.NKVHeads
	kvL := t.kvLayer
	scale := e.attnScale
	softCap := plan.Spec.AttnSoftCap
	win := lp.SlidingWindow
	maxSeq := plan.MaxSeqLen
	G := t.G
	kv := e.KV
	hasGate := lp.HasAttnGate
	nHeads := plan.NHeads

	attBase := workerID * 4 * maxSeq
	att0 := e.pbWorkerAtt[attBase+0*maxSeq : attBase+1*maxSeq]
	att1 := e.pbWorkerAtt[attBase+1*maxSeq : attBase+2*maxSeq]
	att2 := e.pbWorkerAtt[attBase+2*maxSeq : attBase+3*maxSeq]
	att3 := e.pbWorkerAtt[attBase+3*maxSeq : attBase+4*maxSeq]

	qBuf := t.out0
	qS := t.out0Stride
	oBuf := e.pbXB2
	oS := e.pbXB2Stride

	for idx := start; idx < end; idx++ {
		h := idx / G
		g := idx % G
		kvh := h / kvMul
		b0 := g * 4
		s0 := t.slots[b0]
		s3 := t.slots[b0+3]

		tStart0 := 0
		if win > 0 && s0+1 > win {
			tStart0 = s0 + 1 - win
		}
		tStart3 := 0
		if win > 0 && s3+1 > win {
			tStart3 = s3 + 1 - win
		}

		hOff := h * headDim
		q0 := qBuf[(b0+0)*qS+hOff : (b0+0)*qS+hOff+headDim]
		q1 := qBuf[(b0+1)*qS+hOff : (b0+1)*qS+hOff+headDim]
		q2 := qBuf[(b0+2)*qS+hOff : (b0+2)*qS+hOff+headDim]
		q3 := qBuf[(b0+3)*qS+hOff : (b0+3)*qS+hOff+headDim]
		o0 := oBuf[(b0+0)*oS+hOff : (b0+0)*oS+hOff+headDim]
		o1 := oBuf[(b0+1)*oS+hOff : (b0+1)*oS+hOff+headDim]
		o2 := oBuf[(b0+2)*oS+hOff : (b0+2)*oS+hOff+headDim]
		o3 := oBuf[(b0+3)*oS+hOff : (b0+3)*oS+hOff+headDim]

		if t.B <= 8 && tStart0 == 0 && kv.QuestActive(kvL, s0+1) && len(e.tidalPages) > 0 {
			// Quest + TidalDecode sparse attention stacked onto B=4/8 speculative verify!
			// Reuse per-head selected pages across the 4 consecutive verify tokens (always includes local window).
			maxPages := e.tidalMaxPages
			pBuf := e.tidalPages[h*maxPages : (h+1)*maxPages]
			if g == 0 && (kv.IsQuestAnchor(kvL) || e.tidalCount[h] == 0) {
				e.tidalCount[h] = kv.SelectQuestPages(kvL, kvh, s3+1, q0, scale, att0, pBuf)
			}
			sel := pBuf[:e.tidalCount[h]]
			qs := [4][]float32{q0, q1, q2, q3}
			os := [4][]float32{o0, o1, o2, o3}
			for j := 0; j < 4; j++ {
				seqLen := t.slots[b0+j] + 1
				totalToks := kv.ComputeScoresPages(kvL, kvh, sel, seqLen, qs[j], scale, softCap, att0)
				kernel.SoftmaxF32(att0[:totalToks])
				kv.WeightedSumVPages(kvL, kvh, sel, seqLen, att0[:totalToks], os[j])
			}
		} else if s3 == s0+3 && tStart0 == tStart3 {
			// Fast batched 4Q causal attention: loads each K[t] and V[t] ONCE across all 4 queries!
			countMax := s3 + 1 - tStart0
			kv.ComputeScores4Q(kvL, kvh, tStart0, countMax, q0, q1, q2, q3, scale, softCap, att0, att1, att2, att3)

			len0 := s0 + 1 - tStart0
			p0 := att0[:len0]
			p1 := att1[:len0+1]
			p2 := att2[:len0+2]
			p3 := att3[:len0+3]
			kernel.SoftmaxF32(p0)
			kernel.SoftmaxF32(p1)
			kernel.SoftmaxF32(p2)
			kernel.SoftmaxF32(p3)

			clear(o0)
			clear(o1)
			clear(o2)
			clear(o3)
			kv.WeightedSumV4Q(kvL, kvh, tStart0, len0, p0, p1, p2, p3, o0, o1, o2, o3)

			// 3-step causal diagonal tail
			kv.AxpyVal(kvL, s0+1, kvh, p1[len0], o1)
			kv.AxpyVal(kvL, s0+1, kvh, p2[len0], o2)
			kv.AxpyVal(kvL, s0+2, kvh, p2[len0+1], o2)
			kv.AxpyVal(kvL, s0+1, kvh, p3[len0], o3)
			kv.AxpyVal(kvL, s0+2, kvh, p3[len0+1], o3)
			kv.AxpyVal(kvL, s0+3, kvh, p3[len0+2], o3)
		} else {
			// Sliding window shift across the 4 tokens: exact 1Q fallback
			qs := [4][]float32{q0, q1, q2, q3}
			os := [4][]float32{o0, o1, o2, o3}
			for j := 0; j < 4; j++ {
				sl := t.slots[b0+j]
				seqLen := sl + 1
				ts := 0
				if win > 0 && seqLen > win {
					ts = seqLen - win
				}
				sc := att0[:seqLen-ts]
				kv.ComputeScores(kvL, kvh, ts, seqLen, qs[j], scale, softCap, sc)
				kernel.SoftmaxF32(sc)
				clear(os[j])
				kv.WeightedSumV(kvL, kvh, ts, seqLen, sc, os[j])
			}
		}

		if hasGate {
			os := [4][]float32{o0, o1, o2, o3}
			for j := 0; j < 4; j++ {
				gv := kernel.SigmoidF32(e.pbAttnGate[(b0+j)*nHeads+h])
				oh := os[j]
				for d := 0; d < headDim; d++ {
					oh[d] *= gv
				}
			}
		}
	}
}

// pbShortConvWorker runs causal depthwise ShortConv across all B tokens in parallel by channel!
func pbShortConvWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	dim := t.dim
	lCache := t.lCache
	dConv := lCache - 1
	state := t.convState
	weight := t.lp.ShortConvW
	bcx := t.out0
	bcxS := t.out0Stride
	out := e.pbXB2
	outS := e.pbXB2Stride
	B := t.B

	cStart := (workerID * dim) / numWorkers
	cEnd := ((workerID + 1) * dim) / numWorkers

	if dConv == 2 {
		// Ultra-fast register-resident specialization for LFM2/LFM3 (lCache=3, dConv=2)!
		for c := cStart; c < cEnd; c++ {
			s0 := state[c]
			s1 := state[dim+c]
			wBase := c * 3
			w0, w1, w2 := weight[wBase], weight[wBase+1], weight[wBase+2]
			for b := 0; b < B; b++ {
				row := bcx[b*bcxS:]
				bx := row[c] * row[2*dim+c]
				acc := s0*w0 + s1*w1 + bx*w2
				s0 = s1
				s1 = bx
				out[b*outS+c] = row[dim+c] * acc
			}
			state[c] = s0
			state[dim+c] = s1
		}
		return
	}

	// General dConv fallback
	for c := cStart; c < cEnd; c++ {
		wBase := c * lCache
		for b := 0; b < B; b++ {
			row := bcx[b*bcxS:]
			bx := row[c] * row[2*dim+c]
			var acc float32
			for k := 0; k < dConv; k++ {
				acc += state[k*dim+c] * weight[wBase+k]
			}
			acc += bx * weight[wBase+dConv]
			for k := 0; k < dConv-1; k++ {
				state[k*dim+c] = state[(k+1)*dim+c]
			}
			if dConv > 0 {
				state[(dConv-1)*dim+c] = bx
			}
			out[b*outS+c] = row[dim+c] * acc
		}
	}
}

// pbFusedGateUpGLURangeWorker dynamically steals 4-row Gate+Up strip pairs across all cores,
// using fused 4xB SMMLA L1d-blocked GEMM + 4-wide NEON SwiGLUStrided4 (0 bhb2 buffer, 0 allocs!).
func pbFusedGateUpGLURangeWorker(workerID, startStrip, endStrip int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	wG, bG := t.w0, t.b0
	wU, bU := t.w1, t.b1
	start, end := startStrip*4, endStrip*4
	if start >= end {
		return
	}
	nBlocks := wG.Cols / 32
	G := t.G
	qStride := nBlocks * kernel.SMMLA4BlockBytes
	f32QStride := nBlocks * 128
	bf16QStride := nBlocks * kernel.BF16QuadBlockBytes
	xSMMLA := e.pbSMMLA
	xF32Quad := e.pbF32Quad
	xBF16Quad := e.pbBF16Quad
	wStep := prefillMaxPanels * t.panelStep
	panels := e.pbWPanels[workerID*wStep : (workerID+1)*wStep]
	rbG := wG.RowBytes
	rbU := wU.RowBytes
	out := t.out0
	outS := t.out0Stride
	useGeGLU := t.useGeGLU
	hasBG := bG != nil
	hasBU := bU != nil
	isF16 := wG.Type == gguf.TypeF16 || wU.Type == gguf.TypeF16
	isBF16 := wG.Type == gguf.TypeBF16 || wU.Type == gguf.TypeBF16

	// Fast zero-unpack path for B==4 (G==1) quantized Gate+Up+SwiGLU/GeGLU!
	if G == 1 && !isF16 && !isBF16 && kernel.CanSMMLA4Shape(wG.Type, wG.Cols) && kernel.CanSMMLA4Shape(wU.Type, wU.Cols) {
		r := start
		if wG.Type == gguf.TypeQ8_0_I8 && wU.Type == gguf.TypeQ8_0_I8 {
			var g32, u32 [32]float32
			var gTok, uTok [16]float32
			for ; r+8 <= end && (r&7) == 0; r += 8 {
				kernel.GemmQ8_0_I8_8x4SMMLA(wG.Data, r, rbG, xSMMLA, g32[:], nBlocks)
				kernel.GemmQ8_0_I8_8x4SMMLA(wU.Data, r, rbU, xSMMLA, u32[:], nBlocks)
				if hasBG {
					for rr := 0; rr < 8; rr++ {
						bv := bG[r+rr]
						base := rr * 4
						g32[base+0] += bv
						g32[base+1] += bv
						g32[base+2] += bv
						g32[base+3] += bv
					}
				}
				if hasBU {
					for rr := 0; rr < 8; rr++ {
						bv := bU[r+rr]
						base := rr * 4
						u32[base+0] += bv
						u32[base+1] += bv
						u32[base+2] += bv
						u32[base+3] += bv
					}
				}
				for half := 0; half < 2; half++ {
					rowOff := half * 4
					base16 := half * 16
					for tok := 0; tok < 4; tok++ {
						tb := tok * 4
						gTok[tb+0], gTok[tb+1], gTok[tb+2], gTok[tb+3] = g32[base16+0+tok], g32[base16+4+tok], g32[base16+8+tok], g32[base16+12+tok]
						uTok[tb+0], uTok[tb+1], uTok[tb+2], uTok[tb+3] = u32[base16+0+tok], u32[base16+4+tok], u32[base16+8+tok], u32[base16+12+tok]
					}
					if !useGeGLU {
						kernel.SwiGLUStrided4(out[r+rowOff:], outS, gTok[:], uTok[:], 4)
					} else {
						for tok := 0; tok < 4; tok++ {
							tb := tok * 4
							dst := out[tok*outS+r+rowOff:]
							dst[0] = kernel.GeLUTanhF32(gTok[tb+0]) * uTok[tb+0]
							dst[1] = kernel.GeLUTanhF32(gTok[tb+1]) * uTok[tb+1]
							dst[2] = kernel.GeLUTanhF32(gTok[tb+2]) * uTok[tb+2]
							dst[3] = kernel.GeLUTanhF32(gTok[tb+3]) * uTok[tb+3]
						}
					}
				}
			}
		}
		var g16, u16, gTok, uTok [16]float32
		for ; r+4 <= end; r += 4 {
			kernel.Gemm4x4SMMLAAt(wG.Type, wG.Data, r, rbG, xSMMLA, g16[:], nBlocks)
			kernel.Gemm4x4SMMLAAt(wU.Type, wU.Data, r, rbU, xSMMLA, u16[:], nBlocks)
			if hasBG {
				b0, b1, b2, b3 := bG[r], bG[r+1], bG[r+2], bG[r+3]
				for tok := 0; tok < 4; tok++ {
					g16[0+tok] += b0
					g16[4+tok] += b1
					g16[8+tok] += b2
					g16[12+tok] += b3
				}
			}
			if hasBU {
				b0, b1, b2, b3 := bU[r], bU[r+1], bU[r+2], bU[r+3]
				for tok := 0; tok < 4; tok++ {
					u16[0+tok] += b0
					u16[4+tok] += b1
					u16[8+tok] += b2
					u16[12+tok] += b3
				}
			}
			for tok := 0; tok < 4; tok++ {
				base := tok * 4
				gTok[base+0], gTok[base+1], gTok[base+2], gTok[base+3] = g16[0+tok], g16[4+tok], g16[8+tok], g16[12+tok]
				uTok[base+0], uTok[base+1], uTok[base+2], uTok[base+3] = u16[0+tok], u16[4+tok], u16[8+tok], u16[12+tok]
			}
			if !useGeGLU {
				kernel.SwiGLUStrided4(out[r:], outS, gTok[:], uTok[:], 4)
			} else {
				for tok := 0; tok < 4; tok++ {
					base := tok * 4
					dst := out[tok*outS+r:]
					dst[0] = kernel.GeLUTanhF32(gTok[base+0]) * uTok[base+0]
					dst[1] = kernel.GeLUTanhF32(gTok[base+1]) * uTok[base+1]
					dst[2] = kernel.GeLUTanhF32(gTok[base+2]) * uTok[base+2]
					dst[3] = kernel.GeLUTanhF32(gTok[base+3]) * uTok[base+3]
				}
			}
		}
		return
	}

	maxPairs := 1
	gTile := 8
	if isF16 {
		maxPairs = 1
		gTile = 4
	} else if isBF16 {
		if nBlocks <= 40 {
			maxPairs = 2 // 4 BF16 panels (<=40 KiB) + 8 BF16 quads (<=80 KiB) -> 128 KiB L1d + fused Gate|Up 8x8 BFMMLA!
			gTile = 8
		} else {
			maxPairs = 1 // 2 BF16 panels + 4 BF16 quads + fused Gate|Up 8x8 BFMMLA!
			gTile = 4
		}
	} else if nBlocks <= 40 {
		maxPairs = 2 // 2 Gate + 2 Up = 4 panels (<=24 KiB) + 8 quads (<=50 KiB) -> 100% L1d!
		gTile = 8
	} else {
		maxPairs = 1 // 1 Gate + 1 Up = 2 panels + 4 quads -> 100% L1d!
		gTile = 4
	}

	var gBuf [32 * 4]float32 // 512 B stack tile (up to 8 quads = 32 tokens x 4 rows)
	var uBuf [32 * 4]float32

	for r0 := start; r0 < end; {
		np := (end - r0) / 4
		if np <= 0 {
			break
		}
		if np > maxPairs {
			np = maxPairs
		}
		var kindG, kindU kernel.PanelKind
		for p := 0; p < np; {
			rr := r0 + p*4
			if wG.Type == gguf.TypeQ8_0_I8 && wU.Type == gguf.TypeQ8_0_I8 && p+1 < np && (rr&7) == 0 {
				kindG = kernel.Unpack8RowsQ8_0_I8ToPanels(wG.Data, rr, rbG, panels[(p*2)*t.panelStep:], panels[((p+1)*2)*t.panelStep:], nBlocks)
				kindU = kernel.Unpack8RowsQ8_0_I8ToPanels(wU.Data, rr, rbU, panels[(p*2+1)*t.panelStep:], panels[((p+1)*2+1)*t.panelStep:], nBlocks)
				p += 2
				continue
			}
			kindG = kernel.Unpack4RowsToPanelAt(wG.Type, wG.Data, rr, rbG, panels[(p*2)*t.panelStep:], nBlocks)
			kindU = kernel.Unpack4RowsToPanelAt(wU.Type, wU.Data, rr, rbU, panels[(p*2+1)*t.panelStep:], nBlocks)
			p++
		}
		for g0 := 0; g0 < G; g0 += gTile {
			nq := gTile
			if g0+nq > G {
				nq = G - g0
			}
			b0 := g0 * 4
			nToks := nq * 4
			for p := 0; p < np; p++ {
				r := r0 + p*4
				var bgSlice, buSlice []float32
				if hasBG {
					bgSlice = bG[r : r+4]
				}
				if hasBU {
					buSlice = bU[r : r+4]
				}
				if kindG == kernel.PanelBF16 && kindU == kernel.PanelBF16 {
					// Fused Gate + Up in ONE double-buffered 8x8 BFMMLA pass (reads xBF16Quad ONCE for both!)
					kernel.GemmPanelBF16_8xB(
						panels[(p*2)*t.panelStep:], panels[(p*2+1)*t.panelStep:],
						xBF16Quad[g0*bf16QStride:], nBlocks, nq,
						gBuf[:], uBuf[:], 4, bgSlice, buSlice, nil, nil, 0,
					)
				} else {
					switch kindG {
					case kernel.PanelF16:
						kernel.GemmPanelF16_4xB(panels[(p*2)*t.panelStep:], xF32Quad[g0*f32QStride:], nBlocks, nq, gBuf[:], 4, bgSlice, nil, 0)
					case kernel.PanelBF16:
						kernel.GemmPanelBF16_4xB(panels[(p*2)*t.panelStep:], xBF16Quad[g0*bf16QStride:], nBlocks, nq, gBuf[:], 4, bgSlice, nil, 0)
					default:
						kernel.GemmPanel4xBSMMLA(kindG, panels[(p*2)*t.panelStep:], xSMMLA[g0*qStride:], nBlocks, nq, gBuf[:], 4, bgSlice, nil, 0)
					}
					switch kindU {
					case kernel.PanelF16:
						kernel.GemmPanelF16_4xB(panels[(p*2+1)*t.panelStep:], xF32Quad[g0*f32QStride:], nBlocks, nq, uBuf[:], 4, buSlice, nil, 0)
					case kernel.PanelBF16:
						kernel.GemmPanelBF16_4xB(panels[(p*2+1)*t.panelStep:], xBF16Quad[g0*bf16QStride:], nBlocks, nq, uBuf[:], 4, buSlice, nil, 0)
					default:
						kernel.GemmPanel4xBSMMLA(kindU, panels[(p*2+1)*t.panelStep:], xSMMLA[g0*qStride:], nBlocks, nq, uBuf[:], 4, buSlice, nil, 0)
					}
				}
				if !useGeGLU {
					kernel.SwiGLUStrided4(out[b0*outS+r:], outS, gBuf[:], uBuf[:], nToks)
				} else {
					for tok := 0; tok < nToks; tok++ {
						base := tok * 4
						dst := out[(b0+tok)*outS+r:]
						dst[0] = kernel.GeLUTanhF32(gBuf[base+0]) * uBuf[base+0]
						dst[1] = kernel.GeLUTanhF32(gBuf[base+1]) * uBuf[base+1]
						dst[2] = kernel.GeLUTanhF32(gBuf[base+2]) * uBuf[base+2]
						dst[3] = kernel.GeLUTanhF32(gBuf[base+3]) * uBuf[base+3]
					}
				}
			}
		}
		r0 += np * 4
	}
}

func pbPostNormAddWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.pbTask
	eps := e.Plan.RMSNormEps
	dim := t.dim
	dimS := e.pbDimStride
	bStart := (workerID * t.B) / numWorkers
	bEnd := ((workerID + 1) * t.B) / numWorkers
	for b := bStart; b < bEnd; b++ {
		xbRow := e.pbXB[b*dimS : b*dimS+dim]
		xRow := e.pbX[b*dimS : b*dimS+dim]
		kernel.RMSNormF32(xbRow, xbRow, t.postNormW, eps)
		kernel.AddInPlaceF32(xRow, xbRow)
	}
}

func (e *Engine) runPB(threads int, fn func(int, int, unsafe.Pointer)) {
	if threads <= 1 || e.Pool == nil {
		fn(0, 1, unsafe.Pointer(e))
		return
	}
	e.Pool.Run(threads, fn, unsafe.Pointer(e))
}

func (e *Engine) runPBDyn(threads, totalStrips, chunk int, fn func(int, int, int, unsafe.Pointer)) {
	if totalStrips <= 0 {
		return
	}
	if threads <= 1 || e.Pool == nil || totalStrips <= chunk {
		fn(0, 0, totalStrips, unsafe.Pointer(e))
		return
	}
	e.Pool.ParallelForDynamic(threads, totalStrips, chunk, fn, unsafe.Pointer(e))
}

// forwardBatchLarge executes B prompt tokens (multiple of 4, 4 <= B <= pbMax) simultaneously
// through all Transformer / Tri-Hybrid layers using 8-accumulator 4xB SMMLA weight-panel GEMM,
// single-pass NEON activation packing, parallel NEON RoPE+StoreKV, register-resident 4Q causal
// attention with NEON Softmax, and L1-fused Gate+Up+NEON SwiGLU/GeGLU. Strictly 0 runtime heap allocations!
func (e *Engine) forwardBatchLarge(tokens []int, startPos int, computeFinalLogits bool) {
	plan := e.Plan
	B := len(tokens)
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
		// Compute-bound multi-token SMMLA (B>=8) scales up to MaxLowLatencyThreads (capped at N-1
		// on >=12-core CPUs) so AC mode gets extra SMMLA pipes while battery/core-parked hosts
		// never stall on parked core clusters!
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

	t := &e.pbTask
	t.B = B
	t.G = G
	t.tokens = tokens
	t.isF32KV = e.KV.Cfg.DType == kvcache.DTypeF32
	t.useGeGLU = plan.Spec.UseGeGLU
	t.rotHalf = plan.RotDim / 2
	t.dim = plan.Dim
	t.qDim = plan.NHeads * plan.HeadDim
	t.kvDim = plan.NKVHeads * plan.HeadDim
	t.hidden = plan.HiddenDim
	t.panelStep = e.pbPanelStep

	// 1. Prepare B KV slots sequentially + parallel token embedding lookup into pbX
	for b := 0; b < B; b++ {
		tok := tokens[b]
		if tok < 0 || tok >= plan.VocabSize {
			tok = 0
		}
		t.slots[b] = e.KV.PrepareSlot(tok, startPos+b)
	}
	embT := maxT
	if B < 16 {
		embT = 1
	}
	e.runPB(embT, pbEmbedWorker)

	// Sub-slices of shared scratch pbBufA during Attention: [Q | K | V]
	qBuf := e.pbBufA[:B*e.pbQStride]
	kBuf := e.pbBufA[B*e.pbQStride : B*e.pbQStride+B*e.pbKVStride]
	vBuf := e.pbBufA[B*e.pbQStride+B*e.pbKVStride : B*e.pbQStride+2*B*e.pbKVStride]

	lCache := plan.Spec.ShortConvLCache
	dConv := lCache - 1

	if len(e.tidalCount) > 0 {
		clear(e.tidalCount)
	}
	// 2. Transformer / Tri-Hybrid Layers
	for l := 0; l < plan.NLayers; l++ {
		lp := &plan.Layers[l]
		t.layer = l
		t.lp = lp

		// 2a. Pre-Mixer RMSNorm + QuantizeAndPackSMMLA4 (parallel across G quads!)
		t.doPostNorm = false
		t.doPreNorm = true
		t.normW = lp.AttnNorm
		t.packSrc = e.pbXB
		t.packStride = e.pbDimStride
		t.packCols = plan.Dim
		e.runPB(minInt(maxT, G), pbNormPackWorker)

		if lp.IsConv {
			// --- Tri-Hybrid ShortConv Sub-Block (LFM2 / LFM3) ---
			t.w0 = lp.ShortConvInOp.Weight
			t.b0 = lp.ShortConvInOp.Bias
			t.out0 = e.pbBufA
			t.out0Stride = e.pbBCXStride
			t.hasRes = false
			e.runPBDyn(gemmT, t.w0.Rows/4, 4, pbMatMulRangeWorker)

			// Parallel channel-partitioned causal ShortConv across all B tokens
			stBase := lp.ConvLayerIdx * dConv * plan.Dim
			t.convState = e.convState[stBase : stBase+dConv*plan.Dim]
			t.lCache = lCache
			e.runPB(maxT, pbShortConvWorker)

			// Pack ShortConv output -> pbSMMLA
			t.doPostNorm = false
			t.doPreNorm = false
			t.packSrc = e.pbXB2
			t.packStride = e.pbXB2Stride
			t.packCols = plan.Dim
			e.runPB(minInt(maxT, G), pbNormPackWorker)

			// ShortConvOut GEMM (+ fused residual add if no PostAttnNorm)
			t.w0 = lp.ShortConvOutOp.Weight
			t.b0 = lp.ShortConvOutOp.Bias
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
			e.runPBDyn(gemmT, t.w0.Rows/4, 4, pbMatMulRangeWorker)
		} else {
			// --- GQA Attention Sub-Block ---
			kvL := lp.KVLayerIdx
			t.kvLayer = kvL

			var qProj, kProj, vProj compose.SubProjection
			if lp.UseFusedQKV {
				qProj, kProj, vProj = lp.QKV.Projs[0], lp.QKV.Projs[1], lp.QKV.Projs[2]
			} else {
				qProj = compose.SubProjection{Weight: lp.QOp.Weight, Bias: lp.QOp.Bias, Kernel: lp.QOp.Recipe.Kernel}
				kProj = compose.SubProjection{Weight: lp.KOp.Weight, Bias: lp.KOp.Bias, Kernel: lp.KOp.Recipe.Kernel}
				vProj = compose.SubProjection{Weight: lp.VOp.Weight, Bias: lp.VOp.Bias, Kernel: lp.VOp.Recipe.Kernel}
			}

			// 2b. Fused Q + K + V (+ Optional LFM3 AttnGate) in ONE dynamic work-stealing dispatch!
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

			// 2c. Parallel QK-Norm + RoPE + NEON StoreKV across all B tokens
			e.runPB(minInt(maxT, B), pbRoPEStoreKVWorker)
			// Race-free sequential Quest page-bound update on the ~18% anchor layers only (<1 us!)
			if e.KV.IsQuestAnchor(kvL) {
				for b := 0; b < B; b++ {
					sl := t.slots[b]
					var kVec []float32
					if t.isF32KV {
						kVec = e.KV.KeySliceF32(kvL, sl)
					} else {
						kVec = kBuf[b*e.pbKVStride : b*e.pbKVStride+t.kvDim]
					}
					e.KV.UpdateQuestBounds(kvL, sl, kVec)
				}
			}

			// 2d. Dynamically load-balanced 4Q Causal GQA Attention (+ AttnGate) across ALL cores!
			totalAttnTasks := plan.NHeads * G
			if e.Pool != nil && gemmT > 1 && totalAttnTasks > 1 {
				chunk := 2
				if totalAttnTasks < gemmT*2 && !(G == 2 && e.KV.QuestEnabled()) {
					chunk = 1
				}
				e.Pool.ParallelForDynamic(gemmT, totalAttnTasks, chunk, pbAttnRangeWorker, unsafe.Pointer(e))
			} else {
				pbAttnRangeWorker(0, 0, totalAttnTasks, unsafe.Pointer(e))
			}

			// 2e. Pack Attention output -> pbSMMLA
			t.doPostNorm = false
			t.doPreNorm = false
			t.packSrc = e.pbXB2
			t.packStride = e.pbXB2Stride
			t.packCols = t.qDim
			e.runPB(minInt(maxT, G), pbNormPackWorker)

			// AttnO GEMM (+ fused residual add if no PostAttnNorm)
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
		}

		// 2f. (Optional PostAttnNorm + ResidualAdd) + Pre-FFN RMSNorm + QuantizeAndPackSMMLA4 in ONE barrier!
		t.doPostNorm = lp.PostAttnNorm != nil
		t.postNormW = lp.PostAttnNorm
		t.doPreNorm = true
		t.normW = lp.FFNNorm
		t.packSrc = e.pbXB
		t.packStride = e.pbDimStride
		t.packCols = plan.Dim
		e.runPB(minInt(maxT, G), pbNormPackWorker)

		// 2g. Fused Gate + Up + SwiGLU/GeGLU in ONE Pool.Run (L1-resident, 0 bhb2 buffer!)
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

		// 2h. Pack FFN hidden -> pbSMMLA
		t.doPostNorm = false
		t.doPreNorm = false
		t.packSrc = e.pbBufA
		t.packStride = e.pbHidStride
		t.packCols = plan.HiddenDim
		e.runPB(minInt(maxT, G), pbNormPackWorker)

		// 2i. FFN Down GEMM (+ optional PostFFNNorm) + Residual Add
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

	if !computeFinalLogits {
		return
	}

	// 3. Final RMSNorm + LM Head ONLY on token B-1 (last token of the prompt!)
	lastX := e.pbX[(B-1)*e.pbDimStride : (B-1)*e.pbDimStride+plan.Dim]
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
	plan.LMHeadOp.Execute(e.Pool, e.xb, selectQuant(plan.LMHeadOp.Recipe.Kernel.InputMode, q80, q8k), e.logits, nil)
	if plan.Spec.FinalSoftCap > 0 {
		kernel.SoftCapF32(e.logits, plan.Spec.FinalSoftCap)
	}
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
