package engine

import (
	"unsafe"

	"github.com/cdlus/infer/internal/compose"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/pool"
)

// batch4Task holds pre-allocated dispatch parameters for 0-allocation 4-token batched CPU GEMM
// using ARMv8.6 I8MM (SMMLA) 2x4 hardware matrix multiply (and L1-weight-reusing fallback).
type batch4Task struct {
	weight   compose.MatrixView
	bias     []float32
	kd       kernel.MicroKernelDescriptor
	xF32     [4][]float32
	xQ8_0    [4][]byte
	xQ8_K    [4][]byte
	xSMMLA   []byte
	useSMMLA bool
	out      [4][]float32
	residual [4][]float32
	hasRes   bool
}

func (e *Engine) canBatchPrefill4() bool {
	return e.Plan.Spec.ExpertCount == 0
}

func needBatchQ8K(w compose.MatrixView, kd kernel.MicroKernelDescriptor) bool {
	return kd.InputMode == kernel.InputQ8_K && (!kernel.CanSMMLA4Shape(w.Type, w.Cols) || (w.Rows%2 != 0))
}

func (e *Engine) execBatchMatMul4(
	w compose.MatrixView,
	bias []float32,
	kd kernel.MicroKernelDescriptor,
	xF32 [4][]float32,
	xQ8_0 [4][]byte,
	xQ8_K [4][]byte,
	xSMMLA []byte,
	smmlaReady bool,
	out [4][]float32,
	residual [4][]float32,
	hasRes bool,
	numThreads int,
) {
	t := &e.b4Task
	t.weight = w
	t.bias = bias
	t.kd = kd
	t.xF32 = xF32
	t.xQ8_0 = xQ8_0
	t.xQ8_K = xQ8_K
	t.xSMMLA = xSMMLA
	t.useSMMLA = smmlaReady && kernel.CanSMMLA4Shape(w.Type, w.Cols)
	t.out = out
	t.residual = residual
	t.hasRes = hasRes

	if numThreads <= 1 || e.Pool == nil {
		batchMatMul4Worker(0, 1, unsafe.Pointer(e))
		return
	}
	e.Pool.Run(numThreads, batchMatMul4Worker, unsafe.Pointer(e))
}

func batchMatMul4Worker(workerID, numWorkers int, arg unsafe.Pointer) {
	e := (*Engine)(arg)
	t := &e.b4Task
	w := t.weight
	n := w.Rows
	k := w.Cols
	rb := w.RowBytes
	bias := t.bias
	hasRes := t.hasRes

	// Partition rows cleanly along 4-row boundaries (matches 4x4 SMMLA & I4 interleaved groups!)
	align := 4
	if !t.useSMMLA && t.kd.NR > align {
		align = t.kd.NR
	}
	start := ((workerID * n) / numWorkers)
	end := (((workerID + 1) * n) / numWorkers)
	if workerID > 0 {
		start = (start / align) * align
	}
	if workerID+1 < numWorkers {
		end = (end / align) * align
	}
	if start >= end {
		return
	}

	if t.useSMMLA {
		nBlocks := k / 32
		var o16 [16]float32
		r := start
		for ; r+4 <= end; r += 4 {
			kernel.Gemm4x4SMMLAAt(w.Type, w.Data, r, rb, t.xSMMLA, o16[:], nBlocks)
			if bias != nil {
				for rr := 0; rr < 4; rr++ {
					bv := bias[r+rr]
					base := rr * 4
					o16[base+0] += bv
					o16[base+1] += bv
					o16[base+2] += bv
					o16[base+3] += bv
				}
			}
			if hasRes {
				for tok := 0; tok < 4; tok++ {
					dst := t.out[tok]
					res := t.residual[tok]
					dst[r+0] = o16[0+tok] + res[r+0]
					dst[r+1] = o16[4+tok] + res[r+1]
					dst[r+2] = o16[8+tok] + res[r+2]
					dst[r+3] = o16[12+tok] + res[r+3]
				}
			} else {
				for tok := 0; tok < 4; tok++ {
					dst := t.out[tok]
					dst[r+0] = o16[0+tok]
					dst[r+1] = o16[4+tok]
					dst[r+2] = o16[8+tok]
					dst[r+3] = o16[12+tok]
				}
			}
		}
		var o0, o1 [4]float32
		for ; r+2 <= end; r += 2 {
			w0 := w.Data[r*rb : (r+1)*rb]
			w1 := w.Data[(r+1)*rb : (r+2)*rb]
			kernel.Gemm2x4SMMLA(w.Type, w0, w1, t.xSMMLA, o0[:], o1[:], nBlocks)
			if bias != nil {
				b0, b1 := bias[r], bias[r+1]
				for tok := 0; tok < 4; tok++ {
					o0[tok] += b0
					o1[tok] += b1
				}
			}
			if hasRes {
				for tok := 0; tok < 4; tok++ {
					t.out[tok][r] = o0[tok] + t.residual[tok][r]
					t.out[tok][r+1] = o1[tok] + t.residual[tok][r+1]
				}
			} else {
				for tok := 0; tok < 4; tok++ {
					t.out[tok][r] = o0[tok]
					t.out[tok][r+1] = o1[tok]
				}
			}
		}
		if r < end {
			// Rare odd tail row: fallback via SDOT kernel (use worker scratchpad for strictly 0 allocs!)
			var tile []float32
			if e.Pool != nil {
				tile = e.Pool.Scratch(workerID).A[:1]
			} else {
				tile = e.b4SingleTile[:1]
			}
			for tok := 0; tok < 4; tok++ {
				var xq []byte
				switch t.kd.InputMode {
				case kernel.InputQ8_0:
					xq = t.xQ8_0[tok]
				case kernel.InputQ8_K:
					xq = t.xQ8_K[tok]
				}
				t.kd.Fn(w.Data[r*rb:], rb, t.xF32[tok], xq, k, tile, 1)
				v := tile[0]
				if bias != nil {
					v += bias[r]
				}
				if hasRes {
					v += t.residual[tok][r]
				}
				t.out[tok][r] = v
			}
		}
		return
	}

	// L1-Cache-Resident Weight-Reuse Batched GEMM for Q4_K / Q6_K / IQ4 / F16 / F32!
	// Processes `blockN` weight rows across ALL 4 tokens while those weight rows stay 100% hot in L1!
	// Uses pool.WorkerScratch (never escapes stack arrays across indirect t.kd.Fn -> strictly 0 allocs!).
	blockN := 16
	if t.kd.NR > blockN {
		blockN = t.kd.NR
	}
	if blockN > pool.WorkerScratchSize {
		blockN = pool.WorkerScratchSize
	}
	var tileBuf []float32
	if e.Pool != nil {
		tileBuf = e.Pool.Scratch(workerID).A[:]
	} else {
		tileBuf = e.b4SingleTile[:]
	}
	for r := start; r < end; r += blockN {
		nr := blockN
		if r+nr > end {
			nr = end - r
		}
		wSlice := w.Data[r*rb:]
		tile := tileBuf[:nr]
		for tok := 0; tok < 4; tok++ {
			var xq []byte
			switch t.kd.InputMode {
			case kernel.InputQ8_0:
				xq = t.xQ8_0[tok]
			case kernel.InputQ8_K:
				xq = t.xQ8_K[tok]
			}
			t.kd.Fn(wSlice, rb, t.xF32[tok], xq, k, tile, nr)
			dst := t.out[tok][r : r+nr]
			if bias != nil {
				bs := bias[r : r+nr]
				if hasRes {
					rs := t.residual[tok][r : r+nr]
					for j := 0; j < nr; j++ {
						dst[j] = tile[j] + bs[j] + rs[j]
					}
				} else {
					for j := 0; j < nr; j++ {
						dst[j] = tile[j] + bs[j]
					}
				}
			} else if hasRes {
				rs := t.residual[tok][r : r+nr]
				for j := 0; j < nr; j++ {
					dst[j] = tile[j] + rs[j]
				}
			} else {
				copy(dst, tile[:nr])
			}
		}
	}
}

// forwardBatch4 executes 4 prompt tokens simultaneously through all Transformer layers using
// ARMv8.6 I8MM (SMMLA) 2x4 GEMM + L1-weight-reusing batch GEMM (4x lower DRAM weight traffic, 0 allocs!).
func (e *Engine) forwardBatch4(tokens []int, startPos int, computeFinalLogits bool) {
	plan := e.Plan
	isF32KV := e.KV.Cfg.DType == kvcache.DTypeF32
	rotHalf := plan.RotDim / 2

	// 1. Prepare 4 KV slots + Token Embedding Lookup into bx[0..3]
	var slots [4]int
	emb := &plan.TokenEmbd
	for b := 0; b < 4; b++ {
		tok := tokens[b]
		if tok < 0 || tok >= plan.VocabSize {
			tok = 0
		}
		slots[b] = e.KV.PrepareSlot(tok, startPos+b)
		rowOff := tok * emb.RowBytes
		kernel.DequantizeRow(emb.Type, emb.Data[rowOff:rowOff+emb.RowBytes], e.bx[b])
		if plan.Spec.EmbedScale != 0 && plan.Spec.EmbedScale != 1.0 {
			kernel.ScaleF32(e.bx[b], e.bx[b], plan.Spec.EmbedScale)
		}
	}

	dimBlks := plan.Dim / 32
	hidBlks := plan.HiddenDim / 32
	qBlks := (plan.NHeads * plan.HeadDim) / 32
	lCache := plan.Spec.ShortConvLCache
	dConv := lCache - 1
	maxT := 1
	if e.Pool != nil {
		maxT = e.Pool.MaxWorkers()
	}

	// 2. Transformer / Tri-Hybrid Layers
	for l := 0; l < plan.NLayers; l++ {
		lp := &plan.Layers[l]

		if lp.IsConv {
			// --- Tri-Hybrid ShortConv Sub-Block (LFM2 / LFM3) ---
			inW := lp.ShortConvInOp.Weight
			inKD := lp.ShortConvInOp.Recipe.Kernel
			inSMMLA := kernel.CanSMMLA4Shape(inW.Type, inW.Cols)
			inNeedQ8_0 := lp.ShortConvInNeedQ8_0 || inSMMLA
			inNeedQ8_K := needBatchQ8K(inW, inKD)
			for b := 0; b < 4; b++ {
				kernel.RMSNormF32(e.bxb[b], e.bx[b], lp.AttnNorm, plan.RMSNormEps)
				if inNeedQ8_0 {
					kernel.QuantizeQ8_0(e.bxb[b], e.bxQ8_0[b])
				}
				if inNeedQ8_K {
					kernel.QuantizeQ8_K(e.bxb[b], e.bxQ8_K[b])
				}
			}
			if inSMMLA {
				kernel.PackQ8_0ForSMMLA4(e.bxQ8_0[0], e.bxQ8_0[1], e.bxQ8_0[2], e.bxQ8_0[3], e.bxSMMLA, dimBlks)
			}
			e.execBatchMatMul4(inW, lp.ShortConvInOp.Bias, inKD, e.bxb, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, inSMMLA, e.bbcx, e.bx, false, maxT)

			// Causal 4-step depthwise ShortConv recurrence (exact sequential order 0 -> 1 -> 2 -> 3)
			stBase := lp.ConvLayerIdx * dConv * plan.Dim
			stSlice := e.convState[stBase : stBase+dConv*plan.Dim]
			var convOut [4][]float32
			for b := 0; b < 4; b++ {
				convOut[b] = e.bxb2[b][:plan.Dim]
				kernel.ShortConvStepF32(convOut[b], e.bbcx[b], stSlice, lp.ShortConvW, plan.Dim, lCache)
			}

			outW := lp.ShortConvOutOp.Weight
			outKD := lp.ShortConvOutOp.Recipe.Kernel
			outSMMLA := kernel.CanSMMLA4Shape(outW.Type, outW.Cols)
			outNeedQ8_0 := lp.ShortConvOutNeedQ8_0 || outSMMLA
			outNeedQ8_K := needBatchQ8K(outW, outKD)
			for b := 0; b < 4; b++ {
				if outNeedQ8_0 {
					kernel.QuantizeQ8_0(convOut[b], e.bxQ8_0[b])
				}
				if outNeedQ8_K {
					kernel.QuantizeQ8_K(convOut[b], e.bxQ8_K[b])
				}
			}
			if outSMMLA {
				kernel.PackQ8_0ForSMMLA4(e.bxQ8_0[0], e.bxQ8_0[1], e.bxQ8_0[2], e.bxQ8_0[3], e.bxSMMLA, dimBlks)
			}
			if lp.PostAttnNorm != nil {
				e.execBatchMatMul4(outW, lp.ShortConvOutOp.Bias, outKD, convOut, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, outSMMLA, e.bxb3, e.bx, false, maxT)
				for b := 0; b < 4; b++ {
					kernel.RMSNormF32(e.bxb3[b], e.bxb3[b], lp.PostAttnNorm, plan.RMSNormEps)
					kernel.AddInPlaceF32(e.bx[b], e.bxb3[b])
				}
			} else {
				e.execBatchMatMul4(outW, lp.ShortConvOutOp.Bias, outKD, convOut, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, outSMMLA, e.bx, e.bx, true, maxT)
			}
		} else {
			kvL := lp.KVLayerIdx

			// 2a. Pre-Attn RMSNorm + Quantize all 4 tokens ONCE (shared by Q, K, V, and optional AttnGate!)
			var qProj, kProj, vProj compose.SubProjection
			if lp.UseFusedQKV {
				qProj, kProj, vProj = lp.QKV.Projs[0], lp.QKV.Projs[1], lp.QKV.Projs[2]
			} else {
				qProj = compose.SubProjection{Weight: lp.QOp.Weight, Bias: lp.QOp.Bias, Kernel: lp.QOp.Recipe.Kernel}
				kProj = compose.SubProjection{Weight: lp.KOp.Weight, Bias: lp.KOp.Bias, Kernel: lp.KOp.Recipe.Kernel}
				vProj = compose.SubProjection{Weight: lp.VOp.Weight, Bias: lp.VOp.Bias, Kernel: lp.VOp.Recipe.Kernel}
			}
			needSMMLA := kernel.CanSMMLA4Shape(qProj.Weight.Type, qProj.Weight.Cols) ||
				kernel.CanSMMLA4Shape(kProj.Weight.Type, kProj.Weight.Cols) ||
				kernel.CanSMMLA4Shape(vProj.Weight.Type, vProj.Weight.Cols)
			if lp.HasAttnGate && kernel.CanSMMLA4Shape(lp.AttnGateOp.Weight.Type, lp.AttnGateOp.Weight.Cols) {
				needSMMLA = true
			}
			needQ8_0 := lp.QKVNeedQ8_0 || needSMMLA
			needQ8_K := needBatchQ8K(qProj.Weight, qProj.Kernel) ||
				needBatchQ8K(kProj.Weight, kProj.Kernel) ||
				needBatchQ8K(vProj.Weight, vProj.Kernel)
			if lp.HasAttnGate && needBatchQ8K(lp.AttnGateOp.Weight, lp.AttnGateOp.Recipe.Kernel) {
				needQ8_K = true
			}

			for b := 0; b < 4; b++ {
				kernel.RMSNormF32(e.bxb[b], e.bx[b], lp.AttnNorm, plan.RMSNormEps)
				if needQ8_0 {
					kernel.QuantizeQ8_0(e.bxb[b], e.bxQ8_0[b])
				}
				if needQ8_K {
					kernel.QuantizeQ8_K(e.bxb[b], e.bxQ8_K[b])
				}
			}
			if needSMMLA {
				kernel.PackQ8_0ForSMMLA4(e.bxQ8_0[0], e.bxQ8_0[1], e.bxQ8_0[2], e.bxQ8_0[3], e.bxSMMLA, dimBlks)
			}

			var kDests, vDests [4][]float32
			for b := 0; b < 4; b++ {
				if isF32KV {
					kDests[b] = e.KV.KeySliceF32(kvL, slots[b])
					vDests[b] = e.KV.ValSliceF32(kvL, slots[b])
				} else {
					kDests[b] = e.bk[b]
					vDests[b] = e.bv[b]
				}
			}

			// 2b. Batched Q, K, V (+ Optional LFM3 AttnGate) Projections
			e.execBatchMatMul4(qProj.Weight, qProj.Bias, qProj.Kernel, e.bxb, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, needSMMLA, e.bq, e.bx, false, maxT)
			e.execBatchMatMul4(kProj.Weight, kProj.Bias, kProj.Kernel, e.bxb, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, needSMMLA, kDests, e.bx, false, maxT)
			e.execBatchMatMul4(vProj.Weight, vProj.Bias, vProj.Kernel, e.bxb, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, needSMMLA, vDests, e.bx, false, maxT)
			if lp.HasAttnGate {
				agT := maxT
				if lp.AttnGateOp.Weight.Rows <= 32 {
					agT = 1
				}
				e.execBatchMatMul4(lp.AttnGateOp.Weight, lp.AttnGateOp.Bias, lp.AttnGateOp.Recipe.Kernel, e.bxb, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, needSMMLA, e.battnGate, e.bx, false, agT)
			}

			// 2c. Per-Head QK-Norm + RoPE + KV Store for b=0..3
			for b := 0; b < 4; b++ {
				sl := slots[b]
				cosRow := e.ropeCos[sl*rotHalf : (sl+1)*rotHalf]
				sinRow := e.ropeSin[sl*rotHalf : (sl+1)*rotHalf]
				if lp.UseSWARoPE && e.ropeCosSWA != nil {
					cosRow = e.ropeCosSWA[sl*rotHalf : (sl+1)*rotHalf]
					sinRow = e.ropeSinSWA[sl*rotHalf : (sl+1)*rotHalf]
				}
				if lp.QNorm != nil {
					kernel.RMSNormHeadsF32(e.bq[b], plan.NHeads, plan.HeadDim, lp.QNorm, plan.RMSNormEps)
				}
				if lp.KNorm != nil {
					kernel.RMSNormHeadsF32(kDests[b], plan.NKVHeads, plan.HeadDim, lp.KNorm, plan.RMSNormEps)
				}
				kernel.RoPEF32(e.bq[b], plan.NHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
				kernel.RoPEF32(kDests[b], plan.NKVHeads, plan.HeadDim, plan.RotDim, cosRow, sinRow, plan.RopeNeoX)
				if !isF32KV {
					e.KV.StoreKV(kvL, sl, kDests[b], vDests[b])
				}
			}

			// 2d. Causal Multi-Head GQA Attention for b=0..3 (+ Optional LFM3 Per-Head Gate)
			e.attnLayer = l
			e.attnKVLayer = kvL
			for b := 0; b < 4; b++ {
				e.attnQ = e.bq[b]
				e.attnOut = e.bxb2[b]
				e.attnPos = slots[b]
				if plan.AttnThreads <= 1 || e.Pool == nil || slots[b] < 4 {
					attnHeadsWorker(0, 1, unsafe.Pointer(e))
				} else {
					e.Pool.Run(plan.AttnThreads, attnHeadsWorker, unsafe.Pointer(e))
				}
				if lp.HasAttnGate {
					kernel.ApplyHeadGateF32(e.bxb2[b], e.battnGate[b], plan.NHeads, plan.HeadDim)
				}
			}

			// 2e. Batched AttnO Projection + Optional PostAttnNorm + Residual Add
			oSMMLA := kernel.CanSMMLA4Shape(lp.AttnOOp.Weight.Type, lp.AttnOOp.Weight.Cols)
			oNeedQ8_0 := lp.AttnONeedQ8_0 || oSMMLA
			oNeedQ8_K := needBatchQ8K(lp.AttnOOp.Weight, lp.AttnOOp.Recipe.Kernel)
			for b := 0; b < 4; b++ {
				if oNeedQ8_0 {
					kernel.QuantizeQ8_0(e.bxb2[b], e.bxQ8_0[b])
				}
				if oNeedQ8_K {
					kernel.QuantizeQ8_K(e.bxb2[b], e.bxQ8_K[b])
				}
			}
			if oSMMLA {
				kernel.PackQ8_0ForSMMLA4(e.bxQ8_0[0], e.bxQ8_0[1], e.bxQ8_0[2], e.bxQ8_0[3], e.bxSMMLA, qBlks)
			}
			if lp.PostAttnNorm != nil {
				e.execBatchMatMul4(lp.AttnOOp.Weight, lp.AttnOOp.Bias, lp.AttnOOp.Recipe.Kernel, e.bxb2, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, oSMMLA, e.bxb3, e.bx, false, maxT)
				for b := 0; b < 4; b++ {
					kernel.RMSNormF32(e.bxb3[b], e.bxb3[b], lp.PostAttnNorm, plan.RMSNormEps)
					kernel.AddInPlaceF32(e.bx[b], e.bxb3[b])
				}
			} else {
				e.execBatchMatMul4(lp.AttnOOp.Weight, lp.AttnOOp.Bias, lp.AttnOOp.Recipe.Kernel, e.bxb2, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, oSMMLA, e.bx, e.bx, true, maxT)
			}
		}

		// 2f. Pre-FFN RMSNorm + Quantize all 4 tokens ONCE (shared by Gate & Up!)
		var gateProj, upProj compose.SubProjection
		if lp.UseFusedSwiGLU {
			gateProj, upProj = lp.SwiGLU.Gate, lp.SwiGLU.Up
		} else {
			gateProj = compose.SubProjection{Weight: lp.GateOp.Weight, Bias: lp.GateOp.Bias, Kernel: lp.GateOp.Recipe.Kernel}
			upProj = compose.SubProjection{Weight: lp.UpOp.Weight, Bias: lp.UpOp.Bias, Kernel: lp.UpOp.Recipe.Kernel}
		}
		fSMMLA := kernel.CanSMMLA4Shape(gateProj.Weight.Type, gateProj.Weight.Cols) ||
			kernel.CanSMMLA4Shape(upProj.Weight.Type, upProj.Weight.Cols)
		fNeedQ8_0 := lp.FFNNeedQ8_0 || fSMMLA
		fNeedQ8_K := needBatchQ8K(gateProj.Weight, gateProj.Kernel) || needBatchQ8K(upProj.Weight, upProj.Kernel)
		for b := 0; b < 4; b++ {
			kernel.RMSNormF32(e.bxb[b], e.bx[b], lp.FFNNorm, plan.RMSNormEps)
			if fNeedQ8_0 {
				kernel.QuantizeQ8_0(e.bxb[b], e.bxQ8_0[b])
			}
			if fNeedQ8_K {
				kernel.QuantizeQ8_K(e.bxb[b], e.bxQ8_K[b])
			}
		}
		if fSMMLA {
			kernel.PackQ8_0ForSMMLA4(e.bxQ8_0[0], e.bxQ8_0[1], e.bxQ8_0[2], e.bxQ8_0[3], e.bxSMMLA, dimBlks)
		}

		// 2g. Batched FFN Gate & Up + SwiGLU/GeGLU
		e.execBatchMatMul4(gateProj.Weight, gateProj.Bias, gateProj.Kernel, e.bxb, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, fSMMLA, e.bhb, e.bx, false, maxT)
		e.execBatchMatMul4(upProj.Weight, upProj.Bias, upProj.Kernel, e.bxb, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, fSMMLA, e.bhb2, e.bx, false, maxT)
		for b := 0; b < 4; b++ {
			if plan.Spec.UseGeGLU {
				kernel.GeLUGLUF32(e.bhb[b], e.bhb[b], e.bhb2[b])
			} else {
				kernel.SwiGLUF32(e.bhb[b], e.bhb[b], e.bhb2[b])
			}
		}

		// 2h. Batched FFN Down + Optional PostFFNNorm + Residual Add
		dSMMLA := kernel.CanSMMLA4Shape(lp.FFNDownOp.Weight.Type, lp.FFNDownOp.Weight.Cols)
		dNeedQ8_0 := lp.FFNDownNeedQ8_0 || dSMMLA
		dNeedQ8_K := needBatchQ8K(lp.FFNDownOp.Weight, lp.FFNDownOp.Recipe.Kernel)
		for b := 0; b < 4; b++ {
			if dNeedQ8_0 {
				kernel.QuantizeQ8_0(e.bhb[b], e.bxQ8_0[b])
			}
			if dNeedQ8_K {
				kernel.QuantizeQ8_K(e.bhb[b], e.bxQ8_K[b])
			}
		}
		if dSMMLA {
			kernel.PackQ8_0ForSMMLA4(e.bxQ8_0[0], e.bxQ8_0[1], e.bxQ8_0[2], e.bxQ8_0[3], e.bxSMMLA, hidBlks)
		}
		if lp.PostFFNNorm != nil {
			e.execBatchMatMul4(lp.FFNDownOp.Weight, lp.FFNDownOp.Bias, lp.FFNDownOp.Recipe.Kernel, e.bhb, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, dSMMLA, e.bxb3, e.bx, false, maxT)
			for b := 0; b < 4; b++ {
				kernel.RMSNormF32(e.bxb3[b], e.bxb3[b], lp.PostFFNNorm, plan.RMSNormEps)
				kernel.AddInPlaceF32(e.bx[b], e.bxb3[b])
			}
		} else {
			e.execBatchMatMul4(lp.FFNDownOp.Weight, lp.FFNDownOp.Bias, lp.FFNDownOp.Recipe.Kernel, e.bhb, e.bxQ8_0, e.bxQ8_K, e.bxSMMLA, dSMMLA, e.bx, e.bx, true, maxT)
		}
	}

	if !computeFinalLogits {
		return
	}

	// 3. Final RMSNorm + LM Head ONLY on token 3 (last token of the prompt!)
	kernel.RMSNormF32(e.xb, e.bx[3], plan.OutputNorm, plan.RMSNormEps)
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
