package runtime

import (
	"encoding/binary"
	"math"
	"unsafe"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kernel"
)

type lmHeadTask struct {
	wData     []byte
	wRowBytes int
	wRows     int
	dim       int
	fn        kernel.MatVecTileFunc
	nr        int
	xF32      []float32
	xQuant    []byte
	out       []float32
}

func runLMHeadWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	t := (*lmHeadTask)(arg)
	nr := t.nr
	if nr < 1 {
		nr = 1
	}
	totalTiles := (t.wRows + nr - 1) / nr
	startTile := (workerID * totalTiles) / numWorkers
	endTile := ((workerID + 1) * totalTiles) / numWorkers
	startRow := startTile * nr
	endRow := endTile * nr
	if endRow > t.wRows {
		endRow = t.wRows
	}
	r := startRow
	for r+nr <= endRow {
		t.fn(t.wData[r*t.wRowBytes:], t.wRowBytes, t.xF32, t.xQuant, t.dim, t.out[r:r+nr], nr)
		r += nr
	}
	if r < endRow {
		rem := endRow - r
		t.fn(t.wData[r*t.wRowBytes:], t.wRowBytes, t.xF32, t.xQuant, t.dim, t.out[r:r+rem], rem)
	}
}

const npuVerifyBatch = 8

type lmHeadBatchArgmaxTask struct {
	wData      []byte
	wType      gguf.GGMLType
	wRowBytes  int
	wRows      int
	dim        int
	nBlocks    int
	nTokens    int
	useSMMLA   bool
	fn         kernel.MatVecTileFunc
	nr         int
	xF32       [npuVerifyBatch][]float32
	xQuant     [npuVerifyBatch][]byte
	xPacked0   []byte
	xPacked1   []byte
	outLogits  [npuVerifyBatch][]float32 // Optional full logit slices for sampled AR-8 verification
	workerBest [64][npuVerifyBatch]float32
	workerIdx  [64][npuVerifyBatch]int
}

func runLMHeadBatchLogitsWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	t := (*lmHeadBatchArgmaxTask)(arg)
	nTok := t.nTokens
	if t.useSMMLA {
		totalTiles := (t.wRows + 3) / 4
		startTile := (workerID * totalTiles) / numWorkers
		endTile := ((workerID + 1) * totalTiles) / numWorkers
		startRow := startTile * 4
		endRow := endTile * 4
		if endRow > t.wRows {
			endRow = t.wRows
		}
		var outA [16]float32
		var outB [16]float32
		r := startRow
		for r+4 <= endRow {
			wOff := r * t.wRowBytes
			kernel.Gemm4x4SMMLA(t.wType, t.wData[wOff:], t.wRowBytes, t.xPacked0, outA[:], t.nBlocks)
			if nTok > 4 {
				kernel.Gemm4x4SMMLA(t.wType, t.wData[wOff:], t.wRowBytes, t.xPacked1, outB[:], t.nBlocks)
			}
			limA := nTok
			if limA > 4 {
				limA = 4
			}
			for rr := 0; rr < 4; rr++ {
				rowIdx := r + rr
				base := rr * 4
				for k := 0; k < limA; k++ {
					t.outLogits[k][rowIdx] = outA[base+k]
				}
				for k := 4; k < nTok; k++ {
					t.outLogits[k][rowIdx] = outB[base+(k-4)]
				}
			}
			r += 4
		}
		if r < endRow {
			rem := endRow - r
			for k := 0; k < nTok; k++ {
				t.fn(t.wData[r*t.wRowBytes:], t.wRowBytes, t.xF32[k], t.xQuant[k], t.dim, t.outLogits[k][r:r+rem], rem)
			}
		}
		return
	}
	nr := t.nr
	if nr < 1 {
		nr = 1
	}
	totalTiles := (t.wRows + nr - 1) / nr
	startTile := (workerID * totalTiles) / numWorkers
	endTile := ((workerID + 1) * totalTiles) / numWorkers
	startRow := startTile * nr
	endRow := endTile * nr
	if endRow > t.wRows {
		endRow = t.wRows
	}
	for r := startRow; r < endRow; r += nr {
		cnt := nr
		if r+cnt > endRow {
			cnt = endRow - r
		}
		wSlice := t.wData[r*t.wRowBytes:]
		for k := 0; k < nTok; k++ {
			t.fn(wSlice, t.wRowBytes, t.xF32[k], t.xQuant[k], t.dim, t.outLogits[k][r:r+cnt], cnt)
		}
	}
}

func runLMHeadBatchArgmaxWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	t := (*lmHeadBatchArgmaxTask)(arg)
	nTok := t.nTokens
	var bestVal [npuVerifyBatch]float32
	var bestIdx [npuVerifyBatch]int
	for k := 0; k < nTok; k++ {
		bestVal[k] = -1e38
		bestIdx[k] = 0
	}

	if t.useSMMLA {
		totalTiles := (t.wRows + 3) / 4
		startTile := (workerID * totalTiles) / numWorkers
		endTile := ((workerID + 1) * totalTiles) / numWorkers
		startRow := startTile * 4
		endRow := endTile * 4
		if endRow > t.wRows {
			endRow = t.wRows
		}
		var outA [16]float32
		var outB [16]float32
		r := startRow
		for r+4 <= endRow {
			wOff := r * t.wRowBytes
			kernel.Gemm4x4SMMLA(t.wType, t.wData[wOff:], t.wRowBytes, t.xPacked0, outA[:], t.nBlocks)
			if nTok > 4 {
				kernel.Gemm4x4SMMLA(t.wType, t.wData[wOff:], t.wRowBytes, t.xPacked1, outB[:], t.nBlocks)
			}
			for rr := 0; rr < 4; rr++ {
				rowIdx := r + rr
				base := rr * 4
				limA := nTok
				if limA > 4 {
					limA = 4
				}
				for k := 0; k < limA; k++ {
					if v := outA[base+k]; v > bestVal[k] {
						bestVal[k] = v
						bestIdx[k] = rowIdx
					}
				}
				for k := 4; k < nTok; k++ {
					if v := outB[base+(k-4)]; v > bestVal[k] {
						bestVal[k] = v
						bestIdx[k] = rowIdx
					}
				}
			}
			r += 4
		}
		// Remaining <4 tail rows
		if r < endRow {
			rem := endRow - r
			var outTail [8]float32
			for k := 0; k < nTok; k++ {
				t.fn(t.wData[r*t.wRowBytes:], t.wRowBytes, t.xF32[k], t.xQuant[k], t.dim, outTail[:rem], rem)
				for rr := 0; rr < rem; rr++ {
					if v := outTail[rr]; v > bestVal[k] {
						bestVal[k] = v
						bestIdx[k] = r + rr
					}
				}
			}
		}
	} else {
		nr := t.nr
		if nr < 1 {
			nr = 1
		}
		totalTiles := (t.wRows + nr - 1) / nr
		startTile := (workerID * totalTiles) / numWorkers
		endTile := ((workerID + 1) * totalTiles) / numWorkers
		startRow := startTile * nr
		endRow := endTile * nr
		if endRow > t.wRows {
			endRow = t.wRows
		}
		var outTile [16]float32
		for r := startRow; r < endRow; r += nr {
			cnt := nr
			if r+cnt > endRow {
				cnt = endRow - r
			}
			wSlice := t.wData[r*t.wRowBytes:]
			for k := 0; k < nTok; k++ {
				t.fn(wSlice, t.wRowBytes, t.xF32[k], t.xQuant[k], t.dim, outTile[:cnt], cnt)
				for rr := 0; rr < cnt; rr++ {
					if v := outTile[rr]; v > bestVal[k] {
						bestVal[k] = v
						bestIdx[k] = r + rr
					}
				}
			}
		}
	}

	if workerID < len(t.workerBest) {
		t.workerBest[workerID] = bestVal
		t.workerIdx[workerID] = bestIdx
	}
}

// embedTokenToFP16 dequantizes a single token embedding row and writes it as FP16 into dst (0 allocs).
func (e *Engine) embedTokenToFP16(token int, dst []byte) {
	if token < 0 || token >= e.Spec.VocabSize {
		token = 0
	}
	row := e.embTI.Data[token*e.embRowBytes : (token+1)*e.embRowBytes]
	kernel.DequantizeRow(e.embTI.Type, row, e.xF32)
	scale := e.Spec.EmbedScale
	if scale != 1.0 && scale != 0 {
		for i := 0; i < e.Spec.Dim; i++ {
			binary.LittleEndian.PutUint16(dst[i*2:], kernel.F32ToF16(e.xF32[i]*scale))
		}
		return
	}
	for i := 0; i < e.Spec.Dim; i++ {
		binary.LittleEndian.PutUint16(dst[i*2:], kernel.F32ToF16(e.xF32[i]))
	}
}

// runLMHead converts final NPU FP16 hidden vector [Dim] -> FP32 and computes logits [VocabSize] (0 allocs).
func (e *Engine) runLMHead(xOutFP16 []byte) []float32 {
	dim := e.Spec.Dim
	for i := 0; i < dim; i++ {
		e.xF32[i] = kernel.F16ToF32(binary.LittleEndian.Uint16(xOutFP16[i*2:]))
	}
	switch e.lmKernel.InputMode {
	case kernel.InputQ8_0:
		kernel.QuantizeQ8_0(e.xF32, e.xQuant)
	case kernel.InputQ8_K:
		kernel.QuantizeQ8_K(e.xF32, e.xQuant)
	}
	e.lmPool.Run(e.lmThreads, runLMHeadWorker, unsafe.Pointer(&e.lmTask))
	if e.Spec.FinalSoftCap > 0 {
		capVal := float64(e.Spec.FinalSoftCap)
		invCap := 1.0 / capVal
		for i := range e.logits {
			e.logits[i] = float32(capVal * math.Tanh(float64(e.logits[i])*invCap))
		}
	}
	return e.logits
}

// runLMHeadBatchArgmax computes exact greedy argmax token IDs for n (1..8) consecutive FP16
// hidden states [n, Dim] in a single batched pass over LMHead weights (using ARMv8.6 I8MM
// SMMLA4 when supported) with strictly 0 heap allocations!
func (e *Engine) runLMHeadBatchArgmax(xOutFP16 []byte, n int, outArgmax []int) {
	if n <= 0 {
		return
	}
	if n > npuVerifyBatch {
		n = npuVerifyBatch
	}
	dim := e.Spec.Dim
	dimBytes := dim * 2
	if n == 1 {
		logits := e.runLMHead(xOutFP16[:dimBytes])
		best := 0
		bestV := logits[0]
		for i := 1; i < len(logits); i++ {
			if logits[i] > bestV {
				bestV = logits[i]
				best = i
			}
		}
		outArgmax[0] = best
		return
	}

	bt := &e.lmBatchTask
	bt.nTokens = n
	for k := 0; k < n; k++ {
		src := xOutFP16[k*dimBytes : (k+1)*dimBytes]
		dstF := bt.xF32[k]
		for i := 0; i < dim; i++ {
			dstF[i] = kernel.F16ToF32(binary.LittleEndian.Uint16(src[i*2:]))
		}
		switch e.lmKernel.InputMode {
		case kernel.InputQ8_0:
			kernel.QuantizeQ8_0(dstF, bt.xQuant[k])
		case kernel.InputQ8_K:
			kernel.QuantizeQ8_K(dstF, bt.xQuant[k])
		}
	}
	if bt.useSMMLA {
		// Pack tokens [0..3] (pad unused lanes with token 0)
		q0 := bt.xQuant[0]
		q1, q2, q3 := q0, q0, q0
		if n > 1 {
			q1 = bt.xQuant[1]
		}
		if n > 2 {
			q2 = bt.xQuant[2]
		}
		if n > 3 {
			q3 = bt.xQuant[3]
		}
		kernel.PackQ8_0ForSMMLA4(q0, q1, q2, q3, bt.xPacked0, bt.nBlocks)
		if n > 4 {
			q4 := bt.xQuant[4]
			q5, q6, q7 := q4, q4, q4
			if n > 5 {
				q5 = bt.xQuant[5]
			}
			if n > 6 {
				q6 = bt.xQuant[6]
			}
			if n > 7 {
				q7 = bt.xQuant[7]
			}
			kernel.PackQ8_0ForSMMLA4(q4, q5, q6, q7, bt.xPacked1, bt.nBlocks)
		}
	}

	nw := e.lmThreads
	if nw > len(bt.workerBest) {
		nw = len(bt.workerBest)
	}
	e.lmPool.Run(nw, runLMHeadBatchArgmaxWorker, unsafe.Pointer(bt))
	for k := 0; k < n; k++ {
		bestV := bt.workerBest[0][k]
		bestI := bt.workerIdx[0][k]
		for w := 1; w < nw; w++ {
			if bt.workerBest[w][k] > bestV {
				bestV = bt.workerBest[w][k]
				bestI = bt.workerIdx[w][k]
			}
		}
		outArgmax[k] = bestI
	}
}

// runLMHeadBatchLogits computes full logit vectors [n][VocabSize] for n (1..8) FP16
// hidden states in ONE batched SMMLA4 pass over LMHead weights (0 allocs after lazy init).
func (e *Engine) runLMHeadBatchLogits(xOutFP16 []byte, n int) {
	if n <= 0 {
		return
	}
	if n > npuVerifyBatch {
		n = npuVerifyBatch
	}
	bt := &e.lmBatchTask
	if bt.outLogits[0] == nil {
		for k := 0; k < npuVerifyBatch; k++ {
			bt.outLogits[k] = make([]float32, e.Spec.VocabSize)
		}
	}
	dim := e.Spec.Dim
	dimBytes := dim * 2
	bt.nTokens = n
	for k := 0; k < n; k++ {
		src := xOutFP16[k*dimBytes : (k+1)*dimBytes]
		dstF := bt.xF32[k]
		for i := 0; i < dim; i++ {
			dstF[i] = kernel.F16ToF32(binary.LittleEndian.Uint16(src[i*2:]))
		}
		switch e.lmKernel.InputMode {
		case kernel.InputQ8_0:
			kernel.QuantizeQ8_0(dstF, bt.xQuant[k])
		case kernel.InputQ8_K:
			kernel.QuantizeQ8_K(dstF, bt.xQuant[k])
		}
	}
	if bt.useSMMLA {
		q0 := bt.xQuant[0]
		q1, q2, q3 := q0, q0, q0
		if n > 1 {
			q1 = bt.xQuant[1]
		}
		if n > 2 {
			q2 = bt.xQuant[2]
		}
		if n > 3 {
			q3 = bt.xQuant[3]
		}
		kernel.PackQ8_0ForSMMLA4(q0, q1, q2, q3, bt.xPacked0, bt.nBlocks)
		if n > 4 {
			q4 := bt.xQuant[4]
			q5, q6, q7 := q4, q4, q4
			if n > 5 {
				q5 = bt.xQuant[5]
			}
			if n > 6 {
				q6 = bt.xQuant[6]
			}
			if n > 7 {
				q7 = bt.xQuant[7]
			}
			kernel.PackQ8_0ForSMMLA4(q4, q5, q6, q7, bt.xPacked1, bt.nBlocks)
		}
	}
	nw := e.lmThreads
	if nw > len(bt.workerBest) {
		nw = len(bt.workerBest)
	}
	e.lmPool.Run(nw, runLMHeadBatchLogitsWorker, unsafe.Pointer(bt))
	if e.Spec.FinalSoftCap > 0 {
		capVal := float64(e.Spec.FinalSoftCap)
		invCap := 1.0 / capVal
		for k := 0; k < n; k++ {
			lg := bt.outLogits[k]
			for i := range lg {
				lg[i] = float32(capVal * math.Tanh(float64(lg[i])*invCap))
			}
		}
	}
}
