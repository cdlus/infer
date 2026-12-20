package compose

import (
	"unsafe"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/pool"
)

// MaxTileN is the stack-allocated L1-resident tile height used by composable epilogues.
const MaxTileN = 64

// EpilogueFlags is a bitmask of composable post-MatVec micro-operations applied
// directly to each L1-resident output tile before moving to the next tile.
// Combining Producer + EpilogueFlags gives the effect of a custom fused hardware kernel
// without needing N x M monolithic hand-written kernels.
type EpilogueFlags uint32

const (
	EpiNone        EpilogueFlags = 0
	EpiAddBias     EpilogueFlags = 1 << iota // tile[j] += bias[row+j]
	EpiSiLU                                  // tile[j] = silu(tile[j])
	EpiScale                                 // tile[j] *= scale
	EpiAddResidual                           // out[row+j] = tile[j] + residual[row+j] (fused residual add!)
	EpiGeLU                                  // tile[j] = gelu_tanh(tile[j])
	EpiMulResidual                           // out[row+j] = tile[j] * residual[row+j] (fused Gate*Up mul!)
)

// MatrixView is a zero-copy descriptor of a quantized or float weight matrix stored in mmap memory.
type MatrixView struct {
	Data     []byte
	Rows     int // N (output dimension)
	Cols     int // K (input dimension)
	RowBytes int
	Type     gguf.GGMLType
}

// Recipe specifies the hardware- and model-tuned execution parameters chosen by the Co-Design Planner
// for a specific matrix shape on the host CPU.
type Recipe struct {
	Kernel       kernel.MicroKernelDescriptor
	BlockN       int  // L1-resident output tile height (multiple of Kernel.NR, <= MaxTileN)
	NumThreads   int  // Optimal thread count discovered by hwprobe x modelprobe
	UseDynamic   bool // Use work-stealing if uneven/heterogeneous cores benefit
	DynamicChunk int  // Optional row chunk size for UseDynamic (0 -> BlockN)
}

// MatVecOp represents a vertically composed MatVec + Epilogue chain.
// Stored by value inside pre-allocated ExecutionPlan structs (0 heap allocations at runtime).
type MatVecOp struct {
	Weight   MatrixView
	Bias     []float32 // optional (used when Epilogue & EpiAddBias != 0)
	Epilogue EpilogueFlags
	Scale    float32
	Recipe   Recipe

	// Runtime call parameters stored inside the struct so pool.Run passes unsafe.Pointer(op)
	// with strictly 0 heap allocations.
	poolRef       *pool.Pool
	singleScratch pool.WorkerScratch
	xF32          []float32
	xQuant        []byte
	out           []float32
	residual      []float32

	// Per-worker argmax reduction slots for ExecuteArgMax (0 heap allocations).
	argMaxVal [64]float32
	argMaxIdx [64]int
}

// Execute runs the composed Producer + Epilogue pipeline across Recipe.NumThreads workers.
// Performs 0 heap allocations.
func (op *MatVecOp) Execute(p *pool.Pool, xF32 []float32, xQuant []byte, out []float32, residual []float32) {
	op.poolRef = p
	op.xF32 = xF32
	op.xQuant = xQuant
	op.out = out
	op.residual = residual

	nt := op.Recipe.NumThreads
	if nt <= 1 || p == nil {
		runMatVecRange(op, 0, 0, op.Weight.Rows)
		return
	}
	if op.Recipe.UseDynamic {
		chunk := op.Recipe.DynamicChunk
		if chunk <= 0 {
			chunk = op.Recipe.BlockN
		}
		if chunk < 16 {
			chunk = 16
		}
		if nr := op.Recipe.Kernel.NR; nr > 1 {
			chunk = ((chunk + nr - 1) / nr) * nr
		}
		p.ParallelForDynamic(nt, op.Weight.Rows, chunk, matVecDynamicWorker, unsafe.Pointer(op))
		return
	}
	p.Run(nt, matVecStaticWorker, unsafe.Pointer(op))
}

// ExecuteArgMax computes argmax_i (W @ x)[i] directly in per-worker L1 tiles without
// writing or re-reading the full vocab logits buffer in DRAM (0 heap allocations).
func (op *MatVecOp) ExecuteArgMax(p *pool.Pool, xF32 []float32, xQuant []byte) int {
	op.poolRef = p
	op.xF32 = xF32
	op.xQuant = xQuant

	nt := op.Recipe.NumThreads
	if nt > len(op.argMaxVal) {
		nt = len(op.argMaxVal)
	}
	if nt <= 1 || p == nil {
		op.argMaxVal[0] = -3.4028235e38
		op.argMaxIdx[0] = 0
		runMatVecArgMaxRange(op, 0, 0, op.Weight.Rows)
		return op.argMaxIdx[0]
	}
	if nt > p.MaxWorkers() {
		nt = p.MaxWorkers()
	}
	for i := 0; i < nt; i++ {
		op.argMaxVal[i] = -3.4028235e38
		op.argMaxIdx[i] = -1
	}
	if op.Recipe.UseDynamic {
		chunk := op.Recipe.DynamicChunk
		if chunk <= 0 {
			chunk = 2048
		}
		if nr := op.Recipe.Kernel.NR; nr > 1 {
			chunk = ((chunk + nr - 1) / nr) * nr
		}
		p.ParallelForDynamic(nt, op.Weight.Rows, chunk, matVecArgMaxDynamicWorker, unsafe.Pointer(op))
	} else {
		p.Run(nt, matVecArgMaxStaticWorker, unsafe.Pointer(op))
	}
	bestVal := op.argMaxVal[0]
	bestIdx := op.argMaxIdx[0]
	for i := 1; i < nt; i++ {
		if op.argMaxIdx[i] >= 0 && op.argMaxVal[i] > bestVal {
			bestVal = op.argMaxVal[i]
			bestIdx = op.argMaxIdx[i]
		}
	}
	if bestIdx < 0 {
		return 0
	}
	return bestIdx
}

func matVecArgMaxStaticWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	op := (*MatVecOp)(arg)
	n := op.Weight.Rows
	nr := op.Recipe.Kernel.NR
	if nr < 8 {
		nr = 8
	}
	totalTiles := (n + nr - 1) / nr
	start := ((workerID * totalTiles) / numWorkers) * nr
	end := (((workerID + 1) * totalTiles) / numWorkers) * nr
	if start >= n {
		return
	}
	if end > n {
		end = n
	}
	runMatVecArgMaxRange(op, workerID, start, end)
}

func matVecArgMaxDynamicWorker(workerID, start, end int, arg unsafe.Pointer) {
	runMatVecArgMaxRange((*MatVecOp)(arg), workerID, start, end)
}

func runMatVecArgMaxRange(op *MatVecOp, workerID, start, end int) {
	wData := op.Weight.Data
	rb := op.Weight.RowBytes
	k := op.Weight.Cols
	xF32 := op.xF32
	xQuant := op.xQuant
	fn := op.Recipe.Kernel.Fn
	var tile []float32
	if op.poolRef != nil {
		tile = op.poolRef.Scratch(workerID).A[:]
	} else {
		tile = op.singleScratch.A[:]
	}
	bestVal := op.argMaxVal[workerID]
	bestIdx := op.argMaxIdx[workerID]
	const step = MaxTileN // 64 rows per L1 tile (matches 8 x NR=8!)
	for row := start; row < end; row += step {
		cnt := step
		if row+cnt > end {
			cnt = end - row
		}
		fn(wData[row*rb:], rb, xF32, xQuant, k, tile[:cnt], cnt)
		if len(op.Bias) >= row+cnt {
			bias := op.Bias[row : row+cnt]
			for j := 0; j < cnt; j++ {
				v := tile[j] + bias[j]
				if v > bestVal {
					bestVal = v
					bestIdx = row + j
				}
			}
		} else {
			for j := 0; j < cnt; j++ {
				if v := tile[j]; v > bestVal {
					bestVal = v
					bestIdx = row + j
				}
			}
		}
	}
	op.argMaxVal[workerID] = bestVal
	op.argMaxIdx[workerID] = bestIdx
}

func matVecStaticWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	op := (*MatVecOp)(arg)
	n := op.Weight.Rows
	nr := op.Recipe.Kernel.NR
	if nr < 1 {
		nr = 1
	}
	// Partition rows aligned to NR so every worker hits the fast multi-row micro-kernel!
	totalTiles := (n + nr - 1) / nr
	startTile := (workerID * totalTiles) / numWorkers
	endTile := ((workerID + 1) * totalTiles) / numWorkers
	start := startTile * nr
	end := endTile * nr
	if start >= n {
		return
	}
	if end > n {
		end = n
	}
	runMatVecRange(op, workerID, start, end)
}

func matVecDynamicWorker(workerID, start, end int, arg unsafe.Pointer) {
	runMatVecRange((*MatVecOp)(arg), workerID, start, end)
}

// runMatVecRange executes Producer -> Epilogue Chain on rows [start, end) using a pre-allocated
// per-worker L1 tile buffer so intermediate values never touch main memory or heap-escape.
func runMatVecRange(op *MatVecOp, workerID, start, end int) {
	wData := op.Weight.Data
	rb := op.Weight.RowBytes
	k := op.Weight.Cols
	xF32 := op.xF32
	xQuant := op.xQuant
	out := op.out
	fn := op.Recipe.Kernel.Fn
	nr := op.Recipe.Kernel.NR
	if nr < 1 {
		nr = 1
	}
	blockN := op.Recipe.BlockN
	if blockN < nr {
		blockN = nr
	}
	if blockN > MaxTileN {
		blockN = MaxTileN
	}
	epi := op.Epilogue

	// Fast path: no epilogue -> write directly into out slice in ONE micro-kernel sweep!
	if epi == EpiNone {
		fn(wData[start*rb:], rb, xF32, xQuant, k, out[start:end], end-start)
		return
	}

	// Composed vertical fusion path: produce blockN rows into pre-allocated L1 tile,
	// apply all epilogue stages while tile is hot in L1/registers, then commit once.
	var tile []float32
	if op.poolRef != nil {
		tile = op.poolRef.Scratch(workerID).A[:]
	} else {
		tile = op.singleScratch.A[:]
	}
	for row := start; row < end; row += blockN {
		cnt := blockN
		if row+cnt > end {
			cnt = end - row
		}
		// Stage 1: Producer micro-kernel fills tile[0:cnt] in ONE call
		fn(wData[row*rb:], rb, xF32, xQuant, k, tile[:cnt], cnt)
		// Stage 2: Composable Epilogue Chain (in L1/registers)
		if epi&EpiAddBias != 0 && len(op.Bias) >= row+cnt {
			bias := op.Bias[row : row+cnt]
			for j := 0; j < cnt; j++ {
				tile[j] += bias[j]
			}
		}
		if epi&EpiScale != 0 {
			sc := op.Scale
			for j := 0; j < cnt; j++ {
				tile[j] *= sc
			}
		}
		if epi&EpiSiLU != 0 {
			for j := 0; j < cnt; j++ {
				v := tile[j]
				tile[j] = v / (1.0 + kernel.FastExpF32(-v))
			}
		}
		if epi&EpiAddResidual != 0 {
			res := op.residual[row : row+cnt]
			dst := out[row : row+cnt]
			for j := 0; j < cnt; j++ {
				dst[j] = tile[j] + res[j]
			}
		} else {
			copy(out[row:row+cnt], tile[:cnt])
		}
	}
}

// =========================================================================
// Horizontal Composition 1: Shared-Input Multi-Projection (e.g. Fused Q + K + V)
// Dispatches 3 projections sharing the SAME input activation in a SINGLE worker barrier!
// Supports heterogeneous quant types across Q, K, V (e.g. Q4_K + Q4_K + Q6_K).
// =========================================================================

type SubProjection struct {
	Weight MatrixView
	Bias   []float32
	Kernel kernel.MicroKernelDescriptor
}

type HorizontalQKVOp struct {
	Projs      [3]SubProjection
	NumThreads int
	BlockN     int
	UseDynamic bool
	DynChunk   int

	// Runtime slots (0 heap allocations)
	xF32   []float32
	xQ8_0  []byte
	xQ8_K  []byte
	outs   [3][]float32
	totalN int
}

// Execute computes Q, K, V in a single parallel barrier sharing quantized x in L1.
func (op *HorizontalQKVOp) Execute(p *pool.Pool, xF32 []float32, xQ8_0, xQ8_K []byte, outQ, outK, outV []float32) {
	op.xF32 = xF32
	op.xQ8_0 = xQ8_0
	op.xQ8_K = xQ8_K
	op.outs[0] = outQ
	op.outs[1] = outK
	op.outs[2] = outV
	op.totalN = op.Projs[0].Weight.Rows + op.Projs[1].Weight.Rows + op.Projs[2].Weight.Rows

	if op.NumThreads <= 1 || p == nil {
		runQKVRange(op, 0, op.totalN)
		return
	}
	if op.UseDynamic {
		chunk := op.DynChunk
		if chunk <= 0 {
			chunk = 128
		}
		if chunk%8 != 0 {
			chunk = ((chunk + 7) / 8) * 8
		}
		p.ParallelForDynamic(op.NumThreads, op.totalN, chunk, qkvDynamicWorker, unsafe.Pointer(op))
		return
	}
	p.Run(op.NumThreads, qkvWorker, unsafe.Pointer(op))
}

func qkvDynamicWorker(_ int, gStart, gEnd int, arg unsafe.Pointer) {
	runQKVRange((*HorizontalQKVOp)(arg), gStart, gEnd)
}

func qkvWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	op := (*HorizontalQKVOp)(arg)
	// Align global row partition to 8 rows when divisible so NR=8 kernels hit clean boundaries.
	align := 4
	if op.totalN%8 == 0 && op.Projs[0].Weight.Rows%8 == 0 && op.Projs[1].Weight.Rows%8 == 0 {
		align = 8
	}
	totalTiles := (op.totalN + align - 1) / align
	gStart := ((workerID * totalTiles) / numWorkers) * align
	gEnd := (((workerID + 1) * totalTiles) / numWorkers) * align
	if gStart >= op.totalN {
		return
	}
	if gEnd > op.totalN {
		gEnd = op.totalN
	}
	runQKVRange(op, gStart, gEnd)
}

func runQKVRange(op *HorizontalQKVOp, gStart, gEnd int) {
	offset := 0
	for pIdx := 0; pIdx < 3; pIdx++ {
		proj := &op.Projs[pIdx]
		n := proj.Weight.Rows
		pStart := gStart - offset
		pEnd := gEnd - offset
		offset += n
		if pEnd <= 0 || pStart >= n {
			continue
		}
		if pStart < 0 {
			pStart = 0
		}
		if pEnd > n {
			pEnd = n
		}

		var xq []byte
		switch proj.Kernel.InputMode {
		case kernel.InputQ8_0:
			xq = op.xQ8_0
		case kernel.InputQ8_K:
			xq = op.xQ8_K
		}

		wData := proj.Weight.Data
		rb := proj.Weight.RowBytes
		k := proj.Weight.Cols
		out := op.outs[pIdx]
		fn := proj.Kernel.Fn
		cnt := pEnd - pStart
		fn(wData[pStart*rb:], rb, op.xF32, xq, k, out[pStart:pEnd], cnt)
		if len(proj.Bias) >= pEnd {
			for r := pStart; r < pEnd; r++ {
				out[r] += proj.Bias[r]
			}
		}
	}
}

// =========================================================================
// Horizontal + Vertical Composition 2: Fused Gate + Up + SwiGLU
// Computes out[i] = silu((W_gate @ x)[i]) * (W_up @ x)[i] tile-by-tile in L1!
// Eliminates:
//   - 2 parallel barriers (3 barriers -> 1 barrier!)
//   - Full-width intermediate gate/up memory round-trips
//   - Duplicate input activation quantization
// =========================================================================

type FusedSwiGLUOp struct {
	Gate       SubProjection
	Up         SubProjection
	UseGeGLU   bool // true for Gemma 1/2/3 GeGLU; false for SiLU SwiGLU
	NumThreads int
	BlockN     int
	UseDynamic bool
	DynChunk   int

	// Runtime slots (0 heap allocations)
	poolRef       *pool.Pool
	singleScratch pool.WorkerScratch
	xF32          []float32
	xQ8_0         []byte
	xQ8_K         []byte
	out           []float32
	outQ8_0       []byte // optional: quantize SwiGLU output directly to Q8_0 in parallel inside L1!
}

// Execute runs the fused Gate+Up+SwiGLU composition with 0 heap allocations.
func (op *FusedSwiGLUOp) Execute(p *pool.Pool, xF32 []float32, xQ8_0, xQ8_K []byte, out []float32) {
	op.ExecuteQuantQ8(p, xF32, xQ8_0, xQ8_K, out, nil)
}

// ExecuteQuantQ8 runs fused Gate+Up+SwiGLU/GeGLU and (when outQ8_0 != nil and rows%32==0)
// quantizes each worker's L1 output tile directly into outQ8_0 in parallel (0 heap allocations).
func (op *FusedSwiGLUOp) ExecuteQuantQ8(p *pool.Pool, xF32 []float32, xQ8_0, xQ8_K []byte, out []float32, outQ8_0 []byte) {
	op.poolRef = p
	op.xF32 = xF32
	op.xQ8_0 = xQ8_0
	op.xQ8_K = xQ8_K
	op.out = out
	op.outQ8_0 = outQ8_0

	if op.NumThreads <= 1 || p == nil {
		runFusedSwiGLURange(op, 0, 0, op.Gate.Weight.Rows)
		return
	}
	if op.UseDynamic {
		n := op.Gate.Weight.Rows
		chunk := op.DynChunk
		if chunk <= 0 {
			chunk = 128
		}
		if chunk%32 != 0 {
			chunk = ((chunk + 31) / 32) * 32
		}
		p.ParallelForDynamic(op.NumThreads, n, chunk, fusedSwiGLUDynamicWorker, unsafe.Pointer(op))
		return
	}
	p.Run(op.NumThreads, fusedSwiGLUWorker, unsafe.Pointer(op))
}

func fusedSwiGLUDynamicWorker(workerID, start, end int, arg unsafe.Pointer) {
	runFusedSwiGLURange((*FusedSwiGLUOp)(arg), workerID, start, end)
}

func fusedSwiGLUWorker(workerID, numWorkers int, arg unsafe.Pointer) {
	op := (*FusedSwiGLUOp)(arg)
	n := op.Gate.Weight.Rows
	nr := op.Gate.Kernel.NR
	if op.Up.Kernel.NR > nr {
		nr = op.Up.Kernel.NR
	}
	if nr < 1 {
		nr = 1
	}
	quantQ8 := len(op.outQ8_0) > 0 && n%32 == 0
	partAlign := nr
	if quantQ8 && partAlign < 32 {
		partAlign = 32
	} else if !quantQ8 && n%8 == 0 && partAlign < 8 {
		partAlign = 8
	}
	totalTiles := (n + partAlign - 1) / partAlign
	start := ((workerID * totalTiles) / numWorkers) * partAlign
	end := (((workerID + 1) * totalTiles) / numWorkers) * partAlign
	if start >= n {
		return
	}
	if end > n {
		end = n
	}
	runFusedSwiGLURange(op, workerID, start, end)
}

func runFusedSwiGLURange(op *FusedSwiGLUOp, workerID, start, end int) {
	n := op.Gate.Weight.Rows
	nr := op.Gate.Kernel.NR
	if op.Up.Kernel.NR > nr {
		nr = op.Up.Kernel.NR
	}
	if nr < 1 {
		nr = 1
	}
	quantQ8 := len(op.outQ8_0) > 0 && n%32 == 0
	partAlign := nr
	if quantQ8 && partAlign < 32 {
		partAlign = 32
	} else if !quantQ8 && n%8 == 0 && partAlign < 8 {
		partAlign = 8
	}
	blockN := op.BlockN
	if blockN < partAlign {
		blockN = partAlign
	}
	if blockN > MaxTileN {
		blockN = MaxTileN
	}
	if quantQ8 {
		blockN = (blockN / 32) * 32
		if blockN < 32 {
			blockN = 32
		}
	}

	var xqGate, xqUp []byte
	switch op.Gate.Kernel.InputMode {
	case kernel.InputQ8_0:
		xqGate = op.xQ8_0
	case kernel.InputQ8_K:
		xqGate = op.xQ8_K
	}
	switch op.Up.Kernel.InputMode {
	case kernel.InputQ8_0:
		xqUp = op.xQ8_0
	case kernel.InputQ8_K:
		xqUp = op.xQ8_K
	}

	gW := op.Gate.Weight.Data
	gRB := op.Gate.Weight.RowBytes
	gK := op.Gate.Weight.Cols
	gFn := op.Gate.Kernel.Fn

	uW := op.Up.Weight.Data
	uRB := op.Up.Weight.RowBytes
	uK := op.Up.Weight.Cols
	uFn := op.Up.Kernel.Fn

	out := op.out
	outQ8 := op.outQ8_0
	var gateTile, upTile []float32
	if op.poolRef != nil {
		sc := op.poolRef.Scratch(workerID)
		gateTile = sc.A[:]
		upTile = sc.B[:]
	} else {
		gateTile = op.singleScratch.A[:]
		upTile = op.singleScratch.B[:]
	}

	for row := start; row < end; row += blockN {
		cnt := blockN
		if row+cnt > end {
			cnt = end - row
		}
		// Compute Gate tile in L1 (single micro-kernel call)
		gFn(gW[row*gRB:], gRB, op.xF32, xqGate, gK, gateTile[:cnt], cnt)
		// Compute Up tile in L1 (reusing hot x in L1!)
		uFn(uW[row*uRB:], uRB, op.xF32, xqUp, uK, upTile[:cnt], cnt)
		// Fuse NEON SwiGLU / GeGLU epilogue right in L1/registers!
		dst := out[row : row+cnt]
		if op.UseGeGLU {
			kernel.GeLUGLUF32(dst, gateTile[:cnt], upTile[:cnt])
		} else {
			kernel.SwiGLUF32(dst, gateTile[:cnt], upTile[:cnt])
		}
		if quantQ8 {
			qOff := (row / 32) * kernel.Q8_0BlockBytes
			kernel.QuantizeQ8_0(dst, outQ8[qOff:qOff+(cnt/32)*kernel.Q8_0BlockBytes])
		}
	}
}
