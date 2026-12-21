package runtime

import (
	"fmt"
	"math"
	"math/rand"
	goruntime "runtime"
	"time"
	"unsafe"

	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/cuda/ptx"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/tokenizer"
)

// TrainConfig specifies architecture and optimization hyperparameters for from-scratch
// pure-Go CUDA Transformer pretraining (Llama / Qwen2-style: RMSNorm, RoPE, GQA, SwiGLU).
type TrainConfig struct {
	// Model architecture
	Name          string
	Arch          string // "llama" (interleaved RoPE, default) or "qwen2" (NeoX split-half RoPE)
	VocabSize     int
	Dim           int
	HiddenDim     int // SwiGLU intermediate dim (default: roundUp64(8*Dim/3))
	NLayers       int
	NHeads        int
	NKVHeads      int // GQA KV heads (default: NHeads)
	HeadDim       int // default: Dim / NHeads
	MaxSeqLen     int // Sequence length T per training example
	BatchSize     int // Micro-batch size B
	RMSNormEps    float32
	RopeFreqBase  float32
	TieEmbeddings bool // Share token_embd.weight and output.weight (default true)

	// Optimization
	LR             float32
	MinLR          float32
	WarmupSteps    int
	MaxSteps       int
	GradAccumSteps int
	WeightDecay    float32
	Beta1          float32
	Beta2          float32
	AdamEps        float32
	GradClip       float32
	UseTensorCores bool // Use FP16 Tensor Core GEMMs with FP32 master weights/accum
	DeviceIndex    int
	Seed           uint64
}

// DefaultTrainConfig returns sensible defaults for from-scratch pretraining.
func DefaultTrainConfig() TrainConfig {
	return TrainConfig{
		Name:           "infer-scratch",
		Arch:           "llama",
		Dim:            256,
		NLayers:        6,
		NHeads:         4,
		NKVHeads:       2,
		MaxSeqLen:      256,
		BatchSize:      8,
		RMSNormEps:     1e-5,
		RopeFreqBase:   10000.0,
		TieEmbeddings:  true,
		LR:             1e-3,
		MinLR:          1e-4,
		WarmupSteps:    20,
		MaxSteps:       500,
		GradAccumSteps: 1,
		WeightDecay:    0.1,
		Beta1:          0.9,
		Beta2:          0.95,
		AdamEps:        1e-8,
		GradClip:       1.0,
		UseTensorCores: true,
		Seed:           42,
	}
}

func (c *TrainConfig) normalize() error {
	if c.Name == "" {
		c.Name = "infer-scratch"
	}
	if c.Arch == "" {
		c.Arch = "llama"
	}
	if c.VocabSize <= 0 {
		return fmt.Errorf("train: VocabSize must be > 0")
	}
	if c.Dim <= 0 || c.NLayers <= 0 || c.NHeads <= 0 {
		return fmt.Errorf("train: Dim, NLayers, NHeads must be > 0")
	}
	if c.HeadDim <= 0 {
		if c.Dim%c.NHeads != 0 {
			return fmt.Errorf("train: Dim=%d not divisible by NHeads=%d", c.Dim, c.NHeads)
		}
		c.HeadDim = c.Dim / c.NHeads
	}
	if c.HeadDim > 256 || c.HeadDim%2 != 0 {
		return fmt.Errorf("train: HeadDim=%d must be even and <= 256", c.HeadDim)
	}
	if c.NKVHeads <= 0 {
		c.NKVHeads = c.NHeads
	}
	if c.NHeads%c.NKVHeads != 0 {
		return fmt.Errorf("train: NHeads=%d not divisible by NKVHeads=%d", c.NHeads, c.NKVHeads)
	}
	if c.HiddenDim <= 0 {
		h := (c.Dim * 8) / 3
		c.HiddenDim = ((h + 63) / 64) * 64
	}
	if c.MaxSeqLen <= 0 {
		c.MaxSeqLen = 256
	}
	if c.BatchSize <= 0 {
		c.BatchSize = 4
	}
	if c.RMSNormEps <= 0 {
		c.RMSNormEps = 1e-5
	}
	if c.RopeFreqBase <= 0 {
		c.RopeFreqBase = 10000.0
	}
	if c.LR <= 0 {
		c.LR = 3e-4
	}
	if c.MinLR <= 0 {
		c.MinLR = c.LR * 0.1
	}
	if c.MaxSteps <= 0 {
		c.MaxSteps = 100
	}
	if c.GradAccumSteps <= 0 {
		c.GradAccumSteps = 1
	}
	if c.Beta1 <= 0 {
		c.Beta1 = 0.9
	}
	if c.Beta2 <= 0 {
		c.Beta2 = 0.95
	}
	if c.AdamEps <= 0 {
		c.AdamEps = 1e-8
	}
	if c.GradClip <= 0 {
		c.GradClip = 1.0
	}
	return nil
}

type trainParam struct {
	name     string
	dims     []uint64 // GGUF order: [Cols (K), Rows (N)] for 2D, [D] for 1D
	numElems int
	decay    bool // apply AdamW weight decay (true for 2D weights, false for 1D norms)
	w        driver.DevicePtr
	g        driver.DevicePtr
	m        driver.DevicePtr
	v        driver.DevicePtr
}

type trainLayerParams struct {
	attnNorm *trainParam
	wq       *trainParam
	wk       *trainParam
	wv       *trainParam
	wo       *trainParam
	ffnNorm  *trainParam
	w1       *trainParam // ffn_gate
	w3       *trainParam // ffn_up
	w2       *trainParam // ffn_down
}

type trainLayerAct struct {
	xIn     driver.DevicePtr // [M, D]
	xNorm1  driver.DevicePtr // [M, D]
	invRms1 driver.DevicePtr // [M]
	q       driver.DevicePtr // [M, qDim]
	k       driver.DevicePtr // [M, kvDim]
	v       driver.DevicePtr // [M, kvDim]
	attnOut driver.DevicePtr // [M, qDim]
	lse     driver.DevicePtr // [M, nH]
	xMid    driver.DevicePtr // [M, D]
	xNorm2  driver.DevicePtr // [M, D]
	invRms2 driver.DevicePtr // [M]
	gate    driver.DevicePtr // [M, H]
	up      driver.DevicePtr // [M, H]
	ffnAct  driver.DevicePtr // [M, H]
}

// Trainer is a standalone pure-Go CUDA Transformer pretraining engine with zero cuBLAS/nvcc
// dependencies, exact autodiff, FP16 Tensor Core / FP32 GEMMs, AdamW, and direct GGUF v3 export.
type Trainer struct {
	Cfg         TrainConfig
	Info        driver.DeviceInfo
	TotalParams int64
	TotalVRAM   uint64

	ctx    driver.Context
	stream driver.Stream
	mod    driver.Module
	kargs  driver.KernelArgs

	// Kernels
	fnGemmF32    driver.Function
	fnGemmF16TC  driver.Function
	fnEmbedFwd   driver.Function
	fnEmbedBwd   driver.Function
	fnRMSFwd     driver.Function
	fnRMSBwd     driver.Function
	fnAdd        driver.Function
	fnRoPE       driver.Function
	fnAttnFwd    driver.Function
	fnAttnBwd    driver.Function
	fnSwiGLUFwd  driver.Function
	fnSwiGLUBwd  driver.Function
	fnCrossEnt   driver.Function
	fnGradNormSq driver.Function
	fnAdamW      driver.Function

	// Trainable parameters
	params     []*trainParam
	tokEmb     *trainParam
	outputNorm *trainParam
	lmHead     *trainParam // aliases tokEmb if TieEmbeddings == true
	layers     []trainLayerParams

	// Activations & scratch
	qDim   int
	kvDim  int
	maxM   int // BatchSize * MaxSeqLen
	ropeNeox uint32
	dCos   driver.DevicePtr
	dSin   driver.DevicePtr
	dTokens  driver.DevicePtr // [maxM] uint32
	dTargets driver.DevicePtr // [maxM] int32
	dLoss    driver.DevicePtr // [maxM] float32
	dNormSq  driver.DevicePtr // [1] float32

	acts        []trainLayerAct
	dXLast      driver.DevicePtr // [maxM, D]
	dXFinalNorm driver.DevicePtr // [maxM, D]
	dInvRmsFin  driver.DevicePtr // [maxM]
	dLogits     driver.DevicePtr // [maxM, V] (doubles as dLogits in-place!)

	// Backward scratch (reused across all layers!)
	dX        driver.DevicePtr // [maxM, D]
	dXNorm    driver.DevicePtr // [maxM, D]
	dQ        driver.DevicePtr // [maxM, qDim]
	dK        driver.DevicePtr // [maxM, kvDim]
	dV        driver.DevicePtr // [maxM, kvDim]
	dAttnOut  driver.DevicePtr // [maxM, qDim]
	dFfnAct   driver.DevicePtr // [maxM, H]
	dGate     driver.DevicePtr // [maxM, H]
	dUp       driver.DevicePtr // [maxM, H]

	allocs []driver.DevicePtr
	step   int
}

// NewTrainer initializes a randomly-initialized Transformer model on CUDA ready for from-scratch training.
func NewTrainer(cfg TrainConfig) (*Trainer, error) {
	if err := cfg.normalize(); err != nil {
		return nil, err
	}
	if !driver.Available() {
		return nil, fmt.Errorf("cuda/train: no NVIDIA CUDA driver/GPU available")
	}
	info, err := driver.GetDeviceInfo(cfg.DeviceIndex)
	if err != nil {
		return nil, fmt.Errorf("cuda/train: GetDeviceInfo: %w", err)
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()

	ctx, err := driver.RetainPrimaryContext(info.Handle)
	if err != nil {
		return nil, fmt.Errorf("cuda/train: RetainPrimaryContext: %w", err)
	}
	stream, err := driver.StreamCreate(driver.StreamNonBlocking)
	if err != nil {
		driver.ReleasePrimaryContext(info.Handle)
		return nil, fmt.Errorf("cuda/train: StreamCreate: %w", err)
	}

	tr := &Trainer{
		Cfg:    cfg,
		Info:   info,
		ctx:    ctx,
		stream: stream,
		qDim:   cfg.NHeads * cfg.HeadDim,
		kvDim:  cfg.NKVHeads * cfg.HeadDim,
		maxM:   cfg.BatchSize * cfg.MaxSeqLen,
	}
	if cfg.Arch == "qwen2" || cfg.Arch == "qwen3" {
		tr.ropeNeox = 1
	}

	ok := false
	defer func() {
		if !ok {
			tr.Close()
		}
	}()

	// 1. Synthesize & JIT-compile pure-PTX training module
	src := ptx.BuildTrainModule(info.SMVersion())
	mod, buildLog, err := driver.LoadModulePTX(src)
	if err != nil {
		return nil, fmt.Errorf("cuda/train: PTX JIT failed: %w\n%s", err, buildLog)
	}
	tr.mod = mod
	if err := tr.resolveKernels(); err != nil {
		return nil, err
	}

	// 2. Initialize RoPE tables
	if err := tr.initRoPE(); err != nil {
		return nil, err
	}

	// 3. Allocate & initialize all model parameters (weights, grads, AdamW m & v)
	rng := rand.New(rand.NewSource(int64(cfg.Seed)))
	residScale := float32(0.02 / math.Sqrt(float64(2*cfg.NLayers)))

	if tr.tokEmb, err = tr.addParam("token_embd.weight", []uint64{uint64(cfg.Dim), uint64(cfg.VocabSize)}, true, rng, 0.02, false); err != nil {
		return nil, err
	}
	tr.layers = make([]trainLayerParams, cfg.NLayers)
	for l := 0; l < cfg.NLayers; l++ {
		pfx := fmt.Sprintf("blk.%d.", l)
		lp := &tr.layers[l]
		if lp.attnNorm, err = tr.addParam(pfx+"attn_norm.weight", []uint64{uint64(cfg.Dim)}, false, rng, 0, true); err != nil {
			return nil, err
		}
		if lp.wq, err = tr.addParam(pfx+"attn_q.weight", []uint64{uint64(cfg.Dim), uint64(tr.qDim)}, true, rng, 0.02, false); err != nil {
			return nil, err
		}
		if lp.wk, err = tr.addParam(pfx+"attn_k.weight", []uint64{uint64(cfg.Dim), uint64(tr.kvDim)}, true, rng, 0.02, false); err != nil {
			return nil, err
		}
		if lp.wv, err = tr.addParam(pfx+"attn_v.weight", []uint64{uint64(cfg.Dim), uint64(tr.kvDim)}, true, rng, 0.02, false); err != nil {
			return nil, err
		}
		if lp.wo, err = tr.addParam(pfx+"attn_output.weight", []uint64{uint64(tr.qDim), uint64(cfg.Dim)}, true, rng, residScale, false); err != nil {
			return nil, err
		}
		if lp.ffnNorm, err = tr.addParam(pfx+"ffn_norm.weight", []uint64{uint64(cfg.Dim)}, false, rng, 0, true); err != nil {
			return nil, err
		}
		if lp.w1, err = tr.addParam(pfx+"ffn_gate.weight", []uint64{uint64(cfg.Dim), uint64(cfg.HiddenDim)}, true, rng, 0.02, false); err != nil {
			return nil, err
		}
		if lp.w3, err = tr.addParam(pfx+"ffn_up.weight", []uint64{uint64(cfg.Dim), uint64(cfg.HiddenDim)}, true, rng, 0.02, false); err != nil {
			return nil, err
		}
		if lp.w2, err = tr.addParam(pfx+"ffn_down.weight", []uint64{uint64(cfg.HiddenDim), uint64(cfg.Dim)}, true, rng, residScale, false); err != nil {
			return nil, err
		}
	}
	if tr.outputNorm, err = tr.addParam("output_norm.weight", []uint64{uint64(cfg.Dim)}, false, rng, 0, true); err != nil {
		return nil, err
	}
	if cfg.TieEmbeddings {
		tr.lmHead = tr.tokEmb
	} else {
		if tr.lmHead, err = tr.addParam("output.weight", []uint64{uint64(cfg.Dim), uint64(cfg.VocabSize)}, true, rng, 0.02, false); err != nil {
			return nil, err
		}
	}

	// 4. Allocate forward activation cache & backward scratch
	if err := tr.allocActivations(); err != nil {
		return nil, err
	}
	if err := driver.CtxSynchronize(); err != nil {
		return nil, err
	}

	ok = true
	return tr, nil
}

// Close releases all GPU VRAM, CUDA module, stream, and context references.
func (tr *Trainer) Close() {
	if tr == nil {
		return
	}
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	if tr.ctx != 0 {
		_ = driver.SetCurrentContext(tr.ctx)
		_ = driver.CtxSynchronize()
	}
	for _, p := range tr.allocs {
		if p != 0 {
			driver.MemFree(p)
		}
	}
	tr.allocs = nil
	if tr.mod != 0 {
		driver.UnloadModule(tr.mod)
		tr.mod = 0
	}
	if tr.stream != 0 {
		driver.StreamDestroy(tr.stream)
		tr.stream = 0
	}
	if tr.ctx != 0 {
		driver.ReleasePrimaryContext(tr.Info.Handle)
		tr.ctx = 0
	}
}

func (tr *Trainer) alloc(bytes uint64) (driver.DevicePtr, error) {
	if bytes == 0 {
		bytes = 4
	}
	p, err := driver.MemAlloc(bytes)
	if err != nil {
		return 0, fmt.Errorf("cuda/train: MemAlloc(%d bytes, total=%d MiB): %w", bytes, tr.TotalVRAM>>20, err)
	}
	tr.allocs = append(tr.allocs, p)
	tr.TotalVRAM += bytes
	return p, nil
}

func (tr *Trainer) allocF32(elems int) (driver.DevicePtr, error) {
	return tr.alloc(uint64(elems) * 4)
}

func (tr *Trainer) addParam(name string, dims []uint64, decay bool, rng *rand.Rand, std float32, ones bool) (*trainParam, error) {
	n := 1
	for _, d := range dims {
		n *= int(d)
	}
	bytes := uint64(n) * 4
	w, err := tr.alloc(bytes)
	if err != nil {
		return nil, err
	}
	g, err := tr.alloc(bytes)
	if err != nil {
		return nil, err
	}
	m, err := tr.alloc(bytes)
	if err != nil {
		return nil, err
	}
	v, err := tr.alloc(bytes)
	if err != nil {
		return nil, err
	}

	host := make([]float32, n)
	if ones {
		for i := range host {
			host[i] = 1.0
		}
	} else {
		for i := range host {
			host[i] = float32(rng.NormFloat64()) * std
		}
	}
	if err := driver.MemcpyHtoD(w, unsafe.Pointer(&host[0]), bytes); err != nil {
		return nil, err
	}
	_ = driver.MemsetD32Async(g, 0, uint64(n), tr.stream)
	_ = driver.MemsetD32Async(m, 0, uint64(n), tr.stream)
	_ = driver.MemsetD32Async(v, 0, uint64(n), tr.stream)

	tp := &trainParam{
		name:     name,
		dims:     dims,
		numElems: n,
		decay:    decay,
		w:        w,
		g:        g,
		m:        m,
		v:        v,
	}
	tr.params = append(tr.params, tp)
	tr.TotalParams += int64(n)
	return tp, nil
}

func (tr *Trainer) resolveKernels() error {
	get := func(name string, dst *driver.Function) error {
		fn, err := driver.GetFunction(tr.mod, name)
		if err != nil {
			return fmt.Errorf("cuda/train: missing kernel %s: %w", name, err)
		}
		*dst = fn
		return nil
	}
	pairs := []struct {
		name string
		dst  *driver.Function
	}{
		{"train_gemm_f32", &tr.fnGemmF32},
		{"train_gemm_f16tc_f32", &tr.fnGemmF16TC},
		{"train_embed_fwd", &tr.fnEmbedFwd},
		{"train_embed_bwd", &tr.fnEmbedBwd},
		{"train_rmsnorm_fwd", &tr.fnRMSFwd},
		{"train_rmsnorm_bwd", &tr.fnRMSBwd},
		{"train_add_f32", &tr.fnAdd},
		{"train_rope_f32", &tr.fnRoPE},
		{"train_attn_causal_fwd", &tr.fnAttnFwd},
		{"train_attn_causal_bwd", &tr.fnAttnBwd},
		{"train_swiglu_fwd", &tr.fnSwiGLUFwd},
		{"train_swiglu_bwd", &tr.fnSwiGLUBwd},
		{"train_cross_entropy_fwd_bwd", &tr.fnCrossEnt},
		{"train_grad_norm_sq", &tr.fnGradNormSq},
		{"train_adamw_step", &tr.fnAdamW},
	}
	for _, p := range pairs {
		if err := get(p.name, p.dst); err != nil {
			return err
		}
	}
	return nil
}

func (tr *Trainer) initRoPE() error {
	half := tr.Cfg.HeadDim / 2
	cos := make([]float32, tr.Cfg.MaxSeqLen*half)
	sin := make([]float32, tr.Cfg.MaxSeqLen*half)
	for pos := 0; pos < tr.Cfg.MaxSeqLen; pos++ {
		for i := 0; i < half; i++ {
			freq := 1.0 / math.Pow(float64(tr.Cfg.RopeFreqBase), float64(2*i)/float64(tr.Cfg.HeadDim))
			ang := float64(pos) * freq
			cos[pos*half+i] = float32(math.Cos(ang))
			sin[pos*half+i] = float32(math.Sin(ang))
		}
	}
	var err error
	bytes := uint64(len(cos) * 4)
	if tr.dCos, err = tr.alloc(bytes); err != nil {
		return err
	}
	if tr.dSin, err = tr.alloc(bytes); err != nil {
		return err
	}
	if err := driver.MemcpyHtoD(tr.dCos, unsafe.Pointer(&cos[0]), bytes); err != nil {
		return err
	}
	return driver.MemcpyHtoD(tr.dSin, unsafe.Pointer(&sin[0]), bytes)
}

func (tr *Trainer) allocActivations() error {
	M := tr.maxM
	D := tr.Cfg.Dim
	H := tr.Cfg.HiddenDim
	var err error

	if tr.dTokens, err = tr.alloc(uint64(M) * 4); err != nil {
		return err
	}
	if tr.dTargets, err = tr.alloc(uint64(M) * 4); err != nil {
		return err
	}
	if tr.dLoss, err = tr.allocF32(M); err != nil {
		return err
	}
	if tr.dNormSq, err = tr.allocF32(1); err != nil {
		return err
	}

	tr.acts = make([]trainLayerAct, tr.Cfg.NLayers)
	for l := 0; l < tr.Cfg.NLayers; l++ {
		a := &tr.acts[l]
		if a.xIn, err = tr.allocF32(M * D); err != nil {
			return err
		}
		if a.xNorm1, err = tr.allocF32(M * D); err != nil {
			return err
		}
		if a.invRms1, err = tr.allocF32(M); err != nil {
			return err
		}
		if a.q, err = tr.allocF32(M * tr.qDim); err != nil {
			return err
		}
		if a.k, err = tr.allocF32(M * tr.kvDim); err != nil {
			return err
		}
		if a.v, err = tr.allocF32(M * tr.kvDim); err != nil {
			return err
		}
		if a.attnOut, err = tr.allocF32(M * tr.qDim); err != nil {
			return err
		}
		if a.lse, err = tr.allocF32(M * tr.Cfg.NHeads); err != nil {
			return err
		}
		if a.xMid, err = tr.allocF32(M * D); err != nil {
			return err
		}
		if a.xNorm2, err = tr.allocF32(M * D); err != nil {
			return err
		}
		if a.invRms2, err = tr.allocF32(M); err != nil {
			return err
		}
		if a.gate, err = tr.allocF32(M * H); err != nil {
			return err
		}
		if a.up, err = tr.allocF32(M * H); err != nil {
			return err
		}
		if a.ffnAct, err = tr.allocF32(M * H); err != nil {
			return err
		}
	}

	if tr.dXLast, err = tr.allocF32(M * D); err != nil {
		return err
	}
	if tr.dXFinalNorm, err = tr.allocF32(M * D); err != nil {
		return err
	}
	if tr.dInvRmsFin, err = tr.allocF32(M); err != nil {
		return err
	}
	if tr.dLogits, err = tr.allocF32(M * tr.Cfg.VocabSize); err != nil {
		return err
	}

	// Backward scratch
	if tr.dX, err = tr.allocF32(M * D); err != nil {
		return err
	}
	if tr.dXNorm, err = tr.allocF32(M * D); err != nil {
		return err
	}
	if tr.dQ, err = tr.allocF32(M * tr.qDim); err != nil {
		return err
	}
	if tr.dK, err = tr.allocF32(M * tr.kvDim); err != nil {
		return err
	}
	if tr.dV, err = tr.allocF32(M * tr.kvDim); err != nil {
		return err
	}
	if tr.dAttnOut, err = tr.allocF32(M * tr.qDim); err != nil {
		return err
	}
	if tr.dFfnAct, err = tr.allocF32(M * H); err != nil {
		return err
	}
	if tr.dGate, err = tr.allocF32(M * H); err != nil {
		return err
	}
	if tr.dUp, err = tr.allocF32(M * H); err != nil {
		return err
	}
	return nil
}

func (tr *Trainer) launch(fn driver.Function, gx, gy, gz, bx, by, bz, nArgs uint32) error {
	tr.kargs.Count = nArgs
	return driver.LaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, tr.stream, &tr.kargs)
}

const (
	gemmTransA uint32 = 1
	gemmTransB uint32 = 2
)

func (tr *Trainer) gemm(A, B, C driver.DevicePtr, M, N, K int, flags uint32, beta float32) {
	tr.kargs.Vals[0] = uint64(A)
	tr.kargs.Vals[1] = uint64(B)
	tr.kargs.Vals[2] = uint64(C)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(N))
	tr.kargs.Vals[5] = uint64(uint32(K))
	tr.kargs.Vals[6] = uint64(flags)
	tr.kargs.Vals[7] = uint64(math.Float32bits(beta))
	gx := uint32((N + 63) / 64)
	gy := uint32((M + 63) / 64)
	if tr.Cfg.UseTensorCores {
		_ = tr.launch(tr.fnGemmF16TC, gx, gy, 1, 128, 1, 1, 8)
	} else {
		_ = tr.launch(tr.fnGemmF32, gx, gy, 1, 256, 1, 1, 8)
	}
}

func (tr *Trainer) rmsNormFwd(x, w, y, inv driver.DevicePtr, M, D int) {
	tr.kargs.Vals[0] = uint64(x)
	tr.kargs.Vals[1] = uint64(w)
	tr.kargs.Vals[2] = uint64(y)
	tr.kargs.Vals[3] = uint64(inv)
	tr.kargs.Vals[4] = uint64(uint32(M))
	tr.kargs.Vals[5] = uint64(uint32(D))
	tr.kargs.Vals[6] = uint64(math.Float32bits(tr.Cfg.RMSNormEps))
	_ = tr.launch(tr.fnRMSFwd, uint32(M), 1, 1, 256, 1, 1, 7)
}

func (tr *Trainer) rmsNormBwd(dY, x, w, inv, dX, dW driver.DevicePtr, M, D int, addDX uint32) {
	tr.kargs.Vals[0] = uint64(dY)
	tr.kargs.Vals[1] = uint64(x)
	tr.kargs.Vals[2] = uint64(w)
	tr.kargs.Vals[3] = uint64(inv)
	tr.kargs.Vals[4] = uint64(dX)
	tr.kargs.Vals[5] = uint64(dW)
	tr.kargs.Vals[6] = uint64(uint32(M))
	tr.kargs.Vals[7] = uint64(uint32(D))
	tr.kargs.Vals[8] = uint64(addDX)
	_ = tr.launch(tr.fnRMSBwd, uint32(M), 1, 1, 256, 1, 1, 9)
}

func (tr *Trainer) rope(x driver.DevicePtr, M, T, nHeads int, sign float32) {
	tr.kargs.Vals[0] = uint64(x)
	tr.kargs.Vals[1] = uint64(tr.dCos)
	tr.kargs.Vals[2] = uint64(tr.dSin)
	tr.kargs.Vals[3] = uint64(uint32(T))
	tr.kargs.Vals[4] = uint64(uint32(nHeads))
	tr.kargs.Vals[5] = uint64(uint32(tr.Cfg.HeadDim))
	tr.kargs.Vals[6] = uint64(tr.ropeNeox)
	tr.kargs.Vals[7] = uint64(math.Float32bits(sign))
	_ = tr.launch(tr.fnRoPE, uint32(nHeads), uint32(M), 1, 128, 1, 1, 8)
}

// ZeroGrad resets all parameter gradients to 0 on GPU.
func (tr *Trainer) ZeroGrad() {
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(tr.ctx)
	for _, p := range tr.params {
		_ = driver.MemsetD32Async(p.g, 0, uint64(p.numElems), tr.stream)
	}
}

// ForwardLoss runs ONLY the forward pass + Cross-Entropy loss (no backward, useful for validation & grad-checking).
// tokens and targets have length B * T (B <= BatchSize, T <= MaxSeqLen). Targets < 0 are ignored.
func (tr *Trainer) ForwardLoss(tokens []uint32, targets []int32, B, T int) (float32, error) {
	return tr.runForwardBackward(tokens, targets, B, T, 1.0, false)
}

// ForwardBackward runs a full forward + backward pass accumulating gradients into parameter buffers.
// lossScale should be 1.0 / float32(GradAccumSteps) when accumulating across micro-batches.
func (tr *Trainer) ForwardBackward(tokens []uint32, targets []int32, B, T int, lossScale float32) (float32, error) {
	return tr.runForwardBackward(tokens, targets, B, T, lossScale, true)
}

func (tr *Trainer) runForwardBackward(tokens []uint32, targets []int32, B, T int, lossScale float32, doBackward bool) (float32, error) {
	M := B * T
	if M <= 0 || M > tr.maxM || T > tr.Cfg.MaxSeqLen {
		return 0, fmt.Errorf("cuda/train: invalid batch B=%d T=%d (maxM=%d, maxT=%d)", B, T, tr.maxM, tr.Cfg.MaxSeqLen)
	}
	if len(tokens) < M || len(targets) < M {
		return 0, fmt.Errorf("cuda/train: tokens/targets shorter than B*T=%d", M)
	}
	validCount := 0
	for i := 0; i < M; i++ {
		if int(tokens[i]) >= tr.Cfg.VocabSize {
			return 0, fmt.Errorf("cuda/train: token[%d]=%d >= VocabSize=%d", i, tokens[i], tr.Cfg.VocabSize)
		}
		if targets[i] >= 0 && int(targets[i]) < tr.Cfg.VocabSize {
			validCount++
		}
	}
	if validCount == 0 {
		return 0, nil
	}

	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	if err := driver.SetCurrentContext(tr.ctx); err != nil {
		return 0, err
	}

	D := tr.Cfg.Dim
	H := tr.Cfg.HiddenDim
	V := tr.Cfg.VocabSize
	attnScale := float32(1.0 / math.Sqrt(float64(tr.Cfg.HeadDim)))

	// Upload tokens & targets
	if err := driver.MemcpyHtoDAsync(tr.dTokens, unsafe.Pointer(&tokens[0]), uint64(M)*4, tr.stream); err != nil {
		return 0, err
	}
	if err := driver.MemcpyHtoDAsync(tr.dTargets, unsafe.Pointer(&targets[0]), uint64(M)*4, tr.stream); err != nil {
		return 0, err
	}

	// 1. Embedding lookup -> acts[0].xIn
	tr.kargs.Vals[0] = uint64(tr.tokEmb.w)
	tr.kargs.Vals[1] = uint64(tr.dTokens)
	tr.kargs.Vals[2] = uint64(tr.acts[0].xIn)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(D))
	_ = tr.launch(tr.fnEmbedFwd, uint32(M), 1, 1, 256, 1, 1, 5)

	// 2. Transformer Layers Forward
	for l := 0; l < tr.Cfg.NLayers; l++ {
		lp := &tr.layers[l]
		a := &tr.acts[l]
		xNext := tr.dXLast
		if l+1 < tr.Cfg.NLayers {
			xNext = tr.acts[l+1].xIn
		}

		// Attention block
		tr.rmsNormFwd(a.xIn, lp.attnNorm.w, a.xNorm1, a.invRms1, M, D)
		tr.gemm(a.xNorm1, lp.wq.w, a.q, M, tr.qDim, D, gemmTransB, 0.0)
		tr.gemm(a.xNorm1, lp.wk.w, a.k, M, tr.kvDim, D, gemmTransB, 0.0)
		tr.gemm(a.xNorm1, lp.wv.w, a.v, M, tr.kvDim, D, gemmTransB, 0.0)
		tr.rope(a.q, M, T, tr.Cfg.NHeads, 1.0)
		tr.rope(a.k, M, T, tr.Cfg.NKVHeads, 1.0)

		tr.kargs.Vals[0] = uint64(a.q)
		tr.kargs.Vals[1] = uint64(a.k)
		tr.kargs.Vals[2] = uint64(a.v)
		tr.kargs.Vals[3] = uint64(a.attnOut)
		tr.kargs.Vals[4] = uint64(a.lse)
		tr.kargs.Vals[5] = uint64(uint32(B))
		tr.kargs.Vals[6] = uint64(uint32(T))
		tr.kargs.Vals[7] = uint64(uint32(tr.Cfg.NHeads))
		tr.kargs.Vals[8] = uint64(uint32(tr.Cfg.NKVHeads))
		tr.kargs.Vals[9] = uint64(uint32(tr.Cfg.HeadDim))
		tr.kargs.Vals[10] = uint64(math.Float32bits(attnScale))
		_ = tr.launch(tr.fnAttnFwd, uint32(T), uint32(B*tr.Cfg.NHeads), 1, 32, 1, 1, 11)

		_ = driver.MemcpyDtoDAsync(a.xMid, a.xIn, uint64(M*D)*4, tr.stream)
		tr.gemm(a.attnOut, lp.wo.w, a.xMid, M, D, tr.qDim, gemmTransB, 1.0)

		// SwiGLU FFN block
		tr.rmsNormFwd(a.xMid, lp.ffnNorm.w, a.xNorm2, a.invRms2, M, D)
		tr.gemm(a.xNorm2, lp.w1.w, a.gate, M, H, D, gemmTransB, 0.0)
		tr.gemm(a.xNorm2, lp.w3.w, a.up, M, H, D, gemmTransB, 0.0)

		mh := uint32(M * H)
		tr.kargs.Vals[0] = uint64(a.gate)
		tr.kargs.Vals[1] = uint64(a.up)
		tr.kargs.Vals[2] = uint64(a.ffnAct)
		tr.kargs.Vals[3] = uint64(mh)
		_ = tr.launch(tr.fnSwiGLUFwd, (mh+255)/256, 1, 1, 256, 1, 1, 4)

		_ = driver.MemcpyDtoDAsync(xNext, a.xMid, uint64(M*D)*4, tr.stream)
		tr.gemm(a.ffnAct, lp.w2.w, xNext, M, D, H, gemmTransB, 1.0)
	}

	// 3. Final RMSNorm + LM-Head + Cross-Entropy Forward/Backward
	tr.rmsNormFwd(tr.dXLast, tr.outputNorm.w, tr.dXFinalNorm, tr.dInvRmsFin, M, D)
	tr.gemm(tr.dXFinalNorm, tr.lmHead.w, tr.dLogits, M, V, D, gemmTransB, 0.0)

	invCount := lossScale / float32(validCount)
	tr.kargs.Vals[0] = uint64(tr.dLogits)
	tr.kargs.Vals[1] = uint64(tr.dTargets)
	tr.kargs.Vals[2] = uint64(tr.dLogits) // in-place dLogits!
	tr.kargs.Vals[3] = uint64(tr.dLoss)
	tr.kargs.Vals[4] = uint64(uint32(M))
	tr.kargs.Vals[5] = uint64(uint32(V))
	tr.kargs.Vals[6] = uint64(math.Float32bits(invCount))
	_ = tr.launch(tr.fnCrossEnt, uint32(M), 1, 1, 256, 1, 1, 7)

	// 4. Backward Pass
	if doBackward {
		// LM-Head backward
		tr.gemm(tr.dLogits, tr.dXFinalNorm, tr.lmHead.g, V, D, M, gemmTransA, 1.0)
		tr.gemm(tr.dLogits, tr.lmHead.w, tr.dXNorm, M, D, V, 0, 0.0)
		tr.rmsNormBwd(tr.dXNorm, tr.dXLast, tr.outputNorm.w, tr.dInvRmsFin, tr.dX, tr.outputNorm.g, M, D, 0)

		// Layers reverse order
		for l := tr.Cfg.NLayers - 1; l >= 0; l-- {
			lp := &tr.layers[l]
			a := &tr.acts[l]

			// FFN backward
			tr.gemm(tr.dX, a.ffnAct, lp.w2.g, D, H, M, gemmTransA, 1.0)
			tr.gemm(tr.dX, lp.w2.w, tr.dFfnAct, M, H, D, 0, 0.0)

			mh := uint32(M * H)
			tr.kargs.Vals[0] = uint64(tr.dFfnAct)
			tr.kargs.Vals[1] = uint64(a.gate)
			tr.kargs.Vals[2] = uint64(a.up)
			tr.kargs.Vals[3] = uint64(tr.dGate)
			tr.kargs.Vals[4] = uint64(tr.dUp)
			tr.kargs.Vals[5] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUBwd, (mh+255)/256, 1, 1, 256, 1, 1, 6)

			tr.gemm(tr.dGate, a.xNorm2, lp.w1.g, H, D, M, gemmTransA, 1.0)
			tr.gemm(tr.dUp, a.xNorm2, lp.w3.g, H, D, M, gemmTransA, 1.0)
			tr.gemm(tr.dGate, lp.w1.w, tr.dXNorm, M, D, H, 0, 0.0)
			tr.gemm(tr.dUp, lp.w3.w, tr.dXNorm, M, D, H, 0, 1.0)
			tr.rmsNormBwd(tr.dXNorm, a.xMid, lp.ffnNorm.w, a.invRms2, tr.dX, lp.ffnNorm.g, M, D, 1)

			// Attention backward
			tr.gemm(tr.dX, a.attnOut, lp.wo.g, D, tr.qDim, M, gemmTransA, 1.0)
			tr.gemm(tr.dX, lp.wo.w, tr.dAttnOut, M, tr.qDim, D, 0, 0.0)

			_ = driver.MemsetD32Async(tr.dK, 0, uint64(M*tr.kvDim), tr.stream)
			_ = driver.MemsetD32Async(tr.dV, 0, uint64(M*tr.kvDim), tr.stream)
			tr.kargs.Vals[0] = uint64(a.q)
			tr.kargs.Vals[1] = uint64(a.k)
			tr.kargs.Vals[2] = uint64(a.v)
			tr.kargs.Vals[3] = uint64(a.attnOut)
			tr.kargs.Vals[4] = uint64(a.lse)
			tr.kargs.Vals[5] = uint64(tr.dAttnOut)
			tr.kargs.Vals[6] = uint64(tr.dQ)
			tr.kargs.Vals[7] = uint64(tr.dK)
			tr.kargs.Vals[8] = uint64(tr.dV)
			tr.kargs.Vals[9] = uint64(uint32(B))
			tr.kargs.Vals[10] = uint64(uint32(T))
			tr.kargs.Vals[11] = uint64(uint32(tr.Cfg.NHeads))
			tr.kargs.Vals[12] = uint64(uint32(tr.Cfg.NKVHeads))
			tr.kargs.Vals[13] = uint64(uint32(tr.Cfg.HeadDim))
			tr.kargs.Vals[14] = uint64(math.Float32bits(attnScale))
			_ = tr.launch(tr.fnAttnBwd, uint32(T), uint32(B*tr.Cfg.NHeads), 1, 32, 1, 1, 15)

			tr.rope(tr.dQ, M, T, tr.Cfg.NHeads, -1.0)
			tr.rope(tr.dK, M, T, tr.Cfg.NKVHeads, -1.0)

			tr.gemm(tr.dQ, a.xNorm1, lp.wq.g, tr.qDim, D, M, gemmTransA, 1.0)
			tr.gemm(tr.dK, a.xNorm1, lp.wk.g, tr.kvDim, D, M, gemmTransA, 1.0)
			tr.gemm(tr.dV, a.xNorm1, lp.wv.g, tr.kvDim, D, M, gemmTransA, 1.0)
			tr.gemm(tr.dQ, lp.wq.w, tr.dXNorm, M, D, tr.qDim, 0, 0.0)
			tr.gemm(tr.dK, lp.wk.w, tr.dXNorm, M, D, tr.kvDim, 0, 1.0)
			tr.gemm(tr.dV, lp.wv.w, tr.dXNorm, M, D, tr.kvDim, 0, 1.0)
			tr.rmsNormBwd(tr.dXNorm, a.xIn, lp.attnNorm.w, a.invRms1, tr.dX, lp.attnNorm.g, M, D, 1)
		}

		// Embedding backward
		tr.kargs.Vals[0] = uint64(tr.dX)
		tr.kargs.Vals[1] = uint64(tr.dTokens)
		tr.kargs.Vals[2] = uint64(tr.tokEmb.g)
		tr.kargs.Vals[3] = uint64(uint32(M))
		tr.kargs.Vals[4] = uint64(uint32(D))
		_ = tr.launch(tr.fnEmbedBwd, uint32(M), 1, 1, 256, 1, 1, 5)
	}

	// Copy per-token losses to host and average over validCount
	losses := make([]float32, M)
	if err := driver.StreamSynchronize(tr.stream); err != nil {
		return 0, fmt.Errorf("cuda/train: StreamSynchronize: %w", err)
	}
	if err := driver.MemcpyDtoH(unsafe.Pointer(&losses[0]), tr.dLoss, uint64(M)*4); err != nil {
		return 0, err
	}
	var sumLoss float64
	for _, v := range losses {
		sumLoss += float64(v)
	}
	return float32(sumLoss / float64(validCount)), nil
}

// LearningRate computes the cosine-annealing + linear-warmup schedule for 1-based step.
func (tr *Trainer) LearningRate(step int) float32 {
	if tr.Cfg.WarmupSteps > 0 && step <= tr.Cfg.WarmupSteps {
		return tr.Cfg.LR * float32(step) / float32(tr.Cfg.WarmupSteps)
	}
	if step >= tr.Cfg.MaxSteps {
		return tr.Cfg.MinLR
	}
	denom := tr.Cfg.MaxSteps - tr.Cfg.WarmupSteps
	if denom <= 0 {
		return tr.Cfg.LR
	}
	progress := float64(step-tr.Cfg.WarmupSteps) / float64(denom)
	coeff := 0.5 * (1.0 + math.Cos(math.Pi*progress))
	return tr.Cfg.MinLR + float32(coeff)*(tr.Cfg.LR-tr.Cfg.MinLR)
}

// Step performs global L2 gradient clipping and one decoupled AdamW parameter update.
// Returns (lr, gradNorm, err).
func (tr *Trainer) Step() (float32, float32, error) {
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	if err := driver.SetCurrentContext(tr.ctx); err != nil {
		return 0, 0, err
	}

	tr.step++
	lr := tr.LearningRate(tr.step)

	// 1. Compute global gradient L2 norm
	_ = driver.MemsetD32Async(tr.dNormSq, 0, 1, tr.stream)
	for _, p := range tr.params {
		blocks := uint32((p.numElems + 255) / 256)
		if blocks > 256 {
			blocks = 256
		}
		tr.kargs.Vals[0] = uint64(p.g)
		tr.kargs.Vals[1] = uint64(tr.dNormSq)
		tr.kargs.Vals[2] = uint64(uint32(p.numElems))
		_ = tr.launch(tr.fnGradNormSq, blocks, 1, 1, 256, 1, 1, 3)
	}
	if err := driver.StreamSynchronize(tr.stream); err != nil {
		return 0, 0, err
	}
	var sumSq float32
	if err := driver.MemcpyDtoH(unsafe.Pointer(&sumSq), tr.dNormSq, 4); err != nil {
		return 0, 0, err
	}
	gradNorm := float32(math.Sqrt(float64(sumSq)))
	gradScale := float32(1.0)
	if tr.Cfg.GradClip > 0 && gradNorm > tr.Cfg.GradClip {
		gradScale = tr.Cfg.GradClip / (gradNorm + 1e-6)
	}

	// 2. Decoupled AdamW update
	bc1Inv := float32(1.0 / (1.0 - math.Pow(float64(tr.Cfg.Beta1), float64(tr.step))))
	bc2Inv := float32(1.0 / (1.0 - math.Pow(float64(tr.Cfg.Beta2), float64(tr.step))))

	for _, p := range tr.params {
		wd := float32(0.0)
		if p.decay {
			wd = tr.Cfg.WeightDecay
		}
		blocks := uint32((p.numElems + 255) / 256)
		tr.kargs.Vals[0] = uint64(p.w)
		tr.kargs.Vals[1] = uint64(p.g)
		tr.kargs.Vals[2] = uint64(p.m)
		tr.kargs.Vals[3] = uint64(p.v)
		tr.kargs.Vals[4] = uint64(uint32(p.numElems))
		tr.kargs.Vals[5] = uint64(math.Float32bits(lr))
		tr.kargs.Vals[6] = uint64(math.Float32bits(tr.Cfg.Beta1))
		tr.kargs.Vals[7] = uint64(math.Float32bits(tr.Cfg.Beta2))
		tr.kargs.Vals[8] = uint64(math.Float32bits(tr.Cfg.AdamEps))
		tr.kargs.Vals[9] = uint64(math.Float32bits(wd))
		tr.kargs.Vals[10] = uint64(math.Float32bits(bc1Inv))
		tr.kargs.Vals[11] = uint64(math.Float32bits(bc2Inv))
		tr.kargs.Vals[12] = uint64(math.Float32bits(gradScale))
		_ = tr.launch(tr.fnAdamW, blocks, 1, 1, 256, 1, 1, 13)
	}
	if err := driver.StreamSynchronize(tr.stream); err != nil {
		return lr, gradNorm, err
	}
	return lr, gradNorm, nil
}

// TrainStepStats holds per-step metrics for logging callbacks.
type TrainStepStats struct {
	Step      int
	Loss      float32
	LR        float32
	GradNorm  float32
	TokPerSec float64
	Elapsed   time.Duration
}

// TrainOnTokenStream trains from scratch over a tokenized corpus slice for Cfg.MaxSteps optimizer steps.
// Supports arbitrary corpus length via random/sequential contiguous chunks of length MaxSeqLen + 1.
func (tr *Trainer) TrainOnTokenStream(corpus []int, onStep func(TrainStepStats)) error {
	T := tr.Cfg.MaxSeqLen
	B := tr.Cfg.BatchSize
	if len(corpus) < T+1 {
		return fmt.Errorf("cuda/train: tokenized corpus (%d tokens) shorter than MaxSeqLen+1 (%d)", len(corpus), T+1)
	}
	rng := rand.New(rand.NewSource(int64(tr.Cfg.Seed + 1337)))
	tokens := make([]uint32, B*T)
	targets := make([]int32, B*T)
	maxStart := len(corpus) - T - 1

	tStart := time.Now()
	for step := 1; step <= tr.Cfg.MaxSteps; step++ {
		tStep := time.Now()
		tr.ZeroGrad()
		var avgLoss float32
		invAccum := float32(1.0) / float32(tr.Cfg.GradAccumSteps)
		for ga := 0; ga < tr.Cfg.GradAccumSteps; ga++ {
			for b := 0; b < B; b++ {
				start := 0
				if maxStart > 0 {
					start = rng.Intn(maxStart + 1)
				}
				base := b * T
				for i := 0; i < T; i++ {
					tokens[base+i] = uint32(corpus[start+i])
					targets[base+i] = int32(corpus[start+i+1])
				}
			}
			loss, err := tr.ForwardBackward(tokens, targets, B, T, invAccum)
			if err != nil {
				return err
			}
			avgLoss += loss * invAccum
		}
		lr, gnorm, err := tr.Step()
		if err != nil {
			return err
		}
		dt := time.Since(tStep)
		tps := float64(B*T*tr.Cfg.GradAccumSteps) / dt.Seconds()
		if onStep != nil {
			onStep(TrainStepStats{
				Step:      step,
				Loss:      avgLoss,
				LR:        lr,
				GradNorm:  gnorm,
				TokPerSec: tps,
				Elapsed:   time.Since(tStart),
			})
		}
	}
	return nil
}

// SaveGGUF exports the trained model weights + architecture metadata + tokenizer directly to a
// standard GGUF v3 file that infer (CUDA/CPU/Vulkan), llama.cpp, and Ollama can load immediately.
// 1D norm tensors are always saved as F32; 2D weight matrices are saved as F16 (if exportF16) or F32.
func (tr *Trainer) SaveGGUF(path string, tok *tokenizer.Tokenizer, exportF16 bool) error {
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	if err := driver.SetCurrentContext(tr.ctx); err != nil {
		return err
	}
	if err := driver.StreamSynchronize(tr.stream); err != nil {
		return err
	}

	arch := tr.Cfg.Arch
	w := gguf.NewWriter()
	w.SetString("general.architecture", arch)
	w.SetString("general.name", tr.Cfg.Name)
	w.SetString("general.type", "model")
	if exportF16 {
		w.SetUint32("general.file_type", 1) // F16
	} else {
		w.SetUint32("general.file_type", 0) // F32
	}
	w.SetUint32(arch+".embedding_length", uint32(tr.Cfg.Dim))
	w.SetUint32(arch+".block_count", uint32(tr.Cfg.NLayers))
	w.SetUint32(arch+".attention.head_count", uint32(tr.Cfg.NHeads))
	w.SetUint32(arch+".attention.head_count_kv", uint32(tr.Cfg.NKVHeads))
	w.SetUint32(arch+".attention.key_length", uint32(tr.Cfg.HeadDim))
	w.SetUint32(arch+".rope.dimension_count", uint32(tr.Cfg.HeadDim))
	w.SetUint32(arch+".feed_forward_length", uint32(tr.Cfg.HiddenDim))
	w.SetUint32(arch+".context_length", uint32(tr.Cfg.MaxSeqLen))
	w.SetUint32(arch+".vocab_size", uint32(tr.Cfg.VocabSize))
	w.SetFloat32(arch+".attention.layer_norm_rms_epsilon", tr.Cfg.RMSNormEps)
	w.SetFloat32(arch+".rope.freq_base", tr.Cfg.RopeFreqBase)

	if tok != nil {
		tok.WriteToGGUF(w)
	}

	for _, p := range tr.params {
		host := make([]float32, p.numElems)
		if err := driver.MemcpyDtoH(unsafe.Pointer(&host[0]), p.w, uint64(p.numElems)*4); err != nil {
			return fmt.Errorf("cuda/train: download %s: %w", p.name, err)
		}
		if len(p.dims) == 1 || !exportF16 {
			if err := w.AddTensorF32(p.name, p.dims, host); err != nil {
				return err
			}
		} else {
			if err := w.AddTensorF16FromF32(p.name, p.dims, host); err != nil {
				return err
			}
		}
	}
	return w.WriteToFile(path)
}
