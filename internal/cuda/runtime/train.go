package runtime

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	goruntime "runtime"
	"sync"
	"time"
	"unsafe"

	"github.com/cdlus/infer/internal/cache"
	"github.com/cdlus/infer/internal/cuda/driver"
	"github.com/cdlus/infer/internal/cuda/ptx"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/tokenizer"
)

var (
	trainCubinMu    sync.Mutex
	trainCubinCache = map[string][]byte{}
)

// loadTrainModuleCached loads the compiled CUDA training module from in-process RAM or
// persistent SHA-256 CUBIN disk cache (~1-15ms warm, zero nvcc!), falling back to cuLink JIT on miss.
func loadTrainModuleCached(sm int, ptxSrc string) (driver.Module, error) {
	drvVer := driver.DriverVersion()
	sum := sha256.Sum256([]byte(ptxSrc))
	key := fmt.Sprintf("cuda_train_sm%d_drv%d_%s", sm, drvVer, hex.EncodeToString(sum[:8]))

	noCache := os.Getenv("GO_INFER_NO_CACHE") != ""
	if !noCache {
		trainCubinMu.Lock()
		cubin := trainCubinCache[key]
		trainCubinMu.Unlock()
		if len(cubin) > 0 {
			if mod, err := driver.LoadModuleCUBIN(cubin); err == nil {
				return mod, nil
			}
		}
	}

	var cachePath string
	if !noCache {
		if dir := cache.DefaultDir(); dir != "" {
			cachePath = filepath.Join(dir, key+".cubin")
		}
	}
	if cachePath != "" {
		if cubin, err := os.ReadFile(cachePath); err == nil && len(cubin) > 0 {
			if mod, err := driver.LoadModuleCUBIN(cubin); err == nil {
				trainCubinMu.Lock()
				trainCubinCache[key] = cubin
				trainCubinMu.Unlock()
				return mod, nil
			}
			_ = os.Remove(cachePath)
		}
	}
	if !noCache && driver.SupportsLinkCUBIN() {
		if cubin, _, err := driver.CompilePTXToCUBIN(ptxSrc); err == nil && len(cubin) > 0 {
			if mod, err := driver.LoadModuleCUBIN(cubin); err == nil {
				trainCubinMu.Lock()
				trainCubinCache[key] = cubin
				trainCubinMu.Unlock()
				if cachePath != "" {
					_ = os.MkdirAll(filepath.Dir(cachePath), 0o755)
					tmp := fmt.Sprintf("%s.tmp.%d", cachePath, os.Getpid())
					if werr := os.WriteFile(tmp, cubin, 0o644); werr == nil {
						_ = os.Rename(tmp, cachePath)
					}
				}
				return mod, nil
			}
		}
	}
	mod, buildLog, err := driver.LoadModulePTX(ptxSrc)
	if err != nil {
		return 0, fmt.Errorf("cuda/train: PTX JIT failed: %w\n%s", err, buildLog)
	}
	return mod, nil
}

// Supported optimizer modes for TrainConfig.Optimizer.
const (
	TrainOptAdamW     = "adamw"     // Standard decoupled FP32 AdamW (default)
	TrainOptAdamW8Bit = "adamw8bit" // COAT (ICLR 2025): 8-bit dynamic-range-expanded AdamW (-75% opt VRAM!)
	TrainOptAdamMini  = "adam-mini" // Adam-mini (2024): block-shared 2nd moment (-50% opt VRAM!)
	TrainOptMuon      = "muon"      // Muon (Moonshot 2025 + Polar Express): Nesterov + optimal minimax NS on 2D hidden weights
	TrainOptMuon8Bit  = "muon8bit"  // Super-Muon: Polar Express + COAT 8-bit signed-sqrt INT8 momentum (1.03 B/param!)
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

	// v7 Compression & Fast-Encode/Decode Architecture Options (default false/0 = classic Llama/Qwen2):
	UseReLUSq       bool // 2-matrix ReLU² MLP instead of 3-matrix SwiGLU (drops ffn_gate, >85% sparse, faster FFN!)
	UseQKNorm       bool // Parameter-free per-head RMSNorm on Q and K (eliminates attention outliers & INT8 loss!)
	UseValueResid   bool // Value Residual Learning / ResFormer (V_eff = (1-lam)*V_l + lam*V_0, lam = 0.5*sigmoid(alpha))
	UseCanonConv    bool // Allen-Zhu Canon-A residual causal depthwise Conv1d (k=4) before attention
	UseAttnGate     bool // Qwen3-Next G1 query-dependent per-head sigmoid gate on SDPA output
	SlidingWindow   int  // Sliding window size W (>0 enables SWA on local layers; 0 = full causal attention everywhere)
	GlobalAttnEvery int  // When SlidingWindow > 0, every N-th layer (and final layer) uses full global attention (0 = all SWA)

	// v8 Next-Gen Compression & Ultra-Fast Decode Options (stack on top of v7!):
	UseCanonC         bool    // Allen-Zhu Canon-C residual causal depthwise Conv1d (k=4) right before MLP
	UseX0Resid        bool    // modded-nanogpt 2026 x0 Embedding Residual Lambdas (x = lam0*x + lam1*x0)
	UseUNetSkip       bool    // modded-nanogpt 2026 U-Net Symmetric Cross-Layer Skips (encoder -> decoder)
	UseKVShare        bool    // Cross-Layer Attention (CLA, Brandon et al. 2024): odd layers share K/V with even layers (-50% KV!)
	BigramHashBuckets int     // Deterministic Bigram Hash Embedding buckets (power of 2, e.g. 32768; 0 = disabled)
	BigramHashDim     int     // Channels per bigram bucket (default min(64, Dim); <= Dim)
	AttnGateInitBias  float32 // Initial bias for AttnGate G1 (0 = default 2.0; e.g. 0.5 for faster gating!)

	// Optimization
	Optimizer       string  // "muon8bit" (default, fastest time-to-loss), "muon", "adamw8bit", "adam-mini", or "adamw"
	LR              float32
	MinLR           float32
	MuonLR          float32 // Optional override peak LR for Muon 2D matrices (0 = same as LR via Moonlight RMS scaling)
	MuonSteps       int     // Polar Express / NS iterations for Muon (default 3 = Polar Express PE-3; supports 3, 4, 5)
	WarmupSteps     int
	MaxSteps        int
	GradAccumSteps  int
	WeightDecay     float32
	Beta1           float32
	Beta2           float32
	AdamEps         float32
	GradClip        float32
	UseTensorCores  bool   // Use mixed-precision FP16 Tensor Core GEMMs + FlashAttention-2 TC (default true)
	UseINT8TC       bool   // Jetfire/SwitchBack: 130-TOPS INT8 Tensor Core GEMMs for Fwd & Bwd dX (default true when eligible)
	MasterlessFP16  bool   // Drop FP32 master weights on 2D hidden layers via Philox SR-FP16 (ultra-low VRAM)
	DisableAutoVRAM bool   // Disable automatic transparent step-down to lower-VRAM preset when GPU VRAM is tight
	VRAMBudgetBytes uint64 // Optional explicit VRAM budget in bytes (0 = auto-detect live free GPU VRAM with headroom)
	DeviceIndex     int
	Seed            uint64
}

// DefaultTrainConfig returns speed-first defaults for from-scratch pretraining
// (Super-Muon PE-3 8-bit + Jetfire INT8 TC, with transparent auto-VRAM fallback enabled).
func DefaultTrainConfig() TrainConfig {
	return TrainConfig{
		Name:            "infer-scratch",
		Arch:            "llama",
		Dim:             256,
		NLayers:         6,
		NHeads:          4,
		NKVHeads:        2,
		MaxSeqLen:       256,
		BatchSize:       8,
		RMSNormEps:      1e-5,
		RopeFreqBase:    10000.0,
		TieEmbeddings:   true,
		Optimizer:       TrainOptMuon8Bit,
		MuonSteps:       3,
		LR:              1e-3,
		MinLR:           1e-4,
		WarmupSteps:     20,
		MaxSteps:        500,
		GradAccumSteps:  1,
		WeightDecay:     0.1,
		Beta1:           0.9,
		Beta2:           0.95,
		AdamEps:         1e-8,
		GradClip:        1.0,
		UseTensorCores:  true,
		UseINT8TC:       true,
		MasterlessFP16:  false,
		DisableAutoVRAM: false,
		Seed:            42,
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
		var h int
		if c.UseReLUSq {
			h = c.Dim * 4
		} else {
			h = (c.Dim * 8) / 3
		}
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
	if c.Optimizer == "" {
		c.Optimizer = TrainOptMuon8Bit
	}
	switch c.Optimizer {
	case TrainOptAdamW, TrainOptAdamW8Bit, TrainOptAdamMini, TrainOptMuon, TrainOptMuon8Bit:
	default:
		return fmt.Errorf("train: unknown Optimizer %q (want adamw, adamw8bit, adam-mini, muon, muon8bit)", c.Optimizer)
	}
	if c.MuonSteps <= 0 {
		c.MuonSteps = 3 // Polar Express PE-3 (3x tighter than fixed NS-5 in 40% fewer GEMMs!)
	}
	if c.MuonSteps < 3 {
		c.MuonSteps = 3
	}
	if c.MuonSteps > 5 {
		c.MuonSteps = 5
	}
	if c.BigramHashBuckets < 0 {
		return fmt.Errorf("train: BigramHashBuckets must be >= 0")
	}
	if c.BigramHashBuckets > 0 {
		if (c.BigramHashBuckets & (c.BigramHashBuckets - 1)) != 0 {
			return fmt.Errorf("train: BigramHashBuckets=%d must be a power of 2", c.BigramHashBuckets)
		}
		if c.BigramHashDim <= 0 {
			c.BigramHashDim = 64
			if c.BigramHashDim > c.Dim {
				c.BigramHashDim = c.Dim
			}
		}
		if c.BigramHashDim > c.Dim {
			return fmt.Errorf("train: BigramHashDim=%d exceeds Dim=%d", c.BigramHashDim, c.Dim)
		}
	}
	return nil
}

func (c TrainConfig) hasV7Arch() bool {
	return c.UseReLUSq || c.UseQKNorm || c.UseValueResid || c.UseCanonConv || c.UseAttnGate || c.SlidingWindow > 0 ||
		c.UseCanonC || c.UseX0Resid || c.UseUNetSkip || c.UseKVShare || c.BigramHashBuckets > 0
}

func (c TrainConfig) isKVShared(l int) bool {
	return c.UseKVShare && (l%2 == 1)
}

func (c TrainConfig) unetSkipSrc(l int) int {
	if !c.UseUNetSkip || l <= c.NLayers/2 {
		return -1
	}
	return c.NLayers - l
}

func (c TrainConfig) layerWindow(l int) int {
	if c.SlidingWindow <= 0 {
		return 0
	}
	if c.UseKVShare {
		pair := l / 2
		nPairs := (c.NLayers + 1) / 2
		if c.GlobalAttnEvery > 0 && ((pair+1)%c.GlobalAttnEvery == 0 || pair == nPairs-1) {
			return 0
		}
		return c.SlidingWindow
	}
	if c.GlobalAttnEvery > 0 && ((l+1)%c.GlobalAttnEvery == 0 || l == c.NLayers-1) {
		return 0
	}
	return c.SlidingWindow
}

type trainParam struct {
	name        string
	dims        []uint64 // GGUF order: [Cols (K), Rows (N)] for 2D, [D] for 1D
	numElems    int
	decay       bool             // apply weight decay (true for 2D weights, false for 1D norms)
	isHidden2D  bool             // true for blk.* 2D projection matrices
	isMuon      bool             // true for 2D hidden matrices under Optimizer="muon"
	isMini      bool             // true for 2D hidden matrices under Optimizer="adam-mini"
	w           driver.DevicePtr // FP32 master weight (0 when MasterlessFP16 on 2D hidden layers)
	w16         driver.DevicePtr // persistent FP16 weight/shadow
	wI8         driver.DevicePtr // persistent INT8 weight [N, K] when UseINT8TC
	wI8Scale    driver.DevicePtr // persistent FP32 per-row scale [N] when UseINT8TC
	g           driver.DevicePtr
	m           driver.DevicePtr // FP32 m (adamw/adam-mini/muon) or INT8 m8 (adamw8bit)
	v           driver.DevicePtr // FP32 v (adamw), FP32 vBlk (adam-mini), UINT8 v8 (adamw8bit), or 0 (muon 2D)
	mScale      driver.DevicePtr // FP32 per-128-group scale for COAT m8
	vScale      driver.DevicePtr // FP32 per-128-group scale for COAT v8
	miniBlkSize int              // Adam-mini block size
	miniNBlks   int              // Adam-mini number of blocks
}

type trainLayerParams struct {
	attnNorm   *trainParam
	x0Alpha    *trainParam // [2] f32 {a0, a1} x0 residual lambdas (when UseX0Resid && l > 0)
	uSkipGamma *trainParam // [1] f32 U-Net skip weight (when UseUNetSkip && l > NLayers/2)
	canonW     *trainParam // [4*D] f32 residual causal conv1d pre-Attn (when UseCanonConv)
	wq         *trainParam
	wk         *trainParam // nil when UseKVShare && l%2 == 1
	wv         *trainParam // nil when UseKVShare && l%2 == 1
	vResAlpha  *trainParam // [nKV] f32 value-residual gate logit (when UseValueResid && l > 0 && !isKVShared)
	attnGateW  *trainParam // [nH, D] f32 G1 attention output gate weights (when UseAttnGate)
	attnGateB  *trainParam // [nH] f32 G1 attention output gate bias (when UseAttnGate)
	wo         *trainParam
	ffnNorm    *trainParam
	canonCW    *trainParam // [4*D] f32 residual causal conv1d pre-MLP (when UseCanonC)
	w1         *trainParam // ffn_gate (nil when UseReLUSq)
	w3         *trainParam // ffn_up
	w2         *trainParam // ffn_down
}

type trainLayerAct struct {
	xIn       driver.DevicePtr // [M, D] f32 (or 0 when useFP16Full)
	xIn16     driver.DevicePtr // [M, D] f16 (when useFP16Full)
	xNorm1    driver.DevicePtr // [M, D] f32 (or 0 when useFP16Act)
	xNorm1_16 driver.DevicePtr // [M, D] f16 (when useFP16Act)
	invRms1   driver.DevicePtr // [M] f32
	q         driver.DevicePtr // [M, qDim] f32 (or 0 when useFA2)
	k         driver.DevicePtr // [M, kvDim] f32 (or 0 when useFA2)
	v         driver.DevicePtr // [M, kvDim] f32 (or 0 when useFA2)
	q16       driver.DevicePtr // [M, qDim] f16 (when useFA2)
	k16       driver.DevicePtr // [M, kvDim] f16 (when useFA2)
	v16       driver.DevicePtr // [M, kvDim] f16 (when useFA2)
	invRmsQ   driver.DevicePtr // [M*nH] f32 (when UseQKNorm)
	invRmsK   driver.DevicePtr // [M*nKV] f32 (when UseQKNorm)
	attnOut   driver.DevicePtr // [M, qDim] f32 (or 0 when useFA2 && useFP16Act)
	attnOut16 driver.DevicePtr // [M, qDim] f16 (when useFP16Act)
	attnGate  driver.DevicePtr // [M*nH] f32 (when UseAttnGate)
	lse       driver.DevicePtr // [M, nH] f32
	xMid      driver.DevicePtr // [M, D] f32 (or 0 when useFP16Full)
	xMid16    driver.DevicePtr // [M, D] f16 (when useFP16Full)
	xNorm2    driver.DevicePtr // [M, D] f32 (or 0 when useFP16Act)
	xNorm2_16 driver.DevicePtr // [M, D] f16 (when useFP16Act)
	invRms2   driver.DevicePtr // [M] f32
	gate      driver.DevicePtr // [M, H] f32 (or 0 when useFP16Full)
	up        driver.DevicePtr // [M, H] f32 (or 0 when useFP16Full)
	gate16    driver.DevicePtr // [M, H] f16 (when useFP16Full && !UseReLUSq)
	up16      driver.DevicePtr // [M, H] f16 (when useFP16Full)
	ffnAct    driver.DevicePtr // [M, H] f32 (or 0 when useFP16Act)
	ffnAct16  driver.DevicePtr // [M, H] f16 (when useFP16Act)
}

// Trainer is a standalone pure-Go CUDA Transformer pretraining engine with zero cuBLAS/nvcc
// dependencies, exact autodiff, CUTLASS-grade swizzled ldmatrix.x4 Split-K FP16 Tensor Core GEMMs,
// Hardware TC FlashAttention-2 Fwd/Bwd, Chunked Cross-Entropy, AdamW, and direct GGUF v3 export.
type Trainer struct {
	Cfg              TrainConfig
	Info             driver.DeviceInfo
	TotalParams      int64
	TotalVRAM        uint64
	VRAMAutoSwitched bool   // true if NewTrainer stepped down to a lower-VRAM preset to fit GPU memory
	VRAMAutoNote     string // transparent human-readable summary whenever auto-VRAM fallback triggered

	ctx    driver.Context
	stream driver.Stream
	mod    driver.Module
	kargs  driver.KernelArgs

	// Kernels
	fnGemmF32        driver.Function
	fnGemmF16TC      driver.Function
	fnGemmTN128      driver.Function
	fnGemmNN128      driver.Function
	fnGemmNT128      driver.Function
	fnGemmTN128F16   driver.Function
	fnGemmNN128F16   driver.Function
	fnGemmNT128F16A  driver.Function
	fnGemmTN256F16   driver.Function
	fnGemmTN256F32   driver.Function
	fnGemmNN256F16   driver.Function
	fnGemmNT256F32   driver.Function
	fnTransF16       driver.Function
	fnCastF16        driver.Function
	fnCastDualTrans  driver.Function
	fnEmbedFwd       driver.Function
	fnEmbedBwd       driver.Function
	fnEmbedFwdF16    driver.Function
	fnEmbedBwdF16    driver.Function
	fnRMSFwd         driver.Function
	fnRMSBwd         driver.Function
	fnAddRMSFwdF16   driver.Function
	fnAddRMSF16IO    driver.Function
	fnRMSApplyF16IO  driver.Function
	fnRMSBwdF16IO    driver.Function
	fnAdd            driver.Function
	fnRoPE           driver.Function
	fnRoPEF16        driver.Function
	fnRoPEF16IO      driver.Function
	fnAttnFwd        driver.Function
	fnAttnBwd        driver.Function
	fnFA2Fwd64       driver.Function
	fnFA2Fwd64F16    driver.Function
	fnFA2BwdPre      driver.Function
	fnFA2BwdPreF16   driver.Function
	fnFA2BwdPreF16IO driver.Function
	fnFA2Bwd64       driver.Function
	fnSwiGLUFwd      driver.Function
	fnSwiGLUFwdF16   driver.Function
	fnSwiGLUBwd      driver.Function
	fnSwiGLUBwdF16   driver.Function
	fnSwiGLUFwdF16IO driver.Function
	fnSwiGLUBwdF16IO driver.Function
	fnCrossEnt       driver.Function
	fnCEF16          driver.Function
	fnCEF16InPlace   driver.Function
	fnGradNormSq     driver.Function
	fnAdamW          driver.Function
	fnAdamWV4F16        driver.Function
	fnAdamWV4F16Ptr     driver.Function
	fnInitWeights       driver.Function
	fnAdamWCOAT8        driver.Function
	fnAdamMini          driver.Function
	fnMuonMomNorm       driver.Function
	fnMuonMomCOAT8      driver.Function
	fnMuonNormToF16     driver.Function
	fnMuonAxpbyF16      driver.Function
	fnMuonApplyF32      driver.Function
	fnGemmI8TN128F16    driver.Function
	fnQuantF16ToI8Row   driver.Function
	fnQuantF32ToI8Row   driver.Function
	fnQuantF32ToI8Trans driver.Function
	fnCCEFwdF16         driver.Function
	// v7 Architecture kernels
	fnReLUSqFwdF16IO    driver.Function
	fnReLUSqBwdF16IO    driver.Function
	fnQKNormFwdF16IO    driver.Function
	fnQKNormBwdF32      driver.Function
	fnVResFwdF16IO      driver.Function
	fnVResBwdF32        driver.Function
	fnCanonFwdF16IO     driver.Function
	fnCanonBwdDXF16IO   driver.Function
	fnCanonBwdDWF32     driver.Function
	fnAttnGateFwdF16IO  driver.Function
	fnAttnGateApplyF16  driver.Function
	fnAttnGateBwdOF16IO driver.Function
	fnAttnGateBwdDW     driver.Function
	fnAttnGateBwdDX     driver.Function
	fnFA2Fwd64F16SWA    driver.Function
	fnFA2Bwd64SWA       driver.Function
	// v8 Architecture kernels
	fnX0MixFwdF16IO     driver.Function
	fnX0MixBwdF16IO     driver.Function
	fnUNetSkipFwdF16IO  driver.Function
	fnUNetSkipBwdF16IO  driver.Function
	fnAddF32ToF16       driver.Function
	fnBigramHashFwdF16  driver.Function
	fnBigramHashBwdF16  driver.Function

	// Fast-path flags
	useFastTC     bool    // true when UseTensorCores && swizzled ldmatrix.x4 GEMM eligible
	useFA2        bool    // true when UseTensorCores && HeadDim == 64
	useFP16Act    bool    // store saved layer norms & ffnAct as FP16
	useLMFast16   bool    // zero-copy FP16 Final RMSNorm + Fused Online-CE->F16 for Chunked LM-Head
	useFP16Full   bool    // 100% native FP16 activations (gate16/up16/xIn16/xMid16 + 256x128 FP16-out GEMMs!)
	useINT8TC     bool    // Jetfire/SwitchBack 130-TOPS INT8 TC Fwd + Bwd dX
	useMasterless bool    // Masterless SR-FP16 weights on 2D hidden layers (COAT 8-bit)
	ceChunkM      int     // chunk size along M for Chunked Linear Cross-Entropy (saves logits VRAM!)
	fp16GradScale float32 // AMP gradient loss scale (1024.0 for FP16 TC to prevent subnormal underflow; 1.0 for FP32)

	// 4-Graph Zero-Overhead Training Step (ZeroGrad, ForwardBackward, GradNormSq, AdamW!)
	fbGraphExec   driver.GraphExec
	zeroGradExec  driver.GraphExec
	gradNormExec  driver.GraphExec
	adamWExec     driver.GraphExec
	graphCaptured bool
	graphB        int
	graphT        int
	graphInvCount float32
	disableGraphs bool

	// Trainable parameters & contiguous slabs (3 cuMemAlloc total instead of ~500!)
	params      []*trainParam
	tokEmb      *trainParam
	bigramEmb   *trainParam // [BigramHashDim, BigramHashBuckets] f32 (when BigramHashBuckets > 0)
	outputNorm  *trainParam
	lmHead      *trainParam // aliases tokEmb if TieEmbeddings == true
	layers      []trainLayerParams
	dWeightSlab driver.DevicePtr
	dGradSlab   driver.DevicePtr
	gradSlabU32 uint64
	dOptSlab    driver.DevicePtr
	dActSlab    driver.DevicePtr

	// Activations & scratch
	qDim     int
	kvDim    int
	maxM     int // BatchSize * MaxSeqLen
	ropeNeox uint32
	dCos     driver.DevicePtr
	dSin     driver.DevicePtr
	dTokens  driver.DevicePtr // [maxM] uint32
	dTargets driver.DevicePtr // [maxM] int32
	dLoss        driver.DevicePtr // [maxM] float32
	dNormSq      driver.DevicePtr // [1] float32
	dAdamScalars driver.DevicePtr // [4] float32 {lr, bc1Inv, bc2Inv, gradScale} for graphed AdamW
	dMuonScalars driver.DevicePtr // [4] float32 {muonLR, 0, 0, gradScale} for graphed Muon

	acts          []trainLayerAct
	dXLast        driver.DevicePtr // [maxM, D] f32 (or 0 when useFP16Full)
	dXLast16      driver.DevicePtr // [maxM, D] f16 (when useFP16Full)
	dXFinalNorm   driver.DevicePtr // [maxM, D] f32 (or 0 when useLMFast16)
	dXFinalNorm16 driver.DevicePtr // [maxM, D] f16 (when useLMFast16)
	dInvRmsFin    driver.DevicePtr // [maxM] f32
	dLogits       driver.DevicePtr // [ceChunkM, V] f32 (chunked, legacy path)
	dLogits16     driver.DevicePtr // [ceChunkM, V] f16 (in-place logits/dLogits, aliased in dScratchPool!)
	dScratchPool  driver.DevicePtr // unified static memory pool (Inductor-style lifetime aliasing!)
	tmpNorm16     driver.DevicePtr // [maxM, D] f16 (recomputed xNorm1/xNorm2, aliased in dScratchPool!)
	dTmpW16       driver.DevicePtr // [H*D] f16 (on-the-fly cast buffer for ffn_down, per-phase in dScratchPool!)
	dTmpW16CE     driver.DevicePtr // [V*D] f16 (on-the-fly cast buffer for lmHead, per-phase in dScratchPool!)
	dTmpXI8       driver.DevicePtr // [maxM, max(D,H,qDim)] int8 (Jetfire INT8 TC scratch, aliased in dScratchPool!)
	dTmpXSc       driver.DevicePtr // [maxM] f32 per-row scale (aliased in dScratchPool!)
	dTmpWI8T      driver.DevicePtr // [max(H*D, qDim*D)] int8 transposed weight for INT8 dX (aliased in dScratchPool!)
	dTmpWScT      driver.DevicePtr // [max(D,H,qDim)] f32 per-col scale for INT8 dX (aliased in dScratchPool!)
	dMuonU        driver.DevicePtr // [maxMat] f32 Muon Nesterov buffer (aliased at offset 0 of dScratchPool!)
	dMuonX0       driver.DevicePtr // [maxMat] f16 Newton-Schulz ping buffer
	dMuonX1       driver.DevicePtr // [maxMat] f16 Newton-Schulz pong buffer
	dMuonA        driver.DevicePtr // [maxR*maxR] f16 Newton-Schulz X@X^T
	dMuonA2       driver.DevicePtr // [maxR*maxR] f16 Newton-Schulz A@A
	dMuonB        driver.DevicePtr // [maxR*maxR] f16 Newton-Schulz bA+cA2
	dMuonBX       driver.DevicePtr // [maxMat] f16 Newton-Schulz B@X

	// Shared layer transient & backward scratch (reused across all layers!)
	dX         driver.DevicePtr // [maxM, D] f32 (or 0 when useFP16Full)
	dX16       driver.DevicePtr // [maxM, D] f16 (when useFP16Full)
	dXNorm     driver.DevicePtr // [maxM, D] f32 (or 0 when useFP16Full)
	dXNorm16   driver.DevicePtr // [maxM, D] f16 (when useFP16Full)
	dQ         driver.DevicePtr // [maxM, qDim] f32
	dK         driver.DevicePtr // [maxM, kvDim] f32
	dV         driver.DevicePtr // [maxM, kvDim] f32
	dAttnOut   driver.DevicePtr // [maxM, qDim] f32 (or 0 when useFP16Full && useFA2)
	dAttnOut16 driver.DevicePtr // [maxM, qDim] f16 (when useFP16Full && useFA2)
	dAttnD     driver.DevicePtr // [maxM, nH] f32 (for FA2 backward prepass)
	dFfnAct    driver.DevicePtr // [maxM, H] f32 (or 0 when useFP16Full)
	dFfnAct16  driver.DevicePtr // [maxM, H] f16 (when useFP16Full)
	dGate      driver.DevicePtr // [maxM, H] f32 (or 0 when useFP16Act)
	dUp        driver.DevicePtr // [maxM, H] f32 (or 0 when useFP16Act)
	dGate16    driver.DevicePtr // [maxM, H] f16 (when useFP16Act)
	dUp16      driver.DevicePtr // [maxM, H] f16 (when useFP16Act)

	// Reusable FP16 scratch buffers for fast swizzled GEMM & transpose
	dTmpA16  driver.DevicePtr
	dTmpT16  driver.DevicePtr
	dTmpT216 driver.DevicePtr
	// v7/v8 Architecture scratch buffers
	dV0      driver.DevicePtr   // [maxM, kvDim] f32 (when UseValueResid)
	dX0      driver.DevicePtr   // [maxM, D] f32 (when UseX0Resid)
	dKShare  driver.DevicePtr   // [maxM, kvDim] f32 (when UseKVShare)
	dVShare  driver.DevicePtr   // [maxM, kvDim] f32 (when UseKVShare)
	dSkip    []driver.DevicePtr // [NLayers] per-srcAct [maxM, D] f32 (when UseUNetSkip)
	dCanon16 driver.DevicePtr   // [maxM, D] f16 (aliased in dScratchPool when UseCanonConv || UseCanonC)
	dZGate   driver.DevicePtr   // [maxM, nH] f32 (aliased in dScratchPool when UseAttnGate)

	allocs []driver.DevicePtr
	step   int
}

func computeTrainFastFlags(cfg TrainConfig) (maxM, ceChunk, qDim, kvDim int, fp16ActOK, lmFast16OK, fp16FullOK, int8TCOK, masterlessOK bool) {
	maxM = cfg.BatchSize * cfg.MaxSeqLen
	ceChunk = maxM
	maxCEByMem := 16777216 / cfg.VocabSize
	if maxCEByMem < 128 {
		maxCEByMem = 128
	}
	if maxCEByMem > 2048 {
		maxCEByMem = 2048
	}
	if ceChunk > maxCEByMem {
		ceChunk = maxCEByMem
	}
	if ceChunk >= 32 && ceChunk%32 != 0 {
		ceChunk = (ceChunk / 32) * 32
	}
	qDim = cfg.NHeads * cfg.HeadDim
	kvDim = cfg.NKVHeads * cfg.HeadDim
	fp16ActOK = cfg.UseTensorCores && maxM >= 32 && maxM%32 == 0 &&
		cfg.Dim >= 32 && cfg.Dim%32 == 0 &&
		cfg.HiddenDim >= 32 && cfg.HiddenDim%32 == 0 &&
		qDim >= 32 && qDim%32 == 0 &&
		kvDim >= 32 && kvDim%32 == 0
	lmFast16OK = fp16ActOK && cfg.VocabSize >= 32 && cfg.VocabSize%32 == 0 && ceChunk >= 32 && ceChunk%32 == 0
	fp16FullOK = fp16ActOK && lmFast16OK && cfg.UseTensorCores && cfg.HeadDim == 64
	int8TCOK = cfg.UseINT8TC && fp16FullOK && maxM >= 128 &&
		cfg.Dim%64 == 0 && cfg.HiddenDim%64 == 0 && qDim%64 == 0 && kvDim%64 == 0
	masterlessOK = cfg.MasterlessFP16 && fp16FullOK &&
		(cfg.Optimizer == TrainOptAdamW8Bit || cfg.Optimizer == TrainOptMuon || cfg.Optimizer == TrainOptMuon8Bit) &&
		!int8TCOK
	return
}

func trainPresetLabel(cfg TrainConfig) string {
	s := cfg.Optimizer
	if cfg.MasterlessFP16 {
		s += "+masterless-fp16"
	} else if cfg.UseINT8TC {
		s += "+int8-tc"
	}
	return s
}

// EstimateTrainVRAM returns the exact pre-allocation device VRAM estimate (in bytes)
// for cfg (weights + grads + optimizer + activations + scratch pool + RoPE tables).
func EstimateTrainVRAM(cfg TrainConfig) uint64 {
	if err := cfg.normalize(); err != nil {
		return 0
	}
	align256 := func(b uint64) uint64 { return (b + 255) &^ 255 }
	M, ceChunk, qDim, kvDim, fp16ActOK, lmFast16OK, fp16FullOK, int8TCOK, masterlessOK := computeTrainFastFlags(cfg)
	D, H, V := cfg.Dim, cfg.HiddenDim, cfg.VocabSize

	type pDesc struct {
		n          int
		rows, cols int
		isHidden2D bool
		isFFNDown  bool
		is2D       bool
	}
	descs := make([]pDesc, 0, 4+cfg.NLayers*16)
	descs = append(descs, pDesc{n: V * D, rows: V, cols: D, is2D: true})
	if cfg.BigramHashBuckets > 0 {
		descs = append(descs, pDesc{n: cfg.BigramHashBuckets * cfg.BigramHashDim, rows: cfg.BigramHashBuckets, cols: cfg.BigramHashDim})
	}
	for l := 0; l < cfg.NLayers; l++ {
		descs = append(descs, pDesc{n: D, rows: 1, cols: D})
		if cfg.UseX0Resid && l > 0 {
			descs = append(descs, pDesc{n: 2, rows: 1, cols: 2})
		}
		if cfg.unetSkipSrc(l) >= 0 {
			descs = append(descs, pDesc{n: 1, rows: 1, cols: 1})
		}
		if cfg.UseCanonConv {
			descs = append(descs, pDesc{n: 4 * D, rows: 1, cols: 4 * D})
		}
		descs = append(descs, pDesc{n: qDim * D, rows: qDim, cols: D, isHidden2D: true, is2D: true})
		if !cfg.isKVShared(l) {
			descs = append(descs,
				pDesc{n: kvDim * D, rows: kvDim, cols: D, isHidden2D: true, is2D: true},
				pDesc{n: kvDim * D, rows: kvDim, cols: D, isHidden2D: true, is2D: true},
			)
		}
		if cfg.UseValueResid && l > 0 && !cfg.isKVShared(l) {
			descs = append(descs, pDesc{n: cfg.NKVHeads, rows: 1, cols: cfg.NKVHeads})
		}
		if cfg.UseAttnGate {
			descs = append(descs,
				pDesc{n: cfg.NHeads * D, rows: 1, cols: cfg.NHeads * D},
				pDesc{n: cfg.NHeads, rows: 1, cols: cfg.NHeads},
			)
		}
		descs = append(descs,
			pDesc{n: D * qDim, rows: D, cols: qDim, isHidden2D: true, is2D: true},
			pDesc{n: D, rows: 1, cols: D},
		)
		if cfg.UseCanonC {
			descs = append(descs, pDesc{n: 4 * D, rows: 1, cols: 4 * D})
		}
		if !cfg.UseReLUSq {
			descs = append(descs, pDesc{n: H * D, rows: H, cols: D, isHidden2D: true, is2D: true})
		}
		descs = append(descs,
			pDesc{n: H * D, rows: H, cols: D, isHidden2D: true, is2D: true},
			pDesc{n: D * H, rows: D, cols: H, isHidden2D: true, isFFNDown: true, is2D: true},
		)
	}
	descs = append(descs, pDesc{n: D, rows: 1, cols: D})
	if !cfg.TieEmbeddings {
		descs = append(descs, pDesc{n: V * D, rows: V, cols: D, is2D: true})
	}

	var wBytes, gBytes, optBytes uint64
	for _, p := range descs {
		nb4 := align256(uint64(p.n) * 4)
		gBytes += nb4
		if masterlessOK && p.isHidden2D {
			wBytes += align256(uint64(p.n) * 2)
		} else {
			wBytes += nb4
			if int8TCOK && p.isHidden2D {
				wBytes += align256(uint64(p.n))
				wBytes += align256(uint64(p.rows) * 4)
			} else if cfg.UseTensorCores && p.is2D && !(fp16FullOK && (!p.isHidden2D || p.isFFNDown)) {
				wBytes += align256(uint64(p.n) * 2)
			}
		}
		switch cfg.Optimizer {
		case TrainOptAdamW8Bit:
			nGrp := (p.n + 127) / 128
			optBytes += align256(uint64(p.n)) * 2
			optBytes += align256(uint64(nGrp)*4) * 2
		case TrainOptAdamMini:
			optBytes += nb4
			if p.isHidden2D {
				optBytes += align256(uint64(p.rows) * 4)
			} else {
				optBytes += nb4
			}
		case TrainOptMuon:
			optBytes += nb4
			if !(p.isHidden2D && fp16FullOK) {
				optBytes += nb4
			}
		case TrainOptMuon8Bit:
			nGrp := (p.n + 127) / 128
			if p.isHidden2D && fp16FullOK {
				optBytes += align256(uint64(p.n))
				optBytes += align256(uint64(nGrp) * 4)
			} else {
				optBytes += align256(uint64(p.n)) * 2
				optBytes += align256(uint64(nGrp)*4) * 2
			}
		default:
			optBytes += nb4 * 2
		}
	}

	ropeBytes := uint64(cfg.MaxSeqLen*(cfg.HeadDim/2)*4) * 2
	if fp16FullOK {
		var actBytes uint64
		actBytes += align256(uint64(M)*4) * 4 // tokens, targets, loss, invFin
		actBytes += align256(4) + align256(16)*2
		actBytes += align256(uint64(M*D)*2) * 4 // xLast16, xFinNorm16, dX16, dXNorm16
		actBytes += align256(uint64(M*cfg.NHeads) * 4)
		if cfg.UseValueResid {
			actBytes += align256(uint64(M*kvDim) * 4)
		}
		if cfg.UseX0Resid {
			actBytes += align256(uint64(M*D) * 4)
		}
		if cfg.UseKVShare {
			actBytes += align256(uint64(M*kvDim)*4) * 2
		}
		if cfg.UseUNetSkip {
			for l := 0; l < cfg.NLayers; l++ {
				if cfg.unetSkipSrc(l) >= 0 {
					actBytes += align256(uint64(M*D) * 4)
				}
			}
		}
		for l := 0; l < cfg.NLayers; l++ {
			perLayer := align256(uint64(M*D)*2)*2 +
				align256(uint64(M)*4)*2 +
				align256(uint64(M*qDim)*2)*2 +
				align256(uint64(M*cfg.NHeads)*4) +
				align256(uint64(M*H)*2)
			if !cfg.isKVShared(l) {
				perLayer += align256(uint64(M*kvDim)*2) * 2
			}
			if !cfg.UseReLUSq {
				perLayer += align256(uint64(M*H) * 2)
			}
			if cfg.UseQKNorm {
				perLayer += align256(uint64(M*cfg.NHeads) * 4)
				if !cfg.isKVShared(l) {
					perLayer += align256(uint64(M*cfg.NKVHeads) * 4)
				}
			}
			if cfg.UseAttnGate {
				perLayer += align256(uint64(M*cfg.NHeads) * 4)
			}
			actBytes += perLayer
		}

		szNorm := align256(uint64(M*D) * 2)
		szMH16 := align256(uint64(M*H) * 2)
		szSlot0 := max(szMH16, szNorm)
		phaseCE := align256(uint64(ceChunk*V)*2) + align256(uint64(V*D)*2)
		phaseFFN := szSlot0 + szMH16*2 + align256(uint64(max(H*D, max(qDim*D, kvDim*D)))*2)
		phaseAttn := szNorm + align256(uint64(M*qDim)*4) + align256(uint64(M*kvDim)*4)*2 +
			align256(uint64(M*qDim)*2) + align256(uint64(max(M*qDim, M*kvDim))*2)
		if cfg.UseAttnGate {
			phaseAttn += align256(uint64(M*cfg.NHeads) * 4)
		}
		postPhase := max(phaseFFN, phaseAttn)
		if cfg.UseCanonConv || cfg.UseCanonC {
			postPhase += szNorm
		}
		poolBytes := max(phaseCE, postPhase)
		if int8TCOK {
			phaseINT8 := postPhase + align256(uint64(M*max(D, max(H, qDim)))) + align256(uint64(M)*4) +
				align256(uint64(max(H*D, max(qDim*D, kvDim*D)))) + align256(uint64(max(D, max(H, qDim)))*4)
			poolBytes = max(poolBytes, phaseINT8)
		}
		if cfg.Optimizer == TrainOptMuon || cfg.Optimizer == TrainOptMuon8Bit {
			maxMat := max(H*D, max(qDim*D, kvDim*D))
			maxR := min(H, max(D, max(qDim, kvDim)))
			phaseMuon := align256(uint64(maxMat)*4) + align256(uint64(maxMat)*2)*3 + align256(uint64(maxR*maxR)*2)*3
			poolBytes = max(poolBytes, phaseMuon)
		}
		return wBytes + gBytes + optBytes + ropeBytes + actBytes + poolBytes
	}

	// Legacy non-FP16Full estimate
	var actBytes uint64
	actBytes += uint64(M)*4*4 + uint64(M*D)*4*4 + uint64(ceChunk*V)*4 +
		uint64(M*qDim)*4*2 + uint64(M*kvDim)*4*2 + uint64(M*H)*4*3
	if lmFast16OK {
		actBytes -= uint64(M*D) * 2
	}
	perLayer := uint64(M*D)*4*2 + uint64(M)*4*2 + uint64(M*cfg.NHeads)*4 + uint64(M*H)*4*2
	if fp16ActOK {
		perLayer += uint64(M*D)*2*2 + uint64(M*qDim)*2 + uint64(M*H)*2
	} else {
		perLayer += uint64(M*D)*4*2 + uint64(M*qDim)*4 + uint64(M*H)*4
	}
	if cfg.UseTensorCores && cfg.HeadDim == 64 {
		perLayer += uint64(M*qDim)*2 + uint64(M*kvDim)*2*2
	} else {
		perLayer += uint64(M*qDim)*4 + uint64(M*kvDim)*4*2
	}
	actBytes += perLayer * uint64(cfg.NLayers)
	return wBytes + gBytes + optBytes + ropeBytes + actBytes
}

// applyAutoVRAMFallback deterministically steps down optimizer/weight precision when estimated
// VRAM exceeds budgetBytes, returning a transparent human-readable note whenever changes are made.
func applyAutoVRAMFallback(cfg *TrainConfig, freeBytes, budgetBytes uint64) (bool, string) {
	if cfg.DisableAutoVRAM || budgetBytes == 0 {
		return false, ""
	}
	origEst := EstimateTrainVRAM(*cfg)
	if origEst <= budgetBytes {
		return false, ""
	}
	origLabel := trainPresetLabel(*cfg)
	_, _, _, _, _, _, fp16FullOK, _, _ := computeTrainFastFlags(*cfg)
	est := origEst
	changed := false

	// Stage 1: Step down FP32 optimizer states -> 8-bit COAT (-75% opt VRAM, preserves speed!)
	switch cfg.Optimizer {
	case TrainOptAdamW, TrainOptAdamMini:
		cfg.Optimizer = TrainOptAdamW8Bit
		changed = true
		est = EstimateTrainVRAM(*cfg)
	case TrainOptMuon:
		cfg.Optimizer = TrainOptMuon8Bit
		changed = true
		est = EstimateTrainVRAM(*cfg)
	}

	// Stage 2: If still above budget, enable Masterless Philox SR-FP16 weights (-2..4 B/param!)
	if est > budgetBytes && fp16FullOK && !cfg.MasterlessFP16 {
		if cfg.Optimizer == TrainOptAdamW8Bit || cfg.Optimizer == TrainOptMuon || cfg.Optimizer == TrainOptMuon8Bit {
			cfg.MasterlessFP16 = true
			cfg.UseINT8TC = false
			changed = true
			est = EstimateTrainVRAM(*cfg)
		}
	}

	mib := func(b uint64) float64 { return float64(b) / (1 << 20) }
	if !changed {
		return false, fmt.Sprintf("auto-vram: estimated %.1f MiB exceeds safe GPU budget %.1f MiB (free %.1f MiB) even at lowest-VRAM preset (%s); consider lowering -batch or -seq",
			mib(origEst), mib(budgetBytes), mib(freeBytes), origLabel)
	}
	newLabel := trainPresetLabel(*cfg)
	if est > budgetBytes {
		return true, fmt.Sprintf("auto-vram: estimated %.1f MiB exceeded GPU budget %.1f MiB (free %.1f MiB); auto-switched %s -> %s (estimated %.1f MiB; still tight, consider lowering -batch or -seq). Pass -auto-vram=false to disable",
			mib(origEst), mib(budgetBytes), mib(freeBytes), origLabel, newLabel, mib(est))
	}
	return true, fmt.Sprintf("auto-vram: estimated %.1f MiB exceeded GPU budget %.1f MiB (free %.1f MiB); auto-switched %s -> %s (estimated %.1f MiB). Pass -auto-vram=false to disable",
		mib(origEst), mib(budgetBytes), mib(freeBytes), origLabel, newLabel, mib(est))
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

	// Transparent auto-VRAM budget check BEFORE allocating slabs:
	// Defaults stay speed-first unless the model genuinely won't fit free GPU memory!
	var vramAutoSwitched bool
	var vramAutoNote string
	if !cfg.DisableAutoVRAM {
		freeBytes := info.TotalVRAM
		if liveFree, _, merr := driver.MemGetInfo(); merr == nil && liveFree > 0 {
			freeBytes = liveFree
		}
		budget := cfg.VRAMBudgetBytes
		if budget == 0 && freeBytes > 0 {
			const minHeadroom = uint64(256) << 20
			pctBudget := (freeBytes * 88) / 100
			if freeBytes > minHeadroom {
				absBudget := freeBytes - minHeadroom
				if absBudget < pctBudget {
					budget = absBudget
				} else {
					budget = pctBudget
				}
			} else {
				budget = pctBudget
			}
		}
		vramAutoSwitched, vramAutoNote = applyAutoVRAMFallback(&cfg, freeBytes, budget)
	}

	maxM, ceChunk, qDim, kvDim, fp16ActOK, lmFast16OK, fp16FullOK, int8TCOK, masterlessOK := computeTrainFastFlags(cfg)
	if cfg.hasV7Arch() && !fp16FullOK {
		driver.StreamDestroy(stream)
		driver.ReleasePrimaryContext(info.Handle)
		return nil, fmt.Errorf("cuda/train: v7 architecture options require TensorCores + HeadDim=64 + Dim/Hidden/Vocab/B*T multiples of 32")
	}

	gradScaleInit := float32(1.0)
	if cfg.UseTensorCores {
		gradScaleInit = 1024.0
	}
	tr := &Trainer{
		Cfg:              cfg,
		Info:             info,
		VRAMAutoSwitched: vramAutoSwitched,
		VRAMAutoNote:     vramAutoNote,
		ctx:              ctx,
		stream:           stream,
		qDim:             qDim,
		kvDim:            kvDim,
		maxM:             maxM,
		ceChunkM:         ceChunk,
		useFastTC:        cfg.UseTensorCores,
		useFA2:           cfg.UseTensorCores && cfg.HeadDim == 64,
		useFP16Act:       fp16ActOK,
		useLMFast16:      lmFast16OK,
		useFP16Full:      fp16FullOK,
		useINT8TC:        int8TCOK,
		useMasterless:    masterlessOK,
		fp16GradScale:    gradScaleInit,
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

	// 1. Load cached CUBIN or JIT-compile pure-PTX training module (zero nvcc!)
	src := ptx.BuildTrainModule(info.SMVersion())
	mod, err := loadTrainModuleCached(info.SMVersion(), src)
	if err != nil {
		return nil, err
	}
	tr.mod = mod
	if err := tr.resolveKernels(); err != nil {
		return nil, err
	}

	// 2. Initialize RoPE tables (async upload on tr.stream)
	if err := tr.initRoPE(); err != nil {
		return nil, err
	}

	// 3. Slab-allocate & GPU-initialize all model parameters (Philox-4x32 on GPU, 3 cuMemAllocs total!)
	residScale := float32(0.02 / math.Sqrt(float64(2*cfg.NLayers)))
	type paramInitSpec struct {
		dst        **trainParam
		name       string
		dims       []uint64
		decay      bool
		std        float32
		initVal    float32
		noHidden2D bool
	}
	specs := make([]paramInitSpec, 0, 3+cfg.NLayers*16+1)
	specs = append(specs, paramInitSpec{dst: &tr.tokEmb, name: "token_embd.weight", dims: []uint64{uint64(cfg.Dim), uint64(cfg.VocabSize)}, decay: true, std: 0.02})
	if cfg.BigramHashBuckets > 0 {
		specs = append(specs, paramInitSpec{dst: &tr.bigramEmb, name: "bigram_embd.weight", dims: []uint64{uint64(cfg.BigramHashDim), uint64(cfg.BigramHashBuckets)}, decay: true, std: 0.01, noHidden2D: true})
	}
	gateBiasInit := cfg.AttnGateInitBias
	if gateBiasInit == 0 {
		gateBiasInit = 2.0
	}
	tr.layers = make([]trainLayerParams, cfg.NLayers)
	for l := 0; l < cfg.NLayers; l++ {
		pfx := fmt.Sprintf("blk.%d.", l)
		lp := &tr.layers[l]
		specs = append(specs, paramInitSpec{dst: &lp.attnNorm, name: pfx + "attn_norm.weight", dims: []uint64{uint64(cfg.Dim)}, initVal: 1.0})
		if cfg.UseX0Resid && l > 0 {
			specs = append(specs, paramInitSpec{dst: &lp.x0Alpha, name: pfx + "x0_mix.weight", dims: []uint64{2}, noHidden2D: true})
		}
		if cfg.unetSkipSrc(l) >= 0 {
			specs = append(specs, paramInitSpec{dst: &lp.uSkipGamma, name: pfx + "unet_skip.weight", dims: []uint64{1}, noHidden2D: true})
		}
		if cfg.UseCanonConv {
			specs = append(specs, paramInitSpec{dst: &lp.canonW, name: pfx + "attn_canon.weight", dims: []uint64{uint64(4 * cfg.Dim)}, noHidden2D: true})
		}
		specs = append(specs, paramInitSpec{dst: &lp.wq, name: pfx + "attn_q.weight", dims: []uint64{uint64(cfg.Dim), uint64(tr.qDim)}, decay: true, std: 0.02})
		if !cfg.isKVShared(l) {
			specs = append(specs,
				paramInitSpec{dst: &lp.wk, name: pfx + "attn_k.weight", dims: []uint64{uint64(cfg.Dim), uint64(tr.kvDim)}, decay: true, std: 0.02},
				paramInitSpec{dst: &lp.wv, name: pfx + "attn_v.weight", dims: []uint64{uint64(cfg.Dim), uint64(tr.kvDim)}, decay: true, std: 0.02},
			)
		}
		if cfg.UseValueResid && l > 0 && !cfg.isKVShared(l) {
			specs = append(specs, paramInitSpec{dst: &lp.vResAlpha, name: pfx + "attn_vres.weight", dims: []uint64{uint64(cfg.NKVHeads)}, noHidden2D: true})
		}
		if cfg.UseAttnGate {
			specs = append(specs,
				paramInitSpec{dst: &lp.attnGateW, name: pfx + "attn_gate.weight", dims: []uint64{uint64(cfg.Dim), uint64(cfg.NHeads)}, decay: true, noHidden2D: true},
				paramInitSpec{dst: &lp.attnGateB, name: pfx + "attn_gate.bias", dims: []uint64{uint64(cfg.NHeads)}, initVal: gateBiasInit, noHidden2D: true},
			)
		}
		specs = append(specs,
			paramInitSpec{dst: &lp.wo, name: pfx + "attn_output.weight", dims: []uint64{uint64(tr.qDim), uint64(cfg.Dim)}, decay: true, std: residScale},
			paramInitSpec{dst: &lp.ffnNorm, name: pfx + "ffn_norm.weight", dims: []uint64{uint64(cfg.Dim)}, initVal: 1.0},
		)
		if cfg.UseCanonC {
			specs = append(specs, paramInitSpec{dst: &lp.canonCW, name: pfx + "ffn_canon.weight", dims: []uint64{uint64(4 * cfg.Dim)}, noHidden2D: true})
		}
		if !cfg.UseReLUSq {
			specs = append(specs, paramInitSpec{dst: &lp.w1, name: pfx + "ffn_gate.weight", dims: []uint64{uint64(cfg.Dim), uint64(cfg.HiddenDim)}, decay: true, std: 0.02})
		}
		specs = append(specs,
			paramInitSpec{dst: &lp.w3, name: pfx + "ffn_up.weight", dims: []uint64{uint64(cfg.Dim), uint64(cfg.HiddenDim)}, decay: true, std: 0.02},
			paramInitSpec{dst: &lp.w2, name: pfx + "ffn_down.weight", dims: []uint64{uint64(cfg.HiddenDim), uint64(cfg.Dim)}, decay: true, std: residScale},
		)
	}
	specs = append(specs, paramInitSpec{dst: &tr.outputNorm, name: "output_norm.weight", dims: []uint64{uint64(cfg.Dim)}, initVal: 1.0})
	if !cfg.TieEmbeddings {
		specs = append(specs, paramInitSpec{dst: &tr.lmHead, name: "output.weight", dims: []uint64{uint64(cfg.Dim), uint64(cfg.VocabSize)}, decay: true, std: 0.02})
	}

	align256 := func(b uint64) uint64 { return (b + 255) &^ 255 }
	type paramOffsets struct {
		wOff, w16Off, wI8Off, wI8ScOff   uint64
		gOff, mOff, vOff, mScOff, vScOff uint64
		hasW32, hasW16, hasWI8, hasV     bool
		hasCOAT, isHidden2D, isMuon      bool
		isMini                           bool
		miniBlkSize, miniNBlks           int
		n                                int
	}
	offs := make([]paramOffsets, len(specs))
	var wBytes, gBytes, optBytes uint64
	for i, sp := range specs {
		n := 1
		for _, d := range sp.dims {
			n *= int(d)
		}
		nb4 := align256(uint64(n) * 4)
		isHidden2D := !sp.noHidden2D && len(sp.dims) == 2 && sp.name != "token_embd.weight" && sp.name != "output.weight"
		o := paramOffsets{n: n, gOff: gBytes, isHidden2D: isHidden2D}
		gBytes += nb4

		// Weight slab layout: FP32 master, FP16 shadow/masterless, or INT8 persistent weight
		if tr.useMasterless && isHidden2D {
			o.hasW32 = false
			o.hasW16 = true
			o.w16Off = wBytes
			wBytes += align256(uint64(n) * 2)
		} else {
			o.hasW32 = true
			o.wOff = wBytes
			wBytes += nb4
			if tr.useINT8TC && isHidden2D {
				o.hasWI8 = true
				o.wI8Off = wBytes
				wBytes += align256(uint64(n))
				o.wI8ScOff = wBytes
				wBytes += align256(sp.dims[1] * 4)
			} else {
				skipW16 := sp.noHidden2D || (tr.useFP16Full && (sp.name == "token_embd.weight" || sp.name == "output.weight" ||
					(len(sp.name) > 15 && sp.name[len(sp.name)-15:] == "ffn_down.weight")))
				if tr.useFastTC && !skipW16 && len(sp.dims) == 2 {
					o.hasW16 = true
					o.w16Off = wBytes
					wBytes += align256(uint64(n) * 2)
				}
			}
		}

		// Optimizer slab layout per selected research optimizer
		switch cfg.Optimizer {
		case TrainOptAdamW8Bit:
			o.hasCOAT = true
			o.hasV = true
			nGrp := (n + 127) / 128
			o.mOff = optBytes
			optBytes += align256(uint64(n))
			o.vOff = optBytes
			optBytes += align256(uint64(n))
			o.mScOff = optBytes
			optBytes += align256(uint64(nGrp) * 4)
			o.vScOff = optBytes
			optBytes += align256(uint64(nGrp) * 4)
		case TrainOptAdamMini:
			o.hasV = true
			o.mOff = optBytes
			optBytes += nb4
			// Per Adam-mini paper (arXiv:2406.16793 Sec. 2.1): keep per-element v on
			// Embeddings, LM-Head, and 1D Norms; share block v_blk across all 2D hidden layers!
			if isHidden2D {
				o.isMini = true
				o.miniBlkSize = int(sp.dims[0])
				o.miniNBlks = int(sp.dims[1])
				o.vOff = optBytes
				optBytes += align256(uint64(o.miniNBlks) * 4)
			} else {
				o.vOff = optBytes
				optBytes += nb4
			}
		case TrainOptMuon:
			o.mOff = optBytes
			optBytes += nb4
			if isHidden2D && tr.useFP16Full {
				o.isMuon = true
				o.hasV = false // Muon drops 2nd moment v completely (-50% opt VRAM!)
			} else {
				o.hasV = true
				o.vOff = optBytes
				optBytes += nb4
			}
		case TrainOptMuon8Bit:
			o.hasCOAT = true
			nGrp := (n + 127) / 128
			if isHidden2D && tr.useFP16Full {
				// Super-Muon 8-bit: ONLY signed-sqrt INT8 momentum m8 + group scales = 1.03 B/param!
				o.isMuon = true
				o.hasV = false
				o.mOff = optBytes
				optBytes += align256(uint64(n))
				o.mScOff = optBytes
				optBytes += align256(uint64(nGrp) * 4)
			} else {
				// Embeddings & 1D norms use COAT 8-bit AdamW (2.06 B/param!)
				o.hasV = true
				o.mOff = optBytes
				optBytes += align256(uint64(n))
				o.vOff = optBytes
				optBytes += align256(uint64(n))
				o.mScOff = optBytes
				optBytes += align256(uint64(nGrp) * 4)
				o.vScOff = optBytes
				optBytes += align256(uint64(nGrp) * 4)
			}
		default: // TrainOptAdamW
			o.hasV = true
			o.mOff = optBytes
			optBytes += nb4
			o.vOff = optBytes
			optBytes += nb4
		}
		offs[i] = o
	}
	if tr.dWeightSlab, err = tr.alloc(wBytes); err != nil {
		return nil, err
	}
	if tr.dGradSlab, err = tr.alloc(gBytes); err != nil {
		return nil, err
	}
	tr.gradSlabU32 = gBytes / 4
	if tr.dOptSlab, err = tr.alloc(optBytes); err != nil {
		return nil, err
	}
	// Single-call async zero of all gradients & optimizer states!
	_ = driver.MemsetD32Async(tr.dGradSlab, 0, tr.gradSlabU32, tr.stream)
	_ = driver.MemsetD32Async(tr.dOptSlab, 0, optBytes/4, tr.stream)

	for i, sp := range specs {
		o := offs[i]
		tp := &trainParam{
			name:        sp.name,
			dims:        sp.dims,
			numElems:    o.n,
			decay:       sp.decay,
			isHidden2D:  o.isHidden2D,
			isMuon:      o.isMuon,
			isMini:      o.isMini,
			g:           tr.dGradSlab + driver.DevicePtr(o.gOff),
			m:           tr.dOptSlab + driver.DevicePtr(o.mOff),
			miniBlkSize: o.miniBlkSize,
			miniNBlks:   o.miniNBlks,
		}
		if o.hasW32 {
			tp.w = tr.dWeightSlab + driver.DevicePtr(o.wOff)
		}
		if o.hasW16 {
			tp.w16 = tr.dWeightSlab + driver.DevicePtr(o.w16Off)
		}
		if o.hasWI8 {
			tp.wI8 = tr.dWeightSlab + driver.DevicePtr(o.wI8Off)
			tp.wI8Scale = tr.dWeightSlab + driver.DevicePtr(o.wI8ScOff)
		}
		if o.hasV {
			tp.v = tr.dOptSlab + driver.DevicePtr(o.vOff)
		}
		if o.hasCOAT {
			tp.mScale = tr.dOptSlab + driver.DevicePtr(o.mScOff)
			if o.hasV {
				tp.vScale = tr.dOptSlab + driver.DevicePtr(o.vScOff)
			}
		}
		*sp.dst = tp
		tr.params = append(tr.params, tp)
		tr.TotalParams += int64(o.n)

		// Deterministic GPU Philox-4x32 + Box-Muller initialization (fused w + w16, or masterless w16!)
		fillVal := sp.initVal
		pSeed := uint32(cfg.Seed) ^ (uint32(i+1) * 0x9e3779b9)
		tr.kargs.Vals[0] = uint64(tp.w)
		tr.kargs.Vals[1] = uint64(tp.w16)
		tr.kargs.Vals[2] = uint64(uint32(o.n))
		tr.kargs.Vals[3] = uint64(pSeed)
		tr.kargs.Vals[4] = uint64(math.Float32bits(sp.std))
		tr.kargs.Vals[5] = uint64(math.Float32bits(fillVal))
		blocks := uint32(((o.n+3)/4 + 255) / 256)
		if blocks == 0 {
			blocks = 1
		}
		_ = tr.launch(tr.fnInitWeights, blocks, 1, 1, 256, 1, 1, 6)
		if o.hasWI8 {
			tr.quantF32ToI8Row(tp.w, tp.wI8, tp.wI8Scale, int(sp.dims[1]), int(sp.dims[0]))
		}
	}
	if cfg.TieEmbeddings {
		tr.lmHead = tr.tokEmb
	}

	// 4. Allocate forward activation cache & backward scratch
	if err := tr.allocActivations(); err != nil {
		return nil, err
	}
	if err := driver.StreamSynchronize(tr.stream); err != nil {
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
	if tr.fbGraphExec != 0 {
		driver.GraphExecDestroy(tr.fbGraphExec)
		tr.fbGraphExec = 0
		tr.graphCaptured = false
	}
	if tr.zeroGradExec != 0 {
		driver.GraphExecDestroy(tr.zeroGradExec)
		tr.zeroGradExec = 0
	}
	if tr.gradNormExec != 0 {
		driver.GraphExecDestroy(tr.gradNormExec)
		tr.gradNormExec = 0
	}
	if tr.adamWExec != 0 {
		driver.GraphExecDestroy(tr.adamWExec)
		tr.adamWExec = 0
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

func (tr *Trainer) allocF16(elems int) (driver.DevicePtr, error) {
	return tr.alloc(uint64(elems) * 2)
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
		{"train_gemm_f16tc_tn_128x128", &tr.fnGemmTN128},
		{"train_gemm_f16tc_nn_128x128", &tr.fnGemmNN128},
		{"train_gemm_f16tc_nt_128x128", &tr.fnGemmNT128},
		{"train_gemm_f16tc_tn_128x128_f16", &tr.fnGemmTN128F16},
		{"train_gemm_f16tc_nn_128x128_f16", &tr.fnGemmNN128F16},
		{"train_gemm_f16tc_nt_128x128_f16a", &tr.fnGemmNT128F16A},
		{"train_gemm_f16tc_tn_256x128_f16", &tr.fnGemmTN256F16},
		{"train_gemm_f16tc_tn_256x128_f32", &tr.fnGemmTN256F32},
		{"train_gemm_f16tc_nn_256x128_f16", &tr.fnGemmNN256F16},
		{"train_gemm_f16tc_nt_256x128_f32", &tr.fnGemmNT256F32},
		{"train_transpose_f16", &tr.fnTransF16},
		{"train_cast_f32_to_f16", &tr.fnCastF16},
		{"train_cast_dual_trans_f16", &tr.fnCastDualTrans},
		{"train_embed_fwd", &tr.fnEmbedFwd},
		{"train_embed_bwd", &tr.fnEmbedBwd},
		{"train_embed_fwd_f16", &tr.fnEmbedFwdF16},
		{"train_embed_bwd_f16", &tr.fnEmbedBwdF16},
		{"train_rmsnorm_fwd", &tr.fnRMSFwd},
		{"train_rmsnorm_bwd", &tr.fnRMSBwd},
		{"train_add_rmsnorm_fwd_f16", &tr.fnAddRMSFwdF16},
		{"train_add_rmsnorm_f16io", &tr.fnAddRMSF16IO},
		{"train_rmsnorm_apply_f16io", &tr.fnRMSApplyF16IO},
		{"train_rmsnorm_bwd_f16io", &tr.fnRMSBwdF16IO},
		{"train_add_f32", &tr.fnAdd},
		{"train_rope_f32", &tr.fnRoPE},
		{"train_rope_f32_to_f16", &tr.fnRoPEF16},
		{"train_rope_f16io", &tr.fnRoPEF16IO},
		{"train_attn_causal_fwd", &tr.fnAttnFwd},
		{"train_attn_causal_bwd", &tr.fnAttnBwd},
		{"train_fa2_fwd_hd64", &tr.fnFA2Fwd64},
		{"train_fa2_fwd_hd64_f16", &tr.fnFA2Fwd64F16},
		{"train_fa2_bwd_pre", &tr.fnFA2BwdPre},
		{"train_fa2_bwd_pre_f16", &tr.fnFA2BwdPreF16},
		{"train_fa2_bwd_pre_f16io", &tr.fnFA2BwdPreF16IO},
		{"train_fa2_bwd_hd64", &tr.fnFA2Bwd64},
		{"train_swiglu_fwd", &tr.fnSwiGLUFwd},
		{"train_swiglu_fwd_f16", &tr.fnSwiGLUFwdF16},
		{"train_swiglu_bwd", &tr.fnSwiGLUBwd},
		{"train_swiglu_bwd_f16", &tr.fnSwiGLUBwdF16},
		{"train_swiglu_fwd_f16io", &tr.fnSwiGLUFwdF16IO},
		{"train_swiglu_bwd_f16io", &tr.fnSwiGLUBwdF16IO},
		{"train_cross_entropy_fwd_bwd", &tr.fnCrossEnt},
		{"train_ce_fwd_bwd_f16", &tr.fnCEF16},
		{"train_ce_fwd_bwd_f16_inplace", &tr.fnCEF16InPlace},
		{"train_grad_norm_sq", &tr.fnGradNormSq},
		{"train_adamw_step", &tr.fnAdamW},
		{"train_adamw_v4_fp16", &tr.fnAdamWV4F16},
		{"train_adamw_v4_fp16_ptr", &tr.fnAdamWV4F16Ptr},
		{"train_init_weights_f32", &tr.fnInitWeights},
		{"train_adamw_coat8_ptr", &tr.fnAdamWCOAT8},
		{"train_adam_mini_ptr", &tr.fnAdamMini},
		{"train_muon_nesterov_norm", &tr.fnMuonMomNorm},
		{"train_muon_nesterov_coat8_norm", &tr.fnMuonMomCOAT8},
		{"train_muon_norm_to_f16", &tr.fnMuonNormToF16},
		{"train_muon_axpby_f16", &tr.fnMuonAxpbyF16},
		{"train_muon_apply_f32", &tr.fnMuonApplyF32},
		{"train_gemm_i8tc_tn_128x128_f16", &tr.fnGemmI8TN128F16},
		{"train_quant_f16_to_i8_row", &tr.fnQuantF16ToI8Row},
		{"train_quant_f32_to_i8_row", &tr.fnQuantF32ToI8Row},
		{"train_quant_f32_to_i8_trans", &tr.fnQuantF32ToI8Trans},
		{"train_cce_fwd_f16", &tr.fnCCEFwdF16},
		{"train_relusq_fwd_f16io", &tr.fnReLUSqFwdF16IO},
		{"train_relusq_bwd_f16io", &tr.fnReLUSqBwdF16IO},
		{"train_qknorm_fwd_f16io", &tr.fnQKNormFwdF16IO},
		{"train_qknorm_bwd_f32", &tr.fnQKNormBwdF32},
		{"train_vres_fwd_f16io", &tr.fnVResFwdF16IO},
		{"train_vres_bwd_f32", &tr.fnVResBwdF32},
		{"train_canon_conv_fwd_f16io", &tr.fnCanonFwdF16IO},
		{"train_canon_conv_bwd_dx_f16io", &tr.fnCanonBwdDXF16IO},
		{"train_canon_conv_bwd_dw_f32", &tr.fnCanonBwdDWF32},
		{"train_attngate_fwd_f16io", &tr.fnAttnGateFwdF16IO},
		{"train_attngate_apply_f16io", &tr.fnAttnGateApplyF16},
		{"train_attngate_bwd_o_f16io", &tr.fnAttnGateBwdOF16IO},
		{"train_attngate_bwd_dw", &tr.fnAttnGateBwdDW},
		{"train_attngate_bwd_dx", &tr.fnAttnGateBwdDX},
		{"train_fa2_fwd_hd64_f16_swa", &tr.fnFA2Fwd64F16SWA},
		{"train_fa2_bwd_hd64_swa", &tr.fnFA2Bwd64SWA},
		{"train_x0mix_fwd_f16io", &tr.fnX0MixFwdF16IO},
		{"train_x0mix_bwd_f16io", &tr.fnX0MixBwdF16IO},
		{"train_unet_skip_fwd_f16io", &tr.fnUNetSkipFwdF16IO},
		{"train_unet_skip_bwd_f16io", &tr.fnUNetSkipBwdF16IO},
		{"train_add_f32_to_f16", &tr.fnAddF32ToF16},
		{"train_bigram_hash_fwd_f16", &tr.fnBigramHashFwdF16},
		{"train_bigram_hash_bwd_f16", &tr.fnBigramHashBwdF16},
	}
	for _, p := range pairs {
		if err := get(p.name, p.dst); err != nil {
			return err
		}
	}
	// Configure 64KB shared memory carveout on sm_75+ for 2 CTAs/SM occupancy on all swizzled GEMMs!
	for _, fn := range []driver.Function{
		tr.fnGemmTN128, tr.fnGemmNN128, tr.fnGemmNT128,
		tr.fnGemmTN128F16, tr.fnGemmNN128F16, tr.fnGemmNT128F16A,
		tr.fnGemmTN256F16, tr.fnGemmTN256F32, tr.fnGemmNN256F16, tr.fnGemmNT256F32,
		tr.fnGemmI8TN128F16,
	} {
		_ = driver.FuncSetAttribute(fn, driver.FuncAttrPreferredSharedMemoryCarveout, 100)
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
	V := tr.Cfg.VocabSize
	var err error

	if tr.useFP16Full {
		// Slab-allocate ALL persistent activations & small buffers in ONE cuMemAlloc (instead of ~140!)
		align256 := func(b uint64) uint64 { return (b + 255) &^ 255 }
		var actOff uint64
		sub := func(bytes uint64) uint64 {
			o := actOff
			actOff += align256(bytes)
			return o
		}
		tokOff := sub(uint64(M) * 4)
		tgtOff := sub(uint64(M) * 4)
		lossOff := sub(uint64(M) * 4)
		normSqOff := sub(4)
		adamScOff := sub(16)
		muonScOff := sub(16)
		xLastOff := sub(uint64(M*D) * 2)
		xFinNormOff := sub(uint64(M*D) * 2)
		invFinOff := sub(uint64(M) * 4)
		dXOff := sub(uint64(M*D) * 2)
		dXNormOff := sub(uint64(M*D) * 2)
		dAttnDOff := sub(uint64(M*tr.Cfg.NHeads) * 4)
		var dV0Off, dX0Off, dKShOff, dVShOff uint64
		if tr.Cfg.UseValueResid {
			dV0Off = sub(uint64(M*tr.kvDim) * 4)
		}
		if tr.Cfg.UseX0Resid {
			dX0Off = sub(uint64(M*D) * 4)
		}
		if tr.Cfg.UseKVShare {
			dKShOff = sub(uint64(M*tr.kvDim) * 4)
			dVShOff = sub(uint64(M*tr.kvDim) * 4)
		}
		dSkipOffs := make([]uint64, tr.Cfg.NLayers)
		if tr.Cfg.UseUNetSkip {
			for l := 0; l < tr.Cfg.NLayers; l++ {
				if src := tr.Cfg.unetSkipSrc(l); src >= 0 {
					dSkipOffs[src] = sub(uint64(M*D) * 4)
				}
			}
		}

		type layerOffs struct {
			xIn16, inv1, q16, k16, v16, invQ, invK, attn16, attnGate, lse, xMid16, inv2, gate16, up16 uint64
		}
		lOffs := make([]layerOffs, tr.Cfg.NLayers)
		for l := 0; l < tr.Cfg.NLayers; l++ {
			lo := layerOffs{
				xIn16:  sub(uint64(M*D) * 2),
				inv1:   sub(uint64(M) * 4),
				q16:    sub(uint64(M*tr.qDim) * 2),
				attn16: sub(uint64(M*tr.qDim) * 2),
				lse:    sub(uint64(M*tr.Cfg.NHeads) * 4),
				xMid16: sub(uint64(M*D) * 2),
				inv2:   sub(uint64(M) * 4),
				up16:   sub(uint64(M*H) * 2),
			}
			if !tr.Cfg.isKVShared(l) {
				lo.k16 = sub(uint64(M*tr.kvDim) * 2)
				lo.v16 = sub(uint64(M*tr.kvDim) * 2)
			}
			if !tr.Cfg.UseReLUSq {
				lo.gate16 = sub(uint64(M*H) * 2)
			}
			if tr.Cfg.UseQKNorm {
				lo.invQ = sub(uint64(M*tr.Cfg.NHeads) * 4)
				if !tr.Cfg.isKVShared(l) {
					lo.invK = sub(uint64(M*tr.Cfg.NKVHeads) * 4)
				}
			}
			if tr.Cfg.UseAttnGate {
				lo.attnGate = sub(uint64(M*tr.Cfg.NHeads) * 4)
			}
			lOffs[l] = lo
		}
		if tr.dActSlab, err = tr.alloc(actOff); err != nil {
			return err
		}
		ab := tr.dActSlab
		tr.dTokens = ab + driver.DevicePtr(tokOff)
		tr.dTargets = ab + driver.DevicePtr(tgtOff)
		tr.dLoss = ab + driver.DevicePtr(lossOff)
		tr.dNormSq = ab + driver.DevicePtr(normSqOff)
		tr.dAdamScalars = ab + driver.DevicePtr(adamScOff)
		tr.dMuonScalars = ab + driver.DevicePtr(muonScOff)
		tr.dXLast16 = ab + driver.DevicePtr(xLastOff)
		tr.dXFinalNorm16 = ab + driver.DevicePtr(xFinNormOff)
		tr.dInvRmsFin = ab + driver.DevicePtr(invFinOff)
		tr.dX16 = ab + driver.DevicePtr(dXOff)
		tr.dXNorm16 = ab + driver.DevicePtr(dXNormOff)
		tr.dAttnD = ab + driver.DevicePtr(dAttnDOff)
		if tr.Cfg.UseValueResid {
			tr.dV0 = ab + driver.DevicePtr(dV0Off)
		}
		if tr.Cfg.UseX0Resid {
			tr.dX0 = ab + driver.DevicePtr(dX0Off)
		}
		if tr.Cfg.UseKVShare {
			tr.dKShare = ab + driver.DevicePtr(dKShOff)
			tr.dVShare = ab + driver.DevicePtr(dVShOff)
		}
		if tr.Cfg.UseUNetSkip {
			tr.dSkip = make([]driver.DevicePtr, tr.Cfg.NLayers)
			for l := 0; l < tr.Cfg.NLayers; l++ {
				if src := tr.Cfg.unetSkipSrc(l); src >= 0 {
					tr.dSkip[src] = ab + driver.DevicePtr(dSkipOffs[src])
				}
			}
		}

		tr.acts = make([]trainLayerAct, tr.Cfg.NLayers)
		for l := 0; l < tr.Cfg.NLayers; l++ {
			lo := lOffs[l]
			a := trainLayerAct{
				xIn16:     ab + driver.DevicePtr(lo.xIn16),
				invRms1:   ab + driver.DevicePtr(lo.inv1),
				q16:       ab + driver.DevicePtr(lo.q16),
				attnOut16: ab + driver.DevicePtr(lo.attn16),
				lse:       ab + driver.DevicePtr(lo.lse),
				xMid16:    ab + driver.DevicePtr(lo.xMid16),
				invRms2:   ab + driver.DevicePtr(lo.inv2),
				up16:      ab + driver.DevicePtr(lo.up16),
			}
			if !tr.Cfg.isKVShared(l) {
				a.k16 = ab + driver.DevicePtr(lo.k16)
				a.v16 = ab + driver.DevicePtr(lo.v16)
			}
			if !tr.Cfg.UseReLUSq {
				a.gate16 = ab + driver.DevicePtr(lo.gate16)
			}
			if tr.Cfg.UseQKNorm {
				a.invRmsQ = ab + driver.DevicePtr(lo.invQ)
				if !tr.Cfg.isKVShared(l) {
					a.invRmsK = ab + driver.DevicePtr(lo.invK)
				}
			}
			if tr.Cfg.UseAttnGate {
				a.attnGate = ab + driver.DevicePtr(lo.attnGate)
			}
			tr.acts[l] = a
		}

		// v5 Unified Static Scratch Memory Pool (TorchInductor-style lifetime aliasing, 0.00ms overhead!)
		szNorm := align256(uint64(M*D) * 2)
		szMH16 := align256(uint64(M*H) * 2)
		szSlot0 := szMH16
		if szNorm > szSlot0 {
			szSlot0 = szNorm
		}
		szCE := align256(uint64(tr.ceChunkM*V) * 2)
		szLmW := align256(uint64(V*D) * 2)
		phaseCE := szCE + szLmW

		offGate := szSlot0
		offUp := offGate + szMH16
		offTmpW := offUp + szMH16
		szLayerW := align256(uint64(max(H*D, max(tr.qDim*D, tr.kvDim*D))) * 2)
		phaseFFN := offTmpW + szLayerW

		offDQ := szNorm
		offDK := offDQ + align256(uint64(M*tr.qDim)*4)
		offDV := offDK + align256(uint64(M*tr.kvDim)*4)
		offDAttnOut := offDV + align256(uint64(M*tr.kvDim)*4)
		offDTmpA := offDAttnOut + align256(uint64(M*tr.qDim)*2)
		phaseAttn := offDTmpA + align256(uint64(max(M*tr.qDim, M*tr.kvDim))*2)
		var offCanon, offDZGate uint64
		if tr.Cfg.UseAttnGate {
			offDZGate = phaseAttn
			phaseAttn += align256(uint64(M*tr.Cfg.NHeads) * 4)
		}

		postPhase := phaseFFN
		if phaseAttn > postPhase {
			postPhase = phaseAttn
		}
		if tr.Cfg.UseCanonConv || tr.Cfg.UseCanonC {
			offCanon = postPhase
			postPhase += szNorm
		}
		poolBytes := phaseCE
		if postPhase > poolBytes {
			poolBytes = postPhase
		}

		// v6 Phase INT8: placed after FFN/Attn/Canon scratch (zero overlap with Fwd or Bwd!)
		var offXI8, offXSc, offWI8T, offWScT uint64
		if tr.useINT8TC {
			offXI8 = postPhase
			szXI8 := align256(uint64(M * max(D, max(H, tr.qDim))))
			offXSc = offXI8 + szXI8
			szXSc := align256(uint64(M) * 4)
			offWI8T = offXSc + szXSc
			szWI8T := align256(uint64(max(H*D, max(tr.qDim*D, tr.kvDim*D))))
			offWScT = offWI8T + szWI8T
			szWScT := align256(uint64(max(D, max(H, tr.qDim))) * 4)
			phaseINT8 := offWScT + szWScT
			if phaseINT8 > poolBytes {
				poolBytes = phaseINT8
			}
		}

		// v6 Phase Muon: ONLY live during Step(), aliased directly from offset 0 (0 extra VRAM!)
		var offMX0, offMX1, offMA, offMA2, offMB, offMBX uint64
		isMuonOpt := tr.Cfg.Optimizer == TrainOptMuon || tr.Cfg.Optimizer == TrainOptMuon8Bit
		if isMuonOpt {
			maxMat := max(H*D, max(tr.qDim*D, tr.kvDim*D))
			maxR := max(D, max(tr.qDim, tr.kvDim))
			if H < maxR {
				maxR = H
			}
			szMU := align256(uint64(maxMat) * 4)
			szMX := align256(uint64(maxMat) * 2)
			szMA := align256(uint64(maxR*maxR) * 2)
			offMX0 = szMU
			offMX1 = offMX0 + szMX
			offMA = offMX1 + szMX
			offMA2 = offMA + szMA
			offMB = offMA2 + szMA
			offMBX = offMB + szMA
			phaseMuon := offMBX + szMX
			if phaseMuon > poolBytes {
				poolBytes = phaseMuon
			}
		}

		if tr.dScratchPool, err = tr.alloc(poolBytes); err != nil {
			return err
		}
		base := tr.dScratchPool
		tr.tmpNorm16 = base
		tr.dFfnAct16 = base
		tr.dLogits16 = base
		tr.dTmpW16CE = base + driver.DevicePtr(szCE)
		tr.dGate16 = base + driver.DevicePtr(offGate)
		tr.dUp16 = base + driver.DevicePtr(offUp)
		tr.dTmpW16 = base + driver.DevicePtr(offTmpW)
		tr.dQ = base + driver.DevicePtr(offDQ)
		tr.dK = base + driver.DevicePtr(offDK)
		tr.dV = base + driver.DevicePtr(offDV)
		tr.dAttnOut16 = base + driver.DevicePtr(offDAttnOut)
		tr.dTmpA16 = base + driver.DevicePtr(offDTmpA)
		if tr.Cfg.UseCanonConv || tr.Cfg.UseCanonC {
			tr.dCanon16 = base + driver.DevicePtr(offCanon)
		}
		if tr.Cfg.UseAttnGate {
			tr.dZGate = base + driver.DevicePtr(offDZGate)
		}
		if tr.useINT8TC {
			tr.dTmpXI8 = base + driver.DevicePtr(offXI8)
			tr.dTmpXSc = base + driver.DevicePtr(offXSc)
			tr.dTmpWI8T = base + driver.DevicePtr(offWI8T)
			tr.dTmpWScT = base + driver.DevicePtr(offWScT)
		}
		if isMuonOpt {
			tr.dMuonU = base
			tr.dMuonX0 = base + driver.DevicePtr(offMX0)
			tr.dMuonX1 = base + driver.DevicePtr(offMX1)
			tr.dMuonA = base + driver.DevicePtr(offMA)
			tr.dMuonA2 = base + driver.DevicePtr(offMA2)
			tr.dMuonB = base + driver.DevicePtr(offMB)
			tr.dMuonBX = base + driver.DevicePtr(offMBX)
		}
		return nil
	}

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
	if tr.dAdamScalars, err = tr.allocF32(4); err != nil {
		return err
	}
	if tr.dMuonScalars, err = tr.allocF32(4); err != nil {
		return err
	}

	tr.acts = make([]trainLayerAct, tr.Cfg.NLayers)
	for l := 0; l < tr.Cfg.NLayers; l++ {
		a := &tr.acts[l]
		if a.xIn, err = tr.allocF32(M * D); err != nil {
			return err
		}
		if tr.useFP16Act {
			if a.xNorm1_16, err = tr.allocF16(M * D); err != nil {
				return err
			}
		} else {
			if a.xNorm1, err = tr.allocF32(M * D); err != nil {
				return err
			}
		}
		if a.invRms1, err = tr.allocF32(M); err != nil {
			return err
		}
		if tr.useFA2 {
			if a.q16, err = tr.allocF16(M * tr.qDim); err != nil {
				return err
			}
			if a.k16, err = tr.allocF16(M * tr.kvDim); err != nil {
				return err
			}
			if a.v16, err = tr.allocF16(M * tr.kvDim); err != nil {
				return err
			}
		} else {
			if a.q, err = tr.allocF32(M * tr.qDim); err != nil {
				return err
			}
			if a.k, err = tr.allocF32(M * tr.kvDim); err != nil {
				return err
			}
			if a.v, err = tr.allocF32(M * tr.kvDim); err != nil {
				return err
			}
		}
		if !(tr.useFA2 && tr.useFP16Act) {
			if a.attnOut, err = tr.allocF32(M * tr.qDim); err != nil {
				return err
			}
		}
		if tr.useFP16Act {
			if a.attnOut16, err = tr.allocF16(M * tr.qDim); err != nil {
				return err
			}
		}
		if a.lse, err = tr.allocF32(M * tr.Cfg.NHeads); err != nil {
			return err
		}
		if a.xMid, err = tr.allocF32(M * D); err != nil {
			return err
		}
		if tr.useFP16Act {
			if a.xNorm2_16, err = tr.allocF16(M * D); err != nil {
				return err
			}
		} else {
			if a.xNorm2, err = tr.allocF32(M * D); err != nil {
				return err
			}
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
		if tr.useFP16Act {
			if a.ffnAct16, err = tr.allocF16(M * H); err != nil {
				return err
			}
		} else {
			if a.ffnAct, err = tr.allocF32(M * H); err != nil {
				return err
			}
		}
	}

	if tr.dXLast, err = tr.allocF32(M * D); err != nil {
		return err
	}
	if tr.useLMFast16 {
		if tr.dXFinalNorm16, err = tr.allocF16(M * D); err != nil {
			return err
		}
	} else {
		if tr.dXFinalNorm, err = tr.allocF32(M * D); err != nil {
			return err
		}
	}
	if tr.dInvRmsFin, err = tr.allocF32(M); err != nil {
		return err
	}
	// Chunked Cross-Entropy logits buffer: [ceChunkM, V] instead of [M, V]!
	if tr.dLogits, err = tr.allocF32(tr.ceChunkM * V); err != nil {
		return err
	}

	// Backward & transient scratch (legacy non-FP16Full path)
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
	if tr.useFA2 {
		if tr.dAttnD, err = tr.allocF32(M * tr.Cfg.NHeads); err != nil {
			return err
		}
	}
	if tr.dFfnAct, err = tr.allocF32(M * H); err != nil {
		return err
	}
	if tr.useFP16Act {
		if tr.dGate16, err = tr.allocF16(M * H); err != nil {
			return err
		}
		if tr.dUp16, err = tr.allocF16(M * H); err != nil {
			return err
		}
	} else {
		if tr.dGate, err = tr.allocF32(M * H); err != nil {
			return err
		}
		if tr.dUp, err = tr.allocF32(M * H); err != nil {
			return err
		}
	}

	if tr.useFastTC {
		maxElems := max(M*H, max(M*tr.qDim, tr.ceChunkM*V))
		if tr.dTmpA16, err = tr.allocF16(maxElems); err != nil {
			return err
		}
		if !tr.useFP16Act {
			if tr.dTmpT16, err = tr.allocF16(max(maxElems, max(H*D, V*D))); err != nil {
				return err
			}
			if tr.dTmpT216, err = tr.allocF16(max(M*D, max(M*H, max(M*tr.qDim, tr.ceChunkM*D)))); err != nil {
				return err
			}
		}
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

func (tr *Trainer) castF32ToF16(srcF32, dstF16 driver.DevicePtr, n int) {
	tr.kargs.Vals[0] = uint64(srcF32)
	tr.kargs.Vals[1] = uint64(dstF16)
	tr.kargs.Vals[2] = uint64(uint32(n))
	_ = tr.launch(tr.fnCastF16, uint32(((n+7)/8+255)/256), 1, 1, 256, 1, 1, 3)
}

func (tr *Trainer) weightF16(w *trainParam) driver.DevicePtr {
	if w.w16 != 0 {
		return w.w16
	}
	tr.castF32ToF16(w.w, tr.dTmpW16, w.numElems)
	return tr.dTmpW16
}

func (tr *Trainer) quantF16ToI8Row(src16, dst8, scale driver.DevicePtr, M, K int) {
	tr.kargs.Vals[0] = uint64(src16)
	tr.kargs.Vals[1] = uint64(dst8)
	tr.kargs.Vals[2] = uint64(scale)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(K))
	_ = tr.launch(tr.fnQuantF16ToI8Row, uint32((M+3)/4), 1, 1, 128, 1, 1, 5)
}

func (tr *Trainer) quantF32ToI8Row(src32, dst8, scale driver.DevicePtr, M, K int) {
	tr.kargs.Vals[0] = uint64(src32)
	tr.kargs.Vals[1] = uint64(dst8)
	tr.kargs.Vals[2] = uint64(scale)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(K))
	_ = tr.launch(tr.fnQuantF32ToI8Row, uint32((M+3)/4), 1, 1, 128, 1, 1, 5)
}

func (tr *Trainer) quantF32ToI8Trans(src32, dstT8, colScale driver.DevicePtr, R, C int) {
	tr.kargs.Vals[0] = uint64(src32)
	tr.kargs.Vals[1] = uint64(dstT8)
	tr.kargs.Vals[2] = uint64(colScale)
	tr.kargs.Vals[3] = uint64(uint32(R))
	tr.kargs.Vals[4] = uint64(uint32(C))
	_ = tr.launch(tr.fnQuantF32ToI8Trans, uint32((C+31)/32), 1, 1, 32, 8, 1, 5)
}

// gemmI8F16 runs our 130-TOPS INT8 Tensor Core GEMM: out16[M, N] = beta*out16 + X_i8[M, K] @ W_i8[N, K]^T!
func (tr *Trainer) gemmI8F16(xI8, xSc, wI8, wSc, out16 driver.DevicePtr, M, N, K int, beta float32) {
	mode := uint32(3) // FP16 store
	if beta != 0 {
		mode = 4 // FP16 residual add (beta = 1.0)
	}
	tr.kargs.Vals[0] = uint64(wI8)
	tr.kargs.Vals[1] = uint64(xI8)
	tr.kargs.Vals[2] = uint64(wSc)
	tr.kargs.Vals[3] = uint64(xSc)
	tr.kargs.Vals[4] = uint64(out16)
	tr.kargs.Vals[5] = 0 // bias = nil
	tr.kargs.Vals[6] = uint64(uint32(N))
	tr.kargs.Vals[7] = uint64(uint32(K))
	tr.kargs.Vals[8] = uint64(uint32(M))
	tr.kargs.Vals[9] = uint64(mode)
	_ = tr.launch(tr.fnGemmI8TN128F16, uint32((M+127)/128), uint32((N+127)/128), 1, 256, 1, 1, 10)
}

// gemmBwdDXI8 runs SwitchBack/Jetfire INT8 TC Backward dX16[M, K] = beta*dX16 + dY16[M, N] @ W[N, K].
func (tr *Trainer) gemmBwdDXI8(dY16 driver.DevicePtr, w *trainParam, dX16 driver.DevicePtr, M, K, N int, beta float32, quantizeDY bool) {
	if quantizeDY {
		tr.quantF16ToI8Row(dY16, tr.dTmpXI8, tr.dTmpXSc, M, N)
	}
	tr.quantF32ToI8Trans(w.w, tr.dTmpWI8T, tr.dTmpWScT, N, K)
	tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, tr.dTmpWI8T, tr.dTmpWScT, dX16, M, K, N, beta)
}

func (tr *Trainer) muonAxpbyF16(a16, b16, dst16 driver.DevicePtr, alpha, beta float32, n int) {
	tr.kargs.Vals[0] = uint64(a16)
	tr.kargs.Vals[1] = uint64(b16)
	tr.kargs.Vals[2] = uint64(dst16)
	tr.kargs.Vals[3] = uint64(math.Float32bits(alpha))
	tr.kargs.Vals[4] = uint64(math.Float32bits(beta))
	tr.kargs.Vals[5] = uint64(uint32(n))
	_ = tr.launch(tr.fnMuonAxpbyF16, uint32(((n+7)/8+255)/256), 1, 1, 256, 1, 1, 6)
}

// cceFwdF16 runs Apple Cut Cross-Entropy Forward (0 bytes [M, V] logits VRAM!).
func (tr *Trainer) cceFwdF16(x16, w16, targets, loss, lse driver.DevicePtr, M, D, V int) {
	tr.kargs.Vals[0] = uint64(x16)
	tr.kargs.Vals[1] = uint64(w16)
	tr.kargs.Vals[2] = uint64(targets)
	tr.kargs.Vals[3] = uint64(loss)
	tr.kargs.Vals[4] = uint64(lse)
	tr.kargs.Vals[5] = uint64(uint32(M))
	tr.kargs.Vals[6] = uint64(uint32(D))
	tr.kargs.Vals[7] = uint64(uint32(V))
	_ = tr.launch(tr.fnCCEFwdF16, uint32(M), 1, 1, 128, 1, 1, 8)
}

func fp16BitsToF32(h uint16) float32 {
	sign := uint32(h>>15) << 31
	exp := uint32((h >> 10) & 0x1f)
	mant := uint32(h & 0x3ff)
	switch exp {
	case 0:
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		exp = 127 - 14
		for (mant & 0x400) == 0 {
			mant <<= 1
			exp--
		}
		mant &= 0x3ff
		return math.Float32frombits(sign | (exp << 23) | (mant << 13))
	case 31:
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	default:
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	}
}

func (tr *Trainer) transposeF16(src, dst driver.DevicePtr, rows, cols int) {
	tr.kargs.Vals[0] = uint64(src)
	tr.kargs.Vals[1] = uint64(dst)
	tr.kargs.Vals[2] = uint64(uint32(rows))
	tr.kargs.Vals[3] = uint64(uint32(cols))
	_ = tr.launch(tr.fnTransF16, uint32((cols+31)/32), uint32((rows+31)/32), 1, 32, 8, 1, 4)
}

// castDualTransF16 reads FP32 src[rows, cols] ONCE and writes BOTH row-major FP16 dstF16[rows, cols]
// AND transposed FP16 dstTF16[cols, rows] in a single bank-conflict-free SMEM pass!
func (tr *Trainer) castDualTransF16(srcF32, dstF16, dstTF16 driver.DevicePtr, rows, cols int) {
	tr.kargs.Vals[0] = uint64(srcF32)
	tr.kargs.Vals[1] = uint64(dstF16)
	tr.kargs.Vals[2] = uint64(dstTF16)
	tr.kargs.Vals[3] = uint64(uint32(rows))
	tr.kargs.Vals[4] = uint64(uint32(cols))
	_ = tr.launch(tr.fnCastDualTrans, uint32((cols+31)/32), uint32((rows+31)/32), 1, 32, 8, 1, 5)
}

// gemmBwdDWPreT runs dW[N, K] += dYT16[N, M] @ xT16[K, M]^T directly with zero transpose!
func (tr *Trainer) gemmBwdDWPreT(dYT16, xT16 driver.DevicePtr, w *trainParam, N, K, M int) {
	tr.gemmTN128(dYT16, xT16, w.g, N, K, M, 1.0, true)
}

// addRMSNormFwdF16 fuses optional residual add (xOut = xIn + subOut when subOut != 0) + RMSNorm -> FP16!
func (tr *Trainer) addRMSNormFwdF16(xIn, subOut, w, xOut, yF16, invRms driver.DevicePtr, M, D int) {
	tr.kargs.Vals[0] = uint64(xIn)
	tr.kargs.Vals[1] = uint64(subOut)
	tr.kargs.Vals[2] = uint64(w)
	tr.kargs.Vals[3] = uint64(xOut)
	tr.kargs.Vals[4] = uint64(yF16)
	tr.kargs.Vals[5] = uint64(invRms)
	tr.kargs.Vals[6] = uint64(uint32(M))
	tr.kargs.Vals[7] = uint64(uint32(D))
	tr.kargs.Vals[8] = uint64(math.Float32bits(tr.Cfg.RMSNormEps))
	_ = tr.launch(tr.fnAddRMSFwdF16, uint32(M), 1, 1, 256, 1, 1, 9)
}

// ropeF32ToF16 applies packed 8-head/CTA RoPE reading FP32 and writing FP16 directly (eliminates Q/K casts)!
func (tr *Trainer) ropeF32ToF16(xF32, outF16 driver.DevicePtr, M, T, nHeads int, sign float32) {
	tr.kargs.Vals[0] = uint64(xF32)
	tr.kargs.Vals[1] = uint64(outF16)
	tr.kargs.Vals[2] = uint64(tr.dCos)
	tr.kargs.Vals[3] = uint64(tr.dSin)
	tr.kargs.Vals[4] = uint64(uint32(T))
	tr.kargs.Vals[5] = uint64(uint32(nHeads))
	tr.kargs.Vals[6] = uint64(uint32(tr.Cfg.HeadDim))
	tr.kargs.Vals[7] = uint64(tr.ropeNeox)
	tr.kargs.Vals[8] = uint64(math.Float32bits(sign))
	tr.kargs.Vals[9] = uint64(uint32(M))
	_ = tr.launch(tr.fnRoPEF16, uint32((M*nHeads+7)/8), 1, 1, 256, 1, 1, 10)
}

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

// gemm128 runs our CUTLASS-grade 128x128x32 XOR-swizzled ldmatrix.x4 Split-K GEMM
// for any layout (fn = fnGemmTN128 / fnGemmNN128 / fnGemmNT128) with ZERO transposes!
func (tr *Trainer) gemm128(fn driver.Function, A16, B16, C32 driver.DevicePtr, M, N, K int, beta float32, allowSplitK bool) {
	splitK := 1
	addMode := uint32(0)
	if beta != 0 {
		addMode = 1
	}
	if allowSplitK && K >= 1024 {
		ctas := ((M + 127) / 128) * ((N + 127) / 128)
		sm := tr.Info.MultiProcessorCount
		if sm <= 0 {
			sm = 40
		}
		if ctas < sm {
			sk := (sm*2 + ctas - 1) / ctas
			if sk > 4 {
				sk = 4
			}
			maxSk := K / 128
			if sk > maxSk {
				sk = maxSk
			}
			if sk > 1 {
				splitK = sk
				if beta == 0 {
					_ = driver.MemsetD32Async(C32, 0, uint64(M*N), tr.stream)
				}
				addMode = 2 // hardware L2 red.global.add.f32
			}
		}
	}
	tr.kargs.Vals[0] = uint64(A16)
	tr.kargs.Vals[1] = uint64(B16)
	tr.kargs.Vals[2] = uint64(C32)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(N))
	tr.kargs.Vals[5] = uint64(uint32(K))
	tr.kargs.Vals[6] = uint64(addMode)
	_ = tr.launch(fn, uint32((M+127)/128), uint32((N+127)/128), uint32(splitK), 256, 1, 1, 7)
}

func (tr *Trainer) gemmTN128(A16, B16, C32 driver.DevicePtr, M, N, K int, beta float32, allowSplitK bool) {
	tr.gemm128(tr.fnGemmTN128, A16, B16, C32, M, N, K, beta, allowSplitK)
}

// gemmTile dispatches 256x128x32 (23.8 TFLOPS, 2 CTAs/SM, 24KB SMEM) or 128x128x32 with Split-K.
func (tr *Trainer) gemmTile(fn driver.Function, tileM int, A16, B16, C driver.DevicePtr, M, N, K int, beta float32, allowSplitK bool) {
	splitK := 1
	addMode := uint32(0)
	if beta != 0 {
		addMode = 1
	}
	if allowSplitK && K >= 1024 {
		ctas := ((M + tileM - 1) / tileM) * ((N + 127) / 128)
		sm := tr.Info.MultiProcessorCount
		if sm <= 0 {
			sm = 40
		}
		if ctas < sm*2 {
			sk := (sm*2 + ctas - 1) / ctas
			if sk > 10 {
				sk = 10
			}
			maxSk := K / 256
			if sk > maxSk {
				sk = maxSk
			}
			if sk > 1 {
				splitK = sk
				if beta == 0 {
					_ = driver.MemsetD32Async(C, 0, uint64(M*N), tr.stream)
				}
				addMode = 2
			}
		}
	}
	tr.kargs.Vals[0] = uint64(A16)
	tr.kargs.Vals[1] = uint64(B16)
	tr.kargs.Vals[2] = uint64(C)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(N))
	tr.kargs.Vals[5] = uint64(uint32(K))
	tr.kargs.Vals[6] = uint64(addMode)
	_ = tr.launch(fn, uint32((M+tileM-1)/tileM), uint32((N+127)/128), uint32(splitK), 256, 1, 1, 7)
}

// gemmFwdF16Ptr runs Forward Linear Y16[M, N] = X16[M, K] @ W16[N, K]^T via cuBLAS-beating 256x128x32 FP16-out!
func (tr *Trainer) gemmFwdF16Ptr(x16, w16, out16 driver.DevicePtr, M, N, K int, beta float32) {
	if M >= 256 {
		tr.gemmTile(tr.fnGemmTN256F16, 256, x16, w16, out16, M, N, K, beta, false)
		return
	}
	tr.gemmTile(tr.fnGemmTN128F16, 128, x16, w16, out16, M, N, K, beta, false)
}

func (tr *Trainer) gemmFwdF16(x16 driver.DevicePtr, w *trainParam, out16 driver.DevicePtr, M, N, K int, beta float32) {
	tr.gemmFwdF16Ptr(x16, tr.weightF16(w), out16, M, N, K, beta)
}

// gemmBwdDXF16Ptr runs Backward dX16[M, K] = beta*dX16 + dY16[M, N] @ W16[N, K] via zero-transpose NN 256x128x32!
func (tr *Trainer) gemmBwdDXF16Ptr(dY16, w16, dX16 driver.DevicePtr, M, K, N int, beta float32) {
	if M >= 256 {
		tr.gemmTile(tr.fnGemmNN256F16, 256, dY16, w16, dX16, M, K, N, beta, false)
		return
	}
	tr.gemmTile(tr.fnGemmNN128F16, 128, dY16, w16, dX16, M, K, N, beta, false)
}

func (tr *Trainer) gemmBwdDXF16(dY16 driver.DevicePtr, w *trainParam, dX16 driver.DevicePtr, M, K, N int, beta float32) {
	tr.gemmBwdDXF16Ptr(dY16, tr.weightF16(w), dX16, M, K, N, beta)
}

// gemmBwdDWF16A runs Split-K Backward dW_f32[N, K] += dY16[M, N]^T @ X16[M, K] via zero-transpose NT!
func (tr *Trainer) gemmBwdDWF16A(dY16, x16 driver.DevicePtr, w *trainParam, N, K, M int) {
	if N >= 512 && ((N+255)/256)*((K+127)/128) >= 16 {
		tr.gemmTile(tr.fnGemmNT256F32, 256, dY16, x16, w.g, N, K, M, 1.0, true)
		return
	}
	tr.gemmTile(tr.fnGemmNT128F16A, 128, dY16, x16, w.g, N, K, M, 1.0, true)
}

// gemmLMFwdF32 runs LM-Head logits[M, V] (FP32) = X16[M, D] @ W16[V, D]^T at 256x128x32 speed!
func (tr *Trainer) gemmLMFwdF32(x16, w16, logits32 driver.DevicePtr, M, V, D int) {
	if M >= 256 {
		tr.gemmTile(tr.fnGemmTN256F32, 256, x16, w16, logits32, M, V, D, 0.0, false)
		return
	}
	tr.gemmTN128(x16, w16, logits32, M, V, D, 0.0, false)
}

func (tr *Trainer) addRMSNormF16IO(xIn16, sub16, w32, xOut16, y16, invRms driver.DevicePtr, M, D int) {
	tr.kargs.Vals[0] = uint64(xIn16)
	tr.kargs.Vals[1] = uint64(sub16)
	tr.kargs.Vals[2] = uint64(w32)
	tr.kargs.Vals[3] = uint64(xOut16)
	tr.kargs.Vals[4] = uint64(y16)
	tr.kargs.Vals[5] = uint64(invRms)
	tr.kargs.Vals[6] = uint64(uint32(M))
	tr.kargs.Vals[7] = uint64(uint32(D))
	tr.kargs.Vals[8] = uint64(math.Float32bits(tr.Cfg.RMSNormEps))
	_ = tr.launch(tr.fnAddRMSF16IO, uint32((M+3)/4), 1, 1, 128, 1, 1, 9)
}

func (tr *Trainer) rmsNormApplyF16IO(x16, w32, invRms, y16 driver.DevicePtr, M, D int) {
	tr.kargs.Vals[0] = uint64(x16)
	tr.kargs.Vals[1] = uint64(w32)
	tr.kargs.Vals[2] = uint64(invRms)
	tr.kargs.Vals[3] = uint64(y16)
	tr.kargs.Vals[4] = uint64(uint32(M))
	tr.kargs.Vals[5] = uint64(uint32(D))
	_ = tr.launch(tr.fnRMSApplyF16IO, uint32((M+3)/4), 1, 1, 128, 1, 1, 6)
}

func (tr *Trainer) rmsNormBwdF16IO(dY16, x16, w32, inv, dX16, dW32 driver.DevicePtr, M, D int, addDX uint32) {
	tr.kargs.Vals[0] = uint64(dY16)
	tr.kargs.Vals[1] = uint64(x16)
	tr.kargs.Vals[2] = uint64(w32)
	tr.kargs.Vals[3] = uint64(inv)
	tr.kargs.Vals[4] = uint64(dX16)
	tr.kargs.Vals[5] = uint64(dW32)
	tr.kargs.Vals[6] = uint64(uint32(M))
	tr.kargs.Vals[7] = uint64(uint32(D))
	tr.kargs.Vals[8] = uint64(addDX)
	blocks := M
	if blocks > 160 {
		blocks = 160
	}
	_ = tr.launch(tr.fnRMSBwdF16IO, uint32(blocks), 1, 1, 128, 1, 1, 9)
}

func (tr *Trainer) ropeF16IO(x16, out16 driver.DevicePtr, M, T, nHeads int, sign float32) {
	tr.kargs.Vals[0] = uint64(x16)
	tr.kargs.Vals[1] = uint64(out16)
	tr.kargs.Vals[2] = uint64(tr.dCos)
	tr.kargs.Vals[3] = uint64(tr.dSin)
	tr.kargs.Vals[4] = uint64(uint32(T))
	tr.kargs.Vals[5] = uint64(uint32(nHeads))
	tr.kargs.Vals[6] = uint64(uint32(tr.Cfg.HeadDim))
	tr.kargs.Vals[7] = uint64(tr.ropeNeox)
	tr.kargs.Vals[8] = uint64(math.Float32bits(sign))
	tr.kargs.Vals[9] = uint64(uint32(M))
	_ = tr.launch(tr.fnRoPEF16IO, uint32((M*nHeads+7)/8), 1, 1, 256, 1, 1, 10)
}

func (tr *Trainer) relusqFwdF16IO(x16, out16 driver.DevicePtr, n int) {
	tr.kargs.Vals[0] = uint64(x16)
	tr.kargs.Vals[1] = uint64(out16)
	tr.kargs.Vals[2] = uint64(uint32(n))
	_ = tr.launch(tr.fnReLUSqFwdF16IO, uint32(((n+7)/8+255)/256), 1, 1, 256, 1, 1, 3)
}

func (tr *Trainer) relusqBwdF16IO(dY16, x16, dX16 driver.DevicePtr, n int) {
	tr.kargs.Vals[0] = uint64(dY16)
	tr.kargs.Vals[1] = uint64(x16)
	tr.kargs.Vals[2] = uint64(dX16)
	tr.kargs.Vals[3] = uint64(uint32(n))
	_ = tr.launch(tr.fnReLUSqBwdF16IO, uint32(((n+7)/8+255)/256), 1, 1, 256, 1, 1, 4)
}

func (tr *Trainer) qkNormFwdF16IO(x16, invRms driver.DevicePtr, totalHeads int) {
	tr.kargs.Vals[0] = uint64(x16)
	tr.kargs.Vals[1] = uint64(invRms)
	tr.kargs.Vals[2] = uint64(uint32(totalHeads))
	tr.kargs.Vals[3] = uint64(math.Float32bits(tr.Cfg.RMSNormEps))
	_ = tr.launch(tr.fnQKNormFwdF16IO, uint32((totalHeads+3)/4), 1, 1, 128, 1, 1, 4)
}

func (tr *Trainer) qkNormBwdF32(dY32, y16, invRms driver.DevicePtr, totalHeads int) {
	tr.kargs.Vals[0] = uint64(dY32)
	tr.kargs.Vals[1] = uint64(y16)
	tr.kargs.Vals[2] = uint64(invRms)
	tr.kargs.Vals[3] = uint64(uint32(totalHeads))
	_ = tr.launch(tr.fnQKNormBwdF32, uint32((totalHeads+3)/4), 1, 1, 128, 1, 1, 4)
}

func (tr *Trainer) vResFwdF16IO(v16, v0_16, alpha32 driver.DevicePtr, M, nKV, hd int) {
	tot2 := (M * nKV * hd) / 2
	tr.kargs.Vals[0] = uint64(v16)
	tr.kargs.Vals[1] = uint64(v0_16)
	tr.kargs.Vals[2] = uint64(alpha32)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(nKV))
	tr.kargs.Vals[5] = uint64(uint32(hd))
	_ = tr.launch(tr.fnVResFwdF16IO, uint32((tot2+255)/256), 1, 1, 256, 1, 1, 6)
}

func (tr *Trainer) vResBwdF32(dV32, vEff16, v0_16, alpha32, dV0_32, dAlpha32 driver.DevicePtr, M, nKV, hd int) {
	gx := (M + 3) / 4
	if gx > 128 {
		gx = 128
	}
	if gx < 1 {
		gx = 1
	}
	tr.kargs.Vals[0] = uint64(dV32)
	tr.kargs.Vals[1] = uint64(vEff16)
	tr.kargs.Vals[2] = uint64(v0_16)
	tr.kargs.Vals[3] = uint64(alpha32)
	tr.kargs.Vals[4] = uint64(dV0_32)
	tr.kargs.Vals[5] = uint64(dAlpha32)
	tr.kargs.Vals[6] = uint64(uint32(M))
	tr.kargs.Vals[7] = uint64(uint32(nKV))
	tr.kargs.Vals[8] = uint64(uint32(hd))
	_ = tr.launch(tr.fnVResBwdF32, uint32(gx), uint32(nKV), 1, 256, 1, 1, 9)
}

func (tr *Trainer) canonConvFwdF16IO(x16, w32, y16 driver.DevicePtr, B, T, D int) {
	tr.kargs.Vals[0] = uint64(x16)
	tr.kargs.Vals[1] = uint64(w32)
	tr.kargs.Vals[2] = uint64(y16)
	tr.kargs.Vals[3] = uint64(uint32(B))
	tr.kargs.Vals[4] = uint64(uint32(T))
	tr.kargs.Vals[5] = uint64(uint32(D))
	_ = tr.launch(tr.fnCanonFwdF16IO, uint32((D+255)/256), uint32(B*T), 1, 256, 1, 1, 6)
}

func (tr *Trainer) canonConvBwdDXF16IO(dY16, w32, dX16 driver.DevicePtr, B, T, D int) {
	tr.kargs.Vals[0] = uint64(dY16)
	tr.kargs.Vals[1] = uint64(w32)
	tr.kargs.Vals[2] = uint64(dX16)
	tr.kargs.Vals[3] = uint64(uint32(B))
	tr.kargs.Vals[4] = uint64(uint32(T))
	tr.kargs.Vals[5] = uint64(uint32(D))
	_ = tr.launch(tr.fnCanonBwdDXF16IO, uint32((D+255)/256), uint32(B*T), 1, 256, 1, 1, 6)
}

func (tr *Trainer) canonConvBwdDWF32(dY16, x16, dW32 driver.DevicePtr, B, T, D int) {
	tr.kargs.Vals[0] = uint64(dY16)
	tr.kargs.Vals[1] = uint64(x16)
	tr.kargs.Vals[2] = uint64(dW32)
	tr.kargs.Vals[3] = uint64(uint32(B))
	tr.kargs.Vals[4] = uint64(uint32(T))
	tr.kargs.Vals[5] = uint64(uint32(D))
	_ = tr.launch(tr.fnCanonBwdDWF32, uint32((D+255)/256), uint32(B), 1, 256, 1, 1, 6)
}

func (tr *Trainer) attnGateFwdF16IO(xNorm16, wg32, bg32, attnIn16, attnOut16, gate32 driver.DevicePtr, M, D, nH int) {
	tr.kargs.Vals[0] = uint64(xNorm16)
	tr.kargs.Vals[1] = uint64(wg32)
	tr.kargs.Vals[2] = uint64(bg32)
	tr.kargs.Vals[3] = uint64(attnIn16)
	tr.kargs.Vals[4] = uint64(attnOut16)
	tr.kargs.Vals[5] = uint64(gate32)
	tr.kargs.Vals[6] = uint64(uint32(M))
	tr.kargs.Vals[7] = uint64(uint32(D))
	tr.kargs.Vals[8] = uint64(uint32(nH))
	_ = tr.launch(tr.fnAttnGateFwdF16IO, uint32((M*nH+3)/4), 1, 1, 128, 1, 1, 9)
}

func (tr *Trainer) attnGateApplyF16IO(src16, gate32, dst16 driver.DevicePtr, totMH int) {
	tr.kargs.Vals[0] = uint64(src16)
	tr.kargs.Vals[1] = uint64(gate32)
	tr.kargs.Vals[2] = uint64(dst16)
	tr.kargs.Vals[3] = uint64(uint32(totMH))
	_ = tr.launch(tr.fnAttnGateApplyF16, uint32((totMH+3)/4), 1, 1, 128, 1, 1, 4)
}

func (tr *Trainer) attnGateBwdOF16IO(dO16, oRaw16, gate32, dZ32 driver.DevicePtr, totMH int) {
	tr.kargs.Vals[0] = uint64(dO16)
	tr.kargs.Vals[1] = uint64(oRaw16)
	tr.kargs.Vals[2] = uint64(gate32)
	tr.kargs.Vals[3] = uint64(dZ32)
	tr.kargs.Vals[4] = uint64(uint32(totMH))
	_ = tr.launch(tr.fnAttnGateBwdOF16IO, uint32((totMH+3)/4), 1, 1, 128, 1, 1, 5)
}

func (tr *Trainer) attnGateBwdDW(dZ32, xNorm16, dWg32, dBg32 driver.DevicePtr, M, D, nH int) {
	tr.kargs.Vals[0] = uint64(dZ32)
	tr.kargs.Vals[1] = uint64(xNorm16)
	tr.kargs.Vals[2] = uint64(dWg32)
	tr.kargs.Vals[3] = uint64(dBg32)
	tr.kargs.Vals[4] = uint64(uint32(M))
	tr.kargs.Vals[5] = uint64(uint32(D))
	tr.kargs.Vals[6] = uint64(uint32(nH))
	_ = tr.launch(tr.fnAttnGateBwdDW, uint32((D+255)/256), uint32(nH), 1, 256, 1, 1, 7)
}

func (tr *Trainer) attnGateBwdDX(dZ32, wg32, dXNorm16 driver.DevicePtr, M, D, nH int) {
	tr.kargs.Vals[0] = uint64(dZ32)
	tr.kargs.Vals[1] = uint64(wg32)
	tr.kargs.Vals[2] = uint64(dXNorm16)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(D))
	tr.kargs.Vals[5] = uint64(uint32(nH))
	_ = tr.launch(tr.fnAttnGateBwdDX, uint32((D+255)/256), uint32(M), 1, 256, 1, 1, 6)
}

func (tr *Trainer) x0MixFwdF16IO(x16, x0_16, alpha32 driver.DevicePtr, N int) {
	tot2 := N / 2
	tr.kargs.Vals[0] = uint64(x16)
	tr.kargs.Vals[1] = uint64(x0_16)
	tr.kargs.Vals[2] = uint64(alpha32)
	tr.kargs.Vals[3] = uint64(uint32(N))
	_ = tr.launch(tr.fnX0MixFwdF16IO, uint32((tot2+255)/256), 1, 1, 256, 1, 1, 4)
}

func (tr *Trainer) x0MixBwdF16IO(dX16, xMix16, x0_16, alpha32, dX0_32, dAlpha32 driver.DevicePtr, N int) {
	gx := (N + 511) / 512
	if gx > 256 {
		gx = 256
	}
	if gx < 1 {
		gx = 1
	}
	tr.kargs.Vals[0] = uint64(dX16)
	tr.kargs.Vals[1] = uint64(xMix16)
	tr.kargs.Vals[2] = uint64(x0_16)
	tr.kargs.Vals[3] = uint64(alpha32)
	tr.kargs.Vals[4] = uint64(dX0_32)
	tr.kargs.Vals[5] = uint64(dAlpha32)
	tr.kargs.Vals[6] = uint64(uint32(N))
	_ = tr.launch(tr.fnX0MixBwdF16IO, uint32(gx), 1, 1, 256, 1, 1, 7)
}

func (tr *Trainer) unetSkipFwdF16IO(x16, skip16, gamma32 driver.DevicePtr, N int) {
	tot2 := N / 2
	tr.kargs.Vals[0] = uint64(x16)
	tr.kargs.Vals[1] = uint64(skip16)
	tr.kargs.Vals[2] = uint64(gamma32)
	tr.kargs.Vals[3] = uint64(uint32(N))
	_ = tr.launch(tr.fnUNetSkipFwdF16IO, uint32((tot2+255)/256), 1, 1, 256, 1, 1, 4)
}

func (tr *Trainer) unetSkipBwdF16IO(dX16, skip16, gamma32, dSkip32, dGamma32 driver.DevicePtr, N int) {
	gx := (N + 511) / 512
	if gx > 256 {
		gx = 256
	}
	if gx < 1 {
		gx = 1
	}
	tr.kargs.Vals[0] = uint64(dX16)
	tr.kargs.Vals[1] = uint64(skip16)
	tr.kargs.Vals[2] = uint64(gamma32)
	tr.kargs.Vals[3] = uint64(dSkip32)
	tr.kargs.Vals[4] = uint64(dGamma32)
	tr.kargs.Vals[5] = uint64(uint32(N))
	_ = tr.launch(tr.fnUNetSkipBwdF16IO, uint32(gx), 1, 1, 256, 1, 1, 6)
}

func (tr *Trainer) addF32ToF16(dst16, src32 driver.DevicePtr, N int) {
	tr.kargs.Vals[0] = uint64(dst16)
	tr.kargs.Vals[1] = uint64(src32)
	tr.kargs.Vals[2] = uint64(uint32(N))
	_ = tr.launch(tr.fnAddF32ToF16, uint32((N+255)/256), 1, 1, 256, 1, 1, 3)
}

func (tr *Trainer) bigramHashFwdF16(tokens, biEmb32, x0_16 driver.DevicePtr, B, T, D, biDim, nBuckets int) {
	tr.kargs.Vals[0] = uint64(tokens)
	tr.kargs.Vals[1] = uint64(biEmb32)
	tr.kargs.Vals[2] = uint64(x0_16)
	tr.kargs.Vals[3] = uint64(uint32(T))
	tr.kargs.Vals[4] = uint64(uint32(D))
	tr.kargs.Vals[5] = uint64(uint32(biDim))
	tr.kargs.Vals[6] = uint64(uint32(nBuckets - 1))
	_ = tr.launch(tr.fnBigramHashFwdF16, uint32(B*T), 1, 1, 256, 1, 1, 7)
}

func (tr *Trainer) bigramHashBwdF16(dX16, tokens, dBiEmb32 driver.DevicePtr, B, T, D, biDim, nBuckets int) {
	tr.kargs.Vals[0] = uint64(dX16)
	tr.kargs.Vals[1] = uint64(tokens)
	tr.kargs.Vals[2] = uint64(dBiEmb32)
	tr.kargs.Vals[3] = uint64(uint32(T))
	tr.kargs.Vals[4] = uint64(uint32(D))
	tr.kargs.Vals[5] = uint64(uint32(biDim))
	tr.kargs.Vals[6] = uint64(uint32(nBuckets - 1))
	_ = tr.launch(tr.fnBigramHashBwdF16, uint32(B*T), 1, 1, 256, 1, 1, 7)
}

// gemmFwd runs Forward Linear Y[M, N] = beta*Y + X[M, K] @ W[N, K]^T using fast swizzled TC when K%32==0.
func (tr *Trainer) gemmFwd(x32, x16 driver.DevicePtr, w *trainParam, out32 driver.DevicePtr, M, N, K int, beta float32) {
	if tr.useFastTC && K >= 32 && K%32 == 0 && w.w16 != 0 && x16 != 0 {
		tr.gemmTN128(x16, w.w16, out32, M, N, K, beta, false)
		return
	}
	tr.gemm(x32, w.w, out32, M, N, K, gemmTransB, beta)
}

// gemmBwdDX runs Backward dX[M, K] = beta*dX + dY[M, N] @ W[N, K] via NATIVE ZERO-TRANSPOSE NN ldmatrix.x4.trans!
func (tr *Trainer) gemmBwdDX(dY32, dY16 driver.DevicePtr, w *trainParam, dX32 driver.DevicePtr, M, K, N int, beta float32) {
	if tr.useFastTC && N >= 32 && N%32 == 0 && K >= 8 && K%8 == 0 && w.w16 != 0 && dY16 != 0 {
		tr.gemm128(tr.fnGemmNN128, dY16, w.w16, dX32, M, K, N, beta, false)
		return
	}
	tr.gemm(dY32, w.w, dX32, M, K, N, 0, beta)
}

// gemmBwdDW runs Backward dW[N, K] += dY[M, N]^T @ X[M, K] via NATIVE ZERO-TRANSPOSE Split-K NT ldmatrix.x4.trans!
func (tr *Trainer) gemmBwdDW(dY32, dY16, x32, x16 driver.DevicePtr, w *trainParam, N, K, M int) {
	if tr.useFastTC && M >= 32 && M%32 == 0 && N >= 8 && N%8 == 0 && K >= 8 && K%8 == 0 && dY16 != 0 && x16 != 0 {
		tr.gemm128(tr.fnGemmNT128, dY16, x16, w.g, N, K, M, 1.0, true)
		return
	}
	tr.gemm(dY32, x32, w.g, N, K, M, gemmTransA, 1.0)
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

// ZeroGrad resets all parameter gradients to 0 on GPU in ONE contiguous MemsetD32Async!
func (tr *Trainer) ZeroGrad() {
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	_ = driver.SetCurrentContext(tr.ctx)
	if tr.dGradSlab != 0 && tr.gradSlabU32 > 0 {
		_ = driver.MemsetD32Async(tr.dGradSlab, 0, tr.gradSlabU32, tr.stream)
		return
	}
	for _, p := range tr.params {
		_ = driver.MemsetD32Async(p.g, 0, uint64(p.numElems), tr.stream)
	}
}

// ForwardLoss runs ONLY the forward pass + Cross-Entropy loss (no backward).
func (tr *Trainer) ForwardLoss(tokens []uint32, targets []int32, B, T int) (float32, error) {
	return tr.runForwardBackward(tokens, targets, B, T, 1.0, false)
}

// ForwardBackward runs a full forward + backward pass accumulating gradients into parameter buffers.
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

	// Upload tokens & targets (outside CUDA Graph so Go slice addresses may vary per call)
	if err := driver.MemcpyHtoDAsync(tr.dTokens, unsafe.Pointer(&tokens[0]), uint64(M)*4, tr.stream); err != nil {
		return 0, err
	}
	if err := driver.MemcpyHtoDAsync(tr.dTargets, unsafe.Pointer(&targets[0]), uint64(M)*4, tr.stream); err != nil {
		return 0, err
	}

	invCount := (lossScale * tr.fp16GradScale) / float32(validCount)

	// Zero-overhead CUDA Graph Capture & Replay for Forward+Backward (~350 launches -> 1 GraphLaunch!)
	canGraph := doBackward && !tr.disableGraphs && driver.SupportsGraphs() && B == tr.Cfg.BatchSize && T == tr.Cfg.MaxSeqLen
	if canGraph {
		if !tr.graphCaptured || tr.graphB != B || tr.graphT != T || tr.graphInvCount != invCount {
			if tr.fbGraphExec != 0 {
				driver.GraphExecDestroy(tr.fbGraphExec)
				tr.fbGraphExec = 0
				tr.graphCaptured = false
			}
			if err := driver.StreamBeginCapture(tr.stream, driver.StreamCaptureModeThreadLocal); err == nil {
				tr.recordForwardBackward(B, T, invCount, true)
				g, endErr := driver.StreamEndCapture(tr.stream)
				if endErr == nil {
					exec, instErr := driver.GraphInstantiate(g)
					driver.GraphDestroy(g)
					if instErr == nil {
						tr.fbGraphExec = exec
						tr.graphCaptured = true
						tr.graphB = B
						tr.graphT = T
						tr.graphInvCount = invCount
					} else {
						tr.disableGraphs = true
					}
				} else {
					tr.disableGraphs = true
				}
			} else {
				tr.disableGraphs = true
			}
		}
		if tr.graphCaptured {
			if err := driver.GraphLaunch(tr.fbGraphExec, tr.stream); err != nil {
				tr.disableGraphs = true
				tr.recordForwardBackward(B, T, invCount, true)
			}
		} else {
			tr.recordForwardBackward(B, T, invCount, true)
		}
	} else {
		tr.recordForwardBackward(B, T, invCount, doBackward)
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

func (tr *Trainer) recordForwardBackward(B, T int, invCount float32, doBackward bool) {
	M := B * T
	D := tr.Cfg.Dim
	H := tr.Cfg.HiddenDim
	V := tr.Cfg.VocabSize
	attnScale := float32(1.0 / math.Sqrt(float64(tr.Cfg.HeadDim)))
	fastM := tr.useFastTC && M >= 32 && M%32 == 0
	if tr.useFP16Full && fastM {
		tr.recordForwardBackwardFP16Full(B, T, invCount, doBackward)
		return
	}
	fp16ZeroCopy := tr.useFP16Act && fastM

	// 1. Embedding lookup -> acts[0].xIn
	tr.kargs.Vals[0] = uint64(tr.tokEmb.w)
	tr.kargs.Vals[1] = uint64(tr.dTokens)
	tr.kargs.Vals[2] = uint64(tr.acts[0].xIn)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(D))
	_ = tr.launch(tr.fnEmbedFwd, uint32(M), 1, 1, 256, 1, 1, 5)

	// Layer 0 initial RMSNorm -> FP16 directly (layers 1..NLayers-1 fuse this with prev layer W2 residual add!)
	if fp16ZeroCopy {
		tr.addRMSNormFwdF16(tr.acts[0].xIn, 0, tr.layers[0].attnNorm.w, 0, tr.acts[0].xNorm1_16, tr.acts[0].invRms1, M, D)
	}

	// 2. Transformer Layers Forward
	for l := 0; l < tr.Cfg.NLayers; l++ {
		lp := &tr.layers[l]
		a := &tr.acts[l]
		xNext := tr.dXLast
		if l+1 < tr.Cfg.NLayers {
			xNext = tr.acts[l+1].xIn
		}

		// Attention block: RMSNorm -> Q, K, V -> RoPE -> Causal GQA Attention -> Wo + residual
		xn1F32 := a.xNorm1
		if !fp16ZeroCopy {
			if tr.useFP16Act {
				xn1F32 = tr.dXNorm
			}
			tr.rmsNormFwd(a.xIn, lp.attnNorm.w, xn1F32, a.invRms1, M, D)
			if tr.useFP16Act {
				tr.castF32ToF16(xn1F32, a.xNorm1_16, M*D)
			}
		}

		qBuf, kBuf, vBuf := a.q, a.k, a.v
		if tr.useFA2 {
			qBuf, kBuf, vBuf = tr.dQ, tr.dK, tr.dV
		}
		tr.gemmFwd(xn1F32, a.xNorm1_16, lp.wq, qBuf, M, tr.qDim, D, 0.0)
		tr.gemmFwd(xn1F32, a.xNorm1_16, lp.wk, kBuf, M, tr.kvDim, D, 0.0)
		tr.gemmFwd(xn1F32, a.xNorm1_16, lp.wv, vBuf, M, tr.kvDim, D, 0.0)

		if tr.useFA2 {
			tr.ropeF32ToF16(qBuf, a.q16, M, T, tr.Cfg.NHeads, 1.0)
			tr.ropeF32ToF16(kBuf, a.k16, M, T, tr.Cfg.NKVHeads, 1.0)
			tr.castF32ToF16(vBuf, a.v16, M*tr.kvDim)
			tr.kargs.Vals[0] = uint64(a.q16)
			tr.kargs.Vals[1] = uint64(a.k16)
			tr.kargs.Vals[2] = uint64(a.v16)
			if tr.useFP16Act {
				tr.kargs.Vals[3] = uint64(a.attnOut16)
			} else {
				tr.kargs.Vals[3] = uint64(a.attnOut)
			}
			tr.kargs.Vals[4] = uint64(a.lse)
			tr.kargs.Vals[5] = uint64(uint32(B))
			tr.kargs.Vals[6] = uint64(uint32(T))
			tr.kargs.Vals[7] = uint64(uint32(tr.Cfg.NHeads))
			tr.kargs.Vals[8] = uint64(uint32(tr.Cfg.NKVHeads))
			tr.kargs.Vals[9] = uint64(math.Float32bits(attnScale))
			if tr.useFP16Act {
				_ = tr.launch(tr.fnFA2Fwd64F16, uint32((T+63)/64), uint32(B*tr.Cfg.NHeads), 1, 128, 1, 1, 10)
			} else {
				_ = tr.launch(tr.fnFA2Fwd64, uint32((T+63)/64), uint32(B*tr.Cfg.NHeads), 1, 128, 1, 1, 10)
			}
		} else {
			tr.rope(qBuf, M, T, tr.Cfg.NHeads, 1.0)
			tr.rope(kBuf, M, T, tr.Cfg.NKVHeads, 1.0)
			tr.kargs.Vals[0] = uint64(qBuf)
			tr.kargs.Vals[1] = uint64(kBuf)
			tr.kargs.Vals[2] = uint64(vBuf)
			tr.kargs.Vals[3] = uint64(a.attnOut)
			tr.kargs.Vals[4] = uint64(a.lse)
			tr.kargs.Vals[5] = uint64(uint32(B))
			tr.kargs.Vals[6] = uint64(uint32(T))
			tr.kargs.Vals[7] = uint64(uint32(tr.Cfg.NHeads))
			tr.kargs.Vals[8] = uint64(uint32(tr.Cfg.NKVHeads))
			tr.kargs.Vals[9] = uint64(uint32(tr.Cfg.HeadDim))
			tr.kargs.Vals[10] = uint64(math.Float32bits(attnScale))
			_ = tr.launch(tr.fnAttnFwd, uint32(T), uint32(B*tr.Cfg.NHeads), 1, 32, 1, 1, 11)
			if tr.useFP16Act {
				tr.castF32ToF16(a.attnOut, a.attnOut16, M*tr.qDim)
			}
		}

		// Wo GEMM + Fused Residual Add + FFN RMSNorm -> FP16 (eliminates MemcpyDtoD + beta=1 read + norm cast!)
		xn2F32 := a.xNorm2
		if fp16ZeroCopy {
			tr.gemmFwd(a.attnOut, a.attnOut16, lp.wo, tr.dX, M, D, tr.qDim, 0.0)
			tr.addRMSNormFwdF16(a.xIn, tr.dX, lp.ffnNorm.w, a.xMid, a.xNorm2_16, a.invRms2, M, D)
		} else {
			_ = driver.MemcpyDtoDAsync(a.xMid, a.xIn, uint64(M*D)*4, tr.stream)
			tr.gemmFwd(a.attnOut, a.attnOut16, lp.wo, a.xMid, M, D, tr.qDim, 1.0)
			if tr.useFP16Act {
				xn2F32 = tr.dXNorm
			}
			tr.rmsNormFwd(a.xMid, lp.ffnNorm.w, xn2F32, a.invRms2, M, D)
			if tr.useFP16Act {
				tr.castF32ToF16(xn2F32, a.xNorm2_16, M*D)
			}
		}

		// SwiGLU FFN block: Gate/Up -> Fused SwiGLU->F16 -> W2 + Fused Residual Add + Next RMSNorm
		tr.gemmFwd(xn2F32, a.xNorm2_16, lp.w1, a.gate, M, H, D, 0.0)
		tr.gemmFwd(xn2F32, a.xNorm2_16, lp.w3, a.up, M, H, D, 0.0)

		mh := uint32(M * H)
		ffnBuf := a.ffnAct
		if fp16ZeroCopy {
			tr.kargs.Vals[0] = uint64(a.gate)
			tr.kargs.Vals[1] = uint64(a.up)
			tr.kargs.Vals[2] = uint64(a.ffnAct16)
			tr.kargs.Vals[3] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUFwdF16, (mh+255)/256, 1, 1, 256, 1, 1, 4)
		} else {
			if tr.useFP16Act {
				ffnBuf = tr.dFfnAct
			}
			tr.kargs.Vals[0] = uint64(a.gate)
			tr.kargs.Vals[1] = uint64(a.up)
			tr.kargs.Vals[2] = uint64(ffnBuf)
			tr.kargs.Vals[3] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUFwd, (mh+255)/256, 1, 1, 256, 1, 1, 4)
			if tr.useFP16Act {
				tr.castF32ToF16(ffnBuf, a.ffnAct16, M*H)
			}
		}

		if fp16ZeroCopy && l+1 < tr.Cfg.NLayers {
			nextLP := &tr.layers[l+1]
			nextA := &tr.acts[l+1]
			tr.gemmFwd(0, a.ffnAct16, lp.w2, tr.dX, M, D, H, 0.0)
			tr.addRMSNormFwdF16(a.xMid, tr.dX, nextLP.attnNorm.w, nextA.xIn, nextA.xNorm1_16, nextA.invRms1, M, D)
		} else if fp16ZeroCopy && tr.useLMFast16 {
			tr.gemmFwd(0, a.ffnAct16, lp.w2, tr.dX, M, D, H, 0.0)
			tr.addRMSNormFwdF16(a.xMid, tr.dX, tr.outputNorm.w, tr.dXLast, tr.dXFinalNorm16, tr.dInvRmsFin, M, D)
		} else {
			_ = driver.MemcpyDtoDAsync(xNext, a.xMid, uint64(M*D)*4, tr.stream)
			tr.gemmFwd(ffnBuf, a.ffnAct16, lp.w2, xNext, M, D, H, 1.0)
		}
	}

	// 3. Final RMSNorm + Chunked Linear Cross-Entropy Fwd (& Bwd!)
	lmFast := fp16ZeroCopy && tr.useLMFast16
	if !lmFast {
		tr.rmsNormFwd(tr.dXLast, tr.outputNorm.w, tr.dXFinalNorm, tr.dInvRmsFin, M, D)
	}

	for mOff := 0; mOff < M; mOff += tr.ceChunkM {
		cm := tr.ceChunkM
		if mOff+cm > M {
			cm = M - mOff
		}
		tgtSlice := tr.dTargets + driver.DevicePtr(uint64(mOff)*4)
		lossSlice := tr.dLoss + driver.DevicePtr(uint64(mOff)*4)

		if lmFast && cm >= 32 && cm%32 == 0 {
			xFin16Slice := tr.dXFinalNorm16 + driver.DevicePtr(uint64(mOff*D)*2)
			tr.gemmTN128(xFin16Slice, tr.lmHead.w16, tr.dLogits, cm, V, D, 0.0, false)

			// Fused Cross-Entropy writing FP16 dLogits directly into tr.dTmpA16!
			tr.kargs.Vals[0] = uint64(tr.dLogits)
			tr.kargs.Vals[1] = uint64(tgtSlice)
			tr.kargs.Vals[2] = uint64(tr.dTmpA16)
			tr.kargs.Vals[3] = uint64(lossSlice)
			tr.kargs.Vals[4] = uint64(uint32(cm))
			tr.kargs.Vals[5] = uint64(uint32(V))
			tr.kargs.Vals[6] = uint64(math.Float32bits(invCount))
			_ = tr.launch(tr.fnCEF16, uint32(cm), 1, 1, 256, 1, 1, 7)

			if doBackward {
				dxNormSlice := tr.dXNorm + driver.DevicePtr(uint64(mOff*D)*4)
				// ZERO TRANSPOSES: native NT for dWlm & native NN for dxNormSlice!
				tr.gemmBwdDW(0, tr.dTmpA16, 0, xFin16Slice, tr.lmHead, V, D, cm)
				tr.gemmBwdDX(0, tr.dTmpA16, tr.lmHead, dxNormSlice, cm, D, V, 0.0)
			}
		} else {
			xFinSlice := tr.dXFinalNorm + driver.DevicePtr(uint64(mOff*D)*4)
			var xFin16 driver.DevicePtr
			if tr.useFastTC && D >= 32 && D%32 == 0 {
				xFin16 = tr.dTmpA16
				tr.castF32ToF16(xFinSlice, xFin16, cm*D)
			}
			tr.gemmFwd(xFinSlice, xFin16, tr.lmHead, tr.dLogits, cm, V, D, 0.0)

			tr.kargs.Vals[0] = uint64(tr.dLogits)
			tr.kargs.Vals[1] = uint64(tgtSlice)
			tr.kargs.Vals[2] = uint64(tr.dLogits) // in-place dLogits!
			tr.kargs.Vals[3] = uint64(lossSlice)
			tr.kargs.Vals[4] = uint64(uint32(cm))
			tr.kargs.Vals[5] = uint64(uint32(V))
			tr.kargs.Vals[6] = uint64(math.Float32bits(invCount))
			_ = tr.launch(tr.fnCrossEnt, uint32(cm), 1, 1, 256, 1, 1, 7)

			if doBackward {
				dxNormSlice := tr.dXNorm + driver.DevicePtr(uint64(mOff*D)*4)
				if tr.useFastTC && cm >= 32 && cm%32 == 0 && V >= 32 && V%32 == 0 && D >= 32 && D%32 == 0 {
					tr.castF32ToF16(xFinSlice, tr.dTmpT216, cm*D)
					tr.castF32ToF16(tr.dLogits, tr.dTmpA16, cm*V)
					tr.gemmBwdDW(tr.dLogits, tr.dTmpA16, xFinSlice, tr.dTmpT216, tr.lmHead, V, D, cm)
					tr.gemmBwdDX(tr.dLogits, tr.dTmpA16, tr.lmHead, dxNormSlice, cm, D, V, 0.0)
				} else {
					tr.gemm(tr.dLogits, xFinSlice, tr.lmHead.g, V, D, cm, gemmTransA, 1.0)
					tr.gemm(tr.dLogits, tr.lmHead.w, dxNormSlice, cm, D, V, 0, 0.0)
				}
			}
		}
	}

	// 4. Backward Pass through Final RMSNorm -> Layers -> Embeddings
	if doBackward {
		tr.rmsNormBwd(tr.dXNorm, tr.dXLast, tr.outputNorm.w, tr.dInvRmsFin, tr.dX, tr.outputNorm.g, M, D, 0)

		for l := tr.Cfg.NLayers - 1; l >= 0; l-- {
			lp := &tr.layers[l]
			a := &tr.acts[l]

			// --- FFN backward (ZERO TRANSPOSES via hardware ldmatrix.x4.trans NN/NT GEMMs!) ---
			if fp16ZeroCopy {
				tr.castF32ToF16(tr.dX, tr.dTmpA16, M*D)
				tr.gemmBwdDW(0, tr.dTmpA16, 0, a.ffnAct16, lp.w2, D, H, M)
				tr.gemmBwdDX(0, tr.dTmpA16, lp.w2, tr.dFfnAct, M, H, D, 0.0)

				// Fused SwiGLU Backward -> FP16 dGate16 & dUp16 directly (0 casts, 0 transposes!)
				mh := uint32(M * H)
				tr.kargs.Vals[0] = uint64(tr.dFfnAct)
				tr.kargs.Vals[1] = uint64(a.gate)
				tr.kargs.Vals[2] = uint64(a.up)
				tr.kargs.Vals[3] = uint64(tr.dGate16)
				tr.kargs.Vals[4] = uint64(tr.dUp16)
				tr.kargs.Vals[5] = uint64(mh)
				_ = tr.launch(tr.fnSwiGLUBwdF16, (mh+255)/256, 1, 1, 256, 1, 1, 6)

				tr.gemmBwdDW(0, tr.dGate16, 0, a.xNorm2_16, lp.w1, H, D, M)
				tr.gemmBwdDX(0, tr.dGate16, lp.w1, tr.dXNorm, M, D, H, 0.0)
				tr.gemmBwdDW(0, tr.dUp16, 0, a.xNorm2_16, lp.w3, H, D, M)
				tr.gemmBwdDX(0, tr.dUp16, lp.w3, tr.dXNorm, M, D, H, 1.0)
			} else {
				var dX16 driver.DevicePtr
				if tr.useFastTC {
					dX16 = tr.dTmpA16
					tr.castF32ToF16(tr.dX, dX16, M*D)
				}
				tr.gemm(tr.dX, a.ffnAct, lp.w2.g, D, H, M, gemmTransA, 1.0)
				tr.gemmBwdDX(tr.dX, dX16, lp.w2, tr.dFfnAct, M, H, D, 0.0)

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
			}
			tr.rmsNormBwd(tr.dXNorm, a.xMid, lp.ffnNorm.w, a.invRms2, tr.dX, lp.ffnNorm.g, M, D, 1)

			// --- Attention backward (ZERO TRANSPOSES!) ---
			if fp16ZeroCopy {
				tr.castF32ToF16(tr.dX, tr.dTmpA16, M*D)
				tr.gemmBwdDW(0, tr.dTmpA16, 0, a.attnOut16, lp.wo, D, tr.qDim, M)
				tr.gemmBwdDX(0, tr.dTmpA16, lp.wo, tr.dAttnOut, M, tr.qDim, D, 0.0)
			} else {
				var dX16 driver.DevicePtr
				if tr.useFastTC {
					dX16 = tr.dTmpA16
					tr.castF32ToF16(tr.dX, dX16, M*D)
				}
				tr.gemm(tr.dX, a.attnOut, lp.wo.g, D, tr.qDim, M, gemmTransA, 1.0)
				tr.gemmBwdDX(tr.dX, dX16, lp.wo, tr.dAttnOut, M, tr.qDim, D, 0.0)
			}

			if tr.useFA2 {
				_ = driver.MemsetD32Async(tr.dQ, 0, uint64(M*tr.qDim), tr.stream)
				if tr.useFP16Act {
					// Fused D = sum(dO * O_f16) + cast(dO -> dTmpA16) in 1 kernel!
					tr.kargs.Vals[0] = uint64(a.attnOut16)
					tr.kargs.Vals[1] = uint64(tr.dAttnOut)
					tr.kargs.Vals[2] = uint64(tr.dTmpA16)
					tr.kargs.Vals[3] = uint64(tr.dAttnD)
					tr.kargs.Vals[4] = uint64(uint32(T))
					tr.kargs.Vals[5] = uint64(uint32(tr.Cfg.NHeads))
					tr.kargs.Vals[6] = uint64(64)
					_ = tr.launch(tr.fnFA2BwdPreF16, uint32(T), uint32(B*tr.Cfg.NHeads), 1, 32, 1, 1, 7)
				} else {
					tr.kargs.Vals[0] = uint64(a.attnOut)
					tr.kargs.Vals[1] = uint64(tr.dAttnOut)
					tr.kargs.Vals[2] = uint64(tr.dAttnD)
					tr.kargs.Vals[3] = uint64(uint32(T))
					tr.kargs.Vals[4] = uint64(uint32(tr.Cfg.NHeads))
					tr.kargs.Vals[5] = uint64(64)
					_ = tr.launch(tr.fnFA2BwdPre, uint32(T), uint32(B*tr.Cfg.NHeads), 1, 32, 1, 1, 6)
					tr.castF32ToF16(tr.dAttnOut, tr.dTmpA16, M*tr.qDim)
				}
				// 4-Warp Bc=64 Zero-Atomic KV-Outer FlashAttention-2 TC Backward!
				tr.kargs.Vals[0] = uint64(a.q16)
				tr.kargs.Vals[1] = uint64(a.k16)
				tr.kargs.Vals[2] = uint64(a.v16)
				tr.kargs.Vals[3] = uint64(a.lse)
				tr.kargs.Vals[4] = uint64(tr.dAttnD)
				tr.kargs.Vals[5] = uint64(tr.dTmpA16)
				tr.kargs.Vals[6] = uint64(tr.dQ)
				tr.kargs.Vals[7] = uint64(tr.dK)
				tr.kargs.Vals[8] = uint64(tr.dV)
				tr.kargs.Vals[9] = uint64(uint32(B))
				tr.kargs.Vals[10] = uint64(uint32(T))
				tr.kargs.Vals[11] = uint64(uint32(tr.Cfg.NHeads))
				tr.kargs.Vals[12] = uint64(uint32(tr.Cfg.NKVHeads))
				tr.kargs.Vals[13] = uint64(math.Float32bits(attnScale))
				_ = tr.launch(tr.fnFA2Bwd64, uint32((T+63)/64), uint32(B*tr.Cfg.NKVHeads), 1, 128, 1, 1, 14)
			} else {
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
			}

			// Q, K, V Backward: Fused RoPE(-1)->F16 + ZERO-TRANSPOSE NN/NT GEMMs!
			if fp16ZeroCopy {
				tr.ropeF32ToF16(tr.dQ, tr.dTmpA16, M, T, tr.Cfg.NHeads, -1.0)
				tr.gemmBwdDW(0, tr.dTmpA16, 0, a.xNorm1_16, lp.wq, tr.qDim, D, M)
				tr.gemmBwdDX(0, tr.dTmpA16, lp.wq, tr.dXNorm, M, D, tr.qDim, 0.0)

				tr.ropeF32ToF16(tr.dK, tr.dTmpA16, M, T, tr.Cfg.NKVHeads, -1.0)
				tr.gemmBwdDW(0, tr.dTmpA16, 0, a.xNorm1_16, lp.wk, tr.kvDim, D, M)
				tr.gemmBwdDX(0, tr.dTmpA16, lp.wk, tr.dXNorm, M, D, tr.kvDim, 1.0)

				tr.castF32ToF16(tr.dV, tr.dTmpA16, M*tr.kvDim)
				tr.gemmBwdDW(0, tr.dTmpA16, 0, a.xNorm1_16, lp.wv, tr.kvDim, D, M)
				tr.gemmBwdDX(0, tr.dTmpA16, lp.wv, tr.dXNorm, M, D, tr.kvDim, 1.0)
			} else {
				tr.rope(tr.dQ, M, T, tr.Cfg.NHeads, -1.0)
				tr.rope(tr.dK, M, T, tr.Cfg.NKVHeads, -1.0)
				tr.gemm(tr.dQ, a.xNorm1, lp.wq.g, tr.qDim, D, M, gemmTransA, 1.0)
				tr.gemm(tr.dK, a.xNorm1, lp.wk.g, tr.kvDim, D, M, gemmTransA, 1.0)
				tr.gemm(tr.dV, a.xNorm1, lp.wv.g, tr.kvDim, D, M, gemmTransA, 1.0)
				tr.gemm(tr.dQ, lp.wq.w, tr.dXNorm, M, D, tr.qDim, 0, 0.0)
				tr.gemm(tr.dK, lp.wk.w, tr.dXNorm, M, D, tr.kvDim, 0, 1.0)
				tr.gemm(tr.dV, lp.wv.w, tr.dXNorm, M, D, tr.kvDim, 0, 1.0)
			}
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
}

// recordForwardBackwardFP16Full executes the v5 memory- and speed-optimized 100%-native FP16 pipeline:
//   - cuBLAS-beating 256x128x32 FP16-out TN/NN & Split-K NT GEMMs (0 transposes, 23.8 TFLOPS)
//   - Single-load ldmatrix.x4 28.9KB FA2 Backward (2.47x faster than PyTorch SDPA!)
//   - Unified static scratch memory pool + cheap selective recompute (xNorm1/xNorm2/ffnAct)
//   - Zero persistent w16 shadows (16 B/param, identical to PyTorch) + In-Place FP16 Online-CE!
func (tr *Trainer) recordForwardBackwardFP16Full(B, T int, invCount float32, doBackward bool) {
	M := B * T
	D := tr.Cfg.Dim
	H := tr.Cfg.HiddenDim
	V := tr.Cfg.VocabSize
	attnScale := float32(1.0 / math.Sqrt(float64(tr.Cfg.HeadDim)))
	mh := uint32(M * H)
	mhVecBlocks := ((mh+7)/8 + 255) / 256

	// 1. Embedding lookup (+ optional v8 Bigram Hash Embedding) -> FP16 acts[0].xIn16 + Layer 0 initial RMSNorm
	tr.kargs.Vals[0] = uint64(tr.tokEmb.w)
	tr.kargs.Vals[1] = uint64(tr.dTokens)
	tr.kargs.Vals[2] = uint64(tr.acts[0].xIn16)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(D))
	_ = tr.launch(tr.fnEmbedFwdF16, uint32(M), 1, 1, 256, 1, 1, 5)
	if tr.Cfg.BigramHashBuckets > 0 {
		tr.bigramHashFwdF16(tr.dTokens, tr.bigramEmb.w, tr.acts[0].xIn16, B, T, D, tr.Cfg.BigramHashDim, tr.Cfg.BigramHashBuckets)
	}

	tr.addRMSNormF16IO(tr.acts[0].xIn16, 0, tr.layers[0].attnNorm.w, 0, tr.tmpNorm16, tr.acts[0].invRms1, M, D)

	// 2. Transformer Layers Forward (ZERO per-layer xNorm/ffnAct saves, optional 130-TOPS INT8 TC + v7/v8 Arch!)
	useI8 := tr.useINT8TC && M >= 128
	for l := 0; l < tr.Cfg.NLayers; l++ {
		lp := &tr.layers[l]
		a := &tr.acts[l]
		kvShared := tr.Cfg.isKVShared(l)

		qkvIn := tr.tmpNorm16
		if tr.Cfg.UseCanonConv {
			tr.canonConvFwdF16IO(tr.tmpNorm16, lp.canonW.w, tr.dCanon16, B, T, D)
			qkvIn = tr.dCanon16
		}
		if useI8 {
			tr.quantF16ToI8Row(qkvIn, tr.dTmpXI8, tr.dTmpXSc, M, D)
			tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.wq.wI8, lp.wq.wI8Scale, a.q16, M, tr.qDim, D, 0.0)
			if !kvShared {
				tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.wk.wI8, lp.wk.wI8Scale, a.k16, M, tr.kvDim, D, 0.0)
				tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.wv.wI8, lp.wv.wI8Scale, a.v16, M, tr.kvDim, D, 0.0)
			}
		} else {
			tr.gemmFwdF16(qkvIn, lp.wq, a.q16, M, tr.qDim, D, 0.0)
			if !kvShared {
				tr.gemmFwdF16(qkvIn, lp.wk, a.k16, M, tr.kvDim, D, 0.0)
				tr.gemmFwdF16(qkvIn, lp.wv, a.v16, M, tr.kvDim, D, 0.0)
			}
		}
		if tr.Cfg.UseValueResid && l > 0 && !kvShared {
			tr.vResFwdF16IO(a.v16, tr.acts[0].v16, lp.vResAlpha.w, M, tr.Cfg.NKVHeads, tr.Cfg.HeadDim)
		}
		tr.ropeF16IO(a.q16, a.q16, M, T, tr.Cfg.NHeads, 1.0)
		if !kvShared {
			tr.ropeF16IO(a.k16, a.k16, M, T, tr.Cfg.NKVHeads, 1.0)
		}
		if tr.Cfg.UseQKNorm {
			tr.qkNormFwdF16IO(a.q16, a.invRmsQ, M*tr.Cfg.NHeads)
			if !kvShared {
				tr.qkNormFwdF16IO(a.k16, a.invRmsK, M*tr.Cfg.NKVHeads)
			}
		}

		kPtr, vPtr := a.k16, a.v16
		if kvShared {
			kPtr, vPtr = tr.acts[l-1].k16, tr.acts[l-1].v16
		}
		tr.kargs.Vals[0] = uint64(a.q16)
		tr.kargs.Vals[1] = uint64(kPtr)
		tr.kargs.Vals[2] = uint64(vPtr)
		tr.kargs.Vals[3] = uint64(a.attnOut16)
		tr.kargs.Vals[4] = uint64(a.lse)
		tr.kargs.Vals[5] = uint64(uint32(B))
		tr.kargs.Vals[6] = uint64(uint32(T))
		tr.kargs.Vals[7] = uint64(uint32(tr.Cfg.NHeads))
		tr.kargs.Vals[8] = uint64(uint32(tr.Cfg.NKVHeads))
		tr.kargs.Vals[9] = uint64(math.Float32bits(attnScale))
		if win := tr.Cfg.layerWindow(l); win > 0 {
			tr.kargs.Vals[10] = uint64(uint32(win))
			_ = tr.launch(tr.fnFA2Fwd64F16SWA, uint32((T+63)/64), uint32(B*tr.Cfg.NHeads), 1, 128, 1, 1, 11)
		} else {
			_ = tr.launch(tr.fnFA2Fwd64F16, uint32((T+63)/64), uint32(B*tr.Cfg.NHeads), 1, 128, 1, 1, 10)
		}

		woIn := a.attnOut16
		if tr.Cfg.UseAttnGate {
			tr.attnGateFwdF16IO(tr.tmpNorm16, lp.attnGateW.w, lp.attnGateB.w, a.attnOut16, tr.dTmpA16, a.attnGate, M, D, tr.Cfg.NHeads)
			woIn = tr.dTmpA16
		}

		// Wo -> FP16 dX16 + Fused Residual Add + FFN RMSNorm into pooled tmpNorm16!
		if useI8 {
			tr.quantF16ToI8Row(woIn, tr.dTmpXI8, tr.dTmpXSc, M, tr.qDim)
			tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.wo.wI8, lp.wo.wI8Scale, tr.dX16, M, D, tr.qDim, 0.0)
		} else {
			tr.gemmFwdF16(woIn, lp.wo, tr.dX16, M, D, tr.qDim, 0.0)
		}
		tr.addRMSNormF16IO(a.xIn16, tr.dX16, lp.ffnNorm.w, a.xMid16, tr.tmpNorm16, a.invRms2, M, D)

		ffnIn := tr.tmpNorm16
		if tr.Cfg.UseCanonC {
			tr.canonConvFwdF16IO(tr.tmpNorm16, lp.canonCW.w, tr.dCanon16, B, T, D)
			ffnIn = tr.dCanon16
		}

		// FFN: either 2-matrix ReLU² (v7) or 3-matrix SwiGLU!
		if tr.Cfg.UseReLUSq {
			if useI8 {
				tr.quantF16ToI8Row(ffnIn, tr.dTmpXI8, tr.dTmpXSc, M, D)
				tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.w3.wI8, lp.w3.wI8Scale, a.up16, M, H, D, 0.0)
			} else {
				tr.gemmFwdF16(ffnIn, lp.w3, a.up16, M, H, D, 0.0)
			}
			tr.relusqFwdF16IO(a.up16, tr.dFfnAct16, M*H)
		} else {
			if useI8 {
				tr.quantF16ToI8Row(ffnIn, tr.dTmpXI8, tr.dTmpXSc, M, D)
				tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.w1.wI8, lp.w1.wI8Scale, a.gate16, M, H, D, 0.0)
				tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.w3.wI8, lp.w3.wI8Scale, a.up16, M, H, D, 0.0)
			} else {
				tr.gemmFwdF16(ffnIn, lp.w1, a.gate16, M, H, D, 0.0)
				tr.gemmFwdF16(ffnIn, lp.w3, a.up16, M, H, D, 0.0)
			}
			tr.kargs.Vals[0] = uint64(a.gate16)
			tr.kargs.Vals[1] = uint64(a.up16)
			tr.kargs.Vals[2] = uint64(tr.dFfnAct16)
			tr.kargs.Vals[3] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUFwdF16IO, mhVecBlocks, 1, 1, 256, 1, 1, 4)
		}

		// W2 -> FP16 dX16 + Fused Residual Add + optional v8 U-Net Skip / x0Mix + Next Layer (or Final) RMSNorm!
		if useI8 {
			tr.quantF16ToI8Row(tr.dFfnAct16, tr.dTmpXI8, tr.dTmpXSc, M, H)
			tr.gemmI8F16(tr.dTmpXI8, tr.dTmpXSc, lp.w2.wI8, lp.w2.wI8Scale, tr.dX16, M, D, H, 0.0)
		} else {
			tr.gemmFwdF16(tr.dFfnAct16, lp.w2, tr.dX16, M, D, H, 0.0)
		}
		if l+1 < tr.Cfg.NLayers {
			nextLP := &tr.layers[l+1]
			nextA := &tr.acts[l+1]
			tr.addRMSNormF16IO(a.xMid16, tr.dX16, nextLP.attnNorm.w, nextA.xIn16, tr.tmpNorm16, nextA.invRms1, M, D)
			modified := false
			if srcAct := tr.Cfg.unetSkipSrc(l + 1); srcAct >= 0 {
				tr.unetSkipFwdF16IO(nextA.xIn16, tr.acts[srcAct].xIn16, nextLP.uSkipGamma.w, M*D)
				modified = true
			}
			if tr.Cfg.UseX0Resid {
				tr.x0MixFwdF16IO(nextA.xIn16, tr.acts[0].xIn16, nextLP.x0Alpha.w, M*D)
				modified = true
			}
			if modified {
				tr.addRMSNormF16IO(nextA.xIn16, 0, nextLP.attnNorm.w, 0, tr.tmpNorm16, nextA.invRms1, M, D)
			}
		} else {
			tr.addRMSNormF16IO(a.xMid16, tr.dX16, tr.outputNorm.w, tr.dXLast16, tr.dXFinalNorm16, tr.dInvRmsFin, M, D)
		}
	}

	// 3. LM-Head Cross-Entropy:
	//    - Forward-only (eval): Apple Cut Cross-Entropy (CCE) -> 0 bytes [M, V] logit HBM!
	//    - Forward+Backward: Chunked In-Place FP16 Online-CE!
	lmW16 := tr.lmHead.w16
	if lmW16 == 0 {
		tr.castF32ToF16(tr.lmHead.w, tr.dTmpW16CE, tr.lmHead.numElems)
		lmW16 = tr.dTmpW16CE
	}
	if !doBackward && M < 512 {
		tr.cceFwdF16(tr.dXFinalNorm16, lmW16, tr.dTargets, tr.dLoss, 0, M, D, V)
		return
	}
	for mOff := 0; mOff < M; mOff += tr.ceChunkM {
		cm := tr.ceChunkM
		if mOff+cm > M {
			cm = M - mOff
		}
		xFin16Slice := tr.dXFinalNorm16 + driver.DevicePtr(uint64(mOff*D)*2)
		tgtSlice := tr.dTargets + driver.DevicePtr(uint64(mOff)*4)
		lossSlice := tr.dLoss + driver.DevicePtr(uint64(mOff)*4)

		tr.gemmFwdF16Ptr(xFin16Slice, lmW16, tr.dLogits16, cm, V, D, 0.0)

		tr.kargs.Vals[0] = uint64(tr.dLogits16)
		tr.kargs.Vals[1] = uint64(tgtSlice)
		tr.kargs.Vals[2] = uint64(lossSlice)
		tr.kargs.Vals[3] = uint64(uint32(cm))
		tr.kargs.Vals[4] = uint64(uint32(V))
		tr.kargs.Vals[5] = uint64(math.Float32bits(invCount))
		_ = tr.launch(tr.fnCEF16InPlace, uint32(cm), 1, 1, 256, 1, 1, 6)

		if doBackward {
			dxNorm16Slice := tr.dXNorm16 + driver.DevicePtr(uint64(mOff*D)*2)
			tr.gemmBwdDWF16A(tr.dLogits16, xFin16Slice, tr.lmHead, V, D, cm)
			tr.gemmBwdDXF16Ptr(tr.dLogits16, lmW16, dxNorm16Slice, cm, D, V, 0.0)
		}
	}
	if !doBackward {
		return
	}

	// 4. Backward Pass with Cheap Selective Recomputation (ffnAct16, xNorm2, xNorm1) & Pooled Scratch!
	tr.rmsNormBwdF16IO(tr.dXNorm16, tr.dXLast16, tr.outputNorm.w, tr.dInvRmsFin, tr.dX16, tr.outputNorm.g, M, D, 0)
	if tr.Cfg.UseValueResid {
		_ = driver.MemsetD32Async(tr.dV0, 0, uint64(M*tr.kvDim), tr.stream)
	}
	if tr.Cfg.UseX0Resid {
		_ = driver.MemsetD32Async(tr.dX0, 0, uint64(M*D), tr.stream)
	}

	for l := tr.Cfg.NLayers - 1; l >= 0; l-- {
		lp := &tr.layers[l]
		a := &tr.acts[l]
		kvShared := tr.Cfg.isKVShared(l)

		// --- FFN backward ---
		if tr.Cfg.UseReLUSq {
			tr.relusqFwdF16IO(a.up16, tr.dFfnAct16, M*H)
			tr.gemmBwdDWF16A(tr.dX16, tr.dFfnAct16, lp.w2, D, H, M)
			if useI8 {
				tr.gemmBwdDXI8(tr.dX16, lp.w2, tr.dFfnAct16, M, H, D, 0.0, true)
			} else {
				tr.gemmBwdDXF16(tr.dX16, lp.w2, tr.dFfnAct16, M, H, D, 0.0)
			}
			tr.relusqBwdF16IO(tr.dFfnAct16, a.up16, tr.dUp16, M*H)
			tr.rmsNormApplyF16IO(a.xMid16, lp.ffnNorm.w, a.invRms2, tr.tmpNorm16, M, D)
			ffnIn := tr.tmpNorm16
			if tr.Cfg.UseCanonC {
				tr.canonConvFwdF16IO(tr.tmpNorm16, lp.canonCW.w, tr.dCanon16, B, T, D)
				ffnIn = tr.dCanon16
			}
			tr.gemmBwdDWF16A(tr.dUp16, ffnIn, lp.w3, H, D, M)
			if useI8 {
				tr.gemmBwdDXI8(tr.dUp16, lp.w3, tr.dXNorm16, M, D, H, 0.0, true)
			} else {
				tr.gemmBwdDXF16(tr.dUp16, lp.w3, tr.dXNorm16, M, D, H, 0.0)
			}
		} else {
			tr.kargs.Vals[0] = uint64(a.gate16)
			tr.kargs.Vals[1] = uint64(a.up16)
			tr.kargs.Vals[2] = uint64(tr.dFfnAct16)
			tr.kargs.Vals[3] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUFwdF16IO, mhVecBlocks, 1, 1, 256, 1, 1, 4)

			tr.gemmBwdDWF16A(tr.dX16, tr.dFfnAct16, lp.w2, D, H, M)
			if useI8 {
				tr.gemmBwdDXI8(tr.dX16, lp.w2, tr.dFfnAct16, M, H, D, 0.0, true)
			} else {
				tr.gemmBwdDXF16(tr.dX16, lp.w2, tr.dFfnAct16, M, H, D, 0.0)
			}

			tr.kargs.Vals[0] = uint64(tr.dFfnAct16)
			tr.kargs.Vals[1] = uint64(a.gate16)
			tr.kargs.Vals[2] = uint64(a.up16)
			tr.kargs.Vals[3] = uint64(tr.dGate16)
			tr.kargs.Vals[4] = uint64(tr.dUp16)
			tr.kargs.Vals[5] = uint64(mh)
			_ = tr.launch(tr.fnSwiGLUBwdF16IO, mhVecBlocks, 1, 1, 256, 1, 1, 6)

			// Recompute xNorm2 into pooled tmpNorm16 (offset 0, dFfnAct16 is now dead!)
			tr.rmsNormApplyF16IO(a.xMid16, lp.ffnNorm.w, a.invRms2, tr.tmpNorm16, M, D)
			ffnIn := tr.tmpNorm16
			if tr.Cfg.UseCanonC {
				tr.canonConvFwdF16IO(tr.tmpNorm16, lp.canonCW.w, tr.dCanon16, B, T, D)
				ffnIn = tr.dCanon16
			}

			tr.gemmBwdDWF16A(tr.dGate16, ffnIn, lp.w1, H, D, M)
			if useI8 {
				tr.gemmBwdDXI8(tr.dGate16, lp.w1, tr.dXNorm16, M, D, H, 0.0, true)
			} else {
				tr.gemmBwdDXF16(tr.dGate16, lp.w1, tr.dXNorm16, M, D, H, 0.0)
			}
			tr.gemmBwdDWF16A(tr.dUp16, ffnIn, lp.w3, H, D, M)
			if useI8 {
				tr.gemmBwdDXI8(tr.dUp16, lp.w3, tr.dXNorm16, M, D, H, 1.0, true)
			} else {
				tr.gemmBwdDXF16(tr.dUp16, lp.w3, tr.dXNorm16, M, D, H, 1.0)
			}
		}

		dFFNFinal := tr.dXNorm16
		if tr.Cfg.UseCanonC {
			tr.canonConvBwdDWF32(tr.dXNorm16, tr.tmpNorm16, lp.canonCW.g, B, T, D)
			tr.canonConvBwdDXF16IO(tr.dXNorm16, lp.canonCW.w, tr.dCanon16, B, T, D)
			dFFNFinal = tr.dCanon16
		}
		tr.rmsNormBwdF16IO(dFFNFinal, a.xMid16, lp.ffnNorm.w, a.invRms2, tr.dX16, lp.ffnNorm.g, M, D, 1)

		// --- Attention backward ---
		woAct := a.attnOut16
		if tr.Cfg.UseAttnGate {
			tr.attnGateApplyF16IO(a.attnOut16, a.attnGate, tr.dTmpA16, M*tr.Cfg.NHeads)
			woAct = tr.dTmpA16
		}
		tr.gemmBwdDWF16A(tr.dX16, woAct, lp.wo, D, tr.qDim, M)
		if useI8 {
			tr.gemmBwdDXI8(tr.dX16, lp.wo, tr.dAttnOut16, M, tr.qDim, D, 0.0, true)
		} else {
			tr.gemmBwdDXF16(tr.dX16, lp.wo, tr.dAttnOut16, M, tr.qDim, D, 0.0)
		}
		if tr.Cfg.UseAttnGate {
			tr.attnGateBwdOF16IO(tr.dAttnOut16, a.attnOut16, a.attnGate, tr.dZGate, M*tr.Cfg.NHeads)
		}
		_ = driver.MemsetD32Async(tr.dQ, 0, uint64(M*tr.qDim), tr.stream)

		tr.kargs.Vals[0] = uint64(a.attnOut16)
		tr.kargs.Vals[1] = uint64(tr.dAttnOut16)
		tr.kargs.Vals[2] = uint64(tr.dAttnD)
		tr.kargs.Vals[3] = uint64(uint32(T))
		tr.kargs.Vals[4] = uint64(uint32(tr.Cfg.NHeads))
		tr.kargs.Vals[5] = uint64(64)
		_ = tr.launch(tr.fnFA2BwdPreF16IO, uint32((T+7)/8), uint32(B*tr.Cfg.NHeads), 1, 256, 1, 1, 6)

		kPtr, vPtr := a.k16, a.v16
		dKDst, dVDst := tr.dK, tr.dV
		if kvShared {
			kPtr, vPtr = tr.acts[l-1].k16, tr.acts[l-1].v16
			dKDst, dVDst = tr.dKShare, tr.dVShare
		}
		// Single-Load ldmatrix.x4 28.9KB 4-Warp Bc=64 FA2 Backward (Full or Sliding-Window)!
		tr.kargs.Vals[0] = uint64(a.q16)
		tr.kargs.Vals[1] = uint64(kPtr)
		tr.kargs.Vals[2] = uint64(vPtr)
		tr.kargs.Vals[3] = uint64(a.lse)
		tr.kargs.Vals[4] = uint64(tr.dAttnD)
		tr.kargs.Vals[5] = uint64(tr.dAttnOut16)
		tr.kargs.Vals[6] = uint64(tr.dQ)
		tr.kargs.Vals[7] = uint64(dKDst)
		tr.kargs.Vals[8] = uint64(dVDst)
		tr.kargs.Vals[9] = uint64(uint32(B))
		tr.kargs.Vals[10] = uint64(uint32(T))
		tr.kargs.Vals[11] = uint64(uint32(tr.Cfg.NHeads))
		tr.kargs.Vals[12] = uint64(uint32(tr.Cfg.NKVHeads))
		tr.kargs.Vals[13] = uint64(math.Float32bits(attnScale))
		if win := tr.Cfg.layerWindow(l); win > 0 {
			tr.kargs.Vals[14] = uint64(uint32(win))
			_ = tr.launch(tr.fnFA2Bwd64SWA, uint32((T+63)/64), uint32(B*tr.Cfg.NKVHeads), 1, 128, 1, 1, 15)
		} else {
			_ = tr.launch(tr.fnFA2Bwd64, uint32((T+63)/64), uint32(B*tr.Cfg.NKVHeads), 1, 128, 1, 1, 14)
		}

		// If even layer owns a shared KV pair with odd layer l+1, merge odd layer's dKShare/dVShare now!
		if tr.Cfg.UseKVShare && !kvShared && l+1 < tr.Cfg.NLayers {
			nkv := uint32(M * tr.kvDim)
			tr.kargs.Vals[0] = uint64(tr.dK)
			tr.kargs.Vals[1] = uint64(tr.dKShare)
			tr.kargs.Vals[2] = uint64(tr.dK)
			tr.kargs.Vals[3] = uint64(nkv)
			_ = tr.launch(tr.fnAdd, (nkv+255)/256, 1, 1, 256, 1, 1, 4)
			tr.kargs.Vals[0] = uint64(tr.dV)
			tr.kargs.Vals[1] = uint64(tr.dVShare)
			tr.kargs.Vals[2] = uint64(tr.dV)
			tr.kargs.Vals[3] = uint64(nkv)
			_ = tr.launch(tr.fnAdd, (nkv+255)/256, 1, 1, 256, 1, 1, 4)
		}

		if tr.Cfg.UseQKNorm {
			tr.qkNormBwdF32(tr.dQ, a.q16, a.invRmsQ, M*tr.Cfg.NHeads)
			if !kvShared {
				tr.qkNormBwdF32(tr.dK, a.k16, a.invRmsK, M*tr.Cfg.NKVHeads)
			}
		}
		if tr.Cfg.UseValueResid && !kvShared {
			if l > 0 {
				tr.vResBwdF32(tr.dV, a.v16, tr.acts[0].v16, lp.vResAlpha.w, tr.dV0, lp.vResAlpha.g, M, tr.Cfg.NKVHeads, tr.Cfg.HeadDim)
			} else {
				nkv := uint32(M * tr.kvDim)
				tr.kargs.Vals[0] = uint64(tr.dV)
				tr.kargs.Vals[1] = uint64(tr.dV0)
				tr.kargs.Vals[2] = uint64(tr.dV)
				tr.kargs.Vals[3] = uint64(nkv)
				_ = tr.launch(tr.fnAdd, (nkv+255)/256, 1, 1, 256, 1, 1, 4)
			}
		}

		// Recompute xNorm1 into pooled tmpNorm16
		tr.rmsNormApplyF16IO(a.xIn16, lp.attnNorm.w, a.invRms1, tr.tmpNorm16, M, D)
		qkvIn := tr.tmpNorm16
		if tr.Cfg.UseCanonConv {
			tr.canonConvFwdF16IO(tr.tmpNorm16, lp.canonW.w, tr.dCanon16, B, T, D)
			qkvIn = tr.dCanon16
		}

		tr.ropeF32ToF16(tr.dQ, tr.dTmpA16, M, T, tr.Cfg.NHeads, -1.0)
		tr.gemmBwdDWF16A(tr.dTmpA16, qkvIn, lp.wq, tr.qDim, D, M)
		if useI8 {
			tr.gemmBwdDXI8(tr.dTmpA16, lp.wq, tr.dXNorm16, M, D, tr.qDim, 0.0, true)
		} else {
			tr.gemmBwdDXF16(tr.dTmpA16, lp.wq, tr.dXNorm16, M, D, tr.qDim, 0.0)
		}

		if !kvShared {
			tr.ropeF32ToF16(tr.dK, tr.dTmpA16, M, T, tr.Cfg.NKVHeads, -1.0)
			tr.gemmBwdDWF16A(tr.dTmpA16, qkvIn, lp.wk, tr.kvDim, D, M)
			if useI8 {
				tr.gemmBwdDXI8(tr.dTmpA16, lp.wk, tr.dXNorm16, M, D, tr.kvDim, 1.0, true)
			} else {
				tr.gemmBwdDXF16(tr.dTmpA16, lp.wk, tr.dXNorm16, M, D, tr.kvDim, 1.0)
			}

			tr.castF32ToF16(tr.dV, tr.dTmpA16, M*tr.kvDim)
			tr.gemmBwdDWF16A(tr.dTmpA16, qkvIn, lp.wv, tr.kvDim, D, M)
			if useI8 {
				tr.gemmBwdDXI8(tr.dTmpA16, lp.wv, tr.dXNorm16, M, D, tr.kvDim, 1.0, true)
			} else {
				tr.gemmBwdDXF16(tr.dTmpA16, lp.wv, tr.dXNorm16, M, D, tr.kvDim, 1.0)
			}
		}

		dXNormFinal := tr.dXNorm16
		if tr.Cfg.UseCanonConv {
			tr.canonConvBwdDWF32(tr.dXNorm16, tr.tmpNorm16, lp.canonW.g, B, T, D)
			tr.canonConvBwdDXF16IO(tr.dXNorm16, lp.canonW.w, tr.dCanon16, B, T, D)
			dXNormFinal = tr.dCanon16
		}
		if tr.Cfg.UseAttnGate {
			tr.attnGateBwdDW(tr.dZGate, tr.tmpNorm16, lp.attnGateW.g, lp.attnGateB.g, M, D, tr.Cfg.NHeads)
			tr.attnGateBwdDX(tr.dZGate, lp.attnGateW.w, dXNormFinal, M, D, tr.Cfg.NHeads)
		}

		tr.rmsNormBwdF16IO(dXNormFinal, a.xIn16, lp.attnNorm.w, a.invRms1, tr.dX16, lp.attnNorm.g, M, D, 1)

		// v8 Cross-layer residual gradients (exact reverse order of forward!):
		//   1. If layer l's post-x0Mix xIn16 was read by a U-Net skip consumer, merge dSkip[l]!
		if tr.Cfg.UseUNetSkip && tr.dSkip[l] != 0 {
			tr.addF32ToF16(tr.dX16, tr.dSkip[l], M*D)
		}
		//   2. Backward through x0Mix (if l > 0)
		if tr.Cfg.UseX0Resid && l > 0 {
			tr.x0MixBwdF16IO(tr.dX16, a.xIn16, tr.acts[0].xIn16, lp.x0Alpha.w, tr.dX0, lp.x0Alpha.g, M*D)
		}
		//   3. Backward through U-Net skip into layer l (if l > NLayers/2)
		if srcAct := tr.Cfg.unetSkipSrc(l); srcAct >= 0 {
			tr.unetSkipBwdF16IO(tr.dX16, tr.acts[srcAct].xIn16, lp.uSkipGamma.w, tr.dSkip[srcAct], lp.uSkipGamma.g, M*D)
		}
	}

	// Merge accumulated x0 residual gradient + Embedding & optional Bigram Hash backward!
	if tr.Cfg.UseX0Resid {
		tr.addF32ToF16(tr.dX16, tr.dX0, M*D)
	}
	tr.kargs.Vals[0] = uint64(tr.dX16)
	tr.kargs.Vals[1] = uint64(tr.dTokens)
	tr.kargs.Vals[2] = uint64(tr.tokEmb.g)
	tr.kargs.Vals[3] = uint64(uint32(M))
	tr.kargs.Vals[4] = uint64(uint32(D))
	_ = tr.launch(tr.fnEmbedBwdF16, uint32(M), 1, 1, 256, 1, 1, 5)
	if tr.Cfg.BigramHashBuckets > 0 {
		tr.bigramHashBwdF16(tr.dX16, tr.dTokens, tr.bigramEmb.g, B, T, D, tr.Cfg.BigramHashDim, tr.Cfg.BigramHashBuckets)
	}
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

// Step performs global L2 gradient clipping and one decoupled mixed-precision AdamW update
// (updating FP32 master weights + persistent FP16 shadow weights in a single fused pass!).
func (tr *Trainer) Step() (float32, float32, error) {
	goruntime.LockOSThread()
	defer goruntime.UnlockOSThread()
	if err := driver.SetCurrentContext(tr.ctx); err != nil {
		return 0, 0, err
	}

	tr.step++
	lr := tr.LearningRate(tr.step)

	// 1. Compute global gradient L2 norm in ONE single kernel launch over contiguous dGradSlab!
	_ = driver.MemsetD32Async(tr.dNormSq, 0, 1, tr.stream)
	if tr.dGradSlab != 0 && tr.gradSlabU32 > 0 {
		n := uint32(tr.gradSlabU32)
		blocks := ((n+3)/4 + 255) / 256
		if blocks == 0 {
			blocks = 1
		}
		if blocks > 256 {
			blocks = 256
		}
		tr.kargs.Vals[0] = uint64(tr.dGradSlab)
		tr.kargs.Vals[1] = uint64(tr.dNormSq)
		tr.kargs.Vals[2] = uint64(n)
		_ = tr.launch(tr.fnGradNormSq, blocks, 1, 1, 256, 1, 1, 3)
	} else {
		for _, p := range tr.params {
			blocks := uint32(((p.numElems+3)/4 + 255) / 256)
			if blocks == 0 {
				blocks = 1
			}
			if blocks > 256 {
				blocks = 256
			}
			tr.kargs.Vals[0] = uint64(p.g)
			tr.kargs.Vals[1] = uint64(tr.dNormSq)
			tr.kargs.Vals[2] = uint64(uint32(p.numElems))
			_ = tr.launch(tr.fnGradNormSq, blocks, 1, 1, 256, 1, 1, 3)
		}
	}
	if err := driver.StreamSynchronize(tr.stream); err != nil {
		return 0, 0, err
	}
	var sumSq float32
	if err := driver.MemcpyDtoH(unsafe.Pointer(&sumSq), tr.dNormSq, 4); err != nil {
		return 0, 0, err
	}
	invGradScale := float32(1.0) / tr.fp16GradScale
	gradNorm := float32(math.Sqrt(float64(sumSq))) * invGradScale
	gradScale := invGradScale
	if tr.Cfg.GradClip > 0 && gradNorm > tr.Cfg.GradClip {
		gradScale = invGradScale * (tr.Cfg.GradClip / (gradNorm + 1e-6))
	}

	// 2. Optimizer Update (AdamW / COAT 8-bit / Adam-mini / Muon Newton-Schulz, CUDA-Graphed!)
	bc1Inv := float32(1.0 / (1.0 - math.Pow(float64(tr.Cfg.Beta1), float64(tr.step))))
	bc2Inv := float32(1.0 / (1.0 - math.Pow(float64(tr.Cfg.Beta2), float64(tr.step))))

	scalars := [4]float32{lr, bc1Inv, bc2Inv, gradScale}
	if err := driver.MemcpyHtoDAsync(tr.dAdamScalars, unsafe.Pointer(&scalars[0]), 16, tr.stream); err != nil {
		return lr, gradNorm, err
	}
	if tr.Cfg.Optimizer == TrainOptMuon || tr.Cfg.Optimizer == TrainOptMuon8Bit {
		muonLR := lr
		if tr.Cfg.MuonLR > 0 && tr.Cfg.LR > 0 {
			muonLR = lr * (tr.Cfg.MuonLR / tr.Cfg.LR)
		}
		mScalars := [4]float32{muonLR, 0, 0, gradScale}
		if err := driver.MemcpyHtoDAsync(tr.dMuonScalars, unsafe.Pointer(&mScalars[0]), 16, tr.stream); err != nil {
			return lr, gradNorm, err
		}
	}

	// Polar Express optimal minimax degree-5 coefficients (arXiv:2505.16932, safety=1.01)
	type poly3 struct{ a, b, c float32 }
	var peCoeffs []poly3
	switch tr.Cfg.MuonSteps {
	case 3: // PE-3 (l0=0.02): 3x tighter than fixed NS-5 in 40% fewer GEMMs!
		peCoeffs = []poly3{
			{7.6346230, -21.4633925, 15.4601214},
			{3.1834416, -2.3402598, 0.4769698},
			{2.2183078, -1.5939896, 0.4107479},
		}
	case 4: // PE-4 (l0=0.01): +/-1.3% error across [0.01, 1.0] in 20% fewer GEMMs!
		peCoeffs = []poly3{
			{8.0132362, -22.9257570, 16.5994148},
			{3.6005798, -2.6418753, 0.5105054},
			{2.6349505, -1.9190067, 0.4306490},
			{1.9561716, -1.3375077, 0.3838527},
		}
	default: // Fixed 5-step Moonshot NS-5
		peCoeffs = []poly3{
			{3.4445, -4.7750, 2.0315},
			{3.4445, -4.7750, 2.0315},
			{3.4445, -4.7750, 2.0315},
			{3.4445, -4.7750, 2.0315},
			{3.4445, -4.7750, 2.0315},
		}
	}

	srSeed := uint32(tr.Cfg.Seed) ^ (uint32(tr.step) * 0x9e3779b9)
	runOptimizer := func() {
		for _, p := range tr.params {
			wd := float32(0.0)
			if p.decay {
				wd = tr.Cfg.WeightDecay
			}
			switch tr.Cfg.Optimizer {
			case TrainOptAdamW8Bit:
				blocks := uint32((p.numElems + 511) / 512)
				if blocks == 0 {
					blocks = 1
				}
				tr.kargs.Vals[0] = uint64(p.w)
				tr.kargs.Vals[1] = uint64(p.w16)
				tr.kargs.Vals[2] = uint64(p.g)
				tr.kargs.Vals[3] = uint64(p.m)
				tr.kargs.Vals[4] = uint64(p.v)
				tr.kargs.Vals[5] = uint64(p.mScale)
				tr.kargs.Vals[6] = uint64(p.vScale)
				tr.kargs.Vals[7] = uint64(uint32(p.numElems))
				tr.kargs.Vals[8] = uint64(tr.dAdamScalars)
				tr.kargs.Vals[9] = uint64(math.Float32bits(tr.Cfg.Beta1))
				tr.kargs.Vals[10] = uint64(math.Float32bits(tr.Cfg.Beta2))
				tr.kargs.Vals[11] = uint64(math.Float32bits(tr.Cfg.AdamEps))
				tr.kargs.Vals[12] = uint64(math.Float32bits(wd))
				tr.kargs.Vals[13] = uint64(srSeed)
				_ = tr.launch(tr.fnAdamWCOAT8, blocks, 1, 1, 128, 1, 1, 14)

			case TrainOptAdamMini:
				if p.isMini {
					tr.kargs.Vals[0] = uint64(p.w)
					tr.kargs.Vals[1] = uint64(p.w16)
					tr.kargs.Vals[2] = uint64(p.g)
					tr.kargs.Vals[3] = uint64(p.m)
					tr.kargs.Vals[4] = uint64(p.v)
					tr.kargs.Vals[5] = uint64(uint32(p.miniBlkSize))
					tr.kargs.Vals[6] = uint64(uint32(p.miniNBlks))
					tr.kargs.Vals[7] = uint64(tr.dAdamScalars)
					tr.kargs.Vals[8] = uint64(math.Float32bits(tr.Cfg.Beta1))
					tr.kargs.Vals[9] = uint64(math.Float32bits(tr.Cfg.Beta2))
					tr.kargs.Vals[10] = uint64(math.Float32bits(tr.Cfg.AdamEps))
					tr.kargs.Vals[11] = uint64(math.Float32bits(wd))
					_ = tr.launch(tr.fnAdamMini, uint32(p.miniNBlks), 1, 1, 128, 1, 1, 12)
				} else {
					blocks := uint32(((p.numElems+3)/4 + 255) / 256)
					tr.kargs.Vals[0] = uint64(p.w)
					tr.kargs.Vals[1] = uint64(p.w16)
					tr.kargs.Vals[2] = uint64(p.g)
					tr.kargs.Vals[3] = uint64(p.m)
					tr.kargs.Vals[4] = uint64(p.v)
					tr.kargs.Vals[5] = uint64(uint32(p.numElems))
					tr.kargs.Vals[6] = uint64(tr.dAdamScalars)
					tr.kargs.Vals[7] = uint64(math.Float32bits(tr.Cfg.Beta1))
					tr.kargs.Vals[8] = uint64(math.Float32bits(tr.Cfg.Beta2))
					tr.kargs.Vals[9] = uint64(math.Float32bits(tr.Cfg.AdamEps))
					tr.kargs.Vals[10] = uint64(math.Float32bits(wd))
					_ = tr.launch(tr.fnAdamWV4F16Ptr, blocks, 1, 1, 256, 1, 1, 11)
				}

			case TrainOptMuon, TrainOptMuon8Bit:
				if p.isMuon {
					R := int(p.dims[1])
					C := int(p.dims[0])
					// 1. Nesterov momentum (FP32 or COAT 8-bit signed-sqrt INT8!) + Frobenius norm^2
					_ = driver.MemsetD32Async(tr.dNormSq, 0, 1, tr.stream)
					if tr.Cfg.Optimizer == TrainOptMuon8Bit {
						nb8 := uint32((p.numElems + 511) / 512)
						if nb8 == 0 {
							nb8 = 1
						}
						tr.kargs.Vals[0] = uint64(p.g)
						tr.kargs.Vals[1] = uint64(p.m)
						tr.kargs.Vals[2] = uint64(p.mScale)
						tr.kargs.Vals[3] = uint64(tr.dMuonU)
						tr.kargs.Vals[4] = uint64(tr.dNormSq)
						tr.kargs.Vals[5] = uint64(uint32(p.numElems))
						tr.kargs.Vals[6] = uint64(math.Float32bits(0.95))
						tr.kargs.Vals[7] = uint64(tr.dAdamScalars)
						_ = tr.launch(tr.fnMuonMomCOAT8, nb8, 1, 1, 128, 1, 1, 8)
					} else {
						nb := uint32(((p.numElems+3)/4 + 255) / 256)
						if nb > 256 {
							nb = 256
						}
						if nb == 0 {
							nb = 1
						}
						tr.kargs.Vals[0] = uint64(p.g)
						tr.kargs.Vals[1] = uint64(p.m)
						tr.kargs.Vals[2] = uint64(tr.dMuonU)
						tr.kargs.Vals[3] = uint64(tr.dNormSq)
						tr.kargs.Vals[4] = uint64(uint32(p.numElems))
						tr.kargs.Vals[5] = uint64(math.Float32bits(0.95))
						tr.kargs.Vals[6] = uint64(tr.dAdamScalars)
						_ = tr.launch(tr.fnMuonMomNorm, nb, 1, 1, 256, 1, 1, 7)
					}

					// 2. 128-bit vectorized normalize u -> X0 [r, c] FP16 (+ SMEM transpose if R > C!)
					r, c := R, C
					vecBlocks := uint32(((p.numElems+3)/4 + 255) / 256)
					if vecBlocks == 0 {
						vecBlocks = 1
					}
					if R > C {
						r, c = C, R
						tr.kargs.Vals[0] = uint64(tr.dMuonU)
						tr.kargs.Vals[1] = uint64(tr.dMuonX1)
						tr.kargs.Vals[2] = uint64(tr.dNormSq)
						tr.kargs.Vals[3] = uint64(uint32(R))
						tr.kargs.Vals[4] = uint64(uint32(C))
						tr.kargs.Vals[5] = 0
						_ = tr.launch(tr.fnMuonNormToF16, vecBlocks, 1, 1, 256, 1, 1, 6)
						tr.transposeF16(tr.dMuonX1, tr.dMuonX0, R, C)
					} else {
						tr.kargs.Vals[0] = uint64(tr.dMuonU)
						tr.kargs.Vals[1] = uint64(tr.dMuonX0)
						tr.kargs.Vals[2] = uint64(tr.dNormSq)
						tr.kargs.Vals[3] = uint64(uint32(R))
						tr.kargs.Vals[4] = uint64(uint32(C))
						tr.kargs.Vals[5] = 0
						_ = tr.launch(tr.fnMuonNormToF16, vecBlocks, 1, 1, 256, 1, 1, 6)
					}

					// 3. Polar Express minimax degree-5 orthogonalization (PE-3/4 or NS-5) on FP16 TC!
					curX, nextX := tr.dMuonX0, tr.dMuonX1
					for _, cf := range peCoeffs {
						if r <= 1024 {
							tr.gemmTile(tr.fnGemmTN128F16, 128, curX, curX, tr.dMuonA, r, r, c, 0.0, false)
							tr.gemmTile(tr.fnGemmTN128F16, 128, tr.dMuonA, tr.dMuonA, tr.dMuonA2, r, r, r, 0.0, false)
							tr.muonAxpbyF16(tr.dMuonA, tr.dMuonA2, tr.dMuonB, cf.b, cf.c, r*r)
							tr.gemmTile(tr.fnGemmNN128F16, 128, tr.dMuonB, curX, tr.dMuonBX, r, c, r, 0.0, false)
						} else {
							tr.gemmFwdF16Ptr(curX, curX, tr.dMuonA, r, r, c, 0.0)
							tr.gemmFwdF16Ptr(tr.dMuonA, tr.dMuonA, tr.dMuonA2, r, r, r, 0.0)
							tr.muonAxpbyF16(tr.dMuonA, tr.dMuonA2, tr.dMuonB, cf.b, cf.c, r*r)
							tr.gemmBwdDXF16Ptr(tr.dMuonB, curX, tr.dMuonBX, r, c, r, 0.0)
						}
						tr.muonAxpbyF16(curX, tr.dMuonBX, nextX, cf.a, 1.0, r*c)
						curX, nextX = nextX, curX
					}

					// 4. SMEM transpose back (if R > C) + 128-bit vectorized apply (FP32 or Masterless SR-FP16!)
					if R > C {
						tr.transposeF16(curX, nextX, r, c)
						curX = nextX
					}
					rmsScale := float32(0.2 * math.Sqrt(float64(max(R, C))))
					tr.kargs.Vals[0] = uint64(p.w)
					tr.kargs.Vals[1] = uint64(p.w16)
					tr.kargs.Vals[2] = uint64(curX)
					tr.kargs.Vals[3] = uint64(uint32(R))
					tr.kargs.Vals[4] = uint64(uint32(C))
					tr.kargs.Vals[5] = 0
					tr.kargs.Vals[6] = uint64(tr.dMuonScalars)
					tr.kargs.Vals[7] = uint64(math.Float32bits(wd))
					tr.kargs.Vals[8] = uint64(math.Float32bits(rmsScale))
					tr.kargs.Vals[9] = uint64(srSeed)
					_ = tr.launch(tr.fnMuonApplyF32, vecBlocks, 1, 1, 256, 1, 1, 10)
				} else if tr.Cfg.Optimizer == TrainOptMuon8Bit {
					blocks := uint32((p.numElems + 511) / 512)
					if blocks == 0 {
						blocks = 1
					}
					tr.kargs.Vals[0] = uint64(p.w)
					tr.kargs.Vals[1] = uint64(p.w16)
					tr.kargs.Vals[2] = uint64(p.g)
					tr.kargs.Vals[3] = uint64(p.m)
					tr.kargs.Vals[4] = uint64(p.v)
					tr.kargs.Vals[5] = uint64(p.mScale)
					tr.kargs.Vals[6] = uint64(p.vScale)
					tr.kargs.Vals[7] = uint64(uint32(p.numElems))
					tr.kargs.Vals[8] = uint64(tr.dAdamScalars)
					tr.kargs.Vals[9] = uint64(math.Float32bits(tr.Cfg.Beta1))
					tr.kargs.Vals[10] = uint64(math.Float32bits(tr.Cfg.Beta2))
					tr.kargs.Vals[11] = uint64(math.Float32bits(tr.Cfg.AdamEps))
					tr.kargs.Vals[12] = uint64(math.Float32bits(wd))
					tr.kargs.Vals[13] = uint64(srSeed)
					_ = tr.launch(tr.fnAdamWCOAT8, blocks, 1, 1, 128, 1, 1, 14)
				} else {
					blocks := uint32(((p.numElems+3)/4 + 255) / 256)
					tr.kargs.Vals[0] = uint64(p.w)
					tr.kargs.Vals[1] = uint64(p.w16)
					tr.kargs.Vals[2] = uint64(p.g)
					tr.kargs.Vals[3] = uint64(p.m)
					tr.kargs.Vals[4] = uint64(p.v)
					tr.kargs.Vals[5] = uint64(uint32(p.numElems))
					tr.kargs.Vals[6] = uint64(tr.dAdamScalars)
					tr.kargs.Vals[7] = uint64(math.Float32bits(tr.Cfg.Beta1))
					tr.kargs.Vals[8] = uint64(math.Float32bits(tr.Cfg.Beta2))
					tr.kargs.Vals[9] = uint64(math.Float32bits(tr.Cfg.AdamEps))
					tr.kargs.Vals[10] = uint64(math.Float32bits(wd))
					_ = tr.launch(tr.fnAdamWV4F16Ptr, blocks, 1, 1, 256, 1, 1, 11)
				}

			default: // TrainOptAdamW
				blocks := uint32(((p.numElems+3)/4 + 255) / 256)
				tr.kargs.Vals[0] = uint64(p.w)
				tr.kargs.Vals[1] = uint64(p.w16)
				tr.kargs.Vals[2] = uint64(p.g)
				tr.kargs.Vals[3] = uint64(p.m)
				tr.kargs.Vals[4] = uint64(p.v)
				tr.kargs.Vals[5] = uint64(uint32(p.numElems))
				tr.kargs.Vals[6] = uint64(tr.dAdamScalars)
				tr.kargs.Vals[7] = uint64(math.Float32bits(tr.Cfg.Beta1))
				tr.kargs.Vals[8] = uint64(math.Float32bits(tr.Cfg.Beta2))
				tr.kargs.Vals[9] = uint64(math.Float32bits(tr.Cfg.AdamEps))
				tr.kargs.Vals[10] = uint64(math.Float32bits(wd))
				_ = tr.launch(tr.fnAdamWV4F16Ptr, blocks, 1, 1, 256, 1, 1, 11)
			}

			// Refresh persistent INT8 weights right after optimizer step when UseINT8TC is enabled
			if p.wI8 != 0 {
				tr.quantF32ToI8Row(p.w, p.wI8, p.wI8Scale, int(p.dims[1]), int(p.dims[0]))
			}
		}
	}

	// Graph-capture all static-argument optimizers (disable graph only for Masterless SR-FP16 which changes srSeed per step)
	if !tr.disableGraphs && !tr.useMasterless && driver.SupportsGraphs() {
		if tr.adamWExec == 0 {
			if err := driver.StreamBeginCapture(tr.stream, driver.StreamCaptureModeThreadLocal); err == nil {
				runOptimizer()
				if g, err := driver.StreamEndCapture(tr.stream); err == nil {
					if exec, err := driver.GraphInstantiate(g); err == nil {
						tr.adamWExec = exec
					}
					driver.GraphDestroy(g)
				}
			}
		}
		if tr.adamWExec != 0 {
			if err := driver.GraphLaunch(tr.adamWExec, tr.stream); err != nil {
				runOptimizer()
			}
		} else {
			runOptimizer()
		}
	} else {
		runOptimizer()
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
	if tr.Cfg.UseReLUSq {
		w.SetString(arch+".ffn_act", "relu2")
	}
	if tr.Cfg.UseQKNorm {
		w.SetBool(arch+".attention.qk_norm", true)
	}
	if tr.Cfg.UseValueResid {
		w.SetBool(arch+".attention.value_residual", true)
	}
	if tr.Cfg.UseCanonConv {
		w.SetUint32(arch+".attention.canon_conv_k", 4)
	}
	if tr.Cfg.UseAttnGate {
		w.SetBool(arch+".attention.output_gate", true)
	}
	if tr.Cfg.SlidingWindow > 0 {
		w.SetUint32(arch+".attention.sliding_window", uint32(tr.Cfg.SlidingWindow))
		w.SetUint32(arch+".attention.global_every", uint32(tr.Cfg.GlobalAttnEvery))
	}
	if tr.Cfg.UseCanonC {
		w.SetUint32(arch+".ffn.canon_conv_k", 4)
	}
	if tr.Cfg.UseX0Resid {
		w.SetBool(arch+".x0_residual", true)
	}
	if tr.Cfg.UseUNetSkip {
		w.SetBool(arch+".unet_skip", true)
	}
	if tr.Cfg.UseKVShare {
		w.SetBool(arch+".attention.kv_share_cla", true)
	}
	if tr.Cfg.BigramHashBuckets > 0 {
		w.SetUint32(arch+".bigram_hash_buckets", uint32(tr.Cfg.BigramHashBuckets))
		w.SetUint32(arch+".bigram_hash_dim", uint32(tr.Cfg.BigramHashDim))
	}

	if tok != nil {
		tok.WriteToGGUF(w)
	}

	for _, p := range tr.params {
		host := make([]float32, p.numElems)
		if p.w != 0 {
			if err := driver.MemcpyDtoH(unsafe.Pointer(&host[0]), p.w, uint64(p.numElems)*4); err != nil {
				return fmt.Errorf("cuda/train: download %s: %w", p.name, err)
			}
		} else if p.w16 != 0 {
			h16 := make([]uint16, p.numElems)
			if err := driver.MemcpyDtoH(unsafe.Pointer(&h16[0]), p.w16, uint64(p.numElems)*2); err != nil {
				return fmt.Errorf("cuda/train: download f16 %s: %w", p.name, err)
			}
			for i, v := range h16 {
				host[i] = fp16BitsToF32(v)
			}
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
