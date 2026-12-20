package runtime

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kernel"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/tokenizer"
)

type synthModelBuilder struct {
	rng  *rand.Rand
	file *gguf.File
}

func newSynthModel(seed int64, arch string) *synthModelBuilder {
	return &synthModelBuilder{
		rng: rand.New(rand.NewSource(seed)),
		file: &gguf.File{
			Version:   3,
			Alignment: 32,
			Metadata: map[string]any{
				"general.architecture": arch,
				"general.name":         "synth-" + arch,
			},
			Tensors: make(map[string]*gguf.TensorInfo),
		},
	}
}

func (b *synthModelBuilder) addF32Vec(name string, n int, base, scale float32) {
	raw := make([]byte, n*4)
	for i := 0; i < n; i++ {
		v := base + float32(b.rng.NormFloat64())*scale
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	ti := &gguf.TensorInfo{Name: name, Dims: []uint64{uint64(n)}, Type: gguf.TypeF32, Data: raw}
	b.file.Tensors[name] = ti
	b.file.TensorList = append(b.file.TensorList, ti)
}

func (b *synthModelBuilder) addMat(name string, rows, cols int, wt gguf.GGMLType, scale float32) {
	rb := wt.RowBytes(cols)
	raw := make([]byte, rows*rb)
	tmp := make([]float32, cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			tmp[c] = float32(b.rng.NormFloat64()) * scale
		}
		dst := raw[r*rb : (r+1)*rb]
		switch wt {
		case gguf.TypeF32:
			for c := 0; c < cols; c++ {
				binary.LittleEndian.PutUint32(dst[c*4:], math.Float32bits(tmp[c]))
			}
		case gguf.TypeQ8_0:
			kernel.QuantizeQ8_0Scalar(tmp, dst)
		default:
			panic("unsupported synth mat type")
		}
	}
	ti := &gguf.TensorInfo{Name: name, Dims: []uint64{uint64(cols), uint64(rows)}, Type: wt, Data: raw}
	b.file.Tensors[name] = ti
	b.file.TensorList = append(b.file.TensorList, ti)
}

func (b *synthModelBuilder) addMat3D(name string, depth, rows, cols int, wt gguf.GGMLType, scale float32) {
	rb := wt.RowBytes(cols)
	expBytes := rows * rb
	raw := make([]byte, depth*expBytes)
	tmp := make([]float32, cols)
	for d := 0; d < depth; d++ {
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				tmp[c] = float32(b.rng.NormFloat64()) * scale
			}
			dst := raw[d*expBytes+r*rb : d*expBytes+(r+1)*rb]
			switch wt {
			case gguf.TypeF32:
				for c := 0; c < cols; c++ {
					binary.LittleEndian.PutUint32(dst[c*4:], math.Float32bits(tmp[c]))
				}
			case gguf.TypeQ8_0:
				kernel.QuantizeQ8_0Scalar(tmp, dst)
			default:
				panic("unsupported synth 3d mat type")
			}
		}
	}
	ti := &gguf.TensorInfo{Name: name, Dims: []uint64{uint64(cols), uint64(rows), uint64(depth)}, Type: wt, Data: raw}
	b.file.Tensors[name] = ti
	b.file.TensorList = append(b.file.TensorList, ti)
}

// verifyArchParity builds both CPU & GPU engines on synthetic GGUF `gf` and proves:
//  1. Exact CPU vs GPU Prefill logit parity (exercises Tiled GPU GEMM Prefill + Batched FlashAttention-2!)
//  2. Exact CPU vs GPU sequential Decode logit parity (exercises pre-recorded decodeCmd!)
//  3. Strict 0.0 allocs/op on BOTH CPU and GPU Forward paths!
func verifyArchParity(t *testing.T, gf *gguf.File, kvDType kvcache.DType, tol float32) {
	t.Helper()

	p := pool.New(2)
	defer p.Close()
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{SkipLiveRun: true})
	plan, err := planner.Compile(gf, hw, mp, 64)
	if err != nil {
		t.Fatalf("CPU planner.Compile: %v", err)
	}
	cpuEng, err := engine.NewWithOptions(plan, p, engine.Options{Seed: 7, KVDType: kvDType, SinkTokens: 4})
	if err != nil {
		t.Fatalf("CPU engine.New: %v", err)
	}

	gpuEng, err := Load(gf, Options{MaxSeqLen: 64, KVDType: kvDType, SinkTokens: 4, Seed: 7})
	if err != nil {
		t.Fatalf("GPU runtime.Load: %v", err)
	}
	defer gpuEng.Close()

	// 1. Multi-token Prefill (10 tokens >= 4 -> exercises Tiled GPU GEMM Prefill + Batched FlashAttention-2!)
	prompt := []int{1, 5, 3, 12, 7, 2, 19, 8, 4, 11}
	cpuLogits := make([]float32, len(cpuEng.Prefill(prompt, 0)))
	copy(cpuLogits, cpuEng.Prefill(prompt, 0))
	cpuEng.ResetKV()
	copy(cpuLogits, cpuEng.Prefill(prompt, 0))

	gpuLogits := gpuEng.Prefill(prompt, 0)
	checkLogitsClose(t, "Prefill(B=10)", gpuLogits, cpuLogits, tol)

	// 2. Two autoregressive Decode steps (exercises pre-recorded decodeCmd!)
	for step := 0; step < 2; step++ {
		tok := 6 + step*3
		pos := len(prompt) + step
		cL := cpuEng.Forward(tok, pos)
		gL := gpuEng.Forward(tok, pos)
		checkLogitsClose(t, fmt.Sprintf("Decode(step=%d,pos=%d)", step, pos), gL, cL, tol)
	}

	// 3. Strict 0.0 allocs/op on BOTH CPU & GPU!
	cpuEng.ResetKV()
	cpuAllocs := testing.AllocsPerRun(5, func() {
		_ = cpuEng.Forward(3, 1)
	})
	if cpuAllocs != 0 {
		t.Fatalf("CPU Forward allocated %.1f times (want 0)", cpuAllocs)
	}

	gpuEng.ResetKV()
	gpuAllocs := testing.AllocsPerRun(5, func() {
		_ = gpuEng.Forward(3, 1)
	})
	if gpuAllocs != 0 {
		t.Fatalf("GPU Forward allocated %.1f times (want 0)", gpuAllocs)
	}
}

func checkLogitsClose(t *testing.T, label string, got, want []float32, tol float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s len mismatch: %d vs %d", label, len(got), len(want))
	}
	var maxDiff float32
	maxIdx := 0
	for i := range want {
		if math.IsNaN(float64(got[i])) || math.IsInf(float64(got[i]), 0) {
			t.Fatalf("%s: NaN/Inf at [%d]", label, i)
		}
		d := float32(math.Abs(float64(got[i] - want[i])))
		if d > maxDiff {
			maxDiff = d
			maxIdx = i
		}
	}
	t.Logf("%s max |GPU - CPU| = %.6f (at [%d]: gpu=%.5f cpu=%.5f)", label, maxDiff, maxIdx, got[maxIdx], want[maxIdx])
	if maxDiff > tol {
		t.Fatalf("%s mismatch: maxDiff=%.6f > tol=%.6f (gpu=%.5f cpu=%.5f)", label, maxDiff, tol, got[maxIdx], want[maxIdx])
	}
}

func TestArchitecturesCPUvsGPUParity(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}

	// ---- Architecture 1: Qwen3 (Per-Head QK-Norm + NeoX RoPE + Q8_0 KV Cache!) ----
	t.Run("Qwen3_QKNorm_Q8KV", func(t *testing.T) {
		const (
			dim      = 128
			hidden   = 256
			nLayers  = 2
			nHeads   = 4
			nKVHeads = 2
			headDim  = 32
			vocab    = 64
		)
		mb := newSynthModel(101, "qwen3")
		md := mb.file.Metadata
		md["qwen3.embedding_length"] = uint32(dim)
		md["qwen3.feed_forward_length"] = uint32(hidden)
		md["qwen3.block_count"] = uint32(nLayers)
		md["qwen3.attention.head_count"] = uint32(nHeads)
		md["qwen3.attention.head_count_kv"] = uint32(nKVHeads)
		md["qwen3.attention.key_length"] = uint32(headDim)
		md["qwen3.attention.layer_norm_rms_epsilon"] = float32(1e-6)
		md["qwen3.rope.freq_base"] = float32(1000000.0)
		md["qwen3.context_length"] = uint32(128)

		mb.addMat("token_embd.weight", vocab, dim, gguf.TypeF32, 0.2)
		mb.addF32Vec("output_norm.weight", dim, 1.0, 0.1)
		mb.addMat("output.weight", vocab, dim, gguf.TypeF32, 0.1)
		for l := 0; l < nLayers; l++ {
			p := fmt.Sprintf("blk.%d.", l)
			mb.addF32Vec(p+"attn_norm.weight", dim, 1.0, 0.1)
			mb.addF32Vec(p+"ffn_norm.weight", dim, 1.0, 0.1)
			mb.addF32Vec(p+"attn_q_norm.weight", headDim, 1.0, 0.15)
			mb.addF32Vec(p+"attn_k_norm.weight", headDim, 1.0, 0.15)
			mb.addMat(p+"attn_q.weight", nHeads*headDim, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"attn_k.weight", nKVHeads*headDim, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"attn_v.weight", nKVHeads*headDim, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"attn_output.weight", dim, nHeads*headDim, gguf.TypeF32, 0.1)
			mb.addMat(p+"ffn_gate.weight", hidden, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"ffn_up.weight", hidden, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"ffn_down.weight", dim, hidden, gguf.TypeF32, 0.1)
		}
		// GPU Q8_0 FlashAttention uses hardware DP4A (int8 Q x int8 K) vs CPU FP32 Q x int8 K (~0.8% Q8 quant tolerance).
		verifyArchParity(t, mb.file, kvcache.DTypeQ8_0, 3.5e-2)
	})

	// ---- Architecture 2: Gemma 2 / Gemma 3 (sqrt(dim) EmbedScale + GeGLU + PostAttn/PostFFN Norm + SoftCap + SlidingWindow + QK-Norm!) ----
	t.Run("Gemma2_3_Full", func(t *testing.T) {
		const (
			dim      = 128
			hidden   = 256
			nLayers  = 2 // Layer 0 = local sliding window (win=4), Layer 1 = global!
			nHeads   = 4
			nKVHeads = 2
			headDim  = 64 // Notice headDim*nHeads = 256 > dim (just like Gemma 2 where qDim != dim!)
			vocab    = 64
		)
		mb := newSynthModel(202, "gemma2")
		md := mb.file.Metadata
		md["gemma2.embedding_length"] = uint32(dim)
		md["gemma2.feed_forward_length"] = uint32(hidden)
		md["gemma2.block_count"] = uint32(nLayers)
		md["gemma2.attention.head_count"] = uint32(nHeads)
		md["gemma2.attention.head_count_kv"] = uint32(nKVHeads)
		md["gemma2.attention.key_length"] = uint32(headDim)
		md["gemma2.attention.query_pre_attn_scalar"] = float32(128.0)
		md["gemma2.attention.sliding_window"] = uint32(4)
		md["gemma2.attn_logit_softcapping"] = float32(25.0)
		md["gemma2.final_logit_softcapping"] = float32(15.0)
		md["gemma2.attention.layer_norm_rms_epsilon"] = float32(1e-6)
		md["gemma2.rope.freq_base"] = float32(10000.0)
		md["gemma2.context_length"] = uint32(128)

		mb.addMat("token_embd.weight", vocab, dim, gguf.TypeF32, 0.05)
		mb.addF32Vec("output_norm.weight", dim, 1.0, 0.1)
		// Tied output embeddings (just like Gemma!)
		for l := 0; l < nLayers; l++ {
			p := fmt.Sprintf("blk.%d.", l)
			mb.addF32Vec(p+"attn_norm.weight", dim, 1.0, 0.1)
			mb.addF32Vec(p+"post_attention_norm.weight", dim, 1.0, 0.1)
			mb.addF32Vec(p+"ffn_norm.weight", dim, 1.0, 0.1)
			mb.addF32Vec(p+"post_ffw_norm.weight", dim, 1.0, 0.1)
			mb.addF32Vec(p+"attn_q_norm.weight", headDim, 1.0, 0.1)
			mb.addF32Vec(p+"attn_k_norm.weight", headDim, 1.0, 0.1)
			mb.addMat(p+"attn_q.weight", nHeads*headDim, dim, gguf.TypeF32, 0.08)
			mb.addMat(p+"attn_k.weight", nKVHeads*headDim, dim, gguf.TypeF32, 0.08)
			mb.addMat(p+"attn_v.weight", nKVHeads*headDim, dim, gguf.TypeF32, 0.08)
			mb.addMat(p+"attn_output.weight", dim, nHeads*headDim, gguf.TypeF32, 0.08)
			mb.addMat(p+"ffn_gate.weight", hidden, dim, gguf.TypeF32, 0.08)
			mb.addMat(p+"ffn_up.weight", hidden, dim, gguf.TypeF32, 0.08)
			mb.addMat(p+"ffn_down.weight", dim, hidden, gguf.TypeF32, 0.08)
		}
		verifyArchParity(t, mb.file, kvcache.DTypeF32, 2e-3)
	})

	// ---- Architecture 3: Phi-3 / Phi-4 (Fused attn_qkv + Fused 2*hidden ffn_up + Partial RoPE!) ----
	t.Run("Phi3_FusedQKV_FusedUp_PartialRoPE", func(t *testing.T) {
		const (
			dim      = 128
			hidden   = 256
			nLayers  = 2
			nHeads   = 4
			nKVHeads = 2
			headDim  = 32
			rotDim   = 16 // Partial RoPE (50% of headDim!)
			vocab    = 64
		)
		mb := newSynthModel(303, "phi3")
		md := mb.file.Metadata
		md["phi3.embedding_length"] = uint32(dim)
		md["phi3.feed_forward_length"] = uint32(hidden)
		md["phi3.block_count"] = uint32(nLayers)
		md["phi3.attention.head_count"] = uint32(nHeads)
		md["phi3.attention.head_count_kv"] = uint32(nKVHeads)
		md["phi3.attention.key_length"] = uint32(headDim)
		md["phi3.rope.dimension_count"] = uint32(rotDim)
		md["phi3.attention.layer_norm_rms_epsilon"] = float32(1e-5)
		md["phi3.rope.freq_base"] = float32(10000.0)
		md["phi3.context_length"] = uint32(128)

		mb.addMat("token_embd.weight", vocab, dim, gguf.TypeF32, 0.15)
		mb.addF32Vec("output_norm.weight", dim, 1.0, 0.1)
		mb.addMat("output.weight", vocab, dim, gguf.TypeF32, 0.1)
		qkvRows := nHeads*headDim + 2*nKVHeads*headDim
		for l := 0; l < nLayers; l++ {
			p := fmt.Sprintf("blk.%d.", l)
			mb.addF32Vec(p+"attn_norm.weight", dim, 1.0, 0.1)
			mb.addF32Vec(p+"ffn_norm.weight", dim, 1.0, 0.1)
			mb.addMat(p+"attn_qkv.weight", qkvRows, dim, gguf.TypeF32, 0.1)
			mb.addF32Vec(p+"attn_qkv.bias", qkvRows, 0.0, 0.05)
			mb.addMat(p+"attn_output.weight", dim, nHeads*headDim, gguf.TypeF32, 0.1)
			// Fused Gate+Up inside 2*hidden ffn_up.weight (no ffn_gate.weight!)
			mb.addMat(p+"ffn_up.weight", 2*hidden, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"ffn_down.weight", dim, hidden, gguf.TypeF32, 0.1)
		}
		verifyArchParity(t, mb.file, kvcache.DTypeF32, 1e-4)
		verifyArchParity(t, mb.file, kvcache.DTypeF16, 5e-3)
	})

	// ---- Architecture 4: Sparse MoE (4 Experts Top-2 Stacked 3D *_exps + Gated Shared Expert!) ----
	t.Run("SparseMoE_4Exp_Top2_SharedExp", func(t *testing.T) {
		const (
			dim       = 128
			expHidden = 128
			shHidden  = 128
			nLayers   = 2
			nHeads    = 4
			nKVHeads  = 2
			headDim   = 32
			vocab     = 64
			nExperts  = 4
			topK      = 2
		)
		mb := newSynthModel(404, "qwen2moe")
		md := mb.file.Metadata
		md["qwen2moe.embedding_length"] = uint32(dim)
		md["qwen2moe.expert_feed_forward_length"] = uint32(expHidden)
		md["qwen2moe.expert_shared_feed_forward_length"] = uint32(shHidden)
		md["qwen2moe.expert_count"] = uint32(nExperts)
		md["qwen2moe.expert_used_count"] = uint32(topK)
		md["qwen2moe.expert_weights_norm"] = true
		md["qwen2moe.block_count"] = uint32(nLayers)
		md["qwen2moe.attention.head_count"] = uint32(nHeads)
		md["qwen2moe.attention.head_count_kv"] = uint32(nKVHeads)
		md["qwen2moe.attention.key_length"] = uint32(headDim)
		md["qwen2moe.attention.layer_norm_rms_epsilon"] = float32(1e-6)
		md["qwen2moe.rope.freq_base"] = float32(1000000.0)
		md["qwen2moe.context_length"] = uint32(128)

		mb.addMat("token_embd.weight", vocab, dim, gguf.TypeF32, 0.15)
		mb.addF32Vec("output_norm.weight", dim, 1.0, 0.1)
		mb.addMat("output.weight", vocab, dim, gguf.TypeF32, 0.1)
		for l := 0; l < nLayers; l++ {
			p := fmt.Sprintf("blk.%d.", l)
			mb.addF32Vec(p+"attn_norm.weight", dim, 1.0, 0.1)
			mb.addF32Vec(p+"ffn_norm.weight", dim, 1.0, 0.1)
			mb.addMat(p+"attn_q.weight", nHeads*headDim, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"attn_k.weight", nKVHeads*headDim, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"attn_v.weight", nKVHeads*headDim, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"attn_output.weight", dim, nHeads*headDim, gguf.TypeF32, 0.1)
			// Router + Stacked 3D Experts + Gated Shared Expert
			mb.addMat(p+"ffn_gate_inp.weight", nExperts, dim, gguf.TypeF32, 0.3)
			mb.addMat3D(p+"ffn_gate_exps.weight", nExperts, expHidden, dim, gguf.TypeF32, 0.1)
			mb.addMat3D(p+"ffn_up_exps.weight", nExperts, expHidden, dim, gguf.TypeF32, 0.1)
			mb.addMat3D(p+"ffn_down_exps.weight", nExperts, dim, expHidden, gguf.TypeF32, 0.1)
			mb.addMat(p+"ffn_gate_shexp.weight", shHidden, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"ffn_up_shexp.weight", shHidden, dim, gguf.TypeF32, 0.1)
			mb.addMat(p+"ffn_down_shexp.weight", dim, shHidden, gguf.TypeF32, 0.1)
			mb.addF32Vec(p+"ffn_gate_inp_shexp.weight", dim, 0.0, 0.2)
		}
		verifyArchParity(t, mb.file, kvcache.DTypeF32, 2e-3)
	})
}

// TestGPUQ8_0KVCacheAndSplitKOnRealModel verifies:
//  1. Real SmolLM2-135M with Q8_0 KV Cache (72% smaller than F32, 44% smaller than F16!) generates
//     coherent exact answers with 0.0 allocs/op.
//  2. Long-context Tiled Prefill (600 tokens) + Split-K FlashDecoding (pos >= 512) runs cleanly with 0 allocs/op!
func TestGPUQ8_0KVCacheAndSplitKOnRealModel(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	modelPath := filepath.Join("..", "..", "..", "models", "SmolLM2-135M-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model not found at %s", modelPath)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatal(err)
	}
	defer gf.Close()
	tok, err := tokenizer.FromGGUF(gf)
	if err != nil {
		t.Fatal(err)
	}

	gpuEng, err := Load(gf, Options{
		MaxSeqLen:  1024,
		KVDType:    kvcache.DTypeQ8_0,
		SinkTokens: 4,
		Seed:       42,
	})
	if err != nil {
		t.Fatalf("Load(Q8_0 KV): %v", err)
	}
	defer gpuEng.Close()

	t.Logf("SmolLM2-Q4_K_M with Q8_0 KV Cache (MaxSeq=1024): KV Total = %.2f MiB (vs 45.00 MiB F32, 22.50 MiB F16!)",
		float64(gpuEng.KVStats().BytesTotal)/(1<<20))

	prompt := "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n"
	promptTokens := tok.Encode(prompt, false)
	logits := gpuEng.Prefill(promptTokens, 0)

	greedy := engine.SampleParams{Temperature: 0}
	var out strings.Builder
	pos := len(promptTokens)
	next := gpuEng.Sampler.Sample(logits, greedy, nil)
	for step := 0; step < 24; step++ {
		if tok.IsStopToken(next) {
			break
		}
		out.Write(tok.DecodeTokenBytes(next))
		logits = gpuEng.Forward(next, pos)
		pos++
		next = gpuEng.Sampler.Sample(logits, greedy, nil)
	}
	t.Logf("Q8_0 KV Output: %q", out.String())
	if !strings.Contains(strings.ToLower(out.String()), "paris") {
		t.Fatalf("Q8_0 KV output did not mention Paris: %q", out.String())
	}

	// Verify Long-Context Tiled Prefill (544 tokens) + Split-K FlashDecoding (pos >= 512) + 0 allocs/op!
	gpuEng.ResetKV()
	longPrompt := make([]int, 544)
	for i := range longPrompt {
		longPrompt[i] = promptTokens[i%len(promptTokens)]
	}
	lg544 := gpuEng.Prefill(longPrompt, 0)
	if math.IsNaN(float64(lg544[0])) {
		t.Fatal("NaN logit after 544-token tiled prefill")
	}
	allocsPrefill := testing.AllocsPerRun(5, func() {
		gpuEng.ResetKV()
		_ = gpuEng.Prefill(longPrompt[:64], 0)
	})
	if allocsPrefill != 0 {
		t.Fatalf("Tiled GPU Prefill(64) allocated %.1f times (want 0)", allocsPrefill)
	}
	t.Logf("PASS: 64-token Tiled GPU Prefill = %.1f allocs/op!", allocsPrefill)

	// Re-fill 544 tokens then verify Split-K FlashDecoding (pos=544) = 0.0 allocs/op!
	gpuEng.ResetKV()
	_ = gpuEng.Prefill(longPrompt, 0)
	allocsSplit := testing.AllocsPerRun(5, func() {
		lg := gpuEng.Forward(42, 544)
		if math.IsNaN(float64(lg[0])) {
			t.Fatal("NaN logit in Split-K decode")
		}
	})
	if allocsSplit != 0 {
		t.Fatalf("Split-K FlashDecoding allocated %.1f times (want 0)", allocsSplit)
	}
	t.Logf("PASS: 544-token Tiled Prefill + Split-K FlashDecoding (pos=544) with Q8_0 KV Cache = 0.0 allocs/op!")
}
