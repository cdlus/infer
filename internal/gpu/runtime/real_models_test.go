package runtime

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/kvcache"
	"github.com/cdlus/infer/internal/modelprobe"
	"github.com/cdlus/infer/internal/planner"
	"github.com/cdlus/infer/internal/pool"
	"github.com/cdlus/infer/internal/tokenizer"
)

// TestRealSOTAModelsParityAndZeroAlloc verifies end-to-end CPU-vs-GPU numerical logit parity,
// Batched Tiled Prefill vs Step-by-Step Decode parity, and strict 0 B/op, 0 allocs/op on GPU
// across real multi-hundred-MiB / 1+ GiB SOTA models (Qwen3-0.6B, Gemma-3-1B IQ4_XS, Liquid AI LFM3-1.7B).
func TestRealSOTAModelsParityAndZeroAlloc(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}

	models := []struct {
		name      string
		file      string
		prompt    string
		minCosine float64 // Minimum cosine similarity between CPU F32/Q8 and GPU DP4A logits
	}{
		{
			name:      "Qwen3-0.6B-Q8_0",
			file:      "Qwen3-0.6B-Q8_0.gguf",
			prompt:    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
			minCosine: 0.995,
		},
		{
			name:      "Gemma-3-1B-IT-IQ4_XS",
			file:      "gemma-3-1b-it-IQ4_XS.gguf",
			prompt:    "<start_of_turn>user\nWhat is the capital of France?<end_of_turn>\n<start_of_turn>model\n",
			minCosine: 0.995,
		},
		{
			name:      "LiquidAI-LFM3-1.7B-Q4_K_M",
			file:      "LFM3-1.7B-Q4_K_M.gguf",
			prompt:    "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
			minCosine: 0.995,
		},
	}

	p := pool.New(4)
	defer p.Close()
	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true, MaxThreads: 4})

	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			modelPath := filepath.Join("..", "..", "..", "models", tc.file)
			if _, err := os.Stat(modelPath); err != nil {
				t.Skipf("model not downloaded: %s", tc.file)
			}
			gf, err := gguf.Open(modelPath)
			if err != nil {
				t.Fatalf("gguf.Open: %v", err)
			}
			defer gf.Close()

			tok, err := tokenizer.FromGGUF(gf)
			if err != nil {
				t.Fatalf("tokenizer: %v", err)
			}
			ids := tok.Encode(tc.prompt, true)
			if len(ids) < 6 {
				t.Fatalf("prompt encoded too short: %v", ids)
			}

			// 1. CPU reference forward pass (analytic skip-live probe for fast test startup)
			mp := modelprobe.Analyze(gf, hw, p, modelprobe.Options{SkipLiveRun: true})
			plan, err := planner.Compile(gf, hw, mp, 256)
			if err != nil {
				t.Fatalf("planner.Compile: %v", err)
			}
			cpuEng, err := engine.NewWithOptions(plan, p, engine.Options{Seed: 42, KVDType: kvcache.DTypeF32})
			if err != nil {
				t.Fatalf("engine.New: %v", err)
			}
			rawCPU := cpuEng.Prefill(ids, 0)
			cpuLogits := make([]float32, len(rawCPU))
			copy(cpuLogits, rawCPU)

			// 2. GPU runtime with Q8_0 KV Cache + Multi-Window SSBO + Sharded Embed/LMHead
			gpuEng, err := Load(gf, Options{MaxSeqLen: 256, KVDType: kvcache.DTypeQ8_0, Seed: 42})
			if err != nil {
				t.Fatalf("gpu Load: %v", err)
			}
			defer gpuEng.Close()

			// 2a. Batched Tiled Prefill logits
			gpuEng.ResetKV()
			gpuTiledLogits := make([]float32, gpuEng.VocabSize)
			copy(gpuTiledLogits, gpuEng.Prefill(ids, 0))

			// 2b. Step-by-step pre-recorded decodeCmd logits (exercises ShortConvStep + Sharded Embed + Multi-Window!)
			gpuEng.ResetKV()
			var stepLast []float32
			for pos, id := range ids {
				stepLast = gpuEng.Forward(id, pos)
			}
			gpuStepLogits := make([]float32, gpuEng.VocabSize)
			copy(gpuStepLogits, stepLast)

			cosCPUvsStep, topCPU, topStep := logitStats(cpuLogits, gpuStepLogits)
			cosStepvsTiled, _, topTiled := logitStats(gpuStepLogits, gpuTiledLogits)

			t.Logf("%s: windows=%d embShards=%d kvLayers=%d/%d | CPU vs GPU-Step cos=%.6f (top=%d vs %d) | GPU-Step vs GPU-Tiled cos=%.6f (top=%d)",
				tc.name, len(gpuEng.weightWins), len(gpuEng.embShards), gpuEng.kvLayers, gpuEng.NLayers,
				cosCPUvsStep, topCPU, topStep, cosStepvsTiled, topTiled)

			if cosCPUvsStep < tc.minCosine {
				t.Fatalf("CPU vs GPU-Step cosine %.6f < %.6f (topCPU=%d topGPU=%d)", cosCPUvsStep, tc.minCosine, topCPU, topStep)
			}
			if cosStepvsTiled < 0.998 {
				t.Fatalf("GPU-Step vs GPU-Tiled cosine %.6f < 0.998 (topStep=%d topTiled=%d)", cosStepvsTiled, topStep, topTiled)
			}
			if topCPU != topStep || topStep != topTiled {
				t.Fatalf("top-1 token mismatch: CPU=%d GPU-Step=%d GPU-Tiled=%d", topCPU, topStep, topTiled)
			}

			// 3. Strict 0-allocation proof on Prefill & Forward via testing.AllocsPerRun!
			allocs := testing.AllocsPerRun(1, func() {
				gpuEng.ResetKV()
				_ = gpuEng.Prefill(ids, 0)
				next := gpuEng.Sampler.Sample(gpuEng.logits, engine.SampleParams{Temperature: 0}, nil)
				for s := 0; s < 8; s++ {
					_ = gpuEng.Forward(next, len(ids)+s)
					next = gpuEng.Sampler.Sample(gpuEng.logits, engine.SampleParams{Temperature: 0}, nil)
				}
			})
			if allocs != 0 {
				t.Fatalf("%s runtime hot path allocated: %.0f allocs/run", tc.name, allocs)
			}
			t.Logf("%s: STRICT 0-ALLOC VERIFIED (0 allocs/run across Prefill + 8x Forward)!", tc.name)
		})
	}
}

func logitStats(a, b []float32) (cos float64, topA, topB int) {
	var dot, na, nb float64
	maxA, maxB := float32(-1e30), float32(-1e30)
	for i := range a {
		va, vb := a[i], b[i]
		if va > maxA {
			maxA = va
			topA = i
		}
		if vb > maxB {
			maxB = vb
			topB = i
		}
		dot += float64(va) * float64(vb)
		na += float64(va) * float64(va)
		nb += float64(vb) * float64(vb)
	}
	if na > 0 && nb > 0 {
		cos = dot / (math.Sqrt(na) * math.Sqrt(nb))
	}
	return cos, topA, topB
}
