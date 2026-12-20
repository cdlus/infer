package runtime_test

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/gguf"
	gpuruntime "github.com/cdlus/infer/internal/gpu/runtime"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/kvcache"
)

func TestGPUArgMaxAndAutonomousBurstDecodeParityAndZeroAlloc(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan unavailable")
	}
	modelPath := filepath.Join("..", "..", "..", "models", "SmolLM2-135M-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skipf("model not present: %v", err)
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	eng, err := gpuruntime.Load(gf, gpuruntime.Options{
		MaxSeqLen: 512,
		KVDType:   kvcache.DTypeQ8_0,
		Seed:      42,
	})
	if err != nil {
		t.Fatalf("gpuruntime.Load: %v", err)
	}
	defer eng.Close()

	prompt := []int{1, 9690, 198, 2683, 359, 253, 5356, 5633, 2}
	greedy := engine.SampleParams{Temperature: 0}
	const genSteps = 20

	// 1. Reference: CPU ArgMax step-by-step via Forward()
	eng.ResetKV()
	logits := eng.Prefill(prompt, 0)
	firstTok := eng.Sampler.Sample(logits, greedy, nil)
	ref := make([]int, genSteps)
	tok := firstTok
	for s := 0; s < genSteps; s++ {
		logits = eng.Forward(tok, len(prompt)+s)
		tok = eng.Sampler.Sample(logits, greedy, nil)
		ref[s] = tok
	}

	// 2. Single-step ForwardArgMaxGPU()
	eng.ResetKV()
	logits = eng.Prefill(prompt, 0)
	firstTok2 := eng.Sampler.Sample(logits, greedy, nil)
	if firstTok2 != firstTok {
		t.Fatalf("prefill mismatch: %d vs %d", firstTok2, firstTok)
	}
	tok = firstTok2
	for s := 0; s < genSteps; s++ {
		tok = eng.ForwardArgMaxGPU(tok, len(prompt)+s)
		if tok != ref[s] {
			t.Fatalf("ForwardArgMaxGPU mismatch at step %d: got %d, want %d", s, tok, ref[s])
		}
	}

	// 3. Autonomous 8-token Burst DecodeGreedyBurstGPU() (2 full 8-tok bursts + 4 tail steps!)
	eng.ResetKV()
	logits = eng.Prefill(prompt, 0)
	firstTok3 := eng.Sampler.Sample(logits, greedy, nil)
	burstOut := make([]int, genSteps)
	nGot, finalPos := eng.DecodeGreedyBurstGPU(firstTok3, len(prompt), genSteps, nil, burstOut)
	if nGot != genSteps || finalPos != len(prompt)+genSteps {
		t.Fatalf("burst count/pos mismatch: got (%d, %d), want (%d, %d)", nGot, finalPos, genSteps, len(prompt)+genSteps)
	}
	for s := 0; s < genSteps; s++ {
		if burstOut[s] != ref[s] {
			t.Fatalf("DecodeGreedyBurstGPU mismatch at step %d: got %d, want %d", s, burstOut[s], ref[s])
		}
	}

	// 4. Strict 0-allocation proof on ForwardArgMaxGPU + DecodeGreedyBurstGPU!
	allocsSingle := testing.AllocsPerRun(5, func() {
		_ = eng.ForwardArgMaxGPU(100, 16)
	})
	if allocsSingle != 0 {
		t.Fatalf("ForwardArgMaxGPU allocated %.1f allocs/op (want 0)", allocsSingle)
	}
	allocsBurst := testing.AllocsPerRun(2, func() {
		_, _ = eng.DecodeGreedyBurstGPU(100, 16, 16, nil, burstOut)
	})
	if allocsBurst != 0 {
		t.Fatalf("DecodeGreedyBurstGPU allocated %.1f allocs/op (want 0)", allocsBurst)
	}
	t.Logf("PASS: 100%% bit-exact 20-token parity across Forward/ForwardArgMaxGPU/DecodeGreedyBurstGPU (0 allocs/op)!")
}
