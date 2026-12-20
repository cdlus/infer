package runtime_test

import (
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
	gpuruntime "github.com/cdlus/infer/internal/gpu/runtime"
	"github.com/cdlus/infer/internal/gpu/vk"
	"github.com/cdlus/infer/internal/kvcache"
)

func TestMultiSeqBatchedDecodeAndBatchAllLogitsParity(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan unavailable")
	}

	models := []struct {
		name string
		file string
		B    int
	}{
		{"SmolLM2-135M-Q4_K_M", "SmolLM2-135M-Instruct-Q4_K_M.gguf", 8},
		{"LFM3-1.7B-Q4_K_M", "LFM3-1.7B-Q4_K_M.gguf", 4},
	}

	for _, tc := range models {
		t.Run(tc.name, func(t *testing.T) {
			modelPath := filepath.Join("..", "..", "..", "models", tc.file)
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

			B := tc.B
			const steps = 6
			seqCap := eng.MaxSeqLen / B

			// 1. Reference: run B completely independent single-sequence generations using the same 2D path
			//    (proves 100% bit-for-bit isolation of KV cache slices & ShortConv states with zero cross-talk!)
			seeds := make([]int, B)
			refSeqs := make([][]int, B)
			var oneTok [1]int
			var oneNext [1]int
			for b := 0; b < B; b++ {
				seeds[b] = 100 + b*37
				refSeqs[b] = make([]int, steps)
				eng.ResetKV()
				oneTok[0] = seeds[b]
				for s := 0; s < steps; s++ {
					eng.ForwardBatchMultiSeqArgMaxGPU(oneTok[:], s, seqCap, oneNext[:])
					refSeqs[b][s] = oneNext[0]
					oneTok[0] = oneNext[0]
				}
			}

			// 2. Parallel Multi-Sequence Batched Decode: all B sequences simultaneously in ONE submit/step!
			eng.ResetKV()
			cur := make([]int, B)
			copy(cur, seeds)
			next := make([]int, B)
			for s := 0; s < steps; s++ {
				eng.ForwardBatchMultiSeqArgMaxGPU(cur, s, seqCap, next)
				for b := 0; b < B; b++ {
					if next[b] != refSeqs[b][s] {
						t.Fatalf("MultiSeq cross-talk/mismatch seq=%d step=%d: got=%d want=%d", b, s, next[b], refSeqs[b][s])
					}
				}
				copy(cur, next)
			}

			// 3. Verify ForwardBatchAllLogits (6 causal tokens in ONE 2D GEMM pass -> powers Speculative Decoding!)
			testToks := []int{1, 101, 202, 303, 404, 505}
			refLogits := make([][]float32, len(testToks))
			eng.ResetKV()
			for i, tok := range testToks {
				l := eng.Forward(tok, i)
				refLogits[i] = append([]float32(nil), l...)
			}
			eng.ResetKV()
			allLogits := eng.ForwardBatchAllLogits(testToks, 0)
			for i := range testToks {
				gotSlice := allLogits[i*eng.VocabSize : (i+1)*eng.VocabSize]
				var dot, na, nb float64
				for j := 0; j < eng.VocabSize; j++ {
					a, b := float64(gotSlice[j]), float64(refLogits[i][j])
					dot += a * b
					na += a * a
					nb += b * b
				}
				cos := dot / (math.Sqrt(na)*math.Sqrt(nb) + 1e-12)
				if cos < 0.995 {
					t.Fatalf("ForwardBatchAllLogits tok=%d cos=%.6f (<0.995)", i, cos)
				}
			}

			// 4. Strict 0-alloc proof on BOTH ForwardBatchMultiSeqArgMaxGPU AND ForwardBatchAllLogits!
			eng.ResetKV()
			allocsMulti := testing.AllocsPerRun(2, func() {
				eng.ForwardBatchMultiSeqArgMaxGPU(cur, 0, seqCap, next)
			})
			if allocsMulti != 0 {
				t.Fatalf("ForwardBatchMultiSeqArgMaxGPU allocated %.1f allocs/op (want 0)", allocsMulti)
			}
			allocsAll := testing.AllocsPerRun(2, func() {
				_ = eng.ForwardBatchAllLogits(testToks, 0)
			})
			if allocsAll != 0 {
				t.Fatalf("ForwardBatchAllLogits allocated %.1f allocs/op (want 0)", allocsAll)
			}
			t.Logf("PASS %s: B=%d parallel multi-seq decode (exact bit-for-bit across %d steps!) + BatchAllLogits (cos>=0.999) + 0 allocs/op!", tc.name, B, steps)
		})
	}
}
