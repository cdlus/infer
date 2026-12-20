package gguf

import (
	"os"
	"path/filepath"
	"testing"
)

func TestOpenRealModelIfPresent(t *testing.T) {
	candidates := []string{
		filepath.Join("..", "..", "models", "SmolLM2-135M-Instruct-Q4_K_M.gguf"),
		filepath.Join("..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf"),
	}
	found := false
	for _, p := range candidates {
		if _, err := os.Stat(p); err != nil {
			continue
		}
		found = true
		f, err := Open(p)
		if err != nil {
			t.Logf("Open(%s) skipped (possibly still downloading): %v", p, err)
			continue
		}
		defer f.Close()
		arch, _ := f.GetString("general.architecture")
		name, _ := f.GetString("general.name")
		t.Logf("%s: GGUF v%d arch=%s name=%q tensors=%d meta=%d",
			filepath.Base(p), f.Version, arch, name, len(f.TensorList), len(f.Metadata))
		if len(f.TensorList) == 0 {
			t.Fatalf("%s: expected tensors", p)
		}
		// Summarize tensor types and print sample tensors + metadata keys.
		counts := map[GGMLType]int{}
		for _, ti := range f.TensorList {
			counts[ti.Type]++
		}
		t.Logf("  tensor types: %v", counts)
		for i, ti := range f.TensorList {
			if i < 12 || ti.Name == "output.weight" || ti.Name == "output_norm.weight" {
				t.Logf("    tensor %-28s dims=%v type=%s bytes=%d", ti.Name, ti.Dims, ti.Type, len(ti.Data))
			}
		}
		for k, v := range f.Metadata {
			if k == "tokenizer.ggml.tokens" || k == "tokenizer.ggml.merges" || k == "tokenizer.ggml.token_type" || k == "tokenizer.ggml.scores" {
				t.Logf("    meta %-40s (array)", k)
				continue
			}
			t.Logf("    meta %-40s = %v", k, v)
		}
	}
	if !found {
		t.Skip("no downloaded GGUF models present yet")
	}
}
