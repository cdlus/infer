package tokenizer

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
)

func TestTokenizerRoundTripAndZeroAllocDecode(t *testing.T) {
	modelPath := filepath.Join("..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skip("model not present")
	}
	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	tok, err := FromGGUF(gf)
	if err != nil {
		t.Fatalf("FromGGUF: %v", err)
	}

	sample := "Hello world! Go 1.27 zero-allocation inference is fast.\nLine 2: 42 + 7 = 49."
	ids := tok.Encode(sample, false)
	got := tok.Decode(ids)
	if got != sample {
		t.Fatalf("round-trip mismatch:\n got: %q\nwant: %q", got, sample)
	}

	// Verify streaming token decode allocates 0 bytes!
	allocs := testing.AllocsPerRun(500, func() {
		for _, id := range ids {
			_ = tok.DecodeTokenBytes(id)
		}
	})
	if allocs != 0 {
		t.Fatalf("DecodeTokenBytes allocated %v times, want 0", allocs)
	}
}
