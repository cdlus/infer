package modelprobe

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/hwprobe"
	"github.com/cdlus/infer/internal/pool"
)

func TestModelShapeProbeOnRealModel(t *testing.T) {
	modelPath := filepath.Join("..", "..", "models", "SmolLM2-135M-Instruct-Q4_K_M.gguf")
	if _, err := os.Stat(modelPath); err != nil {
		t.Skip("SmolLM2-135M-Instruct-Q4_K_M.gguf not present")
	}

	gf, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer gf.Close()

	p := pool.New(0)
	defer p.Close()

	hw := hwprobe.Probe(p, hwprobe.Options{Quick: true})
	t.Log("\n" + hw.Summary())

	mp := Analyze(gf, hw, p, Options{Quick: true})
	t.Log("\n" + mp.Summary())

	if mp.NLayers == 0 || len(mp.UniqueShapes) == 0 {
		t.Fatalf("invalid model profile: layers=%d shapes=%d", mp.NLayers, len(mp.UniqueShapes))
	}
}
