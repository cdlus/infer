package patch

import (
	"math"
	"path/filepath"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/kvcache"
)

func TestPatchSaveLoadAndRoPE(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.patch.json")

	p := Default()
	p.Name = "unit-test"
	p.RepackIQ4ToQ8 = true
	p.RoPE = RoPEPatch{Enabled: true, Mode: "yarn", Scale: 4.0, OrigCtx: 4096}
	p.KVPrecision = KVPrecisionPatch{Default: "q8_0", SinkLayersF16: true}
	p.LayerSkip = LayerSkipPatch{Enabled: true, SkipLayers: []int{9, 3, 5, 3}, DraftK: 5}
	p.LayerLoop = LayerLoopPatch{Enabled: true, StartLayer: 6, EndLayer: 10, Repeats: 3, DraftRepeats: 1}
	p.Speculate = SpeculatePatch{Mode: "hybrid", DraftK: 5, JacobiWindow: 12, JacobiNGram: 4, JacobiPool: 6}

	if err := SaveFile(path, p); err != nil {
		t.Fatalf("SaveFile: %v", err)
	}
	got, err := LoadFile(path)
	if err != nil {
		t.Fatalf("LoadFile: %v", err)
	}
	if len(got.LayerSkip.SkipLayers) != 3 || got.LayerSkip.SkipLayers[0] != 3 || got.LayerSkip.SkipLayers[2] != 9 {
		t.Fatalf("expected deduped sorted skip_layers [3 5 9], got %v", got.LayerSkip.SkipLayers)
	}
	if got.LayerKVDType(0, 16, kvcache.DTypeQ8_0) != kvcache.DTypeF16 {
		t.Fatalf("expected layer 0 F16 sink")
	}
	if got.LayerKVDType(15, 16, kvcache.DTypeQ8_0) != kvcache.DTypeF16 {
		t.Fatalf("expected last layer F16 sink")
	}
	if got.LayerKVDType(5, 16, kvcache.DTypeQ8_0) != kvcache.DTypeQ8_0 {
		t.Fatalf("expected middle layer Q8_0")
	}
	if dt, mode := got.ShouldRepackWeight(gguf.TypeIQ4_XS); dt != gguf.TypeQ8_0_SOA16 || mode != "iq4_to_q8" {
		t.Fatalf("expected IQ4_XS -> Q8_0_SOA16, got %v (%s)", dt, mode)
	}
	if dt, mode := got.ShouldRepackWeight(gguf.TypeQ6_K); dt != gguf.TypeQ6_K_SOA16 || mode != "soa16" {
		t.Fatalf("expected Q6_K -> Q6_K_SOA16, got %v (%s)", dt, mode)
	}

	// Verify YaRN RoPE frequencies are finite, normalized (cos^2 + sin^2 == 1), and mscale > 1.
	cosT, sinT, attnF := got.BuildRoPETables(64, 64, 10000.0, 4096)
	if attnF <= 1.0 {
		t.Fatalf("expected YaRN mscale > 1.0, got %v", attnF)
	}
	for i := range cosT {
		n := float64(cosT[i]*cosT[i] + sinT[i]*sinT[i])
		if math.Abs(n-1.0) > 1e-5 {
			t.Fatalf("RoPE unit circle violated at %d: %v", i, n)
		}
	}
	if got.Summary() == "none" {
		t.Fatalf("expected non-empty summary")
	}
}
