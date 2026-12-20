package gpuprobe

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/gpu/vk"
)

func TestGPUHardwareAndModelShapeProbe(t *testing.T) {
	if !vk.Available() {
		t.Skip("Vulkan compute not available")
	}
	ctx, err := vk.Init()
	if err != nil {
		t.Fatalf("vk.Init: %v", err)
	}
	defer ctx.Close()

	hw, err := ProbeGPUHardware(ctx)
	if err != nil {
		t.Fatalf("ProbeGPUHardware: %v", err)
	}
	t.Log("\n" + hw.Summary())
	for _, pt := range hw.BWCurve {
		t.Logf("  WS=%6d KiB -> %6.2f GB/s (%.1f us)", pt.WorkingSetBytes/1024, pt.GBPerSec, pt.GpuUs)
	}
	if hw.MainMemBWGBs <= 0 || hw.PeakFP32GFLOPs <= 0 {
		t.Fatalf("expected positive GPU BW and GFLOP/s, got BW=%.2f GFLOP/s=%.2f", hw.MainMemBWGBs, hw.PeakFP32GFLOPs)
	}

	// If SmolLM2-135M-Q8_0 is present, also test live GPU Model Shape Probing on real model weights!
	modelPath := filepath.Join("..", "..", "..", "models", "SmolLM2-135M-Instruct-Q8_0.gguf")
	if _, err := os.Stat(modelPath); err != nil {
		t.Logf("Skipping model probe test (model not present at %s)", modelPath)
		return
	}
	f, err := gguf.Open(modelPath)
	if err != nil {
		t.Fatalf("gguf.Open: %v", err)
	}
	defer f.Close()

	// Upload Layer 0 + LMHead tensors into a GPU weight buffer to verify live model co-tuning!
	names := []struct {
		role string
		name string
	}{
		{"attn_q", "blk.0.attn_q.weight"},
		{"attn_k", "blk.0.attn_k.weight"},
		{"attn_v", "blk.0.attn_v.weight"},
		{"attn_o", "blk.0.attn_output.weight"},
		{"ffn_gate", "blk.0.ffn_gate.weight"},
		{"ffn_up", "blk.0.ffn_up.weight"},
		{"ffn_down", "blk.0.ffn_down.weight"},
		{"lm_head", "token_embd.weight"},
	}

	var totalBytes uint64
	for _, spec := range names {
		ti, ok := f.Tensors[spec.name]
		if !ok {
			t.Fatalf("missing tensor %s", spec.name)
		}
		totalBytes = (totalBytes + uint64(len(ti.Data)) + 63) &^ 63
	}
	bufW, err := ctx.AllocBuffer(totalBytes+64, true)
	if err != nil {
		t.Fatalf("AllocBuffer bufW: %v", err)
	}
	defer ctx.FreeBuffer(bufW)

	bufAct, err := ctx.AllocBuffer(2<<20, true)
	if err != nil {
		t.Fatalf("AllocBuffer bufAct: %v", err)
	}
	defer ctx.FreeBuffer(bufAct)

	var refs []TensorRef
	var cursor uint32
	refByRole := make(map[string]*TensorRef)
	for _, spec := range names {
		ti := f.Tensors[spec.name]
		raw := ti.Data
		copy(bufW.Mapped[cursor:cursor+uint32(len(raw))], raw)
		k := int(ti.Dims[0])
		n := int(ti.Dims[1])
		refs = append(refs, TensorRef{
			Role:     spec.role,
			Name:     spec.name,
			ByteOff:  cursor,
			RowBytes: uint32(ti.Type.RowBytes(k)),
			N:        n,
			K:        k,
			Type:     ti.Type,
		})
		cursor = (cursor + uint32(len(raw)) + 63) &^ 63
	}
	for i := range refs {
		refByRole[refs[i].Role] = &refs[i]
	}

	mp, err := ProbeGPUModel(ctx, hw, refs, bufW, bufAct,
		0, 8192, 16384,
		refByRole["attn_q"], refByRole["attn_k"], refByRole["attn_v"],
		refByRole["ffn_gate"], refByRole["ffn_up"])
	if err != nil {
		t.Fatalf("ProbeGPUModel: %v", err)
	}
	t.Log("\n" + mp.Summary())
	if len(mp.Shapes) != len(names) {
		t.Fatalf("expected %d shapes, got %d", len(names), len(mp.Shapes))
	}
	_ = fmt.Sprintf("verified %d shapes", len(mp.Shapes))
}
