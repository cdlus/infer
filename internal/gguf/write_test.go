package gguf

import (
	"bytes"
	"math"
	"path/filepath"
	"testing"
)

func TestWriterRoundTrip(t *testing.T) {
	w := NewWriter()
	w.SetString("general.architecture", "llama")
	w.SetString("general.name", "mini-scratch-test")
	w.SetUint32("llama.embedding_length", 64)
	w.SetUint32("llama.block_count", 2)
	w.SetUint32("llama.attention.head_count", 4)
	w.SetUint32("llama.attention.head_count_kv", 2)
	w.SetUint32("llama.attention.key_length", 16)
	w.SetUint32("llama.feed_forward_length", 128)
	w.SetUint32("llama.context_length", 256)
	w.SetFloat32("llama.attention.layer_norm_rms_epsilon", 1e-5)
	w.SetFloat32("llama.rope.freq_base", 10000.0)
	w.SetString("tokenizer.ggml.model", "gpt2")
	w.SetStringArray("tokenizer.ggml.tokens", []string{"a", "b", "<|bos|>", "<|eos|>"})
	w.SetInt32Array("tokenizer.ggml.token_type", []int32{1, 1, 3, 3})
	w.SetStringArray("tokenizer.ggml.merges", []string{"a b"})
	w.SetUint32("tokenizer.ggml.bos_token_id", 2)
	w.SetUint32("tokenizer.ggml.eos_token_id", 3)
	w.SetBool("tokenizer.ggml.add_bos_token", true)

	norm := make([]float32, 64)
	for i := range norm {
		norm[i] = 1.0 + float32(i)*0.01
	}
	if err := w.AddTensorF32("output_norm.weight", []uint64{64}, norm); err != nil {
		t.Fatalf("AddTensorF32: %v", err)
	}

	emb := make([]float32, 4*64)
	for i := range emb {
		emb[i] = float32(i%17-8) * 0.125
	}
	if err := w.AddTensorF16FromF32("token_embd.weight", []uint64{64, 4}, emb); err != nil {
		t.Fatalf("AddTensorF16FromF32: %v", err)
	}

	var buf bytes.Buffer
	if err := w.Write(&buf); err != nil {
		t.Fatalf("Write: %v", err)
	}

	gf, err := Parse(buf.Bytes())
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}
	spec, err := ParseArchSpec(gf)
	if err != nil {
		t.Fatalf("ParseArchSpec: %v", err)
	}
	if spec.Arch != "llama" || spec.Dim != 64 || spec.NLayers != 2 || spec.NHeads != 4 || spec.NKVHeads != 2 || spec.VocabSize != 4 {
		t.Fatalf("unexpected spec: %+v", spec)
	}
	gotNorm, err := gf.Tensors["output_norm.weight"].Float32Slice()
	if err != nil {
		t.Fatalf("Float32Slice: %v", err)
	}
	for i := range norm {
		if math.Abs(float64(gotNorm[i]-norm[i])) > 1e-6 {
			t.Fatalf("norm[%d] = %v, want %v", i, gotNorm[i], norm[i])
		}
	}

	// Verify WriteToFile + Open mmap round-trip
	tmpPath := filepath.Join(t.TempDir(), "roundtrip.gguf")
	if err := w.WriteToFile(tmpPath); err != nil {
		t.Fatalf("WriteToFile: %v", err)
	}
	f2, err := Open(tmpPath)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer f2.Close()
	if f2.Tensors["token_embd.weight"].Type != TypeF16 || f2.Tensors["token_embd.weight"].Rows() != 4 || f2.Tensors["token_embd.weight"].Cols() != 64 {
		t.Fatalf("bad tensor info: %+v", f2.Tensors["token_embd.weight"])
	}
}
