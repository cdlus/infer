package chat

import (
	"strings"
	"testing"
)

func TestDetectAndFormatTemplates(t *testing.T) {
	cases := []struct {
		name     string
		arch     string
		tpl      string
		wantKind TemplateKind
		wantSub  string
	}{
		{"qwen3", "qwen3", "<|im_start|>user\n<think>", TemplateQwen3, "<|im_start|>assistant\n"},
		{"gemma3", "gemma3", "", TemplateGemma, "<start_of_turn>model\n"},
		{"llama3", "llama", "{% if m %}<|start_header_id|>user<|end_header_id|>", TemplateLlama3, "<|start_header_id|>assistant<|end_header_id|>"},
		{"phi3", "phi3", "<|user|>\n<|end|>\n<|assistant|>", TemplatePhi3, "<|assistant|>\n"},
		{"mistral", "mistral", "[INST] hi [/INST]", TemplateMistral, "[INST] Sys\n\nHi [/INST]"},
		{"chatml", "llama", "<|im_start|>system", TemplateChatML, "<|im_start|>assistant\n"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := DetectTemplate(tc.arch, tc.tpl)
			if got != tc.wantKind {
				t.Fatalf("DetectTemplate(%q) = %s, want %s", tc.arch, got, tc.wantKind)
			}
			out := FormatSingle(got, "Sys", "Hi", true)
			if !strings.Contains(out, tc.wantSub) {
				t.Fatalf("FormatSingle(%s) = %q, missing %q", got, out, tc.wantSub)
			}
		})
	}

	noThink := FormatSingle(TemplateQwen3, "Sys", "Hi", false)
	if !strings.HasSuffix(noThink, "<|im_start|>assistant\n<think>\n\n</think>\n") {
		t.Fatalf("Qwen3 EnableThinking=false suffix mismatch: %q", noThink)
	}
}
