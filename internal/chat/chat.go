// Package chat centralizes chat-template auto-detection, prompt formatting,
// architecture-safe sampling defaults, and streaming reasoning-tag handling
// across the CLI, OpenAI HTTP server, and public infer library.
package chat

import (
	"strings"

	"github.com/cdlus/infer/internal/engine"
	"github.com/cdlus/infer/internal/tokenizer"
)

// Message represents a single chat turn (system, user, or assistant).
type Message struct {
	Role    string
	Content string
}

// TemplateKind identifies a model's native chat prompt format.
type TemplateKind uint8

const (
	TemplateChatML TemplateKind = iota // <|im_start|>role\n...<|im_end|> (SmolLM2, Qwen2, LFM)
	TemplateQwen3                      // ChatML + optional <think>\n\n</think> toggle
	TemplateGemma                      // <start_of_turn>role\n...<end_of_turn>
	TemplateLlama3                     // <|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>
	TemplatePhi3                       // <|role|>\n...<|end|>
	TemplateMistral                    // [INST] ... [/INST]
)

func (k TemplateKind) String() string {
	switch k {
	case TemplateQwen3:
		return "qwen3"
	case TemplateGemma:
		return "gemma"
	case TemplateLlama3:
		return "llama3"
	case TemplatePhi3:
		return "phi3"
	case TemplateMistral:
		return "mistral"
	default:
		return "chatml"
	}
}

// FormatOptions customizes chat prompt rendering.
type FormatOptions struct {
	// EnableThinking controls Qwen3 reasoning blocks (default true via FormatOptions{EnableThinking: true}).
	EnableThinking bool
	// AddGenerationPrompt appends the assistant turn header at the end (default true when using FormatForGeneration).
	AddGenerationPrompt bool
}

// DetectTemplate selects the appropriate prompt format from GGUF's embedded
// tokenizer.chat_template metadata and general.architecture.
func DetectTemplate(arch, chatTemplate string) TemplateKind {
	a := strings.ToLower(strings.TrimSpace(arch))
	tpl := chatTemplate

	// Prefer explicit special-token signatures from embedded GGUF chat_template when present.
	if tpl != "" {
		switch {
		case strings.Contains(tpl, "<|start_header_id|>"):
			return TemplateLlama3
		case strings.Contains(tpl, "<start_of_turn>"):
			return TemplateGemma
		case strings.Contains(tpl, "<|im_start|>"):
			if a == "qwen3" || strings.Contains(tpl, "<think>") {
				return TemplateQwen3
			}
			return TemplateChatML
		case strings.Contains(tpl, "<|assistant|>") && strings.Contains(tpl, "<|end|>"):
			return TemplatePhi3
		case strings.Contains(tpl, "[INST]"):
			return TemplateMistral
		}
	}

	// Fallback to architecture name.
	switch a {
	case "qwen3":
		return TemplateQwen3
	case "gemma", "gemma2", "gemma3":
		return TemplateGemma
	case "phi3":
		return TemplatePhi3
	case "mistral":
		return TemplateMistral
	default:
		return TemplateChatML
	}
}

// Format renders msgs into the prompt string for kind.
func Format(kind TemplateKind, msgs []Message, opts FormatOptions) string {
	var sb strings.Builder
	switch kind {
	case TemplateGemma:
		var sys string
		for _, m := range msgs {
			if m.Role == "system" {
				if sys != "" {
					sys += "\n"
				}
				sys += m.Content
				continue
			}
			role := m.Role
			if role == "assistant" {
				role = "model"
			}
			content := m.Content
			if role == "user" && sys != "" {
				content = sys + "\n\n" + content
				sys = ""
			}
			sb.WriteString("<start_of_turn>")
			sb.WriteString(role)
			sb.WriteByte('\n')
			sb.WriteString(content)
			sb.WriteString("<end_of_turn>\n")
		}
		if opts.AddGenerationPrompt {
			sb.WriteString("<start_of_turn>model\n")
		}

	case TemplateLlama3:
		for _, m := range msgs {
			sb.WriteString("<|start_header_id|>")
			sb.WriteString(m.Role)
			sb.WriteString("<|end_header_id|>\n\n")
			sb.WriteString(m.Content)
			sb.WriteString("<|eot_id|>")
		}
		if opts.AddGenerationPrompt {
			sb.WriteString("<|start_header_id|>assistant<|end_header_id|>\n\n")
		}

	case TemplatePhi3:
		for _, m := range msgs {
			sb.WriteString("<|")
			sb.WriteString(m.Role)
			sb.WriteString("|>\n")
			sb.WriteString(m.Content)
			sb.WriteString("<|end|>\n")
		}
		if opts.AddGenerationPrompt {
			sb.WriteString("<|assistant|>\n")
		}

	case TemplateMistral:
		var sys string
		for _, m := range msgs {
			switch m.Role {
			case "system":
				if sys != "" {
					sys += "\n"
				}
				sys += m.Content
			case "user":
				sb.WriteString("[INST] ")
				if sys != "" {
					sb.WriteString(sys)
					sb.WriteString("\n\n")
					sys = ""
				}
				sb.WriteString(m.Content)
				sb.WriteString(" [/INST]")
			case "assistant":
				sb.WriteByte(' ')
				sb.WriteString(m.Content)
				sb.WriteString("</s>")
			}
		}

	default: // TemplateChatML, TemplateQwen3
		for _, m := range msgs {
			sb.WriteString("<|im_start|>")
			sb.WriteString(m.Role)
			sb.WriteByte('\n')
			sb.WriteString(m.Content)
			sb.WriteString("<|im_end|>\n")
		}
		if opts.AddGenerationPrompt {
			sb.WriteString("<|im_start|>assistant\n")
			if kind == TemplateQwen3 && !opts.EnableThinking {
				sb.WriteString("<think>\n\n</think>\n")
			}
		}
	}
	return sb.String()
}

// FormatSingle formats a single optional system message + user message ready for assistant generation.
func FormatSingle(kind TemplateKind, system, user string, enableThinking bool) string {
	var msgs [2]Message
	n := 0
	if system != "" {
		msgs[n] = Message{Role: "system", Content: system}
		n++
	}
	msgs[n] = Message{Role: "user", Content: user}
	n++
	return Format(kind, msgs[:n], FormatOptions{
		EnableThinking:      enableThinking,
		AddGenerationPrompt: true,
	})
}

// DefaultSampleParams returns loop-safe default sampling parameters for arch when the
// caller omits explicit temperature/top_p/top_k settings (e.g. Open WebUI defaults).
func DefaultSampleParams(arch string) engine.SampleParams {
	sp := engine.SampleParams{
		Temperature: 0.6,
		TopK:        40,
		TopP:        0.9,
		RepPenalty:  1.05,
	}
	if strings.EqualFold(arch, "qwen3") {
		sp.TopK = 20
		sp.TopP = 0.95
	}
	return sp
}

// DecodeStreamTokenBytes returns raw UTF-8 bytes for token id while preserving
// reasoning delimiter tags (<think> / </think>) so WebUI clients render thought blocks.
func DecodeStreamTokenBytes(tok *tokenizer.Tokenizer, id int) []byte {
	if b := tok.DecodeTokenBytes(id); len(b) > 0 {
		return b
	}
	if id >= 0 && id < len(tok.Vocab) {
		switch tok.Vocab[id] {
		case "<think>", "</think>":
			return []byte(tok.Vocab[id])
		}
	}
	return nil
}
