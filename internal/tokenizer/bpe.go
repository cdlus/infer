package tokenizer

import (
	"fmt"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/cdlus/infer/internal/gguf"
)

// Tokenizer implements GPT-2 Byte-Level BPE (SmolLM2, Qwen2, Llama-3) and
// SentencePiece BPE (Llama-2, Mistral) directly from embedded GGUF metadata.
// Decoding tokens into caller-provided byte buffers performs strictly 0 allocations!
type Tokenizer struct {
	ModelType      string // "gpt2" or "llama"
	ChatTemplate   string // Embedded GGUF tokenizer.chat_template (Jinja2) when present
	Vocab          []string
	DecodedBytes   [][]byte // Pre-decoded raw UTF-8 bytes for every token ID -> 0-alloc streaming decode!
	TokenToID      map[string]int
	MergeRanks     map[string]int
	Merges         []string   // Original ordered BPE merge strings (for GGUF export)
	TokenTypes     []int32    // Original GGUF tokenizer.ggml.token_type (for GGUF export)
	Scores         []float32  // SentencePiece piece scores (used by Gemma / Llama-2 / Mistral when merges absent)
	SpecialTokens  []specialTok // sorted longest-first for greedy special-token matching
	BOS            int
	EOS            int
	EOT            int // e.g. <|im_end|> if present
	AddBOS         bool
	AddSpacePrefix bool

	// GPT-2 byte-level BPE lookup tables
	byteToRune [256]rune
	runeToByte map[rune]byte
}

type specialTok struct {
	text string
	id   int
}

// FromGGUF loads the embedded tokenizer from a parsed GGUF file.
func FromGGUF(gf *gguf.File) (*Tokenizer, error) {
	vocab, ok := gf.GetStringArray("tokenizer.ggml.tokens")
	if !ok || len(vocab) == 0 {
		return nil, fmt.Errorf("tokenizer: missing tokenizer.ggml.tokens in GGUF")
	}
	modelType, _ := gf.GetString("tokenizer.ggml.model")
	if modelType == "" {
		modelType = "gpt2"
	}
	bos, _ := gf.GetInt("tokenizer.ggml.bos_token_id")
	eos, _ := gf.GetInt("tokenizer.ggml.eos_token_id")
	addBOS, hasAddBOS := gf.GetBool("tokenizer.ggml.add_bos_token")
	if !hasAddBOS {
		addBOS = (modelType == "llama")
	}
	addSpace, hasAddSpace := gf.GetBool("tokenizer.ggml.add_space_prefix")
	if !hasAddSpace {
		addSpace = (modelType == "llama")
	}

	chatTpl, _ := gf.GetString("tokenizer.chat_template")
	tok := &Tokenizer{
		ModelType:      modelType,
		ChatTemplate:   chatTpl,
		Vocab:          vocab,
		DecodedBytes:   make([][]byte, len(vocab)),
		TokenToID:      make(map[string]int, len(vocab)),
		MergeRanks:     make(map[string]int),
		BOS:            bos,
		EOS:            eos,
		EOT:            -1,
		AddBOS:         addBOS,
		AddSpacePrefix: addSpace,
	}
	tok.initGPT2ByteTable()

	tokenTypes, _ := gf.GetInt32Array("tokenizer.ggml.token_type")
	if len(tokenTypes) == len(vocab) {
		tok.TokenTypes = append([]int32(nil), tokenTypes...)
	}
	for id, s := range vocab {
		tok.TokenToID[s] = id
		isControl := len(tokenTypes) == len(vocab) && (tokenTypes[id] == 3 || tokenTypes[id] == 4)
		if isControl && len(s) > 0 {
			tok.SpecialTokens = append(tok.SpecialTokens, specialTok{text: s, id: id})
			if s == "<|im_end|>" || s == "<|eot_id|>" || s == "<|endoftext|>" || s == "<end_of_turn>" || s == "<|end|>" {
				if tok.EOT < 0 || s == "<|im_end|>" || s == "<|eot_id|>" || s == "<end_of_turn>" || s == "<|end|>" {
					tok.EOT = id
				}
			}
		}
		if isControl {
			tok.DecodedBytes[id] = nil // Control tokens do not emit visible text
		} else {
			tok.DecodedBytes[id] = tok.preDecodePiece(s)
		}
	}

	// Sort special tokens longest-first so greedy matching finds exact control markers.
	sort.Slice(tok.SpecialTokens, func(i, j int) bool {
		return len(tok.SpecialTokens[i].text) > len(tok.SpecialTokens[j].text)
	})

	if merges, ok := gf.GetStringArray("tokenizer.ggml.merges"); ok {
		tok.Merges = append([]string(nil), merges...)
		tok.MergeRanks = make(map[string]int, len(merges))
		for rank, m := range merges {
			tok.MergeRanks[m] = rank
		}
	}
	if scores, ok := gf.GetFloat32Array("tokenizer.ggml.scores"); ok && len(scores) == len(vocab) {
		tok.Scores = scores
	}

	return tok, nil
}

// initGPT2ByteTable constructs the standard OpenAI GPT-2 reversible byte <-> Unicode mapping.
func (t *Tokenizer) initGPT2ByteTable() {
	t.runeToByte = make(map[rune]byte, 256)
	var direct [256]bool
	for b := 33; b <= 126; b++ {
		direct[b] = true
	}
	for b := 161; b <= 172; b++ {
		direct[b] = true
	}
	for b := 174; b <= 255; b++ {
		direct[b] = true
	}
	nextRune := rune(256)
	for b := 0; b < 256; b++ {
		var r rune
		if direct[b] {
			r = rune(b)
		} else {
			r = nextRune
			nextRune++
		}
		t.byteToRune[b] = r
		t.runeToByte[r] = byte(b)
	}
}

func (t *Tokenizer) preDecodePiece(s string) []byte {
	if t.ModelType == "gpt2" {
		out := make([]byte, 0, len(s))
		for _, r := range s {
			if b, ok := t.runeToByte[r]; ok {
				out = append(out, b)
			} else {
				var buf [4]byte
				n := utf8.EncodeRune(buf[:], r)
				out = append(out, buf[:n]...)
			}
		}
		return out
	}
	// SentencePiece: replace U+2581 ('▁') with ASCII space, handle <0xHH> byte fallback tokens.
	if len(s) == 6 && s[0] == '<' && s[1] == '0' && s[2] == 'x' && s[5] == '>' {
		var b byte
		if _, err := fmt.Sscanf(s, "<0x%02X>", &b); err == nil {
			return []byte{b}
		}
	}
	return []byte(strings.ReplaceAll(s, "\u2581", " "))
}

// IsStopToken returns true if id is EOS or EOT (<|im_end|> / <|eot_id|>).
func (t *Tokenizer) IsStopToken(id int) bool {
	return id == t.EOS || (t.EOT >= 0 && id == t.EOT)
}

// DecodeTokenBytes returns the pre-decoded raw bytes for token ID with strictly 0 allocations!
func (t *Tokenizer) DecodeTokenBytes(id int) []byte {
	if id < 0 || id >= len(t.DecodedBytes) {
		return nil
	}
	return t.DecodedBytes[id]
}

// Decode converts a slice of token IDs into a UTF-8 string.
func (t *Tokenizer) Decode(ids []int) string {
	var sb strings.Builder
	for _, id := range ids {
		if b := t.DecodeTokenBytes(id); len(b) > 0 {
			sb.Write(b)
		}
	}
	return sb.String()
}

// Encode tokenizes text (including control markers like <|im_start|> / <|im_end|>) into token IDs.
func (t *Tokenizer) Encode(text string, addSpecial bool) []int {
	var ids []int
	if addSpecial && t.AddBOS {
		ids = append(ids, t.BOS)
	}

	// Split text around special control tokens first so ChatML prompts encode accurately.
	pos := 0
	for pos < len(text) {
		matched := false
		for _, sp := range t.SpecialTokens {
			if strings.HasPrefix(text[pos:], sp.text) {
				ids = append(ids, sp.id)
				pos += len(sp.text)
				matched = true
				break
			}
		}
		if matched {
			continue
		}
		// Find next special token boundary
		nextSpecial := len(text)
		for _, sp := range t.SpecialTokens {
			if idx := strings.Index(text[pos:], sp.text); idx >= 0 && pos+idx < nextSpecial {
				nextSpecial = pos + idx
			}
		}
		chunk := text[pos:nextSpecial]
		ids = t.encodeNormalChunk(chunk, ids)
		pos = nextSpecial
	}
	return ids
}

func (t *Tokenizer) encodeNormalChunk(chunk string, dst []int) []int {
	if len(chunk) == 0 {
		return dst
	}
	if t.ModelType == "gpt2" {
		// Pre-tokenize into word/whitespace/punctuation/digit segments (GPT-2 / SmolLM2 style)
		segments := preTokenizeGPT2(chunk)
		for _, seg := range segments {
			dst = t.bpeEncodeGPT2Segment(seg, dst)
		}
		return dst
	}
	// SentencePiece style
	if t.AddSpacePrefix {
		chunk = " " + chunk
	}
	mapped := strings.ReplaceAll(chunk, " ", "\u2581")
	return t.bpeEncodeSymbols(splitRunes(mapped), dst)
}

// preTokenizeGPT2 splits text into BPE segments matching GPT-2 / Llama-3 / SmolLM2 conventions:
// keeps leading spaces attached to the following word, separates newlines and punctuation cleanly.
func preTokenizeGPT2(s string) []string {
	var segs []string
	i := 0
	n := len(s)
	for i < n {
		start := i
		c := s[i]
		// Newlines & carriage returns as their own segment
		if c == '\n' || c == '\r' {
			for i < n && (s[i] == '\n' || s[i] == '\r') {
				i++
			}
			segs = append(segs, s[start:i])
			continue
		}
		// Optional single leading space attached to letters/numbers/punctuation
		if c == ' ' && i+1 < n && s[i+1] != ' ' && s[i+1] != '\n' && s[i+1] != '\r' {
			i++
			c = s[i]
		}
		if isASCIIAlpha(c) || c >= 0x80 {
			for i < n && (isASCIIAlpha(s[i]) || s[i] >= 0x80) {
				i++
			}
		} else if isASCIIDigit(c) {
			// SmolLM2 splits digits individually (1-digit chunks) or short runs
			i++
		} else if c == ' ' || c == '\t' {
			for i < n && (s[i] == ' ' || s[i] == '\t') {
				// Leave the last space before a word attached to that word
				if i+1 < n && s[i] == ' ' && s[i+1] != ' ' && s[i+1] != '\n' && s[i+1] != '\r' && i > start {
					break
				}
				i++
			}
		} else {
			// Punctuation / symbols
			i++
			for i < n && !isASCIIAlpha(s[i]) && !isASCIIDigit(s[i]) && s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] < 0x80 {
				i++
			}
		}
		if i == start {
			i++
		}
		segs = append(segs, s[start:i])
	}
	return segs
}

func (t *Tokenizer) bpeEncodeGPT2Segment(seg string, dst []int) []int {
	// Convert raw UTF-8 bytes into GPT-2 mapped Unicode symbols.
	syms := make([]string, len(seg))
	for i := 0; i < len(seg); i++ {
		syms[i] = string(t.byteToRune[seg[i]])
	}
	return t.bpeEncodeSymbols(syms, dst)
}

func (t *Tokenizer) bpeEncodeSymbols(syms []string, dst []int) []int {
	if len(syms) == 0 {
		return dst
	}
	if len(t.MergeRanks) > 0 {
		for len(syms) > 1 {
			bestRank := int(^uint(0) >> 1)
			bestIdx := -1
			for i := 0; i+1 < len(syms); i++ {
				pair := syms[i] + " " + syms[i+1]
				if rank, ok := t.MergeRanks[pair]; ok && rank < bestRank {
					bestRank = rank
					bestIdx = i
				}
			}
			if bestIdx < 0 {
				break
			}
			merged := syms[bestIdx] + syms[bestIdx+1]
			syms[bestIdx] = merged
			copy(syms[bestIdx+1:], syms[bestIdx+2:])
			syms = syms[:len(syms)-1]
		}
	} else if len(t.Scores) > 0 {
		// SentencePiece score-guided BPE merge (Gemma 2/3, Llama-2, Mistral)
		for len(syms) > 1 {
			bestScore := float32(-1e30)
			bestIdx := -1
			for i := 0; i+1 < len(syms); i++ {
				merged := syms[i] + syms[i+1]
				if id, ok := t.TokenToID[merged]; ok && t.Scores[id] > bestScore {
					bestScore = t.Scores[id]
					bestIdx = i
				}
			}
			if bestIdx < 0 {
				break
			}
			syms[bestIdx] = syms[bestIdx] + syms[bestIdx+1]
			copy(syms[bestIdx+1:], syms[bestIdx+2:])
			syms = syms[:len(syms)-1]
		}
	}
	for _, sym := range syms {
		if id, ok := t.TokenToID[sym]; ok {
			dst = append(dst, id)
		} else if t.ModelType != "gpt2" {
			// SentencePiece <0xHH> UTF-8 byte fallback
			for i := 0; i < len(sym); i++ {
				hexTok := fmt.Sprintf("<0x%02X>", sym[i])
				if id, ok := t.TokenToID[hexTok]; ok {
					dst = append(dst, id)
				}
			}
		} else {
			// GPT-2 fallback byte-by-byte
			for i := 0; i < len(sym); i++ {
				if id, ok := t.TokenToID[string(t.byteToRune[sym[i]])]; ok {
					dst = append(dst, id)
				}
			}
		}
	}
	return dst
}

func splitRunes(s string) []string {
	var out []string
	for _, r := range s {
		out = append(out, string(r))
	}
	return out
}

func isASCIIAlpha(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

func isASCIIDigit(c byte) bool {
	return c >= '0' && c <= '9'
}
