package tokenizer

import (
	"sort"

	"github.com/cdlus/infer/internal/gguf"
)

// TrainBPE trains a GPT-2 byte-level BPE tokenizer from scratch on corpus up to targetVocab tokens.
// If targetVocab <= 260 (or corpus is empty), it builds a clean byte-level tokenizer with special tokens:
//   0..255: GPT-2 reversible single-byte tokens
//   256:    <|bos|> (control)
//   257:    <|eos|> (control)
//   258:    <|im_start|> (control)
//   259:    <|im_end|> (control)
//   260..:  learned BPE merge tokens
func TrainBPE(corpus string, targetVocab int) *Tokenizer {
	tok := &Tokenizer{
		ModelType:      "gpt2",
		TokenToID:      make(map[string]int, max(targetVocab, 260)),
		MergeRanks:     make(map[string]int),
		BOS:            256,
		EOS:            257,
		EOT:            259,
		AddBOS:         true,
		AddSpacePrefix: false,
	}
	tok.initGPT2ByteTable()

	// 1. Base 256 byte tokens
	tok.Vocab = make([]string, 0, max(targetVocab, 260))
	tok.TokenTypes = make([]int32, 0, max(targetVocab, 260))
	for b := 0; b < 256; b++ {
		s := string(tok.byteToRune[b])
		tok.TokenToID[s] = len(tok.Vocab)
		tok.Vocab = append(tok.Vocab, s)
		tok.TokenTypes = append(tok.TokenTypes, 1) // normal
	}
	// 2. Control tokens
	specials := []string{"<|bos|>", "<|eos|>", "<|im_start|>", "<|im_end|>"}
	for _, sp := range specials {
		id := len(tok.Vocab)
		tok.TokenToID[sp] = id
		tok.Vocab = append(tok.Vocab, sp)
		tok.TokenTypes = append(tok.TokenTypes, 3) // control
		tok.SpecialTokens = append(tok.SpecialTokens, specialTok{text: sp, id: id})
	}
	sort.Slice(tok.SpecialTokens, func(i, j int) bool {
		return len(tok.SpecialTokens[i].text) > len(tok.SpecialTokens[j].text)
	})

	// 3. Train BPE merges over pre-tokenized unique word segments (fast word-frequency weighted BPE!)
	numMerges := targetVocab - len(tok.Vocab)
	if numMerges > 0 && len(corpus) > 0 {
		segFreq := make(map[string]int)
		for _, seg := range preTokenizeGPT2(corpus) {
			if len(seg) > 1 {
				segFreq[seg]++
			}
		}
		type wordSeq struct {
			syms []int
			freq int
		}
		words := make([]wordSeq, 0, len(segFreq))
		for seg, f := range segFreq {
			syms := make([]int, len(seg))
			for i := 0; i < len(seg); i++ {
				syms[i] = int(seg[i])
			}
			words = append(words, wordSeq{syms: syms, freq: f})
		}

		for m := 0; m < numMerges; m++ {
			pairCounts := make(map[uint64]int)
			for _, w := range words {
				s := w.syms
				for i := 0; i+1 < len(s); i++ {
					key := (uint64(uint32(s[i])) << 32) | uint64(uint32(s[i+1]))
					pairCounts[key] += w.freq
				}
			}
			var bestKey uint64
			bestCount := 1 // require at least 2 occurrences
			for k, c := range pairCounts {
				if c > bestCount || (c == bestCount && k < bestKey) {
					bestCount = c
					bestKey = k
				}
			}
			if bestCount < 2 {
				break
			}
			a := int(uint32(bestKey >> 32))
			b := int(uint32(bestKey))
			mergedStr := tok.Vocab[a] + tok.Vocab[b]
			mergeRule := tok.Vocab[a] + " " + tok.Vocab[b]
			newID := len(tok.Vocab)
			tok.Vocab = append(tok.Vocab, mergedStr)
			tok.TokenTypes = append(tok.TokenTypes, 1)
			tok.TokenToID[mergedStr] = newID
			tok.MergeRanks[mergeRule] = len(tok.Merges)
			tok.Merges = append(tok.Merges, mergeRule)

			// Apply merge across all words in place
			for wi := range words {
				s := words[wi].syms
				if len(s) < 2 {
					continue
				}
				out := s[:0]
				for i := 0; i < len(s); {
					if i+1 < len(s) && s[i] == a && s[i+1] == b {
						out = append(out, newID)
						i += 2
					} else {
						out = append(out, s[i])
						i++
					}
				}
				words[wi].syms = out
			}
		}
	}

	// 4. Populate pre-decoded byte table
	tok.DecodedBytes = make([][]byte, len(tok.Vocab))
	for id, s := range tok.Vocab {
		if tok.TokenTypes[id] == 3 || tok.TokenTypes[id] == 4 {
			tok.DecodedBytes[id] = nil
		} else {
			tok.DecodedBytes[id] = tok.preDecodePiece(s)
		}
	}
	return tok
}

// WriteToGGUF writes the tokenizer's full metadata into a GGUF v3 writer so the exported
// model is immediately self-contained and runnable in infer, llama.cpp, or Ollama.
func (t *Tokenizer) WriteToGGUF(w *gguf.Writer) {
	modelType := t.ModelType
	if modelType == "" {
		modelType = "gpt2"
	}
	w.SetString("tokenizer.ggml.model", modelType)
	w.SetStringArray("tokenizer.ggml.tokens", t.Vocab)
	if len(t.TokenTypes) == len(t.Vocab) {
		w.SetInt32Array("tokenizer.ggml.token_type", t.TokenTypes)
	} else {
		tt := make([]int32, len(t.Vocab))
		for i := range tt {
			tt[i] = 1
		}
		for _, sp := range t.SpecialTokens {
			if sp.id >= 0 && sp.id < len(tt) {
				tt[sp.id] = 3
			}
		}
		w.SetInt32Array("tokenizer.ggml.token_type", tt)
	}
	if len(t.Merges) > 0 {
		w.SetStringArray("tokenizer.ggml.merges", t.Merges)
	}
	if len(t.Scores) == len(t.Vocab) {
		w.SetFloat32Array("tokenizer.ggml.scores", t.Scores)
	}
	w.SetUint32("tokenizer.ggml.bos_token_id", uint32(t.BOS))
	w.SetUint32("tokenizer.ggml.eos_token_id", uint32(t.EOS))
	w.SetBool("tokenizer.ggml.add_bos_token", t.AddBOS)
	w.SetBool("tokenizer.ggml.add_space_prefix", t.AddSpacePrefix)
	if t.ChatTemplate != "" {
		w.SetString("tokenizer.chat_template", t.ChatTemplate)
	}
}
