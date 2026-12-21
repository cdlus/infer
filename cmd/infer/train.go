package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	cudaruntime "github.com/cdlus/infer/internal/cuda/runtime"
	"github.com/cdlus/infer/internal/gguf"
	"github.com/cdlus/infer/internal/tokenizer"
)

func runTrainCommand(args []string) {
	fs := flag.NewFlagSet("train", flag.ExitOnError)
	dataPath := fs.String("data", "", "Path to UTF-8 text corpus file (or directory of .txt files) for from-scratch pretraining")
	outPath := fs.String("out", "model-scratch.gguf", "Output GGUF v3 file path")
	tokPath := fs.String("tokenizer", "", "Optional existing GGUF file to borrow tokenizer from (otherwise trains BPE from scratch on -data)")
	name := fs.String("name", "infer-scratch", "Model name stored in GGUF metadata")
	arch := fs.String("arch", "llama", "Model architecture: llama (default) or qwen2")
	vocabSize := fs.Int("vocab", 1024, "Target BPE vocabulary size when training tokenizer from scratch (>=260)")
	dim := fs.Int("dim", 256, "Transformer embedding / hidden dimension")
	hiddenDim := fs.Int("hidden", 0, "SwiGLU FFN intermediate dim (0 = auto ~8/3 * dim rounded to 64)")
	nLayers := fs.Int("layers", 6, "Number of Transformer layers")
	nHeads := fs.Int("heads", 4, "Number of attention query heads")
	nKVHeads := fs.Int("kv-heads", 2, "Number of GQA key/value heads (0 = same as -heads)")
	seqLen := fs.Int("seq", 256, "Training sequence length (context window)")
	batchSize := fs.Int("batch", 8, "Micro-batch size per forward/backward pass")
	gradAccum := fs.Int("grad-accum", 1, "Gradient accumulation micro-steps per optimizer step")
	steps := fs.Int("steps", 500, "Total AdamW optimizer steps")
	warmup := fs.Int("warmup", 20, "Linear LR warmup steps")
	lr := fs.Float64("lr", 1e-3, "Peak learning rate (cosine schedule)")
	minLR := fs.Float64("min-lr", 1e-4, "Minimum learning rate at end of cosine schedule")
	wd := fs.Float64("wd", 0.1, "AdamW decoupled weight decay (2D weights only)")
	gradClip := fs.Float64("grad-clip", 1.0, "Global L2 gradient norm clipping threshold")
	tieEmb := fs.Bool("tie-emb", true, "Tie token_embd.weight and output.weight")
	optimizer := fs.String("optimizer", cudaruntime.TrainOptMuon8Bit, "Optimizer: muon8bit (default fastest time-to-loss), muon, adamw8bit, adam-mini, or adamw")
	muonLR := fs.Float64("muon-lr", 0, "Optional peak LR override for Muon 2D matrices (0 = same as -lr via Moonlight RMS scaling)")
	muonSteps := fs.Int("muon-steps", 3, "Polar Express / NS iterations for Muon (3 = PE-3 default, 4 = PE-4, 5 = NS-5)")
	useTC := fs.Bool("tc", true, "Use FP16 Tensor Core GEMMs with FP32 master weights & accumulation")
	useINT8TC := fs.Bool("int8-tc", true, "Use Jetfire/SwitchBack 130-TOPS INT8 Tensor Core GEMMs for Fwd & Bwd dX (auto-falls back to FP16 when ineligible)")
	masterlessFP16 := fs.Bool("masterless-fp16", false, "Ultra-low VRAM: drop FP32 master weights on 2D layers via Philox SR-FP16")
	autoVRAM := fs.Bool("auto-vram", true, "Automatically step down to a lower-VRAM preset (with notice) if estimated VRAM exceeds free GPU memory")
	vramBudgetMB := fs.Int("vram-budget-mb", 0, "Optional explicit VRAM budget in MiB for -auto-vram (0 = auto-detect live free GPU VRAM)")
	exportF16 := fs.Bool("export-f16", true, "Export 2D weights as FP16 in GGUF (1D norms always F32; false = F32 weights)")
	logEvery := fs.Int("log-every", 10, "Log training loss/speed every N steps")
	saveEvery := fs.Int("save-every", 0, "Optional periodic GGUF checkpoint save interval (0 = save only at end)")
	seed := fs.Uint64("seed", 42, "Deterministic PRNG seed")
	deviceIdx := fs.Int("device-idx", 0, "CUDA GPU device index")

	if err := fs.Parse(args); err != nil {
		os.Exit(2)
	}
	if *dataPath == "" {
		fmt.Fprintf(os.Stderr, "Usage: infer train -data <corpus.txt> -out <model.gguf> [flags]\n")
		fs.PrintDefaults()
		os.Exit(2)
	}

	corpus, err := loadTrainingCorpus(*dataPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error loading -data %q: %v\n", *dataPath, err)
		os.Exit(1)
	}
	if len(corpus) == 0 {
		fmt.Fprintf(os.Stderr, "error: training corpus %q is empty\n", *dataPath)
		os.Exit(1)
	}

	var tok *tokenizer.Tokenizer
	if *tokPath != "" {
		gf, err := gguf.Open(*tokPath)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error opening -tokenizer %q: %v\n", *tokPath, err)
			os.Exit(1)
		}
		tok, err = tokenizer.FromGGUF(gf)
		gf.Close()
		if err != nil {
			fmt.Fprintf(os.Stderr, "error loading tokenizer from %q: %v\n", *tokPath, err)
			os.Exit(1)
		}
		fmt.Printf("[train] Loaded tokenizer from %s (vocab=%d)\n", *tokPath, len(tok.Vocab))
	} else {
		fmt.Printf("[train] Training GPT-2 byte-level BPE tokenizer from scratch (target vocab=%d, corpus=%.2f MiB)...\n",
			*vocabSize, float64(len(corpus))/(1<<20))
		tok = tokenizer.TrainBPE(corpus, *vocabSize)
		fmt.Printf("[train] BPE tokenizer ready: vocab=%d merges=%d\n", len(tok.Vocab), len(tok.Merges))
	}

	tokenIDs := tok.Encode(corpus, false)
	fmt.Printf("[train] Encoded corpus: %d tokens (%.2f bytes/token)\n",
		len(tokenIDs), float64(len(corpus))/float64(max(len(tokenIDs), 1)))

	cfg := cudaruntime.DefaultTrainConfig()
	cfg.Name = *name
	cfg.Arch = *arch
	cfg.VocabSize = len(tok.Vocab)
	cfg.Dim = *dim
	cfg.HiddenDim = *hiddenDim
	cfg.NLayers = *nLayers
	cfg.NHeads = *nHeads
	cfg.NKVHeads = *nKVHeads
	cfg.MaxSeqLen = *seqLen
	cfg.BatchSize = *batchSize
	cfg.GradAccumSteps = *gradAccum
	cfg.MaxSteps = *steps
	cfg.WarmupSteps = *warmup
	cfg.LR = float32(*lr)
	cfg.MinLR = float32(*minLR)
	cfg.WeightDecay = float32(*wd)
	cfg.GradClip = float32(*gradClip)
	cfg.TieEmbeddings = *tieEmb
	cfg.Optimizer = *optimizer
	cfg.MuonLR = float32(*muonLR)
	cfg.MuonSteps = *muonSteps
	cfg.UseTensorCores = *useTC
	cfg.UseINT8TC = *useINT8TC
	cfg.MasterlessFP16 = *masterlessFP16
	cfg.DisableAutoVRAM = !*autoVRAM
	if *vramBudgetMB > 0 {
		cfg.VRAMBudgetBytes = uint64(*vramBudgetMB) << 20
	}
	cfg.Seed = *seed
	cfg.DeviceIndex = *deviceIdx

	tr, err := cudaruntime.NewTrainer(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error initializing CUDA trainer: %v\n", err)
		os.Exit(1)
	}
	defer tr.Close()

	if tr.VRAMAutoNote != "" {
		fmt.Fprintf(os.Stderr, "[train] %s\n", tr.VRAMAutoNote)
	}
	fmt.Printf("[train] GPU: %s (sm_%d) | Model: %s arch=%s params=%.2fM | VRAM=%.1f MiB | opt=%s TC=%v INT8=%v SR16=%v | B=%d T=%d accum=%d\n",
		tr.Info.Name, tr.Info.SMVersion(), tr.Cfg.Name, tr.Cfg.Arch,
		float64(tr.TotalParams)/1e6, float64(tr.TotalVRAM)/(1<<20),
		tr.Cfg.Optimizer, tr.Cfg.UseTensorCores, tr.Cfg.UseINT8TC, tr.Cfg.MasterlessFP16,
		tr.Cfg.BatchSize, tr.Cfg.MaxSeqLen, tr.Cfg.GradAccumSteps)

	err = tr.TrainOnTokenStream(tokenIDs, func(s cudaruntime.TrainStepStats) {
		if *logEvery > 0 && (s.Step == 1 || s.Step%*logEvery == 0 || s.Step == cfg.MaxSteps) {
			fmt.Printf("  step %5d/%d | loss %.4f | lr %.6f | gnorm %.3f | %8.0f tok/s | elapsed %s\n",
				s.Step, cfg.MaxSteps, s.Loss, s.LR, s.GradNorm, s.TokPerSec, s.Elapsed.Round(1e8))
		}
		if *saveEvery > 0 && s.Step%*saveEvery == 0 && s.Step < cfg.MaxSteps {
			if err := tr.SaveGGUF(*outPath, tok, *exportF16); err != nil {
				fmt.Fprintf(os.Stderr, "[train] warning: checkpoint save failed: %v\n", err)
			} else {
				fmt.Printf("[train] Saved checkpoint -> %s (step %d)\n", *outPath, s.Step)
			}
		}
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "training error: %v\n", err)
		os.Exit(1)
	}

	if err := tr.SaveGGUF(*outPath, tok, *exportF16); err != nil {
		fmt.Fprintf(os.Stderr, "error saving GGUF %q: %v\n", *outPath, err)
		os.Exit(1)
	}
	fi, _ := os.Stat(*outPath)
	fmt.Printf("[train] Saved trained GGUF v3 model -> %s (%.2f MiB). Run immediately with:\n  infer run -model %s -chat=false -prompt \"...\"\n",
		*outPath, float64(fi.Size())/(1<<20), *outPath)
}

func loadTrainingCorpus(path string) (string, error) {
	st, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if !st.IsDir() {
		raw, err := os.ReadFile(path)
		if err != nil {
			return "", err
		}
		return string(raw), nil
	}
	var sb strings.Builder
	err = filepath.WalkDir(path, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		raw, rerr := os.ReadFile(p)
		if rerr != nil {
			return rerr
		}
		sb.Write(raw)
		sb.WriteByte('\n')
		return nil
	})
	return sb.String(), err
}
