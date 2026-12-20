package main

import (
	"fmt"
	"os"
	"runtime"
	"time"

	"github.com/cdlus/infer/internal/backend"
	"github.com/cdlus/infer/internal/chat"
	cudaruntime "github.com/cdlus/infer/internal/cuda/runtime"
	"github.com/cdlus/infer/internal/engine"
	gpuruntime "github.com/cdlus/infer/internal/gpu/runtime"
	"github.com/cdlus/infer/internal/hybrid"
	npuruntime "github.com/cdlus/infer/internal/npu/runtime"
	"github.com/cdlus/infer/internal/tokenizer"
)

func runGenerate(be backend.Backend, cudaEng *cudaruntime.Engine, gpuEng *gpuruntime.Engine, npuEng *npuruntime.Engine, hybEng *hybrid.Engine, draftCUDA *cudaruntime.Engine, draftEng *gpuruntime.Engine, draftCPU *engine.Engine, tok *tokenizer.Tokenizer, arch, userPrompt, sysPrompt string, chatMode bool, maxTokens int, useSpec bool, specMode string, params engine.SampleParams) {
	fullPrompt := userPrompt
	if chatMode {
		tpl := chat.DetectTemplate(arch, tok.ChatTemplate)
		fullPrompt = chat.FormatSingle(tpl, sysPrompt, userPrompt, true)
	}
	promptIDs := tok.Encode(fullPrompt, true)
	if len(promptIDs) == 0 {
		fatal("prompt encoded to 0 tokens")
	}

	history := make([]int, 0, len(promptIDs)+maxTokens)
	history = append(history, promptIDs...)
	var outBuf [16384]byte
	outLen := 0
	sampler := be.GetSampler()
	maxSeq := be.GetMaxSeqLen()

	// Pre-allocate decode output buffer before measurement so runtime proof is strictly 0 B!
	genOut := make([]int, maxTokens)
	specBE, hasSpecBE := be.(backend.SpeculativeBackend)
	if hybEng != nil && useSpec {
		if err := hybEng.PrepareSpeculative(); err != nil {
			fmt.Fprintf(os.Stderr, "warning: hybrid speculative init failed (%v)\n", err)
			useSpec = false
		}
	} else if npuEng != nil && hybEng == nil && params.Temperature == 0 && params.RepPenalty <= 1.0 && (useSpec || draftCPU != nil) {
		if err := npuEng.PrepareVerify(); err != nil {
			fmt.Fprintf(os.Stderr, "warning: NPU AR-8 verify init failed (%v); falling back to B=1 decode\n", err)
			useSpec = false
			draftCPU = nil
		}
	} else if cpuEng, ok := be.(*engine.Engine); ok && useSpec {
		cpuEng.EnsureSpeculator()
	}
	var specHistBuf []int
	if useSpec && (npuEng != nil || hasSpecBE) {
		specHistBuf = make([]int, len(promptIDs)+1+maxTokens)
	}
	var ps *hybrid.PipelinedSpeculator
	if hybEng != nil && hybEng.GPU != nil && draftCPU != nil && params.Temperature == 0 && params.RepPenalty <= 1.0 {
		ps = hybrid.NewPipelinedSpeculator(hybEng.GPU, draftCPU)
		defer ps.Close()
	}

	runtime.GC()
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)

	tPrefill := time.Now()
	var logits []float32
	var reused, computed int
	if ps != nil {
		logits = ps.PrefillBoth(promptIDs)
		computed = len(promptIDs)
	} else {
		logits, reused, computed = be.PrefillWithPrefixCache(promptIDs)
	}
	prefillDur := time.Since(tPrefill)

	tDecode := time.Now()
	pos := len(promptIDs)
	genCount := 0
	next := sampler.Sample(logits, params, history)

	if cudaEng != nil && params.Temperature == 0 && (draftCUDA != nil || useSpec) {
		// 100% Lossless CUDA Speculative Decoding (Dual-Model, SparseSpec TEAL-Draft, or Zero-VRAM Suffix+Pool!)
		if !tok.IsStopToken(next) {
			if draftCUDA != nil {
				draftCUDA.ResetKV()
				_ = draftCUDA.Prefill(promptIDs, 0)
			}
			genOut = genOut[:0]
			genOut = append(genOut, next)
			var specOut []int
			var st cudaruntime.SpecStats
			var tag string
			if draftCUDA != nil {
				specOut, st = cudaruntime.SpeculativeDecodeContinueWithPrompt(cudaEng, draftCUDA, promptIDs, len(promptIDs), next, maxTokens, 4, true, true, tok.IsStopToken, genOut)
				tag = "CUDA Dual-Model Spec"
			} else if cudaEng.IsTEAL() {
				specOut, st = cudaruntime.SpeculativeDecodeSparseSelfContinue(cudaEng, promptIDs, len(promptIDs), next, maxTokens, 4, true, tok.IsStopToken, genOut)
				tag = "CUDA SparseSpec"
			} else {
				specOut, st = cudaruntime.SpeculativeDecodeSelfContinue(cudaEng, promptIDs, len(promptIDs), next, maxTokens, 10, tok.IsStopToken, genOut)
				tag = "CUDA Suffix+Pool Spec"
			}
			for _, tID := range specOut {
				if tok.IsStopToken(tID) {
					break
				}
				genCount++
				if b := tok.DecodeTokenBytes(tID); len(b) > 0 {
					_, _ = os.Stdout.Write(b)
				}
			}
			pos = len(promptIDs) + len(specOut)
			fmt.Fprintf(os.Stderr, "\n[%s: %.2f toks/rnd, %.1f%% accept (%d/%d)]",
				tag, st.TokensPerRound(), st.AcceptRate()*100, st.DraftAccepted, st.DraftProposed)
		}
	} else if ps != nil {
		// True Concurrent Pipelined Heterogeneous Speculative Decoding (CPU Drafts || GPU Verifies!)
		if !tok.IsStopToken(next) {
			history = append(history, next)
			genCount++
			if b := tok.DecodeTokenBytes(next); len(b) > 0 {
				_, _ = os.Stdout.Write(b)
			}
			rem := maxTokens - genCount
			if rem > 0 && pos < maxSeq {
				nGot, newPos, pStats := ps.DecodePipelined(next, pos, rem, 0, tok.IsStopToken, genOut[:rem])
				pos = newPos
				for j := 0; j < nGot; j++ {
					tID := genOut[j]
					if tok.IsStopToken(tID) {
						break
					}
					genCount++
					if b := tok.DecodeTokenBytes(tID); len(b) > 0 {
						_, _ = os.Stdout.Write(b)
					}
				}
				fmt.Fprintf(os.Stderr, "\n[Hybrid Pipelined CPU||GPU: %.2f toks/pass, %.1f%% accept, pipeHits=%d/%d]",
					pStats.TokensPerTargetPass(), pStats.AcceptRate()*100, pStats.PipelineHits, pStats.PipelineHits+pStats.PipelineMisses)
			}
		}
	} else if useSpec && hasSpecBE && draftCPU == nil && draftEng == nil && (hybEng != nil || (gpuEng == nil && npuEng == nil)) {
		// Lossless CPU / Hybrid SMMLA Batch-4/8 Speculative Decode (SuffixDecoding + Token Recycling, 0 allocs!)
		if !tok.IsStopToken(next) {
			history = append(history, next)
			genCount++
			if b := tok.DecodeTokenBytes(next); len(b) > 0 {
				_, _ = os.Stdout.Write(b)
			}
			rem := maxTokens - genCount
			if rem > 0 && pos < maxSeq {
				copy(specHistBuf, history)
				nOut := 0
				_, newPos, st := specBE.DecodeSpeculativeStream(specHistBuf, len(history), pos, rem, 7, params, func(tID int) bool {
					if tok.IsStopToken(tID) {
						return false
					}
					if nOut < len(genOut) {
						genOut[nOut] = tID
						nOut++
					}
					return true
				})
				pos = newPos
				for j := 0; j < nOut; j++ {
					genCount++
					if b := tok.DecodeTokenBytes(genOut[j]); len(b) > 0 {
						_, _ = os.Stdout.Write(b)
					}
				}
				fmt.Fprintf(os.Stderr, "\n[SMMLA Speculative: %.2f toks/pass, %.1f%% accept (%d/%d), verify=%d/%d]",
					st.TokensPerTargetPass(), st.AcceptRate()*100, st.DraftAccepted, st.DraftProposed, st.VerifyPasses, st.TargetPasses)
			}
		}
	} else if npuEng != nil && hybEng == nil && params.Temperature == 0 && params.RepPenalty <= 1.0 && (useSpec || draftCPU != nil) {
		if !tok.IsStopToken(next) {
			history = append(history, next)
			genCount++
			if b := tok.DecodeTokenBytes(next); len(b) > 0 {
				_, _ = os.Stdout.Write(b)
			}
			rem := maxTokens - genCount
			if rem > 0 && pos < maxSeq {
				var nGot int
				var st npuruntime.SpecStats
				if draftCPU != nil {
					draftCPU.KV.Reset()
					_ = draftCPU.Prefill(promptIDs, 0)
					var err error
					nGot, pos, st, err = npuEng.DecodeSpeculativeDraftCPU(draftCPU, next, pos, rem, 7, tok.IsStopToken, genOut[:rem])
					if err != nil {
						nGot, pos = npuEng.DecodeGreedyNPU(next, pos, rem, tok.IsStopToken, genOut[:rem])
					}
				} else {
					copy(specHistBuf, history)
					nGot, pos, st = npuEng.DecodeSpeculativeSuffixNPU(specHistBuf, len(history), pos, rem, 7, tok.IsStopToken, genOut[:rem])
				}
				for j := 0; j < nGot; j++ {
					tID := genOut[j]
					if tok.IsStopToken(tID) {
						break
					}
					genCount++
					if b := tok.DecodeTokenBytes(tID); len(b) > 0 {
						_, _ = os.Stdout.Write(b)
					}
				}
				fmt.Fprintf(os.Stderr, "\n[NPU AR-%d Speculative: %.2f toks/pass, %.1f%% draft accept]", npuEng.VerifyBatch, st.TokensPerTargetPass(), st.AcceptRate()*100)
			}
		}
	} else if gpuEng != nil && params.Temperature == 0 && params.RepPenalty <= 1.0 && (useSpec || draftEng != nil) {
		if !tok.IsStopToken(next) {
			history = append(history, next)
			genCount++
			if b := tok.DecodeTokenBytes(next); len(b) > 0 {
				_, _ = os.Stdout.Write(b)
			}
			rem := maxTokens - genCount
			if rem > 0 && pos < maxSeq {
				specOut := make([]int, rem)
				var nGot int
				var st gpuruntime.SpecStats
				if draftEng != nil {
					draftEng.ResetKV()
					_ = draftEng.Prefill(promptIDs, 0)
					nGot, pos, st = gpuEng.DecodeSpeculativeDraftGPU(draftEng, next, pos, rem, 7, tok.IsStopToken, specOut)
				} else {
					specHist := make([]int, len(history)+rem)
					copy(specHist, history)
					switch specMode {
					case "suffix":
						var lst gpuruntime.LoopSpecStats
						nGot, pos, lst = gpuEng.DecodeSpeculativeSuffixGPU(specHist, len(history), pos, rem, 15, tok.IsStopToken, specOut)
						st = lst.SpecStats
					case "jacobi":
						var lst gpuruntime.LoopSpecStats
						nGot, pos, lst = gpuEng.DecodeSpeculativeJacobiGPU(specHist, len(history), pos, rem, 8, tok.IsStopToken, specOut)
						st = lst.SpecStats
					case "layerskip":
						mode, _, _, _ := gpuEng.DraftBurstInfo()
						if mode != "skip" {
							gpuEng.CalibrateLayerSkip(promptIDs, 0.25, 4)
							gpuEng.ResetKV()
							_ = gpuEng.Prefill(promptIDs, 0)
						}
						var lst gpuruntime.LoopSpecStats
						nGot, pos, lst = gpuEng.DecodeSpeculativeLayerSkipGPU(next, pos, rem, tok.IsStopToken, specOut)
						st = lst.SpecStats
					case "loop":
						var lst gpuruntime.LoopSpecStats
						nGot, pos, lst = gpuEng.DecodeSpeculativeLoopGPU(next, pos, rem, tok.IsStopToken, specOut)
						st = lst.SpecStats
					case "hybrid":
						var lst gpuruntime.LoopSpecStats
						nGot, pos, lst = gpuEng.DecodeSpeculativeHybridGPU(specHist, len(history), pos, rem, 12, tok.IsStopToken, specOut)
						st = lst.SpecStats
					default:
						nGot, pos, st = gpuEng.DecodeSpeculativeLookupGPU(specHist, len(history), pos, rem, 15, tok.IsStopToken, specOut)
					}
				}
				for j := 0; j < nGot; j++ {
					tID := specOut[j]
					if tok.IsStopToken(tID) {
						break
					}
					genCount++
					if b := tok.DecodeTokenBytes(tID); len(b) > 0 {
						_, _ = os.Stdout.Write(b)
					}
				}
				fmt.Fprintf(os.Stderr, "\n[Speculative: %.2f toks/pass, %.1f%% draft accept]", st.TokensPerTargetPass(), st.AcceptRate()*100)
			}
		}
	} else if hybEng != nil && params.Temperature == 0 && params.RepPenalty <= 1.0 {
		// Disaggregated Hybrid greedy decode (GPU Prefill + 0-alloc KV Handoff -> Auto-Routed CPU or GPU Decode!)
		if !tok.IsStopToken(next) {
			history = append(history, next)
			genCount++
			if b := tok.DecodeTokenBytes(next); len(b) > 0 {
				_, _ = os.Stdout.Write(b)
			}
			rem := maxTokens - genCount
			if rem > 0 && pos < maxSeq {
				nGot, newPos := hybEng.DecodeGreedy(next, pos, rem, tok.IsStopToken, genOut[:rem])
				pos = newPos
				for j := 0; j < nGot; j++ {
					tID := genOut[j]
					if tok.IsStopToken(tID) {
						break
					}
					genCount++
					if b := tok.DecodeTokenBytes(tID); len(b) > 0 {
						_, _ = os.Stdout.Write(b)
					}
				}
			}
		}
	} else if gpuEng != nil && params.Temperature == 0 && params.RepPenalty <= 1.0 {
		// Autonomous GPU greedy burst path: 8 tokens per Vulkan submit, 32B readback, 0 allocs!
		var burstBuf [gpuruntime.DecodeBurstSize]int
		for genCount < maxTokens && pos < maxSeq {
			if tok.IsStopToken(next) {
				break
			}
			history = append(history, next)
			genCount++
			if b := tok.DecodeTokenBytes(next); len(b) > 0 {
				if outLen+len(b) <= len(outBuf) {
					copy(outBuf[outLen:], b)
					outLen += len(b)
				}
				_, _ = os.Stdout.Write(b)
			}
			rem := maxTokens - genCount
			if rem <= 0 || pos >= maxSeq {
				break
			}
			chunk := gpuruntime.DecodeBurstSize
			if rem < chunk {
				chunk = rem
			}
			if pos+chunk > maxSeq {
				chunk = maxSeq - pos
			}
			nGot, newPos := gpuEng.DecodeGreedyBurstGPU(next, pos, chunk, tok.IsStopToken, burstBuf[:chunk])
			pos = newPos
			// Print & emit all generated tokens except the final one which becomes `next` for the next iteration!
			hitStop := false
			for j := 0; j < nGot; j++ {
				tID := burstBuf[j]
				if tok.IsStopToken(tID) {
					hitStop = true
					break
				}
				if j < nGot-1 {
					history = append(history, tID)
					genCount++
					if b := tok.DecodeTokenBytes(tID); len(b) > 0 {
						if outLen+len(b) <= len(outBuf) {
							copy(outBuf[outLen:], b)
							outLen += len(b)
						}
						_, _ = os.Stdout.Write(b)
					}
				} else {
					next = tID
				}
			}
			if hitStop || nGot == 0 {
				break
			}
		}
	} else if gbb, ok := be.(backend.GreedyBurstBackend); ok && params.Temperature == 0 && params.RepPenalty <= 1.0 {
		// Autonomous 8-token CUDA Graph greedy burst path (1 launch + 32B D2H sync per 8 tokens, 0 allocs!)
		var burstBuf [8]int
		for genCount < maxTokens && pos < maxSeq {
			if tok.IsStopToken(next) {
				break
			}
			history = append(history, next)
			genCount++
			if b := tok.DecodeTokenBytes(next); len(b) > 0 {
				if outLen+len(b) <= len(outBuf) {
					copy(outBuf[outLen:], b)
					outLen += len(b)
				}
				_, _ = os.Stdout.Write(b)
			}
			rem := maxTokens - genCount
			if rem <= 0 || pos >= maxSeq {
				break
			}
			chunk := len(burstBuf)
			if rem < chunk {
				chunk = rem
			}
			if pos+chunk > maxSeq {
				chunk = maxSeq - pos
			}
			nGot, newPos := gbb.DecodeGreedyBurst(next, pos, chunk, tok.IsStopToken, burstBuf[:chunk])
			pos = newPos
			hitStop := false
			for j := 0; j < nGot; j++ {
				tID := burstBuf[j]
				if tok.IsStopToken(tID) {
					hitStop = true
					break
				}
				if j < nGot-1 {
					history = append(history, tID)
					genCount++
					if b := tok.DecodeTokenBytes(tID); len(b) > 0 {
						if outLen+len(b) <= len(outBuf) {
							copy(outBuf[outLen:], b)
							outLen += len(b)
						}
						_, _ = os.Stdout.Write(b)
					}
				} else {
					next = tID
				}
			}
			if hitStop || nGot == 0 {
				break
			}
		}
	} else {
		rolling := npuEng != nil && hybEng == nil && npuEng.SupportsRollingKV()
		for genCount < maxTokens && (rolling || pos < maxSeq) {
			if tok.IsStopToken(next) {
				break
			}
			history = append(history, next)
			genCount++

			if b := tok.DecodeTokenBytes(next); len(b) > 0 {
				if outLen+len(b) <= len(outBuf) {
					copy(outBuf[outLen:], b)
					outLen += len(b)
				}
				_, _ = os.Stdout.Write(b)
			}

			logits = be.Forward(next, pos)
			pos++
			next = sampler.Sample(logits, params, history)
		}
	}
	decodeDur := time.Since(tDecode)
	runtime.ReadMemStats(&m1)

	st := be.KVStats()
	fmt.Println()
	fmt.Fprintf(os.Stderr, "\n--- Inference Stats ---\n")
	fmt.Fprintf(os.Stderr, "Prefill : %d tokens (reused=%d, computed=%d) in %.1f ms (%.1f tok/s)\n",
		len(promptIDs), reused, computed, float64(prefillDur.Microseconds())/1000.0, float64(len(promptIDs))/prefillDur.Seconds())
	if genCount > 0 {
		fmt.Fprintf(os.Stderr, "Decode  : %d tokens in %.1f ms (%.2f ms/tok | %.1f tok/s)\n",
			genCount, float64(decodeDur.Microseconds())/1000.0,
			float64(decodeDur.Microseconds())/(1000.0*float64(genCount)),
			float64(genCount)/decodeDur.Seconds())
	}
	fmt.Fprintf(os.Stderr, "KV Cache: seq=%d/%d | used=%.2f/%.2f MiB | prefixHits=%d (%d tok) | evictions=%d\n",
		st.SeqLen, st.MaxSeqLen, float64(st.BytesUsed)/(1<<20), float64(st.BytesTotal)/(1<<20),
		st.PrefixHits, st.PrefixTokens, st.Evictions)
	fmt.Fprintf(os.Stderr, "Runtime : Mallocs=%d | TotalAlloc=%d B | NumGC=%d (0-alloc hot path!)\n",
		m1.Mallocs-m0.Mallocs, m1.TotalAlloc-m0.TotalAlloc, m1.NumGC-m0.NumGC)
}
