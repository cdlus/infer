# infer: Zero-Dependency, Zero-Allocation Pure-Go LLM Inference Engine

A zero-external-dependency, zero-runtime-allocation (`0 B/op`, `0 allocs/op`, `0 GC cycles` on decode hot paths) LLM inference engine written in pure Go — combining an in-process **NVIDIA CUDA PTX compiler & runtime** (zero `cuBLAS`, zero `nvcc`, 152 kernels with 0 register spills across `sm_75`, `sm_80`, and `sm_89`), **ARM64 NEON/SDOT/SMMLA/BF16 & AMD64 AVX2 Go Assembly**, an in-process **pure-Go SPIR-V 1.6 Vulkan Compute compiler**, a **pure-Go Qualcomm Hexagon QNN HTP NPU compiler & runtime**, and an empirical **Hardware × Model AutoTuner & Co-Design Planner**.

---

## Core Architecture

### 1. Five Native Zero-Allocation Backends (`internal/backend`)
- **NVIDIA CUDA (`internal/cuda/ptx`, `internal/cuda/driver`, `internal/cuda/runtime`)**:
  - Direct CUDA Driver API loader (`libcuda.so.1` / `nvcuda.dll`) with **zero `nvcc`, zero CUDA SDK, and zero `cuBLAS`**.
  - Runtime PTX synthesizer emitting **152 native kernels** with **0 register spills** verified by `ptxas -v` across Turing (`sm_75`), Ampere (`sm_80`/`sm_86`), and Ada Lovelace (`sm_89`).
  - **W4A8 Tensor Core GEMMs**: Register-direct `16×8`/`16×16`/`16×32`/`16×64` (Exact Unsigned-Nibble Zero-Offset W4A8 via `dp4a` group-sum subtraction), `64×64` & `64×128` double-buffered `mma.m16n8k32.s8` (`cp.async.cg`, `L2::256B`, MMA-shadow W4 unpacking), and **Marlin-style Stream-K** for `B=64`.
  - **Canonical-Warp Tree FlashDecoding & 4-Warp/8-Warp GQA Multi-Seq Attention** + **Tensor-Core XQA** + **OCP FP8 E4M3** & **TurboQuant-4** KV caches.
  - **100% Lossless Speculative Decoding**: CUDA-Graphed `OPT-Tree` (2025) + `DEAGLE` (2026) confidence-gated dynamic token trees using 128-bit FP16 `argmax_top2_f16` log-odds margins, single-launch `kv_compact_tree`, Exact MIPS LM-Head, SuffixDecoding, and optional **TEAL + R-Sparse** activation sparsity.
  - **3-Stage Empirical AutoTuner** (`autotune.go`) with persistent per-GPU/model disk caching.
- **CPU (`internal/engine`, `internal/kernel`)**:
  - Hand-tuned ARM64 assembly (`asm_arm64_vec.s`, `asm_arm64_sdot.s`, `asm_arm64_smmla.s`, `asm_arm64_panel.s`, `asm_arm64_bf16.s`, `asm_arm64_turbo4.s`, `asm_arm64_kv_attn.s`, `asm_arm64_i4_ext.s`, `asm_arm64_ops.s`) + AMD64 AVX2 (`asm_amd64.s`) + optional `GOEXPERIMENT=simd`.
  - KleidiAI-style single-stream `I4` (`NR=4`) & **`Q8_0_I8` (`NR=8`)**, fused single-pass **`RMSNormQuantQ8_0`**, **Exact 4-Bit Coarse-to-Fine Residual Branch-and-Bound MIPS LM-Head** (`99.7%+` exact row pruning, `100%` bit-exact argmax), **CPU `SMMLA` Batch-4/8 Lossless Speculative Verifier** (`SuffixDecoding` + `Token Recycling`), single 64-byte-aligned arena (`internal/arena`), zero-copy OS mmap (`internal/mmap` + `internal/gguf`), and single-cacheline broadcast `ISB` worker pool (`internal/pool`).
- **Vulkan GPU (`internal/gpu/vk`, `internal/gpu/spirv`, `internal/gpu/runtime`)**:
  - Direct pure-Go Vulkan 1.4 Compute driver (`VK_QUEUE_COMPUTE_BIT`) — zero graphics pipelines, zero `glslc`/`dxc`, zero CGO.
  - In-process SPIR-V 1.3/1.6 binary synthesizer with hardware DP4A (`OpSDot`), Wave64/Wave32 subgroup shuffles, Tiled 2D GEMM Prefill, Online FlashAttention-2 + Split-K FlashDecoding, pre-recorded command buffers, autonomous 8-step GPU greedy decode bursts, and GPU-resident Sparse MoE.
- **Qualcomm Hexagon NPU (`internal/npu/qnn`, `internal/npu/runtime`)**:
  - Direct pure-Go `QnnHtp.dll` / `libQnnHtp.so` loader + zero-copy FastRPC `rpcmem` ION/DMA-BUF buffers + on-disk HTP compiled context binary caching.
  - SmartHyb `A16W8` `Conv1x1` linear lowering, **AR-8 Split-KV SuffixDecoding**, **StreamingLLM `R(-drop)` exact RoPE rolling sink-window eviction**, and an **8-slot multi-conversation LRU KV cache**.
- **Disaggregated 32K Hybrid (`internal/hybrid`)**:
  - Empirically benchmarks NPU vs GPU vs CPU prefill and decode, executing **NPU burst prefill → zero-alloc KV handoff → Dynamic 32K CPU decode (`Q8_0` or NEON `TurboQuant-4`)** with a **4-slot multi-conversation LRU KV cache**.

### 2. Advanced KV Cache & Serving (`internal/kvcache`, `internal/batch`, `internal/server`)
- **Quantized KV Precision (`-kv-dtype`)**: **`fp8`** (OCP E4M3 on CUDA, `2.0×` smaller KV VRAM), **`turbo4`** (`0.625 B/elem`, Hadamard-rotated `FWHT32` + 4-bit Lloyd-Max with FP16 sinks), **`q8_0`**, **`f16`**, and **`f32`**.
- **Quest (*ICML 2024*) + TidalDecode (*ICLR 2025*) Zero-Eviction Sparse KV Attention (`-kv-sparse`)**: Holds decode flat across 2K–8K+ with `100%` needle-in-a-haystack fidelity and `0 allocs/op`.
- **Continuous Batching & RadixAttention (`internal/batch`, `internal/pagedkv`)**: Paged KV pools with prefix-tree sharing and ragged-batch speculative verification (`EQSPEC`).
- **OpenAI-Compatible Server + Multi-Model Hot-Swap (`internal/server`, `internal/chat`)**:
  - Auto-detects GGUF chat templates (`ChatML`, `Qwen3`, `Gemma`, `Llama3`, `Phi3`, `Mistral`) and serves `/v1/chat/completions` + `/v1/models` with live `tok/s` & prefix-cache hit stats.

### 3. Model & Quantization Coverage
- **15 GGUF Quantizations**: `F32`, `F16`, `BF16`, `Q8_0`, `Q5_0`, `Q5_1`, `Q4_0`, `Q4_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`.
- **Architectures**: Llama / SmolLM2 / Mistral, Qwen2 / Qwen2.5 / Qwen3 (QK-Norm + NeoX RoPE), Gemma / Gemma 2 / Gemma 3 (GeGLU + soft-capping + 5:1 sliding window), Phi-3 / Phi-4 (fused QKV + partial RoPE), Liquid LFM2/LFM3 (Conv1D + Attention hybrid), and Sparse MoE (Mixtral, Qwen-MoE, DeepSeek-MoE, OLMoE).

---

## Quick Start

### Install / Build
```bash
# Install CLI directly (pure Go, zero external deps)
go install github.com/cdlus/infer/cmd/infer@latest

# Or build from source:
# Linux (CUDA + CPU; CGO_ENABLED=1 only for libcuda.so.1 dlopen, zero CUDA SDK required)
CGO_ENABLED=1 go build -o infer ./cmd/infer

# Windows / macOS (pure Go, zero CGO)
CGO_ENABLED=0 go build -o infer.exe ./cmd/infer
```

### CLI Usage
```bash
# NVIDIA CUDA: OpenAI-compatible server with CUDA Graphs + FP8 KV + AutoTune
infer serve -model ./models/Qwen3-4B-Q4_K_M.gguf -device cuda -kv-dtype fp8 -max-seq 4096 -addr :8080

# NVIDIA CUDA: Benchmarks (B=1, Prefill, Multi-Seq B=8..64, Lossless OPT-Tree-8 Speculative Decoding)
infer bench -model ./models/Qwen3-4B-Q4_K_M.gguf -device cuda -max-seq 4096 -bench 128 -reps 3
infer bench -model ./models/Qwen3-4B-Q4_K_M.gguf -device cuda -max-seq 4096 -prefill-bench 512 -reps 5
infer bench -model ./models/Qwen3-4B-Q4_K_M.gguf -device cuda -max-seq 4096 -batch-bench 64
infer bench -model ./models/Qwen3-4B-Q4_K_M.gguf -draft-model ./models/Qwen3-0.6B-Q4_K_M.gguf -device cuda -max-seq 4096 -spec-bench

# Disaggregated 32K Hybrid / CPU / NPU server with multi-model hot-swap
infer serve -models-dir ./models -model ./models/Qwen3-0.6B-Q8_0.gguf -device hybrid -max-seq 32768 -kv-dtype q8_0 -kv-sparse 512 -speculate -addr :8080

# One-shot generation (auto-detects GGUF chat template)
infer run -model ./models/Qwen3-4B-Q4_K_M.gguf -device cuda -prompt "Explain L1 caches in two sentences."
```

### Public Go Library API (`github.com/cdlus/infer/infer`)
Embed `infer` directly in any Go application:
```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/cdlus/infer/infer"
)

func main() {
	m, err := infer.Open("models/Qwen3-4B-Q4_K_M.gguf",
		infer.WithDevice("cuda"),
		infer.WithMaxSeqLen(4096),
		infer.WithKVDType("fp8"),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()

	res, err := m.StreamChat(context.Background(), []infer.Message{
		{Role: "system", Content: "You are a concise assistant."},
		{Role: "user", Content: "What is the capital of France?"},
	}, infer.GenerateOptions{MaxTokens: 128}, func(piece string) bool {
		fmt.Print(piece)
		return true
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("\n[%.1f tok/s | cached=%d]\n", res.TokensPerSec, res.CachedTokens)
}
```

---

## Package Layout

```text
infer/                      Public pure-Go library façade (Open, Chat, StreamChat, Generate)
cmd/infer/                  Split CLI: main.go, serve.go, run.go, bench.go, bench_spec.go
internal/
  backend/                  Unified Backend, RollingKVBackend, and SpeculativeBackend interfaces
  cuda/                     Pure-Go CUDA PTX compiler (ptx), Driver API loader (driver), AutoTuner & runtime
  engine/                   Zero-alloc CPU Transformer engine + sampler + speculative decoders
  kernel/                   Split ARM64 NEON/SDOT/SMMLA/BF16/Turbo4 + AMD64 AVX2 assembly kernels
  kvcache/                  F32/F16/FP8/Q8_0/TurboQuant-4 KV cache + exact R(-drop) RoPE eviction + snapshots
  gpu/                      Pure-Go Vulkan 1.4 driver (vk), SPIR-V 1.6 compiler (spirv), probe, runtime
  npu/                      Pure-Go Qualcomm QNN HTP loader (qnn), probe, graph builder, AR-8 runtime
  hybrid/                   Empirical NPU/GPU/CPU disaggregated hybrid router + 4-slot LRU KV cache
  batch/ & pagedkv/         Continuous batching scheduler + RadixAttention paged KV pools
  server/ & chat/           OpenAI-compatible SSE HTTP server + GGUF auto-detected chat templates
  gguf/, tokenizer/, mmap/  Zero-copy GGUF parser, BPE/SentencePiece tokenizer, OS mmap
  cache/, hwprobe/, planner/ Persistent hardware/model profile cache & empirical co-design planner
```

---

## Verified Benchmarks

### NVIDIA CUDA (`Qwen3-4B-Q4_K_M`, `max-seq=4096`, Zero `cuBLAS` / Zero `nvcc`, 152 PTX Kernels, `0` Register Spills)

#### Tesla T4 (`sm_75`, 40 SMs, 320 GB/s GDDR6, 70 W TDP)
| Benchmark | Throughput | Latency / Bandwidth | Runtime Allocs |
| --- | ---: | ---: | ---: |
| **`B=1` Exact Decode (`F16` KV)** | **`91.54 tok/s`** (`90.80` Wave v25) | `10.92 ms/tok` (`228.1 GB/s` weight BW) | **`0 B, 0 GC`** |
| **`B=1` Exact Decode (`FP8 E4M3` KV)** | **`91.21 tok/s`** | `2,985 MiB` VRAM (`2.0×` smaller KV) | **`0 B, 0 GC`** |
| **`pp512` Prefill (`W4A8 64×128`)** | **`3,460.0 tok/s`** (`3,507.8` peak) | `147.98 ms` (`81.4 tok/s` @ `pos=512`) | `16 B, 0 GC` |
| **`B=8` Multi-Seq Decode** | **`666.03 tok/s`** | `83.25 tok/s/stream` (`12.01 ms/step`) | **`0 B, 0 GC`** |
| **`B=16` Multi-Seq Decode** | **`1,065.93 tok/s`** | `66.62 tok/s/stream` (`15.01 ms/step`) | **`0 B, 0 GC`** |
| **`B=32` Multi-Seq Decode** | **`1,384.74 tok/s`** | `43.27 tok/s/stream` (`23.11 ms/step`) | **`0 B, 0 GC`** |
| **`B=64` Multi-Seq (`F16` / `FP8` KV)** | **`1,928.6` / `1,930.0 tok/s`** | `30.16 tok/s/stream` (`33.16 ms/step`) | **`0 B, 0 GC`** |

#### Lossless Speculative Decoding (`Qwen3-4B` Target + `Qwen3-0.6B` Draft, Tesla T4 — **100% `128/128` Bit-Exact, `0 B` Allocs**)
| Workload | Baseline `B=1` | Best Linear (`VocabTrim48K K=4`) | `Dual Tree-8` (Static) | **`Dual OPT-Tree-8` (Dyn)** |
| --- | ---: | ---: | ---: | ---: |
| **CodeRepeat** | `86.97 tok/s` | `156.26 tok/s` (`1.80×`) | `175.01 tok/s` (`2.01×`) | **`183.52 tok/s` (`2.11×`, `4.23` tok/rnd)** |
| **DirectTech** | `87.14 tok/s` | `96.50 tok/s` (`1.11×`) | `101.98 tok/s` (`1.17×`) | **`105.58 tok/s` (`1.21×`, `2.35` tok/rnd)** |
| **Reasoning** | `85.87 tok/s` | `117.04 tok/s` (`1.36×`) | **`132.59 tok/s` (`1.54×`)** | **`130.29 tok/s` (`1.52×`, `2.95` tok/rnd)** |

---

### Snapdragon X Elite (`X1E78100`, Windows 11 ARM64, `CGO_ENABLED=0`)

#### 32K Hybrid (`Qwen3-0.6B-Q8_0`, NPU Prefill → 0-Alloc KV Handoff → Dynamic 32K CPU Decode)
| KV Cache Mode | Short Decode (`1-tok` / `SMMLA Spec`) | `pos=2048` (`Dense → Quest+Tidal 512`) | `pos=4096` (`Dense → Quest+Tidal 512`) | `pos=8000` (`Dense → Quest+Tidal 512`) | Needle (`2.4K`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`hybrid` + `q8_0`** | **`158.2`** / **`221.7 tok/s`** | `75.2` → **`117.7 tok/s`** (`1.57×`) | `51.9` → **`111.6 tok/s`** (`2.15×`) | `28.9` → **`105.7 tok/s`** (`3.66×`) | **`100%` exact (`0 allocs`)** |
| **`hybrid` + NEON `turbo4`** | **`139.4`** / **`185+ tok/s`** | `81.7` → **`102.3 tok/s`** (`1.53×`) | `58.1` → **`106.8–111.1 tok/s`** (`1.91×`) | `32.6` → **`103.5 tok/s`** (`3.17×`) | **`100%` exact (`0 allocs`)** |

#### Pure-CPU Multi-Model Decode (`CGO_ENABLED=0`, Exact 4-Bit Residual MIPS LM-Head + SMMLA Speculation, `0 B/op`, `0 GC`)
| Model | Quant | 1-Token Decode (`tok/s`) | Effective Weight BW | Lossless SMMLA Spec (`CodeRepeat` / `Refactor` / `ColdProse`) | Runtime Allocs |
| --- | --- | ---: | ---: | ---: | ---: |
| **SmolLM2-135M-Instruct** | `Q4_K_M` | **`756.3`** (`767.4` pk) | `78.4 GB/s` (L2) | L2-resident (auto-bypass MIPS) | **`0 B, 0 GC`** |
| **Qwen3-0.6B-Instruct** (`152K`) | `Q8_0` (`Q8_0_I8`) | **`162.5`** (`168.1` real text) | **`102.9 GB/s`** | **`265.8`** (`1.68×`) / **`214.3`** (`1.42×`) / **`159.6 tok/s`** | **`0 B, 0 GC`** |
| **Gemma-3-1B-it** (`262K`) | `IQ4_XS` / `Q8_0` LM | **`145.6`** (`165.6` real text) | **`103.1 GB/s`** | **`497.1`** (**`3.28×`**) / **`158.8`** / **`129.1 tok/s`** | **`0 B, 0 GC`** |
| **Liquid LFM3-1.7B** (`128K`) | `Q4_K_M` (`Q6_K` LM) | **`84.9`** (`87.8` real text) | **`92.6 GB/s`** | Tri-Hybrid ShortConv (`ExactMIPS` `+5.5%`) | **`0 B, 0 GC`** |

---

## Verification & Cross-Platform Checks

```bash
# 3-platform static analysis (CGO_ENABLED=0)
CGO_ENABLED=0 GOOS=windows GOARCH=arm64 go vet ./...
CGO_ENABLED=0 GOOS=linux   GOARCH=arm64 go vet ./...
CGO_ENABLED=0 GOOS=linux   GOARCH=amd64 go vet ./...

# Pure-Go unit tests
go test ./infer/... ./internal/chat/... ./internal/kvcache/... ./internal/kernel/... ./internal/server/...
```
