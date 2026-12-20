#!/usr/bin/env bash
# infer Google Colab (Linux x86_64 + NVIDIA CUDA) Build, Verify & Benchmark Script
# Run inside a Colab GPU session via:
#   colab ssh -s infer --gpu L4 --rm
#   bash scripts/colab_bench.sh [model.gguf]
set -euo pipefail

echo "=== 1. Hardware Discovery ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
lscpu | grep -E "Model name|CPU\(s\)|Flags" | head -n 5 || true

echo ""
echo "=== 2. Ensure Latest Go Toolchain ==="
if ! command -v go >/dev/null 2>&1; then
    GO_VER=$(curl -fsSL "https://go.dev/VERSION?m=text" | head -n 1)
    curl -fsSL "https://go.dev/dl/${GO_VER}.linux-amd64.tar.gz" | tar -C /usr/local -xz
    export PATH="/usr/local/go/bin:$PATH"
fi
go version

echo ""
echo "=== 3. Build infer (CGO_ENABLED=1 for libcuda.so.1 dlopen, zero CUDA SDK needed!) ==="
CGO_ENABLED=1 go build -o ./infer ./cmd/infer

echo ""
echo "=== 4. Unit Tests: x86_64 AVX2/AVX-512 Kernels + CUDA PTX JIT ==="
CGO_ENABLED=1 go test -v ./internal/kernel/... -run "TestMatVec|TestDot|TestQuest|TestRMSNorm|TestCPUFeatures"
CGO_ENABLED=1 go test -v ./internal/cuda/...

MODEL="${1:-}"
if [ -z "$MODEL" ]; then
    mkdir -p models
    MODEL="models/Qwen3-0.6B-Q8_0.gguf"
    if [ ! -f "$MODEL" ]; then
        echo ""
        echo "=== Downloading Qwen3-0.6B-Q8_0.gguf for verification ==="
        curl -fL "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf" -o "$MODEL"
    fi
fi

echo ""
echo "=== 5. CUDA vs CPU End-to-End Parity + CUDA Graph Zero-Alloc Test ==="
GO_INFER_TEST_MODEL="$MODEL" CGO_ENABLED=1 go test -v ./internal/cuda/runtime -run TestCUDAEndToEndParityAndZeroAlloc

echo ""
echo "=== 6. infer CUDA Benchmark (CUDA Graphs + dp4a + FlashDecoding) ==="
./infer bench -model "$MODEL" -device cuda -bench 128 -kv-dtype f16 -max-seq 4096
./infer bench -model "$MODEL" -device cuda -prefill-bench 512 -kv-dtype f16 -max-seq 4096

echo ""
echo "=== 7. infer x86_64 CPU Benchmark (AVX2/F16C/AVX-512) ==="
./infer bench -model "$MODEL" -device cpu -bench 64 -kv-dtype q8_0 -max-seq 4096 -quick-probe
./infer bench -model "$MODEL" -device cpu -prefill-bench 128 -kv-dtype q8_0 -max-seq 4096 -quick-probe
