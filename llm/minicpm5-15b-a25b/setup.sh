#!/bin/bash
# MiniCPM5-15B-A2.5B Q4_K_M on Colab T4 — proven 2026-12-18 (GREEN)
# llama.cpp b12847 (card minimum; 'latest' release may have no assets) + official GGUF
set -e
BUILD=b12847; CUDA=12.8
for pair in "llama-$BUILD-bin-ubuntu-cuda-$CUDA-x64.tar.gz llama" \
            "cudart-llama-$BUILD-bin-ubuntu-cuda-$CUDA-x64.tar.gz cudart"; do
  set -- $pair
  mkdir -p /content/$2
  curl -sL --retry 3 "https://github.com/ggml-org/llama.cpp/releases/download/$BUILD/$1" -o /tmp/$1
  tar xzf /tmp/$1 -C /content/$2 --strip-components=1 2>/dev/null || tar xzf /tmp/$1 -C /content/$2
done
curl -sL --retry 3 -C - \
  "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" \
  -o /content/MiniCPM5-15B-A2.5B-Q4_K_M.gguf   # 9,115,883,936 bytes
export LD_LIBRARY_PATH=/content/llama:/content/cudart:/usr/lib64-nvidia:$LD_LIBRARY_PATH
# ctx 32768 peak VRAM 9,767 MiB on T4; thinking ON required for reliable tool calls
/content/llama/llama-server -m /content/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  -a MiniCPM5-15B-A2.5B --jinja -ngl 99 -fa on --min-p 0 -c 32768 \
  --host 127.0.0.1 --port 18080 --parallel 1
