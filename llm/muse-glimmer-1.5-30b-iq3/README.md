# Muse Glimmer 1.5 30B IQ3_M — agentic LLM worker (manual VM-side)

Meta Muse Glimmer 1.5 30B (29.6B dense multimodal, Apache-2.0) via
community imatrix GGUF `InterpreticAI/Muse-Glimmer-1.5-30B-imatrix-GGUF`
IQ3_M (11.93 GiB), text-only (no projector/drafter). **GREEN on
free T4 2026-12-20.** Deep test:
[docs/muse-glimmer-1.5-30b-deep-test.md](../../docs/muse-glimmer-1.5-30b-deep-test.md).

## Run it (Colab T4 session, upload scripts, exec_detach each)

```bash
python3 /content/setup.py   # lean llama.cpp build + IQ3_M download
python3 /content/serve.py   # llama-server 127.0.0.1:18080 OpenAI-compat
python3 /content/gen.py     # example, or /content/gen_config.json
```

## Load-bearing rules

- llama.cpp main (proven commit `7e9975545`) built lean:
  `GGML_CUDA_FORCE_CUBLAS=ON GGML_CUDA_FA=OFF NCCL/GRAPHS=OFF`,
  arch 75, `-j2`. Stock mmvq build untested (build time on 2 CPUs).
  `-ngl 99 -c 8192 --parallel 1`, port 18080.
- **Reasoning tokens eat max_tokens** (pitfall 31): 64-token budgets
  return empty content (needle-8k and temp-0 determinism both
  "failed" this way). Budget >=512, 1024 default in gen.py.
- 12 GB system RAM: mmap load only, no projector (IQ3+projector
  alone exceeds VRAM), ctx 8192 proven; 32k server loads but
  long-prompt needle took 967 s at 11k prompt — not a long-ctx route.
- Decode 6.42 tok/s is the lean cuBLAS route, not a model ceiling.

## Measured (2026-12-20, free T4, 66 graded items both phases)

Load 105.1 s, peak VRAM 12,851 MiB, decode 6.42 tok/s. Tools
12/12 parsed + correct tool/args; dependent/parallel/error-recovery/
invalid-arg-repair chains all OK; 10-step simulated agent task
10/10 in order, 0 repeats. Coding 8/8 + hard 6/6 executed asserts,
math 8/8. Chinese/Cantonese 4/6 graded (one HK-geography error).
Reasoning effort low vs high: both correct, 106 vs 290 tokens.
Vendor BF16/xhigh scores (DeepSWE 74.1 etc.) are NOT IQ3 numbers.
Untested: vision, 1M ctx, stock mmvq speed, DFlash drafter.
Wrapper adapted from proven drivers, **not re-run as a wrapper**.
