# Qwen4-35B-A3B KLX2-IQ2_XXS — LLM worker (manual VM-side)

Official Qwen/Qwen4-35B-A3B (Apache-2.0, 35B total / 3B active +
~20B PLE n-gram table) via stock llama.cpp **b13598** prebuilt
CUDA 12.8, KarLexAI low-bit GGUF **KLX2-IQ2_XXS 22.91 GB** +
mmproj-BF16 0.90 GB. **GREEN on free T4 2026-12-28** (kyu008008).
OpenAI-compatible endpoint `http://127.0.0.1:18080`, ctx 32768
proven. Beats the Strata Compact route on every axis measured;
see docs/qwen4-35b-a3b-klx2-deep-test.md.

## Run it (Colab T4 session, upload scripts, exec_detach each)

```bash
python3 /content/setup.py   # llama.cpp b13598 + 23.8 GB download
python3 /content/serve.py 32768   # or 16384; warm-up+smoke+VRAM probe
python3 /content/gen.py
```

## Load-bearing rules / pitfalls

- **PLE lazy flags mandatory**: `--load-mode mmap --lazy-mode on
  -ot per_layer_token_embd=CPU`. GPU weights ~11.09 GB; the PLE
  table stays on disk, RAM used ~3.2 GB. VRAM only 12,367 MiB
  @16k / 12,623 MiB @32k — ~3 GiB headroom.
- **Warm-up prompt mandatory**: cold load 183 s + first prompt
  154 s (PLE page-in). Warm restart 51 s + 1.4 s. Never quote
  first-prompt latency as TTFT (warm TTFT 0.42 s).
- **NO MTP head in this file**: `--spec-type draft-mtp` hard-fails
  load ("model doesn't contain MTP layers", rc=1). Do not ship
  that flag. (Agent-Venus IQ2_M has MTP and reaches 53.0 tok/s;
  this route caps ~44–48 tok/s but uses 1.67 GiB less VRAM.)
- Port **18080**, not 8080 (Colab's own). `--cache-ram 1024`.
- `LD_LIBRARY_PATH=/content/llama:/content/cudart:/usr/lib64-nvidia`
  or silent CPU fallback (verify VRAM ~12.4 GB + tok/s together).
- pi-adapted LoRA (`harness-hub/...-lora-F16.gguf`, 13.8 MB,
  `--lora`) loads fine but buys nothing: 7/8→7/8 no-think
  (−3% tokens), 8/8→8/8 think (+26% tokens). Skip it.
- GUI grounding 6/6 synthetic without `--image-min-tokens 1024`
  (server warns Qwen-VL wants it); real screenshots untested.

## Measured (2026-12-28, free T4 15,360 MiB cc7.5, 12.7 GB RAM)

Decode 44.5 tok/s short, 47.8 @8.3k prompt, 45.1 @31.3k ctx;
prefill 887–919 tok/s; battery **49/51** exact-graded temp0
thinking-off (coding 5/6, tools 8/8, vision 4/4, GUI 6/6,
繁中/廣東話 6/6); needle exact @31,308 prompt tok; stability
20/20, long-gen no loop. Untested: ctx >32k, real-photo vision,
concurrent slots, vendor KL 0.162 not re-measured.
Wrapper adapted from proven leg drivers, not re-run as wrapper
on a fresh box.
