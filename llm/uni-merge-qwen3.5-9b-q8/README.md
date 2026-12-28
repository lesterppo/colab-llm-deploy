# Uni-Merge-Qwen3.5-9B-General-10in1 Q8_0 — LLM/VLM worker (manual VM-side)

inclusionAI merge of 10 Qwen3.5-9B specialists (5 LLM + 5 MLLM,
CADS-Flow, zero retraining) via stock llama.cpp **b13598** prebuilt
CUDA 12.8, official in-repo GGUF **Q8_0 9,791,966,304 B (9.12 GiB)**
+ **mmproj-F16 918,168,384 B**. **GREEN on free T4 2026-12-28**
(cyc236de, rerun leg 1). OpenAI-compatible endpoint
`http://127.0.0.1:18080`, ctx 32768 proven. See DEEP_TEST.md.

Licence: Apache-2.0 subject to upstream licences of the merged
checkpoints (MIT for ornith-ai/Ornith-1.5-9B and
microsoft/Sico-GUI-9B); inclusionAI/ZoomGain-9B and
ConnorYU/Qwen3.5-9B-GRPO-ifeval-v0-think-step200 declare no explicit
checkpoint licence tag upstream (HF card, verified 2026-12-28).

## Run it (Colab T4 session, upload scripts, exec_detach each)

```bash
python3 /content/setup.py        # llama.cpp b13598 + ~10.7 GB download (~76 s)
python3 /content/serve.py 32768  # health+smoke+VRAM/speed probe; warm-up inside
python3 /content/gen.py
```

## Load-bearing rules / pitfalls

- Dense 9B, everything on GPU: `-ngl 99 --mmproj -fa on -ctk/-ctv q8_0
  --jinja --load-mode mmap --parallel 1 --cache-ram 1024
  --reasoning off -b 2048 -ub 512`. No CPU offload flags needed;
  peak VRAM only **10,251 MiB** @32k — ~5 GiB headroom (ctx >32k
  untested, KV would fit more).
- **Warm-up prompt mandatory**: cold load to health 171 s, first
  prompt then took 68 s (page-in/graph). Warm TTFT 0.14 s, warm
  decode 25.3 tok/s short. Never quote first-prompt latency as TTFT.
- **Thinking ON for arithmetic/agent work**: thinking-off battery
  53/57 with 3 arithmetic slips (347*29→10163, 7^100 mod 13→7,
  multi-turn (100−37)*2→46); all three fixed thinking-on
  (152/414/68 completion tokens). Thinking-off is fine for
  coding/tools/JSON/繁中/廣東話/vision (all perfect categories).
  Reasoning lands in `reasoning_content`, counts vs max_tokens.
- Unused `blk.32.nextn.*` (MTP) tensors in the GGUF are ignored by
  b13598 — no speculative decoding on this route; decode caps
  ~25 tok/s short, ~19 tok/s @31k ctx.
- Server warns Qwen-VL wants `--image-min-tokens 1024` for
  grounding; GUI was 5/6 synthetic without it (password-field click
  missed to x=2). Try the flag before blaming the model on real
  screenshots (untested either way).
- Port **18080**, not 8080 (Colab's own). `--cache-ram 1024`.
- `LD_LIBRARY_PATH=/content/llama:/content/cudart:/usr/lib64-nvidia`
  or silent CPU fallback (verify VRAM ~10.2 GB + tok/s together).

## Measured (2026-12-28, free T4 15,360 MiB cc7.5, 12.7 GB RAM)

Setup 76.4 s (model 51.0 s @8 streams, mmproj 4.9 s); load to
health 171.1 s; VRAM 10,161 MiB loaded / 10,251 MiB peak observed;
decode 25.3 tok/s short, 21.9 long-gen, 18.9 @31.3k ctx; prefill
841–953 tok/s on 7k–31k prompts (148 tok/s on 27-token prompt);
warm TTFT 0.14 s. Battery **53/57** exact-graded temp0 thinking-off
(coding 8/8 executed, tools 8/8, JSON 2/2, instruction 4/4,
繁中/廣東話 6/6, vision 4/4 incl. OCR MERGE-9154, GUI 5/6,
logic 3/3, math 4/5, math_hard 2/3, multiturn 2/3, needle 3/3
exact @7,322/14,622/31,297 prompt tok, stability 2/2: 20/20 short,
807-word long-gen max 8-gram repeat 1). Thinking-on: sqrt/cbrt
exact, parallel tools 2/2, agent tool-result step correct, 3/3
arithmetic retest fixed. Vendor claims vs Qwen3.5-9B base
(MATH-500 51.2→87.4, GSM8K 69.8→96.1, MMLU 67.2→86.5) are vendor
claims — no same-battery base run, not re-measured; battery shows
strong coding/tools/CJK/vision but thinking-off arithmetic is
*not* at GSM8K-96 level without thinking. Untested: ctx >32k,
real-photo vision, concurrent slots, Q4_K_M route, BF16 route.
Wrapper adapted from proven leg drivers (setup/serve are the exact
drivers run 2026-12-28); gen.py not re-run as wrapper on a fresh box.
