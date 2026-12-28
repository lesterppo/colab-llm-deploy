# Qwable-9B-Claude-Fable-5 Q8_0 — LLM/VLM worker (manual VM-side)

empero-ai full-parameter SFT of Qwen3.5-9B on Claude Fable-5 +
GPT-5.5 terminal traces, official GGUF **Q8_0 9,527,501,536 B
(8.87 GiB)** + **mmproj-f16 918,165,856 B** via stock llama.cpp
**b13598** prebuilt CUDA 12.8. **GREEN on free T4 2026-12-28**
(cyc236de). OpenAI-compatible endpoint `http://127.0.0.1:18080`,
ctx 32768 proven. See DEEP_TEST.md.

Licence: Apache-2.0 on the card, inherited from the Qwen3.5-9B
base — **teacher-terms caveat**: fine-tuning data is generated
traces of Claude Fable 5 and GPT-5.5 (public datasets
Glint-Research/Fable-5-traces, Roman1111111/gpt5.5-terminal);
downstream/commercial use should check the teacher providers'
terms on training from their outputs. No vendor benchmarks
(held-out loss/token-accuracy only, vendor claim).

## Run it (Colab T4 session, upload scripts, exec_detach each)

```bash
python3 /content/setup.py        # llama.cpp b13598 + ~10.4 GB download (~82 s)
python3 /content/serve.py 32768  # health+smoke+VRAM/speed probe; warm-up inside
python3 /content/gen.py
```

## Load-bearing rules / pitfalls

- Dense 9B, everything on GPU: `-ngl 99 --mmproj -fa on -ctk/-ctv q8_0
  --jinja --load-mode mmap --parallel 1 --cache-ram 1024
  --reasoning off -b 2048 -ub 512`. Peak VRAM **10,235 MiB** @32k
  — ~5 GiB headroom (ctx >32k untested).
- **Thinking default is OFF on this route** despite the card's
  "every answer begins with `<think>`": with `--reasoning off`,
  no-override requests return clean content, reasoning_len 0.
  `chat_template_kwargs={"enable_thinking": true}` enables very
  verbose reasoning in `reasoning_content` (no `<think>` tag in
  content; counts vs max_tokens). Thinking-off: battery 53/57,
  agentic 9/9 lean (168 tok/solved). Thinking-on fixed all
  arithmetic fails but cost 729/1497/239 completion tokens
  (mul/modpow/chain) — budget max_tokens >=2048 and expect
  ~45-90 s for hard arithmetic.
- Card coding sampling (temp 0.6, top_p 0.95, top_k 20,
  repeat_penalty 1.05) used for the agentic suite; battery was
  temp 0 thinking-off for Uni-Merge comparability.
- **Warm-up prompt mandatory**: cold load to health 135 s, first
  prompt then took 72 s (mmap page-in). Warm TTFT 0.20 s, warm
  decode 22.6 tok/s short, 14.4 @31.3k ctx. Never quote
  first-prompt latency as TTFT.
- Vision tower frozen/untuned per card; synthetic vision 4/4 +
  GUI 6/6 + extra OCR exact. Real screenshots untested; server
  warns Qwen-VL wants `--image-min-tokens 1024` for grounding
  (not needed for the synthetic GUI set, untested on real UI).
- Port **18080**, not 8080 (Colab's own). `--cache-ram 1024`.
- `LD_LIBRARY_PATH=/content/llama:/content/cudart:/usr/lib64-nvidia`
  or silent CPU fallback (verify VRAM ~10.2 GB + tok/s together).

## Measured (2026-12-28, free T4 15,360 MiB cc7.5, 12.7 GB RAM)

Setup 81.7 s (model 50.3 s @8 streams, mmproj 7.5 s); load to
health 135.2 s; VRAM 10,155 MiB loaded / 10,235 MiB peak observed;
decode 22.6 tok/s short, 16.6 long-gen, 14.4 @31.3k ctx; prefill
771 tok/s @31.3k; warm TTFT 0.20 s. Battery **53/57** exact-graded
temp0 thinking-off (= Uni-Merge-9B 53/57; paired: fixed mul +
gui_password, broke combin + lru). Agentic-finishing suite
**9/9**, 167.6 mean output tok/solved, 25/25 native tool calls.
Needle exact @31,297 prompt tokens; stability 20/20.
