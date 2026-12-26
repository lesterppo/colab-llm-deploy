# Nemotron-Labs-Cascade-3-30B-A3B — G3 GGUF on free Colab T4

GREEN 2026-12-26. NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (31.58B total /
~3B active MoE, NemotronH hybrid 52 layers: 23 Mamba, 23 MoE, 6 attn,
128 routed experts top-6 + 1 shared, OpenMDW-1.1). Official BF16 is
63.2 GB and does not fit a T4; this recipe serves the community G3
expert-quant GGUF (`spacecatjp/Nemotron-Labs-Cascade-3-30B-A3B-GGUF`,
`Nemotron-Labs-Cascade3-G3-Experts.gguf`, 14,620,536,032 bytes,
IQ3_XXS/IQ3_S experts) with llama.cpp **b13598** prebuilt + cudart.

## Run (VM-side, manual route)

```bash
python3 setup.py   # llama.cpp b13598 + cudart + 14.62 GB GGUF (~225 s)
python3 serve.py   # llama-server 127.0.0.1:18080, alias cascade3
python3 gen.py     # example chat completion
```

Winning flags: `--jinja -ngl 99 --fit off -ot token_embd.weight=CUDA0
-np 1 -fa on -b 512 -ub 256 -ctk q8_0 -ctv q8_0 -c 32768`, port 18080,
`LD_LIBRARY_PATH=/content/llama:/content/cudart:/usr/lib64-nvidia`
(pitfalls 16/22: missing cudart/libcuda = silent CPU fallback).
No `--n-cpu-moe` needed: the hybrid arch's KV is small, so ctx32768
fits fully on GPU despite the file size.

## Measured (free T4, 15,360 MiB, cc7.5, 12.7 GB RAM)

- VRAM 14,305 MiB @ctx32768 (peak 14,341 under load, ~1,020 MiB
  headroom); RAM used ~1.5–2.3 GB (mmap); load ~60 s warm.
- Decode 53.0 tok/s short / 48.7 @5.3k prompt / 44.1 @15.9k prompt;
  prefill ~650–670 tok/s at 5–16k prompts; streaming TTFT 0.22 s.
  First request after load pays ~80 s warmup — warm up before timing.
- Battery 58/68 exact-graded as-run (59/68 after one grader fix):
  math 10/10, coding 8/8 executed, tools 8/8, JSON 6/6, knowledge
  6/6, summary 3/3, needle 2/2 (exact at 7,949 and 31,949 prompt
  tokens), instruction 5/6, logic 5/8, zh/Cantonese 2/6, multi-turn
  3/4, agent loop 0/1 as-run (9/9 in v2 without a `finish` tool).
- Reasoning A/B (8 items): thinking on 8/8 (2,953 tok, 58.5 s) vs
  off 8/8 (528 tok, 11.1 s). Thinking on by default, traces in
  `reasoning_content`; off via
  `chat_template_kwargs={"enable_thinking": false}`.
- Stability: 20/20 sequential, VRAM flat; 4 parallel queued 4/4
  correct in 9.7 s (single slot). Deterministic at temp 0 (3/3
  identical). Malformed JSON → HTTP 400; unknown model name is
  ignored (HTTP 200).

## Caveats (pitfall 40)

- **Temp-0 thinking loops**: 6 battery items (simple logic, haiku
  format, 繁中/廣東話 prompts) burned the full 1,536-token budget in
  reasoning and returned empty content (`finish=length`). Thinking
  OFF fixed all 6 immediately; budget 4,096 fixed 5/6. Conversely
  thinking OFF broke multi-step agent discipline (skipped steps)
  while ON went 9/9. Rule: thinking ON for agent/tool work, OFF (or
  temp > 0 / larger budget) for simple, format-strict and CJK asks.
- G3 is a heavy expert quant (community-reported vs BF16: mean KL
  0.0841, top-1 90.29%, PPL 4.54 vs 4.34) — expect degradation vs
  the official weights. Vendor scores (SWE-Verified 75.7,
  Terminal-Bench 2.1 85.3, GPQA-Diamond 84.8, AIME26 93.8,
  LiveCodeBench v6 84.2) are vendor claims, not reproduced here.
- Untested: ctx >32768 (config claims 1M), BF16 comparison,
  OpenCode/agent-harness live run, vision (text-only route).

Full report: [docs/nemotron-cascade-3-deep-test.md](../../docs/nemotron-cascade-3-deep-test.md)
