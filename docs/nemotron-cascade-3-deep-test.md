# Nemotron-Labs-Cascade-3-30B-A3B G3 — deep test (2026-12-26)

Free Colab T4 (Tesla T4 15,360 MiB cc7.5, driver 580.82.07, 12.7 GB
RAM, 2 CPU), account ppoppo205. Route: community G3 GGUF
`spacecatjp/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` /
`Nemotron-Labs-Cascade3-G3-Experts.gguf` (14,620,536,032 bytes,
IQ3_XXS x43 + IQ3_S x3 expert tensors) + llama.cpp b13598 ubuntu
cuda-12.8 prebuilt + cudart. Official BF16 (63.2 GB) does not fit T4.
Licence OpenMDW-1.1. Setup (download+extract) 225 s.

## Fit ladder

| Rung | VRAM MiB | Headroom | Load | Probe decode |
|---|---|---|---|---|
| ctx16384 ncmoe0 b512 ub256 | 14,245 | 1,115 | 177 s (cold) | 4.2 tok/s (first-request warmup; prompt 77 s) |
| **ctx32768 ncmoe0 b512 ub256** | **14,305** | **1,055** | 60 s | **54.5 tok/s** |

No CPU-MoE offload needed at 32k — hybrid Mamba/MoE/attn KV is small.
Winning flags: `--jinja -ngl 99 --fit off -ot token_embd.weight=CUDA0
-np 1 -fa on -b 512 -ub 256 -ctk q8_0 -ctv q8_0 -c 32768`, port 18080,
`LD_LIBRARY_PATH=/content/llama:/content/cudart:/usr/lib64-nvidia`.
RAM used ~1.5–2.3 GB (mmap). Peak VRAM under battery 14,341 MiB.

## Smoke / API / perf

- /health 200, /v1/models [cascade3], SSE streaming TTFT 0.216 s,
  malformed JSON → HTTP 400, unknown model name ignored (HTTP 200),
  determinism temp 0: 3/3 identical ("Red").
- Thinking ON by default, traces in `reasoning_content`;
  `chat_template_kwargs={"enable_thinking": false}` gives clean
  content-only (probe: 102 completion tok/2.13 s on vs 4 tok/0.19 s off).
- Decode 53.0 tok/s short, 48.7 @5,261 prompt tok, 44.1 @15,925;
  prefill 669 tok/s @5.3k, 652 @15.9k.

## Battery (68 exact-graded, temp 0, max_tokens 1536)

**58/68 as-run; 59/68 after grader correction** (l5 "They both weigh
one kilogram" was marked wrong by a same/equal keyword grader).

| Category | Score |
|---|---|
| math | 10/10 |
| coding (executed asserts) | 8/8 |
| tools (call/parallel/no-tool/error-recovery/arg-repair/result-use) | 8/8 |
| strict JSON | 6/6 |
| knowledge | 6/6 |
| summarization | 3/3 |
| needle | 2/2 — exact codes at 7,949 and **31,949** prompt tokens |
| instruction | 5/6 |
| logic | 5/8 |
| Traditional Chinese + Cantonese | 2/6 |
| multi-turn | 3/4 |
| agent loop (10-step) | 0/1 as-run |

Failure analysis: 6 fails (l1, l3, i5, z2, z4, z5) are temp-0
thinking loops — full 1,536-token budget burned in reasoning, empty
content, `finish=length`. Supplemental reruns: thinking OFF fixed
all 6 immediately (z5 off was garbled; on+4096 gave the cleanest
Cantonese explanation); thinking ON with 4,096 budget fixed 5/6
(haiku i5 still looped). z1 answered 「北京。」to a flawed
"capital of Hong Kong" prompt (defensible, kept as fail). mt2
returned empty content (1 completion token) twice with thinking on;
thinking off answered correctly.
Agent loop as-run: model emitted a premature merged `finish` +
`get_customer` call that the jinja parser garbled. V2 (no `finish`
tool, thinking on): **9/9 steps in order, no repeats, final total
675 correct**. V2 thinking off: skipped to apply_discount/
send_receipt — thinking must stay ON for agent work.

## Reasoning A/B (8 math/logic items)

Thinking on 8/8 (2,953 completion tok, 58.5 s total) vs off 8/8
(528 tok, 11.1 s) — 5.6x tokens, 5.3x latency for no accuracy gain
on this subset.

## Stability

20/20 sequential correct, VRAM flat 14,341 MiB before/after;
4 parallel requests queued on the single slot, 4/4 correct, 9.7 s
wall. No crashes.

## Samples

- Haiku: "Yellow car glides, / Over the pink dawn sky, / Ding Ding
  starts the day."
- 廣東話凍檸茶 sample fluent Cantonese with one simplified char (适).
- Sky-blue explanation: correct 3 sentences.

## Gaps

Ctx >32768 untested (config claims 1M); BF16/full-quality comparison
not run (G3 community-reported vs BF16: KL 0.0841, top-1 90.29%,
PPL 4.54 vs 4.34); vendor scores (SWE-Verified 75.7, Terminal-Bench
2.1 85.3, GPQA-Diamond 84.8, AIME26 93.8, LiveCodeBench v6 84.2)
not reproduced; no OpenCode/agent-harness live run (simulated loop
only); recipe scripts adapted from the proven drivers, not re-run
as wrappers on a fresh box.

Verdict: **GREEN** (deployment proven at ctx32768 full-GPU; capability
caveats above, esp. pitfall 40 thinking-loop rule).
