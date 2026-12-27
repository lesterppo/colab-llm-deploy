# Neutrino-2 on free Colab T4 — REPORT (2026-12-28)

## Verdict: GREEN

Fermion Research **Neutrino-2** (26.4B looped Inkling-2-Mini compressed
to 4.80 GB) deployed and deep-tested on a free Colab **Tesla T4
(15,360 MiB, cc7.5/SM75, driver 580.82.07, 12.7 GB RAM, 2 CPU)**,
account ppoppo205, isolated registry. Runtime `fermion-research
0.3.43` (pip, closed native kernels). Battery **68/69** exact-graded,
needle exact at **100,030 prompt tokens** (131K ctx), decode
**59.7 tok/s** structured, Collider agent task 4/4 in 13.9 s.
Recipe landed in `lesterppo/colab-llm-deploy` (see landing note).

**SM75 contradiction resolved:** PyPI 0.3.8 docs said Ampere+/12 GB+
and the release post listed CUDA SM80/89/90 kernels, while the HF
card said Turing/T4 8 GB+. The actually-installed **0.3.43** doctor
reports `✓ neutrino2_runtime Tesla T4 (15.6 GB, compute 7.5)` and the
model runs fully on GPU (VRAM + tok/s below, no CPU fallback). Pin
0.3.43 — older versions may genuinely lack SM75.

Licence: **Fermion Community License 1.1** — free research/education/
personal; organisations under US$1M revenue AND US$1M funding free
with registration; larger = commercial licence. Collider CLI
Apache-2.0. Text-only (base model's vision dropped). Quantization
method undisclosed; weights load only in Fermion's runtime.

## Provision / load

- Install 46.0 s (38.3 MB wheel + 581 MB cuBLAS cu12 + 90 MB NVRTC).
- Cold serve ready **90.1 s** including download of
  `neutrino-2-server.weights` **4,795,427,584 B, SHA-256
  6829da98…ac7be verified exact** + draft head 136,455,910 B.
- Warm restarts: 20–44 s depending on ctx/KV mode.
- VRAM: 12,481 MiB ready @32k BF16 KV; 12,971 after streaming;
  peak observed **14,095 MiB** during 60k needle; 13,481 @100k needle.
  RAM used ~3.3 GB of 12,975 MiB.
- Serve banner @32k: `BF16 (GPU) · 32K ctx · draft head (tree) ·
  4 conversations at once · 2.3 GB kept free`. Auto KV switches to
  **4-bit Fermion-KV at 65k/131k** (7 / 4 conversations);
  `--kv compact` @32k → 8 conversations, VRAM 12,007 MiB.

## Speed (T4, temp 0)

| Probe | Result |
|---|---|
| Streaming TTFT (short) | 0.234 s |
| Decode structured list, effort none, spec on | **59.7 tok/s** (600 tok) |
| Same, `--no-spec` | 33.7 tok/s → **draft head = 1.77×** |
| Same, `--kv fp16` | 51.9 tok/s |
| Prefill @4,294 prompt tok | ~846 tok/s (TTFT 5.07 s) |
| Prefill @17,044 | ~835 tok/s (TTFT 20.4 s) |
| Prefill @59,910 | ~668 tok/s |
| Prefill @100,030 | ~574 tok/s |
| Concurrency aggregate 1 / 2 / 4 parallel | 61.4 / 83.5 / **96.1 tok/s** |

Note: `fermion_stats.spec_active` reported `false` even with the
draft head loaded; the --no-spec A/B (59.7 vs 33.7) is the ground
truth that speculation is active on SM75 in 0.3.43.

## Battery: 68/69 exact-graded

Effort medium, temp 0, max_tokens 2048, 213 s wall, 10,451
completion tokens. math 10/10 · logic 8/8 · knowledge 6/6 ·
coding 8/8 (executed asserts) · tools 8/8 (incl. parallel calls,
no-tool discipline, tool-result use; native `tool_calls`) ·
JSON/strict-IF 8/8 · summary 3/3 · 繁中/廣東話 5/6 ·
multilingual 3/3 · instruction 6/6 · multi-turn 3/3.

Only fail: z4 廣東話「打邊爐」— medium/none answered 烤肉 (grill);
**effort high answered correctly** （吃火鍋）. No thinking loops, no
empty content anywhere (contrast Cascade-3 pitfall 40).

Effort A/B: arithmetic 4821×37 — **none garbled** ("178,?"),
low/medium/high all exact 178377; proof and IPv4 code plausible at
all efforts, token count scales with effort. Rule: **low+ for
anything numeric; none only for structured/extractive output**.

## Long context

Needle exact at prompt tokens **11,392 / 22,714 / 30,670 (90%
depth) / 59,910 (65k ctx) / 100,030 (131k ctx, 50% depth)**.
Over-context request → clean HTTP 400 `context_length_exceeded`
with exact token count. 131K ctx serves on T4 at 12,615 MiB VRAM —
the vendor's 131K-in-6.3 GB claim is Mac RAM; on T4 the equivalent
holds in VRAM with 4-bit Fermion-KV.

## API surface / stability

- `/v1/models` [neutrino-2, context 32768/65536/131072 by --ctx];
  streaming + non-streaming; per-request `reasoning_effort`;
  `reasoning_content` separate; usage + `fermion_stats` (prefill_s,
  decode_tok_s, cached_tokens — prefix cache hit 8,192 tok on
  repeated filler).
- Stability 20/20 sequential correct; temp-0 determinism 3/3
  identical; long generation 869 tok, max 8-gram repeat 1 (no
  loops) but stopped at 298 words despite "at least 2000 words".
- Malformed JSON → 400; **unknown model name ignored (200)**;
  max_tokens → finish=length exactly.

## Agent leg (Collider)

`collider cli --base-url http://127.0.0.1:18080/v1 --no-autostart
--effort medium --temp 0`: read notes.txt + data.csv, wrote and ran
total.py, wrote summary.md — **4/4 graded** (total 3270, March 1240,
vaccine 73%), 6 tool steps, 13.9 s. Model + Collider agent logic
together; tools are Collider's, reasoning/tool-choice the model's.

## Pitfalls (recipe pitfall 41)

1. **Version matters**: 0.3.8-era docs say Ampere+/SM80+; proven
   SM75 route is **fermion-research==0.3.43**. Pin it.
2. **Restart race**: `pkill fermion serve` does not free VRAM
   instantly; starting immediately dies with "Not enough free GPU
   memory … 0.8 GB free". Wait until nvidia-smi used <1.5 GB
   (recipe serve.py does this). First 131k/compact attempts failed
   this way — infrastructure artifact, not arch block.
3. Effort none arithmetic garbling (above); z4-type CJK semantics
   need high.
4. `spec_active:false` in stats is misleading; trust A/B timing.
5. Unknown model name silently served — clients must check ids
   themselves. Long-form length instructions under-delivered.

## Vendor claims (labelled, not reproduced)

98.8% Avg-9 retention (86.97 vs 88.01; MATH-500 98.4, GPQA-Diamond
78.79 vs 85.61), 102.1 tok/s M5 MacBook Air speculative, 2,073
tok/s H100 B=288, 131K in 6.3 GB Mac RAM. Our T4 battery is a
different, smaller exact-graded suite — consistent with a strong
model, not a reproduction of their benchmarks.

## Untested / gaps

Mac/Metal + CPU NEON routes, H100 batch serving, vendor 9-benchmark
suite, vision (absent by design), effort xhigh, `--kv fkv5`
(Ampere+ only), Studio UI, Collider MCP/custom tools, >100k needle
(131k ceiling), multi-turn at 131k, fresh-box wrapper rerun
(wrapper re-run warm on the test box: setup 2.6 s / serve 31.3 s /
gen 4.7 s, all rc=0).

Evidence: `results/{hw,install,doctor,cli_info,serve_32k,battery,
perf,supp,ctx,ctx2,collider,wrapper_test}.json` in
`~/workspace/neutrino2-colab-20261228/`.
