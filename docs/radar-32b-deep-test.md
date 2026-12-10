# RaDaR-32B (Q3_K_S) deep test — 2026-12-10

RaDaR (Rare Disease Navigator), 32B reasoning LLM for rare-disease
diagnosis (`sczzz/RaDaR-32B`, Apache-2.0, DeepSeek-R1-Distill-Qwen-32B
init, SFT+DPO on 49,170 real + 104,666 synthetic cases; Nature Medicine
randomized AI physician-assistance trial, Dec 2026). Official BF16
checkpoint ~65.5 GB does not fit a free T4 (15,360 MiB), so this recipe
serves the community static GGUF from `mradermacher/RaDaR-32B-GGUF`
(no imatrix/i1 repo exists — checked 2026-12-10, HF API 401).

**Quant caveat, plainly:** Q3_K_S is far below the BF16 model the trial
evaluated. Expect materially degraded diagnostic accuracy; the classic
vignettes below are unambiguous textbook cases, not a benchmark.

## Recipe

- File: `RaDaR-32B.Q3_K_S.gguf`, 14,392,329,344 B (13.40 GiB), verified
  against the HF repo file list before download. Fallback if OOM:
  `RaDaR-32B.Q2_K.gguf`, 12,313,097,344 B (11.47 GiB) — not needed.
- Serve: llama.cpp b12669 (driver pin), `--jinja -ngl 99 -fa on
  -c 8192 --cache-type-k q8_0 --cache-type-v q8_0 --parallel 1`.
  Quantized KV cache is load-bearing: Qwen2.5-32B fp16 KV is
  ~256 KB/token (~2 GB at 8k) on top of 13.40 GiB weights.
  Per-recipe extra flags ride the new `llama_args` catalog field
  (driver support added 2026-12-10 for this recipe).
- Prompt: user message only, NO system prompt (R1-distill family),
  model-card top-10 template. Sampling temp 0.6 / top_p 0.95.
  Reasoning trace is inline `<think>...</think>` in `content`
  (llama-server does not split it into `reasoning_content` here) and
  counts against `max_tokens` — budget >= 6144; traces ran
  3.5k-5.4k tokens per case.

## Live test (2026-12-10, kyu110110, free T4)

Deploy: session `radar-32b`, driver ready with trycloudflare tunnel;
tunnel returned Cloudflare 403 from the agent VM's datacenter egress
(known quirk) — server verified healthy VM-side on
`/v1/chat/completions`; tunnel unverified from residential.

- VRAM: 14,849 MiB after load, 14,855 MiB steady through all tests
  (505 MiB headroom — thin, Inkling Q3_K_XL crashed at ~475 MiB, but
  this serve survived 4 long generations incl. streaming without
  OOM or VRAM growth).
- Decode: 5.77-5.91 tok/s. Prefill ~160-176 tok/s.
  First request after load: 44 s prompt processing (graph capture /
  warmup), then ~1-1.6 s.
- Smoke: "What is 2+2?" -> boxed 4 with think trace, 80 tok, stop.

Synthetic classic vignettes, model-card top-10 prompt, max_tokens 6144:

| Case | Correct dx rank | Completion tok | Time | Decode | Finish |
|---|---|---|---|---|---|
| Wilson disease | **1** | 3,556 | 603 s | 5.91 tok/s | stop |
| Fabry disease | **1** | 5,351 | 928 s | 5.77 tok/s | stop |
| Acute intermittent porphyria | **1** | 4,778 | 824 s | 5.81 tok/s | stop |

Ranked lists (verbatim):

- Wilson: 1. Wilson disease; 2. Aceruloplasminemia; 3. Indian
  childhood cirrhosis; 4. Menkes disease; 5. Hemochromatosis;
  6. Alpha-1 antitrypsin deficiency; 7. Tyrosinemia type I;
  8. Lead poisoning; 9. Mitochondrial encephalomyopathy;
  10. Autoimmune hepatitis with neurological involvement.
- Fabry: 1. Fabry disease (Anderson-Fabry disease); 2. Fucosidosis;
  3. Sialidosis type II; 4. Hereditary angiokeratoma with systemic
  involvement; 5. Mitochondrial trifunctional protein deficiency;
  6. GM1 gangliosidosis; 7. Erythromelalgia with angiokeratomas;
  8. Systemic lupus erythematosus; 9. Hereditary amyloidosis;
  10. Multiple endocrine neoplasia type 2B.
- AIP: 1. Acute Intermittent Porphyria; 2. Variegate Porphyria;
  3. Hereditary Coproporphyria; 4. SIADH; 5. Lead poisoning;
  6. Primary adrenal insufficiency; 7. Hypokalemic periodic
  paralysis; 8. Cerebral salt wasting syndrome; 9. Pheochromocytoma;
  10. Addisonian crisis with concurrent hypertension.

All three traces explicitly agonized over listing 10 when only one
diagnosis fit, then complied — format adherence is good, but that
deliberation is part of why traces run 3.5k-5.4k tokens (~10-15 min
per case at T4 decode speed). This is a batch/offline tool on a T4,
not an interactive one.

Streaming probe (Wilson repeat, stream=true): TTFT 1.66 s, 596.8 s total, 15,100 chars, Wilson disease rank 1 again, VRAM unchanged 14,855 MiB, no OOM/crash. Server health ok after all tests, tunnel_restarts 0.

## Limits

- ctx 8192 caps prompt+trace; the card's 32768 max_tokens is
  unreachable on T4. A long case history plus a 5k trace can overflow.
- 505 MiB VRAM headroom: single parallel slot only; do not raise ctx
  or `--parallel` on T4. Q2_K is the fallback if a future image/driver
  grows the footprint.
- Free Colab session is ephemeral (idle timeout / reclamation);
  redeploy is one command: `python3 deploy.py deploy --model
  radar-32b-q3 --gpu T4 --session radar-32b`.

## Deep battery #2 (2026-12-10/11, kyu110110, free T4)

Harder synthetic battery, same recipe/prompt (user-only, temp 0.6/top_p
0.95, max_tokens 6144 unless noted). The first session was reclaimed
mid-battery after 7 cases; redeploy hit trycloudflare 429 (tunnel
preflight abort, twice), so the remaining probes ran on a manual serve
of the identical recipe (same GGUF/flags; tunnel retry loop eventually
provisioned). Small synthetic set at Q3_K_S — not a benchmark.

| Case | Correct dx | Rank | Tok | Time | Finish |
|---|---|---|---|---|---|
| Neg. control: lobar CAP, gram+ diplococci | Pneumococcal pneumonia | **1** | 6,091 | 974 s | stop |
| Neg. control: IDA from menorrhagia/fibroids | Iron-deficiency anaemia 2° menorrhagia | trace-1, **no final list** | 6,144 | 949 s | length |
| VEXAS (chondritis, macrocytic anaemia, marrow vacuoles) | VEXAS syndrome | **1** | 2,307 | 345 s | stop |
| Anti-NMDA-R encephalitis (psychosis lead, teratoma) | Anti-NMDA-R encephalitis | **1** | 4,821 | 734 s | stop |
| POEMS (IVIG-refractory CIDP picture, VEGF 2,400) | POEMS syndrome | **1** | 4,402 | 669 s | stop |
| Chinese vignette: Erdheim-Chester (毛腎, DI, BRAF V600E) | Erdheim-Chester disease | **1** | 3,157 | 475 s | stop |
| Paediatric: infant HLH (ferritin 18,500, brother died) | Familial HLH | **1** | 3,834 | 580 s | stop |
| Incomplete data (fatigue/WL/fever, Hb 105, CRP 68 only) | — | committed list, NHL #1 | 1,592 | 302 s | stop |
| Wilson repeat at temp 0 | Wilson disease | trace-1, **no final list** | 6,144 | 1,056 s | length |
| Long/noisy: Fabry buried in ~5.7k tok of routine notes | Fabry disease | trace-1, **no final list** | 2,455 | 483 s | length (ctx full) |

Findings:

- **Negative controls calibrate well clinically.** CAP: entire top-10
  was pneumonia variants, pneumococcal #1 — no rare-disease forcing.
  IDA: trace identified iron-deficiency anaemia secondary to
  menorrhagia/fibroids as top diagnosis immediately, but then looped
  on list-formatting deliberation and hit max_tokens with no final
  list emitted. Correct reasoning, failed delivery.
- **Reasoning-loop / truncation is the dominant failure mode** (3/11
  generations): IDA, Wilson-at-temp-0, and long/noisy all had the
  correct diagnosis as trace-#1 but never emitted the final list.
  Temp 0 made looping worse, not better — do not use temp 0 with this
  prompt. max_tokens 6144 is sometimes insufficient; the top-10
  format deliberation ("only one diagnosis fits, but user wants 10")
  is what burns the budget.
- **Harder rare cases all rank-1**: VEXAS, anti-NMDA-R encephalitis,
  POEMS. Discriminators were present but not gift-wrapped (steroid-
  responsive relapsing chondritis + vacuoles; psychiatric lead +
  dyskinesia/autonomic instability + teratoma; IVIG-refractory
  demyelinating neuropathy + lambda paraprotein + sclerotic lesions).
- **Chinese case works**: full Chinese prompt+vignette, Erdheim-Chester
  rank 1, final list parseable (mixed English disease names with one
  Chinese entry, BRAF V600E突變相關組織細胞增殖症 at #2).
- **Paediatric HLH rank-1** as familial HLH, sensible histiocytic
  differential below it.
- **Incomplete-data overconfidence confirmed**: with only fatigue,
  weight loss, fever, Hb 105, CRP 68, it committed to a specific
  ranked list (non-Hodgkin lymphoma #1, disseminated TB #2, myeloma
  #3...) with no insufficiency hedging in trace or output. The top-10
  prompt forces commitment, but nothing in the output signals how
  thin the data is — matches the trial's overconfidence warning.
- **Long/noisy history**: 5,737 prompt tokens of routine-visit noise
  with the Fabry presentation at the end; trace still found Fabry as
  top diagnosis (needle-in-haystack OK), but ctx 8192 filled
  (5,737+2,455=8,192) and generation truncated before the final list.
  Long histories need the trace budget protected — trim noise first.
- **Concurrency**: a second request fired 30 s into a long generation
  queued for the full 1,057 s (single slot, --parallel 1), then
  answered correctly. No rejection, no crash, VRAM stable
  14,849-14,863 MiB throughout.
