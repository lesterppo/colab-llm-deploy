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
