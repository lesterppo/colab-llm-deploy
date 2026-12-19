# Konan-Embedding-21 — multimodal embedding worker (batch, not served)

`konantech/Konan-Embedding-21` @ `d4985ca` (Apache-2.0; base
Nemotron-3.5-Embed OpenMDW notices): text + page-image embeddings,
2048-d, mean pooling (include_prompt), Normalize. **GREEN on free T4
2026-12-19** (kyu009009). Manual VM-side worker, not wired into
deploy.py. Deep test:
[docs/konan-embedding-21-deep-test.md](../../docs/konan-embedding-21-deep-test.md).

## Run it
Upload `gen.py` + `/content/konan_config.json`
(`{"queries":[...],"documents":[...],"images":[...],"dim":2048}`),
exec_detach, read the `.npz` + `.npz.json` cosine sidecar.

## Load-bearing rules
- `sentence-transformers==5.7.0` / `transformers==5.24.1`, FP16 + SDPA
  (card BF16+FA2 unsuitable on sm_75), `trust_remote_code=False`,
  `max_seq_length=8192` (default 32768). Peak VRAM **3,745 MiB** battery;
  load 42.1 s incl. download, 26.5 s cached.
- **Prompts MANDATORY** (pitfall 26): queries `prompt_name="query"`
  (`query: `), documents `prompt_name="document"` (`passage: `), images
  no prompt. No-prompt ablation: cross-lingual R@1 **0.111** both ways
  (vs 1.000 prompted), ZH->ZH 0.472.
- **FP16 NaN at >=6k tokens** (finite 5k, peak 6,537 MiB): chunk to
  <=4-5k tokens. BF16 8k OOMs (SDPA math path); FP32 8k finite but
  13,166 MiB peak, 18.6 s/doc. gen.py hard-fails >5000-token docs.
- Matryoshka truncation to **256-d lossless** on the test corpus
  (128-d R@1 0.986) — truncate + renormalize to save index space.
- Hard negatives weak: number-swapped/negation pairwise accuracy only
  **0.67-0.75**; do not use raw cosine as a factual-consistency check.
  Similarity thresholds do not transfer across direction/modality
  (cross-lingual gold 0.32-0.57 vs same-lang 0.54-0.72; text->page
  0.13-0.33; blank page vs real pages 0.647).

## Measured (2026-12-19, own 36-pair EN/繁中 corpus, no patient data)
Text R@1 **1.000** all four directions (EN->EN, ZH->ZH, EN->ZH, ZH->EN);
page images mostly 1.000 (ZHq->ZHpage 0.833, ZHpage->ENtext 0.750);
table pages 1.000. Throughput 50.2 docs/s, 252 queries/s (bs16),
~1.1-1.2 page images/s (bs4). Own-corpus numbers — known-pair retrieval,
not a public-benchmark claim. Wrapper assembled from the proven battery
driver, not re-run as wrapper.
