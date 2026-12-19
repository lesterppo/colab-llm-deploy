# Konan-Embedding-21 deep test — 2026-12-19 (GREEN, free T4)

`konantech/Konan-Embedding-21` @ `d4985ca05f528dcb2ca88b0294dba329d68c0b5f`
(Apache-2.0; base Nemotron-3.5-Embed OpenMDW notices),
sentence-transformers 5.7.0 / transformers 5.24.1 / torch 2.14.1+cu130,
FP16 + SDPA (card BF16+FA2 unsuitable on sm_75), trust_remote_code=False,
Tesla T4 15360 MiB cc7.5 (kyu009009). Dim 2048, mean pooling
(include_prompt), Normalize, max_seq_length capped 8192 (default 32768).
Load 42.1 s incl. download / 26.5 s cached; peak VRAM 3,745 MiB battery.
Worker: `embedding/konan-embedding-21/gen.py` (manual, unwired).

## Critical pitfalls
- **Prompts mandatory** (pitfall 26): `prompt_name="query"` (`query: `)
  for queries, `prompt_name="document"` (`passage: `) for documents,
  no prompt for images. No-prompt ablation R@1: EN->EN 0.583, ZH->ZH
  0.472, EN->ZH **0.111**, ZH->EN **0.111** (prompted: all 1.000).
- **FP16 NaN at >=6k tokens**: finite at 5k (peak 6,537 MiB), NaN at
  6k/8k. BF16 8k CUDA OOM (SDPA math path); FP32 8k finite, 18.61 s,
  peak 13,166 MiB. Chunk to <=4-5k tokens for FP16 serving.

## Battery
36 author-synthesised EN/繁中 known pairs (29 GI/medical + 7 general, no
patient data), 12 hard negatives (number-swapped/negation), 12 EN + 12 ZH
rendered page PNGs + 4 table PNGs. Own-corpus known-pair retrieval —
not a public-benchmark claim.

Text R@1/R@5/MRR = **1.000/1.000/1.000** in all four directions
(EN->EN, ZH->ZH, EN->ZH, ZH->EN, n=36 each). Gold sims: same-lang
0.54-0.73, cross-lingual 0.32-0.60. Page images: ENq->ENpage,
ENpage->ENtext, ENpage->ZHtext, ENq->ZHpage, ZHq->ENpage,
ZHpage->ZHtext, table pages all R@1 1.000; ZHq->ZHpage 0.833,
ZHpage->ENtext 0.750 (ZH pages weakest). Shuffled-order sanity R@1
1.000; random baseline R@1 0.000 (expected 0.028).

- Hard negatives pairwise accuracy: EN 0.75, ZH 0.75, EN->ZH 0.667,
  ZH->EN 0.75 (n=12 each); augmented corpus R@1 0.917. Number/negation
  flips often outrank the true doc — not a consistency checker.
- Matryoshka truncation mean R@1: 2048/1024/512/**256-d all 1.000**,
  128-d 0.986. Ship 256-d indexes.
- Throughput: 50.2 docs/s, 252.1 queries/s (72 texts, bs16);
  EN page images 1.11/s, ZH 1.24/s (bs4). Norms 1.000.
- Dtype probe: FP16/BF16/FP32 same top-1s, cos vs FP32 ~1.000.
- Blank page sim to real pages 0.647 (image embeddings tightly
  clustered); text->page gold sims 0.13-0.33 — thresholds do not
  transfer across direction/modality.
- Long-doc needle: 4k-token doc sim 0.397 vs plain 0.129 (short needle
  0.703) — retrieval survives dilution, margin shrinks.

Verdict: excellent EN/繁中 cross-lingual + page-image retrieval at
3.7 GiB, provided prompts are always applied and docs are chunked.
