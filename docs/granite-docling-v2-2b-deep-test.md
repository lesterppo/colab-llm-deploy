# Granite Docling V2 2B — deep test (2026-12-18, free T4)

Verdict: **GREEN**. IBM `ibm-granite/granite-docling-v2-2b` (Apache 2.0)
page image → DocLang → Markdown, batch worker
`ocr/granite-docling-v2-2b/gen.py` (manual VM-side, not wired into
deploy.py). Account kyu008008, Tesla T4 15,360 MiB cc7.5 verified.

## Route

transformers 5.24.1 (stock Colab; ≥5.23 required),
`AutoModelForImageTextToText`, sdpa, greedy, prompt `<doclang>`,
decode `skip_special_tokens=False`, `docling-core` Markdown export.
Pages rendered 1191×1684 (A4 @144 DPI). Load 64.4 s incl. download,
8.6 s cached; 2.20B params loaded (MTP heads not in transformers path).

**Dtype probe (load-bearing):** FP16 → overflow, output is "!" repeated
to max_new_tokens (267.6 s, 8,192 tok, invalid DocLang). BF16 → correct,
emulated on sm_75, 12.1 tok/s, peak 5,498 MiB. FP32 → correct, fastest,
peak 8,988 MiB. Battery ran FP32.

## Battery (9 synthetic ground-truth + 3 real GI paper pages)

| Page | Score | s/page | tok/s |
|---|---|---|---|
| English article (header/footer) | 8/8, order OK, header/footer tagged | 12.3 | 15.9 |
| Table, merged super-header | **21/21 cells exact** | 9.4 | 14.4 |
| Formula + code | code exact; LaTeX partly mangled | 12.5 | 16.5 |
| Chinese | 4/5 (鉍劑→鈹劑) | 10.2 | 14.6 |
| Mixed zh-en | 7/7 | 9.1 | 13.2 |
| Two-column + figure | order OK, picture/caption tagged | 8.9 | 13.5 |
| Dense small print | 4/4, all repeats | 23.9 | 20.1 |
| Rotated 180° | reads, drops author/header/footer | 11.0 | 15.8 |
| Low-res 298×421 | near-identical to full-res | 12.0 | 16.3 |
| Real GI paper pp.1–3 | title/abstract/headings/PICO table OK | 39–55 | 21 |

Markdown export succeeded 12/12. Every element carries type + location
tokens (4 per element). Merged table header propagated into Markdown
column names ("Intention-to-treat analysis - Regimen", …).

Caveat: synthetic generator dropped some words at line wraps; the model
transcribed the rendered pages faithfully (verified against page image).

## Weak spots

- FP16 unusable on T4 (overflow garbage) — FP32/BF16 only.
- Formula LaTeX: `max(0,(Q-df)/Q)` → nested-frac garble; `n_{2i}` → `n_i`;
  sentence text around formulas dropped a clause.
- Rare Chinese character substitution （鉍 bismuth → 鈹 beryllium).
- Rotated pages lose lines; figure element emits stray "Other" text.
- Throughput ~0.09 synthetic pages/s median (transformers batch-1 FP32)
  vs vendor ~10 pages/s H100 vLLM+MTP — vLLM route untested on T4.

Vendor claim 95.8% pooled content 1-NED (IBM-normalized) not reproduced
here; synthetic scores above are ours. Evidence:
`~/workspace/new-batch-20261218/docling/` (RESULT.json, SAMPLES.md,
pages/, out/).
