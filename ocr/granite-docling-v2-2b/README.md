# Granite Docling V2 2B — OCR/document worker (batch, not served)

IBM `ibm-granite/granite-docling-v2-2b` (Apache 2.0, arXiv:2611.37727):
page image → DocLang markup (element type + 512-grid bounding box +
reading order; tables with merged/header cells, LaTeX formulas, code,
picture captions, page headers/footers), exportable to Markdown/HTML/JSON
via `docling-core`. Single-purpose parser — prompts are `<doclang>` plus
optional task lists (`[<table>]`, `[<formula>]`, `[<detailed>]`, …);
it does not chat or answer questions.

**GREEN on free T4 2026-12-18** (kyu008008). See
[docs/granite-docling-v2-2b-deep-test.md](../../docs/granite-docling-v2-2b-deep-test.md).

## Run it (manual VM-side, not wired into deploy.py)

```bash
# 1. T4 session via the flock wrapper (isolated registry)
# 2. Render PDF pages to PNG at 144 DPI; upload pages + gen.py to the VM
#    (colab.py upload relative remote paths land at VM root "/" — use
#     absolute remote paths or extract/move explicitly)
# 3. Optional /content/docling_config.json:
#    {"pages_dir":"/content/pages","out_dir":"/content/out","prompt":"<doclang>"}
# 4. exec_detach gen.py, poll /content/docling_status.json,
#    download /content/out/ (<name>.doclang.txt + <name>.md + timings.json)
```

## Load-bearing T4 rules

- **Dtype: FP32 or BF16 only — FP16 overflows to "!" garbage** on sm_75
  (verified live: 8,192 tokens of "!", invalid DocLang). FP32 is the
  proven route: peak VRAM 8,988 MiB, decode 13–21 tok/s. BF16 runs
  emulated: 12.1 tok/s, peak 5,498 MiB.
- transformers ≥ 5.23 (Colab stock 5.24.1 works), sdpa, greedy.
- Decode with `skip_special_tokens=False` or DocLang tags vanish.
- Load 64 s incl. download first time, ~9 s cached.

## Measured (2026-12-18)

Synthetic ground-truth pages: English 8/8, table 21/21 cells exact
(merged super-header propagated to Markdown), mixed zh-en 7/7,
two-column reading order correct, dense small print 4/4, low-res
near-identical. Real GI paper pages (144 DPI): 39–55 s/page,
title/abstract/headings/PICO table extracted, Markdown export 12/12.
Weak: LaTeX formula mangling, rare Chinese char errors (鉍→鈹),
rotated pages drop lines. Synthetic pages 8.9–23.9 s/page
(~0.09 pages/s median) — far from vendor H100 vLLM+MTP ~10 pages/s;
vLLM route untested on T4.

## vs unlimited-ocr

Docling gives structured DocLang/Markdown with true table cells and
bounding boxes; Unlimited-OCR gives layout-grounded text, flattened
tables, no Markdown, but multi-page chunking evidence on a full paper.
Pick Docling for structure/tables, Unlimited-OCR for raw text recall.
