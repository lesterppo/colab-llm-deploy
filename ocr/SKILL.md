# Unlimited-OCR document OCR on Colab T4

Use this skill when the user asks to OCR a PDF or document image on
Google Colab — extract text with layout and bounding boxes, transcribe
tables or formulae, or parse a multi-page paper. Do not use it for
general chat, image generation, or training: this is a batch OCR worker,
not a served LLM.

## What it is

`baidu/Unlimited-OCR` (3B, MIT, DeepSeek-OCR-2 based: SAM ViT-B + CLIP
vision tower, DeepSeek-V2 MoE text decoder). It runs via native
HuggingFace transformers (`UnlimitedOcrForConditionalGeneration`,
`transformers>=5.21,<6` — the VM resolved 5.22.1), bf16, with a
file-based job queue. No `trust_remote_code`, no Ollama recipe, no GGUF.
Repo files: `ocr/unlimited_ocr_deploy.py` (worker v4), `ocr/score.py`
(CER/recall scorer), `ocr/README.md` (full runbook), `docs/unlimited-ocr-deep-test.md`
(full evidence, 2026-12-01), `models.json` (`ocr_workers` key).

## Verified numbers (2026-12-01, cyc236es, T4 15,360 MiB, 4 VMs)

- Load: 32–34 s, 6,469 MiB VRAM at load. Decode 32–37 tok/s.
- Single page: ~25–35 s per dense A4 page, ~11–21 s per light page.
- Full 18-page GI paper, chunked page-by-page: 18/18 pages,
  mean clean-CER 0.052, mean word recall 0.971, whole-paper recall 0.984.
  Pure-text pages: clean-CER 0.003–0.010. Live-test first page:
  912 prompt tokens, 851 gen tokens in 26.7 s (31.8 tok/s), numbers
  verbatim (RR 1.036, 95% CI 0.997–1.076, p = 0.068).
- One-shot multi-page: ceiling is **3 pages** (base mode only).
  2 pp OK (56 s, 11.3 GiB), 3 pp OK (87 s, 13.7 GiB); 4/5/18 pp all
  CUDA OOM in prefill, ~+2.4 GiB per added page. Chunk single pages
  (or ≤3-page groups) instead.
- Gundam vs base, same page: text quality identical (clean-CER ~0.010
  both; recall 0.991 vs 0.986). Base uses 289 prompt tokens vs
  gundam's 919 (~3.2x fewer), ~2 s faster per page.

## How to run it

Account rotation: `~/workspace/goals/arxiv-daily-read-and-test/hidden_files/colab_account_rotation.txt`,
pool ppoppo205 → cyc236es → kyu008008 → kyu009009 → cyc236ha → back.
2026-12-01 used cyc236es; next is kyu008008. `PYTHONPATH="$HOME/.local/lib/python3.12/site-packages"`
is REQUIRED for `colab.py` (see repo `AGENTS.md`).

```bash
colab-use-account cyc236es
cd ~/workspace/hermes-colab-cli
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages"
python3 colab.py new -s unlimited-ocr --gpu T4 --registry-file <workdir>/registry.json --json
python3 colab.py upload -s unlimited-ocr --registry-file <workdir>/registry.json \
  ocr/unlimited_ocr_deploy.py /content/ocr_worker.py
python3 colab.py upload -s unlimited-ocr --registry-file <workdir>/registry.json \
  my.pdf /content/my.pdf
python3 colab.py exec_detach -s unlimited-ocr --registry-file <workdir>/registry.json \
  -f ocr/unlimited_ocr_deploy.py
# Poll /content/ocr_status.json until stage "ready" (~2 min), then submit jobs:
#   job JSON: {"job_id": "p1", "pdf": "/content/my.pdf", "pages": [0], "dpi": 150,
#              "mode": "gundam", "prompt": "<|grounding|>Convert the document to markdown.",
#              "max_new_tokens": 4096, "multi": false, "use_chat_template": true}
#   Upload AFTER the worker is up — it creates /content/ocr_jobs/ first.
#   Results: /content/ocr_results/<job_id>.json (+ .md). Download incrementally.
python3 colab.py stop -s unlimited-ocr --registry-file <workdir>/registry.json
```

Job fields: `pages` are 0-based; `dpi` 150 tested; `max_new_tokens`
4096 covers a dense A4 page, 2048 for slides; `multi` is one forward
pass over all `pages` (base mode only, max 3 pages on T4).

## Mode rules (measured)

- A4 text pages: gundam or base, same quality — use base for speed
  unless the page needs tiles.
- Figure-dominant pages: use **gundam**. Base returned EMPTY output
  (1 token, EOS) on the figure-heavy GI p.6 (PRISMA diagram); gundam
  retry worked (recall 0.984).
- 16:9 slides: use **base only**. Gundam OOMs deterministically at
  every DPI tested (72/100/150, identical 3.21 GiB alloc failure).
  Base on the liver-deck slide: word recall 1.000, two-column order
  preserved, numbers verbatim.

## Output format — what to expect and what NOT to expect

- Output is layout-grounded, NOT markdown, and prompt-invariant:
  four different prompts ("Convert to markdown", "Free OCR.", etc.)
  on the same page all produced the same `region [x1,y1,x2,y2]text`
  lines. Do not promise markdown output or markdown tables.
- Every line carries a grounding box (`region [x1,y1,x2,y2]` +
  `<|det|>` boxes, parsed from the raw decode in the `.json`).
- Tables: detected and fully transcribed (PICO Table 1 recall 0.974)
  but flattened to running text inside `<table>` tags — no `|` pipes,
  no row boundaries. Needs a reconstruction step to become a table.
- Formulae: preserved as LaTeX verbatim
  (e.g. `\(\text{coeff}_p = \varepsilon_{j_0}\)`); CER against a
  plain-text ground truth is misleading here, word recall (0.887 on
  the mersenne-fermat page) is the fair number.
- **Silent mid-page omission (real failure mode):** on 2 of 3
  abstract/title pages the model emitted EOS mid-paragraph and
  skipped ~600 chars to the footer, reproducibly across prompts and
  modes. Word recall does not catch it (0.991 despite the drop).
  Always check output length against a cheap estimate before
  trusting EOS.

## Hard requirements and pitfalls (learned live)

- `torch.autocast("cuda", dtype=torch.bfloat16)` around `generate`
  is mandatory: the processor emits float32 `pixel_values` while the
  vision tower is bf16; without it the first conv dies with
  `Input type (float) and bias type (BFloat16) should be the same`.
- `torch.cuda.empty_cache()` + `gc.collect()` after EVERY job:
  reserved VRAM grew 6.5 → 12.4 GiB over 9 jobs without it.
  Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- `colab.py exec --code` is IPython, not bash: one simple command
  per call, `!`-prefixed; compounds with `;`, `|`, `>`, `$var` fail
  silently. Uploads 500 if the parent dir does not exist on the VM.
- Free VMs live 20–55 min under load (3 reclaims on 2026-12-01):
  download results incrementally; jobs are idempotent, model
  reloads in ~2 min. Always `stop` the session when done.
- Scoring: `ocr/score.py <ocr_md> <gt_txt> [page]` gives CER +
  word recall/precision vs PyMuPDF ground truth. Raw CER counts the
  inline `[x1,y1,x2,y2]` boxes as errors — strip them first for the
  text-accuracy (clean) CER.

## Not tested

HTTP/tunnel serving (batch queue only); the vendor
`trust_remote_code` path; non-English, handwriting, or scanned
(non-born-digital) pages. All inputs were born-digital PDFs rendered
at 150 DPI with PyMuPDF.
