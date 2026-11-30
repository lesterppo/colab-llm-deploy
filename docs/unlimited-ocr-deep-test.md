# Unlimited-OCR (baidu/Unlimited-OCR) — live + deep test on Colab T4

**Date:** 2026-12-01. **Account:** cyc236es (4 sessions). **GPU:** T4 15,360 MiB.
**Driver:** `ocr/unlimited_ocr_deploy.py` (native transformers path,
`UnlimitedOcrForConditionalGeneration`, transformers 5.22.1 on the VM).
**Verdict: PARTIAL — single-page OCR is GREEN and excellent; the headline
multi-page claim is RED on a free T4.**

| Check | Result |
|---|---|
| Model loads (bf16) | GREEN — 32–34 s, VRAM 6,469/15,360 MiB, peak CUDA alloc 6,362 MiB (3 VMs, identical) |
| Single-page OCR, text pages | GREEN — clean-CER 0.003–0.010, word recall 0.97–1.00 |
| Single-page OCR, full 18-page paper (chunked) | GREEN — 18/18 pages, mean clean-CER 0.052, mean word recall 0.971, whole-paper word recall 0.984 |
| One-shot multi-page ("dozens of pages in one forward pass") | RED — ceiling is **3 pages** (base); 4/5/18 pages CUDA OOM in prefill |
| Tables | PARTIAL — detected + fully transcribed, but structure flattened (no markdown table syntax) |
| Formulae | PARTIAL — LaTeX preserved verbatim; CER metric is misleading here (see §4) |
| Slides (16:9) | PARTIAL — base mode works (recall 1.000); gundam OOMs at every DPI |
| Markdown output | NOT HONORED — all prompts yield the same layout-grounded format |
| Grounding boxes | GREEN — every line carries `region [x1,y1,x2,y2]` + `<|det|>` boxes |
| Speed | 32–37 tok/s decode; ~25–35 s per dense A4 page; ~11–21 s per light page |

## 1. Setup

- `transformers>=5.21,<6` (VM resolved 5.22.1), `pymupdf`, `pillow`,
  `accelerate`. No `trust_remote_code`: the native class is used.
- **Autocast is mandatory** (`torch.autocast("cuda", dtype=torch.bfloat16)`
  around `generate`): the native processor emits float32 `pixel_values`
  while the vision tower is bf16; without it the first conv dies with
  `Input type (float) and bias type (BFloat16) should be the same`.
  That error + an `UnboundLocalError` on `torch` in the worker's except
  clause is what killed the v1 worker mid-first-job (zombie, status stuck
  at "working"). Fixed in v3/v4; see `ocr/README.md` pitfalls.
- Render: PyMuPDF at 150 DPI (vendor uses 300; 150 keeps gundam prompt
  tokens ~900/page and fits comfortably).
- 4 Colab VMs were used (3 reclaimed server-side after ~20–55 min, 1
  stopped cleanly). All test inputs are local PDFs; raw outputs +
  per-job JSON live in the test workdir (`results/`), not in this repo.

## 2. Live test (GREEN)

First successful generation (probe job, GI paper p.1, gundam, grounding
prompt): 912 prompt tokens, 851 gen tokens in 26.7 s (**31.8 tok/s**),
2,867 chars, VRAM 8,929 MiB. Output coherent from the first run: title,
authors, abstract Background/Methods/Results with numbers verbatim
(RR 1.036, 95% CI 0.997–1.076, p = 0.068, tau² = 0.0013, I² = 41.5%,
2,542 patients), LaTeX math preserved (`\(20\mathrm{mg}\)`).

## 3. The output format is layout-grounded, not markdown — prompt-invariant

Four different prompts on the same page, two modes:

| Job | Prompt | Mode | Gen tok | Output |
|---|---|---|---|---|
| probe-gi-p1 | `<\|grounding\|>Convert the document to markdown.` | gundam | 851 | layout-grounded |
| gi-p1-md-gundam | `Extract all information … into markdown format.` | gundam | 851 | layout-grounded |
| gi-p1-freeocr-gundam | `Free OCR.` | gundam | 852 | layout-grounded |
| gi-p1-md-base | `Extract all information … into markdown format.` | base | 850 | layout-grounded |

All four produce the same format — region-labelled lines with boxes:

```
title [108, 158, 892, 254]Vonoprazan-amoxicillin dual therapy versus ...
text [99, 399, 896, 465]Article type: systematic review and meta-analysis ...
table [102, 348, 898, 581]<table>ElementCriterionPopulationAdults ...
page_number [475, 950, 523, 961]-3-
```

Diffs between runs are only ±1–3 px of box jitter. The "convert to
markdown" instruction is **not honored** through the native transformers
path (the vendor's own `infer` writes the same raw output to `result.md`;
there is no markdown post-processing step in the repo). Treat this model
as a **layout-aware OCR engine**; markdown tables / clean text need a
downstream reformat step (strip `region [box]` prefixes — see §5 for the
effect on CER).

**Gundam vs base (same page, p.1):** text quality identical
(raw CER 0.1050 vs 0.1065; clean CER ~0.010 both; recall 0.991 vs 0.986).
Base uses 289 prompt tokens vs gundam's 919 (~3.2x fewer) and is ~2 s
faster per page. Use base unless a page needs the tiles (see §6, p.6).

## 4. Deep test — full 18-page GI paper, chunked (GREEN)

Every page OCR'd individually (base mode except p.3/p.4 gundam and p.6
gundam-retry). Ground truth: PyMuPDF `pdftotext` extraction. Two CERs
are reported: **raw CER** (boxes + labels counted as errors) and
**clean CER** (region labels, `[x1,y1,x2,y2]` boxes, `<table>`/` <PAGE>`
tags stripped first — the honest text-accuracy number).

| Page | Content | Clean CER | Word recall | Gen tok / s |
|---|---|---|---|---|
| 1 | title + abstract | 0.0104 | 0.991 | 851 / 26.2 |
| 2 | intro | 0.0035 | 0.997 | 1168 / 33.5 |
| 3 | Methods + Table 1 (PICO) | 0.0062 | 0.974 | 1108 / 33.3 |
| 4 | Methods + stats | 0.0067 | 1.000 | 1146 / 34.5 |
| 5 | flow text | 0.0100 | 1.000 | 409 / 11.9 |
| 6 | Fig. 1 PRISMA + §3.2 | 0.1126 | 0.984 | 506 / 15.5 (gundam) |
| 7 | results text | 0.0336 | 0.941 | 1644 / 44.6 |
| 8 | figure page | 0.3115 | 1.000 | 1331 / 36.5 |
| 9 | results text | 0.0567 | 0.996 | 1090 / 30.3 |
| 10 | figure/table | 0.1225 | 0.909 | 764 / 21.0 |
| 11 | Table | 0.0236 | 0.939 | 1158 / 32.4 |
| 12 | results text | 0.0042 | 1.000 | 1206 / 34.1 |
| 13 | results text | 0.0072 | 0.997 | 1186 / 32.5 |
| 14 | discussion | 0.0051 | 1.000 | 1044 / 28.7 |
| 15 | discussion | 0.0895 | 0.992 | 1897 / 51.5 |
| 16 | discussion | 0.0809 | 0.952 | 1728 / 47.1 |
| 17 | exclusion Table | 0.0321 | 0.797 | 1655 / 44.8 |
| 18 | reproducibility | 0.0234 | 1.000 | 334 / 11.0 |

**Aggregate: mean clean-CER 0.052 (mean raw CER 0.154), mean word recall
0.971, whole-paper word recall 0.984.** Pure-text pages transcribe at
CER 0.003–0.010 — essentially perfect. The worst pages are figure/table
pages (p.8 CER 0.312 with recall 1.000: the model transcribes figure
internals that `pdftotext` renders differently; p.17 recall 0.797: the
big exclusion table drops some PMID rows).

## 5. Silent mid-page omission (real failure mode)

On 2 of 3 abstract/title pages the model **emits EOS mid-paragraph and
skips to the footer**, silently dropping ~600 chars (~25% of the page):

- GI p.1 (all 4 runs, both modes, and the 3-page multi run): output ends
  `…subgroup-difference p =\n<|det|>page_number …-1-<|end_of_sentence|>`
  — the rest of the Results paragraph is gone, yet word recall still
  reads 0.991 (the dropped words mostly repeat words seen elsewhere).
- PSVD p.1: ends mid-sentence `…in compensated cirrhosis<EOS>`, no footer.
- Body pages p.3/p.4, mersenne p.1 complete normally with the footer.

The omission reproduces deterministically across prompts/modes. Set-based
word recall does not catch it; CER does (partially). Any production use
should check output length against a cheap estimate (e.g. GT char count
or a second pass) rather than trusting EOS.

## 6. Figure/table pages and the base-vs-gundam split

- **GI p.6 (PRISMA flow-diagram figure + §3.2 text): base mode returns
  EMPTY output** (1 token, EOS immediately, 0 chars). Gundam retry on
  the same page works: 506 tokens, recall 0.984, output starts with
  `image_caption [..]Figure 1. PRISMA 2020 flow diagram` and an `image`
  region. Figure-dominant pages need gundam.
- **Tables (GI p.3 Table 1, p.11, p.17):** the model detects the table
  region and emits `<table>…</table>` with **all cell text present**
  (p.3 recall 0.974) but **flattened to running text** — no `|` pipes, no
  header separator, no row boundaries recoverable from the output alone.
  Not a usable markdown table without a reconstruction step.
- **Liver deck slide (EASL Table 6, p.11) in base mode:** recall 1.000,
  two-column reading order preserved, numbers verbatim
  (1 in 10,000–20,000; 35.25 ± 5.80; >47 μmol/L; ~48%). Raw CER 0.258
  is box overhead; clean text is near-perfect.

## 7. One-shot multi-page: ceiling is 3 pages (RED)

Base mode, "Multi page parsing.", `<PAGE>` separators emitted correctly,
page order preserved (2-page output even caught a `poppop205` email
misread that single-page runs got right — mild multi-page degradation):

| Pages in one pass | Prompt tok | Gen tok | Time | VRAM | Result |
|---|---|---|---|---|---|
| 2 | 551 | 2,022 | 56.0 s | 11,291 MiB | OK |
| 3 | 824 | 3,148 | 87.0 s | 13,691 MiB | OK |
| 4 | ~1,100 | — | 1.2 s | — | **CUDA OOM** (768 MiB alloc, 236 MiB free) |
| 5 | ~1,400 | — | 1.4 s | — | **CUDA OOM** (3.75 GiB alloc) |
| 18 | 4,919 | — | 4.3 s | — | **CUDA OOM** (6.75 GiB alloc) |

VRAM scales ~+2.4 GiB per added page in prefill (vision global-attention
batches under the sm_75 SDPA math path — no flash kernel — materialize
multi-GiB score tensors). The "dozens of pages in one forward pass"
claim does not hold on a free T4. Chunked single-page (or ≤3-page) passes
are the working pattern; the full 18-page paper above was done that way.

## 8. Slides in gundam mode: deterministic OOM (RED)

The 16:9 liver slide OOMs in gundam mode at **every DPI tested (72/100/
150)** with the identical 3.21 GiB allocation failure, even on a fresh
worker with a clean cache — it is not the accumulation bug (§9). Base
mode on the same slide works (recall 1.000, §6). A4 portrait pages work
in gundam. Rule: **slides → base mode; A4 text → either mode.**

## 9. VRAM accumulation across jobs (fixed in worker v4)

Without a per-job `torch.cuda.empty_cache()`, the caching allocator's
reserved memory grew job-over-job (6.5 GiB after load → 12.4 GiB after
9 jobs) until a new larger allocation OOM'd — this killed the first
liver-slide attempt and the first 5-/18-page attempts. The worker now
frees the cache + `gc.collect()` after every job (success or fail) and
logs reserved memory per job; post-fix, reserved returns to 6.25 GiB
after each job and single-page jobs run indefinitely.

## 10. Formula page (mersenne-fermat, 2 pp)

p.1: 1,529 prompt tokens, 2,328 gen tokens, 69.2 s, 33.7 tok/s, VRAM
11,389 MiB. Math is rendered as LaTeX (`\( \text{coeff}_p =
\varepsilon_{j_0} \)`, `\(\pmod{2n}\)`) — correct content, but the CER
(0.544) is dominated by LaTeX-vs-plain-text representation differences
against the `pdftotext` ground truth; word recall 0.887 is the fairer
number. Treat formula CERs as not comparable to text CERs.

## 11. What was NOT tested

- Vendor `trust_remote_code` path (`model.infer` / `infer_multi`,
  transformers 4.57.1): the native path already answers the deployment
  question, and the vendor code writes the same raw layout output to
  `result.md` (no markdown post-processing exists in the repo), so a
  different output format is not expected there. One open question: the
  vendor path may handle the p.1 omission differently — untested.
- GGUF (llama.cpp PR #17400 unmerged) and AWQ fallbacks: not needed,
  native path works.
- Serving via HTTP/tunnel: not attempted — batch queue was sufficient
  and the tunnel had known Cloudflare-403 issues from this egress.
- Non-English / handwriting / scanned (non-born-digital) pages: not
  tested; all inputs were born-digital PDFs rendered at 150 DPI.

## 12. Bottom line for reuse

- **Use it for:** single-page or ≤3-page document OCR on T4; layout +
  boxes out of the box; tables transcribed (flattened); formulae as
  LaTeX; slides in base mode.
- **Do not expect:** real markdown output; >3 pages in one pass;
  gundam mode on 16:9 slides; EOS to mean "page complete" (check for
  the §5 omission on abstract pages).
- **Operating cost:** ~32 s load, ~25–35 s/dense page, ~33 tok/s,
  ~9–11 GiB VRAM during jobs; budget one Colab VM per ~30–45 min of
  work (free-tier reclaims) and download results incrementally.
