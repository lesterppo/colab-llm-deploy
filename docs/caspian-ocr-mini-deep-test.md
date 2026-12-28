# Caspian OCR Mini — deep test 2026-12-28 — GREEN (CPU primary; CUDA proven, slower)

pulse-ai/Caspian-OCR-Mini (Pulse Labs, SDK 1.0.3 / model 1.0.0). Free Colab
box verified Tesla T4 15360MiB cc7.5, 2 CPU Xeon @2.00GHz, 12.67GB RAM,
Python 3.13. Setup (clone v1.0.3 + `pip install .[pdf]`) 12.3s. Recipe:
`ocr/caspian-ocr-mini/{setup,run}.py` — adapted from the proven drivers,
not re-run as a wrapper on a fresh box.

## Licence — read first

SDK/CLI Apache-2.0. **Weights: Pulse Open-Weights Model License v1.2** —
personal/education/noncommercial free; internal business/commercial use
only if group revenue **AND** outside funding are both **< US$1M**;
competitor restrictions apply. Not an OSI licence.

## Battery (synthetic rendered ground truth, 20 pages / 864 GT words)

Balanced CPU, threads=2. CER/WER **0.000** on EN print (104w), 繁體中文
print (79w), mixed EN/繁中 medical (83w), table numbers/units (56w), small
font 16–20px (156w), low contrast (104w), noise/blur (104w); blank ×2 with
0 false words. Handwriting-style fonts: Caveat cursive CER 0.000, Humor
Sans read back all-caps (casefold CER 0.0055). Rotation 90/180/270 with
canvas expansion CER 0.000 (55/55 words), 10° skew CER 0.0105. Word polygon
bbox IoU mean 0.74–0.88 by category. PDF input (2-page image PDF,
`pdf_mode=ocr`): CER 0.000 both pages (EN 55w, 繁中 39w), 1.96s.
Confidence calibration is poor: incorrect words still score 0.94–0.97 vs
correct 0.95–1.00 — do not threshold on it.

## Speed / memory / routes

- Balanced CPU threads=2 warm median: EN 0.65s, 繁中 0.99s, mixed
  0.57s/page (1.0–1.75 pages/s on 2 CPU). First page per script route
  lazy-loads (2.9–3.2s) — warm up. RSS peak 1249MB full-battery process,
  463MB fresh subset process. Weights ~38.9MB balanced all routes
  auto-downloaded from HF (vendor: 12.39MB startup / 40.73MB all routes).
- int8 CPU: identical CER/WER in every category, not faster overall here
  (mean 1.21 vs 1.26s/page incl. cold routes). Balanced is the pick.
- CUDA fp32 (fresh env, onnxruntime-gpu only): 6-page subset CER 0.000,
  VRAM peak 933MiB (GPU genuinely used), but 0.80–3.52s/page — **slower
  than CPU** (ORT conv fallback warnings on sm_75). `proven_t4=true` is
  justified by this CUDA route; CPU is the route of record.
- Baseline Tesseract 5.3.4 on the same pages: EN CER 0.000, 繁中
  0.000–0.028, mixed 0.021–0.045 (Caspian 0.000 on all).
- Vendor numbers, labelled and **not reproduced**: 443ms median /
  18.5 pages/s (their 4-core hardware; core-bound here), 73.88 seven-task
  mean and PP-OCRv6 comparisons.

## Pitfalls (pitfall 43)

Never co-install onnxruntime + onnxruntime-gpu: the SDK guard raises, and
uninstalling onnxruntime-gpu deletes the shared module, breaking CPU too
(recover by force-reinstalling CPU onnxruntime). CUDA needs a fresh env
with only onnxruntime-gpu — and on T4 it is slower than CPU anyway.

## Gaps

Synthetic rendered pages only: no real scans/photos, no real handwriting
(font-rendered only), other script routes untested, no dense/multi-column
documents, vendor benchmark suite not reproduced.
