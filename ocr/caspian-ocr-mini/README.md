# Caspian OCR Mini — CPU OCR worker (manual VM-side)

pulse-ai/Caspian-OCR-Mini (Pulse Labs, SDK 1.0.3 / model 1.0.0, Dec 2026).
ONNX pipeline: orientation + detector + router + 4 recognizers (Latin print,
handwriting, CJK, multilingual). Word text + confidence + polygon per word.
**GREEN 2026-12-28** on free Colab box (Tesla T4 present but CPU route is the
product; CUDA fp32 proven on T4 yet slower — see below).

## Licence — read first

SDK/CLI Apache-2.0. **Weights: Pulse Open-Weights Model License v1.2** —
personal/education/noncommercial free; internal business/commercial use only
if group revenue **AND** outside funding are both **< US$1M**; competitor
restrictions apply. Not an OSI licence; do not use commercially above the cap.

## Run it (Colab session, upload scripts, exec_detach setup)

```bash
python3 /content/setup.py                 # clone v1.0.3 + pip install .[pdf], ~12s
python3 /content/run.py page.png          # balanced CPU, threads=2
python3 /content/run.py doc.pdf int8 cpu 2
# or vendor CLI: pulse-caspian-ocr invoice.pdf --output words.json
```

Weights auto-download from HF on first use per script route: measured
~38.9MB balanced all routes (vendor: 12.39MB startup / 40.73MB all routes),
int8 +~0.9MB extra routes, fp32 +~54.9MB.

## Pitfalls

- **Never install onnxruntime + onnxruntime-gpu in one env**: SDK raises
  `onnxruntime and onnxruntime-gpu share a module`; uninstalling ort-gpu then
  deletes the shared module and breaks CPU too (recover:
  `pip install --force-reinstall --no-deps onnxruntime==1.32.0`).
  CUDA needs a fresh env with only onnxruntime-gpu (vendor CUDA wheel, or
  `pip install --target <dir> onnxruntime-gpu` + hide CPU dist-info).
- **CUDA on T4 is slower than CPU** (ORT conv fallback warnings on sm_75):
  subset pages 0.80–3.52s vs CPU warm 0.57–0.99s; VRAM peak 933MiB, RSS
  1029MB. Proven, not recommended. Accuracy identical (CER 0 subset).
- **First page per route is slow** (lazy recognizer download/load):
  zh first 3.17s, handwriting first 2.88s, table route 2.91s; warm after.
  Budget a warm-up page per script.
- **Confidence is poorly calibrated for errors**: correct words mean
  0.95–1.00, incorrect words still 0.94–0.97. Do not threshold at 0.9.
- int8 ≈ balanced accuracy (identical CER/WER on battery) and not faster
  on 2-CPU Colab (mean 1.21 vs 1.26s/page incl. cold routes; small-font
  slower). Balanced is the default pick.
- Rotation 90/180/270 and 10° skew handled (CER 0 / 0.0105); a page
  rotated without canvas expansion clips lines — that's input loss, not OCR.
- Humor-Sans-style all-caps handwriting font read back in caps
  (casefold CER 0.0055); Caveat cursive CER 0. Real handwriting untested.

## Measured (2026-12-28, free Colab: T4 15360MiB cc7.5, 2 CPU Xeon, 12.67GB RAM)

Synthetic ground-truth battery, 20 pages / 864 GT words, balanced threads=2:
CER/WER **0.000** on EN print (104w), 繁體中文 print (79w), mixed EN/繁中
medical (83w), table (56w), small font 16–20px (156w), low contrast (104w),
noise/blur (104w), blank ×2 (0 false words); handwriting-style fonts
casefold CER 0.000–0.0055 (74w); skew10 CER 0.0105. Overall as-graded
CER 0.0556 is dominated by caps-case + clipped-rotation artefacts above.
Word polygon bbox IoU mean 0.74–0.88 by category. PDF input (2pp image PDF,
pdf_mode=ocr): CER 0 both pages, 1.96s.
Warm latency median (threads=2): EN 0.65s, 繁中 0.99s, mixed 0.57s/page
(1.0–1.75 pages/s on 2 CPU; vendor 443ms median / 18.5 pages/s is their
4-core hardware — not reproduced, core-bound here).
RSS peak 1249MB full battery process (all routes + downloads), 463MB
fresh 5-page subset process. Tesseract 5.3.4 baseline CER: EN 0.000,
繁中 0.000–0.028, mixed 0.021–0.045 (Caspian 0.000 on same pages).
Vendor 73.88 seven-task mean is vendor-labelled, not reproduced; no real
scans/photos/handwriting tested — synthetic rendered pages only.
Wrapper adapted from proven drivers, **not re-run as a wrapper on a fresh box** (pitfall 43).
