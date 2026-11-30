#!/usr/bin/env python3
"""Score OCR output vs pdftotext/PyMuPDF ground truth: CER + word recall.

Usage: score.py <ocr_md_or_txt> <gt_txt> [page_number]
If page_number given, scores against that page slice of the GT file
(GT files are written with '===== PAGE N =====' separators).
Prints CER, word recall, and word precision.
"""
import re
import sys


def norm(s):
    s = s.lower()
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def levenshtein(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[len(b)]


def page_slice(gt, page):
    parts = re.split(r"===== PAGE (\d+) =====", gt)
    # parts: ['', '1', text1, '2', text2, ...]
    d = {}
    for i in range(1, len(parts) - 1, 2):
        d[int(parts[i])] = parts[i + 1]
    return d.get(page, "")


def main():
    ocr_path, gt_path = sys.argv[1], sys.argv[2]
    page = int(sys.argv[3]) if len(sys.argv) > 3 else None
    ocr = open(ocr_path, encoding="utf-8", errors="replace").read()
    gt = open(gt_path, encoding="utf-8", errors="replace").read()
    if page is not None:
        gt = page_slice(gt, page)
    # Strip markdown table pipes / fences from OCR for a fair char compare
    ocr_c = norm(re.sub(r"[#*`>|]", " ", ocr))
    gt_c = norm(re.sub(r"[#*`>|]", " ", gt))
    cer = levenshtein(ocr_c, gt_c) / max(len(gt_c), 1)
    ow = set(re.findall(r"[a-z0-9][a-z0-9\-']*", ocr_c))
    gw = set(re.findall(r"[a-z0-9][a-z0-9\-']*", gt_c))
    recall = len(ow & gw) / max(len(gw), 1)
    precision = len(ow & gw) / max(len(ow), 1)
    print(f"GT chars={len(gt_c)} OCR chars={len(ocr_c)} "
          f"GT words={len(gw)} OCR words={len(ow)}")
    print(f"CER={cer:.4f}  word_recall={recall:.4f}  word_precision={precision:.4f}")
    missing = sorted(gw - ow)
    print(f"missing GT words ({len(missing)}): {missing[:40]}")


if __name__ == "__main__":
    main()
