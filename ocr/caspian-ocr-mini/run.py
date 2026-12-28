"""Caspian OCR Mini runner: python3 run.py <image-or-pdf> [precision] [device] [threads]
precision balanced|int8|fp32 (CUDA forces fp32), device cpu|cuda. Prints JSON
{pages:[{text, words:[{text,polygon,confidence}]}]}. First read per script route
lazy-downloads/loads that recognizer (seconds); warm pages ~0.6-1.0s on 2-CPU Colab."""
import json, sys, time
from pulse_caspian_ocr import CaspianOCRMini
path = sys.argv[1]
precision = sys.argv[2] if len(sys.argv) > 2 else "balanced"
device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
threads = int(sys.argv[4]) if len(sys.argv) > 4 else 2
reader = CaspianOCRMini(precision=precision, device=device, threads=threads)
try:
    t0 = time.time()
    result = reader.read_file(path, pdf_mode="ocr")
    result["_latency_s"] = round(time.time() - t0, 3)
    print(json.dumps(result, ensure_ascii=False))
finally:
    reader.close()
