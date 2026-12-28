"""Caspian OCR Mini setup on Colab: clone SDK v1.0.3, pip install .[pdf], hw probe.
CPU route (default). Weights auto-download from HF pulse-ai/Caspian-OCR-Mini on first read
(~39MB balanced all routes measured; vendor 40.73MB). Adapted from proven 2026-12-28
drivers; wrapper itself not re-run on a fresh box."""
import json, os, subprocess, sys, time
BASE = "/content/caspian"; os.makedirs(BASE, exist_ok=True)
def sh(c, check=False):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    if check and r.returncode: raise RuntimeError(c + "\n" + (r.stdout + r.stderr)[-2000:])
    return (r.stdout + r.stderr).strip()
t0 = time.time()
hw = {"gpu": sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader"),
      "cpus": os.cpu_count(), "python": sys.version.split()[0]}
print(hw, flush=True)
if not os.path.exists(f"{BASE}/repo/pyproject.toml"):
    sh(f"cd {BASE} && git clone --branch v1.0.3 --depth 1 "
       "https://github.com/Pulse-Software-Corp/caspian-ocr-mini repo", check=True)
sh(f"cd {BASE}/repo && python3 -m pip install -q '.[pdf]'", check=True)
# CUDA variant (proven slower on T4, see README): fresh env with ONLY onnxruntime-gpu.
# Do NOT pip install onnxruntime-gpu into an env that already has onnxruntime (SDK guard
# raises, and uninstalling ort-gpu removes the shared module, breaking CPU too).
print(json.dumps({"ready": True, "setup_s": round(time.time() - t0, 1), **hw}))
