"""NeuTTS Mini 1 setup on Colab (CPU TTS worker, not served).

GATED WEIGHTS — your own account, once per computer:
  1. Accept the terms at https://huggingface.co/neuphonic/neutts-mini-1
     (NeuTTS Open License 1.1: free research/non-commercial; commercial
     only below US$1M annual revenue).
  2. Either `hf auth login` / set HF_TOKEN to YOUR read token on the box,
     or download the files yourself and pass the folder to run.py
     (--model-dir DIR with neutts-backbone-q8_0.gguf 54.1MB +
     neutts-decoder-q8_0.gguf 24.5MB; + neutts-voice-encoder-q8_0.gguf
     49.2MB for cloning; + japanese/ 107MB for Japanese).
Never embed a token in code or an app. Adapted from proven 2026-12-28
drivers (local-folder route, HF_HUB_OFFLINE=1, no token on box);
wrapper itself not re-run on a fresh box.
"""
import json, os, subprocess, sys, time
def sh(c, check=False):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(c + "\n" + (r.stdout + r.stderr)[-2000:])
    return (r.stdout + r.stderr).strip()
t0 = time.time()
hw = {"gpu": sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader"),
      "cpus": os.cpu_count(), "avx2": "avx2" in sh("grep -m1 flags /proc/cpuinfo"),
      "python": sys.version.split()[0]}
print(hw, flush=True)  # GPU unused: CPU runtime, AVX2 required on x86
sh("python3 -m pip install -q 'neutts==2.0.1' soundfile", check=True)
print(json.dumps({"ready": True, "setup_s": round(time.time() - t0, 1), **hw}))
