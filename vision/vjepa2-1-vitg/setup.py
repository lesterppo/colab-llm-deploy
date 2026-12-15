"""V-JEPA 2.1 ViT-g/16 384 setup on Colab T4 (VM-side, stage-gated).

facebookresearch/vjepa2 (MIT), checkpoint vjepa2_1_vitg_384.pt
(16.88 GB — contains encoder + target_encoder + predictor + optimizer
state; only target_encoder, 1.013B params, is needed for embedding).
GREEN 2026-12-15 on free T4. See docs/vjepa2-1-vitg-deep-test.md.

CRITICAL FIXES (do not remove):
1. Do NOT use torch.hub.load('facebookresearch/vjepa2', ...) as-is:
   src/hub/backbones.py at commit 204698b ships
   VJEPA_BASE_URL = "http://localhost:8300" (testing leftover; the real
   https://dl.fbaipublicfiles.com/vjepa2 line is commented out), so the
   hub entry tries to download from localhost and fails. This setup
   clones the repo for the model code and downloads the checkpoint
   directly from dl.fbaipublicfiles.com.
2. Do NOT torch.load the 16.88 GB checkpoint into RAM on Colab
   (12 GB cgroup -> OOM-kill). embed.py mmap-loads it and extracts
   only target_encoder.
3. FP16 on T4 (sm_75, no BF16 tensor cores). Stock SDPA is fine:
   torch 2.14 mem-efficient kernel runs on sm_75 at head_dim=64 —
   64-frame/384px (18,432 tokens) peaks ~3.0 GB VRAM, no chunked
   attention needed.
4. Keep float32 clip tensors out of lists: 250 clips x [3,16,384,384]
   fp32 = 7.1 GB RAM and OOM-killed our first deep-test run. Decode +
   crop to uint8 first, convert per chunk.

Writes /content/vjepa_setup_status.json. Run via exec_detach.
"""
import json
import os
import subprocess
import time

STATUS = "/content/vjepa_setup_status.json"
REPO = "/content/vjepa2"
CKPT = "/content/vjepa2_1_vitg_384.pt"
CKPT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt"
CKPT_BYTES = 16878318788
T0 = time.time()


def st(stage, **kw):
    d = {"stage": stage, "elapsed": round(time.time() - T0, 1), **kw}
    open(STATUS, "w").write(json.dumps(d))
    print(json.dumps(d), flush=True)


def sh(cmd, timeout=3600):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True,
                       timeout=timeout)
    print(r.stdout[-2000:], r.stderr[-1000:], flush=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd} failed rc={r.returncode}")
    return r


st("clone")
if not os.path.exists(f"{REPO}/hubconf.py"):
    sh("cd /content && git clone --depth 1 "
       "https://github.com/facebookresearch/vjepa2.git vjepa2")
commit = subprocess.run(f"cd {REPO} && git rev-parse HEAD", shell=True,
                        capture_output=True, text=True).stdout.strip()

st("download", repo_commit=commit)
if not (os.path.exists(CKPT) and os.path.getsize(CKPT) == CKPT_BYTES):
    sh(f"wget -q -c {CKPT_URL} -O {CKPT}")
assert os.path.getsize(CKPT) == CKPT_BYTES, os.path.getsize(CKPT)

# timm/einops/opencv ship with Colab; install only if missing.
st("deps")
sh("python3 -c 'import timm, einops, cv2' || "
   "pip install -q timm einops opencv-python-headless")

st("ready", repo_commit=commit, ckpt_bytes=os.path.getsize(CKPT))
