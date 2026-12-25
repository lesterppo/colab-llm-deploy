#!/usr/bin/env python3
"""WeMM-Embedding-Omni-3B omni embedding worker (manual VM-side, not served).

GREEN on free Colab T4 2026-12-25: text/image/video FP16 peak VRAM 6.67 GB,
audio BF16-only peak 7.06 GB. Reads /content/wemm_embed_config.json:
{"texts": ["..."], "images": ["/content/a.png"], "videos": ["/content/a.mp4"],
 "audios": ["/content/a.wav"], "out": "/content/wemm_embed_out.npz"}
Writes npz (text/image/video/audio embeddings, 2048-d, L2-normalized as
emitted) + JSON sidecar with pairwise cosine matrices present in config.
Sequential embedding only: batched text errored in battery
(ValueError: supply original text/token IDs).

CRITICAL (pitfall 38): transformers==5.11.0 EXACT + trust_remote_code=True.
Vendor pin torchcodec==0.10.0 is ABI-broken on Colab torch 2.14.1 - install
latest torchcodec instead. FP16 load crashes on audio (whisper Q-Former
LayerNorm expected Half found BFloat16): if config has audios this worker
loads BF16 for everything (slow on T4, ~1.5 s/audio clip); otherwise FP16.
Wrapper assembled from the proven battery driver, not re-run as wrapper.
"""
import json, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==5.11.0", "qwen-vl-utils==0.0.14",
                "soundfile==0.13.1", "av==13.1.0", "accelerate", "pillow",
                "numpy"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                "torchcodec"], check=True)  # NOT vendor pin 0.10.0 (ABI)
import numpy as np, torch
from transformers import AutoModel, AutoProcessor

MID = "tencent/WeMM-Embedding-Omni-3B"
cfg = json.load(open("/content/wemm_embed_config.json"))
dtype = torch.bfloat16 if cfg.get("audios") else torch.float16
proc = AutoProcessor.from_pretrained(MID, trust_remote_code=True)
model = AutoModel.from_pretrained(MID, trust_remote_code=True, dtype=dtype,
                                  attn_implementation="sdpa").eval().to("cuda")

@torch.inference_mode()
def embed(**sample):
    inputs = proc(**sample)
    inputs = {k: (v.to("cuda") if hasattr(v, "to") else v)
              for k, v in inputs.items()}
    out = model(**inputs)
    e = out.embeddings if hasattr(out, "embeddings") else out[0]
    return e.float().cpu().numpy()[0]

groups = {}
for key, field in [("texts", "text"), ("images", "image"),
                   ("videos", "video"), ("audios", "audio")]:
    if cfg.get(key):
        groups[key] = np.stack([embed(**{field: x}) for x in cfg[key]])
        print(key, groups[key].shape, flush=True)

out = cfg.get("out", "/content/wemm_embed_out.npz")
np.savez(out, **groups)
side = {"model": MID, "dtype": str(dtype), "dim": 2048,
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "cosine": {}}
for a in groups:
    for b in groups:
        A = groups[a] / np.linalg.norm(groups[a], axis=1, keepdims=True)
        B = groups[b] / np.linalg.norm(groups[b], axis=1, keepdims=True)
        side["cosine"][f"{a}_x_{b}"] = np.round(A @ B.T, 4).tolist()
json.dump(side, open(out + ".json", "w"), indent=1)
print("peak GB", side["peak_vram_gb"])
