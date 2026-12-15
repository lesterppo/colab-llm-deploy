"""Embed videos with V-JEPA 2.1 ViT-g/16 384 on Colab T4 (VM-side).

Proven route (GREEN 2026-12-15, free T4, torch 2.14.1+cu130):
mmap-extract `target_encoder` from the 16.88 GB checkpoint (never
load it whole into the 12 GB RAM cgroup), build the encoder from the
cloned facebookresearch/vjepa2 code, FP16 on GPU. Do NOT use
torch.hub.load — upstream VJEPA_BASE_URL points at localhost:8300
at commit 204698b. See setup.py header + docs/vjepa2-1-vitg-deep-test.md.

Input:  /content/embed_config.json {"videos": [paths...], "frames": 16}
        (defaults: none -> writes status only). Or import load_encoder /
        embed_video from another VM script.
Output: /content/vjepa_embeddings.npz (emb [N,1408] mean-pooled tokens,
        paths) + /content/vjepa_embed_status.json.
Preprocessing matches upstream eval: uniform frame sample, resize
short side to 438, center crop 384, ImageNet mean/std.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

sys.path.insert(0, "/content/vjepa2")
CKPT = "/content/vjepa2_1_vitg_384.pt"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def load_encoder():
    """Return (encoder_fp16_cuda_eval, info dict)."""
    from app.vjepa_2_1.models import vision_transformer as vt
    t = time.time()
    sd_all = torch.load(CKPT, map_location="cpu", mmap=True,
                        weights_only=False)
    enc_sd = {k.replace("module.", "").replace("backbone.", ""): v
              for k, v in sd_all["target_encoder"].items()}
    enc = vt.vit_giant_xformers(
        patch_size=16, img_size=(384, 384), num_frames=64, tubelet_size=2,
        use_sdpa=True, use_SiLU=False, wide_SiLU=True, uniform_power=False,
        use_rope=True, img_temporal_dim_size=1, interpolate_rope=True)
    msg = enc.load_state_dict(enc_sd, strict=False)
    del sd_all, enc_sd
    enc = enc.half().cuda().eval()
    info = {"load_secs": round(time.time() - t, 1),
            "params": int(sum(p.numel() for p in enc.parameters())),
            "missing": list(msg.missing_keys),
            "unexpected": list(msg.unexpected_keys),
            "vram_loaded_mib": torch.cuda.memory_allocated() // 2**20}
    return enc, info


def read_clip_tensor(path, frames=16):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(0, max(n - 1, 0), frames).round().astype(int)
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            fr = out[-1] if out else np.zeros((384, 384, 3), np.uint8)
            out.append(fr.copy() if isinstance(fr, np.ndarray) else fr)
            continue
        fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        h, w = fr.shape[:2]
        s = int(384 * 256 / 224) / min(h, w)
        fr = cv2.resize(fr, (round(w * s), round(h * s)),
                        interpolation=cv2.INTER_LINEAR)
        h, w = fr.shape[:2]
        out.append(fr[(h - 384) // 2:(h - 384) // 2 + 384,
                      (w - 384) // 2:(w - 384) // 2 + 384].copy())
    cap.release()
    x = np.stack(out).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(3, 0, 1, 2).contiguous()  # C T H W


@torch.no_grad()
def embed_video(enc, path, frames=16, tokens=False):
    x = read_clip_tensor(path, frames).unsqueeze(0).cuda().half()
    with torch.autocast("cuda", dtype=torch.float16):
        y = enc(x)  # [1, (frames/2)*24*24, 1408]
    return y.float().cpu() if tokens else y.float().mean(1).cpu()


def main():
    cfg = {}
    if os.path.exists("/content/embed_config.json"):
        cfg = json.load(open("/content/embed_config.json"))
    videos = cfg.get("videos", [])
    frames = int(cfg.get("frames", 16))
    enc, info = load_encoder()
    embs, done = [], []
    for j in range(0, len(videos), 25):  # chunk: fp32 tensors are RAM-heavy
        xs = [read_clip_tensor(p, frames) for p in videos[j:j + 25]]
        for k in range(0, len(xs), 4):
            x = torch.stack(xs[k:k + 4]).cuda().half()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                y = enc(x)
            embs.append(y.float().mean(1).cpu())
            del x, y
        done.extend(videos[j:j + 25])
        del xs
    status = {"stage": "ready", **info, "n_videos": len(done),
              "frames": frames}
    if embs:
        emb = torch.cat(embs).numpy()
        np.savez("/content/vjepa_embeddings.npz", emb=emb,
                 paths=np.array(done))
        status["emb_shape"] = list(emb.shape)
    open("/content/vjepa_embed_status.json", "w").write(json.dumps(status))
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
