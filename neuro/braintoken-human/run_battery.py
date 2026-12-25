#!/usr/bin/env python3
"""BrainToken + Brainmu-MCP Colab T4 deep test / agentic task driver.
Phases bank to /content/bt_out/results.json after each phase.
"""
import json, os, subprocess, sys, time, traceback
from pathlib import Path

OUT = Path("/content/bt_out"); OUT.mkdir(parents=True, exist_ok=True)
R = {"phases": {}}
def bank(name, data):
    R["phases"][name] = data
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=str))
    print(f"[phase {name}] {json.dumps(data, default=str)[:900]}", flush=True)
def sh(cmd, timeout=1200):
    print("+", " ".join(cmd[:8]), "...", flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    print((p.stdout or "")[-1500:], (p.stderr or "")[-1500:], flush=True)
    return p.returncode

t0 = time.time()
# ---- phase 0: env
import platform
env = {"python": platform.python_version()}
try:
    import torch
    env.update(torch=torch.__version__, cuda=torch.cuda.is_available(),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               cap=list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
               vram_gib=round(torch.cuda.get_device_properties(0).total_memory/2**30, 2) if torch.cuda.is_available() else None)
except Exception as e:
    env["torch_err"] = str(e)
bank("env", env)

# ---- phase 1: install (pinned commits Peter approved)
BT = "git+https://github.com/BAAI-Brain-Inspired-Group/braintoken.git@15ef1c0cf94aa8a93de961e83c1c5b062464b91ae78b8fb6d775b8357d7b6be0"
MCP = "git+https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp.git@c5e7aa55358312177dd7d24572225270331d9a7e"
rc1 = sh([sys.executable, "-m", "pip", "install", "-q", BT, "scikit-learn"], 900)
rc2 = sh([sys.executable, "-m", "pip", "install", "-q", "--no-deps", MCP, "mcp==2.3.0"], 900)
bank("install", {"braintoken_rc": rc1, "mcp_nodeps_rc": rc2, "elapsed_s": round(time.time()-t0)})

# clone example data only (small repo)
if not Path("/content/braintoken/examples/data/human_eeg.npz").exists():
    sh(["git", "clone", "-q", "--depth", "1", "https://github.com/BAAI-Brain-Inspired-Group/braintoken.git", "/content/braintoken"], 600)

# ---- phase 2: weights download (human only, shared by bt + MCP)
os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download
tw = time.time()
wp = snapshot_download("baai-brain/braintoken-1221-human", local_dir="/content/weights/human",
                       allow_patterns=["config.json", "model.safetensors", "SHA256SUMS"])
wsize = Path("/content/weights/human/model.safetensors").stat().st_size
bank("weights", {"path": wp, "bytes": wsize, "gb": round(wsize/1e9, 3), "download_s": round(time.time()-tw)})

import numpy as np, torch
torch.cuda.reset_peak_memory_stats()
import braintoken as bt
tl = time.time()
tok = bt.load("/content/weights/human", device="cuda:0")
bank("load", {"load_s": round(time.time()-tl, 1), "entries": [str(e) for e in getattr(tok, "entries", [])][:20],
              "sha256": str(getattr(tok, "sha256", ""))[:16],
              "vram_after_load_gib": round(torch.cuda.memory_allocated()/2**30, 2)})

def recon_metrics(x, xh):
    x = x.astype(np.float64); xh = xh.astype(np.float64)
    rs = []
    for i in range(x.shape[0]):
        if x[i].std() > 0 and xh[i].std() > 0:
            rs.append(np.corrcoef(x[i], xh[i])[0, 1])
    err = x - xh
    snr = 10*np.log10((x**2).mean() / max((err**2).mean(), 1e-30))
    return {"r_median_channel": round(float(np.median(rs)), 5), "r_min_channel": round(float(np.min(rs)), 5),
            "r_overall": round(float(np.corrcoef(x.ravel(), xh.ravel())[0, 1]), 5),
            "snr_db": round(float(snr), 2), "rmse_uv": round(float(np.sqrt((err**2).mean())*1e6), 3),
            "signal_rms_uv": round(float(np.sqrt((x**2).mean())*1e6), 3)}

def encode_decode(signal, channels, fs, entry="human/eeg"):
    [w] = tok.prepare(entry, signal, fs=fs, channel_names=channels, n_time=signal.shape[1])
    te = time.time(); [tokens] = tok.encode(w); torch.cuda.synchronize(); enc_s = time.time()-te
    td = time.time(); [dec] = tok.decode(tokens, masks=w, tiled=True); torch.cuda.synchronize(); dec_s = time.time()-td
    vals = w.to_physical(dec)
    xh = np.asarray(vals[0, :signal.shape[0], :signal.shape[1]], dtype=np.float64)
    return w, tokens, xh, enc_s, dec_s

# ---- phase 3: human EEG motor example roundtrip + compression arithmetic
with np.load("/content/braintoken/examples/data/human_eeg.npz") as z:
    eeg, chans, fs, cue = z["eeg"], z["channels"].tolist(), float(z["fs"]), float(z["cue_s"])
w, tokens, xh, enc_s, dec_s = encode_decode(eeg, chans, fs)
ids = tokens.ids.cpu().numpy()
np.save(OUT/"human_eeg_ids.npy", ids)
ent = []
for k in range(8):
    _, c = np.unique(ids[:, k], return_counts=True); p = c/c.sum()
    ent.append({"codebook": k, "used": int(len(c)), "entropy_bits": round(float(-(p*np.log2(p)).sum()), 3)})
raw_f32 = eeg.size*4; packed = len(ids)*12; int16 = len(ids)*16
bank("human_eeg_roundtrip", {
    "shape": list(eeg.shape), "fs": fs, "cue_s": cue, "n_tokens": int(len(ids)),
    "grid": [int(g) for g in tokens.grid], "first_token_ids": ids[0].tolist(),
    "encode_s": round(enc_s, 3), "decode_s": round(dec_s, 3),
    **recon_metrics(eeg, xh),
    "compression_vs_float32_packed12B": round(raw_f32/packed, 2),
    "compression_vs_int16adc_packed12B": round(eeg.size*2/packed, 2),
    "compression_vs_float32_int16ids": round(raw_f32/int16, 2),
    "codebooks": ent,
    "peak_vram_gib": round(torch.cuda.max_memory_allocated()/2**30, 2)})

# warm latency: 5 encodes
ts = []
for _ in range(5):
    te = time.time(); tok.encode(w); torch.cuda.synchronize(); ts.append(time.time()-te)
bank("latency", {"encode_64ch_8.3s_median_s": round(float(np.median(ts)), 3), "all_s": [round(x,3) for x in ts]})

# ---- phase 4: ablations (noise / channel-shuffle / time-reverse)
rng = np.random.default_rng(0)
abl = {}
for name, sig in [("gaussian_noise_same_rms", rng.normal(0, eeg.std(), eeg.shape).astype(eeg.dtype)),
                  ("channel_shuffled", eeg[rng.permutation(eeg.shape[0])]),
                  ("time_reversed", eeg[:, ::-1].copy())]:
    try:
        _, tk2, xh2, _, _ = encode_decode(sig, chans, fs)
        abl[name] = {**recon_metrics(sig, xh2), "id_agreement_vs_orig": round(float((tk2.ids.cpu().numpy()==ids).mean()), 4)}
    except Exception as e:
        abl[name] = {"error": str(e)[:300]}
bank("ablations", abl)

# ---- phase 5: downstream agentic task - eyes open/closed, unseen subjects
with np.load("/content/braintoken/examples/data/resting_eeg.npz") as z:
    R_eeg, labels, subjects = z["eeg"], z["labels"], z["subjects"]
    rchans, rfs = z["channels"].tolist(), float(z["fs"])
bank("resting_data", {"shape": list(R_eeg.shape), "channels": rchans, "fs": rfs,
                      "subjects": int(len(np.unique(subjects))), "label_counts": np.bincount(labels).tolist()})

sys.path.insert(0, "/content/braintoken/examples")
from decoding import extract, summarize, ridge_scores, split_subjects, HOLDOUT
td = time.time()
feats = extract(tok, R_eeg, rchans, rfs)   # [320, frames, groups, 1024]
extract_s = time.time()-td
train, test = split_subjects(subjects, HOLDOUT)
summary = summarize(feats, rfs/8)
scores_bt = ridge_scores(summary[train], labels[train], summary[test])
acc_bt = float(((scores_bt > 0) == labels[test]).mean())

# codevec-mean features (token ids only -> codebook vectors)
# raw alpha bandpower baseline (classic neuroscience readout)
def alpha_feats(X, fs):
    f = np.fft.rfftfreq(X.shape[2], d=1/fs); P = np.abs(np.fft.rfft(X, axis=2))**2
    bands = [(4,8),(8,13),(13,30),(1,4)]
    out = []
    for lo, hi in bands:
        m = (f>=lo)&(f<hi); out.append(np.log(P[:, :, m].mean(2)+1e-30))
    return np.concatenate(out, axis=1)
af = alpha_feats(R_eeg.astype(np.float64), rfs)
scores_alpha = ridge_scores(af[train], labels[train], af[test])
acc_alpha = float(((scores_alpha > 0) == labels[test]).mean())
# shuffled-label control on BrainToken features
rng2 = np.random.default_rng(1); shuf = labels[train].copy(); rng2.shuffle(shuf)
acc_shuf = float(((ridge_scores(summary[train], shuf, summary[test]) > 0) == labels[test]).mean())
# alpha power contrast sanity: eyes closed (1) alpha > open (0)
f = np.fft.rfftfreq(R_eeg.shape[2], d=1/rfs); P = np.abs(np.fft.rfft(R_eeg.astype(np.float64), axis=2))**2
alpha_pow = P[:, :, (f>=8)&(f<13)].mean(axis=(1,2))
bank("downstream_eyes", {
    "task": "eyes open(0) vs closed(1), holdout subjects 33-40",
    "n_train": int(train.sum()), "n_test": int(test.sum()),
    "feature_extract_320win_s": round(extract_s, 1), "feat_shape": list(feats.shape),
    "braintoken_ridge_acc": round(acc_bt, 4), "braintoken_correct": f"{int(((scores_bt>0)==labels[test]).sum())}/{int(test.sum())}",
    "raw_bandpower_ridge_acc": round(acc_alpha, 4),
    "shuffled_label_control_acc": round(acc_shuf, 4),
    "chance": 0.5,
    "alpha_power_median_open": float(np.median(alpha_pow[labels==0])),
    "alpha_power_median_closed": float(np.median(alpha_pow[labels==1])),
    "peak_vram_gib": round(torch.cuda.max_memory_allocated()/2**30, 2)})

# resting reconstruction subset (16 windows)
rs = []
for i in range(0, 320, 20):
    _, _, xh_i, _, _ = encode_decode(R_eeg[i], rchans, rfs)
    rs.append(recon_metrics(R_eeg[i], xh_i)["r_median_channel"])
bank("resting_recon", {"n_windows": len(rs), "r_median_of_medians": round(float(np.median(rs)), 5), "r_range": [round(min(rs),4), round(max(rs),4)]})

# ---- phase 6: same human weights, other modalities (one vocabulary check)
multi = {}
for entry, fn in [("human/fnirs", "human_fnirs.npz"), ("human/meg", "human_meg.npz")]:
    try:
        with np.load(f"/content/braintoken/examples/data/{fn}") as z:
            keys = list(z.keys())
            multi[entry] = {"keys": keys, "shapes": {k: list(z[k].shape) for k in keys if hasattr(z[k], "shape")}}
    except Exception as e:
        multi[entry] = {"error": str(e)[:200]}
bank("multimodal_keys", multi)
# try fnirs/meg via notebooks' prepare convention if simple arrays exist
for entry, fn in [("human/fnirs", "human_fnirs.npz"), ("human/meg", "human_meg.npz")]:
    try:
        with np.load(f"/content/braintoken/examples/data/{fn}") as z:
            sig = None; ch = None; mfs = None
            for k in ("signal", "data", "fnirs", "meg", "hbo", "values"):
                if k in z: sig = z[k]; break
            for k in ("channels", "channel_names", "names"):
                if k in z: ch = z[k].tolist(); break
            if "fs" in z: mfs = float(z["fs"])
            if sig is None or sig.ndim != 2:
                multi[entry+"_encode"] = {"skipped": f"no 2d signal array, keys={list(z.keys())}"}; continue
            [wm] = tok.prepare(entry, sig, fs=mfs, channel_names=ch, n_time=sig.shape[1])
            [tkm] = tok.encode(wm)
            multi[entry+"_encode"] = {"shape": list(sig.shape), "fs": mfs, "n_tokens": int(tkm.n_tokens),
                                      "ids_range": [int(tkm.ids.min()), int(tkm.ids.max())]}
    except Exception as e:
        multi[entry+"_encode"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
bank("multimodal", multi)

del tok
torch.cuda.empty_cache()
bank("direct_done", {"elapsed_s": round(time.time()-t0), "peak_vram_gib": round(torch.cuda.max_memory_allocated()/2**30, 2)})
print("DIRECT_DONE", flush=True)
