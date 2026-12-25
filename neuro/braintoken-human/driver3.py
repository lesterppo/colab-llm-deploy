#!/usr/bin/env python3
"""BrainToken all routes + token corpus build for NTP training."""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
OUT = Path("/content/bt_out"); OUT.mkdir(parents=True, exist_ok=True)
R = {}
def bank(n, d):
    R[n] = d; (OUT/"results3.json").write_text(json.dumps(R, indent=1, default=str))
    print(f"[p3 {n}] {json.dumps(d, default=str)[:900]}", flush=True)
def sh(cmd, timeout=1200):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    print((p.stdout or "")[-800:], (p.stderr or "")[-800:], flush=True); return p.returncode

t0 = time.time()
BT = "git+https://github.com/BAAI-Brain-Inspired-Group/braintoken.git@15ef1c0cf94aa8a93de961e83c1c5b062464b91ae78b8fb6d775b8357d7b6be0"
MCP = "git+https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp.git@c5e7aa55358312177dd7d24572225270331d9a7e"
sh([sys.executable,"-m","pip","install","-q",BT,"scikit-learn"],900)
sh([sys.executable,"-m","pip","install","-q","--no-deps",MCP],900)
sh([sys.executable,"-m","pip","install","-q","mcp==2.3.0"],900)
if not Path("/content/braintoken/examples").exists():
    sh(["git","clone","-q","--depth","1","https://github.com/BAAI-Brain-Inspired-Group/braintoken.git","/content/braintoken"],600)
if not Path("/content/brainmu-mcp/examples").exists():
    sh(["git","clone","-q","--depth","1","https://github.com/BAAI-Brain-Inspired-Group/brainmu-mcp.git","/content/brainmu-mcp"],600)
bank("install", {"elapsed_s": round(time.time()-t0)})

os.environ["HF_HUB_DISABLE_XET"] = "1"
from huggingface_hub import snapshot_download
import torch
print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
weights = {}
for route in ["human","monkey","mouse","behavior"]:
    tw = time.time()
    snapshot_download(f"baai-brain/braintoken-1221-{route}", local_dir=f"/content/weights/{route}",
                      allow_patterns=["config.json","model.safetensors","SHA256SUMS"])
    weights[route] = {"gb": round(Path(f"/content/weights/{route}/model.safetensors").stat().st_size/1e9,3),
                      "download_s": round(time.time()-tw)}
bank("weights", weights)

import braintoken as bt
corpus = {}   # name -> ids [N,8] time-ordered
def ordered_ids(tokens):
    ids = tokens.ids.cpu().numpy(); coords = tokens.coordinates.cpu().numpy()
    if coords.shape[1] >= 2:
        order = np.lexsort((coords[:,0], coords[:,-1]))  # time last axis, then row
        return ids[order]
    return ids
def recon(x, xh):
    x=np.asarray(x,dtype=np.float64); xh=np.asarray(xh,dtype=np.float64)
    rs=[np.corrcoef(x[i],xh[i])[0,1] for i in range(x.shape[0]) if x[i].std()>0 and xh[i].std()>0]
    return round(float(np.median(rs)),5) if rs else None
def roundtrip(tok, window, name):
    [tokens] = tok.encode(window)
    corpus[name] = ordered_ids(tokens)
    return tokens

# --- human: resting corpus + motor + meg + fnirs (also decoder mean/std feats)
tok = bt.load("/content/weights/human", device="cuda:0")
with np.load("/content/braintoken/examples/data/resting_eeg.npz") as z:
    X, labels, subjects, chans, fs = z["eeg"], z["labels"], z["subjects"], z["channels"].tolist(), float(z["fs"])
rest_ids, feats_ms = [], []
te=time.time()
for sig in X:
    [w] = tok.prepare("human/eeg", sig, fs=fs, channel_names=chans, n_time=sig.shape[1])
    [tk] = tok.encode(w); rest_ids.append(ordered_ids(tk))
    [df] = tok.decoder_features(tk); df = df.cpu().numpy()
    feats_ms.append(np.concatenate([df.mean(0), df.std(0)]))
corpus["human_resting_eeg"] = np.stack(rest_ids)  # [320,T,8]
np.savez_compressed(OUT/"resting_feats.npz", feats=np.stack(feats_ms), labels=labels, subjects=subjects)
bank("human_resting", {"windows": len(rest_ids), "tokens_per_window": int(rest_ids[0].shape[0]),
                       "encode_all_s": round(time.time()-te,1)})
with np.load("/content/braintoken/examples/data/human_eeg.npz") as z:
    eeg, ech, efs = z["eeg"], z["channels"].tolist(), float(z["fs"])
[w]=tok.prepare("human/eeg", eeg, fs=efs, channel_names=ech, n_time=eeg.shape[1]); roundtrip(tok,w,"human_motor_eeg")
with np.load("/content/braintoken/examples/data/human_meg.npz") as z:
    mfs, mag, grad, mn, gn = float(z["fs"]), z["mag"], z["grad"], z["mag_names"].tolist(), z["grad_names"].tolist()
[w]=tok.prepare("human/meg", groups=[bt.GroupSignal("mag",mag,mfs,unit="T",channel_names=mn),
                                     bt.GroupSignal("grad_planar",grad,mfs,unit="T/m",channel_names=gn)], n_time=mag.shape[1])
roundtrip(tok,w,"human_meg")
with np.load("/content/braintoken/examples/data/human_fnirs.npz") as z:
    nfs, hbo, hbr, pairs = float(z["fs"]), z["hbo"], z["hbr"], z["positions"].tolist()
[w]=tok.prepare("human/fnirs", groups=[bt.GroupSignal("hbo",hbo,nfs,unit="M",positions=pairs),
                                       bt.GroupSignal("hbr",hbr,nfs,unit="M",positions=pairs)], n_time=hbo.shape[1])
roundtrip(tok,w,"human_fnirs")
del tok; torch.cuda.empty_cache()
bank("human_corpus", {k: list(v.shape) for k,v in corpus.items()})

# --- monkey: spikes + LFP
tok = bt.load("/content/weights/monkey", device="cuda:0")
with np.load("/content/braintoken/examples/data/monkey_motor.npz") as z:
    counts, lfp, names = z["counts"], z["lfp"], [f"E{int(n):02d}" for n in z["electrodes"]]
    bin_s, mfs2 = float(z["bin_s"]), float(z["fs"])
[sp] = tok.prepare("monkey/spike", counts, group="spike_count", fs=1/bin_s, bin_size_s=bin_s,
                   channel_names=names, n_time=counts.shape[1])
sp_tok = roundtrip(tok, sp, "monkey_spike")
[fi] = tok.prepare("monkey/ieeg", lfp, fs=mfs2, channel_names=names, n_time=lfp.shape[1])
fi_tok = roundtrip(tok, fi, "monkey_ieeg")
[dec] = tok.decode(fi_tok, masks=fi, tiled=True)
vals = fi.to_physical(dec)
bank("monkey", {"electrodes": len(names), "spikes_total": int(counts.sum()), "spike_tokens": int(sp_tok.n_tokens),
                "ieeg_tokens": int(fi_tok.n_tokens),
                "ieeg_recon_r_median": recon(lfp, np.asarray(vals[0,:len(names),:lfp.shape[1]])),
                "entries": [str(e) for e in tok.entries]})
del tok; torch.cuda.empty_cache()

# --- mouse calcium
tok = bt.load("/content/weights/mouse", device="cuda:0")
with np.load("/content/braintoken/examples/data/mouse_imaging.npz") as z:
    dff, events, pos = z["dff"], z["events"], [f"ROI {int(i)}" for i in z["cells"]]
    ts, ifs = z["timestamps"], float(z["fs"])
[w] = tok.prepare("mouse/calcium", groups=[bt.GroupSignal("dff",dff,ifs,positions=pos),
                                           bt.GroupSignal("event",events,ifs,positions=pos)], n_time=dff.shape[1])
ca_tok = roundtrip(tok, w, "mouse_calcium")
[dec] = tok.decode(ca_tok, masks=w, tiled=True); vals = w.to_physical(dec)
bank("mouse", {"cells": len(pos), "bins": int(dff.shape[1]), "fs": round(ifs,3), "tokens": int(ca_tok.n_tokens),
               "dff_recon_r_median": recon(dff, np.asarray(vals[0,:len(pos),:dff.shape[1]])),
               "entries": [str(e) for e in tok.entries]})
del tok; torch.cuda.empty_cache()

# --- behavior: running speed + pupil
tok = bt.load("/content/weights/behavior", device="cuda:0")
with np.load("/content/braintoken/examples/data/mouse_behavior.npz") as z:
    speed, speed_t, pupil, pupil_t = z["speed"], z["speed_times"], z["pupil_area"], z["pupil_times"]
beh = {}
for name, series, times, unit in [("running_speed",speed,speed_t,"cm/s"),("pupil_area",pupil,pupil_t,"au")]:
    [w] = tok.prepare("behavior/continuous", series, timestamps=times, variable=name, unit=unit, n_time=len(series))
    tk = roundtrip(tok, w, f"behavior_{name}")
    [dec] = tok.decode(tk, masks=w, tiled=True); vals = w.to_physical(dec)
    xh = np.asarray(vals).reshape(-1)[:len(series)]
    beh[name] = {"n": int(len(series)), "rate_hz": round(float(w.rate_hz),2), "tokens": int(tk.n_tokens),
                 "recon_r": round(float(np.corrcoef(series, xh)[0,1]),5) if xh.std()>0 else None}
bank("behavior", {**beh, "entries": [str(e) for e in tok.entries]})
del tok; torch.cuda.empty_cache()

np.savez_compressed(OUT/"token_corpus.npz", **corpus)
bank("corpus", {k: list(v.shape) for k,v in corpus.items()})
bank("done", {"elapsed_s": round(time.time()-t0), "peak_vram_gib": round(torch.cuda.max_memory_allocated()/2**30,2)})
print("DRIVER3_DONE", flush=True)
