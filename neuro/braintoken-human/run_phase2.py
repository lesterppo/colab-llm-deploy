#!/usr/bin/env python3
"""Phase 2: correct MEG/fNIRS, stronger readout heads, decode_and_qc via MCP bundle."""
import json, sys, time
from pathlib import Path
import numpy as np, torch
OUT = Path("/content/bt_out")
R = {}
def bank(n, d):
    R[n] = d; (OUT/"results2.json").write_text(json.dumps(R, indent=1, default=str))
    print(f"[p2 {n}] {json.dumps(d, default=str)[:900]}", flush=True)

import braintoken as bt
tok = bt.load("/content/weights/human", device="cuda:0")
torch.cuda.reset_peak_memory_stats()

def recon(x, xh):
    rs = [np.corrcoef(x[i], xh[i])[0,1] for i in range(x.shape[0]) if x[i].std()>0 and xh[i].std()>0]
    return round(float(np.median(rs)), 5)

# MEG correct groups
with np.load("/content/braintoken/examples/data/human_meg.npz") as z:
    fs_meg, mag, grad = float(z["fs"]), z["mag"], z["grad"]
    mn, gn = z["mag_names"].tolist(), z["grad_names"].tolist()
groups = [bt.GroupSignal("mag", mag, fs_meg, unit="T", channel_names=mn),
          bt.GroupSignal("grad_planar", grad, fs_meg, unit="T/m", channel_names=gn)]
t = time.time(); [meg] = tok.prepare("human/meg", groups=groups, n_time=mag.shape[1])
[meg_tok] = tok.encode(meg); torch.cuda.synchronize(); enc = time.time()-t
t = time.time(); [meg_dec] = tok.decode(meg_tok, masks=meg, tiled=True); torch.cuda.synchronize()
vals = meg.to_physical(meg_dec)
bank("meg", {"channels": len(mn)+len(gn), "sites": len(meg.rows), "fs": fs_meg, "n_tokens": int(meg_tok.n_tokens),
             "encode_s": round(enc,2), "decode_s": round(time.time()-t,2),
             "recon_r_median_mag": recon(mag, np.asarray(vals[0,:len(meg.rows),:mag.shape[1]])),
             "peak_vram_gib": round(torch.cuda.max_memory_allocated()/2**30,2)})

# fNIRS correct groups
with np.load("/content/braintoken/examples/data/human_fnirs.npz") as z:
    fs_n, hbo, hbr, pairs = float(z["fs"]), z["hbo"], z["hbr"], z["positions"].tolist()
g = [bt.GroupSignal("hbo", hbo, fs_n, unit="M", positions=pairs),
     bt.GroupSignal("hbr", hbr, fs_n, unit="M", positions=pairs)]
[nirs] = tok.prepare("human/fnirs", groups=g, n_time=hbo.shape[1])
[nirs_tok] = tok.encode(nirs)
[nirs_dec] = tok.decode(nirs_tok, masks=nirs, tiled=True)
nh = nirs.to_physical(nirs_dec)
bank("fnirs", {"pairs": len(pairs), "fs": fs_n, "n_tokens": int(nirs_tok.n_tokens),
               "recon_r_median_hbo": recon(hbo, np.asarray(nh[0,:len(pairs),:hbo.shape[1]])),
               "recon_r_median_hbr": recon(hbr, np.asarray(nh[1,:len(pairs),:hbr.shape[1]]))})

# stronger heads on resting EEG
sys.path.insert(0, "/content/braintoken/examples")
from decoding import extract, summarize, ridge_scores, gru_scores, split_subjects, HOLDOUT
with np.load("/content/braintoken/examples/data/resting_eeg.npz") as z:
    X, labels, subjects, chans, fs = z["eeg"], z["labels"], z["subjects"], z["channels"].tolist(), float(z["fs"])
feats = extract(tok, X, chans, fs)
train, test = split_subjects(subjects, HOLDOUT)
def acc(s): return round(float(((s>0)==labels[test]).mean()), 4)
res = {}
res["ridge_summarize"] = acc(ridge_scores(summarize(feats, fs/8)[train], labels[train], summarize(feats, fs/8)[test]))
meanstd = np.concatenate([feats.mean(axis=(1,2)), feats.std(axis=(1,2))], axis=1)
res["ridge_meanstd_decoder"] = acc(ridge_scores(meanstd[train], labels[train], meanstd[test]))
for seed in (17, 18, 19):
    res[f"gru_seed{seed}"] = acc(gru_scores(feats[train], labels[train], feats[test], epochs=20, seed=seed))
for ep in (60,):
    res[f"gru_epochs{ep}"] = acc(gru_scores(feats[train], labels[train], feats[test], epochs=ep, seed=17))
# raw alpha single-feature + bandpower (replicate) + within-subject random split control
f = np.fft.rfftfreq(X.shape[2], d=1/fs); P = np.abs(np.fft.rfft(X.astype(np.float64), axis=2))**2
alpha = np.log(P[:, :, (f>=8)&(f<13)].mean(2)+1e-30)
res["ridge_raw_alpha_only"] = acc(ridge_scores(alpha[train], labels[train], alpha[test]))
rng = np.random.default_rng(0); idx = rng.permutation(len(labels)); tr2, te2 = idx[:256], idx[256:]
s = summarize(feats, fs/8)
res["ridge_summarize_random_split"] = round(float(((ridge_scores(s[tr2], labels[tr2], s[te2])>0)==labels[te2]).mean()), 4)
res["ridge_alpha_random_split"] = round(float(((ridge_scores(alpha[tr2], labels[tr2], alpha[te2])>0)==labels[te2]).mean()), 4)
bank("heads", res)
print("PHASE2_DONE", flush=True)
