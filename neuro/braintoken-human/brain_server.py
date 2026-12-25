#!/usr/bin/env python3
"""BrainAgent tool server on Colab: deployed BrainToken as agent tools.
Blinded cases + hidden labels; agent queries tools, submits answers.
"""
import json, os, subprocess, sys, time, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np

OUT = Path("/content/bt_out"); OUT.mkdir(parents=True, exist_ok=True)
TOKEN = Path("/content/brain_token.txt").read_text().strip()
def sh(cmd, timeout=1200):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    print((p.stdout or "")[-500:], (p.stderr or "")[-500:], flush=True); return p.returncode

BT = "git+https://github.com/BAAI-Brain-Inspired-Group/braintoken.git@15ef1c0cf94aa8a93de961e83c1c5b062464b91ae78b8fb6d775b8357d7b6be0"
sh([sys.executable,"-m","pip","install","-q",BT,"scikit-learn"],900)
if not Path("/content/braintoken/examples").exists():
    sh(["git","clone","-q","--depth","1","https://github.com/BAAI-Brain-Inspired-Group/braintoken.git","/content/braintoken"],600)
os.environ["HF_HUB_DISABLE_XET"]="1"
from huggingface_hub import snapshot_download
snapshot_download("baai-brain/braintoken-1221-human", local_dir="/content/weights/human",
                  allow_patterns=["config.json","model.safetensors","SHA256SUMS"])
import torch, torch.nn as nn, torch.nn.functional as F
import braintoken as bt
tok = bt.load("/content/weights/human", device="cuda:0")
print("human loaded", torch.cuda.get_device_name(0), flush=True)

# ---- cases (labels hidden)
rng = np.random.default_rng(7)
with np.load("/content/braintoken/examples/data/resting_eeg.npz") as z:
    RX, labels, subjects, rchans, rfs = z["eeg"], z["labels"], z["subjects"], z["channels"].tolist(), float(z["fs"])
with np.load("/content/braintoken/examples/data/human_eeg.npz") as z:
    motor, mchans, mfs, cue = z["eeg"], z["channels"].tolist(), float(z["fs"]), float(z["cue_s"])
with np.load("/content/token_corpus.npz") as z:
    corpus = {k: z[k] for k in z.files}

cases = {}   # id -> dict(kind, signal/channels/fs or ids, label, question, choices)
test_idx = [i for i in range(len(RX)) if subjects[i] >= 33]
open_idx = [i for i in test_idx if labels[i]==0][:2]; closed_idx=[i for i in test_idx if labels[i]==1][:2]
for j,i in enumerate(open_idx+closed_idx):
    cases[f"case_e{j+1}"] = dict(kind="eyes", signal=RX[i], channels=rchans, fs=rfs,
        label="closed" if labels[i]==1 else "open",
        question="Eyes open or closed in this resting EEG window?",
        choices=["open","closed"])
noise = motor + rng.normal(0, motor.std(), motor.shape).astype(motor.dtype)
drop = motor.copy(); drop[::2] = 0
for j,(sig,lab) in enumerate([(motor,"clean"),(noise,"noisy"),(drop,"channel_dropout")]):
    cases[f"case_q{j+1}"] = dict(kind="qc", signal=sig, channels=mchans, fs=mfs, label=lab,
        question="Recording quality: clean, noisy (added broadband noise), or channel_dropout (half channels dead)?",
        choices=["clean","noisy","channel_dropout"])
for j,(src,lab) in enumerate([("monkey_ieeg","monkey"),("mouse_calcium","mouse"),("human_meg","human")]):
    seg = corpus[src][-400:]
    cases[f"case_s{j+1}"] = dict(kind="species", ids=seg, label=lab,
        question="Which species does this BrainToken sequence come from? Use token stats vs reference profiles.",
        choices=["human","monkey","mouse"])
cases["case_m1"] = dict(kind="motor", signal=motor, channels=mchans, fs=mfs, label="right",
    question="Motor cue at 4.2s was right fist. Which motor channel shows stronger mu-band (8-13Hz) desynchronization after cue vs before: C3 or C4? Answer C3 or C4.",
    choices=["C3","C4"])
# forecast anomaly: resting window, second half replaced by scaled/shifted segment
anom = RX[test_idx[0]].copy(); anom[:, 320:] = anom[:, 320:]*3.0 + 50e-6
cases["case_a1"] = dict(kind="anomaly", signal=anom, channels=rchans, fs=rfs, label="anomalous",
    question="Is this EEG window anomalous (injected artifact in part of window) or normal?",
    choices=["normal","anomalous"])
cases["case_a2"] = dict(kind="anomaly", signal=RX[test_idx[1]], channels=rchans, fs=rfs, label="normal",
    question="Is this EEG window anomalous (injected artifact in part of window) or normal?",
    choices=["normal","anomalous"])
# randomize ids/order so the driving agent is blind to construction order
import secrets as _sec
_items=list(cases.items()); _r=np.random.default_rng(_sec.randbits(32)); _r.shuffle(_items)
cases={f"case_{i+1:02d}":v for i,(_,v) in enumerate(_items)}
answers = {}
print("cases", list(cases.keys()), flush=True)

# ---- train eyes MLP head on subjects<33 (decoder mean/std feats)
sys.path.insert(0, "/content/braintoken/examples")
feats = []
for sig in RX:
    [w] = tok.prepare("human/eeg", sig, fs=rfs, channel_names=rchans, n_time=sig.shape[1])
    [tk] = tok.encode(w); [df] = tok.decoder_features(tk); df = df.cpu().numpy()
    feats.append(np.concatenate([df.mean(0), df.std(0)]))
feats = np.stack(feats); tr = subjects < 33
mu, sd = feats[tr].mean(0), feats[tr].std(0)+1e-9
torch.manual_seed(0)
mlp = nn.Sequential(nn.Linear(feats.shape[1],128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128,1)).cuda()
opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-2)
X1 = torch.as_tensor((feats[tr]-mu)/sd, dtype=torch.float32, device="cuda")
y1 = torch.as_tensor(labels[tr], dtype=torch.float32, device="cuda")
for ep in range(300):
    opt.zero_grad(); loss = F.binary_cross_entropy_with_logits(mlp(X1).squeeze(-1), y1)
    loss.backward(); opt.step()
mlp.eval()
case_feat_idx = {}
for cid,c in cases.items():
    if c["kind"]=="eyes":
        for i in open_idx+closed_idx:
            if np.array_equal(c["signal"], RX[i]): case_feat_idx[cid]=i
print("mlp trained", flush=True)

# reference profiles for species (train segments)
def token_stats(ids):
    ent, used = [], []
    for k in range(8):
        _, c = np.unique(ids[:,k], return_counts=True); p = c/c.sum()
        ent.append(round(float(-(p*np.log2(p)).sum()),3)); used.append(int(len(c)))
    return {"n_tokens": int(len(ids)), "entropy_bits_per_book": ent,
            "mean_entropy": round(float(np.mean(ent)),3), "codes_used_per_book": used,
            "repeat_rate": round(float((ids[1:]==ids[:-1]).mean()),4),
            "id_mean_per_book": [round(float(ids[:,k].mean()),1) for k in range(8)]}
profiles = {}
for src in ["human_resting_eeg","human_meg","monkey_ieeg","monkey_spike","mouse_calcium","behavior_running_speed"]:
    arr = corpus[src]
    seg = arr[:400].reshape(-1,8) if arr.ndim==3 else arr[:400]
    profiles[src] = token_stats(seg)

def encode_case(c):
    [w] = tok.prepare("human/eeg", c["signal"], fs=c["fs"], channel_names=c["channels"], n_time=c["signal"].shape[1])
    [tk] = tok.encode(w)
    return w, tk

def tool(name, args):
    if name == "list_cases":
        return {"cases": [{"case_id": k, "question": v["question"], "choices": v["choices"]} for k,v in cases.items()]}
    if name == "reference_profiles":
        return profiles
    c = cases[args["case_id"]]
    if name == "submit_answer":
        answers[args["case_id"]] = args["answer"]
        return {"recorded": args["case_id"], "n_answered": len(answers), "n_cases": len(cases)}
    if name == "grade":
        rows = [{"case_id": k, "submitted": answers.get(k), "label": v["label"],
                 "correct": answers.get(k)==v["label"]} for k,v in cases.items()]
        return {"score": f"{sum(r['correct'] for r in rows)}/{len(rows)}", "rows": rows}
    if c["kind"] == "species":
        if name == "token_stats": return token_stats(c["ids"])
        return {"error": f"tool {name} not applicable to token-sequence case; use token_stats + reference_profiles"}
    w, tk = encode_case(c)
    if name == "token_stats":
        return token_stats(tk.ids.cpu().numpy())
    if name == "qc_recon":
        [dec] = tok.decode(tk, masks=w, tiled=True); vals = w.to_physical(dec)
        xh = np.asarray(vals[0,:c["signal"].shape[0],:c["signal"].shape[1]], dtype=np.float64)
        x = c["signal"].astype(np.float64)
        rs = [np.corrcoef(x[i],xh[i])[0,1] for i in range(x.shape[0]) if x[i].std()>0 and xh[i].std()>0]
        return {"recon_r_median": round(float(np.median(rs)),4), "recon_r_min": round(float(np.min(rs)),4),
                "signal_rms_uv": round(float(np.sqrt((x**2).mean())*1e6),2),
                "dead_channels": int((x.std(axis=1)==0).sum()), "n_channels": int(x.shape[0]),
                "rmse_uv": round(float(np.sqrt(((x-xh)**2).mean())*1e6),2)}
    if name == "classify_eyes":
        if c["kind"] != "eyes": return {"error": "classify_eyes only for resting EEG cases"}
        f = feats[case_feat_idx[args["case_id"]]]
        with torch.no_grad():
            p = float(torch.sigmoid(mlp(torch.as_tensor((f-mu)/sd, dtype=torch.float32, device="cuda"))).item())
        # alpha power too
        sig = c["signal"].astype(np.float64)
        fr = np.fft.rfftfreq(sig.shape[1], d=1/c["fs"]); P = np.abs(np.fft.rfft(sig,axis=1))**2
        alpha = float(P[:,(fr>=8)&(fr<13)].mean()); total = float(P[:,(fr>=1)&(fr<30)].mean())
        return {"mlp_p_closed": round(p,3), "alpha_ratio_8_13_over_1_30": round(alpha/total,3)}
    if name == "channel_bandpower":
        ch, t0, t1, lo, hi = args["channel"], float(args["t0"]), float(args["t1"]), float(args.get("lo",8)), float(args.get("hi",13))
        if ch not in c["channels"]: return {"error": f"channel {ch} not in {c['channels'][:10]}..."}
        sig = c["signal"][c["channels"].index(ch)].astype(np.float64)
        seg = sig[int(t0*c["fs"]):int(t1*c["fs"])]
        fr = np.fft.rfftfreq(len(seg), d=1/c["fs"]); P = np.abs(np.fft.rfft(seg))**2
        return {"channel": ch, "t0": t0, "t1": t1, "band_hz": [lo,hi],
                "power": float(P[(fr>=lo)&(fr<hi)].mean())}
    if name == "segment_stats":
        sig = c["signal"].astype(np.float64); n = sig.shape[1]; out = []
        for j in range(4):
            seg = sig[:, j*n//4:(j+1)*n//4]
            out.append({"quarter": j, "rms_uv": round(float(np.sqrt((seg**2).mean())*1e6),2),
                        "mean_uv": round(float(seg.mean()*1e6),2)})
        return {"quarters": out}
    return {"error": f"unknown tool {name}"}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        if self.headers.get("Authorization") != f"Bearer {TOKEN}":
            self.send_response(401); self.end_headers(); return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try:
            res = tool(body["name"], body.get("args", {}))
        except Exception as e:
            res = {"error": f"{type(e).__name__}: {str(e)[:400]}"}
        data = json.dumps(res).encode()
        self.send_response(200); self.send_header("Content-Type","application/json")
        self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"brain-agent ok")
print("serving 8765", flush=True)
(OUT/"server_ready.json").write_text(json.dumps({"ready": True, "cases": list(cases.keys())}))
HTTPServer(("127.0.0.1", 8765), H).serve_forever()
