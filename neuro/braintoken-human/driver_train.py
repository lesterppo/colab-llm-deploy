#!/usr/bin/env python3
"""Train neural infrastructure on BrainToken corpus:
1) Mini-BrainMU causal transformer: next-token prediction over 8 codebooks,
   cross-species/modalities. Bars (preregistered): held-out PPL < unigram PPL
   and top1 > unigram top1 and > copy-previous top1.
2) Classification head (MLP) on decoder mean/std feats, group(subject) CV,
   bar: >= ridge 67.2% subject-holdout reference (reported as CV mean).
"""
import json, math, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
OUT = Path("/content/bt_out")
R = {}
def bank(n, d):
    R[n] = d; (OUT/"results_train.json").write_text(json.dumps(R, indent=1, default=str))
    print(f"[train {n}] {json.dumps(d, default=str)[:1000]}", flush=True)
dev = "cuda:0"; torch.manual_seed(0); np.random.seed(0)
print(torch.cuda.get_device_name(0), flush=True)

with np.load(OUT/"token_corpus.npz") as z:
    corpus = {k: z[k] for k in z.files}
with np.load(OUT/"resting_feats.npz") as z:
    feats, labels, subjects = z["feats"], z["labels"], z["subjects"]

# sequences: (ids [T,8], source_id, split) resting split by subject 33-40 test
sources = sorted(corpus.keys()); src_id = {s:i for i,s in enumerate(sources)}
seqs = []  # (ids, src, is_test)
rest = corpus["human_resting_eeg"]
for i in range(len(rest)):
    seqs.append((rest[i].astype(np.int64), src_id["human_resting_eeg"], bool(subjects[i] >= 33)))
for name in sources:
    if name == "human_resting_eeg": continue
    arr = corpus[name].astype(np.int64)
    cut = int(len(arr)*0.8)
    seqs.append((arr[:cut], src_id[name], False)); seqs.append((arr[cut:], src_id[name], True))
bank("corpus", {"sources": sources, "train_tokens": int(sum(len(s[0]) for s in seqs if not s[2])),
                "test_tokens": int(sum(len(s[0]) for s in seqs if s[2]))})

CTX = 64
def windows(is_test):
    X, Y, S = [], [], []
    for ids, src, test in seqs:
        if test != is_test or len(ids) <= CTX: continue
        for i in range(0, len(ids)-CTX, 8 if not is_test else CTX):
            X.append(ids[i:i+CTX]); Y.append(ids[i+1:i+CTX+1]); S.append(src)
    return np.stack(X), np.stack(Y), np.array(S)
Xtr, Ytr, Str = windows(False); Xte, Yte, Ste = windows(True)
bank("windows", {"train": list(Xtr.shape), "test": list(Xte.shape), "ctx": CTX})

# baselines on test targets
train_ids = np.concatenate([s[0] for s in seqs if not s[2]])
uni_ppl, uni_top1 = [], []
for k in range(8):
    c = np.bincount(train_ids[:,k], minlength=4096).astype(np.float64) + 0.1
    p = c/c.sum(); tgt = Yte[:,:,k].ravel()
    uni_ppl.append(float(np.exp(-np.log(p[tgt]).mean()))); uni_top1.append(float((tgt == p.argmax()).mean()))
copy_top1 = float((Yte == Xte).mean())
bank("baselines", {"unigram_ppl_mean": round(float(np.mean(uni_ppl)),2), "unigram_top1": round(float(np.mean(uni_top1)),4),
                   "copy_prev_top1": round(copy_top1,4), "chance_top1": round(1/4096,5)})

class MiniBrainMU(nn.Module):
    def __init__(self, d=256, layers=4, heads=4, nsrc=len(sources)):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(4096, d//8) for _ in range(8)])
        self.src = nn.Embedding(nsrc, d); self.pos = nn.Embedding(CTX, d)
        enc = nn.TransformerEncoderLayer(d, heads, d*4, dropout=0.1, batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.heads = nn.ModuleList([nn.Linear(d, 4096) for _ in range(8)])
    def forward(self, x, src):
        h = torch.cat([self.emb[k](x[:,:,k]) for k in range(8)], dim=-1)
        h = h + self.src(src)[:,None,:] + self.pos(torch.arange(x.shape[1], device=x.device))[None]
        mask = nn.Transformer.generate_square_subsequent_mask(x.shape[1], device=x.device)
        h = self.norm(self.tr(h, mask=mask))
        return [head(h) for head in self.heads]

model = MiniBrainMU().to(dev)
nparam = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01, betas=(0.9,0.95))
STEPS, BS = 3000, 64
sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=STEPS, pct_start=0.05)
Xtr_t, Ytr_t, Str_t = [torch.as_tensor(a, device=dev) for a in (Xtr, Ytr, Str)]
rng = np.random.default_rng(0); t0=time.time(); losses=[]
for step in range(STEPS):
    idx = torch.as_tensor(rng.integers(0, len(Xtr), BS), device=dev)
    x, y, s = Xtr_t[idx], Ytr_t[idx], Str_t[idx]
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(x, s)
        loss = sum(F.cross_entropy(logits[k].reshape(-1,4096), y[:,:,k].reshape(-1)) for k in range(8))/8
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    opt.step(); sched.step(); losses.append(float(loss))
    if (step+1) % 500 == 0:
        print(f"step {step+1} loss {np.mean(losses[-100:]):.4f} elapsed {time.time()-t0:.0f}s", flush=True)
bank("ntp_train", {"params_M": round(nparam/1e6,2), "steps": STEPS, "batch": BS,
                   "loss_first100": round(float(np.mean(losses[:100])),4),
                   "loss_last100": round(float(np.mean(losses[-100:])),4),
                   "train_s": round(time.time()-t0), "peak_vram_gib": round(torch.cuda.max_memory_allocated()/2**30,2)})

@torch.no_grad()
def evaluate(X, Y, S):
    model.eval(); tot_loss, top1, top5, n = 0.0, np.zeros(8), np.zeros(8), 0
    per_src = {}
    for i in range(0, len(X), 128):
        x = torch.as_tensor(X[i:i+128], device=dev); y = torch.as_tensor(Y[i:i+128], device=dev)
        s = torch.as_tensor(S[i:i+128], device=dev)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x, s)
        for k in range(8):
            lk = logits[k].float()
            tot_loss += float(F.cross_entropy(lk.reshape(-1,4096), y[:,:,k].reshape(-1), reduction="sum"))
            top1[k] += float((lk.argmax(-1) == y[:,:,k]).sum())
            top5[k] += float((lk.topk(5,dim=-1).indices == y[:,:,k][:,:,None]).any(-1).sum())
        n += y.shape[0]*y.shape[1]
        # per-source loss (mean over books, per token)
        lsrc = sum(F.cross_entropy(logits[k].float().reshape(-1,4096), y[:,:,k].reshape(-1), reduction="none").reshape(y.shape[0],-1).mean(1) for k in range(8))/8
        for j, src in enumerate(S[i:i+128]):
            per_src.setdefault(sources[src], []).append(float(lsrc[j]))
    return {"ppl": round(float(np.exp(tot_loss/(n*8))),2), "top1": round(float(top1.sum()/(n*8)),4),
            "top5": round(float(top5.sum()/(n*8)),4),
            "per_book_top1": [round(float(v/n),4) for v in top1],
            "per_source_ppl": {k: round(float(np.exp(np.mean(v))),2) for k,v in per_src.items()}}
test_res = evaluate(Xte, Yte, Ste); train_res = evaluate(Xtr[:512], Ytr[:512], Str[:512])
bank("ntp_eval", {"test": test_res, "train_sample": train_res,
                  "bars": {"ppl_lt_unigram": test_res["ppl"] < float(np.mean(uni_ppl)),
                           "top1_gt_unigram": test_res["top1"] > float(np.mean(uni_top1)),
                           "top1_gt_copy": test_res["top1"] > copy_top1}})
torch.save({"state_dict": model.state_dict(), "sources": sources, "ctx": CTX,
            "config": {"d":256,"layers":4,"heads":4}}, OUT/"mini_brainmu.pt")
bank("checkpoint", {"mb": round((OUT/"mini_brainmu.pt").stat().st_size/1e6,1)})

# --- classification head: MLP group(subject) 5-fold CV vs ridge same folds
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
uniq = np.unique(subjects); rng2 = np.random.default_rng(0); folds = np.array_split(rng2.permutation(uniq), 5)
def mlp_acc(tr, te, seed=0):
    torch.manual_seed(seed)
    sc = StandardScaler().fit(feats[tr]); X1 = torch.as_tensor(sc.transform(feats[tr]), dtype=torch.float32, device=dev)
    X2 = torch.as_tensor(sc.transform(feats[te]), dtype=torch.float32, device=dev)
    y1 = torch.as_tensor(labels[tr], dtype=torch.float32, device=dev)
    net = nn.Sequential(nn.Linear(feats.shape[1],128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128,1)).to(dev)
    o = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    for ep in range(300):
        o.zero_grad(); loss = F.binary_cross_entropy_with_logits(net(X1).squeeze(-1), y1)
        loss.backward(); o.step()
    with torch.no_grad():
        pred = (net(X2).squeeze(-1) > 0).cpu().numpy()
    return float((pred == labels[te]).mean())
mlp_accs, ridge_accs = [], []
for f in folds:
    te = np.isin(subjects, f); tr = ~te
    mlp_accs.append(np.mean([mlp_acc(tr, te, s) for s in range(3)]))
    sc = StandardScaler().fit(feats[tr])
    r = Ridge(alpha=10.0).fit(sc.transform(feats[tr]), labels[tr]*2-1)
    ridge_accs.append(float(((r.predict(sc.transform(feats[te]))>0)==labels[te]).mean()))
bank("classification_head", {"task":"eyes open/closed group(subject) 5-fold CV",
     "mlp_cv_acc_mean": round(float(np.mean(mlp_accs)),4), "mlp_folds":[round(float(a),3) for a in mlp_accs],
     "ridge_cv_acc_mean": round(float(np.mean(ridge_accs)),4), "ridge_folds":[round(float(a),3) for a in ridge_accs],
     "chance":0.5})
print("TRAIN_DONE", flush=True)
