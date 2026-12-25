#!/usr/bin/env python3
"""Mini-BrainMU NTP v3: val early-stop, regularization, honest held-out."""
import json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
OUT = Path("/content/bt_out"); R = {}
def bank(n, d):
    R[n]=d; (OUT/"results_train3.json").write_text(json.dumps(R,indent=1,default=str))
    print(f"[train3 {n}] {json.dumps(d,default=str)[:1000]}", flush=True)
dev="cuda:0"; torch.manual_seed(0); np.random.seed(0)
with np.load(OUT/"token_corpus.npz") as z: corpus={k:z[k] for k in z.files}
with np.load(OUT/"resting_feats.npz") as z: subjects=z["subjects"]
sources=sorted(corpus.keys()); src_id={s:i for i,s in enumerate(sources)}
seqs=[]  # ids, src, split 0 train 1 val 2 test
rest=corpus["human_resting_eeg"]
for i in range(len(rest)):
    sp = 2 if subjects[i]>=33 else (1 if subjects[i]>=29 else 0)
    seqs.append((rest[i].astype(np.int64), src_id["human_resting_eeg"], sp))
for name in sources:
    if name=="human_resting_eeg": continue
    a=corpus[name].astype(np.int64); n=len(a)
    seqs.append((a[:int(n*.7)],src_id[name],0)); seqs.append((a[int(n*.7):int(n*.85)],src_id[name],1)); seqs.append((a[int(n*.85):],src_id[name],2))
CTX=64
def windows(sp):
    X,Y,S=[],[],[]
    for ids,src,s in seqs:
        if s!=sp or len(ids)<=CTX: continue
        stride=8 if sp==0 else CTX
        for i in range(0,len(ids)-CTX,stride):
            X.append(ids[i:i+CTX]); Y.append(ids[i+1:i+CTX+1]); S.append(src)
    return np.stack(X),np.stack(Y),np.array(S)
Xtr,Ytr,Str=windows(0); Xva,Yva,Sva=windows(1); Xte,Yte,Ste=windows(2)
bank("windows",{"train":list(Xtr.shape),"val":list(Xva.shape),"test":list(Xte.shape)})
train_ids=np.concatenate([s[0] for s in seqs if s[2]==0])
uni_ppl,uni_top1=[],[]
for k in range(8):
    c=np.bincount(train_ids[:,k],minlength=4096).astype(np.float64)+0.1; p=c/c.sum(); tgt=Yte[:,:,k].ravel()
    uni_ppl.append(float(np.exp(-np.log(p[tgt]).mean()))); uni_top1.append(float((tgt==p.argmax()).mean()))
bank("baselines",{"unigram_ppl":round(float(np.mean(uni_ppl)),2),"unigram_top1":round(float(np.mean(uni_top1)),4),
                  "copy_prev_top1":round(float((Yte==Xte).mean()),4)})

class Mini(nn.Module):
    def __init__(self,d=192,layers=3,heads=4):
        super().__init__()
        self.emb=nn.ModuleList([nn.Embedding(4096,d//8) for _ in range(8)])
        self.src=nn.Embedding(len(sources),d); self.pos=nn.Embedding(CTX,d)
        enc=nn.TransformerEncoderLayer(d,heads,d*4,dropout=0.25,batch_first=True,norm_first=True)
        self.tr=nn.TransformerEncoder(enc,layers); self.norm=nn.LayerNorm(d)
        self.heads=nn.ModuleList([nn.Linear(d,4096) for _ in range(8)])
    def forward(self,x,src):
        h=torch.cat([self.emb[k](x[:,:,k]) for k in range(8)],dim=-1)
        h=h+self.src(src)[:,None,:]+self.pos(torch.arange(x.shape[1],device=x.device))[None]
        mask=torch.triu(torch.ones(x.shape[1],x.shape[1],dtype=torch.bool,device=x.device),diagonal=1)
        h=self.norm(self.tr(h,mask=mask))
        return [head(h) for head in self.heads]

@torch.no_grad()
def evaluate(model,X,Y,S):
    model.eval(); tot,top1,top5,n=0.0,np.zeros(8),np.zeros(8),0; per={}
    for i in range(0,len(X),128):
        x=torch.as_tensor(X[i:i+128],device=dev); y=torch.as_tensor(Y[i:i+128],device=dev); s=torch.as_tensor(S[i:i+128],device=dev)
        logits=model(x,s)
        for k in range(8):
            lk=logits[k].float()
            tot+=float(F.cross_entropy(lk.reshape(-1,4096),y[:,:,k].reshape(-1),reduction="sum"))
            top1[k]+=float((lk.argmax(-1)==y[:,:,k]).sum())
            top5[k]+=float((lk.topk(5,dim=-1).indices==y[:,:,k][:,:,None]).any(-1).sum())
        n+=y.shape[0]*y.shape[1]
        lsrc=sum(F.cross_entropy(logits[k].float().reshape(-1,4096),y[:,:,k].reshape(-1),reduction="none").reshape(y.shape[0],-1).mean(1) for k in range(8))/8
        for j,src in enumerate(S[i:i+128]): per.setdefault(sources[src],[]).append(float(lsrc[j]))
    model.train()
    return {"ppl":round(float(np.exp(tot/(n*8))),2),"top1":round(float(top1.sum()/(n*8)),4),
            "top5":round(float(top5.sum()/(n*8)),4),
            "per_source_ppl":{k:round(float(np.exp(np.mean(v))),2) for k,v in per.items()}}

model=Mini().to(dev); nparam=sum(p.numel() for p in model.parameters())
opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=0.1,betas=(0.9,0.95))
STEPS,BS=2500,32
sched=torch.optim.lr_scheduler.OneCycleLR(opt,5e-4,total_steps=STEPS,pct_start=0.05)
Xtr_t,Ytr_t,Str_t=[torch.as_tensor(a,device=dev) for a in (Xtr,Ytr,Str)]
rng=np.random.default_rng(0); best=(1e18,None,0); hist=[]; t0=time.time()
for step in range(1,STEPS+1):
    idx=torch.as_tensor(rng.integers(0,len(Xtr),BS),device=dev)
    x,y,s=Xtr_t[idx],Ytr_t[idx],Str_t[idx]
    logits=model(x,s)
    loss=sum(F.cross_entropy(logits[k].reshape(-1,4096),y[:,:,k].reshape(-1),label_smoothing=0.05) for k in range(8))/8
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
    if step%100==0:
        va=evaluate(model,Xva,Yva,Sva); hist.append({"step":step,"val_ppl":va["ppl"],"val_top1":va["top1"]})
        print(f"step {step} val_ppl {va['ppl']} val_top1 {va['top1']}",flush=True)
        if va["ppl"]<best[0]:
            best=(va["ppl"],{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},step)
bank("ntp_train",{"params_M":round(nparam/1e6,2),"best_val_step":best[2],"best_val_ppl":best[0],
                  "history":hist[::2],"train_s":round(time.time()-t0)})
model.load_state_dict(best[1])
va=evaluate(model,Xva,Yva,Sva); te=evaluate(model,Xte,Yte,Ste); tr=evaluate(model,Xtr[:512],Ytr[:512],Str[:512])
bank("ntp_eval",{"val":va,"test":te,"train_sample":tr,
    "bars":{"ppl_lt_unigram":te["ppl"]<float(np.mean(uni_ppl)),
            "top1_gt_unigram":te["top1"]>float(np.mean(uni_top1)),
            "top1_gt_copy":te["top1"]>float((Yte==Xte).mean())}})
torch.save({"state_dict":model.state_dict(),"sources":sources,"ctx":CTX,
            "config":{"d":192,"layers":3,"heads":4},"best_val_step":best[2]},OUT/"mini_brainmu.pt")
bank("checkpoint",{"mb":round((OUT/"mini_brainmu.pt").stat().st_size/1e6,1)})
print("TRAIN3_DONE",flush=True)
