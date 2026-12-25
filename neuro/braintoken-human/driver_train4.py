#!/usr/bin/env python3
"""Continuous next-token forecasting: predict next 64d codevec from context.
Bars: held-out R2 > persistence R2 and > 0 (mean baseline)."""
import json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
OUT=Path("/content/bt_out"); R={}
def bank(n,d):
    R[n]=d; (OUT/"results_train4.json").write_text(json.dumps(R,indent=1,default=str))
    print(f"[train4 {n}] {json.dumps(d,default=str)[:1000]}",flush=True)
dev="cuda:0"; torch.manual_seed(0); np.random.seed(0)
import braintoken as bt
with np.load(OUT/"token_corpus.npz") as z: corpus={k:z[k] for k in z.files}
with np.load(OUT/"resting_feats.npz") as z: subjects=z["subjects"]
route_of={"human_resting_eeg":"human","human_motor_eeg":"human","human_meg":"human","human_fnirs":"human",
          "monkey_spike":"monkey","monkey_ieeg":"monkey","mouse_calcium":"mouse",
          "behavior_running_speed":"behavior","behavior_pupil_area":"behavior"}
codebooks={}
for route in ["human","monkey","mouse","behavior"]:
    tok=bt.load(f"/content/weights/{route}",device="cuda:0")
    cb=tok.codebooks(); cb=cb.cpu().numpy() if hasattr(cb,"cpu") else np.asarray(cb)
    codebooks[route]=cb; del tok; torch.cuda.empty_cache()
    print(route,"codebooks",cb.shape,flush=True)
def to_codevec(ids,route):
    cb=codebooks[route]  # [8,4096,8]
    return np.concatenate([cb[k][ids[...,k]] for k in range(8)],axis=-1).astype(np.float32)
sources=sorted(corpus.keys()); src_id={s:i for i,s in enumerate(sources)}
seqs=[]
rest=corpus["human_resting_eeg"]
for i in range(len(rest)):
    sp=2 if subjects[i]>=33 else (1 if subjects[i]>=29 else 0)
    seqs.append((to_codevec(rest[i],"human"),src_id["human_resting_eeg"],sp))
for name in sources:
    if name=="human_resting_eeg": continue
    a=to_codevec(corpus[name],route_of[name]); n=len(a)
    seqs.append((a[:int(n*.7)],src_id[name],0)); seqs.append((a[int(n*.7):int(n*.85)],src_id[name],1)); seqs.append((a[int(n*.85):],src_id[name],2))
CTX=32
def windows(sp):
    X,Y,S=[],[],[]
    for a,src,s in seqs:
        if s!=sp or len(a)<=CTX: continue
        stride=4 if sp==0 else CTX
        for i in range(0,len(a)-CTX,stride):
            X.append(a[i:i+CTX]); Y.append(a[i+1:i+CTX+1]); S.append(src)
    return np.stack(X),np.stack(Y),np.array(S)
Xtr,Ytr,Str=windows(0); Xva,Yva,Sva=windows(1); Xte,Yte,Ste=windows(2)
bank("windows",{"train":list(Xtr.shape),"val":list(Xva.shape),"test":list(Xte.shape),"ctx":CTX})
# baselines on test: persistence (prev), train mean
def r2(pred,true):
    ss_res=((true-pred)**2).sum(); ss_tot=((true-true.mean(axis=(0,1),keepdims=True))**2).sum()
    return round(float(1-ss_res/ss_tot),4)
train_mean=np.concatenate([s[0] for s in seqs if s[2]==0]).mean(0)
bank("baselines",{"persistence_r2":r2(Xte,Yte),"mean_r2":r2(np.broadcast_to(train_mean,Yte.shape),Yte),
                  "persistence_mse":round(float(((Xte-Yte)**2).mean()),5)})

class Forecaster(nn.Module):
    def __init__(self,d=192,layers=3,heads=4):
        super().__init__()
        self.inp=nn.Linear(64,d); self.src=nn.Embedding(len(sources),d); self.pos=nn.Embedding(CTX,d)
        enc=nn.TransformerEncoderLayer(d,heads,d*4,dropout=0.15,batch_first=True,norm_first=True)
        self.tr=nn.TransformerEncoder(enc,layers); self.norm=nn.LayerNorm(d); self.out=nn.Linear(d,64)
    def forward(self,x,src):
        h=self.inp(x)+self.src(src)[:,None,:]+self.pos(torch.arange(x.shape[1],device=x.device))[None]
        mask=torch.triu(torch.ones(x.shape[1],x.shape[1],dtype=torch.bool,device=x.device),diagonal=1)
        return self.out(self.norm(self.tr(h,mask=mask)))+x  # residual: learn delta from persistence
model=Forecaster().to(dev); nparam=sum(p.numel() for p in model.parameters())
opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=0.05)
STEPS,BS=3000,32
sched=torch.optim.lr_scheduler.OneCycleLR(opt,5e-4,total_steps=STEPS,pct_start=0.05)
Xtr_t,Ytr_t,Str_t=[torch.as_tensor(a,device=dev) for a in (Xtr,Ytr,Str)]
@torch.no_grad()
def eval_mse(X,Y,S):
    model.eval(); tot,n=0.0,0; preds=[]
    for i in range(0,len(X),128):
        x=torch.as_tensor(X[i:i+128],device=dev); s=torch.as_tensor(S[i:i+128],device=dev)
        p=model(x,s).cpu().numpy(); preds.append(p)
    model.train(); pred=np.concatenate(preds)
    return float(((pred-Y)**2).mean()), pred
rng=np.random.default_rng(0); best=(1e18,None,0); hist=[]; t0=time.time()
for step in range(1,STEPS+1):
    idx=torch.as_tensor(rng.integers(0,len(Xtr),BS),device=dev)
    x,y,s=Xtr_t[idx],Ytr_t[idx],Str_t[idx]
    loss=F.mse_loss(model(x,s),y)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); sched.step()
    if step%200==0:
        vm,_=eval_mse(Xva,Yva,Sva); hist.append({"step":step,"val_mse":round(vm,5)})
        print(f"step {step} val_mse {vm:.5f}",flush=True)
        if vm<best[0]: best=(vm,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},step)
bank("train",{"params_M":round(nparam/1e6,2),"best_val_step":best[2],"best_val_mse":round(best[0],5),
              "history":hist,"train_s":round(time.time()-t0)})
model.load_state_dict(best[1])
for name,(X,Y,S) in [("val",(Xva,Yva,Sva)),("test",(Xte,Yte,Ste))]:
    mse,pred=eval_mse(X,Y,S)
    per={}
    for src in np.unique(S):
        m=S==src; per[sources[src]]={"r2":r2(pred[m],Y[m]),"persistence_r2":r2(X[m],Y[m])}
    bank(f"eval_{name}",{"mse":round(mse,5),"r2":r2(pred,Y),"persistence_r2":r2(X,Y),"per_source":per})
torch.save({"state_dict":model.state_dict(),"sources":sources,"ctx":CTX,"best_val_step":best[2]},OUT/"codevec_forecaster.pt")
bank("checkpoint",{"mb":round((OUT/"codevec_forecaster.pt").stat().st_size/1e6,1)})
print("TRAIN4_DONE",flush=True)
