#!/usr/bin/env python3
"""Closed-loop BrainAgent server: QC gate loop + binary-switch BCI loop.
Labels hidden server-side; agent observes, acts, adapts."""
import json, os, secrets, subprocess, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import numpy as np
TOKEN = Path("/content/brain_token.txt").read_text().strip()
def sh(cmd, timeout=1200):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    print((p.stdout or "")[-300:], (p.stderr or "")[-300:], flush=True)
sh([sys.executable,"-m","pip","install","-q",
    "git+https://github.com/BAAI-Brain-Inspired-Group/braintoken.git@15ef1c0cf94aa8a93de961e83c1c5b062464b91ae78b8fb6d775b8357d7b6be0"],900)
if not Path("/content/braintoken/examples").exists():
    sh(["git","clone","-q","--depth","1","https://github.com/BAAI-Brain-Inspired-Group/braintoken.git","/content/braintoken"],600)
os.environ["HF_HUB_DISABLE_XET"]="1"
from huggingface_hub import snapshot_download
snapshot_download("baai-brain/braintoken-1221-human", local_dir="/content/weights/human",
                  allow_patterns=["config.json","model.safetensors","SHA256SUMS"])
import torch, torch.nn as nn, torch.nn.functional as F
import braintoken as bt
tok = bt.load("/content/weights/human", device="cuda:0")
rng = np.random.default_rng(secrets.randbits(32))
with np.load("/content/braintoken/examples/data/resting_eeg.npz") as z:
    RX, labels, subjects, rchans, rfs = z["eeg"], z["labels"], z["subjects"], z["channels"].tolist(), float(z["fs"])
with np.load("/content/braintoken/examples/data/human_eeg.npz") as z:
    motor, mchans, mfs = z["eeg"], z["channels"].tolist(), float(z["fs"])

# MLP eyes head (subjects<33)
feats=[]
for sig in RX:
    [w]=tok.prepare("human/eeg",sig,fs=rfs,channel_names=rchans,n_time=sig.shape[1])
    [tk]=tok.encode(w); [df]=tok.decoder_features(tk); df=df.cpu().numpy()
    feats.append(np.concatenate([df.mean(0),df.std(0)]))
feats=np.stack(feats); tr=subjects<33
mu,sd=feats[tr].mean(0),feats[tr].std(0)+1e-9
torch.manual_seed(0)
mlp=nn.Sequential(nn.Linear(feats.shape[1],128),nn.GELU(),nn.Dropout(0.3),nn.Linear(128,1)).cuda()
opt=torch.optim.AdamW(mlp.parameters(),lr=1e-3,weight_decay=1e-2)
X1=torch.as_tensor((feats[tr]-mu)/sd,dtype=torch.float32,device="cuda")
y1=torch.as_tensor(labels[tr],dtype=torch.float32,device="cuda")
for ep in range(300):
    opt.zero_grad(); loss=F.binary_cross_entropy_with_logits(mlp(X1).squeeze(-1),y1); loss.backward(); opt.step()
mlp.eval(); print("mlp trained",flush=True)

def qc_metrics(sig,chans,fs):
    [w]=tok.prepare("human/eeg",sig,fs=fs,channel_names=chans,n_time=sig.shape[1])
    [tk]=tok.encode(w); [dec]=tok.decode(tk,masks=w,tiled=True); vals=w.to_physical(dec)
    xh=np.asarray(vals[0,:sig.shape[0],:sig.shape[1]],dtype=np.float64); x=sig.astype(np.float64)
    rs=[np.corrcoef(x[i],xh[i])[0,1] for i in range(x.shape[0]) if x[i].std()>0 and xh[i].std()>0]
    n=sig.shape[1]; quarters=[round(float(np.sqrt((x[:,j*n//4:(j+1)*n//4]**2).mean())*1e6),1) for j in range(4)]
    return {"recon_r":round(float(np.median(rs)),4),"rms_uv":round(float(np.sqrt((x**2).mean())*1e6),1),
            "dead_channels":int((x.std(axis=1)==0).sum()),"n_channels":int(x.shape[0]),
            "quarter_rms_uv":quarters,"rmse_uv":round(float(np.sqrt(((x-xh)**2).mean())*1e6),1)}

# ---- QC stream: 12 windows, hidden kinds
test_idx=[i for i in range(len(RX)) if subjects[i]>=33]
qc_items=[]
for j in range(5):
    i=test_idx[j*3]; qc_items.append(dict(sig=RX[i].copy(),chans=rchans,fs=rfs,kind="clean"))
for j in range(3):
    i=test_idx[20+j*3]; s=RX[i].copy(); s=s+rng.normal(0,s.std(),s.shape).astype(s.dtype)
    qc_items.append(dict(sig=s,chans=rchans,fs=rfs,kind="noisy"))
for j in range(2):
    s=motor.copy(); s[::2]=0; qc_items.append(dict(sig=s,chans=mchans,fs=mfs,kind="dropout"))
for j in range(2):
    i=test_idx[40+j*3]; s=RX[i].copy(); s[:,320:]=s[:,320:]*3+50e-6
    qc_items.append(dict(sig=s,chans=rchans,fs=rfs,kind="artifact"))
rng.shuffle(qc_items)
qc_state={"i":0,"decisions":[],"repaired":{}}
# ---- BCI: 10 targets, eyes-closed=LEFT, eyes-open=RIGHT
pool={0:[i for i in test_idx if labels[i]==0],1:[i for i in test_idx if labels[i]==1]}
for k in pool: rng.shuffle(pool[k])
targets=[int(rng.integers(0,2)) for _ in range(10)]
bci={"round":0,"cursor":0,"steps":0,"hits":0,"repeats":0,"cur_idx":None,"first_mlp_correct":0,"log":[]}
def bci_draw():
    t=targets[bci["round"]]; bci["cur_idx"]=pool[t].pop()
def bci_observe():
    i=bci["cur_idx"]; f=feats[i]
    with torch.no_grad():
        p=float(torch.sigmoid(mlp(torch.as_tensor((f-mu)/sd,dtype=torch.float32,device="cuda"))).item())
    sig=RX[i].astype(np.float64); fr=np.fft.rfftfreq(sig.shape[1],d=1/rfs)
    P=np.abs(np.fft.rfft(sig,axis=1))**2
    alpha=float(P[:,(fr>=8)&(fr<13)].mean()/P[:,(fr>=1)&(fr<30)].mean())
    return {"round":bci["round"]+1,"target":"LEFT" if targets[bci["round"]]==1 else "RIGHT",
            "cursor":bci["cursor"],"mlp_p_closed":round(p,3),"alpha_ratio":round(alpha,3),
            "note":"eyes-closed window = LEFT command, eyes-open = RIGHT; repeat draws fresh window same intent"}

def repair(sig):
    x=sig.copy().astype(np.float64)
    dead=np.where(x.std(axis=1)==0)[0]
    alive=np.where(x.std(axis=1)>0)[0]
    for d in dead:  # interpolate from nearest alive channels
        near=alive[np.argsort(np.abs(alive-d))[:2]]; x[d]=x[near].mean(0)
    # clip extreme artifact samples at 4 robust sigma per channel
    med=np.median(x,axis=1,keepdims=True); mad=np.median(np.abs(x-med),axis=1,keepdims=True)*1.4826+1e-12
    x=np.clip(x,med-4*mad,med+4*mad)
    # 5-tap smoothing to suppress broadband noise
    k=np.ones(5)/5; x=np.stack([np.convolve(np.pad(row,(2,2),mode="edge"),k,mode="valid") for row in x])
    return x.astype(sig.dtype)

def tool(name,args):
    if name=="qc_next":
        if qc_state["i"]>=len(qc_items): return {"done":True,"n":len(qc_items)}
        return {"window":qc_state["i"]+1,"of":len(qc_items)}
    if name=="qc_observe":
        it=qc_items[qc_state["i"]]; return qc_metrics(it["sig"],it["chans"],it["fs"])
    if name=="qc_repair":
        it=qc_items[qc_state["i"]]; rep=repair(it["sig"]); qc_state["repaired"][qc_state["i"]]=rep
        return {"repaired_qc":qc_metrics(rep,it["chans"],it["fs"])}
    if name=="qc_decide":
        it=qc_items[qc_state["i"]]; act=args["action"]
        qc_state["decisions"].append({"window":qc_state["i"]+1,"kind":it["kind"],"action":act,
                                      "repaired":qc_state["i"] in qc_state["repaired"]})
        qc_state["i"]+=1
        return {"recorded":act,"remaining":len(qc_items)-qc_state["i"]}
    if name=="qc_grade":
        d=qc_state["decisions"]
        accepted=[x for x in d if x["action"]=="accept"]
        good=lambda x: x["kind"]=="clean" or x["repaired"]
        return {"decisions":d,"accepted":len(accepted),
                "accepted_good":sum(good(x) for x in accepted),
                "clean_rejected":sum(1 for x in d if x["kind"]=="clean" and x["action"]!="accept"),
                "bad_accepted_unrepaired":sum(1 for x in accepted if x["kind"]!="clean" and not x["repaired"])}
    if name=="bci_start":
        bci_draw(); return bci_observe()
    if name=="bci_observe": return bci_observe()
    if name=="bci_act":
        act=args["action"]; bci["steps"]+=1
        if act=="repeat":
            bci["repeats"]+=1
            if bci["repeats"]>15: return {"error":"repeat budget exhausted"}
            bci_draw(); return bci_observe()
        want=1 if act=="LEFT" else 0; hit=(want==targets[bci["round"]])
        bci["hits"]+=int(hit); bci["cursor"]+=(-1 if act=="LEFT" else 1)
        bci["log"].append({"round":bci["round"]+1,"target":"LEFT" if targets[bci["round"]]==1 else "RIGHT",
                           "action":act,"hit":hit})
        bci["round"]+=1
        if bci["round"]>=10: return {"done":True,"hits":bci["hits"],"steps":bci["steps"],"repeats":bci["repeats"],"log":bci["log"]}
        bci_draw(); return {"hit":hit,**bci_observe()}
    return {"error":f"unknown {name}"}

class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_POST(self):
        if self.headers.get("Authorization")!=f"Bearer {TOKEN}":
            self.send_response(401); self.end_headers(); return
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        try: res=tool(body["name"],body.get("args",{}))
        except Exception as e: res={"error":f"{type(e).__name__}: {str(e)[:400]}"}
        data=json.dumps(res).encode()
        self.send_response(200); self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"brain-loop ok")
print("serving 8765",flush=True)
HTTPServer(("127.0.0.1",8765),H).serve_forever()
