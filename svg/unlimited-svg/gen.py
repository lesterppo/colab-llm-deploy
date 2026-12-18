#!/usr/bin/env python3
"""Unlimited-SVG image->SVG worker (manual VM-side, not wired).

GREEN on free Colab T4 2026-12-18: BF16-emulated + eager, transformers==4.46.3,
greedy cap 8192, input pad 2048 gray. Load-bearing patches below (pitfall 24):
safetensors header stream-rewrite + streamed CUDA load, chunked SAM attention.
Reads /content/svg_config.json {"inputs":[...png],"out_dir":"/content/svg_out"}.
"""
import json, os, re, subprocess, sys, time, traceback
from pathlib import Path

OUT = Path("/content/svg_out"); OUT.mkdir(exist_ok=True)
STATUS = OUT/"status.json"
state = {"stage":"start","t0":time.time(),"results":{},"attempts":[]}
def flush():
    state["elapsed_s"]=round(time.time()-state["t0"],1)
    STATUS.write_text(json.dumps(state,indent=1,ensure_ascii=False))
flush()

def sh(cmd):
    r=subprocess.run(cmd,shell=True,capture_output=True,text=True)
    return r.returncode, (r.stdout+r.stderr)[-3000:]

# GPU verify
rc,out = sh("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader")
state["gpu"]=out.strip(); print("GPU:",out.strip(),flush=True); flush()

state["stage"]="pip"; flush()
rc,out = sh(f"{sys.executable} -m pip install -q 'transformers==4.46.3' 'tokenizers==0.20.3' einops addict easydict 2>&1 | tail -5")
state["pip_rc"]=rc; state["pip_tail"]=out[-800:]; print("pip rc",rc,out[-500:],flush=True); flush()

import torch
state["torch"]=torch.__version__; state["cuda_cap"]=torch.cuda.get_device_capability()
import transformers; state["transformers"]=transformers.__version__
print(state["torch"], state["transformers"], state["cuda_cap"], flush=True); flush()

from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

state["stage"]="download"; flush()
t=time.time(); model_path=snapshot_download("baidu/Unlimited-SVG")
state["download_s"]=round(time.time()-t,1); state["model_path"]=model_path
print("downloaded",model_path,state["download_s"],flush=True); flush()

tokenizer=AutoTokenizer.from_pretrained(model_path,trust_remote_code=True)
# NOTE run1: card's state_dict=load_file branch OOM-killed in 12GB RAM (silent death).
# run2: low_cpu_mem streamed load fails "'NoneType' object has no attribute 'get'"
# because safetensors header has no __metadata__. Fix: stream-rewrite the file with
# __metadata__ format=pt added to header (data offsets are relative, low RAM), then
# stream weights to GPU.
options={"low_cpu_mem_usage":True,"device_map":"cuda"}
state["weights_via"]="header-patched safetensors + low_cpu_mem_usage+device_map_cuda"
weights=list(Path(model_path).glob("model*.safetensors"))
if len(weights)==1:
    with safe_open(weights[0],framework="pt",device="cpu") as shard:
        state["safetensors_metadata"]=shard.metadata()
    if state["safetensors_metadata"] is None:
        import shutil, struct
        fixed=Path("/content/svg_model"); fixed.mkdir(exist_ok=True)
        for f in Path(model_path).iterdir():
            if f.name==weights[0].name: continue
            dst=fixed/f.name
            if not dst.exists():
                try: dst.symlink_to(f.resolve())
                except Exception: shutil.copy(f,dst)
        dst=fixed/weights[0].name
        if not dst.exists() or dst.stat().st_size<weights[0].stat().st_size:
            with open(weights[0],"rb") as src:
                hlen=struct.unpack("<Q",src.read(8))[0]
                header=json.loads(src.read(hlen))
                header["__metadata__"]={"format":"pt"}
                hb=json.dumps(header).encode()
                hb+=b" "*((8-len(hb)%8)%8)
                with open(dst,"wb") as out:
                    out.write(struct.pack("<Q",len(hb))); out.write(hb)
                    shutil.copyfileobj(src,out,length=8*1024*1024)
            state["header_patched_bytes"]=dst.stat().st_size
        model_path=str(fixed); state["model_path_fixed"]=model_path
        print("header patched ->",model_path,flush=True)
flush()
state["weight_files"]=[str(w.name)+":"+str(w.stat().st_size) for w in weights]; flush()

CAP=8192
def load_model(dtype, attn):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m=AutoModel.from_pretrained(model_path,trust_remote_code=True,use_safetensors=True,
        torch_dtype=dtype,attn_implementation=attn,**options).eval().cuda()
    # Chunked SAM global-attention patch (mathematically identical): vendor code
    # materializes attn_bias [1,12,16384,16384] at 2048px -> 12GiB fp32 SDPA alloc
    # -> OOM on T4 (run3, both FP16 and BF16). Chunk query rows instead.
    import types as _types
    def _get_rel_pos(q_size,k_size,rel_pos):
        # replicate vendor get_rel_pos via interpolation-free indexing if sizes match;
        # fall back to vendor module function when available
        return rel_pos
    patched=0
    for mod in m.modules():
        if type(mod).__name__=="Attention" and getattr(mod,"use_rel_pos",False):
            vendor_mod=sys.modules[type(mod).__module__]
            def make_fwd(vendor_mod):
                def fwd(self,x):
                    B,H,W,_=x.shape
                    qkv=self.qkv(x).reshape(B,H*W,3,self.num_heads,-1).permute(2,0,3,1,4)
                    q,k,v=qkv.reshape(3,B*self.num_heads,H*W,-1).unbind(0)
                    rel_h,rel_w=vendor_mod.add_decomposed_rel_pos(
                        q,self.rel_pos_h,self.rel_pos_w,(H,W),(H,W))
                    q=q.view(B,self.num_heads,H*W,-1); k=k.view(B,self.num_heads,H*W,-1)
                    v=v.view(B,self.num_heads,H*W,-1)
                    rel_h=rel_h.view(B,self.num_heads,rel_h.size(1),rel_h.size(2),rel_h.size(3))
                    rel_w=rel_w.view(B,self.num_heads,rel_w.size(1),rel_w.size(2),rel_w.size(3))
                    outs=[]
                    CH=512
                    for s in range(0,H*W,CH):
                        e=min(s+CH,H*W)
                        bias=(rel_h[:,:,s:e]+rel_w[:,:,s:e]).reshape(B,self.num_heads,e-s,H*W)
                        outs.append(torch.nn.functional.scaled_dot_product_attention(
                            q[:,:,s:e],k,v,attn_mask=bias))
                    x=torch.cat(outs,dim=2)
                    x=x.view(B,self.num_heads,H,W,-1).permute(0,2,3,1,4).reshape(B,H,W,-1)
                    return self.proj(x)
                return fwd
            mod.forward=_types.MethodType(make_fwd(vendor_mod),mod)
            patched+=1
    state.setdefault("sam_attention_patched_modules",patched)
    print("patched SAM attention modules:",patched,flush=True)
    orig=m.generate
    def generate(*a,**k):
        k.pop("temperature",None)
        k.update(max_new_tokens=CAP,no_repeat_ngram_size=0,do_sample=False,repetition_penalty=1)
        return orig(*a,**k)
    m.generate=generate
    return m


cfg=json.loads(Path("/content/svg_config.json").read_text()) if Path("/content/svg_config.json").exists() else {"inputs":["/content/in.png"]}
out_dir=Path(cfg.get("out_dir","/content/svg_out")); out_dir.mkdir(parents=True,exist_ok=True)
# BF16-emulated + eager is the proven route (FP16 masked_scatter_ dies, sdpa unsupported)
model=load_model(torch.bfloat16,"eager")
results={}
for src_path in cfg["inputs"]:
    name=Path(src_path).stem
    prepared=f"/content/{name}_2048.png"
    with Image.open(src_path) as image:
        ImageOps.pad(image.convert("RGB"),(2048,2048),
            method=Image.Resampling.BICUBIC,color=(127,127,127)).save(prepared)
    torch.cuda.reset_peak_memory_stats(); t=time.time()
    with torch.inference_mode():
        raw=model.infer(tokenizer,prompt="<image> SVG:",image_file=prepared,
            output_path=str(out_dir),base_size=2048,image_size=2048,
            crop_mode=False,eval_mode=True)
    raw=raw if isinstance(raw,str) else str(raw)
    m=re.search(r"<svg\b.*?</svg>",raw,re.DOTALL)
    if m: (out_dir/f"{name}.svg").write_text(m.group(),encoding="utf-8")
    results[name]={"latency_s":round(time.time()-t,2),"has_svg":bool(m),
                   "peak_vram_mib":round(torch.cuda.max_memory_allocated()/1048576)}
    print(name,results[name],flush=True)
(out_dir/"timings.json").write_text(json.dumps(results,indent=1))
print("DONE",results)
