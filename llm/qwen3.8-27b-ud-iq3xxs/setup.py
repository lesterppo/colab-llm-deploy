"""Qwen3.8-27B dense UD-IQ3_XXS setup on Colab T4: hw probe + llama.cpp b13598 + GGUF/mmproj/MTP parallel-range download."""
import json, os, subprocess, time, urllib.request, concurrent.futures
PH="/content/phase.json"
def st(phase,**kw):
    d={"phase":phase,"t":time.time(),**kw}
    json.dump(d,open(PH,"w"),indent=1); print(d,flush=True)
def sh(c): return subprocess.check_output(c,shell=True,text=True).strip()

def head_size(url):
    req=urllib.request.Request(url,method="HEAD")
    with urllib.request.urlopen(req,timeout=60) as r:
        return int(r.headers["Content-Length"]), r.geturl()

def dl_range(args):
    url,path,start,end=args
    req=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end}"})
    with urllib.request.urlopen(req,timeout=180) as r, open(path,"r+b") as f:
        f.seek(start)
        while True:
            chunk=r.read(1<<20)
            if not chunk: break
            f.write(chunk)
    return end-start+1

def download(url,path,nstreams=8):
    size,final=head_size(url)
    if os.path.exists(path) and os.path.getsize(path)==size:
        return size,0.0
    t0=time.time()
    with open(path,"wb") as f: f.truncate(size)
    bounds=[(size*i//nstreams, size*(i+1)//nstreams-1) for i in range(nstreams)]
    def job(b):
        for attempt in range(3):
            try: return dl_range((final,path,b[0],b[1]))
            except Exception as e:
                if attempt==2: raise
                time.sleep(5)
    with concurrent.futures.ThreadPoolExecutor(max_workers=nstreams) as ex:
        list(ex.map(job,bounds))
    got=os.path.getsize(path)
    assert got==size,f"{path} size {got}!={size}"
    return size,round(time.time()-t0,1)

t0=time.time()
try:
    hw={"gpu":sh("nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader"),
        "ram_gb":round(int(sh("grep MemTotal /proc/meminfo | awk '{print $2}'"))/1048576,1),
        "cpus":os.cpu_count(),"disk":sh("df -h /content | tail -1")}
    st("hw",**hw); json.dump(hw,open("/content/hw.json","w"),indent=1)
    BUILD,CUDA="b13598","12.8"
    for tar,dest in [(f"llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz","llama"),
                     (f"cudart-llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz","cudart")]:
        if os.path.exists(f"/content/{dest}/llama-server") or os.path.exists(f"/content/{dest}/libcudart.so.12"):
            continue
        st("download_"+dest)
        subprocess.run(f"mkdir -p /content/{dest} && curl -sL --retry 3 "
          f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{tar} -o /content/{tar} "
          f"&& (tar xzf /content/{tar} -C /content/{dest} --strip-components=1 2>/dev/null || tar xzf /content/{tar} -C /content/{dest})",
          shell=True,check=True)
    p=sh("find /content/llama -name llama-server -type f | head -1")
    assert p, "llama-server not found"
    if p!="/content/llama/llama-server":
        subprocess.run(f"cp -a $(dirname {p})/. /content/llama/",shell=True,check=True)
    env=dict(os.environ,LD_LIBRARY_PATH="/content/llama:/content/cudart:/usr/lib64-nvidia")
    helpout=subprocess.run(["/content/llama/llama-server","--help"],capture_output=True,text=True,env=env).stdout
    open("/content/llama_help.txt","w").write(helpout)
    spec_lines=[l for l in helpout.splitlines() if any(k in l.lower() for k in
        ["spec","draft","mtp","model-draft","-md"])]
    open("/content/help_spec.txt","w").write("\n".join(spec_lines))
    flags={k:(k in helpout) for k in ["--n-cpu-moe","--fit","--reasoning","--jinja","-ot","--override-tensor","-ctk","--chat-template-kwargs","--lazy-mode","--load-mode","--mmproj","--spec-type","--model-draft","--spec-draft-n-max","--spec-draft-ngl","--no-mmproj-offload","--mmproj-offload"]}
    ver=subprocess.run(["/content/llama/llama-server","--version"],capture_output=True,text=True,env=env)
    st("llama_ready",flags=flags,version=(ver.stdout+ver.stderr).strip()[:300],spec_help=spec_lines[:40])
    base="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/"
    files={"model":"Qwen3.8-27B-UD-IQ3_XXS.gguf","mmproj":"mmproj-F16.gguf",
           "mtp":"MTP/mtp-Qwen3.8-27B-Q4_0.gguf"}
    # HEAD-verify all names first; on failure dump repo tree for diagnosis
    heads={}
    for k,fn in files.items():
        try:
            sz,_=head_size(base+fn); heads[k]={"file":fn,"bytes":sz,"gib":round(sz/1073741824,3)}
        except Exception as e:
            heads[k]={"file":fn,"head_err":repr(e)}
    st("heads",heads=heads)
    if any("head_err" in v for v in heads.values()):
        try:
            req=urllib.request.Request("https://huggingface.co/api/models/unsloth/Qwen3.8-27B-GGUF/tree/main?recursive=true")
            with urllib.request.urlopen(req,timeout=60) as r: tree=json.load(r)
            listing=[{"path":x.get("path"),"size":x.get("size")} for x in tree if str(x.get("path","")).endswith(".gguf")]
        except Exception as e:
            listing=[{"tree_err":repr(e)}]
        json.dump({"heads":heads,"gguf_listing":listing},open("/content/heads.json","w"),indent=1)
        st("head_failed",heads=heads,gguf_listing=listing)
        raise SystemExit("HEAD failed for at least one file; see heads.json")
    json.dump({"heads":heads},open("/content/heads.json","w"),indent=1)
    out={}
    for k,dest,ns in [("mmproj","/content/mmproj.gguf",4),("mtp","/content/mtp.gguf",4),("model","/content/model.gguf",8)]:
        st("download_"+k)
        sz,s=download(base+files[k],dest,ns)
        out[k]={"file":files[k],"bytes":sz,"gib":round(sz/1073741824,3),"dl_s":s}
    st("ready",files=out,setup_s=round(time.time()-t0,1),hw=hw,flags=flags)
    json.dump({"files":out,"hw":hw,"flags":flags},open("/content/setup.json","w"),indent=1)
except SystemExit:
    raise
except Exception as e:
    st("setup_failed",err=repr(e)); raise
