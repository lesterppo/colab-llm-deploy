"""Qwable-9B-Claude-Fable-5 Q8_0 setup on Colab T4: hw probe + llama.cpp b13598 + GGUF/mmproj parallel-range download."""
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
    with urllib.request.urlopen(req,timeout=120) as r, open(path,"r+b") as f:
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
    # retry each range up to 3x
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
    flags={k:(k in helpout) for k in ["--n-cpu-moe","--fit","--reasoning","--jinja","-ot","--override-tensor","-ctk","--chat-template-kwargs","--lazy-mode","--load-mode","--mmproj","--spec-type","--no-mmproj-offload","--mmproj-offload"]}
    ver=subprocess.run(["/content/llama/llama-server","--version"],capture_output=True,text=True,env=env)
    st("llama_ready",flags=flags,version=(ver.stdout+ver.stderr).strip()[:300])
    base="https://huggingface.co/empero-ai/Qwable-9B-Claude-Fable-5-GGUF/resolve/main/"
    st("download_mmproj")
    mm_sz,mm_s=download(base+"mmproj-Qwable-9B-Claude-Fable-5-f16.gguf","/content/mmproj.gguf",4)
    st("download_model",mmproj_bytes=mm_sz,mmproj_s=mm_s)
    m_sz,m_s=download(base+"Qwable-9B-Claude-Fable-5-Q8_0.gguf","/content/model.gguf",8)
    st("ready",model_bytes=m_sz,model_dl_s=m_s,mmproj_bytes=mm_sz,mmproj_s=mm_s,
       setup_s=round(time.time()-t0,1),hw=hw,flags=flags)
except Exception as e:
    st("setup_failed",err=repr(e)); raise
