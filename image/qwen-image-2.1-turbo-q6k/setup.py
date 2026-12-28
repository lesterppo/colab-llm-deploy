"""Leg4 setup: hw, sd.cpp prebuilt-or-build, weights download parallel-range."""
import json, os, subprocess, time, urllib.request, concurrent.futures, sys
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
    st("head",file=os.path.basename(path),bytes=size,url=url)
    if os.path.exists(path) and os.path.getsize(path)==size:
        return size,0.0
    t0=time.time()
    with open(path,"wb") as f: f.truncate(size)
    if size<50_000_000:
        urllib.request.urlretrieve(final,path)
    else:
        bounds=[(size*i//nstreams, size*(i+1)//nstreams-1) for i in range(nstreams)]
        def job(b):
            for attempt in range(4):
                try: return dl_range((final,path,b[0],b[1]))
                except Exception:
                    if attempt==3: raise
                    time.sleep(5)
        with concurrent.futures.ThreadPoolExecutor(max_workers=nstreams) as ex:
            list(ex.map(job,bounds))
    got=os.path.getsize(path)
    assert got==size,f"{path} {got}!={size}"
    return size,round(time.time()-t0,1)

t0=time.time()
try:
    hw={"gpu":sh("nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader"),
        "ram_gb":round(int(sh("grep MemTotal /proc/meminfo | awk '{print $2}'"))/1048576,1),
        "cpus":os.cpu_count(),"disk":sh("df -h /content | tail -1"),
        "nvcc":sh("nvcc --version | tail -1"),"cmake":sh("cmake --version | head -1"),
        "gcc":sh("gcc --version | head -1")}
    json.dump(hw,open("/content/hw.json","w"),indent=1); st("hw",**hw)
    # --- sd.cpp: try prebuilt release asset linux cuda ---
    route=None; sdcli=None; build_s=None; rel_info={}
    try:
        req=urllib.request.Request("https://api.github.com/repos/leejet/stable-diffusion.cpp/releases/latest",
            headers={"Accept":"application/vnd.github+json","User-Agent":"leg4"})
        rel=json.load(urllib.request.urlopen(req,timeout=60))
        assets=[a["name"] for a in rel.get("assets",[])]
        rel_info={"tag":rel.get("tag_name"),"published":rel.get("published_at"),"assets":assets}
        json.dump(rel_info,open("/content/release.json","w"),indent=1)
        st("release",**rel_info)
        cand=[a for a in rel["assets"] if "linux" in a["name"].lower() and ("cuda" in a["name"].lower() or "cu" in a["name"].lower()) and a["name"].endswith(".zip")]
        if cand:
            a=cand[0]; st("prebuilt_download",name=a["name"],bytes=a["size"])
            download(a["browser_download_url"],"/content/sd.zip",4)
            subprocess.run("mkdir -p /content/sdpre && cd /content/sdpre && unzip -o -q /content/sd.zip && find . -name 'sd-cli' -o -name 'sd' | head",shell=True)
            p=sh("find /content/sdpre -name sd-cli -type f | head -1")
            if p:
                subprocess.run(f"chmod +x {p}",shell=True)
                r=subprocess.run([p,"--help"],capture_output=True,text=True,timeout=60)
                open("/content/sd_help.txt","w").write(r.stdout+r.stderr)
                if "diffusion-model" in (r.stdout+r.stderr):
                    sdcli=p; route=f"prebuilt {rel_info['tag']} {a['name']}"
                else:
                    st("prebuilt_unusable",help_head=(r.stdout+r.stderr)[:500])
    except Exception as e:
        st("prebuilt_check_failed",err=repr(e))
    if not sdcli:
        st("clone_sd")
        if not os.path.exists("/content/sdcpp/.git"):
            subprocess.run("cd /content && git clone --recursive --depth 1 https://github.com/leejet/stable-diffusion.cpp sdcpp",shell=True,check=True)
        commit=sh("cd /content/sdcpp && git log -1 --format='%H %ci'")
        st("build_start",commit=commit)
        bt=time.time()
        # lean: sd-cli only, CUDA arch 75
        cmd=("cd /content/sdcpp && cmake -S . -B build -DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 "
             "-DCMAKE_BUILD_TYPE=Release > /content/cmake.log 2>&1 && "
             f"cmake --build build --config Release -j{os.cpu_count()} --target sd-cli > /content/build.log 2>&1")
        r=subprocess.run(cmd,shell=True)
        build_s=round(time.time()-bt,1)
        if r.returncode!=0:
            st("build_failed",rc=r.returncode,build_s=build_s,
               cmake_tail=open("/content/cmake.log").read()[-2000:] if os.path.exists("/content/cmake.log") else "",
               build_tail=open("/content/build.log").read()[-3000:] if os.path.exists("/content/build.log") else "")
            sys.exit(2)
        p=sh("find /content/sdcpp/build -name sd-cli -type f | head -1")
        assert p,"sd-cli not found after build"
        sdcli=p; route=f"source build {commit}"
        r=subprocess.run([p,"--help"],capture_output=True,text=True,timeout=60)
        open("/content/sd_help.txt","w").write(r.stdout+r.stderr)
    helpout=open("/content/sd_help.txt").read()
    flags={k:(k in helpout) for k in ["--diffusion-model","--vae","--llm","--llm_vision","--sigmas","--steps","--cfg-scale","--sampling-method","--diffusion-fa","--flash-attn","--vae-tiling","--backend","--auto-fit","-r","--ref-image","--offload-to-cpu","--clip-on-cpu","--vae-on-cpu","--control-net-cpu"]}
    st("sd_ready",sdcli=sdcli,route=route,build_s=build_s,flags=flags)
    json.dump({"sdcli":sdcli,"route":route,"build_s":build_s,"flags":flags,"release":rel_info},open("/content/sd.json","w"),indent=1)
    # --- weights ---
    files=[
      ("https://huggingface.co/m9ter1a/Qwen-Image-2.1-Turbo-GGUF/resolve/main/qwen-image-2.1-turbo-Q6_K.gguf","/content/denoiser.gguf"),
      ("https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF/resolve/main/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf","/content/llm.gguf"),
      ("https://huggingface.co/unsloth/Qwen3-VL-8B-Instruct-GGUF/resolve/main/mmproj-F16.gguf","/content/mmproj.gguf"),
      ("https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors","/content/vae.safetensors"),
    ]
    dl={}
    for url,path in files:
        st("download",file=os.path.basename(path))
        sz,sec=download(url,path,8)
        dl[os.path.basename(path)]={"bytes":sz,"dl_s":sec,"url":url}
        st("downloaded",file=os.path.basename(path),bytes=sz,dl_s=sec)
    json.dump({"hw":hw,"route":route,"build_s":build_s,"sdcli":sdcli,"flags":flags,"downloads":dl,
               "setup_s":round(time.time()-t0,1)},open("/content/setup.json","w"),indent=1)
    st("ready",route=route,build_s=build_s,setup_s=round(time.time()-t0,1),downloads=dl)
except SystemExit:
    raise
except Exception as e:
    import traceback; st("setup_failed",err=repr(e),tb=traceback.format_exc()[-2000:]); raise
