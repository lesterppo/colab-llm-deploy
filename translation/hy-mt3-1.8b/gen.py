#!/usr/bin/env python3
"""Hy-MT3-1.8B translation worker (manual VM-side, not wired).

GREEN on free Colab T4 2026-12-18. Downloads official GGUF + llama.cpp
b12847 prebuilt CUDA, serves on 127.0.0.1:18080, translates segments from
/content/hymt3_config.json: {"segments":[{"source":"...","target":"English"}]}
Writes /content/hymt3_out.json. LD_LIBRARY_PATH must include the cudart
dir AND /usr/lib64-nvidia or llama.cpp silently falls back to CPU
(4 tok/s, VRAM 0) - pitfall 22.
"""
import glob, json, os, subprocess, sys, tarfile, time, urllib.request
from huggingface_hub import hf_hub_download
path=hf_hub_download("tencent/Hy-MT3-1.8B-GGUF","Hy-MT3-1.8B-Q8_0.gguf",local_dir="/content/model")
if not glob.glob("/content/llama-bin/**/llama-server",recursive=True):
    os.makedirs("/content/llama-bin",exist_ok=True)
    for asset in ["cudart-llama-b12847-bin-ubuntu-cuda-12.8-x64.tar.gz",
                  "llama-b12847-bin-ubuntu-cuda-12.8-x64.tar.gz"]:
        dest=f"/content/llama-bin/{asset}"
        urllib.request.urlretrieve(
            f"https://github.com/ggml-org/llama.cpp/releases/download/b12847/{asset}",dest)
        with tarfile.open(dest) as tf: tf.extractall("/content/llama-bin")
SERVER=glob.glob("/content/llama-bin/**/llama-server",recursive=True)[0]
LIBDIR=os.path.dirname(SERVER)
for f in glob.glob("/content/llama-bin/cudart-*/libc*.so*"):
    dst=os.path.join(LIBDIR,os.path.basename(f))
    if not os.path.exists(dst): os.symlink(os.path.abspath(f),dst)
env={**os.environ,"LD_LIBRARY_PATH":LIBDIR+":/content/llama-bin:/usr/lib64-nvidia"}
srv=subprocess.Popen([SERVER,"-m",path,"--jinja","-ngl","99","-c","8192",
                      "--host","127.0.0.1","--port","18080"],
                     stdout=open("/content/server.log","w"),stderr=subprocess.STDOUT,env=env)
for _ in range(120):
    try:
        urllib.request.urlopen("http://127.0.0.1:18080/health",timeout=3); break
    except Exception: time.sleep(2)
cfg=json.load(open("/content/hymt3_config.json"))
out=[]
for seg in cfg["segments"]:
    prompt=("Translate the following text into "+seg["target"]+
            ". Note that you should only output the translated result "
            "without any additional explanation:\n"+seg["source"])
    body=json.dumps({"messages":[{"role":"user","content":prompt}],
                     "temperature":0.7,"top_p":0.6,"top_k":20,
                     "repeat_penalty":1.05,"seed":42}).encode()
    req=urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                               data=body,headers={"Content-Type":"application/json"})
    r=json.load(urllib.request.urlopen(req))
    out.append({**seg,"out":r["choices"][0]["message"]["content"].strip()})
json.dump(out,open("/content/hymt3_out.json","w"),ensure_ascii=False,indent=1)
print(len(out),"segments -> /content/hymt3_out.json")
