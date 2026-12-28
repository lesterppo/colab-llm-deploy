"""Launch llama-server Qwen3.8-27B IQ3_XXS one rung: health+warm+smoke+fixed256+TTFT+VRAM+log grep.
Placeholders baked per rung: TAG, CTX, EXTRA (extra CLI flags list)."""
import json, os, subprocess, time, urllib.request
import sys
CTX=int(sys.argv[1]) if len(sys.argv)>1 else 32768
MTP=(len(sys.argv)>2 and sys.argv[2]=="mtp")
TAG=("on" if MTP else "off")+str(CTX//1024)+"k"
EXTRA=["-md","/content/mtp.gguf","--spec-type","draft-mtp","--spec-draft-ngl","99"] if MTP else []
OUT=f"/content/serve_{TAG}.json"
def sh(c):
    try: return subprocess.check_output(c,shell=True,text=True).strip()
    except Exception as e: return f"ERR {e}"
def vram(): return sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader")
def vram_used():
    try: return int(vram().split(",")[0].split()[0])
    except Exception: return -1
def ram(): return sh("free -m | head -2 | tail -1")
json.dump({"phase":"serve_"+TAG,"t":time.time()},open("/content/phase.json","w"))
subprocess.run("pkill -9 -f llama-server; sleep 3",shell=True)
for _ in range(40):
    if vram_used()<500: break
    time.sleep(2)
env=dict(os.environ,LD_LIBRARY_PATH="/content/llama:/content/cudart:/usr/lib64-nvidia")
cmd=["/content/llama/llama-server","-m","/content/model.gguf","--mmproj","/content/mmproj.gguf",
 "--host","127.0.0.1","--port","18080","-ngl","99","-fa","on","-c",str(CTX),
 "-ctk","q8_0","-ctv","q8_0","--jinja","--load-mode","mmap","--lazy-mode","on",
 "--parallel","1","--cache-ram","1024",
 "--reasoning","off","-b","2048","-ub","512"]+EXTRA
res={"tag":TAG,"ctx":CTX,"extra":EXTRA,"cmd":cmd,"vram_before":vram(),"ram_before":ram()}
logpath=f"/content/server_{TAG}.log"
log=open(logpath,"wb")
t0=time.time()
proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
open("/content/server.pid","w").write(str(proc.pid))
res["pid"]=proc.pid
healthy=False
while time.time()-t0<900:
    if proc.poll() is not None:
        res["died_rc"]=proc.returncode; break
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/health",timeout=5) as r:
            if r.status==200: healthy=True; break
    except Exception: pass
    time.sleep(3)
res["healthy"]=healthy; res["load_s"]=round(time.time()-t0,1)
res["vram_loaded"]=vram(); res["ram_loaded"]=ram()
if healthy:
    def chat(msgs,max_tokens=256,think=False,**kw):
        body={"messages":msgs,"temperature":0,"max_tokens":max_tokens,
              "chat_template_kwargs":{"enable_thinking":think},**kw}
        req=urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
            data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        t=time.time()
        with urllib.request.urlopen(req,timeout=900) as r: d=json.load(r)
        d["_wall_s"]=round(time.time()-t,2); return d
    try:
        # warm-up (not timed): fills lazy tensors / CUDA graphs
        w=chat([{"role":"user","content":"Say OK."}],16)
        res["warmup"]={"content":(w["choices"][0]["message"].get("content") or "")[:80],
                       "wall_s":w["_wall_s"],"timings":w.get("timings")}
        res["vram_after_warm"]=vram()
        r1=chat([{"role":"user","content":"What is 17*24? Answer with just the number."}],64)
        res["smoke_17x24"]={"content":r1["choices"][0]["message"].get("content"),
            "reasoning":(r1["choices"][0]["message"].get("reasoning_content") or "")[:200],
            "usage":r1.get("usage"),"timings":r1.get("timings"),"wall_s":r1["_wall_s"]}
        # fixed 256-token generation, same prompt every rung
        r2=chat([{"role":"user","content":"Count from 1 to 300, comma separated, nothing else."}],256)
        tg=r2.get("timings") or {}
        res["gen256"]={"wall_s":r2["_wall_s"],"usage":r2.get("usage"),"timings":tg,
            "decode_tok_s":tg.get("predicted_per_second"),
            "prefill_tok_s":tg.get("prompt_per_second"),
            "finish":r2["choices"][0].get("finish_reason"),
            "head":(r2["choices"][0]["message"].get("content") or "")[:160]}
        # repeat gen256 once for stability
        r3=chat([{"role":"user","content":"Count from 1 to 300, comma separated, nothing else."}],256)
        tg3=r3.get("timings") or {}
        res["gen256_repeat"]={"wall_s":r3["_wall_s"],"usage":r3.get("usage"),"timings":tg3,
            "decode_tok_s":tg3.get("predicted_per_second")}
        # TTFT via stream
        body={"messages":[{"role":"user","content":"Say hello in one short sentence."}],
              "temperature":0,"max_tokens":32,"stream":True,"chat_template_kwargs":{"enable_thinking":False}}
        req=urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
            data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        t=time.time(); ttft=None
        with urllib.request.urlopen(req,timeout=300) as r:
            for line in r:
                if line.strip().startswith(b"data:") and b"[DONE]" not in line:
                    ttft=round(time.time()-t,3); break
        res["ttft_s"]=ttft
    except Exception as e:
        res["smoke_err"]=repr(e)
    res["vram_after_gen"]=vram(); res["ram_after_gen"]=ram()
# log evidence: offload / CPU spill / buffers / draft / KV lines
grep=sh(f"grep -iE 'offload|cpu|buffer|draft|spec|kv|layer|tensor|vram|memory|gated|delta|fused|accept' {logpath} | head -120")
res["log_grep"]=grep.splitlines() if grep and not grep.startswith("ERR") else []
res["log_tail"]=sh(f"tail -30 {logpath}")
json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
json.dump({"phase":"serve_done_"+TAG,"healthy":healthy,"t":time.time()},open("/content/phase.json","w"))
print(json.dumps({k:res.get(k) for k in ["tag","ctx","extra","healthy","load_s","vram_loaded","vram_after_warm","vram_after_gen","smoke_17x24","gen256","gen256_repeat","ttft_s"]},indent=1,ensure_ascii=False))
