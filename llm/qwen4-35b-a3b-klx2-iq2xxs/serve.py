"""Launch llama-server Qwen4 KLX2, warm-up (PLE page-in) + smoke + speed/TTFT probe.
Args: ctx [extra flags json] [tag]"""
import json, os, subprocess, sys, time, urllib.request
CTX=int(sys.argv[1]) if len(sys.argv)>1 else 16384
EXTRA=json.loads(sys.argv[2]) if len(sys.argv)>2 else []
TAG=sys.argv[3] if len(sys.argv)>3 else str(CTX)
OUT=f"/content/serve_{TAG}.json"
def sh(c):
    try: return subprocess.check_output(c,shell=True,text=True).strip()
    except Exception as e: return f"ERR {e}"
def vram(): return sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader")
def ram(): return sh("free -m | head -2 | tail -1")
subprocess.run("pkill -9 -f llama-server; sleep 3",shell=True)
for _ in range(30):
    used=int(vram().split(",")[0].split()[0])
    if used<500: break
    time.sleep(2)
env=dict(os.environ,LD_LIBRARY_PATH="/content/llama:/content/cudart:/usr/lib64-nvidia")
cmd=["/content/llama/llama-server","-m","/content/model.gguf"]
if os.path.exists("/content/mmproj.gguf"):
    cmd+=["--mmproj","/content/mmproj.gguf"]
cmd+=["--host","127.0.0.1","--port","18080","-ngl","99","-fa","on","-c",str(CTX),
 "-ctk","q8_0","-ctv","q8_0","--jinja","--load-mode","mmap","--lazy-mode","on",
 "-ot","per_layer_token_embd=CPU","--parallel","1","--cache-ram","1024",
 "--reasoning","off","-b","2048","-ub","512"]+EXTRA
res={"ctx":CTX,"tag":TAG,"extra":EXTRA,"cmd":cmd,"vram_before":vram(),"ram_before":ram(),
     "mmproj":os.path.exists("/content/mmproj.gguf")}
log=open(f"/content/server_{TAG}.log","wb")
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
res["log_tail"]=sh(f"tail -40 /content/server_{TAG}.log")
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
        # WARM-UP: PLE page-in, untimed for speed purposes but record wall
        tw=time.time()
        rw=chat([{"role":"user","content":"Say OK."}],16)
        res["warmup"]={"wall_s":round(time.time()-tw,2),
            "content":rw["choices"][0]["message"].get("content"),"timings":rw.get("timings")}
        res["vram_after_warmup"]=vram()
        r1=chat([{"role":"user","content":"What is 17*24? Answer with just the number."}],64)
        res["smoke_nothink"]={"content":r1["choices"][0]["message"].get("content"),
            "reasoning":(r1["choices"][0]["message"].get("reasoning_content") or "")[:200],
            "usage":r1.get("usage"),"timings":r1.get("timings"),"wall_s":r1["_wall_s"]}
        r2=chat([{"role":"user","content":"Count from 1 to 60, comma separated, nothing else."}],512)
        tg=r2.get("timings") or {}
        res["speed_short"]={"wall_s":r2["_wall_s"],"usage":r2.get("usage"),"timings":tg,
            "decode_tok_s":tg.get("predicted_per_second"),
            "prefill_tok_s":tg.get("prompt_per_second"),
            "head":(r2["choices"][0]["message"].get("content") or "")[:120]}
        # ~8k prompt decode
        filler=("The harbour office recorded the tide, the ferry schedule, and the "
                "weather report for the district in a plain ledger each morning. ")
        p8=filler*330+"\n\nNow count from 1 to 60, comma separated, nothing else."
        r8=chat([{"role":"user","content":p8}],512)
        tg8=r8.get("timings") or {}
        res["speed_8k"]={"wall_s":r8["_wall_s"],"usage":r8.get("usage"),"timings":tg8,
            "decode_tok_s":tg8.get("predicted_per_second"),"prefill_tok_s":tg8.get("prompt_per_second")}
        # TTFT warm via stream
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
    res["vram_after_smoke"]=vram(); res["ram_after_smoke"]=ram()
    res["log_tail2"]=sh(f"tail -25 /content/server_{TAG}.log")
json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
print(json.dumps({k:res.get(k) for k in ["ctx","tag","healthy","load_s","vram_loaded","warmup","smoke_nothink","speed_short","speed_8k","ttft_s"]},indent=1,ensure_ascii=False)[:3000])
