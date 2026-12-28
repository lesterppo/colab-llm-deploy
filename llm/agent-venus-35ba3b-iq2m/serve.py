"""Launch llama-server for Agent-Venus IQ2_M, health+smoke+VRAM/speed probe.
Args: ctx [extra flags json]. Proven 2026-12-28: ctx16384 VRAM 14,039 MiB,
ctx32768 VRAM 14,295 MiB, ctx16384+MTP (--spec-type draft-mtp
--spec-draft-n-max 2) VRAM 14,597 MiB decode 53.0 vs 41.6 tok/s.
Server keeps running after this script exits (start_new_session).
Adapted from proven leg driver, not re-run as a wrapper."""
import json, os, subprocess, sys, time, urllib.request
CTX=int(sys.argv[1]) if len(sys.argv)>1 else 16384
EXTRA=json.loads(sys.argv[2]) if len(sys.argv)>2 else []
OUT=f"/content/serve_{CTX}.json"
def sh(c):
    try: return subprocess.check_output(c,shell=True,text=True).strip()
    except Exception as e: return f"ERR {e}"
def vram(): return sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader")
def ram(): return sh("free -m | head -2 | tail -1")
# kill old server by pid file / pgrep
subprocess.run("pkill -9 -f llama-server; sleep 3",shell=True)
for _ in range(30):
    used=int(vram().split(",")[0].split()[0])
    if used<500: break
    time.sleep(2)
env=dict(os.environ,LD_LIBRARY_PATH="/content/llama:/content/cudart:/usr/lib64-nvidia")
cmd=["/content/llama/llama-server","-m","/content/model.gguf","--mmproj","/content/mmproj.gguf",
 "--host","127.0.0.1","--port","18080","-ngl","99","-fa","on","-c",str(CTX),
 "-ctk","q8_0","-ctv","q8_0","--jinja","--load-mode","mmap","--lazy-mode","on",
 "-ot","per_layer_token_embd=CPU","--parallel","1","--cache-ram","1024",
 "--reasoning","off","-b","2048","-ub","512"]+EXTRA
res={"ctx":CTX,"extra":EXTRA,"cmd":cmd,"vram_before":vram(),"ram_before":ram()}
log=open(f"/content/server_{CTX}.log","wb")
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
res["log_tail"]=sh(f"tail -40 /content/server_{CTX}.log")
if healthy:
    def chat(msgs,max_tokens=256,think=False,**kw):
        body={"messages":msgs,"temperature":0,"max_tokens":max_tokens,
              "chat_template_kwargs":{"enable_thinking":think},**kw}
        req=urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
            data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
        t=time.time()
        with urllib.request.urlopen(req,timeout=600) as r: d=json.load(r)
        d["_wall_s"]=round(time.time()-t,2); return d
    try:
        r1=chat([{"role":"user","content":"What is 17*24? Answer with just the number."}],64)
        res["smoke_nothink"]={"content":r1["choices"][0]["message"].get("content"),
            "reasoning":(r1["choices"][0]["message"].get("reasoning_content") or "")[:200],
            "usage":r1.get("usage"),"timings":r1.get("timings"),"wall_s":r1["_wall_s"]}
        r2=chat([{"role":"user","content":"Count from 1 to 60, comma separated, nothing else."}],512)
        tg=r2.get("timings") or {}
        res["speed_short"]={"wall_s":r2["_wall_s"],"usage":r2.get("usage"),"timings":tg,
            "decode_tok_s":tg.get("predicted_per_second"),"head":(r2["choices"][0]["message"].get("content") or "")[:120]}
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
    res["vram_after_smoke"]=vram(); res["ram_after_smoke"]=ram()
json.dump(res,open(OUT,"w"),indent=1,ensure_ascii=False)
print(json.dumps({k:res.get(k) for k in ["ctx","healthy","load_s","vram_loaded","smoke_nothink","speed_short","ttft_s"]},indent=1,ensure_ascii=False))
