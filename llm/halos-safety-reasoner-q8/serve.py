"""Launch llama-server for Halos-Safety-Reasoner Q8_0 + mmproj-f16.
Proven 2026-12-28 free T4: ctx49152 VRAM 10,507 MiB, load 135s,
decode 13.4-16.8 tok/s, prefill 450-682 tok/s on rollout prompts.
First-ever prompt ~69s warm-up - this script sends one.
Server keeps running after exit (start_new_session). Port 18080."""
import json, os, subprocess, sys, time, urllib.request
CTX = int(sys.argv[1]) if len(sys.argv) > 1 else 49152
def sh(c):
    try: return subprocess.check_output(c, shell=True, text=True).strip()
    except Exception as e: return f"ERR {e}"
def vram(): return sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")
subprocess.run("pkill -9 -f llama-server; sleep 3", shell=True)
for _ in range(30):
    if int(vram().split(",")[0].split()[0]) < 500: break
    time.sleep(2)
env = dict(os.environ, LD_LIBRARY_PATH="/content/llama:/content/cudart:/usr/lib64-nvidia")
cmd = ["/content/llama/llama-server", "-m", "/content/model_q8.gguf",
       "--mmproj", "/content/mmproj.gguf", "-a", "halos", "--jinja",
       "-ngl", "99", "-fa", "on", "-c", str(CTX), "-ctk", "q8_0", "-ctv", "q8_0",
       "-np", "1", "-b", "2048", "-ub", "512", "--reasoning", "off",
       "--cache-ram", "1024", "--host", "127.0.0.1", "--port", "18080"]
log = open("/content/server.log", "wb"); t0 = time.time()
proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
healthy = False
while time.time() - t0 < 600:
    if proc.poll() is not None: break
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=5) as r:
            if r.status == 200: healthy = True; break
    except Exception: pass
    time.sleep(3)
res = {"ctx": CTX, "healthy": healthy, "load_s": round(time.time() - t0, 1), "vram": vram()}
if healthy:
    body = {"model": "halos", "messages": [{"role": "user", "content": "What is 17*24? Just the number."}],
            "temperature": 0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r: d = json.load(r)
    res["warmup"] = {"content": d["choices"][0]["message"].get("content"),
                     "wall_s": round(time.time() - t, 1)}
    res["vram_after_warmup"] = vram()
json.dump(res, open("/content/serve.json", "w"), indent=1)
print(json.dumps(res, indent=1))
assert healthy and int(res["vram"].split(",")[0].split()[0]) > 5000, "serve failed or CPU fallback"
