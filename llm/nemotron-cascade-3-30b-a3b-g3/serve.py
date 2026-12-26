"""Serve Cascade-3 G3 via llama-server on 127.0.0.1:18080 (VM-side).

Proven flags 2026-12-26 free T4: ctx32768 fully on GPU (no CPU-MoE
needed), VRAM 14,305/15,360 MiB, decode ~53 tok/s short, prefill
~650 tok/s at 5-16k prompts, needle exact at 31,949 prompt tokens.
Hybrid Mamba/MoE/attn arch => KV is small; 32k fits despite the
14.62 GB file. Port 18080 (8080 is Colab's own app). LD_LIBRARY_PATH
must include cudart + /usr/lib64-nvidia or llama.cpp silently falls
back to CPU (pitfalls 16/22); hard-fails if VRAM <1 GB after health.
First request after load is slow (~80 s prompt warmup observed);
warm up before timing. Thinking is ON by default and lands in
reasoning_content; disable per request with
chat_template_kwargs={"enable_thinking": false} (pitfall 40).
"""
import json, os, subprocess, time, urllib.request

CTX = int(os.environ.get("CTX", "32768"))
env = dict(os.environ, LD_LIBRARY_PATH="/content/llama:/content/cudart:/usr/lib64-nvidia")
log = open("/content/cascade3_server.log", "ab")
p = subprocess.Popen(
    ["/content/llama/llama-server", "-m", "/content/model.gguf",
     "-a", "cascade3", "--jinja", "-ngl", "99", "--fit", "off",
     "-ot", "token_embd.weight=CUDA0", "-np", "1", "-fa", "on",
     "-b", "512", "-ub", "256", "-ctk", "q8_0", "-ctv", "q8_0",
     "-c", str(CTX), "--host", "127.0.0.1", "--port", "18080"],
    stdout=log, stderr=subprocess.STDOUT, env=env)
open("/content/cascade3_server.pid", "w").write(str(p.pid))
t0 = time.time()
while time.time() - t0 < 600:
    try:
        urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=5)
        break
    except Exception:
        if p.poll() is not None:
            raise SystemExit("llama-server exited; see /content/cascade3_server.log")
        time.sleep(3)
else:
    raise SystemExit("health timeout")
vram = int(subprocess.check_output(
    "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
    shell=True, text=True).split()[0])
assert vram > 1024, f"VRAM {vram} MiB — silent CPU fallback, check LD_LIBRARY_PATH"
json.dump({"phase": "serving", "pid": p.pid, "ctx": CTX, "vram_mib": vram,
           "load_s": round(time.time() - t0, 1)},
          open("/content/cascade3_serve_status.json", "w"), indent=1)
print(f"serving on 127.0.0.1:18080 ctx={CTX} vram={vram} MiB")
