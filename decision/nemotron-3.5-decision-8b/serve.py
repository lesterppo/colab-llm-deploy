"""Serve Nemotron 3.5 Decision via llama-server /v1/systemone (VM-side).

Proven flags 2026-12-20: -ngl 99 -fa on (flash-attn ON works on sm_75
for this arch) -c/-b/-ub 8192 --parallel 1, port 18080 (8080 is often
occupied on Colab VMs). LD_LIBRARY_PATH must include cudart dir +
/usr/lib64-nvidia or llama.cpp silently falls back to CPU (pitfall 16);
this script hard-fails if VRAM <1 GB after health.
For 16k reads restart with CTX=16384 (peak 13,027 MiB measured).
"""
import json, os, subprocess, time, urllib.request

CTX = int(os.environ.get("CTX", "8192"))
env = dict(os.environ, LD_LIBRARY_PATH="/content/llama:/content/cudart:/usr/lib64-nvidia")
log = open("/content/nemotron_server.log", "ab")
p = subprocess.Popen(
    ["/content/llama/llama-server", "-m", "/content/model.gguf",
     "-a", "nemotron-decision", "-ngl", "99", "-fa", "on",
     "-c", str(CTX), "-b", str(CTX), "-ub", str(CTX),
     "--parallel", "1", "--host", "127.0.0.1", "--port", "18080"],
    stdout=log, stderr=subprocess.STDOUT, env=env)
open("/content/nemotron_server.pid", "w").write(str(p.pid))
t0 = time.time()
while time.time() - t0 < 600:
    try:
        urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=5)
        break
    except Exception:
        if p.poll() is not None:
            raise SystemExit("llama-server exited; see /content/nemotron_server.log")
        time.sleep(3)
else:
    raise SystemExit("health timeout")
vram = int(subprocess.check_output(
    "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
    shell=True, text=True).split()[0])
assert vram > 1024, f"VRAM {vram} MiB — silent CPU fallback, check LD_LIBRARY_PATH"
json.dump({"phase": "serving", "pid": p.pid, "ctx": CTX, "vram_mib": vram,
           "load_s": round(time.time() - t0, 1)},
          open("/content/nemotron_serve_status.json", "w"), indent=1)
print(f"serving on 127.0.0.1:18080 ctx={CTX} vram={vram} MiB")
