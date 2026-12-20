"""Serve Muse Glimmer 1.5 30B IQ3_M via llama-server (VM-side).

Proven 2026-12-20: -ngl 99 -c 8192 text-only, port 18080 (8080 often
occupied), peak VRAM 12,851 MiB, decode 6.42 tok/s (lean cuBLAS
route). Hard-fails if VRAM <1 GB after health (silent CPU trap,
pitfall 16). Clients: reasoning tokens eat max_tokens — budget
>=512 or content comes back empty (pitfall 31).
"""
import json, os, subprocess, time, urllib.request

env = dict(os.environ, LD_LIBRARY_PATH="/usr/lib64-nvidia")
log = open("/content/glimmer_server.log", "ab")
p = subprocess.Popen(
    ["/content/llama.cpp/build/bin/llama-server", "-m", "/content/model.gguf",
     "-a", "muse-glimmer-1.5-30b-iq3", "-ngl", "99", "-c", "8192",
     "--parallel", "1", "--host", "127.0.0.1", "--port", "18080"],
    stdout=log, stderr=subprocess.STDOUT, env=env)
open("/content/glimmer_server.pid", "w").write(str(p.pid))
t0 = time.time()
while time.time() - t0 < 900:
    try:
        urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=5)
        break
    except Exception:
        if p.poll() is not None:
            raise SystemExit("llama-server exited; see /content/glimmer_server.log")
        time.sleep(3)
else:
    raise SystemExit("health timeout")
vram = int(subprocess.check_output(
    "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
    shell=True, text=True).split()[0])
assert vram > 1024, f"VRAM {vram} MiB — silent CPU fallback"
json.dump({"phase": "serving", "pid": p.pid, "vram_mib": vram,
           "load_s": round(time.time() - t0, 1)},
          open("/content/glimmer_serve_status.json", "w"), indent=1)
print(f"serving OpenAI-compatible on 127.0.0.1:18080 vram={vram} MiB")
