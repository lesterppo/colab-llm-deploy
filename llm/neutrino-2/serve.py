"""Serve Neutrino-2 on 127.0.0.1:18080 (OpenAI-compatible /v1).

Usage: python3 serve.py [32k|65k|131k] [extra fermion flags...]
Proven 2026-12-28 free T4: 32k BF16 KV VRAM ~12.5 GB 4 conversations;
65k auto-switches to 4-bit Fermion-KV (7 conversations); 131k 4-bit
KV VRAM ~12.6 GB 4 conversations, needle exact at 100,030 prompt
tokens. --kv compact @32k gives 8 conversations. Draft-head spec is
on by default and worth ~1.8x decode (59.7 vs 33.7 tok/s structured);
do not pass --no-spec. Restart pitfall: killing serve does not free
VRAM instantly — this wrapper waits until <1.5 GB used before
starting, else the new server dies with "Not enough free GPU memory".
First run downloads 4.80 GB weights + 136 MB draft to ~/.fermion
(SHA-256 checked by fermion). Writes /content/neutrino2_serve_status.json.
"""
import json, subprocess, sys, time, urllib.request

STATUS = "/content/neutrino2_serve_status.json"
ctx = sys.argv[1] if len(sys.argv) > 1 else "32k"
extra = sys.argv[2:]


def st(phase, **kw):
    d = {"phase": phase, "t": time.time(), **kw}
    json.dump(d, open(STATUS, "w"), indent=1)
    print(d, flush=True)


def vram_used():
    out = subprocess.run(
        "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
        shell=True, capture_output=True, text=True).stdout.strip()
    return int(out) if out.isdigit() else -1


subprocess.run("pkill -9 -f 'fermion serve'; true", shell=True)
t_wait = time.time()
while vram_used() >= 1500 and time.time() - t_wait < 180:
    time.sleep(3)
st("starting", ctx=ctx, extra=extra, vram_before=vram_used())
t0 = time.time()
log = open("/content/neutrino2_serve.log", "wb")
proc = subprocess.Popen(
    ["fermion", "serve", "neutrino-2", "--ctx", ctx, "--port", "18080"] + extra,
    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
while time.time() - t0 < 1500:
    if proc.poll() is not None:
        st("died", rc=proc.returncode,
           log=open("/content/neutrino2_serve.log", errors="ignore").read()[-3000:])
        sys.exit(1)
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/v1/models", timeout=5) as r:
            models = json.loads(r.read())
        st("ready", ctx=ctx, ready_s=round(time.time() - t0, 1),
           models=models, vram_mib=vram_used())
        break
    except Exception:
        time.sleep(4)
else:
    st("timeout", log=open("/content/neutrino2_serve.log", errors="ignore").read()[-3000:])
    sys.exit(1)
