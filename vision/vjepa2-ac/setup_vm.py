import subprocess, json, os, time
S = {"stage": "start", "t0": time.time()}
def save():
    S["elapsed"] = round(time.time() - S["t0"], 1)
    json.dump(S, open("/content/setup_status.json", "w"), indent=1)
def sh(c, timeout=3600):
    print("+", c, flush=True)
    r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
    print((r.stdout + r.stderr)[-2000:], flush=True)
    return r.returncode
save()
S["stage"] = "clone"; save()
if not os.path.exists("/content/vjepa2/hubconf.py"):
    assert sh("cd /content && git clone --depth 1 https://github.com/facebookresearch/vjepa2.git vjepa2") == 0
S["repo_commit"] = subprocess.run("cd /content/vjepa2 && git rev-parse HEAD",
    shell=True, capture_output=True, text=True).stdout.strip()
S["notebooks_ls"] = subprocess.run("ls -la /content/vjepa2/notebooks/ /content/vjepa2/notebooks/utils/ 2>&1 | head -40",
    shell=True, capture_output=True, text=True).stdout
save()
S["stage"] = "download"; save()
t = time.time()
rc = sh("cd /content && wget -q -c https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt -O vjepa2-ac-vitg.pt")
S["ckpt_rc"] = rc; S["ckpt_secs"] = round(time.time() - t, 1)
if os.path.exists("/content/vjepa2-ac-vitg.pt"):
    S["ckpt_bytes"] = os.path.getsize("/content/vjepa2-ac-vitg.pt")
S["gpu"] = subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader",
    shell=True, capture_output=True, text=True).stdout.strip()
S["stage"] = "ready" if S.get("ckpt_bytes", 0) > 1_000_000_000 else "incomplete"
save()
print(json.dumps(S, indent=1))
