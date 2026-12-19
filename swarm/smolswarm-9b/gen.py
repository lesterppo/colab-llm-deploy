#!/usr/bin/env python3
"""SmolSwarm-9B GGUF Q8_0 swarm worker (manual VM-side, not wired).

GREEN on free Colab T4 2026-12-19: llama.cpp b12847 prebuilt CUDA,
-ngl 99 -c 65536 -np 4, q8_0 KV, vendor sampling T1.0/top-p1.0/top-k40,
VRAM 9,819 MiB. Downloads the GGUF, serves 127.0.0.1:18080, then runs
the board protocol from board_harness.py on problems in
/content/smolswarm_config.json:
{"problems": [{"name": "...", "problem": "...", "answer": 18}],
 "mode": "swarm"|"solo", "out": "/content/smolswarm_out.json"}
"answer" optional (scoring only). Expect verbosity truncation to dominate
failures (55/144 calls capped at 1024/384 in the deep test) - budgets in
board_harness.py are the proven ones; raising them costs wall time.
LD_LIBRARY_PATH must include cudart dir + /usr/lib64-nvidia (pitfall 22).
Wrapper assembled from the proven VM driver, not re-run as wrapper.
"""
import glob, json, os, subprocess, sys, tarfile, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from board_harness import run_board, run_solo, SYS, extract

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "huggingface_hub"], check=True)
from huggingface_hub import hf_hub_download
REV = "610fb7db8056e97f54ee9ade9e97d038504cda4b"
path = hf_hub_download("HuggingFaceSwarms/SmolSwarm-9B-GGUF",
                       "SmolSwarm-9B-Q8_0.gguf", revision=REV,
                       local_dir="/content/model")
if not glob.glob("/content/llama-bin/**/llama-server", recursive=True):
    os.makedirs("/content/llama-bin", exist_ok=True)
    for asset in ["cudart-llama-b12847-bin-ubuntu-cuda-12.8-x64.tar.gz",
                  "llama-b12847-bin-ubuntu-cuda-12.8-x64.tar.gz"]:
        dest = "/content/llama-bin/" + asset
        urllib.request.urlretrieve(
            "https://github.com/ggml-org/llama.cpp/releases/download/"
            "b12847/" + asset, dest)
        with tarfile.open(dest) as tf:
            tf.extractall("/content/llama-bin")
SERVER = glob.glob("/content/llama-bin/**/llama-server", recursive=True)[0]
LIBDIR = os.path.dirname(SERVER)
for f in glob.glob("/content/llama-bin/cudart-*/libc*.so*"):
    dst = os.path.join(LIBDIR, os.path.basename(f))
    if not os.path.exists(dst):
        os.symlink(os.path.abspath(f), dst)
env = {**os.environ, "LD_LIBRARY_PATH": LIBDIR + ":/content/llama-bin:/usr/lib64-nvidia"}
srv = subprocess.Popen(
    [SERVER, "-m", path, "--jinja", "--reasoning", "off", "-ngl", "99",
     "-c", "65536", "-np", "4", "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
     "--host", "127.0.0.1", "--port", "18080",
     "--temp", "1.0", "--top-p", "1.0", "--top-k", "40", "--min-p", "0.0"],
    stdout=open("/content/server.log", "w"), stderr=subprocess.STDOUT, env=env)
for _ in range(150):
    try:
        urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=3); break
    except Exception:
        if srv.poll() is not None:
            raise SystemExit("llama-server died; see /content/server.log")
        time.sleep(2)
vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                       "--format=csv,noheader,nounits"],
                      capture_output=True, text=True).stdout.strip()
print("server healthy, VRAM MiB", vram, flush=True)
if int(vram or 0) < 1000:
    raise SystemExit("VRAM <1GB: silent CPU fallback (pitfall 22)")

cfg = json.load(open("/content/smolswarm_config.json"))
results = []
for i, p in enumerate(cfg["problems"]):
    if cfg.get("mode", "swarm") == "solo":
        rec = {"name": p.get("name"), "solo": run_solo(p["problem"], i)}
        rec["final"] = rec["solo"]["extracted"]
    else:
        rec = {"name": p.get("name"), **run_board(p["problem"], i)}
    if "answer" in p:
        rec["answer"] = p["answer"]
        rec["correct"] = rec["final"] == p["answer"]
    results.append(rec)
    print(i, rec["name"], "final", rec["final"], flush=True)
json.dump({"revision": REV, "vram_mib": int(vram), "results": results},
          open(cfg.get("out", "/content/smolswarm_out.json"), "w"),
          ensure_ascii=False, indent=1)
srv.terminate()
print("done", len(results), "problems")
