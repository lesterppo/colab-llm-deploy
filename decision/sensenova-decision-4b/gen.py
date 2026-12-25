#!/usr/bin/env python3
"""SenseNova-Decision-4B GGUF decision worker (manual VM-side, not served).

GREEN on free Colab T4 2026-12-25 (cc 7.5): Q8_0 4.502 GB + F16 mmproj
0.672 GB, peak VRAM 5,867 MiB, load+first request 17.64 s. Apache-2.0.
Vendor Decision Index Vision 79.02 / Text 75.80 / RefCOCO 82.71 are
vendor-reported (BF16 original), NOT reproduced.

Reads /content/sensenova_decision_config.json:
{"quant": "Q8"|"Q4",                      # default Q8; Q4 = 2.763 GB,
                                           # accuracy identical on battery
 "requests": [payload, ...],               # vendor request format, e.g.
   # {"state": "...", "questions": {"q1": {"type": "noul",
   #   "instructions": "Paris is the capital of France."},
   #  "q2": {"type": "choice", "instructions": "...",
   #         "criteria": {"a": "...", "b": "..."}},
   #  "q3": {"type": "score", "instructions": "...",
   #         "criteria": ["Very low", ..., "Very high"]}}}
   # image/video payloads follow the vendor repo examples (request.json).
 "out": "/content/sensenova_decision_out.json"}
Writes [{rc, wall_s, peak_vram_mib, answers, usage}] + phase.json banking
under /content/sn/. Poll phase.json ONLY: raw clone/build logs stay in VM
files (sh_*.log) and are never printed (execution-risk flag lesson).

CRITICAL build tax (pitfall 39): no prebuilt vendor releases; building
sensenova-decision-infer for sm_75 took ~83 min on free-tier CPU
(3600 s cap hit at 169/322 objects, incremental resume +1,406 s).
This worker loops the build in <=3500 s attempts (objects bank on disk)
and caches the binary at /content/sn-cache/ for same-VM reruns. Budget
the build or ship a cached binary; do not start it late in a session.
Score head: predictions span ~0.11-3.87 on a 1-5 rubric, i.e. apparently
a 0-4 scale (raw MAE 1.112 vs 1-5 gold, ~0.31 vs gold-1) - recalibrate
before trusting absolute score values.
Wrapper adapted from the proven battery driver, not re-run as wrapper.
"""
import json, os, shutil, subprocess, threading, time
from pathlib import Path

ROOT = Path("/content/sn"); ROOT.mkdir(parents=True, exist_ok=True)
REPO = ROOT / "SenseNova-Decision"
CACHE = Path("/content/sn-cache/sensenova-decision-infer")
PIN = "6320962c3725325120cf174a84d2b77f2eb7ddbe"
cfg = json.load(open("/content/sensenova_decision_config.json"))
T0 = time.time(); phases = {}

def bank(name):
    phases[name] = round(time.time() - T0, 1)
    (ROOT / "phase.json").write_text(json.dumps(
        {"phases": phases, "elapsed_s": round(time.time() - T0, 1)}, indent=1))
    print(f"[bank] {name} elapsed={time.time()-T0:.0f}s", flush=True)

_n = [0]
def sh(cmd, timeout=1800):
    # Raw output (clone/build logs) -> VM files only; counts/rc to stdout.
    _n[0] += 1
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc = -9
        out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
    (ROOT / f"sh_{_n[0]:03d}.log").write_text(
        "$ " + " ".join(map(str, cmd)) + "\n" + out + "\n" + err)
    print(f"[sh {_n[0]}] rc={rc} out_bytes={len(out)} err_bytes={len(err)}",
          flush=True)
    return rc, out

def gpu_cc():
    rc, out = sh(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap",
                  "--format=csv,noheader"], 60)
    print(out.strip(), flush=True)
    return out.split(",")[2].strip().replace(".", "") if rc == 0 else "75"

def setup(quant):
    if not REPO.exists():
        sh(["git", "clone",
            "https://github.com/OpenSenseNova/SenseNova-Decision.git",
            str(REPO)], 600)
    sh(["git", "-C", str(REPO), "checkout", PIN], 120)
    bank("clone")
    from huggingface_hub import hf_hub_download
    want = [("sensenova/SenseNova-Decision-4B-GGUF-Q8",
             "mmproj-SenseNova-Decision-4B-F16.gguf")]
    want.append(("sensenova/SenseNova-Decision-4B-GGUF-Q8",
                 "SenseNova-Decision-4B-Q8_0.gguf") if quant == "Q8" else
                ("sensenova/SenseNova-Decision-4B-GGUF-Q4",
                 "SenseNova-Decision-4B-Q4_K_M.gguf"))
    paths = {}
    for repo, fn in want:
        paths[fn] = hf_hub_download(repo, fn, local_dir=str(ROOT / "weights"))
        bank("dl_" + fn[:12])
    if CACHE.exists():
        bank("binary_cache_hit")
        return str(CACHE), paths
    for tool in ("cmake", "ninja"):
        if not shutil.which(tool):
            sh(["pip", "install", "-q", "cmake", "ninja"], 600)
            break
    cc = gpu_cc()
    sh(["cmake", "-S", str(REPO), "-B", str(REPO / "build/cuda"),
        "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_CUDA_ARCHITECTURES={cc}"], 900)
    bank("cmake_configure")
    binary = None
    for attempt in range(4):  # ~83 min proven; objects bank between attempts
        rc, _ = sh(["cmake", "--build", str(REPO / "build/cuda"),
                    "--target", "sensenova-decision-infer", "-j", "2"], 3500)
        bins = list((REPO / "build").rglob("sensenova-decision-infer"))
        bank(f"build_attempt_{attempt + 1}_rc{rc}")
        if bins and rc == 0:
            binary = str(bins[0]); break
    if not binary:
        raise RuntimeError("sensenova-decision-infer build failed; "
                           "see /content/sn/sh_*.log on the VM")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(binary, CACHE)
    return binary, paths

def run_req(binary, model, mmproj, payload, timeout=600):
    stop = threading.Event(); peak = [0]
    def poll():
        while not stop.is_set():
            try:
                o = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10).stdout.strip()
                peak[0] = max(peak[0], int(float(o.splitlines()[0])))
            except Exception:
                pass
            time.sleep(0.5)
    th = threading.Thread(target=poll, daemon=True); th.start()
    t = time.time()
    try:
        p = subprocess.run([binary, model, mmproj],
                           input=json.dumps(payload), capture_output=True,
                           text=True, timeout=timeout, cwd=str(REPO))
        rc, out = p.returncode, p.stdout
    except subprocess.TimeoutExpired:
        rc, out = -9, ""
    dt = time.time() - t; stop.set(); th.join(2)
    parsed = None
    for cand in [out, out[out.find("{"):out.rfind("}") + 1] if "{" in out else ""]:
        try:
            parsed = json.loads(cand); break
        except Exception:
            pass
    return {"rc": rc, "wall_s": round(dt, 2), "peak_vram_mib": peak[0],
            "answers": (parsed or {}).get("answers"),
            "usage": (parsed or {}).get("usage")}

def main():
    quant = cfg.get("quant", "Q8")
    binary, paths = setup(quant)
    model = paths[[k for k in paths if "mmproj" not in k][0]]
    mmproj = paths["mmproj-SenseNova-Decision-4B-F16.gguf"]
    out = []
    for i, payload in enumerate(cfg["requests"]):
        rec = run_req(binary, model, mmproj, payload)
        out.append(rec); bank(f"request_{i}")
        print(f"[req {i}] rc={rec['rc']} {rec['wall_s']}s "
              f"vram={rec['peak_vram_mib']}MiB", flush=True)
    Path(cfg.get("out", "/content/sensenova_decision_out.json")).write_text(
        json.dumps(out, indent=1, ensure_ascii=False))
    bank("done")

if __name__ == "__main__":
    main()
