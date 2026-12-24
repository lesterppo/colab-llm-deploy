"""v3 driver: setup + install + serve OXR (patched pipeline) on Colab T4.
Config via env: OXR_EAGER=1, OXR_LAYOUT_DEVICE=cpu|cuda, OXR_GPU_UTIL, OXR_MAX_SEQS.
Defaults are the improved config: CUDA graphs, layout on GPU, util 0.82, seqs 16.
"""
import json, os, subprocess, sys, time, urllib.request
STATUS = "/content/serve_v3_status.json"
state = {"phase": "start", "t0": time.time(), "log": [],
         "config": {k: os.environ.get(k) for k in
                    ["OXR_EAGER", "OXR_LAYOUT_DEVICE", "OXR_GPU_UTIL", "OXR_MAX_SEQS"]}}
def save(phase=None, **kw):
    if phase: state["phase"] = phase
    state.update(kw); state["elapsed"] = round(time.time() - state["t0"], 1)
    open(STATUS, "w").write(json.dumps(state, indent=1)); print(state["phase"], state["elapsed"], flush=True)
def run(name, cmd, timeout=1800):
    save(name); t0 = time.time()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    state["log"].append({"step": name, "rc": p.returncode, "secs": round(time.time() - t0, 1),
                         "tail": (p.stdout + p.stderr)[-800:]})
    save(); return p.returncode

if not os.path.exists("/content/models/OXR-1.0/model.safetensors"):
    run("clone", "git clone -q https://github.com/SoMarkAI/OXR.git /content/OXR && cd /content/OXR && git checkout -q b2ee4ac12ed220bf7fefa74951babf0d3b05e766")
    run("hf_download", "hf download SoMarkAI/OXR-1.0 --revision 5dee44e7086f92eb48b21889cd2fb8c4b663b94e --local-dir /content/models/OXR-1.0 2>&1 | tail -2")
    run("pip_vllm", f"{sys.executable} -m pip install -q 'vllm==0.25.1' 'transformers==5.13.1' 2>&1 | tail -3")
    run("pip_plugin", f"{sys.executable} -m pip install -q /content/models/OXR-1.0/plugins/vllm 2>&1 | tail -3")
    run("pip_pipeline", f"{sys.executable} -m pip install -q /content/OXR 'uvicorn[standard]' python-multipart requests 2>&1 | tail -3")
save("installed")

# Apply local pipeline patches (dedupe/glyph/vertical/orientation) if shipped
# alongside this script under patches/; no-op when absent.
import shutil, site
_patch_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patches")
if os.path.isdir(_patch_dir):
    _sp = [p for p in site.getsitepackages() if os.path.isdir(os.path.join(p, "oxr"))]
    if _sp:
        _dest = {
            "contained_duplicate_dedupe.py": "oxr/pipeline/postprocess/",
            "glyph_repair.py": "oxr/pipeline/postprocess/",
            "vertical_columns.py": "oxr/pipeline/",
            "orchestrator.py": "oxr/pipeline/",
            "image.py": "oxr/utils/",
        }
        for _name, _rel in _dest.items():
            _src = os.path.join(_patch_dir, _name)
            if os.path.exists(_src):
                shutil.copy(_src, os.path.join(_sp[0], _rel, _name))
        subprocess.run(f"find {_sp[0]}/oxr -name __pycache__ -type d -exec rm -rf {{}} + 2>/dev/null; true", shell=True)
        save("patches_applied")

# layout service
layout_device = os.environ.get("OXR_LAYOUT_DEVICE", "cuda")
env = dict(os.environ, MODEL_PATH="/content/models/OXR-1.0/layout_analysis/last.pth",
           DFINE_DEVICE=layout_device)
with open("/content/layout.log", "w") as lf:
    subprocess.Popen([sys.executable, "-m", "uvicorn", "dfine_la.api:app",
                      "--app-dir", "/content/OXR/services/layout_analyze",
                      "--host", "127.0.0.1", "--port", "8081", "--workers", "1"],
                     stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
save("start_layout", layout_device=layout_device)

cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
       "--model", "/content/models/OXR-1.0", "--trust-remote-code",
       "--served-model-name", "oxr",
       "--chat-template", "/content/models/OXR-1.0/chat_template.jinja",
       "--dtype", "half", "--max-model-len", "8192",
       "--max-num-seqs", os.environ.get("OXR_MAX_SEQS", "16"),
       "--gpu-memory-utilization", os.environ.get("OXR_GPU_UTIL", "0.82"),
       "--attention-config", '{"backend":"TRITON_ATTN"}',
       "--host", "127.0.0.1", "--port", "18080"]
if os.environ.get("OXR_EAGER") == "1":
    cmd.append("--enforce-eager")
state["vllm_cmd"] = " ".join(cmd); save("start_vllm")
with open("/content/vllm.log", "w") as lf:
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                            env=dict(os.environ, VLLM_PLUGINS="oxr"), start_new_session=True)
t0 = time.time(); ok = False
while time.time() - t0 < 900:
    if proc.poll() is not None:
        save("vllm_exited", rc=proc.returncode, tail=open("/content/vllm.log").read()[-3000:]); sys.exit(1)
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/v1/models", timeout=5) as r:
            if r.status == 200: ok = True; break
    except Exception:
        pass
    time.sleep(10)
if not ok:
    save("vllm_timeout", tail=open("/content/vllm.log").read()[-3000:]); sys.exit(1)
save("vllm_ready", vllm_wait_s=round(time.time() - t0, 1))

# layout health
t0 = time.time(); lok = False
while time.time() - t0 < 300:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8081/health", timeout=5) as r:
            if r.status == 200: lok = True; break
    except Exception:
        pass
    time.sleep(5)
save("layout_ready" if lok else "layout_failed", layout_wait_s=round(time.time() - t0, 1),
     layout_tail=open("/content/layout.log").read()[-1000:])
if not lok: sys.exit(1)

subprocess.run("sed -e 's|http://127.0.0.1:8080/v1|http://127.0.0.1:18080/v1|' "
               "-e 's/max_tokens: 8192/max_tokens: 4096/' "
               "/content/OXR/config.example.yaml > /content/config.yaml", shell=True)
with open("/content/pipeline.log", "w") as lf:
    subprocess.Popen(["oxr", "serve", "--config", "/content/config.yaml",
                      "--host", "127.0.0.1", "--port", "8000", "--workers", "1"],
                     stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd="/content")
t0 = time.time(); ok = False
while time.time() - t0 < 300:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/docs", timeout=5) as r:
            if r.status == 200: ok = True; break
    except Exception:
        pass
    time.sleep(5)
save("ready" if ok else "pipeline_failed", ok_pipeline=ok)
