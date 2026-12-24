"""Restart vLLM+pipeline with extra flags from argv (JSON list) for A/B tests."""
import json, os, subprocess, sys, time, urllib.request
extra = json.loads(sys.argv[1]) if len(sys.argv) > 1 else []
subprocess.run("pkill -f 'vllm.entrypoints'; pkill -f 'oxr serve'; sleep 8; true", shell=True)
cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server",
       "--model", "/content/models/OXR-1.0", "--trust-remote-code",
       "--served-model-name", "oxr",
       "--chat-template", "/content/models/OXR-1.0/chat_template.jinja",
       "--dtype", "half", "--max-model-len", os.environ.get("OXR_MODEL_LEN", "8192"),
       "--max-num-seqs", os.environ.get("OXR_MAX_SEQS", "16"),
       "--gpu-memory-utilization", os.environ.get("OXR_GPU_UTIL", "0.82"),
       "--attention-config", '{"backend":"TRITON_ATTN"}',
       "--host", "127.0.0.1", "--port", "18080"] + extra
print("CMD", " ".join(cmd), flush=True)
with open("/content/vllm.log", "w") as lf:
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                            env=dict(os.environ, VLLM_PLUGINS="oxr"), start_new_session=True)
t0 = time.time()
while time.time() - t0 < 900:
    if proc.poll() is not None:
        print("VLLM_EXITED", proc.returncode); print(open("/content/vllm.log").read()[-3000:]); sys.exit(1)
    try:
        with urllib.request.urlopen("http://127.0.0.1:18080/v1/models", timeout=5) as r:
            if r.status == 200: break
    except Exception:
        pass
    time.sleep(10)
print("vllm_ready", round(time.time() - t0, 1), flush=True)
with open("/content/pipeline.log", "w") as lf:
    subprocess.Popen(["oxr", "serve", "--config", "/content/config.yaml",
                      "--host", "127.0.0.1", "--port", "8000", "--workers", "1"],
                     stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, cwd="/content")
t0 = time.time()
while time.time() - t0 < 300:
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/docs", timeout=5) as r:
            if r.status == 200: break
    except Exception:
        pass
    time.sleep(5)
print("pipeline_ready", round(time.time() - t0, 1), flush=True)
print(subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader",
                     shell=True, capture_output=True, text=True).stdout)
