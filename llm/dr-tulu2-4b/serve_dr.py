#!/usr/bin/env python3
"""Serve DR-Tulu2-4B on the Colab VM (GGUF conversion route).

Route (b): safetensors BF16 (9.10 GB) -> llama.cpp convert to Q4_K_M
-> stock llama-server b12669. Qwen3.5 arch is llama.cpp-supported;
whether b12669 converts/loads the qwen3_5 (VL) repo is settled live
here, not by reading repo claims. The vision tower may break the
converter: if so, strip vision weights into a text-only dir and
convert that (text deep test does not need vision).

Run via: colab.py exec_detach -s dr-tulu2-4b -f serve_dr.py
Writes /content/serve_status.json; keeps running while the server lives.
"""
import json, os, shutil, subprocess, sys, time, urllib.request, glob

REPO = "allenai/DR-Tulu2-4B"
MODELS = "/content/models"
SRC = "/content/models/dr-tulu2-4b-hf"
TEXT_ONLY = "/content/models/dr-tulu2-4b-text"
GGUF = "/content/models/dr-tulu2-4b-q4_k_m.gguf"
LLAMACPP_VER = "b12669"
LLAMACPP_DIST = "/content/llama.cpp"
LLAMACPP_BIN = "/content/llama.cpp/bin/llama-server"
LLAMACPP_CUDART = "/content/cudart"
PORT = 11434
CTX = 16384
STATUS = "/content/serve_status.json"
LOG = "/content/llama-server.log"

def write_status(stage, detail="", ok=True, extra=None):
    p = {"stage": stage, "detail": detail, "ok": ok, "ready": stage == "ready",
         "ts": time.time()}
    if extra:
        p.update(extra)
    with open(STATUS, "w") as f:
        json.dump(p, f)
    print(f"[{stage}] {detail}", flush=True)

def run(cmd, timeout=1800, **kw):
    print(f"$ {' '.join(map(str, cmd))}", flush=True)
    return subprocess.run(cmd, timeout=timeout, **kw)

def http_json(url, data=None, timeout=30):
    req = urllib.request.Request(url, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)

def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                              "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=30).stdout
        return int(out.strip().split()[0])
    except Exception:
        return -1

def install_llamacpp():
    if os.path.exists(LLAMACPP_BIN):
        try:
            v = run([LLAMACPP_BIN, "--version"], capture_output=True,
                    text=True, timeout=15).stdout
            if LLAMACPP_VER in v:
                print(f"llama.cpp {LLAMACPP_VER} already present", flush=True)
                return
        except Exception:
            pass
    write_status("llamacpp", f"installing llama.cpp {LLAMACPP_VER} ...")
    url = (f"https://github.com/ggml-org/llama.cpp/releases/download/"
           f"{LLAMACPP_VER}/llama-{LLAMACPP_VER}-bin-ubuntu-cuda-12.8-x64.tar.gz")
    run(["curl", "-sSL", "--fail", "-o", "/tmp/llama.tar.gz", url], timeout=600)
    if os.path.isdir(LLAMACPP_DIST):
        shutil.rmtree(LLAMACPP_DIST)
    os.makedirs(LLAMACPP_DIST, exist_ok=True)
    run(["tar", "xzf", "/tmp/llama.tar.gz", "-C", LLAMACPP_DIST], timeout=300)
    os.remove("/tmp/llama.tar.gz")
    hits = glob.glob(f"{LLAMACPP_DIST}/**/llama-server", recursive=True)
    assert hits, "llama-server not found in llama.cpp tarball"
    os.makedirs(os.path.dirname(LLAMACPP_BIN), exist_ok=True)
    if os.path.islink(LLAMACPP_BIN) or os.path.exists(LLAMACPP_BIN):
        os.remove(LLAMACPP_BIN)
    os.symlink(hits[0], LLAMACPP_BIN)
    if not glob.glob(f"{LLAMACPP_CUDART}/libcudart.so*"):
        url = (f"https://github.com/ggml-org/llama.cpp/releases/download/"
               f"{LLAMACPP_VER}/cudart-llama-{LLAMACPP_VER}-bin-ubuntu-cuda-12.8-x64.tar.gz")
        run(["curl", "-sSL", "--fail", "-o", "/tmp/cudart.tar.gz", url], timeout=600)
        os.makedirs(LLAMACPP_CUDART, exist_ok=True)
        run(["tar", "xzf", "/tmp/cudart.tar.gz", "-C", LLAMACPP_CUDART], timeout=300)
        os.remove("/tmp/cudart.tar.gz")
        for p in glob.glob(f"{LLAMACPP_CUDART}/**/lib*.so*", recursive=True):
            tgt = os.path.join(LLAMACPP_CUDART, os.path.basename(p))
            if not os.path.exists(tgt):
                os.symlink(p, tgt)
    assert glob.glob(f"{LLAMACPP_CUDART}/libcudart.so*"), "no libcudart"
    print("llama.cpp ready", flush=True)

def find_converter():
    """b12669's convert_hf_to_gguf.py is a thin entry point importing
    the `conversion` package — the lone-script download does NOT work.
    Clone the source tree at the pinned tag instead. Also note the
    converter no longer accepts K-quants: convert to F16, then
    llama-quantize to Q4_K_M (two-step flow)."""
    src = "/tmp/llama.cpp-src"
    if not os.path.exists(os.path.join(src, "convert_hf_to_gguf.py")):
        write_status("converter", "cloning llama.cpp source at b12669 ...")
        r = run(["git", "clone", "--depth", "1", "--branch", LLAMACPP_VER,
                 "https://github.com/ggml-org/llama.cpp", src], timeout=900)
        if r.returncode != 0:
            write_status("fatal", "llama.cpp source clone failed", ok=False)
            sys.exit(1)
        run([sys.executable, "-m", "pip", "install", "-q", "gguf",
             "sentencepiece", "transformers"], timeout=900)
    return os.path.join(src, "convert_hf_to_gguf.py")

def strip_vision(src_dir, dst_dir):
    """Copy repo to dst_dir dropping vision-tower weights (text-only)."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch
    os.makedirs(dst_dir, exist_ok=True)
    for f in os.listdir(src_dir):
        if f.endswith((".json", ".jinja", ".txt", ".md")):
            shutil.copy(os.path.join(src_dir, f), os.path.join(dst_dir, f))
    # Patch config: drop vision_config so the converter sees a text model.
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    cfg.pop("vision_config", None)
    cfg.pop("image_token_id", None)
    cfg["architectures"] = ["Qwen3_5ForCausalLM"]
    cfg["model_type"] = "qwen3_5"
    json.dump(cfg, open(os.path.join(dst_dir, "config.json"), "w"), indent=2)
    kept, dropped = {}, 0
    for f in sorted(os.listdir(src_dir)):
        if not f.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(src_dir, f), framework="pt") as h:
            for k in h.keys():
                if k.startswith(("visual.", "vision_tower.", "model.visual.",
                                 "model.vision_tower.")):
                    dropped += 1
                    continue
                kept[k] = h.get_tensor(k)
    save_file(kept, os.path.join(dst_dir, "model.safetensors"),
              metadata={"format": "pt"})
    print(f"stripped vision: dropped {dropped} tensors, kept {len(kept)}",
          flush=True)

def main():
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    install_llamacpp()
    converter = find_converter()
    print(f"converter: {converter}", flush=True)

    if not os.path.exists(os.path.join(SRC, "config.json")):
        write_status("download", f"downloading {REPO} safetensors (9.1 GB) ...")
        code = ("from huggingface_hub import snapshot_download; "
                f"snapshot_download({REPO!r}, local_dir={SRC!r}, "
                "resume_download=True)")
        r = run([sys.executable, "-c", code], timeout=3600)
        if r.returncode != 0:
            write_status("fatal", "HF download failed", ok=False)
            sys.exit(1)
    cfg = json.load(open(os.path.join(SRC, "config.json")))
    gen = {}
    gp = os.path.join(SRC, "generation_config.json")
    if os.path.exists(gp):
        gen = json.load(open(gp))
    chat_tmpl = ""
    tp = os.path.join(SRC, "chat_template.jinja")
    if os.path.exists(tp):
        chat_tmpl = open(tp).read()
    write_status("download", "safetensors ready; "
                 f"arch={cfg.get('architectures')} model_type={cfg.get('model_type')} "
                 f"gen={gen} chat_template_chars={len(chat_tmpl)}",
                 extra={"config": cfg, "generation_config": gen,
                        "chat_template": chat_tmpl[:4000]})

    F16 = "/content/models/dr-tulu2-4b-f16.gguf"
    if not os.path.exists(GGUF):
        if not os.path.exists(F16):
            write_status("convert", "converting to F16 ...")
            r = run([sys.executable, converter, SRC, "--outfile", F16,
                     "--outtype", "f16"], timeout=3600)
            if r.returncode != 0 or not os.path.exists(F16):
                write_status("convert_retry", "full-repo convert failed; "
                             "stripping vision tower and retrying text-only ...")
                strip_vision(SRC, TEXT_ONLY)
                r = run([sys.executable, converter, TEXT_ONLY, "--outfile", F16,
                         "--outtype", "f16"], timeout=3600)
                if r.returncode != 0 or not os.path.exists(F16):
                    write_status("fatal", "GGUF conversion failed (both routes)",
                                 ok=False)
                    sys.exit(1)
                write_status("convert", "text-only F16 ready (vision stripped)",
                             extra={"vision_stripped": True})
        write_status("quantize", "llama-quantize F16 -> Q4_K_M ...")
        import glob as _glob
        _hits = _glob.glob("/content/llama.cpp/**/llama-quantize", recursive=True)
        qbin = _hits[0] if _hits else "/content/llama.cpp/bin/llama-quantize"
        r = run([qbin, F16, GGUF, "Q4_K_M"], timeout=3600)
        if r.returncode != 0 or not os.path.exists(GGUF):
            write_status("fatal", "llama-quantize failed", ok=False)
            sys.exit(1)
    write_status("convert", f"GGUF ready: {os.path.getsize(GGUF)/1e9:.2f} GB")

    env = dict(os.environ, LD_LIBRARY_PATH="/content/cudart:" +
               os.environ.get("LD_LIBRARY_PATH", ""))
    logf = open(LOG, "a")
    cmd = ["/content/llama.cpp/bin/llama-server", "-m", GGUF,
           "--jinja", "-ngl", "99", "-fa", "on", "-c", str(CTX),
           "--host", "127.0.0.1", "--port", str(PORT)]
    write_status("server_start", "launching llama-server (stock b12669) ...")
    srv = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
    deadline = time.time() + 600
    healthy = False
    while time.time() < deadline:
        if srv.poll() is not None:
            tail = open(LOG).read()[-3000:] if os.path.exists(LOG) else ""
            write_status("fatal", f"llama-server exited rc={srv.returncode} during load.\nTAIL:\n{tail}", ok=False)
            sys.exit(1)
        try:
            http_json(f"http://127.0.0.1:{PORT}/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(5)
    if not healthy:
        write_status("fatal", "llama-server not healthy after 600s", ok=False)
        srv.kill()
        sys.exit(1)
    try:
        d = http_json(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                      data=json.dumps({"model": "dr-tulu2-4b-q4",
                                       "messages": [{"role": "user", "content": "What is 2+2? Answer with just the number."}],
                                       "temperature": 0.0, "max_tokens": 512}).encode(),
                      timeout=300)
        msg = d["choices"][0]["message"]
        smoke = (msg.get("content") or "")[:300]
    except Exception as e:
        smoke = f"[SMOKE ERROR {e}]"
    vr = vram()
    write_status("ready", f"serving on :{PORT} ctx={CTX} VRAM={vr} MiB smoke={smoke!r}",
                 extra={"server_pid": srv.pid, "vram_mib": vr, "smoke": smoke,
                        "gguf_gb": os.path.getsize(GGUF)/1e9})
    while True:
        time.sleep(30)
        if srv.poll() is not None:
            write_status("fatal", f"llama-server died rc={srv.returncode}", ok=False)
            sys.exit(1)

if __name__ == "__main__":
    main()
