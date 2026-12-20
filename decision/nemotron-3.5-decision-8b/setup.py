"""Setup Nemotron 3.5 Decision 8B GGUF on a Colab T4 VM (manual route).

Downloads llama.cpp b13335 official Ubuntu CUDA 12.8 prebuilt + cudart
and the community DMix Q6_K GGUF (7.0 GB). Proven 2026-12-20 on free
T4; source build was abandoned (2-CPU VM + session reclaim) — use the
prebuilt. Writes /content/nemotron_setup_status.json.
"""
import json, os, subprocess, time

STATUS = "/content/nemotron_setup_status.json"
BUILD, CUDA = "b13335", "12.8"
GGUF_URL = ("https://huggingface.co/Me-Daniel/Nemotron-3.5-Decision-8B-GGUF"
            "/resolve/main/Nemotron-3.5-Decision-8B-7.0G-DMix-Q6_K.gguf")
EXPECT_BYTES = 6970656192


def st(phase, **kw):
    d = {"phase": phase, "t": time.time(), **kw}
    json.dump(d, open(STATUS, "w"), indent=1)
    print(d, flush=True)


def run(cmd):
    subprocess.run(cmd, shell=True, check=True)


t0 = time.time()
st("download_llama", build=BUILD)
for tar, dest in [(f"llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz", "llama"),
                  (f"cudart-llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz", "cudart")]:
    run(f"mkdir -p /content/{dest} && curl -sL --retry 3 "
        f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{tar} "
        f"-o /tmp/{tar} && (tar xzf /tmp/{tar} -C /content/{dest} "
        f"--strip-components=1 2>/dev/null || tar xzf /tmp/{tar} -C /content/{dest})")
st("download_model")
run(f"curl -sL --retry 3 -C - {GGUF_URL} -o /content/model.gguf")
sz = os.path.getsize("/content/model.gguf")
assert sz == EXPECT_BYTES, f"model size {sz} != {EXPECT_BYTES}"
st("ready", model_bytes=sz, setup_s=round(time.time() - t0, 1))
