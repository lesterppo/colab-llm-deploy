"""Setup Nemotron-Labs-Cascade-3-30B-A3B G3 GGUF on a Colab T4 VM.

Official BF16 weights are 63.2 GB and do not fit a T4; the proven
route is the community G3 expert-quant GGUF (IQ3_XXS/IQ3_S experts,
14.62 GB) served by llama.cpp b13598 prebuilt + cudart. Proven
2026-12-26 on free T4 (Tesla T4 15,360 MiB cc7.5, 12.7 GB RAM):
setup 225 s, ctx32768 fully on GPU, VRAM 14,305 MiB.
Writes /content/cascade3_setup_status.json.
"""
import json, os, subprocess, time

STATUS = "/content/cascade3_setup_status.json"
BUILD, CUDA = "b13598", "12.8"
GGUF_URL = ("https://huggingface.co/spacecatjp/Nemotron-Labs-Cascade-3-30B-A3B-GGUF"
            "/resolve/main/Nemotron-Labs-Cascade3-G3-Experts.gguf")
EXPECT_BYTES = 14620536032


def st(phase, **kw):
    d = {"phase": phase, "t": time.time(), **kw}
    json.dump(d, open(STATUS, "w"), indent=1)
    print(d, flush=True)


t0 = time.time()
st("download_llama", build=BUILD)
for tar, dest in [(f"llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz", "llama"),
                  (f"cudart-llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz", "cudart")]:
    subprocess.run(
        f"mkdir -p /content/{dest} && curl -sL --retry 3 "
        f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{tar} "
        f"-o /tmp/{tar} && (tar xzf /tmp/{tar} -C /content/{dest} "
        f"--strip-components=1 2>/dev/null || tar xzf /tmp/{tar} -C /content/{dest})",
        shell=True, check=True)
assert os.path.exists("/content/llama/llama-server"), "llama-server missing after extract"
st("download_model")
subprocess.run(f"curl -sL --retry 5 -C - {GGUF_URL} -o /content/model.gguf",
               shell=True, check=True)
sz = os.path.getsize("/content/model.gguf")
assert sz == EXPECT_BYTES, f"model size {sz} != {EXPECT_BYTES}"
st("ready", model_bytes=sz, setup_s=round(time.time() - t0, 1))
