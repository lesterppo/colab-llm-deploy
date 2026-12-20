"""Setup Muse Glimmer 1.5 30B IQ3_M GGUF on a Colab T4 VM (manual).

Builds llama.cpp lean CUDA arch75 (proven commit 7e9975545,
2026-12-20) and downloads ONLY the imatrix IQ3_M GGUF (11.93 GiB,
no vision projector, no drafter — text-only route). The lean flags
are load-bearing for build time on the 2-CPU VM; stock mmvq build
untested. Writes /content/glimmer_setup_status.json.
"""
import json, os, subprocess, time

STATUS = "/content/glimmer_setup_status.json"
GGUF_URL = ("https://huggingface.co/InterpreticAI/Muse-Glimmer-1.5-30B-imatrix-GGUF"
            "/resolve/main/Muse-Glimmer-1.5-30B-imatrix-IQ3_M.gguf")


def st(phase, **kw):
    d = {"phase": phase, "t": time.time(), **kw}
    json.dump(d, open(STATUS, "w"), indent=1)
    print(d, flush=True)


def run(cmd, log="/content/glimmer_build.log"):
    with open(log, "ab") as f:
        r = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"failed rc={r.returncode}: {cmd} (see {log})")


t0 = time.time()
if not os.path.exists("/content/model.gguf"):
    st("download_model")
    run(f"wget -q -c -O /content/model.gguf {GGUF_URL}", "/content/glimmer_dl.log")
sz = os.path.getsize("/content/model.gguf")
st("clone", model_bytes=sz)
if not os.path.exists("/content/llama.cpp/.git"):
    run("git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "
        "/content/llama.cpp && git -C /content/llama.cpp rev-parse HEAD "
        "> /content/llama_commit.txt")
st("build")
run("cmake -S /content/llama.cpp -B /content/llama.cpp/build "
    "-DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON "
    "-DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_CUDA_FORCE_CUBLAS=ON "
    "-DGGML_CUDA_FA=OFF -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_GRAPHS=OFF "
    "-DLLAMA_CURL=OFF && cmake --build /content/llama.cpp/build -j2 "
    "--target llama-server")
st("ready", model_bytes=sz, setup_s=round(time.time() - t0, 1))
