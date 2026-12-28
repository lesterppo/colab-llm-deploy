"""Halos-Safety-Reasoner Q8_0 setup on Colab T4: llama.cpp b13598 +
bartowski GGUF Q8_0/mmproj-f16 + NVIDIA example bundle (prompts, schema,
cyclist-merge + 00680 scenes). Proven 2026-12-28 free T4.
Official FP32/BF16 weights (37.6/18.8GB) do not fit T4; Q8 is the route.
Q4_K_M degrades the borderline cyclist verdict to uncertain - do not use."""
import concurrent.futures, hashlib, json, os, subprocess, time, urllib.request
PH = "/content/phase.json"
def st(phase, **kw):
    d = {"phase": phase, "t": time.time(), **kw}
    json.dump(d, open(PH, "w"), indent=1); print(d, flush=True)
def sh(c): return subprocess.check_output(c, shell=True, text=True).strip()

def head_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"]), r.geturl()

def dl_range(args):
    url, path, start, end = args
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as r, open(path, "r+b") as f:
        f.seek(start)
        while True:
            chunk = r.read(1 << 20)
            if not chunk: break
            f.write(chunk)

def download(url, path, nstreams=8):
    size, final = head_size(url)
    if os.path.exists(path) and os.path.getsize(path) == size:
        return size, 0.0
    t0 = time.time()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f: f.truncate(size)
    bounds = [(size * i // nstreams, size * (i + 1) // nstreams - 1) for i in range(nstreams)]
    def job(b):
        for attempt in range(3):
            try: return dl_range((final, path, b[0], b[1]))
            except Exception:
                if attempt == 2: raise
                time.sleep(5)
    with concurrent.futures.ThreadPoolExecutor(max_workers=nstreams) as ex:
        list(ex.map(job, bounds))
    assert os.path.getsize(path) == size
    return size, round(time.time() - t0, 1)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 23), b""): h.update(chunk)
    return h.hexdigest()

t0 = time.time()
hw = {"gpu": sh("nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader"),
      "ram_gb": round(int(sh("grep MemTotal /proc/meminfo | awk '{print $2}'")) / 1048576, 1),
      "cpus": os.cpu_count()}
st("hw", **hw)
BUILD, CUDA = "b13598", "12.8"
for tar, dest in [(f"llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz", "llama"),
                  (f"cudart-llama-{BUILD}-bin-ubuntu-cuda-{CUDA}-x64.tar.gz", "cudart")]:
    if os.path.exists(f"/content/{dest}/llama-server") or os.path.exists(f"/content/{dest}/libcudart.so.12"):
        continue
    subprocess.run(f"mkdir -p /content/{dest} && curl -sL --retry 3 "
                   f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{tar} -o /content/{tar} "
                   f"&& (tar xzf /content/{tar} -C /content/{dest} --strip-components=1 2>/dev/null || tar xzf /content/{tar} -C /content/{dest})",
                   shell=True, check=True)
p = sh("find /content/llama -name llama-server -type f | head -1")
if p != "/content/llama/llama-server":
    subprocess.run(f"cp -a $(dirname {p})/. /content/llama/", shell=True, check=True)
GG = "https://huggingface.co/bartowski/Halos-Safety-Reasoner-GGUF/resolve/main/"
NV = "https://huggingface.co/nvidia/Halos-Safety-Reasoner/resolve/main/"
mm_sz, mm_s = download(GG + "mmproj-Halos-Safety-Reasoner-f16.gguf", "/content/mmproj.gguf", 4)
q8_sz, q8_s = download(GG + "Halos-Safety-Reasoner-Q8_0.gguf", "/content/model_q8.gguf", 8)
for f in ["example/prompts/system_prompt.txt", "example/prompts/prompt.txt",
          "example/prompts/response_schema.json", "example/expected_report.json"]:
    download(NV + f, "/content/" + f, 1)
for case, npairs in [("cyclist-merge", 12), ("00680", 19)]:
    download(NV + f"example/{case}/context.json", f"/content/example/{case}/context.json", 1)
    jobs = [(NV + f"example/{case}/F{i:02d}.jpg", f"/content/example/{case}/F{i:02d}.jpg") for i in range(npairs)] + \
           [(NV + f"example/{case}/G{i:02d}.png", f"/content/example/{case}/G{i:02d}.png") for i in range(npairs)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(lambda a: download(a[0], a[1], 1), jobs))
try:
    import jsonschema  # noqa
except Exception:
    subprocess.run(["python3", "-m", "pip", "install", "-q", "jsonschema"], timeout=300)
st("ready", q8_bytes=q8_sz, q8_s=q8_s, q8_sha256=sha256("/content/model_q8.gguf"),
   mmproj_bytes=mm_sz, mmproj_s=mm_s, setup_s=round(time.time() - t0, 1), hw=hw)
