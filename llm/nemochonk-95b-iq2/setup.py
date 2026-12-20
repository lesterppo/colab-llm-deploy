"""VM-side setup: chonk.cpp v1.2.0 prebuilt (sm_75) + Mistral 5 Nano 95B IQ2_XXS GGUF.
Run on a free Colab T4 VM: python3 /content/setup.py
Verified GREEN 2026-12-20 (see README.md)."""
import hashlib, json, os, shutil, tarfile, time, urllib.request

def dl(url, dst):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, 16 << 20)

os.makedirs("/content/chonk", exist_ok=True)
api = json.load(urllib.request.urlopen(
    "https://api.github.com/repos/V3sr/chonk.cpp/releases/tags/v1.2.0", timeout=60))
assets = {a["name"]: a["browser_download_url"] for a in api["assets"]}
sums = [n for n in assets if "SHA256" in n.upper()][0]
tar = [n for n in assets if n.endswith(".tar.gz") and "linux" in n.lower()
       and "cuda" in n.lower()][0]
dl(assets[sums], "/content/chonk/SHA256SUMS.txt")
dl(assets[tar], f"/content/chonk/{tar}")
h = hashlib.sha256(open(f"/content/chonk/{tar}", "rb").read()).hexdigest()
assert h in open("/content/chonk/SHA256SUMS.txt").read(), "tarball SHA mismatch"
with tarfile.open(f"/content/chonk/{tar}") as tf:
    tf.extractall("/content/chonk/bin")
print("chonk binary OK", tar)

fname = "NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf"
dst = f"/content/{fname}"
if not (os.path.exists(dst) and os.path.getsize(dst) == 28211233216):
    t0 = time.time()
    dl(f"https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/main/{fname}", dst)
    print("weights dl s", round(time.time() - t0, 1))
assert os.path.getsize(dst) == 28211233216, os.path.getsize(dst)
hh = hashlib.sha256()
with open(dst, "rb") as f:
    while True:
        b = f.read(16 << 20)
        if not b: break
        hh.update(b)
assert hh.hexdigest() == "cfb621ba428fe2c7cb8ebe378ad8c11832eaeb579208e3a286180de16060bc2f"
print("weights SHA256 OK")
