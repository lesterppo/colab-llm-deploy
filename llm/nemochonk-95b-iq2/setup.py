"""VM-side setup: chonk.cpp v1.2.0 prebuilt (sm_75) + Mistral 5 Nano 95B IQ2_XXS GGUF.
Run on a free Colab T4 VM: python3 /content/setup.py
Verified GREEN 2026-12-20 (see README.md).

Exploitation playbook applied (measured on free Colab 2026-12-20):
- Weights download via 4 parallel HTTP Range streams (HF: 146 MB/s single ->
  251 MB/s 4-stream). No fsync in the download path (disk write+fsync is
  96-124 MB/s and would serialize the pipeline); page cache absorbs it.
- chonk tarball download/extract/verify runs concurrently with the weights
  download; weights SHA256 verify overlaps any remaining binary prep.
  Setup exits only after the weights hash matches — serve.py must not start
  before this script succeeds.
- Per-phase timing prints so the multiplier is visible in the log.
Stdlib only."""
import hashlib, json, os, shutil, tarfile, threading, time, urllib.request

WEIGHTS_SIZE = 28211233216
WEIGHTS_SHA256 = "cfb621ba428fe2c7cb8ebe378ad8c11832eaeb579208e3a286180de16060bc2f"
WEIGHTS_NAME = "NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf"
WEIGHTS_URL = ("https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GGUF"
               f"/resolve/main/{WEIGHTS_NAME}")
STREAMS = 4
CHUNK = 16 << 20


def _req(url, headers=None):
    h = {"User-Agent": "Mozilla/5.0"}
    if headers:
        h.update(headers)
    return urllib.request.Request(url, headers=h)


def dl(url, dst):
    with urllib.request.urlopen(_req(url), timeout=180) as r, open(dst, "wb") as f:
        shutil.copyfileobj(r, f, CHUNK)


def _range_worker(url, part, start, end, results, idx):
    """Download bytes [start, end] into preallocated `part` at offset.
    Retries resume from the bytes already written in this range."""
    fd = os.open(part, os.O_WRONLY)
    written = 0
    total = end - start + 1
    try:
        for attempt in range(6):
            if written >= total:
                break
            try:
                req = _req(url, {"Range": f"bytes={start + written}-{end}"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    if r.status != 206:
                        raise IOError(f"range request got HTTP {r.status}")
                    while written < total:
                        b = r.read(min(CHUNK, total - written))
                        if not b:
                            break
                        os.pwrite(fd, b, start + written)
                        written += len(b)
            except Exception as e:
                if attempt == 5:
                    results[idx] = e
                    return
                time.sleep(2 * (attempt + 1))
        if written != total:
            results[idx] = IOError(f"range {idx}: {written}/{total} bytes")
        else:
            results[idx] = written
    finally:
        os.close(fd)


def parallel_dl(url, dst, size, streams=STREAMS):
    """4-stream Range download into dst via a .part file (preallocated,
    disjoint offsets, no fsync in path). Falls back to single-stream if the
    server does not honour Range. Returns seconds taken."""
    t0 = time.time()
    part = dst + ".part"
    # Probe Range support with a 1-byte request.
    try:
        with urllib.request.urlopen(_req(url, {"Range": "bytes=0-0"}),
                                    timeout=60) as r:
            ranged = (r.status == 206)
            r.read()
    except Exception:
        ranged = False
    if not ranged:
        print("Range unsupported, single-stream fallback", flush=True)
        dl(url, part)
        assert os.path.getsize(part) == size, os.path.getsize(part)
        os.replace(part, dst)
        return time.time() - t0
    with open(part, "wb") as f:
        f.truncate(size)  # preallocate; .part suffix marks it incomplete
    bounds = [(i * size // streams, (i + 1) * size // streams - 1)
              for i in range(streams)]
    results = [None] * streams
    threads = [threading.Thread(target=_range_worker,
                                 args=(url, part, s, e, results, i))
               for i, (s, e) in enumerate(bounds)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for r in results:
        if not isinstance(r, int):
            raise IOError(f"parallel download failed: {r!r}")
    assert sum(results) == size, (results, size)
    assert os.path.getsize(part) == size
    os.replace(part, dst)
    return time.time() - t0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def prep_chonk():
    """Download + verify + extract the chonk.cpp prebuilt. Runs in a thread
    concurrently with the weights download."""
    t0 = time.time()
    os.makedirs("/content/chonk", exist_ok=True)
    api = json.load(urllib.request.urlopen(
        "https://api.github.com/repos/V3sr/chonk.cpp/releases/tags/v1.2.0",
        timeout=60))
    assets = {a["name"]: a["browser_download_url"] for a in api["assets"]}
    sums = [n for n in assets if "SHA256" in n.upper()][0]
    tar = [n for n in assets if n.endswith(".tar.gz") and "linux" in n.lower()
           and "cuda" in n.lower()][0]
    dl(assets[sums], "/content/chonk/SHA256SUMS.txt")
    dl(assets[tar], f"/content/chonk/{tar}")
    h = sha256_file(f"/content/chonk/{tar}")
    assert h in open("/content/chonk/SHA256SUMS.txt").read(), "tarball SHA mismatch"
    with tarfile.open(f"/content/chonk/{tar}") as tf:
        tf.extractall("/content/chonk/bin")
    print(f"chonk binary OK {tar} ({time.time() - t0:.1f}s, overlapped)", flush=True)


def main():
    t_start = time.time()
    dst = f"/content/{WEIGHTS_NAME}"
    have_weights = os.path.exists(dst) and os.path.getsize(dst) == WEIGHTS_SIZE

    chonk_thread = threading.Thread(target=prep_chonk)
    chonk_thread.start()

    if have_weights:
        print("weights already present, skipping download", flush=True)
    else:
        secs = parallel_dl(WEIGHTS_URL, dst, WEIGHTS_SIZE)
        print(f"weights dl {secs:.1f}s "
              f"({WEIGHTS_SIZE / secs / 1e6:.0f} MB/s, {STREAMS} streams)",
              flush=True)
    assert os.path.getsize(dst) == WEIGHTS_SIZE, os.path.getsize(dst)

    # SHA256 verify (~70s at 401 MB/s, no SHA-NI on Colab Xeon) overlaps
    # whatever binary prep is still running. Hard gate: no serve before match.
    t0 = time.time()
    digest = sha256_file(dst)
    print(f"weights sha256 verify {time.time() - t0:.1f}s", flush=True)
    assert digest == WEIGHTS_SHA256, digest
    print("weights SHA256 OK", flush=True)

    chonk_thread.join()
    print(f"setup total {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
