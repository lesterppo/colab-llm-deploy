#!/usr/bin/env python3
"""tstt local-CPU ASR: one-step setup + transcribe (no GPU, no network after setup).

  python3 gen.py setup [--model tiny|accurate|cohere]   # pinned v0.5.0, sha256-verified
  python3 gen.py run --model accurate file.wav [...]    # 16 kHz WAV in, text out
  python3 gen.py run --model cohere --lang en file.wav

Proven 2026-12-28 on Muse VM (AMD EPYC, AVX-512+VNNI, quota-bound):
Accurate WER 2.40/3.80% (LibriSpeech 50+50 utts) RTF 0.0146 -t1, dirty RAM ~15 MiB.
Cohere Nano WER 1.97/2.79% RTF 0.055. Tiny WER 4.04/5.36% RTF 0.009.
Pitfalls: Cohere path hallucinates on silence (VAD-gate first); release Accurate
ships without row sums (setup adds them: load 45ms -> 1.8ms); -t>1 can be slower
under CPU quota (measure); Cantonese NOT supported (14 langs, zh included).
Engine MIT (spelabs-ai/tstt); NVIDIA models CC-BY-4.0; Cohere Apache-2.0.
"""
import argparse, hashlib, os, subprocess, sys, urllib.request

PIN = "25a4f6602c93e3d04a7bf45077aecb45f444cc42"
MODELS = {
    "tiny": ("tiny.q8.tstt", "780722eb868f312ee1725bcd627de8b97627b54db12c932839c42935a83ad3fb"),
    "accurate": ("accurate.q8.tstt", "2a817b96d9c9e134d413fbab0d6815bc95dd320a9bafb75f8d03434f04bfbc70"),
    "cohere": ("cohere_nano.q8.tstt", "f0a4de440b240bf4703122749826814f3f21194d1568dac0f14887fcc48762fe"),
}
ROOT = os.path.join(os.path.expanduser("~"), ".tstt-recipe")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def setup(model):
    os.makedirs(ROOT, exist_ok=True)
    repo = os.path.join(ROOT, "tstt")
    if not os.path.exists(os.path.join(repo, "build/tstt")):
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/spelabs-ai/tstt.git", repo], check=True)
        head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        assert head == PIN, f"pin mismatch: {head} != {PIN} (re-verify before use)"
        subprocess.run(["make", "-j4"], cwd=repo, check=True)
    name, digest = MODELS[model]
    dst = os.path.join(ROOT, name)
    if not (os.path.exists(dst) and sha256(dst) == digest):
        urllib.request.urlretrieve(
            f"https://github.com/spelabs-ai/tstt/releases/download/v0.5.0/{name}", dst)
        assert sha256(dst) == digest, "model sha256 mismatch"
    if model == "accurate":  # shipped file lacks row sums; add for ~25x faster load
        rs = os.path.join(ROOT, "accurate.q8rs.tstt")
        if not os.path.exists(rs):
            subprocess.run([sys.executable, os.path.join(repo, "tools/add_rowsums.py"), dst, rs], check=True)
        dst = rs
    print("ready:", os.path.join(repo, "build/tstt"), dst)
    return os.path.join(repo, "build/tstt"), dst

def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup"); s.add_argument("--model", default="accurate", choices=MODELS)
    r = sub.add_parser("run"); r.add_argument("--model", default="accurate", choices=MODELS)
    r.add_argument("--lang", default="en"); r.add_argument("-t", default="1")
    r.add_argument("wav", nargs="+")
    a = ap.parse_args()
    binary, model = setup(a.model)
    if a.cmd == "run":
        cmd = [binary, "-m", model, "-t", a.t]
        if a.model == "cohere": cmd += ["--lang", a.lang]
        subprocess.run(cmd + a.wav, check=True)

if __name__ == "__main__":
    main()
