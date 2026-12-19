#!/usr/bin/env python3
"""BuzzASR/cantonese Cantonese ASR worker (manual VM-side, not wired).

GREEN on free Colab T4 2026-12-19: transformers 5.24.1 Whisper FP16,
peak VRAM 3.13 GiB, RTF 0.174. Reads /content/buzzasr_config.json:
{"wavs": ["/content/clip.wav", ...], "out": "/content/buzzasr_out.json"}
WAVs any rate/channels (mono-mixed + linearly resampled to 16 kHz here;
ffmpeg pre-convert for best quality). Writes [{wav, text, latency_s, rtf}].

CRITICAL: do NOT pass language=/task=/forced_decoder_ids. The Cantonese
prompt is baked into the model's generation config; stock generate(feats)
is the proven route. Output is Traditional Chinese, no punctuation.
Silence hallucinates a single char (3 s silence -> one char) - VAD-gate
upstream; code-mixed Cantonese/English is weak (CER 22.4% TTS).
Wrapper assembled from the proven battery driver, not re-run as wrapper.
"""
import json, os, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==5.24.1", "accelerate", "soundfile"], check=True)
import numpy as np, soundfile as sf, torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

cfg = json.load(open("/content/buzzasr_config.json"))
proc = WhisperProcessor.from_pretrained("BuzzASR/cantonese")
model = WhisperForConditionalGeneration.from_pretrained(
    "BuzzASR/cantonese", dtype=torch.float16).to("cuda").eval()

def load16k(path):
    a, sr = sf.read(path, dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    if sr != 16000:
        idx = np.linspace(0, len(a) - 1, int(len(a) * 16000 / sr))
        a = np.interp(idx, np.arange(len(a)), a).astype("float32")
    return a

out = []
for wav in cfg["wavs"]:
    audio = load16k(wav)
    feats = proc(audio, sampling_rate=16000,
                 return_tensors="pt").input_features.to("cuda", dtype=model.dtype)
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        ids = model.generate(feats)  # no language/task args - prompt is baked in
    torch.cuda.synchronize(); dt = time.time() - t
    text = proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
    out.append({"wav": wav, "text": text, "latency_s": round(dt, 2),
                "dur_s": round(len(audio) / 16000, 2),
                "rtf": round(dt / max(len(audio) / 16000, 0.01), 3)})
    print(wav, "->", text, flush=True)
res = {"results": out,
       "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
json.dump(res, open(cfg.get("out", "/content/buzzasr_out.json"), "w"),
          ensure_ascii=False, indent=1)
print("peak GiB", res["peak_vram_gib"])
