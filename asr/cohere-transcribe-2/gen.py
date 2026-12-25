#!/usr/bin/env python3
"""Cohere Transcribe 2 / Nano ASR worker (manual VM-side, not served).

GREEN on free Colab T4 2026-12-25: FP16, transformers 5.27.1 (stock Colab
5.24.1 is too old - cohere_asr_v2 needs >=5.27). Full 2.147B peak VRAM
4,167 MiB RTF 0.111; Nano 0.456B peak 927 MiB RTF 0.062.
Reads /content/cohere_transcribe_config.json:
{"wavs": ["/content/clip.wav", ...], "model": "full"|"nano",
 "language": "en"|"zh"|...|null, "mode": "verbatim"|"clean",
 "timestamps": false, "out": "/content/cohere_transcribe_out.json"}
WAVs any rate/channels (mono-mixed + linearly resampled to 16 kHz here).
Writes [{wav, text, latency_s, rtf, timestamps?}].

CRITICAL: Cantonese is NOT supported - zh is Mandarin; colloquial Yue CER
31.6% (full) / 25.7% (nano) s2t-normalised. Use BuzzASR/Koelony for Yue.
Silence/noise ablation was clean (empty hyp) - no VAD gate needed.
Wrapper assembled from the proven battery drivers, not re-run as wrapper.
"""
import json, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                "transformers>=5.27", "soundfile"], check=True)
import numpy as np, soundfile as sf, torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

cfg = json.load(open("/content/cohere_transcribe_config.json"))
MID = {"full": "CohereLabs/cohere-transcribe-2.0",
       "nano": "CohereLabs/cohere-transcribe-2.0-nano"}[cfg.get("model", "full")]
proc = AutoProcessor.from_pretrained(MID)
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MID, dtype=torch.float16, device_map="cuda").eval()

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
    kw = {"transcript_mode": cfg.get("mode", "verbatim")}
    if cfg.get("language"):
        kw["language"] = cfg["language"]
    inputs = proc.apply_transcription_request(audio, **kw).to(
        model.device, dtype=model.dtype)
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        if cfg.get("timestamps"):
            o = model.generate(**inputs, return_alignment_logits=True)
            seq = o.sequences
        else:
            seq = model.generate(**inputs)
    torch.cuda.synchronize(); dt = time.time() - t
    text = proc.decode(seq, skip_special_tokens=True)[0].strip()
    row = {"wav": wav, "text": text, "latency_s": round(dt, 2),
           "dur_s": round(len(audio) / 16000, 2),
           "rtf": round(dt / max(len(audio) / 16000, 0.01), 3)}
    if cfg.get("timestamps"):
        row["timestamps"] = str(proc.align_word_timestamps(
            [text], o.alignment_logits, inputs.get("attention_mask")))
    out.append(row)
    print(wav, "->", text, flush=True)
res = {"model": MID, "results": out,
       "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20)}
json.dump(res, open(cfg.get("out", "/content/cohere_transcribe_out.json"), "w"),
          ensure_ascii=False, indent=1)
print("peak MiB", res["peak_vram_mib"])
