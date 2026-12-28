"""NeuTTS Mini 1 synth: python3 run.py "text" [--lang en|zh|fr|de|es|pt|it|ko|ja]
[--speaker amelia|wei|mei|hao|...] [--model-dir DIR] [--out out.wav] [--stream]
[--clone ref.wav --clone-text "exact words" --clone-name me]
Without --model-dir the SDK downloads gated weights with YOUR HF token
(accept terms first, see setup.py). zh = Mandarin (pinyin-with-tones);
Cantonese text is read as Mandarin — no Cantonese support. <=30s audio
per call: split long text at sentences. NEUTTS_TELEMETRY=0 disables counts.
"""
import argparse, os, time
os.environ.setdefault("NEUTTS_TELEMETRY", "0")
ap = argparse.ArgumentParser()
ap.add_argument("text"); ap.add_argument("--lang", default="en")
ap.add_argument("--speaker", default=None); ap.add_argument("--model-dir", default=None)
ap.add_argument("--out", default="/content/neutts_out.wav"); ap.add_argument("--stream", action="store_true")
ap.add_argument("--clone", default=None); ap.add_argument("--clone-text", default="")
ap.add_argument("--clone-name", default="clone1"); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if a.model_dir:
    os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, soundfile as sf
from neutts import NeuTTSMini
kw = {"seed": a.seed, "telemetry": False, "watermark": False}
if a.model_dir:
    kw["backbone_repo"] = a.model_dir
tts = NeuTTSMini(**kw)
speaker = a.speaker
if a.clone:
    tts.add_voice(a.clone_name, a.clone, a.clone_text, language=a.lang)
    speaker = a.clone_name
t = time.time()
if a.stream:
    chunks, first = [], None
    for c in tts.infer_stream(a.text, speaker=speaker, language=a.lang):
        if first is None: first = time.time() - t
        chunks.append(np.asarray(c, dtype=np.float32))
    wav = np.concatenate(chunks); print(f"TTFA {first*1000:.0f}ms chunks {len(chunks)}")
else:
    wav = np.asarray(tts.infer(a.text, speaker=speaker, language=a.lang), dtype=np.float32)
dur = len(wav) / tts.sample_rate
sf.write(a.out, wav, tts.sample_rate)
print(f"{a.out} dur {dur:.2f}s infer {time.time()-t:.2f}s RTF {(time.time()-t)/dur:.3f} sr {tts.sample_rate}")
