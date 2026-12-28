# NeuTTS Mini 1 — CPU TTS worker (GREEN 2026-12-28)

Neuphonic NeuTTS Mini 1 (22 Dec 2026): ~37M speech model + ~10.7M decoder,
q8_0 GGUF, 9 languages (en/fr/de/es/pt/it/ko/zh/ja), 22 built-in voices,
streaming + word timings, voice cloning. CPU-only runtime (AVX2), no
PyTorch/GPU. Mono 24 kHz out.

**Licence: NeuTTS Open License 1.1** — free research/non-commercial;
commercial only while annual revenue < US$1M. Voice encoder Apache-2.0,
Japanese dictionary BSD-3. Weights are **gated**: accept terms at
huggingface.co/neuphonic/neutts-mini-1 and use your own HF token, or a
local folder of files you downloaded (see setup.py). Never embed a token.

## Run
```sh
python3 setup.py                      # pip install neutts==2.0.1 soundfile
python3 run.py "It costs $5 on 3 May." --lang en
python3 run.py "今天天气很好。" --lang zh --model-dir /content/model
python3 run.py "Long text..." --stream
python3 run.py "New sentence." --clone ref.wav --clone-text "exact words in ref"
```

## Measured (free Colab, T4 box, 2 CPU Xeon AVX2, local-folder offline route)
- Install 7.4s, model load 0.16s, RSS 207MB after load / 408MB peak battery.
- Battery 14/14 synth items OK (en/zh/繁中/fr/ja/ko/emoji/code-switch);
  warm RTF 0.20–0.31, streaming TTFA 146–318ms (vendor Android median
  47ms / RTF 0.095 / 206MB — not reproduced on 2-core Colab CPU).
- ASR round-trip (faster-whisper small): EN long sentence + clone WER 0.0,
  Mandarin CER 0.0; numbers/dates read correctly.
- Cloning from 8.1s synthetic reference: add_voice 7.8s, clone WER 0.0.
- Long text: single call truncates at 30s with warning; sentence-chunked
  518 chars → 30.6s audio, RTF 0.278.
- **zh is Mandarin only** (pinyin-with-tones): Cantonese text comes out
  Mandarin-ised/garbled (round-trip CER 0.43) — no Cantonese claim.
  EN/zh code-switch weak (CER 0.43). Empty/emoji-only/punct-only raise
  ValueError cleanly. Japanese needs `japanese/` dict in the model folder.

Full evidence: [docs/neutts-mini-deep-test.md](../../docs/neutts-mini-deep-test.md).
Wrapper adapted from proven drivers, not re-run as wrapper on a fresh box.
