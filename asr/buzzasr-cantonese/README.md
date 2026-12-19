# BuzzASR/cantonese — Cantonese ASR worker (batch, not served)

`BuzzASR/cantonese` (MIT): Whisper fine-tune for Cantonese, Traditional
Chinese output. **GREEN on free T4 2026-12-19** (kyu008008). Manual
VM-side worker, not wired into deploy.py/deploy_media.py. Deep test:
[docs/buzzasr-cantonese-deep-test.md](../../docs/buzzasr-cantonese-deep-test.md).

## Run it
Upload `gen.py` + WAVs + `/content/buzzasr_config.json`
(`{"wavs":[...],"out":...}`), exec_detach, read the JSON.

## Load-bearing rules
- `transformers==5.24.1`, `WhisperForConditionalGeneration` +
  `WhisperProcessor`, FP16, torch 2.14.1+cu130. Peak VRAM **3.13 GiB**,
  RTF **0.174**, mean 0.93 s/clip. Load 28.8 s incl. 3.09 GB download.
- **No `language=`/`task=` args** (pitfall 25): the Cantonese prompt is
  baked into the generation config; plain `model.generate(feats)` is the
  proven route. Do not "fix" it into stock Whisper usage.
- Output: Traditional script throughout (0 simplified markers / 38 hyps),
  **no punctuation** in Yue output. Post-process if you need either.
- **Silence hallucinates**: 3 s silence -> single char, near-silence ->
  single char (no phrase loop). VAD-gate upstream; never feed raw
  open-mic streams.
- Code-mixed Cantonese/English is the weak spot (CER 22.4% TTS;
  `app/book/order` -> garbled), medical terms next (8.6%:
  幽門螺旋菌->休門羅旋菌). Replacement char in 2/38 hyps (tokenizer gap).

## Measured (2026-12-19)
Yue TTS battery (edge-tts zh-HK, n=19) CER **8.0%** (general 3.0%,
HK places 3.1%, numbers/dates 7.7%, medical GI 8.6%, code-mixed 22.4%);
FLEURS `yue_hant_hk` test n=15 CER **13.0%** (vendor claim 21.29% on a
different subset/normalization — not directly comparable). Mandarin
control 27.8% (Cantonese-izes, trad output); English control 3.0%.
Noise SNR 10 dB CER 5.1%, speed 0.85x/1.15x 1.4% — robust. FP32 was
fastest single-clip (1.62 s) but 9.24 GiB cumulative; FP16 smallest.
Wrapper assembled from the proven battery driver, not re-run as wrapper.
