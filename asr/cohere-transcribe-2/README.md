# Cohere Transcribe 2 + Nano — multilingual ASR worker (batch, not served)

`CohereLabs/cohere-transcribe-2.0` (2.147B) and `-nano` (0.456B),
Apache-2.0, released 2026-12-07: 14 languages, word timestamps,
verbatim/clean modes, auto language detection. **GREEN on free T4
2026-12-25** (kyu008008). Manual VM-side worker, not wired into
deploy.py/deploy_media.py.

## Run it
Upload `gen.py` + WAVs + `/content/cohere_transcribe_config.json`
(`{"wavs":[...],"model":"full"|"nano","language":"en","mode":"verbatim","timestamps":false,"out":...}`),
exec_detach, read the JSON.

## Load-bearing rules
- **`transformers>=5.27` required** (pitfall 37): stock Colab 5.24.1 is
  too old for `cohere_asr_v2`; proven on 5.27.1, torch 2.14.1+cu130,
  FP16. Full peak VRAM **4,167 MiB**, RTF **0.111**; Nano **927 MiB**,
  RTF **0.062**. Cached load 6.9 s / 3.1 s.
- Route: `AutoProcessor.apply_transcription_request(audio, language=,
  transcript_mode=)` + `AutoModelForSpeechSeq2Seq.generate`;
  timestamps via `return_alignment_logits=True` +
  `proc.align_word_timestamps` (excellent in battery).
- **Cantonese NOT supported**: `zh` is Mandarin. Colloquial Yue CER
  **31.6% full / 25.7% nano** (s2t-normalised, edge-tts n=5);
  code-switch weak (23.0% full, 60.6% nano). Use BuzzASR/Koelony for Yue.
- Silence/noise ablation clean (empty hypothesis, both sizes) — unlike
  BuzzASR, no VAD gate needed. Auto-detect correct EN/ZH.

## Measured (2026-12-25)
FLEURS EN WER **3.96% full / 5.65% nano** (n=8; vendor leaderboard
4.39%/5.22% labelled vendor); FLEURS Mandarin CER **0.36% / 3.32%**
(n=8); edge-tts Mandarin CER 1.56%/1.19%. EN TTS WER inflated by digit
formatting (twenty five -> 25). Gaps: long-form >35 s chunking, other
11 languages, streaming/vLLM untested. Wrapper assembled from the
proven battery drivers, not re-run as wrapper.
