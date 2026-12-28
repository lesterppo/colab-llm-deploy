# NeuTTS Mini 1 deep test — 2026-12-28

**Verdict GREEN (CPU-proven; GPU unused, proven_t4=false).** Free Colab
ppoppo205, Tesla T4 15,360MiB cc7.5 box (verified, idle), 2 CPU Xeon
2.00GHz AVX2, 12.67GB RAM, Python 3.13. neutts 2.0.1, local-folder route
(`backbone_repo=/content/model`, HF_HUB_OFFLINE=1, NEUTTS_TELEMETRY=0):
weights downloaded locally under Peter's accepted gated access
(Affiliation Independent / Role Independent researcher), SHA256 verified
(backbone 54,083,840B, decoder 24,452,704B, voice-encoder 49,207,712B),
uploaded to box; no HF token on box. Note: HF Xet transfer stalled the
voice-encoder at 31.9MB twice; HF_HUB_DISABLE_XET=1 fixed it.

**Licence NeuTTS Open License 1.1**: free research/non-commercial,
commercial only <US$1M annual revenue. Encoder Apache-2.0, ja dict BSD-3.

## Numbers
- Install 7.4s; load 0.16s; RSS 207MB loaded, 408MB peak battery.
- Synth battery 14/14 OK: en plain/numbers/medical/long, zh Mandarin/
  numbers/繁中-text, fr, ja (with dict), ko, emoji-in-text, code-switch x2.
  Warm RTF 0.20-0.31 (first cold item 0.74); 24kHz mono.
- Streaming TTFA 146/157/202ms EN, 213/318ms zh; stream RTF 0.22-0.34.
  Vendor Android medians TTFA 47ms/RTF 0.095/206MB not reproduced on
  2-core Colab CPU (different hardware class, labelled vendor).
- Word timings exact form: EN numbers expanded ("five dollars", "third
  of May, twenty twenty six"), zh as pinyin+tones (wo3 ming2 tian1...).
- ASR round-trip faster-whisper small int8 CPU: en_long WER 0.0, clone
  WER 0.0, zh_mandarin CER 0.0, en_plain WER 0.15 (riverbank merge),
  en_numbers/zh_numbers content exact (ASR digits vs spelled ref),
  en_medical ASR mishears omeprazole/gastroesophageal (whisper-small
  limit), zh_traditional CER 0.26 (奥美拉唑/胃食道 ASR errors).
- **Cantonese probe: no Cantonese.** 粵語 text read as Mandarin, garbled
  (CER 0.43). EN/zh code-switch weak (CER 0.43, "clinic/blood pressure"
  mangled). Vendor zh=pinyin Mandarin, no Cantonese claim — confirmed.
- Cloning: add_voice from own 8.1s synthetic EN reference 7.8s, .mtv
  205,520B, cloned sentence WER 0.0, RMS lower (0.075 vs ~0.13).
- Long 518 chars: single call truncates at 30s limit (warning, 29.6s
  out); sentence-chunked 30.6s, RTF 0.278. Split at sentences.
- Failures clean ValueError: empty/spaces/emoji-only/punct-only;
  digits-only speaks (3.5s). Japanese without dict folder: clear
  FileNotFoundError naming the fix.
- Gaps: no human listening test, no speaker-similarity metric, de/es/
  pt/it untested, watermark route untested, Android/ANE vendor numbers
  unreproduced, real-voice cloning (synthetic ref only).

Recipe `audio/neutts-mini/{setup,run}.py` (pitfall 44). Wrapper adapted
from proven drivers, not re-run as wrapper. Session torn down, registry
{}, ppoppo205 active.
