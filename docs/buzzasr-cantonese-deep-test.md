# BuzzASR/cantonese deep test — 2026-12-19 (GREEN, free T4)

`BuzzASR/cantonese` (MIT), transformers 5.24.1 `WhisperForConditionalGeneration`
+ `WhisperProcessor`, FP16, torch 2.14.1+cu130, Tesla T4 15360 MiB cc7.5
(kyu008008). Peak VRAM 3.13 GiB, RTF 0.174, mean latency 0.93 s/clip.
Worker: `asr/buzzasr-cantonese/gen.py` (manual, unwired).

## Route
No `language=`/`task=` arguments: the Cantonese prompt is baked into the
generation config and plain greedy `model.generate(feats)` is the proven
call (pitfall 25). Load 28.8 s incl. 3.09 GB download. Dtype probe on one
clip (CER 0 all): FP16 3.04 s first-call / 3.13 GiB; BF16 emulated
2.97 s, identical text; FP32 1.62 s, identical text (peaks cumulative
with FP16 resident). FP16 chosen for size; FP32 fastest if VRAM is free.

Live sample: ref 今日天氣好好，我哋一齊去海邊行下，順便食碗雲吞麵。
-> hyp 今日天氣好好我哋一齊去海邊行下順便食碗雲吞麵 (CER 0, no punctuation).

## Battery
23 edge-tts clips (zh-HK HiuMaan/WanLung, zh-CN, en-US controls) +
15 FLEURS `yue_hant_hk` test clips. CER normalized (punctuation/spaces
stripped, mean per clip).

| category | n | CER |
|---|---|---|
| cantonese_general (TTS) | 6 | 3.0% |
| hk_places (TTS) | 3 | 3.1% |
| numbers_dates (TTS) | 3 | 7.7% |
| medical_gi (TTS) | 4 | 8.6% |
| code_mixed (TTS) | 3 | 22.4% |
| **Yue TTS overall** | 19 | **8.0%** (corpus 8.6%) |
| FLEURS yue_hant_hk test | 15 | **13.0%** (corpus 13.6%) |
| mandarin_control | 2 | 27.8% (Cantonese-izes: 我們->我哋) |
| english_control | 2 | 3.0% (English transcribed, not forced to Yue) |

Vendor claim (labelled): FLEURS CER 21.29% vs 58.02% zero-shot. Our
13.0% is n=15 first test clips with our normalization — different
subset/normalization, not directly comparable; directionally consistent
or better.

## Errors and ablations
- Code-mixed weakest: 呢個 app 好好用，可以 book 枱又可以 order 外賣
  -> 呢個鴨好好用可以覆枱又可以會對外賣 (48%); meeting/present/report
  and check/email/client/deadline mostly kept in Latin.
- Medical: 幽門螺旋菌->休門羅旋菌, 潰瘍 garbled, 大腸鏡->大腸徑;
  脂肪肝/膽結石 exact. Replacement char in 2/38 hyps (蚊, 鮮) —
  tokenizer decode gap. 阿嫲->阿媽, 買餸->賣餸, 東涌->東沖.
- FLEURS: one repetition loop (美國國國國國國國會), foreign names weak.
- Script: Traditional throughout (0 simplified markers / 38 hyps),
  including Mandarin control converted to Traditional. No Yue punctuation.
- Noise SNR 10 dB CER 5.1%; speed 0.85x/1.15x CER 1.4% both — robust.
- Silence 3 s -> single char; near-silence -> single char. Single-char
  hallucination, no phrase loop — still requires upstream VAD gating.

Verdict: strong Cantonese ASR at 3.13 GiB / RTF 0.174; weak code-mixing
and medical proper nouns; gate silence, add punctuation downstream.
