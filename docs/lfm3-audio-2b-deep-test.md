# LFM3-Audio-2B — deep test on Colab T4 (2026-12-08)

LiquidAI LFM3-Audio-2B (LFM Open License v1.0 — commercial use restricted
to <US$10M annual revenue). Route: transformers `trust_remote_code`,
**FP16** (`AutoModelForMultimodalLM` + `AutoProcessor`, LiquidCodec
decode), torch 2.14.1+cu130, transformers 5.24.1, Tesla T4 15,360 MiB.
Recipe: `audio/lfm3-audio/` + `deploy_media.py --model lfm3-audio`
(TTS wired via --text1/--text2/--style; ASR/S2S/interleaved via manual
gen_config `mode`). Seed 42 per generation; audio params per model card
(temp 1.0, top_k 128, repetition penalty 1.1 / window 4096).
RTF = generation seconds / audio seconds (<1 = faster than realtime).

**Verdict: GREEN.** Load 57.5 s incl. download; VRAM 3,920 MiB after
load, **peak 3,990 MiB**; process RSS 1.29 → 2.59 GB. All speech out is
24 kHz mono WAV.

## Samples

| # | Test | Score | Numbers | Assessment |
|---|------|-------|---------|------------|
| 0 | Live TTS EN: "Hello from Hong Kong…" | PASS | 6.88 s WAV, gen 11.96 s incl. warmup, RTF 1.738 | Clean first shot |
| 1 | TTS EN normalization (date, HK$1,250.50, 3.5 kg, 12%, 9:45 a.m., Room 402, 11:05 p.m.) | 7/10 | 19.36 s WAV, RTF 0.917, self-ASR WER 0.143 | Dates/times/percent/decimal correct; currency amount and "Room 402" garbled ("HKD 1.22 baht", "Room 4 Hodo") |
| 2 | TTS Chinese: 你好，歡迎來到香港。今天是二零二六年十二月八日… | 6/10 | 9.76 s WAV, RTF 0.918, char error 0.229 | Intelligible, date/weather correct; 歡迎來到 / 氣溫大約攝氏 mispronounced. Voice chat is English-primary per card |
| 3 | ASR on sample 1 (self-TTS source — consistency check, not a human-speech benchmark) | 8/10 | WER 0.143, RTF 0.185 | Fast; the two errors match the TTS-side garbles |
| 4 | Speech-to-speech QA: "What is the capital of France, and name one famous museum there?" | **10/10** | answer 4.88 s WAV, RTF 1.051 | "The capital of France is Paris, and one of its most famous museums is the Louvre." Self-ASR character-exact |
| 5 | Text QA + tool call | tool 10/10, QA 7/10 | 17×24 → `<think>` trace ending `408` ✓ (correct value, "just the number" not followed; prefill `<think></think>` to suppress). `set_volume(30)` emitted as exact structured `<tool_call>` XML, gen 0.67 s, no audio | Tool format is native XML, not OpenAI JSON |
| 6 | Interleaved text+speech story | 8/10 | 10.88 s WAV, RTF 1.095 | Self-ASR matches text exactly; story mediocre ("splung", follow-up question instead of second story sentence) |

## Caveats

- Speech-gen RTF ~0.9–1.1 on T4 FP16: borderline realtime, **no streaming
  headroom**. ASR is fast (RTF 0.185).
- English currency / room-number normalization weak; Chinese TTS imperfect.
- `<think>` leaks in text QA unless suppressed by prefill.
- Self-ASR checks measure consistency, not human-speech accuracy — sample 3's
  source was the model's own TTS.
- Registry pitfall: status/sessions/recover prune isolated registries under
  a different active account — route every call through the same
  account/registry pairing used at session creation.
