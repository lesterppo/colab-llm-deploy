# WeMM-Video-2B deep test — 2026-12-18 (GREEN, free T4)

Tencent `tencent/WeMM-Video-2B` (Apache 2.0, arXiv:2611.26409),
transformers AutoModelForImageTextToText, FP16 sdpa greedy,
enable_thinking=False, Tesla T4 (cyc236ha). Load ~10 s cached +
11.5 s processor; peak VRAM 6,372 MiB; median 0.64 s/clip.
Worker: `vision/wemm-video-2b/gen.py` (manual, unwired).

## Mandatory fixes
1. Pin `transformers==5.2.0`: stock 5.24.1 loads but generate dies
   `'Qwen3_5DynamicCache' object has no attribute 'get_query_offset'`.
2. Cast 56 residual BF16 audio-qformer params/buffers to FP16 post-load
   (ignore `dtype=` cast); else audio dies Half-vs-BFloat16. BF16-emulated
   fallback not needed once cast.

## Battery (18/20 synthetic clips)
Event order, temporal reversal (flips correctly), counts (4/7/entering-5),
direction, static control, frame/resolution sweeps pass. Spoken sentence
(edge-tts) transcription WER 0.0 in AV, audio-only, and black-video
ablations; joint AV describe correct; muted ablation: "There is no
speech in the video" — no hallucinated soundtrack.

Weak: burned-in text digit OCR sampling-sensitive (fps=2: ALPHA 103/104,
CHARGE 700; fps=1 exact ALPHA 123/BRAVO 456/CHARLIE 789; first-text probe
still 103). Synthetic shapes/text/TTS only — real-world video,
Cantonese/Chinese speech, long video untested.
