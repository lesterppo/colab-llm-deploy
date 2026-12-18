# WeMM-Video-2B — video+audio understanding worker (batch, not served)

Tencent `tencent/WeMM-Video-2B` (Apache 2.0, arXiv:2611.26409): joint
video+audio QA/transcription. **GREEN on free T4 2026-12-18** (cyc236ha).
Manual VM-side worker, not wired. Deep test:
[docs/wemm-video-2b-deep-test.md](../../docs/wemm-video-2b-deep-test.md).

## Run it
Upload `gen.py` + clips + `/content/wemm_config.json` (jobs with media
dict + prompt; see gen.py header), exec_detach, read `/content/wemm_out.json`.
Greedy, `enable_thinking=False`, fps 2 / max_frames 16 / total_pixels
262144 proven settings.

## Load-bearing rules (pitfall 23)
- **Pin `transformers==5.2.0`** (config transformers_version): Colab
  stock 5.24.1 loads weights but generate dies
  `'Qwen3_5DynamicCache' object has no attribute 'get_query_offset'`.
- **Cast 56 residual BF16 audio-qformer params/buffers to FP16** after
  FP16 load (they ignore `dtype=`); without it every audio call dies
  `expected scalar type Half but found BFloat16`. gen.py does this.
- sdpa, trust_remote_code. Load ~10 s cached (+11.5 s processor),
  **peak VRAM 6,372 MiB**, median 0.64 s/clip.

## Measured (2026-12-18, 18/20 synthetic clips)
Event order + temporal reversal, counts, direction, static control all
pass; spoken-sentence transcription **WER 0.0** (AV, audio-only,
black-video+speech); muted ablation answers "There is no speech" — no
hallucinated soundtrack. Weak: burned-in text digit OCR is
sampling-sensitive (fps=2 garbles, fps=1 exact). Synthetic clips only —
no real-world video, Cantonese/Chinese speech, or long-video test.
