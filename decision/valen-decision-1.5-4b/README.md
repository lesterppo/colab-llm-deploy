# Valen-Decision-1.5-4B — multimodal decision + bbox worker (manual VM-side)

`Valen-Team/Valen-Decision-1.5-4B` (4.55B, Apache-2.0): text/image
in, predicate/choice/score probabilities + grounding boxes out, one
forward pass. **GREEN on free T4 2026-12-20** (two rounds, 392
graded questions). Not wired into deploy.py. Deep test:
[docs/valen-decision-1.5-4b-deep-test.md](../../docs/valen-decision-1.5-4b-deep-test.md).

## Run it (Colab T4 session)

```bash
# upload gen.py (+ optional /content/valen_config.json), exec_detach:
python3 /content/gen.py   # loads, casts, answers, writes valen_result.json
```

## Load-bearing rules (pitfall 30)

- Native Transformers `trust_remote_code`, `attn_implementation=
  "sdpa"`, `execution="shared_state"` (bbox rejects `"question"`).
- Modeling code imports `flash_attn` unconditionally (sm80+ only);
  gen.py installs a raising stub — SDPA route never calls it.
- **Cast only BF16 backbone params/buffers to FP16; FP32 heads stay
  FP32.** Whole-model FP16 breaks heads. FP16-cast 0.103 s/q vs
  BF16-backbone 0.374 s/q, probabilities near-identical.
- Pack questions per state: 58 questions/state no degradation,
  12.82 vs 1.54 q/s packed vs single. Downscale screenshots
  (0.206 s @400x280 → 2.127 s @1600x1120).
- Confidence <0.7 = review band (81.8% acc, overconfident);
  p>=0.7 auto-accept on our hard set. Score mode recalibrate
  per task (84.4% exact, 100% within-1).
- Small bbox targets are the grounding weak spot (IoU 0.696,
  hit@0.75 0/2) — crop-zoom re-query for small UI elements.

## Measured (2026-12-20, free T4, own labelled batteries)

Peak VRAM 8,945 MiB (11,432 @16k ctx), median 0.105–0.119 s/q.
Round 1 (86): text predicate/choice 32/32, image 24/24, bbox mean
IoU 0.851 hit@0.5 18/18. Extensive round 2 (306 new, 97.4%):
negation/conflicting-evidence/borderline-threshold/50-option/
Cantonese all perfect, GI triage 15/16, dense-UI 9/9, packing
58/state 100%, 16k needle 6/6 (13 s/q — usable, slow), hard-subset
ECE 0.051. Untested: native video-file route (multi-image frames
work), real photos/screenshots, Chinese image-label reading
(round-2 VM had no CJK font — labels likely tofu), ONNX/GGUF
routes. Wrapper adapted from proven drivers, **not re-run as a
wrapper on a fresh VM**.
