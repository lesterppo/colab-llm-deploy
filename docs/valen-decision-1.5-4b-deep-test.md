# Valen-Decision-1.5-4B — deep test (2026-12-20, free T4, 2 rounds)

Route: native Transformers trust_remote_code, SDPA, shared_state,
FP16-cast BF16 backbone / FP32 heads, flash_attn raising stub.
Peak VRAM 8,945 MiB (11,432 @16k), median 0.105–0.119 s/q,
Apache-2.0.

Round 1 (86 graded): text predicate 16/16, choice 16/16, image
24/24, bbox mean IoU 0.851 hit@0.5 18/18, swapped referents both
correct, no-evidence mean p=0.254. Score 7/12 exact, 12/12 within-1.
Round 2 extensive (306 new, 97.4%): negation 20/20, conflicting
evidence 16/16, borderline thresholds 12/12, 50-option 10/10,
Cantonese 24/24, GI triage 15/16, dense-UI 9/9, bbox IoU 0.813
hit@0.5 11/11 (small targets IoU 0.696, hit@0.75 0/2), packing
58/state 100% at 12.82 q/s, 16k needle 6/6 (~13 s/q), hard-subset
ECE 0.051 (conf<0.7 band 81.8% acc — review band), score 84.4%
exact / 100% within-1, determinism exact, permutation 12/12.
Gaps: native video-file route (multi-image frames work), real
screenshots/photos, Chinese image-label reading (no CJK font on
VM), ONNX/GGUF routes. Recipe: decision/valen-decision-1.5-4b/.
