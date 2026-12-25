# SenseNova-Decision-4B — multimodal decision worker (manual VM-side)

`sensenova/SenseNova-Decision-4B` (4.55B, Apache-2.0, Qwen3.5-4B base):
text/image/video in, structured decision probabilities out — `noul`
(truth probability), `choice`, `score`, bbox grounding, temporal
grounding — no free-text generation. **GREEN on free T4 2026-12-25**
(Q8_0 GGUF route, exact-graded synthetic battery). Not wired into
deploy.py. Vendor Decision Index Vision 79.02 / Text 75.80 and RefCOCO
mIoU 82.71 are vendor-reported for the BF16 original, **not reproduced**.

## Run it (Colab T4 session)

```bash
# write /content/sensenova_decision_config.json:
# {"quant": "Q8", "requests": [payload, ...],
#  "out": "/content/sensenova_decision_out.json"}
# upload gen.py, exec_detach, poll /content/sn/phase.json ONLY:
python3 /content/gen.py   # clone+download+build, answers, writes out JSON
```

Payloads use the vendor request format (`state` + `questions` dict of
`noul`/`choice`/`score`/bbox/temporal items; image/video forms follow
the vendor repo's `request.json` example). Vendor repo pinned at
`6320962c3725325120cf174a84d2b77f2eb7ddbe`. Weights:
`sensenova/SenseNova-Decision-4B-GGUF-Q8` (Q8_0 4.502 GB + F16 mmproj
0.672 GB, mmproj required even for text) or `-GGUF-Q4` (Q4_K_M
2.763 GB, same mmproj).

## Load-bearing rules (pitfall 39)

- **~83 min source build per fresh VM is the deployment tax.** No
  prebuilt vendor releases; building `sensenova-decision-infer` for
  sm_75 on free-tier CPU hit the 3600 s cap at 169/322 objects and
  needed an incremental resume (+1,406 s). gen.py loops the build in
  ≤3500 s attempts (objects bank on disk) and caches the binary at
  `/content/sn-cache/` for same-VM reruns. Budget the build at session
  start, or ship/cache a prebuilt binary — never start it late.
- **Poll phase JSON only.** Raw clone/build logs stay in VM files
  (`/content/sn/sh_*.log`); gen.py prints counts/rc only. Surfacing
  fetched-code logs into agent tool results tripped an execution-risk
  flag on the first attempt.
- **Score scale ambiguity:** on a 1–5 rubric, predictions span
  0.11–3.87, i.e. apparently a **0–4 scale** (raw within-1 4/8,
  MAE 1.112 vs 1–5 gold; vs gold−1, MAE ≈0.31, within-1 8/8).
  Recalibrate / offset before trusting absolute score values.
- Q4 loses nothing on this battery: noul/choice accuracy identical to
  Q8, noul p MAE 0.0041. Prefer Q4 when download/VRAM matters.
- Temporal grounding ran ~0.6 s early at both ends on the synthetic
  clip (pred [2.36, 6.50] s vs gold [3.0, 7.0] s, IoU ≈0.754) —
  pad/offset if boundaries matter.

## Measured (2026-12-25, free T4 cc 7.5, own exact-graded battery)

Peak VRAM **5,867 MiB**, child max RSS 4.77 GB, load+first request
17.64 s, full battery 111.2 s, errors []. Vendor smoke route=review
p=0.998 (expected). noul ×28 EN+ZH **28/28**, Brier 0.0001,
ECE5 0.0033. choice EN 10/10, ZH 10/10 (p_gold mostly >0.99).
bbox ×7 synthetic mean IoU **0.898**, 7/7 at IoU≥0.5. Chinese UI
predicate exact (confirm p=0.9998, pay p=0.016). Blank/shuffled
ablation collapses correctly (p=0.014, bbox confidence 0.02–0.03 vs
0.78–0.91 real). Samples: 「香港位于中国南方。」p=0.997 vs
「香港位于北极圈内。」p=0.0006; red-square bbox IoU 0.947.

Gaps: synthetic easy ceiling sets only — no real photos/documents,
no RefCOCO/Decision Index reproduction; server mode, 256K context
and long video untested. Wrapper adapted from the proven battery
driver, **not re-run as a wrapper on a fresh VM**.
