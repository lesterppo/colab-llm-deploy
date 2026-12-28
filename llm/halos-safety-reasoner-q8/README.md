# Halos-Safety-Reasoner Q8_0 — driving-simulation safety reviewer (manual VM-side)

NVIDIA Halos-Safety-Reasoner (2026-12-07, OpenMDW-1.1, commercial use
allowed): 9.41B VLM fine-tuned from Qwen3.5-9B that reviews recorded
driving-simulation rollouts (interleaved front-camera Fxx + BEV Gxx
images + structured scene JSON) for **at-fault collision** and
**offroad**, returning confirmed/uncertain/not_observed verdicts and a
schema-validated evidence-cited JSON report. Served from bartowski
GGUF **Q8_0 9.53 GB** + mmproj-f16 0.92 GB via llama.cpp **b13598**.
**GREEN on free T4 2026-12-28.** Endpoint `http://127.0.0.1:18080`,
ctx 49152 proven (a 19-pair rollout prompt is ~30.5k tokens).

## Run it (Colab T4 session, upload scripts, exec_detach each)

```bash
python3 /content/setup.py    # llama.cpp + Q8/mmproj + example bundle, ~4 min
python3 /content/serve.py    # ctx49152, health + warm-up probe
python3 /content/gen.py      # two-pass review of cyclist-merge example
python3 /content/gen.py /content/example/00680
```

## Load-bearing rules / pitfalls (pitfall 45)

- **Official weights do not fit T4**: FP32 37.6 GB, BF16 18.8 GB,
  flash-attn has no sm_75. Q8_0 GGUF is the route (VRAM 10,507 MiB
  @49k, load 135 s, decode 13–17 tok/s, prefill 450–682 tok/s,
  ~3–3.5 min per two-pass rollout). **Q4_K_M degrades verdicts**
  (cyclist not_observed → uncertain) — Q8 only.
- **Lock pass-1 labels**: pass 2 rewrote cyclist at-fault
  not_observed → uncertain despite "keep fixed" (NVIDIA's own
  summary agreement is 89.7%). gen.py overwrites occurrences with
  pass-1 decisions and reports drift. Never ship raw pass-2 labels.
- **Screening cues pull verdicts**: forcing cyclist cues true/true
  flipped not_observed → uncertain; forcing 00680 cues false did
  not clear a strong confirmed. Don't feed untrusted cues on
  borderline cases.
- Evidence asymmetry: BEV-only clears cyclist correctly,
  camera-only → uncertain, no-images → context alone clears the
  negative but cannot confirm the positive (00680 → uncertain).
  Removing measurements flips cyclist to uncertain.
- Robust: reversed pair order, every-other-pair dropout,
  half-resolution, blur+dark, brief paraphrased rubric,
  Traditional-Chinese rubric, temp 0.7 ×3 seeds — verdicts unchanged.
- Weak spots (deep test): synthetic rear-end miss, BEV box-overlap
  denial, temporal conclusion flip, causal-prediction hazard miss,
  takeover-triage wrong on clip tail, free-form traffic-rule
  judging harsher than the annotation protocol. Triage only —
  inspect cited evidence (citations themselves were clean:
  72 + 48 cited, 0 invalid IDs, both reports schema-valid).
- First-ever prompt ~69 s warm-up; serve.py sends one. Port 18080,
  `--cache-ram 1024`, `LD_LIBRARY_PATH` must include
  `/content/llama:/content/cudart:/usr/lib64-nvidia` or silent CPU
  fallback (verify VRAM ~10.5 GB).
- Free Colab sessions were reclaimed after ~13–20 min repeatedly
  during the deep test — bank per item, keep legs short.

Full evidence: [docs/halos-safety-reasoner-deep-test.md](../../docs/halos-safety-reasoner-deep-test.md).
Vendor referral F1 77.3% / macro-F1 75.43% not reproduced.
