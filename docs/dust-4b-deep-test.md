# Dust-4B deep test — Colab T4, 2026-12-18

> **LICENCE: Dust-4B weights are CC BY-NC 4.0 — research /
> non-commercial use only.** Sand3D library Apache 2.0.

**Verdict: GREEN.** `Sandflow/dust-research-v1-4b` @ `541abe6`
(arXiv:2612.20963; image/text -> editable Sand3D Python program,
Qwen3.5-4B fine-tune, stock arch, no remote code). Account cyc236ha,
no fallback. Recipe: [3d/dust-4b/](../3d/dust-4b/README.md) (manual
worker, not wired into deploy.py/deploy_media.py).

## Route

FP16 transformers 5.24.1 (preinstalled), `Qwen3_5ForConditionalGeneration`,
sdpa, greedy, model-card fixed system prompt + JSON header with
`largest_dimension` (mm). flash-linear-attention absent -> torch
reference fallback (correct, slower). Executor: uv Python 3.13 venv,
`bpy==5.2.5`, `sand3d @ git v1.7.0`; programs executed sandboxed on the
VM (subprocess, 60s timeout, temp cwd, clean env, rlimits;
`unshare -n` not permitted on Colab — stated limitation).

T4 evidence: Tesla T4, 15,360 MiB, cc 7.5. Load 130.3s incl. 9.1GB
download; VRAM 8,669 MiB after load, **peak 8,844 MiB**; decode
13.1-14.0 tok/s; sofa-class objects 172-216s each; exec 1.0-3.4s each.

## Scores (own battery)

- **Run rate 9/9 first-try greedy**: 7 text (sofa/chair/table/lamp/
  bookshelf/mug/bicycle) + sofa iso photo + sofa quad sheet.
- Dimension adherence (GLB bounds, mm): chair/table/bookshelf/mug/
  sofa-photo largest-dim error 0-0.7%; lamp -3.3%; sofa-text +6.5%;
  bicycle +9.4%. Sofa photo W2320xH1010xD1222 vs real 2320x1180x1160
  (width exact, height -14%, depth +5%); quad-sheet depth 1642 (+42%)
  — single iso photo beat the quad sheet.
- Validity: parts 3-104/object, faces 84 (chair) to 156,492
  (sofa-photo); concatenated multi-part meshes not watertight (expected
  overlap), per-geometry watertight e.g. sofa-photo 83/104, boxy
  objects 0/N open shells.

## Weak spots

Sofa-text hallucinated a grass ground patch/carpet + beige arms/cushions;
bicycle recognizable but frame tubes incomplete/disconnected;
bookshelf/chair/table very boxy, books are plain blocks, no back panel;
mug handle grey not red; slow (172-216s for sofa-class).

Vendor scores (labelled, not ours): 3DCodeBench 0.467 / CADBench
0.694 / Sand3D-Bench 0.663 (greedy, Sandflow harness).
