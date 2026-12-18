# Dust-4B on Colab T4 — image/text -> editable 3D program (manual worker)

> **LICENCE WARNING: Dust-4B weights (`Sandflow/dust-research-v1-4b`) are
> CC BY-NC 4.0 — research / non-commercial use only.** Assets generated
> from them inherit that restriction. The Sand3D library is Apache 2.0.
> Do not ship Dust output in a commercial product under these weights.

Batch worker, not served and not wired into `deploy.py`/`deploy_media.py`:
`gen.py` turns a text prompt or photo into an editable Sand3D Python
program (named parts, mm dimensions) from `/content/dust_config.json`;
`execute.py` runs the (untrusted) program sandboxed and exports GLB.

Live-tested 2026-12-18 (cyc236ha): **GREEN**. FP16 transformers 5.24.1
(preinstalled), sdpa, greedy, stock Qwen3.5 arch, no remote code.
**9/9 programs ran first-try** (7 text objects + sofa iso photo + sofa
quad sheet), executed sandboxed on the VM. Largest-dimension error
0-0.7% on chair/table/bookshelf/mug/sofa-photo; sofa photo bounds
W2320xH1010xD1222mm vs real 2320x1180x1160. Peak VRAM 8,844 MiB,
decode 13.1-14.0 tok/s, sofa-class objects 172-216s each. Full evidence:
[docs/dust-4b-deep-test.md](../../docs/dust-4b-deep-test.md).

## Route notes (load-bearing)

- FP16 (T4 sm_75, no native BF16); uninstall `flash-linear-attention`
  so the torch reference fallback runs. Fixed system prompt
  `You are a Sandflow 3D model.` + JSON header with `largest_dimension`
  (mm) — dimension adherence depends on it.
- Executor is a separate uv Python 3.13 venv: `bpy==5.2.5` +
  `sand3d @ git v1.7.0` (see `execute.py` header for exact setup).
- **Generated code is untrusted**: subprocess, 60s timeout, temp cwd,
  clean env, rlimits. `unshare -n` network-off was not permitted on
  Colab — stated limitation; never execute with credentials present.
- Quality limits: boxy furniture, plain-block books, bicycle frame tubes
  incomplete/disconnected, sofa-text hallucinated a grass ground patch.
  Single iso photo beat the 4-view quad sheet (depth +42% error).
  Concatenated multi-part meshes are not watertight (expected overlap).
