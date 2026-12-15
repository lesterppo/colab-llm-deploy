# LeWorldModel (LeWM) Push-T — Colab T4 deep test

**Verdict: GREEN.** Deployed `lucas-maes/le-wm` Push-T checkpoint on free Colab T4,
official planning protocol replicated at **94.0% (47/50)** vs paper 96.0±2.8%.
Peter approved the repo 2026-12-15 and re-confirmed 2026-12-16 knowing an automated
execution-risk flag on its content. Evidence: `~/workspace/lewm-20261215/`
(`lewm_results4.json` official, `lewm_deep_results.json`, `lewm_stage3.json`,
`episodes2.json`, `smoke2.json`). Interactive demo:
`~/workspace/your_files/lewm-demo/index.html` (43.8 KB, self-contained).

## Model / deploy
- 18,034,478 params (ViT-tiny encoder 5.50M → 192-d latent, predictor 10.79M,
  action encoder 0.16M, projectors 0.79M×2). Checkpoint HF `quentinll/lewm-pusht` ~69 MB.
- Strict load after remapping encoder keys (transformers renamed ViT modules since
  checkpoint release: `encoder.encoder.layer.N.attention.attention.query` →
  `encoder.layers.N.attention.q_proj`, etc. — see `setup_vm.py:remap`).
- Determinism max-diff 0.0. Encode+predict latency T4: **12.6 ms B1 / 131 ms B32 /
  1072 ms B256** (3 frames). CPU B1 139 ms, B32 5776 ms — GPU needed for CEM batching,
  not single-step. VRAM peak 2,308 MiB smoke, 5,203 MiB full battery.

## Planning (official protocol)
eval.py sampling seed 42, 50 eps, goal = expert state +25 steps, budget 50,
CEM 300 samples × 30 iters topk30, horizon5/receding5/action_block5, batched 5×10 envs
(50 parallel envs killed sessions). **47/50 = 94.0%**, 133.8 s wall (~2.7 s/ep amortised).
Recorded demo leg (first 8 official episodes): 8/8 success, final pos err 1.2–11.8 units,
angle err 0.1–16.1°. First CEM call: best-of-300 latent cost 36.4 → 0.81 over 30 iters.

## CEM sensitivity (10 eps, first official batch)
| config | success | wall |
|---|---|---|
| base pop300 h5 iter30 | 100% | 22.5 s |
| pop64 | 90% | 11.9 s |
| horizon3 | 100% | 12.9 s |
| cem_iter10 | 90% | 10.0 s |

## Latent quality (1200 dataset frames)
- Pairwise cosine mean **0.0024** ± 0.107; per-dim std mean 0.998 (min 0.725, max 1.200);
  dead dims 0/192; cov off-diag |mean| 0.066 vs diag 1.002; emb norm 13.86 ≈ √192;
  skew 0.119, kurtosis 0.194. Near-isotropic Gaussian — SIGReg doing exactly its job,
  no collapse (contrast V-JEPA 2.1 pooled cosine 0.621).
- Linear probe latent→state R²: block_x 0.972, block_y 0.962, agent_x 0.943,
  agent_y 0.920, cos_angle 0.874, sin_angle 0.834. RMSE block ~11.5–13.7 units.

## Rollout drift (64 sequences, block = 5 steps, 6 blocks = 30 steps)
Cosine vs true latent: +5 0.997, +10 0.993, +15 0.987, +20 0.975, +25 0.949, +30 **0.909**.
MSE +30: 0.174 vs persistence 1.615 (9.3× better). Pred norm 13.30 vs true 13.80 — no
collapse/divergence.

## Surprise / VoE (1-block prediction MSE ratio vs unperturbed 0.00545)
Occluder box 355×, color shift 223×, teleport (other episode) 148×, brightness 86×,
blur 10×. Prediction error is a sharp anomaly signal.

## Action sensitivity (MSE to true next latent; true actions 0.00545)
Zero future actions 0.162 (30×), random 0.191, negated 0.377 (69×); at +30 steps
1.45–1.77 vs true 0.174. Predictor genuinely uses actions. (Note: first predicted block
consumes action blocks [t-10,t-5,t]; perturbing only later blocks leaves it unchanged —
perturb from the current block onward.)

## Train-from-scratch smoke (synthetic moving square, 60 steps, fresh model)
SIGReg 9.30 → 2.30, emb std 0.33 → 0.98, pred loss 0.26 → 0.35 (rises as latent inflates
to unit variance, expected). Smoke only — not a reproduction of Push-T training.

## Deployment gotchas (all load-bearing)
1. `stable-worldmodel[train,env]` fails on Colab Python 3.13 (`labmaze` wheel).
   Working route: `pip install --no-deps stable-worldmodel==0.1.0 stable-pretraining`
   + selective deps (see setup_vm.py). **Pin 0.1.0**: 0.1.1 dropped `HDF5Dataset`,
   0.0.6 lacks `wm.utils.load_pretrained`.
2. Paths: dataset `$STABLEWM_HOME/datasets/pusht_expert_train.h5`; checkpoint
   `$STABLEWM_HOME/checkpoints/pusht/lewm/{weights.pt,config.json}` with **remapped**
   encoder keys; object ckpt `$STABLEWM_HOME/pusht/lewm_object.ckpt` for latent tests.
3. Dataset is raw zstd (not tar.zst despite README): 13.1 GB → 46.3 GB h5
   (2,336,736 frames, 18,685 episodes). Gate on final size >46.2 GB before opening —
   opening mid-extract gives truncated-file error. Download ~97 s, extract ~6 min on Colab.
4. `HDF5Dataset` opens SWMR — close any h5py handle on the same file first
   (SWMR flag mismatch error otherwise).
5. Recorder goal: env `info['goal_pose']` is the env default (256,256,π/4), NOT the
   dataset goal. Use dataset state at start+25 (`state[2:5]` = block x,y,angle).
   With correct goal, recorded success matches evaluate() 8/8.
6. h5 fancy indexing requires increasing indices — sorting silently destroys
   frame pairing in perturbation tests (teleport ratio read 1.0 before fix).
7. Colab sessions died ~20–25 min repeatedly in the first run (parallel contention);
   download results incrementally after each stage. Second run (solo) was stable.

## Honest gaps
Official protocol uses dataset initial/goal states; checkpoint trained on 90% of this
dataset's windows (eval states familiar to encoder). Sensitivity legs 10 eps only.
Other envs (Two-Room/Reacher/Cube) untested. Train leg is a 60-step synthetic smoke.
Demo rollouts precomputed; sandbox is JS physics, not the model.
