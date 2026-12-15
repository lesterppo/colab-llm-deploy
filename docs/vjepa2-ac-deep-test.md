# V-JEPA 2-AC ViT-g — Colab T4 deep test (2026-12-15)

**Verdict: GREEN** for deployment + latent planning on in-distribution robot
frames; **negative** on synthetic out-of-distribution proxy (flat energy,
planner direction ~random). Free Colab T4, account cyc236ha, session
`vjepa2ac` (stopped + verified empty after; first session was reclaimed
mid-run during parallel-agent lock contention and the battery was rerun).

## Model / deploy
- Checkpoint `https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt`,
  11,760,743,310 bytes (full training state: encoder + target_encoder +
  predictor + optimizer). Repo `facebookresearch/vjepa2` @ 204698b, MIT.
- Encoder ViT-g/16 @256px: 1,012,173,952 params. AC predictor (depth 24,
  dim 1024, action/state encoders 7-d): 305,220,992. Total **1.317B**.
- Strict-clean load (0 missing/unexpected both), load ~43 s, VRAM loaded
  5,122 MiB (fp32 weights + fp16 autocast), peak 8,365 MiB in battery.
- Determinism exact (max abs diff 0.0).
- torch.hub still broken upstream (`VJEPA_BASE_URL=http://localhost:8300`):
  clone for code, wget checkpoint, mmap load, build from `src.models`.
  One redownload was corrupt at identical byte size — verify zip central
  directory (`zipfile.is_zipfile`) before loading.
- Frame encoding per Meta notebook: repeat frame over tubelet=2, encoder,
  layer-norm tokens [256, 1408]. Predictor takes history tokens + actions
  [B,T,7] + states [B,T,7], last-frame output = predicted next latent.
  Action = EEF delta pose (Δxyz m, Δrpy rad, Δgripper); CEM searches
  Δxyz+gripper, rotation fixed 0, maxnorm 0.075 m/step.

## Latency (T4, median)
| op | s |
|---|---|
| encoder 1 frame | 0.150 |
| predictor step B=1 | 0.155 |
| predictor step B=16 | 0.209 |
| predictor step B=64 | 0.783 |
| predictor step B=256 | 3.341 |
Planning cost: CEM H1 pop100×10 iter = 16.4 s/decision; H2 pop100 = 52.7 s;
H1 pop25 = 4.5 s. Population beyond 100 buys ~nothing on H1 (energy
0.41101 → 0.41098 at pop400). Chunk candidates ≤64: chunk 128 at H4 OOMs /
allocator-thrashes on 16 GB.

## Real Franka transition (Meta's example traj, 2 frames, 1 transition)
GT action Δxyz = (0.092, 0.031, 0.084) m. Cosine of predicted next latent
vs true next latent:
- GT action **0.730** (L1 0.426) vs persistence (copy current) 0.584,
  zero action 0.655, negated 0.632, half 0.690, double 0.722,
  xyz-only 0.731, shuffled axes 0.733, random actions mean 0.671 / best-of-64 0.723.
- Energy landscape 7³ grid Δxyz ∈ ±0.075 m: energy correlates **0.869**
  with distance-to-GT-action; top-10 grid actions mean 0.060 m from GT vs
  0.148 m overall; grid minimum at corner (0.075,0.075,0.075) because GT
  lies just outside the grid. Smooth basin = CEM-friendly.
- Caveat: single transition; shuffled-axes ≈ GT shows axis identity is
  weakly resolved at this magnitude in cosine terms (L1 landscape is sharper).

## Action sensitivity (Franka context, change-cosine vs current latent)
Monotonic in magnitude for Δx/Δy/Δz: 0.01 m → ~0.83, 0.075 m → ~0.77,
0.15 m → 0.70–0.76. Δy most sensitive at large magnitude. Roll much weaker
(0.15 rad → 0.819), gripper almost inert (0.868 at max sweep) — consistent
with CEM fixing rotation and rounding gripper.

## Rollout stability
- Franka open-loop repeating half-GT action: cos vs goal 0.69 (step1),
  0.72 (step4), 0.68 (step8), 0.60 (step16), 0.66 (step32). No collapse,
  no divergence; latent norm ratio ≈1.000 throughout (layer-normed).
- Synthetic GT-action rollouts: cos vs true frame decays 0.77–0.81 (step1)
  → 0.55–0.58 (step16), always below persistence at step1 (OOD).
- Zero-action synthetic rollout stays put: cos vs start 0.80–0.82 at step8.

## CEM planning (own implementation of Meta's algorithm/params, curves recorded)
Franka frame0 → frame1:
| run | plan energy | best random | zero | dir cos vs GT | secs |
|---|---|---|---|---|---|
| H1 pop25 | 0.414 | 0.424 | 0.480 | 0.929 | 4.5 |
| H1 pop100 | 0.411 | 0.422 | 0.480 | 0.931 | 16.4 |
| H1 pop400 | 0.411 | 0.416 | 0.480 | 0.931 | 44.5 |
| H2 pop25 | 0.417 | 0.430 | 0.485 | 0.932 | 13.9 |
| H2 pop100 | 0.416 | 0.430 | 0.485 | 0.902 | 52.7 |
Planned Δxyz saturates maxnorm (GT exceeds it) but direction is right.

Latent-goal self-consistency (goal = own 4-step rollout under known actions
from Franka frame0; CEM must recover): forward goal dir cos 0.92–0.99,
energy 0.084–0.129 vs zero 0.26–0.28, beats random best every run.
Side goal weaker: dir cos 0.96 (H2 pop25) → 0.45 (H4 pop25), and H4 plan
energy 0.206 **worse than best random 0.180** — CEM can fail at H4/pop25.

Synthetic OOD proxy (moving-shape scenes, known actions): 1-step GT-action
cosine 0.774–0.806, *below* persistence 0.800–0.853 and ≈ zero/negated
action — the AC predictor does not transfer to cartoon scenes. CEM energies
flat (plan ≈ zero ≈ random within ~0.002), direction cosines scattered
−0.97…+0.40. This measures OOD failure, not planning ability.

## Interactive demo
`~/workspace/your_files/vjepa2ac-demo/index.html` (489 KB, self-contained,
offline): 6 scenarios (Franka real, 2 latent-goal, 3 synthetic OOD),
horizon/population selectors, animated CEM energy curve vs zero/random
baselines, latent PCA trajectory, planned action table, NN-patch-decoded
predicted final frame (goal excluded from bank), energy-landscape heatmap
with Δz slices. Precomputed inference, disclosed in-page.

## Honest gaps
- One real robot transition only (all Meta ships); no DROID-scale eval —
  public DROID subsets are LeRobot-format with normalized actions that do
  not map cleanly onto AC's absolute-pose state + delta-pose action, so not
  used rather than risk silent convention errors.
- No closed-loop / environment feedback; planning success is latent-energy
  and direction recovery, not task success.
- No comparison vs non-AC V-JEPA 2 predictor (would need a second ~12 GB
  checkpoint; persistence + zero-action baselines used instead).
- Recipe scripts are manual VM-side (setup_vm.py + ac_common.py + plan.py),
  no deploy.py wiring/tunnel.
