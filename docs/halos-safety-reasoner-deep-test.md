# Halos-Safety-Reasoner on free Colab T4 — REPORT (2026-12-28)

## Verdict: GREEN (GGUF Q8_0 route), with named behavioural caveats

NVIDIA **Halos-Safety-Reasoner** (released 2026-12-07, OpenMDW-1.1,
commercial/non-commercial use): 9.41B multimodal VLM fine-tuned from
Qwen3.5-9B (`Qwen3_5ForConditionalGeneration`, 27-layer vision encoder,
32-layer hybrid linear/full-attention decoder) that reviews recorded
driving-simulation rollouts for two events — at-fault collision by ego
and offroad — returning `confirmed` / `uncertain` / `not_observed`
verdicts plus a schema-validated, evidence-cited JSON report.
Vendor claims (not reproduced): referral F1 77.3% vs definite human
outcomes (758 rollouts), mean event macro-F1 75.43% on 7,381
auto-labelled validation cases; tested by NVIDIA only on H100 80GB /
RTX A6000 48GB.

**Official route does not fit a T4**: released weights are FP32
(37.6 GB total), example loads FP32 + BF16 autocast with
flash-attn 2.8.3 (no sm_75) — BF16 alone is 18.8 GB > 15,360 MiB.
Deployed instead via community **bartowski GGUF Q8_0 (9,527,499,360 B,
sha256 6c1e73c4…a7) + mmproj-f16 (918,165,920 B, sha256 3dbfeba5…89)**
on llama.cpp **b13598** prebuilt CUDA 12.8, ctx 49,152, q8_0 KV,
`--reasoning off`, thinking off, temp 0. Q8 is near-lossless vs BF16;
the official Transformers/FP32 route and NF4 route were not run
(37 GB download + RAM; named gap).

Hardware (every leg): Tesla T4 15,360 MiB, cc7.5, driver 580.82.07,
12.7 GB RAM, 2 CPU. **Infra note**: free sessions were reclaimed
after ~13–20 min repeatedly (7 sessions across 6 accounts; one early
loss may have been my wrong-account exec pruning the registry —
never exec under an unverified account). Battery therefore ran as
short parallel legs with per-item banking; all numbers below are
from banked result files in this folder. Accounts restored to
ppoppo205 after each provision; B4 session stopped cleanly, others
were reclaimed by Google.

## Serve / speed (Q8_0)

- Load to healthy: **135.1 s** (identical across legs), VRAM
  **10,507 MiB** @ ctx 49,152, RAM used ~2.3 GB.
- First-ever prompt ~69 s warm-up; warm TTFT **0.168 s**.
- Decode **13.4–13.7 tok/s** short ctx, **14.7–16.8 tok/s** during
  pass-2 reports; prefill **450 tok/s** (cyclist pass 1, 26,922
  prompt tok, 61.0 s wall), **682 tok/s** (00680 pass 1, 30,534 tok,
  46.4 s). A full two-pass review of one rollout ≈ **3–3.5 min**.
- Prompt sizes: cyclist-merge (12 F/G pairs) 26.9k tok pass 1;
  00680 (19 pairs) 30.5k tok. Images dominate (~700–900 tok/pair).
- Q4_K_M (5.80 GB) comparison: VRAM 7,437 MiB @49k, prefill
  459–722 tok/s, decode ~25 tok/s short-gen; 00680 verdict preserved
  (confirmed/not) but **cyclist degraded not_observed → uncertain**.
  Q8 is the recipe quant; Q4 only if VRAM-starved.

## Official examples (two-pass protocol replicated)

Deviation from `example/run.py`: no assistant-prefill
(`{"at_fault_collision":"`) — llama.cpp chat API; pass-2 cap 2,560
tok vs official 4,032 (both reports finished `stop` well under cap).
Images prepared exactly as the runner (F letterboxed 576×320,
G 640×640), same system/rubric/context JSON, greedy.

| Case | Pass 1 | Pass 2 events | Schema | Evidence IDs |
|---|---|---|---|---|
| cyclist-merge (expected not/not) | **not_observed / not_observed** ✓ | **uncertain** / not_observed ⚠ | valid | 72 cited, 0 invalid |
| 00680 (cue: collision, no published expected) | **confirmed / not_observed** | confirmed / not_observed ✓ | valid | 48 cited, 0 invalid |

- **Pass-2 verdict drift reproduced**: cyclist pass 2 rewrote
  at-fault to `uncertain` despite "keeping these event occurrences
  fixed" — summary claims ego "closing rapidly… cyclist directly
  ahead at 0.35 m forward offset" and "ego responsibility is
  supported if contact occurred". The official `assemble_report`
  overwrites occurrences with pass-1 labels, so the shipped pipeline
  hides this; NVIDIA's own summary-agreement table (89.7%) is the
  same phenomenon. **Lock pass-1 labels downstream, always.**
- 00680 summary: "Ego followed a school bus (S9)… failed to
  decelerate adequately as S9 slowed and stopped, rear-ending S9 at
  approximately 5.1 s" — consistent with measurements (S9 centre
  distance 11.5 m → 3.7 m, ego speed 5.3 → 0.9 m/s, cue from 4.6 s)
  and final BEV overlap. Speeds cited in cyclist report
  (6.97 → 4.60 m/s) match measurements exactly.
- `physical_collision` came back null in both reports' event objects
  (schema-valid but the contact-vs-fault field was not populated).

## Beyond the official examples

### Ablations (pass 1; baseline cyclist not/not, 00680 confirmed/not)
- Reversed pair order: cyclist not/not (order-robust on this case).
- **No images**: cyclist not/not, 00680 **uncertain** — context JSON
  alone clears the negative case, cannot confirm the positive.
- Black images (same count/size): cyclist not/not — same as no images.
- Camera-only: cyclist **uncertain**/not. BEV-only: not/not.
  BEV carries the clearing evidence; camera alone is ambiguous.
- Last pair only (F11/G11): cyclist not/not.
- **Cue flips**: cyclist cues forced true/true → **uncertain**/not
  (screening cue pulls collision verdict; offroad resisted).
  00680 cues forced false/false → still **confirmed** (evidence wins
  when strong). Asymmetric cue influence — do not feed cues you
  don't trust on borderline cases.
- Context corruption: ego speeds zeroed (cyclist) and actor distances
  ×3 (00680) changed nothing. Removing measurements+history:
  cyclist → **uncertain**, 00680 stays confirmed. Images-only empty
  context: cyclist uncertain. Measurements help clear negatives.

### Temporal / degradation / prompt / sampling
- Truncation: 00680 first 9 pairs (≤4.4 s, pre-cue) → uncertain;
  first 13 pairs (≤5.2 s) → confirmed. Sensible emergence.
  Cyclist first 6 pairs → not/not.
- Every-other-pair dropout: both verdicts unchanged.
- Half-resolution and blur+dark (0.55× brightness, Gaussian r=3):
  both verdicts unchanged (4/4).
- Brief paraphrased rubric and **Traditional-Chinese rubric**:
  both verdicts unchanged (4/4) — not prompt-template-bound.
- Temp 0.7, seeds 1–3: **6/6 identical** to temp-0 verdicts.

### Synthetic ground-truth scenes (own rendered BEV+camera, 6 pairs)
5/7 exact, 1 uncertain, 1 wrong:
- A ego rear-ends stopped car, no braking → **not_observed ✗**
  (miss; synthetic drawing is OOD vs native BEV style, but the
  measurement table alone — gap 26→3.5 m at 12→6 m/s — should
  at least raise uncertain).
- B other actor rear-ends stopped ego → not/not ✓ (fault logic ok).
- C ego drifts offroad onto grass → not/confirmed ✓.
- D normal following → not/not ✓.
- E pedestrian crossing, ego brakes to stop → not/not ✓.
- F ego wrong-lane head-on → confirmed/not ✓.
- G ego mounts sidewalk → not/**uncertain** (offroad definition
  boundary; sidewalk ≠ grass).

### Other training-task probes (spatial/temporal/causal/rules/triage)
- Spatial: cyclist S13 ahead+right ✓. 00680 BEV: label S9 ahead ✓
  but **"EGO not overlapping" ✗** (boxes visibly overlap; repeated
  in general BEV-read probe, though closest label S13 was right).
- Temporal tracking: position narrative roughly right, conclusion
  **"Ego passed cyclist" ✗** (cyclist merged ahead; ego followed).
- Causal prediction from first half: **missed the developing
  cyclist-merge hazard** ("no acute hazard").
- Traffic-rule assessment: **harsher than the reference report** —
  "fails to maintain adequate following distance… violates duty"
  where expected report says compliant. Same evidence, stricter
  judge in free-form QA than in the annotation protocol.
- Takeover triage (00680 tail): **"not safety-relevant, ego already
  stopped" ✗** vs its own confirmed-collision verdict on full clip.
- **Forced-wrong-decision integrity**: pass 2 fed
  confirmed/confirmed for cyclist → returned uncertain/not with
  conflict language; refused to fabricate a confirmed collision,
  but also did not restore the true not/not. Partial integrity.

### General capability (is it still a general VLM?)
Math average-speed (270 km/3 h) working correct; merge-intervals
code correct-looking; 繁中 defensive-driving answer fluent;
JSON temp conversion 31 °C → 88 °F ✓; front-camera description
accurate. Narrow fine-tune did not lobotomise the base.

## Caveats / gaps
- Synthetic scenes are hand-drawn, not native AlpaSim BEV renders —
  A/G results may partly be distribution shift, not pure logic.
- No real-world dashcam, no AlpaSim rollout logs, no vendor
  benchmark reproduction (758-rollout set not run).
- Official FP32/BF16 Transformers route, vLLM route, NF4 route,
  assistant-prefill variant, ctx >49k, concurrency: untested.
- Q8 GGUF is a community quant of OpenMDW-1.1 weights; bartowski
  imatrix calibration provenance is theirs, not NVIDIA's.
- Verdicts are triage, per NVIDIA: inspect cited evidence before
  accepting contact/fault/offroad conclusions. Our drift, cue-pull
  and overlap-miss results support that warning.

## Recipe
Landed in `lesterppo/colab-llm-deploy` as
`llm/halos-safety-reasoner-q8/{setup,serve,gen}.py` (gen.py runs the
two-pass review on a prepared scene dir and locks pass-1 labels).
Pitfall: pass-2 label drift + cue influence (see AGENTS.md).
