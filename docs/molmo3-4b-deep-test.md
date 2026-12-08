# Molmo3-4B — deep test on Colab T4 (2026-12-08)

Ai2 Molmo3-4B (4.88B, Apache 2.0 weights, released 2026-12-03; some
training data restricted to academic/non-commercial research). Batch
worker `vision/molmo3-4b/molmo_driver.py` — not a served model.
transformers 5.24.1 preinstalled, `trust_remote_code=True`, `max_crops=4`,
greedy decoding. Synthetic scenes with exact ground truth (shapes / apples /
depth / chart) + skimage coffee photo.

**Verdict: GREEN on the BF16 route, 12/13.** Peak VRAM
**10,379/15,360 MiB**, peak RAM 8.12 GB, load 85 s cached (213 s first run
incl. download).

## Route finding — FP16 breaks the grounding heads

FP16 loads (9,300 MiB) and text QA works, but every grounding-head call
crashes `RuntimeError: value cannot be converted to type c10::Half without
overflow`. BF16 (native dtype) passes everything. The T4 has no BF16 tensor
cores, so decode is ~10 tok/s: point/segment query ~4.5–4.9 s, counting
7.0 s, chart QA 9.1 s, multi-image 14.9 s, 156-token photo description
15.0 s. INT8/NF4 not needed (BF16 fits with ~5 GB headroom); driver fallback
order bf16 → nf4 → int8 behind a grounding smoke gate.

## Samples (BF16, verbatim answers)

| Test | Prompt | Answer | GT / score | Time |
|------|--------|--------|------------|------|
| live QA | Describe this image briefly. How many shapes are there? | "There are five shapes in the image." | 5 ✓ | 4.3 s |
| point | Point to the red circle. | (188, 253)/1000, conf 0.9998 | GT (188,250), dist 2.8 ✓ | 4.5 s |
| point | Point to the blue square. | (813, 236)/1000, conf 0.9998 | GT (812,233), dist 3.4 ✓ | 4.6 s |
| point | Point to the green triangle. | (503, 579)/1000, conf 0.9989 | GT (500,533), dist 45.9, on-triangle ✓ | 4.8 s |
| count | Point to every apple…, how many in total? | "Counting the apple shows a total of 7." + 7 points | 7/7 GT matched ✓ | 7.0 s |
| depth order | Which ball is closest… which farthest? Colours. | "Red, orange" | near red, far orange ✓ (terse) | 4.1 s |
| depth at points | What is the depth of these points, in metres? | 3 points_3d, depth **−1.0** each | ✗ unmeasurable on synthetic flat scene | 5.6 s |
| segment | Segment the green triangle. | mask 10,191 px, conf 0.9985 | visually exact ✓ | 4.6 s |
| segment | Segment the coffee cup. | mask 50,072 px, conf 0.9984 | cup only, not saucer/spoon ✓ | 4.9 s |
| point (real) | Point to the spoon. | (366.8, 281.5) px, conf 0.9987 | matches model-card example ✓ | 4.8 s |
| real-photo QA | Describe this photo… | "The photo shows a small red coffee cup with a white interior sitting on a matching red saucer…" (156 tok) | all objects correct ✓ | 15.0 s |
| chart QA | Title? Highest quarter + value? List all four. | "Quarterly Sales (units)… Q4, 95 units… Q1: 40, Q2: 75, Q3: 55, Q4: 95" | exact ✓ | 9.1 s |
| multi-image | Which image has more objects? How many in each? | "…the second image has more objects with seven apples, while the first image has five shapes." | 7 vs 5 ✓ | 14.9 s |

## Caveats

- Metric depth returned −1.0 (unmeasurable) on the synthetic scene —
  untested on a real photo; depth *ordering* was correct.
- BF16-only on T4 means slow decode; budget ~5 s per grounding query.
- Specialist spatial sidecar, not a general agent (tool use out of scope
  per model card). ArXiv-lab fit: spatial/grounding/segmentation papers.
