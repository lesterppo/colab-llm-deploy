# Molmo3-4B on Colab T4 — vision batch worker (not a served model)

Batch worker for `allenai/Molmo3-4B` (Ai2, 4.88B, Apache 2.0 weights,
released 2026-12-03): spatial vision-language model for pointing, counting,
segmentation, depth ordering and chart/multi-image QA. There is no Ollama /
llama.cpp recipe and no HTTP server — `molmo_driver.py` runs the battery on
the VM and writes `/content/molmo_out/results.json` + annotated PNGs, like
the `ocr/` Unlimited-OCR worker.

Live-tested 2026-12-08: **GREEN, 12/13** — pointing dist 2.8–45.9/1000,
counting 7/7, segmentation masks visually exact, chart QA exact, multi-image
correct; only metric depth-at-point failed (−1.0 unmeasurable on a synthetic
flat scene). Peak VRAM 10,379/15,360 MiB, peak RAM 8.12 GB, load 85 s cached
(213 s first run incl. download). Full evidence:
[docs/molmo3-4b-deep-test.md](../../docs/molmo3-4b-deep-test.md).

## Route warning — BF16 only on T4

**Do not load FP16.** FP16 loads (9,300 MiB) and text QA works, but every
grounding-head call crashes
`RuntimeError: value cannot be converted to type c10::Half without overflow`.
BF16 (the native dtype) passes everything; the T4 has no BF16 tensor cores,
so decode is ~10 tok/s and a point/segment query takes ~4.5–4.9 s. INT8/NF4
were not needed (BF16 fits with ~5 GB headroom); the driver keeps them as
fallbacks behind a grounding smoke gate, in order bf16 → nf4 → int8.

Other requirements: transformers ≥ 5.2 (5.24.1 preinstalled on Colab, no
install needed), `trust_remote_code=True`, `max_crops=4`,
`attn_implementation="sdpa"`, greedy decoding.

## Run it

```bash
# 1. Session (isolated registry; PYTHONPATH is REQUIRED, see repo AGENTS.md)
cd ~/workspace/hermes-colab-cli
export PYTHONPATH="$HOME/.local/lib/python3.12/site-packages"
python3 colab.py new -s molmo3-test --gpu T4 --registry-file <workdir>/registry.json --json

# 2. Launch detached (driver builds its own synthetic test images with
#    exact ground truth; no uploads needed)
python3 colab.py exec_detach -s molmo3-test --registry-file <workdir>/registry.json \
  -f ~/workspace/colab-llm-deploy/vision/molmo3-4b/molmo_driver.py

# 3. Poll status, then download results
python3 colab.py download -s molmo3-test --registry-file <workdir>/registry.json \
  /content/molmo_status.json molmo_status.json   # stage: done when finished
python3 colab.py download -s molmo3-test --registry-file <workdir>/registry.json \
  /content/molmo_out/results.json results.json

# 4. Teardown when done — never leave sessions running
python3 colab.py stop -s molmo3-test --registry-file <workdir>/registry.json
```

Registry pitfall (hit live 2026-12-08): `status`/`sessions`/`recover` prune
isolated registries under a different active account — route every call
through the same account/registry pairing used at `new` time.

## Limits

- Specialist spatial sidecar, not a general agent — tool use / computer use
  are out of scope per the model card.
- Metric depth-at-point returned −1.0 (unmeasurable) on the synthetic scene;
  untested on real photos. Depth *ordering* was correct.
- BF16-only on T4 means slow decode; budget ~5 s per grounding query,
  ~15 s for a 156-token photo description.
- Some training data is restricted to academic/non-commercial research
  (weights themselves are Apache 2.0) — check before product use.
