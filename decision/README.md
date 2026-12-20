# Decision models

Structured decision scorers: evidence + question in, answer +
calibrated probabilities out. Not chat models — no
`deploy.py`/`deploy_media.py` wiring (the API is
`POST /v1/decisions` / `/v1/systemone`, not OpenAI chat); run the VM-side scripts
manually via `exec_detach` + status-file polling.

| Recipe | What it does | Result |
|---|---|---|
| [aixdecision-4b](aixdecision-4b/) | aiXcoder aiXdecision-261115 (4B, Qwen3.5-4B base, Apache-2.0): predicate/choice/score decisions over code/logs/test records via repo PyTorch backend | GREEN 2026-12-15 free T4: predicate+choice 62/62, score weak (65%/37.5% exact, 92.9% within-1), ECE ~2.4–4.6%, VRAM 9,081 MiB loaded. T4 fixes in setup.py: FP16 patch, transformers==5.8.1 pin, flash-linear-attention uninstalled (96KB shared-mem kernel > T4 64KB). See [../docs/aixdecision-4b-deep-test.md](../docs/aixdecision-4b-deep-test.md) |
| [nemotron-3.5-decision-8b](nemotron-3.5-decision-8b/) | NVIDIA Nemotron 3.5 Decision 8B (8.49B, OpenMDW 1.1) community DMix Q6_K GGUF via llama.cpp `/v1/systemone` | GREEN 2026-12-20 free T4: noul 44/44, choice 47/47, score 61.3% exact/ECE 0.297 overconfident, p50 0.195s, VRAM 9,581 MiB. See [../docs/nemotron-3.5-decision-deep-test.md](../docs/nemotron-3.5-decision-deep-test.md) |
| [valen-decision-1.5-4b](valen-decision-1.5-4b/) | Valen-Decision-1.5-4B (4.55B, Apache-2.0) multimodal decision + bbox grounding, native Transformers | GREEN 2026-12-20 free T4: 392 graded, bbox IoU 0.81–0.85 hit@0.5 29/29, 0.105–0.119 s/q, VRAM 8,945 MiB. FP16-cast backbone/FP32 heads + flash_attn stub. See [../docs/valen-decision-1.5-4b-deep-test.md](../docs/valen-decision-1.5-4b-deep-test.md) |

## Run (on a Colab T4 session)

```bash
# upload decision/aixdecision-4b/{setup,serve,gen}.py, then detached:
python3 /content/setup.py   # clone + pins + weights + FP16 patch
python3 /content/serve.py   # backend on 127.0.0.1:8090, health-gated
python3 /content/gen.py     # example, or /content/gen_config.json
```

Status files: `/content/aixdecision_setup_status.json`,
`/content/aixdecision_serve_status.json`; result:
`/content/aixdecision_result.json`.
