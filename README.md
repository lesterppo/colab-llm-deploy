# colab-llm-deploy

One-shot model deployment on Google Colab GPUs. Give it a GPU session, get
back a result — an OpenAI-compatible LLM endpoint, a generated image, or a
generated video — then tear it down when you're done.

| Modality | Entry point | What it does |
|---|---|---|
| LLM | `python3 deploy.py deploy --model auto` | Serves an Ollama/vLLM model behind a public Cloudflare-tunnel URL |
| Image | `python3 deploy_media.py generate --kind image --model flux2-klein --prompt "..."` | Text-to-image PNG (FLUX.2-klein-4B, FLUX 3 Image Klein, Ideogram 4.6 Dev, HiDream-I1 17B) |
| Video | `python3 deploy_media.py generate --kind video --model ltx23 --prompt "..."` | Text-to-video MP4 (LTX-2.3 22B); `--model ltx23-chain` for longer chained videos; `--model minimax-h3` for MiniMax H3 33B 4-step INT8 with native audio (640x960, ~5s, GREEN 2026-11-11); `--model wan22-5b` for Wan 2.2 TI2V-5B fp16, T2V+I2V, silent (832x480, ~3.4s, GREEN 2026-11-12) |
| Audio | `python3 deploy_media.py generate --kind audio --model chatterbox --text1 "..."` | TTS + voice cloning (Chatterbox, LongCat-AudioDiT2), TTS/ASR/S2S (LFM3-Audio-2B), lyrics-to-song (YuE2-3B, MiniMax Music 3) |
| Music | `python3 deploy_media.py generate --kind music --model ace-music-flash --caption "..." --lyrics-file lyrics.txt` | Lyrics-to-song audio (ACE Music v1 Flash full-song GREEN 2026-12-13, YuE2-3B, MiniMax Music 3 INT8) |
| Web agent | `vision/molmoweb2-4b/gen.py` on the VM (manual) | Screenshot+task → computer_use action (MolmoWeb2-4B GREEN 2026-12-18, grounding 32/32 synthetic) |
| 3D-as-code | `3d/dust-4b/gen.py` + `execute.py` on the VM (manual) | Text/photo → Sand3D program → GLB (Dust-4B GREEN 2026-12-18, 9/9 ran; **weights CC BY-NC 4.0, research only**) |
| Document parse | `ocr/granite-docling-v2-2b/gen.py` on the VM (manual) | Page image → DocLang + Markdown, tables/formulas/bboxes (Granite Docling V2 2B GREEN 2026-12-18, table 21/21 cells; **FP32/BF16 only — FP16 overflows on T4**) |
| Decision | `decision/{aixdecision-4b,nemotron-3.5-decision-8b,valen-decision-1.5-4b}/` on the VM (manual) | Predicate/choice/score probabilities (aiXdecision-4B GREEN 2026-12-15 62/62; Nemotron 3.5 Decision GGUF GREEN 2026-12-20 noul/choice perfect, score overconfident; Valen-1.5-4B multimodal+bbox GREEN 2026-12-20 IoU 0.81–0.85) |
| Agentic LLM | `llm/muse-glimmer-1.5-30b-iq3/{setup,serve,gen}.py` on the VM (manual) | Muse Glimmer 1.5 30B IQ3_M text-only (GREEN 2026-12-20, tools 12/12, 6.42 tok/s; **max_tokens>=512 or empty content**) |
| Forecasting | `forecast/chronos-3-large/gen.py` on the VM (manual) | Probabilistic time-series forecast, 103 quantiles + covariates (Chronos-3-large GREEN 2026-12-18, calibrated intervals, weak direction; **`cross_learning=False` mandatory**) |
| Translation | `translation/hy-mt3-1.8b/gen.py` on the VM (manual) | Dedicated MT 102 languages incl. Cantonese (Hy-MT3-1.8B GREEN 2026-12-18, 80 tok/s, HK->EN chrF++ 69.9; weak medical EN->zh) |
| Video understanding | `vision/wemm-video-2b/gen.py` on the VM (manual) | Video+audio QA/transcription (WeMM-Video-2B GREEN 2026-12-18, 18/20, WER 0.0; transformers==5.2.0 pin + BF16 cast) |
| Image->SVG | `svg/unlimited-svg/gen.py` on the VM (manual) | Editable SVG program with named layers/text (Unlimited-SVG GREEN 2026-12-18, valid XML 7/7, SSIM up to 0.992) |
| Cantonese ASR | `asr/buzzasr-cantonese/gen.py` on the VM (manual) | Cantonese speech → Traditional text (BuzzASR/cantonese GREEN 2026-12-19, CER 8.0% Yue TTS / 13.0% FLEURS yue n=15, RTF 0.174; **no `language=` arg, VAD-gate silence**) |
| Local CPU ASR | `asr/tstt/gen.py` (no GPU/Colab) | English + 14-lang ASR on CPU (tstt GREEN 2026-12-28, Accurate WER 2.40/3.80% RTF 0.0146, Cohere Nano 1.97/2.79% RTF 0.055; **VAD-gate Cohere silence, Cantonese unsupported**) |
| Embeddings | `embedding/konan-embedding-21/gen.py` on the VM (manual) | EN/繁中 text + page-image embeddings (Konan-Embedding-21 GREEN 2026-12-19, R@1 1.000 own corpus; **`query:`/`passage:` prompts mandatory, chunk ≤4-5k tokens**) |
| Swarm LLM | `swarm/smolswarm-9b/gen.py` on the VM (manual) | 4-agent board-vote math solving (SmolSwarm-9B Q8_0 GREEN 2026-12-19, swarm 11/16 vs solo 10/16 own AIME-style at 5.58x tokens; truncation-prone) |
| 3D Gaussians | `3d/geogsplat/gen.py` on the VM (manual) | Posed views → 65,536 Gaussians + PLY (GeoGSplat GREEN 2026-12-19, PSNR 16.8-32.5 bundled; **fp16 autocast patch, BF16 OOMs T4, first-render JIT ~12 min**) |
| 3D | `python3 3d/brush-lighthouse/deploy_brush.py` | Trains a lighthouse-island Gaussian splat with Brush 0.3.0 (30,000 steps, ~6 min train, mean val PSNR 18.59 dB); `3d/viewer/build_standalone.py` builds the phone-proof standalone viewer for any splat |

> **Status: live-tested on free Colab T4s.**
> LLMs (2026-10-04): Qwen2.5-7B/14B, Gemma 4 12B, Qwen3.5 9B, MiMo-V2.6 9B —
> all deployed, served through tunnels, smoke-tested, torn down.
> RaDaR-32B (2026-12-10/11): 32B rare-disease reasoning LLM at Q3_K_S
> GGUF (13.40 GiB, ctx 8192, q8_0 KV) on a free T4 — GREEN, ~5.8 tok/s
> (~10–15 min/case, batch tool); harder/Chinese/paediatric vignettes and
> common-disease negative controls all rank-1, dominant failure is
> reasoning-loop truncation, mitigated by top-5 prompt + anti-loop
> sampling (see `recommended_request` in models.json and
> [docs/radar-32b-deep-test.md](docs/radar-32b-deep-test.md)).
> Images (2026-10-04/05): FLUX.2-klein-4B (~70s per 1024px image),
> HiDream-I1 17B Q4 (tight but workable).
> Video (2026-10-05): LTX-2.3 22B Q3 (576x320 49f in ~7 min; 5-clip chain =
> ~10.2s in ~38 min).
> Video (2026-11-11): MiniMax H3 33B 4-step INT8 (640x960 124f in 1,979s,
> peak VRAM 14,619/15,360 MB, free T4 kyu009009; MP4 verified 5.17s with
> AAC 32kHz stereo audio). ~700MB VRAM headroom; 1MP/longer untested.
> Audio (2026-10-05): Chatterbox TTS + zero-shot voice cloning, YuE2-3B
> lyrics-to-song (40s in ~4 min), MiniMax Music 3 INT8 repack (30s in ~5 min).
> 3D (2026-11-04): Brush lighthouse splat, 30,000 steps in ~6 min on a
> free T4, mean val PSNR 18.59 dB. Zanjic island monastery the same
> evening: Brush training foggy at 12.98 dB, so the shipped viewer uses
> the procedural reconstruction (up to 327,377 points) via the
> standalone viewer builder in [3d/viewer/](3d/viewer/).
> See [AGENTS.md](AGENTS.md), [image/](image/), [video/](video/),
> [audio/](audio/), [3d/](3d/) for the full test matrix and pitfalls.

## Architecture

Two halves, split at the Colab session boundary:

```
Host (your machine / agent)                 Colab VM (T4/L4/A100)
┌─────────────────────────┐                 ┌──────────────────────────────┐
│ hermes-colab-cli        │                 │ deploy_llm.py (this repo)    │
│  new -s llm --gpu T4    │── upload ──▶    │  1. tier check (nvidia-smi)    │
│  upload deploy_config   │                 │  2. pinned installs           │
│  exec_detach -f         │── run ────▶     │  3. tunnel egress preflight    │
│    deploy_llm.py        │                 │  4. model acquire (ollama      │
│  poll deploy_status     │◀── status ──    │     pull / HF cache warm)      │
│    .json                │                 │  5. serve (health-gated)      │
│  tunnel_discover        │◀── URL ────     │  6. cloudflared + watchdog     │
└─────────────────────────┘                 └──────────────────────────────┘
```

The host side is orchestration only — it uses
[lesterppo/hermes-colab-cli](https://github.com/lesterppo/hermes-colab-cli)
primitives (`new`, `exec_detach`, `tunnel_discover`) and holds no deployment
logic of its own. All VM-side logic lives in `deploy_llm.py` (stdlib only,
single file).

Patterns here are reimplemented from lessons learned, informed by
[yixuanw99/colab-llm-station](https://github.com/yixuanw99/colab-llm-station)
(dual-engine/tunnel matrix, idempotent version-locked bootstrap),
[enescingoz/colab-llm](https://github.com/enescingoz/colab-llm) (minimal
Ollama + Cloudflare flow), and
[galinilin/docgemma-app](https://github.com/galinilin/docgemma-app) (tunnel
egress preflight, health-gated readiness). No code was copied from them.

## Quickstart

One command does the whole flow (provision → upload → launch → poll →
tunnel → smoke test):

```bash
python3 deploy.py deploy --model qwen2.5-7b-q4
python3 deploy.py status --session llm-qwen2-5-7b-q4
python3 deploy.py undeploy --session llm-qwen2-5-7b-q4
```

Manual step-by-step (same thing `deploy.py` automates):

```bash
# 1. Provision a T4 (hermes-colab-cli must be installed + authed)
python3 colab.py new -s llmdeploy --gpu T4

# 2. Write the deploy config
cat > /tmp/deploy_config.json <<'EOF'
{"backend": "ollama", "model": "qwen2.5-7b-q4", "port": 8000}
EOF
python3 colab.py upload -s llmdeploy /tmp/deploy_config.json /content/deploy_config.json
python3 colab.py upload -s llmdeploy models.json /content/models.json

# 3. Launch the driver (detached — returns immediately)
python3 colab.py exec_detach -s llmdeploy -f deploy_llm.py --log /content/deploy_llm.log

# 4. Poll stage status (machine-readable; exec_detach has no failure signal)
python3 colab.py exec -s llmdeploy --code \
  "import json; print(json.load(open('/content/deploy_status.json'))['stage'])"

# 5. Grab the public URL (auto-discovered from the VM)
python3 colab.py tunnel_discover -s llmdeploy

# 6. Use it like any OpenAI-compatible endpoint
curl $(python3 colab.py tunnel get -s llmdeploy)/v1/models

# 7. Tear down explicitly (halts compute-unit billing immediately)
python3 colab.py exec -s llmdeploy --code \
  "import google.colab.runtime as r; r.unassign()"   # then: colab.py stop -s llmdeploy
```

`hf_token` goes in `deploy_config.json` only (never a CLI arg, never logged).
It warms the HF cache for gated/rate-limited repos before serving.

## Model catalog (`models.json`)

| key | backend | params | quant | VRAM | tier |
|---|---|---|---|---|---|
| `qwen2.5-7b-q4` | Ollama | 7B | GGUF Q4_K_M | ~6 GB | T4-ok (default recipe) |
| `llama3.1-8b-q4` | Ollama | 8B | GGUF Q4_K_M | ~7 GB | T4-ok |
| `deepseek-coder-6.7b-q4` | Ollama | 6.7B | GGUF Q4_K_M | ~5.5 GB | T4-ok |
| `qwen2.5-7b-awq` | vLLM | 7B | AWQ | ~9 GB | T4-tight (A100 preferred) |
| `phi4-14b-q4` | Ollama | 14B | GGUF Q4_K_M | ~12 GB | ≥24 GB (L4/A10G — not T4) |
| `saluki-27b-iq2` | llama.cpp | 27B | GGUF IQ2-mix | ~9 GB | T4-ok (tool calling verified) |
| `radar-32b-q3` | llama.cpp | 32B | GGUF Q3_K_S | ~14.9 GB | T4-tight (rare-disease dx; ctx 8192, q8_0 KV, single slot) |
| `occ-4b-q8` | llama.cpp | 4.7B | GGUF Q8_0 | ~6.1 GB | T4-ok (tool-use agent; forced tool_choice ignored) |
| `nanbeige43-3b-q8` | llama.cpp | 4.2B | GGUF Q8_0 | ~7.1 GB | T4-ok (looped agent; ctx 32768, q8_0 KV; tools 5/6, reasoning 8/8) |
| `zaya15-8b-q4` | llama.cpp | 9.5B (1.3B active) | GGUF Q4_K_M | ~6.3 GB | T4-ok (~73 tok/s; **tool calls mostly unparsed — no agent loops**) |
| `minicpm5-15b-a25b-q4` | llama.cpp b12847 | 15B (2.5B active) | GGUF Q4_K_M | ~9.8 GB | T4-ok (ctx 32768; ~90 tok/s; tools 11/12 thinking-on) |

The driver refuses to load an unquantized 27B+ model on a <30GB GPU instead of
OOMing silently, and caps vLLM `--max-model-len` at 4096 on the T4 tier
(activations OOM, not weights). vLLM runs `--gpu-memory-utilization 0.90`
with **bf16** compute — fp16 crashes `clip_grad_norm` on T4.

## Colab constraints (design around them, not against them)

- **~90-minute idle timeout, 24h max.** Free sessions get reclaimed (often in
  30–60 min in the evening). The driver is idempotent: every run
  verify-or-installs pinned versions, so a fresh VM converges cheaply.
- **Tunnel egress can be blocked.** A 30-second dummy-port tunnel test runs
  *before* any weight download — cheap insurance against a 10-minute
  download to nowhere.
- **Tunnel URL changes on restart.** The watchdog restarts dead cloudflared
  and rewrites `/content/api_url.txt`; re-run `tunnel_discover`.
- **Server death is fatal.** If the backend process dies, the driver writes a
  `fatal` stage with a log tail and exits — the orchestrator redeploys from
  scratch rather than limping on.
- **Proxy/session tokens expire (~1h).** For deploys that must survive hours,
  run a host-side keepalive alongside (see hermes-colab-cli examples).

## Colab T4 pitfalls baked in

From the hermes-colab-cli playbook: `pip uninstall -y torchao` after installs
(Colab's torchao 0.10 breaks peft), `cloudflared --metrics 0.0.0.0:0`
(multi-instance port conflict), `OLLAMA_KEEP_ALIVE=-1` (weights stay in
VRAM), transformers `<5.0`, and the HTTP 411 empty-body POST fix (host side,
in hermes-colab-cli's patch script).

## Files

- `deploy_llm.py` — the VM driver (stdlib only).
- `models.json` — recipe catalog: backend, quant, VRAM, context, notes.
- `versions.env` — pinned component versions.
- `LICENSE`, `.gitignore`.

## License

MIT — see LICENSE.
