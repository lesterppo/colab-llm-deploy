# Granite Vision 5.0 4B — deep test on Colab T4 (2026-12-02)

IBM Granite Vision 5.0 4B (3.4B LM + 0.6B vision encoder, Apache 2.0,
released 2026-11-30). Served file: community GGUF
`gwejgteheg/granite-vision-5.0-4b-GGUF`,
`granite-vision-5.0-4b-Q4_K_M.gguf` (2.0 GB) + `mmproj-model-f16.gguf`
(1.1 GB), filenames verified against the HF repo file list before
deploying. **There is no official IBM GGUF** — the official repo
(`ibm-granite/granite-vision-5.0-4b`) is BF16 safetensors only (8 GB).
**Stock llama.cpp b12669 loads the model and the mmproj first try** —
`loaded multimodal model`, no fork, no converter work. Vision stack:
SigLIP2 so400m + Q-Former + DeepStack injection into 8 LM layers.

**Setup:** account `cyc236es`, T4 15,360 MiB, llama.cpp **b12669** CUDA +
matching cudart bundle,
`llama-server --jinja -ngl 99 -fa on -c 16384 --mmproj mmproj-model-f16.gguf --port 11434`,
served by `~/workspace/granite-vision-5.0-4b/serve_vision.py` (manual
serve — the stock driver has no mmproj support; it served text-only and
its tunnel smoke test 403'd, see below). Test script:
`~/workspace/granite-vision-5.0-4b/deep_test.py`; raw results:
`~/workspace/granite-vision-5.0-4b/granite_vision_deep_results.json`;
test-image builder `make_images.py`; OCR head-to-head
`ocr_head2head.py` + `ocr_head2head.json`.
Sampling temp 0 throughout; generous max_tokens budgets.

## Results summary

| # | Area | Result |
|---|------|--------|
| A | Throughput (text) | decode **71.4 tok/s**, TTFT **0.05 s**, prefill **~1603 tok/s** @9,039 prompt tokens |
| B | Tool calling (6 scenarios) | **5/6** — single ✓, parallel-3 ✓ (see duplication note), multi-turn loop ✓, nested+enum ✓, forced `tool_choice` ✓, no-tool-needed ✗ (called a tool for a joke) |
| C | Reasoning (12 problems) | **8/12** — fails arith3 (12 vs 40), look-and-say (12112221 vs 312211), combinatorics (56 vs 54), age (6 vs 12) |
| D | Instruction following | **2/3** — strict JSON ✓, exactly-3-bullets ✓, pirate persona 3-turn ✗ (turn 2 lost the voice) |
| E | Needle-in-haystack | **2/2** — @9,782 tokens (BLUE-FALCON-7) and @12,412 tokens (RED-TIGER-42) |
| F | Multilingual (ZH) | **3/3** — ZH Q&A, ZH→EN and EN→ZH all correct |
| G | Consistency (temp 0) | identical outputs ✓ ("Canberra" twice) |
| V | Coding (spot check) | ✓ iterative Fibonacci, correct |
| H | VRAM | **5,575 MiB after load @16k** · end 5,713 MiB · ~9.6 GB headroom |
| I | Vision battery (11 items) | **9/11 as-run, 10/11 on inspection** — see below |

**Standard total: 25/31. Vision: 10/11 on inspection. Combined 35/42.**

## Vision battery detail

Ground truth was known exactly for the synthetic images (built by
`make_images.py`); IBM's bundled examples are scored qualitatively.

| # | Item | Result |
|---|------|--------|
| I1 | chart2csv, synthetic bar chart (Apples 12, Bananas 27, Cherries 8, Dates 41) | ✓ exact CSV, all 4 values |
| I2 | chart2summary, IBM chart (NJ unemployment 2017 vs 2018) | ✓ names NJ + unemployment + decrease; values read (NJ 4.6→4.1, CT 4.7→4.1, DE 4.5→3.8, NY 4.7→4.1, PA 4.9→4.3) |
| I3 | tables_html, synthetic 3×4 table | ✓ valid HTML table, every cell exact incl. $30.00/$32.40/$48.00 |
| I4 | tables_otsl, same table | ✓ valid OTSL (`<fcel>` cells, `<nl>` rows), every value exact |
| I5 | invoice extraction, synthetic (INV-2026-0042, 2026-11-15, ACME, $1,284.50) | ✓ on inspection — model returned exactly the right JSON; the harness scored it FAIL only because it looked for the string "1284.50" while the model emitted the JSON number `1284.5` (scorer artifact, not a model error) |
| I6 | invoice extraction, IBM example | ✓ plausible structured JSON (invoice 655283253, Digital River GmbH, 17-MAY-2020, total 15.85); ground truth unknown, not independently verified |
| I7 | doc QA, synthetic page: Amazon length | ✓ "6,400 kilometres" |
| I8 | doc QA, same page: lowest Manaus level 2024 | ✗ answered "12.86 metres" vs true "12.66 metres" — digit misread |
| I9 | multi-panel describe, IBM example | ✓ three side-by-side charts, IDE8 vs IRE/CTVM19 transcript status, correct framing |
| I10 | JSON-schema extraction, bar chart | ✓ valid JSON against the supplied schema, all 4 values exact |
| I11 | vision latency (warmed chart2csv) | ✓ 0.5 s wall, 1,182 prompt tokens |

Task tags (`<chart2csv>`, `<chart2summary>`, `<tables_html>`,
`<tables_otsl>`) work through the OpenAI `image_url` + text path:
llama-server renders the image as the `<__media___>` marker and the
GGUF chat template expands the tag to the canonical prompt. No special
client-side prompt engineering was needed.

## Head-to-head vs unlimited-OCR (same doc page)

Same image (`docpage.png`), same session, back-to-back. Granite did
targeted QA (1/2: length right, Manaus level misread as 12.86).
unlimited-OCR (`baidu/Unlimited-OCR`, base mode — see OOM note below)
transcribed the whole page: **word recall 0.944 (67/71 words), 9/10
planted facts**, load 29.9 s, VRAM 6,469 → 8,929 MiB, 169 gen tokens
in 6.2 s (27.3 tok/s). It also misread the same figure ("12.68" vs
"12.66") and mangled two words ("Tapajos" → "Taques", "nestleven"
merged). Two different jobs, honestly: OCR wins on full-page
transcription fidelity; Vision wins on targeted structured extraction
(chart/table/invoice JSON were exact where OCR's output is
layout-grounded `region [box]text`, not JSON, and its "convert to
markdown" prompt is ignored). The published OCR numbers on real GI
pages (mean clean-CER 0.052, word recall 0.971, 25–35 s/dense A4 page)
are consistent with this run's 0.944 recall on a synthetic page.

OOM note: the first OCR attempt in gundam mode (`crop_to_patches=True`)
died with CUDA OOM in the SAM encoder's SDPA — 2.29 GB alloc failed at
12.57 GB in use (sm_75 math-path attention, same mechanism as the
training-track needle OOMs). Base mode (`crop_to_patches=False`)
worked. The worker's single-page GREEN used PDF-rendered pages; this
synthetic 1200×1500 PNG page OOM'd in gundam — page geometry matters,
not just page count.

## Verdict vs the vendor's claims

1. **Structured extraction is the real thing — SUPPORTED on these
   items.** chart2csv, tables_html, tables_otsl and schema-JSON were
   all exact against known ground truth, including every cell value.
   This is the model's headline job and it does it.
2. **IBM's 87.4 vs 77.1 (Vision 4.1) headline — NOT VERIFIABLE here.**
   That needs IBM's benchmark (500-sample evals); this battery probes
   the same dimensions on 11 items, not their benchmark.
3. **General text capability is 3B-class — SUPPORTED, with the expected
   ceiling.** Tool 5/6, reasoning 8/12, instruction 2/3: clearly
   behind K2 Horizon 7B (10/12 reasoning) and Inkling 2 Mini (12/12)
   on the same battery. The LM is a Granite-4.1-3B derivative and it
   shows on multi-step arithmetic and the look-and-say/combinatorics
   items.
4. **Tool calling works but is non-native — SUPPORTED with a parser
   caveat.** The model emits `<tool_call>[{"name": ..., "arguments":
   {...}}]` in content; llama-server does **not** parse this into
   OpenAI `tool_calls` (raw_tool_calls null on every item). The
   harness's fallback parser scored 5/6. Any consumer must parse the
   `<tool_call>` JSON itself. Also: parallel-3 emitted each of the 3
   calls **twice** (6 calls, duplicated set) — harmless for the score
   but a real quirk; and the model over-triggers tools (called
   get_weather for a joke prompt).
5. **Long context — SUPPORTED at T4 scale.** Needles retrieved at
   9.8k/12.4k prompt tokens; 1,603 tok/s prefill. The 131K vendor
   claim was not tested (ctx capped at 16384 on T4 by design).
6. **Speed — SUPPORTED.** 71.4 tok/s decode, 0.05 s TTFT, vision
   calls 0.5–6 s warmed. The fastest of the three models probed on
   this rig (K2 34.1, Inkling 23.6 tok/s).

## Caveats

- **First-request warmup is extreme:** the first text request after
  load took 91.9 s for 46 tokens (0.5 tok/s: 70 s prompt eval + 22 s
  for 2 tokens); the very next request ran at 65 tok/s. Same for
  vision: first chart2csv took 34.8 s wall, warmed ones 0.5–5.8 s.
  Warm up before timing anything, and before any latency-sensitive
  use.
- **Community GGUF, not IBM's.** The file is a third-party conversion
  (gwejgteheg, 2026-11-30); IBM ships BF16 safetensors only. If IBM
  publishes an official GGUF, prefer it.
- **Reasoning 8/12** is the weakest of the three probed models; the
  fails are wrong answers, not loops (no runaway-reasoning behaviour
  seen here, unlike K2).
- **Tunnel:** `deploy.py` provisioned
  `https://bike-endif-indiana-agreements.trycloudflare.com` but its
  own smoke test got Cloudflare 403 from this VM's egress — the known
  datacenter block, not a model failure. All tests ran VM-side over
  localhost; the tunnel was NOT verified from a residential network.
- **Session quirk:** after the manual serve restart, `colab.py exec
  --code` stopped returning VM stdout (empty output even for `echo
  ALIVE`; `--json` returned ok:true with empty text). `exec_detach -f`
  + `logs` kept working and was used for everything after that point.
  Worth knowing if the same session is reused; a fresh session may
  not reproduce it.

## Deploy notes (how this session actually ran)

- **cyc236es, session `granite-vision-5.0`, created first try** — no
  quota failure, no account switch (Dec 2 quotas had reset).
- **Driver served text-only:** `deploy.py` reached `stage=running
  ready=True` (GGUF loaded, 3,593 MiB VRAM) and provisioned the
  tunnel, then its smoke test died on the 403 above. The driver has
  no mmproj support, so `serve_vision.py` killed the driver, downloaded
  `mmproj-model-f16.gguf` (1.1 GB), and restarted llama-server with
  `--mmproj` on the same live session — no extra session, no extra
  quota. mmproj load logged `loaded multimodal model`; VRAM 4,759 MiB
  after restart, 5,575 MiB after load per the harness (KV + vision
  cache).
- Session torn down with `deploy.py undeploy --session
  granite-vision-5.0` after the probe.

## ArXiv-lab fitness

Context: the daily run has two tracks (WORKFLOW.md §4.4–4.5). The
**agent track** builds and live-tests a paper's claim with a Python
harness: tool calling, memory, agent loops, multi-agent
orchestration, long-context handling, instruction following — and it
reads untrusted paper text, so prompt-injection resistance matters.
The **training track** runs NF4 QLoRA on a free Colab T4 (15 GB):
8–9B safetensors base, never GGUF-only, current-gen family, default
Qwen3.5-9B. This assessment is capability + format fitness, not a
training run (same shape as the earlier Sigma assessment).

### Agent track — PARTIAL (specialist sidecar, not the primary agent)

For: vision extraction is exactly what the agent track lacks today.
Chart/table/invoice JSON extraction was exact on ground truth, and
figure/table extraction from papers is a real step in several agent
harnesses (results tables, ablation tables, charts). At 71 tok/s and
5.6 GB VRAM it is cheap enough to run as a second model alongside
the primary agent, and its needle 2/2 @12.4k shows it can hold a
long paper context.
Against: as the primary agent it is the weakest of the three probed
(reasoning 8/12 vs K2 10/12, Inkling 12/12; instruction 2/3), and its
tool calls are not native OpenAI `tool_calls` — the agent harness
would need the `<tool_call>` JSON parser (written once, reusable)
and deduplication for the parallel-call doubling, plus a guard for
over-triggering on no-tool prompts. It also reads untrusted paper
text with no injection defence (that is the LLMON model's job, not
this one's).
Verdict: **PARTIAL — adopt as a figure/table extraction specialist
in agent harnesses; do not replace the primary agent (Qwen3.5-9B /
K2 7B class) with it.**

### Training track — NO FIT

For: a safetensors base exists (official BF16, Apache 2.0), so it is
not GGUF-only — the hard blocker that killed Soup + Bolt does not
apply.
Against: (a) size — 4B total (3.4B LM) is below the track's 8–9B
band; at best a 4B ablation-arm size, and the track already has a
4B general arm (Qwen3.5-4B, GREEN); (b) architecture —
`granite4_vision` needs transformers ≥5.8.1 per IBM (Colab ships
5.22.1; the load path is untested here and the 5.x line has bitten
this track before, e.g. Dory needing git main); (c) it is multimodal
— vision encoder + Q-Former + DeepStack injection — so the standard
text QLoRA path does not apply as-is; PEFT targets for the vision
stack are a separate design, not a drop-in; (d) the LM is a 3B
Granite-4.1 derivative whose text capability (8/12 reasoning) is
the weakest probed.
Verdict: **NO FIT for the training track as a default or alternate.
At most a research-only 4B multimodal arm if someone first validates
the transformers 5.8+ load + a VLM LoRA design — not a priority
while Qwen3.5-4B holds the 4B arm.**

## Operational notes (caught live this run)

- `deploy.py`'s vision describe-test is non-fatal by design
  ("deploy still OK; vision untested") — but with no mmproj the
  driver can never pass it; the manual `--mmproj` restart is the
  working path for vision recipes, same as Inkling.
- `exec_detach -f` does not take `--` arguments (CLI error); run
  scripts with their defaults or bake the args into the file.
- `colab.py download` takes positional `remote local`, not `-o`.
- The OCR gundam-mode OOM on a 1200×1500 PNG page vs the worker's
  GREEN on PDF-rendered pages: page geometry / patch count matters,
  not just page count; base mode is the fallback.
