# Qwen4-35B-A3B Compact via Strata — LLM worker (manual VM-side)

Qwen4-35B-A3B MoE (35B total / ~3B active, Apache-2.0) Compact pack from
`strata-engine/Qwen4-35B-A3B-Strata`, served by Strata Terminal (MIT).
**GREEN on free T4 2026-12-23** (cyc236es). OpenAI- + Anthropic-compatible
endpoint `http://127.0.0.1:18080`, model id `qwen4-35b-a3b-compact`, ctx 32768.

## Run it (Colab T4 session, upload scripts, exec_detach each)

```bash
python3 /content/setup.py   # Strata Terminal installer (~10 s)
python3 /content/serve.py   # first run: ~27 GB download + convert, ~17 min; warm ~110 s
python3 /content/gen.py "your prompt"
```

## Load-bearing rules / pitfalls

- **Port 8080 is Colab's own** (node app): strata launch fails rc 6 *after*
  the full download+convert. Use 18080.
- **`--family qwen4-35b-a3b` mandatory**: `--model Compact` alone resolves
  to NemoChonk-Nano-95B Compact (38 GB). Verify with `--plan --output json`.
- **Force `--ple q4`**: Q8 PLE is 21.76 GB, cannot fit 12 GiB RAM.
  Q4 PLE 11.52 GB is mmap/direct-IO; serve RSS ~6.5-6.9 GB, RAM used ~8.4 GiB.
- Compact on disk is the **v3 file 15.26 GB** (card says 11.49 GB);
  setup converts `.strata` -> `Compact.gguf` 3.4 GB + `pack/dense.bin` 1.8 GB,
  total Strata-data ~32 GB, disk 113 GB fine. Vision file (0.89 GB) is
  downloaded even with `--vision off`.
- Engine picked: `q4_lite` 0.1.89 **cuda13** package (driver 580.82.07,
  sm_75 T4 works). Terminal 0.1.92 / strata 0.2.40 (>= 0.2.26 required).
- **Thinking**: `--thinking off` at launch for graded/exact work; per-request
  on via `chat_template_kwargs: {"enable_thinking": true}` or
  `reasoning_effort` (both proven, reasoning_tokens reported). Vendor
  sampling: thinking T1.0/top_p0.95/top_k20; non-thinking T0.7/top_p0.80/
  presence_penalty1.5.
- `--parallel 1`: concurrent requests queue serially (x4 wall 17.1 s,
  staggered completions). Bad model name is ignored (200, served model);
  malformed messages -> 400.
- MTP auto loads spec-3 drafter. `--mtp off` relaunch still showed
  `--mtp ... --spec 3` in engine args; A/B inconclusive (see below).
  Temp-0 identical within a server instance (3/3); across relaunch the
  256-token essay diverged after 82 chars (no `--deterministic` used).
- Vision: relaunch `--vision cpu` (file already on disk), 3/3 synthetic
  (OCR, count, chart), slow: 11-23 s/image on 2 vCPU.

## Measured (2026-12-23, free T4 15,360 MiB, 12 GiB RAM, 2 vCPU AVX2)

First setup 1,028 s (download ~27 GB at ~50 MB/s + convert) then port
failure; warm launch 110.5 s, vision+MTP-off relaunch 128.6 s.
VRAM 14,137 MiB steady (14,181-14,261 under load), RAM used ~8.4 GiB.
Decode: 27.8 tok/s short (512 tok), 21.0 tok/s at 2.8k ctx (256 tok),
12.6 tok/s end-to-end at 11.9k ctx (incl. prefill). Prefill ~2,832 tok
prompt answered in 4.29 s total (~900 tok/s est.). TTFT stream 0.66 s.
Needle exact at ~5.7k and ~16k prompt tokens (8.0 s / 18.2 s).

Battery 46/48 exact-graded (temp 0, thinking off): arithmetic 7/8,
logic 5/6, coding 6/6 executed asserts, tools 4/4, JSON 4/4,
instruction 5/5, Traditional Chinese/Cantonese 6/6, knowledge 5/5,
summarization 2/2, needle 2/2. Fails: sqrt(2025)+cbrt(729) answered
72 (45+9 slip); day-after-tomorrow off by one. Stability 20/20,
VRAM flat 14,181 MiB before/after. Anthropic `/v1/messages` OK,
SSE streaming OK. Vision 3/3.

Vendor quality (labelled vendor, 36 prompts vs BF16): Compact same
next-token 89.3%, KL 0.213; Balanced 96.8% / 0.027. Compact drift is
visible in arithmetic slips. Untested: Balanced/Ultra packs, Loop
add-on, `--deterministic`, parallel>1, ctx>32k, tune.
Wrapper adapted from proven drivers, **not re-run as a wrapper**.
