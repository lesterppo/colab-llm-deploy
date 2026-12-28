# Qwen3.8-27B dense UD-IQ3_XXS + mmproj + MTP drafter — free Colab T4

**Verdict: GREEN** (deep-tested 2026-12-28 on a real free T4, Tesla T4 15,360 MiB,
cc 7.5, 12.7 GB RAM, account kyu110110; session torn down and verified absent).

Model: `unsloth/Qwen3.8-27B-GGUF` — `Qwen3.8-27B-UD-IQ3_XXS.gguf` (10,934,860,704 B,
10.18 GiB) + `mmproj-F16.gguf` (927,607,488 B) + `MTP/mtp-Qwen3.8-27B-Q4_0.gguf`
(1,369,590,656 B). Licence: **Apache-2.0** (base Qwen/Qwen3.8-27B; corroborated on
the HF card metadata 2026-12-28). Runtime: llama.cpp **b13598** prebuilt
(cuda-12.8), `-ngl 99 -fa on -ctk/-ctv q8_0 --jinja --load-mode mmap
--lazy-mode on --parallel 1 --cache-ram 1024 --reasoning off -b 2048 -ub 512`.
MTP: `-md /content/mtp.gguf --spec-type draft-mtp --spec-draft-ngl 99`
(`--spec-draft-n-max` default 3).

## Run

1. `python3 setup.py` — hw probe, llama.cpp b13598, HEAD-verifies the three files,
   parallel-range downloads to `/content/{model,mmproj,mtp}.gguf` (measured:
   model 52.9 s, mmproj 5.5 s, mtp 8.8 s; whole setup 92.2 s).
2. `python3 serve.py 32768 mtp` — recommended rung (32k + MTP). Omit `mtp` for
   MTP-off; ctx is argv[1]. Writes `/content/serve_<tag>.json` after
   warm-up + smoke + fixed 256-token gen x2 + TTFT.
3. `python3 gen.py "prompt" [max_tokens] [think]`

Note: `serve.py` is the deep-test driver adapted with argv ctx/mtp; it was not
re-run as a wrapper on a fresh box (the baked per-rung drivers it came from were).

## Deep-test results (2026-12-28)

Battery (51 exact-graded items, temp 0, thinking off, ctx 16384, MTP off):
**50/51** — coding 6/6, gui 6/6, instruction 4/4, json 2/2, logic 3/3,
math 4/5 (pct item answered 800), multiturn 3/3, needle 2/2 (7k + 14k exact),
stability 2/2 (20/20 short, long-gen 693 words max-8gram-repeat 1,
8.76 tok/s), tools 8/8, vision 4/4, zh 6/6.
Needle @31,297 prompt tokens exact (HARBOR-5517), prefill 246 tok/s,
long-ctx decode 7.07 tok/s. Thinking-on spot check 2/2 (sqrt/cbrt = 54 with
reasoning; parallel Tokyo+London tool calls).

### MTP cliff ladder (fixed 256-token counting gen x2, temp 0)

| Rung | Load s | Peak VRAM MiB | Decode tok/s | Notes |
|---|---|---|---|---|
| off16k | 147.1 | 12,055 | 6.47 / 8.77 | first-ever load; warm-up wall 218.6 s (lazy paging), steady ~8.8 |
| on16k | 75.1 | 13,285 | 20.83 / 20.50 | draft acceptance 0.990 (counting) |
| off32k | 60.1 | 12,679 | 8.67 / 8.69 | needle32 + supp run on this server |
| on32k | 69.1–78.1 | 13,973 | 20.63–21.29 / 20.24–20.87 | two runs; recommended rung |
| off64k | 69.1 | 13,927 | 8.72 / 8.66 | |
| on64k | 69.1 | 14,899 loaded | — | **CLIFF**: healthy, then CUDA OOM allocating 248.10 MiB graph buffer on first request; server crashed (RemoteDisconnected) |

MTP cost: +1,230 MiB VRAM at 16k, +1,294 MiB at 32k. No CPU layer eviction on
any rung (GPU util 95–100% during gen; no offload lines in server logs).
TTFT ~0.43–0.45 s every rung. Smoke 17*24=408 every rung.

MTP acceptance is workload-dependent (on32k, 256-token gens): counting
0.990 → 20.6–21.3 tok/s (+~140% vs off 8.7); code 0.746 → 16.39 tok/s
(+88%); zh prose 0.461 → 12.36 tok/s (+42%); EN prose 0.421 → 11.72 tok/s
(+35%). Quote the prose/code numbers, not the counting number.

## Pitfalls

- **on64k OOMs**: MTP + 64k q8 KV loads (14,899/15,360 MiB) but the first
  graph allocation (248 MiB) fails and kills the server. Cap MTP at 32k ctx
  on a 15,360 MiB T4 (or drop mmproj / shrink KV quant — untested here).
- **First warm-up is minutes**: lazy-mode + mmap pages 10.2 GiB in on first
  use — 218.6 s warm-up wall on the cold box, 45.9 s on the next rung,
  ~2 s once page cache is warm. Budget it; do not mistake it for a hang
  (GPU util rises to 99% and decode settles ~8.8 tok/s MTP-off).
- Dense 27B at IQ3_XXS decodes ~8.7 tok/s MTP-off on T4 — roughly 5x slower
  than the Qwen4-35B-A3B MoE KLX2-IQ2_XXS (44.5 tok/s, 49/51, 12,367 MiB
  @16k, needle @31,308) at similar VRAM, but scores 50/51 vs 49/51 and MTP
  closes much of the speed gap on code.
- `blk.64.*` / `nextn.*` "unused tensor" warnings MTP-off are expected
  (the MTP head lives in the main GGUF; the drafter file is separate).
- Qwen-VL grounding wants `--image-min-tokens 1024` (server warning);
  vision/GUI battery passed without it.

## Gaps

Video input untested; image-min-tokens grounding untested; ctx >64k
untested; MTP at 64k without mmproj / with smaller KV quant untested;
sampling (non-temp-0) behaviour untested; battery is synthetic exact-graded
items, not a vendor benchmark.
