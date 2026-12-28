# Leg 2 — Official Qwen/Qwen4-35B-A3B via stock llama.cpp, KarLexAI KLX2-IQ2_XXS

**Verdict: GREEN** — serves on free T4 with vision, battery 49/51, needle exact at 31.3k, stable.
One named miss vs brief: **no MTP head in this file** (`--spec-type draft-mtp` fails to load:
"model doesn't contain MTP layers"), so no MTP speedup on this route.

Date: 2026-12-28. Account kyu008008, session qwen-leg2, isolated registry.
Execution-risk approval on record (Peter, 2026-12-28 14:39 HKT, plain words):
"any leg that hits an execution-risk flag is approved by me. Do not block".
No flag fired on this leg.

## Artifact verified on box (HF API file list, results/repo_files.json)
- Repo `KarLexAI/Qwen4-35B-A3B-GGUF`, 13 files. Target exact:
  `Qwen4-35B-A3B-KLX2-IQ2_XXS.gguf` = 22,909,988,160 B (22.91 GB), download 122.6 s (8-stream range).
- mmproj exists: `mmproj-Qwen4-35B-A3B-BF16.gguf` = 902,822,368 B, download 4.9 s.
- Licence Apache-2.0 (base Qwen/Qwen4-35B-A3B; repo ships LICENSE/NOTICE).
- Vendor claim (not re-measured): KL divergence 0.162, GPU weights 11.09 GB.

## Hardware (verified on box)
Tesla T4, 15,360 MiB, compute_cap 7.5, driver 580.82.07; RAM 12.7 GB; 2 CPUs; disk 113 GB.
llama.cpp b13598 prebuilt ubuntu-cuda-12.8 (Venus-proven route).
Serve flags: `--mmproj … -ngl 99 -fa on -ctk q8_0 -ctv q8_0 --jinja --load-mode mmap
--lazy-mode on -ot per_layer_token_embd=CPU --parallel 1 --cache-ram 1024 --reasoning off
-b 2048 -ub 512`, port 18080. GPU confirmed doing work (VRAM + tok/s together).

## Numbers
| Metric | ctx 16384 | ctx 32768 |
|---|---|---|
| Load to healthy | 183.2 s (cold) | 51.1 s (warm page cache) |
| Warm-up first prompt (PLE page-in) | **154.1 s** (prompt_ms 153.6 s) | 1.38 s (cached) |
| VRAM loaded / after smoke | 12,267 / **12,367 MiB** | 12,523 / **12,623 MiB** |
| Decode short (230 tok) | **44.5 tok/s** | 44.6 tok/s |
| Decode @8,290-tok prompt | 47.8 tok/s | 47.8 tok/s |
| Prefill @8.3k prompt | 915 tok/s | 919 tok/s |
| TTFT warm (stream) | 0.42 s | 0.32 s |
| RAM used after smoke | 3,196 MB (9.8 GB page cache) | — |

- Needle @ ctx32768: exact `HARBOR-5517` at 31,308 prompt tokens; prefill 887 tok/s
  (26.5 s for 23,534 uncached tok); decode with 31.3k context resident **45.1 tok/s**;
  VRAM flat 12,623 MiB. (results/needle32.json)
- Long-gen stability: 779 words, max 8-gram repeat 1, decode 39.0 tok/s; 20/20 short exact.

## Battery (ctx16384, temp 0, thinking off, exact-graded, Venus-identical shape)
**49/51.** math 5/5, logic 3/3, coding 5/6, tools 8/8, json 2/2, instruction 3/4,
zh 6/6, vision 4/4, gui 6/6, multiturn 3/3, needle 2/2 (7.3k + 14.6k), stability 2/2.
Fails: coding merge_intervals (edge case), instruction no_letter_e ("purred" has an e).
Vision on GPU via BF16 mmproj: OCR `KLX2-7319` exact, count/chart/shape all pass,
GUI grounding 6/6 incl. Cantonese prompt. Samples: samples/sample_vision_ocr_code.png,
samples/sample_gui_click_submit.png (synthetic PIL).
Thinking-on spot checks (supp.json): sqrt+cbrt = 54 with reasoning, parallel tool calls 2,
agent tool→umbrella follow-up correct.

## MTP A/B — NOT AVAILABLE on this file
`--spec-type draft-mtp --spec-draft-n-max 2` (b13598 supports the flag): server exits rc=1,
"MTP requested but model doesn't contain MTP layers" (results/serve_16384_mtp.json).
The KLX2-IQ2_XXS GGUF as published carries no `blk.40.*` MTP head, contrary to the brief's
expectation. No embedded-MTP alternative exists to enable.

## Optional pi-adapted LoRA A/B (done, core banked first)
`harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF` /
`Qwen4-35B-A3B-pi-adapted-lora-F16.gguf` = 13,768,288 B, Apache-2.0, served `--lora`
(ctx16384, healthy, VRAM 12,393 MiB, decode short 42.4 tok/s).
8 coding/agent items, temp 0 (effort levels not exposed by template kwargs used;
thinking on/off instead):
| | no-think | think |
|---|---|---|
| Base | 7/8, 846 tok, 120.9 tok/solved | 8/8, 2,602 tok, 325.2 tok/solved |
| +LoRA | 7/8, 817 tok, 116.7 tok/solved | 8/8, 3,287 tok, 410.9 tok/solved |
Same single fail (merge_intervals, no-think) both arms. **LoRA buys nothing here**:
−3% tokens no-think, +26% tokens think, no extra solves. (results/lora_items_*.json)

## Explicit comparisons
- **vs Strata Compact route** (27.8 tok/s short, 21.0 @2.8k, battery 46/48,
  VRAM 14,137 MiB, vision CPU-only 11–23 s/img): **KLX2 stock route beats Strata on every
  axis measured** — decode 44.5 vs 27.8 tok/s (+60%), decode holds 45–48 tok/s at
  8k–31k context vs 21.0 @2.8k, VRAM 12,367 vs 14,137 MiB @16k (−1.77 GiB, leaves ~3 GiB
  headroom), vision GPU-native (battery vision+gui 10/10, seconds) vs CPU-only.
  Battery denominators differ (49/51 vs 46/48, same-shape suite) — both near ceiling.
- **vs Agent-Venus IQ2_M stock route** (41.6 tok/s short, 53.0 MTP, battery 47/51,
  VRAM ~14,039 MiB @16k): KLX2 2-bit official weights decode **faster** than Venus
  non-MTP (44.5 vs 41.6), score higher on the identical battery (49/51 vs 47/51),
  and use **1.67 GiB less VRAM**. What 2-bit KLX2 costs vs Venus: **the MTP head** —
  Venus reaches 53.0 tok/s with draft-mtp; KLX2 has no MTP layers and caps ~44–48 tok/s.
  Net: official-weights KLX2 is the better default; Venus+MTP only wins raw decode.

## Pitfalls / named gaps
- Cold start is expensive: 183 s load + 154 s first-prompt PLE page-in (~5.6 min to first
  useful token). Warm restarts: 51 s load + 1.4 s warm-up (page cache). Always warm up
  before timing; never quote first-prompt latency as TTFT.
- `--spec-type draft-mtp` hard-fails load on this file — do not ship that flag in a recipe.
- Server warns Qwen-VL grounding wants `--image-min-tokens 1024`; GUI was 6/6 without it
  on synthetic UI. Real screenshots untested.
- Untested: ctx >32k (native 1M claimed), real-photo vision, effort-level template kwargs,
  KLX2-IQ2_XS sibling, concurrent slots (--parallel 1 only), SHA256SUMS file in repo not
  cross-checked against downloaded GGUF (size-verified only).
- Battery is synthetic/exact-graded; vendor KL/benchmark numbers not re-measured.

## Banked files (sha256)
results/battery.json d3b20968a8a75097f0286da71eee5a0ef1568fa3125b66c9738203f6aeeb98f7
results/hw.json 42c97ef9dd9f5427498989ab286c6b4e73520186ef789b1b0d11e1568eef5dc5
results/lora_items_base.json 27e981de12c7aded4c13249bbd78b6ab948420a510fbdc9cb717124bfce4c1de
results/lora_items_lora.json 247828fb9227bc5412fda52526acee53cc26340a4e90d9e2952a81382bde5554
results/lora_repo.json 6e3fcea18369a68f46200cc30d205a93976a6c86df13aeb7540b4e25a889bd94
results/needle32.json 6e5583c345785a4e8a7765c16c3631a8ea46ff3020eeb0c8fc828f0928041d2b
results/phase.json 7fc0ef88f671a230b817530e1cf47d7015de0a98a4daaf70a08afb9c68ae8c6a
results/repo_files.json f4e5df5dc5d36540f11fb7adbde8e773831439191a275c5535ed620d18530254
results/serve_16384.json 4a0813347156b536922cf486ad282cb73fa418af482c8105277b6c5b626eb35d
results/serve_16384_lora.json 1fe9517d240396448497e31045c03808090cea75c8fc3c5904a5ec03194de11c
results/serve_16384_mtp.json 373910c08e2ca9064664cf03d0ca5ce03ccd17868a2493ddb28ea39495f4b4bc
results/serve_32768.json b3ce6ff3c5154aeb54614f30424f84fcc036e99f403bbe71dfd1188061004b0a
results/supp.json 8265f9459cf14518074f08d3afe85cd50e890772d955d5cc8839b9b9ce97f2d7
samples/sample_gui_click_submit.png bd4f224ad113a7d4ccb0f37f1f26890341b626183e82f12031feeeb7439abb2f
samples/sample_vision_ocr_code.png 98f7e551ad01aeb43eba159d780375ca877a5515d3271b5d76f7ce315c451954

## Teardown
`stop -s qwen-leg2` via flock wrapper returned `{"ok": false, "err": "not-found"}`
(known wrapper/registry quirk), then `sessions` under same account/registry:
"Pruned 1 stale local session(s). No active sessions found on server."
No session remains on kyu008008. Active account NOT restored (parent does centrally).
No recipes landed / catalog untouched (parent does centrally).
