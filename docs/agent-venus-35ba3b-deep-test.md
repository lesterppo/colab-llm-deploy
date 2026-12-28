# Agent-Venus-35BA3B IQ2_M on free Colab T4 — REPORT (2026-12-28, LEG 1/4)

## Verdict: GREEN

inclusionAI/**Agent-Venus-35BA3B** (Ant Group Venus Team, 22 Dec 2026,
**Apache-2.0**; multimodal agent finetune of Qwen4-35B-A3B, 35B/3B-active
headline, 56.8B tensor elements incl. ~20B PLE table) deployed and
deep-tested on free Colab **Tesla T4 15,360 MiB cc7.5, driver 580.82.07,
12.7 GB RAM, 2 CPU**, session venus1228 / ppoppo205, isolated registry.
Route: bartowski imatrix **IQ2_M GGUF 25,512,939,680 B** + mmproj-f16
899,283,648 B, llama.cpp **b13598** prebuilt CUDA 12.8 (quant made with
b13560; Qwen4 arch + mmproj + PLE lazy all supported in b13598).
Battery **47/51 exact-graded as-run, 48/51 grader-corrected** (temp 0,
thinking off), needle exact @31,308 prompt tokens, decode **41.6 tok/s**
(**53.0 with MTP draft**), GUI grounding 5/6 point-format / 6/6
bbox-aware on synthetic screenshots. Recipe landed in `llm/agent-venus-35ba3b-iq2m/`
(setup.py/serve.py/gen.py/README.md), blob-sha verified. Vendor claims (wins 19/20 agentic benchmarks vs base,
OSWorld 83.1) are vendor-labelled, not reproduced.

## Provision / load

- Setup 450 s total: llama.cpp+cudart tarballs, mmproj 5.0 s,
  model 417.3 s via 8 parallel range streams (~61 MB/s), sizes
  verified against Content-Length exact.
- Serve flags load-bearing: `-ngl 99 -fa on -ctk/-ctv q8_0 --jinja
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU
  --parallel 1 --cache-ram 1024 --reasoning off`, port 18080,
  `LD_LIBRARY_PATH` incl. `/usr/lib64-nvidia` (GPU verified by
  VRAM+tok/s together, no CPU fallback).
- Cold load **186.1 s** @ctx16384; warm reload 60.1 s @ctx32768,
  84.1 s @ctx16384+MTP.
- **First-ever prompt 158.3 s** (cold lazy page-in); warm smoke
  1.72 s, TTFT 0.28 s. Warm-up request mandatory on cold disk.
- VRAM: **14,039 MiB @16k, 14,295 @32k, 14,597 @16k+MTP**, peak
  observed 14,793 (MTP+vision) of 15,360. RAM used only
  2.4–3.4 GB of 12,975 MiB — PLE lazy/mmap works, page cache
  9.7–11.5 GB absorbs PLE rows; no RAM pressure failures.
- IQ3_XXS (27.92 GB) not attempted: non-PLE body ~15.4 GB cannot
  fit 15,360 MiB with mmproj+KV. IQ2_M is the T4 ceiling quant.

## Speed (temp 0)

| Probe | Result |
|---|---|
| Decode short (230 tok count) | **41.6 tok/s** |
| Decode long essay (1024 tok) | 36.6 tok/s, no loop (max 8-gram repeat 1) |
| Decode @31.3k ctx | 40.1 tok/s (hybrid, no degradation) |
| Decode MTP `--spec-type draft-mtp` n-max 2 | **53.0 tok/s** (+27%, draft accept 146/166) |
| Prefill @7,320 / 14,620 / 31,295 prompt tok | 745 / 749 / 714 tok/s |
| TTFT warm | 0.28 s |
| Stability | 20/20 exact short gens, 0.25–0.42 s each |

## Battery: 47/51 as-run, 48/51 grader-corrected

Exact-graded, ground truth controlled, temp 0, thinking OFF
(per-request), samples in `results/battery.json`.

| Category | Score | Notes |
|---|---|---|
| coding (executed asserts) | 6/6 | fib, palindrome, fizzbuzz, merge intervals, two-sum, bugfix |
| tools | 7/8 | single/parallel/no-tool/calc/email/中文/tool-result/int-arg |
| GUI grounding (synthetic 1280×800, in-box) | 5/6 | 6/6 bbox-aware, see fails |
| vision | 4/4 | OCR `VENUS-4821`, count 5, chart B, purple triangle |
| math | 4/5 | 347×29, %, sequence, probability |
| logic | 3/3 | day-after-tomorrow, syllogism, ordering |
| JSON + instruction | 6/6 | strict JSON ×2, exact word, bullets, caps, no-letter-e |
| 繁體中文/廣東話 | 5/6 (6/6 corrected) | translate, Cantonese write, zh math, HK fact, trad-only |
| multi-turn | 3/3 | memory, arith chain, context recall |
| needle (in battery) | 2/2 | exact @7,333 and @14,633 prompt tok |
| stability | 2/2 | 20/20 + long-gen loop check |
| needle @32k ctx (supp) | 1/1 | exact `HARBOR-5517` @31,308 prompt tok |

Fails verbatim (as-run):
- math sqrt_cbrt: answered `45` (sqrt only, dropped +cbrt(729)=9;
  same slip class as Strata Compact prior run). **Thinking ON: `54` correct.**
- tools parallel_two: only the Tokyo `get_weather` call emitted,
  London dropped. **Thinking ON: both calls emitted.**
- zh idiom: 「守株待兔」係比喻唔肯落力做事，只咁等喺度期望著意外好事發生，唔想努力換取成果。
  — semantically correct Cantonese; keyword grader missed → corrected pass.
- gui click_password: model returned bbox JSON `{"x":[312,688],"y":[512]}`
  (centre ≈(500,512), inside box x312–688/y475–550); point-format
  grader read (312,688) → as-run fail, bbox-aware pass. Retry and
  2× upscale reproduced bbox format consistently.

Supplement: 2-step agent loop (weather Paris → tool result rain →
"Yes, pack an umbrella") correct; thinking-on spot checks above.

## Comparison vs prior runs (labelled, different batteries)

- **Strata Compact Qwen4-35B-A3B base** (2026-12-23): 46/48, decode
  27.8 tok/s, VRAM 14,137 MiB, needle ~16k. Venus IQ2_M: faster
  decode (41.6, 53.0 MTP), needle 31k, adds native tools/GUI
  grounding strength; same sqrt+cbrt thinking-off slip.
- **Neutrino-2** (2026-12-28): 68/69, 59.7 tok/s, needle 100k,
  text-only, restrictive licence. Venus: weaker battery rate,
  slower, but multimodal + GUI + Apache-2.0 + real 35B agent finetune.

## Catalog row

| agent-venus-35ba3b-iq2m | inclusionAI/Agent-Venus-35BA3B (Ant Group, Apache-2.0) bartowski imatrix IQ2_M GGUF 25.51GB + mmproj-f16, llama.cpp b13598, `llm/agent-venus-35ba3b-iq2m/{setup,serve,gen}.py`, ctx32768 | GREEN 2026-12-28 free T4: VRAM 14,295 MiB @32k (14,597 @16k+MTP), RAM used ~2.4–3.4GB (PLE lazy mmap), decode 41.6 tok/s / **53.0 MTP**, prefill ~714–749 tok/s, battery 47/51 exact-graded as-run (48/51 corrected; coding 6/6 exec, tools 7/8, GUI 5/6 point / 6/6 bbox, vision 4/4), needle exact @31,308 tok. **PLE lazy flags mandatory; first prompt 158s cold; thinking ON for parallel tools/math** (pitfall 42). Vendor OSWorld 83.1 not reproduced. |

## Named gaps

- No OSWorld / browser / desktop harness — vendor agentic scores
  untested; GUI evidence is synthetic screenshots only.
- 125B sibling untested; IQ3+ quants do not fit T4 (math above).
- `--image-min-tokens 1024` grounding flag untested (server warns).
- Video input, parallel>1, ctx>32k, forced tool_choice untested.
- Recipe wrapper adapted from proven drivers, not re-run as wrapper.

## Evidence

`results/{phase,serve_16384,serve_32768,serve_16384_mtp,battery,supp,supp2,needle32}.json`,
`samples/sample_gui_click_submit.png`, `samples/sample_vision_ocr_code.png`,
drivers `setup_driver.py serve_driver.py battery_driver.py supp*_driver.py needle32_driver.py`,
recipe `llm/agent-venus-35ba3b-iq2m/{setup,serve,gen}.py` + README.
