# Uni-Merge-Qwen3.5-9B-General-10in1 Q8_0 — deep test 2026-12-28

Free Colab T4 (Tesla T4, 15,360 MiB, cc 7.5, driver 580.82.07),
12.7 GB RAM, 2 CPU, account cyc236de, session qwen-leg1.
llama.cpp b13598 CUDA 12.8 prebuilt, official in-repo GGUF Q8_0
(9,791,966,304 B) + mmproj-F16 (918,168,384 B), ctx 32768,
`-ngl 99 -fa on -ctk/-ctv q8_0 --jinja --load-mode mmap
--parallel 1 --cache-ram 1024 --reasoning off -b 2048 -ub 512`.
Temp 0 everywhere; battery thinking-off per request.

## Timing / footprint

- Setup 76.4 s total (llama tarballs + mmproj 4.9 s + model 51.0 s,
  8-stream parallel range).
- Load to /health 200: 171.1 s. First prompt after health: 68.2 s
  wall (warm-up/page-in) — warm-up mandatory.
- VRAM: 10,161 MiB loaded, 10,181 after smoke, 10,251 MiB peak
  observed (battery/needle/long-ctx). RAM used ~3.5 GB.
- Decode: 25.3 tok/s short (230 tok), 21.9 tok/s long-gen,
  22.4 tok/s thinking-on, 18.9 tok/s @31,298 prompt tok,
  18.6 tok/s needle-answer @31,297.
- Prefill: 953 tok/s @7,322, 927 @14,622, 841–861 @31,297 prompt
  tok; 148 tok/s on a 27-token prompt (fixed overhead).
- Warm TTFT (streaming): 0.14 s.

## Battery 53/57 (exact-graded, thinking-off)

coding 8/8 (executed, incl. Levenshtein + LRU), tools 8/8
(single/parallel/no-tool/calc/email-args/Chinese/result-followup/
int-arg), JSON 2/2, instruction 4/4, zh 6/6 （繁中翻譯、廣東話寫作、
中文數學、成語、香港事實、繁體限定）, vision 4/4 (OCR MERGE-9154
exact, chart max, shape/colour, circle count), GUI 5/6, logic 3/3,
math 4/5, math_hard 2/3 (C(12,4)=495 ✓, telescoping 99/100 ✓),
multiturn 2/3, needle 3/3, stability 2/2 (20/20 short exact,
0.25–0.55 s each; 807-word essay, max 8-gram repeat 1).

Fails (all thinking-off):
- math mul: 347*29 → 10163 (expect 10063)
- math_hard modpow: 7^100 mod 13 → 7 (expect 9)
- multiturn arith_chain: (100−37)*2 → 46 (expect 126)
- gui click_password: pred (2,500) vs box (312,475,688,550) in
  1000-coords; other 5 GUI clicks inside box.

## Thinking-on delta

- Retest of the 3 arithmetic fails, thinking-on: 3/3 fixed
  (10063 in 152 tok/6.9 s; 9 in 414 tok/19.0 s; 126 in 68 tok/3.6 s).
- sqrt(2025)+cbrt(729)=54 exact with visible reasoning (250 tok).
- Parallel tool calls thinking-on: Tokyo+London both emitted.
- Agent step (thinking-off): Paris weather tool call, then correct
  umbrella advice from simulated rain result.

## Needle / long context

Exact at 7,322 (ORCHID-7391), 14,622 (VELVET-2048) and 31,297
prompt tokens (HARBOR-5517, twice: battery + needle32 driver,
37.7 s wall, prefill 841 tok/s). VRAM flat 10,251 MiB.

## Licence / vendor claims

Apache-2.0 subject to upstream (MIT Ornith/Sico-GUI; ZoomGain +
ConnorYU GRPO no explicit licence tag) — HF card verified
2026-12-28. Vendor claims MATH-500 51.2→87.4, GSM8K 69.8→96.1,
MMLU 67.2→86.5 vs Qwen3.5-9B base are vendor claims; no
same-battery base run exists, so gains are not confirmed here.
Battery is consistent with strong merged specialists
(coding/tools/CJK/vision/GUI near-perfect) but thinking-off
arithmetic slips argue the headline math numbers assume thinking
mode (vendor MATH-500 is labelled 16K Thinking on the card).

## Gaps

ctx >32k untested (~5 GiB VRAM headroom suggests more fits);
real-photo/screenshot vision untested (synthetic only);
`--image-min-tokens 1024` not tried for the GUI miss; concurrent
slots untested (--parallel 1); Q4_K_M and BF16 routes untested;
no base-model A/B; MTP tensors present but unused by b13598.
Session torn down and verified absent on cyc236de.
