# Deep test — Qwable-9B-Claude-Fable-5 Q8_0 (2026-12-28, free T4)

Account cyc236de, session qwable-leg1, Tesla T4 15,360 MiB cc7.5,
12.7 GB RAM, llama.cpp b13598 CUDA 12.8, ctx 32768, mmproj f16.
Full numbers in ../REPORT.md; raw results in ../results/.

- Battery (Uni-Merge-9B 57-item verbatim, temp0, thinking-off):
  **53/57** — coding 7/8 executed, tools 8/8, JSON 2/2,
  instruction 4/4, logic 3/3, math 5/5, math_hard 1/3,
  multiturn 2/3, zh 6/6, vision 4/4, GUI 6/6, needle 3/3,
  stability 2/2 (20/20 + no loop).
- Agentic-finishing suite (9 terminal tasks, real bash tool,
  exec-graded, card sampling, default thinking): **9/9**,
  167.6 mean output tok/solved, 25/25 native tool calls,
  1-5 steps/task, all DONE-finished.
- Thinking-on arithmetic retest: mul/modpow/chain all correct
  (729/1497/239 completion tokens — verbose).
- Needle HARBOR-5517 exact @31,297 prompt tokens; decode
  22.6 tok/s short, 14.4 @31.3k; peak VRAM 10,235 MiB;
  load 135.2 s + 72 s first-prompt page-in; TTFT warm 0.20 s.
- Vision: OCR MERGE-9154 + QWABLE-2741 exact, count/chart/shape
  correct, GUI grounding 6/6 synthetic.
- Untested: ctx >32k, real screenshots/photos, other quants,
  BF16 route, long-horizon (>10-step) agents, safety/refusals.
