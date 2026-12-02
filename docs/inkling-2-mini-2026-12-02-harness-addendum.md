# Inkling 2 Mini — 2026-12-02 harness addendum

Second live session of the Nov 24 recipe (`inkling-2-mini-iq3`:
Unsloth UD-IQ3_XXS 11.66 GB, llama.cpp b12669, ctx 16384), run
2026-12-02 as the model-backed subject for arxiv-lab session
`2026-12-02-2612.02421-green-ci-swallowed-errors` (contract-witness
live leg). Session `inkling-20261202-harness`, T4, account kyu009009.
Full evidence: `~/workspace/inkling-2-mini/2026-12-02-harness/`
(`inkling_deep_results.json`, `agentic_results_ext_chunk{1,2,3}.json`,
`agentic_results_ext_rerun.json`).

## Deep test: 30/31 (same as Nov 24)

A 3/3, B tool 5/6 (only fail `forced_tool_choice` — same as Nov 24),
C reasoning 12/12, D instruction 3/3, E needle 2/2 @10,340 / 13,148
tokens, F Chinese 3/3, G temp-0 consistency 1/1, H VRAM 1/1.
Decode **24.1 tok/s** (Nov 24: 23.6), TTFT **0.38 s** (0.41), cold
prefill **~106 tok/s** (131), VRAM 14,195 → 14,215 MiB. Temp 0,
ctx 16384, generous max_tokens. No material change from Nov 24.

Note: the battery ran twice concurrently by operator error
(exec_detach launched twice). Pass/fail is deterministic at temp 0 and
identical across both runs; A-axis timings were re-measured solo
(decode/TTFT re-confirmed exactly; solo prefill 4,055 tok/s is
KV-cache-served, NOT cold — cold is 106 tok/s).

## Agentic extensive: 40/41 corrected (Nov 24: 39/41), 36/41 as-run (same)

Per axis as-run: tool loops 7/7, error recovery 4/5, code 9/10,
planning 3/6, memory 3/3, discipline 4/4, belief 3/3, long-context
3/3. Corrected: s2_cascading_errors (scorer false-negative, same as
Nov 24), s4_impossible_budget (same as Nov 24), s4_constraint_change
(v2 re-test: model adapted $418 → $343 and stated the change; scorer's
expected2=418 counts the dropped Disney — same numbers as Nov 24's v2,
recorded PASS by the same standard), s4_cheapest_first (FLAKY: chunk
FAIL spiral 33 searches/max turns, rerun PASS 7 turns/20 searches).
Single genuine fail: s3_traceback_only (fix verified, rc 0, out '20',
but max turns, no final answer; reproduced bit-identically on rerun).
s2_empty_then_cheapest PASSED today (9 turns, 33 calls, answered) —
Nov 24's genuine spiral did not reproduce; the "cheapest" spiral moved
to s4 and proved flaky. Loop termination on open-ended "cheapest/best"
searches remains the standing weakness, framing-sensitive and
nondeterministic even at temp 0.

## NEW: runaway reasoning on repair-style prompts

The contract-witness live leg (repair a flagged handler, temp 0)
exposed a failure mode not seen in the Nov 24 batteries:

- Minimal traps (handler only swallows): 16/16 replies, 0 stalls at
  max_tokens=2048.
- Purposeful traps (handler logs + returns a default, so deletion is
  not the obvious move): at max_tokens=2048, 2/2 traps stalled on both
  attempts (full budget burned inside `<think>`, empty content). At
  max_tokens=8192: **4 of 7 traps still produced no usable reply after
  2 attempts (8 empty-content stalls)**; the 3 replies that landed were
  2 handler deletions + 1 textbook `except ValueError as e:
  log_error(e); raise`.
- The liveness probe (`max_tokens=32`) always returns empty for the
  same reason — treat it as non-fatal.

Operational rule for future harnesses: repair-style prompts need
max_tokens ≥ 8192, and even then expect a ~50% stall rate on
purposeful-handler prompts; treat empty content as a retryable stall
and budget 2 attempts × ~6 min per call. The stall is prompt-shape
dependent, not load-dependent (GPU 95–97% during the stalls).

## Deploy notes

First `colab.py new` attempt timed out at deploy.py's 300 s cap
(POST /tun/m/assign hung ~120 s per attempt, 3 attempts — transient
capacity); a direct wrapper retry succeeded. deploy.py was resumed
manually (resume_deploy.py) since the session already existed; its
smoke step died on the wrapper's 30 s exec cap + max_tokens=16 (empty
content — reasoning trace eats the budget). Corrected smoke VM-side:
"What is 2+2?" → '4', 45 completion tokens, 2.2 s.
