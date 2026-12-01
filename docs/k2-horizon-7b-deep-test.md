# K2 Horizon 7B — deep test on Colab T4 (2026-12-01)

IFM/MBZUAI K2 Horizon 7B (dense, 9.0B stored / 7B core + embeddings,
Apache 2.0, released 2026-09-03). Served file:
`IFM/K2-Horizon-7B-GGUF`, `K2-Horizon-7B-Q4_K_M.gguf` (5.21 GB,
filename verified against the HF repo file list before deploying).
**Stock llama.cpp b12669 loads the `k2-horizon` architecture** — the
official IFM claim (mainline support merged in b11454) is correct; the
community repos claiming a fork is required were wrong for b12669, and
no IFM-fork build was needed. Ollama was not attempted (no library tag;
llama.cpp is the working route).

**Setup:** account `kyu008008` (see deploy notes below), T4 15,360 MiB,
llama.cpp **b12669** CUDA + matching cudart bundle,
`llama-server --jinja -ngl 99 -fa on -c 16384 --port 11434`, served by
`~/workspace/k2-horizon-7b/serve_k2.py` (manual serve — the stock driver
was blocked by a trycloudflare 429, see below). Test script:
`~/workspace/k2-horizon-7b/deep_test.py`; raw results:
`~/workspace/k2-horizon-7b/k2_deep_results.json`.
Sampling temp 0 throughout (vendor default is temp 1.0, noted where it
matters); reasoning left at the server default (preserved by default —
see caveats); generous max_tokens budgets (512–2048; the reasoning trace
counts against the budget).

## Results summary

| # | Area | Result |
|---|------|--------|
| A | Throughput | decode **34.1 tok/s**, TTFT **0.08 s**, prefill **781 tok/s** @9,018 prompt tokens (11.5 s wall) |
| B | Tool calling (6 scenarios) | **5/6** — single ✓, parallel-3 ✓, multi-turn loop ✓, nested+enum schema ✓, no-tool-needed ✓, forced `tool_choice` ✗ |
| C | Reasoning (12 problems) | **10/12** — incl. combinatorics (3-digit digit-sum-10 = 54) and look-and-say; 2 fails are runaway-reasoning loops (see below) |
| D | Instruction following | **3/3** — strict JSON ✓, pirate persona 3 turns ✓, exactly-3-bullets ✓ |
| E | Needle-in-haystack | **2/2** — @9,761 tokens (BLUE-FALCON-7) and @12,412 tokens (RED-TIGER-42) |
| F | Multilingual (ZH) | **3/3** — ZH Q&A, ZH→EN and EN→ZH all correct |
| G | Consistency (temp 0) | identical outputs ✓ ("Canberra" twice) |
| H | VRAM | **7,335 MiB after load @16k** · end 7,341 MiB · ~8 GB headroom |
| V | Coding (spot check) | ✓ iterative Fibonacci, correct |

**Total: 29/31** — the same scored count as Inkling 2 Mini (29/31).

## Verdict vs the vendor's claims

1. **Tool calling intact — SUPPORTED.** 5/6 via native OpenAI
   `tool_calls` (the GGUF template's default `xml` tool format is
   parsed back into `tool_calls` by llama-server; the harness's
   XML-fallback parser never fired). Parallel-3 in one turn (Hong Kong
   weather + Tokyo time + AAPL, all correct args), a two-turn tool loop,
   and nested object args + enum (`book_flight`: passenger.name/passport,
   cabin=economy, all exact).
2. **Reasoning is strong but has a sharp edge — SUPPORTED with a
   caveat.** 10/12, including the combinatorics problem Saluki failed
   (54, correct here) and look-and-say (312211). The 2 fails are not
   wrong answers: the model falls into a runaway reasoning loop and
   never emits an answer at all (see below).
3. **Vendor benchmark claims (SWE-bench Verified 72.4% vs Qwen3.5-9B
   50.8, best under 10B, Progress Index 263) — NOT VERIFIABLE here.**
   Those need the vendors' harnesses; this battery probes the same
   dimensions but is not their benchmark.
4. **Coding — SUPPORTED on a spot check.** Iterative Fibonacci, correct.
5. **Long context — SUPPORTED at T4 scale.** Needles retrieved at
   9.8k/12.4k prompt tokens; 781 tok/s prefill makes long prompts
   cheap (vs Inkling's 131 tok/s). The 512K vendor claim was not
   tested (ctx capped at 16384 on T4 by design).

## The runaway-reasoning failures (C: arith3, logic_portrait)

Both fails returned **empty content** at the 2048-token budget. A
re-probe of arith3 ("3 pens for $5, 24 pens cost?") with max_tokens
8192 (`~/workspace/k2-horizon-7b/reprobe.py`) showed the mechanism:
`finish=length`, **completion_tokens 8192 (full budget)**,
reasoning_chars 28,702, wall 349.9 s, content still empty. The model
generates thousands of tokens of reasoning and never terminates into
an answer — an unbounded reasoning loop at temp 0, not a scoring
artifact and not a too-small budget (8192 tokens / ~6 min was not
enough). The second item was not re-probed (same signature, and the
session clock mattered more); its deep-test signature is identical
(empty content at 2048). Practical consequence: on some items K2 at
temp 0 burns the whole token budget and returns nothing — use the
vendor temp 1.0, a reasoning-effort control, or a wall-clock guard in
any agent loop, and never assume a short budget is safe.

## Caveats

- **B forced `tool_choice`:** same as Saluki and Inkling — with
  `tool_choice: {"type":"function","function":{"name":"get_weather"}}`
  and prompt "Tell me a joke", the model answered the joke directly
  with zero tool calls. Dict-form forced choice is not honored in this
  llama-server + jinja setup — a harness/template behavior note, not
  proof the model can't do forced calls. `tool_choice: "auto"` works fine.
- **Reasoning is preserved by default:** llama-server logs "chat
  template supports preserving reasoning, it is enabled by default".
  Responses carry a separate `reasoning_content` field (140–184 chars
  on short items; 28,702 chars on the looping item). Content scoring
  strips `<think>` blocks; reasoning is reported, not scored.
- **Tokenizer warning (benign):** `special_eos_id is not in
  special_eog_ids - the tokenizer config may be incorrect` at load —
  also noted on community GGUF cards; no behavioral effect observed.
- **Tunnel:** trycloudflare quick-tunnel provisioning was
  **429 rate-limited** during this session (1 success in 4 attempts
  14:44–14:48 UTC; the one success was
  `https://compression-agencies-race-meanwhile.trycloudflare.com` in
  4.3 s). All live/deep-test traffic ran VM-side over localhost; the
  tunnel was NOT verified from a residential network.

## Deploy notes (how this session actually ran)

- **cyc236es failed first:** `colab.py new` hung and `deploy.py`
  timed it out after 300 s (an orphaned `colab_cli.cli new` child was
  still running afterwards and was killed). Per the standing rotation
  the account was switched **once** to `kyu008008` and the deploy
  retried once — the session `k2-horizon-7b` (T4) was created on
  kyu008008 at ~14:43 UTC.
- **Driver preflight failed twice** (fatal: no trycloudflare URL in
  30 s) because of the 429 above — the driver never downloaded
  weights. A manual cloudflared probe then succeeded once, then 429'd
  again, confirming intermittent rate-limiting rather than a hard
  egress block.
- **Manual serve instead:** `serve_k2.py` (same GGUF download +
  llama-server flags as the driver, health-gated + 2+2 smoke) was run
  via `exec_detach` on the same live session — no extra session, no
  extra quota. Model loaded first try on stock b12669; smoke 2+2 =
  "4"; VRAM 7,331 MiB.
- Session torn down with `deploy.py undeploy --session k2-horizon-7b`
  after the probe.

## Operational notes (caught live this run)

- `deploy.py`'s 300 s `colab()` timeout can fire while `colab.py new`
  is still working — and the grandchild `colab_cli.cli new` survives
  as an orphan. Check `ps` and kill strays before switching accounts,
  or the orphan may create a session on the old account mid-retry.
- The driver's tunnel preflight (single 30 s attempt, no retry) is
  brittle under trycloudflare 429 rate-limiting. A retry loop or a
  longer window would have saved two driver runs here; the manual
  serve path is the pragmatic fallback when the model — not the
  tunnel — is what needs testing.
- `exec` has a ~120 s timeout: the deep-test battery and the 8192-token
  re-probe both ran via `exec_detach -f` with a `.py` file, polling
  the log file — the reliable path (same lesson as Inkling).
- The deep test's `stream_probe` counts reasoning deltas as tokens
  (decode 34.1 tok/s includes the reasoning stream).
