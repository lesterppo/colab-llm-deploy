# DR-Tulu2-4B — deep test on Colab T4 (2026-12-02)

allenai/DR-Tulu2-4B (Ai2, released 2026-12-01, Apache 2.0): 4.54B total
incl. vision encoder, Qwen3.5-4B base, arch `qwen3_5`, config ctx
262,144 (trained at 128K, up to 150 tool calls per attempt). BF16
safetensors, 2 shards, 9.10 GB. **No GGUF in the repo and none from
bartowski/unsloth** — the probe converted at run time (see load route
below). **Stock llama.cpp b12669 loads the `qwen3_5` arch** — no fork
needed. The vision tower was silently dropped by the converter (0
vision tensors in the GGUF; the F16 file is 8.41 GB ≈ the 4B text
model alone) — the served file is **text-only; vision was NOT tested**.

**Setup:** account `cyc236es`, T4 15,360 MiB, llama.cpp **b12669**
CUDA + matching cudart bundle,
`llama-server --jinja -ngl 99 -fa on -c 16384 --port 11434`, served by
`llm/dr-tulu2-4b/serve_dr.py` (manual serve — the stock driver
has no GGUF-conversion stage, so it could not have served this model).
Test scripts: `llm/dr-tulu2-4b/deep_test.py` (standard battery)
and `llm/dr-tulu2-4b/dr_test.py` (custom deep-research tasks);
raw results: `dr_tulu2_deep_results.json`, `dr_results.json`.
Sampling temp 0.7 throughout — **no vendor temperature exists in the
repo**: `generation_config.json` sets only eos/pad, and the README
gives no sampling guidance. RL rollouts are typically temp 1.0;
temp 1.0 was not tested. Generous max_tokens budgets (512–2048; the
reasoning trace counts against the budget).

## Results summary

| # | Area | Result |
|---|------|--------|
| A | Throughput | decode **51.3 tok/s**, TTFT **0.12 s**, prefill **659 tok/s** @9,018 prompt tokens (13.7 s wall) |
| B | Tool calling (6 scenarios) | **5/6** — single ✓, parallel-3 ✓, multi-turn loop ✓, nested+enum schema ✓, no-tool-needed ✓, forced `tool_choice` ✗ |
| C | Reasoning (12 problems) | **9/12** — 3 fails are runaway-reasoning loops (empty content, see below) |
| D | Instruction following | **1/3** — strict JSON ✓, pirate persona 3 turns ✗, exactly-3-bullets ✗ (empty content; passed on re-probe, stochastic) |
| E | Needle-in-haystack | **2/2** — @8,880 tokens (BLUE-FALCON-7) and @11,531 tokens (RED-TIGER-42) |
| F | Multilingual (ZH) | **0/3** — all three empty content (runaway reasoning, see below) |
| G | Consistency (temp 0) | identical outputs ✓ ("Canberra" twice) |
| H | VRAM | **3,559 MiB after load @16k** · end 3,565 MiB · ~11.8 GB headroom |
| V | Coding (spot check) | ✗ iterative Fibonacci — empty content (runaway reasoning) |

**Total: 22/31** — below the recent GREEN bar (K2/Inkling 29/31,
Granite Vision/LLMON 25/31). Every one of the 8 fails except forced
`tool_choice` is the same defect: the runaway-reasoning loop.

## Deep-research custom tests (the model's actual job)

Local simulated web (planted fictional facts, tools `web_search` /
`read_page`, cap 20 calls/task) plus a no-tool baseline per task:

| Task | Tool calls | Turns | Termination | Correct | Wall |
|------|-----------|-------|-------------|---------|------|
| general web — 2026 Zebra Summit (host city + keynote funding) | 3 | 3 | clean_stop | ✓ Portland + $4.2M | 11.7 s |
| finance — Northwind Robotics Q2→Q3 revenue growth | 2 | 3 | clean_stop | ✓ $18.4M, 21.05% growth | 22.5 s |
| science — 2026 ORION lupus-nephritis trial (endpoint + n) | 2 | 3 | clean_stop | ✓ 38% reduction, 412 patients | 9.8 s |
| baselines (no tools, same 3 tasks) | 0 | 1 | clean_stop | ✗ all three, empty final | ~44 s each |

**3/3 correct on inspection, clean termination on every task,
2–3 tool calls per task — no call spam, no loops, no cap hits.**
The finance answer computes the growth correctly (21.05%); the
checker string "21.1" was too strict, so it scored False as-run and
was corrected on inspection. The science answer unprompted flagged
the simulated source ("science.example.com", no real DOI) — good
provenance hygiene. The no-tool baselines all returned empty finals
(the same runaway defect, ~44 s of thinking each) but did **not**
hallucinate any planted value. The agent loop is the thing that
works; the defect bites single-turn short answers, not the
multi-turn tool loop.

## Verdict vs the vendor's claims

1. **Deep-research agent loop — SUPPORTED.** 3/3 custom tasks,
   clean termination, economical tool use (2–3 calls vs the 20-call
   cap and the 150-call training regime). The loop never looped.
2. **Tool calling — SUPPORTED.** 5/6 via native OpenAI `tool_calls`
   (llama-server parses the template's `<function=NAME>` /
   `<parameter=NAME>` format back into `tool_calls`; the harness's
   fallback parser never fired). Parallel-3 in one turn, a two-turn
   tool loop, nested object args + enum all exact.
3. **Reasoning — SUPPORTED with a major caveat.** 9/12 as-run; the
   3 fails are runaway reasoning, not wrong answers (see below).
   The correct answer was present in the reasoning trace in the
   probed cases.
4. **Vendor benchmark claims (SOTA open DR agent on 9/10 benchmarks;
   +9.7 pts avg over Tongyi DeepResearch + page summarizer; +8 pts
   over a Nemotron 3 Super 120B-based agent) — NOT VERIFIABLE here.**
   Those need the vendors' harnesses; this battery probes the same
   dimensions but is not their benchmark.
5. **Long context — SUPPORTED at T4 scale.** Needles at 8.9k/11.5k
   prompt tokens; 659 tok/s prefill. The 262K vendor claim was not
   tested (ctx capped at 16384 on T4 by design).
6. **Multilingual / coding — NOT SUPPORTED as served here.** 0/3 ZH
   and 0/1 code, all empty content from the runaway defect.

## The runaway-reasoning failures (8 battery items + 3 baselines)

All empty-content fails share one signature: `finish=length`, the
full token budget consumed by the `<think>` trace, visible content
empty. Diagnostics (`diag_empty.py`, `diag2_budget.py`):

- zh_qa: finish=length, 2,048 completion tokens, 6,908 reasoning
  chars, correct answer ("香港是中国的一个特别行政区，因此没有首都")
  in the trace tail.
- arith3 ("3 pens for $5, 24 pens cost?"): finish=length at
  **8,192 tokens, 22,544 reasoning chars**, content still empty —
  **not a too-small budget**.
- Same prompt at **temp 0.0** also loops (2,048 tokens, 6,863
  reasoning chars, empty) — not a temperature artifact either.
- The trace is obsessive self-deliberation ("This is clean… Let's try
  to be precise… I think X is better because…"), re-phrasing the same
  answer for thousands of tokens without ever emitting it.
- Stochastic: exact_3_bullets failed in the battery (empty) and
  passed on re-probe (finish=stop, 603 tokens, 3 correct bullets).

Mitigation probe (`diag3_nothink.py`, `diag4_template_kwargs.py`):
`enable_thinking: false` as a top-level request field is **ignored**
by this llama-server build (reasoning still 3,000+ chars, still
finish=length). The same knob via
`chat_template_kwargs: {"enable_thinking": false}` **does** take
effect (reasoning 0 chars, finish=stop, 3–15 tokens) — but think-off
arithmetic is unreliable: arith3 then answers **"20" (wrong; correct
is 40)** while zh_qa answers correctly. So the knob cures the stall
but costs reasoning quality on arithmetic. Practical consequence: any
agent loop on this model needs a wall-clock/token guard per turn and
must treat an empty-content turn as a retryable stall, not a final
answer; short-answer prompts are the ones that stall.

## Caveats

- **B forced `tool_choice`:** same as K2/Saluki/Inkling — with
  `tool_choice: {"type":"function","function":{"name":"get_weather"}}`
  and prompt "Tell me a joke", the model answered the joke directly
  with zero tool calls. Dict-form forced choice is not honored in
  this llama-server + jinja setup — a harness/template behavior note,
  not proof the model can't do forced calls. `tool_choice: "auto"`
  works fine.
- **Reasoning is preserved by default:** responses carry a separate
  `reasoning_content` field (233–341 chars on short passing items;
  6,000–22,500 chars on the looping items). Content scoring strips
  `<think>` blocks; reasoning is reported, not scored.
- **Vision tower dropped at conversion, vision untested.** The
  converter (no `--mmproj` passed) produced a text-only GGUF.
  A vision probe would need an mmproj build, which was out of scope
  for this text-agent probe.
- **No tunnel was attempted.** All traffic ran VM-side over
  localhost; the serve script has no tunnel stage. Tunnel behaviour
  from a residential network is unverified.
- **No vendor sampling anywhere in the repo.** Temp 0.7 is a
  documented choice, not the vendor's; temp 1.0 (the likely RL
  rollout temperature) was not tested and might change the stall rate.

## Load route (what actually worked)

Route (b) GGUF conversion at probe time, two steps — the converter
in b12669 no longer works the way the K2-era recipe assumed:

1. The lone `convert_hf_to_gguf.py` download **fails**: at b12669 the
   script is a 339-line entry point importing the `conversion`
   package (`ModuleNotFoundError: No module named 'conversion'`).
   Fix: `git clone --depth 1 --branch b12669
   https://github.com/ggml-org/llama.cpp /tmp/llama.cpp-src` and run
   the script from the repo root.
2. `--outtype q4_K_M` is **rejected** (valid: f32/f16/bf16/q8_0/
   tq1_0/tq2_0/auto). Fix: convert to F16 (8.41 GB, ~3.5 min), then
   `llama-quantize` F16 → Q4_K_M (2,603.79 MiB, 5.19 BPW, 423.8 s).
   The quantize binary is at
   `/content/llama.cpp/llama-b12669/llama-quantize`, **not**
   `/content/llama.cpp/bin/llama-quantize` (the bin dir only has the
   llama-server symlink the driver creates).
3. Full-repo conversion succeeded first try — the text-only fallback
   (strip vision tower) was never needed, because the converter
   already drops the vision tower.
4. Model loaded first try on stock b12669; smoke 2+2 = "4";
   VRAM 3,559 MiB. Route (a) vLLM/transformers BF16 was never
   attempted — the GGUF route worked first.

## Deploy notes (how this session actually ran)

- Session `dr-tulu2-4b` on `cyc236es` (rotation file reads
  2026-12-02 kyu008008 for the daily run; cyc236es chosen to avoid
  it, and kyu009009 is tomorrow's daily slot). T4 15,360 MiB.
- First serve attempt died at "GGUF conversion failed (both routes)"
  for the converter reasons above; the two-step flow was then run
  by hand and `serve_dr.py` patched to encode it, then relaunched —
  it skipped straight to serving.
- `exec` has a ~120 s timeout and the VM goes unresponsive while
  conversion/quantize saturate the CPU: long work ran via `nohup` +
  log file, polled with `colab.py logs` (the reliable path).
- Serve script: `llm/dr-tulu2-4b/serve_dr.py`; harness:
  `deep_test.py`, `dr_test.py`, plus `diag_empty.py`,
  `diag2_budget.py`, `diag3_nothink.py`, `diag4_template_kwargs.py`.
  Recipe entry `models.json.recipe` lives in this dir — pushed as a
  file, NOT wired into `models.json` (not a drop-in; the driver has no
  conversion stage).
- Session torn down with `undeploy` after the probe (teardown
  discipline).

## arXiv-lab fitness

- **Agent track: FIT (with a guard).** The research-agent loop is
  the model's designed role and it works: 3/3 custom tasks, clean
  termination, economical tool use, no hallucinated planted facts.
  Any agent harness must add a per-turn wall-clock/token guard and
  treat empty-content turns as retryable stalls.
- **Training track: NO FIT.** 4B is below the 8–9B band; nothing in
  this probe changes that.
