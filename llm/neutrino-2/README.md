# Neutrino-2 — 26.4B in 4.8 GB on free Colab T4

GREEN 2026-12-28. Fermion Research Neutrino-2: 26.4B looped
Inkling-2-Mini (Thinking Machines, Apache-2.0 base) compressed to
**4.80 GB** server weights (`neutrino-2-server.weights`,
4,795,427,584 B, SHA-256 `6829da98…ac7be` verified), served by the
closed `fermion-research` runtime. Text-only. Licence **Fermion
Community License 1.1**: free research/education/personal; orgs
under US$1M revenue AND US$1M funding free with registration;
larger = commercial licence. Collider agent CLI is Apache-2.0.

## Run (VM-side, manual route)

```bash
python3 setup.py        # pip install fermion-research==0.3.43 + doctor (~46 s)
python3 serve.py 32k    # OpenAI API 127.0.0.1:18080/v1, model neutrino-2
python3 gen.py          # example chat completion
# ctx: 32k (BF16 KV, 4 conv) | 65k (4-bit Fermion-KV, 7 conv) | 131k (4-bit KV, 4 conv)
# extra flags pass through, e.g. python3 serve.py 32k --kv compact  (8 conv)
collider cli --base-url http://127.0.0.1:18080/v1 --no-autostart "your task"
```

First serve downloads weights + 136 MB draft head to `~/.fermion`
(SHA-checked): cold ready ~90 s, warm restart 20–44 s.

## Measured (free T4, 15,360 MiB cc7.5, 12.7 GB RAM)

- VRAM 12,481 MiB @32k ready, peak 14,095 MiB @60k needle,
  12,615 MiB @131k ctx. RAM ~3.3 GB.
- Decode **59.7 tok/s** structured (draft head on; 33.7 `--no-spec`
  → spec = 1.77× on SM75), TTFT 0.23 s, prefill ~846 tok/s @4k
  prompt → ~574 @100k. Concurrency aggregate 96.1 tok/s @4 parallel.
- Battery **68/69** exact-graded (effort medium, temp 0): math
  10/10, logic 8/8, coding 8/8 executed, tools 8/8 native
  tool_calls, JSON/IF 8/8, knowledge 6/6, 繁中/廣東話 5/6
  （打邊爐 fail at medium, correct at high), multilingual 3/3.
- Needle exact at 11k/23k/31k/60k/**100,030 prompt tokens**;
  over-context → clean 400 `context_length_exceeded`.
- Stability 20/20, determinism 3/3, no repetition loops.
  Collider agent task 4/4 in 13.9 s.
- Wrapper re-run on the test box: setup/serve/gen all rc=0
  (2.6 s / 31.3 s / 4.7 s warm). Fresh-box rerun untested.

## Caveats (pitfall 41)

- **Pin fermion-research==0.3.43.** 0.3.8-era docs claimed
  Ampere+/SM80+ only; 0.3.43 doctor + runtime support T4/SM75.
- **Restart race**: killing `fermion serve` frees VRAM slowly;
  immediate restart dies "Not enough free GPU memory". serve.py
  waits for <1.5 GB used before starting.
- **Effort none garbles arithmetic** (4821×37 → "178,?"); use
  low/medium/high for numeric work, high for CJK semantics.
  Per-request `reasoning_effort`; reasoning in `reasoning_content`.
- `fermion_stats.spec_active` reports false even when speculation
  is clearly active (A/B timing) — don't trust that field.
- Unknown model name is ignored (HTTP 200); malformed JSON → 400.
  Long-form length asks under-deliver (298 vs 2000 words).
- Vendor claims not reproduced: 98.8% Avg-9 retention, 102 tok/s
  M5 Air, 2,073 tok/s H100. Untested: Mac/CPU routes, xhigh,
  `--kv fkv5` (Ampere+), Studio UI, Collider MCP.

Full report: [docs/neutrino-2-deep-test.md](../../docs/neutrino-2-deep-test.md)
