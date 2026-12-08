# OCC-4B Q8_0 — deep test on Colab T4 (2026-12-08)

OCC AI OCC-4B (Qwen3.5-4B fine-tune for multi-turn tool use and iterative
search, Apache 2.0, Nov 2026). Served file: official GGUF
`occ-ai/OCC-4B-GGUF`, `OCC-4B-Q8_0.gguf` (4.61 GB) +
`mmproj-OCC-4B-F16.gguf` (0.67 GB), llama.cpp **b12669** CUDA,
`--jinja -ngl 99 -fa on -c 16384 --reasoning off`, Tesla T4 15,360 MiB.
Manual serve — the stock driver has no mmproj support (granite-vision
precedent); recipe `occ-4b-q8` in `models.json`.

**Verdict: GREEN** (deploy + serve + battery complete).

## Results summary

| Area | Result |
|------|--------|
| Throughput | load 6.0 s warm (75.2 s first GPU load); decode **~39.7 tok/s** sustained (28.3 short), prefill ~1,665–1,708 tok/s long, TTFT 0.141 s |
| VRAM / RAM | peak **6,095/15,360 MiB**; RAM 4.5/13.29 GB |
| Tool calling (6) | **4/6** — single ✓, parallel-3 ✓ (`calculator`+`get_weather`+`search` in one turn), multi-turn loop ✓; forced `tool_choice=calculator` ✗ **ignored** (told a joke instead); error recovery ✗ (asked user to disambiguate "Springfield" instead of retrying with `Springfield, US` as the error hinted) |
| Reasoning (8) | **4/8 as-run, 6/8 likely** — 2 fails were correct working truncated at the 256-token budget (combinatorics C(10,3) cut at "= 12", two-coins probability cut before the decimal). Genuine fails: 2^10+3^5 → 3137 (correct 1267), bat-and-ball → 10 (correct 5). **Budget ≥512 tokens for scored reasoning**, even with `--reasoning off` — it still writes long worked solutions |
| Needle | **2/2** — 9,534 prompt tokens → `ORCHID-7429` ✓ (5.8 s); 13,188 → `VELVET-3816` ✓ (8.3 s; first attempt 400'd, prompt overshot 16,384 ctx) |
| Chinese | **3/3** — 法国的首都是巴黎。/ 敏捷的棕色狐狸跳过了懒狗。/ apple arithmetic → 20 |
| Instruction | **3/3** — strict JSON parseable no fences, exactly-3-bullets, hierarchy (system END vs user don't) → `2 + 2 equals 4. END` |
| Vision | **4/4** — red circle / blue square / green triangle positions and "HELLO 42" text all correct (verbose; volunteered a Douglas Adams aside) |
| Consistency | temp-0 PASS |

Multi-turn tool sample (verbatim final answer after `get_weather({"city":"Tokyo"})`
→ `{"temp_c": 21, "condition": "sunny"}`):

> The weather in Tokyo is currently sunny with a temperature of 21°C (70°F).
> Since it is quite warm, you likely **do not need a jacket**.

## Pitfalls hit live

1. **CPU-fallback trap**: first serve showed 0 MiB VRAM / 1.6 tok/s —
   `libggml-cuda.so` needs `libcuda.so.1`, which is not on the loader path.
   Fix: `LD_LIBRARY_PATH=/content/cudart:/usr/lib64-nvidia:...`.
   `deploy_llm.py` did not add `/usr/lib64-nvidia`; patched 2026-12-08
   (see AGENTS.md pitfall 16). Hard-fail if VRAM < 1 GB after health.
2. Port 8080 is occupied on the Colab VM — manual serves used 18080.
3. `pkill -f llama-server` did not kill the server; kill by PID.
4. Isolated registries prune under a different active account — the
   originally provisioned session was dead before start; a fresh session
   was provisioned under the locked wrapper.

## Caveats

- Vendor claim unverified: Workplace Assistant 75.30 instruct / 79.45
  thinking (above Qwen3.5-9B instruct per the card). Our battery is a
  smoke/deep probe, not that benchmark.
- Forced `tool_choice` is ignored — harnesses must not rely on it
  (same class as Inkling/Saluki/K2).
- ArXiv-lab fit: agent track candidate (4B general ablation arm);
  below the 8–9B training-track floor.
