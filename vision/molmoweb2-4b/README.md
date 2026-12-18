# MolmoWeb2-4B on Colab T4 — visual web-agent batch worker (not served)

Batch worker for `allenai/molmoweb2_4B` (Ai2, Qwen3.5-4B full fine-tune
incl. vision encoder, Apache 2.0): screenshot + task -> one `computer_use`
action (click/type/key/scroll/visit_url/history_back/wait/terminate),
coordinates on a 0-1000 grid. No HTTP server/tunnel and not wired into
`deploy.py` — `gen.py` runs one turn on the VM from
`/content/molmoweb2_config.json` and writes `/content/molmoweb2_result.json`.
For multi-step tasks, feed prior turns back as `history`, keeping only the
newest screenshot (vendor format).

Live-tested 2026-12-18 (kyu008008): **GREEN**. FP16 transformers 5.8.1,
sdpa, batch 1, greedy. Grounding **32/32 parse, 32/32 in-box** on synthetic
1280x720 PIL UIs with known boxes (en 25/25, identical-button distractors
2/2, ambiguous dual-Subscribe 1/1, Chinese instructions 4/4), mean
normalized distance to box center 0.0031. Multi-step trace 4/5 (repeat-
action loop on an unchanged page). Median 4.8s/action, VRAM 9,053 MiB
after load, torch peak alloc 13,396 MiB. Full evidence:
[docs/molmoweb2-4b-deep-test.md](../../docs/molmoweb2-4b-deep-test.md).

## Route notes (load-bearing)

- **FP16, not BF16**: T4 is sm_75 (no native BF16). Unlike Molmo3-4B
  (BF16-only, FP16 crashes its grounding heads), MolmoWeb2-4B is a stock
  Qwen3.5 checkpoint and FP16 works.
- Uninstall `flash-linear-attention`/`causal-conv1d` first (fla kernel
  needs 96KB shared memory > T4 64KB); torch fallback is correct.
- transformers==5.8.1 proven; system prompt is literally `molmoweb`;
  user turn = screenshot + `\nOn <url>: <task>`.
- Practical ctx cap ≤16k total input on T4: a 20,238-token probe hit but
  with CUDA allocator OOM retries at 14,563/15,360 MiB. One screenshot
  turn is ~920 input tokens.
- vLLM `--dtype half` route untested (likely faster than 4.8s/action).
- Synthetic UIs are far cleaner than real sites — 32/32 will not transfer
  literally; no live-website browsing was tested. Add a repeat-action
  guard in any agent loop (unchanged-page loop observed).
